"""Unified 2-Component Classical Decoder: Triton Soft-Prior Relay-BP + Fast GPU-JOBS OSD.

Replaces the legacy 3-stage pipeline and density-threshold switches with ONE clean,
single-process GPU classical decoder that works uniformly across all distances
(d in {7, 11, 15, 19, ...}) and all physical error rates p:

    [1] 3D CNN Pre-Decoder -> calibrated soft DEM LLRs (prepare_soft_llrs)
    [2] UnifiedSoftPriorDecoder:
          (a) Fused INT8 Triton Soft-Prior Relay-BP (tracks running min posterior m_min,
              optional S-solution min-physical-DEM-weight verification)
          (b) For unconverged shots only, warp-parallel early-exit bit-packed multi-draw
              GF(2) OSD-CS directly on GPU using exact m_min scores (zero second BP pass).
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from training_data.planar_488.bp_cleanup import FaultMatrices
from training_data.planar_488.fast_osd import FastGpuJobsOSD
from training_data.planar_488.soft_handoff import blend_dem_llrs
from training_data.planar_488.triton_bp import TritonSoftPriorRelayBP


@dataclass(frozen=True)
class UnifiedDecoderConfig:
    """Hyperparameters for the unified Soft-Prior BP + GPU OSD-CS classical decoder."""

    # Soft-prior LLR calibration
    alpha: float = 1.0
    temperature: float = 1.0
    cap_delta: float | None = None
    # Triton INT8 BP settings (Normalized Min-Sum bp10, zero Relay legs)
    bp_method: str = "min_sum"
    bp_scale: float = 0.625
    q_scale: float = 4.0
    post_clip: float = 32.0
    leg0_iter: int = 10
    leg0_gamma: float = 0.125
    compact_after_iter: int | None = 2
    relay_legs: int = 0
    relay_iter: int = 8
    relay_scale: float = 0.625
    gamma_lo: float = -0.10
    gamma_hi: float = 0.66
    stop_nconv: int = 1
    skip_iter0: bool = False
    track_min_leg0_only: bool = True
    relay_pack_size: int = 1024
    # Unified GPU OSD-CS settings (unconverged shots only, using clean Leg-0 m_min)
    osd_draws: int = 8
    osd_sigma: float = 2.0
    osd_cs_order: int = 256
    osd_topk_factor: float = 3.5


def prepare_soft_llrs(
    cls_logits: torch.Tensor,
    base_llr: torch.Tensor,
    cls_to_col: torch.Tensor,
    *,
    alpha: float = 1.0,
    temperature: float = 1.0,
    train_llr: torch.Tensor | None = None,
    cap_delta: float | None = None,
) -> torch.Tensor:
    """Map (B, C) CNN logits to calibrated (N, B) DEM variable LLRs on GPU.

    When `cap_delta` is not None, enforces a one-sided upper cap
    `blended <= base_llr + cap_delta` so CNN false negatives cannot inflate a true
    fault's cost above its physical DEM prior while preserving full speedup on likely faults.
    """
    b_cur = int(cls_logits.shape[0])
    n_vars = int(base_llr.shape[0])
    if alpha <= 0.0:
        return base_llr.unsqueeze(1).expand(n_vars, b_cur).contiguous()
    if not bool((cls_to_col >= 0).all()):
        raise ValueError("cls_to_col contains unmapped (-1) atomic classes")

    cnn_llr = (-cls_logits.to(torch.float32) / float(temperature)).clamp(-13.8155, 13.8155)
    base_sub = base_llr[cls_to_col]
    train_sub = train_llr[cls_to_col] if train_llr is not None else None
    blended = blend_dem_llrs(base_sub, cnn_llr, alpha=alpha, train_llr=train_sub)
    if cap_delta is not None:
        blended = torch.minimum(blended, base_sub + float(cap_delta))
    full_llr = base_llr.unsqueeze(1).expand(n_vars, b_cur).clone()
    full_llr[cls_to_col, :] = blended.T
    return full_llr


class UnifiedSoftPriorDecoder:
    """Single classical decoder: Fused Triton Soft-Prior Relay-BP + Fast GPU-JOBS OSD."""

    def __init__(
        self,
        matrices: FaultMatrices,
        device: torch.device | str = "cuda:0",
        config: UnifiedDecoderConfig | None = None,
    ):
        self.device = torch.device(device)
        self.config = config or UnifiedDecoderConfig()
        self.bp = TritonSoftPriorRelayBP(
            matrices,
            self.device,
            bp_method=self.config.bp_method,
            scale=self.config.bp_scale,
            q_scale=self.config.q_scale,
            post_clip=self.config.post_clip,
        )
        self.osd = FastGpuJobsOSD(matrices, device=self.device)
        self.base_llr = self.bp.base_llr
        self.num_checks = self.bp.num_checks
        self.num_vars = self.bp.num_vars
        self.num_obs = self.bp.num_obs

    @torch.no_grad()
    def warmup(self, sample_syndromes: torch.Tensor) -> None:
        """Warm up Triton BP and CUDA OSD kernels once before timing measurements."""
        b = min(64, int(sample_syndromes.shape[0]))
        if b == 0:
            return
        syn = sample_syndromes[:b].to(self.device)
        llr = self.base_llr.unsqueeze(1).expand(-1, b).contiguous()
        _ = self.bp.decode_cohort_packed(
            [syn], [llr],
            max_iter=4, check_steps=(2, 4), leg0_gamma=self.config.leg0_gamma,
            relay_legs=1 if self.config.relay_legs > 0 else 0, relay_iter=4,
            stop_nconv=self.config.stop_nconv, skip_iter0=self.config.skip_iter0,
            track_min_llr=True,
        )
        b_osd = min(16, b)
        _ = self.osd.decode_from_llrs(
            syn[:b_osd], llr[:, :b_osd], draws=max(1, self.config.osd_draws),
            noise_sigma=self.config.osd_sigma, cs_order=self.config.osd_cs_order,
            topk_factor=self.config.osd_topk_factor,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def decode_cohort(
        self,
        syndromes_list: list[torch.Tensor],
        llr_list: list[torch.Tensor],
        *,
        seed: int = 20261210,
        measure_timing: bool = True,
    ) -> dict:
        """Decode a cohort of syndrome chunks with per-shot soft LLRs in ONE unified pass."""
        cfg = self.config
        if measure_timing and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        bp_out = self.bp.decode_cohort_packed(
            syndromes_list,
            llr_list,
            max_iter=cfg.leg0_iter,
            check_steps=tuple(s for s in (1, 2, 4, 6, 8, 10, cfg.leg0_iter) if s <= cfg.leg0_iter),
            leg0_gamma=cfg.leg0_gamma,
            compact_after_iter=cfg.compact_after_iter,
            relay_legs=cfg.relay_legs,
            relay_iter=cfg.relay_iter,
            gamma_lo=cfg.gamma_lo,
            gamma_hi=cfg.gamma_hi,
            relay_scale=cfg.relay_scale,
            carry_memory=True,
            relay_pack_size=cfg.relay_pack_size,
            stop_nconv=cfg.stop_nconv,
            skip_iter0=cfg.skip_iter0,
            track_min_llr=True,
            track_min_leg0_only=cfg.track_min_leg0_only,
        )
        if measure_timing and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        bp_seconds = time.perf_counter() - t0

        pred_logical = bp_out["pred_logical"]
        converged = bp_out["converged"]
        u_idx = bp_out["unconv_indices"]
        unsolved = torch.zeros(pred_logical.shape[0], dtype=torch.bool, device=self.device)

        osd_seconds = 0.0
        if u_idx.numel() > 0:
            if cfg.osd_draws > 0:
                t1 = time.perf_counter()
                osd_out = self.osd.decode_from_llrs(
                    bp_out["unconv_syndromes"],
                    bp_out["unconv_min_llr"],
                    draws=cfg.osd_draws,
                    noise_sigma=cfg.osd_sigma,
                    cs_order=cfg.osd_cs_order,
                    topk_factor=cfg.osd_topk_factor,
                    seed=seed,
                )
                if measure_timing and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                osd_seconds = time.perf_counter() - t1
                pred_logical[u_idx] = osd_out["pred_logical"]
                unsolved[u_idx] = ~osd_out["solved"]
            else:
                unsolved[u_idx] = True

        return {
            "pred_logical": pred_logical,
            "converged": converged,
            "unsolved": unsolved,
            "bp_seconds": bp_seconds,
            "osd_seconds": osd_seconds,
            "conv_count": int(converged.sum().item()),
            "unconv_count": int(u_idx.numel()),
        }
