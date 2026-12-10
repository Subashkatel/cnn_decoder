"""Fused INT8 single-buffer Triton GPU Soft-Prior Min-Sum and Relay-BP decoder.

Key design properties:
- Single in-place INT8 edge-message buffer E_buf of shape (E, B_act) with configurable
  `q_scale` (default 4.0 -> step=0.25 LLR, edge range [-31.75, +31.75]) and decoupled
  FP16 posterior clip (`post_clip`, default 16.0), preserving multi-fault LLR separation
  while halving HBM traffic vs FP16 and keeping CNU footprints resident in A100 L1.
- Single-pass 2D register-cached VNU (degree buckets 8 and 16, covering max_var_deg=14
  across all d in {7, 11, 15, 19, 23}): issues all incident edge gathers in parallel with
  zero Pass-2 HBM re-reads, fuses sparse-push atomic_xor parity verification, and tracks
  running minimum posterior LLR `m_min` directly in registers for unified OSD-0 repair.
- Descending check-degree permutation eliminates SM wave-tail stragglers.
- Supports IBM Relay-BP (arXiv:2506.01779) disordered per-variable memory strengths
  gamma_v ~ Uniform(gamma_lo, gamma_hi), S-solution minimum physical DEM weight selection
  (`stop_nconv >= 1`), large packed batches (B=1024), and in-leg state-preserving compaction.
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from training_data.planar_488.bp_cleanup import FaultMatrices
from training_data.planar_488.soft_handoff import probabilities_to_llr


@triton.jit
def _init_edge_buf_int8_kernel(
    llr_init_ptr,
    m_post_ptr,
    gamma_ptr,
    hard_x_ptr,
    ebuf_ptr,
    csc_indptr_ptr,
    csc_edge_ptr,
    N,
    B,
    q_scale,
    edge_clip_val,
    USE_MEM_INIT: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    v = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    b = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    mask = b < B64

    v_off = v * B64 + b
    l0 = tl.load(llr_init_ptr + v_off, mask=mask, other=0.0).to(tl.float32)
    if USE_MEM_INIT:
        mp = tl.load(m_post_ptr + v_off, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(gamma_ptr + v).to(tl.float32)
        init_v = (1.0 - gv) * l0 + gv * mp
    else:
        init_v = l0
        tl.store(m_post_ptr + v_off, l0.to(tl.float16), mask=mask)
    tl.store(hard_x_ptr + v_off, (init_v < 0.0).to(tl.uint8), mask=mask)

    clamped = tl.maximum(tl.minimum(init_v, edge_clip_val), -edge_clip_val)
    scaled = clamped * q_scale
    q_i32 = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5)).to(tl.int32)
    q_i8 = tl.minimum(tl.maximum(q_i32, -127), 127).to(tl.int8)

    start = tl.load(csc_indptr_ptr + v)
    end = tl.load(csc_indptr_ptr + v + 1)
    for idx in range(start, end):
        e = tl.load(csc_edge_ptr + idx).to(tl.int64)
        tl.store(ebuf_ptr + e * B64 + b, q_i8, mask=mask)


@triton.jit
def _cnu_int8_inplace_kernel(
    ebuf_ptr,
    syn_ptr,
    active_ptr,
    csr_indptr_ptr,
    M,
    B,
    scale_val,
    offset_q,
    BLOCK_B: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    b = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    mask = b < B64

    active = tl.load(active_ptr + b, mask=mask, other=0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    start = tl.load(csr_indptr_ptr + c)
    end = tl.load(csr_indptr_ptr + c + 1)

    parity = tl.load(syn_ptr + c * B64 + b, mask=mask, other=0).to(tl.int32)
    min1 = tl.full([BLOCK_B], 127, dtype=tl.int32)
    min2 = tl.full([BLOCK_B], 127, dtype=tl.int32)
    argmin1 = tl.full([BLOCK_B], -1, dtype=tl.int32)

    for e in range(start, end):
        e64 = tl.cast(e, tl.int64)
        val = tl.load(
            ebuf_ptr + e64 * B64 + b, mask=mask, other=0, eviction_policy="evict_last",
        ).to(tl.int32)
        parity = parity ^ (val < 0).to(tl.int32)
        av = tl.abs(val)
        is_new_min = av < min1
        min2 = tl.where(is_new_min, min1, tl.minimum(min2, av))
        argmin1 = tl.where(is_new_min, e, argmin1)
        min1 = tl.where(is_new_min, av, min1)

    m1_f = tl.maximum(min1.to(tl.float32) * scale_val - offset_q, 0.0)
    m2_f = tl.maximum(min2.to(tl.float32) * scale_val - offset_q, 0.0)
    m1_q = tl.minimum(tl.floor(m1_f + 0.5).to(tl.int32), 127)
    m2_q = tl.minimum(tl.floor(m2_f + 0.5).to(tl.int32), 127)

    store_mask = mask & (active != 0)
    for e in range(start, end):
        e64 = tl.cast(e, tl.int64)
        e_off = e64 * B64 + b
        val = tl.load(ebuf_ptr + e_off, mask=store_mask, other=0).to(tl.int32)
        out_neg = (parity ^ (val < 0).to(tl.int32)) != 0
        mag = tl.where(e == argmin1, m2_q, m1_q)
        msg = tl.where(out_neg, -mag, mag).to(tl.int8)
        tl.store(ebuf_ptr + e_off, msg, mask=store_mask, eviction_policy="evict_first")


@triton.jit
def _cnu_sumprod_int8_inplace_kernel(
    ebuf_ptr,
    syn_ptr,
    active_ptr,
    csr_indptr_ptr,
    phi_lut_ptr,
    M,
    B,
    q_scale,
    scale_val,
    BLOCK_B: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    b = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    mask = b < B64

    active = tl.load(active_ptr + b, mask=mask, other=0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    start = tl.load(csr_indptr_ptr + c)
    end = tl.load(csr_indptr_ptr + c + 1)

    parity = tl.load(syn_ptr + c * B64 + b, mask=mask, other=0).to(tl.int32)
    min_av = tl.full([BLOCK_B], 128, dtype=tl.int32)
    argmin1 = tl.full([BLOCK_B], -1, dtype=tl.int32)
    sum_phi_excl = tl.zeros([BLOCK_B], dtype=tl.float32)

    for e in range(start, end):
        e64 = tl.cast(e, tl.int64)
        val = tl.load(
            ebuf_ptr + e64 * B64 + b, mask=mask, other=0, eviction_policy="evict_last",
        ).to(tl.int32)
        parity = parity ^ (val < 0).to(tl.int32)
        av = tl.minimum(tl.abs(val), 127)
        phi_e = tl.load(phi_lut_ptr + av, mask=mask, other=0.0)
        is_new_min = av < min_av
        has_prev = argmin1 >= 0
        old_phi = tl.load(
            phi_lut_ptr + tl.minimum(min_av, 127), mask=mask & is_new_min & has_prev, other=0.0,
        )
        sum_phi_excl += tl.where(is_new_min, tl.where(has_prev, old_phi, 0.0), phi_e)
        argmin1 = tl.where(is_new_min, e, argmin1)
        min_av = tl.where(is_new_min, av, min_av)

    min_phi = tl.load(phi_lut_ptr + tl.minimum(min_av, 127), mask=mask & (argmin1 >= 0), other=0.0)
    min_is_zero = min_av == 0
    store_mask = mask & (active != 0)
    for e in range(start, end):
        e64 = tl.cast(e, tl.int64)
        e_off = e64 * B64 + b
        val = tl.load(ebuf_ptr + e_off, mask=store_mask, other=0).to(tl.int32)
        out_neg = (parity ^ (val < 0).to(tl.int32)) != 0
        av = tl.minimum(tl.abs(val), 127)
        phi_e = tl.load(phi_lut_ptr + av, mask=store_mask, other=0.0)
        is_min1 = e == argmin1
        ext_phi = tl.where(is_min1, sum_phi_excl, sum_phi_excl + min_phi - phi_e)
        ext_phi = tl.where((~is_min1) & min_is_zero, 1e6, ext_phi)
        ext_phi = tl.maximum(ext_phi, 1e-12)
        t = tl.exp(-ext_phi)
        mag_hi = tl.log((1.0 + t) / tl.maximum(1.0 - t, 1e-7))
        mag_lo = -tl.log(tl.maximum(0.5 * ext_phi, 1e-12))
        mag = tl.where(ext_phi >= 1e-3, mag_hi, mag_lo)
        mag = tl.where(ext_phi >= 25.0, 0.0, mag) * scale_val
        q_i32 = tl.minimum(tl.floor(mag * q_scale + 0.5).to(tl.int32), 127)
        msg = tl.where(out_neg, -q_i32, q_i32).to(tl.int8)
        tl.store(ebuf_ptr + e_off, msg, mask=store_mask, eviction_policy="evict_first")


@triton.jit
def _vnu_2d_int8_kernel(
    llr_init_ptr,
    m_post_ptr,
    m_min_ptr,
    gamma_ptr,
    hard_x_ptr,
    ebuf_ptr,
    active_ptr,
    rec_syn_ptr,
    v_ids_ptr,
    v_edges_ptr,
    csc_indptr_ptr,
    csc_row_ptr,
    N_bucket,
    B,
    q_scale,
    inv_q_scale,
    edge_clip_val,
    post_clip_val,
    USE_GAMMA: tl.constexpr,
    DO_PARITY: tl.constexpr,
    TRACK_MIN: tl.constexpr,
    VDEG_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    b = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    mask = b < B64

    active = tl.load(active_ptr + b, mask=mask, other=0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    smask = mask & (active != 0)
    v = tl.load(v_ids_ptr + idx).to(tl.int64)
    v_off = v * B64 + b
    l0 = tl.load(llr_init_ptr + v_off, mask=smask, other=0.0).to(tl.float32)
    if USE_GAMMA:
        mp = tl.load(m_post_ptr + v_off, mask=smask, other=0.0).to(tl.float32)
        gv = tl.load(gamma_ptr + v).to(tl.float32)
        base = (1.0 - gv) * l0 + gv * mp
    else:
        base = l0

    # Single-pass parallel 2D edge gather [VDEG_PAD, BLOCK_B] held in registers.
    k = tl.arange(0, VDEG_PAD)[:, None].to(tl.int64)
    e = tl.load(v_edges_ptr + idx * VDEG_PAD + k).to(tl.int64)
    e_valid = (e >= 0) & smask[None, :]
    e_safe = tl.where(e >= 0, e, 0)
    msgs = tl.load(ebuf_ptr + e_safe * B64 + b[None, :], mask=e_valid, other=0).to(tl.float32) * inv_q_scale

    post = base + tl.sum(msgs, axis=0)
    post_clip = tl.maximum(tl.minimum(post, post_clip_val), -post_clip_val)
    tl.store(m_post_ptr + v_off, post_clip.to(tl.float16), mask=smask)
    if TRACK_MIN:
        prev_min = tl.load(m_min_ptr + v_off, mask=smask, other=post_clip_val).to(tl.float32)
        tl.store(m_min_ptr + v_off, tl.minimum(prev_min, post_clip).to(tl.float16), mask=smask)

    is_one = (post < 0.0) & smask
    tl.store(hard_x_ptr + v_off, is_one.to(tl.uint8), mask=smask)

    q_new = tl.maximum(tl.minimum(post[None, :] - msgs, edge_clip_val), -edge_clip_val)
    scaled = q_new * q_scale
    q_i32 = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5)).to(tl.int32)
    q_i8 = tl.minimum(tl.maximum(q_i32, -127), 127).to(tl.int8)
    tl.store(ebuf_ptr + e_safe * B64 + b[None, :], q_i8, mask=e_valid)

    if DO_PARITY:
        if tl.sum(is_one.to(tl.int32), axis=0) != 0:
            c_start = tl.load(csc_indptr_ptr + v)
            c_end = tl.load(csc_indptr_ptr + v + 1)
            for ci in range(c_start, c_end):
                c = tl.load(csc_row_ptr + ci).to(tl.int64)
                tl.atomic_xor(rec_syn_ptr + c * B64 + b, 1, mask=is_one)


@triton.jit
def _vnu_generic_int8_kernel(
    llr_init_ptr,
    m_post_ptr,
    m_min_ptr,
    gamma_ptr,
    hard_x_ptr,
    ebuf_ptr,
    active_ptr,
    rec_syn_ptr,
    v_ids_ptr,
    csc_indptr_ptr,
    csc_edge_ptr,
    csc_row_ptr,
    N_bucket,
    B,
    q_scale,
    inv_q_scale,
    edge_clip_val,
    post_clip_val,
    USE_GAMMA: tl.constexpr,
    DO_PARITY: tl.constexpr,
    TRACK_MIN: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    b = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    mask = b < B64

    active = tl.load(active_ptr + b, mask=mask, other=0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    smask = mask & (active != 0)
    v = tl.load(v_ids_ptr + idx).to(tl.int64)
    v_off = v * B64 + b
    l0 = tl.load(llr_init_ptr + v_off, mask=smask, other=0.0).to(tl.float32)
    if USE_GAMMA:
        mp = tl.load(m_post_ptr + v_off, mask=smask, other=0.0).to(tl.float32)
        gv = tl.load(gamma_ptr + v).to(tl.float32)
        base = (1.0 - gv) * l0 + gv * mp
    else:
        base = l0

    start = tl.load(csc_indptr_ptr + v)
    end = tl.load(csc_indptr_ptr + v + 1)
    total = tl.zeros([BLOCK_B], dtype=tl.float32)
    for k in range(start, end):
        e = tl.load(csc_edge_ptr + k).to(tl.int64)
        total += tl.load(ebuf_ptr + e * B64 + b, mask=smask, other=0).to(tl.float32) * inv_q_scale

    post = base + total
    post_clip = tl.maximum(tl.minimum(post, post_clip_val), -post_clip_val)
    tl.store(m_post_ptr + v_off, post_clip.to(tl.float16), mask=smask)
    if TRACK_MIN:
        prev_min = tl.load(m_min_ptr + v_off, mask=smask, other=post_clip_val).to(tl.float32)
        tl.store(m_min_ptr + v_off, tl.minimum(prev_min, post_clip).to(tl.float16), mask=smask)

    is_one = (post < 0.0) & smask
    tl.store(hard_x_ptr + v_off, is_one.to(tl.uint8), mask=smask)

    for k in range(start, end):
        e = tl.load(csc_edge_ptr + k).to(tl.int64)
        e_off = e * B64 + b
        msg = tl.load(ebuf_ptr + e_off, mask=smask, other=0).to(tl.float32) * inv_q_scale
        q_new = tl.maximum(tl.minimum(post - msg, edge_clip_val), -edge_clip_val)
        scaled = q_new * q_scale
        q_i32 = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5)).to(tl.int32)
        q_i8 = tl.minimum(tl.maximum(q_i32, -127), 127).to(tl.int8)
        tl.store(ebuf_ptr + e_off, q_i8, mask=smask)

    if DO_PARITY:
        if tl.sum(is_one.to(tl.int32), axis=0) != 0:
            for ci in range(start, end):
                c = tl.load(csc_row_ptr + ci).to(tl.int64)
                tl.atomic_xor(rec_syn_ptr + c * B64 + b, 1, mask=is_one)


@triton.jit
def _compare_rec_syn_kernel(
    rec_syn_ptr,
    syn_ptr,
    active_ptr,
    unsat_ptr,
    M,
    B,
    BLOCK_B: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    b = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    mask = b < B64

    active = tl.load(active_ptr + b, mask=mask, other=0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    c_off = c * B64 + b
    rec = tl.load(rec_syn_ptr + c_off, mask=mask, other=0) & 1
    syn = tl.load(syn_ptr + c_off, mask=mask, other=0).to(tl.int32)
    bad = (rec != syn) & (active != 0) & mask
    tl.store(unsat_ptr + b, tl.full([BLOCK_B], 1, dtype=tl.uint8), mask=bad)


@triton.jit
def _parity_check_kernel(
    hard_x_ptr,
    syn_ptr,
    active_ptr,
    unsat_ptr,
    csr_indptr_ptr,
    csr_col_ptr,
    M,
    B,
    BLOCK_B: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    B64 = tl.cast(B, tl.int64)
    b = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
    mask = b < B64

    active = tl.load(active_ptr + b, mask=mask, other=0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    start = tl.load(csr_indptr_ptr + c)
    end = tl.load(csr_indptr_ptr + c + 1)
    parity = tl.load(syn_ptr + c * B64 + b, mask=mask, other=0).to(tl.int32)
    for e in range(start, end):
        v = tl.load(csr_col_ptr + e).to(tl.int64)
        hx = tl.load(hard_x_ptr + v * B64 + b, mask=mask, other=0).to(tl.int32)
        parity = parity ^ hx
    bad = (parity != 0) & (active != 0) & mask
    tl.store(unsat_ptr + b, tl.full([BLOCK_B], 1, dtype=tl.uint8), mask=bad)


class TritonSoftPriorRelayBP:
    """Single-buffer INT8 fused Triton GPU Soft-Prior Min-Sum and Multi-Leg Relay-BP."""

    def __init__(
        self,
        matrices: FaultMatrices,
        device,
        *,
        bp_method: str = "sum_product",
        scale: float = 1.0,
        offset: float = 0.0,
        q_scale: float = 4.0,
        clip: float | None = None,
        post_clip: float = 16.0,
        block_b: int = 64,
    ):
        if bp_method not in ("sum_product", "min_sum"):
            raise ValueError(f"Unsupported bp_method: {bp_method!r}")
        self.device = torch.device(device)
        self.bp_method = bp_method
        self.scale = float(scale)
        self.offset = float(offset)
        self.q_scale = float(q_scale)
        self.inv_q_scale = 1.0 / self.q_scale
        max_edge = 127.0 / self.q_scale
        self.clip = min(float(clip), max_edge) if clip is not None else max_edge
        self.post_clip = float(post_clip)
        self.block_b = int(block_b)
        self.num_warps = 2 if self.block_b <= 64 else 4

        # Precompute exact FP64 -> FP32 Gallager phi(u) = -log(tanh(u/2)) LUT for INT8 |val| in 0..127.
        phi_lut = np.empty(128, dtype=np.float32)
        phi_lut[0] = 1e6
        u = np.arange(1, 128, dtype=np.float64) / self.q_scale
        e_neg = np.exp(-u)
        phi_lut[1:] = (np.log1p(e_neg) - np.log1p(-e_neg)).astype(np.float32)
        self.phi_lut = torch.as_tensor(phi_lut, dtype=torch.float32, device=self.device)

        h_orig = matrices.detectors.tocsr()
        self.num_checks, self.num_vars = h_orig.shape
        self.num_edges = int(h_orig.nnz)

        # Sort checks by descending degree to eliminate SM tail-wave imbalance in CNU.
        row_deg = np.diff(h_orig.indptr)
        check_perm = np.argsort(-row_deg, kind="stable").astype(np.int64)
        inv_check_perm = np.empty_like(check_perm)
        inv_check_perm[check_perm] = np.arange(self.num_checks, dtype=np.int64)
        self.check_perm = torch.as_tensor(check_perm, dtype=torch.long, device=self.device)
        self.inv_check_perm = torch.as_tensor(inv_check_perm, dtype=torch.long, device=self.device)

        h_csr = h_orig[check_perm].tocsr()
        csr_indptr = h_csr.indptr.astype(np.int32)
        csr_col = h_csr.indices.astype(np.int32)
        csr_row = np.repeat(np.arange(self.num_checks, dtype=np.int32), np.diff(csr_indptr))

        edge_ids = np.arange(self.num_edges, dtype=np.int32)
        order = np.argsort(csr_col, kind="stable")
        csc_edge = edge_ids[order]
        csc_row = csr_row[order]
        counts = np.bincount(csr_col, minlength=self.num_vars)
        csc_indptr = np.zeros(self.num_vars + 1, dtype=np.int32)
        np.cumsum(counts, out=csc_indptr[1:])

        self.csr_indptr = torch.as_tensor(csr_indptr, dtype=torch.int32, device=self.device)
        self.csr_col = torch.as_tensor(csr_col, dtype=torch.int32, device=self.device)
        self.csc_indptr = torch.as_tensor(csc_indptr, dtype=torch.int32, device=self.device)
        self.csc_edge = torch.as_tensor(csc_edge, dtype=torch.int32, device=self.device)
        self.csc_row = torch.as_tensor(csc_row, dtype=torch.int32, device=self.device)

        # Build static 2D variable degree buckets (<=8, 9..16, >16) for single-pass VNU.
        v_ids_8 = np.flatnonzero((counts > 0) & (counts <= 8)).astype(np.int32)
        v_ids_16 = np.flatnonzero((counts > 8) & (counts <= 16)).astype(np.int32)
        v_ids_hi = np.flatnonzero(counts > 16).astype(np.int32)

        def _pack_edges(v_ids: np.ndarray, pad: int) -> torch.Tensor:
            tbl = np.full((len(v_ids), pad), -1, dtype=np.int32)
            for i, v in enumerate(v_ids):
                s, e = int(csc_indptr[v]), int(csc_indptr[v + 1])
                tbl[i, : e - s] = csc_edge[s:e]
            return torch.as_tensor(tbl, dtype=torch.int32, device=self.device)

        self.v_ids_8 = torch.as_tensor(v_ids_8, dtype=torch.int32, device=self.device)
        self.v_edges_8 = _pack_edges(v_ids_8, 8) if len(v_ids_8) > 0 else None
        self.v_ids_16 = torch.as_tensor(v_ids_16, dtype=torch.int32, device=self.device)
        self.v_edges_16 = _pack_edges(v_ids_16, 16) if len(v_ids_16) > 0 else None
        self.v_ids_hi = torch.as_tensor(v_ids_hi, dtype=torch.int32, device=self.device)

        log_coo = matrices.logical.tocoo()
        self.num_obs = int(log_coo.shape[0])
        self.log_obs = torch.as_tensor(log_coo.row.astype(np.int64), device=self.device)
        self.log_var = torch.as_tensor(log_coo.col.astype(np.int64), device=self.device)

        base_llr = probabilities_to_llr(matrices.probabilities, eps=1e-7)
        self.base_llr = torch.as_tensor(base_llr, dtype=torch.float32, device=self.device)
        self._gamma_cache: dict[tuple, torch.Tensor] = {}

    def _get_gamma(self, leg_index: int, gamma_lo: float, gamma_hi: float, seed: int) -> torch.Tensor:
        key = (leg_index, round(gamma_lo, 6), round(gamma_hi, 6), seed)
        cached = self._gamma_cache.get(key)
        if cached is not None:
            return cached
        rng = np.random.default_rng(seed + 104729 * leg_index)
        arr = rng.uniform(gamma_lo, gamma_hi, size=self.num_vars).astype(np.float32)
        tensor = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
        self._gamma_cache[key] = tensor
        return tensor

    def _get_uniform_gamma(self, val: float) -> torch.Tensor:
        key = ("uniform", round(val, 6))
        cached = self._gamma_cache.get(key)
        if cached is not None:
            return cached
        tensor = torch.full((self.num_vars,), float(val), dtype=torch.float32, device=self.device)
        self._gamma_cache[key] = tensor
        return tensor

    def compute_logical(self, hard_x: torch.Tensor) -> torch.Tensor:
        """Compute (B, num_obs) bool logical frame parity from (N, B) uint8 hard_x."""
        b_sub = hard_x.shape[1]
        if self.log_var.numel() == 0 or b_sub == 0:
            return torch.zeros((b_sub, self.num_obs), dtype=torch.bool, device=self.device)
        acc = torch.zeros((self.num_obs, b_sub), dtype=torch.int32, device=self.device)
        acc.index_add_(0, self.log_obs, hard_x[self.log_var].to(torch.int32))
        return (acc & 1).T.bool()

    def compute_physical_weight(self, hard_x: torch.Tensor) -> torch.Tensor:
        """Compute exact physical DEM log-likelihood weight sum(base_llr * e) for (N, B) uint8."""
        return (hard_x.to(torch.float32) * self.base_llr[:, None]).sum(dim=0)

    @torch.no_grad()
    def _check_parity(self, hard_x: torch.Tensor, syn_mb: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        b_cur = syn_mb.shape[1]
        num_tiles = triton.cdiv(b_cur, self.block_b)
        unsat = torch.zeros((b_cur,), dtype=torch.uint8, device=self.device)
        _parity_check_kernel[(self.num_checks, num_tiles)](
            hard_x, syn_mb, active, unsat,
            self.csr_indptr, self.csr_col,
            self.num_checks, b_cur,
            BLOCK_B=self.block_b, num_warps=self.num_warps,
        )
        return (active != 0) & (unsat == 0)

    @torch.no_grad()
    def _launch_vnu(
        self,
        llr_w: torch.Tensor,
        m_w: torch.Tensor,
        m_min_w: torch.Tensor,
        gamma_arg: torch.Tensor,
        hard_x_w: torch.Tensor,
        ebuf: torch.Tensor,
        active: torch.Tensor,
        rec_syn: torch.Tensor,
        b_cur: int,
        num_tiles: int,
        *,
        use_gamma: bool,
        do_parity: bool,
        track_min: bool,
    ) -> None:
        if self.v_ids_8.numel() > 0:
            _vnu_2d_int8_kernel[(int(self.v_ids_8.numel()), num_tiles)](
                llr_w, m_w, m_min_w, gamma_arg, hard_x_w, ebuf, active, rec_syn,
                self.v_ids_8, self.v_edges_8, self.csc_indptr, self.csc_row,
                int(self.v_ids_8.numel()), b_cur,
                self.q_scale, self.inv_q_scale, self.clip, self.post_clip,
                USE_GAMMA=use_gamma, DO_PARITY=do_parity, TRACK_MIN=track_min, VDEG_PAD=8,
                BLOCK_B=self.block_b, num_warps=self.num_warps, num_stages=2,
            )
        if self.v_ids_16.numel() > 0:
            _vnu_2d_int8_kernel[(int(self.v_ids_16.numel()), num_tiles)](
                llr_w, m_w, m_min_w, gamma_arg, hard_x_w, ebuf, active, rec_syn,
                self.v_ids_16, self.v_edges_16, self.csc_indptr, self.csc_row,
                int(self.v_ids_16.numel()), b_cur,
                self.q_scale, self.inv_q_scale, self.clip, self.post_clip,
                USE_GAMMA=use_gamma, DO_PARITY=do_parity, TRACK_MIN=track_min, VDEG_PAD=16,
                BLOCK_B=self.block_b, num_warps=self.num_warps, num_stages=2,
            )
        if self.v_ids_hi.numel() > 0:
            _vnu_generic_int8_kernel[(int(self.v_ids_hi.numel()), num_tiles)](
                llr_w, m_w, m_min_w, gamma_arg, hard_x_w, ebuf, active, rec_syn,
                self.v_ids_hi, self.csc_indptr, self.csc_edge, self.csc_row,
                int(self.v_ids_hi.numel()), b_cur,
                self.q_scale, self.inv_q_scale, self.clip, self.post_clip,
                USE_GAMMA=use_gamma, DO_PARITY=do_parity, TRACK_MIN=track_min,
                BLOCK_B=self.block_b, num_warps=self.num_warps, num_stages=2,
            )

    @torch.no_grad()
    def _run_leg(
        self,
        syn_mb: torch.Tensor,
        llr_nb: torch.Tensor,
        m_post: torch.Tensor,
        *,
        m_min: torch.Tensor | None = None,
        max_iter: int,
        check_steps: tuple[int, ...],
        compact_steps: tuple[int, ...] = (),
        gamma: torch.Tensor | None,
        use_mem_init: bool,
        scale: float,
        offset: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one continuous INT8 BP leg with fused sparse-push parity and optional compaction."""
        b_orig = syn_mb.shape[1]
        block_b = self.block_b
        b_cur = b_orig
        num_tiles = triton.cdiv(b_cur, block_b)

        syn_w = syn_mb
        llr_w = llr_nb
        m_w = m_post
        track_min = m_min is not None
        m_min_w = m_min if track_min else m_post
        local_idx = torch.arange(b_orig, dtype=torch.long, device=self.device)

        hard_x_out = torch.empty((self.num_vars, b_orig), dtype=torch.uint8, device=self.device)
        solved_out = torch.zeros((b_orig,), dtype=torch.bool, device=self.device)
        iters_out = torch.full((b_orig,), max_iter, dtype=torch.int32, device=self.device)

        hard_x_w = torch.empty((self.num_vars, b_cur), dtype=torch.uint8, device=self.device)
        ebuf = torch.empty((self.num_edges, b_cur), dtype=torch.int8, device=self.device)
        rec_syn = torch.empty((self.num_checks, b_cur), dtype=torch.int32, device=self.device)
        unsat = torch.empty((b_cur,), dtype=torch.uint8, device=self.device)
        active = torch.ones((b_cur,), dtype=torch.uint8, device=self.device)

        use_gamma = gamma is not None
        gamma_arg = gamma if use_gamma else self.base_llr
        offset_q = float(offset) * self.q_scale

        _init_edge_buf_int8_kernel[(self.num_vars, num_tiles)](
            llr_w, m_w, gamma_arg, hard_x_w, ebuf,
            self.csc_indptr, self.csc_edge,
            self.num_vars, b_cur, self.q_scale, self.clip,
            USE_MEM_INIT=use_mem_init and use_gamma,
            BLOCK_B=block_b, num_warps=self.num_warps,
        )

        check_set = set(check_steps)
        check_set.add(max_iter)
        compact_set = {s for s in compact_steps if 0 < s < max_iter}
        check_set |= compact_set

        for it in range(1, max_iter + 1):
            do_par = it in check_set
            if self.bp_method == "sum_product":
                _cnu_sumprod_int8_inplace_kernel[(self.num_checks, num_tiles)](
                    ebuf, syn_w, active, self.csr_indptr, self.phi_lut,
                    self.num_checks, b_cur,
                    self.q_scale, scale,
                    BLOCK_B=block_b, num_warps=self.num_warps, num_stages=2,
                )
            else:
                _cnu_int8_inplace_kernel[(self.num_checks, num_tiles)](
                    ebuf, syn_w, active, self.csr_indptr,
                    self.num_checks, b_cur,
                    scale, offset_q,
                    BLOCK_B=block_b, num_warps=self.num_warps, num_stages=2,
                )
            if do_par:
                rec_syn.zero_()
            self._launch_vnu(
                llr_w, m_w, m_min_w, gamma_arg, hard_x_w, ebuf, active, rec_syn,
                b_cur, num_tiles, use_gamma=use_gamma, do_parity=do_par, track_min=track_min,
            )
            if do_par:
                unsat.zero_()
                _compare_rec_syn_kernel[(self.num_checks, num_tiles)](
                    rec_syn, syn_w, active, unsat,
                    self.num_checks, b_cur,
                    BLOCK_B=block_b, num_warps=self.num_warps,
                )
                newly = (active != 0) & (unsat == 0)
                if newly.any():
                    done_pos = torch.nonzero(newly, as_tuple=False).squeeze(1)
                    done_orig = local_idx[done_pos]
                    solved_out[done_orig] = True
                    iters_out[done_orig] = it
                    hard_x_out[:, done_orig] = hard_x_w[:, done_pos]
                    active[done_pos] = 0
                    if not (active != 0).any():
                        return solved_out, hard_x_out, iters_out
                if it in compact_set and (active == 0).any():
                    keep = active != 0
                    local_idx = local_idx[keep]
                    syn_w = syn_w[:, keep].contiguous()
                    llr_w = llr_w[:, keep].contiguous()
                    m_w = m_w[:, keep].contiguous()
                    if track_min:
                        m_min_w = m_min_w[:, keep].contiguous()
                    else:
                        m_min_w = m_w
                    ebuf = ebuf[:, keep].contiguous()
                    hard_x_w = hard_x_w[:, keep].contiguous()
                    b_cur = int(local_idx.numel())
                    num_tiles = triton.cdiv(b_cur, block_b)
                    rec_syn = torch.empty((self.num_checks, b_cur), dtype=torch.int32, device=self.device)
                    unsat = torch.empty((b_cur,), dtype=torch.uint8, device=self.device)
                    active = torch.ones((b_cur,), dtype=torch.uint8, device=self.device)

        rem = active != 0
        if rem.any():
            rem_pos = torch.nonzero(rem, as_tuple=False).squeeze(1)
            rem_orig = local_idx[rem_pos]
            hard_x_out[:, rem_orig] = hard_x_w[:, rem_pos]
            if m_w is not m_post:
                m_post[:, rem_orig] = m_w[:, rem_pos]
            if track_min and m_min_w is not m_min:
                m_min[:, rem_orig] = m_min_w[:, rem_pos]

        return solved_out, hard_x_out, iters_out

    @torch.no_grad()
    def decode_cohort_packed(
        self,
        syndromes_list: list[torch.Tensor],
        llr_list: list[torch.Tensor],
        *,
        max_iter: int = 8,
        check_steps: tuple[int, ...] = (1, 2, 4, 6, 8),
        leg0_gamma: float = 0.125,
        compact_after_iter: int | None = 2,
        relay_legs: int = 4,
        relay_iter: int = 10,
        gamma_lo: float = -0.24,
        gamma_hi: float = 0.66,
        relay_scale: float | None = 0.75,
        relay_seed: int = 1337,
        carry_memory: bool = True,
        relay_pack_size: int = 1024,
        stop_nconv: int = 1,
        skip_iter0: bool = False,
        track_min_llr: bool = True,
        track_min_leg0_only: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Packed multi-leg Soft-Prior Relay-BP with S-solution physical DEM weight selection.

        Tracks running minimum posterior LLR `m_min` for all unconverged shots so a unified
        linear-algebraic post-processor (`FastGpuJobsOSD`) can solve them directly in GPU
        memory without a second BP decoder.
        """
        s_target = max(1, int(stop_nconv))
        total_shots = sum(int(s.shape[0]) for s in syndromes_list)
        converged = torch.zeros(total_shots, dtype=torch.bool, device=self.device)
        pred_logical = torch.zeros((total_shots, self.num_obs), dtype=torch.bool, device=self.device)
        total_iters = torch.zeros(total_shots, dtype=torch.int32, device=self.device)
        n_conv = torch.zeros(total_shots, dtype=torch.int16, device=self.device)
        best_weight = torch.full((total_shots,), float("inf"), dtype=torch.float32, device=self.device)
        base_llr_fp16 = self.base_llr.to(torch.float16)

        def _record_solutions(dglob: torch.Tensor, hx_done: torch.Tensor, it_done: torch.Tensor) -> torch.Tensor:
            """Update best physical-weight solution; return bool mask of shots that reached stop_nconv."""
            w = self.compute_physical_weight(hx_done)
            better = w < best_weight[dglob]
            if better.any():
                b_glob = dglob[better]
                best_weight[b_glob] = w[better]
                pred_logical[b_glob] = self.compute_logical(hx_done[:, better])
            first_hit = n_conv[dglob] == 0
            if first_hit.any():
                total_iters[dglob[first_hit]] = it_done[first_hit]
            n_conv[dglob] += 1
            retired = n_conv[dglob] >= s_target
            if retired.any():
                converged[dglob[retired]] = True
            return retired

        def _empty_result() -> dict[str, torch.Tensor]:
            return {
                "converged": converged,
                "pred_logical": pred_logical,
                "total_iters": total_iters,
                "best_weight": best_weight,
                "unconv_indices": torch.zeros((0,), dtype=torch.long, device=self.device),
                "unconv_syndromes": torch.zeros((0, self.num_checks), dtype=torch.bool, device=self.device),
                "unconv_min_llr": torch.zeros((self.num_vars, 0), dtype=torch.float16, device=self.device),
                "unconv_m_post": torch.zeros((self.num_vars, 0), dtype=torch.float16, device=self.device),
            }

        # Pass 0: Global zero-syndrome pruning and optional iter-0 hard-decision check.
        rem_global_idx: list[torch.Tensor] = []
        rem_syn: list[torch.Tensor] = []
        rem_llr: list[torch.Tensor] = []

        cursor = 0
        for syn_chunk, llr_chunk in zip(syndromes_list, llr_list, strict=True):
            b = int(syn_chunk.shape[0])
            if syn_chunk.ndim != 2 or syn_chunk.shape[1] != self.num_checks:
                raise ValueError(f"Expected syndrome shape (B, {self.num_checks}), got {tuple(syn_chunk.shape)}")
            if llr_chunk.ndim != 2 or llr_chunk.shape != (self.num_vars, b):
                raise ValueError(f"Expected LLR shape ({self.num_vars}, {b}), got {tuple(llr_chunk.shape)}")
            has_syn = syn_chunk.any(dim=1)
            zero_mask = ~has_syn
            converged[cursor : cursor + b] = zero_mask
            n_conv[cursor : cursor + b] = zero_mask.to(torch.int16) * s_target
            best_weight[cursor : cursor + b] = torch.where(
                zero_mask, torch.zeros(b, dtype=torch.float32, device=self.device), best_weight[cursor : cursor + b],
            )
            active = torch.nonzero(has_syn, as_tuple=False).squeeze(1)
            if active.numel() > 0:
                s_perm = syn_chunk[active][:, self.check_perm].T.to(torch.uint8).contiguous()
                l_fp16 = llr_chunk[:, active].to(torch.float16).contiguous()
                if not skip_iter0:
                    hx0 = (l_fp16 < 0.0).to(torch.uint8)
                    act0 = torch.ones((active.numel(),), dtype=torch.uint8, device=self.device)
                    solved0 = self._check_parity(hx0, s_perm, act0)
                    keep = torch.ones((active.numel(),), dtype=torch.bool, device=self.device)
                    if solved0.any():
                        dpos = torch.nonzero(solved0, as_tuple=False).squeeze(1)
                        dglob = active[dpos] + cursor
                        retired = _record_solutions(
                            dglob, hx0[:, dpos], torch.zeros_like(dpos, dtype=torch.int32),
                        )
                        keep[dpos[retired]] = False
                    if keep.any():
                        rem_global_idx.append(active[keep] + cursor)
                        rem_syn.append(s_perm[:, keep])
                        rem_llr.append(l_fp16[:, keep])
                else:
                    rem_global_idx.append(active + cursor)
                    rem_syn.append(s_perm)
                    rem_llr.append(l_fp16)
            cursor += b

        if not rem_global_idx:
            return _empty_result()

        all_idx = torch.cat(rem_global_idx, dim=0)
        all_syn = torch.cat(rem_syn, dim=1).contiguous()
        all_llr = torch.cat(rem_llr, dim=1).contiguous()

        # Pass 1: Large packed Leg 0 (saturates all SMs with B = relay_pack_size).
        g0 = self._get_uniform_gamma(leg0_gamma) if leg0_gamma != 0.0 else None
        compact_steps = (
            (int(compact_after_iter),)
            if compact_after_iter is not None and 0 < compact_after_iter < max_iter
            else ()
        )
        n_rem = int(all_idx.numel())
        next_idx, next_syn, next_llr, next_mpost, next_mmin = [], [], [], [], []
        for start in range(0, n_rem, relay_pack_size):
            end = min(start + relay_pack_size, n_rem)
            s_p = all_syn[:, start:end].contiguous()
            l_p = all_llr[:, start:end].contiguous()
            m_p = l_p.clone()
            m_min_p = l_p.clone() if track_min_llr else None
            i_p = all_idx[start:end]
            s0, hx0, it0 = self._run_leg(
                s_p, l_p, m_p,
                m_min=m_min_p,
                max_iter=max_iter,
                check_steps=check_steps,
                compact_steps=compact_steps,
                gamma=g0,
                use_mem_init=False,
                scale=self.scale,
                offset=self.offset,
            )
            keep = torch.ones((end - start,), dtype=torch.bool, device=self.device)
            if s0.any():
                dpos = torch.nonzero(s0, as_tuple=False).squeeze(1)
                dglob = i_p[dpos]
                retired = _record_solutions(dglob, hx0[:, dpos], it0[dpos])
                keep[dpos[retired]] = False
                # For shots kept for extra verification legs (n_conv < stop_nconv), reset
                # m_post toward physical base_llr so the next leg explores lower-weight cosets.
                still_check = dpos[~retired]
                if still_check.numel() > 0:
                    m_p[:, still_check] = base_llr_fp16[:, None]
            if keep.any():
                next_idx.append(i_p[keep])
                next_syn.append(s_p[:, keep])
                next_llr.append(l_p[:, keep])
                next_mpost.append(m_p[:, keep])
                next_mmin.append((m_min_p if m_min_p is not None else m_p)[:, keep])

        if not next_idx:
            return _empty_result()

        all_idx = torch.cat(next_idx, dim=0)
        all_syn = torch.cat(next_syn, dim=1).contiguous()
        all_llr = torch.cat(next_llr, dim=1).contiguous()
        all_mpost = torch.cat(next_mpost, dim=1).contiguous()
        all_mmin = torch.cat(next_mmin, dim=1).contiguous()

        # Pass 2: Large packed Disordered Relay-BP legs.
        r_scale = self.scale if relay_scale is None else float(relay_scale)
        relay_checks = tuple(s for s in (1, 2, 4, 6, 8, 10, 12, 16, relay_iter) if s <= relay_iter)
        offset = max_iter

        for leg in range(1, relay_legs + 1):
            n_rem = int(all_idx.numel())
            if n_rem == 0:
                break
            gamma = self._get_gamma(leg, gamma_lo, gamma_hi, relay_seed)
            next_idx, next_syn, next_llr, next_mpost, next_mmin = [], [], [], [], []
            for start in range(0, n_rem, relay_pack_size):
                end = min(start + relay_pack_size, n_rem)
                s_p = all_syn[:, start:end].contiguous()
                l_p = all_llr[:, start:end].contiguous()
                m_p = all_mpost[:, start:end].contiguous() if carry_memory else l_p.clone()
                m_min_p = all_mmin[:, start:end].contiguous() if (track_min_llr and not track_min_leg0_only) else None
                i_p = all_idx[start:end]
                sr, hxr, itr = self._run_leg(
                    s_p, l_p, m_p,
                    m_min=m_min_p,
                    max_iter=relay_iter,
                    check_steps=relay_checks,
                    gamma=gamma,
                    use_mem_init=carry_memory,
                    scale=r_scale,
                    offset=self.offset,
                )
                keep = torch.ones((end - start,), dtype=torch.bool, device=self.device)
                if sr.any():
                    dpos = torch.nonzero(sr, as_tuple=False).squeeze(1)
                    dglob = i_p[dpos]
                    retired = _record_solutions(dglob, hxr[:, dpos], offset + itr[dpos])
                    keep[dpos[retired]] = False
                    still_check = dpos[~retired]
                    if still_check.numel() > 0:
                        m_p[:, still_check] = base_llr_fp16[:, None]
                if keep.any():
                    next_idx.append(i_p[keep])
                    next_syn.append(s_p[:, keep])
                    next_llr.append(l_p[:, keep])
                    next_mpost.append(m_p[:, keep])
                    next_mmin.append((m_min_p if m_min_p is not None else all_mmin[:, start:end])[:, keep])
            offset += relay_iter
            if not next_idx:
                all_idx = all_idx[:0]
                all_syn = all_syn[:, :0]
                all_llr = all_llr[:, :0]
                all_mpost = all_mpost[:, :0]
                all_mmin = all_mmin[:, :0]
                break
            all_idx = torch.cat(next_idx, dim=0)
            all_syn = torch.cat(next_syn, dim=1).contiguous()
            all_llr = torch.cat(next_llr, dim=1).contiguous()
            all_mpost = torch.cat(next_mpost, dim=1).contiguous()
            all_mmin = torch.cat(next_mmin, dim=1).contiguous()

        # Any shot that found at least 1 valid solution (even if < stop_nconv) is converged!
        if all_idx.numel() > 0:
            has_any = n_conv[all_idx] > 0
            if has_any.any():
                converged[all_idx[has_any]] = True
                still_unconv = ~has_any
                all_idx = all_idx[still_unconv]
                all_syn = all_syn[:, still_unconv]
                all_mpost = all_mpost[:, still_unconv]
                all_mmin = all_mmin[:, still_unconv]

        if all_idx.numel() > 0:
            total_iters[all_idx] = offset
            unconv_syndromes = all_syn[self.inv_check_perm].T.bool().contiguous()
            unconv_min_llr = all_mmin.contiguous()
            unconv_m_post = all_mpost.contiguous()
        else:
            unconv_syndromes = torch.zeros((0, self.num_checks), dtype=torch.bool, device=self.device)
            unconv_min_llr = torch.zeros((self.num_vars, 0), dtype=torch.float16, device=self.device)
            unconv_m_post = torch.zeros((self.num_vars, 0), dtype=torch.float16, device=self.device)

        return {
            "converged": converged,
            "pred_logical": pred_logical,
            "total_iters": total_iters,
            "best_weight": best_weight,
            "unconv_indices": all_idx,
            "unconv_syndromes": unconv_syndromes,
            "unconv_min_llr": unconv_min_llr,
            "unconv_m_post": unconv_m_post,
        }
