"""Soft-prior LLR handoff, empirical residual DEM reweighting, and GPU Soft-Prior BP.

Supports both the complete-class atomic pipeline and the v5 compact-anchor
(spatial/temporal four-head) pipeline without changing the Stim DEM contract.
"""

from dataclasses import dataclass

import numpy as np
import torch

from training_data.planar_488.bp_cleanup import FaultMatrices
from training_data.planar_488.channels import TargetChannel
from training_data.planar_488.cleanup_decoder import CleanupPredictions
from training_data.planar_488.evaluation import face_effects_to_detectors, spatial_logical_effect
from training_data.planar_488.policy import CHANNEL_GROUPS
from training_data.planar_488.targets import defined_spatial_targets, defined_temporal_targets
from training_data.planar_488.targets import face_syndromes, frame_differences
from training_data.planar_488.tensors import decode_corrections


def _dem_effect_lookup(matrices: FaultMatrices) -> dict[tuple[tuple[int, ...], tuple[int, ...]], int]:
    """Index Stim DEM columns by their exact (detector indices, logical indices) effect."""
    detectors = matrices.detectors.tocsc()
    logical = matrices.logical.tocsc()
    lookup = {}
    for column in range(detectors.shape[1]):
        det_ids = tuple(sorted(detectors.indices[detectors.indptr[column] : detectors.indptr[column + 1]].tolist()))
        log_ids = tuple(sorted(logical.indices[logical.indptr[column] : logical.indptr[column + 1]].tolist()))
        lookup[(det_ids, log_ids)] = column
    return lookup


def atomic_class_to_dem_columns(case, matrices: FaultMatrices) -> np.ndarray:
    """Map each valid atomic class index to its exact Stim DEM column (-1 if absent)."""
    lookup = _dem_effect_lookup(matrices)
    detector_count = case.targets.detector_count
    logical_count = case.targets.logical_count
    mapping = np.full(len(case.valid_class_indices), -1, dtype=np.int64)
    for position, class_index in enumerate(case.valid_class_indices):
        bits = np.unpackbits(
            case.targets.packed_effects[class_index],
            count=detector_count + logical_count,
            bitorder="little",
        )
        det_ids = tuple(np.flatnonzero(bits[:detector_count]).tolist())
        log_ids = tuple(np.flatnonzero(bits[detector_count:]).tolist())
        column = lookup.get((det_ids, log_ids))
        if column is not None:
            mapping[position] = column
    return mapping


@dataclass(frozen=True)
class V5DemHeadMap:
    """Mapping from active v5 four-head coordinates to Stim DEM columns."""

    head_positions: np.ndarray
    dem_columns: np.ndarray
    groups: tuple[str, ...]


def v5_heads_to_dem_columns(case, matrices: FaultMatrices) -> V5DemHeadMap:
    """Map active v5 spatial and temporal target sites to matching Stim DEM columns."""
    lookup = _dem_effect_lookup(matrices)
    boundaries = case.rounds + 1
    height, width = case.layout.shape
    mask = np.zeros((len(TargetChannel), boundaries, height, width), dtype=bool)
    spatial_defined = defined_spatial_targets(case.basis, boundaries)
    face_present = np.zeros((boundaries, 2, case.code.face_count), dtype=bool)
    for descriptor in case.descriptors:
        if descriptor["kind"] == "face":
            axis = 0 if descriptor["basis"] == "X" else 1
            face_present[descriptor["round"], axis, descriptor["face"]] = True
    temporal_defined = defined_temporal_targets(face_present)
    for row, column in case.layout.data_sites:
        mask[TargetChannel.Z_ERROR_DIFFERENCE, :, row, column] = spatial_defined[:, 1]
        mask[TargetChannel.X_ERROR_DIFFERENCE, :, row, column] = spatial_defined[:, 0]
    for face_index, (row, column) in enumerate(case.layout.face_sites):
        mask[TargetChannel.X_TEMPORAL_RESIDUAL, :, row, column] = temporal_defined[:, 0, face_index]
        mask[TargetChannel.Z_TEMPORAL_RESIDUAL, :, row, column] = temporal_defined[:, 1, face_index]

    active_positions = np.argwhere(mask)
    if len(active_positions) == 0:
        return V5DemHeadMap(
            head_positions=np.zeros((0, 4), dtype=np.int64),
            dem_columns=np.zeros(0, dtype=np.int64),
            groups=(),
        )

    one_hot = np.zeros((len(active_positions), *mask.shape), dtype=bool)
    for index, (ch, boundary, row, col) in enumerate(active_positions):
        one_hot[index, ch, boundary, row, col] = True
    spatial, temporal = decode_corrections(case.layout, one_hot)
    face_effects = face_syndromes(spatial, case.code.checks) ^ frame_differences(temporal)
    det_effects = face_effects_to_detectors(case.descriptors, face_effects)
    log_effects = spatial_logical_effect(case.code, case.basis, spatial)

    matched_positions = []
    matched_columns = []
    matched_groups = []
    for index, position in enumerate(active_positions):
        det_ids = tuple(np.flatnonzero(det_effects[index]).tolist())
        log_ids = tuple(np.flatnonzero(log_effects[index]).tolist())
        column = lookup.get((det_ids, log_ids))
        if column is not None:
            matched_positions.append(position)
            matched_columns.append(column)
            matched_groups.append(CHANNEL_GROUPS[TargetChannel(int(position[0]))])
    return V5DemHeadMap(
        head_positions=np.asarray(matched_positions, dtype=np.int64).reshape(-1, 4),
        dem_columns=np.asarray(matched_columns, dtype=np.int64),
        groups=tuple(matched_groups),
    )


def probabilities_to_llr(probabilities, *, eps: float = 1e-6):
    """Convert error probabilities p to log-likelihood ratios log((1 - p) / p)."""
    if isinstance(probabilities, torch.Tensor):
        clamped = probabilities.clamp(eps, 1.0 - eps)
        return torch.log((1.0 - clamped) / clamped)
    clamped = np.clip(probabilities, eps, 1.0 - eps)
    return np.log((1.0 - clamped) / clamped)


def llr_to_probabilities(llr, *, eps: float = 1e-7):
    """Convert log-likelihood ratios log((1 - p) / p) back to bounded error probabilities."""
    if isinstance(llr, torch.Tensor):
        return torch.sigmoid(-llr).clamp(eps, 1.0 - eps)
    clipped = np.clip(-llr, -30.0, 30.0)
    return np.clip(1.0 / (1.0 + np.exp(-clipped)), eps, 1.0 - eps)


def blend_dem_llrs(base_llr, cnn_llr, *, alpha: float = 1.0, train_llr=None):
    """Blend DEM prior LLRs with Bayes prior-shifted CNN posterior LLRs."""
    adjusted = cnn_llr if train_llr is None else cnn_llr + (base_llr - train_llr)
    return (1.0 - alpha) * base_llr + alpha * adjusted


def fit_residual_dem_rates(
    base_probabilities: np.ndarray,
    residual_true_faults: np.ndarray,
    *,
    groups=None,
    prior_weight: float = 200.0,
) -> np.ndarray:
    """Estimate residual DEM error_rate_vec with pooled or grouped Empirical-Bayes shrinkage.

    groups="global" scales the original DEM by one global residual-rate ratio,
    avoiding small-sample per-column variance. Passing an integer group array
    pools counts within each group; groups=None shrinks each column directly.
    """
    base = np.asarray(base_probabilities, dtype=np.float64)
    faults = np.asarray(residual_true_faults, dtype=bool)
    shot_count = len(faults)
    if shot_count == 0:
        return base.copy()
    counts = faults.sum(axis=0).astype(np.float64)
    if groups == "global":
        expected = float(base.sum()) * shot_count
        prior_mass = float(base.sum()) * prior_weight
        scale = (float(counts.sum()) + prior_mass) / max(1e-12, expected + prior_mass)
        return np.clip(base * scale, 1e-7, 0.499)
    if groups is not None:
        group_ids = np.asarray(groups, dtype=np.int64)
        updated = base.copy()
        for gid in np.unique(group_ids):
            mask = group_ids == gid
            expected = float(base[mask].sum()) * shot_count
            prior_mass = float(base[mask].sum()) * prior_weight
            scale = (float(counts[mask].sum()) + prior_mass) / max(1e-12, expected + prior_mass)
            updated[mask] = base[mask] * scale
        return np.clip(updated, 1e-7, 0.499)
    estimated = (counts + prior_weight * base) / (shot_count + prior_weight)
    return np.clip(estimated, 1e-7, 0.499)


def decode_bplsd_soft_priors(
    cleanup,
    syndromes: np.ndarray,
    channel_probs: np.ndarray,
    *,
    complete_mask: np.ndarray | None = None,
    complete_logical: np.ndarray | None = None,
) -> tuple[CleanupPredictions, dict]:
    """Decode shots with per-shot soft channel probabilities via BpLsdDecoder.update_channel_probs."""
    syndromes_u8 = np.asarray(syndromes, dtype=np.uint8)
    probs = np.asarray(channel_probs, dtype=np.float64)
    shot_count = len(syndromes_u8)
    logical = np.zeros((shot_count, cleanup.dem.num_observables), dtype=bool)
    unreliable = np.zeros(shot_count, dtype=bool)
    converged = 0
    total_iterations = 0
    active_shots = 0
    detectors_matrix = cleanup.matrices.detectors
    logical_matrix = cleanup.matrices.logical

    for index in range(shot_count):
        if complete_mask is not None and complete_mask[index]:
            logical[index] = complete_logical[index]
            converged += 1
            continue
        syndrome = syndromes_u8[index]
        if not syndrome.any():
            converged += 1
            continue
        if cleanup.decoder is None:
            unreliable[index] = True
            continue
        active_shots += 1
        cleanup.decoder.update_channel_probs(probs[index])
        estimated = cleanup.decoder.decode(syndrome)
        if cleanup.decoder.converge:
            converged += 1
        total_iterations += int(cleanup.decoder.iter)
        reconstructed = (detectors_matrix @ estimated) % 2
        valid = np.array_equal(reconstructed, syndrome)
        logical[index] = ((logical_matrix @ estimated) % 2).astype(bool)
        unreliable[index] = not valid

    if cleanup.decoder is not None:
        cleanup.decoder.update_channel_probs(cleanup.matrices.probabilities.tolist())

    diagnostics = {
        "shots": shot_count,
        "active_shots": active_shots,
        "converged": converged,
        "convergence_fraction": converged / max(1, shot_count),
        "mean_iterations_active": total_iterations / max(1, active_shots),
    }
    return CleanupPredictions(logical=logical, unreliable=unreliable), diagnostics


class GpuSoftPriorBP:
    """Vectorized PyTorch Normalized Min-Sum BP with per-shot variable LLRs and early exit."""

    def __init__(
        self,
        matrices: FaultMatrices,
        device,
        *,
        scale: float = 0.625,
        damping: float = 0.2,
        clip: float = 25.0,
        dtype: torch.dtype = torch.float32,
    ):
        self.device = torch.device(device)
        self.scale = float(scale)
        self.damping = float(damping)
        self.clip = float(clip)
        self.dtype = dtype
        detectors_coo = matrices.detectors.tocoo()
        logical_coo = matrices.logical.tocoo()
        self.num_checks = detectors_coo.shape[0]
        self.num_vars = detectors_coo.shape[1]
        self.num_obs = logical_coo.shape[0]
        self.edge_check = torch.as_tensor(detectors_coo.row.astype(np.int64), device=self.device)
        self.edge_var = torch.as_tensor(detectors_coo.col.astype(np.int64), device=self.device)
        self.log_obs = torch.as_tensor(logical_coo.row.astype(np.int64), device=self.device)
        self.log_var = torch.as_tensor(logical_coo.col.astype(np.int64), device=self.device)
        base_llr = probabilities_to_llr(matrices.probabilities, eps=1e-7)
        self.base_llr = torch.as_tensor(base_llr, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def decode_batch(
        self,
        syndromes: torch.Tensor,
        llr_init: torch.Tensor,
        *,
        max_iter: int = 20,
        check_interval: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run batched Soft-Prior Normalized Min-Sum BP.

        Args:
            syndromes: (B, M) bool tensor on self.device.
            llr_init: (N, B) float tensor of variable LLRs log((1-p)/p).
            max_iter: Maximum flooding BP iterations.
            check_interval: Check parity convergence and prune every k iterations.

        Returns:
            (converged (B,) bool, pred_logical (B, K) bool, iters_used (B,) int32).
        """
        batch_size = syndromes.shape[0]
        checks = self.num_checks
        variables = self.num_vars
        observables = self.num_obs
        device = self.device
        msg_dtype = self.dtype
        large_val = 1e4 if msg_dtype == torch.float16 else 1e9

        converged = torch.zeros(batch_size, dtype=torch.bool, device=device)
        pred_logical = torch.zeros((batch_size, observables), dtype=torch.bool, device=device)
        iters_used = torch.full((batch_size,), max_iter, dtype=torch.int32, device=device)

        has_syndrome = syndromes.any(dim=1)
        converged[~has_syndrome] = True
        iters_used[~has_syndrome] = 0
        active = torch.nonzero(has_syndrome, as_tuple=False).squeeze(1)
        if active.numel() == 0:
            return converged, pred_logical, iters_used

        syn_mb = syndromes[active].T.to(torch.int32).contiguous()
        llr_nb = llr_init[:, active].to(msg_dtype).contiguous()
        ec = self.edge_check
        ev = self.edge_var

        def _commit_solved(hard_x, iteration):
            nonlocal active, syn_mb, llr_nb
            rec = torch.zeros((checks, active.numel()), dtype=torch.int32, device=device)
            rec.index_add_(0, ec, hard_x[ev])
            ok = ((rec & 1) == syn_mb).all(dim=0)
            if not ok.any():
                return ok
            done_pos = torch.nonzero(ok, as_tuple=False).squeeze(1)
            done_orig = active[done_pos]
            converged[done_orig] = True
            iters_used[done_orig] = iteration
            if self.log_var.numel():
                x_done = hard_x[:, done_pos]
                log_acc = torch.zeros((observables, done_pos.numel()), dtype=torch.int32, device=device)
                log_acc.index_add_(0, self.log_obs, x_done[self.log_var])
                pred_logical[done_orig] = (log_acc & 1).T.bool()
            return ok

        ok0 = _commit_solved((llr_nb < 0).to(torch.int32), 0)
        if ok0.any():
            keep = ~ok0
            if not keep.any():
                return converged, pred_logical, iters_used
            active = active[keep]
            syn_mb = syn_mb[:, keep].contiguous()
            llr_nb = llr_nb[:, keep].contiguous()

        v2c = llr_nb[ev].clamp(-self.clip, self.clip)
        c2v = torch.zeros_like(v2c)

        for iteration in range(1, max_iter + 1):
            active_count = active.numel()
            ec_exp = ec.unsqueeze(1).expand(-1, active_count)

            is_neg = v2c < 0
            neg_cnt = torch.zeros((checks, active_count), dtype=torch.int32, device=device)
            neg_cnt.index_add_(0, ec, is_neg.to(torch.int32))
            out_neg = ((neg_cnt + syn_mb) & 1)[ec].bool() ^ is_neg

            abs_v = v2c.abs()
            inf_buf = torch.full((checks, active_count), large_val, dtype=msg_dtype, device=device)
            min1 = inf_buf.scatter_reduce(0, ec_exp, abs_v, reduce="amin", include_self=True)
            is_min1 = abs_v == min1[ec]
            min1_cnt = torch.zeros((checks, active_count), dtype=torch.int32, device=device)
            min1_cnt.index_add_(0, ec, is_min1.to(torch.int32))
            masked_abs = torch.where(is_min1, torch.tensor(large_val, dtype=msg_dtype, device=device), abs_v)
            min2 = inf_buf.scatter_reduce(0, ec_exp, masked_abs, reduce="amin", include_self=True)

            use_min2 = is_min1 & (min1_cnt[ec] == 1)
            mag = torch.where(use_min2, min2[ec], min1[ec]) * self.scale
            c2v_new = torch.where(out_neg, -mag, mag)
            if self.damping > 0.0 and iteration > 1:
                c2v = (1.0 - self.damping) * c2v_new + self.damping * c2v
            else:
                c2v = c2v_new

            sum_c2v = torch.zeros((variables, active_count), dtype=msg_dtype, device=device)
            sum_c2v.index_add_(0, ev, c2v)
            post = llr_nb + sum_c2v

            if iteration % check_interval == 0 or iteration == max_iter:
                ok = _commit_solved((post < 0).to(torch.int32), iteration)
                if ok.any():
                    keep = ~ok
                    if not keep.any():
                        break
                    active = active[keep]
                    syn_mb = syn_mb[:, keep].contiguous()
                    llr_nb = llr_nb[:, keep].contiguous()
                    post = post[:, keep].contiguous()
                    c2v = c2v[:, keep].contiguous()

            v2c = (post[ev] - c2v).clamp(-self.clip, self.clip)

        return converged, pred_logical, iters_used
