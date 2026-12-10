"""Unit tests for the fused INT8 Triton Soft-Prior Relay-BP decoder."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse
import torch

from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.bp_cleanup import FaultMatrices, fault_matrices
from training_data.planar_488.soft_handoff import probabilities_to_llr
from training_data.planar_488.triton_bp import TritonSoftPriorRelayBP


def _reference_min_sum_leg0(
    H_dense: np.ndarray,
    syn: np.ndarray,
    llr: np.ndarray,
    *,
    max_iter: int = 8,
    scale: float = 0.625,
    gamma: float = 0.0,
) -> tuple[bool, np.ndarray]:
    """Simple exact FP64 normalized min-sum reference on a single shot."""
    m, n = H_dense.shape
    c2v = np.zeros((m, n), dtype=np.float64)
    v2c = np.zeros((m, n), dtype=np.float64)
    for j in range(n):
        for i in np.flatnonzero(H_dense[:, j]):
            v2c[i, j] = llr[j]
    m_post = llr.astype(np.float64).copy()
    for _ in range(max_iter):
        for i in range(m):
            nbrs = np.flatnonzero(H_dense[i])
            sign_syn = -1.0 if syn[i] else 1.0
            for j in nbrs:
                others = [k for k in nbrs if k != j]
                if not others:
                    c2v[i, j] = sign_syn * 15.0
                else:
                    vals = np.array([v2c[i, k] for k in others])
                    sgn = sign_syn * np.prod(np.where(vals < 0, -1.0, 1.0))
                    c2v[i, j] = sgn * scale * np.min(np.abs(vals))
        hard = np.zeros(n, dtype=np.uint8)
        for j in range(n):
            nbrs = np.flatnonzero(H_dense[:, j])
            total_c2v = sum(c2v[i, j] for i in nbrs)
            m_post[j] = (1.0 - gamma) * llr[j] + gamma * m_post[j] + total_c2v
            hard[j] = 1 if m_post[j] < 0.0 else 0
            for i in nbrs:
                v2c[i, j] = m_post[j] - c2v[i, j]
        if np.array_equal((H_dense @ hard) % 2, syn.astype(np.uint8)):
            return True, hard
    return False, hard


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton BP unit tests")
class TritonSoftPriorBPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        cls.case = build_atomic_training_cases(3, 2, 0.003, embedding=ATOMIC_COLORED_EMBEDDING)[0]
        cls.dem = cls.case.physical_case.circuit.detector_error_model(
            decompose_errors=False, approximate_disjoint_errors=True,
        )
        cls.matrices = fault_matrices(cls.dem)
        cls.H_dense = cls.matrices.detectors.toarray().astype(np.uint8)
        cls.L_dense = cls.matrices.logical.toarray().astype(np.uint8)

    def test_leg0_min_sum_and_sum_product_solve_nontrivial_faults_and_match_reference(self):
        """Force iter > 0 message passing (all priors positive) and compare against FP64 reference."""
        rng = np.random.default_rng(1234)
        n_shots = 32
        n_vars = self.H_dense.shape[1]
        syndromes = np.zeros((n_shots, self.H_dense.shape[0]), dtype=bool)
        expected_log = np.zeros((n_shots, self.L_dense.shape[0]), dtype=bool)
        llrs = np.broadcast_to(
            probabilities_to_llr(self.matrices.probabilities)[:, None], (n_vars, n_shots),
        ).astype(np.float32).copy()

        # Shot 0: zero syndrome. Shots 1..31: single/double faults with positive softened priors.
        for s in range(1, n_shots):
            col = int(rng.integers(0, n_vars))
            syndromes[s] = self.H_dense[:, col].astype(bool)
            expected_log[s] = self.L_dense[:, col].astype(bool)
            # Soft positive LLR (p=0.40 -> LLR=+0.405 > 0) so iter-0 predicts 0 and BP must iterate.
            llrs[col, s] = 0.405

        syn_t = torch.as_tensor(syndromes, dtype=torch.bool, device=self.device)
        llr_t = torch.as_tensor(llrs, dtype=torch.float32, device=self.device)

        for method in ("min_sum", "sum_product"):
            bp = TritonSoftPriorRelayBP(
                self.matrices, device=self.device, bp_method=method,
                scale=0.625, q_scale=4.0, post_clip=32.0,
            )
            out = bp.decode_cohort_packed(
                [syn_t], [llr_t],
                max_iter=10, check_steps=(1, 2, 4, 6, 8, 10),
                leg0_gamma=0.0, compact_after_iter=None, relay_legs=0,
            )
            self.assertTrue(bool(out["converged"].all().item()), f"{method} failed to converge")
            self.assertEqual(int(out["unconv_indices"].numel()), 0)
            np.testing.assert_array_equal(out["pred_logical"].cpu().numpy(), expected_log)
            # Shot 0 converged at iter 0; non-zero shots needed iter >= 1
            self.assertEqual(int(out["total_iters"][0].item()), 0)
            self.assertTrue(bool((out["total_iters"][1:] >= 1).all().item()))

        # Spot-check against reference FP64 Min-Sum on first 6 non-zero shots
        for s in range(1, 7):
            ok, hard = _reference_min_sum_leg0(self.H_dense, syndromes[s], llrs[:, s], max_iter=10, scale=0.625)
            self.assertTrue(ok)
            np.testing.assert_array_equal((self.L_dense @ hard) % 2, expected_log[s].astype(np.uint8))

    def test_active_shot_compaction_matches_uncompacted_leg0(self):
        """Compacting converged shots mid-leg must preserve exact convergence, logicals, and m_min."""
        rng = np.random.default_rng(77)
        n_shots = 64
        p = self.matrices.probabilities
        # High noise so some shots converge early (iter 1-2) and some remain unconverged past iter 2.
        faults = rng.random((n_shots, len(p))) < np.clip(p * 12.0, 0.0, 0.25)
        syndromes = ((faults.astype(np.uint8) @ self.H_dense.T) % 2).astype(bool)
        llrs = np.broadcast_to(
            probabilities_to_llr(p)[:, None], (len(p), n_shots),
        ).astype(np.float32).copy()

        syn_t = torch.as_tensor(syndromes, dtype=torch.bool, device=self.device)
        llr_t = torch.as_tensor(llrs, dtype=torch.float32, device=self.device)
        bp = TritonSoftPriorRelayBP(self.matrices, device=self.device, bp_method="min_sum", scale=0.625, q_scale=4.0)

        out_no_comp = bp.decode_cohort_packed(
            [syn_t], [llr_t], max_iter=10, check_steps=(1, 2, 4, 6, 8, 10),
            leg0_gamma=0.125, compact_after_iter=None, relay_legs=0,
        )
        out_comp = bp.decode_cohort_packed(
            [syn_t], [llr_t], max_iter=10, check_steps=(1, 2, 4, 6, 8, 10),
            leg0_gamma=0.125, compact_after_iter=2, relay_legs=0,
        )
        torch.testing.assert_close(out_comp["converged"], out_no_comp["converged"])
        torch.testing.assert_close(out_comp["pred_logical"], out_no_comp["pred_logical"])
        torch.testing.assert_close(out_comp["unconv_indices"], out_no_comp["unconv_indices"])
        if out_comp["unconv_indices"].numel() > 0:
            torch.testing.assert_close(out_comp["unconv_min_llr"], out_no_comp["unconv_min_llr"])

    def test_unsolvable_syndrome_stays_unconverged_and_relay_track_min_leg0_only(self):
        """A syndrome outside the column space of H must never falsely converge; verify track_min_leg0_only."""
        # Construct a 3-check, 3-variable repetition-like ring H where every column has even weight 2:
        #   c0 = v0 ^ v1, c1 = v1 ^ v2, c2 = v2 ^ v0.
        # Any odd-weight syndrome (e.g. [1, 0, 0]) is mathematically unsolvable (outside im(H)).
        H_ring = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.uint8)
        L_ring = np.array([[1, 0, 0]], dtype=np.uint8)
        mats = FaultMatrices(
            detectors=sparse.csr_matrix(H_ring),
            logical=sparse.csr_matrix(L_ring),
            probabilities=np.array([0.05, 0.05, 0.05], dtype=np.float64),
        )
        bp = TritonSoftPriorRelayBP(mats, device=self.device, bp_method="min_sum", scale=0.625, q_scale=4.0)
        # Shot 0: solvable (v0=1 -> syn=[1,0,1]); Shot 1: unsolvable (syn=[1,0,0])
        syn = torch.tensor([[1, 0, 1], [1, 0, 0]], dtype=torch.bool, device=self.device)
        llr = torch.tensor([[0.5, 2.0], [3.0, 2.0], [3.0, 2.0]], dtype=torch.float32, device=self.device)

        out_leg0_only = bp.decode_cohort_packed(
            [syn], [llr], max_iter=6, check_steps=(1, 2, 4, 6),
            relay_legs=0, track_min_llr=True, track_min_leg0_only=True,
        )
        out_relay_leg0_track = bp.decode_cohort_packed(
            [syn], [llr], max_iter=6, check_steps=(1, 2, 4, 6),
            relay_legs=4, relay_iter=6, track_min_llr=True, track_min_leg0_only=True,
        )
        out_relay_all_track = bp.decode_cohort_packed(
            [syn], [llr], max_iter=6, check_steps=(1, 2, 4, 6),
            relay_legs=4, relay_iter=6, track_min_llr=True, track_min_leg0_only=False,
        )

        # Shot 0 converges with logical [1]; Shot 1 MUST stay unconverged in every mode
        for out in (out_leg0_only, out_relay_leg0_track, out_relay_all_track):
            self.assertEqual(out["converged"].cpu().tolist(), [True, False])
            self.assertEqual(out["pred_logical"][0].cpu().tolist(), [True])
            self.assertEqual(out["unconv_indices"].cpu().tolist(), [1])
            self.assertEqual(out["unconv_syndromes"][0].cpu().tolist(), [True, False, False])

        # With track_min_leg0_only=True, Relay legs MUST NOT modify unconv_min_llr from Leg 0
        torch.testing.assert_close(out_relay_leg0_track["unconv_min_llr"], out_leg0_only["unconv_min_llr"])
        # With track_min_leg0_only=False, Relay legs can only decrease or equal the running minimum
        self.assertTrue(bool((out_relay_all_track["unconv_min_llr"] <= out_leg0_only["unconv_min_llr"] + 1e-3).all()))

    def test_relay_legs_stop_nconv_and_chunked_packing_invariance(self):
        """Multi-chunk packing and stop_nconv > 1 physical DEM weight selection behave deterministically."""
        rng = np.random.default_rng(999)
        n_shots = 48
        p = self.matrices.probabilities
        faults = rng.random((n_shots, len(p))) < np.clip(p * 8.0, 0.0, 0.2)
        syndromes = ((faults.astype(np.uint8) @ self.H_dense.T) % 2).astype(bool)
        llrs = np.broadcast_to(
            probabilities_to_llr(p)[:, None], (len(p), n_shots),
        ).astype(np.float32).copy()

        syn_t = torch.as_tensor(syndromes, dtype=torch.bool, device=self.device)
        llr_t = torch.as_tensor(llrs, dtype=torch.float32, device=self.device)
        bp = TritonSoftPriorRelayBP(self.matrices, device=self.device, bp_method="min_sum", scale=0.625, q_scale=4.0)

        out_one = bp.decode_cohort_packed(
            [syn_t], [llr_t], max_iter=8, check_steps=(1, 2, 4, 8),
            relay_legs=4, relay_iter=6, stop_nconv=2,
        )
        out_split = bp.decode_cohort_packed(
            [syn_t[:17], syn_t[17:33], syn_t[33:]],
            [llr_t[:, :17], llr_t[:, 17:33], llr_t[:, 33:]],
            max_iter=8, check_steps=(1, 2, 4, 8),
            relay_legs=4, relay_iter=6, stop_nconv=2,
        )
        torch.testing.assert_close(out_split["converged"], out_one["converged"])
        torch.testing.assert_close(out_split["pred_logical"], out_one["pred_logical"])
        torch.testing.assert_close(out_split["best_weight"], out_one["best_weight"])
        torch.testing.assert_close(out_split["unconv_indices"], out_one["unconv_indices"])

    def test_shape_mismatch_raises_clean_value_error(self):
        bp = TritonSoftPriorRelayBP(self.matrices, device=self.device)
        syn = torch.zeros((4, self.H_dense.shape[0]), dtype=torch.bool, device=self.device)
        bad_llr = torch.zeros((4, self.H_dense.shape[1]), dtype=torch.float32, device=self.device)
        with self.assertRaises(ValueError):
            bp.decode_cohort_packed([syn], [bad_llr])


if __name__ == "__main__":
    unittest.main()
