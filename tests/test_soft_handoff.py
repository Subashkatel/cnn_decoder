"""Contracts for soft-prior LLR handoff, residual DEM reweighting, and batched Min-Sum BP."""

import unittest

import numpy as np
import torch

from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.bp_cleanup import BpLsdCleanup, fault_matrices
from training_data.planar_488.channels import TargetChannel
from training_data.planar_488.fast_osd import FastGpuJobsOSD
from training_data.planar_488.soft_handoff import (
    atomic_class_to_dem_columns,
    blend_dem_llrs,
    decode_bplsd_soft_priors,
    fit_residual_dem_rates,
    llr_to_probabilities,
    probabilities_to_llr,
    v5_heads_to_dem_columns,
)
from training_data.planar_488.unified_decoder import UnifiedDecoderConfig, UnifiedSoftPriorDecoder


class SoftHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_atomic_training_cases(3, 2, .003, embedding=ATOMIC_COLORED_EMBEDDING)
        cls.case = cls.cases[0]
        cls.circuit = cls.case.physical_case.circuit
        cls.dem = cls.circuit.detector_error_model(approximate_disjoint_errors=True)
        cls.matrices = fault_matrices(cls.dem)

    def test_atomic_classes_map_one_to_one_onto_dem_columns(self):
        mapping = atomic_class_to_dem_columns(self.case, self.matrices)
        self.assertTrue(np.all(mapping >= 0))
        self.assertEqual(len(set(mapping.tolist())), self.matrices.detectors.shape[1])

    def test_v5_heads_map_to_valid_dem_columns_with_spatial_and_temporal_groups(self):
        head_map = v5_heads_to_dem_columns(self.case.physical_case, self.matrices)
        self.assertGreater(len(head_map.dem_columns), 0)
        self.assertIn("spatial", head_map.groups)
        self.assertIn("temporal", head_map.groups)
        channels = set(head_map.head_positions[:, 0].tolist())
        self.assertIn(int(TargetChannel.X_TEMPORAL_RESIDUAL), channels)
        self.assertIn(int(TargetChannel.Z_TEMPORAL_RESIDUAL), channels)
        self.assertIn(int(TargetChannel.X_ERROR_DIFFERENCE), channels)
        self.assertIn(int(TargetChannel.Z_ERROR_DIFFERENCE), channels)
        self.assertTrue(np.all(head_map.dem_columns >= 0))
        self.assertTrue(np.all(head_map.dem_columns < self.matrices.detectors.shape[1]))

    def test_bayes_prior_shift_and_llr_round_trip(self):
        p_eval = np.array([.001, .01])
        p_train = np.array([.003, .03])
        p_cnn = np.array([.5, .2])
        base_llr = probabilities_to_llr(p_eval)
        train_llr = probabilities_to_llr(p_train)
        cnn_llr = probabilities_to_llr(p_cnn)
        shifted = blend_dem_llrs(base_llr, cnn_llr, alpha=1.0, train_llr=train_llr)
        expected = cnn_llr + (base_llr - train_llr)
        np.testing.assert_allclose(shifted, expected, rtol=1e-12)
        np.testing.assert_allclose(llr_to_probabilities(base_llr), p_eval, rtol=1e-6)

    def test_empirical_residual_dem_reweighting_supports_global_and_grouped_shrinkage(self):
        base = np.array([.01, .02, .01, .02])
        faults = np.zeros((100, 4), dtype=bool)
        faults[:10, 0] = True
        global_rates = fit_residual_dem_rates(base, faults, groups="global", prior_weight=0.0)
        np.testing.assert_allclose(global_rates / base, global_rates[0] / base[0], rtol=1e-12)
        grouped_rates = fit_residual_dem_rates(base, faults, groups=[0, 0, 1, 1], prior_weight=10.0)
        self.assertGreater(grouped_rates[0] / base[0], grouped_rates[2] / base[2])

    def test_soft_prior_bplsd_and_gpu_min_sum_bp_solve_single_dem_faults(self):
        cleanup = BpLsdCleanup(self.circuit)
        H = self.matrices.detectors.tocsc()
        L = self.matrices.logical.tocsc()
        cols = [0, min(5, H.shape[1] - 1), min(12, H.shape[1] - 1)]
        syndromes = np.zeros((len(cols), H.shape[0]), dtype=bool)
        expected_logical = np.zeros((len(cols), L.shape[0]), dtype=bool)
        probs = np.broadcast_to(self.matrices.probabilities, (len(cols), H.shape[1])).copy()
        for row, col in enumerate(cols):
            syndromes[row] = H[:, col].toarray().ravel().astype(bool)
            expected_logical[row] = L[:, col].toarray().ravel().astype(bool)
            probs[row, col] = 0.99

        bplsd_pred, diag = decode_bplsd_soft_priors(cleanup, syndromes, probs)
        self.assertFalse(bplsd_pred.unreliable.any())
        np.testing.assert_array_equal(bplsd_pred.logical, expected_logical)
        self.assertEqual(diag["converged"], len(cols))

        osd = FastGpuJobsOSD(self.matrices, device="cpu")
        llr = torch.as_tensor(probabilities_to_llr(probs).T, dtype=torch.float32)
        res = osd.decode_from_llrs(torch.as_tensor(syndromes), llr, draws=1, cs_order=32)
        self.assertTrue(bool(res["solved"].all()))
        np.testing.assert_array_equal(res["pred_logical"].numpy(), expected_logical)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU soft-prior BP")
    def test_gpu_soft_prior_bp_solves_nontrivial_fault_with_positive_prior_llrs(self):
        """Force iter > 0 message passing (all priors positive, so iter-0 hard decision is 0)."""
        device = torch.device("cuda:0")
        H = self.matrices.detectors.tocsc()
        L = self.matrices.logical.tocsc()
        cols = [0, min(5, H.shape[1] - 1), min(12, H.shape[1] - 1)]
        syndromes = np.zeros((len(cols), H.shape[0]), dtype=bool)
        expected_logical = np.zeros((len(cols), L.shape[0]), dtype=bool)
        # Keep every variable prior p < 0.5 (positive LLR) so iter-0 predicts all-zero and BP must iterate.
        probs = np.broadcast_to(self.matrices.probabilities, (len(cols), H.shape[1])).copy()
        for row, col in enumerate(cols):
            syndromes[row] = H[:, col].toarray().ravel().astype(bool)
            expected_logical[row] = L[:, col].toarray().ravel().astype(bool)
            probs[row, col] = 0.45
        llr = torch.as_tensor(probabilities_to_llr(probs).T, dtype=torch.float32, device=device)
        assert bool((llr > 0).all().item())
        dec = UnifiedSoftPriorDecoder(
            self.matrices,
            device=device,
            config=UnifiedDecoderConfig(leg0_iter=10, relay_legs=0, osd_draws=4, osd_cs_order=64),
        )
        syn_t = torch.as_tensor(syndromes, dtype=torch.bool, device=device)
        out = dec.decode_cohort([syn_t], [llr], seed=42)
        self.assertEqual(int(out["unsolved"].sum().item()), 0)
        self.assertEqual(out["conv_count"], len(cols))
        np.testing.assert_array_equal(out["pred_logical"].cpu().numpy(), expected_logical)


if __name__ == "__main__":
    unittest.main()
