"""Actual inference thresholds preserve the complete physical detector/logical residual."""

import unittest

import numpy as np
import torch

from training_data.planar_488.gpu_native_sampling import GpuNativeSampler
from training_data.planar_488.native_inference import apply_native_correction
from training_data.planar_488.native_inference import apply_native_policy, gate_native_correction, predict_native
from training_data.planar_488.native_sampling import build_native_training_case


class CompleteCorrectionAcceptanceTests(unittest.TestCase):
    def test_unknown_precision_is_rejected_before_gpu_execution(self):
        with self.assertRaisesRegex(ValueError, "inference precision"):
            predict_native(None, None, None, precision="fp8")

    def test_unknown_acceptance_is_rejected_before_gpu_execution(self):
        with self.assertRaisesRegex(ValueError, "acceptance rule"):
            apply_native_correction(None, None, None, {"acceptance": "guess"})

    def test_rejection_restores_both_frames_and_flags_prevent_acceptance(self):
        original = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
        residual = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=torch.bool)
        logical_change = torch.tensor([[1, 0], [1, 1], [0, 1]], dtype=torch.bool)
        originals = [values.clone() for values in (original, residual, logical_change)]

        accepted_residual, accepted_change = gate_native_correction(
            original, residual, logical_change,
        )

        torch.testing.assert_close(accepted_residual, torch.tensor(
            [[0, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.bool,
        ))
        torch.testing.assert_close(accepted_change, torch.tensor(
            [[1, 0], [0, 0], [0, 1]], dtype=torch.bool,
        ))
        for values, expected in zip((original, residual, logical_change), originals):
            torch.testing.assert_close(values, expected)

    def test_zero_residual_preserves_a_hidden_logical_failure(self):
        original = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
        residual = torch.tensor([[0, 0], [0, 1]], dtype=torch.bool)
        logical_change = torch.tensor([[1], [1]], dtype=torch.bool)
        _, accepted_change = gate_native_correction(original, residual, logical_change)

        truth = torch.zeros((2, 1), dtype=torch.bool)
        remaining = truth ^ accepted_change
        torch.testing.assert_close(remaining, torch.tensor([[1], [0]], dtype=torch.bool))
        flipped_remaining = ~truth ^ accepted_change
        torch.testing.assert_close(flipped_remaining, ~remaining)


@unittest.skipUnless(torch.cuda.is_available(), "Requires an allocated CUDA GPU")
class NativeInferenceTests(unittest.TestCase):
    def test_fp16_preserves_near_zero_logit_sign_and_rejects_overflow(self):
        class HalfPrecisionLogits(torch.nn.Module):
            def forward(self, inputs):
                logits = torch.full_like(inputs[:, :4], 1e-4, dtype=torch.float16)
                logits[:, 1::2] = -1e-4
                return logits

        class OverflowLogits(torch.nn.Module):
            def forward(self, inputs):
                return torch.full_like(inputs[:, :4], float("inf"), dtype=torch.float16)

        case = build_native_training_case(3, 3, "Z", 1, .003)
        sampler = GpuNativeSampler(case)
        batch = sampler.physical_sampler.sample(shots=3, seed=27182849100000)
        original = batch.detectors.cpu().numpy()
        returned, probabilities, _ = predict_native(
            HalfPrecisionLogits(), sampler, original, precision="fp16", batch_size=2,
        )
        self.assertEqual(probabilities.dtype, torch.float32)
        self.assertTrue(torch.all(probabilities[:, ::2] > .5).item())
        self.assertTrue(torch.all(probabilities[:, 1::2] < .5).item())
        self.assertFalse(torch.is_autocast_enabled())
        np.testing.assert_array_equal(returned.cpu().numpy(), original)
        with self.assertRaisesRegex(RuntimeError, "nonfinite logits"):
            predict_native(OverflowLogits(), sampler, original, precision="fp16")
        self.assertFalse(torch.is_autocast_enabled())

    def test_teacher_probabilities_and_padding_produce_the_whole_source_witness(self):
        case = build_native_training_case(7, 3, "Z", 1, .003)
        sampler = GpuNativeSampler(case)
        batch = sampler.sample(shots=128, seed=27182849000000)
        probabilities = batch.labels * .99
        probabilities[:, ~batch.target_mask] = 1.
        logical = batch.logical.cpu().numpy()
        residual, remaining, _ = apply_native_policy(
            sampler, batch.detectors, logical, probabilities,
            {"spatial": .9, "temporal": .9}, warmup=True,
        )
        source_codes = batch.source_codes.cpu().numpy()
        witness_codes = case.targets.remaining_codes(source_codes)
        expected = case.response.evaluate_codes(witness_codes)
        np.testing.assert_array_equal(residual, expected.detectors)
        np.testing.assert_array_equal(remaining, expected.logical)
        self.assertTrue(np.any(logical != remaining), "The fixture must exercise a logical correction")
        complete_policy = {
            "spatial": .5, "temporal": .5,
            "acceptance": "all_native_residual_detectors_zero",
        }
        gated, gated_remaining, _ = apply_native_policy(
            sampler, batch.detectors, logical, probabilities, complete_policy,
        )
        accepted = ~np.any(residual, axis=1)
        original = batch.detectors.cpu().numpy()
        expected_detectors = np.where(accepted[:, None], residual, original)
        expected_remaining = np.where(accepted[:, None], remaining, logical)
        np.testing.assert_array_equal(gated, expected_detectors)
        np.testing.assert_array_equal(gated_remaining, expected_remaining)
        changed_truth_detectors, changed_truth_logical, _ = apply_native_policy(
            sampler, batch.detectors, ~logical, probabilities, complete_policy,
        )
        np.testing.assert_array_equal(changed_truth_detectors, gated)
        np.testing.assert_array_equal(changed_truth_logical, ~gated_remaining)
        untouched, untouched_logical, _ = apply_native_policy(
            sampler, batch.detectors, logical, probabilities,
            {"spatial": 1., "temporal": 1.},
        )
        np.testing.assert_array_equal(untouched, batch.detectors.cpu().numpy())
        np.testing.assert_array_equal(untouched_logical, logical)


if __name__ == "__main__":
    unittest.main()
