"""Actual inference thresholds preserve the complete physical detector/logical residual."""

import unittest

import numpy as np
import torch

from training_data.planar_488.gpu_native_sampling import GpuNativeSampler
from training_data.planar_488.native_inference import apply_native_policy
from training_data.planar_488.native_sampling import build_native_training_case


@unittest.skipUnless(torch.cuda.is_available(), "Requires an allocated CUDA GPU")
class NativeInferenceTests(unittest.TestCase):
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
        untouched, untouched_logical, _ = apply_native_policy(
            sampler, batch.detectors, logical, probabilities,
            {"spatial": 1., "temporal": 1.},
        )
        np.testing.assert_array_equal(untouched, batch.detectors.cpu().numpy())
        np.testing.assert_array_equal(untouched_logical, logical)


if __name__ == "__main__":
    unittest.main()
