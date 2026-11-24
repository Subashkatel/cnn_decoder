"""CUDA physical sampling agrees with the categorical CPU reference."""

import unittest

import numpy as np
import stim
import torch

from training_data.planar_488.categorical_noise import noise_codes_from_uniforms
from training_data.planar_488.generator import build_training_case
from training_data.planar_488.gpu_noise import GpuNoiseSampler
from training_data.planar_488.noise_response import compile_noise_responses


@unittest.skipUnless(torch.cuda.is_available(), "Requires an allocated CUDA GPU")
class GpuNoiseTests(unittest.TestCase):
    def test_categorical_codes_and_complete_effects_match_cpu(self):
        circuit = stim.Circuit("""
            R 0 1 2
            H 0
            CX 0 1
            DEPOLARIZE2(0.3) 0 1
            Y_ERROR(0.2) 2
            DEPOLARIZE1(0) 1
            CX 0 1
            H 0
            M 0 1 2
            DETECTOR rec[-3]
            DETECTOR rec[-2]
            DETECTOR rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
        """)
        table = compile_noise_responses(circuit)
        sampler = GpuNoiseSampler(table)
        generator = np.random.default_rng(27182837000600)
        uniforms = generator.random((64, len(table.locations)))
        centers = (np.arange(15) + .5) * (.3 / 15)
        uniforms[:15, 0] = centers
        uniforms[15, 0] = .3
        expected_codes = noise_codes_from_uniforms(table.locations, uniforms)
        device_uniforms = torch.as_tensor(uniforms, device=sampler.device)
        actual_codes = sampler.codes_from_uniforms(device_uniforms)
        np.testing.assert_array_equal(actual_codes.cpu().numpy(), expected_codes)
        expected = table.evaluate_codes(expected_codes)
        actual = sampler.effects_from_codes(actual_codes)
        np.testing.assert_array_equal(actual.detectors.cpu().numpy(), expected.detectors)
        np.testing.assert_array_equal(actual.logical.cpu().numpy(), expected.logical)

    def test_seeded_samples_remain_on_gpu_and_reproduce_complete_effects(self):
        circuit = stim.Circuit("""
            R 0 1
            DEPOLARIZE2(0.5) 0 1
            M 0 1
            DETECTOR rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-2]
        """)
        table = compile_noise_responses(circuit)
        sampler = GpuNoiseSampler(table)
        first = sampler.sample(shots=64, seed=27182837000700)
        repeated = sampler.sample(shots=64, seed=27182837000700)
        torch.testing.assert_close(first.codes, repeated.codes, rtol=0, atol=0)
        self.assertEqual(first.codes.device.type, "cuda")
        self.assertEqual(first.detectors.device.type, "cuda")
        self.assertEqual(first.logical.device.type, "cuda")
        expected = table.evaluate_codes(first.codes.cpu().numpy())
        np.testing.assert_array_equal(first.detectors.cpu().numpy(), expected.detectors)
        np.testing.assert_array_equal(first.logical.cpu().numpy(), expected.logical)

    def test_native_integer_parity_is_exact_with_and_without_tf32(self):
        case = build_training_case(7, 3, "Z", 1, .003)
        table = compile_noise_responses(case.circuit)
        sampler = GpuNoiseSampler(table)
        generator = np.random.default_rng(27182837000800)
        uniforms = generator.random((64, len(table.locations)))
        codes = noise_codes_from_uniforms(table.locations, uniforms)
        expected = table.evaluate_codes(codes)
        device_codes = torch.as_tensor(codes, device=sampler.device)
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            for allow_tf32 in (False, True):
                with self.subTest(allow_tf32=allow_tf32):
                    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
                    actual = sampler.effects_from_codes(device_codes)
                    np.testing.assert_array_equal(actual.detectors.cpu().numpy(), expected.detectors)
                    np.testing.assert_array_equal(actual.logical.cpu().numpy(), expected.logical)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32


class GpuNoiseDeviceTests(unittest.TestCase):
    def test_sampler_rejects_cpu_fallback(self):
        table = compile_noise_responses(stim.Circuit("R 0\nX_ERROR(0.1) 0\nM 0"))
        with self.assertRaisesRegex(RuntimeError, "requires a CUDA device"):
            GpuNoiseSampler(table, device="cpu")


if __name__ == "__main__":
    unittest.main()
