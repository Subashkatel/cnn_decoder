"""Source-only CUDA native batches, correction effects, and optimizer integration."""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from training_data.planar_488.gpu_native_sampling import GpuNativeSampler
from training_data.planar_488.jobs.runtime import compare_backends
from training_data.planar_488.learning import train_one_step
from training_data.planar_488.model import build_predecoder
from training_data.planar_488.native_sampling import build_native_training_case
from training_data.planar_488.native_setup_cache import load_native_setup, save_native_setup


@unittest.skipUnless(torch.cuda.is_available(), "Requires an allocated CUDA GPU")
class GpuNativeSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        cls.previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.case = build_native_training_case(3, 3, "Z", 0, .003)
        cls.sampler = GpuNativeSampler(cls.case)
        factor_case = build_native_training_case(3, 3, "Z", 0, .003, target_protocol="pauli_factor")
        cls.factor_sampler = GpuNativeSampler(factor_case)
        round_case = build_native_training_case(
            3, 3, "Z", 0, .003, target_protocol="propagated_round_prototype",
        )
        cls.round_sampler = GpuNativeSampler(round_case)
        cls.sparse_round_sampler = GpuNativeSampler(round_case, response_storage="sparse")
        cls.samplers = (cls.sampler, cls.factor_sampler, cls.round_sampler, cls.sparse_round_sampler)

    @classmethod
    def tearDownClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = cls.previous_matmul_tf32
        torch.backends.cudnn.allow_tf32 = cls.previous_cudnn_tf32

    def test_full_sample_and_actual_masked_effects_agree_with_cpu(self):
        for sampler in self.samplers:
            with self.subTest(schema=sampler.case.schema):
                self.assert_batch_matches_cpu(sampler)

    def test_identity_source_batch_has_no_errors_or_corrections(self):
        for sampler in self.samplers:
            with self.subTest(schema=sampler.case.schema):
                source_count = len(sampler.case.response.locations)
                codes = torch.zeros((3, source_count), dtype=torch.uint8, device=sampler.device)
                batch = sampler.encode_codes(codes)
                self.assertFalse(batch.labels.any().item())
                self.assertFalse(batch.detectors.any().item())
                self.assertFalse(batch.logical.any().item())

    def test_equal_corrections_cancel_without_moving_between_shots(self):
        for sampler in self.samplers:
            with self.subTest(schema=sampler.case.schema):
                first, second = self.matching_single_head_sources(sampler.case)
                source_count = len(sampler.case.response.locations)
                codes = torch.zeros((3, source_count), dtype=torch.uint8, device=sampler.device)
                codes[1, first[0]] = first[1]
                codes[1, second[0]] = second[1]
                codes[2, first[0]] = first[1]
                batch = sampler.encode_codes(codes)
                self.assertFalse(batch.labels[:2].any().item())
                self.assertEqual(batch.labels[2].sum().item(), 1.)
                expected = sampler.case.encode_codes(codes.cpu().numpy())
                np.testing.assert_array_equal(batch.labels.cpu().numpy(), expected.labels)

    @staticmethod
    def matching_single_head_sources(case):
        """Find distinct allowed source outcomes with the same nonzero target."""
        previous_sources = {}
        for location, channel in enumerate(case.response.locations):
            for code in channel.nonidentity_codes:
                heads = case.targets.factor_heads[location, code]
                matched = heads[heads >= 0]
                if len(matched) != 1:
                    continue
                head = int(matched[0])
                previous = previous_sources.get(head)
                if previous is not None and previous[0] != location:
                    return previous, (location, code)
                previous_sources[head] = (location, code)
        raise AssertionError("No two distinct sources share a native correction")

    def assert_batch_matches_cpu(self, sampler):
        batch = sampler.sample(shots=64, seed=27182845000500)
        source_codes = batch.source_codes.cpu().numpy()
        expected = sampler.case.encode_codes(source_codes)
        np.testing.assert_array_equal(batch.inputs.cpu().numpy(), expected.inputs)
        np.testing.assert_array_equal(batch.labels.cpu().numpy(), expected.labels)
        np.testing.assert_array_equal(batch.target_mask.cpu().numpy(), expected.target_mask)
        np.testing.assert_array_equal(batch.detectors.cpu().numpy(), expected.detectors)
        np.testing.assert_array_equal(batch.logical.cpu().numpy(), expected.logical)
        self.assertEqual(batch.schema, sampler.case.schema)
        self.assertEqual(batch.labels.dtype, torch.float32)
        detector_effect, logical_effect = sampler.correction_effect(batch.labels)
        remaining_codes = sampler.case.targets.remaining_codes(source_codes)
        remaining = sampler.case.response.evaluate_codes(remaining_codes)
        residual = batch.detectors.cpu().numpy() ^ detector_effect.cpu().numpy()
        residual_logical = batch.logical.cpu().numpy() ^ logical_effect.cpu().numpy()
        np.testing.assert_array_equal(residual, remaining.detectors)
        np.testing.assert_array_equal(residual_logical, remaining.logical)

    def test_public_training_step_accepts_nine_channel_gpu_batches(self):
        for sampler in self.samplers:
            with self.subTest(schema=sampler.case.schema):
                self.assert_training_step_updates_weights(sampler)

    def test_cached_setup_uses_the_same_GPU_labels_and_optimizer_step(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "setup.npz"
            save_native_setup(self.round_sampler.case, path)
            case = load_native_setup(path)
            sampler = GpuNativeSampler(case)
            self.assert_batch_matches_cpu(sampler)
            self.assert_training_step_updates_weights(sampler)

    def assert_training_step_updates_weights(self, sampler):
        torch.manual_seed(27182845000600)
        batch = sampler.sample(shots=16, seed=27182845000700)
        model = build_predecoder(3, 3, "inspection", input_channels=9)
        cpu_model = copy.deepcopy(model)
        model = model.to(sampler.device)
        compare_backends(cpu_model, model, batch, sampler.device)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        loss = train_one_step(model, optimizer, batch, sampler.device)
        self.assertTrue(np.isfinite(loss))
        changed = [not torch.equal(previous, parameter)
                   for previous, parameter in zip(before, model.parameters())]
        self.assertTrue(any(changed))


if __name__ == "__main__":
    unittest.main()
