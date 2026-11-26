"""Compare complete-fault CUDA data and actions with independent CPU encoders."""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tests.test_atomic_sampling import selected_source_histories
from training_data.planar_488.atomic_inference import AtomicPredecoder
from training_data.planar_488.atomic_identity import case_fingerprints
from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDING
from training_data.planar_488.atomic_model import atomic_binary_loss, build_atomic_predecoder
from training_data.planar_488.atomic_model import output_slot_priors
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.planar_488.gpu_atomic_sampling import GpuAtomicSampler
from training_data.planar_488.jobs.runtime import configure_precision
from training_data.planar_488.jobs.atomic_configuration import ATOMIC_CHECKPOINT_FORMAT
from training_data.planar_488.jobs.atomic_configuration import AtomicTrainingConfiguration
from training_data.planar_488.jobs.atomic_configuration import record_atomic_configuration
from training_data.planar_488.learning import CheckpointFormat, load_checkpoint, save_checkpoint
from training_data.planar_488.optimization import update_averaged_model


@unittest.skipUnless(torch.cuda.is_available(), "Requires an allocated CUDA GPU")
class GpuAtomicSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        cls.previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        cls.previous_benchmark = torch.backends.cudnn.benchmark
        cls.previous_deterministic = torch.backends.cudnn.deterministic
        configure_precision(tf32=False)
        cls.cases = build_atomic_training_cases(3, 1, .01)
        cls.samplers = [GpuAtomicSampler(case) for case in cls.cases]
        cls.priors = output_slot_priors(cls.cases)

    @classmethod
    def tearDownClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = cls.previous_matmul_tf32
        torch.backends.cudnn.allow_tf32 = cls.previous_cudnn_tf32
        torch.backends.cudnn.benchmark = cls.previous_benchmark
        torch.backends.cudnn.deterministic = cls.previous_deterministic

    def test_sampled_histories_and_selected_effects_match_CPU_in_all_memory_cases(self):
        for sampler in self.samplers:
            with self.subTest(basis=sampler.case.physical_case.basis,
                              phase=sampler.case.physical_case.start_phase):
                sampled = sampler.sample(shots=32, seed=891402607)
                codes = sampled.source_codes.cpu().numpy()
                self.assert_batch_matches_cpu(sampler, sampled, codes)
                injected, _ = selected_source_histories(sampler.case)
                device_codes = torch.as_tensor(injected, device=sampler.device)
                explicit = sampler.encode_codes(device_codes)
                self.assert_batch_matches_cpu(sampler, explicit, injected)
                self.assertFalse(explicit.labels[0].any().item())

    def assert_batch_matches_cpu(self, sampler, batch, codes):
        expected = sampler.case.encode_codes(codes)
        for name in ("inputs", "labels", "detectors", "logical"):
            actual_values = getattr(batch, name).cpu().numpy()
            expected_values = getattr(expected, name)
            np.testing.assert_array_equal(actual_values, expected_values)
        self.assertEqual(batch.schema, ATOMIC_TARGET_SCHEMA)
        self.assertEqual(batch.embedding, ATOMIC_EMBEDDING)
        self.assertEqual(batch.labels.dtype, torch.bool)
        # Arbitrary false predictions must still use complete D/L effects.
        random = np.random.default_rng(241505)
        arbitrary = random.random(expected.labels.shape) < .17
        for selected in (expected.labels, arbitrary):
            action = sampler.case.correction_effect(selected)
            device_selected = torch.as_tensor(selected, device=sampler.device)
            detector_effect, logical_effect = sampler.correction_effect(device_selected)
            np.testing.assert_array_equal(detector_effect.cpu().numpy(), action.detectors)
            np.testing.assert_array_equal(logical_effect.cpu().numpy(), action.logical)

    def test_every_output_marker_is_gathered_in_class_order_and_padding_is_ignored(self):
        for sampler in self.samplers:
            dense = torch.full((2, *sampler.output_shape), -999., device=sampler.device)
            expected = torch.arange(len(sampler.valid_classes), device=sampler.device).float()
            for class_offset, position in enumerate(sampler.case.marker_positions):
                channel, time, row, column = position
                dense[:, channel, time, row, column] = expected[class_offset]
            actual = sampler.read_logits(dense)
            torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
            torch.testing.assert_close(actual[1], expected, rtol=0, atol=0)

    def test_detector_only_inference_preserves_complete_actions_and_abstention(self):
        class FixedLogits(torch.nn.Module):
            def __init__(self, values):
                super().__init__()
                self.register_buffer("values", values)

            def forward(self, inputs):
                return self.values.expand(len(inputs), -1, -1, -1, -1)

        for sampler in self.samplers:
            batch = sampler.sample(shots=5, seed=891402709)
            dense = torch.full((1, *sampler.output_shape), -20., device=sampler.device)
            selected = np.zeros((5, len(sampler.valid_classes)), dtype=bool)
            for class_offset in (0, len(sampler.valid_classes) // 2, len(sampler.valid_classes) - 1):
                channel, time, row, column = sampler.case.marker_positions[class_offset]
                dense[:, channel, time, row, column] = 20.
                selected[:, class_offset] = True
            physical = sampler.case.physical_case
            expected = sampler.case.correction_effect(selected)
            residual = batch.detectors.cpu().numpy() ^ expected.detectors
            for precision in ("fp32", "fp16"):
                with self.subTest(basis=physical.basis, phase=physical.start_phase, precision=precision):
                    predecoder = AtomicPredecoder(
                        FixedLogits(dense), self.cases, sampler.device, inference_precision=precision,
                    )
                    prediction = predecoder.predict_batch(
                        batch.detectors, basis=physical.basis, start_phase=physical.start_phase, threshold=.5,
                    )
                    np.testing.assert_array_equal(prediction.selected_classes.cpu().numpy(), selected)
                    np.testing.assert_array_equal(prediction.logical_correction.cpu().numpy(), expected.logical)
                    np.testing.assert_array_equal(prediction.residual_detectors.cpu().numpy(), residual)
                    abstention = predecoder.predict_batch(
                        batch.detectors, basis=physical.basis, start_phase=physical.start_phase, threshold=1.,
                    )
                    torch.testing.assert_close(abstention.residual_detectors, batch.detectors, rtol=0, atol=0)
                    self.assertFalse(abstention.logical_correction.any().item())

    def test_shared_cases_allow_another_noise_probability_with_exact_saved_weights(self):
        configuration = AtomicTrainingConfiguration(
            distance=3, rounds=1, probability=.01, training_probability=.01,
            optimizer="adamw", learning_rate=.001, weight_decay=.01, tf32=False,
        )
        recorded = record_atomic_configuration(configuration)
        recorded["atomic_cases"] = case_fingerprints(self.cases)
        model = build_atomic_predecoder(3, 1, self.cases[0].output_slots, self.priors)
        model = model.to(self.samplers[0].device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        target_cases = build_atomic_training_cases(3, 1, .003)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            save_checkpoint(path, model, optimizer, 0, recorded,
                            inference_model=model, checkpoint_format=ATOMIC_CHECKPOINT_FORMAT)
            restored = AtomicPredecoder.from_checkpoint(path, self.samplers[0].device, cases=target_cases)
            for name, expected in model.state_dict().items():
                torch.testing.assert_close(restored.model.state_dict()[name], expected, rtol=0, atol=0)
            for identity, action in restored.actions.items():
                observed = torch.zeros((3, action.detector_count), dtype=torch.bool, device=restored.device)
                observed[1, -1] = True
                prediction = restored.predict_batch(
                    observed, basis=identity[0], start_phase=identity[1], threshold=1.,
                )
                torch.testing.assert_close(prediction.residual_detectors, observed, rtol=0, atol=0)
                self.assertFalse(prediction.logical_correction.any().item())

    def test_dropout_optimizer_EMA_and_sampling_resume_exactly(self):
        torch.manual_seed(891402608)
        sampler = self.samplers[0]
        model = build_atomic_predecoder(3, 1, sampler.case.output_slots, self.priors)
        model = model.to(sampler.device)
        averaged = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        checkpoint_format = CheckpointFormat(ATOMIC_TARGET_SCHEMA, ATOMIC_EMBEDDING)
        configuration = {"ema_decay": .9, "output_slots": sampler.case.output_slots}

        def update_one_step(step):
            batch = sampler.sample(shots=4, seed=891402610 + step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = atomic_binary_loss(model, sampler, batch)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            optimizer.step()
            update_averaged_model(averaged, model, .9)
            return loss.item()

        update_one_step(0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "atomic.pt"
            save_checkpoint(path, model, optimizer, 1, configuration,
                            inference_model=averaged, checkpoint_format=checkpoint_format)
            expected_loss = update_one_step(1)
            expected_weights = copy.deepcopy(model.state_dict())
            expected_average = copy.deepcopy(averaged.state_dict())
            torch.rand(19, device=sampler.device)
            completed = load_checkpoint(path, model, optimizer, configuration, sampler.device,
                                        inference_model=averaged, checkpoint_format=checkpoint_format)
            self.assertEqual(completed, 1)
            actual_loss = update_one_step(1)
            self.assertEqual(actual_loss, expected_loss)
            for name, expected in expected_weights.items():
                torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)
            for name, expected in expected_average.items():
                torch.testing.assert_close(averaged.state_dict()[name], expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
