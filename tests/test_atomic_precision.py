"""Inference precision preserves weights, probability thresholds and frozen choices."""

import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import torch

from training_data.planar_488.atomic_comparison import resolve_atomic_inference_precision
from training_data.planar_488.atomic_inference import (
    AtomicPredecoder,
    apply_atomic_complete_only,
    atomic_class_logits,
    atomic_class_probabilities,
    prepare_inference_model,
)
from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING, serialize_template_slot_map
from training_data.planar_488.atomic_model import build_atomic_predecoder
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.fast_inference import optimize_cnn_for_inference
from training_data.planar_488.jobs.atomic_configuration import (
    AtomicTrainingConfiguration,
    atomic_checkpoint_format,
    record_atomic_configuration,
)
from training_data.planar_488.jobs.runtime import environment_record
from training_data.planar_488.native_corrections import (
    DETERMINISTIC_RECORD_PLACEMENT,
    LEGACY_RECORD_PLACEMENT,
)


class InputRecorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0001]))
        self.input_dtype = None

    def forward(self, inputs):
        self.input_dtype = inputs.dtype
        return inputs


class FixedLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("logits", torch.tensor([[.0001, -.0001]]))

    def forward(self, inputs):
        return self.logits.expand(len(inputs), -1)


class IdentityActions:
    device = torch.device("cpu")

    def encode_inputs(self, observed):
        return observed.float()

    def read_logits(self, dense_logits):
        return dense_logits


class AtomicPrecisionTests(unittest.TestCase):
    def test_fp16_rounds_a_separate_copy_and_converts_its_inputs(self):
        original = InputRecorder()
        original_weight = original.weight.detach().clone()
        converted = prepare_inference_model(original, "fp16")
        inputs = torch.tensor([[.25, .5]], dtype=torch.float32)
        prediction = converted(inputs)
        self.assertEqual(prediction.dtype, torch.float16)
        self.assertEqual(converted.model.input_dtype, torch.float16)
        self.assertTrue(torch.equal(converted.model.weight, original_weight.half()))
        self.assertEqual(original.weight.dtype, torch.float32)
        self.assertTrue(torch.equal(original.weight, original_weight))
        self.assertIsNone(original.input_dtype)

    def test_fp32_preserves_the_supplied_model(self):
        model = InputRecorder()
        self.assertIs(prepare_inference_model(model, "fp32"), model)

    def test_half_logits_use_fp32_sigmoid_at_a_probability_boundary(self):
        model = prepare_inference_model(FixedLogits(), "fp16")
        detectors = torch.ones((2, 1), dtype=torch.bool)
        observed, probabilities = atomic_class_probabilities(model, IdentityActions(), detectors)
        self.assertTrue(torch.equal(observed, detectors))
        self.assertEqual(probabilities.dtype, torch.float32)
        self.assertTrue(torch.all(probabilities[:, 0] > .5))
        self.assertTrue(torch.all(probabilities[:, 1] < .5))

    def test_unknown_precision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "precision"):
            prepare_inference_model(InputRecorder(), "fp8")
        with self.assertRaisesRegex(ValueError, "precision"):
            resolve_atomic_inference_precision("fp8", None)

    def test_validation_defaults_to_fp32_and_accepts_explicit_fp16(self):
        self.assertEqual(resolve_atomic_inference_precision(None, None), "fp32")
        self.assertEqual(resolve_atomic_inference_precision("fp16", None), "fp16")

    def test_final_preparation_inherits_precision_and_rejects_an_override(self):
        selected = {"execution": {"inference_precision": "fp16"}}
        self.assertEqual(resolve_atomic_inference_precision(None, selected), "fp16")
        self.assertEqual(resolve_atomic_inference_precision("fp16", selected), "fp16")
        with self.assertRaisesRegex(ValueError, "precision"):
            resolve_atomic_inference_precision("fp32", selected)
        legacy = {"execution": {"tf32": True}}
        self.assertEqual(resolve_atomic_inference_precision(None, legacy), "fp32")

    def test_complete_only_policy_keeps_zero_residual_shots_and_abstains_on_partial_residuals(self):
        class TwoShotActionMap:
            def correction_effect(self, selected):
                return selected[:, :2], selected[:, :1]

        observed = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
        probabilities = torch.tensor([[0.9, 0.1], [0.9, 0.1]], dtype=torch.float32)
        prediction = apply_atomic_complete_only(TwoShotActionMap(), observed, probabilities, 0.5)
        self.assertTrue(torch.equal(prediction.residual_detectors[0], torch.tensor([False, False])))
        self.assertTrue(torch.equal(prediction.logical_correction[0], torch.tensor([True])))
        self.assertTrue(torch.equal(prediction.residual_detectors[1], observed[1]))
        self.assertTrue(torch.equal(prediction.logical_correction[1], torch.tensor([False])))
        self.assertFalse(prediction.selected_classes[1].any())

    def test_optimize_cnn_wraps_fp32_inputs_and_preserves_cudnn_determinism_by_default(self):
        prev_det = torch.backends.cudnn.deterministic
        prev_bench = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            net = torch.nn.Sequential(
                torch.nn.Conv3d(2, 4, kernel_size=3, padding=1),
                torch.nn.BatchNorm3d(4),
                torch.nn.ReLU(),
            )
            opt = optimize_cnn_for_inference(net, "cpu", dtype=torch.bfloat16, channels_last=True, fold_bn=True)
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.benchmark)
            x_fp32 = torch.randn(2, 2, 3, 3, 3, dtype=torch.float32)
            out = opt(x_fp32)
            self.assertEqual(out.shape, (2, 4, 3, 3, 3))
            self.assertEqual(out.dtype, torch.bfloat16)
        finally:
            torch.backends.cudnn.deterministic = prev_det
            torch.backends.cudnn.benchmark = prev_bench

    def test_atomic_predecoder_exposes_logits_and_probabilities(self):
        predecoder = AtomicPredecoder.__new__(AtomicPredecoder)
        predecoder.model = prepare_inference_model(FixedLogits(), "fp16")
        predecoder.actions = {("Z", 0): IdentityActions()}
        detectors = torch.ones((2, 1), dtype=torch.bool)
        obs_l, logits = predecoder.predict_logits(detectors, basis="Z", start_phase=0)
        obs_p, probs = predecoder.predict_probabilities(detectors, basis="Z", start_phase=0)
        self.assertTrue(torch.equal(obs_l, obs_p))
        self.assertEqual(logits.dtype, torch.float32)
        torch.testing.assert_close(probs, torch.sigmoid(logits))

    def test_environment_record_returns_unknown_outside_git_repo(self):
        with mock.patch(
            "training_data.planar_488.jobs.runtime.subprocess.run",
            side_effect=subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
        ):
            rec = environment_record(device=None)
        self.assertEqual(rec["code_revision"], "unknown")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for AtomicPredecoder")
    def test_universal_checkpoint_enforces_record_placement_compatibility(self):
        cases_leg = build_atomic_training_cases(
            3, 2, 0.003, embedding=ATOMIC_COLORED_EMBEDDING, record_placement=LEGACY_RECORD_PLACEMENT,
        )
        tmap = {t: int(c.layout.marker_positions[idx, 0]) for c in cases_leg for idx, t in c.layout.templates.items()}
        palette = serialize_template_slot_map(tmap, slot_count=cases_leg[0].output_slots)
        cfg = AtomicTrainingConfiguration(
            distance=3, rounds=2, training_probability=0.003,
            embedding=ATOMIC_COLORED_EMBEDDING, model_profile="cascade_rf13_ln",
        )
        rec_cfg = record_atomic_configuration(cfg)
        rec_cfg["template_palette_sha256"] = palette["sha256"]
        # Omit record_placement to simulate a pre-fix universal checkpoint (defaults to "legacy")
        model = build_atomic_predecoder(3, 2, cases_leg[0].output_slots, head_priors=None, model_profile="cascade_rf13_ln")
        fmt = atomic_checkpoint_format(ATOMIC_COLORED_EMBEDDING)
        payload = {
            "training_schema": fmt.training_schema,
            "embedding": fmt.embedding,
            "configuration": rec_cfg,
            "model": model.state_dict(),
            "inference_model": model.state_dict(),
            "template_palette": palette,
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "univ_legacy.pt"
            torch.save(payload, ckpt_path)
            loaded = AtomicPredecoder.from_checkpoint(ckpt_path, device="cuda:0", distance=3, rounds=2, probability=0.003)
            self.assertFalse(loaded.actions[("X", 0)].case.input_layout.deterministic_tie_break)
            cases_det = build_atomic_training_cases(
                3, 2, 0.003, embedding=ATOMIC_COLORED_EMBEDDING,
                template_slot_map=tmap, output_slots=cases_leg[0].output_slots,
                record_placement=DETERMINISTIC_RECORD_PLACEMENT,
            )
            with self.assertRaisesRegex(ValueError, "record_placement"):
                AtomicPredecoder.from_checkpoint(ckpt_path, device="cuda:0", cases=cases_det)


if __name__ == "__main__":
    unittest.main()
