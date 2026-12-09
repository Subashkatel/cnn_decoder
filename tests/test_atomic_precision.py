"""Inference precision preserves weights, probability thresholds and frozen choices."""

import unittest

import torch

from training_data.planar_488.atomic_comparison import resolve_atomic_inference_precision
from training_data.planar_488.atomic_inference import apply_atomic_complete_only
from training_data.planar_488.atomic_inference import atomic_class_probabilities, prepare_inference_model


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


if __name__ == "__main__":
    unittest.main()
