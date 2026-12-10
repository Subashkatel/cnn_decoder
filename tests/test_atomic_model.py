"""Whole-effect output priors use every eligible marker and the shared CNN."""

import unittest

import numpy as np
import torch

from training_data.planar_488.atomic_model import build_atomic_predecoder, output_slot_priors
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.model import build_predecoder, initialize_output_bias


class AtomicModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_atomic_training_cases(3, 1, .01)

    def test_each_bias_uses_all_physical_class_priors_in_its_channel(self):
        output_slots = self.cases[0].output_slots
        expected_probabilities = [[] for _ in range(output_slots)]
        for case in self.cases:
            probabilities = case.targets.class_priors()
            for class_index, position in zip(case.valid_class_indices, case.marker_positions):
                output_channel = position[0]
                expected_probabilities[output_channel].append(probabilities[class_index])
        expected = np.array([np.mean(values) for values in expected_probabilities])
        actual = output_slot_priors(self.cases)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
        model = build_atomic_predecoder(3, 1, output_slots, actual)
        bounded = np.clip(expected, 1e-7, 1 - 1e-7)
        expected_bias = np.log(bounded / (1 - bounded))
        actual_bias = model.net[-1].bias.detach().numpy()
        np.testing.assert_allclose(actual_bias, expected_bias, rtol=1e-6, atol=1e-6)
        convolutions = [layer for layer in model.modules() if isinstance(layer, torch.nn.Conv3d)]
        self.assertEqual(convolutions[0].in_channels, 9)
        self.assertEqual(convolutions[-1].out_channels, output_slots)
        receptive_field = 1 + sum(layer.kernel_size[0] - 1 for layer in convolutions)
        self.assertEqual(receptive_field, 13)

    def test_wider_rf_backbones_initialize_prior_biases_and_match_rf13_on_atomic_and_v5(self):
        output_slots = self.cases[0].output_slots
        priors = output_slot_priors(self.cases)
        bounded = np.clip(priors, 1e-7, 1 - 1e-7)
        expected_bias = np.log(bounded / (1 - bounded))
        v5_priors = np.array([.01, .02, .03, .04])
        v5_expected = np.log(v5_priors / (1 - v5_priors))
        for profile in ("resnet_rf13", "resnet_wide_rf13", "cascade_rf13"):
            with self.subTest(profile=profile):
                atomic_model = build_atomic_predecoder(
                    3, 1, output_slots, priors, model_profile=profile,
                )
                bias_param = (
                    atomic_model.output_projection.bias
                    if hasattr(atomic_model, "output_projection")
                    else atomic_model.layers[-1].conv2[-1].bias
                )
                np.testing.assert_allclose(bias_param.detach().numpy(), expected_bias, rtol=1e-6, atol=1e-6)
                spatial_convs = [
                    layer for layer in atomic_model.modules()
                    if isinstance(layer, torch.nn.Conv3d) and layer.kernel_size[0] > 1
                ]
                self.assertEqual(1 + sum(layer.kernel_size[0] - 1 for layer in spatial_convs), 13)
                self.assertEqual(tuple(atomic_model(torch.zeros((2, 9, 2, 3, 3))).shape), (2, output_slots, 2, 3, 3))
                v5_model = build_predecoder(3, 1, profile)
                initialize_output_bias(v5_model, v5_priors)
                v5_bias = (
                    v5_model.output_projection.bias
                    if hasattr(v5_model, "output_projection")
                    else v5_model.layers[-1].conv2[-1].bias
                )
                np.testing.assert_allclose(v5_bias.detach().numpy(), v5_expected, rtol=1e-6, atol=1e-6)
                self.assertEqual(tuple(v5_model(torch.zeros((2, 8, 2, 3, 3))).shape), (2, 4, 2, 3, 3))

    def test_invalid_priors_are_rejected_before_model_initialization(self):
        for priors in ([.1], [np.nan, .1], [-.1, .1], [.1, 1.1]):
            with self.subTest(priors=priors):
                with self.assertRaisesRegex(ValueError, "priors"):
                    build_atomic_predecoder(3, 1, 2, priors)

    def test_channel_ln_profiles_have_zero_cross_distance_logit_shift(self):
        torch.manual_seed(42)
        patch = torch.randn((1, 9, 13, 13, 13))
        x15 = torch.randn((1, 9, 16, 15, 15))
        x19 = torch.randn((1, 9, 20, 19, 19))
        # Place the exact same 13x13x13 RF13 window at center (8,7,7) in d=15 and (10,9,9) in d=19.
        x15[:, :, 2:15, 1:14, 1:14] = patch
        x19[:, :, 4:17, 3:16, 3:16] = patch
        for profile in ("wide_context", "resnet_rf13_ln", "cascade_rf13_ln"):
            with self.subTest(profile=profile):
                model = build_atomic_predecoder(15, 15, 12, np.full(12, 0.01), model_profile=profile).eval()
                with torch.no_grad():
                    y15 = model(x15)[:, :, 8, 7, 7]
                    y19 = model(x19)[:, :, 10, 9, 9]
                torch.testing.assert_close(y15, y19, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
