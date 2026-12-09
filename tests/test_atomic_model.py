"""Whole-effect output priors use every eligible marker and the shared CNN."""

import unittest

import numpy as np
import torch

from training_data.planar_488.atomic_model import build_atomic_predecoder, output_slot_priors
from training_data.planar_488.atomic_sampling import build_atomic_training_cases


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

    def test_cascade_profile_initializes_prior_biases_and_matches_rf13_shape(self):
        output_slots = self.cases[0].output_slots
        priors = output_slot_priors(self.cases)
        model = build_atomic_predecoder(3, 1, output_slots, priors, model_profile="cascade_rf13")
        bounded = np.clip(priors, 1e-7, 1 - 1e-7)
        expected_bias = np.log(bounded / (1 - bounded))
        actual_bias = model.output_projection.bias.detach().numpy()
        np.testing.assert_allclose(actual_bias, expected_bias, rtol=1e-6, atol=1e-6)
        spatial_convs = [
            layer for layer in model.modules()
            if isinstance(layer, torch.nn.Conv3d) and layer.kernel_size[0] > 1
        ]
        receptive_field = 1 + sum(layer.kernel_size[0] - 1 for layer in spatial_convs)
        self.assertEqual(receptive_field, 13)
        sample_output = model(torch.zeros((2, 9, 2, 3, 3)))
        self.assertEqual(tuple(sample_output.shape), (2, output_slots, 2, 3, 3))

    def test_invalid_priors_are_rejected_before_model_initialization(self):
        for priors in ([.1], [np.nan, .1], [-.1, .1], [.1, 1.1]):
            with self.subTest(priors=priors):
                with self.assertRaisesRegex(ValueError, "priors"):
                    build_atomic_predecoder(3, 1, 2, priors)


if __name__ == "__main__":
    unittest.main()
