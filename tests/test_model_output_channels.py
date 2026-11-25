"""Use the shared NVIDIA model with both native heads and atomic output slots."""

import unittest

import torch

from training_data.planar_488.model import build_predecoder


class ModelOutputChannelTests(unittest.TestCase):
    def test_requested_channels_appear_in_the_actual_forward_output(self):
        model = build_predecoder(3, 1, "inspection", input_channels=9, output_channels=7)
        inputs = torch.zeros((2, 9, 2, 3, 3))
        with torch.no_grad():
            logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 7, 2, 3, 3))

    def test_default_native_output_still_has_four_channels(self):
        model = build_predecoder(3, 1, "inspection", input_channels=9)
        inputs = torch.zeros((2, 9, 2, 3, 3))
        with torch.no_grad():
            logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 4, 2, 3, 3))

    def test_empty_output_space_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "output_channels"):
            build_predecoder(3, 1, "inspection", output_channels=0)


if __name__ == "__main__":
    unittest.main()
