"""Native record corrections preserve complete detector and logical effects."""

from itertools import product
import unittest

import numpy as np

from training_data.planar_488.evaluation import correction_effect
from training_data.planar_488.generator import build_training_case
from training_data.planar_488.native_corrections import NativeCorrectionLayout


class NativeCorrectionTests(unittest.TestCase):
    def test_every_record_head_matches_stim_in_both_bases_and_phases(self):
        logical_change_seen = False
        flag_change_seen = False
        for distance, basis, phase in product((3, 7), ("X", "Z"), (0, 1)):
            with self.subTest(distance=distance, basis=basis, phase=phase):
                case = build_training_case(distance, 3, basis, phase, .003)
                layout = NativeCorrectionLayout(case)
                record_count = len(layout.record_positions)
                heads = np.zeros((record_count, *layout.target_mask.shape), dtype=bool)
                for record_index, position in enumerate(layout.record_positions):
                    head, boundary, row, column = position
                    heads[record_index, head, boundary, row, column] = True
                actual = layout.correction_effect(heads)
                measurements = np.broadcast_to(case.reference, (record_count, len(case.reference)))
                measurements = measurements.copy()
                record_indices = np.arange(record_count)
                measurements[record_indices, record_indices] ^= True
                detectors, logical = case.converter.convert(
                    measurements=measurements, separate_observables=True,
                )
                np.testing.assert_array_equal(actual.detectors, detectors)
                np.testing.assert_array_equal(actual.logical, logical)
                logical_change_seen |= bool(np.any(logical))
                flag_columns = [index for index, descriptor in enumerate(case.descriptors)
                                if descriptor["kind"] != "face"]
                flag_change_seen |= bool(np.any(actual.detectors[:, flag_columns]))
        self.assertTrue(logical_change_seen)
        self.assertTrue(flag_change_seen)

    def test_first_six_inputs_match_the_existing_lossless_detector_embedding(self):
        for basis, phase in product(("X", "Z"), (0, 1)):
            with self.subTest(basis=basis, phase=phase):
                case = build_training_case(3, 3, basis, phase, .003)
                batch = case.sample(8, 27182844000100)
                layout = NativeCorrectionLayout(case)
                inputs = layout.encode_inputs(batch.trajectory.detector_events)
                np.testing.assert_array_equal(inputs[:, :6], batch.inputs[:, :6])
                for cycle in range(case.rounds):
                    expected_phase = (phase + cycle) % 2
                    np.testing.assert_array_equal(inputs[:, 8, cycle], expected_phase)

    def test_spatial_actions_match_the_existing_correction_map(self):
        for basis, phase in product(("X", "Z"), (0, 1)):
            with self.subTest(basis=basis, phase=phase):
                case = build_training_case(3, 3, basis, phase, .003)
                layout = NativeCorrectionLayout(case)
                positions = np.argwhere(layout.target_mask[:2])
                heads = np.zeros((len(positions), *layout.target_mask.shape), dtype=bool)
                for index, position in enumerate(positions):
                    head, boundary, row, column = position
                    heads[index, head, boundary, row, column] = True
                batch = case.sample(len(positions), 27182844000200)
                expected = correction_effect(batch, heads.astype(np.float32), .5)
                actual = layout.correction_effect(heads)
                np.testing.assert_array_equal(actual.detectors, expected.detectors)
                np.testing.assert_array_equal(actual.logical, expected.logical)

    def test_padding_has_no_effect_and_probabilities_are_not_binary_corrections(self):
        case = build_training_case(3, 3, "Z", 0, .003)
        layout = NativeCorrectionLayout(case)
        padding = ~layout.target_mask[None]
        effect = layout.correction_effect(padding)
        self.assertFalse(np.any(effect.detectors))
        self.assertFalse(np.any(effect.logical))
        probabilities = np.full((1, *layout.target_mask.shape), .25)
        with self.assertRaisesRegex(ValueError, "binary corrections"):
            layout.correction_effect(probabilities)


if __name__ == "__main__":
    unittest.main()
