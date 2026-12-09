"""A replayed physical trajectory must pass the same checks as fresh sampling."""

from dataclasses import replace
import unittest

import numpy as np

from training_data.planar_488.generator import build_training_case


class TrajectoryEncodingTests(unittest.TestCase):
    def test_noiseless_records_encode_zero_correction_labels(self):
        case = build_training_case(3, 3, "Z", 0, 0)
        sampled = case.sample(1, 27182818284591)
        encoded = case.encode_trajectory(sampled.trajectory)
        self.assertFalse(np.any(encoded.labels))
        self.assertFalse(np.any(encoded.trajectory.detector_events))
        self.assertFalse(np.any(encoded.trajectory.logical_flips))
        self.assertEqual(encoded.inputs.shape, (1, 8, 4, 3, 3))

    def test_replayed_detector_and_logical_claims_must_match_the_records(self):
        case = build_training_case(3, 3, "Z", 0, 0)
        sampled = case.sample(1, 27182818284591)
        for field_name in ("detector_events", "logical_flips"):
            with self.subTest(field=field_name):
                recorded_claim = getattr(sampled.trajectory, field_name)
                wrong_claim = recorded_claim.copy()
                wrong_claim.flat[0] ^= True
                changed_field = {field_name: wrong_claim}
                inconsistent = replace(sampled.trajectory, **changed_field)
                with self.assertRaises(AssertionError):
                    case.encode_trajectory(inconsistent)


if __name__ == "__main__":
    unittest.main()
