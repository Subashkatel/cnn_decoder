"""Native runs reserve independent physical streams across steps, cases and phases."""

import unittest

from training_data.planar_488.jobs.native_configuration import CASES, CASE_SEED_SPACING
from training_data.planar_488.jobs.native_configuration import NativeTrainingConfiguration
from training_data.planar_488.jobs.native_configuration import SAMPLE_STREAMS


class NativeConfigurationTests(unittest.TestCase):
    def test_large_training_budget_does_not_overlap_any_evaluation_stream(self):
        configuration = NativeTrainingConfiguration(steps=200000)
        last_training = configuration.sample_seed("training", offset=configuration.steps)
        first_validation = configuration.sample_seed("loss_validation")
        self.assertLess(last_training, first_validation)
        intervals = []
        for stream in SAMPLE_STREAMS[1:]:
            for case_index in range(len(CASES)):
                first = configuration.sample_seed(stream, case_index=case_index)
                last = configuration.sample_seed(stream, case_index=case_index, offset=CASE_SEED_SPACING - 1)
                intervals.append((first, last))
        intervals.sort()
        for previous, following in zip(intervals, intervals[1:]):
            self.assertLess(previous[1], following[0])

    def test_invalid_geometry_probability_and_seed_ranges_are_rejected(self):
        invalid = (
            {"distance": 5}, {"rounds": 0}, {"batch_size": 0},
            {"probability": float("nan")}, {"training_probability": 1.1},
            {"seed_base": -1}, {"seed_base": 2**64 - 1},
            {"model_profile": "missing"},
        )
        for changes in invalid:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    NativeTrainingConfiguration(**changes)


if __name__ == "__main__":
    unittest.main()
