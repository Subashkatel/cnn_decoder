"""Native runs reserve independent physical streams across steps, cases and phases."""

import unittest
from dataclasses import asdict
from pathlib import Path
import tempfile

import torch

from training_data.planar_488.jobs.native_configuration import CASES, CASE_SEED_SPACING
from training_data.planar_488.jobs.native_configuration import NativeTrainingConfiguration
from training_data.planar_488.jobs.native_configuration import SAMPLE_STREAMS
from training_data.planar_488.jobs.native_configuration import discover_native_configuration
from training_data.planar_488.jobs.native_configuration import native_checkpoint_format, record_native_configuration
from training_data.planar_488.learning import save_checkpoint
from training_data.planar_488.native_protocol import PAULI_FACTOR_SCHEMA, WHOLE_FAULT_SCHEMA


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
            {"target_protocol": "missing"},
        )
        for changes in invalid:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    NativeTrainingConfiguration(**changes)

    def test_whole_fault_recipe_retains_original_checkpoint_configuration_identity(self):
        configuration = NativeTrainingConfiguration()
        historical = asdict(configuration)
        del historical["target_protocol"]
        self.assertEqual(record_native_configuration(configuration), historical)
        self.assertEqual(native_checkpoint_format(configuration).training_schema, WHOLE_FAULT_SCHEMA)

    def test_self_contained_discovery_checks_protocol_and_preserves_old_recipes(self):
        for protocol in ("whole_fault", "pauli_factor", "propagated_round_prototype"):
            with self.subTest(protocol=protocol), tempfile.TemporaryDirectory() as directory:
                configuration = NativeTrainingConfiguration(target_protocol=protocol, ema_decay=0)
                recorded = record_native_configuration(configuration)
                model = torch.nn.Linear(2, 1)
                optimizer = torch.optim.SGD(model.parameters(), lr=.01)
                path = Path(directory) / "native.pt"
                save_checkpoint(path, model, optimizer, 1, recorded,
                                checkpoint_format=native_checkpoint_format(configuration))
                self.assertEqual(discover_native_configuration(path), configuration)
                saved = torch.load(path, weights_only=True)
                other_schema = PAULI_FACTOR_SCHEMA if protocol == "whole_fault" else WHOLE_FAULT_SCHEMA
                saved["training_schema"] = other_schema
                torch.save(saved, path)
                with self.assertRaisesRegex(ValueError, "protocol disagree"):
                    discover_native_configuration(path)


if __name__ == "__main__":
    unittest.main()
