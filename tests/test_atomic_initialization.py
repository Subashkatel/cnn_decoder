"""Fine-tuning transfers averaged weights only across identical atomic meanings."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from training_data.planar_488.atomic_identity import case_fingerprints
from training_data.planar_488.atomic_initialization import initialize_atomic_weights
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.jobs.atomic_configuration import ATOMIC_CHECKPOINT_FORMAT
from training_data.planar_488.jobs.atomic_configuration import AtomicTrainingConfiguration
from training_data.planar_488.jobs.atomic_configuration import record_atomic_configuration
from training_data.planar_488.jobs.train_atomic import parse_arguments
from training_data.planar_488.learning import save_checkpoint
from training_data.reports import file_hash


class AtomicInitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source_cases = build_atomic_training_cases(3, 1, .003)
        requested_cases = build_atomic_training_cases(3, 1, .001)
        cls.source_identity = case_fingerprints(source_cases)
        cls.requested_identity = case_fingerprints(requested_cases)

    def make_checkpoint(self, path, identity=None):
        model = torch.nn.Linear(2, 1)
        averaged = torch.nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.fill_(3.)
            model.bias.fill_(4.)
            averaged.weight.fill_(7.)
            averaged.bias.fill_(8.)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        configuration = AtomicTrainingConfiguration(distance=3, rounds=1, steps=16)
        recorded = record_atomic_configuration(configuration)
        recorded["atomic_cases"] = self.source_identity if identity is None else identity
        save_checkpoint(path, model, optimizer, 16, recorded,
                        inference_model=averaged, checkpoint_format=ATOMIC_CHECKPOINT_FORMAT)
        return averaged

    def test_changed_noise_transfers_EMA_weights_and_records_new_run_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            averaged = self.make_checkpoint(path)
            arguments, configuration = parse_arguments([
                "--output", "unused", "--distance", "3", "--rounds", "1",
                "--probability", ".001", "--initialize-from", str(path),
            ])
            self.assertEqual(arguments.initialize_from, path)
            self.assertEqual(configuration.initial_checkpoint_sha256, file_hash(path))
            destination = torch.nn.Linear(2, 1)
            record = initialize_atomic_weights(
                destination, path, configuration.initial_checkpoint_sha256, self.requested_identity,
            )
            for name, expected in averaged.state_dict().items():
                torch.testing.assert_close(destination.state_dict()[name], expected, rtol=0, atol=0)
            self.assertEqual(record["source_step"], 16)
            self.assertEqual(record["optimizer"], "fresh")
            self.assertNotEqual(self.source_identity[0]["circuit_sha256"],
                                self.requested_identity[0]["circuit_sha256"])

    def test_initialization_rejects_changed_logical_effect_or_marker_meanings(self):
        for field in ("logical_effects", "marker_positions"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "source.pt"
                self.make_checkpoint(path)
                changed = []
                for case in self.requested_identity:
                    arrays = dict(case["arrays"])
                    changed.append(dict(case, arrays=arrays))
                fingerprint = dict(changed[-1]["arrays"][field])
                fingerprint["sha256"] = "0" * 64
                changed[-1]["arrays"][field] = fingerprint
                destination = torch.nn.Linear(2, 1)
                with self.assertRaisesRegex(ValueError, "class meanings"):
                    initialize_atomic_weights(destination, path, file_hash(path), changed)

    def test_initialization_rejects_replaced_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.pt"
            self.make_checkpoint(path)
            destination = torch.nn.Linear(2, 1)
            with self.assertRaisesRegex(ValueError, "checksum"):
                initialize_atomic_weights(destination, path, "0" * 64, self.requested_identity)

    def test_old_fresh_configuration_omits_optional_initialization_and_remains_readable(self):
        configuration = AtomicTrainingConfiguration()
        recorded = record_atomic_configuration(configuration)
        self.assertNotIn("initial_checkpoint_sha256", recorded)
        self.assertEqual(AtomicTrainingConfiguration(**recorded), configuration)
        initialized = replace(configuration, initial_checkpoint_sha256="a" * 64)
        self.assertEqual(record_atomic_configuration(initialized)["initial_checkpoint_sha256"], "a" * 64)


if __name__ == "__main__":
    unittest.main()
