"""Atomic settings, independent sample roles and checkpoint continuation settings."""

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import torch

from training_data.planar_488.atomic_identity import case_fingerprints
from training_data.planar_488.atomic_inference import read_atomic_checkpoint
from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.jobs.atomic_configuration import ATOMIC_CHECKPOINT_FORMAT
from training_data.planar_488.jobs.atomic_configuration import AtomicTrainingConfiguration
from training_data.planar_488.jobs.atomic_configuration import atomic_checkpoint_format
from training_data.planar_488.jobs.atomic_configuration import record_atomic_configuration
from training_data.planar_488.jobs.train_atomic import parse_arguments
from training_data.planar_488.learning import read_checkpoint, save_checkpoint


class AtomicTrainingTests(unittest.TestCase):
    def test_distance_defaults_round_count_and_streams_do_not_share_draws(self):
        _, configuration = parse_arguments(["--output", "unused", "--distance", "3", "--steps", "16"])
        self.assertEqual(configuration.rounds, 3)
        seeds = set()
        for role in ("training", "loss_validation", "calibration", "selection", "test", "torch"):
            for offset in range(3):
                cases = (0,) if role == "training" else range(4)
                for case_index in cases:
                    seed = configuration.sample_seed(role, case_index=case_index, offset=offset)
                    self.assertNotIn(seed, seeds)
                    seeds.add(seed)
        with self.assertRaisesRegex(ValueError, "Training uses"):
            configuration.sample_seed("training", case_index=1)

    def test_resume_inherits_saved_recipe_and_explicit_changes_are_rejected(self):
        configuration = AtomicTrainingConfiguration(
            distance=3, rounds=1, batch_size=4, steps=16, tf32=False, seed_base=81827100,
        )
        recorded = asdict(configuration)
        recorded["atomic_cases"] = []
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "atomic.pt"
            save_checkpoint(path, model, optimizer, 8, recorded,
                            inference_model=model, checkpoint_format=ATOMIC_CHECKPOINT_FORMAT)
            arguments = ["--output", directory, "--resume", str(path)]
            _, restored = parse_arguments(arguments)
            self.assertEqual(restored, configuration)
            _, changed = parse_arguments(arguments + ["--probability", ".004"])
            requested = asdict(changed)
            requested["atomic_cases"] = []
            with self.assertRaisesRegex(ValueError, "configuration"):
                read_checkpoint(path, requested, "cpu", checkpoint_format=ATOMIC_CHECKPOINT_FORMAT)

    def test_checkpoint_identity_detects_a_different_logical_or_marker_map(self):
        cases = build_atomic_training_cases(3, 1, .003)
        original = case_fingerprints(cases)
        altered_case = cases[-1]
        altered_case.response.logical_effects[0, 0] ^= True
        changed = case_fingerprints(cases)
        self.assertNotEqual(changed, original)
        altered_case.response.logical_effects[0, 0] ^= True
        class_index = altered_case.valid_class_indices[-1]
        altered_case.layout.marker_positions[class_index, 0] += 1
        self.assertNotEqual(case_fingerprints(cases), original)

    def test_colored_cascade_bf16_checkpoint_resumes_and_preserves_legacy_defaults(self):
        legacy = record_atomic_configuration(AtomicTrainingConfiguration())
        for key in ("embedding", "model_profile", "bf16"):
            self.assertNotIn(key, legacy)
        _, configuration = parse_arguments([
            "--output", "unused", "--distance", "3", "--rounds", "1", "--steps", "16",
            "--embedding", "colored", "--model-profile", "cascade_rf13", "--bf16",
        ])
        self.assertEqual(configuration.embedding, ATOMIC_COLORED_EMBEDDING)
        self.assertEqual(configuration.model_profile, "cascade_rf13")
        self.assertTrue(configuration.bf16)
        recorded = record_atomic_configuration(configuration)
        recorded["atomic_cases"] = []
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "colored.pt"
            save_checkpoint(
                path, model, optimizer, 4, recorded, inference_model=model,
                checkpoint_format=atomic_checkpoint_format(configuration.embedding),
            )
            saved = read_atomic_checkpoint(path)
            self.assertEqual(saved["embedding"], ATOMIC_COLORED_EMBEDDING)
            _, restored = parse_arguments(["--output", directory, "--resume", str(path)])
            self.assertEqual(restored, configuration)


if __name__ == "__main__":
    unittest.main()
