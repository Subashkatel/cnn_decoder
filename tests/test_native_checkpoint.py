"""Explicit native checkpoint contracts and exact interrupted-training recovery."""

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from training_data.planar_488.learning import CheckpointFormat, load_checkpoint
from training_data.planar_488.learning import read_checkpoint, save_checkpoint, train_one_step
from training_data.planar_488.native_corrections import NATIVE_CORRECTION_EMBEDDING
from training_data.planar_488.optimization import update_averaged_model
from training_data.planar_488.whole_fault_targets import WHOLE_FAULT_SCHEMA


NATIVE_FORMAT = CheckpointFormat(WHOLE_FAULT_SCHEMA, NATIVE_CORRECTION_EMBEDDING)


class NativeCheckpointTests(unittest.TestCase):
    def test_explicit_format_rejects_other_semantics_and_configuration(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        configuration = {"input_channels": 9, "ema_decay": 0.0}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.pt"
            save_checkpoint(path, model, optimizer, 1, configuration, checkpoint_format=NATIVE_FORMAT)
            saved = read_checkpoint(path, configuration, "cpu", checkpoint_format=NATIVE_FORMAT)
            self.assertEqual(saved["step"], 1)
            discovered = read_checkpoint(path, None, "cpu", checkpoint_format=NATIVE_FORMAT)
            self.assertEqual(discovered["configuration"], configuration)
            wrong_schema = CheckpointFormat("another_target_protocol", NATIVE_CORRECTION_EMBEDDING)
            wrong_embedding = CheckpointFormat(WHOLE_FAULT_SCHEMA, "another_grid")
            for checkpoint_format in (wrong_schema, wrong_embedding, None):
                with self.assertRaisesRegex(ValueError, "schema|embedding"):
                    read_checkpoint(path, configuration, "cpu", checkpoint_format=checkpoint_format)
            changed = dict(configuration, input_channels=6)
            with self.assertRaisesRegex(ValueError, "configuration"):
                read_checkpoint(path, changed, "cpu", checkpoint_format=NATIVE_FORMAT)

    def test_resume_restores_rng_optimizer_and_averaged_model_exactly(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(202611230001)
            model = torch.nn.Sequential(
                torch.nn.Linear(2, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 1),
            )
            averaged = copy.deepcopy(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            configuration = {"input_channels": 9, "ema_decay": .9}
            batch = SimpleNamespace(
                inputs=torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]]),
                labels=torch.tensor([[1.], [0.], [1.], [0.]]),
                target_mask=torch.tensor([True]),
            )
            device = torch.device("cpu")
            train_one_step(model, optimizer, batch, device)
            update_averaged_model(averaged, model, .9)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "native.pt"
                save_checkpoint(
                    path, model, optimizer, 1, configuration, inference_model=averaged,
                    checkpoint_format=NATIVE_FORMAT,
                )
                expected_loss = train_one_step(model, optimizer, batch, device)
                update_averaged_model(averaged, model, .9)
                expected_weights = copy.deepcopy(model.state_dict())
                expected_averaged = copy.deepcopy(averaged.state_dict())
                restored = copy.deepcopy(model)
                restored_averaged = copy.deepcopy(averaged)
                restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=.5)
                torch.rand(19)
                step = load_checkpoint(
                    path, restored, restored_optimizer, configuration, device,
                    inference_model=restored_averaged, checkpoint_format=NATIVE_FORMAT,
                )
                self.assertEqual(step, 1)
                actual_loss = train_one_step(restored, restored_optimizer, batch, device)
                update_averaged_model(restored_averaged, restored, .9)
                self.assertEqual(actual_loss, expected_loss)
                for name, expected in expected_weights.items():
                    torch.testing.assert_close(restored.state_dict()[name], expected, rtol=0, atol=0)
                for name, expected in expected_averaged.items():
                    torch.testing.assert_close(restored_averaged.state_dict()[name], expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
