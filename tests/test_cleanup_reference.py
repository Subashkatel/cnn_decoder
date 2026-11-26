"""A distinct raw reference preserves backend identity, paired outcomes and frames."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from training_data.planar_488.atomic_comparison import ATOMIC_COMPARISON_SCHEMA
from training_data.planar_488.atomic_comparison import read_atomic_selection, record_atomic_choices
from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDING
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.planar_488.jobs.compare_gpu_cleanup import evaluate_choice, select_on_validation
from training_data.planar_488.jobs.compare_atomic import run as run_atomic_comparison


class CleanupReferenceTests(unittest.TestCase):
    def setUp(self):
        self.arrays = {
            "original_detectors": np.array([[1, 0], [0, 1]], dtype=bool),
            "original_logical": np.array([[0], [1]], dtype=bool),
            "detectors__atomic_099": np.array([[1, 1], [0, 0]], dtype=bool),
            "logical__atomic_099": np.array([[1], [1]], dtype=bool),
        }
        case = {"policy_predecoder_seconds": {"abstain": 0., "atomic_099": 1.},
                "policy_modified_shots": {"abstain": 0, "atomic_099": 2}}
        self.prepared = {
            "policies": {"abstain": 1., "atomic_099": .99},
            "checkpoints": [{"name": "model", "checkpoint_sha256": "weights",
                             "validation": [case], "test": [copy.deepcopy(case)]}],
        }
        self.calls = []
        self.constructed = []

    def decoder(self, circuit, preset, batch_size):
        self.constructed.append(preset)
        return SimpleNamespace(preset=preset)

    def measure(self, cleanup, detectors, expected):
        self.calls.append((cleanup.preset, detectors.copy(), expected.copy()))
        reference = cleanup.preset == "reference4"
        seconds = 10. if reference else 4.
        samples = []
        for index in range(len(detectors)):
            failed = reference and index == 0
            samples.append({"failed": failed, "wrong_logical": failed, "unreliable": False})
        return {"decode_seconds": seconds, "samples": samples}

    def test_validation_pairs_against_one_honestly_named_reference(self):
        report = {"candidates": [], "validation_baselines": {}}
        module = "training_data.planar_488.jobs.compare_gpu_cleanup"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.json"
            with patch(module + ".NvidiaCleanup", side_effect=self.decoder):
                with patch(module + ".read_prepared_case", return_value=(None, self.arrays)):
                    select_on_validation(
                        Path(directory), self.prepared, report, path, ["candidate2", "candidate4"],
                        measure=self.measure, reference_preset="reference4",
                    )
        self.assertEqual(report["reference_preset"], "reference4")
        raw = [entry for entry in report["candidates"] if entry["policy"] == "abstain"]
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]["preset"], "reference4")
        self.assertEqual([call[0] for call in self.calls], ["reference4", "candidate2", "candidate4"])
        for entry in report["candidates"]:
            self.assertEqual(entry["reference_preset"], "reference4")
            if entry["policy"] != "abstain":
                self.assertEqual(entry["paired_changes"], {"improved": 1, "worsened": 0})

    def test_final_uses_reference_on_originals_and_selected_decoder_on_residuals(self):
        selection = {"checkpoint": "model", "policy": "atomic_099",
                     "preset": "candidate2", "reference_preset": "reference4"}
        module = "training_data.planar_488.jobs.compare_gpu_cleanup"
        with patch(module + ".NvidiaCleanup", side_effect=self.decoder):
            with patch(module + ".read_prepared_case", return_value=(None, self.arrays)):
                report = evaluate_choice(Path("unused"), self.prepared, selection, measure=self.measure)
        self.assertEqual([call[0] for call in self.calls], ["reference4", "candidate2"])
        np.testing.assert_array_equal(self.calls[0][1], self.arrays["original_detectors"])
        np.testing.assert_array_equal(self.calls[0][2], self.arrays["original_logical"])
        np.testing.assert_array_equal(self.calls[1][1], self.arrays["detectors__atomic_099"])
        np.testing.assert_array_equal(self.calls[1][2], self.arrays["logical__atomic_099"])
        self.assertEqual(report["summary"]["gpu_cleanup_alone"]["pipeline_seconds"], 10.)
        self.assertEqual(report["summary"]["neural_plus_gpu_cleanup"]["pipeline_seconds"], 5.)

    def test_matched_default_keeps_its_existing_decoder_and_inputs(self):
        selection = {"checkpoint": "model", "policy": "atomic_099", "preset": "candidate2"}
        module = "training_data.planar_488.jobs.compare_gpu_cleanup"
        with patch(module + ".NvidiaCleanup", side_effect=self.decoder):
            with patch(module + ".read_prepared_case", return_value=(None, self.arrays)):
                evaluate_choice(Path("unused"), self.prepared, selection, measure=self.measure)
        self.assertEqual(self.constructed, ["candidate2"])
        self.assertEqual([call[0] for call in self.calls], ["candidate2", "candidate2"])

    def test_strict_selection_uses_the_reference_and_still_rejects_a_new_failure(self):
        raw = {"checkpoint": "model", "policy": "abstain", "preset": "reference4",
               "summary": {"failures": 1, "pipeline_seconds": 10., "unreliable": 0},
               "paired_changes": {"improved": 0, "worsened": 0}}
        neural = copy.deepcopy(raw)
        neural.update(policy="atomic_099", preset="candidate2")
        neural["summary"].update(failures=0, pipeline_seconds=5.)
        neural["paired_changes"] = {"improved": 1, "worsened": 0}
        report = {"reference_preset": "reference4", "candidates": [raw, neural]}
        record_atomic_choices(report, self.prepared, "no_new_failures")
        self.assertEqual(report["selection"]["policy"], "atomic_099")
        self.assertEqual(report["selection"]["reference_preset"], "reference4")
        neural["summary"]["failures"] = 1
        neural["paired_changes"]["worsened"] = 1
        record_atomic_choices(report, self.prepared, "no_new_failures")
        self.assertEqual(report["selection"]["policy"], "abstain")

    def test_frozen_choice_rejects_a_mismatched_reference(self):
        selection = {
            "comparison_schema": ATOMIC_COMPARISON_SCHEMA,
            "training_schema": ATOMIC_TARGET_SCHEMA, "embedding": ATOMIC_EMBEDDING,
            "status": "completed", "phase": "select", "cohort": {"sample_role": "selection"},
            "reference_preset": "reference4",
            "selection": {"policy": "atomic_099", "threshold": .99,
                          "preset": "candidate2", "reference_preset": "another_reference"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError, "reference"):
                read_atomic_selection(path)

    def test_final_cli_rejects_a_reference_override_before_loading_data(self):
        arguments = SimpleNamespace(phase="test", seconds=1., selection=Path("frozen.json"),
                                    reference_preset="another_reference")
        with patch.dict("os.environ", {"SLURM_JOB_ID": "unit"}):
            with self.assertRaisesRegex(ValueError, "reference"):
                run_atomic_comparison(arguments)


if __name__ == "__main__":
    unittest.main()
