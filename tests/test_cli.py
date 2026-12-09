"""Exercise command selection and reject invalid runs before creating outputs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from training_data.paths import PROJECT_ROOT


class CommandTests(unittest.TestCase):
    def test_gpu_cleanup_help_does_not_import_optional_gpu_libraries(self):
        script = '''
import runpy
import sys
sys.modules['cupy'] = None
sys.modules['cudaq_qec'] = None
sys.argv = ['compare_gpu_cleanup', '--help']
runpy.run_module('training_data.planar_488.jobs.compare_gpu_cleanup', run_name='__main__')
'''
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("usage:", completed.stdout)

    def test_atomic_cleanup_help_does_not_require_torch_or_gpu_libraries(self):
        script = '''
import runpy
import sys
for module in ('torch', 'cupy', 'cudaq_qec'):
    sys.modules[module] = None
sys.argv = ['compare_atomic', '--help']
runpy.run_module('training_data.planar_488.jobs.compare_atomic', run_name='__main__')
'''
        completed = subprocess.run(
            [sys.executable, "-B", "-c", script], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--selection-rule", completed.stdout)

    def run_command(self, arguments, block_torch=False):
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        if block_torch:
            script = (
                "import sys; sys.modules['torch'] = None; "
                "from training_data.__main__ import main; "
                f"main({arguments!r})"
            )
            command = [sys.executable, "-B", "-c", script]
        else:
            command = [sys.executable, "-B", "-m", "training_data", *arguments]
        return subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_help_does_not_require_torch(self):
        commands = ("noah-training", "native-training", "atomic-training")
        help_arguments = [["--help"]]
        help_arguments.extend([command, "--help"] for command in commands)
        for arguments in help_arguments:
            with self.subTest(arguments=arguments):
                completed = self.run_command(arguments, block_torch=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn("usage:", completed.stdout)

    def test_noah_training_generation_does_not_require_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            arguments = ["noah-training", "--rounds", "1", "--shots", "1", "--output", directory]
            completed = self.run_command(arguments, block_torch=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["input_shape"][1], 8)
            self.assertEqual(summary["input_channels"][-2:], ["phase_0", "phase_1"])
            self.assertEqual(summary["target_shape"][1], 4)

    def test_native_export_matches_the_current_training_batch_without_torch(self):
        from training_data.planar_488.native_sampling import build_native_training_case

        with tempfile.TemporaryDirectory() as directory:
            arguments = ["native-training", "--rounds", "1", "--shots", "64", "--p", ".01",
                         "--target-protocol", "propagated_round_prototype", "--output", directory]
            completed = self.run_command(arguments, block_torch=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["input_shape"][1], 9)
            self.assertEqual(summary["target_shape"][1], 4)
            self.assertEqual(summary["training_schema"], "planar_488_propagated_round_targets_prototype_v1")
            self.assertEqual(summary["embedding"], "native_measurement_anchors_v1")
            output = Path(directory)
            samples_path = output / summary["files"]["samples"]
            with np.load(samples_path, allow_pickle=False) as saved:
                case = build_native_training_case(
                    3, 1, "Z", 0, .01, target_protocol="propagated_round_prototype",
                )
                expected = case.sample(shots=64, seed=20261107)
                self.assertTrue(expected.labels.any())
                self.assertTrue(expected.logical.any())
                np.testing.assert_array_equal(saved["source_codes"], expected.source_codes)
                np.testing.assert_array_equal(saved["trainX"], expected.inputs)
                np.testing.assert_array_equal(saved["trainY"], expected.labels)
                np.testing.assert_array_equal(saved["target_mask"], expected.target_mask)
                np.testing.assert_array_equal(saved["detectors"], expected.detectors)
                np.testing.assert_array_equal(saved["observable_flips"], expected.logical)
                changes = case.layout.correction_effect(saved["trainY"])
                residual_detectors = expected.detectors ^ changes.detectors
                residual_logical = expected.logical ^ changes.logical
                np.testing.assert_array_equal(saved["remaining_detectors"], residual_detectors)
                np.testing.assert_array_equal(saved["remaining_observable_flips"], residual_logical)
                np.testing.assert_array_equal(saved["head_positions"], case.layout.head_positions)
                np.testing.assert_array_equal(saved["head_detector_effects"], case.layout.detector_effects)
                np.testing.assert_array_equal(saved["head_logical_effects"], case.layout.logical_effects)
            report_path = output / summary["files"]["metadata"]
            written_summary = json.loads(report_path.read_text())
            self.assertEqual(written_summary, summary)
            circuit_path = output / summary["files"]["circuit"]
            self.assertEqual(circuit_path.read_text(), str(case.physical_case.circuit))

    def test_invalid_native_shot_budget_creates_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid"
            arguments = ["native-training", "--shots", "0", "--output", str(output)]
            completed = self.run_command(arguments, block_torch=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("Shots must be positive", completed.stderr)
            self.assertFalse(output.exists())

    def test_atomic_export_preserves_labels_and_complete_correction_dictionary_without_torch(self):
        from training_data.planar_488.atomic_sampling import build_atomic_training_cases
        from training_data.reports import file_hash

        with tempfile.TemporaryDirectory() as directory:
            arguments = ["atomic-training", "--rounds", "1", "--shots", "16", "--p", ".01",
                         "--output", directory]
            completed = self.run_command(arguments, block_torch=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(completed.stdout)
            self.assertEqual(summary["input_shape"][1], 9)
            self.assertEqual(len(summary["target_shape"]), 2)
            self.assertEqual(summary["training_schema"], "planar_488_atomic_complete_effect_targets_v1")
            self.assertEqual(summary["embedding"], "atomic_detector_center_local_rank_v1")
            output = Path(directory)
            samples_path = output / summary["files"]["samples"]
            self.assertEqual(file_hash(samples_path), summary["samples_sha256"])
            cases = build_atomic_training_cases(3, 1, .01)
            case = cases[2]
            expected = case.sample(shots=16, seed=20261107)
            self.assertTrue(expected.labels.any())
            with np.load(samples_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["trainX"], expected.inputs)
                np.testing.assert_array_equal(saved["trainY"], expected.labels)
                np.testing.assert_array_equal(saved["source_codes"], expected.source_codes)
                np.testing.assert_array_equal(saved["detectors"], expected.detectors)
                np.testing.assert_array_equal(saved["observable_flips"], expected.logical)
                np.testing.assert_array_equal(saved["valid_class_indices"], case.valid_class_indices)
                np.testing.assert_array_equal(saved["class_marker_positions"], case.marker_positions)
                packed_valid_effects = saved["packed_class_effects"][saved["valid_class_indices"]]
                bit_count = summary["detector_count"] + summary["logical_count"]
                for shot_index, labels in enumerate(saved["trainY"]):
                    chosen_effects = packed_valid_effects[labels]
                    packed_change = np.bitwise_xor.reduce(chosen_effects, axis=0)
                    change = np.unpackbits(packed_change, bitorder="little", count=bit_count)
                    detector_change = change[:summary["detector_count"]]
                    logical_change = change[summary["detector_count"]:]
                    residual_detectors = saved["detectors"][shot_index] ^ detector_change
                    residual_logical = saved["observable_flips"][shot_index] ^ logical_change
                    np.testing.assert_array_equal(residual_detectors, saved["remaining_detectors"][shot_index])
                    np.testing.assert_array_equal(residual_logical, saved["remaining_observable_flips"][shot_index])
                remaining = case.response.evaluate_codes(saved["remaining_source_codes"])
                np.testing.assert_array_equal(saved["remaining_detectors"], remaining.detectors)
                np.testing.assert_array_equal(saved["remaining_observable_flips"], remaining.logical)
            report_path = output / summary["files"]["metadata"]
            written_summary = json.loads(report_path.read_text())
            self.assertEqual(written_summary, summary)
            circuit_path = output / summary["files"]["circuit"]
            self.assertEqual(file_hash(circuit_path), summary["circuit_sha256"])
            self.assertEqual(circuit_path.read_text(), str(case.physical_case.circuit))
            repeated = self.run_command(arguments, block_torch=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(file_hash(samples_path), summary["samples_sha256"])

    def test_invalid_atomic_shot_budget_creates_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid"
            arguments = ["atomic-training", "--shots", "0", "--output", str(output)]
            completed = self.run_command(arguments, block_torch=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("Shots must be positive", completed.stderr)
            self.assertFalse(output.exists())
