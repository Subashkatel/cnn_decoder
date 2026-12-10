"""Continuations preserve backend slots, zero predictions and logical scoring."""

from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from training_data.planar_488.cleanup_decoder import CleanupPredictions
from training_data.planar_488.cleanup_progress import CleanupProgress, ComparisonStopped


class SlotDecoder:
    """A batch-sensitive hardware substitute with an unreliable zero choice."""

    def __init__(self, packed):
        self.pack_zero_syndromes = packed
        self.batch_size = 4
        self.preset = "packed" if packed else "plain"
        self.settings = {"iterations": 10}
        self.version = "test"
        self.dem = "asymmetric detector model"
        self.cuda = SimpleNamespace(deviceSynchronize=lambda: None)
        self.groups = []

    def decode(self, detectors):
        if self.pack_zero_syndromes:
            active = np.flatnonzero(np.any(detectors, axis=1))
        else:
            active = np.arange(len(detectors))
        logical = np.ones((len(detectors), 1), dtype=bool)
        unreliable = np.ones(len(detectors), dtype=bool)
        for first in range(0, len(active), self.batch_size):
            indices = active[first:first + self.batch_size]
            batch = detectors[indices]
            self.groups.append(batch.copy())
            slots = np.arange(len(batch))
            logical[indices, 0] = batch[:, 0] ^ (slots % 2 == 0)
            unreliable[indices] = batch[:, 1] & (slots % 3 == 0)
        return CleanupPredictions(logical=logical, unreliable=unreliable)


def detector_fixture():
    detectors = np.zeros((19, 2), dtype=bool)
    detectors[1::3, 0] = True
    detectors[2::4, 1] = True
    return detectors


class CleanupProgressTests(unittest.TestCase):
    def test_atomic_cleanup_cli_does_not_require_the_training_framework(self):
        program = (
            "import runpy, sys; sys.modules['torch'] = None; "
            "sys.argv = ['compare_atomic', '--help']; "
            "runpy.run_module('training_data.planar_488.jobs.compare_atomic', run_name='__main__')"
        )
        completed = subprocess.run(
            [sys.executable, "-B", "-c", program], capture_output=True,
            text=True, timeout=5,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--resume", completed.stdout)

    def test_fresh_decoder_resume_preserves_whole_cohort_groups_and_tail(self):
        detectors = detector_fixture()
        expected = np.zeros((len(detectors), 1), dtype=bool)
        for packed in (False, True):
            with self.subTest(packed=packed), tempfile.TemporaryDirectory() as directory:
                reference_decoder = SlotDecoder(packed)
                reference = reference_decoder.decode(detectors)
                first_decoder = SlotDecoder(packed)
                store = CleanupProgress(Path(directory), {"prepared": "same"}, lambda: False)
                with self.assertRaises(ComparisonStopped):
                    store.measure(first_decoder, detectors, expected, max_batches=1)
                resumed_decoder = SlotDecoder(packed)
                resumed = CleanupProgress(Path(directory), {"prepared": "same"}, lambda: False)
                measured = resumed.measure(resumed_decoder, detectors, expected)
                actual_wrong = [sample["wrong_logical"] for sample in measured["samples"]]
                np.testing.assert_array_equal(actual_wrong, reference.logical[:, 0])
                actual_unreliable = [sample["unreliable"] for sample in measured["samples"]]
                np.testing.assert_array_equal(actual_unreliable, reference.unreliable)
                artifact = resumed.artifacts()[0]
                self.assertEqual(artifact["completed_rows"], artifact["rows_to_decode"])
                self.assertEqual(artifact["shots"], len(detectors))
                completed = CleanupProgress(Path(directory), {"prepared": "same"}, lambda: True)
                cached_decoder = SlotDecoder(packed)
                cached = completed.measure(cached_decoder, detectors, expected)
                self.assertEqual(cached, measured)
                self.assertEqual(cached_decoder.groups, [])

    def test_expired_budget_does_no_backend_work_and_partial_results_cannot_score(self):
        detectors = detector_fixture()
        expected = np.zeros((len(detectors), 1), dtype=bool)
        with tempfile.TemporaryDirectory() as directory:
            store = CleanupProgress(Path(directory), {}, lambda: True)
            decoder = SlotDecoder(True)
            with self.assertRaises(ComparisonStopped):
                store.measure(decoder, detectors, expected)
            self.assertEqual(decoder.groups, [])
            self.assertEqual(store.artifacts(), [])

    def test_saved_tail_corruption_and_changed_binding_are_rejected(self):
        detectors = detector_fixture()
        expected = np.zeros((len(detectors), 1), dtype=bool)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = CleanupProgress(root, {"prepared": "same"}, lambda: False)
            store.measure(SlotDecoder(True), detectors, expected)
            with self.assertRaisesRegex(ValueError, "binding"):
                CleanupProgress(root, {"prepared": "different"}, lambda: False)
            path = Path(store.artifacts()[0]["path"])
            with np.load(path, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in saved.files}
            arrays["logical"][-1, 0] ^= True
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "checksum"):
                store.measure(SlotDecoder(True), detectors, expected)


if __name__ == "__main__":
    unittest.main()
