"""Pair distinct checkpoints without reloading a checkpoint against itself."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import stim

from training_data.planar_488.comparison import read_prepared_case
from training_data.planar_488.jobs.compare_native import verify_shared_cohort
from training_data.reports import file_hash


class SharedCohortTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.detectors = np.array([[True, False], [False, False], [True, True]])
        self.logical = np.array([[False], [True], [False]])

    def checkpoint(self, name, detectors=None, logical=None):
        if detectors is None:
            detectors = self.detectors
        if logical is None:
            logical = self.logical
        directory = self.directory / name
        directory.mkdir(exist_ok=True)
        circuit_path = directory / "case.stim"
        circuit = stim.Circuit("M 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
        circuit_path.write_text(str(circuit))
        arrays_path = directory / "case.npz"
        np.savez_compressed(arrays_path, original_detectors=detectors, original_logical=logical)
        case = {
            "basis": "Z", "start_phase": 0, "shots": 3, "seed": 13, "chunk_size": 2,
            "circuit": circuit_path.name, "circuit_sha256": file_hash(circuit_path),
            "arrays": arrays_path.name, "arrays_sha256": file_hash(arrays_path),
        }
        return {"name": name, "validation": [case]}

    def test_one_checkpoint_needs_no_cross_checkpoint_reads(self):
        prepared = {"checkpoints": [self.checkpoint("reference")]}
        module = "training_data.planar_488.jobs.compare_native.read_prepared_case"
        with patch(module, wraps=read_prepared_case) as reads:
            verify_shared_cohort(self.directory, prepared, "validation")
        reads.assert_not_called()

    def test_distinct_equal_checkpoints_load_each_physical_case_once(self):
        prepared = {"checkpoints": [self.checkpoint("reference"), self.checkpoint("candidate")]}
        module = "training_data.planar_488.jobs.compare_native.read_prepared_case"
        with patch(module, wraps=read_prepared_case) as reads:
            verify_shared_cohort(self.directory, prepared, "validation")
        self.assertEqual(reads.call_count, 2)

    def test_rejects_different_inputs_despite_valid_file_hashes(self):
        reference = self.checkpoint("reference")
        for field in ("detectors", "logical"):
            detectors = self.detectors.copy()
            logical = self.logical.copy()
            if field == "detectors":
                detectors[-1, -1] ^= True
            else:
                logical[-1, -1] ^= True
            candidate = self.checkpoint("candidate", detectors, logical)
            prepared = {"checkpoints": [reference, candidate]}
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify_shared_cohort(self.directory, prepared, "validation")

    def test_rejects_different_physical_sampling_metadata(self):
        reference = self.checkpoint("reference")
        candidate = self.checkpoint("candidate")
        candidate["validation"][0]["seed"] += 1
        prepared = {"checkpoints": [reference, candidate]}
        with self.assertRaises(ValueError):
            verify_shared_cohort(self.directory, prepared, "validation")


if __name__ == "__main__":
    unittest.main()
