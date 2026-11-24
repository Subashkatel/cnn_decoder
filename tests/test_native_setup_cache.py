"""Cached setup preserves fresh categorical samples, labels and physical residuals."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import stim

from training_data.planar_488.generator import build_training_case
from training_data.planar_488.native_sampling import build_native_training_case
from training_data.planar_488.native_setup_cache import NativeSetupCache, array_fingerprint
from training_data.planar_488.native_setup_cache import load_native_setup, save_native_setup
from training_data.planar_488.native_setup_cache import setup_cache_path, setup_specification
from training_data.reports import file_hash


class NativeSetupCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for basis, phase in (("X", 0), ("X", 1), ("Z", 0), ("Z", 1)):
            case = build_native_training_case(
                3, 3, basis, phase, .003, target_protocol="propagated_round_prototype",
            )
            cls.cases.append(case)

    def write_case(self, directory, case=None):
        if case is None:
            case = self.cases[0]
        specification = setup_specification(case)
        path = setup_cache_path(directory, 3, 3, specification["basis"],
                                specification["start_phase"], .003)
        save_native_setup(case, path)
        return path

    def read_contents(self, path):
        with np.load(path, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}

    def test_all_native_settings_preserve_samples_labels_masks_and_physical_residuals(self):
        with tempfile.TemporaryDirectory() as directory:
            for case in self.cases:
                with self.subTest(basis=case.physical_case.basis, phase=case.physical_case.start_phase):
                    path = self.write_case(directory, case)
                    loaded = load_native_setup(path)
                    self.assertEqual(loaded.physical_case.circuit, case.physical_case.circuit)
                    expected = case.sample(shots=16, seed=27182857000100)
                    actual = loaded.sample(shots=16, seed=27182857000100)
                    for name in ("source_codes", "inputs", "labels", "target_mask", "detectors", "logical"):
                        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
                    codes = np.zeros((2, len(case.response.locations)), dtype=np.uint8)
                    for index, location in enumerate(case.response.locations):
                        codes[1, index] = location.nonidentity_codes[-1]
                    dense = loaded.encode_codes(codes)
                    np.testing.assert_array_equal(dense.labels, case.encode_codes(codes).labels)
                    corrections = loaded.layout.correction_effect(actual.labels)
                    remaining = loaded.targets.remaining_codes(actual.source_codes)
                    residual = loaded.response.evaluate_codes(remaining)
                    np.testing.assert_array_equal(actual.detectors ^ corrections.detectors, residual.detectors)
                    np.testing.assert_array_equal(actual.logical ^ corrections.logical, residual.logical)

    def test_loading_rebuilds_the_circuit_without_fault_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_case(directory)
            build_training_case.cache_clear()
            with patch.object(stim, "FlipSimulator", side_effect=AssertionError("Unexpected source compilation")):
                loaded = load_native_setup(path)
            self.assertEqual(loaded.physical_case.circuit, self.cases[0].physical_case.circuit)

    def test_changed_requested_probability_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_case(directory)
            requested = setup_specification(self.cases[0])
            requested["probability"] = .001
            with self.assertRaisesRegex(ValueError, "different requested settings"):
                load_native_setup(path, expected_specification=requested)

    def test_array_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_case(directory)
            contents = self.read_contents(path)
            contents["detector_effects"][-1, -1] ^= True
            np.savez_compressed(path, **contents)
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                load_native_setup(path)

    def test_changed_compilation_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_case(directory)
            contents = self.read_contents(path)
            metadata = json.loads(contents["metadata"].item())
            metadata["source"]["sources"]["planar_488/targets.py"] = "0" * 64
            contents["metadata"] = np.asarray(json.dumps(metadata))
            np.savez_compressed(path, **contents)
            with self.assertRaisesRegex(ValueError, "source changed"):
                load_native_setup(path)

    def test_identity_target_is_rejected_even_with_a_matching_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_case(directory)
            contents = self.read_contents(path)
            contents["factor_heads"][0, 0, 0] = 0
            metadata = json.loads(contents["metadata"].item())
            metadata["arrays"]["factor_heads"] = array_fingerprint(contents["factor_heads"])
            contents["metadata"] = np.asarray(json.dumps(metadata))
            np.savez_compressed(path, **contents)
            with self.assertRaisesRegex(ValueError, "identity sources"):
                load_native_setup(path)

    def test_factory_reuses_cases_and_records_the_actual_cache_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_case(directory)
            factory = NativeSetupCache(directory)
            first = factory.build_case(3, 3, "X", 0, .003, target_protocol="propagated_round_prototype")
            repeated = factory.build_case(3, 3, "X", 0, .003, target_protocol="propagated_round_prototype")
            self.assertIs(first, repeated)
            self.assertEqual(len(factory.records), 1)
            self.assertEqual(factory.records[0]["path"], str(path.resolve()))
            self.assertEqual(factory.records[0]["sha256"], file_hash(path))
            self.assertEqual(first.physical_case.probability, .003)
            with self.assertRaisesRegex(ValueError, "requires propagated-round"):
                factory.build_case(3, 3, "X", 0, .003, target_protocol="whole_fault")

    def test_other_target_schemas_cannot_be_saved_as_round_setup(self):
        case = build_native_training_case(3, 3, "X", 0, .003)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.npz"
            with self.assertRaisesRegex(ValueError, "requires propagated-round"):
                save_native_setup(case, path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
