"""Source-only native batches retain full noise and reproducible teacher labels."""

import unittest

import numpy as np

from training_data.planar_488.native_sampling import build_native_training_case
from training_data.planar_488.whole_fault_targets import WHOLE_FAULT_SCHEMA


class NativeSamplingTests(unittest.TestCase):
    def test_target_protocol_does_not_change_physical_sources_or_detector_inputs(self):
        whole_case = build_native_training_case(3, 3, "Z", 1, .003)
        factor_case = build_native_training_case(3, 3, "Z", 1, .003, target_protocol="pauli_factor")
        original = whole_case.sample(shots=64, seed=27182855000300)
        experimental = factor_case.sample(shots=64, seed=27182855000300)
        for name in ("source_codes", "detectors", "logical", "inputs", "target_mask"):
            np.testing.assert_array_equal(getattr(original, name), getattr(experimental, name))
        self.assertTrue(np.any(original.labels != experimental.labels))
        self.assertNotEqual(original.schema, experimental.schema)

    def test_batch_keeps_every_physical_source_and_uses_native_target_metadata(self):
        case = build_native_training_case(3, 3, "Z", 0, .003)
        batch = case.sample(shots=32, seed=27182845000400)
        repeated = case.sample(shots=32, seed=27182845000400)
        np.testing.assert_array_equal(batch.source_codes, repeated.source_codes)
        expected = case.response.evaluate_codes(batch.source_codes)
        np.testing.assert_array_equal(batch.detectors, expected.detectors)
        np.testing.assert_array_equal(batch.logical, expected.logical)
        np.testing.assert_array_equal(batch.inputs, case.layout.encode_inputs(expected.detectors))
        np.testing.assert_array_equal(batch.labels, repeated.labels)
        self.assertEqual(batch.inputs.shape[1], 9)
        self.assertEqual(batch.labels.shape[1], 4)
        self.assertEqual(batch.schema, WHOLE_FAULT_SCHEMA)
        self.assertEqual(batch.embedding, case.embedding)


if __name__ == "__main__":
    unittest.main()
