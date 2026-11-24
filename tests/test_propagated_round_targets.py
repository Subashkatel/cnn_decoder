"""Complete-source native labels, independent physical effects, and round reduction."""

import unittest

import numpy as np
import stim

from training_data.planar_488.native_protocol import PROPAGATED_ROUND_SCHEMA
from training_data.planar_488.native_sampling import build_native_training_case


class PropagatedRoundTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for basis, phase in (("X", 0), ("X", 1), ("Z", 0), ("Z", 1)):
            case = build_native_training_case(
                3, 3, basis, phase, .003, target_protocol="propagated_round_prototype",
            )
            cls.cases.append(case)

    def assert_teacher_has_physical_residual(self, case, batch):
        changes = case.layout.correction_effect(batch.labels)
        remaining_codes = case.targets.remaining_codes(batch.source_codes)
        expected = case.response.evaluate_codes(remaining_codes)
        residual_detectors = batch.detectors ^ changes.detectors
        residual_logical = batch.logical ^ changes.logical
        np.testing.assert_array_equal(residual_detectors, expected.detectors)
        np.testing.assert_array_equal(residual_logical, expected.logical)
        self.assertEqual(batch.schema, PROPAGATED_ROUND_SCHEMA)

    def test_complete_teacher_matches_physical_residual_in_all_memory_settings(self):
        for case in self.cases:
            with self.subTest(basis=case.physical_case.basis, phase=case.physical_case.start_phase):
                batch = case.sample(shots=64, seed=27182855000300)
                self.assert_teacher_has_physical_residual(case, batch)
                # These native cases cover every nonzero source effect, including flags.
                self.assertEqual(case.targets.compilation["unmatched_source_mass"], 0.)

    def test_dense_categorical_outcomes_and_identity_keep_exact_parity(self):
        for case in self.cases:
            source_count = len(case.response.locations)
            codes = np.zeros((3, source_count), dtype=np.uint8)
            for index, location in enumerate(case.response.locations):
                codes[1, index] = location.nonidentity_codes[0]
                codes[2, index] = location.nonidentity_codes[-1]
            batch = case.encode_codes(codes)
            self.assert_teacher_has_physical_residual(case, batch)
            self.assertFalse(batch.labels[0].any())
            self.assertFalse(batch.detectors[0].any())
            self.assertFalse(batch.logical[0].any())

    def test_target_protocol_preserves_physical_sources_and_detector_inputs(self):
        original_constructor = stim.FlipSimulator
        round_case = self.cases[-1]
        whole_case = build_native_training_case(3, 3, "Z", 1, .003)
        whole = whole_case.sample(shots=64, seed=27182855000300)
        propagated = round_case.sample(shots=64, seed=27182855000300)
        for name in ("inputs", "source_codes", "detectors", "logical", "target_mask"):
            np.testing.assert_array_equal(getattr(whole, name), getattr(propagated, name))
        self.assertTrue(np.any(whole.labels != propagated.labels))
        self.assertIs(stim.FlipSimulator, original_constructor)

    def test_stabilizer_only_data_frames_clear_without_changing_record_heads(self):
        case = self.cases[-1]
        indices = case.targets.spatial_indices
        support = np.flatnonzero(case.physical_case.code.checks[0])
        record_heads = np.flatnonzero(case.layout.head_positions[:, 0] >= 2)
        record_head = record_heads[0]
        values = np.zeros((2, len(case.layout.head_positions)), dtype=bool)
        for component in (0, 1):
            heads = indices[1, component, support]
            self.assertTrue(np.all(heads >= 0))
            values[component, heads] = True
        values[:, record_head] = True
        original = values.copy()
        reduced = case.targets.reduce_head_values(values)
        expected = np.zeros_like(values)
        expected[:, record_head] = True
        np.testing.assert_array_equal(reduced, expected)
        np.testing.assert_array_equal(values, original)

    def test_independent_head_subsets_are_not_claimed_to_erase_sources(self):
        case = self.cases[-1]
        batch = case.sample(shots=2, seed=27182855000300)
        head_count = len(case.layout.head_positions)
        selected = np.zeros((2, head_count), dtype=bool)
        with self.assertRaisesRegex(ValueError, "Independent head subsets"):
            case.targets.remaining_codes(batch.source_codes, selected)


if __name__ == "__main__":
    unittest.main()
