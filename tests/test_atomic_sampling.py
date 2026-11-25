"""Verify source-only atomic data against independent native Stim fault injections."""

import unittest

import numpy as np

from tests.test_noise_response import inject_source_codes
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.channels import InputChannel


def selected_source_histories(case):
    """Include empty, single, paired and flag-triggering physical outcomes."""
    lookup = case.targets.outcome_classes
    eligible_outcomes = case.layout.eligible[lookup]
    locations, outcomes = np.nonzero(eligible_outcomes)
    codes = np.zeros((5, len(case.response.locations)), dtype=np.uint8)
    codes[1, locations[0]] = outcomes[0]
    codes[2, locations[-1]] = outcomes[-1]
    codes[4, locations[0]] = outcomes[0]
    codes[4, locations[-1]] = outcomes[-1]

    detector_channels = case.native_case.layout.detector_positions[:, 0]
    flag_detectors = detector_channels == InputChannel.FLAG_EVENT
    packed = case.targets.packed_effects
    effects = np.unpackbits(packed, axis=1, count=case.targets.detector_count, bitorder="little")
    flag_effects = effects[:, flag_detectors]
    class_triggers_flag = np.any(flag_effects, axis=1)
    flag_outcomes = eligible_outcomes & class_triggers_flag[lookup]
    flag_locations, flag_codes = np.nonzero(flag_outcomes)
    if len(flag_locations) == 0:
        raise ValueError("The native test circuit has no eligible flag-triggering fault")
    codes[3, flag_locations[0]] = flag_codes[0]
    return codes, flag_detectors


class AtomicSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_atomic_training_cases(3, 1, .01)

    def test_four_cases_share_one_model_output_space(self):
        identities = []
        slot_counts = []
        for case in self.cases:
            physical = case.physical_case
            identities.append((physical.basis, physical.start_phase))
            slot_counts.append(case.output_slots)
        expected_order = (("X", 0), ("X", 1), ("Z", 0), ("Z", 1))
        self.assertEqual(tuple(identities), expected_order)
        self.assertEqual(len(set(slot_counts)), 1)
        for case in self.cases:
            self.assertTrue(np.all(case.marker_positions[:, 0] < case.output_slots))

    def test_complete_class_labels_reconstruct_injected_detector_and_logical_effects(self):
        for case in self.cases:
            codes, flag_detectors = selected_source_histories(case)
            batch = case.encode_codes(codes)
            correction = case.correction_effect(batch.labels)
            np.testing.assert_array_equal(correction.detectors, batch.detectors)
            np.testing.assert_array_equal(correction.logical, batch.logical)
            self.assertTrue(np.any(batch.detectors[:, flag_detectors]))
            for shot_index, source_codes in enumerate(codes):
                injected = inject_source_codes(case.physical_case.circuit, source_codes)
                sampler = injected.compile_detector_sampler(seed=19)
                detectors, logical = sampler.sample(1, separate_observables=True)
                np.testing.assert_array_equal(batch.detectors[shot_index], detectors[0])
                np.testing.assert_array_equal(batch.logical[shot_index], logical[0])
            positions = case.native_case.layout.detector_positions
            channels, times, rows, columns = positions.T
            observed = batch.inputs[:, channels, times, rows, columns]
            np.testing.assert_array_equal(observed, batch.detectors)

    def test_true_labels_have_complete_source_erasure_witnesses(self):
        for case in self.cases:
            codes, _ = selected_source_histories(case)
            batch = case.encode_codes(codes)
            remaining_codes = case.erase_true_classes(codes, batch.labels)
            changed = remaining_codes != codes
            self.assertTrue(np.all(remaining_codes[changed] == 0))
            remaining = case.response.evaluate_codes(remaining_codes)
            self.assertFalse(np.any(remaining.detectors))
            self.assertFalse(np.any(remaining.logical))


if __name__ == "__main__":
    unittest.main()
