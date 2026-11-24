"""Whole-fault targets remove actual categorical sources through masked heads."""

import unittest
from types import SimpleNamespace

import numpy as np
import stim

from tests.test_noise_response import inject_source_codes
from training_data.planar_488.categorical_noise import sample_noise_codes
from training_data.planar_488.generator import build_training_case
from training_data.planar_488.native_corrections import NativeCorrectionLayout
from training_data.planar_488.noise_response import compile_noise_responses
from training_data.planar_488.whole_fault_targets import WholeFaultTargets


class WholeFaultTargetTests(unittest.TestCase):
    def test_true_subsets_remove_complete_source_outcomes(self):
        case = build_training_case(3, 3, "Z", 0, .003)
        response = compile_noise_responses(case.circuit)
        layout = NativeCorrectionLayout(case)
        targets = WholeFaultTargets(response, layout)
        codes = sample_noise_codes(response.locations, shots=64, seed=27182845000100)
        original = response.evaluate_codes(codes)
        labels = targets.valid_head_values(codes)
        random = np.random.default_rng(27182845000200)
        selected = labels & (random.random(labels.shape) < .5)
        witness = targets.remaining_codes(codes, selected)
        residual = response.evaluate_codes(witness)
        heads = layout.encode_labels(selected)
        effect = layout.correction_effect(heads)
        np.testing.assert_array_equal(original.detectors ^ effect.detectors, residual.detectors)
        np.testing.assert_array_equal(original.logical ^ effect.logical, residual.logical)
        removed = np.count_nonzero(codes, axis=1) - np.count_nonzero(witness, axis=1)
        np.testing.assert_array_equal(removed, np.count_nonzero(selected, axis=1))
        self.assertTrue(np.any(selected))

    def test_all_joint_two_qubit_outcomes_preserve_remaining_physical_effects(self):
        case = build_training_case(3, 3, "Z", 1, .003)
        response = compile_noise_responses(case.circuit)
        layout = NativeCorrectionLayout(case)
        targets = WholeFaultTargets(response, layout)
        pair_locations = [index for index, location in enumerate(response.locations)
                          if location.channel == "DEPOLARIZE2"]
        selected_locations = (pair_locations[0], pair_locations[len(pair_locations) // 2], pair_locations[-1])
        codes = np.zeros((45, len(response.locations)), dtype=np.uint8)
        for group, location in enumerate(selected_locations):
            first = group * 15
            codes[first:first + 15, location] = np.arange(1, 16)
        untouched = codes.copy()
        labels = targets.labels_from_codes(codes)
        effect = layout.correction_effect(labels)
        remaining = targets.remaining_codes(codes)
        residual = response.evaluate_codes(remaining)
        for index, source_codes in enumerate(codes):
            injected = inject_source_codes(case.circuit, source_codes)
            sampler = injected.compile_detector_sampler(seed=27182845000300)
            detectors, logical = sampler.sample(1, separate_observables=True)
            np.testing.assert_array_equal(detectors[0] ^ effect.detectors[index], residual.detectors[index])
            np.testing.assert_array_equal(logical[0] ^ effect.logical[index], residual.logical[index])
        np.testing.assert_array_equal(codes, untouched)

    def test_ambiguous_logical_classes_are_not_supervised(self):
        circuit = stim.Circuit("""
            R 0 1
            X_ERROR(0.1) 0 1
            M 0 1
            DETECTOR rec[-2] rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        response = compile_noise_responses(circuit)
        # Both faults trigger the same detector, but only the second flips the logical.
        layout = SimpleNamespace(
            case=SimpleNamespace(circuit=circuit),
            head_positions=np.array([[0, 0, 0, 0], [2, 0, 0, 0]]),
            detector_effects=np.array([[True], [True]]),
            logical_effects=np.array([[False], [True]]),
        )
        targets = WholeFaultTargets(response, layout)
        self.assertEqual(targets.ambiguous_detector_classes, 1)
        np.testing.assert_array_equal(targets.outcome_heads[:, 1], [-1, -1])

    def test_equal_complete_fault_effects_cancel_in_the_teacher_labels(self):
        case = build_training_case(3, 3, "Z", 0, .003)
        response = compile_noise_responses(case.circuit)
        layout = NativeCorrectionLayout(case)
        targets = WholeFaultTargets(response, layout)
        first_sources = {}
        pair = None
        for location, code in np.argwhere(targets.outcome_heads >= 0):
            head = targets.outcome_heads[location, code]
            previous = first_sources.get(head)
            if previous is not None and previous[0] != location:
                pair = (previous, (location, code))
                break
            first_sources.setdefault(head, (location, code))
        self.assertIsNotNone(pair, "The fixture must contain equivalent faults at distinct locations")
        codes = np.zeros((1, len(response.locations)), dtype=np.uint8)
        for location, code in pair:
            codes[0, location] = code
        labels = targets.valid_head_values(codes)
        self.assertFalse(np.any(labels))
        unchanged_witness = targets.remaining_codes(codes, labels)
        np.testing.assert_array_equal(unchanged_witness, codes)
        full_witness = targets.remaining_codes(codes)
        self.assertFalse(np.any(full_witness))
        original = response.evaluate_codes(codes)
        self.assertFalse(np.any(original.detectors))
        self.assertFalse(np.any(original.logical))

    def test_a_false_prediction_has_no_claimed_source_removal_witness(self):
        case = build_training_case(3, 3, "Z", 0, .003)
        response = compile_noise_responses(case.circuit)
        layout = NativeCorrectionLayout(case)
        targets = WholeFaultTargets(response, layout)
        codes = np.zeros((1, len(response.locations)), dtype=np.uint8)
        false_prediction = np.zeros((1, len(layout.head_positions)), dtype=bool)
        false_prediction[0, 0] = True
        with self.assertRaisesRegex(ValueError, "Only true target subsets"):
            targets.remaining_codes(codes, false_prediction)

    def test_mismatched_physical_circuit_is_rejected(self):
        original = build_training_case(3, 3, "Z", 0, .003)
        different = build_training_case(3, 3, "Z", 0, .001)
        response = compile_noise_responses(original.circuit)
        layout = NativeCorrectionLayout(different)
        with self.assertRaisesRegex(ValueError, "different circuits"):
            WholeFaultTargets(response, layout)


if __name__ == "__main__":
    unittest.main()
