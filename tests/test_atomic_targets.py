"""Verify complete-class selections against independent physical fault injections."""

import unittest

import numpy as np
import stim

from training_data.planar_488.atomic_targets import AtomicEffectTargets
from tests.test_noise_response import inject_source_codes
from training_data.planar_488.noise_response import compile_noise_responses


def bell_fixture(location_count=3, *, channel="DEPOLARIZE1"):
    circuit = stim.Circuit("""
        R 0 1
        H 0
        CX 0 1
    """)
    for _ in range(location_count):
        qubits = [0] if channel == "DEPOLARIZE1" else [0, 1]
        circuit.append(channel, qubits, .1)
    closing = stim.Circuit("""
        CX 0 1
        H 0
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    circuit += closing
    response = compile_noise_responses(circuit)
    targets = AtomicEffectTargets(response)
    return circuit, response, targets


def literal_effect(circuit, codes):
    injected = inject_source_codes(circuit, codes)
    sampler = injected.compile_detector_sampler(seed=174645000000001)
    return sampler.sample(1, separate_observables=True)


class AtomicTargetTests(unittest.TestCase):
    def test_y_is_one_prediction_with_its_complete_detector_and_logical_effect(self):
        circuit, _, targets = bell_fixture()
        codes = np.array([[3, 0, 0]], dtype=np.uint8)
        labels = targets.class_values(codes)
        positive_labels = np.count_nonzero(labels)
        self.assertEqual(positive_labels, 1)
        effect = targets.correction_effect(labels)
        detector_flips = np.count_nonzero(effect.detectors)
        self.assertEqual(detector_flips, 2)
        detectors, logical = literal_effect(circuit, codes[0])
        np.testing.assert_array_equal(effect.detectors, detectors)
        np.testing.assert_array_equal(effect.logical, logical)
        remaining_codes = targets.erase_true_classes(codes, labels)
        np.testing.assert_array_equal(remaining_codes, [[0, 0, 0]])

    def test_odd_class_occurrences_have_a_whole_outcome_subset_witness(self):
        circuit, _, targets = bell_fixture()
        codes = np.array([[3, 3, 3], [3, 3, 0], [1, 2, 3]], dtype=np.uint8)
        labels = targets.class_values(codes)
        selected = np.zeros_like(labels)
        y_class = targets.outcome_classes[0, 3]
        selected[0, y_class] = True
        selected[2, y_class] = True
        remaining = targets.erase_true_classes(codes, selected)
        remaining_sources = np.count_nonzero(remaining[0])
        self.assertEqual(remaining_sources, 2)
        changed_sources = remaining != codes
        self.assertTrue(np.all(remaining[changed_sources] == 0))
        np.testing.assert_array_equal(remaining[1], codes[1])
        action = targets.correction_effect(selected)
        for shot in range(len(codes)):
            original_detectors, original_logical = literal_effect(circuit, codes[shot])
            residual_detectors, residual_logical = literal_effect(circuit, remaining[shot])
            detector_change = original_detectors ^ residual_detectors
            logical_change = original_logical ^ residual_logical
            expected_detectors = action.detectors[shot:shot + 1]
            expected_logical = action.logical[shot:shot + 1]
            np.testing.assert_array_equal(detector_change, expected_detectors)
            np.testing.assert_array_equal(logical_change, expected_logical)

    def test_even_class_parity_does_not_authorize_a_positive_prediction(self):
        _, _, targets = bell_fixture()
        codes = np.array([[3, 3, 0]], dtype=np.uint8)
        selected = np.zeros((1, targets.class_count), dtype=bool)
        y_class = targets.outcome_classes[0, 3]
        selected[0, y_class] = True
        with self.assertRaisesRegex(ValueError, "true class subset"):
            targets.erase_true_classes(codes, selected)

    def test_different_physical_locations_with_the_same_effect_share_one_class(self):
        _, _, targets = bell_fixture(2)
        self.assertEqual(targets.outcome_classes[0, 1], targets.outcome_classes[1, 1])
        codes = np.array([[1, 1]], dtype=np.uint8)
        labels = targets.class_values(codes)
        self.assertFalse(np.any(labels))

    def test_identical_detector_signatures_with_different_logicals_are_unsupervised(self):
        circuit = stim.Circuit("""
            R 0 1
            X_ERROR(.1) 0
            X_ERROR(.1) 1
            M 0 1
            DETECTOR rec[-2] rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-2]
        """)
        response = compile_noise_responses(circuit)
        targets = AtomicEffectTargets(response)
        codes = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        labels = targets.class_values(codes)
        self.assertFalse(np.any(labels))

    def test_two_qubit_outcome_is_one_complete_class(self):
        circuit, _, targets = bell_fixture(1, channel="DEPOLARIZE2")
        codes = np.array([[9]], dtype=np.uint8)
        labels = targets.class_values(codes)
        self.assertEqual(np.count_nonzero(labels), 1)
        effect = targets.correction_effect(labels)
        detectors, logical = literal_effect(circuit, codes[0])
        np.testing.assert_array_equal(effect.detectors, detectors)
        np.testing.assert_array_equal(effect.logical, logical)

    def test_representative_source_reconstructs_each_supervised_class(self):
        circuit, _, targets = bell_fixture()
        for class_index in np.flatnonzero(targets.supervised_classes):
            location = targets.representative_locations[class_index]
            code = targets.representative_codes[class_index]
            codes = np.zeros((1, 3), dtype=np.uint8)
            codes[0, location] = code
            labels = targets.class_values(codes)
            self.assertTrue(labels[0, class_index])
            effect = targets.correction_effect(labels)
            detectors, logical = literal_effect(circuit, codes[0])
            np.testing.assert_array_equal(effect.detectors, detectors)
            np.testing.assert_array_equal(effect.logical, logical)

    def test_noiseless_source_table_has_only_an_empty_class(self):
        _, _, targets = bell_fixture(0)
        codes = np.zeros((2, 0), dtype=np.uint8)
        labels = targets.class_values(codes)
        self.assertEqual(labels.shape, (2, 1))
        self.assertFalse(np.any(labels))

    def test_source_without_detectors_or_observables_has_no_supervised_class(self):
        circuit = stim.Circuit("R 0\nX_ERROR(.1) 0\nM 0")
        response = compile_noise_responses(circuit)
        targets = AtomicEffectTargets(response)
        codes = np.array([[1]], dtype=np.uint8)
        labels = targets.class_values(codes)
        effect = targets.correction_effect(labels)
        self.assertFalse(np.any(labels))
        self.assertEqual(effect.detectors.shape, (1, 0))
        self.assertEqual(effect.logical.shape, (1, 0))

    def test_class_priors_sum_exclusive_branches_before_independent_channels(self):
        _, _, targets = bell_fixture(1, channel="DEPOLARIZE2")
        class_index = targets.outcome_classes[0, 9]
        priors = targets.class_priors()
        self.assertAlmostEqual(priors[class_index], 4 * .1 / 15)
        _, _, repeated = bell_fixture(3)
        class_index = repeated.outcome_classes[0, 3]
        expected = (1 - (1 - 2 * .1 / 3) ** 3) / 2
        self.assertAlmostEqual(repeated.class_priors()[class_index], expected)


if __name__ == "__main__":
    unittest.main()
