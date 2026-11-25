"""Verify complete-class selections against independent physical fault injections."""

import unittest
from types import SimpleNamespace

import numpy as np
import stim

from training_data.planar_488.atomic_targets import AtomicEffectTargets
from training_data.planar_488.native_protocol import WHOLE_FAULT_SCHEMA
from tests.test_noise_response import inject_source_codes
from training_data.planar_488.noise_response import compile_noise_responses


def bell_fixture(location_count=3):
    circuit = stim.Circuit("""
        R 0 1
        H 0
        CX 0 1
    """)
    for _ in range(location_count):
        circuit.append("DEPOLARIZE1", [0], .1)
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
    groups = np.full((location_count, 16, 2), -1, dtype=np.int64)
    groups[:, 1, 0] = 0
    groups[:, 2, 0] = 1
    groups[:, 3] = [0, 1]
    head_detectors = response.detector_effects[:2]
    head_logical = response.logical_effects[:2]
    targets = AtomicEffectTargets(response, groups, head_detectors, head_logical)
    return circuit, response, targets


def literal_effect(circuit, codes):
    injected = inject_source_codes(circuit, codes)
    sampler = injected.compile_detector_sampler(seed=174645000000001)
    return sampler.sample(1, separate_observables=True)


class AtomicTargetTests(unittest.TestCase):
    def test_partial_native_protocol_is_not_a_complete_source_group_input(self):
        partial_case = SimpleNamespace(schema=WHOLE_FAULT_SCHEMA)
        with self.assertRaisesRegex(ValueError, "complete propagated source groups"):
            AtomicEffectTargets.from_native_case(partial_case)

    def test_y_is_one_atomic_prediction_and_expands_to_both_native_heads(self):
        circuit, _, targets = bell_fixture()
        codes = np.array([[3, 0, 0]], dtype=np.uint8)
        labels = targets.class_values(codes)
        positive_labels = np.count_nonzero(labels)
        self.assertEqual(positive_labels, 1)
        native_heads = targets.expand_native_heads(labels)
        np.testing.assert_array_equal(native_heads, [[True, True]])
        effect = targets.correction_effect(labels)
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

    def test_duplicate_native_representatives_share_one_effect_class(self):
        _, response, _ = bell_fixture(2)
        head_detectors = response.detector_effects[[0, 1, 0]]
        head_logical = response.logical_effects[[0, 1, 0]]
        groups = np.full((2, 16, 2), -1, dtype=np.int64)
        groups[:, 1, 0] = [0, 2]
        groups[:, 2, 0] = 1
        groups[:, 3] = [0, 1]
        targets = AtomicEffectTargets(response, groups, head_detectors, head_logical)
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
        groups = np.full((2, 16, 1), -1, dtype=np.int64)
        groups[:, 1, 0] = [0, 1]
        targets = AtomicEffectTargets(response, groups, response.detector_effects,
                                      response.logical_effects)
        codes = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        labels = targets.class_values(codes)
        self.assertFalse(np.any(labels))


if __name__ == "__main__":
    unittest.main()
