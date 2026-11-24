"""Partial targets preserve the original categorical channel and full D/L effect."""

from types import SimpleNamespace
import unittest

import numpy as np
import stim

from tests.test_noise_response import inject_source_codes
from training_data.planar_488.native_sampling import build_native_training_case
from training_data.planar_488.noise_response import compile_noise_responses
from training_data.planar_488.pauli_factor_targets import PauliFactorTargets


def bell_targets(channel):
    """Expose X and Z separately while Y needs both native actions."""
    circuit = stim.Circuit(f"""
        R 0 1
        H 0
        CX 0 1
        {channel}(0.1) 0
        CX 0 1
        H 0
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """)
    response = compile_noise_responses(circuit)
    layout = SimpleNamespace(
        case=SimpleNamespace(circuit=circuit),
        head_positions=np.array([[0, 0, 0, 0], [1, 0, 0, 1]]),
        detector_effects=np.eye(2, dtype=bool),
        logical_effects=np.array([[True], [False]]),
    )
    return PauliFactorTargets(response, layout)


class PauliFactorTargetTests(unittest.TestCase):
    def test_depolarizing_y_can_leave_a_valid_partial_residual(self):
        targets = bell_targets("DEPOLARIZE1")
        codes = np.array([[3]], dtype=np.uint8)
        np.testing.assert_array_equal(targets.valid_head_values(codes), [[True, True]])
        selected = np.array([[True, False]])
        remaining = targets.remaining_codes(codes, selected)
        np.testing.assert_array_equal(remaining, [[1]])
        original = targets.response.evaluate_codes(codes)
        residual = targets.response.evaluate_codes(remaining)
        np.testing.assert_array_equal(original.detectors ^ selected, residual.detectors)
        np.testing.assert_array_equal(original.logical ^ [[True]], residual.logical)

    def test_fixed_y_cannot_be_split_into_an_outcome_absent_from_its_channel(self):
        targets = bell_targets("Y_ERROR")
        codes = np.array([[3]], dtype=np.uint8)
        self.assertFalse(np.any(targets.valid_head_values(codes)))
        np.testing.assert_array_equal(targets.remaining_codes(codes), codes)

    def test_a_complete_source_match_takes_precedence_over_its_factors(self):
        original = bell_targets("DEPOLARIZE1")
        layout = original.layout
        layout.head_positions = np.array([[0, 0, 0, 0], [1, 0, 0, 1], [2, 0, 0, 2]])
        layout.detector_effects = np.array([[True, False], [False, True], [True, True]])
        layout.logical_effects = np.array([[True], [False], [True]])
        targets = PauliFactorTargets(original.response, layout)
        codes = np.array([[3]], dtype=np.uint8)
        np.testing.assert_array_equal(targets.valid_head_values(codes), [[False, False, True]])
        np.testing.assert_array_equal(targets.remaining_codes(codes), [[0]])

    def test_false_predictions_have_no_guaranteed_factor_witness(self):
        targets = bell_targets("DEPOLARIZE1")
        with self.assertRaisesRegex(ValueError, "Only true target subsets"):
            targets.remaining_codes(np.array([[0]], dtype=np.uint8), [[True, False]])

    def test_native_true_subsets_have_channel_valid_physical_witnesses(self):
        case = build_native_training_case(3, 3, "Z", 1, .003, target_protocol="pauli_factor")
        batch = case.sample(shots=64, seed=27182855000100)
        labels = case.targets.valid_head_values(batch.source_codes)
        random = np.random.default_rng(27182855000200)
        selected = labels & (random.random(labels.shape) < .5)
        remaining = case.targets.remaining_codes(batch.source_codes, selected)
        self.assertFalse(np.any(remaining & ~batch.source_codes))
        residual = case.response.evaluate_codes(remaining)
        selected_labels = case.layout.encode_labels(selected)
        effect = case.layout.correction_effect(selected_labels)
        np.testing.assert_array_equal(batch.detectors ^ effect.detectors, residual.detectors)
        np.testing.assert_array_equal(batch.logical ^ effect.logical, residual.logical)
        self.assertEqual(batch.schema, "planar_488_pauli_factor_targets_v1")
        self.assertEqual(batch.labels.dtype, np.float32)

    def test_every_joint_outcome_agrees_with_independent_stim_injection(self):
        case = build_native_training_case(3, 3, "Z", 1, .003, target_protocol="pauli_factor")
        pair_locations = [index for index, location in enumerate(case.response.locations)
                          if location.channel == "DEPOLARIZE2"]
        selected_locations = (pair_locations[0], pair_locations[len(pair_locations) // 2], pair_locations[-1])
        codes = np.zeros((45, len(case.response.locations)), dtype=np.uint8)
        for group, location in enumerate(selected_locations):
            first = group * 15
            codes[first:first + 15, location] = np.arange(1, 16)
        batch = case.encode_codes(codes)
        effect = case.layout.correction_effect(batch.labels)
        remaining = case.targets.remaining_codes(codes)
        residual = case.response.evaluate_codes(remaining)
        for index, source_codes in enumerate(codes):
            injected = inject_source_codes(case.physical_case.circuit, source_codes)
            sampler = injected.compile_detector_sampler()
            detectors, logical = sampler.sample(1, separate_observables=True)
            np.testing.assert_array_equal(detectors[0] ^ effect.detectors[index], residual.detectors[index])
            np.testing.assert_array_equal(logical[0] ^ effect.logical[index], residual.logical[index])


if __name__ == "__main__":
    unittest.main()
