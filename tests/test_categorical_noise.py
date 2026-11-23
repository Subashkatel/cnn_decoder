"""Native noise channels retain categorical two-qubit correlations."""

import unittest

import numpy as np
import stim

from training_data.planar_488.categorical_noise import extract_noise_locations
from training_data.planar_488.categorical_noise import noise_codes_from_uniforms
from training_data.planar_488.categorical_noise import sample_noise_codes


class CategoricalNoiseTests(unittest.TestCase):
    def test_parallel_two_qubit_channels_are_separate_categorical_locations(self):
        circuit = stim.Circuit("H 0\nDEPOLARIZE2(0.25) 0 1 2 3\nX_ERROR(0.1) 4")
        locations = extract_noise_locations(circuit)
        descriptions = [(site.instruction_index, site.qubits, site.channel) for site in locations]
        self.assertEqual(descriptions, [(1, (0, 1), "DEPOLARIZE2"),
                                        (1, (2, 3), "DEPOLARIZE2"),
                                        (2, (4,), "X_ERROR")])

    def test_two_qubit_error_selects_each_nonidentity_pauli_with_equal_mass(self):
        circuit = stim.Circuit("DEPOLARIZE2(0.3) 0 1")
        locations = extract_noise_locations(circuit)
        interval_centers = np.arange(15, dtype=np.float64) + .5
        active_draws = interval_centers * (.3 / 15)
        draws = np.concatenate([active_draws, [.3, .99]])
        codes = noise_codes_from_uniforms(locations, draws[:, None])
        expected = np.concatenate([np.arange(1, 16), [0, 0]])
        np.testing.assert_array_equal(codes[:, 0], expected)

    def test_single_qubit_pauli_components_share_the_same_fault_draw(self):
        circuit = stim.Circuit("X_ERROR(0.2) 0\nY_ERROR(0.2) 1\nZ_ERROR(0.2) 2")
        locations = extract_noise_locations(circuit)
        draws = np.array([[.1, .1, .1], [.2, .2, .2]])
        codes = noise_codes_from_uniforms(locations, draws)
        np.testing.assert_array_equal(codes, [[1, 3, 2], [0, 0, 0]])

    def test_zero_probability_and_seeded_sampling_preserve_shapes(self):
        circuit = stim.Circuit("DEPOLARIZE1(0) 0\nDEPOLARIZE2(1) 1 2")
        locations = extract_noise_locations(circuit)
        first = sample_noise_codes(locations, shots=32, seed=27182818284593)
        second = sample_noise_codes(locations, shots=32, seed=27182818284593)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.any(first[:, 0]))
        self.assertTrue(np.all(first[:, 1] > 0))
        self.assertEqual(first.shape, (32, 2))

    def test_unsupported_noise_is_rejected_instead_of_silently_dropped(self):
        circuit = stim.Circuit("PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0")
        with self.assertRaisesRegex(ValueError, "Unsupported noise"):
            extract_noise_locations(circuit)

    def test_measurement_noise_must_be_explicit_in_the_native_model(self):
        circuit = stim.Circuit("M(0.1) 0")
        with self.assertRaisesRegex(ValueError, "measurement noise"):
            extract_noise_locations(circuit)


if __name__ == "__main__":
    unittest.main()
