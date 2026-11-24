"""Compiled physical fault effects agree with independent Stim injections."""

import unittest

import numpy as np
import stim

from training_data.planar_488.categorical_noise import extract_noise_locations
from training_data.planar_488.categorical_noise import sample_noise_codes
from training_data.planar_488.generator import build_training_case
from training_data.planar_488.noise_response import _simulate_component_batch, compile_noise_responses


class FrameObservation:
    """Observe a circuit boundary while forwarding all simulator operations."""

    def __init__(self, simulator):
        self.simulator = simulator
        self.boundaries = []

    def __getattr__(self, name):
        return getattr(self.simulator, name)

    def do(self, instruction):
        if instruction.name == "TICK":
            x_flips, z_flips, *_ = self.simulator.to_numpy(
                transpose=True, output_xs=True, output_zs=True,
            )
            boundary_x = x_flips.copy()
            boundary_z = z_flips.copy()
            boundary = (boundary_x, boundary_z)
            self.boundaries.append(boundary)
        self.simulator.do(instruction)


def inject_source_codes(circuit, codes):
    """Use probability-one noise so Stim retains the fault-free reference."""
    locations = extract_noise_locations(circuit)
    locations_by_instruction = {}
    for location, code in zip(locations, codes):
        entry = (location, int(code))
        locations_by_instruction.setdefault(location.instruction_index, []).append(entry)

    injected = stim.Circuit()
    pauli_channels = {1: "X_ERROR", 2: "Z_ERROR", 3: "Y_ERROR"}
    for instruction_index, instruction in enumerate(circuit.flattened()):
        if instruction_index not in locations_by_instruction:
            injected.append(instruction)
            continue
        for location, code in locations_by_instruction[instruction_index]:
            for qubit_index, qubit in enumerate(location.qubits):
                pauli_code = (code >> (2 * qubit_index)) & 3
                if pauli_code:
                    injected.append(pauli_channels[pauli_code], [qubit], 1)
    return injected


class NoiseResponseTests(unittest.TestCase):
    def test_frame_observation_preserves_faults_and_allows_nested_compilation(self):
        circuit = stim.Circuit("""
            R 0 1 2
            H 0
            CX 0 1
            DEPOLARIZE2(0.2) 0 1
            TICK
            CX 0 1
            H 0
            X_ERROR(0.1) 2
            M 0 1 2
            DETECTOR rec[-3]
            DETECTOR rec[-2] rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-2]
            OBSERVABLE_INCLUDE(1) rec[-1]
        """)
        expected = compile_noise_responses(circuit)
        original_constructor = stim.FlipSimulator
        observed = []

        def create_observer(**arguments):
            nested = stim.Circuit("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
            nested_response = compile_noise_responses(nested)
            np.testing.assert_array_equal(nested_response.detector_effects, [[True]])
            simulator = original_constructor(**arguments)
            observer = FrameObservation(simulator)
            observed.append(observer)
            return observer

        actual = _simulate_component_batch(
            circuit, expected.locations, expected.component_locations,
            expected.component_masks, simulator_factory=create_observer,
        )
        self.assertIs(stim.FlipSimulator, original_constructor)
        self.assertEqual(len(observed), 1)
        np.testing.assert_array_equal(actual.detectors, expected.detector_effects)
        np.testing.assert_array_equal(actual.logical, expected.logical_effects)
        expected_x = np.zeros((5, 3), dtype=bool)
        expected_x[0, 0] = True
        expected_x[2, 1] = True
        expected_z = np.zeros((5, 3), dtype=bool)
        expected_z[1, 0] = True
        expected_z[3, 1] = True
        observer = observed[0]
        self.assertEqual(len(observer.boundaries), 1)
        x_flips, z_flips = observer.boundaries[0]
        np.testing.assert_array_equal(x_flips, expected_x)
        np.testing.assert_array_equal(z_flips, expected_z)
        measurement_flips = observer.get_measurement_flips()
        measurements = measurement_flips.T
        noiseless = circuit.without_noise()
        converter = noiseless.compile_m2d_converter()
        detectors, logical = converter.convert(measurements=measurements, separate_observables=True)
        np.testing.assert_array_equal(detectors, actual.detectors)
        np.testing.assert_array_equal(logical, actual.logical)

    def test_all_joint_outcomes_reproduce_detector_and_logical_effects(self):
        circuit = stim.Circuit("""
            R 0 1
            H 0
            CX 0 1
            DEPOLARIZE2(0.2) 0 1
            CX 0 1
            H 0
            M 0 1
            DETECTOR rec[-2]
            DETECTOR rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        table = compile_noise_responses(circuit, component_batch_size=1)
        source_codes = np.arange(16, dtype=np.uint8)[:, None]
        effects = table.evaluate_codes(source_codes)

        for shot_index, codes in enumerate(source_codes):
            injected = inject_source_codes(circuit, codes)
            sampler = injected.compile_detector_sampler(seed=27182837000100)
            detectors, logical = sampler.sample(1, separate_observables=True)
            np.testing.assert_array_equal(effects.detectors[shot_index], detectors[0])
            np.testing.assert_array_equal(effects.logical[shot_index], logical[0])

        self.assertTrue(np.any(effects.logical))
        self.assertTrue(np.any(effects.detectors))

    def test_combined_native_faults_match_stim_in_both_bases_and_phases(self):
        for basis in ("X", "Z"):
            for phase in (0, 1):
                with self.subTest(basis=basis, phase=phase):
                    case = build_training_case(3, 3, basis, phase, .003)
                    table = compile_noise_responses(case.circuit)
                    codes = sample_noise_codes(
                        table.locations, shots=4, seed=27182837000200 + phase,
                    )
                    effects = table.evaluate_codes(codes)
                    for shot_index, source_codes in enumerate(codes):
                        injected = inject_source_codes(case.circuit, source_codes)
                        sampler = injected.compile_detector_sampler(seed=27182837000300)
                        detectors, logical = sampler.sample(1, separate_observables=True)
                        np.testing.assert_array_equal(effects.detectors[shot_index], detectors[0])
                        np.testing.assert_array_equal(effects.logical[shot_index], logical[0])

    def test_fixed_y_channel_and_record_feedback_keep_joint_effects(self):
        circuit = stim.Circuit("""
            R 0 1
            Y_ERROR(0.2) 0
            M 0
            CX rec[-1] 1
            M 1
            DETECTOR rec[-2]
            DETECTOR rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        table = compile_noise_responses(circuit)
        codes = np.array([[0], [3]], dtype=np.uint8)
        effects = table.evaluate_codes(codes)
        np.testing.assert_array_equal(effects.detectors, [[False, False], [True, True]])
        np.testing.assert_array_equal(effects.logical, [[False], [True]])
        with self.assertRaisesRegex(ValueError, "not an outcome"):
            table.evaluate_codes(np.array([[1]], dtype=np.uint8))

    def test_component_batching_preserves_order_for_parallel_and_repeated_channels(self):
        circuit = stim.Circuit("""
            R 0 1 2 3
            REPEAT 2 {
                DEPOLARIZE2(0.25) 0 1 2 3
                CX 0 2 1 3
            }
            M 0 1 2 3
            DETECTOR rec[-1] rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-4]
        """)
        single = compile_noise_responses(circuit, component_batch_size=1)
        batched = compile_noise_responses(circuit, component_batch_size=7)
        codes = sample_noise_codes(single.locations, shots=16, seed=27182837000400)
        expected = single.evaluate_codes(codes)
        actual = batched.evaluate_codes(codes)
        np.testing.assert_array_equal(actual.detectors, expected.detectors)
        np.testing.assert_array_equal(actual.logical, expected.logical)
        for shot_index, source_codes in enumerate(codes):
            injected = inject_source_codes(circuit, source_codes)
            sampler = injected.compile_detector_sampler(seed=27182837000500)
            detectors, logical = sampler.sample(1, separate_observables=True)
            np.testing.assert_array_equal(actual.detectors[shot_index], detectors[0])
            np.testing.assert_array_equal(actual.logical[shot_index], logical[0])


if __name__ == "__main__":
    unittest.main()
