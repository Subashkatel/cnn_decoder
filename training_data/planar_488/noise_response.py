"""Compile exact detector and logical responses to categorical Pauli faults.

Clifford circuits propagate Pauli fault effects linearly over binary parity.
The response basis uses X and Z components, but sampling still selects complete
one- or two-qubit channel outcomes. Component independence is never assumed.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
import stim

from training_data.planar_488.categorical_noise import FIXED_PAULI_CODES
from training_data.planar_488.categorical_noise import SUPPORTED_CHANNELS
from training_data.planar_488.categorical_noise import PauliNoiseLocation
from training_data.planar_488.categorical_noise import extract_noise_locations


@dataclass(frozen=True)
class FaultEffects:
    """Reference-relative detector and observable flips, with shots first."""

    detectors: np.ndarray
    logical: np.ndarray


@dataclass(frozen=True)
class NoiseResponseTable:
    """One response row per X/Z basis component at an actual source location."""

    locations: tuple[PauliNoiseLocation, ...]
    component_locations: np.ndarray
    component_masks: np.ndarray
    detector_effects: np.ndarray
    logical_effects: np.ndarray
    circuit_sha256: str

    def evaluate_codes(self, source_codes: np.ndarray) -> FaultEffects:
        """XOR the component effects of each complete categorical outcome."""
        codes = self.validate_codes(source_codes)
        shots = len(codes)
        detectors = np.zeros((shots, self.detector_effects.shape[1]), dtype=bool)
        logical = np.zeros((shots, self.logical_effects.shape[1]), dtype=bool)
        selected_codes = codes[:, self.component_locations]
        active = (selected_codes & self.component_masks) != 0
        shot_indices, component_indices = np.nonzero(active)
        detector_changes = self.detector_effects[component_indices]
        logical_changes = self.logical_effects[component_indices]
        np.bitwise_xor.at(detectors, shot_indices, detector_changes)
        np.bitwise_xor.at(logical, shot_indices, logical_changes)
        return FaultEffects(detectors=detectors, logical=logical)

    def validate_codes(self, source_codes):
        """Return the integer source matrix after checking each channel's outcomes."""
        codes = np.asarray(source_codes)
        if codes.ndim != 2 or codes.shape[1] != len(self.locations):
            raise ValueError("Source codes must have shape (shot, noise location)")
        if not np.issubdtype(codes.dtype, np.integer):
            raise ValueError("Source codes must be integers")
        if np.any(codes < 0) or np.any(codes > 15):
            raise ValueError("Source codes must be between zero and fifteen")

        allowed = np.zeros((len(self.locations), 16), dtype=bool)
        allowed[:, 0] = True
        for location_index, location in enumerate(self.locations):
            allowed[location_index, location.nonidentity_codes] = True
        location_indices = np.arange(len(self.locations))
        valid = allowed[location_indices, codes]
        if not np.all(valid):
            raise ValueError("A source code is not an outcome of its physical channel")
        return codes


def _component_basis(locations):
    """Use two bits per qubit, X then Z, matching the categorical sampler."""
    component_locations = []
    component_masks = []
    for location_index, location in enumerate(locations):
        if location.channel in FIXED_PAULI_CODES:
            available_bits = FIXED_PAULI_CODES[location.channel]
        else:
            bit_count = 2 * len(location.qubits)
            available_bits = (1 << bit_count) - 1
        for bit_index in range(2 * len(location.qubits)):
            component_mask = 1 << bit_index
            if available_bits & component_mask:
                component_locations.append(location_index)
                component_masks.append(component_mask)
    return (
        np.array(component_locations, dtype=np.int64),
        np.array(component_masks, dtype=np.uint8),
    )


def _simulate_component_batch(
    circuit, locations, component_locations, component_masks, *, simulator_factory=None,
):
    """Inject one deterministic basis component per simulator batch column.

    A factory can wrap the simulator to observe intermediate physical frames
    without replacing Stim's constructor for unrelated response compilations.
    """
    shots = len(component_locations)
    if simulator_factory is None:
        simulator_factory = stim.FlipSimulator
    simulator = simulator_factory(
        batch_size=shots,
        num_qubits=circuit.num_qubits,
        seed=0,
        disable_stabilizer_randomization=True,
    )
    injections = {}
    for shot_index, location_index in enumerate(component_locations):
        location = locations[location_index]
        bit_index = int(component_masks[shot_index]).bit_length() - 1
        qubit_index = bit_index // 2
        qubit = location.qubits[qubit_index]
        pauli = "XZ"[bit_index % 2]
        pauli_injections = injections.setdefault(location.instruction_index, {})
        pauli_injections.setdefault(pauli, []).append((qubit, shot_index))

    mask = np.zeros((circuit.num_qubits, shots), dtype=bool)
    for instruction_index, instruction in enumerate(circuit):
        if instruction.name not in SUPPORTED_CHANNELS:
            simulator.do(instruction)
            continue
        for pauli, positions in injections.get(instruction_index, {}).items():
            qubits, shot_indices = zip(*positions)
            mask[qubits, shot_indices] = True
            simulator.broadcast_pauli_errors(pauli=pauli, mask=mask)
            mask[qubits, shot_indices] = False

    detectors = simulator.get_detector_flips().T
    logical = simulator.get_observable_flips().T
    return FaultEffects(detectors=detectors, logical=logical)


def compile_noise_responses(
    circuit: stim.Circuit, *, component_batch_size: int = 1024,
) -> NoiseResponseTable:
    """Compile physical responses without trajectory labels or external caches.

    Unsupported noise channels are rejected by the shared categorical parser.
    The complete flattened circuit fingerprint includes its noise parameters.
    Batching bounds simulator memory without changing component ordering.
    """
    if component_batch_size < 1:
        raise ValueError("Use a positive component batch size")
    flattened = circuit.flattened()
    locations = tuple(extract_noise_locations(flattened))
    component_locations, component_masks = _component_basis(locations)
    count = len(component_locations)
    detectors = np.zeros((count, flattened.num_detectors), dtype=bool)
    logical = np.zeros((count, flattened.num_observables), dtype=bool)

    for first in range(0, count, component_batch_size):
        last = min(first + component_batch_size, count)
        effects = _simulate_component_batch(
            flattened,
            locations,
            component_locations[first:last],
            component_masks[first:last],
        )
        detectors[first:last] = effects.detectors
        logical[first:last] = effects.logical

    circuit_bytes = str(flattened).encode("utf-8")
    return NoiseResponseTable(
        locations=locations,
        component_locations=component_locations,
        component_masks=component_masks,
        detector_effects=detectors,
        logical_effects=logical,
        circuit_sha256=hashlib.sha256(circuit_bytes).hexdigest(),
    )
