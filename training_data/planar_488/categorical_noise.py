"""Sample the native circuit's Pauli channels without dropping correlations."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import stim


FIXED_PAULI_CODES = {"X_ERROR": 1, "Z_ERROR": 2, "Y_ERROR": 3}
DEPOLARIZING_CODE_COUNTS = {"DEPOLARIZE1": 3, "DEPOLARIZE2": 15}
SUPPORTED_CHANNELS = set(FIXED_PAULI_CODES) | set(DEPOLARIZING_CODE_COUNTS)
MEASUREMENT_GATES = {"M", "MX", "MY", "MR", "MRX", "MRY"}


@dataclass(frozen=True)
class PauliNoiseLocation:
    """One independent channel, addressed in the flattened physical circuit.

    Codes use two bits per qubit: bit 0 is X and bit 1 is Z, so Y is 3.
    The second qubit of a two-qubit channel occupies bits 2 and 3. A joint
    two-qubit channel chooses one code; its qubits are not sampled separately.
    """

    instruction_index: int
    qubits: tuple[int, ...]
    channel: str
    probability: float

    @property
    def nonidentity_codes(self) -> tuple[int, ...]:
        """The channel's complete Pauli outcomes, without splitting joint faults."""
        if self.channel in FIXED_PAULI_CODES:
            return (FIXED_PAULI_CODES[self.channel],)
        count = DEPOLARIZING_CODE_COUNTS[self.channel]
        return tuple(range(1, count + 1))

    def __post_init__(self):
        if self.channel not in SUPPORTED_CHANNELS:
            raise ValueError(f"Unsupported noise channel: {self.channel}")
        if not np.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("Noise probability must be finite and between zero and one")
        required_qubits = 2 if self.channel == "DEPOLARIZE2" else 1
        if len(self.qubits) != required_qubits:
            raise ValueError("Noise location has the wrong number of physical qubits")


def extract_noise_locations(circuit: stim.Circuit) -> list[PauliNoiseLocation]:
    """Expand parallel targets into independent one- or two-qubit channels."""
    locations = []
    for instruction_index, instruction in enumerate(circuit.flattened()):
        name = instruction.name
        arguments = instruction.gate_args_copy()
        if name in MEASUREMENT_GATES:
            if arguments and arguments[0] != 0:
                raise ValueError("Represent measurement noise as an explicit native Pauli channel")
            continue
        if name not in SUPPORTED_CHANNELS:
            gate = stim.gate_data(name)
            if gate.is_noisy_gate:
                raise ValueError(f"Unsupported noise channel: {name}")
            continue
        targets = instruction.targets_copy()
        qubits = tuple(target.value for target in targets)
        group_size = 2 if name == "DEPOLARIZE2" else 1
        for start in range(0, len(qubits), group_size):
            location_qubits = qubits[start:start + group_size]
            location = PauliNoiseLocation(
                instruction_index=instruction_index,
                qubits=location_qubits,
                channel=name,
                probability=arguments[0],
            )
            locations.append(location)
    return locations


def noise_codes_from_uniforms(
    locations: Sequence[PauliNoiseLocation], uniforms: np.ndarray,
) -> np.ndarray:
    """Map independent [0, 1) draws to categorical physical Pauli codes.

    A depolarizing location assigns mass p/3 or p/15 to each nonidentity code
    and mass 1-p to identity. X/Y/Z channels assign all error mass to one code.
    The returned axes are (shot, location).
    """
    draws = np.asarray(uniforms, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != len(locations):
        raise ValueError("Uniform draws must have shape (shot, noise location)")
    valid = np.isfinite(draws) & (draws >= 0) & (draws < 1)
    if not np.all(valid):
        raise ValueError("Uniform draws must be finite values in [0, 1)")
    probabilities = np.array([site.probability for site in locations])
    active = draws < probabilities[None, :]
    relative = np.zeros_like(draws)
    np.divide(draws, probabilities[None, :], out=relative, where=probabilities[None, :] > 0)
    relative[~active] = 0
    code_counts = [DEPOLARIZING_CODE_COUNTS.get(site.channel, 1) for site in locations]
    scaled = relative * np.array(code_counts)[None, :]
    ordinal_codes = np.floor(scaled).astype(np.uint8)
    ordinal_codes += 1
    codes = np.where(active, ordinal_codes, 0).astype(np.uint8)
    for column, location in enumerate(locations):
        if location.channel in FIXED_PAULI_CODES:
            fixed_code = FIXED_PAULI_CODES[location.channel]
            codes[:, column] = np.where(active[:, column], fixed_code, 0)
    return codes


def sample_noise_codes(
    locations: Sequence[PauliNoiseLocation], *, shots: int, seed: int,
) -> np.ndarray:
    """Draw channels independently while retaining each channel's joint Pauli."""
    if shots < 1:
        raise ValueError("Use a positive number of noise samples")
    generator = np.random.default_rng(seed)
    uniforms = generator.random((shots, len(locations)))
    return noise_codes_from_uniforms(locations, uniforms)
