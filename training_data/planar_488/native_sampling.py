"""Compose full physical sampling, versioned native targets, and model tensors."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from training_data.planar_488.categorical_noise import sample_noise_codes
from training_data.planar_488.generator import TrainingCase, build_training_case
from training_data.planar_488.native_corrections import NATIVE_CORRECTION_EMBEDDING, NativeCorrectionLayout
from training_data.planar_488.noise_response import NoiseResponseTable, compile_noise_responses
from training_data.planar_488.native_protocol import native_target_schema
from training_data.planar_488.pauli_factor_targets import PauliFactorTargets
from training_data.planar_488.propagated_round_targets import PropagatedRoundTargets
from training_data.planar_488.whole_fault_targets import WHOLE_FAULT_SCHEMA, WholeFaultTargets


@dataclass(frozen=True)
class NativeTrainingBatch:
    """Model tensors plus the complete physical sources, detectors, and logicals."""

    inputs: np.ndarray
    labels: np.ndarray
    target_mask: np.ndarray
    source_codes: np.ndarray
    detectors: np.ndarray
    logical: np.ndarray
    schema: str = WHOLE_FAULT_SCHEMA
    embedding: ClassVar[str] = NATIVE_CORRECTION_EMBEDDING


@dataclass(frozen=True)
class NativeTrainingCase:
    """Compile deterministic circuit setup once; sample new physical shots later."""

    physical_case: TrainingCase
    response: NoiseResponseTable
    layout: NativeCorrectionLayout
    targets: WholeFaultTargets | PauliFactorTargets | PropagatedRoundTargets
    embedding: ClassVar[str] = NATIVE_CORRECTION_EMBEDDING

    @property
    def schema(self) -> str:
        return self.targets.schema

    def encode_codes(self, source_codes) -> NativeTrainingBatch:
        """Derive labels without removing unmatched faults from the model inputs."""
        codes = self.response.validate_codes(source_codes)
        physical = self.response.evaluate_codes(codes)
        inputs = self.layout.encode_inputs(physical.detectors)
        labels = self.targets.labels_from_codes(codes)
        return NativeTrainingBatch(
            inputs=inputs,
            labels=labels,
            target_mask=self.layout.target_mask,
            source_codes=codes.copy(),
            detectors=physical.detectors,
            logical=physical.logical,
            schema=self.schema,
        )

    def sample(self, *, shots: int, seed: int) -> NativeTrainingBatch:
        """Sample full categorical channels using the NumPy reference generator."""
        codes = sample_noise_codes(self.response.locations, shots=shots, seed=seed)
        return self.encode_codes(codes)


def build_native_training_case(
    distance: int, rounds: int, basis: str, start_phase: int, probability: float,
    *, target_protocol: str = "whole_fault",
) -> NativeTrainingCase:
    """Build from bundled Noah circuits; no saved simulation files are needed."""
    native_target_schema(target_protocol)
    physical_case = build_training_case(distance, rounds, basis, start_phase, probability)
    response = compile_noise_responses(physical_case.circuit)
    layout = NativeCorrectionLayout(physical_case)
    target_types = {
        "whole_fault": WholeFaultTargets,
        "pauli_factor": PauliFactorTargets,
        "propagated_round_prototype": PropagatedRoundTargets,
    }
    target_type = target_types[target_protocol]
    targets = target_type(response, layout)
    return NativeTrainingCase(
        physical_case=physical_case,
        response=response,
        layout=layout,
        targets=targets,
    )
