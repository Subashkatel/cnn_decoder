"""Combine Noah's physical circuits with whole-effect class labels and local outputs."""

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import ClassVar

import numpy as np

from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING, ATOMIC_EMBEDDING
from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDINGS, AtomicEmbedding
from training_data.planar_488.atomic_layout import GeometryRegistry, UNIVERSAL_PALETTE_DISTANCES
from training_data.planar_488.atomic_layout import UNIVERSAL_PALETTE_ROUNDS, apply_template_slot_map
from training_data.planar_488.atomic_layout import assign_colored_slots, build_template_slot_map
from training_data.planar_488.atomic_layout import serialize_template_slot_map
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA, AtomicEffectTargets
from training_data.planar_488.categorical_noise import sample_noise_codes
from training_data.planar_488.generator import TrainingCase, build_training_case
from training_data.planar_488.native_corrections import (
    DETERMINISTIC_RECORD_PLACEMENT,
    RECORD_PLACEMENTS,
    NativeCorrectionLayout,
)
from training_data.planar_488.noise_response import NoiseResponseTable, compile_noise_responses


MEMORY_CASES = (("X", 0), ("X", 1), ("Z", 0), ("Z", 1))


@dataclass(frozen=True)
class AtomicTrainingBatch:
    """Nine input channels and labels ordered by the case's valid class indices.

    Labels have axes (shot, valid class), rather than a dense image. The
    model's dense outputs must be read at this case's class marker positions.
    Source codes and logical truth are training and evaluation information.
    They are not inputs to neural inference.
    """

    inputs: np.ndarray
    labels: np.ndarray
    source_codes: np.ndarray
    detectors: np.ndarray
    logical: np.ndarray
    schema: ClassVar[str] = ATOMIC_TARGET_SCHEMA
    embedding: ClassVar[str] = ATOMIC_EMBEDDING


@dataclass(frozen=True)
class AtomicTrainingCase:
    """Own the class representation while reusing the complete native physics."""

    physical_case: TrainingCase
    response: NoiseResponseTable
    input_layout: NativeCorrectionLayout
    targets: AtomicEffectTargets
    layout: AtomicEmbedding
    valid_class_indices: np.ndarray
    output_slots: int
    embedding: str = ATOMIC_EMBEDDING
    schema: ClassVar[str] = ATOMIC_TARGET_SCHEMA

    @property
    def marker_positions(self):
        return self.layout.marker_positions[self.valid_class_indices]

    def encode_codes(self, source_codes):
        """Encode supplied complete faults into detector inputs and class labels."""
        codes = self.response.validate_codes(source_codes)
        physical = self.response.evaluate_codes(codes)
        inputs = self.input_layout.encode_inputs(physical.detectors)
        all_class_values = self.targets.class_values(codes)
        labels = all_class_values[:, self.valid_class_indices]
        return AtomicTrainingBatch(
            inputs=inputs,
            labels=labels,
            source_codes=codes.copy(),
            detectors=physical.detectors,
            logical=physical.logical,
        )

    def sample(self, *, shots: int, seed: int):
        """Draw categorical source outcomes with the NumPy reference sampler."""
        codes = sample_noise_codes(self.response.locations, shots=shots, seed=seed)
        return self.encode_codes(codes)

    def _full_class_values(self, selected_classes):
        selected = np.asarray(selected_classes)
        if selected.ndim != 2 or selected.shape[1] != len(self.valid_class_indices):
            raise ValueError("Select classes with axes (shot, valid class)")
        if selected.dtype != bool:
            raise ValueError("Atomic class selections must be Boolean")
        full = np.zeros((len(selected), self.targets.class_count), dtype=bool)
        full[:, self.valid_class_indices] = selected
        return full

    def correction_effect(self, selected_classes):
        """Apply arbitrary predictions using their complete detector and logical effects."""
        full = self._full_class_values(selected_classes)
        return self.targets.correction_effect(full)

    def erase_true_classes(self, source_codes, selected_classes):
        """Check known labels by removing whole actual source outcomes."""
        full = self._full_class_values(selected_classes)
        return self.targets.erase_true_classes(source_codes, full)


def build_atomic_training_cases(
    distance,
    rounds,
    probability,
    *,
    embedding=ATOMIC_EMBEDDING,
    template_slot_map=None,
    output_slots=None,
    record_placement=DETERMINISTIC_RECORD_PLACEMENT,
):
    """Build all four memory cases directly from bundled source and Stim responses.

    CPU setup compiles physical responses and complete source correction
    classes. Every returned case uses the same output channel count, with its
    own valid class positions. Physical noise and all native flag inputs remain.
    When template_slot_map is provided with ATOMIC_COLORED_EMBEDDING, the
    canonical cross-distance slot palette is applied directly.
    """
    if embedding not in ATOMIC_EMBEDDINGS:
        raise ValueError(f"Unsupported atomic embedding: {embedding}")
    if record_placement not in RECORD_PLACEMENTS:
        raise ValueError(f"Unsupported record_placement: {record_placement}")
    deterministic = record_placement == DETERMINISTIC_RECORD_PLACEMENT
    registry = None if embedding == ATOMIC_COLORED_EMBEDDING else GeometryRegistry()
    cases = []
    for basis, phase in MEMORY_CASES:
        physical = build_training_case(distance, rounds, basis, phase, probability)
        response = compile_noise_responses(physical.circuit)
        # Reuse the native input channels; atomic output markers are built separately.
        input_layout = NativeCorrectionLayout(physical, deterministic_tie_break=deterministic)
        targets = AtomicEffectTargets(response)
        context = {"basis": basis, "start_phase": phase}
        layout = AtomicEmbedding(
            targets, input_layout.detector_positions, input_layout.base_inputs,
            registry, context, radius=6,
        )
        valid_classes = np.flatnonzero(layout.eligible)
        case = AtomicTrainingCase(
            physical_case=physical,
            response=response,
            input_layout=input_layout,
            targets=targets,
            layout=layout,
            valid_class_indices=valid_classes,
            output_slots=layout.slot_count,
            embedding=embedding,
        )
        cases.append(case)
    if embedding == ATOMIC_COLORED_EMBEDDING:
        if template_slot_map is not None:
            common_output_slots = apply_template_slot_map(
                [case.layout for case in cases], template_slot_map, slot_count=output_slots,
            )
        else:
            common_output_slots = assign_colored_slots([case.layout for case in cases])
    else:
        if registry.conflicting_keys:
            conflict_count = len(registry.conflicting_keys)
            raise ValueError(f"Atomic local geometry has {conflict_count} conflicting output-slot meanings")
        common_output_slots = max(case.output_slots for case in cases)
    if common_output_slots == 0:
        raise ValueError("The physical setup has no eligible local correction classes")
    return [replace(case, output_slots=common_output_slots) for case in cases]


@lru_cache(maxsize=4)
def build_universal_template_palette(
    distances=UNIVERSAL_PALETTE_DISTANCES,
    rounds=UNIVERSAL_PALETTE_ROUNDS,
    probability=0.001,
):
    """Build the canonical universal template -> slot palette covering all d = 4L - 1 >= 7, r >= 3."""
    all_layouts = []
    for distance in distances:
        for basis, phase in MEMORY_CASES:
            physical = build_training_case(distance, rounds, basis, phase, probability)
            response = compile_noise_responses(physical.circuit)
            input_layout = NativeCorrectionLayout(physical)
            targets = AtomicEffectTargets(response)
            layout = AtomicEmbedding(
                targets, input_layout.detector_positions, input_layout.base_inputs,
                None, {"basis": basis, "start_phase": phase}, radius=6,
            )
            all_layouts.append(layout)
    template_slot, slot_count = build_template_slot_map(all_layouts)
    serialized = serialize_template_slot_map(template_slot, slot_count=slot_count)
    return template_slot, slot_count, serialized
