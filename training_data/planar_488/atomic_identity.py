"""Bind atomic checkpoints to circuit effects, source classes and input geometry."""

import hashlib


from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING, deserialize_template_slot_map
from training_data.planar_488.native_corrections import NATIVE_INPUT_COUNT


def array_fingerprint(values) -> dict:
    digest = hashlib.sha256(values.tobytes()).hexdigest()
    return {"shape": list(values.shape), "dtype": str(values.dtype), "sha256": digest}


def require_compatible_palette(saved_palette: dict, cases) -> None:
    """Verify every case's colored slots match a universal checkpoint's template palette."""
    if not cases:
        raise ValueError("Universal palette validation requires at least one case")
    template_slot, slot_count = deserialize_template_slot_map(saved_palette)
    for case in cases:
        if case.embedding != ATOMIC_COLORED_EMBEDDING:
            raise ValueError("Universal palette checkpoints require colored atomic cases")
        if case.output_slots != slot_count:
            raise ValueError("Case output slot count differs from universal palette")
        if case.input_layout.base_inputs.shape[0] != NATIVE_INPUT_COUNT:
            raise ValueError("Case input channel count differs from NATIVE_INPUT_COUNT")
        for class_index, template in case.layout.templates.items():
            if template_slot.get(template) != int(case.layout.marker_positions[class_index, 0]):
                raise ValueError("Case template slot assignment differs from universal palette")


def require_same_case_meanings(source_cases, requested_cases):
    """Allow noise changes only when every detector and correction meaning agrees."""
    if source_cases is None or len(source_cases) != len(requested_cases):
        raise ValueError("A complete atomic case identity is required")
    for source, requested in zip(source_cases, requested_cases, strict=True):
        source_meanings = dict(source)
        requested_meanings = dict(requested)
        source_meanings.pop("circuit_sha256")
        requested_meanings.pop("circuit_sha256")
        if source_meanings != requested_meanings:
            raise ValueError("Different physical effects or atomic class meanings")


def case_fingerprints(cases):
    """Identify semantic arrays independently of archive bytes or checkout paths."""
    records = []
    for case in cases:
        physical = case.physical_case
        arrays = {
            "component_locations": case.response.component_locations,
            "component_masks": case.response.component_masks,
            "detector_effects": case.response.detector_effects,
            "logical_effects": case.response.logical_effects,
            "packed_class_effects": case.targets.packed_effects,
            "outcome_classes": case.targets.outcome_classes,
            "valid_class_indices": case.valid_class_indices,
            "marker_positions": case.marker_positions,
            "base_inputs": case.input_layout.base_inputs,
            "detector_positions": case.input_layout.detector_positions,
        }
        fingerprints = {}
        for name, values in arrays.items():
            fingerprints[name] = array_fingerprint(values)
        records.append({
            "basis": physical.basis, "start_phase": physical.start_phase,
            "circuit_sha256": case.response.circuit_sha256,
            "output_slots": case.output_slots, "arrays": fingerprints,
        })
    return records
