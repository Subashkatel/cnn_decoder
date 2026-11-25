"""Bind atomic checkpoints to circuit effects, source classes and input geometry."""

from training_data.planar_488.native_setup_cache import array_fingerprint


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
