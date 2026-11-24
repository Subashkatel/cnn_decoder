"""Stable names for native target semantics, independent of the tensor layout."""


WHOLE_FAULT_SCHEMA = "planar_488_whole_fault_targets_v1"
PAULI_FACTOR_SCHEMA = "planar_488_pauli_factor_targets_v1"
PROPAGATED_ROUND_SCHEMA = "planar_488_propagated_round_targets_prototype_v1"
NATIVE_TARGET_SCHEMAS = {
    "whole_fault": WHOLE_FAULT_SCHEMA,
    "pauli_factor": PAULI_FACTOR_SCHEMA,
    "propagated_round_prototype": PROPAGATED_ROUND_SCHEMA,
}


def native_target_schema(protocol: str) -> str:
    """Reject unknown labels before sampling or loading a model."""
    if protocol not in NATIVE_TARGET_SCHEMAS:
        raise ValueError("Unknown native target protocol")
    return NATIVE_TARGET_SCHEMAS[protocol]


def native_target_protocol(schema: str) -> str:
    """Resolve only explicitly supported checkpoint semantics."""
    for protocol, supported_schema in NATIVE_TARGET_SCHEMAS.items():
        if schema == supported_schema:
            return protocol
    raise ValueError("The record has different native correction-label semantics")
