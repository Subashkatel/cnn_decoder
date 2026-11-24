"""Native comparison manifests and validation-only correction policy choices."""

import json
from pathlib import Path

from training_data.planar_488.native_corrections import NATIVE_CORRECTION_EMBEDDING
from training_data.planar_488.native_execution import native_execution
from training_data.planar_488.native_protocol import native_target_protocol, native_target_schema
from training_data.reports import file_hash


NATIVE_COMPARISON_SCHEMA = "planar_488_native_comparison_v1"
NATIVE_MEMORY_CASES = (("X", 0), ("X", 1), ("Z", 0), ("Z", 1))
NATIVE_CORRECTION_POLICIES = {
    "abstain": {"spatial": 1., "temporal": 1.},
    "both_050": {"spatial": .5, "temporal": .5},
    "complete_only_050": {
        "spatial": .5,
        "temporal": .5,
        "acceptance": "all_native_residual_detectors_zero",
    },
    "both_090": {"spatial": .9, "temporal": .9},
    "both_095": {"spatial": .95, "temporal": .95},
    "both_099": {"spatial": .99, "temporal": .99},
    "both_0999": {"spatial": .999, "temporal": .999},
    "spatial_095_measurement_099": {"spatial": .95, "temporal": .99},
    "spatial_099_measurement_095": {"spatial": .99, "temporal": .95},
}


def validate_native_format(record):
    """A geometric layout alone cannot distinguish different correction targets."""
    protocol = native_target_protocol(record.get("training_schema"))
    if record.get("embedding") != NATIVE_CORRECTION_EMBEDDING:
        raise ValueError("The record has a different native input and correction layout")
    configuration = record.get("configuration")
    if configuration is not None:
        recorded_protocol = configuration.get("target_protocol", "whole_fault")
        native_target_schema(recorded_protocol)
        if protocol != recorded_protocol:
            raise ValueError("Configuration and checkpoint target protocol disagree")


def read_native_training_report(directory: Path):
    report = json.loads((directory / "report.json").read_text())
    validate_native_format(report)
    if report.get("status") != "trained":
        raise ValueError("Native training must complete before comparison")
    return report


def read_frozen_selection(path: Path, training_hash: str):
    """Final data generation requires a completed decision on matching validation data."""
    selection = json.loads(path.read_text())
    if selection.get("comparison_schema") != NATIVE_COMPARISON_SCHEMA:
        raise ValueError("Unsupported native comparison format")
    validate_native_format(selection)
    if selection.get("phase") != "select" or selection.get("status") != "completed":
        raise ValueError("A completed validation selection is required before final testing")
    if selection.get("training_report_sha256") != training_hash:
        raise ValueError("Validation choices belong to a different training report")
    return selection


def selected_policies(selection):
    """Keep both the recommended decision and the best active neural diagnostic."""
    per_checkpoint = {}
    for choice in (selection["selection"], selection.get("neural_selection")):
        if choice is None:
            continue
        policy = choice["policy"]
        if policy not in NATIVE_CORRECTION_POLICIES:
            raise ValueError("Validation selected an unknown native correction policy")
        if choice.get("thresholds") != NATIVE_CORRECTION_POLICIES[policy]:
            raise ValueError("Native correction thresholds changed after validation")
        name = choice["checkpoint"]
        per_checkpoint.setdefault(name, {"abstain": NATIVE_CORRECTION_POLICIES["abstain"]})
        per_checkpoint[name][policy] = NATIVE_CORRECTION_POLICIES[policy]
    return per_checkpoint


def validate_native_prepared(prepared, phase):
    validate_native_format(prepared)
    if prepared.get("comparison_schema") != NATIVE_COMPARISON_SCHEMA:
        raise ValueError("Unsupported native comparison format")
    if prepared.get("status") != "prepared" or prepared.get("phase") != phase:
        raise ValueError("Prepared native samples have an incomplete or incorrect phase")
    if not prepared.get("checkpoints"):
        raise ValueError("Native comparison requires at least one checkpoint")
    for checkpoint in prepared["checkpoints"]:
        checkpoint_format = dict(prepared, configuration=checkpoint.get("configuration"))
        validate_native_format(checkpoint_format)
        cases = [(case["basis"], case["start_phase"]) for case in checkpoint[phase]]
        if tuple(cases) != NATIVE_MEMORY_CASES:
            raise ValueError("Native comparison requires both bases and starting phases")


def validate_final_selection(prepared, selection_path):
    """Refuse retuning or changed validation choices after final trials are generated."""
    if file_hash(selection_path) != prepared.get("selection_report_sha256"):
        raise ValueError("Validation choices changed after final sample generation")
    selection = read_frozen_selection(selection_path, prepared["training_report_sha256"])
    if native_execution(selection) != native_execution(prepared):
        raise ValueError("Inference precision or batch size changed after validation")
    if prepared.get("training_schema") != selection["training_schema"]:
        raise ValueError("Final samples and validation use different target protocols")
    per_checkpoint = selected_policies(selection)
    checkpoints = {entry["name"]: entry for entry in prepared["checkpoints"]}
    if not set(per_checkpoint) <= set(checkpoints):
        raise ValueError("Final samples lack a snapshot selected on validation")
    for choice in (selection["selection"], selection.get("neural_selection")):
        if choice is None:
            continue
        checkpoint = checkpoints[choice["checkpoint"]]
        if choice["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]:
            raise ValueError("Final samples use a different snapshot from validation")
    return selection
