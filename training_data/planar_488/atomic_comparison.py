"""Validate atomic comparison metadata without importing Torch or a GPU backend."""

import json
import math
from pathlib import Path

import numpy as np

from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDINGS
from training_data.planar_488.atomic_sampling import MEMORY_CASES
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.planar_488.native_execution import NATIVE_INFERENCE_PRECISIONS, native_execution
from training_data.reports import file_hash


ATOMIC_COMPARISON_SCHEMA = "planar_488_atomic_comparison_v1"
ATOMIC_POLICIES = {
    "abstain": 1., "atomic_050": .5, "atomic_090": .9,
    "atomic_099": .99, "atomic_0999": .999, "complete_050": .5,
}
PHYSICAL_COHORT_FIELDS = (
    "distance", "rounds", "probability", "seed_base", "chunk_size", "inference_batch_size",
)


def resolve_atomic_inference_precision(requested, selection):
    """Use FP32 for new validation and inherit frozen arithmetic for final testing."""
    if requested is not None and requested not in NATIVE_INFERENCE_PRECISIONS:
        raise ValueError("Unsupported atomic inference precision")
    if selection is None:
        return "fp32" if requested is None else requested
    execution = native_execution(selection)
    if execution is None:
        raise ValueError("Selection lacks frozen inference precision")
    precision = execution["inference_precision"]
    if requested is not None and requested != precision:
        raise ValueError("Final inference precision differs from validation")
    return precision


def validate_atomic_format(record):
    """Keep complete-class records separate from native four-head target formats."""
    if record.get("comparison_schema") != ATOMIC_COMPARISON_SCHEMA:
        raise ValueError("Unsupported atomic comparison schema")
    if record.get("training_schema") != ATOMIC_TARGET_SCHEMA:
        raise ValueError("Comparison requires complete atomic class targets")
    if record.get("embedding") not in (*ATOMIC_EMBEDDINGS, "mixed"):
        raise ValueError("Comparison has a different atomic marker layout")


def validate_physical_calls(case, case_index, cohort, role):
    """Independently check each physical RNG call, including the final short batch."""
    shots = cohort["shots_per_case"]
    chunk_size = cohort["chunk_size"]
    count = (shots + chunk_size - 1) // chunk_size
    calls = case["physical_calls"]
    if len(calls) != count or count > 100_000_000:
        raise ValueError("Physical sampling calls are incomplete or exceed their reserved stream")
    stream_index = 3 if role == "selection" else 4
    first_seed = cohort["seed_base"] + stream_index * 1_000_000_000
    first_seed += case_index * 100_000_000
    if case["shots"] != shots or case["seed"] != first_seed or case["chunk_size"] != chunk_size:
        raise ValueError("Physical case has different cohort settings")
    for chunk, call in enumerate(calls):
        first_row = chunk * chunk_size
        expected = {
            "role": role, "chunk": chunk, "first_row": first_row,
            "shots": min(chunk_size, shots - first_row), "seed": first_seed + chunk,
        }
        if call != expected:
            raise ValueError("A physical sampling call has the wrong role, seed or batch size")


def validate_atomic_prepared(prepared, phase):
    """Require one common physical cohort while permitting different training recipes."""
    validate_atomic_format(prepared)
    if phase not in ("validation", "test"):
        raise ValueError("Atomic comparison phase must be validation or test")
    if prepared.get("status") != "prepared" or prepared.get("phase") != phase:
        raise ValueError("Atomic preparation is incomplete or has the wrong phase")
    cohort = prepared["cohort"]
    distance = cohort["distance"]
    if distance < 3 or distance % 4 != 3 or cohort["rounds"] < 1:
        raise ValueError("Physical cohort has invalid native code dimensions")
    if not 0 < cohort["probability"] <= .2:
        raise ValueError("Physical cohort probability must be in (0, .2]")
    if min(cohort["shots_per_case"], cohort["chunk_size"], cohort["inference_batch_size"]) < 1:
        raise ValueError("Cohort and inference batch sizes must be positive")
    if not 0 <= cohort["seed_base"] <= 2**64 - 6_000_000_000:
        raise ValueError("Physical seed namespace does not fit unsigned 64-bit seeds")
    role = "selection" if phase == "validation" else "test"
    if cohort["sample_role"] != role:
        raise ValueError("Physical cohort uses the wrong sample role")
    policies = prepared["policies"]
    if "abstain" not in policies:
        raise ValueError("Atomic comparison must retain raw cleanup")
    for name, threshold in policies.items():
        if name not in ATOMIC_POLICIES or threshold != ATOMIC_POLICIES[name]:
            raise ValueError("Atomic correction policy or threshold changed")
    checkpoints = prepared["checkpoints"]
    if not checkpoints:
        raise ValueError("Atomic comparison requires a checkpoint")
    names = set()
    reference = checkpoints[0][phase]
    shared_fields = ("basis", "start_phase", "shots", "seed", "chunk_size", "circuit_sha256")
    for checkpoint in checkpoints:
        name = checkpoint["name"]
        if not name or Path(name).name != name or name in (".", "..") or name in names:
            raise ValueError("Checkpoint names must be unique directory names")
        names.add(name)
        cases = checkpoint[phase]
        identities = tuple((case["basis"], case["start_phase"]) for case in cases)
        if identities != MEMORY_CASES:
            raise ValueError("Atomic comparison requires all four memory cases in order")
        for case_index, case in enumerate(cases):
            validate_physical_calls(case, case_index, cohort, role)
            for field in shared_fields:
                if case[field] != reference[case_index][field]:
                    raise ValueError("Atomic checkpoints do not share the same physical cohort")


def read_atomic_selection(path):
    """Load one completed validation choice before generating any final histories."""
    selection = json.loads(Path(path).read_text())
    validate_atomic_format(selection)
    if selection.get("status") != "completed" or selection.get("phase") != "select":
        raise ValueError("Final preparation requires completed atomic validation")
    if selection["cohort"]["sample_role"] != "selection":
        raise ValueError("Frozen validation selection uses the wrong physical sample role")
    choice = selection["selection"]
    policy = choice["policy"]
    if policy not in ATOMIC_POLICIES or choice["threshold"] != ATOMIC_POLICIES[policy]:
        raise ValueError("Frozen atomic threshold is unsupported or changed")
    reference = selection.get("reference_preset")
    if choice.get("reference_preset") != reference:
        raise ValueError("Frozen raw reference differs from validation")
    if reference is not None and policy == "abstain" and choice.get("preset") != reference:
        raise ValueError("Frozen abstention uses a different raw reference")
    return selection


def validate_atomic_final_selection(prepared, selection_path):
    """Bind final data to the selected model, policy, physics and inference execution."""
    validate_atomic_prepared(prepared, "test")
    if file_hash(selection_path) != prepared.get("selection_report_sha256"):
        raise ValueError("Validation selection changed after final preparation")
    selection = read_atomic_selection(selection_path)
    for field in PHYSICAL_COHORT_FIELDS:
        if prepared["cohort"][field] != selection["cohort"][field]:
            raise ValueError("Final physics or inference batch settings changed after selection")
    if prepared["execution"] != selection["execution"]:
        raise ValueError("Final inference execution differs from validation")
    choice = selection["selection"]
    checkpoints = prepared["checkpoints"]
    if len(checkpoints) != 1:
        raise ValueError("Final evaluation requires one frozen selected model")
    checkpoint = checkpoints[0]
    if checkpoint["name"] != choice["checkpoint"]:
        raise ValueError("Final evaluation uses a different model")
    if checkpoint["checkpoint_sha256"] != choice["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint weights changed")
    expected_policies = {"abstain": ATOMIC_POLICIES["abstain"]}
    expected_policies[choice["policy"]] = choice["threshold"]
    if prepared["policies"] != expected_policies:
        raise ValueError("Final correction policies differ from frozen validation")
    return selection


def validate_atomic_arrays(circuit, arrays, case, policies):
    """Reject omitted detectors, changed shot order metadata, and incomplete residuals."""
    shapes = {
        "original_detectors": (case["shots"], circuit.num_detectors),
        "original_logical": (case["shots"], circuit.num_observables),
    }
    for policy in policies:
        shapes["detectors__" + policy] = shapes["original_detectors"]
        shapes["logical__" + policy] = shapes["original_logical"]
    if set(arrays) != set(shapes):
        raise ValueError("Atomic residual arrays are incomplete or have unexpected fields")
    for name, shape in shapes.items():
        values = arrays[name]
        if values.dtype != bool or values.shape != shape:
            raise ValueError("Atomic detector/logical array has the wrong shape or dtype: " + name)
    for field in ("policy_predecoder_seconds", "policy_modified_shots"):
        if set(case[field]) != set(policies):
            raise ValueError("Atomic policy accounting is incomplete")
    for policy in policies:
        seconds = case["policy_predecoder_seconds"][policy]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Atomic predecoder time must be finite and nonnegative")
        changed_detectors = arrays["detectors__" + policy] != arrays["original_detectors"]
        changed_logical = arrays["logical__" + policy] != arrays["original_logical"]
        changed = np.any(changed_detectors, axis=1) | np.any(changed_logical, axis=1)
        if int(np.count_nonzero(changed)) != case["policy_modified_shots"][policy]:
            raise ValueError("Atomic modified-shot count differs from the saved residuals")
        if policy == "abstain" and (changed.any() or seconds != 0):
            raise ValueError("Abstention must preserve the original history with zero neural time")


def record_atomic_choices(report, prepared, rule):
    """Rank validation candidates against their declared raw reference.

    The strict rule excludes any observed new failure. The alternative permits
    a net improvement in failures. Both require reliable output and a measured
    time gain before recommending a neural candidate. Neither proves safety on
    the population; a separate frozen test remains necessary.
    Without an explicit reference, each candidate uses its matched backend.
    """
    if rule not in ("no_new_failures", "fewest_failures"):
        raise ValueError("Unknown atomic logical selection rule")
    checkpoints = {entry["name"]: entry for entry in prepared["checkpoints"]}
    reference_preset = report.get("reference_preset")
    active = []
    baselines = {}
    for candidate in report["candidates"]:
        if candidate.get("reference_preset") not in (None, reference_preset):
            raise ValueError("A candidate uses a different raw reference")
        if reference_preset is not None:
            candidate["reference_preset"] = reference_preset
        checkpoint = checkpoints[candidate["checkpoint"]]
        policy = candidate["policy"]
        candidate["threshold"] = prepared["policies"][policy]
        candidate["checkpoint_sha256"] = checkpoint["checkpoint_sha256"]
        candidate["modified_shots"] = sum(
            case["policy_modified_shots"][policy] for case in checkpoint["validation"]
        )
        if policy == "abstain":
            if reference_preset is not None and candidate["preset"] != reference_preset:
                raise ValueError("A raw baseline is mislabeled as another reference")
            key = candidate["checkpoint"], candidate["preset"]
            baselines[key] = candidate
        elif candidate["modified_shots"] > 0:
            active.append(candidate)
    if not baselines:
        raise ValueError("Atomic selection requires a raw cleanup fallback")
    eligible = list(baselines.values())
    for candidate in active:
        baseline_preset = candidate["preset"] if reference_preset is None else reference_preset
        key = candidate["checkpoint"], baseline_preset
        if key not in baselines:
            raise ValueError("An atomic candidate lacks its raw reference")
        baseline = baselines[key]
        summary = candidate["summary"]
        strict_regression = rule == "no_new_failures" and candidate["paired_changes"]["worsened"] > 0
        faster = summary["pipeline_seconds"] < baseline["summary"]["pipeline_seconds"]
        if summary["unreliable"] == 0 and faster and not strict_regression:
            eligible.append(candidate)
    def ranking(candidate):
        summary = candidate["summary"]
        return summary["failures"], summary["pipeline_seconds"]
    report["selection"] = min(eligible, key=ranking)
    report["neural_selection"] = min(active, key=ranking) if active else None
    report["selection_rule"] = rule
