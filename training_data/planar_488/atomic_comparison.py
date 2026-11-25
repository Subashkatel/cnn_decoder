"""Validate atomic comparison metadata without importing Torch or a GPU backend."""

import json
from pathlib import Path

from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDING
from training_data.planar_488.atomic_sampling import MEMORY_CASES
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.reports import file_hash


ATOMIC_COMPARISON_SCHEMA = "planar_488_atomic_comparison_v1"
ATOMIC_POLICIES = {
    "abstain": 1., "atomic_050": .5, "atomic_090": .9,
    "atomic_099": .99, "atomic_0999": .999,
}
PHYSICAL_COHORT_FIELDS = (
    "distance", "rounds", "probability", "seed_base", "chunk_size", "inference_batch_size",
)


def validate_atomic_format(record):
    """Keep complete-class records separate from native four-head target formats."""
    if record.get("comparison_schema") != ATOMIC_COMPARISON_SCHEMA:
        raise ValueError("Unsupported atomic comparison schema")
    if record.get("training_schema") != ATOMIC_TARGET_SCHEMA:
        raise ValueError("Comparison requires complete atomic class targets")
    if record.get("embedding") != ATOMIC_EMBEDDING:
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
