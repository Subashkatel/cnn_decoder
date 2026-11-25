"""Initialize learned atomic weights only when their detector/action meanings agree."""

from training_data.planar_488.jobs.atomic_configuration import ATOMIC_CHECKPOINT_FORMAT
from training_data.planar_488.learning import read_checkpoint
from training_data.reports import file_hash


def initialize_atomic_weights(model, checkpoint_path, expected_sha256, requested_cases):
    """Copy averaged weights and leave optimizer and RNG initialization to the new run.

    Changing noise probabilities changes the physical circuit hash. Transfer
    is allowed only when all physical response components, complete class
    actions, label lookups, native inputs and output marker positions agree.
    """
    if file_hash(checkpoint_path) != expected_sha256:
        raise ValueError("Initial checkpoint checksum differs from the recorded source")
    saved = read_checkpoint(
        checkpoint_path, None, "cpu", checkpoint_format=ATOMIC_CHECKPOINT_FORMAT,
    )
    source_cases = saved["configuration"].get("atomic_cases")
    if source_cases is None or len(source_cases) != len(requested_cases):
        raise ValueError("Initialization requires a complete atomic case identity")
    for source, requested in zip(source_cases, requested_cases, strict=True):
        source_meanings = dict(source)
        requested_meanings = dict(requested)
        source_meanings.pop("circuit_sha256")
        requested_meanings.pop("circuit_sha256")
        if source_meanings != requested_meanings:
            raise ValueError("Initial checkpoint has different physical effects or atomic class meanings")
    weights = saved.get("inference_model", saved["model"])
    model.load_state_dict(weights)
    return {
        "mode": "checkpoint_inference_weights", "sha256": expected_sha256,
        "source_step": saved["step"], "source_configuration": saved["configuration"],
        "optimizer": "fresh", "sampling_and_dropout_RNG": "fresh run seed streams",
    }
