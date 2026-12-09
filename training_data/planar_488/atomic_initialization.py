"""Initialize learned atomic weights only when their detector/action meanings agree."""

from training_data.planar_488.atomic_identity import require_same_case_meanings
from training_data.planar_488.atomic_inference import read_atomic_checkpoint
from training_data.reports import file_hash


def initialize_atomic_weights(model, checkpoint_path, expected_sha256, requested_cases):
    """Copy averaged weights and leave optimizer and RNG initialization to the new run.

    Changing noise probabilities changes the physical circuit hash. Transfer
    is allowed only when all physical response components, complete class
    actions, label lookups, native inputs and output marker positions agree.
    """
    if file_hash(checkpoint_path) != expected_sha256:
        raise ValueError("Initial checkpoint checksum differs from the recorded source")
    saved = read_atomic_checkpoint(checkpoint_path, None, "cpu")
    source_cases = saved["configuration"].get("atomic_cases")
    require_same_case_meanings(source_cases, requested_cases)
    weights = saved.get("inference_model", saved["model"])
    model.load_state_dict(weights)
    return {
        "mode": "checkpoint_inference_weights", "sha256": expected_sha256,
        "source_step": saved["step"], "source_configuration": saved["configuration"],
        "optimizer": "fresh", "sampling_and_dropout_RNG": "fresh run seed streams",
    }
