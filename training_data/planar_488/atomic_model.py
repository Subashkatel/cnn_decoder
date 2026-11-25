"""Use the shared NVIDIA CNN with whole-effect output slots and valid-class loss."""

import numpy as np
import torch.nn.functional as functional

from training_data.planar_488.model import build_predecoder, initialize_output_bias
from training_data.planar_488.native_corrections import NATIVE_INPUT_COUNT


def output_slot_priors(cases):
    """Average exact physical class priors over valid markers in each output channel."""
    output_slots = cases[0].output_slots
    positive_mass = np.zeros(output_slots, dtype=np.float64)
    marker_counts = np.zeros(output_slots, dtype=np.int64)
    for case in cases:
        if case.output_slots != output_slots:
            raise ValueError("Atomic cases need a shared model output channel count")
        class_priors = case.targets.class_priors()
        slots = case.marker_positions[:, 0]
        probabilities = class_priors[case.valid_class_indices]
        positive_mass += np.bincount(slots, weights=probabilities, minlength=output_slots)
        marker_counts += np.bincount(slots, minlength=output_slots)
    if np.any(marker_counts == 0):
        raise ValueError("An atomic output channel has no defined class markers")
    return positive_mass / marker_counts


def build_atomic_predecoder(distance, rounds, output_slots, head_priors):
    """Construct the qualified six-layer RF13 backbone with class-prior biases."""
    priors = np.asarray(head_priors, dtype=np.float64)
    if priors.shape != (output_slots,):
        raise ValueError("Atomic head priors must match the model output channels")
    if not np.all(np.isfinite(priors)) or np.any(priors < 0) or np.any(priors > 1):
        raise ValueError("Atomic head priors must be finite probabilities")
    model = build_predecoder(
        distance, rounds, "wide_context",
        input_channels=NATIVE_INPUT_COUNT, output_channels=output_slots,
    )
    bounded_priors = np.clip(priors, 1e-7, 1 - 1e-7)
    initialize_output_bias(model, bounded_priors)
    return model


def atomic_binary_loss(model, sampler, batch):
    """Average binary cross entropy only over the case's defined class markers."""
    dense_logits = model(batch.inputs)
    valid_logits = sampler.read_logits(dense_logits)
    return functional.binary_cross_entropy_with_logits(valid_logits, batch.labels.float())
