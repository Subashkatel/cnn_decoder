"""Use the shared NVIDIA CNN backbones with whole-effect output slots and valid-class loss."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as functional

from training_data.planar_488.dependencies import load_nvidia_module
from training_data.planar_488.model import build_predecoder, initialize_output_bias
from training_data.planar_488.native_corrections import NATIVE_INPUT_COUNT


ATOMIC_MODEL_PROFILES = ("wide_context", "cascade_rf13")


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


def build_atomic_predecoder(
    distance, rounds, output_slots, head_priors, *, model_profile="wide_context",
):
    """Construct an RF13 NVIDIA backbone with exact class-prior output biases."""
    priors = np.asarray(head_priors, dtype=np.float64)
    if priors.shape != (output_slots,):
        raise ValueError("Atomic head priors must match the model output channels")
    if not np.all(np.isfinite(priors)) or np.any(priors < 0) or np.any(priors > 1):
        raise ValueError("Atomic head priors must be finite probabilities")
    bounded_priors = np.clip(priors, 1e-7, 1 - 1e-7)
    if model_profile == "wide_context":
        model = build_predecoder(
            distance, rounds, "wide_context",
            input_channels=NATIVE_INPUT_COUNT, output_channels=output_slots,
        )
        initialize_output_bias(model, bounded_priors)
        return model
    if model_profile == "cascade_rf13":
        predecoder_module = load_nvidia_module("model.predecoder")
        configuration = SimpleNamespace(
            distance=distance,
            n_rounds=rounds + 1,
            model=SimpleNamespace(
                input_channels=NATIVE_INPUT_COUNT,
                out_channels=output_slots,
                embed_dim=256,
                num_blocks=6,
                bottleneck_ratio=2,
                kernel_size=3,
                plain_stem=True,
            ),
        )
        model = predecoder_module.PreDecoderModelMemory_Cascade(configuration)
        prior_logits = np.log(bounded_priors / (1 - bounded_priors))
        with torch.no_grad():
            model.output_projection.bias.copy_(torch.from_numpy(prior_logits))
        return model
    raise ValueError(f"Unsupported atomic model profile: {model_profile}")


def atomic_binary_loss(model, sampler, batch, *, bf16=False):
    """Average binary cross entropy only over the case's defined class markers."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        dense_logits = model(batch.inputs)
    valid_logits = sampler.read_logits(dense_logits).float()
    return functional.binary_cross_entropy_with_logits(valid_logits, batch.labels.float())
