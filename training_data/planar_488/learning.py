"""Readable optimizer, prediction, and resumable checkpoint operations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from training_data.planar_488.label_protocol import schema_for_configuration
from training_data.planar_488.model import HEAD_COUNT, masked_binary_loss
from training_data.planar_488.optimization import normalized_configuration
from training_data.planar_488.tensors import EMBEDDING


# Clipping keeps both log terms finite when a stored probability saturates.
PROBABILITY_FLOOR = 1e-7


@dataclass(frozen=True)
class CheckpointFormat:
    """The target semantics and tensor layout required by a checkpoint consumer."""

    training_schema: str
    embedding: str


def expected_checkpoint_format(configuration, checkpoint_format):
    """Legacy callers infer their historical format; new protocols pass it explicitly."""
    if checkpoint_format is not None:
        return checkpoint_format
    if configuration is None:
        raise ValueError("An explicit checkpoint format is required to discover saved settings")
    return CheckpointFormat(schema_for_configuration(configuration), EMBEDDING)


def batch_tensors(batch, device):
    """Move array or tensor inputs, labels, and their shared mask to one device."""
    input_tensor = torch.as_tensor(batch.inputs)
    label_tensor = torch.as_tensor(batch.labels)
    mask_tensor = torch.as_tensor(batch.target_mask)
    inputs = input_tensor.to(device)
    labels = label_tensor.to(device)
    mask = mask_tensor.to(device)
    return inputs, labels, mask


def require_finite(values: torch.Tensor, description: str) -> None:
    """Stop before a nonfinite loss or gradient reaches an update or a report."""
    finite_values = torch.isfinite(values)
    all_finite = torch.all(finite_values)
    if not all_finite.item():
        raise RuntimeError(f"Nonfinite {description}")


def train_one_step(model, optimizer, batch, device, gradient_clip: float = 5.0) -> float:
    """Update weights from one fresh batch and reject nonfinite loss or gradients."""
    model.train()
    inputs, labels, mask = batch_tensors(batch, device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = masked_binary_loss(logits, labels, mask)
    require_finite(loss, "training loss")
    loss.backward()
    parameters = model.parameters()
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=gradient_clip)
    require_finite(gradient_norm, "training gradient")
    optimizer.step()
    return loss.item()


def predict_probabilities(model, batch, device, batch_size: int) -> np.ndarray:
    """Bound GPU memory while retaining the original shot order."""
    model.eval()
    probabilities = np.empty_like(batch.labels)
    shot_count = len(batch.inputs)
    with torch.no_grad():
        for start_index in range(0, shot_count, batch_size):
            stop_index = start_index + batch_size
            end_index = min(stop_index, shot_count)
            input_array = batch.inputs[start_index:end_index]
            input_tensor = torch.from_numpy(input_array)
            device_inputs = input_tensor.to(device)
            logits = model(device_inputs)
            device_probabilities = torch.sigmoid(logits)
            cpu_probabilities = device_probabilities.cpu()
            probabilities[start_index:end_index] = cpu_probabilities.numpy()
    finite_probabilities = np.isfinite(probabilities)
    if not np.all(finite_probabilities):
        raise RuntimeError("Nonfinite validation predictions")
    return probabilities


def probability_loss(batch, probabilities: np.ndarray) -> float:
    """Unweighted BCE on valid sites, including both positive and negative labels.

    This scores stored probabilities, such as validation predictions or constant
    priors. Training uses masked_binary_loss on logits instead.
    """
    probability_ceiling = 1 - PROBABILITY_FLOOR
    clipped = np.clip(probabilities, PROBABILITY_FLOOR, probability_ceiling)
    negated = -clipped
    log_probability = np.log(clipped)
    log_complement = np.log1p(negated)
    positive_loss = -batch.labels * log_probability
    negative_loss = -(1 - batch.labels) * log_complement
    losses = positive_loss + negative_loss
    valid_losses = losses[:, batch.target_mask]
    mean_loss = valid_losses.mean()
    return float(mean_loss)


def estimate_head_priors(batches) -> np.ndarray:
    """Use training-only prevalence for a constant-probability loss baseline."""
    positive_counts = np.ones(HEAD_COUNT, dtype=np.float64)
    total_counts = np.full(HEAD_COUNT, 2, dtype=np.float64)
    for batch in batches:
        for channel_index in range(HEAD_COUNT):
            channel_mask = batch.target_mask[channel_index]
            valid_labels = batch.labels[:, channel_index, channel_mask]
            positive_counts[channel_index] += valid_labels.sum()
            total_counts[channel_index] += valid_labels.size
    return positive_counts / total_counts


def save_checkpoint(path: Path, model, optimizer, step: int, configuration: dict,
                    *, inference_model=None, checkpoint_format: CheckpointFormat | None = None,
                    template_palette: dict | None = None) -> None:
    """Save optimizer and RNG state as well as weights, using an atomic rename."""
    expected_format = expected_checkpoint_format(configuration, checkpoint_format)
    checkpoint = {
        "training_schema": expected_format.training_schema,
        "embedding": expected_format.embedding,
        "configuration": configuration,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
    }
    if inference_model is not None:
        checkpoint["inference_model"] = inference_model.state_dict()
    if template_palette is not None:
        checkpoint["template_palette"] = template_palette
    model_parameters = model.parameters()
    parameter = next(model_parameters)
    if parameter.is_cuda:
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state(parameter.device)
    temporary_path = path.with_suffix(".partial")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def validate_checkpoint(checkpoint: dict, configuration: dict | None,
                        *, checkpoint_format: CheckpointFormat | None = None) -> dict:
    """Validate labels/layout and any supplied settings on an already-loaded checkpoint."""
    expected_format = expected_checkpoint_format(configuration, checkpoint_format)
    if checkpoint.get("training_schema") != expected_format.training_schema:
        raise ValueError("Checkpoint training schema differs from the current labels")
    if checkpoint.get("embedding") != expected_format.embedding:
        raise ValueError("Checkpoint grid embedding differs from the current tensors")
    saved_configuration = checkpoint["configuration"]
    requested_configuration = saved_configuration if configuration is None else configuration
    if checkpoint_format is None:
        saved_configuration = normalized_configuration(saved_configuration)
        requested_configuration = normalized_configuration(requested_configuration)
    if saved_configuration != requested_configuration:
        raise ValueError("Checkpoint configuration differs from this training run")
    if saved_configuration.get("ema_decay", 0) > 0 and "inference_model" not in checkpoint:
        raise ValueError("EMA checkpoint is missing its inference weights")
    return checkpoint


def read_checkpoint(path: Path, configuration: dict | None, device,
                    *, checkpoint_format: CheckpointFormat | None = None) -> dict:
    """Validate labels/layout and any supplied settings before returning saved state.

    An explicit format allows configuration discovery for self-contained resume.
    Passing a configuration additionally requires exact agreement with it.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    return validate_checkpoint(checkpoint, configuration, checkpoint_format=checkpoint_format)


def load_model_weights(path: Path, model, configuration: dict, device,
                       *, checkpoint_format: CheckpointFormat | None = None) -> None:
    """Load only the weights, for evaluation that never resumes optimization."""
    checkpoint = read_checkpoint(path, configuration, device, checkpoint_format=checkpoint_format)
    inference_weights = checkpoint.get("inference_model", checkpoint["model"])
    model.load_state_dict(inference_weights)


def load_checkpoint(path: Path, model, optimizer, configuration: dict, device,
                    *, inference_model=None, checkpoint_format: CheckpointFormat | None = None) -> int:
    """Continue the exact sampling step, optimizer state, and RNG stream of a training run."""
    checkpoint = read_checkpoint(path, configuration, device, checkpoint_format=checkpoint_format)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if inference_model is not None:
        inference_model.load_state_dict(checkpoint["inference_model"])
    cpu_rng = checkpoint["torch_rng"].cpu()
    torch.set_rng_state(cpu_rng)
    restore_cuda_rng = "cuda_rng" in checkpoint and device.type == "cuda"
    if restore_cuda_rng:
        cuda_rng = checkpoint["cuda_rng"].cpu()
        torch.cuda.set_rng_state(cuda_rng, device)
    return int(checkpoint["step"])
