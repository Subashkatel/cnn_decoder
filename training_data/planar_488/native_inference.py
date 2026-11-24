"""GPU native predictions and full correction effects with explicit timing scopes."""

import time

import torch

from training_data.planar_488.native_execution import NATIVE_INFERENCE_PRECISIONS


def gate_native_correction(original_detectors, residual_detectors, logical_change):
    """Keep a complete action only when every native detector, including flags, clears.

    Logical truth is not an input. A zero residual may still carry a logical
    error, so its predicted logical change must remain available for scoring.
    """
    accepted = ~torch.any(residual_detectors, dim=1)
    shot_mask = accepted[:, None]
    accepted_residual = torch.where(shot_mask, residual_detectors, original_detectors)
    accepted_change = logical_change & shot_mask
    return accepted_residual, accepted_change


@torch.no_grad()
def predict_native(model, sampler, detectors, *, batch_size=128, warmup=False, precision="fp32"):
    """Include host upload, known geometry, the CNN, and sigmoid probabilities."""
    if precision not in NATIVE_INFERENCE_PRECISIONS:
        raise ValueError("Unsupported native inference precision")
    if batch_size < 1 or len(detectors) < 1:
        raise ValueError("Native inference requires positive batch and shot counts")
    model.eval()

    def forward(values):
        device_values = torch.as_tensor(values, device=sampler.device)
        inputs = sampler.encode_inputs(device_values)
        use_fp16 = precision == "fp16"
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(inputs)
        if use_fp16:
            finite_logits = torch.isfinite(logits)
            if not finite_logits.all().item():
                raise RuntimeError("The FP16 network produced nonfinite logits")
        # Half-precision sigmoid can round a small positive logit to exactly 0.5.
        logits = logits.float()
        probabilities = torch.sigmoid(logits)
        return device_values, probabilities

    if warmup:
        forward(detectors[:batch_size])
        torch.cuda.synchronize(sampler.device)
    torch.cuda.synchronize(sampler.device)
    started = time.perf_counter()
    detector_parts = []
    probability_parts = []
    for first in range(0, len(detectors), batch_size):
        values, probabilities = forward(detectors[first:first + batch_size])
        detector_parts.append(values)
        probability_parts.append(probabilities)
    device_detectors = torch.cat(detector_parts)
    probabilities = torch.cat(probability_parts)
    if not torch.isfinite(probabilities).all().item():
        raise RuntimeError("The native model produced nonfinite probabilities")
    torch.cuda.synchronize(sampler.device)
    return device_detectors, probabilities, time.perf_counter() - started


@torch.no_grad()
def apply_native_correction(sampler, detectors, probabilities, policy, *, warmup=False):
    """Include thresholds, masked effects, residual XOR, and host download.

    Return residual detectors and the predicted logical frame change. The
    correction and its acceptance never inspect the actual logical labels.
    """
    acceptance = policy.get("acceptance", "all")
    if acceptance not in ("all", "all_native_residual_detectors_zero"):
        raise ValueError("Unknown native correction acceptance rule")
    cutoffs = [policy["spatial"], policy["spatial"], policy["temporal"], policy["temporal"]]
    if any(not 0 <= cutoff <= 1 for cutoff in cutoffs):
        raise ValueError("Native correction thresholds must be in [0, 1]")
    threshold = torch.tensor(cutoffs, device=sampler.device)
    threshold = threshold.reshape(1, 4, 1, 1, 1)

    def correct(values, observed):
        selected = (values > threshold) & sampler.target_mask
        detector_effect, logical_effect = sampler.correction_effect(selected)
        residual = observed ^ detector_effect
        if acceptance == "all_native_residual_detectors_zero":
            residual, logical_effect = gate_native_correction(observed, residual, logical_effect)
        residual = residual.cpu().numpy()
        logical_change = logical_effect.cpu().numpy()
        return residual, logical_change

    if warmup:
        correct(probabilities[:128], detectors[:128])
        torch.cuda.synchronize(sampler.device)
    torch.cuda.synchronize(sampler.device)
    started = time.perf_counter()
    residual, logical_change = correct(probabilities, detectors)
    torch.cuda.synchronize(sampler.device)
    seconds = time.perf_counter() - started
    return residual, logical_change, seconds


def apply_native_policy(sampler, detectors, logical, probabilities, policy, *, warmup=False):
    """Score a correction using truth only after inference and acceptance finish."""
    residual, logical_change, seconds = apply_native_correction(
        sampler, detectors, probabilities, policy, warmup=warmup,
    )
    remaining = logical ^ logical_change
    return residual, remaining, seconds
