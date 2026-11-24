"""GPU native predictions and full correction effects with explicit timing scopes."""

import time

import torch


@torch.no_grad()
def predict_native(model, sampler, detectors, *, batch_size=128, warmup=False):
    """Include host upload, known geometry, the CNN, and sigmoid probabilities."""
    if batch_size < 1 or len(detectors) < 1:
        raise ValueError("Native inference requires positive batch and shot counts")
    model.eval()

    def forward(values):
        device_values = torch.as_tensor(values, device=sampler.device)
        inputs = sampler.encode_inputs(device_values)
        probabilities = torch.sigmoid(model(inputs))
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
def apply_native_policy(sampler, detectors, logical, probabilities, policy, *, warmup=False):
    """Include thresholds, masked effects, residual XOR, and host download.

    Logical labels change by the correction's full logical effect, including
    native record effects. Flags remain in the detector stream for cleanup.
    """
    cutoffs = [policy["spatial"], policy["spatial"], policy["temporal"], policy["temporal"]]
    if any(not 0 <= cutoff <= 1 for cutoff in cutoffs):
        raise ValueError("Native correction thresholds must be in [0, 1]")
    threshold = torch.tensor(cutoffs, device=sampler.device)
    threshold = threshold.reshape(1, 4, 1, 1, 1)

    def correct(values, observed):
        selected = (values > threshold) & sampler.target_mask
        detector_effect, logical_effect = sampler.correction_effect(selected)
        residual = (observed ^ detector_effect).cpu().numpy()
        logical_change = logical_effect.cpu().numpy()
        return residual, logical_change

    if warmup:
        correct(probabilities[:128], detectors[:128])
        torch.cuda.synchronize(sampler.device)
    torch.cuda.synchronize(sampler.device)
    started = time.perf_counter()
    residual, logical_change = correct(probabilities, detectors)
    remaining = logical ^ logical_change
    torch.cuda.synchronize(sampler.device)
    return residual, remaining, time.perf_counter() - started
