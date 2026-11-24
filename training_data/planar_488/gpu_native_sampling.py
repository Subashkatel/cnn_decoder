"""Keep full physical samples, versioned native targets, and corrections on CUDA."""

from dataclasses import dataclass
from typing import ClassVar

import torch

from training_data.planar_488.gpu_noise import GpuNoiseSampler
from training_data.planar_488.native_sampling import NativeTrainingCase
from training_data.planar_488.native_corrections import NATIVE_CORRECTION_EMBEDDING
from training_data.planar_488.whole_fault_targets import WHOLE_FAULT_SCHEMA


@dataclass(frozen=True)
class GpuNativeTrainingBatch:
    """Fresh physical sources and model tensors, all on the allocated GPU."""

    inputs: torch.Tensor
    labels: torch.Tensor
    target_mask: torch.Tensor
    source_codes: torch.Tensor
    detectors: torch.Tensor
    logical: torch.Tensor
    schema: str = WHOLE_FAULT_SCHEMA
    embedding: ClassVar[str] = NATIVE_CORRECTION_EMBEDDING


class GpuNativeSampler:
    """Reuse one physical response table and one masked native correction basis."""

    def __init__(self, case: NativeTrainingCase, device="cuda:0", *, response_storage="auto"):
        self.case = case
        self.physical_sampler = GpuNoiseSampler(
            case.response, device=device, response_storage=response_storage,
        )
        self.device = self.physical_sampler.device
        self.target_mask = torch.as_tensor(case.layout.target_mask, device=self.device)
        self.base_inputs = torch.as_tensor(case.layout.base_inputs, device=self.device)
        self.detector_positions = torch.as_tensor(case.layout.detector_positions, device=self.device)
        self.factor_heads = torch.as_tensor(case.targets.factor_heads, device=self.device)
        identity_heads = self.factor_heads[:, 0]
        identity_targets = identity_heads != -1
        has_identity_targets = identity_targets.any()
        if has_identity_targets.item():
            raise ValueError("Identity sources must have empty native correction targets")
        self.source_indices = torch.arange(len(case.response.locations), device=self.device)
        self.head_count = len(case.layout.head_positions)
        if self.head_count >= 2**24:
            raise ValueError("Correction basis exceeds the exact FP32 integer-sum limit")
        detector_effects = torch.as_tensor(case.layout.detector_effects, device=self.device)
        logical_effects = torch.as_tensor(case.layout.logical_effects, device=self.device)
        combined = torch.cat((detector_effects, logical_effects), dim=1)
        self.correction_values = combined.to(torch.float32)
        self.detector_count = case.physical_case.circuit.num_detectors
        self.target_reduction = None
        if getattr(case.targets, "requires_spatial_reduction", False):
            from training_data.planar_488.gpu_round_reduction import SpatialTargetReduction

            self.target_reduction = SpatialTargetReduction(case, self.device)

    def encode_inputs(self, detectors):
        """The physical detector stream is copied into nine known input channels."""
        inputs = self.base_inputs[None].expand(len(detectors), -1, -1, -1, -1).clone()
        channels, boundaries, rows, columns = self.detector_positions.T
        inputs[:, channels, boundaries, rows, columns] = detectors.float()
        return inputs

    def _target_values(self, source_codes):
        shots, locations = torch.where(source_codes != 0)
        active_codes = source_codes[shots, locations].long()
        heads = self.factor_heads[locations, active_codes]
        matched = heads >= 0
        row_width = self.head_count + 1
        row_offsets = shots[:, None] * row_width
        indices = row_offsets + heads + 1
        counts = torch.zeros(
            len(source_codes) * row_width, dtype=torch.int32,
            device=self.device,
        )
        # Each row's first entry absorbs unmatched active outcomes; physical inputs stay intact.
        flat_indices = indices.flatten()
        weights = matched.to(torch.int32)
        flat_weights = weights.flatten()
        counts.scatter_add_(0, flat_indices, flat_weights)
        rows = counts.reshape(len(source_codes), row_width)
        return torch.remainder(rows[:, 1:], 2).bool()

    def _encode_physical(self, physical):
        values = self._target_values(physical.codes)
        if self.target_reduction is not None:
            values = self.target_reduction.cuda(values)
        inputs = self.encode_inputs(physical.detectors)
        labels = torch.zeros(
            (len(values), *self.target_mask.shape), dtype=torch.float32,
            device=self.device,
        )
        labels[:, self.target_mask] = values.float()
        return GpuNativeTrainingBatch(
            inputs=inputs,
            labels=labels,
            target_mask=self.target_mask,
            source_codes=physical.codes,
            detectors=physical.detectors,
            logical=physical.logical,
            schema=self.case.schema,
        )

    def encode_codes(self, source_codes):
        """Encode supplied complete source outcomes, checked by the physical sampler."""
        physical = self.physical_sampler.effects_from_codes(source_codes)
        return self._encode_physical(physical)

    def sample(self, *, shots: int, seed: int) -> GpuNativeTrainingBatch:
        """Generate fresh full-noise data; all unmatched faults remain in the inputs."""
        physical = self.physical_sampler.sample(shots=shots, seed=seed)
        return self._encode_physical(physical)

    def correction_effect(self, selected_heads):
        """Return complete detector and logical changes through the inference mask."""
        if selected_heads.device != self.target_mask.device:
            raise ValueError("Use selected heads on the sampler's CUDA device")
        if selected_heads.ndim != 5 or tuple(selected_heads.shape[1:]) != tuple(self.target_mask.shape):
            raise ValueError("Selected native heads differ from the correction layout")
        if selected_heads.dtype != torch.bool:
            binary = (selected_heads == 0) | (selected_heads == 1)
            if not binary.all().item():
                raise ValueError("Select binary corrections before applying native heads")
        values = selected_heads[:, self.target_mask].float()
        counts = values @ self.correction_values
        effects = torch.remainder(counts, 2).bool()
        return effects[:, :self.detector_count], effects[:, self.detector_count:]
