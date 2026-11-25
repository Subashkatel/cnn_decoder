"""Sample complete fault classes and apply their corrections on CUDA."""

from dataclasses import dataclass
from typing import ClassVar

import torch

from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDING
from training_data.planar_488.atomic_sampling import AtomicTrainingCase
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.planar_488.gpu_atomic_actions import GpuAtomicActionMap
from training_data.planar_488.gpu_noise import GpuNoiseSampler


@dataclass(frozen=True)
class GpuAtomicTrainingBatch:
    """Fresh physical histories and valid-class targets on the allocated GPU."""

    inputs: torch.Tensor
    labels: torch.Tensor
    source_codes: torch.Tensor
    detectors: torch.Tensor
    logical: torch.Tensor
    schema: ClassVar[str] = ATOMIC_TARGET_SCHEMA
    embedding: ClassVar[str] = ATOMIC_EMBEDDING


class GpuAtomicSampler(GpuAtomicActionMap):
    """Share the physical GPU sampler and keep atomic labels in valid-class order."""

    def __init__(self, case: AtomicTrainingCase, device="cuda:0", *, response_storage="auto"):
        super().__init__(case, device)
        self.physical_sampler = GpuNoiseSampler(
            case.response, device=device, response_storage=response_storage,
        )
        self.outcome_classes = torch.as_tensor(case.targets.outcome_classes, device=self.device)

    def _class_labels(self, source_codes):
        """Assign complete outcomes first, then take odd occurrence counts per class."""
        shots, locations = torch.where(source_codes != 0)
        codes = source_codes[shots, locations].long()
        classes = self.outcome_classes[locations, codes]
        matched = classes != 0
        offsets = shots * self.class_count + classes
        counts = torch.zeros(
            len(source_codes) * self.class_count,
            dtype=torch.int32, device=self.device,
        )
        counts.scatter_add_(0, offsets, matched.to(torch.int32))
        counts = counts.reshape(len(source_codes), self.class_count)
        valid_counts = counts.index_select(1, self.valid_classes)
        return torch.remainder(valid_counts, 2).bool()

    def _encode_physical(self, physical):
        return GpuAtomicTrainingBatch(
            inputs=self.encode_inputs(physical.detectors),
            labels=self._class_labels(physical.codes),
            source_codes=physical.codes,
            detectors=physical.detectors,
            logical=physical.logical,
        )

    @torch.no_grad()
    def sample(self, *, shots: int, seed: int):
        """Generate fresh full-noise histories without a CPU simulation batch."""
        physical = self.physical_sampler.sample(shots=shots, seed=seed)
        return self._encode_physical(physical)

    @torch.no_grad()
    def encode_codes(self, source_codes):
        """Use supplied complete outcomes for CPU/GPU oracle comparisons."""
        physical = self.physical_sampler.effects_from_codes(source_codes)
        return self._encode_physical(physical)
