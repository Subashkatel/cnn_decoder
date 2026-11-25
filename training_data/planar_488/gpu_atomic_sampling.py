"""Sample complete fault classes and apply their corrections on CUDA."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.sparse import csr_matrix
import torch

from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDING
from training_data.planar_488.atomic_sampling import AtomicTrainingCase
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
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


class GpuAtomicSampler:
    """Share the physical GPU sampler and keep atomic labels in valid-class order."""

    def __init__(self, case: AtomicTrainingCase, device="cuda:0", *, response_storage="auto"):
        self.case = case
        self.physical_sampler = GpuNoiseSampler(
            case.response, device=device, response_storage=response_storage,
        )
        self.device = self.physical_sampler.device
        self.class_count = case.targets.class_count
        if self.class_count >= 2**24:
            raise ValueError("Atomic correction sums exceed the exact FP32 integer range")
        if len(case.valid_class_indices) == 0:
            raise ValueError("The case has no eligible atomic correction classes")
        self.valid_classes = torch.as_tensor(case.valid_class_indices, device=self.device)
        self.outcome_classes = torch.as_tensor(case.targets.outcome_classes, device=self.device)
        self.base_inputs = torch.as_tensor(case.input_layout.base_inputs, device=self.device)
        self.detector_positions = torch.as_tensor(case.input_layout.detector_positions, device=self.device)
        circuit = case.physical_case.circuit
        self.detector_count = circuit.num_detectors
        self.logical_count = circuit.num_observables
        _, boundaries, height, width = case.input_layout.base_inputs.shape
        self.output_shape = (case.output_slots, boundaries, height, width)
        positions = case.marker_positions
        flat_markers = positions[:, 0] * boundaries + positions[:, 1]
        flat_markers = flat_markers * height + positions[:, 2]
        flat_markers = flat_markers * width + positions[:, 3]
        self.flat_markers = torch.as_tensor(flat_markers, device=self.device)
        self.correction_values = self._build_sparse_corrections()

    def _build_sparse_corrections(self):
        """Store only nonzero entries of each complete detector/logical effect."""
        packed = self.case.targets.packed_effects[self.case.valid_class_indices]
        bit_count = self.detector_count + self.logical_count
        effects = np.unpackbits(packed, axis=1, count=bit_count, bitorder="little")
        output_rows = csr_matrix(effects.T)
        row_offsets = torch.as_tensor(output_rows.indptr, dtype=torch.int64, device=self.device)
        class_indices = torch.as_tensor(output_rows.indices, dtype=torch.int64, device=self.device)
        values = torch.as_tensor(output_rows.data, dtype=torch.float32, device=self.device)
        return torch.sparse_csr_tensor(
            row_offsets, class_indices, values,
            size=output_rows.shape, device=self.device,
        )

    def encode_inputs(self, detectors):
        """Copy every physical detector, including flags, into the known input geometry."""
        observed = torch.as_tensor(detectors, device=self.device)
        if observed.ndim != 2 or observed.shape[1] != self.detector_count:
            raise ValueError("Detector inputs must have axes (shot, native detector)")
        if observed.dtype != torch.bool:
            binary = (observed == 0) | (observed == 1)
            if not binary.all().item():
                raise ValueError("Detector inputs must be binary")
        inputs = self.base_inputs[None].expand(len(observed), -1, -1, -1, -1).clone()
        channels, times, rows, columns = self.detector_positions.T
        inputs[:, channels, times, rows, columns] = observed.float()
        return inputs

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

    def read_logits(self, logits):
        """Gather only defined output locations, in the same order as class labels."""
        if logits.ndim != 5 or tuple(logits.shape[1:]) != self.output_shape:
            raise ValueError("CNN outputs differ from the atomic output layout")
        flattened = logits.flatten(start_dim=1)
        return flattened.index_select(1, self.flat_markers)

    @torch.no_grad()
    def correction_effect(self, selected_classes):
        """Return complete detector/logical changes without using logical truth."""
        if selected_classes.dtype != torch.bool:
            raise ValueError("Select Boolean atomic corrections before applying effects")
        if selected_classes.device != self.device or selected_classes.ndim != 2:
            raise ValueError("Atomic corrections require a CUDA shot/class matrix")
        if selected_classes.shape[1] != len(self.valid_classes):
            raise ValueError("Atomic corrections differ from the valid class order")
        # Every summand is zero or one; class_count bounds exact FP32 accumulation.
        selected_values = selected_classes.float().T
        counts = torch.sparse.mm(self.correction_values, selected_values)
        effects = torch.remainder(counts.T, 2).bool()
        return effects[:, :self.detector_count], effects[:, self.detector_count:]
