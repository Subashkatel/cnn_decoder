"""Sample complete physical Pauli channels and their binary effects on CUDA."""

from dataclasses import dataclass

import torch
from scipy.sparse import csr_matrix, vstack

from training_data.planar_488.categorical_noise import DEPOLARIZING_CODE_COUNTS
from training_data.planar_488.categorical_noise import FIXED_PAULI_CODES
from training_data.planar_488.noise_response import NoiseResponseTable


# Native session setup can hold eight physical tables at once.
MAX_DENSE_RESPONSE_BYTES = 256 * 1024**2


@dataclass(frozen=True)
class GpuFaultBatch:
    """Full categorical source outcomes, detector flips, and logical flips."""

    codes: torch.Tensor
    detectors: torch.Tensor
    logical: torch.Tensor


class GpuNoiseSampler:
    """Keep categorical draws and physical response evaluation on one GPU.

    The CPU compiler provides the physical oracle. Matrix products here sum
    binary integers before taking parity. FP32 represents these sums exactly
    when the number of response components is smaller than 2**24.

    Auto storage keeps tables up to 256 MiB dense and uses sparse output rows
    above that size. Both paths retain the same source draws and binary effects.
    Sparse storage saves memory on local circuits and can be slower than dense.
    """

    def __init__(self, response: NoiseResponseTable, device="cuda:0", *, response_storage="auto"):
        if response_storage not in ("auto", "dense", "sparse"):
            raise ValueError("Physical response storage must be auto, dense, or sparse")
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The physical GPU sampler requires a CUDA device")
        component_count = len(response.component_locations)
        if component_count >= 2**24:
            raise ValueError("Response basis exceeds the exact FP32 integer-sum limit")
        self.location_count = len(response.locations)
        self.detector_count = response.detector_effects.shape[1]
        self.component_locations = torch.as_tensor(response.component_locations, device=self.device)
        self.component_masks = torch.as_tensor(response.component_masks, device=self.device)
        probabilities = [location.probability for location in response.locations]
        code_counts = [DEPOLARIZING_CODE_COUNTS.get(location.channel, 1)
                       for location in response.locations]
        fixed_codes = [FIXED_PAULI_CODES.get(location.channel, 0)
                       for location in response.locations]
        self.probabilities = torch.tensor(probabilities, dtype=torch.float64, device=self.device)
        self.code_counts = torch.tensor(code_counts, dtype=torch.float64, device=self.device)
        self.fixed_codes = torch.tensor(fixed_codes, dtype=torch.uint8, device=self.device)
        nonzero_probabilities = self.probabilities > 0
        self.divisors = torch.where(nonzero_probabilities, self.probabilities, 1.)
        self.requested_response_storage = response_storage
        effect_count = response.detector_effects.size + response.logical_effects.size
        self.dense_response_bytes = effect_count * 4
        if response_storage == "auto":
            large_table = self.dense_response_bytes > MAX_DENSE_RESPONSE_BYTES
            response_storage = "sparse" if large_table else "dense"
        self.response_storage = response_storage
        self.response_values = self._build_response_values(response)

    def _build_response_values(self, response):
        if self.response_storage == "sparse":
            return self._build_sparse_response(response)
        detector_effects = torch.as_tensor(response.detector_effects, device=self.device)
        logical_effects = torch.as_tensor(response.logical_effects, device=self.device)
        combined_effects = torch.cat((detector_effects, logical_effects), dim=1)
        return combined_effects.to(torch.float32)

    def _build_sparse_response(self, response):
        """Store output rows so sampling never materializes a dense physical table."""
        detector_rows = csr_matrix(response.detector_effects.T)
        logical_rows = csr_matrix(response.logical_effects.T)
        output_rows = vstack((detector_rows, logical_rows), format="csr")
        row_offsets = torch.as_tensor(output_rows.indptr, dtype=torch.int64, device=self.device)
        component_indices = torch.as_tensor(output_rows.indices, dtype=torch.int64, device=self.device)
        values = torch.as_tensor(output_rows.data, dtype=torch.float32, device=self.device)
        return torch.sparse_csr_tensor(
            row_offsets, component_indices, values,
            size=output_rows.shape, device=self.device,
        )

    def response_storage_record(self) -> dict:
        """Record actual table storage, excluding other sampler and model allocations."""
        if self.response_storage == "sparse":
            tensors = (
                self.response_values.crow_indices(),
                self.response_values.col_indices(),
                self.response_values.values(),
            )
        else:
            tensors = (self.response_values,)
        matrix_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)
        return {
            "requested": self.requested_response_storage,
            "selected": self.response_storage,
            "matrix_bytes": matrix_bytes,
            "dense_matrix_bytes": self.dense_response_bytes,
        }

    def codes_from_uniforms(self, uniforms: torch.Tensor) -> torch.Tensor:
        """Map shared float64 draws to the same categorical outcomes as NumPy."""
        self._validate_shape_and_device(uniforms)
        if uniforms.dtype != torch.float64:
            raise ValueError("Uniform draws must use float64")
        valid = torch.isfinite(uniforms) & (uniforms >= 0) & (uniforms < 1)
        if not valid.all().item():
            raise ValueError("Uniform draws must be finite values in [0, 1)")
        return self._codes_from_valid_uniforms(uniforms)

    def _codes_from_valid_uniforms(self, uniforms):
        active = uniforms < self.probabilities
        raw_relative = uniforms / self.divisors
        relative = torch.where(active, raw_relative, 0.)
        scaled = relative * self.code_counts
        ordinal_codes = torch.floor(scaled) + 1
        categorical_codes = ordinal_codes.to(torch.uint8)
        codes = torch.where(self.fixed_codes > 0, self.fixed_codes, categorical_codes)
        return torch.where(active, codes, 0)

    def effects_from_codes(self, codes: torch.Tensor) -> GpuFaultBatch:
        """Evaluate supplied physical outcomes without transferring them to CPU."""
        self._validate_shape_and_device(codes)
        if codes.dtype != torch.uint8:
            raise ValueError("Physical source codes must use uint8")
        fixed_channel = self.fixed_codes > 0
        valid_fixed = (codes == 0) | (codes == self.fixed_codes)
        valid_depolarizing = codes <= self.code_counts
        valid = torch.where(fixed_channel, valid_fixed, valid_depolarizing)
        if not valid.all().item():
            raise ValueError("A source code is not an outcome of its physical channel")
        return self._effects_from_valid_codes(codes)

    def _effects_from_valid_codes(self, codes):
        selected = codes[:, self.component_locations]
        active = (selected & self.component_masks) != 0
        active_values = active.to(torch.float32)
        if self.response_storage == "sparse":
            output_counts = torch.sparse.mm(self.response_values, active_values.T)
            counts = output_counts.T
        else:
            counts = active_values @ self.response_values
        effects = torch.remainder(counts, 2).bool()
        return GpuFaultBatch(
            codes=codes,
            detectors=effects[:, :self.detector_count],
            logical=effects[:, self.detector_count:],
        )

    def sample(self, *, shots: int, seed: int) -> GpuFaultBatch:
        """Generate independent channel draws while retaining joint Paulis."""
        if shots < 1:
            raise ValueError("Use a positive number of shots")
        if not 0 <= seed < 2**64:
            raise ValueError("Seed must fit an unsigned 64-bit integer")
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        uniforms = torch.rand(
            (shots, self.location_count),
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        codes = self._codes_from_valid_uniforms(uniforms)
        return self._effects_from_valid_codes(codes)

    def _validate_shape_and_device(self, values):
        if values.device != self.probabilities.device:
            raise ValueError("Use tensors on the sampler's CUDA device")
        if values.ndim != 2 or values.shape[1] != self.location_count:
            raise ValueError("Values must have shape (shot, noise location)")
