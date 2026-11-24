"""Apply the CPU spatial-reduction convention to combined native CUDA targets."""

import numpy as np
import torch

from training_data.planar_488.targets import stabilizer_pivot_rows


class SpatialTargetReduction:
    """Reduce combined data frames while preserving every raw record correction.

    Weight reduction, lexicographic tie fixing, and identity-coset clearing
    follow the CPU order exactly. Stabilizers preserve complete detector and
    logical effects, but useful partial predictions require a separate test.
    """

    def __init__(self, case, device):
        indices = case.targets.spatial_indices
        defined = indices >= 0
        self.frame_shape = indices.shape
        self.device = device
        selected_indices = indices[defined]
        self.head_indices = torch.as_tensor(selected_indices, device=device)
        self.defined_positions = torch.as_tensor(defined, device=device)
        checks = case.physical_case.code.checks
        self.stabilizers = []
        for check in checks:
            support = np.flatnonzero(check)
            boolean_mask = check.astype(bool)
            gpu_support = torch.as_tensor(support, device=device)
            gpu_mask = torch.as_tensor(boolean_mask, device=device)
            first_qubit = int(support[0])
            self.stabilizers.append((gpu_support, gpu_mask, first_qubit))
        self.pivots = []
        for pivot, row in stabilizer_pivot_rows(checks):
            gpu_row = torch.as_tensor(row, device=device)
            self.pivots.append((pivot, gpu_row))

    def _apply_pass_in_place(self, spatial, *, reduce_weight):
        """Run one ordered pass and return a device-side flag for any accepted move."""
        changed = torch.zeros((), dtype=torch.bool, device=self.device)
        for support, mask, first_qubit in self.stabilizers:
            selected = spatial.index_select(-1, support)
            overlap = selected.sum(dim=-1)
            twice_overlap = 2 * overlap
            if reduce_weight:
                toggle = twice_overlap > len(support)
            else:
                equal_weight = twice_overlap == len(support)
                first_present = spatial[..., first_qubit]
                toggle = equal_weight & first_present
            changes = toggle.unsqueeze(-1) & mask
            spatial ^= changes
            any_toggle = toggle.any()
            changed |= any_toggle
        return changed

    @torch.no_grad()
    def cuda(self, values):
        """Return reduced Boolean heads on the configured device without changing inputs."""
        if values.device != self.head_indices.device or values.dtype != torch.bool:
            raise ValueError("Require Boolean native values on the configured CUDA device")
        shape = (len(values), *self.frame_shape)
        spatial = torch.zeros(shape, dtype=torch.bool, device=self.device)
        spatial[:, self.defined_positions] = values[:, self.head_indices]
        while True:
            weight_changed = self._apply_pass_in_place(spatial, reduce_weight=True)
            tie_changed = self._apply_pass_in_place(spatial, reduce_weight=False)
            any_change = weight_changed | tie_changed
            if not any_change.item():
                break
        remainder = spatial.clone()
        for pivot, row in self.pivots:
            pivot_present = remainder[..., pivot]
            toggles = pivot_present.unsqueeze(-1) & row
            remainder ^= toggles
        nonzero_remainder = remainder.any(dim=-1)
        stabilizer_only = ~nonzero_remainder
        spatial.masked_fill_(stabilizer_only.unsqueeze(-1), False)
        reduced = values.clone()
        reduced[:, self.head_indices] = spatial[:, self.defined_positions]
        return reduced
