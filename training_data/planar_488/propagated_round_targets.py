"""Compile complete source groups and reduce their combined per-round data labels."""

import numpy as np

from training_data.planar_488.native_protocol import PROPAGATED_ROUND_SCHEMA
from training_data.planar_488.propagated_fault_targets import PropagatedFaultTargets
from training_data.planar_488.targets import reduce_spatial_targets


class PropagatedRoundTargets(PropagatedFaultTargets):
    """Build the experimental round targets directly from bundled circuit source.

    This constructor reads no saved response or label tables. Whole-source
    propagation supplies local correction groups. Their combined spatial
    frames receive the same stabilizer reduction as the CPU reference.
    Complete teacher reconstruction does not establish useful partial output.
    """

    schema = PROPAGATED_ROUND_SCHEMA
    requires_spatial_reduction = True

    def __init__(self, response, layout, *, component_batch_size=1024):
        super().__init__(response, layout, component_batch_size=component_batch_size)
        self.spatial_indices = self.data_heads
        self.spatial_defined = self.spatial_indices >= 0

    def reduce_head_values(self, values):
        """Reduce only data components; raw native record corrections stay fixed."""
        frames = np.zeros((len(values), *self.spatial_indices.shape), dtype=bool)
        head_indices = self.spatial_indices[self.spatial_defined]
        frames[:, self.spatial_defined] = values[:, head_indices]
        reduced_frames = reduce_spatial_targets(frames, self.physical.code.checks)
        reduced_values = values.copy()
        reduced_values[:, head_indices] = reduced_frames[:, self.spatial_defined]
        return reduced_values

    def valid_head_values(self, source_codes):
        values = super().valid_head_values(source_codes)
        return self.reduce_head_values(values)
