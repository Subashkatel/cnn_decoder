"""Experimental local labels that can remove channel-valid parts of a Pauli fault."""

import numpy as np

from training_data.planar_488.native_protocol import PAULI_FACTOR_SCHEMA
from training_data.planar_488.whole_fault_targets import WholeFaultTargets


class PauliFactorTargets:
    """Prefer complete-source actions, then matched disjoint active Pauli factors.

    Each action preserves the complete detector AND logical effect. A partial
    prediction removes actual factors at their original source, and the
    remaining outcome must still belong to that source's categorical channel.
    Fixed Y_ERROR cannot split into X and Z. No stabilizer reduction follows
    combination across sources, because it could break this partial witness.
    """

    schema = PAULI_FACTOR_SCHEMA

    def __init__(self, response, layout):
        whole_targets = WholeFaultTargets(response, layout)
        self.response = response
        self.layout = layout
        shape = (*whole_targets.outcome_heads.shape, 4)
        self.factor_heads = np.full(shape, -1, dtype=np.int64)
        self.factor_masks = np.zeros(shape, dtype=np.uint8)
        self._compile_factors(whole_targets.outcome_heads)

    def _compile_factors(self, outcome_heads):
        for location_index, location in enumerate(self.response.locations):
            allowed = set(location.nonidentity_codes)
            for code in location.nonidentity_codes:
                complete_head = outcome_heads[location_index, code]
                if complete_head >= 0:
                    self.factor_heads[location_index, code, 0] = complete_head
                    self.factor_masks[location_index, code, 0] = code
                    continue
                slot = 0
                for bit_mask in (1, 2, 4, 8):
                    if not code & bit_mask or bit_mask not in allowed:
                        continue
                    head = outcome_heads[location_index, bit_mask]
                    if head < 0:
                        continue
                    self.factor_heads[location_index, code, slot] = head
                    self.factor_masks[location_index, code, slot] = bit_mask
                    slot += 1

    def selected_factors(self, source_codes):
        """Return native head indices and disjoint masks for each actual outcome."""
        codes = self.response.validate_codes(source_codes)
        locations = np.arange(len(self.response.locations))
        return self.factor_heads[locations, codes], self.factor_masks[locations, codes]

    def valid_head_values(self, source_codes):
        """Combine eligible factors by parity, retaining all other physical noise."""
        heads, _ = self.selected_factors(source_codes)
        shots, locations, slots = np.nonzero(heads >= 0)
        selected_heads = heads[shots, locations, slots]
        values = np.zeros((len(heads), len(self.layout.head_positions)), dtype=bool)
        np.bitwise_xor.at(values, (shots, selected_heads), True)
        return values

    def labels_from_codes(self, source_codes):
        """Use the same valid-head order and mask as actual inference."""
        values = self.valid_head_values(source_codes)
        return self.layout.encode_labels(values)

    def remaining_codes(self, source_codes, selected_valid_heads=None):
        """Witness full labels or a true subset using original-channel outcomes.

        Full labels remove all eligible factors, including cancelling pairs.
        A positive-head subset removes one available factor per selected head.
        False predictions do not have this guaranteed physical-source witness.
        """
        codes = self.response.validate_codes(source_codes)
        heads, masks = self.selected_factors(codes)
        remaining = codes.copy()
        if selected_valid_heads is None:
            removed = np.bitwise_xor.reduce(masks, axis=2)
            remaining ^= removed
            return self.response.validate_codes(remaining)

        selected = np.asarray(selected_valid_heads)
        labels = self.valid_head_values(codes)
        if selected.shape != labels.shape:
            raise ValueError("Selected targets differ from the valid-head label shape")
        if not np.all((selected == 0) | (selected == 1)):
            raise ValueError("Selected target values must be binary")
        selected = selected.astype(bool)
        if np.any(selected & ~labels):
            raise ValueError("Only true target subsets have a Pauli-factor witness")

        available = {}
        shots, locations, slots = np.nonzero(heads >= 0)
        for shot, location, slot in zip(shots, locations, slots):
            head = heads[shot, location, slot]
            key = (int(shot), int(head))
            available.setdefault(key, (int(location), int(slot)))
        for shot, head in np.argwhere(selected):
            location, slot = available[(int(shot), int(head))]
            remaining[shot, location] ^= masks[shot, location, slot]
        return self.response.validate_codes(remaining)
