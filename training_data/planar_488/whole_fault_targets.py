"""Supervise complete physical source faults that match one native correction.

Each eligible categorical outcome has exactly the same detector AND logical
effect as one output head. Unmatched outcomes remain in the physical samples
for cleanup. True output subsets have a witness that removes whole actual
source outcomes, instead of separating parts of one correlated fault.
"""

import hashlib

import numpy as np

from training_data.planar_488.native_corrections import NativeCorrectionChannel, NativeCorrectionLayout
from training_data.planar_488.native_protocol import WHOLE_FAULT_SCHEMA
from training_data.planar_488.noise_response import NoiseResponseTable


def effect_keys(detectors, logical):
    """Keep logically distinct effects separate even when their detectors agree."""
    detector_key = np.packbits(detectors).tobytes()
    complete_key = detector_key + logical.tobytes()
    return detector_key, complete_key


class WholeFaultTargets:
    """Compile a physical-outcome-to-head lookup without saved fault-basis data.

    Native record heads are preferred over equivalent spatial heads. Remaining
    ties follow the layout's stable valid-head order. A detector signature with
    conflicting single-source logical classes is excluded from supervision.
    Labels combine by XOR; no stabilizer reduction follows this combination,
    because that could break the whole-source witness for partial predictions.
    """

    schema = WHOLE_FAULT_SCHEMA

    def __init__(self, response: NoiseResponseTable, layout: NativeCorrectionLayout):
        circuit_text = str(layout.case.circuit.flattened())
        circuit_bytes = circuit_text.encode("utf-8")
        expected_hash = hashlib.sha256(circuit_bytes).hexdigest()
        if response.circuit_sha256 != expected_hash:
            raise ValueError("Physical responses and native layout belong to different circuits")
        self.response = response
        self.layout = layout
        self.component_indices = self._component_indices_by_location()
        preferred = self._preferred_head_lookup()
        self.outcome_heads, self.ambiguous_detector_classes = self._compile_outcomes(preferred)
        # One complete source occupies one slot in the common GPU target lookup.
        self.factor_heads = self.outcome_heads[..., None]

    def _component_indices_by_location(self):
        indices = np.full((len(self.response.locations), 4), -1, dtype=np.int64)
        for component, location in enumerate(self.response.component_locations):
            mask = int(self.response.component_masks[component])
            bit_index = mask.bit_length() - 1
            indices[location, bit_index] = component
        return indices

    def _preferred_head_lookup(self):
        channels = self.layout.head_positions[:, 0]
        first_record_channel = NativeCorrectionChannel.RECORD_X_AND_FLAG
        record_heads = np.flatnonzero(channels >= first_record_channel)
        spatial_heads = np.flatnonzero(channels < first_record_channel)
        order = np.concatenate((record_heads, spatial_heads))
        lookup = {}
        for head_index in order:
            detectors = self.layout.detector_effects[head_index]
            logical = self.layout.logical_effects[head_index]
            if not np.any(detectors) and not np.any(logical):
                continue
            _, key = effect_keys(detectors, logical)
            lookup.setdefault(key, int(head_index))
        return lookup

    def _outcome_effect(self, location, code):
        components = []
        for bit_index in range(4):
            if code & (1 << bit_index):
                component = self.component_indices[location, bit_index]
                if component < 0:
                    raise ValueError("A physical outcome is absent from its response basis")
                components.append(component)
        detector_rows = self.response.detector_effects[components]
        logical_rows = self.response.logical_effects[components]
        detectors = np.logical_xor.reduce(detector_rows, axis=0)
        logical = np.logical_xor.reduce(logical_rows, axis=0)
        return detectors, logical

    def _compile_outcomes(self, preferred):
        candidates = []
        logical_classes = {}
        for location_index, location in enumerate(self.response.locations):
            for code in location.nonidentity_codes:
                detectors, logical = self._outcome_effect(location_index, code)
                detector_key, complete_key = effect_keys(detectors, logical)
                logical_classes.setdefault(detector_key, set()).add(logical.tobytes())
                head_index = preferred.get(complete_key)
                if head_index is not None:
                    candidates.append((location_index, code, detector_key, head_index))
        ambiguous = {key for key, values in logical_classes.items() if len(values) > 1}
        outcomes = np.full((len(self.response.locations), 16), -1, dtype=np.int64)
        for location_index, code, detector_key, head_index in candidates:
            if detector_key not in ambiguous:
                outcomes[location_index, code] = head_index
        return outcomes, len(ambiguous)

    def selected_outcomes(self, source_codes):
        """Return a valid-head index per physical source, or -1 for cleanup."""
        codes = self.response.validate_codes(source_codes)
        locations = np.arange(len(self.response.locations))
        return self.outcome_heads[locations, codes]

    def valid_head_values(self, source_codes):
        """Combine eligible complete source outcomes by binary parity."""
        outcomes = self.selected_outcomes(source_codes)
        shots, locations = np.nonzero(outcomes >= 0)
        heads = outcomes[shots, locations]
        values = np.zeros((len(outcomes), len(self.layout.head_positions)), dtype=bool)
        np.bitwise_xor.at(values, (shots, heads), True)
        return values

    def labels_from_codes(self, source_codes):
        """Encode teacher labels using exactly the inference head mask and order."""
        values = self.valid_head_values(source_codes)
        return self.layout.encode_labels(values)

    def remaining_codes(self, source_codes, selected_valid_heads=None):
        """Give a physical witness for all eligible targets or a true subset.

        With no subset, remove all eligible source outcomes, including pairs
        whose effects cancel. For a supplied true subset, remove one whole
        actual source outcome per selected positive head. Identity is code 0.
        """
        codes = self.response.validate_codes(source_codes)
        outcomes = self.selected_outcomes(codes)
        remaining = codes.copy()
        if selected_valid_heads is None:
            remaining[outcomes >= 0] = 0
            return remaining

        selected = np.asarray(selected_valid_heads)
        labels = self.valid_head_values(codes)
        if selected.shape != labels.shape:
            raise ValueError("Selected targets differ from the valid-head label shape")
        if not np.all((selected == 0) | (selected == 1)):
            raise ValueError("Selected target values must be binary")
        selected = selected.astype(bool)
        if np.any(selected & ~labels):
            raise ValueError("Only true target subsets have a whole-source witness")
        shots, locations = np.nonzero(outcomes >= 0)
        available = {}
        for shot, location in zip(shots, locations):
            head = outcomes[shot, location]
            available.setdefault((int(shot), int(head)), int(location))
        for shot, head in np.argwhere(selected):
            location = available[(int(shot), int(head))]
            remaining[shot, location] = 0
        return remaining
