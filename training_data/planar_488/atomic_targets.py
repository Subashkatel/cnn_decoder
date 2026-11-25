"""Supervise complete physical fault effects as indivisible correction classes."""

import numpy as np

from training_data.planar_488.noise_response import FaultEffects, NoiseResponseTable
from training_data.planar_488.native_protocol import PROPAGATED_ROUND_SCHEMA


ATOMIC_TARGET_SCHEMA = "planar_488_atomic_complete_effect_targets_v1"


class AtomicEffectTargets:
    """Map complete categorical outcomes to detector-and-logical effect classes.

    Class zero is the empty action. Outcomes with the same full effect share
    one class, even if their native correction groups differ. Classes with
    identical detectors but different logical effects are not supervised.

    A true positive class has a witness that erases one whole actual source
    outcome. This property does not make a false neural prediction safe.
    """

    schema = ATOMIC_TARGET_SCHEMA

    def __init__(
        self,
        response: NoiseResponseTable,
        outcome_head_groups: np.ndarray,
        head_detectors: np.ndarray,
        head_logical: np.ndarray,
    ):
        self.response = response
        self.detector_count = head_detectors.shape[1]
        self.logical_count = head_logical.shape[1]
        self.head_count = len(head_detectors)
        location_count, outcome_count, group_width = outcome_head_groups.shape
        if location_count != len(response.locations) or outcome_count != 16:
            raise ValueError("Correction groups differ from the physical outcome lookup")
        if location_count == 0:
            raise ValueError("Atomic training targets require physical noise sources")

        flat_groups = outcome_head_groups.reshape(-1, group_width)
        groups, outcome_to_group = np.unique(flat_groups, axis=0, return_inverse=True)
        combined_head_effects = np.concatenate((head_detectors, head_logical), axis=1)
        packed_heads = np.packbits(combined_head_effects, axis=1, bitorder="little")
        group_effects = np.zeros((len(groups), packed_heads.shape[1]), dtype=np.uint8)
        for group_slot in range(group_width):
            head_indices = groups[:, group_slot]
            valid_groups = head_indices >= 0
            valid_head_indices = head_indices[valid_groups]
            group_effects[valid_groups] ^= packed_heads[valid_head_indices]

        effects, class_to_group, group_to_class = np.unique(
            group_effects, axis=0, return_index=True, return_inverse=True,
        )
        empty_effect = not np.any(effects[0])
        empty_group = np.all(groups[class_to_group[0]] == -1)
        if not empty_effect or not empty_group:
            raise ValueError("Class zero must be represented by the empty native action")

        self.packed_effects = effects
        self.class_head_groups = groups[class_to_group]
        self.class_count = len(effects)
        self.supervised_classes = self._unambiguous_classes()
        outcome_class_indices = group_to_class[outcome_to_group]
        self.outcome_classes = outcome_class_indices.reshape(location_count, outcome_count)
        supervised_outcomes = self.supervised_classes[self.outcome_classes]
        self.outcome_classes[~supervised_outcomes] = 0

    @classmethod
    def from_native_case(cls, case):
        """Use complete source groups before any combined spatial reduction."""
        if case.schema != PROPAGATED_ROUND_SCHEMA:
            raise ValueError("Atomic targets require complete propagated source groups")
        return cls(
            response=case.response,
            outcome_head_groups=case.targets.factor_heads,
            head_detectors=case.layout.detector_effects,
            head_logical=case.layout.logical_effects,
        )

    def _unambiguous_classes(self):
        """Separate logical effects, including bits sharing a detector byte."""
        detector_bytes = (self.detector_count + 7) // 8
        detector_keys = self.packed_effects[:, :detector_bytes].copy()
        remainder_bits = self.detector_count % 8
        if remainder_bits:
            detector_bit_mask = (1 << remainder_bits) - 1
            detector_keys[:, -1] &= detector_bit_mask
        _, class_to_detector_key, multiplicities = np.unique(
            detector_keys, axis=0, return_inverse=True, return_counts=True,
        )
        class_multiplicities = multiplicities[class_to_detector_key]
        supervised = class_multiplicities == 1
        supervised[0] = False
        return supervised

    def class_values(self, source_codes):
        """Return odd-occurrence targets with axes (shot, complete effect class)."""
        codes = self.response.validate_codes(source_codes)
        location_indices = np.arange(len(self.response.locations))
        source_classes = self.outcome_classes[location_indices, codes]
        values = np.zeros((len(codes), self.class_count), dtype=bool)
        for shot_index, classes in enumerate(source_classes):
            active_classes = classes[classes != 0]
            shot_values = values[shot_index]
            np.bitwise_xor.at(shot_values, active_classes, True)
        return values

    def correction_effect(self, selected_classes):
        """XOR complete selected actions into detector and logical changes."""
        selected = self._validate_class_values(selected_classes)
        packed_width = self.packed_effects.shape[1]
        packed = np.zeros((len(selected), packed_width), dtype=np.uint8)
        for shot_index, selected_values in enumerate(selected):
            class_indices = np.flatnonzero(selected_values)
            if len(class_indices) == 0:
                continue
            selected_effects = self.packed_effects[class_indices]
            packed[shot_index] = np.bitwise_xor.reduce(selected_effects, axis=0)
        bit_count = self.detector_count + self.logical_count
        effect_bits = np.unpackbits(packed, axis=1, count=bit_count, bitorder="little")
        effects = effect_bits.astype(bool)
        detector_effects = effects[:, :self.detector_count]
        logical_effects = effects[:, self.detector_count:]
        return FaultEffects(detectors=detector_effects, logical=logical_effects)

    def expand_native_heads(self, selected_classes):
        """Expand every class into its whole original native correction group."""
        selected = self._validate_class_values(selected_classes)
        heads = np.zeros((len(selected), self.head_count), dtype=bool)
        for shot_index, selected_values in enumerate(selected):
            groups = self.class_head_groups[selected_values]
            flat_heads = groups.ravel()
            valid_heads = flat_heads[flat_heads >= 0]
            shot_heads = heads[shot_index]
            np.bitwise_xor.at(shot_heads, valid_heads, True)
        return heads

    def erase_true_classes(self, source_codes, selected_classes):
        """Witness a true class subset by erasing complete actual source outcomes."""
        codes = self.response.validate_codes(source_codes)
        selected = self._validate_class_values(selected_classes)
        truth = self.class_values(codes)
        if selected.shape != truth.shape or np.any(selected & ~truth):
            raise ValueError("A whole-source witness requires a true class subset")
        remaining = codes.copy()
        for shot_index, selected_values in enumerate(selected):
            active_locations = np.flatnonzero(codes[shot_index])
            active_codes = codes[shot_index, active_locations]
            source_classes = self.outcome_classes[active_locations, active_codes]
            first_source_for_class = {}
            for location, class_index in zip(active_locations, source_classes):
                first_source_for_class.setdefault(int(class_index), int(location))
            selected_indices = np.flatnonzero(selected_values)
            for class_index in selected_indices:
                location = first_source_for_class[int(class_index)]
                remaining[shot_index, location] = 0
        return remaining

    def _validate_class_values(self, selected_classes):
        selected = np.asarray(selected_classes)
        if selected.ndim != 2 or selected.shape[1] != self.class_count:
            raise ValueError("Class values must have axes (shot, class)")
        if selected.dtype != bool:
            raise ValueError("Class actions must be Boolean")
        if np.any(selected[:, ~self.supervised_classes]):
            raise ValueError("An empty or ambiguous class cannot be selected")
        return selected
