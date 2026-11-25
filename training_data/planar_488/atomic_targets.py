"""Supervise complete physical fault effects as indivisible correction classes."""

import numpy as np

from training_data.planar_488.noise_response import FaultEffects, NoiseResponseTable


ATOMIC_TARGET_SCHEMA = "planar_488_atomic_complete_effect_targets_v1"


def packed_categorical_effects(response):
    """XOR each allowed whole source outcome, reserving row zero for identity.

    X/Z components describe propagation only. A sampled channel still chooses
    one complete categorical outcome; its components are never sampled as
    independent faults.
    """
    location_count = len(response.locations)
    allowed = np.zeros((location_count, 16), dtype=bool)
    for location_index, location in enumerate(response.locations):
        allowed[location_index, location.nonidentity_codes] = True
    locations, codes = np.nonzero(allowed)

    component_lookup = np.full((location_count, 4), -1, dtype=np.int64)
    component_logarithms = np.log2(response.component_masks)
    bit_indices = component_logarithms.astype(np.int64)
    component_indices = np.arange(len(bit_indices))
    component_lookup[response.component_locations, bit_indices] = component_indices
    component_effects = np.concatenate((response.detector_effects, response.logical_effects), axis=1)
    packed_components = np.packbits(component_effects, axis=1, bitorder="little")
    packed_width = packed_components.shape[1]
    packed_outcomes = np.zeros((len(locations) + 1, packed_width), dtype=np.uint8)
    for bit_index in range(4):
        active = (codes & (1 << bit_index)) != 0
        active_locations = locations[active]
        component_indices = component_lookup[active_locations, bit_index]
        if np.any(component_indices < 0):
            raise ValueError("A physical source outcome uses an absent response component")
        outcome_rows = np.flatnonzero(active)
        outcome_rows += 1
        packed_outcomes[outcome_rows] ^= packed_components[component_indices]
    return locations, codes, packed_outcomes


def unique_effect_rows(packed_outcomes):
    """Sort complete byte rows in a stable order shared by labels and readout."""
    packed_width = packed_outcomes.shape[1]
    if packed_width == 0:
        effects = np.zeros((1, 0), dtype=np.uint8)
        representatives = np.zeros(1, dtype=np.int64)
        outcome_to_class = np.zeros(len(packed_outcomes), dtype=np.int64)
        return effects, representatives, outcome_to_class
    row_type = np.dtype((np.void, packed_width))
    # Opaque byte rows preserve bytewise order without one sort field per detector.
    row_keys = packed_outcomes.view(row_type)
    row_keys = row_keys.reshape(-1)
    _, representatives, outcome_to_class = np.unique(
        row_keys, return_index=True, return_inverse=True,
    )
    effects = packed_outcomes[representatives]
    return effects, representatives, outcome_to_class


class AtomicEffectTargets:
    """Map complete categorical outcomes to detector-and-logical effect classes.

    Class zero is the empty action. Outcomes with the same full effect share
    one class, even when they occur at different physical sources. Classes with
    identical detectors but different logical effects are not supervised.

    A true positive class has a witness that erases one whole actual source
    outcome. This property does not make a false neural prediction safe.
    """

    schema = ATOMIC_TARGET_SCHEMA

    def __init__(self, response: NoiseResponseTable):
        self.response = response
        self.detector_count = response.detector_effects.shape[1]
        self.logical_count = response.logical_effects.shape[1]
        locations, codes, packed_outcomes = packed_categorical_effects(response)
        effects, representative_rows, outcome_to_class = unique_effect_rows(packed_outcomes)
        self.packed_effects = effects
        self.class_count = len(effects)
        self.supervised_classes = self._unambiguous_classes()
        self.outcome_classes = np.zeros((len(response.locations), 16), dtype=np.int64)
        self.outcome_classes[locations, codes] = outcome_to_class[1:]
        supervised_outcomes = self.supervised_classes[self.outcome_classes]
        self.outcome_classes[~supervised_outcomes] = 0

        physical_representatives = representative_rows - 1
        self.representative_locations = np.full(self.class_count, -1, dtype=np.int64)
        self.representative_codes = np.zeros(self.class_count, dtype=np.uint8)
        nonempty_classes = physical_representatives >= 0
        physical_rows = physical_representatives[nonempty_classes]
        self.representative_locations[nonempty_classes] = locations[physical_rows]
        self.representative_codes[nonempty_classes] = codes[physical_rows]

    def _unambiguous_classes(self):
        """Separate logical effects, including bits sharing a detector byte."""
        if self.detector_count == 0:
            return np.zeros(self.class_count, dtype=bool)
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

    def class_priors(self):
        """Compute exact odd-parity prevalence under independent categorical channels.

        Different branches of one physical channel are mutually exclusive.
        Their probabilities must be added before combining independent
        locations with the odd-parity formula.
        """
        location_count = len(self.response.locations)
        allowed = np.zeros((location_count, 16), dtype=bool)
        branch_probabilities = np.zeros(location_count, dtype=np.float64)
        for location_index, location in enumerate(self.response.locations):
            allowed[location_index, location.nonidentity_codes] = True
            branch_count = len(location.nonidentity_codes)
            branch_probabilities[location_index] = location.probability / branch_count
        locations, codes = np.nonzero(allowed)
        classes = self.outcome_classes[locations, codes]
        location_class_keys = locations * self.class_count + classes
        unique_keys, branch_to_key = np.unique(location_class_keys, return_inverse=True)
        probabilities = branch_probabilities[locations]
        per_channel_probability = np.bincount(branch_to_key, weights=probabilities)
        unique_classes = unique_keys % self.class_count
        parity_products = np.ones(self.class_count, dtype=np.float64)
        parity_factors = 1 - 2 * per_channel_probability
        np.multiply.at(parity_products, unique_classes, parity_factors)
        priors = (1 - parity_products) / 2
        priors[0] = 0
        return priors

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
