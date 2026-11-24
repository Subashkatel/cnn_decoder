"""Compile complete physical source outcomes into local native correction groups."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from training_data.planar_488.native_propagation import FrameObserver
from training_data.planar_488.native_propagation import head_measurements, observed_components
from training_data.planar_488.targets import reduce_spatial_targets
from training_data.planar_488.whole_fault_targets import WholeFaultTargets


WHOLE_FAULT_PRIORITY = (-1,)


@dataclass(frozen=True)
class SourceOutcome:
    """One allowed categorical outcome, in packed detector/logical and frame bases."""

    location: int
    code: int
    effect_bits: int
    frame_bits: int
    measurement_bits: int


@dataclass(frozen=True)
class CorrectionGroup:
    """Packed head parity and its deterministic local-representative priority."""

    head_bits: int
    cost: tuple


def packed_rows(values):
    """Pack Boolean rows into little-endian integers so addition is exact XOR."""
    packed = np.packbits(values, axis=1, bitorder="little")
    rows = []
    for row in packed:
        row_bytes = row.tobytes()
        rows.append(int.from_bytes(row_bytes, "little"))
    return rows


def active_indices(bits):
    """Visit set-bit positions in increasing order without scanning absent bits."""
    while bits:
        lowest_bit = bits & -bits
        bit_index = lowest_bit.bit_length() - 1
        yield bit_index
        bits ^= lowest_bit


class PropagatedFaultTargets(WholeFaultTargets):
    """Choose one local group for each unambiguous complete source effect.

    Matching includes every flag detector and logical observable. Single-head
    whole-fault matches take priority; other ties favor source-round records,
    fewer heads, a smaller space/time span, then a stable head-index order.
    Categorical noise channels and sampled physical inputs remain unchanged.
    Independent subsets of these groups' heads need not erase actual sources.
    """

    schema = "planar_488_propagated_fault_targets_prototype_v1"

    def __init__(self, response, layout, *, component_batch_size=1024):
        if component_batch_size < 1:
            raise ValueError("Component batch size must be positive")
        super().__init__(response, layout)
        self.physical = layout.case
        self.head_count = len(layout.head_positions)
        self.detector_count = response.detector_effects.shape[1]
        self.detector_mask = (1 << self.detector_count) - 1
        head_effects = np.concatenate((layout.detector_effects, layout.logical_effects), axis=1)
        component_effects = np.concatenate((response.detector_effects, response.logical_effects), axis=1)
        self.head_effects = packed_rows(head_effects)
        self.component_effects = packed_rows(component_effects)
        self.source_cycles = self._source_cycles()
        measurements, record_heads = head_measurements(self.physical, layout)
        self.head_measurements = packed_rows(measurements)
        self.record_heads = record_heads.tolist()
        self.record_mask = (1 << len(record_heads)) - 1
        self.data_heads = self._data_head_indices()
        self.spatial_cache = {}
        self.reduction_cache = {0: 0}
        self.frame_bits, self.measurement_bits = self._source_responses(component_batch_size)
        outcomes = self._source_outcomes()
        self._compile_classes(outcomes)

    def _source_cycles(self):
        """Assign reset faults to the round whose input boundary follows that reset."""
        cycles_by_instruction = []
        cycle = -1
        data_count = self.physical.code.data_count
        for instruction in self.physical.circuit.flattened():
            targets = instruction.targets_copy()
            ancilla_reset = instruction.name == "R" and targets and targets[0].value >= data_count
            if ancilla_reset:
                cycle += 1
            cycles_by_instruction.append(cycle)
        cycles = []
        for location in self.response.locations:
            cycles.append(cycles_by_instruction[location.instruction_index])
        return cycles

    def _data_head_indices(self):
        """Map fixed X/Z data frames to the defined native Z/X output channels."""
        data_count = self.physical.code.data_count
        shape = (self.physical.rounds + 1, 2, data_count)
        indices = np.full(shape, -1, dtype=np.int64)
        data_indices = {}
        for qubit, site in enumerate(self.physical.layout.data_sites):
            data_indices[site] = qubit
        for head, position in enumerate(self.layout.head_positions):
            channel, boundary, row, column = position
            if channel >= 2:
                continue
            site = (int(row), int(column))
            qubit = data_indices[site]
            indices[boundary, 1 - channel, qubit] = head
        return indices

    def _source_responses(self, batch_size):
        """Observe each deterministic component at its source round's output boundary."""
        frame_bits = []
        measurement_bits = []
        response = self.response
        component_count = len(response.component_locations)
        circuit = self.physical.circuit.flattened()
        for first in range(0, component_count, batch_size):
            last = min(first + batch_size, component_count)
            shot_count = last - first
            locations = response.component_locations[first:last]
            masks = response.component_masks[first:last]

            def wrap(simulator):
                return FrameObserver(simulator, self.physical, shot_count)

            effects, observer = observed_components(circuit, response.locations, locations, masks, wrap)
            np.testing.assert_array_equal(effects.detectors, response.detector_effects[first:last])
            np.testing.assert_array_equal(effects.logical, response.logical_effects[first:last])
            boundaries = np.stack(observer.boundaries, axis=1)
            output_boundaries = []
            for location in locations:
                boundary = max(0, self.source_cycles[location] + 1)
                output_boundaries.append(boundary)
            shots = np.arange(shot_count)
            frames = boundaries[shots, output_boundaries]
            flat_frames = frames.reshape(shot_count, -1)
            frame_bits.extend(packed_rows(flat_frames))
            measurements = observer.get_measurement_flips()
            measurement_rows = measurements.T
            measurement_bits.extend(packed_rows(measurement_rows))
        return frame_bits, measurement_bits

    def _source_outcomes(self):
        """Combine component responses without splitting categorical physical outcomes."""
        outcomes = []
        for location_index, location in enumerate(self.response.locations):
            for code in location.nonidentity_codes:
                effect_bits = 0
                frame_bits = 0
                measurement_bits = 0
                for bit_index in range(4):
                    if not code & (1 << bit_index):
                        continue
                    component = self.component_indices[location_index, bit_index]
                    assert component >= 0
                    effect_bits ^= self.component_effects[component]
                    frame_bits ^= self.frame_bits[component]
                    measurement_bits ^= self.measurement_bits[component]
                outcome = SourceOutcome(
                    location=location_index, code=code, effect_bits=effect_bits,
                    frame_bits=frame_bits, measurement_bits=measurement_bits,
                )
                outcomes.append(outcome)
        return outcomes

    def _reduced_frame(self, frame):
        if frame not in self.reduction_cache:
            component_count = 2 * self.physical.code.data_count
            bits = [(frame >> index) & 1 for index in range(component_count)]
            values = np.array(bits, dtype=bool)
            spatial = values.reshape(1, 2, -1)
            reduced = reduce_spatial_targets(spatial, self.physical.code.checks)
            flat_reduced = reduced.reshape(1, -1)
            reduced_bits = packed_rows(flat_reduced)
            self.reduction_cache[frame] = reduced_bits[0]
        return self.reduction_cache[frame]

    def _spatial_group(self, frame, boundaries):
        """Place one frame and compute its complete head and measurement effects."""
        key = (frame, boundaries)
        if key in self.spatial_cache:
            return self.spatial_cache[key]
        head_bits = 0
        effect_bits = 0
        measurement_bits = 0
        for bit in active_indices(frame):
            component, qubit = divmod(bit, self.physical.code.data_count)
            boundary = boundaries[component]
            head = int(self.data_heads[boundary, component, qubit])
            if head < 0:
                continue
            head_bits ^= 1 << head
            effect_bits ^= self.head_effects[head]
            measurement_bits ^= self.head_measurements[head]
        group = (head_bits, effect_bits, measurement_bits)
        self.spatial_cache[key] = group
        return group

    def _candidate_groups(self, outcome):
        """Try both adjacent boundaries and solve the remaining raw record parity."""
        cycle = self.source_cycles[outcome.location]
        boundaries = (max(0, cycle), max(0, cycle + 1))
        reduced = self._reduced_frame(outcome.frame_bits)
        cycle_mask = 0
        if cycle >= 0:
            cycle_mask = (1 << self.physical.code.ancilla_count) - 1
            cycle_mask <<= cycle * self.physical.code.ancilla_count
        placements = set(product(boundaries, repeat=2))
        for placement in sorted(placements):
            _, raw_effect, raw_measurements = self._spatial_group(outcome.frame_bits, placement)
            head_bits, candidate_effect, _ = self._spatial_group(reduced, placement)
            assert raw_effect == candidate_effect
            record_bits = (outcome.measurement_bits ^ raw_measurements) & self.record_mask
            for record in active_indices(record_bits):
                head = self.record_heads[record]
                head_bits ^= 1 << head
                candidate_effect ^= self.head_effects[head]
            if candidate_effect != outcome.effect_bits:
                continue
            indices = tuple(active_indices(head_bits))
            positions = self.layout.head_positions[list(indices)]
            coordinates = positions[:, 1:]
            maximum_coordinates = coordinates.max(axis=0)
            minimum_coordinates = coordinates.min(axis=0)
            spans = maximum_coordinates - minimum_coordinates
            outside_cycle = record_bits & ~cycle_mask
            outside_count = outside_cycle.bit_count()
            space_span = int(spans[1] + spans[2])
            cost = (outside_count, len(indices), int(spans[0]), space_span, indices)
            yield CorrectionGroup(head_bits=head_bits, cost=cost)

    def _compile_classes(self, outcomes):
        logical_classes = {}
        for outcome in outcomes:
            detectors = outcome.effect_bits & self.detector_mask
            logical = outcome.effect_bits >> self.detector_count
            logical_classes.setdefault(detectors, set()).add(logical)
        ambiguous = set()
        for detectors, classes in logical_classes.items():
            if len(classes) > 1:
                ambiguous.add(detectors)
        groups_by_effect = {}
        for outcome in outcomes:
            detectors = outcome.effect_bits & self.detector_mask
            if not outcome.effect_bits or detectors in ambiguous:
                continue
            head = int(self.outcome_heads[outcome.location, outcome.code])
            if head >= 0:
                group = CorrectionGroup(head_bits=1 << head, cost=WHOLE_FAULT_PRIORITY)
                groups_by_effect[outcome.effect_bits] = group
                continue
            previous = groups_by_effect.get(outcome.effect_bits)
            if previous is not None and previous.cost == WHOLE_FAULT_PRIORITY:
                continue
            for group in self._candidate_groups(outcome):
                previous = groups_by_effect.get(outcome.effect_bits)
                if previous is None or group.cost < previous.cost:
                    groups_by_effect[outcome.effect_bits] = group
        self._build_lookup(outcomes, groups_by_effect, len(ambiguous))

    def _build_lookup(self, outcomes, groups_by_effect, ambiguous_count):
        """Store bounded per-outcome groups and report physical source probability mass."""
        group_sizes = [group.head_bits.bit_count() for group in groups_by_effect.values()]
        largest_group = max(group_sizes, default=1)
        location_count = len(self.response.locations)
        self.factor_heads = np.full((location_count, 16, largest_group), -1, dtype=np.int64)
        self.matched = np.zeros((location_count, 16), dtype=bool)
        eligible_mass = 0.
        invisible_mass = 0.
        missing_mass = 0.
        for outcome in outcomes:
            location = self.response.locations[outcome.location]
            probability = location.probability / len(location.nonidentity_codes)
            if outcome.effect_bits == 0:
                invisible_mass += probability
                continue
            if outcome.effect_bits not in groups_by_effect:
                missing_mass += probability
                continue
            group = groups_by_effect[outcome.effect_bits]
            heads = list(active_indices(group.head_bits))
            self.factor_heads[outcome.location, outcome.code, :len(heads)] = heads
            self.matched[outcome.location, outcome.code] = True
            reconstructed = 0
            for head in heads:
                reconstructed ^= self.head_effects[head]
            assert reconstructed == outcome.effect_bits
            eligible_mass += probability
        outside_cycle_count = 0
        for group in groups_by_effect.values():
            if group.cost != WHOLE_FAULT_PRIORITY and group.cost[0] > 0:
                outside_cycle_count += 1
        self.compilation = {
            "complete_effect_classes": len(groups_by_effect),
            "max_heads_per_outcome": largest_group,
            "ambiguous_detector_classes": ambiguous_count,
            "matched_source_mass": eligible_mass,
            "zero_effect_source_mass": invisible_mass,
            "unmatched_source_mass": missing_mass,
            "classes_with_records_outside_source_cycle": outside_cycle_count,
        }

    def selected_outcomes(self, source_codes):
        codes = self.response.validate_codes(source_codes)
        locations = np.arange(len(self.response.locations))
        heads = self.factor_heads[locations, codes]
        return heads.reshape(len(codes), -1)

    def remaining_codes(self, source_codes, selected_valid_heads=None):
        """Erase matched complete sources; independent head subsets have no such claim."""
        if selected_valid_heads is not None:
            raise ValueError("Independent head subsets do not guarantee erasure of original sources")
        codes = self.response.validate_codes(source_codes)
        locations = np.arange(len(self.response.locations))
        selected = self.matched[locations, codes]
        remaining = codes.copy()
        remaining[selected] = 0
        return remaining
