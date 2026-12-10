"""Place native correction heads and retain their full detector/logical effects.

The first two heads represent spatial Z/X corrections. The other two flip
actual native measurement records, including flag records. A record correction
can change both detectors and the logical frame through Noah's record maps.
"""

from enum import IntEnum

import numpy as np
from scipy.optimize import linear_sum_assignment

from training_data.detectors import record_indices
from training_data.planar_488.channels import InputChannel, SPATIAL_CHANNELS
from training_data.planar_488.evaluation import CorrectionEffect
from training_data.planar_488.evaluation import face_effects_to_detectors, spatial_logical_effect
from training_data.planar_488.targets import defined_spatial_targets, face_syndromes
from training_data.planar_488.tensors import MAXIMUM_FACE_WEIGHT


NATIVE_BASE_INPUT_CHANNELS = (
    InputChannel.X_DETECTION_EVENT,
    InputChannel.Z_DETECTION_EVENT,
    InputChannel.X_PRESENT,
    InputChannel.Z_PRESENT,
    InputChannel.FLAG_EVENT,
    InputChannel.FLAG_PRESENT,
)


class NativeInputChannel(IntEnum):
    RECORD_X_AND_FLAG_PRESENT = 6
    RECORD_Z_PRESENT = 7
    CYCLE_PHASE = 8


class NativeCorrectionChannel(IntEnum):
    Z_SPATIAL = 0
    X_SPATIAL = 1
    RECORD_X_AND_FLAG = 2
    RECORD_Z = 3


RECORD_CHANNELS = (
    (NativeCorrectionChannel.RECORD_X_AND_FLAG, NativeInputChannel.RECORD_X_AND_FLAG_PRESENT),
    (NativeCorrectionChannel.RECORD_Z, NativeInputChannel.RECORD_Z_PRESENT),
)
NATIVE_INPUT_CHANNELS = (
    *(channel.name.lower() for channel in NATIVE_BASE_INPUT_CHANNELS),
    *(channel.name.lower() for channel in NativeInputChannel),
)
NATIVE_INPUT_COUNT = len(NATIVE_INPUT_CHANNELS)
NATIVE_CORRECTION_EMBEDDING = "native_measurement_anchors_v1"
LEGACY_RECORD_PLACEMENT = "legacy"
DETERMINISTIC_RECORD_PLACEMENT = "deterministic_v2"
RECORD_PLACEMENTS = (LEGACY_RECORD_PLACEMENT, DETERMINISTIC_RECORD_PLACEMENT)


def record_groups(code, phase):
    """Partition a cycle's physical records into X-plus-flags and Z groups."""
    mapping = code.cycle_maps[phase]
    groups = []
    for basis in ("X", "Z"):
        positions = set()
        for record_mask in mapping["input_face_record_maps"][basis]:
            positions.update(record_indices(record_mask))
        groups.append(positions)
    flags = set()
    for record_mask in mapping["record_constraints"]:
        flags.update(record_indices(record_mask))
    if groups[0] & groups[1] or flags & (groups[0] | groups[1]):
        raise ValueError("Native measurement record groups overlap")
    groups[0].update(flags)
    if groups[0] | groups[1] != set(range(code.ancilla_count)):
        raise ValueError("Native measurement record groups omit a record")
    return [sorted(group) for group in groups]


def place_records(case, phase, *, deterministic_tie_break: bool = True):
    """Assign distinct nearby data anchors within each record output channel."""
    measurement_order = []
    for instruction in case.code.cycles[phase]:
        if instruction.name == "M":
            measurement_order.extend(target.value for target in instruction.targets_copy())
    if len(measurement_order) != case.code.ancilla_count:
        raise ValueError("Native cycle has an unexpected measurement order")
    coordinates = case.code.geometry["qubit_coords"]
    x_origin = min(position[0] for position in coordinates)
    y_origin = min(position[1] for position in coordinates)
    data_sites = np.array(case.layout.data_sites)
    placements = {}
    maximum_offset = 0.
    for group_index, records in enumerate(record_groups(case.code, phase)):
        centers = []
        for record in records:
            ancilla_index = measurement_order[record] - case.code.data_count
            x_coordinate, y_coordinate = case.code.geometry["ancilla_coords"][ancilla_index]
            row = (y_coordinate - y_origin) / 2
            column = x_coordinate - x_origin
            centers.append((row, column))
        offsets = np.array(centers)[:, None] - data_sites[None]
        squared_distances = np.sum(offsets ** 2, axis=2)
        if deterministic_tie_break:
            # Break equidistant ties using only local relative offsets so interior record
            # placements stay invariant across code distances d = 4L - 1.
            cost = squared_distances + 1e-7 * offsets[..., 0] + 1e-9 * offsets[..., 1]
        else:
            cost = squared_distances
        record_rows, anchors = linear_sum_assignment(cost)
        if len(record_rows) != len(records):
            raise ValueError("Not enough distinct anchors for native measurement records")
        head, presence = RECORD_CHANNELS[group_index]
        for record_row, anchor in zip(record_rows, anchors):
            record = records[record_row]
            row, column = case.layout.data_sites[anchor]
            placements[record] = (head, presence, row, column)
            separation = np.abs(offsets[record_row, anchor])
            record_offset = float(np.max(separation))
            maximum_offset = max(maximum_offset, record_offset)
    return placements, maximum_offset


class NativeCorrectionLayout:
    """Nine known inputs, four correction heads, and one exact linear effect basis.

    Flattened valid heads follow NumPy's boolean-mask order. A row of
    `head_positions` is (head, boundary, row, column). The corresponding rows
    of `detector_effects` and `logical_effects` describe the complete action.
    """

    def __init__(self, case, *, deterministic_tie_break: bool = True):
        self.case = case
        self.deterministic_tie_break = bool(deterministic_tie_break)
        boundaries = case.rounds + 1
        height, width = case.layout.shape
        self.base_inputs = np.zeros((NATIVE_INPUT_COUNT, boundaries, height, width), dtype=np.float32)
        self.target_mask = np.zeros((len(NativeCorrectionChannel), boundaries, height, width), dtype=bool)
        self.detector_positions = self._place_detectors()
        self._place_spatial_heads()
        self.record_positions, self.maximum_record_anchor_offset = self._place_record_heads()
        self.head_positions = np.argwhere(self.target_mask)
        self.detector_effects, self.logical_effects = self._build_effect_basis()

    def _place_detectors(self):
        positions = []
        occupied = set()
        for descriptor in self.case.descriptors:
            boundary = descriptor["round"]
            if descriptor["kind"] == "face":
                check_axis = "XZ".index(descriptor["basis"])
                channel = check_axis
                presence = int(InputChannel.X_PRESENT) + check_axis
                face = descriptor["face"]
                row, column = self.case.layout.face_sites[face]
                weight = self.case.face_weights[face] / MAXIMUM_FACE_WEIGHT
            elif descriptor["kind"] == "record_constraint":
                channel = InputChannel.FLAG_EVENT
                presence = InputChannel.FLAG_PRESENT
                phase = descriptor["phase"]
                constraint = descriptor["constraint"]
                row, column = self.case.layout.flag_sites[phase][constraint]
                weight = 1.
            else:
                raise ValueError("Unknown native detector kind")
            position = (channel, boundary, row, column)
            if position in occupied:
                raise ValueError("Native detector inputs collide")
            occupied.add(position)
            positions.append(position)
            self.base_inputs[presence, boundary, row, column] = weight
        return np.array(positions, dtype=np.int64)

    def _place_spatial_heads(self):
        boundaries = self.case.rounds + 1
        defined = defined_spatial_targets(self.case.basis, boundaries)
        for row, column in self.case.layout.data_sites:
            for component, head in SPATIAL_CHANNELS:
                self.target_mask[head, :, row, column] = defined[:, component]

    def _place_record_heads(self):
        placements = []
        maximum_offset = 0.
        for phase in (0, 1):
            phase_placements, offset = place_records(
                self.case, phase, deterministic_tie_break=self.deterministic_tie_break,
            )
            placements.append(phase_placements)
            maximum_offset = max(maximum_offset, offset)
        record_positions = []
        for cycle in range(self.case.rounds):
            phase = (self.case.start_phase + cycle) % 2
            self.base_inputs[NativeInputChannel.CYCLE_PHASE, cycle] = phase
            for record in range(self.case.code.ancilla_count):
                head, presence, row, column = placements[phase][record]
                record_positions.append((head, cycle, row, column))
                self.target_mask[head, cycle, row, column] = True
                self.base_inputs[presence, cycle, row, column] = 1
        final_phase = (self.case.start_phase + self.case.rounds - 1) % 2
        self.base_inputs[NativeInputChannel.CYCLE_PHASE, -1] = final_phase
        return np.array(record_positions, dtype=np.int64), maximum_offset

    def _build_effect_basis(self):
        head_count = len(self.head_positions)
        spatial_shape = (head_count, self.case.rounds + 1, 2, self.case.code.data_count)
        spatial = np.zeros(spatial_shape, dtype=bool)
        data_indices = {site: index for index, site in enumerate(self.case.layout.data_sites)}
        head_indices = {}
        for index, position in enumerate(self.head_positions):
            head, boundary, row, column = position
            head_indices[tuple(position)] = index
            if head < 2:
                component = 1 - int(head)
                data_index = data_indices[(int(row), int(column))]
                spatial[index, boundary, component, data_index] = True
        syndromes = face_syndromes(spatial, self.case.code.checks)
        detectors = face_effects_to_detectors(self.case.descriptors, syndromes)
        logical = spatial_logical_effect(self.case.code, self.case.basis, spatial)

        record_count = len(self.record_positions)
        measurements = np.broadcast_to(self.case.reference, (record_count, len(self.case.reference)))
        measurements = measurements.copy()
        record_indices = np.arange(record_count)
        measurements[record_indices, record_indices] ^= True
        record_detectors, record_logical = self.case.converter.convert(
            measurements=measurements, separate_observables=True,
        )
        for record, position in enumerate(self.record_positions):
            head_index = head_indices[tuple(position)]
            detectors[head_index] = record_detectors[record]
            logical[head_index] = record_logical[record]
        return detectors, logical

    def encode_inputs(self, detectors):
        values = np.asarray(detectors)
        if values.ndim != 2 or values.shape[1] != len(self.detector_positions):
            raise ValueError("Detector values must have shape (shot, native detector)")
        if not np.all((values == 0) | (values == 1)):
            raise ValueError("Detector values must be binary")
        shape = (len(values), *self.base_inputs.shape)
        inputs = np.broadcast_to(self.base_inputs, shape).copy()
        channels, boundaries, rows, columns = self.detector_positions.T
        inputs[:, channels, boundaries, rows, columns] = values
        return inputs

    def correction_effect(self, selected_heads) -> CorrectionEffect:
        """Interpret binary selected heads through the actual inference mask."""
        values = np.asarray(selected_heads)
        if values.ndim != 5 or values.shape[1:] != self.target_mask.shape:
            raise ValueError("Selected native heads differ from the correction layout")
        if not np.all((values == 0) | (values == 1)):
            raise ValueError("Select binary corrections before applying native heads")
        valid = values[:, self.target_mask].astype(np.uint8)
        # Unsigned overflow preserves parity because its modulus is even.
        detector_counts = valid @ self.detector_effects.astype(np.uint8)
        logical_counts = valid @ self.logical_effects.astype(np.uint8)
        detectors = (detector_counts % 2).astype(bool)
        logical = (logical_counts % 2).astype(bool)
        return CorrectionEffect(detectors=detectors, logical=logical)

    def encode_labels(self, valid_head_values):
        """Place binary labels in the same valid-head order as the effect basis."""
        values = np.asarray(valid_head_values)
        if values.ndim != 2 or values.shape[1] != len(self.head_positions):
            raise ValueError("Labels must have shape (shot, valid native head)")
        if not np.all((values == 0) | (values == 1)):
            raise ValueError("Native correction labels must be binary")
        labels = np.zeros((len(values), *self.target_mask.shape), dtype=np.float32)
        labels[:, self.target_mask] = values
        return labels
