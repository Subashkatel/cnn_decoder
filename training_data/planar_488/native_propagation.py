"""Observe native fault frames without changing Stim's global simulator class."""

import numpy as np
import stim

from training_data.planar_488.categorical_noise import SUPPORTED_CHANNELS
from training_data.planar_488.categorical_noise import extract_noise_locations
from training_data.planar_488.noise_response import _component_basis, _simulate_component_batch
from training_data.planar_488.trajectory import corrected_frame


class FrameObserver:
    """Capture data frames after reset noise and before each round's gates.

    Record corrections carry their own byproduct effects. These observations
    undo physical Hadamards without subtracting record-dependent byproducts.
    All fault injection and Clifford execution stay in the component compiler.
    """

    def __init__(self, simulator, physical_case, shots):
        self.simulator = simulator
        self.physical_case = physical_case
        data_count = physical_case.code.data_count
        self.zero_byproducts = np.zeros((shots, 2, data_count), dtype=bool)
        self.boundaries = []
        self.reset_count = 0
        self.waiting_for_tick = False

    def __getattr__(self, name):
        return getattr(self.simulator, name)

    def capture(self, hadamards):
        """Store a frame in fixed X/Z data-qubit order at one input boundary."""
        data_count = self.physical_case.code.data_count
        frame = corrected_frame(
            self.simulator, data_count, hadamards, self.zero_byproducts,
        )
        self.boundaries.append(frame)

    def do(self, instruction):
        physical = self.physical_case
        targets = instruction.targets_copy()
        data_count = physical.code.data_count
        if instruction.name == "TICK" and self.waiting_for_tick:
            boundary = self.reset_count - 1
            phase = (physical.start_phase + boundary) % 2
            hadamards = physical.code.cycle_maps[phase]["input_h_frame"]
            self.capture(hadamards)
            self.waiting_for_tick = False
        data_readout = instruction.name == "M" and targets and targets[0].value < data_count
        if data_readout:
            hadamards = []
            if physical.basis == "X":
                hadamards = list(range(data_count))
            self.capture(hadamards)
        self.simulator.do(instruction)
        ancilla_reset = instruction.name == "R" and targets and targets[0].value >= data_count
        if ancilla_reset:
            self.reset_count += 1
            self.waiting_for_tick = True


def observed_components(circuit, locations, component_locations, component_masks, wrap=None):
    """Run the shared deterministic compiler with one isolated observation wrapper."""
    constructed = []

    def construct(**arguments):
        simulator = stim.FlipSimulator(**arguments)
        if wrap is not None:
            simulator = wrap(simulator)
        constructed.append(simulator)
        return simulator

    effects = _simulate_component_batch(
        circuit, locations, component_locations, component_masks,
        simulator_factory=construct,
    )
    if len(constructed) != 1:
        raise RuntimeError("A component batch must construct exactly one simulator")
    return effects, constructed[0]


def spatial_probe_circuit(physical, layout):
    """Insert a zero-probability source for each defined spatial correction head."""
    data_count = physical.code.data_count
    data_indices = {}
    for qubit, site in enumerate(physical.layout.data_sites):
        data_indices[site] = qubit
    heads_by_boundary = {}
    for head_index, position in enumerate(layout.head_positions):
        channel, boundary, row, column = position
        if channel >= 2:
            continue
        site = (int(row), int(column))
        qubit = data_indices[site]
        entry = (head_index, int(channel), qubit)
        heads_by_boundary.setdefault(int(boundary), []).append(entry)
    circuit = stim.Circuit()
    inserted_heads = []

    def insert_boundary(boundary, hadamards):
        for head_index, channel, qubit in heads_by_boundary[boundary]:
            # Spatial output channels are Z/X; the physical component order is X/Z.
            component = 1 - channel
            if qubit in hadamards:
                component = 1 - component
            pauli = "XZ"[component]
            circuit.append(pauli + "_ERROR", [qubit], 0.)
            inserted_heads.append(head_index)

    reset_count = 0
    waiting_for_tick = False
    for instruction in physical.circuit.flattened():
        if instruction.name in SUPPORTED_CHANNELS:
            continue
        targets = instruction.targets_copy()
        if instruction.name == "TICK" and waiting_for_tick:
            boundary = reset_count - 1
            phase = (physical.start_phase + boundary) % 2
            hadamards = physical.code.cycle_maps[phase]["input_h_frame"]
            insert_boundary(boundary, hadamards)
            waiting_for_tick = False
        data_readout = instruction.name == "M" and targets and targets[0].value < data_count
        if data_readout:
            hadamards = ()
            if physical.basis == "X":
                hadamards = range(data_count)
            insert_boundary(physical.rounds, hadamards)
        circuit.append(instruction)
        ancilla_reset = instruction.name == "R" and targets and targets[0].value >= data_count
        if ancilla_reset:
            reset_count += 1
            waiting_for_tick = True
    spatial_heads = layout.head_positions[:, 0] < 2
    spatial_head_count = np.count_nonzero(spatial_heads)
    if len(inserted_heads) != spatial_head_count:
        raise ValueError("The physical probe omitted a native spatial head")
    head_indices = np.array(inserted_heads, dtype=np.int64)
    return circuit, head_indices


def head_measurements(physical, layout):
    """Represent each primitive correction in the complete measurement record."""
    probe, spatial_heads = spatial_probe_circuit(physical, layout)
    locations = extract_noise_locations(probe)
    components, masks = _component_basis(locations)
    effects, simulator = observed_components(probe, locations, components, masks)
    np.testing.assert_array_equal(effects.detectors, layout.detector_effects[spatial_heads])
    np.testing.assert_array_equal(effects.logical, layout.logical_effects[spatial_heads])
    measurement_flips = simulator.get_measurement_flips()
    spatial_measurements = measurement_flips.T
    head_count = len(layout.head_positions)
    measurement_count = spatial_measurements.shape[1]
    responses = np.zeros((head_count, measurement_count), dtype=bool)
    responses[spatial_heads] = spatial_measurements
    head_by_position = {}
    for head, position in enumerate(layout.head_positions):
        head_by_position[tuple(position)] = head
    record_heads = []
    for position in layout.record_positions:
        head = head_by_position[tuple(position)]
        record_heads.append(head)
    record_heads = np.array(record_heads, dtype=np.int64)
    record_indices = np.arange(len(record_heads))
    responses[record_heads, record_indices] = True
    reference_records = responses ^ physical.reference
    detectors, logical = physical.converter.convert(
        measurements=reference_records, separate_observables=True,
    )
    np.testing.assert_array_equal(detectors, layout.detector_effects)
    np.testing.assert_array_equal(logical, layout.logical_effects)
    return responses, record_heads
