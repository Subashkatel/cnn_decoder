"""Jointly sample circuit faults, detector events, and corrected data frames."""

from dataclasses import dataclass

import numpy as np
import stim

from training_data.detectors import record_indices
from training_data.planar_488.channels import PAULI_ORDER
from training_data.planar_488.code import PlanarCode


ANNOTATIONS = {"QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "TICK"}
ONE_QUBIT_NOISE_GATES = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "PAULI_CHANNEL_1"}
TWO_QUBIT_NOISE_GATES = {"DEPOLARIZE2", "PAULI_CHANNEL_2"}
NOISE_GATES = ONE_QUBIT_NOISE_GATES | TWO_QUBIT_NOISE_GATES


@dataclass
class Trajectory:
    """Audit physical frames and fresh error contributions as (shot, boundary, X/Z, data)."""

    frames: np.ndarray
    measurement_flips: np.ndarray
    detector_events: np.ndarray
    logical_flips: np.ndarray
    opening_temporal_reference: np.ndarray
    independent_spatial_errors: np.ndarray | None = None
    deferred_spatial_errors: np.ndarray | None = None


@dataclass
class CycleFaultTable:
    """Exact single-cycle backward propagation for every elementary X/Z fault position."""

    clifford_ops: list[tuple[str, tuple[int, ...]]]
    e_x: np.ndarray
    e_z: np.ndarray
    delta_sx: np.ndarray
    delta_sz: np.ndarray
    true_sx: np.ndarray
    true_sz: np.ndarray


def _record_map_matrix(record_masks: list[int], ancilla_count: int) -> np.ndarray:
    """Build binary matrix of shape (ancilla_count, len(record_masks)) for GF(2) parities."""
    matrix = np.zeros((ancilla_count, len(record_masks)), dtype=np.uint8)
    for column_index, mask in enumerate(record_masks):
        for record_index in record_indices(mask):
            matrix[record_index, column_index] = 1
    return matrix


def build_cycle_fault_table(code: PlanarCode, phase: int) -> CycleFaultTable:
    """Precompute canonical data error and round syndrome for every fault slot in one cycle."""
    data_count = code.data_count
    ancilla_count = code.ancilla_count
    qubit_count = data_count + ancilla_count
    clifford_ops: list[tuple[str, tuple[int, ...]]] = []
    for instruction in code.cycles[phase].flattened():
        if instruction.name in ANNOTATIONS:
            continue
        targets = tuple(target.value for target in instruction.targets_copy())
        clifford_ops.append((instruction.name, targets))

    op_count = len(clifford_ops)
    width = 2 * data_count + ancilla_count
    state = np.zeros((2, qubit_count, width), dtype=bool)
    data_eye = np.eye(data_count, dtype=bool)
    state[0, :data_count, :data_count] = data_eye
    state[1, :data_count, data_count : 2 * data_count] = data_eye
    raw = np.empty((op_count + 1, 2, qubit_count, width), dtype=bool)
    raw[op_count] = state

    meas_cursor = ancilla_count
    for pos in range(op_count - 1, -1, -1):
        gate_name, targets = clifford_ops[pos]
        if gate_name == "M":
            meas_cursor -= len(targets)
            if meas_cursor < 0:
                raise ValueError("Cycle measurement count exceeds ancilla count")
            state[:, list(targets), :] = False
            for offset, ancilla_qubit in enumerate(targets):
                state[0, ancilla_qubit, 2 * data_count + meas_cursor + offset] = True
        elif gate_name == "H":
            target_list = list(targets)
            x_rows = state[0, target_list].copy()
            state[0, target_list] = state[1, target_list]
            state[1, target_list] = x_rows
        elif gate_name == "CZ":
            for first, second in reversed(list(zip(targets[0::2], targets[1::2]))):
                state[0, first] ^= state[1, second]
                state[0, second] ^= state[1, first]
        elif gate_name == "CX":
            for control, target in reversed(list(zip(targets[0::2], targets[1::2]))):
                state[0, control] ^= state[0, target]
                state[1, target] ^= state[1, control]
        elif gate_name == "R":
            state[:, list(targets), :] = False
        else:
            raise ValueError(f"Unsupported Clifford gate in cycle fault table: {gate_name}")
        raw[pos] = state
    if meas_cursor != 0:
        raise ValueError("Cycle measurements did not match ancilla count")

    phase_map = code.cycle_maps[phase]
    x_out = raw[:, :, :, :data_count].copy()
    z_out = raw[:, :, :, data_count : 2 * data_count].copy()
    m_u8 = raw[:, :, :, 2 * data_count :].astype(np.uint8)

    output_h = phase_map["output_h_frame"]
    if output_h:
        h_x = x_out[..., output_h].copy()
        x_out[..., output_h] = z_out[..., output_h]
        z_out[..., output_h] = h_x

    pf_x_mat = _record_map_matrix(phase_map["pauli_frame_x"], ancilla_count)
    pf_z_mat = _record_map_matrix(phase_map["pauli_frame_z"], ancilla_count)
    x_out ^= ((m_u8 @ pf_x_mat) % 2).astype(bool)
    z_out ^= ((m_u8 @ pf_z_mat) % 2).astype(bool)

    input_maps = phase_map["input_face_record_maps"]
    in_x_mat = _record_map_matrix(input_maps["X"], ancilla_count)
    in_z_mat = _record_map_matrix(input_maps["Z"], ancilla_count)
    delta_sx = ((m_u8 @ in_x_mat) % 2).astype(bool)
    delta_sz = ((m_u8 @ in_z_mat) % 2).astype(bool)

    true_sx = ((z_out.astype(np.uint8) @ code.checks.T) % 2).astype(bool)
    true_sz = ((x_out.astype(np.uint8) @ code.checks.T) % 2).astype(bool)
    return CycleFaultTable(
        clifford_ops=clifford_ops,
        e_x=x_out,
        e_z=z_out,
        delta_sx=delta_sx,
        delta_sz=delta_sz,
        true_sx=true_sx,
        true_sz=true_sz,
    )


def build_cycle_fault_tables(code: PlanarCode) -> tuple[CycleFaultTable, ...]:
    """Precompute backward fault tables for every cycle phase of the code."""
    return tuple(build_cycle_fault_table(code, phase) for phase in range(len(code.cycles)))


def _accumulate_deferred_noise(
    deferred_spatial: np.ndarray,
    round_index: int,
    table: CycleFaultTable,
    clifford_pos: int,
    instruction_name: str,
    targets: list[int],
    fault_x: np.ndarray,
    fault_z: np.ndarray,
) -> None:
    """Route each fired gate fault to boundary k or k+1 independently per CSS X/Z basis."""
    if not targets:
        return
    if instruction_name in ONE_QUBIT_NOISE_GATES:
        q_targets = np.asarray(targets, dtype=np.intp)
        fx_t = fault_x[q_targets]
        fz_t = fault_z[q_targets]
        site_idx, shot_idx = np.nonzero(fx_t | fz_t)
        if shot_idx.size == 0:
            return
        q_arr = q_targets[site_idx]
        has_x = fx_t[site_idx, shot_idx][:, None]
        has_z = fz_t[site_idx, shot_idx][:, None]
        ex = (has_x & table.e_x[clifford_pos, 0, q_arr]) ^ (has_z & table.e_x[clifford_pos, 1, q_arr])
        ez = (has_x & table.e_z[clifford_pos, 0, q_arr]) ^ (has_z & table.e_z[clifford_pos, 1, q_arr])
        dsx = (has_x & table.delta_sx[clifford_pos, 0, q_arr]) ^ (has_z & table.delta_sx[clifford_pos, 1, q_arr])
        dsz = (has_x & table.delta_sz[clifford_pos, 0, q_arr]) ^ (has_z & table.delta_sz[clifford_pos, 1, q_arr])
        stx = (has_x & table.true_sx[clifford_pos, 0, q_arr]) ^ (has_z & table.true_sx[clifford_pos, 1, q_arr])
        stz = (has_x & table.true_sz[clifford_pos, 0, q_arr]) ^ (has_z & table.true_sz[clifford_pos, 1, q_arr])
    elif instruction_name in TWO_QUBIT_NOISE_GATES:
        qa_targets = np.asarray(targets[0::2], dtype=np.intp)
        qb_targets = np.asarray(targets[1::2], dtype=np.intp)
        fxa, fza = fault_x[qa_targets], fault_z[qa_targets]
        fxb, fzb = fault_x[qb_targets], fault_z[qb_targets]
        pair_idx, shot_idx = np.nonzero(fxa | fza | fxb | fzb)
        if shot_idx.size == 0:
            return
        qa = qa_targets[pair_idx]
        qb = qb_targets[pair_idx]
        ha_x = fxa[pair_idx, shot_idx][:, None]
        ha_z = fza[pair_idx, shot_idx][:, None]
        hb_x = fxb[pair_idx, shot_idx][:, None]
        hb_z = fzb[pair_idx, shot_idx][:, None]
        ex = (
            (ha_x & table.e_x[clifford_pos, 0, qa])
            ^ (ha_z & table.e_x[clifford_pos, 1, qa])
            ^ (hb_x & table.e_x[clifford_pos, 0, qb])
            ^ (hb_z & table.e_x[clifford_pos, 1, qb])
        )
        ez = (
            (ha_x & table.e_z[clifford_pos, 0, qa])
            ^ (ha_z & table.e_z[clifford_pos, 1, qa])
            ^ (hb_x & table.e_z[clifford_pos, 0, qb])
            ^ (hb_z & table.e_z[clifford_pos, 1, qb])
        )
        dsx = (
            (ha_x & table.delta_sx[clifford_pos, 0, qa])
            ^ (ha_z & table.delta_sx[clifford_pos, 1, qa])
            ^ (hb_x & table.delta_sx[clifford_pos, 0, qb])
            ^ (hb_z & table.delta_sx[clifford_pos, 1, qb])
        )
        dsz = (
            (ha_x & table.delta_sz[clifford_pos, 0, qa])
            ^ (ha_z & table.delta_sz[clifford_pos, 1, qa])
            ^ (hb_x & table.delta_sz[clifford_pos, 0, qb])
            ^ (hb_z & table.delta_sz[clifford_pos, 1, qb])
        )
        stx = (
            (ha_x & table.true_sx[clifford_pos, 0, qa])
            ^ (ha_z & table.true_sx[clifford_pos, 1, qa])
            ^ (hb_x & table.true_sx[clifford_pos, 0, qb])
            ^ (hb_z & table.true_sx[clifford_pos, 1, qb])
        )
        stz = (
            (ha_x & table.true_sz[clifford_pos, 0, qa])
            ^ (ha_z & table.true_sz[clifford_pos, 1, qa])
            ^ (hb_x & table.true_sz[clifford_pos, 0, qb])
            ^ (hb_z & table.true_sz[clifford_pos, 1, qb])
        )
    else:
        raise ValueError(f"Unsupported noise gate for fault deferral: {instruction_name}")

    # Algorithm 2 + CSS X/Z split: defer a component to k+1 whenever deferring yields fewer temporal bits.
    defer_x = dsz.sum(axis=1) < (dsz ^ stz).sum(axis=1)
    defer_z = dsx.sum(axis=1) < (dsx ^ stx).sum(axis=1)
    for idx in range(shot_idx.size):
        shot = int(shot_idx[idx])
        if np.any(ex[idx]):
            boundary = round_index + (1 if defer_x[idx] else 0)
            deferred_spatial[shot, boundary, 0] ^= ex[idx]
        if np.any(ez[idx]):
            boundary = round_index + (1 if defer_z[idx] else 0)
            deferred_spatial[shot, boundary, 1] ^= ez[idx]


def make_error_simulator(qubit_count, shots, seed):
    """Fix the unobservable stabilizer gauge identically in both coupled streams."""
    return stim.FlipSimulator(
        batch_size=shots, num_qubits=qubit_count, seed=seed,
        disable_stabilizer_randomization=True,
    )


@dataclass
class IndependentFaultTracker:
    """Use identical fault draws while clearing historical data frames in this replica."""

    simulator: stim.FlipSimulator
    data_count: int
    byproducts: np.ndarray
    boundaries: list[np.ndarray]

    @classmethod
    def create(cls, qubit_count, data_count, shots, seed):
        simulator = make_error_simulator(qubit_count, shots, seed)
        byproducts = np.zeros((shots, 2, data_count), dtype=bool)
        return cls(simulator=simulator, data_count=data_count,
                   byproducts=byproducts, boundaries=[])

    def capture_frame(self, hadamard_qubits):
        frame = corrected_frame(self.simulator, self.data_count, hadamard_qubits, self.byproducts)
        self.boundaries.append(frame)

    def capture_and_reset_boundary(self, hadamard_qubits):
        """Clear only the auxiliary data frame; keep fresh ancilla reset faults."""
        self.capture_frame(hadamard_qubits)
        x_flips, z_flips, *_ = self.simulator.to_numpy(output_xs=True, output_zs=True)
        # Deterministic p=1 broadcasts clear frames without advancing the noise RNG.
        self.simulator.broadcast_pauli_errors(pauli="X", mask=x_flips[:self.data_count])
        self.simulator.broadcast_pauli_errors(pauli="Z", mask=z_flips[:self.data_count])
        self.byproducts.fill(False)

    def accumulate_round_byproducts(self, first_record, last_record, phase_map):
        records = self.simulator.get_measurement_flips()
        shot_records = records.T
        round_records = shot_records[:, first_record:last_record]
        accumulate_byproducts(self.byproducts, round_records, phase_map)


def record_parity(records: np.ndarray, mask: int) -> np.ndarray:
    """Evaluate one record-map parity in every shot, including an empty support."""
    positions = record_indices(mask)
    selected_records = records[:, positions]
    return np.logical_xor.reduce(selected_records, axis=1)


def corrected_frame(
    simulator: stim.FlipSimulator,
    data_count: int,
    hadamard_qubits: list[int],
    accumulated_byproducts: np.ndarray,
) -> np.ndarray:
    """Undo physical H coordinates, then remove known record-dependent byproducts."""
    x_flips, z_flips, *_ = simulator.to_numpy(
        transpose=True,
        output_xs=True,
        output_zs=True,
    )
    data_x = x_flips[:, :data_count]
    data_z = z_flips[:, :data_count]
    frame = np.stack([data_x, data_z], axis=1)
    swapped_components = frame[:, ::-1, hadamard_qubits]
    frame[:, :, hadamard_qubits] = swapped_components
    return frame ^ accumulated_byproducts


def accumulate_byproducts(
    accumulated: np.ndarray,
    round_records: np.ndarray,
    phase_map: dict,
) -> None:
    """The instrument's Pauli maps are linear functions of local record flips."""
    component_names = ("pauli_frame_x", "pauli_frame_z")
    for component_index, map_name in enumerate(component_names):
        record_masks = phase_map[map_name]
        for qubit_index, record_mask in enumerate(record_masks):
            byproduct = record_parity(round_records, record_mask)
            accumulated[:, component_index, qubit_index] ^= byproduct


def sample_trajectory(
    code: PlanarCode,
    circuit: stim.Circuit,
    rounds: int,
    basis: str,
    start_phase: int,
    shots: int,
    seed: int,
    *,
    independent_rounds: bool = True,
    defer_faults: bool | None = None,
    cycle_fault_tables: tuple[CycleFaultTable, ...] | None = None,
) -> Trajectory:
    """Track joint physical noise, round-local errors, and Algorithm 2 fault deferral.

    Stabilizer randomization is disabled to fix the unobservable Pauli-frame
    gauge. These records are noise flips, not complete physical measurement
    outcomes. Independent checks compare their deterministic parities with Stim.
    """
    if shots < 1:
        raise ValueError("Use a positive number of shots")
    if not 0 <= seed < 2**64:
        raise ValueError("Seed must fit Stim's unsigned 64-bit range")
    if defer_faults is None:
        defer_faults = independent_rounds

    simulator = make_error_simulator(circuit.num_qubits, shots, seed)
    independent = None
    if independent_rounds:
        independent = IndependentFaultTracker.create(
            qubit_count=circuit.num_qubits, data_count=code.data_count, shots=shots, seed=seed,
        )
    fault_tables = None
    deferred_spatial = None
    if defer_faults:
        fault_tables = cycle_fault_tables if cycle_fault_tables is not None else build_cycle_fault_tables(code)
        deferred_spatial = np.zeros((shots, rounds + 1, 2, code.data_count), dtype=bool)
    frame_shape = (shots, 2, code.data_count)
    accumulated_byproducts = np.zeros(frame_shape, dtype=bool)
    boundaries = []
    measurement_count = 0
    completed_rounds = 0
    reset_count = 0
    waiting_for_reset_tick = False
    waiting_for_ancilla_m_tick = False
    final_boundary_captured = False
    current_round = -1
    in_round = False
    clifford_pos = 0
    captured_pre = False
    pre_post_frame = None
    period = len(code.cycles)

    for instruction in circuit.flattened():
        instruction_name = instruction.name
        instruction_targets = instruction.targets_copy()

        # Reset-wait data noise belongs to the input boundary it can trigger.
        if instruction_name == "TICK" and waiting_for_reset_tick:
            round_index = reset_count - 1
            cycle_phase = (start_phase + round_index) % period
            phase_map = code.cycle_maps[cycle_phase]
            input_h_frame = phase_map["input_h_frame"]
            boundary_frame = corrected_frame(
                simulator, code.data_count, input_h_frame, accumulated_byproducts,
            )
            boundaries.append(boundary_frame)
            if independent is not None:
                independent.capture_and_reset_boundary(input_h_frame)
            waiting_for_reset_tick = False

        if instruction_name == "TICK" and waiting_for_ancilla_m_tick:
            waiting_for_ancilla_m_tick = False
            in_round = False
            cycle_phase = (start_phase + completed_rounds) % period
            phase_map = code.cycle_maps[cycle_phase]
            expected_measurements = (completed_rounds + 1) * code.ancilla_count
            if measurement_count != expected_measurements:
                raise ValueError("Ancilla measurement count does not match native round")
            measurement_records = simulator.get_measurement_flips()
            shot_records = measurement_records.T
            round_start = completed_rounds * code.ancilla_count
            round_records = shot_records[:, round_start:expected_measurements]
            accumulate_byproducts(accumulated_byproducts, round_records, phase_map)
            if independent is not None:
                independent.accumulate_round_byproducts(round_start, expected_measurements, phase_map)
            completed_rounds += 1
            if defer_faults and completed_rounds == rounds:
                pre_post_frame = corrected_frame(
                    simulator, code.data_count, phase_map["output_h_frame"], accumulated_byproducts,
                )

        is_ancilla_reset = (
            instruction_name == "R"
            and bool(instruction_targets)
            and instruction_targets[0].value >= code.data_count
        )
        if is_ancilla_reset:
            if defer_faults and not captured_pre:
                opening_h_frame = code.cycle_maps[start_phase]["input_h_frame"]
                pre_frame = corrected_frame(
                    simulator, code.data_count, opening_h_frame, accumulated_byproducts,
                )
                deferred_spatial[:, 0] ^= pre_frame
                captured_pre = True
            current_round += 1
            in_round = True
            clifford_pos = 0

        if instruction_name == "M" and instruction_targets:
            first_qubit = instruction_targets[0].value
            if first_qubit < code.data_count:
                readout_h_frame = []
                if basis == "X":
                    data_indices = range(code.data_count)
                    readout_h_frame = list(data_indices)
                final_frame = corrected_frame(
                    simulator, code.data_count, readout_h_frame, accumulated_byproducts,
                )
                boundaries.append(final_frame)
                if independent is not None:
                    independent.capture_frame(readout_h_frame)
                if defer_faults:
                    if pre_post_frame is None:
                        raise ValueError("Final extraction round did not close before data readout")
                    deferred_spatial[:, rounds] ^= final_frame ^ pre_post_frame
                final_boundary_captured = True

        is_round_clifford = (
            defer_faults
            and in_round
            and instruction_name not in ANNOTATIONS
            and instruction_name not in NOISE_GATES
        )
        if is_round_clifford:
            cycle_phase = (start_phase + current_round) % period
            expected_ops = fault_tables[cycle_phase].clifford_ops
            target_values = tuple(target.value for target in instruction_targets)
            if clifford_pos >= len(expected_ops) or expected_ops[clifford_pos] != (instruction_name, target_values):
                raise ValueError(
                    f"Round {current_round} instruction {(instruction_name, target_values)} "
                    f"does not match native cycle operation at position {clifford_pos}"
                )

        is_round_noise = defer_faults and in_round and instruction_name in NOISE_GATES
        if is_round_noise:
            x_before, z_before, *_ = simulator.to_numpy(output_xs=True, output_zs=True)
            simulator.do(instruction)
            x_after, z_after, *_ = simulator.to_numpy(output_xs=True, output_zs=True)
            fault_x = x_before ^ x_after
            fault_z = z_before ^ z_after
            target_values = [target.value for target in instruction_targets]
            cycle_phase = (start_phase + current_round) % period
            _accumulate_deferred_noise(
                deferred_spatial,
                current_round,
                fault_tables[cycle_phase],
                clifford_pos,
                instruction_name,
                target_values,
                fault_x,
                fault_z,
            )
        else:
            simulator.do(instruction)
        if independent is not None:
            independent.simulator.do(instruction)

        if is_round_clifford:
            clifford_pos += 1
        if is_ancilla_reset:
            reset_count += 1
            waiting_for_reset_tick = True
        if instruction_name == "M":
            measurement_count += len(instruction_targets)
            if instruction_targets and instruction_targets[0].value >= code.data_count:
                waiting_for_ancilla_m_tick = True

    if completed_rounds != rounds:
        raise ValueError("Circuit does not have the expected number of native memory rounds")
    if not final_boundary_captured:
        raise ValueError("Circuit has no final data-measurement boundary")
    expected_boundary_count = rounds + 1
    if len(boundaries) != expected_boundary_count:
        raise ValueError("Missing input or output frame boundary")

    frames = np.stack(boundaries, axis=1)
    measurement_records = simulator.get_measurement_flips()
    measurement_flips = measurement_records.T
    opening_reference = opening_temporal_reference(code, frames, measurement_flips, start_phase)
    detector_records = simulator.get_detector_flips()
    observable_records = simulator.get_observable_flips()
    independent_errors = None
    if independent is not None:
        independent_errors = np.stack(independent.boundaries, axis=1)
    return Trajectory(
        frames=frames,
        measurement_flips=measurement_flips,
        detector_events=detector_records.T,
        logical_flips=observable_records.T,
        opening_temporal_reference=opening_reference,
        independent_spatial_errors=independent_errors,
        deferred_spatial_errors=deferred_spatial,
    )


def opening_temporal_reference(code, frames, measurement_flips, start_phase):
    """Compare first-cycle input-record signs with the actual input-frame syndrome.

    This fixes the unmeasured opening gauge using that cycle's faults, without
    a running parity chain or a choice based on future rounds.
    """
    opening_frame = frames[:, 0, ::-1]
    integer_frame = opening_frame.astype(np.uint8)
    overlap_counts = integer_frame @ code.checks.T
    input_syndromes = overlap_counts % 2
    first_records = measurement_flips[:, :code.ancilla_count]
    phase_map = code.cycle_maps[start_phase]
    face_maps = phase_map["input_face_record_maps"]
    record_signs = np.zeros_like(input_syndromes, dtype=bool)
    for check_axis, check_basis in enumerate(PAULI_ORDER):
        for face_index, record_mask in enumerate(face_maps[check_basis]):
            parity = record_parity(first_records, record_mask)
            record_signs[:, check_axis, face_index] = parity
    boolean_syndromes = input_syndromes.astype(bool)
    return record_signs ^ boolean_syndromes
