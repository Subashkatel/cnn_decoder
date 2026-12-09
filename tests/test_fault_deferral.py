"""Contracts for Algorithm 2 fault deferral and CSS X/Z splitting on native 4.8.8."""

from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import stim
import torch

from training_data.detectors import describe_detectors, structure_detectors
from training_data.planar_488.code import build_circuit, build_code
from training_data.planar_488.generator import generate_batch
from training_data.planar_488.jobs.configuration import PilotConfiguration
from training_data.planar_488.label_protocol import DEFERRED_ROUND_LOCAL_PROTOCOL
from training_data.planar_488.label_protocol import ROUND_LOCAL_PROTOCOL, TRAJECTORY_PROTOCOL
from training_data.planar_488.learning import load_model_weights, save_checkpoint
from training_data.planar_488.optimization import build_optimizer
from training_data.planar_488.targets import make_targets
from training_data.planar_488.tensors import build_layout, encode_tensors
from training_data.planar_488.trajectory import build_cycle_fault_tables, sample_trajectory


def _inject_in_round(circuit: stim.Circuit, data_count: int, *, round_index: int,
                     cz_offset: int | None = None, before_ancilla_m: bool = False,
                     qubit: int, pauli: str) -> stim.Circuit:
    """Inject one certain Pauli fault inside a chosen extraction round of a noiseless circuit."""
    out = stim.Circuit()
    current_round = -1
    cz_seen = 0
    inserted = False
    for instruction in circuit.flattened():
        targets = instruction.targets_copy()
        is_ancilla_op = bool(targets) and targets[0].value >= data_count
        if instruction.name == "R" and is_ancilla_op:
            current_round += 1
            cz_seen = 0
        if before_ancilla_m and instruction.name == "M" and is_ancilla_op and current_round == round_index:
            out.append(f"{pauli}_ERROR", [qubit], 1.0)
            inserted = True
        out.append(instruction)
        if cz_offset is not None and instruction.name == "CZ" and current_round == round_index:
            if cz_seen == cz_offset:
                out.append(f"{pauli}_ERROR", [qubit], 1.0)
                inserted = True
            cz_seen += 1
    if not inserted:
        raise AssertionError("Requested fault injection site did not occur in circuit")
    return out


def _evaluate_circuit(code, circuit, rounds, basis, start_phase, protocol):
    descriptors = describe_detectors(code.geometry, code.cycle_maps, rounds, basis, start_phase)
    trajectory = sample_trajectory(
        code,
        circuit,
        rounds,
        basis,
        start_phase,
        shots=1,
        seed=2026120801,
        independent_rounds=protocol == ROUND_LOCAL_PROTOCOL,
        defer_faults=protocol == DEFERRED_ROUND_LOCAL_PROTOCOL,
    )
    constraint_count = len(code.cycle_maps[0]["record_constraints"])
    structured = structure_detectors(
        trajectory.detector_events, descriptors, rounds, code.face_count, constraint_count,
    )
    corrections = make_targets(
        code,
        trajectory,
        structured.face_detection_events,
        structured.face_present,
        basis,
        target_protocol=protocol,
    )
    layout = build_layout(code)
    face_weights = code.checks.sum(axis=1)
    inputs, labels, mask = encode_tensors(
        layout, structured, corrections, basis, start_phase, face_weights,
    )
    return trajectory, structured, corrections, inputs, labels, mask


def _find_cz_offset_for_data_fault(code, phase: int, qubit: int, *,
                                   want_x_detected: bool, want_z_detected: bool) -> int:
    """Locate a CZ index where physical X/Z faults on `qubit` stay single-qubit and are fully or un-detected."""
    table = build_cycle_fault_tables(code)[phase]
    cz_index = -1
    for pos, (name, _) in enumerate(table.clifford_ops):
        if name != "CZ":
            continue
        cz_index += 1
        after_pos = pos + 1
        ex = table.e_x[after_pos, 0, qubit]
        ez_from_x = table.e_z[after_pos, 0, qubit]
        ez = table.e_z[after_pos, 1, qubit]
        ex_from_z = table.e_x[after_pos, 1, qubit]
        x_is_pure = bool(ex[qubit]) and int(ex.sum()) == 1 and not bool(np.any(ez_from_x))
        z_is_pure = bool(ez[qubit]) and int(ez.sum()) == 1 and not bool(np.any(ex_from_z))
        if not (x_is_pure and z_is_pure):
            continue
        dsz = table.delta_sz[after_pos, 0, qubit]
        stz = table.true_sz[after_pos, 0, qubit]
        dsx = table.delta_sx[after_pos, 1, qubit]
        stx = table.true_sx[after_pos, 1, qubit]
        x_matches = np.array_equal(dsz, stz) if want_x_detected else not bool(np.any(dsz))
        z_matches = np.array_equal(dsx, stx) if want_z_detected else not bool(np.any(dsx))
        if x_matches and z_matches:
            return cz_index
    raise AssertionError("No matching CZ fault slot found in cycle")


class FaultDeferralTests(unittest.TestCase):
    def test_mid_cycle_y_fault_splits_cleanly_across_adjacent_rounds_in_both_phases(self):
        code = build_code(7)
        qubit = 11
        rounds = 4
        for start_phase in (0, 1):
            round_phase = (start_phase + 1) % 2
            # Phase 0 checks Z-errors first (X-checks) then X-errors (Z-checks); Phase 1 reverses that.
            want_x_in_round = round_phase == 0
            want_z_in_round = round_phase == 1
            cz_offset = _find_cz_offset_for_data_fault(
                code, round_phase, qubit,
                want_x_detected=want_x_in_round,
                want_z_detected=want_z_in_round,
            )
            with self.subTest(start_phase=start_phase, round_phase=round_phase, cz_offset=cz_offset):
                clean = build_circuit(code, rounds, "Z", start_phase, 0)
                faulty = _inject_in_round(
                    clean, code.data_count, round_index=1, cz_offset=cz_offset, qubit=qubit, pauli="Y",
                )
                _, _, v4_corr, _, _, _ = _evaluate_circuit(
                    code, faulty, rounds, "Z", start_phase, ROUND_LOCAL_PROTOCOL,
                )
                _, _, v5_corr, _, _, _ = _evaluate_circuit(
                    code, faulty, rounds, "Z", start_phase, DEFERRED_ROUND_LOCAL_PROTOCOL,
                )
                # v4 leaves bloated temporal bits for the basis that was detected in round 1.
                self.assertGreater(int(v4_corr.temporal.sum()), 0)
                # v5 splits Y into one X spatial bit and one Z spatial bit across rounds 1 and 2, with zero temporal bits.
                self.assertEqual(int(v5_corr.temporal.sum()), 0)
                expected_x_boundary = 1 if want_x_in_round else 2
                expected_z_boundary = 1 if want_z_in_round else 2
                self.assertEqual(int(v5_corr.spatial.sum()), 2)
                self.assertTrue(v5_corr.spatial[0, expected_x_boundary, 0, qubit])
                self.assertTrue(v5_corr.spatial[0, expected_z_boundary, 1, qubit])

    def test_early_single_basis_fault_avoids_v4_temporal_bloat(self):
        code = build_code(7)
        qubit = 11
        rounds = 4
        # In Phase 0, an X fault mid-cycle (after X-checks, before Z-checks) is fully detected in round 1.
        cz_offset = _find_cz_offset_for_data_fault(
            code, phase=0, qubit=qubit, want_x_detected=True, want_z_detected=False,
        )
        clean = build_circuit(code, rounds, "Z", start_phase=1, probability=0)
        faulty = _inject_in_round(
            clean, code.data_count, round_index=1, cz_offset=cz_offset, qubit=qubit, pauli="X",
        )
        _, _, v4_corr, _, _, _ = _evaluate_circuit(code, faulty, rounds, "Z", 1, ROUND_LOCAL_PROTOCOL)
        _, _, v5_corr, _, _, _ = _evaluate_circuit(code, faulty, rounds, "Z", 1, DEFERRED_ROUND_LOCAL_PROTOCOL)
        self.assertGreater(int(v4_corr.temporal.sum()), 0)
        self.assertEqual(int(v5_corr.temporal.sum()), 0)
        self.assertEqual(int(v5_corr.spatial.sum()), 1)
        self.assertTrue(v5_corr.spatial[0, 1, 0, qubit])

    def test_round_zero_early_unprepared_fault_has_zero_supervised_targets(self):
        code = build_code(7)
        qubit = 11
        rounds = 3
        # Z-memory, start_phase=1 (round 0 runs Phase 1 where Z-checks finish before X-checks):
        # a Z error between them is detected by round 0's X-checks, leaving D_X[1] = 0 and all trainX events = 0.
        cz_offset = _find_cz_offset_for_data_fault(
            code, phase=1, qubit=qubit, want_x_detected=False, want_z_detected=True,
        )
        clean = build_circuit(code, rounds, "Z", start_phase=1, probability=0)
        faulty = _inject_in_round(
            clean, code.data_count, round_index=0, cz_offset=cz_offset, qubit=qubit, pauli="Z",
        )
        _, structured, _, _, v4_labels, mask = _evaluate_circuit(
            code, faulty, rounds, "Z", 1, ROUND_LOCAL_PROTOCOL,
        )
        _, _, _, _, v5_labels, _ = _evaluate_circuit(
            code, faulty, rounds, "Z", 1, DEFERRED_ROUND_LOCAL_PROTOCOL,
        )
        self.assertFalse(np.any(structured.face_detection_events))
        self.assertFalse(np.any(structured.flag_detection_events))
        self.assertGreater(int(v4_labels[:, mask].sum()), 0)
        self.assertEqual(int(v5_labels[:, mask].sum()), 0)

    def test_ancilla_measurement_flip_never_increases_temporal_weight_over_v4(self):
        code = build_code(7)
        rounds = 3
        for phase in (0, 1):
            clean = build_circuit(code, rounds, "Z", phase, 0)
            for ancilla_offset in range(code.ancilla_count):
                ancilla_qubit = code.data_count + ancilla_offset
                faulty = _inject_in_round(
                    clean, code.data_count, round_index=1, before_ancilla_m=True,
                    qubit=ancilla_qubit, pauli="X",
                )
                _, _, v4_corr, _, _, _ = _evaluate_circuit(
                    code, faulty, rounds, "Z", phase, ROUND_LOCAL_PROTOCOL,
                )
                _, _, v5_corr, _, _, _ = _evaluate_circuit(
                    code, faulty, rounds, "Z", phase, DEFERRED_ROUND_LOCAL_PROTOCOL,
                )
                self.assertLessEqual(int(v5_corr.temporal.sum()), int(v4_corr.temporal.sum()))
                other_rounds = v5_corr.temporal.copy()
                other_rounds[:, 1] = False
                self.assertFalse(np.any(other_rounds))

    def test_si1000_batches_preserve_physical_samples_and_reduce_temporal_weight(self):
        for basis in "XZ":
            for phase in (0, 1):
                with self.subTest(basis=basis, phase=phase):
                    arguments = dict(
                        distance=7, rounds=4, basis=basis, start_phase=phase,
                        probability=.003, shots=32, seed=2026120800 + phase,
                    )
                    v4 = generate_batch(**arguments, target_protocol=ROUND_LOCAL_PROTOCOL)
                    v5 = generate_batch(**arguments, target_protocol=DEFERRED_ROUND_LOCAL_PROTOCOL)
                    np.testing.assert_array_equal(v5.inputs, v4.inputs)
                    np.testing.assert_array_equal(v5.trajectory.frames, v4.trajectory.frames)
                    np.testing.assert_array_equal(
                        v5.trajectory.measurement_flips, v4.trajectory.measurement_flips,
                    )
                    np.testing.assert_array_equal(
                        v5.trajectory.detector_events, v4.trajectory.detector_events,
                    )
                    np.testing.assert_array_equal(
                        v5.trajectory.logical_flips, v4.trajectory.logical_flips,
                    )
                    v4_temporal = int(v4.corrections.temporal[:, :-1].sum())
                    v5_temporal = int(v5.corrections.temporal[:, :-1].sum())
                    self.assertLess(v5_temporal, v4_temporal)

    def test_hidden_early_fault_cannot_change_late_deferred_target(self):
        code = build_code(7)
        rounds = 7
        clean = build_circuit(code, rounds, "Z", 0, 0)
        late_cz = _find_cz_offset_for_data_fault(
            code, phase=1, qubit=27, want_x_detected=False, want_z_detected=True,
        )
        early_cz = _find_cz_offset_for_data_fault(
            code, phase=0, qubit=0, want_x_detected=True, want_z_detected=False,
        )
        late_only = _inject_in_round(clean, code.data_count, round_index=5, cz_offset=late_cz, qubit=27, pauli="Z")
        both = _inject_in_round(late_only, code.data_count, round_index=0, cz_offset=early_cz, qubit=0, pauli="X")
        _, _, _, late_in, late_lbl, _ = _evaluate_circuit(
            code, late_only, rounds, "Z", 0, DEFERRED_ROUND_LOCAL_PROTOCOL,
        )
        _, _, _, both_in, both_lbl, _ = _evaluate_circuit(
            code, both, rounds, "Z", 0, DEFERRED_ROUND_LOCAL_PROTOCOL,
        )
        np.testing.assert_array_equal(late_in[:, :, 1:], both_in[:, :, 1:])
        np.testing.assert_array_equal(late_lbl[:, :, 5:], both_lbl[:, :, 5:])

    def test_default_schema_is_v5_and_rejects_v4_and_v3_checkpoints(self):
        configuration = PilotConfiguration()
        self.assertEqual(configuration.target_protocol, DEFERRED_ROUND_LOCAL_PROTOCOL)
        model = torch.nn.Linear(2, 1)
        optimizer = build_optimizer(model, configuration)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            save_checkpoint(checkpoint, model, optimizer, 1, asdict(configuration))
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(saved["training_schema"], "planar_488_local_targets_v5")
            load_model_weights(checkpoint, model, asdict(configuration), torch.device("cpu"))
            for older_protocol in (ROUND_LOCAL_PROTOCOL, TRAJECTORY_PROTOCOL):
                changed = replace(configuration, target_protocol=older_protocol)
                with self.assertRaisesRegex(ValueError, "schema"):
                    load_model_weights(checkpoint, model, asdict(changed), torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
