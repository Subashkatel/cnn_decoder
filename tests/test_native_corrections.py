"""Native record corrections preserve complete detector and logical effects."""

from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np

from training_data.planar_488.code import build_code
from training_data.planar_488.evaluation import correction_effect
from training_data.planar_488.generator import build_training_case
from training_data.planar_488.native_corrections import (
    NativeCorrectionLayout,
    NativeInputChannel,
    place_records,
)
from training_data.planar_488.tensors import build_layout


class NativeCorrectionTests(unittest.TestCase):
    def test_every_record_head_matches_stim_in_both_bases_and_phases(self):
        logical_change_seen = False
        flag_change_seen = False
        for distance, basis, phase in product((3, 7), ("X", "Z"), (0, 1)):
            with self.subTest(distance=distance, basis=basis, phase=phase):
                case = build_training_case(distance, 3, basis, phase, .003)
                layout = NativeCorrectionLayout(case)
                record_count = len(layout.record_positions)
                heads = np.zeros((record_count, *layout.target_mask.shape), dtype=bool)
                for record_index, position in enumerate(layout.record_positions):
                    head, boundary, row, column = position
                    heads[record_index, head, boundary, row, column] = True
                actual = layout.correction_effect(heads)
                measurements = np.broadcast_to(case.reference, (record_count, len(case.reference)))
                measurements = measurements.copy()
                record_indices = np.arange(record_count)
                measurements[record_indices, record_indices] ^= True
                detectors, logical = case.converter.convert(
                    measurements=measurements, separate_observables=True,
                )
                np.testing.assert_array_equal(actual.detectors, detectors)
                np.testing.assert_array_equal(actual.logical, logical)
                logical_change_seen |= bool(np.any(logical))
                flag_columns = [index for index, descriptor in enumerate(case.descriptors)
                                if descriptor["kind"] != "face"]
                flag_change_seen |= bool(np.any(actual.detectors[:, flag_columns]))
        self.assertTrue(logical_change_seen)
        self.assertTrue(flag_change_seen)

    def test_first_six_inputs_match_the_existing_lossless_detector_embedding(self):
        for basis, phase in product(("X", "Z"), (0, 1)):
            with self.subTest(basis=basis, phase=phase):
                case = build_training_case(3, 3, basis, phase, .003)
                batch = case.sample(8, 27182844000100)
                layout = NativeCorrectionLayout(case)
                inputs = layout.encode_inputs(batch.trajectory.detector_events)
                np.testing.assert_array_equal(inputs[:, :6], batch.inputs[:, :6])
                for cycle in range(case.rounds):
                    expected_phase = (phase + cycle) % 2
                    np.testing.assert_array_equal(inputs[:, 8, cycle], expected_phase)

    def test_spatial_actions_match_the_existing_correction_map(self):
        for basis, phase in product(("X", "Z"), (0, 1)):
            with self.subTest(basis=basis, phase=phase):
                case = build_training_case(3, 3, basis, phase, .003)
                layout = NativeCorrectionLayout(case)
                positions = np.argwhere(layout.target_mask[:2])
                heads = np.zeros((len(positions), *layout.target_mask.shape), dtype=bool)
                for index, position in enumerate(positions):
                    head, boundary, row, column = position
                    heads[index, head, boundary, row, column] = True
                batch = case.sample(len(positions), 27182844000200)
                expected = correction_effect(batch, heads.astype(np.float32), .5)
                actual = layout.correction_effect(heads)
                np.testing.assert_array_equal(actual.detectors, expected.detectors)
                np.testing.assert_array_equal(actual.logical, expected.logical)

    def test_padding_has_no_effect_and_probabilities_are_not_binary_corrections(self):
        case = build_training_case(3, 3, "Z", 0, .003)
        layout = NativeCorrectionLayout(case)
        padding = ~layout.target_mask[None]
        effect = layout.correction_effect(padding)
        self.assertFalse(np.any(effect.detectors))
        self.assertFalse(np.any(effect.logical))
        probabilities = np.full((1, *layout.target_mask.shape), .25)
        with self.assertRaisesRegex(ValueError, "binary corrections"):
            layout.correction_effect(probabilities)

    def test_place_records_channels_6_and_7_are_invariant_in_bulk_across_distances(self):
        """Interior record placements (both anchor occupancy and local ancilla->anchor offsets) stay invariant across d=7..23."""
        cases = {}
        for d in (7, 11, 15, 19, 23):
            code = build_code(d)
            cases[d] = SimpleNamespace(code=code, layout=build_layout(code))
        ref_case = cases[23]
        ref_sites = set(ref_case.layout.data_sites)
        for phase in (0, 1):
            grids = {}
            offset_maps = {}
            for d, case in cases.items():
                placements, max_off = place_records(case, phase, deterministic_tie_break=True)
                self.assertLessEqual(max_off, 1.0)
                h, w = case.layout.shape
                g6 = np.zeros((h, w), dtype=np.int8)
                g7 = np.zeros((h, w), dtype=np.int8)
                measurement_order = [
                    t.value for ins in case.code.cycles[phase]
                    if ins.name == "M" for t in ins.targets_copy()
                ]
                coords = case.code.geometry["qubit_coords"]
                x0 = min(p[0] for p in coords)
                y0 = min(p[1] for p in coords)
                by_site = {}
                for rec, (_, pres, row, col) in placements.items():
                    anc_idx = measurement_order[rec] - case.code.data_count
                    ax, ay = case.code.geometry["ancilla_coords"][anc_idx]
                    rel = (round((ay - y0) / 2.0 - row, 4), round((ax - x0) - col, 4))
                    by_site[(int(pres), row, col)] = rel
                    if pres == NativeInputChannel.RECORD_X_AND_FLAG_PRESENT:
                        g6[row, col] = 1
                    else:
                        g7[row, col] = 1
                grids[d] = (g6, g7)
                offset_maps[d] = by_site
            ref6, ref7 = grids[23]
            ref_offsets = offset_maps[23]
            for d in (7, 11, 15, 19):
                cd = cases[d]
                h, w = cd.layout.shape
                ds_d = set(cd.layout.data_sites)
                shift = None
                for dr in range(0, 16):
                    for dc in range(0, 16):
                        if all((r + dr, c + dc) in ref_sites for r, c in cd.layout.data_sites):
                            shift = (dr, dc)
                            break
                    if shift is not None:
                        break
                self.assertIsNotNone(shift, f"Could not align d={d} onto d=23")
                dr, dc = shift
                g6_d, g7_d = grids[d]
                off_d = offset_maps[d]
                checked = 0
                for r, c in cd.layout.data_sites:
                    if 3 <= r < h - 3 and 3 <= c < w - 3 and all(
                        (r + ar, c + ac) in ds_d for ar in (-1, 0, 1) for ac in (-1, 0, 1)
                    ):
                        checked += 1
                        self.assertEqual(
                            int(g6_d[r, c]), int(ref6[r + dr, c + dc]),
                            f"ch6 mismatch phase={phase} d={d} at ({r},{c})",
                        )
                        self.assertEqual(
                            int(g7_d[r, c]), int(ref7[r + dr, c + dc]),
                            f"ch7 mismatch phase={phase} d={d} at ({r},{c})",
                        )
                        for pres in (
                            int(NativeInputChannel.RECORD_X_AND_FLAG_PRESENT),
                            int(NativeInputChannel.RECORD_Z_PRESENT),
                        ):
                            self.assertEqual(
                                off_d.get((pres, r, c)),
                                ref_offsets.get((pres, r + dr, c + dc)),
                                f"record-to-anchor offset mismatch phase={phase} d={d} pres={pres} at ({r},{c})",
                            )
                if d >= 11:
                    self.assertGreater(checked, 0)
            # Also verify d=7 legacy vs deterministic mode both return complete valid bijections
            leg7, off_leg7 = place_records(cases[7], phase, deterministic_tie_break=False)
            det7, off_det7 = place_records(cases[7], phase, deterministic_tie_break=True)
            self.assertEqual(len(leg7), cases[7].code.ancilla_count)
            self.assertEqual(len(det7), cases[7].code.ancilla_count)
            self.assertLessEqual(off_leg7, 1.0)
            self.assertLessEqual(off_det7, 1.0)


if __name__ == "__main__":
    unittest.main()
