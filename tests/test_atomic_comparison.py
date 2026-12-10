"""Atomic comparison metadata preserves shared trials, sample roles and final choices."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import stim

from training_data.planar_488.atomic_comparison import ATOMIC_COMPARISON_SCHEMA
from training_data.planar_488.atomic_comparison import record_atomic_choices, validate_atomic_arrays
from training_data.planar_488.atomic_comparison import validate_atomic_prepared
from training_data.planar_488.atomic_comparison import validate_atomic_final_selection
from training_data.planar_488.atomic_comparison import read_atomic_selection
from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDING
from training_data.planar_488.atomic_sampling import MEMORY_CASES
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.planar_488.jobs.atomic_configuration import AtomicTrainingConfiguration
from training_data.reports import file_hash


def prepared_manifest():
    seeds = AtomicTrainingConfiguration(seed_base=881177000000)
    cases = []
    for case_index, (basis, phase) in enumerate(MEMORY_CASES):
        calls = []
        for chunk, first in enumerate(range(0, 129, 64)):
            seed = seeds.sample_seed("selection", case_index=case_index, offset=chunk)
            calls.append({"role": "selection", "chunk": chunk, "first_row": first,
                          "shots": min(64, 129 - first), "seed": seed})
        cases.append({"basis": basis, "start_phase": phase, "shots": 129,
                      "seed": seeds.sample_seed("selection", case_index=case_index),
                      "chunk_size": 64, "circuit_sha256": "circuit_" + str(case_index),
                      "physical_calls": calls})
    return {
        "comparison_schema": ATOMIC_COMPARISON_SCHEMA,
        "training_schema": ATOMIC_TARGET_SCHEMA, "embedding": ATOMIC_EMBEDDING,
        "status": "prepared", "phase": "validation",
        "cohort": {"distance": 3, "rounds": 1, "probability": .001,
                   "shots_per_case": 129, "chunk_size": 64, "inference_batch_size": 32,
                   "seed_base": seeds.seed_base, "sample_role": "selection"},
        "policies": {"abstain": 1., "atomic_050": .5},
        "checkpoints": [
            {"name": "original", "configuration": {"training_probability": .003},
             "validation": cases},
            {"name": "continued", "configuration": {"training_probability": .001},
             "validation": copy.deepcopy(cases)},
        ],
    }


class AtomicComparisonTests(unittest.TestCase):
    def test_logical_selection_rejects_harmful_extra_corrections_under_the_strict_rule(self):
        prepared = prepared_manifest()
        checkpoint = prepared["checkpoints"][0]
        checkpoint["checkpoint_sha256"] = "frozen_weights"
        for case in checkpoint["validation"]:
            case["policy_modified_shots"] = {"abstain": 0, "atomic_050": 20}
        raw = {
            "checkpoint": "original", "policy": "abstain", "preset": "same_backend",
            "summary": {"failures": 20, "pipeline_seconds": 10., "unreliable": 0},
            "paired_changes": {"improved": 0, "worsened": 0},
        }
        neural = copy.deepcopy(raw)
        neural["policy"] = "atomic_050"
        neural["summary"].update(failures=15, pipeline_seconds=8.)
        neural["paired_changes"] = {"improved": 10, "worsened": 5}
        report = {"candidates": [raw, neural]}
        record_atomic_choices(report, prepared, "no_new_failures")
        self.assertEqual(report["selection"]["policy"], "abstain")
        self.assertEqual(report["neural_selection"]["policy"], "atomic_050")
        record_atomic_choices(report, prepared, "fewest_failures")
        self.assertEqual(report["selection"]["checkpoint_sha256"], "frozen_weights")
        self.assertEqual(report["selection"]["threshold"], .5)
        neural["summary"]["unreliable"] = 1
        record_atomic_choices(report, prepared, "fewest_failures")
        self.assertEqual(report["selection"]["policy"], "abstain")
        neural["summary"].update(unreliable=0, pipeline_seconds=11.)
        record_atomic_choices(report, prepared, "fewest_failures")
        self.assertEqual(report["selection"]["policy"], "abstain")

    def test_saved_residuals_require_all_detectors_logical_frames_and_actual_modified_counts(self):
        circuit = stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
        original = np.zeros((2, 1), dtype=bool)
        arrays = {
            "original_detectors": original.copy(), "original_logical": original.copy(),
            "detectors__abstain": original.copy(), "logical__abstain": original.copy(),
            "detectors__atomic_050": original.copy(), "logical__atomic_050": original.copy(),
        }
        arrays["logical__atomic_050"][1, 0] = True
        case = {"shots": 2, "policy_predecoder_seconds": {"abstain": 0., "atomic_050": 1.},
                "policy_modified_shots": {"abstain": 0, "atomic_050": 1}}
        policies = {"abstain": 1., "atomic_050": .5}
        validate_atomic_arrays(circuit, arrays, case, policies)
        case["policy_modified_shots"]["atomic_050"] = 0
        with self.assertRaisesRegex(ValueError, "modified-shot"):
            validate_atomic_arrays(circuit, arrays, case, policies)
        case["policy_modified_shots"]["atomic_050"] = 1
        arrays["detectors__atomic_050"] = np.zeros((2, 0), dtype=bool)
        with self.assertRaisesRegex(ValueError, "shape or dtype"):
            validate_atomic_arrays(circuit, arrays, case, policies)
        arrays["detectors__atomic_050"] = original.copy()
        arrays["logical__abstain"][0, 0] = True
        case["policy_modified_shots"]["abstain"] = 1
        with self.assertRaisesRegex(ValueError, "Abstention"):
            validate_atomic_arrays(circuit, arrays, case, policies)

    def test_different_training_noise_can_share_the_same_physical_evaluation(self):
        prepared = prepared_manifest()
        validate_atomic_prepared(prepared, "validation")

    def test_frozen_selection_rejects_histories_from_the_test_stream(self):
        selection = prepared_manifest()
        selection["phase"] = "select"
        selection["status"] = "completed"
        selection["cohort"]["sample_role"] = "test"
        selection["selection"] = {"policy": "abstain", "threshold": 1.}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps(selection))
            with self.assertRaisesRegex(ValueError, "physical sample role"):
                read_atomic_selection(path)

    def test_missing_tail_or_changed_tail_batch_is_rejected(self):
        prepared = prepared_manifest()
        cases = prepared["checkpoints"][-1]["validation"]
        cases[-1]["physical_calls"][-1]["shots"] = 64
        with self.assertRaisesRegex(ValueError, "sampling call"):
            validate_atomic_prepared(prepared, "validation")
        cases[-1]["physical_calls"].pop()
        with self.assertRaisesRegex(ValueError, "sampling calls"):
            validate_atomic_prepared(prepared, "validation")

    def test_wrong_sample_stream_is_rejected_even_if_every_model_shares_it(self):
        prepared = prepared_manifest()
        for checkpoint in prepared["checkpoints"]:
            case = checkpoint["validation"][0]
            case["physical_calls"][-1]["seed"] += 1_000_000_000
        with self.assertRaisesRegex(ValueError, "sampling call"):
            validate_atomic_prepared(prepared, "validation")

    def test_missing_or_reordered_memory_case_is_rejected(self):
        prepared = prepared_manifest()
        cases = prepared["checkpoints"][-1]["validation"]
        cases[0], cases[1] = cases[1], cases[0]
        with self.assertRaisesRegex(ValueError, "memory cases"):
            validate_atomic_prepared(prepared, "validation")
        cases.pop()
        with self.assertRaisesRegex(ValueError, "memory cases"):
            validate_atomic_prepared(prepared, "validation")

    def test_native_four_head_schema_and_changed_threshold_are_rejected(self):
        prepared = prepared_manifest()
        prepared["training_schema"] = "planar_488_native_whole_fault_targets_v1"
        with self.assertRaisesRegex(ValueError, "complete atomic"):
            validate_atomic_prepared(prepared, "validation")
        prepared["training_schema"] = ATOMIC_TARGET_SCHEMA
        prepared["policies"]["atomic_050"] = .7
        with self.assertRaisesRegex(ValueError, "policy or threshold"):
            validate_atomic_prepared(prepared, "validation")

    def test_final_uses_a_new_sample_role_but_keeps_the_frozen_model_and_policy(self):
        prepared = prepared_manifest()
        selection = {
            "comparison_schema": ATOMIC_COMPARISON_SCHEMA,
            "training_schema": ATOMIC_TARGET_SCHEMA, "embedding": ATOMIC_EMBEDDING,
            "status": "completed", "phase": "select", "cohort": copy.deepcopy(prepared["cohort"]),
            "execution": {"inference_precision": "fp32", "tf32": False},
            "selection": {"checkpoint": "continued", "checkpoint_sha256": "selected_weights",
                          "policy": "atomic_050", "threshold": .5},
        }
        final = copy.deepcopy(prepared)
        final["phase"] = "test"
        final["execution"] = selection["execution"]
        final["cohort"]["sample_role"] = "test"
        final["checkpoints"] = [final["checkpoints"][-1]]
        checkpoint = final["checkpoints"][0]
        checkpoint["checkpoint_sha256"] = "selected_weights"
        checkpoint["test"] = checkpoint.pop("validation")
        for case in checkpoint["test"]:
            case["seed"] += 1_000_000_000
            for call in case["physical_calls"]:
                call["role"] = "test"
                call["seed"] += 1_000_000_000
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps(selection))
            final["selection_report_sha256"] = file_hash(path)
            validate_atomic_final_selection(final, path)
            checkpoint["checkpoint_sha256"] = "other_weights"
            with self.assertRaisesRegex(ValueError, "weights changed"):
                validate_atomic_final_selection(final, path)
            checkpoint["checkpoint_sha256"] = "selected_weights"
            final["policies"] = {"abstain": 1., "atomic_090": .9}
            with self.assertRaisesRegex(ValueError, "policies differ"):
                validate_atomic_final_selection(final, path)
            final["policies"] = prepared["policies"]
            final["cohort"]["probability"] = .003
            with self.assertRaisesRegex(ValueError, "physics or inference"):
                validate_atomic_final_selection(final, path)


if __name__ == "__main__":
    unittest.main()
