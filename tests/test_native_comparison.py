"""Native policy decisions preserve cohort provenance and never count no-ops as useful work."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from training_data.planar_488.jobs import prepare_native_comparison
from training_data.planar_488.jobs.compare_native import record_native_choices
from training_data.planar_488.jobs.prepare_native_comparison import checkpoints_and_policies, restore_preparation
from training_data.planar_488.native_comparison import NATIVE_COMPARISON_SCHEMA
from training_data.planar_488.native_comparison import NATIVE_CORRECTION_POLICIES, NATIVE_MEMORY_CASES
from training_data.planar_488.native_comparison import read_frozen_selection, selected_policies
from training_data.planar_488.native_comparison import validate_final_selection, validate_native_prepared
from training_data.planar_488.native_comparison import validate_native_format
from training_data.planar_488.native_corrections import NATIVE_CORRECTION_EMBEDDING
from training_data.planar_488.native_protocol import PAULI_FACTOR_SCHEMA
from training_data.planar_488.whole_fault_targets import WHOLE_FAULT_SCHEMA
from training_data.reports import file_hash


def selected_record():
    return {
        "comparison_schema": NATIVE_COMPARISON_SCHEMA,
        "training_schema": WHOLE_FAULT_SCHEMA, "embedding": NATIVE_CORRECTION_EMBEDDING,
        "phase": "select", "status": "completed", "training_report_sha256": "training-hash",
        "selection": {
            "checkpoint": "snapshot", "checkpoint_sha256": "weights-hash", "policy": "both_099",
            "thresholds": NATIVE_CORRECTION_POLICIES["both_099"], "preset": "bp10-minllr-jobs",
        },
        "neural_selection": None,
    }


class NativeComparisonTests(unittest.TestCase):
    def test_preparation_resume_rejects_changes_to_each_executable_source_tree(self):
        for changed_source in ("training_data", "noah", "nvidia"):
            with self.subTest(changed_source=changed_source):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    source_directories = {}
                    for name in ("training_data", "noah", "nvidia"):
                        source = root / name
                        source.mkdir()
                        source_module = source / "builder.py"
                        source_module.write_text("VALUE = 1\n")
                        source_directories[name] = source
                    patches = {
                        "PACKAGE_ROOT": source_directories["training_data"],
                        "NOAH_SOURCE_DIRECTORY": source_directories["noah"],
                        "NVIDIA_SOURCE_DIRECTORY": source_directories["nvidia"],
                    }
                    with mock.patch.multiple(prepare_native_comparison, **patches):
                        source_hashes = prepare_native_comparison.preparation_source_hashes()
                        request = {
                            "phase": "validation",
                            "checkpoints": [{"name": "snapshot", "sha256": "weights"}],
                            "source_sha256": source_hashes,
                        }
                        report = {
                            "status": "checkpointed", "preparation_request": request,
                            "checkpoints": [{
                                "name": "snapshot", "checkpoint_sha256": "weights", "validation": [],
                            }],
                        }
                        path = root / "prepared.json"
                        serialized_report = json.dumps(report)
                        path.write_text(serialized_report)
                        restored, completed = restore_preparation(path, request)
                        self.assertEqual(restored, report)
                        self.assertEqual(completed, 0)
                        module = source_directories[changed_source] / "builder.py"
                        module.write_text("VALUE = 2\n")
                        changed_request = dict(request)
                        changed_hashes = prepare_native_comparison.preparation_source_hashes()
                        changed_request["source_sha256"] = changed_hashes
                        with self.assertRaisesRegex(ValueError, "request changed"):
                            restore_preparation(path, changed_request)

    def test_preparation_resume_checks_request_and_complete_case_contents(self):
        request = {
            "phase": "validation", "shots_per_case": 3,
            "checkpoints": [{"name": "snapshot", "sha256": "weights"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            arrays_path = snapshot / "case.npz"
            circuit_path = snapshot / "case.stim"
            np.savez_compressed(arrays_path, original_detectors=np.zeros((3, 1), dtype=bool))
            circuit_path.write_text("R 0\nM 0\nDETECTOR rec[-1]\n")
            case = {
                "basis": "X", "start_phase": 0, "arrays": arrays_path.name,
                "arrays_sha256": file_hash(arrays_path), "circuit": circuit_path.name,
                "circuit_sha256": file_hash(circuit_path),
            }
            report = {
                "status": "checkpointed", "preparation_request": request,
                "checkpoints": [{"name": "snapshot", "checkpoint_sha256": "weights", "validation": [case]}],
            }
            path = root / "prepared.json"
            path.write_text(json.dumps(report))
            restored, completed = restore_preparation(path, request)
            self.assertEqual(completed, 1)
            self.assertEqual(restored, report)
            changed = dict(request, shots_per_case=4)
            with self.assertRaisesRegex(ValueError, "request changed"):
                restore_preparation(path, changed)
            report["status"] = "prepared"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "every native case"):
                restore_preparation(path, request)
            report["status"] = "checkpointed"
            path.write_text(json.dumps(report))
            arrays_path.write_bytes(b"damaged final bytes")
            with self.assertRaisesRegex(ValueError, "arrays changed"):
                restore_preparation(path, request)

    def test_deployment_requires_both_zero_paired_worsenings_and_a_time_gain(self):
        candidates = []
        settings = (
            ("abstain", 10, 10., 0, 0),
            ("both_050", 8, 1., 3, 1),
            ("both_090", 7, 12., 3, 0),
            ("complete_only_050", 10, 8., 0, 0),
        )
        for policy, failures, seconds, improved, worsened in settings:
            candidates.append({
                "checkpoint": "snapshot", "policy": policy,
                "preset": "bp10-minllr-jobs-packed",
                "summary": {"failures": failures, "pipeline_seconds": seconds},
                "paired_changes": {"improved": improved, "worsened": worsened},
            })
        modified = {policy: 12 for policy, *_ in settings}
        modified["abstain"] = 0
        prepared = {
            "policies": NATIVE_CORRECTION_POLICIES,
            "checkpoints": [{
                "name": "snapshot", "checkpoint_sha256": "weights-hash",
                "validation": [{"policy_modified_shots": modified}],
            }],
        }
        for include_faster_safe in (False, True):
            with self.subTest(include_faster_safe=include_faster_safe):
                entries = candidates if include_faster_safe else candidates[:-1]
                report = {"candidates": copy.deepcopy(entries), "selection": entries[0]}
                record_native_choices(report, prepared)
                expected = "complete_only_050" if include_faster_safe else "abstain"
                self.assertEqual(report["selection"]["policy"], expected)
                self.assertEqual(report["neural_selection"]["policy"], "both_090")

    def test_requested_validation_policy_keeps_bypass_and_final_policies_are_frozen(self):
        training = {"checkpoints": [{"name": "snapshot", "step": 128}]}
        entries, policies = checkpoints_and_policies(
            training, "validation", None, None, ["complete_only_050"],
        )
        self.assertEqual(entries, training["checkpoints"])
        self.assertEqual(set(policies["snapshot"]), {"abstain", "complete_only_050"})
        with self.assertRaisesRegex(ValueError, "frozen validation"):
            checkpoints_and_policies(training, "test", selected_record(), None, ["both_050"])

    def test_frozen_complete_policy_cannot_silently_drop_its_acceptance_rule(self):
        selected = selected_record()
        selected["selection"]["policy"] = "complete_only_050"
        policy = NATIVE_CORRECTION_POLICIES["complete_only_050"]
        selected["selection"]["thresholds"] = dict(policy)
        restored = selected_policies(selected)
        self.assertEqual(restored["snapshot"]["complete_only_050"], policy)
        del selected["selection"]["thresholds"]["acceptance"]
        with self.assertRaisesRegex(ValueError, "thresholds changed"):
            selected_policies(selected)

    def test_experimental_labels_require_matching_recorded_protocol(self):
        factor = {
            "training_schema": PAULI_FACTOR_SCHEMA,
            "embedding": NATIVE_CORRECTION_EMBEDDING,
            "configuration": {"target_protocol": "pauli_factor"},
        }
        validate_native_format(factor)
        with self.assertRaisesRegex(ValueError, "protocol disagree"):
            validate_native_format(dict(factor, configuration={}))
        with self.assertRaisesRegex(ValueError, "protocol disagree"):
            validate_native_format(dict(factor, training_schema=WHOLE_FAULT_SCHEMA))

    def test_final_trials_require_a_completed_selection_from_the_same_training(self):
        valid = selected_record()
        invalid = ({"phase": "test"}, {"status": "validating"},
                   {"training_report_sha256": "another-training"}, {"training_schema": "legacy"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps(valid))
            self.assertEqual(read_frozen_selection(path, "training-hash"), valid)
            for changes in invalid:
                path.write_text(json.dumps(dict(valid, **changes)))
                with self.assertRaises(ValueError):
                    read_frozen_selection(path, "training-hash")

    def test_final_cleanup_rejects_retuned_thresholds_and_changed_snapshot(self):
        selected = selected_record()
        execution = {"physical_chunk_size": 128, "inference_batch_size": 128}
        selected["execution"] = execution
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps(selected))
            prepared = {
                "training_schema": WHOLE_FAULT_SCHEMA,
                "execution": dict(execution),
                "training_report_sha256": "training-hash", "selection_report_sha256": file_hash(path),
                "checkpoints": [{"name": "snapshot", "checkpoint_sha256": "weights-hash"}],
            }
            validate_final_selection(prepared, path)
            prepared["execution"]["inference_precision"] = "fp32"
            validate_final_selection(prepared, path)
            prepared["execution"] = dict(execution)
            prepared["execution"]["inference_batch_size"] = 512
            with self.assertRaisesRegex(ValueError, "batch size changed"):
                validate_final_selection(prepared, path)
            prepared["execution"] = dict(execution)
            prepared["execution"]["inference_precision"] = "fp16"
            with self.assertRaisesRegex(ValueError, "precision"):
                validate_final_selection(prepared, path)
            prepared["execution"] = dict(execution)
            prepared["checkpoints"][0]["checkpoint_sha256"] = "other-weights"
            with self.assertRaisesRegex(ValueError, "different snapshot"):
                validate_final_selection(prepared, path)
            prepared["checkpoints"][0]["checkpoint_sha256"] = "weights-hash"
            selected["selection"]["thresholds"] = {"spatial": .5, "temporal": .5}
            path.write_text(json.dumps(selected))
            with self.assertRaisesRegex(ValueError, "changed after"):
                validate_final_selection(prepared, path)
            with self.assertRaisesRegex(ValueError, "thresholds changed"):
                selected_policies(selected)

    def test_four_copies_of_one_case_do_not_satisfy_both_bases_and_phases(self):
        prepared = {
            "comparison_schema": NATIVE_COMPARISON_SCHEMA,
            "training_schema": WHOLE_FAULT_SCHEMA, "embedding": NATIVE_CORRECTION_EMBEDDING,
            "status": "prepared", "phase": "validation",
            "checkpoints": [{"validation": [{"basis": basis, "start_phase": phase}
                                             for basis, phase in NATIVE_MEMORY_CASES]}],
        }
        validate_native_prepared(prepared, "validation")
        first = prepared["checkpoints"][0]["validation"][0]
        prepared["checkpoints"][0]["validation"] = [first] * 4
        with self.assertRaisesRegex(ValueError, "both bases"):
            validate_native_prepared(prepared, "validation")

    def test_a_zero_effect_neural_candidate_cannot_win_by_timing_noise(self):
        prepared = {
            "policies": NATIVE_CORRECTION_POLICIES,
            "checkpoints": [{"name": "snapshot", "checkpoint_sha256": "weights-hash", "validation": [
                {"policy_modified_shots": {"abstain": 0, "both_099": 0, "both_050": 3}},
            ]}],
        }
        candidates = []
        for policy, failures, seconds in (("abstain", 1, 1.), ("both_099", 1, .5), ("both_050", 2, 2.)):
            candidates.append({"checkpoint": "snapshot", "policy": policy,
                               "preset": "bp10-minllr-jobs",
                               "paired_changes": {"improved": 0, "worsened": failures - 1},
                               "summary": {"failures": failures, "pipeline_seconds": seconds}})
        report = {"candidates": candidates, "selection": copy.deepcopy(candidates[0])}
        record_native_choices(report, prepared)
        self.assertEqual(report["selection"]["policy"], "abstain")
        self.assertEqual(report["neural_selection"]["policy"], "both_050")


if __name__ == "__main__":
    unittest.main()
