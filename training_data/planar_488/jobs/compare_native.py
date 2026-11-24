"""Select native neural corrections on validation, then decode a separate final cohort."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np

from training_data.planar_488.comparison import read_prepared_case, select_candidate
from training_data.planar_488.jobs.compare_gpu_cleanup import evaluate_choice
from training_data.planar_488.jobs.compare_gpu_cleanup import select_on_validation, validate_prepared
from training_data.planar_488.native_comparison import NATIVE_COMPARISON_SCHEMA
from training_data.planar_488.native_comparison import validate_final_selection, validate_native_prepared
from training_data.planar_488.nvidia_cleanup import PRESETS
from training_data.reports import file_hash, recorded_attempt


def candidate_order(candidate):
    return candidate["summary"]["failures"], candidate["summary"]["pipeline_seconds"]


def record_native_choices(report, prepared):
    """Recommend a measured time gain with no observed paired validation regression."""
    checkpoints = {entry["name"]: entry for entry in prepared["checkpoints"]}
    for candidate in report["candidates"]:
        checkpoint = checkpoints[candidate["checkpoint"]]
        policy = candidate["policy"]
        candidate["thresholds"] = prepared["policies"][policy]
        candidate["checkpoint_sha256"] = checkpoint["checkpoint_sha256"]
        candidate["modified_shots"] = sum(
            case["policy_modified_shots"][policy] for case in checkpoint["validation"]
        )
    report["conservative_selection"] = report["selection"]
    active = [candidate for candidate in report["candidates"]
              if candidate["policy"] != "abstain" and candidate["modified_shots"] > 0]
    bypass = [candidate for candidate in report["candidates"] if candidate["policy"] == "abstain"]
    baselines = {}
    for candidate in bypass:
        key = candidate["checkpoint"], candidate["preset"]
        baselines[key] = candidate["summary"]["pipeline_seconds"]
    eligible = list(bypass)
    for candidate in active:
        key = candidate["checkpoint"], candidate["preset"]
        if candidate["summary"]["pipeline_seconds"] < baselines[key]:
            eligible.append(candidate)
    report["selection"] = select_candidate(eligible)
    report["neural_selection"] = min(active, key=candidate_order) if active else None
    report["selection_rule"] = "Recommend a neural policy only if it changes validation shots, introduces zero observed paired worsenings, and is faster than cleanup alone with the same preset. Rank eligible choices by failures then full pipeline time. Always retain bypass and the best active neural diagnostic. These validation conditions do not prove zero risk; a fresh final cohort is mandatory before an improvement claim."


def verify_shared_cohort(directory, prepared, phase):
    """A changed circuit or original logical label invalidates paired comparison."""
    reference = prepared["checkpoints"][0]
    for index, case in enumerate(reference[phase]):
        original_arrays = None
        if phase == "test":
            _, original_arrays = read_prepared_case(directory, reference, case)
        for checkpoint in prepared["checkpoints"]:
            candidate = checkpoint[phase][index]
            fields = ("basis", "start_phase", "shots", "seed", "chunk_size", "circuit_sha256")
            if any(candidate[field] != case[field] for field in fields):
                raise ValueError("Native checkpoints do not share the same physical cohort")
            if phase == "test":
                _, arrays = read_prepared_case(directory, checkpoint, candidate)
                np.testing.assert_array_equal(arrays["original_detectors"], original_arrays["original_detectors"])
                np.testing.assert_array_equal(arrays["original_logical"], original_arrays["original_logical"])


def evaluate_frozen_choices(arguments, prepared, report):
    frozen = validate_final_selection(prepared, arguments.selection)
    report["selection_report_sha256"] = file_hash(arguments.selection)
    report["selection"] = frozen["selection"]
    report["neural_selection"] = frozen["neural_selection"]
    report["test"] = evaluate_choice(arguments.prepared, prepared, report["selection"])
    report["summary"] = report["test"]["summary"]
    neural = report["neural_selection"]
    if neural is not None:
        if neural == report["selection"]:
            report["neural_comparison"] = report["test"]
        else:
            report["neural_comparison"] = evaluate_choice(arguments.prepared, prepared, neural)
    checkpoints = {entry["name"]: entry for entry in prepared["checkpoints"]}
    for name in ("test", "neural_comparison"):
        if name not in report:
            continue
        comparison = report[name]
        choice = comparison["selection"]
        checkpoint = checkpoints[choice["checkpoint"]]
        if choice["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]:
            raise ValueError("Final samples use a different snapshot from validation")
        comparison["modified_test_shots"] = sum(
            case["policy_modified_shots"][choice["policy"]] for case in checkpoint["test"]
        )


def run(arguments):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit native GPU cleanup inside a Slurm GPU allocation")
    import cupy

    prepared_path = arguments.prepared / "prepared.json"
    prepared = json.loads(prepared_path.read_text())
    phase = "validation" if arguments.phase == "select" else "test"
    validate_native_prepared(prepared, phase)
    validate_prepared(prepared)
    if arguments.phase == "test" and arguments.selection is None:
        raise ValueError("Final cleanup requires frozen validation choices")
    verify_shared_cohort(arguments.prepared, prepared, phase)
    arguments.output.mkdir(parents=True, exist_ok=False)
    properties = cupy.cuda.runtime.getDeviceProperties(0)
    report = {
        "comparison_schema": NATIVE_COMPARISON_SCHEMA,
        "training_schema": prepared["training_schema"], "embedding": prepared["embedding"],
        "phase": arguments.phase, "status": "validating" if phase == "validation" else "testing",
        "job_id": os.environ["SLURM_JOB_ID"], "gpu": properties["name"].decode(),
        "decoder_version": importlib.metadata.version("cudaq-qec-cu12"),
        "training_report_sha256": prepared["training_report_sha256"],
        "prepared_sha256": file_hash(prepared_path), "candidates": [], "validation_baselines": {},
        "execution": prepared.get("execution"),
        "timing_scope": prepared["timing_scope"] + " Cleanup includes host/device transfers and complete native parity verification in warmed batches of64. These single-run throughput measurements exclude circuit/decoder setup and do not establish feedback latency or timing uncertainty.",
    }
    report_path = arguments.output / "comparison.json"
    with recorded_attempt(report_path, report):
        if arguments.phase == "select":
            select_on_validation(arguments.prepared, prepared, report, report_path, arguments.presets)
            record_native_choices(report, prepared)
        else:
            evaluate_frozen_choices(arguments, prepared, report)
        report["status"] = "completed"
    display = {name: report[name] for name in ("status", "selection", "neural_selection", "summary") if name in report}
    print(json.dumps(display, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("select", "test"), required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--presets", choices=PRESETS, nargs="+", default=["bp10-minllr-jobs"])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
