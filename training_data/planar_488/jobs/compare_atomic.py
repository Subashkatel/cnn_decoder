"""Select complete-class neural corrections on validation and test one frozen choice."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np

from training_data.budget import RunBudget
from training_data.planar_488.atomic_comparison import ATOMIC_COMPARISON_SCHEMA
from training_data.planar_488.atomic_comparison import record_atomic_choices, validate_atomic_arrays
from training_data.planar_488.atomic_comparison import validate_atomic_final_selection, validate_atomic_prepared
from training_data.planar_488.cleanup_progress import CleanupProgress, ComparisonStopped
from training_data.planar_488.comparison import read_prepared_case
from training_data.planar_488.jobs.compare_gpu_cleanup import evaluate_choice, select_on_validation
from training_data.planar_488.nvidia_cleanup import PRESETS
from training_data.reports import file_hash, recorded_attempt, source_tree_hash


def verify_shared_cohort(directory, prepared, phase):
    """Compare other checkpoints against the reference's physical histories."""
    checkpoints = prepared["checkpoints"]
    reference = checkpoints[0]
    other_checkpoints = checkpoints[1:]
    if not other_checkpoints:
        return
    for index, case in enumerate(reference[phase]):
        _, original_arrays = read_prepared_case(directory, reference, case)
        for checkpoint in other_checkpoints:
            candidate = checkpoint[phase][index]
            fields = ("basis", "start_phase", "shots", "seed", "chunk_size", "circuit_sha256")
            if any(candidate[field] != case[field] for field in fields):
                raise ValueError("Checkpoints do not share the same physical cohort")
            _, arrays = read_prepared_case(directory, checkpoint, candidate)
            np.testing.assert_array_equal(arrays["original_detectors"], original_arrays["original_detectors"])
            np.testing.assert_array_equal(arrays["original_logical"], original_arrays["original_logical"])


def comparison_binding(arguments, report):
    """Reject continuation across changed inputs, executable source or backend files."""
    distribution = importlib.metadata.distribution("cudaq-qec-cu12")
    backend_files = {}
    for relative_path in distribution.files:
        source_file = Path(relative_path)
        if source_file.parts[0] != "cudaq_qec" or source_file.suffix not in (".so", ".py"):
            continue
        path = distribution.locate_file(relative_path)
        backend_files[str(relative_path)] = file_hash(path)
    if not backend_files:
        raise RuntimeError("Cannot bind cleanup progress to the installed backend")
    import cupy

    return {
        "phase": arguments.phase,
        "prepared_sha256": report["prepared_sha256"],
        "selection_sha256": file_hash(arguments.selection) if arguments.selection is not None else None,
        "presets": arguments.presets if arguments.phase == "select" else None,
        "source_sha256": source_tree_hash(Path(__file__).resolve().parents[2]),
        "backend_files_sha256": backend_files,
        "decoder_version": report["decoder_version"],
        "gpu": report["gpu"], "numpy": np.__version__, "cupy": cupy.__version__,
        "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cupy.cuda.runtime.driverGetVersion(),
    }


def run(arguments):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit atomic GPU cleanup inside a Slurm GPU allocation")
    if arguments.seconds <= 0:
        raise ValueError("Comparison budget must be positive")
    if arguments.phase == "test" and arguments.selection is None:
        raise ValueError("Final cleanup requires frozen validation choices")
    if arguments.phase == "select" and arguments.selection is not None:
        raise ValueError("Validation cleanup cannot consume a final selection")
    if arguments.phase == "test" and arguments.reference_preset is not None:
        raise ValueError("Final raw reference is inherited from validation")
    budget = RunBudget(arguments.seconds)
    prepared_path = arguments.prepared / "prepared.json"
    prepared = json.loads(prepared_path.read_text())
    phase = "validation" if arguments.phase == "select" else "test"
    validate_atomic_prepared(prepared, phase)
    for checkpoint in prepared["checkpoints"]:
        for case in checkpoint[phase]:
            circuit, arrays = read_prepared_case(arguments.prepared, checkpoint, case)
            validate_atomic_arrays(circuit, arrays, case, prepared["policies"])
    verify_shared_cohort(arguments.prepared, prepared, phase)
    frozen = None
    if arguments.phase == "test":
        frozen = validate_atomic_final_selection(prepared, arguments.selection)
    reference_preset = arguments.reference_preset
    if frozen is not None:
        reference_preset = frozen.get("reference_preset")
    import cupy

    if cupy.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("Atomic comparison requires exactly one visible CUDA device")
    properties = cupy.cuda.runtime.getDeviceProperties(0)
    report = {
        "comparison_schema": ATOMIC_COMPARISON_SCHEMA,
        "training_schema": prepared["training_schema"],
        "embedding": prepared["embedding"],
        "phase": arguments.phase,
        "status": "validating" if phase == "validation" else "testing",
        "job_id": os.environ["SLURM_JOB_ID"],
        "gpu": properties["name"].decode(),
        "decoder_version": importlib.metadata.version("cudaq-qec-cu12"),
        "prepared_sha256": file_hash(prepared_path),
        "cohort": prepared["cohort"],
        "execution": prepared["execution"],
        "candidates": [],
        "validation_baselines": {},
        "timing_scope": prepared["timing_scope"] + (
            " Cleanup includes initial row packing, batch decoding, transfers and native parity "
            "verification. Setup, continuation warmup/repacking, integrity checks and checkpoint "
            "IO are excluded. Resumed times can span allocations; repeat matched measurements "
            "before claiming a runtime gain."
        ),
        "statistical_scope": (
            "Logical failures count wrong logical predictions and unreliable outputs. "
            "Intervals are pooled Wilson95% summaries of equally weighted memory cases. "
            "Validation chooses one policy and model; independent final histories test it. "
            "Zero observed new failures does not establish population noninferiority. "
            "Detector reduction and class loss are diagnostic metrics, not logical accuracy."
        ),
    }
    if reference_preset is not None:
        report["reference_preset"] = reference_preset
    binding = comparison_binding(arguments, report)
    if reference_preset is not None:
        binding["reference_preset"] = reference_preset
    binding["selection_rule"] = arguments.selection_rule if arguments.phase == "select" else None
    execution_fields = (
        "source_sha256", "backend_files_sha256", "decoder_version", "gpu", "numpy", "cupy",
        "cuda_runtime", "cuda_driver",
    )
    report["cleanup_execution"] = {field: binding[field] for field in execution_fields}
    if frozen is not None and report["cleanup_execution"] != frozen["cleanup_execution"]:
        raise ValueError("Final cleanup source, SDK or GPU execution differs from validation")
    arguments.output.mkdir(parents=True, exist_ok=arguments.resume)
    report_path = arguments.output / "comparison.json"
    progress = CleanupProgress(arguments.output / "progress", binding, budget.expired)
    if arguments.resume and report_path.exists():
        previous = json.loads(report_path.read_text())
        if previous["status"] == "completed":
            for artifact in previous["progress_artifacts"]:
                if file_hash(Path(artifact["path"])) != artifact["sha256"]:
                    raise ValueError("Completed atomic cleanup predictions changed")
            print("Atomic comparison already completed", flush=True)
            return 0
    with recorded_attempt(report_path, report), budget.handle_signals():
        try:
            if arguments.phase == "select":
                select_on_validation(
                    arguments.prepared, prepared, report, report_path, arguments.presets,
                    measure=progress.measure, reference_preset=reference_preset,
                )
                record_atomic_choices(report, prepared, arguments.selection_rule)
            else:
                report["selection_report_sha256"] = file_hash(arguments.selection)
                report["selection"] = frozen["selection"]
                report["test"] = evaluate_choice(
                    arguments.prepared, prepared, report["selection"], measure=progress.measure,
                )
                report["summary"] = report["test"]["summary"]
            report["status"] = "completed"
        except ComparisonStopped:
            report["status"] = "checkpointed"
        report["progress_artifacts"] = progress.artifacts()
    display_fields = ("status", "selection", "neural_selection", "summary")
    display = {field: report[field] for field in display_fields if field in report}
    print(json.dumps(display, indent=2), flush=True)
    return 0 if report["status"] == "completed" else 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("select", "test"), required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--presets", choices=PRESETS, nargs="+", default=["bp10-minllr-jobs-packed"])
    parser.add_argument("--reference-preset", choices=PRESETS,
                        help="Raw validation reference; final testing inherits the frozen reference")
    parser.add_argument("--selection-rule", choices=("no_new_failures", "fewest_failures"), default="no_new_failures")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=2400.)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
