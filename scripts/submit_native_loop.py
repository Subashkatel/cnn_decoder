"""Freeze native source, then submit GPU training and dependent GPU cleanup comparison."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys

from submit_training_loop import PROJECT_ROOT, check_environment, freeze_source, submit

sys.path.insert(0, str(PROJECT_ROOT))

from training_data.planar_488.native_protocol import NATIVE_TARGET_SCHEMAS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / ".runtime/native_runs" / timestamp)
    parser.add_argument("--model-profile", choices=("compact_context", "wide_context"), default="compact_context")
    parser.add_argument("--target-protocol", choices=tuple(NATIVE_TARGET_SCHEMAS), default="whole_fault")
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--training-seconds", type=float, default=1500)
    parser.add_argument("--validation-shots-per-case", type=int, default=16384)
    parser.add_argument("--test-shots-per-case", type=int, default=25000)
    parser.add_argument("--seed-base", type=int, default=secrets.randbits(40))
    arguments = parser.parse_args()
    from training_data.planar_488.jobs.native_configuration import NativeTrainingConfiguration

    NativeTrainingConfiguration(steps=arguments.steps, model_profile=arguments.model_profile,
                                seed_base=arguments.seed_base, target_protocol=arguments.target_protocol)
    if not math.isfinite(arguments.training_seconds):
        parser.error("Runtime budget must be finite")
    if min(arguments.training_seconds, arguments.validation_shots_per_case, arguments.test_shots_per_case) <= 0:
        parser.error("Runtime budget and shot counts must be positive")
    check_environment()
    cleanup_setting = os.environ.get("GPU_CLEANUP_PYTHON", str(PROJECT_ROOT / ".venv-gpu-cleanup/bin/python"))
    cleanup_python = Path(cleanup_setting).expanduser().absolute()
    if not cleanup_python.is_file():
        parser.error("Run bash scripts/setup_gpu_cleanup.sh before submitting native comparison")
    package_check = "import importlib.metadata; importlib.metadata.version('cudaq-qec-cu12')"
    subprocess.run([str(cleanup_python), "-B", "-c", package_check], check=True)
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    snapshot = freeze_source(source)
    environment = dict(os.environ)
    environment["TRAINING_PYTHON"] = sys.executable
    environment["GPU_CLEANUP_PYTHON"] = str(cleanup_python)
    environment["NATIVE_VALIDATION_SHOTS"] = str(arguments.validation_shots_per_case)
    environment["NATIVE_TEST_SHOTS"] = str(arguments.test_shots_per_case)
    training_output = output / "training"
    comparison_output = output / "comparison"
    receipt = {
        "source_revision": snapshot["revision"], "source": str(source),
        "seed_base": arguments.seed_base, "model_profile": arguments.model_profile,
        "target_protocol": arguments.target_protocol,
        "training_output": str(training_output), "comparison_output": str(comparison_output),
        "training_python": sys.executable, "cleanup_python": str(cleanup_python),
        "steps": arguments.steps,
        "validation_shots_per_case": arguments.validation_shots_per_case,
        "test_shots_per_case": arguments.test_shots_per_case,
    }
    receipt_path = output / "submission.json"
    # Both jobs start in the snapshot so queued work cannot observe later edits.
    training_id = submit([
        "--chdir=" + str(source), "--output=" + str(output / "training-%j.out"),
        "--error=" + str(output / "training-%j.err"), str(source / "scripts/train_native.sbatch"),
        "--output", str(training_output), "--steps", str(arguments.steps),
        "--seconds", str(arguments.training_seconds), "--seed-base", str(arguments.seed_base),
        "--model-profile", arguments.model_profile,
        "--target-protocol", arguments.target_protocol,
    ], environment)
    receipt["training_job"] = training_id
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print("Native GPU training submitted:", training_id, flush=True)
    try:
        comparison_id = submit([
            "--dependency=afterok:" + training_id, "--kill-on-invalid-dep=yes",
            "--chdir=" + str(source), "--output=" + str(output / "comparison-%j.out"),
            "--error=" + str(output / "comparison-%j.err"), str(source / "scripts/compare_native.sbatch"),
            str(training_output), str(comparison_output),
        ], environment)
    except subprocess.CalledProcessError:
        print("Training is already submitted. Submit only the missing comparison; receipt:", receipt_path,
              file=sys.stderr)
        raise
    receipt["comparison_job"] = comparison_id
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print("Dependent native GPU comparison submitted:", comparison_id, flush=True)
    print("Run directory:", output, flush=True)


if __name__ == "__main__":
    main()
