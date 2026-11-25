"""Prepare native validation trials or fresh final trials after a frozen selection."""

import argparse
import json
from pathlib import Path

import numpy as np

from training_data.paths import PACKAGE_ROOT
from training_data.planar_488.dependencies import NVIDIA_SOURCE_DIRECTORY, NOAH_SOURCE_DIRECTORY
from training_data.planar_488.jobs.native_configuration import CASES, CASE_SEED_SPACING
from training_data.planar_488.jobs.native_configuration import NativeTrainingConfiguration
from training_data.planar_488.jobs.native_configuration import native_checkpoint_format, record_native_configuration
from training_data.planar_488.jobs.runtime import configure_precision, environment_record
from training_data.planar_488.jobs.runtime import require_cuda_allocation
from training_data.budget import RunBudget
from training_data.planar_488.jobs.train_native import build_samplers, verify_sampler
from training_data.planar_488.learning import load_model_weights
from training_data.planar_488.model import build_predecoder
from training_data.planar_488.native_comparison import NATIVE_COMPARISON_SCHEMA
from training_data.planar_488.native_comparison import NATIVE_CORRECTION_POLICIES
from training_data.planar_488.native_comparison import read_frozen_selection
from training_data.planar_488.native_comparison import read_native_training_report, selected_policies
from training_data.planar_488.native_inference import apply_native_policy, predict_native
from training_data.planar_488.native_setup_cache import NativeSetupCache
from training_data.planar_488.native_execution import NATIVE_INFERENCE_PRECISIONS, native_execution
from training_data.planar_488.comparison import read_prepared_case
from training_data.reports import file_hash, recorded_attempt, source_tree_hash, write_report


def preparation_source_hashes():
    """Identify the executable source used to prepare every physical case."""
    directories = {
        "training_data": PACKAGE_ROOT,
        "noah": NOAH_SOURCE_DIRECTORY,
        "nvidia": NVIDIA_SOURCE_DIRECTORY,
    }
    fingerprints = {}
    for name, directory in directories.items():
        source_fingerprint = source_tree_hash(directory)
        fingerprints[name] = source_fingerprint
    return fingerprints


def checkpoints_and_policies(training, phase, selection, steps, requested_policies=None):
    """Limit validation work without allowing a final-cohort policy override."""
    if phase == "test" and requested_policies is not None:
        raise ValueError("Final policies must come from frozen validation choices")
    entries = training["checkpoints"]
    if steps is not None:
        requested = set(steps)
        available = {entry["step"] for entry in entries}
        if not requested <= available:
            raise ValueError("A requested snapshot is absent from the native training report")
        entries = [entry for entry in entries if entry["step"] in requested]
    policies = dict(NATIVE_CORRECTION_POLICIES)
    if requested_policies is not None:
        names = {"abstain", *requested_policies}
        if not names <= set(policies):
            raise ValueError("Unknown native correction policy")
        policies = {name: thresholds for name, thresholds in policies.items() if name in names}
    per_entry = {entry["name"]: dict(policies) for entry in entries}
    if phase == "test":
        per_entry = selected_policies(selection)
        available_names = {entry["name"] for entry in entries}
        if not set(per_entry) <= available_names:
            raise ValueError("Frozen validation choices require an unavailable snapshot")
        entries = [entry for entry in entries if entry["name"] in per_entry]
    if not entries:
        raise ValueError("No native snapshots were selected for comparison")
    return entries, per_entry


def load_native_model(directory, entry, configuration, device):
    path = directory / entry["file"]
    if file_hash(path) != entry["sha256"]:
        raise ValueError("A native training snapshot changed after publication")
    model = build_predecoder(
        configuration.distance, configuration.rounds, configuration.model_profile,
        input_channels=9,
    )
    recorded = record_native_configuration(configuration)
    checkpoint_format = native_checkpoint_format(configuration)
    load_model_weights(
        path, model, recorded, device,
        checkpoint_format=checkpoint_format,
    )
    return model.to(device).eval()


def initial_case_storage(entries, per_entry):
    arrays_by_checkpoint = {}
    policy_seconds = {}
    modified_shots = {}
    for entry in entries:
        name = entry["name"]
        policies = per_entry[name]
        arrays = {"original_detectors": [], "original_logical": []}
        for policy in policies:
            arrays["detectors__" + policy] = []
            arrays["logical__" + policy] = []
        arrays_by_checkpoint[name] = arrays
        policy_seconds[name] = {policy: 0. for policy in policies}
        modified_shots[name] = {policy: 0 for policy in policies}
    return arrays_by_checkpoint, policy_seconds, modified_shots


def restore_preparation(path, request):
    """Reuse only complete physical cases belonging to the exact original request."""
    report = json.loads(path.read_text())
    if report.get("preparation_request") != request:
        raise ValueError("Preparation resume request changed or is unbound")
    phase = request["phase"]
    counts = {len(checkpoint[phase]) for checkpoint in report["checkpoints"]}
    if len(counts) != 1:
        raise ValueError("Prepared checkpoints have different completed case counts")
    completed = counts.pop()
    if not 0 <= completed <= len(CASES):
        raise ValueError("Prepared case count exceeds the native cohort")
    for checkpoint, requested in zip(report["checkpoints"], request["checkpoints"], strict=True):
        if checkpoint["name"] != requested["name"]:
            raise ValueError("Prepared snapshot order changed")
        if checkpoint["checkpoint_sha256"] != requested["sha256"]:
            raise ValueError("Prepared snapshot weights changed")
        for case_index, case in enumerate(checkpoint[phase]):
            if (case["basis"], case["start_phase"]) != CASES[case_index]:
                raise ValueError("Prepared native case order changed")
            read_prepared_case(path.parent, checkpoint, case)
    if report["status"] == "prepared" and completed != len(CASES):
        raise ValueError("A prepared report must include every native case")
    return report, completed


def prepare_case(arguments, configuration, entries, per_entry, case_index, sampler):
    arrays, policy_seconds, modified_shots = initial_case_storage(entries, per_entry)
    models = {}
    for entry in entries:
        name = entry["name"]
        if any(policy != "abstain" for policy in per_entry[name]):
            models[name] = load_native_model(arguments.training_output, entry, configuration, sampler.device)
    stream = "selection" if arguments.phase == "validation" else "test"
    seed = configuration.sample_seed(stream, case_index=case_index)
    verify_sampler(sampler, seed)
    for chunk, first in enumerate(range(0, arguments.shots_per_case, arguments.chunk_size)):
        size = min(arguments.chunk_size, arguments.shots_per_case - first)
        chunk_seed = configuration.sample_seed(stream, case_index=case_index, offset=chunk)
        batch = sampler.sample(shots=size, seed=chunk_seed)
        detectors = batch.detectors.cpu().numpy()
        logical = batch.logical.cpu().numpy()
        for entry in entries:
            name = entry["name"]
            arrays[name]["original_detectors"].append(detectors)
            arrays[name]["original_logical"].append(logical)
            if name in models:
                device_detectors, probabilities, inference_seconds = predict_native(
                    models[name], sampler, detectors, batch_size=arguments.inference_batch_size,
                    warmup=first == 0, precision=arguments.inference_precision,
                )
            for policy, thresholds in per_entry[name].items():
                if policy == "abstain":
                    residual, remaining = detectors, logical
                else:
                    residual, remaining, correction_seconds = apply_native_policy(
                        sampler, device_detectors, logical, probabilities, thresholds,
                        warmup=first == 0,
                    )
                    policy_seconds[name][policy] += inference_seconds + correction_seconds
                changed = np.any(detectors != residual, axis=1) | np.any(logical != remaining, axis=1)
                modified_shots[name][policy] += int(np.count_nonzero(changed))
                arrays[name]["detectors__" + policy].append(residual)
                arrays[name]["logical__" + policy].append(remaining)
    metadata = {}
    case = sampler.case.physical_case
    for entry in entries:
        name = entry["name"]
        combined = {key: np.concatenate(parts) for key, parts in arrays[name].items()}
        prefix = f"{arguments.phase}_{case.basis}_phase{case.start_phase}"
        directory = arguments.output / name
        arrays_path = directory / (prefix + ".npz")
        circuit_path = directory / (prefix + ".stim")
        np.savez_compressed(arrays_path, **combined)
        circuit_path.write_text(str(case.circuit))
        metadata[name] = {
            "basis": case.basis, "start_phase": case.start_phase,
            "shots": arguments.shots_per_case, "seed": seed,
            "chunk_size": arguments.chunk_size,
            "inference_batch_size": arguments.inference_batch_size,
            "inference_precision": arguments.inference_precision,
            "rng": "Torch CUDA Philox float64 categorical source draws",
            "seed_policy": "Reserved case stream; reset the generator to seed+chunk_index",
            "arrays": arrays_path.name, "arrays_sha256": file_hash(arrays_path),
            "circuit": circuit_path.name, "circuit_sha256": file_hash(circuit_path),
            "policy_predecoder_seconds": policy_seconds[name],
            "policy_modified_shots": modified_shots[name],
        }
    return metadata


def run(arguments):
    device = require_cuda_allocation()
    if arguments.seconds <= 0:
        raise ValueError("Preparation budget must be positive")
    budget = RunBudget(arguments.seconds)
    if min(arguments.shots_per_case, arguments.chunk_size, arguments.inference_batch_size) < 1:
        raise ValueError("Shot counts, chunk size and inference batch size must be positive")
    chunk_count = (arguments.shots_per_case + arguments.chunk_size - 1) // arguments.chunk_size
    if chunk_count >= CASE_SEED_SPACING:
        raise ValueError("Shot count exceeds the reserved independent chunk stream")
    training_path = arguments.training_output / "report.json"
    training = read_native_training_report(arguments.training_output)
    configuration = NativeTrainingConfiguration(**training["configuration"])
    training_hash = file_hash(training_path)
    selection = None
    execution = {
        "physical_chunk_size": arguments.chunk_size,
        "inference_batch_size": arguments.inference_batch_size,
        "inference_precision": arguments.inference_precision,
    }
    if arguments.phase == "test":
        if arguments.selection is None:
            raise ValueError("Final sample generation requires a frozen validation selection")
        selection = read_frozen_selection(arguments.selection, training_hash)
        selected_execution = native_execution(selection)
        if selected_execution is None:
            raise ValueError("Validation lacks execution settings; prepare and select validation again")
        if selected_execution != execution:
            raise ValueError("Inference precision or batch size changed after validation")
    entries, per_entry = checkpoints_and_policies(
        training, arguments.phase, selection, arguments.steps, arguments.policies,
    )
    arguments.output.mkdir(parents=True, exist_ok=arguments.resume)
    policies = {}
    checkpoints = []
    for entry in entries:
        (arguments.output / entry["name"]).mkdir(exist_ok=arguments.resume)
        policies.update(per_entry[entry["name"]])
        checkpoints.append({
            "name": entry["name"], "training_step": entry["step"],
            "configuration": record_native_configuration(configuration), "checkpoint_sha256": entry["sha256"],
            "validation": [], "test": [],
        })
    checkpoint_format = native_checkpoint_format(configuration)
    request = {
        "phase": arguments.phase, "shots_per_case": arguments.shots_per_case,
        "execution": execution, "training_report_sha256": training_hash,
        "configuration": record_native_configuration(configuration),
        "selection_sha256": file_hash(arguments.selection) if selection is not None else None,
        "checkpoints": [{"name": entry["name"], "sha256": entry["sha256"]} for entry in entries],
        "policies_by_checkpoint": per_entry,
        "source_sha256": preparation_source_hashes(),
    }
    report = {
        "comparison_schema": NATIVE_COMPARISON_SCHEMA,
        "training_schema": checkpoint_format.training_schema,
        "embedding": checkpoint_format.embedding,
        "status": "preparing", "phase": arguments.phase,
        "execution": execution,
        "preparation_request": request,
        "checkpoints": checkpoints, "policies": policies,
        "training_report_sha256": training_hash,
        "selection_report_sha256": file_hash(arguments.selection) if selection is not None else None,
        "timing_scope": "Neural inference includes host detector upload, known nine-channel encoding, CNN/sigmoid, thresholds, masked native correction effects, optional complete-only acceptance, residual XOR and host download. Sampling, model setup, scoring against logical truth and file IO are excluded.",
        "sampling_scope": "Every checkpoint receives identical full native SI1000 categorical source draws. Validation and final testing use disjoint reserved streams. Repeating a command with the same configuration and chunk size repeats the cohort.",
    }
    report_path = arguments.output / "prepared.json"
    completed_cases = 0
    if arguments.resume and report_path.exists():
        report, completed_cases = restore_preparation(report_path, request)
        if report["status"] == "prepared":
            print("Native preparation already completed", flush=True)
            return 0
        checkpoints = report["checkpoints"]
    report["status"] = "preparing"
    with recorded_attempt(report_path, report), budget.handle_signals():
        configure_precision(tf32=configuration.tf32)
        if budget.expired():
            report["status"] = "checkpointed"
            return 75
        cache = None
        if arguments.setup_cache is not None:
            cache = NativeSetupCache(arguments.setup_cache)
        samplers = build_samplers(configuration, configuration.probability, device, setup_cache=cache)
        if cache is not None:
            report["setup_cache"] = {"directory": str(cache.directory.resolve()), "cases": cache.records}
        report["physical_response_storage"] = [
            sampler.physical_sampler.response_storage_record() for sampler in samplers
        ]
        for case_index, sampler in enumerate(samplers):
            if case_index < completed_cases:
                continue
            if budget.expired():
                report["status"] = "checkpointed"
                return 75
            metadata = prepare_case(arguments, configuration, entries, per_entry, case_index, sampler)
            for checkpoint in checkpoints:
                checkpoint[arguments.phase].append(metadata[checkpoint["name"]])
            write_report(report_path, report)
            print(f"Prepared native {arguments.phase} case {case_index}", flush=True)
        report["environment"] = environment_record(device)
        report["status"] = "prepared"
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-output", type=Path, required=True)
    parser.add_argument("--setup-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--shots-per-case", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--inference-batch-size", type=int, default=128)
    parser.add_argument("--inference-precision", choices=NATIVE_INFERENCE_PRECISIONS, default="fp32")
    parser.add_argument("--policies", choices=tuple(NATIVE_CORRECTION_POLICIES), nargs="+")
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=2400.)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
