"""Prepare shared atomic validation histories or a frozen model's separate final test."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from training_data.budget import RunBudget
from training_data.planar_488.atomic_comparison import ATOMIC_COMPARISON_SCHEMA, ATOMIC_POLICIES
from training_data.planar_488.atomic_comparison import resolve_atomic_inference_precision
from training_data.planar_488.atomic_comparison import read_atomic_selection, validate_atomic_arrays
from training_data.planar_488.atomic_comparison import validate_atomic_final_selection, validate_atomic_prepared
from training_data.planar_488.atomic_inference import AtomicPredecoder, apply_atomic_complete_only
from training_data.planar_488.atomic_inference import apply_atomic_threshold, atomic_class_probabilities
from training_data.planar_488.atomic_inference import read_atomic_checkpoint
from training_data.planar_488.atomic_layout import deserialize_template_slot_map
from training_data.planar_488.atomic_sampling import MEMORY_CASES, build_atomic_training_cases
from training_data.planar_488.atomic_targets import ATOMIC_TARGET_SCHEMA
from training_data.planar_488.comparison import read_prepared_case
from training_data.planar_488.dependencies import NOAH_SOURCE_DIRECTORY, NVIDIA_SOURCE_DIRECTORY
from training_data.planar_488.gpu_noise import GpuNoiseSampler
from training_data.planar_488.jobs.runtime import configure_precision, environment_record, require_cuda_allocation
from training_data.planar_488.native_execution import NATIVE_INFERENCE_PRECISIONS
from training_data.paths import PACKAGE_ROOT
from training_data.reports import file_hash, recorded_attempt, source_tree_hash, write_report


def preparation_source_hashes():
    """Identify the executable source used to prepare every physical case."""
    directories = {
        "training_data": PACKAGE_ROOT,
        "noah": NOAH_SOURCE_DIRECTORY,
        "nvidia": NVIDIA_SOURCE_DIRECTORY,
    }
    return {name: source_tree_hash(directory) for name, directory in directories.items()}


def requested_checkpoints(arguments, selection):
    """Resolve explicit name=path weights before any physical sampling."""
    entries = []
    names = set()
    for specification in arguments.checkpoints:
        name, separator, value = specification.partition("=")
        if not separator or not name or Path(name).name != name or name in (".", "..") or name in names:
            raise ValueError("Checkpoints must be unique name=path entries")
        names.add(name)
        path = Path(value).resolve()
        saved = read_atomic_checkpoint(path, None, "cpu")
        entries.append({
            "name": name,
            "path": str(path),
            "checkpoint_sha256": file_hash(path),
            "embedding": saved["embedding"],
            "configuration": saved["configuration"],
            "training_step": saved["step"],
            "validation": [],
            "test": [],
        })
    if selection is not None:
        choice = selection["selection"]
        if len(entries) != 1 or entries[0]["name"] != choice["checkpoint"]:
            raise ValueError("Final preparation requires only the selected model")
        if entries[0]["checkpoint_sha256"] != choice["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint weights changed")
    return entries


def physical_calls(cohort, case_index):
    """List all stateless physical draws, preserving the final short chunk."""
    first_seed = cohort["seed_base"]
    first_seed += (3 if cohort["sample_role"] == "selection" else 4) * 1_000_000_000
    first_seed += case_index * 100_000_000
    calls = []
    for chunk, first in enumerate(range(0, cohort["shots_per_case"], cohort["chunk_size"])):
        calls.append({
            "role": cohort["sample_role"],
            "chunk": chunk,
            "first_row": first,
            "shots": min(cohort["chunk_size"], cohort["shots_per_case"] - first),
            "seed": first_seed + chunk,
        })
    return calls


def inference_execution(device, tf32, inference_precision="fp32"):
    """Bind timing and predictions to common arithmetic and a GPU class."""
    if inference_precision not in NATIVE_INFERENCE_PRECISIONS:
        raise ValueError("Unsupported atomic inference precision")
    properties = torch.cuda.get_device_properties(device)
    return {
        "inference_precision": inference_precision,
        "tf32": tf32,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": properties.name,
        "gpu_memory_bytes": properties.total_memory,
        "source_sha256": preparation_source_hashes(),
    }


def _apply_policy(action_map, observed, probabilities, policy, threshold):
    if policy.startswith("complete_"):
        return apply_atomic_complete_only(action_map, observed, probabilities, threshold)
    return apply_atomic_threshold(action_map, observed, probabilities, threshold)


@torch.no_grad()
def predict_policies(predecoder, case, detectors, policies, *, batch_size, warmed):
    """Charge each active policy its full CNN cost, transfers and correction work.

    Probabilities are shared to avoid repeating validation inference. Logical
    truth and sampled source outcomes are deliberately absent from this API.
    """
    identity = (case.physical_case.basis, case.physical_case.start_phase)
    action_map = predecoder.actions[identity]
    residuals = {policy: [] for policy in policies if policy != "abstain"}
    logical_changes = {policy: [] for policy in residuals}
    seconds = {policy: 0. for policy in residuals}
    if not residuals:
        return {}
    for first in range(0, len(detectors), batch_size):
        observed_batch = detectors[first:first + batch_size]
        shape_key = identity, len(observed_batch)
        if shape_key not in warmed:
            observed, probabilities = atomic_class_probabilities(predecoder.model, action_map, observed_batch)
            for policy in residuals:
                prediction = _apply_policy(action_map, observed, probabilities, policy, policies[policy])
                prediction.residual_detectors.cpu().numpy()
                prediction.logical_correction.cpu().numpy()
            torch.cuda.synchronize(predecoder.device)
            warmed.add(shape_key)
        torch.cuda.synchronize(predecoder.device)
        started = time.perf_counter()
        observed, probabilities = atomic_class_probabilities(predecoder.model, action_map, observed_batch)
        torch.cuda.synchronize(predecoder.device)
        inference_seconds = time.perf_counter() - started
        for policy in residuals:
            started = time.perf_counter()
            prediction = _apply_policy(action_map, observed, probabilities, policy, policies[policy])
            residual = prediction.residual_detectors.cpu().numpy()
            logical = prediction.logical_correction.cpu().numpy()
            torch.cuda.synchronize(predecoder.device)
            seconds[policy] += inference_seconds + time.perf_counter() - started
            residuals[policy].append(residual)
            logical_changes[policy].append(logical)
    return {
        policy: (np.concatenate(residuals[policy]), np.concatenate(logical_changes[policy]), seconds[policy])
        for policy in residuals
    }


def prepare_case(arguments, report, case_index, case, models, warmed, budget):
    """Prepare one shared physical case; publish it only after every model finishes."""
    cohort = report["cohort"]
    policies = report["policies"]
    calls = physical_calls(cohort, case_index)
    sampler = GpuNoiseSampler(case.response, device=models[0].device)
    storage = []
    for checkpoint in report["checkpoints"]:
        arrays = {"original_detectors": [], "original_logical": []}
        for policy in policies:
            arrays["detectors__" + policy] = []
            arrays["logical__" + policy] = []
        storage.append({"arrays": arrays, "seconds": {policy: 0. for policy in policies}})
    for call in calls:
        if budget.expired():
            return None
        batch = sampler.sample(shots=call["shots"], seed=call["seed"])
        detectors = batch.detectors.cpu().numpy()
        logical = batch.logical.cpu().numpy()
        for model_index, predecoder in enumerate(models):
            predictions = predict_policies(
                predecoder, case, detectors, policies,
                batch_size=cohort["inference_batch_size"], warmed=warmed[model_index],
            )
            arrays = storage[model_index]["arrays"]
            arrays["original_detectors"].append(detectors)
            arrays["original_logical"].append(logical)
            for policy in policies:
                residual = detectors
                remaining_logical = logical
                if policy != "abstain":
                    residual, logical_change, seconds = predictions[policy]
                    remaining_logical = logical ^ logical_change
                    storage[model_index]["seconds"][policy] += seconds
                arrays["detectors__" + policy].append(residual)
                arrays["logical__" + policy].append(remaining_logical)
    records = []
    for checkpoint, stored in zip(report["checkpoints"], storage, strict=True):
        arrays = {name: np.concatenate(parts) for name, parts in stored["arrays"].items()}
        prefix = f"{arguments.phase}_{case.physical_case.basis}_phase{case.physical_case.start_phase}"
        directory = arguments.output / checkpoint["name"]
        arrays_path = directory / (prefix + ".npz")
        circuit_path = directory / (prefix + ".stim")
        temporary_path = arrays_path.with_suffix(".partial")
        with temporary_path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary_path.replace(arrays_path)
        circuit_path.write_text(str(case.physical_case.circuit))
        modified = {}
        for policy in policies:
            changed_detectors = np.any(arrays["detectors__" + policy] != arrays["original_detectors"], axis=1)
            changed_logical = np.any(arrays["logical__" + policy] != arrays["original_logical"], axis=1)
            modified[policy] = int(np.count_nonzero(changed_detectors | changed_logical))
        record = {
            "basis": case.physical_case.basis,
            "start_phase": case.physical_case.start_phase,
            "shots": cohort["shots_per_case"],
            "seed": calls[0]["seed"],
            "chunk_size": cohort["chunk_size"],
            "physical_calls": calls,
            "arrays": arrays_path.name,
            "arrays_sha256": file_hash(arrays_path),
            "circuit": circuit_path.name,
            "circuit_sha256": file_hash(circuit_path),
            "policy_predecoder_seconds": stored["seconds"],
            "policy_modified_shots": modified,
        }
        validate_atomic_arrays(case.physical_case.circuit, arrays, record, policies)
        records.append(record)
    return records


def restore_preparation(path, request):
    """Resume complete cases only; incomplete cases repeat the same physical seeds."""
    report = json.loads(path.read_text())
    if report.get("preparation_request") != request:
        raise ValueError("Atomic preparation resume request changed")
    phase = request["phase"]
    counts = {len(checkpoint[phase]) for checkpoint in report["checkpoints"]}
    if len(counts) != 1:
        raise ValueError("Atomic models have different completed case counts")
    completed = counts.pop()
    if not 0 <= completed <= len(MEMORY_CASES):
        raise ValueError("Atomic preparation has an invalid completed case count")
    for checkpoint in report["checkpoints"]:
        for index, case in enumerate(checkpoint[phase]):
            if (case["basis"], case["start_phase"]) != MEMORY_CASES[index]:
                raise ValueError("Atomic prepared case order changed")
            circuit, arrays = read_prepared_case(path.parent, checkpoint, case)
            validate_atomic_arrays(circuit, arrays, case, report["policies"])
    if report["status"] == "prepared":
        validate_atomic_prepared(report, phase)
    return report, completed


def run(arguments):
    if arguments.seconds <= 0:
        raise ValueError("Preparation budget must be positive")
    selection = None
    if arguments.phase == "test":
        if arguments.selection is None or arguments.policies is not None:
            raise ValueError("Final preparation requires a frozen selection and no policy override")
        selection = read_atomic_selection(arguments.selection)
    elif arguments.selection is not None:
        raise ValueError("Validation preparation cannot consume a final selection")
    inference_precision = resolve_atomic_inference_precision(arguments.inference_precision, selection)
    entries = requested_checkpoints(arguments, selection)
    policies = {"abstain": 1.}
    if selection is None:
        for policy in arguments.policies or ("atomic_050", "atomic_090"):
            policies[policy] = ATOMIC_POLICIES[policy]
    else:
        choice = selection["selection"]
        policies[choice["policy"]] = choice["threshold"]
    cohort = {
        "distance": arguments.distance,
        "rounds": arguments.rounds,
        "probability": arguments.probability,
        "seed_base": arguments.seed_base,
        "shots_per_case": arguments.shots_per_case,
        "chunk_size": arguments.chunk_size,
        "inference_batch_size": arguments.inference_batch_size,
        "sample_role": "selection" if arguments.phase == "validation" else "test",
    }
    embeddings = list(dict.fromkeys(entry["embedding"] for entry in entries))
    report_embedding = embeddings[0] if len(embeddings) == 1 else "mixed"
    # The metadata validator also checks dimensions and all per-case call bounds.
    preview = {
        "comparison_schema": ATOMIC_COMPARISON_SCHEMA,
        "training_schema": ATOMIC_TARGET_SCHEMA,
        "embedding": report_embedding,
        "status": "prepared",
        "phase": arguments.phase,
        "cohort": cohort,
        "policies": policies,
        "checkpoints": [],
    }
    if min(arguments.shots_per_case, arguments.chunk_size, arguments.inference_batch_size) < 1:
        raise ValueError("Shot and batch counts must be positive")
    chunk_count = (arguments.shots_per_case + arguments.chunk_size - 1) // arguments.chunk_size
    if chunk_count > 100_000_000:
        raise ValueError("Physical sampling exceeds the reserved case stream")
    for entry in entries:
        cases = []
        for index, (basis, phase) in enumerate(MEMORY_CASES):
            calls = physical_calls(cohort, index)
            cases.append({"basis": basis, "start_phase": phase, "shots": arguments.shots_per_case,
                          "seed": calls[0]["seed"], "chunk_size": arguments.chunk_size,
                          "physical_calls": calls, "circuit_sha256": str(index)})
        preview["checkpoints"].append({"name": entry["name"], arguments.phase: cases})
    validate_atomic_prepared(preview, arguments.phase)
    device = require_cuda_allocation()
    budget = RunBudget(arguments.seconds)
    execution = inference_execution(device, arguments.tf32, inference_precision)
    request = {
        "phase": arguments.phase,
        "cohort": cohort,
        "execution": execution,
        "checkpoints": entries,
        "policies": policies,
        "selection_sha256": file_hash(arguments.selection) if selection else None,
    }
    report = dict(preview)
    report.update({
        "status": "preparing",
        "checkpoints": entries,
        "execution": execution,
        "preparation_request": json.loads(json.dumps(request)),
        "selection_report_sha256": request["selection_sha256"],
        "timing_scope": (
            "Warmed neural stages include detector upload, nine-channel encoding, CNN, "
            "sigmoid, class threshold/effects, residual XOR and detector/logical-frame download. "
            "FP16 includes separate rounded weights and input conversion; sigmoid and correction "
            "effects retain FP32 arithmetic. The execution record declares the selected precision. "
            "Each policy is charged the complete shared CNN cost. Sampling, physical/model setup, "
            "logical-truth scoring, storage and warmup are excluded. Bulk stage times are not feedback latency."
        ),
    })
    if selection is not None:
        final_preview = dict(report, status="prepared", checkpoints=preview["checkpoints"])
        final_preview["checkpoints"][0]["checkpoint_sha256"] = entries[0]["checkpoint_sha256"]
        validate_atomic_final_selection(final_preview, arguments.selection)
    arguments.output.mkdir(parents=True, exist_ok=arguments.resume)
    for entry in entries:
        (arguments.output / entry["name"]).mkdir(exist_ok=arguments.resume)
    report_path = arguments.output / "prepared.json"
    completed = 0
    if arguments.resume and report_path.exists():
        report, completed = restore_preparation(report_path, request)
        if report["status"] == "prepared":
            return 0
    with recorded_attempt(report_path, report), budget.handle_signals():
        cases_by_key = {}
        models = []
        for entry in entries:
            saved = read_atomic_checkpoint(entry["path"], None, "cpu")
            saved_palette = saved.get("template_palette")
            palette_sha = saved_palette.get("sha256") if saved_palette is not None else None
            key = (entry["embedding"], palette_sha)
            if key not in cases_by_key:
                if saved_palette is not None:
                    template_slot, slot_count = deserialize_template_slot_map(saved_palette)
                    cases_by_key[key] = build_atomic_training_cases(
                        arguments.distance, arguments.rounds, arguments.probability,
                        embedding=entry["embedding"],
                        template_slot_map=template_slot,
                        output_slots=slot_count,
                    )
                else:
                    cases_by_key[key] = build_atomic_training_cases(
                        arguments.distance, arguments.rounds, arguments.probability,
                        embedding=entry["embedding"],
                    )
            model = AtomicPredecoder.from_checkpoint(
                entry["path"], device, cases=cases_by_key[key],
                inference_precision=inference_precision,
            )
            models.append(model)
        cases = next(iter(cases_by_key.values()))
        configure_precision(tf32=arguments.tf32)
        warmed = [set() for entry in entries]
        for index, case in enumerate(cases):
            if index < completed:
                continue
            records = prepare_case(arguments, report, index, case, models, warmed, budget)
            if records is None:
                report["status"] = "checkpointed"
                return 75
            for entry, record in zip(report["checkpoints"], records, strict=True):
                entry[arguments.phase].append(record)
            write_report(report_path, report)
            print(f"Prepared atomic {arguments.phase} case {index}", flush=True)
        report["environment"] = environment_record(device)
        report["status"] = "prepared"
        validate_atomic_prepared(report, arguments.phase)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Unique name=path.pt entries")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--distance", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--probability", type=float, required=True)
    parser.add_argument("--seed-base", type=int, required=True, help="Base of a reserved nonoverlapping six-billion-seed range")
    parser.add_argument("--shots-per-case", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--inference-batch-size", type=int, default=64)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--inference-precision", choices=NATIVE_INFERENCE_PRECISIONS,
                        help="Validation defaults to fp32; final preparation inherits its frozen choice")
    parser.add_argument("--policies", nargs="+", choices=tuple(ATOMIC_POLICIES))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=2400.)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
