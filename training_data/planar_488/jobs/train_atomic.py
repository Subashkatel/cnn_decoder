"""Train complete physical fault classes from bundled source on an allocated GPU."""

import argparse
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from training_data.budget import RunBudget
from training_data.planar_488.atomic_identity import case_fingerprints
from training_data.planar_488.atomic_inference import read_atomic_checkpoint
from training_data.planar_488.atomic_initialization import initialize_atomic_weights
from training_data.planar_488.atomic_layout import (
    ATOMIC_COLORED_EMBEDDING,
    ATOMIC_EMBEDDING,
    ATOMIC_EMBEDDINGS,
    UNIVERSAL_PALETTE_DISTANCES,
    UNIVERSAL_PALETTE_ROUNDS,
    deserialize_template_slot_map,
)
from training_data.planar_488.atomic_model import ATOMIC_MODEL_PROFILES, atomic_binary_loss
from training_data.planar_488.atomic_model import build_atomic_predecoder, output_slot_priors
from training_data.planar_488.atomic_sampling import (
    build_atomic_training_cases,
    build_universal_template_palette,
)
from training_data.planar_488.gpu_atomic_sampling import GpuAtomicSampler
from training_data.planar_488.jobs.atomic_configuration import AtomicTrainingConfiguration
from training_data.planar_488.jobs.atomic_configuration import atomic_checkpoint_format
from training_data.planar_488.jobs.atomic_configuration import record_atomic_configuration
from training_data.planar_488.jobs.runtime import (
    STOPPED_EARLY_EXIT_CODE,
    configure_precision,
    environment_record,
    require_cuda_allocation,
)
from training_data.planar_488.learning import load_checkpoint, require_finite, save_checkpoint, validate_checkpoint
from training_data.planar_488.native_corrections import (
    DETERMINISTIC_RECORD_PLACEMENT,
    LEGACY_RECORD_PLACEMENT,
)
from training_data.planar_488.optimization import build_optimizer, learning_rate_for_step
from training_data.planar_488.optimization import set_learning_rate, update_averaged_model
from training_data.reports import file_hash, recorded_attempt, write_report


EMBEDDING_ALIASES = {
    "local_rank": ATOMIC_EMBEDDING,
    "colored": ATOMIC_COLORED_EMBEDDING,
}


@dataclass
class AtomicTrainingSession:
    """One optimizer, fixed loss-validation histories and exact continuation state."""

    configuration: AtomicTrainingConfiguration
    recorded_configuration: dict
    samplers: list
    validation_batches: list
    model: torch.nn.Module
    averaged_model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    output: Path
    report: dict
    completed_steps: int


def prepare_session(configuration, output, device, resume=None, *, initialize_from=None):
    """Compile physics once, initialize fresh weights or restore a strict checkpoint."""
    if resume is None and output.exists():
        raise FileExistsError(output)
    if resume is not None and initialize_from is not None:
        raise ValueError("Resume and weight initialization are separate operations")
    needs_initial_weights = resume is None and configuration.initial_checkpoint_sha256 is not None
    if needs_initial_weights != (initialize_from is not None):
        raise ValueError("A new initialized run must provide its recorded initial checkpoint")
    started = time.monotonic()
    checkpoint_format = atomic_checkpoint_format(configuration.embedding)
    if resume is not None:
        prev_report = json.loads((output / "report.json").read_text())
        record_placement = prev_report["configuration"].get("record_placement", LEGACY_RECORD_PLACEMENT)
    elif initialize_from is not None:
        src_ckpt = read_atomic_checkpoint(initialize_from, None, "cpu")
        record_placement = src_ckpt["configuration"].get("record_placement", LEGACY_RECORD_PLACEMENT)
    else:
        record_placement = DETERMINISTIC_RECORD_PLACEMENT
    cases = build_atomic_training_cases(
        configuration.distance, configuration.rounds, configuration.training_probability,
        embedding=configuration.embedding,
        record_placement=record_placement,
    )
    recorded = record_atomic_configuration(configuration)
    if record_placement != LEGACY_RECORD_PLACEMENT or (resume is not None and "record_placement" in prev_report["configuration"]):
        recorded["record_placement"] = record_placement
    recorded["atomic_cases"] = case_fingerprints(cases)
    priors = output_slot_priors(cases)
    samplers = [GpuAtomicSampler(case, device) for case in cases]
    validation_batches = []
    for case_index, sampler in enumerate(samplers):
        seed = configuration.sample_seed("loss_validation", case_index=case_index)
        batch = sampler.sample(shots=configuration.loss_validation_shots, seed=seed)
        validation_batches.append(batch)
    torch.manual_seed(configuration.sample_seed("torch"))
    model = build_atomic_predecoder(
        configuration.distance, configuration.rounds, cases[0].output_slots, priors,
        model_profile=configuration.model_profile,
    )
    initialization = {"mode": "fresh random features and exact physical output priors"}
    if initialize_from is not None:
        initialization = initialize_atomic_weights(
            model, initialize_from, configuration.initial_checkpoint_sha256, recorded["atomic_cases"],
        )
    model = model.to(device)
    averaged = copy.deepcopy(model).requires_grad_(False)
    optimizer = build_optimizer(model, configuration)
    if resume is None:
        output.mkdir(parents=True, exist_ok=False)
        completed = 0
        report = {
            "status": "initializing", "configuration": recorded,
            "training_schema": checkpoint_format.training_schema,
            "embedding": checkpoint_format.embedding,
            "initialization": initialization,
            "history": [], "completed_steps": 0, "training_histories": 0,
            "head_priors": priors.tolist(),
        }
    else:
        report = json.loads((output / "report.json").read_text())
        if report["configuration"] != recorded:
            raise ValueError("Resume changes the recorded physics or training settings")
        completed = load_checkpoint(
            resume, model, optimizer, recorded, device, inference_model=averaged,
            checkpoint_format=checkpoint_format,
        )
        if completed < report["completed_steps"]:
            raise ValueError("Resume must continue the latest recorded checkpoint")
        report["history"] = [entry for entry in report["history"] if entry["step"] <= completed]
    report["environment"] = environment_record(device)
    report["physical_response_storage"] = []
    for sampler in samplers:
        storage = sampler.physical_sampler.response_storage_record()
        report["physical_response_storage"].append(storage)
    report["setup_seconds"] = time.monotonic() - started
    return AtomicTrainingSession(
        configuration=configuration, recorded_configuration=recorded, samplers=samplers,
        validation_batches=validation_batches, model=model, averaged_model=averaged,
        optimizer=optimizer, output=output, report=report, completed_steps=completed,
    )


@torch.no_grad()
def validation_metrics(session):
    """Score fixed loss-validation histories; this does not measure logical accuracy."""
    session.averaged_model.eval()
    cases = []
    for sampler, batch in zip(session.samplers, session.validation_batches):
        loss = atomic_binary_loss(
            session.averaged_model, sampler, batch, bf16=session.configuration.bf16,
        )
        require_finite(loss, "atomic validation loss")
        cases.append(float(loss.item()))
    return {
        "loss": sum(cases) / len(cases), "case_losses": cases,
        "scope": "Fixed training-noise loss validation, not logical decoding performance.",
    }


def update_model(session, sampler, batch):
    """Update features and complete-class heads, then the inference moving average."""
    session.model.train()
    session.optimizer.zero_grad(set_to_none=True)
    loss = atomic_binary_loss(
        session.model, sampler, batch, bf16=session.configuration.bf16,
    )
    require_finite(loss, "atomic training loss")
    loss.backward()
    parameters = session.model.parameters()
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=session.configuration.gradient_clip)
    require_finite(norm, "atomic training gradient")
    session.optimizer.step()
    update_averaged_model(session.averaged_model, session.model, session.configuration.ema_decay)
    return float(loss.item())


def publish_checkpoint(session):
    """Atomically save weights, optimizer, RNG, EMA and matching progress counters."""
    path = session.output / "latest.pt"
    checkpoint_format = atomic_checkpoint_format(session.configuration.embedding)
    save_checkpoint(
        path, session.model, session.optimizer, session.completed_steps,
        session.recorded_configuration, inference_model=session.averaged_model,
        checkpoint_format=checkpoint_format,
    )
    report = session.report
    report["completed_steps"] = session.completed_steps
    report["training_histories"] = session.completed_steps * session.configuration.batch_size
    report["latest_checkpoint"] = {
        "file": path.name, "sha256": file_hash(path), "step": session.completed_steps,
    }
    write_report(session.output / "report.json", report)


def run_training(session, budget, validation_interval, checkpoint_interval):
    """Generate each batch on CUDA and resume by the saved global sampling step."""
    if session.completed_steps == 0:
        session.report["history"].append({"step": 0, "validation": validation_metrics(session)})
        publish_checkpoint(session)
    session.report["status"] = "training"
    losses = []
    configuration = session.configuration
    while session.completed_steps < configuration.steps:
        if budget.expired():
            session.report["status"] = "checkpointed"
            publish_checkpoint(session)
            return 75
        step = session.completed_steps
        sampler = session.samplers[step % len(session.samplers)]
        seed = configuration.sample_seed("training", offset=step)
        batch = sampler.sample(shots=configuration.batch_size, seed=seed)
        rate = learning_rate_for_step(configuration, step + 1)
        set_learning_rate(session.optimizer, rate)
        loss = update_model(session, sampler, batch)
        losses.append(loss)
        session.completed_steps += 1
        completed = session.completed_steps
        if completed % validation_interval == 0 or completed == configuration.steps:
            entry = {
                "step": completed, "training_loss": sum(losses) / len(losses),
                "validation": validation_metrics(session), "learning_rate": rate,
            }
            session.report["history"].append(entry)
            losses.clear()
            print(json.dumps(entry), flush=True)
        if completed % checkpoint_interval == 0:
            publish_checkpoint(session)
    session.report["status"] = "completed"
    publish_checkpoint(session)
    return 0


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--distance", type=int, default=7)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--probability", type=float, default=.003)
    parser.add_argument(
        "--distances", type=int, nargs="+", default=None,
        help="Train one universal-palette model across multiple distances (e.g. 7 11 15)",
    )
    parser.add_argument(
        "--distance-weights", type=float, nargs="+", default=None,
        help="Sampling weights matching --distances (defaults to uniform)",
    )
    parser.add_argument(
        "--probabilities", type=float, nargs="+", default=None,
        help="Train across a multi-p noise mixture (e.g. 0.001 0.002 0.003 0.004)",
    )
    parser.add_argument(
        "--probability-weights", type=float, nargs="+", default=None,
        help="Sampling weights matching --probabilities (defaults to uniform)",
    )
    parser.add_argument(
        "--palette", type=Path, default=None,
        help="Optional cached universal template palette JSON (built automatically if absent)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--ema-decay", type=float, default=.999)
    parser.add_argument(
        "--seed-base", type=int, default=202611250000,
        help="Start of a six-billion-seed namespace; independent run ranges must not overlap",
    )
    parser.add_argument("--loss-validation-shots", type=int, default=64)
    parser.add_argument("--embedding", choices=(*EMBEDDING_ALIASES, *ATOMIC_EMBEDDINGS), default=ATOMIC_EMBEDDING)
    parser.add_argument("--model-profile", choices=ATOMIC_MODEL_PROFILES, default="wide_context")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seconds", type=float, default=2300)
    parser.add_argument("--validation-interval", type=int, default=256)
    parser.add_argument("--checkpoint-interval", type=int, default=1024)
    return parser


def parse_arguments(arguments=None):
    """Resume inherits saved settings; explicit conflicting options fail strict loading."""
    parser = argument_parser()
    preliminary = parser.parse_args(arguments)
    if preliminary.resume is not None and preliminary.initialize_from is not None:
        parser.error("Use --resume to continue or --initialize-from to start a new run")
    if preliminary.resume is not None:
        saved = read_atomic_checkpoint(preliminary.resume, None, "cpu")
        settings = dict(saved["configuration"])
        settings.pop("atomic_cases", None)
        settings.pop("template_palette_sha256", None)
        if "training_probabilities" in settings:
            settings["probabilities"] = settings.pop("training_probabilities")
        settings.setdefault("embedding", saved["embedding"])
        parser.set_defaults(**settings)
    parsed = parser.parse_args(arguments)
    parsed.embedding = EMBEDDING_ALIASES.get(parsed.embedding, parsed.embedding)
    if parsed.distances is not None or parsed.probabilities is not None:
        parsed.embedding = ATOMIC_COLORED_EMBEDDING
        if parsed.distances is not None:
            parsed.distance = max(parsed.distances)
            parsed.rounds = parsed.distance
        if parsed.probabilities is not None:
            parsed.probability = float(parsed.probabilities[0])
    if parsed.rounds is None:
        parsed.rounds = parsed.distance
    if not math.isfinite(parsed.seconds) or parsed.seconds <= 0:
        parser.error("Runtime budget must be finite and positive")
    if parsed.validation_interval < 1 or parsed.checkpoint_interval < 1:
        parser.error("Reporting and checkpoint intervals must be positive")
    settings = {}
    for name in AtomicTrainingConfiguration.__dataclass_fields__:
        if hasattr(parsed, name):
            settings[name] = getattr(parsed, name)
    settings["training_probability"] = parsed.probability
    if parsed.initialize_from is not None:
        settings["initial_checkpoint_sha256"] = file_hash(parsed.initialize_from)
    configuration = AtomicTrainingConfiguration(**settings)
    return parsed, configuration


def _run_universal_training(arguments, configuration, device, budget):
    """Train ONE universal-palette multi-distance / multi-p model with exact resume."""
    started = time.monotonic()
    distances = tuple(int(d) for d in (arguments.distances or [configuration.distance]))
    probabilities = tuple(float(p) for p in (arguments.probabilities or [configuration.training_probability]))
    d_weights = np.asarray(arguments.distance_weights or [1.0] * len(distances), dtype=np.float64)
    p_weights = np.asarray(arguments.probability_weights or [1.0] * len(probabilities), dtype=np.float64)
    if len(d_weights) != len(distances) or len(p_weights) != len(probabilities):
        raise ValueError("Weight vectors must match --distances and --probabilities lengths")
    d_weights = d_weights / d_weights.sum()
    p_weights = p_weights / p_weights.sum()

    if arguments.resume is not None:
        saved = torch.load(arguments.resume, map_location="cpu", weights_only=True)
        payload = saved["template_palette"]
        tmap, slot_count = deserialize_template_slot_map(payload)
        record_placement = saved["configuration"].get("record_placement", LEGACY_RECORD_PLACEMENT)
    elif arguments.initialize_from is not None:
        init_ckpt = torch.load(arguments.initialize_from, map_location="cpu", weights_only=True)
        payload = init_ckpt["template_palette"]
        tmap, slot_count = deserialize_template_slot_map(payload)
        record_placement = init_ckpt["configuration"].get("record_placement", LEGACY_RECORD_PLACEMENT)
    elif arguments.palette is not None and arguments.palette.exists():
        payload = json.loads(arguments.palette.read_text())
        tmap, slot_count = deserialize_template_slot_map(payload)
        record_placement = DETERMINISTIC_RECORD_PLACEMENT
    else:
        palette_dists = tuple(sorted(set(UNIVERSAL_PALETTE_DISTANCES) | set(distances)))
        tmap, slot_count, payload = build_universal_template_palette(
            palette_dists, rounds=UNIVERSAL_PALETTE_ROUNDS, probability=0.001,
        )
        record_placement = DETERMINISTIC_RECORD_PLACEMENT
        if arguments.palette is not None:
            arguments.palette.parent.mkdir(parents=True, exist_ok=True)
            arguments.palette.write_text(json.dumps(payload))

    samplers_by_dp: dict[tuple[int, float], list[GpuAtomicSampler]] = {}
    val_batches_by_dp: dict[tuple[int, float], list] = {}
    all_cases = []
    for d in distances:
        for pi, p_val in enumerate(probabilities):
            cases = build_atomic_training_cases(
                d, d, p_val,
                embedding=ATOMIC_COLORED_EMBEDDING,
                template_slot_map=tmap,
                output_slots=slot_count,
                record_placement=record_placement,
            )
            all_cases.extend(cases)
            samplers = [GpuAtomicSampler(c, device) for c in cases]
            samplers_by_dp[(d, p_val)] = samplers
            vbatches = []
            for ci, sampler in enumerate(samplers):
                vseed = configuration.seed_base + 1_000_000_000 + d * 100_000 + pi * 10_000 + ci
                vbatches.append(sampler.sample(shots=configuration.loss_validation_shots, seed=vseed))
            val_batches_by_dp[(d, p_val)] = vbatches

    priors = output_slot_priors(all_cases, allow_empty_slots=True)
    recorded = record_atomic_configuration(configuration)
    recorded["template_palette_sha256"] = payload["sha256"]
    recorded["record_placement"] = record_placement
    recorded["distances"] = list(distances)
    recorded["distance_weights"] = [round(float(x), 6) for x in d_weights]
    recorded["training_probabilities"] = list(probabilities)
    recorded["probability_weights"] = [round(float(x), 6) for x in p_weights]
    checkpoint_format = atomic_checkpoint_format(ATOMIC_COLORED_EMBEDDING)

    torch.manual_seed(configuration.seed_base + 5_000_000_000)
    model = build_atomic_predecoder(
        configuration.distance, configuration.rounds, slot_count, priors,
        model_profile=configuration.model_profile,
    )
    if arguments.initialize_from is not None:
        init_state = init_ckpt.get("inference_model") or init_ckpt["model"]
        model.load_state_dict(init_state, strict=True)
    model = model.to(device=device, memory_format=torch.channels_last_3d)
    averaged = copy.deepcopy(model).requires_grad_(False)
    optimizer = build_optimizer(model, configuration)

    if arguments.resume is None:
        arguments.output.mkdir(parents=True, exist_ok=True)
        completed = 0
        best_val = float("inf")
        history = []
    else:
        validate_checkpoint(saved, recorded, checkpoint_format=checkpoint_format)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for opt_state in optimizer.state.values():
            for key, val in opt_state.items():
                if isinstance(val, torch.Tensor):
                    opt_state[key] = val.to(device)
        averaged.load_state_dict(saved["inference_model"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if "cuda_rng" in saved and device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), device)
        completed = int(saved["step"])
        rep_path = arguments.output / "report.json"
        if rep_path.exists():
            prev = json.loads(rep_path.read_text())
            history = [e for e in prev.get("history", []) if e["step"] <= completed]
            best_val = float(prev.get("best_val_loss", float("inf")))
        else:
            history = []
            best_val = float("inf")

    if arguments.compile:
        torch._dynamo.config.cache_size_limit = 32
        train_fn = torch.compile(model)
    else:
        train_fn = model

    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"Universal training | profile={configuration.model_profile} ({param_count:,} params) | "
        f"d={distances} | p={probabilities} | steps={completed}/{configuration.steps} | "
        f"setup={time.monotonic() - started:.1f}s",
        flush=True,
    )

    sched_rng = np.random.default_rng(configuration.seed_base + 777)
    for _ in range(completed):
        _ = sched_rng.choice(len(distances), p=d_weights)
        _ = sched_rng.choice(len(probabilities), p=p_weights)
        _ = sched_rng.integers(0, 4)

    @torch.no_grad()
    def eval_val():
        averaged.eval()
        by_dp = {}
        vals = []
        for d in distances:
            for p_val in probabilities:
                losses = []
                for sampler, batch in zip(samplers_by_dp[(d, p_val)], val_batches_by_dp[(d, p_val)]):
                    x_cl = batch.inputs.to(memory_format=torch.channels_last_3d)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=configuration.bf16):
                        dense = averaged(x_cl)
                    vlogits = sampler.read_logits(dense).float()
                    loss_val = float(F.binary_cross_entropy_with_logits(vlogits, batch.labels.float()).item())
                    losses.append(loss_val)
                mean_dp = sum(losses) / len(losses)
                by_dp[f"d{d}_p{p_val:g}"] = round(mean_dp, 6)
                vals.append(mean_dp)
        return sum(vals) / len(vals), by_dp

    def write_state(status: str, save_best: bool = False):
        latest_path = arguments.output / "latest.pt"
        save_checkpoint(
            latest_path, model, optimizer, completed, recorded,
            inference_model=averaged, checkpoint_format=checkpoint_format,
            template_palette=payload,
        )
        if save_best:
            save_checkpoint(
                arguments.output / "best.pt", model, optimizer, completed, recorded,
                inference_model=averaged, checkpoint_format=checkpoint_format,
                template_palette=payload,
            )
        report = {
            "status": status,
            "training_schema": checkpoint_format.training_schema,
            "embedding": checkpoint_format.embedding,
            "configuration": recorded,
            "params": param_count,
            "slot_count": slot_count,
            "completed_steps": completed,
            "training_histories": completed * configuration.batch_size,
            "best_val_loss": best_val,
            "environment": environment_record(device),
            "history": history,
        }
        write_report(arguments.output / "report.json", report)

    if completed == 0:
        mean_v, by_dp = eval_val()
        best_val = mean_v
        history.append({"step": 0, "mean_val_loss": round(mean_v, 6), "val_losses": by_dp})
        print(f"Step 0 | mean_val={mean_v:.6f} | {by_dp}", flush=True)
        write_state("training", save_best=True)

    train_start = time.monotonic()
    start_step = completed
    exit_code = 0
    for step in range(completed + 1, configuration.steps + 1):
        if budget.expired():
            write_state("checkpointed")
            exit_code = STOPPED_EARLY_EXIT_CODE
            break
        rate = learning_rate_for_step(configuration, step)
        set_learning_rate(optimizer, rate)
        di = int(sched_rng.choice(len(distances), p=d_weights))
        pi = int(sched_rng.choice(len(probabilities), p=p_weights))
        ci = int(sched_rng.integers(0, 4))
        sampler = samplers_by_dp[(distances[di], probabilities[pi])][ci]
        batch = sampler.sample(shots=configuration.batch_size, seed=configuration.seed_base + step)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        x_cl = batch.inputs.to(memory_format=torch.channels_last_3d)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=configuration.bf16):
            dense = train_fn(x_cl)
        vlogits = sampler.read_logits(dense).float()
        loss = F.binary_cross_entropy_with_logits(vlogits, batch.labels.float())
        require_finite(loss, "universal atomic training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=configuration.gradient_clip)
        require_finite(norm, "universal atomic training gradient")
        optimizer.step()
        update_averaged_model(averaged, model, configuration.ema_decay)
        completed = step

        if step % arguments.validation_interval == 0 or step == configuration.steps:
            mean_v, by_dp = eval_val()
            dt = time.monotonic() - train_start
            sps = (step - start_step) / max(dt, 1e-6)
            is_best = mean_v < best_val
            if is_best:
                best_val = mean_v
            entry = {
                "step": step,
                "mean_val_loss": round(mean_v, 6),
                "val_losses": by_dp,
                "learning_rate": rate,
                "steps_per_s": round(sps, 2),
                "elapsed_s": round(dt, 1),
            }
            history.append(entry)
            print(
                f"Step {step:6d}/{configuration.steps} | {sps:5.2f} st/s | lr={rate:.2e} | "
                f"mean_val={mean_v:.6f}{'*' if is_best else ''}",
                flush=True,
            )
            if is_best:
                write_state("training", save_best=True)
        if step % arguments.checkpoint_interval == 0 and not (
            (step % arguments.validation_interval == 0 or step == configuration.steps) and is_best
        ):
            write_state("training")

    if exit_code == 0:
        write_state("completed")
    print(json.dumps({
        "status": "completed" if exit_code == 0 else "checkpointed",
        "completed_steps": completed,
        "training_histories": completed * configuration.batch_size,
        "best_val_loss": best_val,
    }), flush=True)
    return exit_code


def main():
    arguments, configuration = parse_arguments()
    device = require_cuda_allocation()
    configure_precision(tf32=configuration.tf32)
    budget = RunBudget(arguments.seconds)
    if arguments.distances is not None or arguments.probabilities is not None:
        with budget.handle_signals():
            exit_code = _run_universal_training(arguments, configuration, device, budget)
        raise SystemExit(exit_code)
    session = prepare_session(
        configuration, arguments.output, device, arguments.resume,
        initialize_from=arguments.initialize_from,
    )
    report_path = session.output / "report.json"
    with recorded_attempt(report_path, session.report), budget.handle_signals():
        exit_code = run_training(
            session, budget, arguments.validation_interval, arguments.checkpoint_interval,
        )
    print(json.dumps({"status": session.report["status"],
                      "completed_steps": session.completed_steps,
                      "training_histories": session.report["training_histories"]}), flush=True)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
