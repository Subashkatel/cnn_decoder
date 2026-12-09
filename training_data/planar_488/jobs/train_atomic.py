"""Train complete physical fault classes from bundled source on an allocated GPU."""

import argparse
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import torch

from training_data.budget import RunBudget
from training_data.planar_488.atomic_identity import case_fingerprints
from training_data.planar_488.atomic_inference import read_atomic_checkpoint
from training_data.planar_488.atomic_initialization import initialize_atomic_weights
from training_data.planar_488.atomic_layout import ATOMIC_COLORED_EMBEDDING, ATOMIC_EMBEDDING
from training_data.planar_488.atomic_layout import ATOMIC_EMBEDDINGS
from training_data.planar_488.atomic_model import ATOMIC_MODEL_PROFILES, atomic_binary_loss
from training_data.planar_488.atomic_model import build_atomic_predecoder, output_slot_priors
from training_data.planar_488.atomic_sampling import build_atomic_training_cases
from training_data.planar_488.gpu_atomic_sampling import GpuAtomicSampler
from training_data.planar_488.jobs.atomic_configuration import AtomicTrainingConfiguration
from training_data.planar_488.jobs.atomic_configuration import atomic_checkpoint_format
from training_data.planar_488.jobs.atomic_configuration import record_atomic_configuration
from training_data.planar_488.jobs.runtime import configure_precision, environment_record
from training_data.planar_488.jobs.runtime import require_cuda_allocation
from training_data.planar_488.learning import load_checkpoint, require_finite, save_checkpoint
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
    cases = build_atomic_training_cases(
        configuration.distance, configuration.rounds, configuration.training_probability,
        embedding=configuration.embedding,
    )
    recorded = record_atomic_configuration(configuration)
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
        settings.pop("atomic_cases")
        settings.setdefault("embedding", saved["embedding"])
        parser.set_defaults(**settings)
    parsed = parser.parse_args(arguments)
    parsed.embedding = EMBEDDING_ALIASES.get(parsed.embedding, parsed.embedding)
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


def main():
    arguments, configuration = parse_arguments()
    device = require_cuda_allocation()
    configure_precision(tf32=configuration.tf32)
    budget = RunBudget(arguments.seconds)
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
