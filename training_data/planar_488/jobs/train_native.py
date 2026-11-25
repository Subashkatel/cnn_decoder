"""Train versioned native correction targets on CUDA with resumable checkpoints."""

import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from training_data.planar_488.gpu_native_sampling import GpuNativeSampler
from training_data.planar_488.jobs.native_configuration import CASES, discover_native_configuration
from training_data.planar_488.jobs.native_configuration import NativeTrainingConfiguration
from training_data.planar_488.jobs.native_configuration import native_checkpoint_format, record_native_configuration
from training_data.budget import RunBudget
from training_data.planar_488.jobs.runtime import STOPPED_EARLY_EXIT_CODE
from training_data.planar_488.jobs.runtime import compare_backends, configure_precision
from training_data.planar_488.jobs.runtime import environment_record, require_cuda_allocation
from training_data.planar_488.learning import load_checkpoint
from training_data.planar_488.learning import save_checkpoint, train_one_step
from training_data.planar_488.model import MODEL_PROFILES, build_predecoder
from training_data.planar_488.model import initialize_output_bias, masked_binary_loss
from training_data.planar_488.native_sampling import build_native_training_case
from training_data.planar_488.native_setup_cache import NativeSetupCache
from training_data.planar_488.native_protocol import NATIVE_TARGET_SCHEMAS
from training_data.planar_488.optimization import build_optimizer, learning_rate_for_step
from training_data.planar_488.optimization import set_learning_rate, update_averaged_model
from training_data.reports import file_hash, recorded_attempt, write_report


@dataclass
class NativeLearningSession:
    """One model and its optimizer, fixed loss-validation samples, and saved progress."""

    configuration: NativeTrainingConfiguration
    output: Path
    device: torch.device
    samplers: list
    validation_batches: list
    model: torch.nn.Module
    averaged_model: torch.nn.Module | None
    optimizer: torch.optim.Optimizer
    report: dict

    @property
    def inference_model(self):
        if self.averaged_model is not None:
            return self.averaged_model
        return self.model


def build_samplers(configuration, probability, device, *, setup_cache=None):
    """Build or load deterministic setup once per basis and starting phase."""
    build_case = build_native_training_case
    if setup_cache is not None:
        build_case = setup_cache.build_case
    samplers = []
    for basis, phase in CASES:
        case = build_case(
            configuration.distance, configuration.rounds, basis, phase, probability,
            target_protocol=configuration.target_protocol,
        )
        samplers.append(GpuNativeSampler(case, device=device))
    return samplers


def verify_sampler(sampler, seed):
    """Check CPU/GPU encoding and source-channel residuals through the inference mask."""
    batch = sampler.sample(shots=16, seed=seed)
    codes = batch.source_codes.cpu().numpy()
    expected = sampler.case.encode_codes(codes)
    np.testing.assert_array_equal(batch.inputs.cpu().numpy(), expected.inputs)
    np.testing.assert_array_equal(batch.labels.cpu().numpy(), expected.labels)
    np.testing.assert_array_equal(batch.logical.cpu().numpy(), expected.logical)
    detector_effect, logical_effect = sampler.correction_effect(batch.labels)
    remaining_codes = sampler.case.targets.remaining_codes(codes)
    remaining = sampler.case.response.evaluate_codes(remaining_codes)
    residual = batch.detectors.cpu().numpy() ^ detector_effect.cpu().numpy()
    residual_logical = batch.logical.cpu().numpy() ^ logical_effect.cpu().numpy()
    np.testing.assert_array_equal(residual, remaining.detectors)
    np.testing.assert_array_equal(residual_logical, remaining.logical)


def training_priors(samplers, configuration):
    """Estimate output prevalence using training noise and separate calibration seeds."""
    positives = np.ones(4, dtype=np.float64)
    totals = np.full(4, 2., dtype=np.float64)
    for case_index, sampler in enumerate(samplers):
        seed = configuration.sample_seed("calibration", case_index=case_index)
        batch = sampler.sample(shots=256, seed=seed)
        for channel in range(4):
            valid = batch.labels[:, channel, batch.target_mask[channel]]
            positives[channel] += valid.sum().item()
            totals[channel] += valid.numel()
    return positives / totals


def prepare_session(configuration, output, device, report, resume, *, setup_cache=None):
    cache = None
    if setup_cache is not None:
        cache = NativeSetupCache(setup_cache)
    samplers = build_samplers(configuration, configuration.training_probability, device, setup_cache=cache)
    validation_samplers = build_samplers(configuration, configuration.probability, device, setup_cache=cache)
    if cache is not None:
        report["setup_cache"] = {"directory": str(cache.directory.resolve()), "cases": cache.records}
    report["physical_response_storage"] = {
        "training": [sampler.physical_sampler.response_storage_record() for sampler in samplers],
        "validation": [sampler.physical_sampler.response_storage_record()
                       for sampler in validation_samplers],
    }
    validation_batches = []
    for case_index, sampler in enumerate(validation_samplers):
        seed = configuration.sample_seed("loss_validation", case_index=case_index)
        verify_sampler(sampler, seed)
        validation_batches.append(sampler.sample(shots=256, seed=seed))
    priors = training_priors(samplers, configuration)
    torch.manual_seed(configuration.sample_seed("torch"))
    model = build_predecoder(
        configuration.distance, configuration.rounds, configuration.model_profile,
        input_channels=9,
    )
    initialize_output_bias(model, priors)
    check_batch = validation_samplers[0].sample(
        shots=2, seed=configuration.sample_seed("loss_validation"),
    )
    gpu_check_model = copy.deepcopy(model).to(device)
    report["backend_comparison"] = compare_backends(model, gpu_check_model, check_batch, device)
    del gpu_check_model
    model.zero_grad(set_to_none=True)
    model = model.to(device)
    averaged_model = None
    if configuration.ema_decay > 0:
        averaged_model = copy.deepcopy(model)
        averaged_model.requires_grad_(False)
    optimizer = build_optimizer(model, configuration)
    report["head_priors"] = priors.tolist()
    report["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    report["completed_steps"] = 0
    if resume is not None:
        recorded = record_native_configuration(configuration)
        checkpoint_format = native_checkpoint_format(configuration)
        report["completed_steps"] = load_checkpoint(
            resume, model, optimizer, recorded, device,
            inference_model=averaged_model, checkpoint_format=checkpoint_format,
        )
        restored_step = report["completed_steps"]
        report["history"] = [entry for entry in report["history"] if entry["step"] <= restored_step]
        report["checkpoints"] = [entry for entry in report["checkpoints"] if entry["step"] <= restored_step]
        report["resumed_checkpoint"] = {"path": str(resume), "sha256": file_hash(resume), "step": restored_step}
    report["training_shots"] = report["completed_steps"] * configuration.batch_size
    return NativeLearningSession(
        configuration=configuration, output=output, device=device,
        samplers=samplers, validation_batches=validation_batches,
        model=model, averaged_model=averaged_model, optimizer=optimizer, report=report,
    )


@torch.no_grad()
def validation_loss(session):
    """Monitor held-out label prediction; decoding policy selection happens separately."""
    model = session.inference_model
    model.eval()
    losses = []
    for batch in session.validation_batches:
        logits = model(batch.inputs)
        loss = masked_binary_loss(logits, batch.labels, batch.target_mask)
        losses.append(loss.item())
    return float(np.mean(losses))


def publish_checkpoint(session, step, filename):
    """Share the checkpoint implementation with the older pipeline, using explicit semantics."""
    path = session.output / filename
    configuration = session.configuration
    recorded = record_native_configuration(configuration)
    checkpoint_format = native_checkpoint_format(configuration)
    save_checkpoint(
        path, session.model, session.optimizer, step, recorded,
        inference_model=session.averaged_model, checkpoint_format=checkpoint_format,
    )
    return {"name": path.stem, "file": filename, "step": step, "sha256": file_hash(path)}


def publish_progress(session, step, training_loss, *, snapshot):
    """Publish label loss and cumulative training histories with the saved step."""
    held_out_loss = validation_loss(session)
    session.report["history"].append({
        "step": step, "training_loss": training_loss, "validation_loss": held_out_loss,
    })
    session.report["completed_steps"] = step
    session.report["training_shots"] = step * session.configuration.batch_size
    session.report["latest_checkpoint"] = publish_checkpoint(session, step, "latest.pt")
    if snapshot:
        filename = f"step_{step:09d}.pt"
        checkpoint = publish_checkpoint(session, step, filename)
        existing = [entry for entry in session.report["checkpoints"] if entry["step"] != step]
        session.report["checkpoints"] = existing + [checkpoint]
    write_report(session.output / "report.json", session.report)
    print(json.dumps({"step": step, "training_loss": training_loss,
                      "validation_loss": held_out_loss}), flush=True)


def fit(session, budget, validation_interval, checkpoint_interval):
    configuration = session.configuration
    starting_step = session.report["completed_steps"]
    last_step = starting_step
    last_published = starting_step
    training_loss = None
    started = time.monotonic()
    for step in range(starting_step + 1, configuration.steps + 1):
        if budget.expired():
            break
        sampler = session.samplers[(step - 1) % len(CASES)]
        seed = configuration.sample_seed("training", offset=step)
        batch = sampler.sample(shots=configuration.batch_size, seed=seed)
        rate = learning_rate_for_step(configuration, step)
        set_learning_rate(session.optimizer, rate)
        training_loss = train_one_step(
            session.model, session.optimizer, batch, session.device,
            gradient_clip=configuration.gradient_clip,
        )
        if session.averaged_model is not None:
            update_averaged_model(session.averaged_model, session.model, configuration.ema_decay)
        last_step = step
        snapshot = step % checkpoint_interval == 0 or step == configuration.steps
        if step == 1 or step % validation_interval == 0 or snapshot:
            publish_progress(session, step, training_loss, snapshot=snapshot)
            last_published = step
    if last_published != last_step or "latest_checkpoint" not in session.report:
        publish_progress(session, last_step, training_loss, snapshot=True)
    session.report["training_shots"] = last_step * configuration.batch_size
    session.report["attempts"][-1]["optimizer_steps"] = last_step - starting_step
    session.report["attempts"][-1]["training_seconds"] = time.monotonic() - started
    complete = last_step == configuration.steps
    session.report["status"] = "trained" if complete else "stopped_after_checkpoint"
    return complete


def run(configuration, output, *, seconds, resume=None, validation_interval=500,
        checkpoint_interval=4000, setup_cache=None):
    """Run one bounded allocation; interrupted jobs leave an exact resumable state."""
    device = require_cuda_allocation()
    if not math.isfinite(seconds) or seconds <= 0 or validation_interval < 1 or checkpoint_interval < 1:
        raise ValueError("Runtime budget and publication intervals must be positive")
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    if report_path.exists() and resume is None:
        raise ValueError("Output exists; choose a new directory or pass --resume")
    checkpoint_format = native_checkpoint_format(configuration)
    report = {
        "training_schema": checkpoint_format.training_schema,
        "embedding": checkpoint_format.embedding,
        "configuration": record_native_configuration(configuration), "status": "preparing",
        "history": [], "checkpoints": [], "attempts": [],
        "scope": "Native CUDA training with the recorded target protocol. Every physical fault remains in the detector input. Unmatched source effects remain for cleanup. Label validation loss is a training diagnostic, not a logical-error metric. Cleanup policy selection and final testing use separate sample streams.",
    }
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report.get("training_schema") != checkpoint_format.training_schema:
            raise ValueError("Resume report has different correction-label semantics")
        if report.get("embedding") != checkpoint_format.embedding:
            raise ValueError("Resume report has a different input and correction layout")
        if report["configuration"] != record_native_configuration(configuration):
            raise ValueError("Resume configuration differs from the saved run")
    budget = RunBudget(seconds)
    with recorded_attempt(report_path, report), budget.handle_signals():
        configure_precision(tf32=False)
        report["attempts"].append({"seconds_budget": seconds, "environment": environment_record(device)})
        session = prepare_session(configuration, output, device, report, resume, setup_cache=setup_cache)
        configure_precision(tf32=configuration.tf32)
        report["status"] = "training"
        write_report(report_path, report)
        return fit(session, budget, validation_interval, checkpoint_interval)


def main(argv=None):
    defaults = NativeTrainingConfiguration()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--setup-cache", type=Path)
    parser.add_argument("--seconds", type=float, default=1500)
    parser.add_argument("--validation-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=4000)
    parser.add_argument("--model-profile", choices=tuple(MODEL_PROFILES))
    parser.add_argument("--target-protocol", choices=tuple(NATIVE_TARGET_SCHEMAS))
    integer_fields = ("distance", "rounds", "batch_size", "steps", "warmup_steps", "seed_base")
    float_fields = ("probability", "training_probability", "learning_rate", "weight_decay",
                    "ema_decay", "gradient_clip")
    for name in integer_fields:
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in float_fields:
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    parser.add_argument("--optimizer", choices=("adamw", "lion"))
    parser.add_argument("--learning-rate-schedule", choices=("constant", "warmup_then_decay"),
                        default=None)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=None)
    arguments = parser.parse_args(argv)
    configuration = asdict(defaults)
    if arguments.resume is not None:
        saved_configuration = discover_native_configuration(arguments.resume)
        configuration = asdict(saved_configuration)
    for name in asdict(defaults):
        supplied = getattr(arguments, name)
        if supplied is not None:
            configuration[name] = supplied
    complete = run(
        NativeTrainingConfiguration(**configuration), arguments.output,
        seconds=arguments.seconds, resume=arguments.resume,
        validation_interval=arguments.validation_interval, checkpoint_interval=arguments.checkpoint_interval,
        setup_cache=arguments.setup_cache,
    )
    if not complete:
        raise SystemExit(STOPPED_EARLY_EXIT_CODE)


if __name__ == "__main__":
    main()
