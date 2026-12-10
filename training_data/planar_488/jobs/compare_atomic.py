"""Unified 2-component GPU evaluation (3D CNN -> Soft-Prior BP+OSD) and ledger export.

Also preserves the legacy `--phase select/test` cleanup interface for backward compatibility.
"""

import argparse
from dataclasses import asdict
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time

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

UNIFIED_SEED_BASE = 202612100000
P_INDEX_MAP = {0.001: 1, 0.002: 2, 0.003: 3, 0.004: 4, 0.005: 5}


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


def _current_git_sha() -> str:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True,
        ).strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:
        return "unknown"


def run_unified(arguments) -> int:
    """Evaluate ONE 2-component decoder (3D CNN -> UnifiedSoftPriorDecoder) and export ledger JSONs."""
    import torch

    from training_data.planar_488.atomic_layout import (
        ATOMIC_COLORED_EMBEDDING,
        deserialize_template_slot_map,
    )
    from training_data.planar_488.atomic_model import build_atomic_predecoder
    from training_data.planar_488.atomic_sampling import build_atomic_training_cases
    from training_data.planar_488.bp_cleanup import fault_matrices
    from training_data.planar_488.fast_inference import (
        configure_fast_inference_backends,
        optimize_cnn_for_inference,
    )
    from training_data.planar_488.gpu_atomic_sampling import GpuAtomicSampler
    from training_data.planar_488.native_corrections import LEGACY_RECORD_PLACEMENT
    from training_data.planar_488.plotting import LedgerRecord, write_ledger_record
    from training_data.planar_488.soft_handoff import (
        atomic_class_to_dem_columns,
        probabilities_to_llr,
    )
    from training_data.planar_488.unified_decoder import (
        UnifiedDecoderConfig,
        UnifiedSoftPriorDecoder,
        prepare_soft_llrs,
    )

    if arguments.split == "validation" and max(arguments.distances) > 15:
        raise ValueError("Validation split strictly forbids d > 15 (d=19 must remain 100% zero-shot)")
    if len(arguments.probabilities) != len(arguments.shots):
        raise ValueError("--shots must match --probabilities length")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    git_sha = _current_git_sha()
    configure_fast_inference_backends()

    ckpt = torch.load(arguments.checkpoint, map_location="cpu", weights_only=True)
    palette = ckpt["template_palette"]
    tmap, slot_count = deserialize_template_slot_map(palette)
    ckpt_cfg = ckpt["configuration"]
    profile = ckpt_cfg.get("model_profile", "wide_context")
    record_placement = ckpt_cfg.get("record_placement", LEGACY_RECORD_PLACEMENT)
    trained_distances = set(int(x) for x in ckpt_cfg.get("distances", []))
    train_probs = ckpt_cfg.get("training_probabilities")
    is_multip = isinstance(train_probs, list) and len(train_probs) > 1
    p_train = float(ckpt_cfg.get("training_probability", ckpt_cfg.get("probability", 0.003)))
    if arguments.prior_shift == "auto":
        use_prior_shift = not is_multip
    else:
        use_prior_shift = arguments.prior_shift == "yes"
    state = ckpt.get("inference_model") or ckpt["model"]

    seed_offset = (
        int(arguments.seed_offset)
        if arguments.seed_offset is not None
        else (2_000_000_000 if arguments.split == "validation" else 3_000_000_000)
    )
    dec_cfg = UnifiedDecoderConfig(
        alpha=arguments.alpha,
        temperature=arguments.temperature,
        cap_delta=arguments.cap_delta,
        bp_method=arguments.bp_method,
        bp_scale=arguments.bp_scale,
        q_scale=arguments.q_scale,
        post_clip=arguments.post_clip,
        leg0_iter=arguments.leg0_iter,
        leg0_gamma=arguments.leg0_gamma,
        relay_legs=arguments.relay_legs,
        relay_iter=arguments.relay_iter,
        relay_scale=arguments.relay_scale,
        stop_nconv=arguments.stop_nconv,
        skip_iter0=arguments.skip_iter0,
        track_min_leg0_only=True,
        osd_draws=arguments.osd_draws,
        osd_sigma=arguments.osd_sigma,
        osd_cs_order=arguments.osd_cs_order,
    )

    out_dir = arguments.output
    ledger_dir = out_dir / "ledger"
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Unified 2-Component Eval | GPU={gpu_name} | split={arguments.split} | "
        f"profile={profile} | prior_shift={use_prior_shift} | cfg={dec_cfg}",
        flush=True,
    )

    manifest = {
        "mode": "unified",
        "git_sha": git_sha,
        "gpu": gpu_name,
        "split": arguments.split,
        "seed_base": UNIFIED_SEED_BASE,
        "seed_offset": seed_offset,
        "checkpoint": str(arguments.checkpoint.resolve()),
        "checkpoint_sha256": file_hash(arguments.checkpoint),
        "model_profile": profile,
        "record_placement": record_placement,
        "palette_sha256": palette["sha256"],
        "use_prior_shift": use_prior_shift,
        "label": arguments.label,
        "iteration": arguments.iteration,
        "decoder_config": asdict(dec_cfg),
        "regimes": [],
    }
    budget = RunBudget(arguments.seconds)
    stopped_early = False

    with budget.handle_signals():
        for d in arguments.distances:
            if budget.expired():
                stopped_early = True
                break
            bs = 256 if d <= 15 else 128
            raw_model = build_atomic_predecoder(d, d, slot_count, head_priors=None, model_profile=profile)
            raw_model.load_state_dict(state)
            model = optimize_cnn_for_inference(
                raw_model, device, dtype=torch.float16, channels_last=True, fold_bn=True, compile_mode="reduce-overhead",
            )
            train_llrs = None
            if use_prior_shift:
                cases_tr = build_atomic_training_cases(
                    d, d, p_train, embedding=ATOMIC_COLORED_EMBEDDING,
                    template_slot_map=tmap, output_slots=slot_count,
                    record_placement=record_placement,
                )
                train_llrs = []
                for c in cases_tr:
                    dem_tr = c.physical_case.circuit.detector_error_model(
                        decompose_errors=False, approximate_disjoint_errors=True,
                    )
                    m_tr = fault_matrices(dem_tr)
                    train_llrs.append(torch.as_tensor(
                        probabilities_to_llr(m_tr.probabilities, eps=1e-7), dtype=torch.float32, device=device,
                    ))

            for p_eval, total_shots in zip(arguments.probabilities, arguments.shots, strict=True):
                if budget.expired():
                    stopped_early = True
                    break
                if total_shots <= 0 or total_shots % 4 != 0:
                    raise ValueError(f"Total shots {total_shots} must be positive and divisible by 4 memory cases")
                spc = total_shots // 4
                p_idx = P_INDEX_MAP.get(round(p_eval, 4), int(round(p_eval * 10000)))
                if not 0 <= p_idx < 100:
                    raise ValueError(f"Probability index {p_idx} for p={p_eval} outside disjoint block [0, 100)")
                is_zero_shot = (d not in trained_distances) if trained_distances else (d > 15)
                reg_seed_base = UNIFIED_SEED_BASE + seed_offset + d * 100_000_000 + p_idx * 1_000_000
                reg_tag = f"d{d}_p{int(round(p_eval * 10000)):04d}"
                reg_dir = out_dir / reg_tag
                reg_dir.mkdir(parents=True, exist_ok=True)
                n_batches = (spc + bs - 1) // bs
                seed_range = f"{reg_seed_base}..{reg_seed_base + 3 * 100_000 + max(0, n_batches - 1)}"

                cases = build_atomic_training_cases(
                    d, d, p_eval, embedding=ATOMIC_COLORED_EMBEDDING,
                    template_slot_map=tmap, output_slots=slot_count,
                    record_placement=record_placement,
                )
                # Warm up compiled CNN graph once for this distance
                first_sampler = GpuAtomicSampler(cases[0], device)
                w_sample = first_sampler.sample(shots=min(bs, spc), seed=reg_seed_base + 999_999)
                with torch.no_grad():
                    for _ in range(5):
                        _ = model(first_sampler.encode_inputs(w_sample.detectors).to(
                            dtype=torch.float16, memory_format=torch.channels_last_3d,
                        ))
                torch.cuda.synchronize()
                del first_sampler, w_sample

                nn_sec = 0.0
                bp_sec = 0.0
                osd_sec = 0.0
                total_conv = 0
                total_unsolved = 0
                fail_parts = []

                for ci, case in enumerate(cases):
                    sampler = GpuAtomicSampler(case, device)
                    dem = case.physical_case.circuit.detector_error_model(
                        decompose_errors=False, approximate_disjoint_errors=True,
                    )
                    mats = fault_matrices(dem)
                    cls_to_col_t = torch.as_tensor(
                        atomic_class_to_dem_columns(case, mats), dtype=torch.long, device=device,
                    )
                    decoder = UnifiedSoftPriorDecoder(mats, device=device, config=dec_cfg)

                    det_chunks, log_chunks = [], []
                    for bi, start in enumerate(range(0, spc, bs)):
                        n_cur = min(bs, spc - start)
                        s = sampler.sample(shots=n_cur, seed=reg_seed_base + ci * 100_000 + bi)
                        det_chunks.append(s.detectors)
                        log_chunks.append(s.logical)
                    dets_gpu = torch.cat(det_chunks, dim=0)
                    logs_gpu = torch.cat(log_chunks, dim=0)
                    dets_cpu = dets_gpu.cpu().numpy()
                    logs_cpu = logs_gpu.cpu().numpy()
                    if arguments.save_raw:
                        np.savez_compressed(
                            reg_dir / f"case_{ci}_raw.npz",
                            detectors=dets_cpu,
                            logical=logs_cpu,
                        )

                    decoder.warmup(dets_gpu)
                    del dets_gpu
                    m_pos = case.layout.marker_positions[case.valid_class_indices]
                    mc = torch.as_tensor(m_pos[:, 0], dtype=torch.long, device=device)
                    mt = torch.as_tensor(m_pos[:, 1], dtype=torch.long, device=device)
                    mr = torch.as_tensor(m_pos[:, 2], dtype=torch.long, device=device)
                    mk = torch.as_tensor(m_pos[:, 3], dtype=torch.long, device=device)
                    tr_llr = train_llrs[ci] if train_llrs is not None else None

                    super_chunk = 4096 if d <= 15 else 2048
                    case_fails = []
                    for sc_start in range(0, spc, super_chunk):
                        sc_end = min(spc, sc_start + super_chunk)
                        syns_list, llrs_list = [], []
                        with torch.no_grad():
                            for start in range(sc_start, sc_end, bs):
                                end = min(sc_end, start + bs)
                                torch.cuda.synchronize()
                                t0 = time.perf_counter()
                                # Include host-to-device detector transfer for apples-to-apples timing with CUDA-Q.
                                det_batch = torch.as_tensor(dets_cpu[start:end], device=device)
                                x = sampler.encode_inputs(det_batch).to(
                                    dtype=torch.float16, memory_format=torch.channels_last_3d,
                                )
                                cls_logits = model(x)[:, mc, mt, mr, mk]
                                llr_chunk = prepare_soft_llrs(
                                    cls_logits, decoder.base_llr, cls_to_col_t,
                                    alpha=dec_cfg.alpha, temperature=dec_cfg.temperature,
                                    train_llr=tr_llr, cap_delta=dec_cfg.cap_delta,
                                )
                                torch.cuda.synchronize()
                                nn_sec += time.perf_counter() - t0
                                syns_list.append(det_batch)
                                llrs_list.append(llr_chunk)

                        dec_out = decoder.decode_cohort(
                            syns_list, llrs_list, seed=reg_seed_base + ci * 31 + sc_start,
                        )
                        bp_sec += dec_out["bp_seconds"]
                        osd_sec += dec_out["osd_seconds"]
                        total_conv += dec_out["conv_count"]
                        total_unsolved += int(dec_out["unsolved"].sum().item())
                        bad = ((dec_out["pred_logical"] != logs_gpu[sc_start:sc_end]).any(dim=1) | dec_out["unsolved"])
                        case_fails.append(bad.cpu().numpy())

                    fail_parts.append(np.concatenate(case_fails))
                    del decoder, sampler, logs_gpu, dets_cpu, logs_cpu
                    torch.cuda.empty_cache()

                fail_mask = np.concatenate(fail_parts)
                np.save(reg_dir / "failmask_ours.npy", fail_mask)
                failures = int(fail_mask.sum())
                conv_pct = 100.0 * total_conv / total_shots
                nn_ms = nn_sec * 1e3 / total_shots
                bp_ms = bp_sec * 1e3 / total_shots
                osd_ms = osd_sec * 1e3 / total_shots
                tot_ms = nn_ms + bp_ms + osd_ms
                nn_us = nn_ms * 1e3 / d
                bp_us = bp_ms * 1e3 / d
                osd_us = osd_ms * 1e3 / d
                tot_us = tot_ms * 1e3 / d

                rec = LedgerRecord(
                    record_id=f"{arguments.iteration}__our_neural_bp__{reg_tag}",
                    iteration=arguments.iteration,
                    category="main",
                    pipeline_role="our_neural_bp",
                    label=arguments.label,
                    git_sha=git_sha,
                    gpu=gpu_name,
                    distance=d,
                    rounds=d,
                    probability=p_eval,
                    shots=total_shots,
                    failures=failures,
                    disjoint_seed_range=seed_range,
                    timing_ms_per_shot={
                        "nn": round(nn_ms, 5), "soft_bp": round(bp_ms, 5),
                        "osd": round(osd_ms, 5), "total": round(tot_ms, 5),
                    },
                    timing_us_per_round={
                        "nn": round(nn_us, 3), "soft_bp": round(bp_us, 3),
                        "osd": round(osd_us, 3), "total": round(tot_us, 3),
                    },
                    zero_shot=is_zero_shot,
                    bp_convergence_pct=round(conv_pct, 2),
                    cli_or_config={
                        "checkpoint": str(arguments.checkpoint),
                        "model_profile": profile,
                        "record_placement": record_placement,
                        "use_prior_shift": use_prior_shift,
                        "nn_batch_size": bs,
                        "bp_super_chunk": 4096 if d <= 15 else 2048,
                        "includes_h2d_transfer": True,
                        **asdict(dec_cfg),
                    },
                )
                write_ledger_record(rec, ledger_dir / f"{rec.record_id}.json")
                manifest["regimes"].append({
                    "tag": reg_tag, "distance": d, "probability": p_eval,
                    "shots": total_shots, "failures": failures, "unsolved": total_unsolved,
                    "conv_pct": round(conv_pct, 2), "seed_range": seed_range,
                    "timing_us_per_round": rec.timing_us_per_round,
                })
                (out_dir / "unified_eval.json").write_text(json.dumps(manifest, indent=2) + "\n")
                print(
                    f"  {reg_tag} (N={total_shots}, zs={is_zero_shot}) | fails={failures:5d} (unsolved={total_unsolved}) | "
                    f"conv={conv_pct:5.1f}% | nn={nn_us:5.2f} bp={bp_us:5.2f} osd={osd_us:5.2f} tot={tot_us:6.2f} us/rd",
                    flush=True,
                )

    (out_dir / "unified_eval.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved unified_eval.json and ledger JSONs to {out_dir}", flush=True)
    return 75 if stopped_early else 0


def run_cudaq_reference(arguments) -> int:
    """Run matched Standalone CUDA-Q bp10-minllr-jobs-draw4 on saved raw shots and update ledger."""
    import cupy as cp

    from training_data.planar_488.atomic_sampling import MEMORY_CASES
    from training_data.planar_488.generator import build_training_case
    from training_data.planar_488.nvidia_cleanup import NvidiaCleanup
    from training_data.planar_488.plotting import LedgerRecord, exact_mcnemar_p, write_ledger_record

    out_dir = arguments.output
    ledger_dir = out_dir / "ledger"
    manifest = json.loads((out_dir / "unified_eval.json").read_text())
    props = cp.cuda.runtime.getDeviceProperties(0)
    gpu_name = props["name"].decode()
    preset = arguments.reference_preset or "bp10-minllr-jobs-draw4"
    print(f"CUDA-Q Reference | GPU={gpu_name} | preset={preset}", flush=True)

    for reg in manifest["regimes"]:
        reg_tag = reg["tag"]
        d = int(reg["distance"])
        p_eval = float(reg["probability"])
        total_shots = int(reg["shots"])
        reg_dir = out_dir / reg_tag
        cases = [build_training_case(d, d, b, ph, p_eval) for b, ph in MEMORY_CASES]
        bs = 256 if d <= 15 else 128

        total_sec = 0.0
        fail_parts = []
        for ci, case in enumerate(cases):
            raw = np.load(reg_dir / f"case_{ci}_raw.npz")
            dets = raw["detectors"]
            logs = raw["logical"]
            cleanup = NvidiaCleanup(case.circuit, preset=preset, batch_size=bs)
            _ = cleanup.decode(dets[: min(bs, len(dets))])
            cp.cuda.Stream.null.synchronize()
            t0 = time.perf_counter()
            pred = cleanup.decode(dets)
            cp.cuda.Stream.null.synchronize()
            total_sec += time.perf_counter() - t0
            fail_parts.append((pred.logical != logs).any(axis=1) | pred.unreliable)
            del cleanup
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()

        std_mask = np.concatenate(fail_parts)
        np.save(reg_dir / "failmask_standalone_bp.npy", std_mask)
        std_fails = int(std_mask.sum())
        std_ms = total_sec * 1e3 / total_shots
        std_us = std_ms * 1e3 / d

        std_rec = LedgerRecord(
            record_id=f"{manifest['iteration']}__standalone_bp__{reg_tag}",
            iteration=manifest["iteration"],
            category="main",
            pipeline_role="standalone_bp",
            label="Standalone Algorithmic GPU BP",
            git_sha=manifest["git_sha"],
            gpu=gpu_name,
            distance=d,
            rounds=d,
            probability=p_eval,
            shots=total_shots,
            failures=std_fails,
            disjoint_seed_range=reg["seed_range"],
            timing_ms_per_shot={"total": round(std_ms, 5)},
            timing_us_per_round={"total": round(std_us, 3)},
            zero_shot=False,
            cli_or_config={"preset": preset, "batch_size": bs},
        )
        write_ledger_record(std_rec, ledger_dir / f"{std_rec.record_id}.json")

        # Update paired McNemar stats on our neural ledger record
        ours_mask = np.load(reg_dir / "failmask_ours.npy")
        rescued = int((std_mask & ~ours_mask).sum())
        newly_failed = int((~std_mask & ours_mask).sum())
        pval = exact_mcnemar_p(rescued, newly_failed)
        ours_path = ledger_dir / f"{manifest['iteration']}__our_neural_bp__{reg_tag}.json"
        ours_json = json.loads(ours_path.read_text())
        ours_json["paired_rescued"] = rescued
        ours_json["paired_newly_failed"] = newly_failed
        ours_json["mcnemar_p"] = pval
        write_ledger_record(ours_json, ours_path)
        ours_us = float(ours_json["timing_us_per_round"]["total"])
        print(
            f"  {reg_tag} | STD={std_fails:5d} ({std_us:6.2f} us/rd) vs "
            f"OURS={int(ours_mask.sum()):5d} ({ours_us:6.2f} us/rd, {std_us/max(ours_us,1e-9):.2f}x) | "
            f"-{rescued}/+{newly_failed} (p={pval:.3g})",
            flush=True,
        )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("unified", "cudaq_reference", "legacy"), default="legacy")
    # Legacy flags (preserved for existing prepared-comparison tests)
    parser.add_argument("--phase", choices=("select", "test"))
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--presets", choices=PRESETS, nargs="+", default=["bp10-minllr-jobs-packed"])
    parser.add_argument("--reference-preset", choices=PRESETS,
                        help="Standalone GPU BP preset (default bp10-minllr-jobs-draw4 in cudaq_reference mode)")
    parser.add_argument("--selection-rule", choices=("no_new_failures", "fewest_failures"), default="no_new_failures")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=2400.)
    # Unified 2-component flags
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--distances", type=int, nargs="+", default=[7, 11, 15, 19])
    parser.add_argument("--probabilities", type=float, nargs="+", default=[0.001, 0.002, 0.003, 0.004])
    parser.add_argument("--shots", type=int, nargs="+", default=[65536, 16384, 8192, 4096])
    parser.add_argument("--split", choices=("validation", "final_test"), default="final_test")
    parser.add_argument("--seed-offset", type=int, default=None)
    parser.add_argument("--prior-shift", choices=("auto", "yes", "no"), default="auto")
    parser.add_argument("--iteration", type=str, default="final_v2")
    parser.add_argument("--label", type=str, default="Ours: Universal 3D CNN + Unified GPU BP+OSD")
    parser.add_argument("--save-raw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--cap-delta", type=float, default=None)
    parser.add_argument("--bp-method", choices=("sum_product", "min_sum"), default="min_sum")
    parser.add_argument("--bp-scale", type=float, default=0.625)
    parser.add_argument("--q-scale", type=float, default=4.0)
    parser.add_argument("--post-clip", type=float, default=32.0)
    parser.add_argument("--leg0-iter", type=int, default=10)
    parser.add_argument("--leg0-gamma", type=float, default=0.125)
    parser.add_argument("--relay-legs", type=int, default=0)
    parser.add_argument("--relay-iter", type=int, default=8)
    parser.add_argument("--relay-scale", type=float, default=0.625)
    parser.add_argument("--stop-nconv", type=int, default=1)
    parser.add_argument("--skip-iter0", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--osd-draws", type=int, default=8)
    parser.add_argument("--osd-sigma", type=float, default=2.0)
    parser.add_argument("--osd-cs-order", type=int, default=256)
    args = parser.parse_args()

    if args.mode == "unified":
        if args.checkpoint is None:
            parser.error("--mode unified requires --checkpoint")
        raise SystemExit(run_unified(args))
    if args.mode == "cudaq_reference":
        raise SystemExit(run_cudaq_reference(args))
    if args.phase is None or args.prepared is None:
        parser.error("--mode legacy requires --phase and --prepared")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
