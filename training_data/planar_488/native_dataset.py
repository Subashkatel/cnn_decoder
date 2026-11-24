"""Export inspectable native training tensors through the current CPU generator."""

from pathlib import Path
import platform

import numpy as np
import stim

from training_data.planar_488.channels import InputChannel, channel_names
from training_data.planar_488.dependencies import NOAH_SOURCE_DIRECTORY
from training_data.planar_488.native_corrections import NativeCorrectionChannel, NativeInputChannel
from training_data.planar_488.native_sampling import build_native_training_case
from training_data.reports import file_hash, source_tree_hash, write_report


def verified_teacher_residual(case, batch):
    """Check masked labels against an allowed physical residual, including logicals."""
    changes = case.layout.correction_effect(batch.labels)
    remaining_codes = case.targets.remaining_codes(batch.source_codes)
    remaining = case.response.evaluate_codes(remaining_codes)
    residual_detectors = batch.detectors ^ changes.detectors
    residual_logical = batch.logical ^ changes.logical
    np.testing.assert_array_equal(residual_detectors, remaining.detectors)
    np.testing.assert_array_equal(residual_logical, remaining.logical)
    return remaining


def generate_native_dataset(
    *, distance: int, rounds: int, basis: str, start_phase: int,
    probability: float, shots: int, seed: int, output: Path,
    target_protocol: str = "whole_fault",
) -> dict:
    """Save one native case with its labels, physical sources, and correction map.

    NumPy and Stim provide the CPU reference used to verify CUDA batches.
    Outputs stay separate from the older six-input round-local export.
    """
    if shots < 1:
        raise ValueError("Shots must be positive")
    case = build_native_training_case(
        distance, rounds, basis, start_phase, probability, target_protocol=target_protocol,
    )
    batch = case.sample(shots=shots, seed=seed)
    remaining = verified_teacher_residual(case, batch)
    prefix = f"native_training_d{distance}_r{rounds}_{basis}_phase{start_phase}_{target_protocol}"
    output = Path(output)
    samples_path = output / (prefix + ".npz")
    circuit_path = output / (prefix + ".stim")
    summary_path = output / (prefix + ".json")
    arrays = {
        "trainX": batch.inputs,
        "trainY": batch.labels,
        "target_mask": batch.target_mask,
        "source_codes": batch.source_codes,
        "detectors": batch.detectors,
        "observable_flips": batch.logical,
        "remaining_detectors": remaining.detectors,
        "remaining_observable_flips": remaining.logical,
        "head_positions": case.layout.head_positions,
        "head_detector_effects": case.layout.detector_effects,
        "head_logical_effects": case.layout.logical_effects,
        "detector_positions": case.layout.detector_positions,
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(samples_path, **arrays)
    circuit_text = str(case.physical_case.circuit)
    circuit_path.write_text(circuit_text)
    input_channels = channel_names(InputChannel)
    input_channels.extend(channel_names(NativeInputChannel))
    summary = {
        "training_schema": case.schema,
        "embedding": case.embedding,
        "target_protocol": target_protocol,
        "distance": distance,
        "rounds": rounds,
        "basis": basis,
        "start_phase": start_phase,
        "noise_probability": probability,
        "shots": shots,
        "seed": seed,
        "noise": "Bundled native-CZ SI1000 circuit; complete categorical Pauli channels",
        "sampler": "NumPy categorical draws and Stim-compiled detector/logical responses",
        "source_code_order": "extract_noise_locations(circuit) on the flattened saved circuit",
        "source_code_bits": "Two bits per qubit: 0=I, 1=X, 2=Z, 3=Y; second qubit in bits2/3",
        "axes": ["shot", "channel", "boundary", "row", "column"],
        "input_channels": input_channels,
        "target_channels": channel_names(NativeCorrectionChannel),
        "input_shape": list(batch.inputs.shape),
        "target_shape": list(batch.labels.shape),
        "source_shape": list(batch.source_codes.shape),
        "source_tree_sha256": source_tree_hash(NOAH_SOURCE_DIRECTORY),
        "circuit_sha256": file_hash(circuit_path),
        "response_circuit_sha256": case.response.circuit_sha256,
        "samples_sha256": file_hash(samples_path),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "stim": stim.__version__},
        "files": {"samples": samples_path.name, "circuit": circuit_path.name,
                  "metadata": summary_path.name},
        "checks_passed": ["Masked teacher heads reproduce the physical residual detectors",
                          "Masked teacher heads reproduce the physical residual logicals"],
        "scope": "Native CPU reference tensors for inspection. Remaining arrays are teacher residuals. No model training, learned decoding gain, or GPU timing is measured.",
    }
    write_report(summary_path, summary)
    return summary
