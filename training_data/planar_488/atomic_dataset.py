"""Export inspectable complete-class training data with its full correction dictionary."""

from pathlib import Path
import platform

import numpy as np
import stim

from training_data.planar_488.atomic_sampling import MEMORY_CASES, build_atomic_training_cases
from training_data.planar_488.channels import InputChannel, channel_names
from training_data.planar_488.dependencies import NOAH_SOURCE_DIRECTORY
from training_data.planar_488.native_corrections import NativeInputChannel
from training_data.reports import file_hash, source_tree_hash, write_report


def generate_atomic_dataset(
    *, distance, rounds, basis, start_phase, probability, shots, seed, output,
):
    """Save nine inputs, valid-class labels, source outcomes and complete D/L actions.

    All four cases are built to obtain their common model output width. This
    export selects one memory case and uses the NumPy reference stream.
    """
    if shots < 1:
        raise ValueError("Shots must be positive")
    if (basis, start_phase) not in MEMORY_CASES:
        raise ValueError("Unknown memory basis or starting phase")
    if not 0 <= seed < 2**64:
        raise ValueError("Sample seed must fit an unsigned 64-bit integer")
    output = Path(output)
    prefix = f"atomic_training_d{distance}_r{rounds}_{basis}_phase{start_phase}"
    samples_path = output / (prefix + ".npz")
    circuit_path = output / (prefix + ".stim")
    summary_path = output / (prefix + ".json")
    for path in (samples_path, circuit_path, summary_path):
        if path.exists():
            raise FileExistsError(path)
    cases = build_atomic_training_cases(distance, rounds, probability)
    case_index = MEMORY_CASES.index((basis, start_phase))
    case = cases[case_index]
    batch = case.sample(shots=shots, seed=seed)
    changes = case.correction_effect(batch.labels)
    remaining_codes = case.erase_true_classes(batch.source_codes, batch.labels)
    remaining = case.response.evaluate_codes(remaining_codes)
    residual_detectors = batch.detectors ^ changes.detectors
    residual_logical = batch.logical ^ changes.logical
    np.testing.assert_array_equal(residual_detectors, remaining.detectors)
    np.testing.assert_array_equal(residual_logical, remaining.logical)
    arrays = {
        "trainX": batch.inputs,
        "trainY": batch.labels,
        "source_codes": batch.source_codes,
        "detectors": batch.detectors,
        "observable_flips": batch.logical,
        "remaining_source_codes": remaining_codes,
        "remaining_detectors": remaining.detectors,
        "remaining_observable_flips": remaining.logical,
        "valid_class_indices": case.valid_class_indices,
        "class_marker_positions": case.marker_positions,
        "packed_class_effects": case.targets.packed_effects,
        "source_outcome_classes": case.targets.outcome_classes,
        "supervised_classes": case.targets.supervised_classes,
        "base_inputs": case.input_layout.base_inputs,
        "detector_positions": case.input_layout.detector_positions,
    }
    output.mkdir(parents=True, exist_ok=True)
    temporary = samples_path.with_suffix(".partial")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(samples_path)
    finally:
        temporary.unlink(missing_ok=True)
    circuit_path.write_text(str(case.physical_case.circuit))
    input_channels = channel_names(InputChannel)
    input_channels.extend(channel_names(NativeInputChannel))
    circuit = case.physical_case.circuit
    summary = {
        "training_schema": case.schema,
        "embedding": case.embedding,
        "distance": distance,
        "rounds": rounds,
        "basis": basis,
        "start_phase": start_phase,
        "noise_probability": probability,
        "shots": shots,
        "seed": seed,
        "noise": "Bundled native-CZ SI1000 circuit; complete categorical Pauli channels",
        "sampler": "NumPy categorical draws and Stim-compiled physical detector/logical responses",
        "input_axes": ["shot", "input_channel", "boundary", "row", "column"],
        "target_axes": ["shot", "valid_class"],
        "input_channels": input_channels,
        "input_shape": list(batch.inputs.shape),
        "target_shape": list(batch.labels.shape),
        "source_shape": list(batch.source_codes.shape),
        "output_slots": case.output_slots,
        "dictionary_class_count": case.targets.class_count,
        "detector_count": circuit.num_detectors,
        "logical_count": circuit.num_observables,
        "class_column_order": "trainY column j uses valid_class_indices[j] and class_marker_positions[j]",
        "packed_effect_order": "Little-endian bits: all detectors, then logical observables; row is global class index",
        "source_code_order": "extract_noise_locations on the flattened saved circuit",
        "source_code_bits": "Two bits per qubit:0=I,1=X,2=Z,3=Y; second qubit in bits2/3",
        "source_tree_sha256": source_tree_hash(NOAH_SOURCE_DIRECTORY),
        "circuit_sha256": file_hash(circuit_path),
        "response_circuit_sha256": case.response.circuit_sha256,
        "samples_sha256": file_hash(samples_path),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "stim": stim.__version__,
        },
        "files": {
            "samples": samples_path.name,
            "circuit": circuit_path.name,
            "metadata": summary_path.name,
        },
        "checks_passed": [
            "Complete class labels reconstruct the physical residual D/L effects",
            "Teacher residuals match erasure of whole actual source outcomes",
        ],
        "scope": (
            "CPU reference data for inspection. Read CNN outputs at the valid class markers. "
            "Logical truth and source codes are not inference inputs. Unsupervised faults "
            "remain for cleanup. NumPy and CUDA use different random streams. "
            "No learned decoding or timing claim."
        ),
    }
    write_report(summary_path, summary)
    return summary
