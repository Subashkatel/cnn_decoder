"""Prepare and verify native setup on one CPU before starting GPU training."""

import argparse
import gc
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

from training_data.budget import RunBudget
from training_data.planar_488.jobs.runtime import require_cpu_allocation
from training_data.planar_488.native_comparison import NATIVE_MEMORY_CASES
from training_data.planar_488.native_sampling import build_native_training_case
from training_data.planar_488.native_setup_cache import TARGET_PROTOCOL, compiled_arrays
from training_data.planar_488.native_setup_cache import load_native_setup, save_native_setup
from training_data.planar_488.native_setup_cache import setup_cache_path
from training_data.reports import file_hash


def verify_roundtrip(original, restored):
    """Compare every array in bounded slices, then exercise the actual encoder."""
    assert original.schema == restored.schema
    assert original.physical_case.circuit == restored.physical_case.circuit
    first_arrays = compiled_arrays(original)
    second_arrays = compiled_arrays(restored)
    for name in first_arrays:
        first = first_arrays[name]
        second = second_arrays[name]
        assert first.shape == second.shape and first.dtype == second.dtype, name
        for start in range(0, len(first), 512):
            if not np.array_equal(first[start:start + 512], second[start:start + 512]):
                raise AssertionError(f"Setup round-trip differs for {name} at row {start}")
    expected = original.sample(shots=16, seed=27182857000200)
    actual = restored.sample(shots=16, seed=27182857000200)
    for name in ("source_codes", "inputs", "labels", "target_mask", "detectors", "logical"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def prepare_cases(directory, distance, rounds, probabilities, budget):
    """Keep completed cases and load them on continuation instead of recompiling."""
    records = []
    probabilities = tuple(dict.fromkeys(probabilities))
    for probability in probabilities:
        for basis, phase in NATIVE_MEMORY_CASES:
            if budget.expired():
                return records, False
            path = setup_cache_path(directory, distance, rounds, basis, phase, probability)
            specification = {"distance": distance, "rounds": rounds, "basis": basis,
                             "start_phase": phase, "probability": float(probability),
                             "target_protocol": TARGET_PROTOCOL}
            started = time.perf_counter()
            reused = path.exists()
            if reused:
                case = load_native_setup(path, expected_specification=specification)
                del case
            else:
                case = build_native_training_case(distance, rounds, basis, phase, probability,
                                                  target_protocol=TARGET_PROTOCOL)
                save_native_setup(case, path)
                restored = load_native_setup(path, expected_specification=specification)
                verify_roundtrip(case, restored)
                del case, restored
            record = {"path": str(path.resolve()), "sha256": file_hash(path),
                      "specification": specification, "reused": reused,
                      "seconds": time.perf_counter() - started}
            records.append(record)
            print(json.dumps(record), flush=True)
            gc.collect()
    return records, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distance", type=int, default=7)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--probability", type=float, default=.001)
    parser.add_argument("--training-probability", type=float, default=.003)
    parser.add_argument("--seconds", type=float, default=2100)
    arguments = parser.parse_args()
    if not math.isfinite(arguments.seconds) or arguments.seconds <= 0:
        parser.error("Runtime budget must be finite and positive")
    require_cpu_allocation()
    rounds = arguments.distance if arguments.rounds is None else arguments.rounds
    budget = RunBudget(arguments.seconds)
    with budget.handle_signals():
        records, complete = prepare_cases(arguments.output, arguments.distance, rounds,
                                          (arguments.training_probability, arguments.probability), budget)
    print(json.dumps({"status": "prepared" if complete else "stopped_after_case",
                      "cases": records, "target_protocol": TARGET_PROTOCOL,
                      "peak_host_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, indent=2))
    if not complete:
        raise SystemExit(75)


if __name__ == "__main__":
    main()
