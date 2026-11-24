"""Save deterministic propagated-round setup before reserving a training GPU."""

import hashlib
import json
from pathlib import Path

import numpy as np
import stim

from training_data.paths import PACKAGE_ROOT
from training_data.planar_488.categorical_noise import extract_noise_locations
from training_data.planar_488.dependencies import NOAH_SOURCE_DIRECTORY
from training_data.planar_488.generator import build_training_case
from training_data.planar_488.native_corrections import NativeCorrectionLayout
from training_data.planar_488.native_protocol import PROPAGATED_ROUND_SCHEMA
from training_data.planar_488.native_sampling import NativeTrainingCase
from training_data.planar_488.noise_response import NoiseResponseTable, _component_basis
from training_data.planar_488.propagated_round_targets import PropagatedRoundTargets
from training_data.reports import file_hash, source_tree_hash


SETUP_CACHE_FORMAT = "planar_488_propagated_setup_cache_v1"
TARGET_PROTOCOL = "propagated_round_prototype"
ARRAY_FIELDS = (
    "component_locations", "component_masks", "detector_effects", "logical_effects",
    "factor_heads", "matched", "spatial_indices", "source_cycles",
)
LAYOUT_FIELDS = (
    "base_inputs", "target_mask", "detector_positions", "record_positions",
    "head_positions", "detector_effects", "logical_effects",
)
# These modules construct the physical circuit, action basis and round targets.
# GPU execution and neural-model settings do not define these compiled tables.
COMPILATION_MODULES = (
    "detectors.py", "paths.py",
    "planar_488/categorical_noise.py", "planar_488/channels.py",
    "planar_488/code.py", "planar_488/dependencies.py", "planar_488/generator.py",
    "planar_488/native_corrections.py", "planar_488/native_propagation.py",
    "planar_488/native_protocol.py", "planar_488/native_sampling.py",
    "planar_488/native_setup_cache.py",
    "planar_488/noise_response.py", "planar_488/propagated_fault_targets.py",
    "planar_488/propagated_round_targets.py", "planar_488/targets.py",
    "planar_488/tensors.py", "planar_488/trajectory.py", "planar_488/whole_fault_targets.py",
)


def compilation_fingerprint() -> dict:
    """Identify source semantics independently of an ancestor checkout's Git HEAD."""
    sources = {}
    for name in COMPILATION_MODULES:
        sources[name] = file_hash(PACKAGE_ROOT / name)
    return {
        "numpy": np.__version__, "stim": stim.__version__, "sources": sources,
        "noah_source_sha256": source_tree_hash(NOAH_SOURCE_DIRECTORY),
    }


def array_fingerprint(values) -> dict:
    digest = hashlib.sha256(values.tobytes()).hexdigest()
    return {"shape": list(values.shape), "dtype": str(values.dtype), "sha256": digest}


def layout_fingerprint(layout) -> dict:
    fingerprints = {}
    for name in LAYOUT_FIELDS:
        fingerprints[name] = array_fingerprint(getattr(layout, name))
    return fingerprints


def setup_specification(case) -> dict:
    physical = case.physical_case
    return {
        "distance": physical.code.distance, "rounds": physical.rounds,
        "basis": physical.basis, "start_phase": physical.start_phase,
        "probability": physical.probability, "target_protocol": TARGET_PROTOCOL,
    }


def setup_cache_path(directory, distance, rounds, basis, start_phase, probability):
    probability_name = str(float(probability))
    name = f"d{distance}_r{rounds}_{basis}_phase{start_phase}_p{probability_name}.npz"
    return Path(directory) / name


def compiled_arrays(case):
    """Expose the runtime arrays shared by serialization and round-trip checks."""
    response = case.response
    targets = case.targets
    return {
        "component_locations": response.component_locations,
        "component_masks": response.component_masks,
        "detector_effects": response.detector_effects,
        "logical_effects": response.logical_effects,
        "factor_heads": targets.factor_heads,
        "matched": targets.matched,
        "spatial_indices": targets.spatial_indices,
        "source_cycles": np.asarray(targets.source_cycles, dtype=np.int64),
    }


def save_native_setup(case, path):
    """Publish one complete cache atomically, with no sampled training histories."""
    if case.schema != PROPAGATED_ROUND_SCHEMA:
        raise ValueError("Setup caching requires propagated-round targets")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = compiled_arrays(case)
    fingerprints = {name: array_fingerprint(values) for name, values in arrays.items()}
    metadata = {
        "format": SETUP_CACHE_FORMAT, "target_schema": case.schema,
        "specification": setup_specification(case), "source": compilation_fingerprint(),
        "circuit_sha256": case.response.circuit_sha256, "layout": layout_fingerprint(case.layout),
        "arrays": fingerprints, "compilation": case.targets.compilation,
    }
    temporary = path.with_suffix(".partial")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata)), **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class _CachedRoundTargets(PropagatedRoundTargets):
    """The runtime lookup interface, using the original target and reduction methods."""

    def __init__(self, response, layout, arrays, compilation):
        self.response = response
        self.layout = layout
        self.physical = layout.case
        self.factor_heads = arrays["factor_heads"]
        self.matched = arrays["matched"]
        self.spatial_indices = arrays["spatial_indices"]
        self.spatial_defined = self.spatial_indices >= 0
        self.source_cycles = arrays["source_cycles"].tolist()
        self.compilation = compilation


def validate_arrays(arrays, physical, layout):
    """Reject wrong shapes and undefined head indices before creating a GPU sampler."""
    locations = tuple(extract_noise_locations(physical.circuit))
    expected_locations, expected_masks = _component_basis(locations)
    if not np.array_equal(arrays["component_locations"], expected_locations):
        raise ValueError("Cached source component ordering differs")
    if not np.array_equal(arrays["component_masks"], expected_masks):
        raise ValueError("Cached source component masks differ")
    component_count = len(expected_locations)
    detector_shape = (component_count, physical.circuit.num_detectors)
    logical_shape = (component_count, physical.circuit.num_observables)
    for name, shape in (("detector_effects", detector_shape), ("logical_effects", logical_shape)):
        if arrays[name].dtype != bool or arrays[name].shape != shape:
            raise ValueError(f"Cached {name} has a different shape or dtype")
    heads = arrays["factor_heads"]
    if heads.ndim != 3 or heads.shape[:2] != (len(locations), 16) or heads.dtype != np.int64:
        raise ValueError("Cached correction lookup has a different shape or dtype")
    if heads.shape[2] < 1 or np.any(heads < -1) or np.any(heads >= len(layout.head_positions)):
        raise ValueError("Cached correction lookup has an undefined output head")
    if np.any(heads[:, 0] != -1):
        raise ValueError("Cached identity sources must have no correction targets")
    matched = arrays["matched"]
    if matched.dtype != bool or matched.shape != (len(locations), 16) or np.any(matched[:, 0]):
        raise ValueError("Cached complete-source selection differs")
    spatial = arrays["spatial_indices"]
    spatial_shape = (physical.rounds + 1, 2, physical.code.data_count)
    if spatial.dtype != np.int64 or spatial.shape != spatial_shape:
        raise ValueError("Cached spatial head map has a different shape or dtype")
    if np.any(spatial < -1) or np.any(spatial >= len(layout.head_positions)):
        raise ValueError("Cached spatial map has an undefined output head")
    cycles = arrays["source_cycles"]
    if cycles.dtype != np.int64 or cycles.shape != (len(locations),):
        raise ValueError("Cached source cycle map has a different shape or dtype")
    return locations


def load_native_setup(path, *, expected_specification=None):
    """Rebuild circuit/layout from source and validate every cached array."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata"].item())
        if metadata["format"] != SETUP_CACHE_FORMAT or metadata["target_schema"] != PROPAGATED_ROUND_SCHEMA:
            raise ValueError("Unsupported native setup cache format or target schema")
        specification = metadata["specification"]
        if specification["target_protocol"] != TARGET_PROTOCOL:
            raise ValueError("Cached target protocol differs")
        if expected_specification is not None and specification != expected_specification:
            raise ValueError("Cached native setup has different requested settings")
        if metadata["source"] != compilation_fingerprint():
            raise ValueError("Native setup cache source changed; prepare a new cache directory")
        arrays = {}
        for name in ARRAY_FIELDS:
            values = saved[name]
            if array_fingerprint(values) != metadata["arrays"][name]:
                raise ValueError(f"Native setup cache checksum differs for {name}")
            arrays[name] = values
    physical = build_training_case(
        specification["distance"], specification["rounds"], specification["basis"],
        specification["start_phase"], specification["probability"],
    )
    circuit_bytes = str(physical.circuit.flattened()).encode()
    circuit_digest = hashlib.sha256(circuit_bytes).hexdigest()
    if circuit_digest != metadata["circuit_sha256"]:
        raise ValueError("Cached setup circuit differs from bundled source")
    layout = NativeCorrectionLayout(physical)
    if layout_fingerprint(layout) != metadata["layout"]:
        raise ValueError("Cached setup layout differs from bundled source")
    locations = validate_arrays(arrays, physical, layout)
    response = NoiseResponseTable(
        locations=locations, component_locations=arrays["component_locations"],
        component_masks=arrays["component_masks"], detector_effects=arrays["detector_effects"],
        logical_effects=arrays["logical_effects"], circuit_sha256=circuit_digest,
    )
    targets = _CachedRoundTargets(response, layout, arrays, metadata["compilation"])
    return NativeTrainingCase(physical_case=physical, response=response, layout=layout, targets=targets)


class NativeSetupCache:
    """Load requested cases without compiling missing cases inside a GPU allocation."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.loaded = {}
        self.records = []

    def build_case(self, distance, rounds, basis, start_phase, probability, *, target_protocol):
        if target_protocol != TARGET_PROTOCOL:
            raise ValueError("Setup caching requires propagated-round targets")
        path = setup_cache_path(self.directory, distance, rounds, basis, start_phase, probability)
        if path not in self.loaded:
            if not path.is_file():
                raise FileNotFoundError(f"Missing native setup cache {path}; prepare CPU setup first")
            specification = {"distance": distance, "rounds": rounds, "basis": basis,
                             "start_phase": start_phase, "probability": probability,
                             "target_protocol": target_protocol}
            case = load_native_setup(path, expected_specification=specification)
            self.loaded[path] = case
            self.records.append({"path": str(path.resolve()), "sha256": file_hash(path),
                                 "specification": specification})
        return self.loaded[path]
