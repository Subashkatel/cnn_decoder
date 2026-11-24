"""Resume GPU cleanup at its original backend batch boundaries."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from training_data.reports import file_hash, write_report


PROGRESS_FORMAT = "native_cleanup_progress_v1"


class ComparisonStopped(Exception):
    """The bounded worker saved its complete batches and needs another allocation."""


def array_digest(values):
    """Hash shape, dtype and every row without a full-size serialization copy."""
    digest = hashlib.sha256()
    description = json.dumps([values.shape, str(values.dtype)])
    digest.update(description.encode())
    for first in range(0, len(values), 1024):
        block = np.ascontiguousarray(values[first:first + 1024])
        digest.update(memoryview(block).cast("B"))
    return digest.hexdigest()


def metadata_digest(metadata):
    serialized = json.dumps(metadata, sort_keys=True, allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def prediction_samples(logical, unreliable, expected):
    """Logical truth only scores finished predictions; zero detectors can still fail."""
    wrong_logical = np.any(logical != expected, axis=1)
    failed = wrong_logical | unreliable
    samples = []
    for index in range(len(expected)):
        samples.append({
            "failed": bool(failed[index]),
            "wrong_logical": bool(wrong_logical[index]),
            "unreliable": bool(unreliable[index]),
        })
    return samples


class CleanupProgress:
    """Own atomic predictions, exact row grouping and measured-time accounting.

    The caller binds the prepared cohort, source and backend binaries. One
    directory has one binding and one active writer. Packed rows are selected
    globally before batching; plain execution retains physical row positions.
    """

    def __init__(self, directory, binding, should_stop):
        self.directory = Path(directory)
        self.binding = binding
        self.should_stop = should_stop
        self.completed_artifacts = {}
        manifest_path = self.directory / "binding.json"
        manifest = {"format": PROGRESS_FORMAT, "binding": binding}
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            if previous != manifest:
                raise ValueError("Cleanup progress binding changed")
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
            write_report(manifest_path, manifest)

    def artifacts(self):
        return list(self.completed_artifacts.values())

    def _identity(self, cleanup, detectors, expected):
        return {
            "detectors_sha256": array_digest(detectors),
            "expected_logical_sha256": array_digest(expected),
            "dem_sha256": hashlib.sha256(str(cleanup.dem).encode()).hexdigest(),
            "preset": cleanup.preset,
            "settings": cleanup.settings,
            "decoder_version": cleanup.version,
            "batch_size": cleanup.batch_size,
            "packed": cleanup.pack_zero_syndromes,
        }

    def _open(self, path, identity, detectors, expected, row_indices, packing_seconds):
        if not path.exists():
            metadata = {
                "format": PROGRESS_FORMAT, "identity": identity,
                "initialized": False, "completed_rows": 0,
                "packing_seconds": packing_seconds, "decode_seconds": 0.,
                "warmup_seconds": 0., "resume_packing_seconds": 0.,
            }
            arrays = {
                "logical": np.zeros(expected.shape, dtype=bool),
                "unreliable": np.zeros(len(detectors), dtype=bool),
                "zero_logical": np.zeros(0, dtype=bool),
                "zero_unreliable": np.zeros(0, dtype=bool),
            }
            return metadata, arrays
        with np.load(path, allow_pickle=False) as saved:
            serialized = saved["metadata"].item()
            metadata = json.loads(serialized)
            expected_digest = metadata_digest(metadata)
            if saved["metadata_sha256"].item() != expected_digest:
                raise ValueError("Cleanup metadata checksum differs")
            arrays = {name: saved[name] for name in metadata["array_sha256"]}
        if metadata["format"] != PROGRESS_FORMAT or metadata["identity"] != identity:
            raise ValueError("Cleanup progress inputs or settings changed")
        for name, values in arrays.items():
            if array_digest(values) != metadata["array_sha256"][name]:
                raise ValueError("Cleanup prediction checksum differs: " + name)
            if values.dtype != bool:
                raise ValueError("Cleanup predictions must be boolean")
        if arrays["logical"].shape != expected.shape:
            raise ValueError("Saved logical predictions have the wrong shape")
        if arrays["unreliable"].shape != (len(detectors),):
            raise ValueError("Saved reliability flags have the wrong shape")
        completed = metadata["completed_rows"]
        aligned = completed % identity["batch_size"] == 0 or completed == len(row_indices)
        if not 0 <= completed <= len(row_indices) or not aligned:
            raise ValueError("Saved progress must end at a complete backend batch")
        if not metadata["initialized"]:
            raise ValueError("Saved cleanup progress is uninitialized")
        zero_count = expected.shape[1] if identity["packed"] else 0
        reliability_count = 1 if identity["packed"] else 0
        if arrays["zero_logical"].shape != (zero_count,):
            raise ValueError("Saved backend zero prediction has the wrong shape")
        if arrays["zero_unreliable"].shape != (reliability_count,):
            raise ValueError("Saved backend zero reliability has the wrong shape")
        metadata["resume_packing_seconds"] += packing_seconds
        return metadata, arrays

    def _save(self, path, metadata, arrays):
        metadata["array_sha256"] = {
            name: array_digest(values) for name, values in arrays.items()
        }
        serialized = json.dumps(metadata, sort_keys=True, allow_nan=False)
        temporary_path = path.with_suffix(".partial")
        with temporary_path.open("wb") as stream:
            np.savez_compressed(
                stream, **arrays, metadata=np.asarray(serialized),
                metadata_sha256=np.asarray(metadata_digest(metadata)),
            )
        temporary_path.replace(path)

    def _warmup(self, cleanup, detectors, metadata, arrays):
        started = time.perf_counter()
        if cleanup.pack_zero_syndromes:
            zero_detectors = np.zeros((1, detectors.shape[1]), dtype=bool)
            zero_prediction = cleanup.decode(zero_detectors)
            zero_logical = zero_prediction.logical[0]
            zero_unreliable = zero_prediction.unreliable[:1]
            if metadata["initialized"]:
                same_logical = np.array_equal(arrays["zero_logical"], zero_logical)
                same_reliability = np.array_equal(arrays["zero_unreliable"], zero_unreliable)
                if not same_logical or not same_reliability:
                    raise ValueError("Backend zero prediction changed after continuation")
            else:
                arrays["logical"][:] = zero_logical
                arrays["unreliable"][:] = zero_unreliable[0]
                arrays["zero_logical"] = zero_logical.copy()
                arrays["zero_unreliable"] = zero_unreliable.copy()
        cleanup.decode(detectors[:cleanup.batch_size])
        cleanup.cuda.deviceSynchronize()
        metadata["warmup_seconds"] += time.perf_counter() - started
        metadata["initialized"] = True

    def measure(self, cleanup, detectors, expected, *, max_batches=None):
        """Return the existing comparison schema only after all predictions exist."""
        if detectors.ndim != 2 or expected.ndim != 2 or len(detectors) != len(expected):
            raise ValueError("Detector and logical matrices must have matching rows")
        identity = self._identity(cleanup, detectors, expected)
        path = self.directory / (metadata_digest(identity) + ".npz")
        started = time.perf_counter()
        if cleanup.pack_zero_syndromes:
            row_indices = np.flatnonzero(np.any(detectors, axis=1))
        else:
            row_indices = np.arange(len(detectors))
        packing_seconds = time.perf_counter() - started
        metadata, arrays = self._open(path, identity, detectors, expected, row_indices, packing_seconds)
        complete = metadata["initialized"] and metadata["completed_rows"] == len(row_indices)
        if not complete:
            if self.should_stop():
                raise ComparisonStopped()
            self._warmup(cleanup, detectors, metadata, arrays)
            self._save(path, metadata, arrays)
        batches = 0
        while metadata["completed_rows"] < len(row_indices):
            batch_limit = max_batches is not None and batches >= max_batches
            if self.should_stop() or batch_limit:
                raise ComparisonStopped()
            first = metadata["completed_rows"]
            last = min(first + cleanup.batch_size, len(row_indices))
            indices = row_indices[first:last]
            started = time.perf_counter()
            selected_detectors = detectors[indices]
            predicted = cleanup.decode(selected_detectors)
            arrays["logical"][indices] = predicted.logical
            arrays["unreliable"][indices] = predicted.unreliable
            cleanup.cuda.deviceSynchronize()
            metadata["decode_seconds"] += time.perf_counter() - started
            metadata["completed_rows"] = last
            self._save(path, metadata, arrays)
            batches += 1
        self.completed_artifacts[str(path)] = {
            "path": str(path.resolve()), "sha256": file_hash(path),
            "shots": len(detectors), "rows_to_decode": len(row_indices),
            "completed_rows": metadata["completed_rows"],
            "warmup_seconds": metadata["warmup_seconds"],
            "resume_packing_seconds": metadata["resume_packing_seconds"],
        }
        seconds = metadata["packing_seconds"] + metadata["decode_seconds"]
        samples = prediction_samples(arrays["logical"], arrays["unreliable"], expected)
        return {"decode_seconds": seconds, "samples": samples}
