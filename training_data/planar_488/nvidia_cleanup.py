"""NVIDIA belief propagation and repair on the full native detector-error matrix."""

import importlib.metadata
import os

import numpy as np

from training_data.planar_488.bp_cleanup import fault_matrices
from training_data.planar_488.cleanup_decoder import CleanupPredictions, CleanupShot


DEFAULT_PRESETS = ("bp60-osd0", "relay-bp", "bp10-minllr-jobs", "bp10-minllr-jobs-packed")
PRESETS = DEFAULT_PRESETS + (
    "bp10-minllr-osd0", "bp10-minllr-osd0-packed",
    "bp10-minllr-jobs-draw1", "bp10-minllr-jobs-draw1-packed",
    "bp10-minllr-jobs-draw2", "bp10-minllr-jobs-draw2-packed",
    "bp10-minllr-jobs-draw4", "bp10-minllr-jobs-draw4-packed",
)
JOBS_DRAW_COUNTS = {
    "bp10-minllr-jobs-draw1": 1,
    "bp10-minllr-jobs-draw2": 2,
    "bp10-minllr-jobs-draw4": 4,
}


class NvidiaCleanup:
    """Use GPU BP with GPU JOBS or one host OSD worker, then verify parity."""

    manages_batch_size = True

    def __init__(self, circuit, preset="bp10-minllr-jobs", batch_size=64):
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("NVIDIA cleanup must run inside a Slurm GPU allocation")
        if preset not in PRESETS:
            raise ValueError(f"Unknown NVIDIA decoder preset: {preset}")
        if batch_size < 1:
            raise ValueError("GPU cleanup batch size must be positive")
        import cupy
        import cudaq_qec as qec
        from cudaq_qec.plugins import nv_qldpc

        if cupy.cuda.runtime.getDeviceCount() != 1:
            raise RuntimeError("NVIDIA cleanup requires exactly one allocated visible GPU")
        self.cuda = cupy.cuda.runtime
        self.dem = circuit.detector_error_model(approximate_disjoint_errors=True)
        self.matrices = fault_matrices(self.dem)
        self.pack_zero_syndromes = preset.endswith("-packed")
        backend_preset = preset.removesuffix("-packed")
        overrides = {}
        draw_count = JOBS_DRAW_COUNTS.get(backend_preset)
        if draw_count is not None:
            backend_preset = "bp10-minllr-jobs"
            overrides["jobs_draws"] = draw_count
        self.settings = nv_qldpc.preset(backend_preset, **overrides)
        repair_method = self.settings.get("osd_method")
        if repair_method in (1, 2, 3):
            self.settings["osd_batch_size"] = 1
        self.preset = preset
        self.batch_size = batch_size
        self.zero_prediction = None
        self.version = importlib.metadata.version("cudaq-qec-cu12")
        detector_matrix = self.matrices.detectors.tocsr()
        self.decoder = qec.get_decoder(
            "nv-qldpc-decoder", detector_matrix,
            error_rate_vec=self.matrices.probabilities,
            bp_batch_size=batch_size,
            **self.settings,
        )
        self.cuda.deviceSynchronize()

    def decode(self, detectors: np.ndarray) -> CleanupPredictions:
        """Decode a whole cohort, optionally packing nonzero rows across GPU batches.

        Zero syndromes reuse the backend's actual prediction, including its
        reliability flag. A zero syndrome does not establish logical success.
        """
        syndromes = np.asarray(detectors, order="C")
        if syndromes.ndim != 2 or syndromes.shape[1] != self.dem.num_detectors:
            raise ValueError("Detector batch width differs from the native DEM")
        if not np.all((syndromes == 0) | (syndromes == 1)):
            raise ValueError("Detector entries must be binary")
        if not self.pack_zero_syndromes or len(syndromes) == 0:
            return self._decode_in_chunks(syndromes)
        zero_prediction = self._zero_syndrome_prediction()
        logical_shape = (len(syndromes), self.dem.num_observables)
        logical = np.broadcast_to(zero_prediction.logical, logical_shape).copy()
        unreliable = np.full(len(syndromes), zero_prediction.unreliable, dtype=bool)
        active_indices = np.flatnonzero(np.any(syndromes, axis=1))
        if len(active_indices):
            active_predictions = self._decode_in_chunks(syndromes[active_indices])
            logical[active_indices] = active_predictions.logical
            unreliable[active_indices] = active_predictions.unreliable
        return CleanupPredictions(logical=logical, unreliable=unreliable)

    def _zero_syndrome_prediction(self) -> CleanupShot:
        """Cache a verified backend choice instead of assuming the identity action."""
        if self.zero_prediction is None:
            shape = (self.batch_size, self.dem.num_detectors)
            zero_syndromes = np.zeros(shape, dtype=bool)
            decoded = self._decode_batch(zero_syndromes)
            same_logical = np.all(decoded.logical == decoded.logical[0])
            same_reliability = np.all(decoded.unreliable == decoded.unreliable[0])
            if not same_logical or not same_reliability:
                raise RuntimeError("Zero-syndrome predictions differ within one GPU batch")
            self.zero_prediction = CleanupShot(
                logical=decoded.logical[0].copy(),
                unreliable=bool(decoded.unreliable[0]),
            )
        return self.zero_prediction

    def _decode_in_chunks(self, detectors) -> CleanupPredictions:
        """One owner bounds GPU batches for both plain and packed execution."""
        shape = (len(detectors), self.dem.num_observables)
        logical = np.empty(shape, dtype=bool)
        unreliable = np.empty(len(detectors), dtype=bool)
        for first in range(0, len(detectors), self.batch_size):
            last = first + self.batch_size
            decoded = self._decode_batch(detectors[first:last])
            logical[first:last] = decoded.logical
            unreliable[first:last] = decoded.unreliable
        return CleanupPredictions(logical=logical, unreliable=unreliable)

    def _decode_batch(self, detectors) -> CleanupPredictions:
        """Include transfers, fault reconstruction and full detector parity checks."""
        syndromes = np.asarray(detectors, dtype=np.float64, order="C")
        decoded = self.decoder.decode_batch(syndromes)
        estimates = np.asarray(decoded.result)
        self.cuda.deviceSynchronize()
        expected_shape = (len(detectors), self.matrices.detectors.shape[1])
        if estimates.shape != expected_shape:
            raise RuntimeError("GPU decoder returned an unexpected correction shape")
        estimated_faults = (estimates > .5).astype(np.uint8)
        reconstructed = self.matrices.detectors @ estimated_faults.T
        reconstructed %= 2
        valid = np.all(reconstructed.T == detectors, axis=1)
        logical = self.matrices.logical @ estimated_faults.T
        logical %= 2
        # The plugin's convergence flag describes BP, including when OSD repaired it.
        # A parity-valid OSD correction remains a valid cleanup result.
        logical_columns = logical.T
        logical_predictions = logical_columns.astype(bool)
        return CleanupPredictions(logical=logical_predictions, unreliable=~valid)

    def decode_one(self, syndrome: np.ndarray) -> CleanupShot:
        detectors = np.asarray(syndrome)[None, :]
        decoded = self.decode(detectors)
        logical = decoded.logical[0]
        unreliable = bool(decoded.unreliable[0])
        return CleanupShot(logical=logical, unreliable=unreliable)
