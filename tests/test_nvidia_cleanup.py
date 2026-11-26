"""Packing preserves the external decoder's logical prediction and shot order."""

from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import stim

from training_data.planar_488.nvidia_cleanup import NvidiaCleanup
from training_data.planar_488.jobs.compare_gpu_cleanup import decode_batch


class ExternalDecoder:
    """A deterministic hardware substitute with a nonzero hidden logical choice."""

    def __init__(self, matrix):
        self.detector_matrix = matrix.toarray()
        self.batch_sizes = []
        self.corrupt_zero_parity = False

    def decode_batch(self, syndromes):
        self.batch_sizes.append(len(syndromes))
        estimates = np.zeros((len(syndromes), self.detector_matrix.shape[1]))
        for column, detector_support in enumerate(self.detector_matrix.T):
            detector_indices = np.flatnonzero(detector_support)
            if len(detector_indices) == 0:
                estimates[:, column] = 1
            else:
                detector_index = detector_indices[0]
                estimates[:, column] = syndromes[:, detector_index]
                if self.corrupt_zero_parity and detector_index == 0:
                    zero_rows = ~np.any(syndromes, axis=1)
                    estimates[zero_rows, column] = 1
        return SimpleNamespace(result=estimates)


def cleanup_with_external_decoder(preset, *, requested_presets=None):
    """Exercise public construction while replacing only unavailable GPU packages."""
    circuit = stim.Circuit("""
        R 0 1 2
        X_ERROR(0.1) 0 1 2
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)
    runtime = SimpleNamespace(getDeviceCount=lambda: 1, deviceSynchronize=lambda: None)
    cupy = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))

    def options_for_preset(name, **overrides):
        if requested_presets is not None:
            requested_presets.append(name)
        options = {}
        if name.endswith("-osd0"):
            options["osd_method"] = 1
        elif name.endswith("-jobs"):
            options["osd_method"] = 4
        options.update(overrides)
        return options

    def build_external_decoder(name, matrix, **options):
        decoder = ExternalDecoder(matrix)
        decoder.creation_options = options
        return decoder

    plugin = SimpleNamespace(preset=options_for_preset)
    quantum_error_correction = SimpleNamespace(get_decoder=build_external_decoder)
    modules = {
        "cupy": cupy,
        "cudaq_qec": quantum_error_correction,
        "cudaq_qec.plugins": SimpleNamespace(nv_qldpc=plugin),
    }
    with ExitStack() as patches:
        patches.enter_context(patch.dict("sys.modules", modules))
        patches.enter_context(patch.dict("os.environ", {"SLURM_JOB_ID": "test"}))
        patches.enter_context(patch("importlib.metadata.version", return_value="test"))
        return NvidiaCleanup(circuit, preset=preset, batch_size=64)


class NvidiaCleanupPackingTests(unittest.TestCase):
    def test_osd0_packing_uses_the_official_preset_and_preserves_all_logical_results(self):
        requested_presets = []
        plain = cleanup_with_external_decoder(
            "bp10-minllr-osd0", requested_presets=requested_presets,
        )
        packed = cleanup_with_external_decoder(
            "bp10-minllr-osd0-packed", requested_presets=requested_presets,
        )
        detectors = np.zeros((193, 2), dtype=bool)
        detectors[1::3, 0] = True
        detectors[2::3, 1] = True
        expected = plain.decode(detectors)
        actual = packed.decode(detectors)

        self.assertEqual(requested_presets, ["bp10-minllr-osd0", "bp10-minllr-osd0"])
        self.assertEqual(plain.decoder.creation_options["osd_batch_size"], 1)
        self.assertEqual(packed.decoder.creation_options["osd_batch_size"], 1)
        np.testing.assert_array_equal(actual.logical, expected.logical)
        np.testing.assert_array_equal(actual.unreliable, expected.unreliable)
        self.assertTrue(actual.logical.all(), "Retain the backend's nonzero zero-syndrome choice")
        self.assertEqual(packed.decoder.batch_sizes, [64, 64, 64])

    def test_explicit_jobs_draw_counts_preserve_packed_logical_choices(self):
        detectors = np.zeros((193, 2), dtype=bool)
        detectors[1::3, 0] = True
        detectors[2::3, 1] = True
        for draw_count in (1, 2, 4):
            with self.subTest(draw_count=draw_count):
                requested_presets = []
                preset = "bp10-minllr-jobs-draw" + str(draw_count)
                plain = cleanup_with_external_decoder(
                    preset, requested_presets=requested_presets,
                )
                packed = cleanup_with_external_decoder(
                    preset + "-packed", requested_presets=requested_presets,
                )
                expected = plain.decode(detectors)
                actual = packed.decode(detectors)

                self.assertEqual(requested_presets, ["bp10-minllr-jobs", "bp10-minllr-jobs"])
                self.assertEqual(plain.decoder.creation_options["jobs_draws"], draw_count)
                self.assertEqual(packed.decoder.creation_options["jobs_draws"], draw_count)
                self.assertNotIn("osd_batch_size", packed.decoder.creation_options)
                np.testing.assert_array_equal(actual.logical, expected.logical)
                np.testing.assert_array_equal(actual.unreliable, expected.unreliable)
                self.assertTrue(actual.logical.all())
                self.assertFalse(actual.unreliable.any())
                self.assertEqual(packed.decoder.batch_sizes, [64, 64, 64])

    def test_cached_zero_syndrome_retains_an_unreliable_backend_result(self):
        plain = cleanup_with_external_decoder("bp10-minllr-jobs")
        packed = cleanup_with_external_decoder("bp10-minllr-jobs-packed")
        plain.decoder.corrupt_zero_parity = True
        packed.decoder.corrupt_zero_parity = True
        zero = np.zeros((65, 2), dtype=bool)
        expected = plain.decode(zero)
        actual = packed.decode(zero)
        np.testing.assert_array_equal(actual.logical, expected.logical)
        np.testing.assert_array_equal(actual.unreliable, expected.unreliable)
        self.assertTrue(np.all(actual.unreliable))

    def test_mixed_shots_match_plain_decoding_and_keep_nonzero_zero_syndrome_choice(self):
        plain = cleanup_with_external_decoder("bp10-minllr-jobs")
        packed = cleanup_with_external_decoder("bp10-minllr-jobs-packed")
        detectors = np.zeros((193, 2), dtype=bool)
        detectors[1::3, 0] = True
        detectors[2::3, 1] = True
        original = detectors.copy()

        expected = plain.decode(detectors)
        actual = packed.decode(detectors)

        np.testing.assert_array_equal(actual.logical, expected.logical)
        np.testing.assert_array_equal(actual.unreliable, expected.unreliable)
        np.testing.assert_array_equal(detectors, original)
        self.assertTrue(np.all(actual.logical), "Zero syndrome uses the decoder's choice")
        self.assertEqual(packed.decoder.batch_sizes, [64, 64, 64])
        packed.decode(np.zeros((65, 2), dtype=bool))
        self.assertEqual(packed.decoder.batch_sizes, [64, 64, 64])
        packed.decoder.batch_sizes.clear()
        logical_truth = np.ones((193, 1), dtype=bool)
        measured = decode_batch(packed, detectors, logical_truth)
        self.assertFalse(any(shot["failed"] for shot in measured["samples"]))
        self.assertEqual(packed.decoder.batch_sizes, [42, 64, 64])

    def test_empty_and_invalid_batches_do_not_reach_the_gpu(self):
        cleanup = cleanup_with_external_decoder("bp10-minllr-jobs-packed")
        empty = cleanup.decode(np.zeros((0, 2), dtype=bool))
        self.assertEqual(empty.logical.shape, (0, 1))
        self.assertEqual(empty.unreliable.shape, (0,))
        for invalid in (np.zeros((2, 3)), np.array([[0, 2]]), np.array([0, 1])):
            with self.assertRaises(ValueError):
                cleanup.decode(invalid)
        self.assertEqual(cleanup.decoder.batch_sizes, [])


if __name__ == "__main__":
    unittest.main()
