"""CPU preparation keeps verified cases and bounds round-trip comparison memory."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import stim

from training_data.planar_488.generator import build_training_case
from training_data.planar_488.jobs.prepare_native_setup import prepare_cases, verify_roundtrip
from training_data.planar_488.native_sampling import build_native_training_case
from training_data.planar_488.native_setup_cache import load_native_setup, save_native_setup


class NativeSetupPreparationTests(unittest.TestCase):
    def test_two_noise_rates_prepare_all_cases_and_reuse_verified_files(self):
        budget = SimpleNamespace(expired=lambda: False)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            first, complete = prepare_cases(Path(directory), 3, 3, (.003, .001), budget)
            self.assertTrue(complete)
            self.assertEqual(len(first), 8)
            settings = {(entry['specification']['basis'], entry['specification']['start_phase'],
                         entry['specification']['probability']) for entry in first}
            expected = {(basis, phase, probability) for basis in ('X', 'Z')
                        for phase in (0, 1) for probability in (.003, .001)}
            self.assertEqual(settings, expected)
            build_training_case.cache_clear()
            with patch.object(stim, 'FlipSimulator', side_effect=AssertionError('Unexpected recompilation')):
                repeated, complete = prepare_cases(Path(directory), 3, 3, (.003, .001), budget)
            self.assertTrue(complete)
            self.assertTrue(all(entry['reused'] for entry in repeated))
            self.assertEqual([entry['sha256'] for entry in first], [entry['sha256'] for entry in repeated])

    def test_expired_budget_starts_no_source_compilation(self):
        with tempfile.TemporaryDirectory() as directory:
            records, complete = prepare_cases(Path(directory), 3, 3, (.003, .001),
                                              SimpleNamespace(expired=lambda: True))
            self.assertEqual(records, [])
            self.assertFalse(complete)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_comparison_detects_corruption_after_the_first_slice(self):
        original = build_native_training_case(3, 3, 'Z', 0, .003,
                                             target_protocol='propagated_round_prototype')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'case.npz'
            save_native_setup(original, path)
            restored = load_native_setup(path)
            self.assertGreater(len(restored.response.detector_effects), 512)
            restored.response.detector_effects[-1, -1] ^= True
            with self.assertRaisesRegex(AssertionError, 'row'):
                verify_roundtrip(original, restored)


if __name__ == '__main__':
    unittest.main()
