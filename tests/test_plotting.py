"""Tests for the reproducible JSON ledger and paper-style plotting module."""

import tempfile
from pathlib import Path
import unittest

from training_data.planar_488.jobs.plot_results import main as plot_results_main
from training_data.planar_488.plotting import (
    LedgerRecord,
    clopper_pearson_per_round,
    exact_mcnemar_p,
    load_ledger_records,
    physical_qubits_488,
    write_ledger_record,
)


class PlottingAndLedgerTests(unittest.TestCase):
    def test_physical_qubits_and_clopper_pearson(self):
        self.assertEqual(physical_qubits_488(7), 64)
        self.assertEqual(physical_qubits_488(11), 146)
        self.assertEqual(physical_qubits_488(15), 260)
        self.assertEqual(physical_qubits_488(19), 406)

        ler0, lo0, hi0 = clopper_pearson_per_round(0, 10000, 15)
        self.assertEqual(ler0, 0.0)
        self.assertEqual(lo0, 0.0)
        # Exact one-sided 95% Clopper-Pearson upper bound: 1 - 0.05^(1/10000) converted to per-round
        self.assertAlmostEqual(hi0, 1.0 - (0.05 ** (1.0 / (10000 * 15))), places=12)

        ler_all, lo_all, hi_all = clopper_pearson_per_round(100, 100, 15)
        self.assertEqual(ler_all, 1.0)
        self.assertEqual(hi_all, 1.0)
        self.assertGreater(lo_all, 0.0)

        # Ultra-low rate stability (no catastrophic cancellation in float64)
        ler_tiny, _, _ = clopper_pearson_per_round(1, 10**11, 15)
        self.assertAlmostEqual(ler_tiny, 1.0 / (15 * 10**11), delta=1e-18)

        ler1, lo1, hi1 = clopper_pearson_per_round(50, 1000, 7)
        self.assertLess(lo1, ler1)
        self.assertLess(ler1, hi1)
        self.assertLess(exact_mcnemar_p(30, 5), 1e-4)
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        with self.assertRaises(ValueError):
            exact_mcnemar_p(-1, 5)

    def test_roundtrip_ledger_and_cli_figure_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_dir = root / "ledger"
            out_dir = root / "figs"

            records = [
                LedgerRecord(
                    record_id="bp_d7_p001",
                    iteration="iter1",
                    category="main",
                    pipeline_role="standalone_bp",
                    label="Standalone Algorithmic GPU BP",
                    git_sha="deadbeef",
                    gpu="NVIDIA A100",
                    distance=7,
                    rounds=7,
                    probability=0.001,
                    shots=10000,
                    failures=5,
                    disjoint_seed_range="1000..1003",
                    timing_ms_per_shot={"nn": 0.0, "soft_bp": 0.0, "jobs": 0.12, "total": 0.12},
                    timing_us_per_round={"nn": 0.0, "soft_bp": 0.0, "jobs": 17.1, "total": 17.1},
                ),
                LedgerRecord(
                    record_id="ours_d15_p001_zero",
                    iteration="iter1",
                    category="main",
                    pipeline_role="our_neural_bp",
                    label="Ours: 3D CNN + GPU Soft-BP",
                    git_sha="deadbeef",
                    gpu="NVIDIA A100",
                    distance=15,
                    rounds=15,
                    probability=0.001,
                    shots=10000,
                    failures=0,
                    disjoint_seed_range="2000..2003",
                    timing_ms_per_shot={"nn": 0.10, "soft_bp": 0.05, "jobs": 0.15, "total": 0.30},
                    timing_us_per_round={"nn": 6.7, "soft_bp": 3.3, "jobs": 10.0, "total": 20.0},
                    bp_convergence_pct=91.5,
                ),
                LedgerRecord(
                    record_id="ablation_resnet",
                    iteration="iter1",
                    category="ablation",
                    pipeline_role="ablation",
                    label="ResNet RF13 + Soft-BP",
                    git_sha="deadbeef",
                    gpu="NVIDIA A100",
                    distance=15,
                    rounds=15,
                    probability=0.003,
                    shots=2048,
                    failures=120,
                    disjoint_seed_range="3000..3003",
                    timing_ms_per_shot={"nn": 0.10, "soft_bp": 0.08, "jobs": 1.2, "total": 1.38},
                    timing_us_per_round={"nn": 6.7, "soft_bp": 5.3, "jobs": 80.0, "total": 92.0},
                ),
            ]
            for r in records:
                write_ledger_record(r, ledger_dir / f"{r.record_id}.json")

            loaded = load_ledger_records(ledger_dir)
            self.assertEqual(len(loaded), 3)

            rc = plot_results_main(["--ledger", str(ledger_dir), "--out", str(out_dir)])
            self.assertEqual(rc, 0)
            for stem in (
                "fig1_noah_qubit_scaling",
                "fig2_ler_vs_p",
                "fig3_ler_vs_runtime",
                "fig4_runtime_bars",
                "fig5_ablations",
            ):
                self.assertTrue((out_dir / f"{stem}.png").exists())
                self.assertTrue((out_dir / f"{stem}.pdf").exists())


if __name__ == "__main__":
    unittest.main()
