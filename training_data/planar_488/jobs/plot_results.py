"""CLI to deterministically regenerate paper-style figures from JSON ledger records."""

from __future__ import annotations

import argparse
from pathlib import Path

from training_data.planar_488.plotting import (
    load_ledger_records,
    plot_ablation_comparison,
    plot_ler_vs_physical_error,
    plot_ler_vs_runtime,
    plot_noah_qubit_scaling,
    plot_runtime_bars,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True, help="JSON file or directory of ledger records")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for PNG and PDF figures")
    parser.add_argument("--noah-points", type=Path, default=None, help="Optional Noah plot_points.jsonl path")
    parser.add_argument("--probability", type=float, default=0.001, help="Primary noise rate for Noah Fig. 1 plot")
    parser.add_argument(
        "--tesseract-us-per-round-d15", type=float, default=None,
        help="Optional measured CPU Tesseract runtime (us/round) at d=15, p=0.001",
    )
    args = parser.parse_args(argv)

    records = load_ledger_records(args.ledger)
    if not records:
        raise ValueError(f"No ledger records found in {args.ledger}")
    args.out.mkdir(parents=True, exist_ok=True)

    main_recs = [r for r in records if r.get("category") == "main"]
    ab_recs = [r for r in records if r.get("category") == "ablation"]

    written = []
    if main_recs:
        written.extend(plot_noah_qubit_scaling(
            main_recs, args.out / "fig1_noah_qubit_scaling",
            noah_points_path=args.noah_points, probability=args.probability,
        ))
        written.extend(plot_ler_vs_physical_error(main_recs, args.out / "fig2_ler_vs_p"))
        written.extend(plot_ler_vs_runtime(
            main_recs, args.out / "fig3_ler_vs_runtime",
            noah_points_path=args.noah_points,
            tesseract_us_per_round_d15=args.tesseract_us_per_round_d15,
        ))
        written.extend(plot_runtime_bars(
            main_recs, args.out / "fig4_runtime_bars",
            tesseract_us_per_round_d15=args.tesseract_us_per_round_d15,
        ))
    if ab_recs:
        written.extend(plot_ablation_comparison(ab_recs, args.out / "fig5_ablations"))

    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
