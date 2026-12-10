"""Reproducible JSON results ledger and publication-style paper figures.

Implements exact Noah Shutty (arXiv:2609.21376, Figs. 1 & 5) and NVIDIA
(arXiv:2607.10058, Figs. 8, 9, 11 & 12) plot conventions directly from
structured JSON evaluation records.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Iterable

from scipy.stats import beta as beta_dist
from scipy.stats import binomtest


def _require_matplotlib():
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to render figures (pip install matplotlib)"
        ) from exc

    return mpl, plt, Patch


REQUIRED_LEDGER_FIELDS = (
    "record_id",
    "iteration",
    "category",
    "pipeline_role",
    "label",
    "git_sha",
    "gpu",
    "distance",
    "rounds",
    "probability",
    "shots",
    "failures",
    "disjoint_seed_range",
    "timing_us_per_round",
)


def physical_qubits_488(distance: int) -> int:
    """Return total physical qubits (data + ancillas) for planar 4.8.8 distance d."""
    return (2 * distance * distance + 5 * distance - 5) // 2


def clopper_pearson_per_round(
    failures: int,
    shots: int,
    rounds: int,
    *,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute mod-2 per-round LER p_r = (1 - (1 - 2P)^(1/r)) / 2 and exact Clopper-Pearson bounds.

    Follows the standard QEC memory mod-2 parity convention used by Sinter,
    Noah Shutty (arXiv:2609.21376), and NVIDIA (arXiv:2607.10058). Returns
    (point_estimate, lower_bound, upper_bound), clamping P >= 0.5 cleanly to 0.5.
    Uses exact two-sided (1 - alpha) Clopper-Pearson bounds when failures > 0,
    and the exact one-sided (1 - alpha) upper bound 1 - alpha^(1/shots) when
    failures == 0. Uses -0.5 * expm1(log1p(-2*p)/r) to avoid catastrophic
    cancellation at ultra-low logical error rates.
    """
    if shots <= 0 or rounds <= 0:
        raise ValueError("shots and rounds must be positive")
    if not 0 <= failures <= shots:
        raise ValueError("failures must satisfy 0 <= failures <= shots")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    p_hat = failures / shots
    if failures == 0:
        p_lo = 0.0
        p_hi = float(beta_dist.ppf(1.0 - alpha, 1, shots))
    elif failures == shots:
        p_lo = float(beta_dist.ppf(alpha / 2.0, shots, 1))
        p_hi = 1.0
    else:
        p_lo = float(beta_dist.ppf(alpha / 2.0, failures, shots - failures + 1))
        p_hi = float(beta_dist.ppf(1.0 - alpha / 2.0, failures + 1, shots - failures))

    def _per_round(p: float) -> float:
        if p <= 0.0:
            return 0.0
        if p >= 0.5:
            return 0.5
        return -0.5 * math.expm1(math.log1p(-2.0 * p) / rounds)

    return _per_round(p_hat), _per_round(p_lo), _per_round(p_hi)


def exact_mcnemar_p(rescued: int, newly_failed: int) -> float:
    """Exact two-sided paired McNemar binomial p-value."""
    if rescued < 0 or newly_failed < 0:
        raise ValueError("rescued and newly_failed must be non-negative")
    total = rescued + newly_failed
    if total == 0:
        return 1.0
    return float(binomtest(min(rescued, newly_failed), total, 0.5).pvalue)


@dataclass(frozen=True)
class LedgerRecord:
    """Self-contained, auditable evaluation record for one (pipeline, d, p) measurement."""

    record_id: str
    iteration: str
    category: str  # "main" or "ablation"
    pipeline_role: str  # "standalone_bp", "our_neural_bp", "ablation"
    label: str
    git_sha: str
    gpu: str
    distance: int
    rounds: int
    probability: float
    shots: int
    failures: int
    disjoint_seed_range: str
    timing_ms_per_shot: dict[str, float]
    timing_us_per_round: dict[str, float]
    zero_shot: bool = False
    paired_rescued: int | None = None
    paired_newly_failed: int | None = None
    mcnemar_p: float | None = None
    bp_convergence_pct: float | None = None
    det_reduction: float | None = None
    sdr_factor: float | None = None
    cli_or_config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        per_round, lo, hi = clopper_pearson_per_round(self.failures, self.shots, self.rounds)
        payload = asdict(self)
        payload["physical_qubits_per_logical"] = physical_qubits_488(self.distance)
        payload["failure_rate"] = self.failures / self.shots
        payload["per_round_ler"] = per_round
        payload["per_round_ci95"] = [lo, hi]
        return payload


def write_ledger_record(record: LedgerRecord | dict, path: Path) -> Path:
    """Write a validated ledger record to JSON."""
    payload = record.to_dict() if isinstance(record, LedgerRecord) else dict(record)
    missing = [k for k in REQUIRED_LEDGER_FIELDS if k not in payload]
    if missing:
        raise ValueError(f"Ledger record missing required fields: {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_ledger_records(source: Path) -> list[dict]:
    """Load ledger records from a JSON file (list or dict) or a directory of JSON files."""
    source = Path(source)
    records: list[dict] = []
    if source.is_dir():
        paths = sorted(source.glob("*.json"))
    else:
        paths = [source]
    for path in paths:
        data = json.loads(path.read_text())
        if isinstance(data, list):
            records.extend(data)
        elif isinstance(data, dict) and "records" in data and isinstance(data["records"], list):
            records.extend(data["records"])
        elif isinstance(data, dict):
            records.append(data)
    for rec in records:
        ler, lo, hi = clopper_pearson_per_round(rec["failures"], rec["shots"], rec["rounds"])
        rec["per_round_ler"] = ler
        rec["per_round_ci95"] = [lo, hi]
        if "physical_qubits_per_logical" not in rec:
            rec["physical_qubits_per_logical"] = physical_qubits_488(rec["distance"])
    return records


def load_noah_plot_points(jsonl_path: Path, *, probability: float = 0.001) -> dict[str, list[dict]]:
    """Load Noah Shutty's published Figure 1 / Figure 5 planar code points from JSONL."""
    families: dict[str, list[dict]] = {"planar_surface": [], "planar_666": [], "planar_488": []}
    with Path(jsonl_path).open() as handle:
        for line in handle:
            row = json.loads(line)
            fam = row.get("family")
            if fam in families and math.isclose(float(row.get("p", -1.0)), probability, rel_tol=1e-6):
                if row.get("display_figure_1") or row.get("display_figure_5"):
                    families[fam].append(row)
    for fam in families:
        families[fam].sort(key=lambda r: r["physical_qubits_per_logical"])
    return families


def _apply_paper_style():
    mpl, plt, Patch = _require_matplotlib()
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9.6,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "grid.color": "#dde1e7",
        "grid.linewidth": 0.65,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.8,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#c0c0c0",
    })
    return mpl, plt, Patch


def _save_pair(fig, out_stem: Path) -> tuple[Path, Path]:
    _, plt, _ = _require_matplotlib()
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _plot_series_with_zero_bounds(
    ax: Any,
    xs: list[float],
    records: list[dict],
    *,
    color: str,
    marker: str,
    linestyle: str,
    label: str,
    zorder: int = 6,
    zero_text_offset: tuple[int, int] = (6, 4),
    annotate_zeros: bool = True,
) -> None:
    """Plot measured points with 95% Clopper-Pearson CIs; draw explicit upper-bound arrows for 0/N."""
    nz_x, nz_y, nz_lo, nz_hi = [], [], [], []
    zero_pts = []
    for x, r in zip(xs, records):
        ler = float(r["per_round_ler"])
        lo, hi = float(r["per_round_ci95"][0]), float(r["per_round_ci95"][1])
        if r["failures"] == 0:
            zero_pts.append((x, hi, r["shots"]))
        else:
            nz_x.append(x)
            nz_y.append(ler)
            nz_lo.append(max(0.0, ler - lo))
            nz_hi.append(max(0.0, hi - ler))
    if nz_x:
        ax.errorbar(
            nz_x, nz_y, yerr=[nz_lo, nz_hi],
            fmt=marker + linestyle, color=color, markersize=6.0,
            capsize=3.0, elinewidth=1.1, linewidth=1.8, label=label, zorder=zorder,
        )
    for idx, (zx, zhi, zshots) in enumerate(zero_pts):
        use_lbl = label if (not nz_x and idx == 0) else None
        ax.errorbar(
            [zx], [zhi], yerr=[[zhi * 0.45], [0.0]], uplims=True,
            fmt="v", color=color, markersize=6.2, capsize=3.2, elinewidth=1.1,
            label=use_lbl, zorder=zorder + 1,
        )
        if annotate_zeros:
            ax.annotate(
                f"0/{zshots:,}\n(95% UB)",
                xy=(zx, zhi), xytext=zero_text_offset, textcoords="offset points",
                fontsize=7.3, color=color, fontweight="bold",
            )


def plot_noah_qubit_scaling(
    records: Iterable[dict],
    out_stem: Path,
    *,
    noah_points_path: Path | None = None,
    probability: float = 0.001,
) -> tuple[Path, Path]:
    """Generate Noah Fig. 1 / Fig. 5 comparison: LER/round vs physical qubits q/k (sqrt scale)."""
    mpl, plt, _ = _apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.6), constrained_layout=True)
    sq = math.sqrt

    if noah_points_path is not None and Path(noah_points_path).exists():
        noah = load_noah_plot_points(noah_points_path, probability=probability)
        specs = [
            ("planar_surface", "Surface code (Noah paper, Tesseract)", "#6fa3e0", "D", 1.35, 0.72, 3),
            ("planar_666", "6.6.6 color code (Noah paper, Tesseract)", "#e8a838", "h", 1.35, 0.72, 3),
            ("planar_488", "4.8.8 color code (Noah paper, Tesseract)", "#a81c22", "*", 2.1, 1.0, 5),
        ]
        for fam, lbl, col, mk, lw, alpha, zo in specs:
            rows = [r for r in noah[fam] if r["logical_error_rate_per_round_per_logical"] > 0]
            if not rows:
                continue
            xs = [sq(r["physical_qubits_per_logical"]) for r in rows]
            ys = [r["logical_error_rate_per_round_per_logical"] for r in rows]
            los = [y - r["interval95"][0] for y, r in zip(ys, rows)]
            his = [r["interval95"][1] - y for y, r in zip(ys, rows)]
            ms = 9.0 if mk == "*" else 5.0
            ax.errorbar(xs, ys, yerr=[los, his], fmt=mk + "-", color=col, alpha=alpha,
                        linewidth=lw, markersize=ms, capsize=2.5, elinewidth=0.9, label=lbl, zorder=zo)
            if len(xs) >= 2:
                slope = (math.log10(ys[-1]) - math.log10(ys[-2])) / (xs[-1] - xs[-2])
                x_ext = sq(460)
                y_ext = 10 ** (math.log10(ys[-1]) + slope * (x_ext - xs[-1]))
                ax.plot([xs[-1], x_ext], [ys[-1], y_ext], color=col, linestyle="--", linewidth=lw * 0.85, alpha=alpha * 0.8)

    main_recs = [
        r for r in records
        if r.get("category") == "main" and math.isclose(float(r["probability"]), probability, rel_tol=1e-6)
    ]
    bp_recs = sorted([r for r in main_recs if r["pipeline_role"] == "standalone_bp"], key=lambda r: r["distance"])
    nn_recs = sorted([r for r in main_recs if r["pipeline_role"] == "our_neural_bp"], key=lambda r: r["distance"])

    if bp_recs:
        _plot_series_with_zero_bounds(
            ax, [sq(r["physical_qubits_per_logical"]) for r in bp_recs], bp_recs,
            color="#333333", marker="o", linestyle="--",
            label="4.8.8: Standalone Algorithmic GPU BP", zorder=6,
        )
    if nn_recs:
        _plot_series_with_zero_bounds(
            ax, [sq(r["physical_qubits_per_logical"]) for r in nn_recs], nn_recs,
            color="#0b8a5f", marker="s", linestyle="-",
            label=nn_recs[-1].get("label", "4.8.8: Our Neural Pre-Decoder + GPU BP"), zorder=7,
        )

    tick_qs = [16, 64, 144, 256, 400]
    ax.set_xticks([sq(q) for q in tick_qs])
    ax.set_xticklabels([str(q) for q in tick_qs])
    ax.set_xlim(sq(12), sq(500))
    ax.set_yscale("log")
    ax.autoscale(axis="y")
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(max(1e-10, y_lo * 0.5), min(1.0, y_hi * 2.2))
    ax.set_xlabel(r"Physical qubits per logical qubit, $q/k$ (square-root scale)")
    ax.set_ylabel("Logical error rate per logical qubit per round")
    ax.set_title(f"Planar 4.8.8 at p = {probability:g} (SI1000): Noah's Paper vs. GPU BP vs. Ours", fontweight="bold", pad=8)
    ax.grid(True, which="major", alpha=0.65)
    ax.grid(True, which="minor", alpha=0.22, linestyle=":")
    ax.legend(loc="lower left", fontsize=7.5)
    return _save_pair(fig, out_stem)


def plot_ler_vs_physical_error(
    records: Iterable[dict],
    out_stem: Path,
) -> tuple[Path, Path]:
    """Generate NVIDIA Fig. 8 style plot: per-round LER vs physical error rate p by distance."""
    mpl, plt, _ = _apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)

    main_recs = [r for r in records if r.get("category") == "main"]
    distances = sorted({int(r["distance"]) for r in main_recs})
    palette = ["#1f77b4", "#ff7f0e", "#0b8a5f", "#9467bd", "#a81c22"]

    for idx, d in enumerate(distances):
        col = palette[idx % len(palette)]
        bp = sorted([r for r in main_recs if r["distance"] == d and r["pipeline_role"] == "standalone_bp"],
                    key=lambda r: r["probability"])
        nn = sorted([r for r in main_recs if r["distance"] == d and r["pipeline_role"] == "our_neural_bp"],
                    key=lambda r: r["probability"])
        if bp:
            _plot_series_with_zero_bounds(
                ax, [r["probability"] * 1e3 for r in bp], bp,
                color=col, marker="o", linestyle="--",
                label=f"d={d}: Standalone GPU BP", zorder=5,
                annotate_zeros=not nn,
            )
        if nn:
            zs = " (zero-shot)" if any(r.get("zero_shot") for r in nn) else ""
            z_off = (7, -14) if d == 15 else (7, 6)
            _plot_series_with_zero_bounds(
                ax, [r["probability"] * 1e3 for r in nn], nn,
                color=col, marker="s", linestyle="-",
                label=f"d={d}: Ours + GPU BP{zs}", zorder=6,
                zero_text_offset=z_off,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    p_vals = sorted({round(float(r["probability"]) * 1e3, 4) for r in main_recs})
    if p_vals:
        ax.set_xticks(p_vals)
        ax.set_xticklabels([f"{v:g}" for v in p_vals])
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel(r"Physical error rate, $p$ ($\times 10^{-3}$)")
    ax.set_ylabel("Logical error rate / round (95% Clopper-Pearson CI)")
    ax.set_title("Logical error rate per round vs. physical error rate (NVIDIA Fig. 8 axes)", fontweight="bold", pad=8)
    ax.grid(True, which="major", alpha=0.65)
    ax.grid(True, which="minor", alpha=0.22, linestyle=":")
    ax.legend(loc="lower right", fontsize=7.5)
    return _save_pair(fig, out_stem)


def plot_ler_vs_runtime(
    records: Iterable[dict],
    out_stem: Path,
    *,
    noah_points_path: Path | None = None,
    tesseract_us_per_round_d15: float | None = None,
) -> tuple[Path, Path]:
    """Generate NVIDIA Fig. 12 style plot: per-round LER vs runtime (us/round) at p=0.001 & p=0.003."""
    mpl, plt, _ = _apply_paper_style()
    main_recs = [r for r in records if r.get("category") == "main"]
    probs = sorted({float(r["probability"]) for r in main_recs})
    selected_ps = [p for p in (0.001, 0.003) if any(math.isclose(p, q, rel_tol=1e-6) for q in probs)]
    if not selected_ps:
        selected_ps = probs[:2]
    if not selected_ps:
        fig, _ = plt.subplots(figsize=(5.5, 4.1), constrained_layout=True)
        return _save_pair(fig, out_stem)

    fig, axes = plt.subplots(1, len(selected_ps), figsize=(4.9 * len(selected_ps), 4.1), constrained_layout=True)
    if len(selected_ps) == 1:
        axes = [axes]

    noah_d15 = None
    if noah_points_path is not None and Path(noah_points_path).exists():
        pts = load_noah_plot_points(noah_points_path, probability=0.001)["planar_488"]
        for row in pts:
            if row["distance"] == 15:
                noah_d15 = row

    for ax, p_val in zip(axes, selected_ps):
        sub = [r for r in main_recs if math.isclose(float(r["probability"]), p_val, rel_tol=1e-6)]
        bp = sorted([r for r in sub if r["pipeline_role"] == "standalone_bp"], key=lambda r: r["distance"])
        nn = sorted([r for r in sub if r["pipeline_role"] == "our_neural_bp"], key=lambda r: r["distance"])

        if bp:
            xs = [float(r["timing_us_per_round"]["total"]) for r in bp]
            _plot_series_with_zero_bounds(
                ax, xs, bp, color="#333333", marker="o", linestyle="--",
                label="Standalone Algorithmic GPU BP", zorder=5,
                zero_text_offset=(8, 9),
            )
            for x, r in zip(xs, bp):
                y = float(r["per_round_ler"]) if r["failures"] > 0 else float(r["per_round_ci95"][1])
                off = (8, -13) if r["failures"] == 0 else (6, 4)
                ax.annotate(f"d={r['distance']}", xy=(x, y), xytext=off, textcoords="offset points",
                            fontsize=7.5, color="#333333")
        if nn:
            xs = [float(r["timing_us_per_round"]["total"]) for r in nn]
            _plot_series_with_zero_bounds(
                ax, xs, nn, color="#0b8a5f", marker="s", linestyle="-",
                label=nn[-1].get("label", "Our Neural Pre-Decoder + GPU BP"), zorder=6,
                annotate_zeros=False,
            )
            for x, r in zip(xs, nn):
                y = float(r["per_round_ler"]) if r["failures"] > 0 else float(r["per_round_ci95"][1])
                tag = f"d={r['distance']}*" if r.get("zero_shot") else f"d={r['distance']}"
                if r["failures"] == 0:
                    if r["distance"] == 15:
                        ax.annotate(f"{tag}\n0/{r['shots']:,} UB", xy=(x, y), xytext=(-14, -36),
                                    textcoords="offset points", fontsize=7.0, color="#0b8a5f", fontweight="bold")
                    else:
                        ax.annotate(f"{tag}\n0/{r['shots']:,} UB", xy=(x, y), xytext=(-38, 8),
                                    textcoords="offset points", fontsize=7.0, color="#0b8a5f", fontweight="bold")
                else:
                    off = (-24, -10) if r["distance"] == 11 else (5, -12)
                    ax.annotate(tag, xy=(x, y), xytext=off, textcoords="offset points",
                                fontsize=7.5, color="#0b8a5f", fontweight="bold")

        if math.isclose(p_val, 0.001, rel_tol=1e-6) and noah_d15 is not None and tesseract_us_per_round_d15:
            y = noah_d15["logical_error_rate_per_round_per_logical"]
            lo = y - noah_d15["interval95"][0]
            hi = noah_d15["interval95"][1] - y
            ax.errorbar(
                [tesseract_us_per_round_d15], [y], yerr=[[lo], [hi]],
                fmt="*", color="#a81c22", markersize=10.0, capsize=3.0, elinewidth=1.1,
                label="Noah paper: Tesseract (CPU, d=15)", zorder=7,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        x_lo, x_hi = ax.get_xlim()
        ax.set_xlim(x_lo * 0.72, x_hi * 1.55)
        ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlabel(r"End-to-end decoding runtime ($\mu$s / round)")
        ax.set_ylabel("Logical error rate per round")
        ax.set_title(f"p = {p_val:g} (lower-left is better)", pad=6)
        ax.grid(True, which="major", alpha=0.65)
        ax.grid(True, which="minor", alpha=0.22, linestyle=":")
        ax.legend(loc="best", fontsize=7.3)

    fig.suptitle("End-to-end per-round LER vs. runtime (NVIDIA Fig. 12 axes)", fontsize=10.6, fontweight="bold")
    return _save_pair(fig, out_stem)


def plot_runtime_bars(
    records: Iterable[dict],
    out_stem: Path,
    *,
    tesseract_us_per_round_d15: float | None = None,
    probabilities: tuple[float, ...] | None = None,
) -> tuple[Path, Path]:
    """Generate NVIDIA Fig. 11 style log-scale stacked runtime bars (us/round)."""
    mpl, plt, Patch = _apply_paper_style()
    fig, ax = plt.subplots(figsize=(9.2, 4.1), constrained_layout=True)

    main_recs = [r for r in records if r.get("category") == "main"]
    all_keys = sorted({(int(r["distance"]), float(r["probability"])) for r in main_recs})
    if probabilities is not None:
        keys = [k for k in all_keys if any(math.isclose(k[1], p, rel_tol=1e-6) for p in probabilities)]
    elif len(all_keys) > 8:
        keys = [k for k in all_keys if any(math.isclose(k[1], p, rel_tol=1e-6) for p in (0.001, 0.003))]
    else:
        keys = all_keys

    bar_w = 0.28
    x_centers = []
    x_labels = []
    x_cur = 0.0
    used_bp = False
    used_nn = False
    used_soft = False
    used_jobs = False
    used_tess = False
    for d, p_val in keys:
        bp = [r for r in main_recs if r["distance"] == d and math.isclose(r["probability"], p_val, rel_tol=1e-6) and r["pipeline_role"] == "standalone_bp"]
        nn = [r for r in main_recs if r["distance"] == d and math.isclose(r["probability"], p_val, rel_tol=1e-6) and r["pipeline_role"] == "our_neural_bp"]
        if not bp and not nn:
            continue
        start_x = x_cur
        raw_tot = float(bp[0]["timing_us_per_round"]["total"]) if bp else None
        if raw_tot is not None:
            ax.bar(x_cur, raw_tot, width=bar_w, color="#555555", edgecolor="#222222", linewidth=0.75, zorder=3)
            used_bp = True
            x_cur += bar_w
        if nn:
            t = nn[0]["timing_us_per_round"]
            nn_u = float(t.get("nn", 0.0))
            bp_u = float(t.get("soft_bp", 0.0))
            osd_u = float(t.get("osd", t.get("jobs", 0.0)))
            is_osd = "osd" in t
            tot_u = float(t.get("total", nn_u + bp_u + osd_u))
            bottom = 0.0
            if nn_u > 0:
                ax.bar(x_cur, nn_u, width=bar_w, bottom=bottom, color="#0b8a5f", edgecolor="#222222", linewidth=0.7, zorder=3)
                used_nn = True
                bottom += nn_u
            if bp_u > 0:
                ax.bar(x_cur, bp_u, width=bar_w, bottom=bottom, color="#e67e22", edgecolor="#222222", linewidth=0.7, zorder=3)
                used_soft = True
                bottom += bp_u
            if osd_u > 0:
                ax.bar(x_cur, osd_u, width=bar_w, bottom=bottom, color="#c8c8c8", edgecolor="#222222", linewidth=0.7, zorder=3)
                used_jobs = "osd" if is_osd else "jobs"
                bottom += osd_u
            if raw_tot is not None and tot_u > 0:
                spd = raw_tot / tot_u
                ax.text(x_cur, tot_u * 1.15, f"{spd:.2f}x", ha="center", va="bottom",
                        fontsize=7.9, fontweight="bold", color="#0b8a5f")
            x_cur += bar_w
        if d == 15 and math.isclose(p_val, 0.001, rel_tol=1e-6) and tesseract_us_per_round_d15:
            ax.bar(x_cur, tesseract_us_per_round_d15, width=bar_w, color="#a81c22", alpha=0.88,
                   edgecolor="#222222", linewidth=0.75, zorder=3)
            ax.text(x_cur, tesseract_us_per_round_d15 * 1.15, "CPU\nmedian", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold", color="#a81c22")
            used_tess = True
            x_cur += bar_w
        x_centers.append((start_x + x_cur - bar_w) / 2.0)
        x_labels.append(f"d={d}\np={p_val:g}")
        x_cur += 0.42

    ax.set_yscale("log")
    y_bot, y_top = ax.get_ylim()
    ax.set_ylim(min(1.0, max(y_bot, 0.1)), max(y_top * 3.2, (tesseract_us_per_round_d15 or 100.0) * 3.2))
    ax.set_xticks(x_centers)
    ax.set_xticklabels(x_labels, fontsize=8.6)
    ax.set_ylabel(r"Runtime ($\mu$s / round)")
    ax.set_title("End-to-end decoding runtime per syndrome round (NVIDIA Fig. 11 axes)", fontweight="bold", pad=8)
    ax.grid(True, axis="y", which="major", alpha=0.65)
    ax.grid(True, axis="y", which="minor", alpha=0.22, linestyle=":")
    handles = []
    if used_bp:
        handles.append(Patch(facecolor="#555555", edgecolor="#222222", label="Standalone Algorithmic GPU BP"))
    if used_nn:
        handles.append(Patch(facecolor="#0b8a5f", edgecolor="#222222", label="CNN pre-decoder (GPU)"))
    if used_soft:
        handles.append(Patch(facecolor="#e67e22", edgecolor="#222222", label="Unified GPU Soft-Prior BP"))
    if used_jobs:
        lbl = "Unified GPU OSD-CS" if used_jobs == "osd" else "CUDA-Q JOBS fallback (GPU)"
        handles.append(Patch(facecolor="#c8c8c8", edgecolor="#222222", label=lbl))
    if used_tess:
        handles.append(Patch(facecolor="#a81c22", edgecolor="#222222", label="Noah paper: Tesseract (CPU)"))
    if handles:
        ax.legend(handles=handles, loc="upper left", ncol=2, fontsize=7.3)
    return _save_pair(fig, out_stem)


def plot_ablation_comparison(
    records: Iterable[dict],
    out_stem: Path,
    *,
    title: str = "Internal Ablations (Strictly Separate from Main Comparison)",
) -> tuple[Path, Path]:
    """Plot internal representation / architecture / handoff ablations split cleanly by regime."""
    mpl, plt, _ = _apply_paper_style()
    ab_recs = [r for r in records if r.get("category") == "ablation"]
    probs = sorted({round(float(r["probability"]), 5) for r in ab_recs})
    if not probs:
        fig, ax = plt.subplots(figsize=(7.6, 4.3), constrained_layout=True)
        return _save_pair(fig, out_stem)

    fig, axes = plt.subplots(1, len(probs), figsize=(5.2 * len(probs), 4.2), constrained_layout=True)
    if len(probs) == 1:
        axes = [axes]

    palette = ["#0b8a5f", "#1f77b4", "#d55e00", "#8172b3", "#a81c22", "#595959"]
    markers = ["s", "o", "D", "^", "v", "*"]
    for ax, p_val in zip(axes, probs):
        sub = sorted(
            [r for r in ab_recs if math.isclose(float(r["probability"]), p_val, rel_tol=1e-6)],
            key=lambda r: (r["distance"], r["timing_us_per_round"]["total"]),
        )
        for idx, rec in enumerate(sub):
            col = palette[idx % len(palette)]
            mk = markers[idx % len(markers)]
            x = float(rec["timing_us_per_round"]["total"])
            ler = float(rec["per_round_ler"])
            lo, hi = float(rec["per_round_ci95"][0]), float(rec["per_round_ci95"][1])
            if rec["failures"] == 0:
                ax.errorbar([x], [hi], yerr=[[hi * 0.45], [0.0]], uplims=True, fmt="v",
                            color=col, markersize=6.5, capsize=3.0, label=rec["label"])
            else:
                ax.errorbar([x], [ler], yerr=[[max(0.0, ler - lo)], [max(0.0, hi - ler)]],
                            fmt=mk, color=col, markersize=6.5, capsize=3.0, label=rec["label"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        x_lo, x_hi = ax.get_xlim()
        x_lo_new, x_hi_new = x_lo * 0.75, x_hi * 1.35
        ax.set_xlim(x_lo_new, x_hi_new)
        if x_hi_new / max(x_lo_new, 1e-12) < 5.0:
            ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)))
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_xlabel(r"End-to-end decoding runtime ($\mu$s / round)")
        ax.set_ylabel("Logical error rate / round (95% CI)")
        ax.set_title(f"p = {p_val:g} (lower-left is better)", pad=6)
        ax.grid(True, which="major", alpha=0.65)
        ax.grid(True, which="minor", alpha=0.22, linestyle=":")
        ax.legend(loc="best", fontsize=7.0)

    fig.suptitle(title, fontsize=10.5, fontweight="bold")
    return _save_pair(fig, out_stem)
