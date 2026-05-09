"""Create the finite-shot sweep supplement figure."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np

MM_TO_IN = 1.0 / 25.4
NATURE_SINGLE_COLUMN_IN = 89.0 * MM_TO_IN

METHODS = ("baseline", "residual_onestep", "gms_rfc")
METHOD_LABELS = {
    "baseline": "QRC baseline",
    "residual_onestep": "Residual feedback",
    "gms_rfc": "GMS-RFC",
}
METHOD_COLORS = {
    "baseline": "#6C757D",
    "residual_onestep": "#D55E00",
    "gms_rfc": "#0072B2",
}
METHOD_MARKERS = {
    "baseline": "o",
    "residual_onestep": "s",
    "gms_rfc": "^",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 6.5,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 450,
    }
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shot-root",
        type=Path,
        default=REPO_ROOT
        / "outputs"
        / "server_shot_sweep_ising_dt030_seed0_ema010_ridge1e4",
        help="Root containing by_shots/s*/by_method/<method>/ising_dt030 records.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "paper_draft"
        / "figures_v2"
        / "figureS6_shot_sweep.pdf",
        help="Output PDF path. A PNG companion is also written.",
    )
    return parser.parse_args()


def _read_mean_nmse(path: Path) -> float:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return float(rows[0]["mean_nmse"])


def load_shot_sweep(root: Path) -> dict[str, dict[int, float]]:
    data: dict[str, dict[int, float]] = {method: {} for method in METHODS}
    for method in METHODS:
        for record_path in sorted((root / "by_shots").glob(f"s*/by_method/{method}/ising_dt030/sweep_records.csv")):
            shot_dir = record_path.relative_to(root).parts[1]
            shots = int(shot_dir.removeprefix("s"))
            data[method][shots] = _read_mean_nmse(record_path)
    missing = {
        method: sorted(set().union(*(set(v) for v in data.values())) - set(values))
        for method, values in data.items()
    }
    if any(missing_values for missing_values in missing.values()):
        raise ValueError(f"Incomplete shot sweep: {missing}")
    return data


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.6, length=2.5, pad=2)
    ax.grid(False)


def make_figure(*, data: dict[str, dict[int, float]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    shots = sorted(set().union(*(set(values) for values in data.values())))

    fig, ax = plt.subplots(figsize=(NATURE_SINGLE_COLUMN_IN, 2.35))
    for method in METHODS:
        values = [data[method][shot] for shot in shots]
        ax.plot(
            shots,
            values,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(shots)
    ax.set_xticklabels([str(shot) for shot in shots], rotation=25, ha="right")
    ax.set_xlabel("Measurement shots")
    ax.set_ylabel("Mean NMSE")
    ax.set_title("Finite-shot sweep, Ising dt=0.30")
    all_values = [value for values in data.values() for value in values.values()]
    ymin = max(0.0, min(all_values) - 0.002)
    ymax = max(all_values) + 0.002
    ax.set_ylim(ymin, ymax)
    ax.legend(frameon=False, loc="upper right", handlelength=1.4, borderaxespad=0.2)
    ax.text(
        0.02,
        0.04,
        "seed 0; EMA alpha=0.1, ridge beta=1e-4",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.2,
        color="#555555",
    )
    _style_axis(ax)
    fig.tight_layout(pad=0.2)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=450)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    data = load_shot_sweep(args.shot_root)
    make_figure(data=data, output=args.output)
    print(f"Saved: {args.output}")
    print(f"Saved: {args.output.with_suffix('.png')}")
    for method in METHODS:
        values = ", ".join(
            f"S{shot}={data[method][shot]:.6f}" for shot in sorted(data[method])
        )
        print(f"{method}: {values}")


if __name__ == "__main__":
    main()
