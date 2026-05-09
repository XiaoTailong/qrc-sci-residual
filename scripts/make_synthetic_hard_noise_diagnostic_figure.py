"""Plot the synthetic hard-task low-shot noise diagnostic figure."""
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

CONDITIONS = (
    ("clean_exact", "Clean\nexact"),
    ("depol_q002_mc64", "Depol.\nq=0.02"),
    ("shots2048", "2048\nshots"),
    ("depol_q002_mc64_shots2048", "Depol. +\n2048 shots"),
)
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
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 6,
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 450,
    }
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_synthetic_nmts_hard_noise_seed0",
        help="Root containing by_condition/<condition>/by_method/<method> records.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "paper_draft"
        / "figures_v2"
        / "figureS7_synthetic_hard_lowshot_diagnostic.pdf",
        help="Output PDF path. A PNG companion and source CSV are also written.",
    )
    return parser.parse_args()


def _read_summary(path: Path) -> dict[str, str]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise ValueError(f"No rows in {path}")
    first = rows[0]
    return {
        "dataset": first["dataset"],
        "method": first["method"],
        "seed": first["seed"],
        "mean_nmse": first["mean_nmse"],
        "mean_log_nmse": first["mean_log_nmse"],
        "best_epoch": first.get("best_epoch", ""),
    }


def load_results(root: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for condition, _label in CONDITIONS:
        for method in METHODS:
            path = (
                root
                / "by_condition"
                / condition
                / "by_method"
                / method
                / "synthetic_nmts_hard"
                / "sweep_records.csv"
            )
            if not path.exists():
                raise FileNotFoundError(path)
            row = _read_summary(path)
            row["condition"] = condition
            records.append(row)
    return records


def write_source_data(records: list[dict[str, str]], output: Path) -> None:
    source_path = output.with_name(f"{output.stem}_source.csv")
    fieldnames = (
        "condition",
        "dataset",
        "method",
        "seed",
        "mean_nmse",
        "mean_log_nmse",
        "best_epoch",
    )
    with source_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow({field: row[field] for field in fieldnames})


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.6, length=2.5, pad=2)
    ax.grid(False)


def make_figure(records: list[dict[str, str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {
        (row["condition"], row["method"]): float(row["mean_nmse"])
        for row in records
    }
    x = np.arange(len(CONDITIONS), dtype=float)

    fig, ax = plt.subplots(figsize=(NATURE_SINGLE_COLUMN_IN, 2.45))
    ax.axvspan(1.5, 3.5, color="#F6E8C3", alpha=0.28, lw=0)
    ax.axhline(
        1.0,
        color="#8C8C8C",
        lw=0.8,
        ls=(0, (2.0, 2.0)),
        zorder=0,
    )

    for method in METHODS:
        y = [data[(condition, method)] for condition, _label in CONDITIONS]
        ax.plot(
            x,
            y,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
            zorder=3,
        )

    ax.text(
        0.98,
        1.005,
        "NMSE = 1",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=5.4,
        color="#6F6F6F",
    )
    ax.text(
        2.5,
        0.11,
        "finite-shot\ncollapse regime",
        ha="center",
        va="bottom",
        fontsize=5.5,
        color="#6B5B2A",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _condition, label in CONDITIONS])
    ax.set_xlim(-0.25, len(CONDITIONS) - 0.75)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Mean NMSE")
    ax.set_title("Synthetic hard task under depolarizing and low-shot readout")
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.98),
        handlelength=1.4,
        borderaxespad=0.0,
    )
    ax.text(
        0.02,
        0.04,
        "seed 0; depolarizing MC=64",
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
    records = load_results(args.results_root)
    make_figure(records, args.output)
    write_source_data(records, args.output)
    print(f"Saved: {args.output}")
    print(f"Saved: {args.output.with_suffix('.png')}")
    print(f"Saved: {args.output.with_name(args.output.stem + '_source.csv')}")
    for row in records:
        print(
            f"{row['condition']:28s} {row['method']:18s} "
            f"mean_nmse={float(row['mean_nmse']):.6f}"
        )


if __name__ == "__main__":
    main()
