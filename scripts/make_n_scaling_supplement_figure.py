"""Create the supplementary QRC reservoir-size scaling figure."""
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
        "--scaling-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_n_qubit_scaling",
        help="Root containing N*/ising_dt030 sweep outputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "paper_draft" / "figures_v2" / "figureS5_n_scaling.pdf",
        help="Output PDF path. A PNG companion is also written.",
    )
    parser.add_argument(
        "--complete-n",
        type=str,
        default="4,6,8,10",
        help="Comma-separated N values to include in the complete three-method comparison.",
    )
    return parser.parse_args()


def _read_mean_nmse(path: Path, method: str) -> float:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    values = [
        float(row["mean_nmse"])
        for row in rows
        if row.get("method") == method and row.get("seed") == "0"
    ]
    if not values:
        raise FileNotFoundError(f"No seed-0 {method} rows in {path}")
    return float(values[0])


def _record_path(root: Path, n_qubits: int, method: str) -> Path:
    learned_path = (
        root
        / "learned_cpu"
        / f"N{n_qubits}"
        / "ising_dt030"
        / method
        / "sweep_records.csv"
    )
    if learned_path.exists():
        return learned_path
    return root / f"N{n_qubits}" / "ising_dt030" / "sweep_records.csv"


def load_scaling_data(root: Path, n_values: tuple[int, ...]) -> dict[str, list[float]]:
    data = {method: [] for method in METHODS}
    for n_qubits in n_values:
        for method in METHODS:
            path = _record_path(root, n_qubits, method)
            data[method].append(_read_mean_nmse(path, method))
    return data


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.6, length=2.5, pad=2)
    ax.grid(False)


def make_figure(*, data: dict[str, list[float]], n_values: tuple[int, ...], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(NATURE_SINGLE_COLUMN_IN, 2.35))
    for method in METHODS:
        ax.plot(
            n_values,
            data[method],
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )

    ax.set_xlabel("Reservoir qubits, N")
    ax.set_ylabel("Mean NMSE")
    ax.set_xticks(n_values)
    ax.set_title("Ising dt=0.30")
    ax.set_ylim(0.0, max(max(values) for values in data.values()) * 1.12)
    ax.legend(frameon=False, loc="upper right", handlelength=1.4, borderaxespad=0.2)
    ax.text(
        0.02,
        0.04,
        "seed 0; complete comparison for N <= 10",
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
    n_values = tuple(int(item) for item in args.complete_n.split(",") if item.strip())
    data = load_scaling_data(args.scaling_root, n_values)
    make_figure(data=data, n_values=n_values, output=args.output)
    print(f"Saved: {args.output}")
    print(f"Saved: {args.output.with_suffix('.png')}")
    for method in METHODS:
        values = ", ".join(f"N{n}={value:.6f}" for n, value in zip(n_values, data[method], strict=True))
        print(f"{method}: {values}")


if __name__ == "__main__":
    main()
