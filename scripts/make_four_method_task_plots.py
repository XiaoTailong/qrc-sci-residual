"""Generate one four-method comparison plot per paper task.

The four plotted methods are:
  1. baseline
  2. residual_onestep (QEC feedback)
  3. gms_rfc
  4. A fixed ESN baseline, esn_10 by default
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np

TASK_DISPLAY_NAMES = {
    "ising_dt030": "Ising hard case (dt=0.30)",
    "ising_dt080": "Ising hard case (dt=0.80)",
    "ecg200": "ECG200 (concatenated beats)",
    "ecg200_beatcurve": "ECG200 (single-beat curves)",
    "power_demand": "Italy Power Demand",
    "power_demand_daycurve": "Italy Power Demand (daily curves)",
    "etth1": "ETTh1 Oil Temperature",
    "synthetic_nmts": "Synthetic NMTS",
    "synthetic_nmts_easy": "Synthetic NMTS (easy)",
    "synthetic_nmts_medium": "Synthetic NMTS (medium)",
    "synthetic_nmts_hard": "Synthetic NMTS (hard)",
}

METHOD_ORDER = ("baseline", "residual_onestep", "gms_rfc", "esn")
METHOD_LABELS = {
    "baseline": "QRC baseline",
    "residual_onestep": "QEC feedback",
    "gms_rfc": "GMS-RFC",
    "esn": "ESN",
}
METHOD_COLORS = {
    "baseline": "#4c72b0",
    "residual_onestep": "#dd8452",
    "gms_rfc": "#2ca02c",
    "esn": "#8172b2",
}


def _load_records(paths: list[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                task = row.get("task_label") or path.parent.name
                records.append(
                    {
                        "task_label": task,
                        "dataset": row["dataset"],
                        "method": row["method"],
                        "seed": int(row["seed"]),
                        "tau_f": int(row["tau_f"]),
                        "nmse": float(row["nmse"]),
                    }
                )
    return records


def _collapse_methods(records: list[dict], *, esn_method: str) -> list[dict]:
    collapsed: list[dict] = []
    for row in records:
        method = row["method"]
        if method in ("baseline", "residual_onestep", "gms_rfc"):
            collapsed.append(dict(row))
        elif method == esn_method:
            item = dict(row)
            item["method"] = "esn"
            collapsed.append(item)
    return collapsed


def _aggregate(rows: list[dict], tau_values: list[int]) -> tuple[np.ndarray, np.ndarray]:
    per_tau = []
    for tau in tau_values:
        vals = [row["nmse"] for row in rows if row["tau_f"] == tau]
        per_tau.append(vals)
    means = np.asarray([np.mean(vals) if vals else np.nan for vals in per_tau])
    sems = np.asarray(
        [
            np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            for vals in per_tau
        ]
    )
    return means, sems


def _plot_task(
    records: list[dict],
    *,
    task: str,
    esn_method: str,
    output_path: Path,
) -> None:
    task_rows = [row for row in records if row["task_label"] == task]
    tau_values = sorted({row["tau_f"] for row in task_rows})

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for method in METHOD_ORDER:
        method_rows = [row for row in task_rows if row["method"] == method]
        if not method_rows:
            continue
        means, sems = _aggregate(method_rows, tau_values)
        label = METHOD_LABELS[method]
        if method == "esn":
            label = f"ESN ({esn_method.removeprefix('esn_')} nodes)"
        color = METHOD_COLORS[method]
        ax.plot(tau_values, means, marker="o", linewidth=2.0, color=color, label=label)
        ax.fill_between(
            tau_values,
            np.maximum(means - sems, 1e-12),
            means + sems,
            color=color,
            alpha=0.18,
            linewidth=0,
        )

    ax.set_yscale("log")
    ax.set_xlabel(r"Prediction horizon $\tau_f$")
    ax.set_ylabel("NMSE")
    ax.set_title(TASK_DISPLAY_NAMES.get(task, task))
    ax.grid(True, which="both", color="#cccccc", linewidth=0.5)
    ax.legend(fontsize=9, framealpha=1.0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def _plot_combined(
    records: list[dict],
    *,
    esn_method: str,
    output_path: Path,
) -> None:
    tasks = [task for task in TASK_DISPLAY_NAMES if any(r["task_label"] == task for r in records)]
    if not tasks:
        return

    n_tasks = len(tasks)
    if n_tasks == 1:
        ncols = 1
    elif n_tasks <= 4:
        ncols = 2
    else:
        ncols = 3
    nrows = (n_tasks + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.8 * ncols, 4.3 * nrows),
        squeeze=False,
    )
    axes_flat = [axis for row in axes for axis in row]

    for ax, task in zip(axes_flat, tasks):
        task_rows = [row for row in records if row["task_label"] == task]
        tau_values = sorted({row["tau_f"] for row in task_rows})
        for method in METHOD_ORDER:
            method_rows = [row for row in task_rows if row["method"] == method]
            if not method_rows:
                continue
            means, sems = _aggregate(method_rows, tau_values)
            label = METHOD_LABELS[method]
            if method == "esn":
                label = f"ESN ({esn_method.removeprefix('esn_')} nodes)"
            color = METHOD_COLORS[method]
            ax.plot(tau_values, means, marker="o", linewidth=2.0, color=color, label=label)
            ax.fill_between(
                tau_values,
                np.maximum(means - sems, 1e-12),
                means + sems,
                color=color,
                alpha=0.18,
                linewidth=0,
            )
        ax.set_yscale("log")
        ax.set_xlabel(r"Prediction horizon $\tau_f$")
        ax.set_ylabel("NMSE")
        ax.set_title(TASK_DISPLAY_NAMES.get(task, task))
        ax.grid(True, which="both", color="#cccccc", linewidth=0.5)
        ax.legend(fontsize=8, framealpha=1.0)

    for ax in axes_flat[len(tasks) :]:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--esn-method",
        choices=["esn_10", "esn_50", "esn_100"],
        default="esn_10",
        help="Fixed ESN method to plot as the fourth method.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records(args.inputs)
    records = _collapse_methods(records, esn_method=args.esn_method)

    tasks = [task for task in TASK_DISPLAY_NAMES if any(r["task_label"] == task for r in records)]
    for task in tasks:
        output_path = args.output_dir / f"figure_4methods_{task}.png"
        _plot_task(
            records,
            task=task,
            esn_method=args.esn_method,
            output_path=output_path,
        )
        print(f"{task}: esn_method={args.esn_method} -> {output_path}")

    combined_path = args.output_dir / "figure_4methods_all_tasks.png"
    _plot_combined(records, esn_method=args.esn_method, output_path=combined_path)
    print(f"combined -> {combined_path}")


if __name__ == "__main__":
    main()
