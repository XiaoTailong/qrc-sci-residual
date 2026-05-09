"""Plot long controlled-data experiments with train_length=3000."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np


METHODS = ("baseline", "residual_onestep", "gms_rfc", "esn_10", "esn_50", "esn_100")
METHOD_LABELS = {
    "baseline": "QRC baseline",
    "residual_onestep": "Residual feedback",
    "gms_rfc": "GMS-RFC",
    "esn_10": "ESN-10",
    "esn_50": "ESN-50",
    "esn_100": "ESN-100",
}
METHOD_COLORS = {
    "baseline": "#6C757D",
    "residual_onestep": "#D55E00",
    "gms_rfc": "#0072B2",
    "esn_10": "#CC79A7",
    "esn_50": "#E69F00",
    "esn_100": "#009E73",
}
TASK_LABELS = {
    "synthetic_nmts_hard": "Synthetic NMTS hard",
    "ising_dt030": "Ising dt=0.30",
    "ising_dt080": "Ising dt=0.80",
}


def _base_task(task_label: str) -> str:
    if "_L" in task_label:
        return task_label.split("_L", 1)[0]
    return task_label


def _load_records(results_root: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(results_root.glob("by_method/*/*/sweep_records.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                task_label = row.get("task_label") or path.parent.name
                records.append(
                    {
                        "task_label": task_label,
                        "task": _base_task(task_label),
                        "method": row["method"],
                        "seed": int(row["seed"]),
                        "tau_f": int(row["tau_f"]),
                        "nmse": float(row["nmse"]),
                    }
                )
    return records


def _mean_sem(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.nan, np.nan
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


def _seed_means(records: list[dict], *, task: str, method: str) -> dict[int, float]:
    by_seed: dict[int, list[float]] = {}
    for row in records:
        if row["task"] == task and row["method"] == method:
            by_seed.setdefault(row["seed"], []).append(row["nmse"])
    return {seed: float(np.mean(values)) for seed, values in by_seed.items()}


def _tau_stats(records: list[dict], *, task: str, method: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau_values = sorted(
        {row["tau_f"] for row in records if row["task"] == task and row["method"] == method}
    )
    means: list[float] = []
    sems: list[float] = []
    for tau in tau_values:
        values = [
            row["nmse"]
            for row in records
            if row["task"] == task and row["method"] == method and row["tau_f"] == tau
        ]
        mean, sem = _mean_sem(values)
        means.append(mean)
        sems.append(sem)
    return np.asarray(tau_values), np.asarray(means), np.asarray(sems)


def _available_tasks(records: list[dict]) -> tuple[str, ...]:
    ordered = tuple(task for task in TASK_LABELS if any(row["task"] == task for row in records))
    extra = tuple(sorted({row["task"] for row in records} - set(ordered)))
    return ordered + extra


def _available_methods(records: list[dict]) -> tuple[str, ...]:
    ordered = tuple(method for method in METHODS if any(row["method"] == method for row in records))
    extra = tuple(sorted({row["method"] for row in records} - set(ordered)))
    return ordered + extra


def plot_mean_bars(records: list[dict], output_path: Path) -> None:
    tasks = _available_tasks(records)
    methods = _available_methods(records)
    if not tasks or not methods:
        raise ValueError("No long-sequence records available for plotting")

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    x = np.arange(len(tasks))
    width = min(0.13, 0.78 / max(1, len(methods)))
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width

    for method_index, method in enumerate(methods):
        means: list[float] = []
        sems: list[float] = []
        for task in tasks:
            mean, sem = _mean_sem(list(_seed_means(records, task=task, method=method).values()))
            means.append(mean)
            sems.append(sem)
        ax.bar(
            x + offsets[method_index],
            means,
            width=width,
            yerr=sems,
            capsize=2.5,
            color=METHOD_COLORS.get(method, "#999999"),
            edgecolor="white",
            linewidth=0.7,
            label=METHOD_LABELS.get(method, method),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS.get(task, task) for task in tasks], rotation=18, ha="right")
    ax.set_ylabel("Mean NMSE")
    ax.set_title("Controlled long-sequence benchmark, train length 3000")
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=len(methods), frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=450, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_horizon_curves(records: list[dict], output_path: Path) -> None:
    tasks = _available_tasks(records)
    methods = _available_methods(records)
    if not tasks or not methods:
        raise ValueError("No long-sequence records available for plotting")

    fig, axes = plt.subplots(1, len(tasks), figsize=(5.0 * len(tasks), 4.2), squeeze=False)
    for ax, task in zip(axes.reshape(-1), tasks):
        for method in methods:
            tau, mean, sem = _tau_stats(records, task=task, method=method)
            if tau.size == 0:
                continue
            color = METHOD_COLORS.get(method, "#999999")
            ax.plot(tau, mean, marker="o", linewidth=1.8, color=color, label=METHOD_LABELS.get(method, method))
            ax.fill_between(tau, np.maximum(mean - sem, 1e-12), mean + sem, color=color, alpha=0.15)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Prediction horizon $\tau_f$")
        ax.set_ylabel("NMSE")
        ax.set_title(TASK_LABELS.get(task, task))
        ax.grid(True, which="both", color="#DDDDDD", linewidth=0.6)

    handles, labels = axes.reshape(-1)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(methods), frameon=False)
    fig.suptitle("Long-horizon behavior on controllable generated tasks", y=0.98)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.92))
    fig.savefig(output_path, dpi=450, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_table(records: list[dict], output_path: Path) -> None:
    tasks = _available_tasks(records)
    methods = _available_methods(records)
    lines = [
        "# Controlled Long-Sequence Results",
        "",
        "Values are mean +/- SEM across seeds after averaging NMSE over prediction horizons.",
        "",
    ]
    header = ["Task", *[METHOD_LABELS.get(method, method) for method in methods], "Best"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for task in tasks:
        cells = [TASK_LABELS.get(task, task)]
        method_means: dict[str, float] = {}
        for method in methods:
            mean, sem = _mean_sem(list(_seed_means(records, task=task, method=method).values()))
            method_means[method] = mean
            cells.append("NA" if np.isnan(mean) else f"{mean:.4f} +/- {sem:.4f}")
        best = min(
            (method for method in methods if not np.isnan(method_means[method])),
            key=lambda method: method_means[method],
            default="",
        )
        cells.append(METHOD_LABELS.get(best, best))
        lines.append("| " + " | ".join(cells) + " |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "long_sequence_controlled",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "paper_draft" / "long_sequence",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records(args.results_root)
    if not records:
        raise SystemExit(f"No long-sequence records found under {args.results_root}")

    plot_mean_bars(records, args.output_dir / "figure_long_sequence_mean_nmse.png")
    print(f"Wrote {args.output_dir / 'figure_long_sequence_mean_nmse.png'}")
    plot_horizon_curves(records, args.output_dir / "figure_long_sequence_horizon.png")
    print(f"Wrote {args.output_dir / 'figure_long_sequence_horizon.png'}")
    write_table(records, args.output_dir / "table_long_sequence.md")
    print(f"Wrote {args.output_dir / 'table_long_sequence.md'}")


if __name__ == "__main__":
    main()
