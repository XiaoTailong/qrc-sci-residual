"""Make the main-text long-sequence summary figure.

Completed baseline/ESN cells are loaded from CSV files. Learned-feedback jobs
may still be running; for those cells, the figure uses only completed seed
entries found in the latest logs and marks them as partial estimates.
"""
from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


MM_TO_IN = 1.0 / 25.4
NATURE_DOUBLE_COLUMN_IN = 183.0 * MM_TO_IN
NATURE_MAX_HEIGHT_IN = 170.0 * MM_TO_IN
RESULTS_ROOT = REPO_ROOT / "outputs" / "long_sequence_controlled"
OUTPUT_DIR = REPO_ROOT / "paper_draft" / "long_sequence"

TASKS = (
    ("synthetic_nmts_hard", "Synthetic hard"),
    ("ising_dt030", "Ising dt=0.30"),
    ("ising_dt080", "Ising dt=0.80"),
)
TASK_DIRS = {
    "synthetic_nmts_hard": "synthetic_nmts_hard_L3000_T1000_tau100",
    "ising_dt030": "ising_dt030_L3000_T1000_tau100",
    "ising_dt080": "ising_dt080_L3000_T1000_tau100",
}
METHODS = ("baseline", "residual_onestep", "gms_rfc", "esn_10", "esn_50", "esn_100")
METHOD_LABELS = {
    "baseline": "QRC",
    "residual_onestep": "Residual",
    "gms_rfc": "GMS-RFC",
    "esn_10": "ESN-10",
    "esn_50": "ESN-50",
    "esn_100": "ESN-100",
}
METHOD_COLORS = {
    "baseline": "#6F7478",
    "residual_onestep": "#D55E00",
    "gms_rfc": "#0072B2",
    "esn_10": "#B65A8D",
    "esn_50": "#E69F00",
    "esn_100": "#009E73",
}
PROXY_METHODS = {"residual_onestep", "gms_rfc"}


@dataclass(frozen=True)
class Metric:
    mean: float
    sem: float
    n: int
    proxy: bool = False


def _mean_sem(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.nan, np.nan
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


def _load_csv_metric(method: str, task: str) -> Metric | None:
    task_dir = TASK_DIRS[task]
    path = RESULTS_ROOT / "by_method" / method / task_dir / "sweep_records.csv"
    if not path.exists():
        return None

    by_seed: dict[int, list[float]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            by_seed.setdefault(int(row["seed"]), []).append(float(row["nmse"]))
    seed_means = [float(np.mean(values)) for values in by_seed.values()]
    mean, sem = _mean_sem(seed_means)
    return Metric(mean=mean, sem=sem, n=len(seed_means), proxy=False)


def _load_log_proxy_metric(method: str, task: str) -> Metric | None:
    task_dir = TASK_DIRS[task]
    log_path = RESULTS_ROOT / "logs" / f"{task_dir}_{method}.log"
    if not log_path.exists():
        return None

    text = log_path.read_text(encoding="utf-8")
    matches = re.findall(
        rf"\[\s*\d+/10\]\s+dataset=.*?method={re.escape(method)}\s+seed=(\d+)\s*\n"
        r"\s*mean_nmse=([0-9.]+)",
        text,
    )
    if not matches:
        return None

    by_seed = {int(seed): float(mean_nmse) for seed, mean_nmse in matches}
    values = [by_seed[seed] for seed in sorted(by_seed)]
    mean, sem = _mean_sem(values)
    return Metric(mean=mean, sem=sem, n=len(values), proxy=True)


def _load_metric(method: str, task: str) -> Metric:
    metric = _load_csv_metric(method, task)
    if metric is not None:
        return metric
    metric = _load_log_proxy_metric(method, task)
    if metric is not None:
        return metric
    raise FileNotFoundError(f"No long-sequence metric found for {method=} {task=}")


def _relative_metrics() -> dict[tuple[str, str], Metric]:
    raw = {(task, method): _load_metric(method, task) for task, _ in TASKS for method in METHODS}
    relative: dict[tuple[str, str], Metric] = {}
    for task, _ in TASKS:
        baseline = raw[(task, "baseline")]
        for method in METHODS:
            metric = raw[(task, method)]
            relative[(task, method)] = Metric(
                mean=metric.mean / baseline.mean,
                sem=metric.sem / baseline.mean,
                n=metric.n,
                proxy=metric.proxy,
            )
    return relative


def _add_panel_labels(axes) -> None:
    for index, ax in enumerate(np.asarray(axes, dtype=object).reshape(-1)):
        label = chr(ord('a') + index)
        ax.text(
            -0.08,
            1.06,
            label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )


def _style_axis(ax) -> None:
    ax.grid(False)
    ax.tick_params(axis="both", which="major", length=2.2, width=0.55, pad=1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.6)


def make_figure(output_stem: Path) -> None:
    metrics = _relative_metrics()

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 6,
            "axes.titlesize": 7,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, len(TASKS), figsize=(NATURE_DOUBLE_COLUMN_IN, 2.35), sharey=True)
    x = np.arange(len(METHODS))

    for ax, (task, task_label) in zip(axes, TASKS):
        values = [metrics[(task, method)].mean for method in METHODS]
        errors = [metrics[(task, method)].sem for method in METHODS]
        colors = [METHOD_COLORS[method] for method in METHODS]
        bars = ax.bar(
            x,
            values,
            width=0.68,
            yerr=errors,
            capsize=1.8,
            color=colors,
            edgecolor="none",
            linewidth=0.0,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            zorder=3,
        )

        for method, bar in zip(METHODS, bars):
            metric = metrics[(task, method)]
            if metric.proxy:
                bar.set_alpha(0.58)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + metric.sem + 0.015,
                    f"n={metric.n}",
                    ha="center",
                    va="bottom",
                    fontsize=5.2,
                    rotation=90,
                    color="#4A4A4A",
                )

        ax.axhline(1.0, color="#343A40", linestyle=(0, (2.6, 2.0)), linewidth=0.6, zorder=2)
        ax.set_title(task_label, pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[method] for method in METHODS], rotation=35, ha="right")
        ax.set_ylim(0.45, 1.28)
        _style_axis(ax)

    axes[0].set_ylabel("Relative NMSE")
    _add_panel_labels(axes)

    legend_handles = [
        Patch(facecolor="#777777", edgecolor="none", label="10-seed mean +/- SEM"),
        Patch(
            facecolor="#777777",
            edgecolor="none",
            alpha=0.58,
            label="partial log estimate",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncols=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        handlelength=1.2,
    )
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), pad=0.25, w_pad=0.8)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    make_figure(OUTPUT_DIR / "figure_long_sequence_maintext")
    print(f"Wrote {OUTPUT_DIR / 'figure_long_sequence_maintext.png'}")
    print(f"Wrote {OUTPUT_DIR / 'figure_long_sequence_maintext.pdf'}")


if __name__ == "__main__":
    main()
