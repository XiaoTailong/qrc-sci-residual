"""Generate task-family paper figures for the QRC residual-feedback study."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np

from qrc_sci_residual.config import ExperimentConfig
from qrc_sci_residual.data import (
    load_dataset,
    load_ecg200_beatcurves,
    resolve_synthetic_nmts_config,
)

MM_TO_IN = 1.0 / 25.4
NATURE_SINGLE_COLUMN_IN = 89.0 * MM_TO_IN
NATURE_DOUBLE_COLUMN_IN = 183.0 * MM_TO_IN
NATURE_MAX_HEIGHT_IN = 170.0 * MM_TO_IN

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 6.5,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "figure.titlesize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 2.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 450,
    }
)


TASK_FAMILIES = {
    "Synthetic NMTS": (
        "synthetic_nmts_easy",
        "synthetic_nmts_medium",
        "synthetic_nmts_hard",
    ),
    "Quantum Ising": ("ising_dt030", "ising_dt080"),
    "Real-world": ("ecg200_beatcurve", "etth1"),
}

ACTIVE_TASKS = (
    "synthetic_nmts_easy",
    "synthetic_nmts_medium",
    "synthetic_nmts_hard",
    "ising_dt030",
    "ising_dt080",
    "ecg200_beatcurve",
    "etth1",
)

HORIZON_TASKS = (
    "synthetic_nmts_hard",
    "ising_dt030",
    "ecg200_beatcurve",
    "etth1",
)

XY_FINAL_TASKS = ("long_xy_sr_dt030_s50", "long_xy_sr_dt060_s50")

MAIN_METHODS = ("baseline", "residual_onestep", "gms_rfc", "esn_10", "esn_50", "esn_100")
ALL_METHODS = (
    "baseline",
    "residual_onestep",
    "gms_rfc",
    "esn_10",
    "esn_50",
    "esn_100",
)
QRC_METHODS = ("residual_onestep", "gms_rfc")
NOISE_METHODS = ("baseline", "residual_onestep", "gms_rfc")
NOISE_TASK = "ising_dt030"
N_SCALING_METHODS = ("baseline", "residual_onestep", "gms_rfc")
N_SCALING_TASKS = ("synthetic_nmts_hard", "ising_dt030")

METHOD_LABELS = {
    "baseline": "QRC baseline",
    "residual_onestep": "Residual feedback",
    "gms_rfc": "GMS-RFC",
    "esn_10": "ESN-10",
    "esn_50": "ESN-50",
    "esn_100": "ESN-100",
}

SHORT_METHOD_LABELS = {
    "baseline": "QRC",
    "residual_onestep": "Residual",
    "gms_rfc": "GMS-RFC",
    "esn_10": "ESN-10",
    "esn_50": "ESN-50",
    "esn_100": "ESN-100",
}

TASK_LABELS = {
    "synthetic_nmts_easy": "Synthetic easy",
    "synthetic_nmts_medium": "Synthetic medium",
    "synthetic_nmts_hard": "Synthetic hard",
    "ising_dt030": "Ising dt=0.30",
    "ising_dt080": "Ising dt=0.80",
    "ecg200_beatcurve": "ECG200 beats",
    "etth1": "ETTh1",
    "long_xy_sr_dt030_s50": "XY alpha=2.5, dt=0.30",
    "long_xy_sr_dt060_s50": "XY alpha=2.5, dt=0.60",
}

METHOD_COLORS = {
    "baseline": "#6C757D",
    "residual_onestep": "#D55E00",
    "gms_rfc": "#0072B2",
    "esn_10": "#CC79A7",
    "esn_50": "#E69F00",
    "esn_100": "#009E73",
}


def _save_figure(fig, output_path: Path) -> None:
    fig.savefig(output_path, dpi=450, bbox_inches="tight", pad_inches=0.02)
    if output_path.suffix.lower() != ".pdf":
        fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)


def _style_axis(ax) -> None:
    ax.grid(False)
    ax.tick_params(axis="both", which="major", length=2.2, width=0.55, pad=1.5)
    ax.tick_params(axis="both", which="minor", length=1.4, width=0.45, pad=1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.6)


def _add_panel_labels(axes, *, x: float = -0.08, y: float = 1.06) -> None:
    flat_axes = np.asarray(axes, dtype=object).reshape(-1)
    for index, ax in enumerate(flat_axes):
        label = chr(ord('a') + index)
        ax.text(
            x,
            y,
            label,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="bottom",
        )


def _load_records(results_root: Path, tasks: tuple[str, ...], methods: tuple[str, ...]) -> list[dict]:
    records: list[dict] = []
    for method in methods:
        for task in tasks:
            path = results_root / "by_method" / method / task / "sweep_records.csv"
            if not path.exists():
                continue
            records.extend(_load_records_csv(path, default_task=task))
    return records


def _load_records_csv(path: Path, *, default_task: str | None = None) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(
                {
                    "task_label": row.get("task_label") or default_task or "",
                    "dataset": row["dataset"],
                    "method": row["method"],
                    "seed": int(row["seed"]),
                    "tau_f": int(row["tau_f"]),
                    "nmse": float(row["nmse"]),
                    "mse": float(row["mse"]),
                    "mean_nmse": float(row["mean_nmse"]),
                    "mean_log_nmse": float(row["mean_log_nmse"]),
                    "best_epoch": int(row.get("best_epoch", "0")),
                }
            )
    return records


def _load_noise_records(args: argparse.Namespace) -> list[dict]:
    if args.noise_results_root is not None:
        return _load_records(args.noise_results_root, (NOISE_TASK,), NOISE_METHODS)
    if args.noise_records.exists():
        return _load_records_csv(args.noise_records, default_task=NOISE_TASK)
    return []


def _load_noise_root(root: Path | None) -> list[dict]:
    if root is None or not root.exists():
        return []
    return _load_records(root, (NOISE_TASK,), NOISE_METHODS)


def _load_noise_log_proxy(root: Path | None, *, method: str, task: str) -> list[dict]:
    if root is None or not root.exists():
        return []
    log_path = root / "by_method" / method / "logs" / f"{task}.log"
    if not log_path.exists():
        return []

    text = log_path.read_text(encoding="utf-8")
    matches = re.findall(
        rf"\[\s*\d+/10\]\s+dataset=(\S+)\s+method={re.escape(method)}\s+seed=(\d+)\s*\n"
        r"\s*mean_nmse=([0-9.eE+-]+)\s+mean_log_nmse=([0-9.eE+-]+)\s+best_epoch=(\d+)",
        text,
    )
    records: list[dict] = []
    for dataset, seed, mean_nmse, mean_log_nmse, best_epoch in matches:
        records.append(
            {
                "task_label": task,
                "dataset": dataset,
                "method": method,
                "seed": int(seed),
                "tau_f": 0,
                "nmse": float(mean_nmse),
                "mse": float("nan"),
                "mean_nmse": float(mean_nmse),
                "mean_log_nmse": float(mean_log_nmse),
                "best_epoch": int(best_epoch),
                "proxy": True,
            }
        )
    return records


def _load_depol_only_records(args: argparse.Namespace) -> list[dict]:
    records = _load_noise_root(args.depol_only_results_root)
    if not args.depol_log_proxy:
        return records
    for method in NOISE_METHODS:
        if any(row["method"] == method for row in records):
            continue
        records.extend(_load_noise_log_proxy(args.depol_only_results_root, method=method, task=NOISE_TASK))
    return records


def _load_n_scaling_records(root: Path | None) -> list[dict]:
    if root is None or not root.exists():
        return []

    records: list[dict] = []
    for summary_path in sorted(root.rglob("sweep_summary.json")):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        n_qubits = payload.get("config", {}).get("n_qubits")
        if n_qubits is None:
            continue
        for item in payload.get("results", []):
            metrics = item.get("test_metrics", {})
            if "mean_nmse" not in metrics:
                continue
            records.append(
                {
                    "n_qubits": int(n_qubits),
                    "task_label": item.get("task_label") or item.get("dataset") or "",
                    "dataset": item.get("dataset") or "",
                    "method": item.get("method") or "",
                    "seed": int(item.get("seed", 0)),
                    "mean_nmse": float(metrics["mean_nmse"]),
                    "source": str(summary_path),
                }
            )
    return records


def _seed_means(records: list[dict], *, task: str, method: str) -> dict[int, float]:
    by_seed: dict[int, list[float]] = {}
    for row in records:
        if row["task_label"] == task and row["method"] == method:
            by_seed.setdefault(row["seed"], []).append(row["nmse"])
    return {seed: float(np.mean(values)) for seed, values in by_seed.items()}


def _available_methods(
    records: list[dict],
    *,
    tasks: tuple[str, ...],
    methods: tuple[str, ...],
) -> tuple[str, ...]:
    available: list[str] = []
    task_set = set(tasks)
    for method in methods:
        if any(row["method"] == method and row["task_label"] in task_set for row in records):
            available.append(method)
    return tuple(available)


def _missing_methods(
    records: list[dict],
    *,
    tasks: tuple[str, ...],
    methods: tuple[str, ...],
) -> tuple[str, ...]:
    available = set(_available_methods(records, tasks=tasks, methods=methods))
    return tuple(method for method in methods if method not in available)


def _mean_sem(values: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.nan, np.nan
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


def _tau_stats(records: list[dict], *, task: str, method: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau_values = sorted(
        {row["tau_f"] for row in records if row["task_label"] == task and row["method"] == method}
    )
    means: list[float] = []
    sems: list[float] = []
    for tau in tau_values:
        values = [
            row["nmse"]
            for row in records
            if row["task_label"] == task and row["method"] == method and row["tau_f"] == tau
        ]
        mean, sem = _mean_sem(values)
        means.append(mean)
        sems.append(sem)
    return np.asarray(tau_values), np.asarray(means), np.asarray(sems)


def _task_method_stats(
    records: list[dict],
    *,
    tasks: tuple[str, ...],
    methods: tuple[str, ...],
) -> dict[str, dict[str, tuple[float, float]]]:
    stats: dict[str, dict[str, tuple[float, float]]] = {}
    for task in tasks:
        stats[task] = {}
        for method in methods:
            seed_values = list(_seed_means(records, task=task, method=method).values())
            stats[task][method] = _mean_sem(seed_values)
    return stats


def _n_scaling_stats(
    records: list[dict],
    *,
    task: str,
    method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_values = sorted(
        {
            row["n_qubits"]
            for row in records
            if row["task_label"] == task and row["method"] == method
        }
    )
    means: list[float] = []
    sems: list[float] = []
    for n_qubits in n_values:
        values = [
            row["mean_nmse"]
            for row in records
            if row["task_label"] == task
            and row["method"] == method
            and row["n_qubits"] == n_qubits
        ]
        mean, sem = _mean_sem(values)
        means.append(mean)
        sems.append(sem)
    return np.asarray(n_values), np.asarray(means), np.asarray(sems)


def _standardize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    std = float(arr.std())
    if std < 1e-12:
        std = 1.0
    return (arr - float(arr.mean())) / std


def _autocorrelation(values: np.ndarray, max_lag: int = 80) -> np.ndarray:
    arr = _standardize(values)
    corr = np.correlate(arr, arr, mode="full")[arr.size - 1 :]
    corr = corr / max(abs(float(corr[0])), 1e-12)
    return corr[: max_lag + 1]


def _plot_series(
    ax,
    values: np.ndarray,
    *,
    label: str,
    color: str,
    alpha: float = 1.0,
    offset: float = 0.0,
) -> None:
    arr = _standardize(values)
    x = np.linspace(0.0, 1.0, arr.size)
    ax.plot(x, arr + float(offset), linewidth=1.7, color=color, alpha=alpha, label=label)


def _load_ising_trace(time_step: float) -> np.ndarray:
    cfg = replace(ExperimentConfig(), ising_time_step=time_step)
    _, series = load_dataset("ising_nonintegrable", cfg, seed=0)
    return np.asarray(series[:320], dtype=np.float64)


def _load_ising_inputs(time_step: float, *, regime: str) -> np.ndarray:
    from qrc_sci_residual.data import load_ising_series

    cfg = replace(ExperimentConfig(), ising_time_step=time_step)
    inputs, _ = load_ising_series(regime=regime, config=cfg, seed=0)
    return np.asarray(inputs, dtype=np.float64)


def _power_spectrum(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = _standardize(values)
    spectrum = np.fft.rfft(arr)
    power = np.abs(spectrum) ** 2
    freq = np.fft.rfftfreq(arr.size, d=1.0)
    freq = freq[1:]
    power = power[1:]
    total = float(power.sum())
    if total <= 1e-12:
        power = np.zeros_like(power)
    else:
        power = power / total
    return freq, power


def _spectral_entropy(values: np.ndarray) -> tuple[float, float]:
    _, power = _power_spectrum(values)
    positive = power[power > 0.0]
    if positive.size <= 1:
        return 0.0, 1.0
    entropy = -float(np.sum(positive * np.log(positive))) / float(np.log(power.size))
    effective_support = float(np.exp(entropy * np.log(power.size)))
    return entropy, effective_support


def _decorrelation_lag(values: np.ndarray, *, max_lag: int = 80) -> int | None:
    corr = _autocorrelation(values, max_lag=max_lag)
    threshold = float(np.exp(-1.0))
    for lag, value in enumerate(corr[1:], start=1):
        if abs(float(value)) < threshold:
            return lag
    return None


def _load_synthetic_trace(task: str) -> np.ndarray:
    cfg = resolve_synthetic_nmts_config(task, ExperimentConfig())
    _, series = load_dataset(task, cfg, seed=0)
    return np.asarray(series[:320], dtype=np.float64)


def _load_etth1_trace() -> np.ndarray:
    _, series = load_dataset("etth1", ExperimentConfig(), seed=0)
    return np.asarray(series[:320], dtype=np.float64)


def _load_ecg_traces() -> np.ndarray:
    train, _ = load_ecg200_beatcurves(config=ExperimentConfig(), seed=0)
    return np.asarray(train[:8], dtype=np.float64)


def plot_dataset_landscape(output_path: Path) -> None:
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(NATURE_DOUBLE_COLUMN_IN, NATURE_MAX_HEIGHT_IN),
    )

    synthetic = {
        "easy": (_load_synthetic_trace("synthetic_nmts_easy"), "#56B4E9"),
        "medium": (_load_synthetic_trace("synthetic_nmts_medium"), "#0072B2"),
        "hard": (_load_synthetic_trace("synthetic_nmts_hard"), "#003B5C"),
    }
    ising = {
        "dt=0.30": (_load_ising_trace(0.30), "#D55E00"),
        "dt=0.80": (_load_ising_trace(0.80), "#E69F00"),
    }
    ecg_traces = _load_ecg_traces()
    etth1 = _load_etth1_trace()

    groups = [
        ("Synthetic NMTS", synthetic),
        ("Quantum Ising", ising),
        (
            "Real-world",
            {
                "ECG beats": (ecg_traces.reshape(-1), "#009E73"),
                "ETTh1": (etth1, "#CC79A7"),
            },
        ),
    ]

    for row_index, (group_name, series_map) in enumerate(groups):
        ax_trace, ax_hist, ax_acf = axes[row_index]
        synthetic_offsets = {"easy": 3.0, "medium": 0.0, "hard": -3.0}
        for label, (values, color) in series_map.items():
            if group_name == "Real-world" and label == "ECG beats":
                for beat_index, beat in enumerate(ecg_traces[:6]):
                    _plot_series(
                        ax_trace,
                        beat,
                        label="ECG beats" if beat_index == 0 else "_nolegend_",
                        color=color,
                        alpha=0.35,
                    )
            elif group_name == "Synthetic NMTS":
                _plot_series(
                    ax_trace,
                    np.asarray(values)[:320],
                    label=label,
                    color=color,
                    offset=synthetic_offsets[label],
                )
            else:
                _plot_series(ax_trace, np.asarray(values)[:320], label=label, color=color)
            standardized = _standardize(values)
            ax_hist.hist(
                standardized,
                bins=36,
                density=True,
                histtype="step",
                linewidth=1.8,
                color=color,
                label=label,
            )
            acf = _autocorrelation(values, max_lag=80)
            ax_acf.plot(np.arange(acf.size), acf, linewidth=1.8, color=color, label=label)

        if group_name == "Synthetic NMTS":
            ax_trace.set_title("Controlled synthetic traces")
            ax_trace.set_ylabel("z-score + offset")
            ax_trace.text(
                0.02,
                0.04,
                "increasing noise, trend, interaction",
                transform=ax_trace.transAxes,
                fontsize=5.5,
                color="#333333",
            )
        else:
            ax_trace.set_title(f"{group_name} traces")
            ax_trace.set_ylabel("z-score")
        ax_trace.set_xlabel("Normalized time")
        ax_hist.set_title("Value distribution")
        ax_hist.set_xlabel("z-score")
        ax_hist.set_ylabel("Density")
        ax_acf.set_title("Autocorrelation")
        ax_acf.set_xlabel("Lag")
        ax_acf.set_ylabel("ACF")
        for axis in (ax_trace, ax_hist, ax_acf):
            _style_axis(axis)
            axis.legend(fontsize=6, frameon=False, handlelength=1.4)

    _add_panel_labels(axes, x=-0.10, y=1.05)
    fig.tight_layout(pad=0.35, w_pad=0.9, h_pad=1.1)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_ising_diagnostics(output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(NATURE_DOUBLE_COLUMN_IN, 4.3))
    time_steps = (0.30, 0.80)
    colors = {0.30: "#D55E00", 0.80: "#E69F00"}
    reference_color = "#5B6770"

    for row_index, time_step in enumerate(time_steps):
        nonintegrable = _load_ising_inputs(time_step, regime="nonintegrable")
        integrable = _load_ising_inputs(time_step, regime="integrable")
        color = colors[time_step]
        ax_trace, ax_acf, ax_spec = axes[row_index]

        trace = _standardize(nonintegrable[:320])
        ax_trace.plot(np.arange(trace.size), trace, linewidth=1.6, color=color)
        ax_trace.set_title(fr"Ising trace, $dt={time_step:.2f}$")
        ax_trace.set_xlabel("Anchor index")
        ax_trace.set_ylabel("z-score")

        nonintegrable_acf = _autocorrelation(nonintegrable, max_lag=60)
        integrable_acf = _autocorrelation(integrable, max_lag=60)
        lag_nonintegrable = _decorrelation_lag(nonintegrable, max_lag=60)
        lag_integrable = _decorrelation_lag(integrable, max_lag=60)
        ax_acf.plot(
            np.arange(nonintegrable_acf.size),
            nonintegrable_acf,
            linewidth=1.8,
            color=color,
            label=r"$h_z=-0.5$",
        )
        ax_acf.plot(
            np.arange(integrable_acf.size),
            integrable_acf,
            linewidth=1.5,
            linestyle="--",
            color=reference_color,
            label=r"$h_z=0$ reference",
        )
        ax_acf.axhline(np.exp(-1.0), color="#AAAAAA", linewidth=0.8, linestyle=":")
        ax_acf.axhline(-np.exp(-1.0), color="#AAAAAA", linewidth=0.8, linestyle=":")
        ax_acf.set_title("Autocorrelation decay")
        ax_acf.set_xlabel("Lag")
        ax_acf.set_ylabel("ACF")
        ax_acf.text(
            0.98,
            0.06,
            rf"$\ell_e={lag_nonintegrable}$ vs. {lag_integrable}",
            transform=ax_acf.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.5,
            color="#333333",
        )

        freq_nonintegrable, power_nonintegrable = _power_spectrum(nonintegrable)
        freq_integrable, power_integrable = _power_spectrum(integrable)
        entropy, support = _spectral_entropy(nonintegrable)
        reference_entropy, reference_support = _spectral_entropy(integrable)
        ax_spec.semilogy(
            freq_nonintegrable,
            np.maximum(power_nonintegrable, 1e-8),
            linewidth=1.8,
            color=color,
            label=rf"$S_{{spec}}={entropy:.3f}$, $N_{{eff}}={support:.1f}$",
        )
        ax_spec.semilogy(
            freq_integrable,
            np.maximum(power_integrable, 1e-8),
            linewidth=1.5,
            linestyle="--",
            color=reference_color,
            label=rf"ref. $S_{{spec}}={reference_entropy:.3f}$, $N_{{eff}}={reference_support:.1f}$",
        )
        ax_spec.set_title("Normalized power spectrum")
        ax_spec.set_xlabel("Frequency / sample")
        ax_spec.set_ylabel("Power")
        ax_spec.set_ylim(1e-6, 1.0)

        for axis in (ax_trace, ax_acf, ax_spec):
            _style_axis(axis)
        ax_acf.legend(fontsize=5.8, frameon=False, loc="upper right", handlelength=1.4)
        ax_spec.legend(fontsize=5.5, frameon=False, loc="upper right", handlelength=1.4)

    _add_panel_labels(axes, x=-0.10, y=1.06)
    fig.tight_layout(pad=0.35, w_pad=0.9, h_pad=1.0)
    _save_figure(fig, output_path)
    plt.close(fig)


def _plot_task_family_bars(
    ax,
    records: list[dict],
    *,
    tasks: tuple[str, ...],
    methods: tuple[str, ...],
    title: str,
    show_ylabel: bool = True,
) -> None:
    stats = _task_method_stats(records, tasks=tasks, methods=methods)
    x = np.arange(len(tasks))
    width = min(0.15, 0.80 / max(1, len(methods)))
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width
    for method_index, method in enumerate(methods):
        means = [stats[task][method][0] for task in tasks]
        sems = [stats[task][method][1] for task in tasks]
        ax.bar(
            x + offsets[method_index],
            means,
            width=width,
            yerr=sems,
            color=METHOD_COLORS[method],
            edgecolor="none",
            linewidth=0.0,
            capsize=1.8,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            label=SHORT_METHOD_LABELS[method],
        )
    ax.set_title(title)
    ax.set_xticks(x)
    rotation = 28 if len(tasks) > 2 else 18
    ax.set_xticklabels([TASK_LABELS[task] for task in tasks], rotation=rotation, ha="right")
    if show_ylabel:
        ax.set_ylabel("Mean NMSE")
    _style_axis(ax)


def _plot_task_horizon_panel(
    ax,
    records: list[dict],
    *,
    task: str,
    methods: tuple[str, ...],
    title: str,
    show_ylabel: bool = True,
) -> None:
    for method in methods:
        tau, mean, sem = _tau_stats(records, task=task, method=method)
        if tau.size == 0:
            continue
        color = METHOD_COLORS[method]
        ax.plot(tau, mean, marker="o", color=color, label=SHORT_METHOD_LABELS[method])
        ax.fill_between(tau, np.maximum(mean - sem, 1e-12), mean + sem, color=color, alpha=0.12)
    ax.set_title(title)
    ax.set_yscale("log")
    ax.set_xlabel(r"Prediction horizon $\tau_f$")
    if show_ylabel:
        ax.set_ylabel("NMSE")
    _style_axis(ax)


def _plot_qrc_gain_panel(
    ax,
    records: list[dict],
    *,
    tasks: tuple[str, ...],
    title: str,
) -> None:
    y = np.arange(len(tasks))
    height = 0.34
    offsets = {"residual_onestep": -height / 2.0, "gms_rfc": height / 2.0}
    for method in QRC_METHODS:
        means: list[float] = []
        sems: list[float] = []
        for task in tasks:
            base = _seed_means(records, task=task, method="baseline")
            comp = _seed_means(records, task=task, method=method)
            shared = sorted(set(base) & set(comp))
            improvements = [
                100.0 * (base[seed] - comp[seed]) / max(base[seed], 1e-12)
                for seed in shared
            ]
            mean, sem = _mean_sem(improvements)
            means.append(mean)
            sems.append(sem)
        ax.barh(
            y + offsets[method],
            means,
            height=height,
            xerr=sems,
            color=METHOD_COLORS[method],
            edgecolor="none",
            linewidth=0.0,
            capsize=1.8,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            label=SHORT_METHOD_LABELS[method],
        )
    ax.axvline(0.0, color="#333333", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([TASK_LABELS[task] for task in tasks])
    ax.invert_yaxis()
    ax.set_xlabel("Improvement over QRC (%)")
    ax.set_title(title)
    _style_axis(ax)


def plot_synthetic_results(records: list[dict], output_path: Path) -> None:
    tasks = TASK_FAMILIES["Synthetic NMTS"]
    methods = _available_methods(records, tasks=tasks, methods=MAIN_METHODS)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(NATURE_DOUBLE_COLUMN_IN, 2.35),
        gridspec_kw={"width_ratios": [1.05, 1.10, 1.0]},
    )
    _plot_task_family_bars(
        axes[0],
        records,
        tasks=tasks,
        methods=methods,
        title="Mean error",
    )
    _plot_task_horizon_panel(
        axes[1],
        records,
        task="synthetic_nmts_hard",
        methods=methods,
        title="Horizon dependence",
    )
    _plot_qrc_gain_panel(axes[2], records, tasks=tasks, title="QRC gain")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=6, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.2)
    _add_panel_labels(axes, x=-0.09, y=1.06)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), pad=0.25, w_pad=0.8)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_ising_results(records: list[dict], output_path: Path) -> None:
    tasks = TASK_FAMILIES["Quantum Ising"]
    methods = _available_methods(records, tasks=tasks, methods=MAIN_METHODS)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(NATURE_DOUBLE_COLUMN_IN, 2.35),
        gridspec_kw={"width_ratios": [1.0, 1.10, 1.0]},
    )
    _plot_task_family_bars(
        axes[0],
        records,
        tasks=tasks,
        methods=methods,
        title="Mean error",
    )
    _plot_task_horizon_panel(
        axes[1],
        records,
        task="ising_dt030",
        methods=methods,
        title=r"Horizon, $dt=0.30$",
    )
    _plot_qrc_gain_panel(axes[2], records, tasks=tasks, title="QRC gain")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=6, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.2)
    _add_panel_labels(axes, x=-0.09, y=1.06)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), pad=0.25, w_pad=0.8)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_real_world_results(records: list[dict], output_path: Path) -> None:
    tasks = TASK_FAMILIES["Real-world"]
    methods = _available_methods(records, tasks=tasks, methods=MAIN_METHODS)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(NATURE_DOUBLE_COLUMN_IN, 2.35),
        gridspec_kw={"width_ratios": [1.0, 1.10, 1.0]},
    )
    _plot_task_family_bars(
        axes[0],
        records,
        tasks=tasks,
        methods=methods,
        title="Mean error",
    )
    _plot_task_horizon_panel(
        axes[1],
        records,
        task="etth1",
        methods=methods,
        title="ETTh1 horizon",
    )
    _plot_qrc_gain_panel(axes[2], records, tasks=tasks, title="QRC gain")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=6, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.2)
    _add_panel_labels(axes, x=-0.09, y=1.06)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), pad=0.25, w_pad=0.8)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_n_scaling(records: list[dict], output_path: Path) -> None:
    if not records:
        raise ValueError("No N-scaling records available")

    tasks = tuple(
        task
        for task in N_SCALING_TASKS
        if any(row["task_label"] == task for row in records)
    )
    if not tasks:
        raise ValueError("N-scaling records do not contain supported task labels")

    width = NATURE_DOUBLE_COLUMN_IN if len(tasks) > 1 else NATURE_SINGLE_COLUMN_IN
    fig, axes = plt.subplots(1, len(tasks), figsize=(width, 2.3), squeeze=False)
    flat_axes = axes.reshape(-1)
    for ax, task in zip(flat_axes, tasks):
        for method in N_SCALING_METHODS:
            n_values, means, sems = _n_scaling_stats(records, task=task, method=method)
            if n_values.size == 0:
                continue
            color = METHOD_COLORS[method]
            ax.errorbar(
                n_values,
                means,
                yerr=sems,
                marker="o",
                linewidth=1.0,
                capsize=1.8,
                color=color,
                label=SHORT_METHOD_LABELS[method],
            )
        ax.set_title(TASK_LABELS.get(task, task))
        ax.set_xlabel("Reservoir qubits N")
        ax.set_ylabel("Mean NMSE")
        ax.set_xticks(sorted({row["n_qubits"] for row in records if row["task_label"] == task}))
        _style_axis(ax)
    handles, labels = flat_axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncols=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.2)
    _add_panel_labels(flat_axes, x=-0.09, y=1.06)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), pad=0.25, w_pad=0.8)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_grouped_performance(records: list[dict], output_path: Path) -> None:
    methods = _available_methods(records, tasks=ACTIVE_TASKS, methods=MAIN_METHODS)
    if not methods:
        raise ValueError("No records available for Figure 2 main methods")
    fig, axes = plt.subplots(1, 3, figsize=(NATURE_DOUBLE_COLUMN_IN, 2.45), sharey=False)
    width = min(0.16, 0.80 / max(1, len(methods)))
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width

    for ax, (family, tasks) in zip(axes, TASK_FAMILIES.items()):
        x = np.arange(len(tasks))
        for method_index, method in enumerate(methods):
            means: list[float] = []
            sems: list[float] = []
            for task in tasks:
                seed_means = list(_seed_means(records, task=task, method=method).values())
                mean, sem = _mean_sem(seed_means)
                means.append(mean)
                sems.append(sem)
            ax.bar(
                x + offsets[method_index],
                means,
                width=width,
                yerr=sems,
                color=METHOD_COLORS[method],
                edgecolor="none",
                linewidth=0.0,
                capsize=1.8,
                error_kw={"elinewidth": 0.6, "capthick": 0.6},
                label=METHOD_LABELS[method],
            )
        ax.set_title(family)
        ax.set_xticks(x)
        ax.set_xticklabels([TASK_LABELS[task] for task in tasks], rotation=28, ha="right")
        ax.set_ylabel("Mean NMSE")
        _style_axis(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncols=len(methods),
        fontsize=6,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        handlelength=1.2,
    )
    _add_panel_labels(axes, x=-0.09, y=1.06)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), pad=0.25, w_pad=0.8)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_horizon_curves(records: list[dict], output_path: Path) -> None:
    methods = _available_methods(records, tasks=HORIZON_TASKS, methods=MAIN_METHODS)
    fig, axes = plt.subplots(2, 2, figsize=(NATURE_DOUBLE_COLUMN_IN, 4.8), sharex=True)
    for ax, task in zip(axes.reshape(-1), HORIZON_TASKS):
        for method in methods:
            tau, mean, sem = _tau_stats(records, task=task, method=method)
            if tau.size == 0:
                continue
            color = METHOD_COLORS[method]
            ax.plot(tau, mean, marker="o", linewidth=1.0, color=color, label=METHOD_LABELS[method])
            ax.fill_between(tau, np.maximum(mean - sem, 1e-12), mean + sem, color=color, alpha=0.12)
        ax.set_title(TASK_LABELS[task])
        ax.set_yscale("log")
        ax.set_xlabel(r"Prediction horizon $\tau_f$")
        ax.set_ylabel("NMSE")
        _style_axis(ax)
        ax.legend(fontsize=5.8, frameon=False, handlelength=1.2)

    _add_panel_labels(axes, x=-0.09, y=1.06)
    fig.tight_layout(pad=0.35, w_pad=0.8, h_pad=1.0)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_qrc_improvement(records: list[dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(NATURE_SINGLE_COLUMN_IN, 3.7))
    tasks = list(ACTIVE_TASKS)
    y = np.arange(len(tasks))
    height = 0.34
    offsets = {"residual_onestep": -height / 2.0, "gms_rfc": height / 2.0}

    for method in QRC_METHODS:
        means: list[float] = []
        sems: list[float] = []
        for task in tasks:
            base = _seed_means(records, task=task, method="baseline")
            comp = _seed_means(records, task=task, method=method)
            shared = sorted(set(base) & set(comp))
            improvements = [
                100.0 * (base[seed] - comp[seed]) / max(base[seed], 1e-12)
                for seed in shared
            ]
            mean, sem = _mean_sem(improvements)
            means.append(mean)
            sems.append(sem)
        ax.barh(
            y + offsets[method],
            means,
            height=height,
            xerr=sems,
            color=METHOD_COLORS[method],
            edgecolor="none",
            linewidth=0.0,
            capsize=1.8,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            label=METHOD_LABELS[method],
        )

    ax.axvline(0.0, color="#333333", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([TASK_LABELS[task] for task in tasks])
    ax.invert_yaxis()
    ax.set_xlabel("Relative improvement over QRC baseline (%)")
    ax.set_title("Paired seed-level gains")
    _style_axis(ax)
    ax.legend(fontsize=6, frameon=False, handlelength=1.2)
    fig.tight_layout(pad=0.25)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_noise_robustness(
    clean_records: list[dict],
    noise_records: list[dict],
    output_path: Path,
    *,
    noise_description: str,
    shot_only_records: list[dict] | None = None,
    depol_only_records: list[dict] | None = None,
) -> None:
    if not noise_records:
        raise ValueError("No 10-seed noise records available for Figure 5")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(NATURE_DOUBLE_COLUMN_IN, 2.7),
        sharey=True,
    )
    def _plot_clean_condition_panel(
        ax,
        condition_records: list[dict],
        *,
        title: str,
        condition_label: str,
        note: str,
    ) -> None:
        x = np.arange(len(NOISE_METHODS))
        width = 0.34
        clean_means: list[float] = []
        clean_sems: list[float] = []
        condition_means: list[float] = []
        condition_sems: list[float] = []
        proxy_ns: list[int] = []

        for method in NOISE_METHODS:
            clean_by_seed = _seed_means(clean_records, task=NOISE_TASK, method=method)
            condition_by_seed = _seed_means(condition_records, task=NOISE_TASK, method=method)
            shared = sorted(set(clean_by_seed) & set(condition_by_seed))
            clean_values = [clean_by_seed[seed] for seed in shared]
            condition_values = [condition_by_seed[seed] for seed in shared]
            clean_mean, clean_sem = _mean_sem(clean_values)
            condition_mean, condition_sem = _mean_sem(condition_values)
            clean_means.append(clean_mean)
            clean_sems.append(clean_sem)
            condition_means.append(condition_mean)
            condition_sems.append(condition_sem)
            proxy_ns.append(
                len(
                    {
                        row["seed"]
                        for row in condition_records
                        if row.get("proxy", False) and row["method"] == method
                    }
                )
            )

        ax.bar(
            x - width / 2.0,
            clean_means,
            width=width,
            yerr=clean_sems,
            color="#B7BCC2",
            edgecolor="none",
            linewidth=0.0,
            capsize=1.8,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            label="Clean",
        )
        condition_bars = ax.bar(
            x + width / 2.0,
            condition_means,
            width=width,
            yerr=condition_sems,
            color=[METHOD_COLORS[method] for method in NOISE_METHODS],
            edgecolor="none",
            linewidth=0.0,
            capsize=1.8,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            label=condition_label,
        )

        for bar, n_proxy in zip(condition_bars, proxy_ns):
            if n_proxy:
                bar.set_alpha(0.58)
                bar.set_hatch("///")
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.003,
                    f"n={n_proxy}*",
                    ha="center",
                    va="bottom",
                    fontsize=5.0,
                    rotation=90,
                    color="#4A4A4A",
                )

        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_METHOD_LABELS[method] for method in NOISE_METHODS], rotation=25, ha="right")
        ax.set_title(title, pad=4)
        ax.set_ylim(0.0, 0.116)
        ax.text(
            0.02,
            0.98,
            note,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.5,
            color="#333333",
        )
        _style_axis(ax)

    _plot_clean_condition_panel(
        axes[0],
        noise_records,
        title="Combined noise and sampling",
        condition_label="q=0.02, MC=64, shots=2048",
        note="q=0.02\nMC=64\nshots=2048",
    )
    _plot_clean_condition_panel(
        axes[1],
        shot_only_records or [],
        title="Finite-shot readout only",
        condition_label="q=0, shots=2048",
        note="q=0\nshots=2048",
    )
    _plot_clean_condition_panel(
        axes[2],
        depol_only_records or [],
        title="Depolarizing dynamics only",
        condition_label="q=0.02, MC=256, exact",
        note="q=0.02\nMC=256\nexact readout",
    )

    axes[0].set_ylabel("Mean NMSE")
    axes[0].legend(fontsize=5.6, frameon=False, handlelength=1.1, loc="lower left")
    axes[1].legend(fontsize=5.6, frameon=False, handlelength=1.1, loc="lower left")
    axes[2].legend(fontsize=5.6, frameon=False, handlelength=1.1, loc="lower left")
    _add_panel_labels(axes, x=-0.08, y=1.06)
    fig.tight_layout(pad=0.25, w_pad=1.0)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_all_method_bars(records: list[dict], output_path: Path) -> None:
    methods = _available_methods(records, tasks=ACTIVE_TASKS, methods=ALL_METHODS)
    if not methods:
        raise ValueError("No records available for appendix method bars")
    fig, axes = plt.subplots(1, 3, figsize=(NATURE_DOUBLE_COLUMN_IN, 2.65), sharey=False)
    width = min(0.13, 0.78 / max(1, len(methods)))
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width

    for ax, (family, tasks) in zip(axes, TASK_FAMILIES.items()):
        x = np.arange(len(tasks))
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
                color=METHOD_COLORS[method],
                edgecolor="none",
                linewidth=0.0,
                capsize=1.8,
                error_kw={"elinewidth": 0.6, "capthick": 0.6},
                label=METHOD_LABELS[method],
            )
        ax.set_title(family)
        ax.set_xticks(x)
        ax.set_xticklabels([TASK_LABELS[task] for task in tasks], rotation=25, ha="right")
        ax.set_ylabel("Mean NMSE")
        _style_axis(ax)
        ax.legend(fontsize=5.5, frameon=False, ncols=2, handlelength=1.2)

    _add_panel_labels(axes, x=-0.09, y=1.06)
    fig.tight_layout(pad=0.25, w_pad=0.8)
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_xy_benchmark(records: list[dict], output_path: Path) -> None:
    methods = _available_methods(records, tasks=XY_FINAL_TASKS, methods=ALL_METHODS)
    if not methods:
        raise ValueError("No records available for XY benchmark")
    fig, ax = plt.subplots(figsize=(NATURE_SINGLE_COLUMN_IN, 2.6))
    width = min(0.13, 0.78 / max(1, len(methods)))
    x = np.arange(len(XY_FINAL_TASKS))
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width
    for method_index, method in enumerate(methods):
        means: list[float] = []
        sems: list[float] = []
        for task in XY_FINAL_TASKS:
            mean, sem = _mean_sem(list(_seed_means(records, task=task, method=method).values()))
            means.append(mean)
            sems.append(sem)
        ax.bar(
            x + offsets[method_index],
            means,
            width=width,
            yerr=sems,
            color=METHOD_COLORS[method],
            edgecolor="none",
            linewidth=0.0,
            capsize=1.8,
            error_kw={"elinewidth": 0.6, "capthick": 0.6},
            label=METHOD_LABELS[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[task] for task in XY_FINAL_TASKS], rotation=15, ha="right")
    ax.set_ylabel("Mean NMSE")
    ax.set_title("Long-range XY benchmark")
    _style_axis(ax)
    ax.legend(fontsize=5.5, frameon=False, ncols=2, handlelength=1.2)
    fig.tight_layout(pad=0.25)
    _save_figure(fig, output_path)
    plt.close(fig)


def write_summary_table(
    records: list[dict],
    *,
    tasks: tuple[str, ...],
    methods: tuple[str, ...],
    output_path: Path,
) -> None:
    lines = [
        "# Mean NMSE By Task",
        "",
        "Values are mean ± SEM across seeds after averaging NMSE over prediction horizons.",
        "",
    ]
    header = ["Task", *[METHOD_LABELS[method] for method in methods], "Best"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for task in tasks:
        cells = [TASK_LABELS.get(task, task)]
        method_means: dict[str, float] = {}
        for method in methods:
            mean, sem = _mean_sem(list(_seed_means(records, task=task, method=method).values()))
            method_means[method] = mean
            cells.append("NA" if np.isnan(mean) else f"{mean:.4f} ± {sem:.4f}")
        best_method = min(
            (method for method in methods if not np.isnan(method_means[method])),
            key=lambda method: method_means[method],
            default="",
        )
        cells.append(METHOD_LABELS.get(best_method, best_method))
        lines.append("| " + " | ".join(cells) + " |")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_paper",
        help="Root containing by_method/<method>/<task>/sweep_records.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "paper_draft" / "figures_v2",
    )
    parser.add_argument(
        "--noise-records",
        type=Path,
        default=(
            REPO_ROOT
            / "outputs"
            / "server_noise_ising_dt030_p002_mc64_s2048_10seeds"
            / "ising_dt030"
            / "sweep_records.csv"
        ),
        help="10-seed MC=64 noise sweep_records.csv used for Figure 5.",
    )
    parser.add_argument(
        "--noise-results-root",
        type=Path,
        default=None,
        help=(
            "Optional split noise root containing "
            "by_method/<method>/ising_dt030/sweep_records.csv. "
            "Takes precedence over --noise-records."
        ),
    )
    parser.add_argument(
        "--noise-description",
        default="q=0.02, MC=64, shots=2048",
        help="Figure 5 subtitle describing the noisy records.",
    )
    parser.add_argument(
        "--shot-only-results-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_shots_ising_dt030_q000_s2048_10seeds",
        help=(
            "Optional finite-shot-only root containing "
            "by_method/<method>/ising_dt030/sweep_records.csv."
        ),
    )
    parser.add_argument(
        "--depol-only-results-root",
        type=Path,
        default=REPO_ROOT
        / "outputs"
        / "server_noise_ising_dt030_p002_mc256_exact_10seeds",
        help=(
            "Optional depolarizing-only exact-shot root containing "
            "by_method/<method>/ising_dt030/sweep_records.csv."
        ),
    )
    parser.add_argument(
        "--no-depol-log-proxy",
        dest="depol_log_proxy",
        action="store_false",
        help=(
            "Disable filling missing depolarizing-only methods from completed "
            "seed entries in method logs."
        ),
    )
    parser.set_defaults(depol_log_proxy=True)
    parser.add_argument(
        "--n-scaling-root",
        type=Path,
        default=None,
        help=(
            "Optional root containing N-scaling sweep_summary.json files. "
            "When present, writes figureS5_n_scaling.{png,pdf}."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(args.results_root, ACTIVE_TASKS + XY_FINAL_TASKS, ALL_METHODS)
    if not records:
        raise SystemExit(f"No sweep records found under {args.results_root}")
    noise_records = _load_noise_records(args)
    shot_only_records = _load_noise_root(args.shot_only_results_root)
    depol_only_records = _load_depol_only_records(args)
    n_scaling_records = _load_n_scaling_records(args.n_scaling_root)
    missing_main = _missing_methods(records, tasks=ACTIVE_TASKS, methods=MAIN_METHODS)
    if missing_main:
        print(
            "Skipping main-text methods without records: "
            + ", ".join(METHOD_LABELS.get(method, method) for method in missing_main)
        )
    missing_all = _missing_methods(records, tasks=ACTIVE_TASKS, methods=ALL_METHODS)
    if missing_all:
        print(
            "Skipping appendix methods without active-task records: "
            + ", ".join(METHOD_LABELS.get(method, method) for method in missing_all)
        )

    outputs = {
        "figure1_dataset_landscape.png": lambda path: plot_dataset_landscape(path),
        "figure_ising_nonintegrable_diagnostics.png": lambda path: plot_ising_diagnostics(path),
        "figure2_synthetic_results.png": lambda path: plot_synthetic_results(records, path),
        "figure3_ising_results.png": lambda path: plot_ising_results(records, path),
        "figure4_real_world_results.png": lambda path: plot_real_world_results(records, path),
        "figure2_grouped_performance.png": lambda path: plot_grouped_performance(records, path),
        "figureS3_horizon_curves.png": lambda path: plot_horizon_curves(records, path),
        "figureS4_qrc_improvement.png": lambda path: plot_qrc_improvement(records, path),
        "figure5_noise_robustness.png": lambda path: plot_noise_robustness(
            records,
            noise_records,
            path,
            noise_description=args.noise_description,
            shot_only_records=shot_only_records,
            depol_only_records=depol_only_records,
        ),
        "figureS1_all_methods_main_tasks.png": lambda path: plot_all_method_bars(records, path),
        "figureS2_xy_benchmark.png": lambda path: plot_xy_benchmark(records, path),
    }
    if n_scaling_records:
        outputs["figureS5_n_scaling.png"] = lambda path: plot_n_scaling(
            n_scaling_records,
            path,
        )
    for name, builder in outputs.items():
        output_path = args.output_dir / name
        builder(output_path)
        print(f"Wrote {output_path}")

    write_summary_table(
        records,
        tasks=ACTIVE_TASKS,
        methods=_available_methods(records, tasks=ACTIVE_TASKS, methods=MAIN_METHODS),
        output_path=args.output_dir / "table_main_by_task_type.md",
    )
    print(f"Wrote {args.output_dir / 'table_main_by_task_type.md'}")

    write_summary_table(
        records,
        tasks=ACTIVE_TASKS,
        methods=_available_methods(records, tasks=ACTIVE_TASKS, methods=ALL_METHODS),
        output_path=args.output_dir / "tableS1_all_methods_main_tasks.md",
    )
    print(f"Wrote {args.output_dir / 'tableS1_all_methods_main_tasks.md'}")


if __name__ == "__main__":
    main()
