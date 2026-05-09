"""Combine multiple sweep CSVs into one and generate a multi-panel figure."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

from make_paper_figures import (  # type: ignore
    METHOD_COLORS,
    METHOD_LABELS,
    order_methods,
    plot_nmse_vs_tau,
    write_results_table,
)

TASK_DISPLAY_NAMES = {
    "main_ising_nonintegrable": "Ising (non-integrable, dt=0.05)",
    "ising_nonintegrable": "Ising (non-integrable, dt=0.05)",
    "ising_dt030": "Ising (non-integrable, dt=0.30)",
    "ising_dt080": "Ising (non-integrable, dt=0.80)",
    "ecg200": "ECG200 (concatenated beats)",
    "ecg200_beatcurve": "ECG200 (single-beat curves)",
    "power_demand": "Italy Power Demand",
    "power_demand_daycurve": "Italy Power Demand (daily curves)",
    "etth1": "ETTh1 (Oil Temperature)",
    "synthetic_nmts": "Synthetic NMTS",
    "synthetic_nmts_easy": "Synthetic NMTS (easy)",
    "synthetic_nmts_medium": "Synthetic NMTS (medium)",
    "synthetic_nmts_hard": "Synthetic NMTS (hard)",
}
PAPER_METHODS = (
    "baseline",
    "residual_onestep",
    "gms_rfc",
    "esn_10",
    "esn_50",
    "esn_100",
)


def _lighten_color(hex_color: str, amount: float = 0.6) -> str:
    """Return a lightened version of a hex color for EPS-compatible fill bands."""
    import colorsys
    import matplotlib.colors as mc
    h, l, s = colorsys.rgb_to_hls(*mc.to_rgb(hex_color))
    rgb = colorsys.hls_to_rgb(h, min(1.0, l + amount * (1.0 - l)), s)
    return mc.to_hex(rgb)


def _infer_task_label(path: Path, rows: list[dict]) -> str:
    if rows and rows[0].get("task_label"):
        return rows[0]["task_label"]
    return path.parent.name


def _load_records_with_label(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))
    label = _infer_task_label(path, rows)
    normalized = []
    for row in rows:
        item = {
            "task_label": row.get("task_label") or label,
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
        normalized.append(item)
    return normalized


def _plot_multi_task(records: list[dict], output_path: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    from qrc_sci_residual.stats import aggregate_per_tau

    tasks = sorted({r["task_label"] for r in records})
    n = len(tasks)
    # Prefer a single row for ≤3 panels; fall back to 2-col grid for ≥4.
    if n <= 3:
        ncols, nrows = n, 1
    else:
        ncols = min(n, 2)
        nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.4 * ncols, 4.4 * nrows), squeeze=False
    )
    axes_flat = [ax for row in axes for ax in row]

    for idx, task in enumerate(tasks):
        ax = axes_flat[idx]
        subset = [r for r in records if r["task_label"] == task]
        methods = order_methods({r["method"] for r in subset if r["method"] in PAPER_METHODS})
        tau_values = sorted({r["tau_f"] for r in subset})
        for method in methods:
            per_seed = {}
            for row in subset:
                if row["method"] == method:
                    per_seed.setdefault(row["seed"], {})[row["tau_f"]] = row["nmse"]
            matrix = []
            for seed in sorted(per_seed.keys()):
                row_vals = [per_seed[seed][t] for t in tau_values if t in per_seed[seed]]
                if len(row_vals) == len(tau_values):
                    matrix.append(row_vals)
            if not matrix:
                continue
            agg = aggregate_per_tau(matrix)
            color = METHOD_COLORS.get(method)
            label = METHOD_LABELS.get(method, method)
            ax.plot(tau_values, agg["mean"], marker="o", linewidth=2.0, color=color, label=label)
            fill_color = _lighten_color(color) if color else color
            ax.fill_between(
                tau_values,
                np.maximum(agg["mean"] - agg["sem"], 1e-12),
                agg["mean"] + agg["sem"],
                color=fill_color,
                linewidth=0,
            )
        ax.set_yscale("log")
        ax.set_xlabel(r"Prediction horizon $\tau_f$")
        ax.set_ylabel("NMSE")
        ax.set_title(TASK_DISPLAY_NAMES.get(task, task))
        ax.grid(True, which="both", color="#cccccc", linewidth=0.5)
        ax.legend(fontsize=8, loc="best", framealpha=1.0)

    for extra in range(len(tasks), len(axes_flat)):
        axes_flat[extra].set_visible(False)

    fig.suptitle(
        "QRC feedback methods and ESN baselines — mean ± SEM across seeds",
        y=1.02,
    )
    fig.tight_layout()
    suffix = output_path.suffix.lower()
    fmt = "eps" if suffix == ".eps" else suffix.lstrip(".") or "png"
    fig.savefig(output_path, dpi=600, bbox_inches="tight", format=fmt)
    plt.close(fig)


def _write_combined_table(records: list[dict], output_path: Path) -> None:
    from qrc_sci_residual.stats import paired_wilcoxon
    import numpy as np

    tasks = sorted({r["task_label"] for r in records})
    methods = list(PAPER_METHODS)
    tau_values = sorted({r["tau_f"] for r in records})

    lines = [
        "# Multi-Task Results Table — NMSE by (task, τ_f, method)",
        "",
        "Mean ± SEM across seeds. Wilcoxon p-value: paired (same seed) GMS-RFC vs comparator.",
        "",
    ]
    for task in tasks:
        lines.append(f"## Task: {task}")
        lines.append("")
        header = ["τ_f"] + methods + ["p(GMS vs baseline)", "p(GMS vs residual)"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for tau in tau_values:
            subset = [r for r in records if r["task_label"] == task and r["tau_f"] == tau]
            cells = [str(tau)]
            by_method: dict[str, dict[int, float]] = {m: {} for m in methods}
            for row in subset:
                if row["method"] in by_method:
                    by_method[row["method"]][row["seed"]] = row["nmse"]
            for method in methods:
                vals = list(by_method[method].values())
                if not vals:
                    cells.append("—")
                else:
                    arr = np.asarray(vals, dtype=np.float64)
                    sem = arr.std(ddof=1) / max(1, np.sqrt(len(arr))) if len(arr) > 1 else 0.0
                    cells.append(f"{arr.mean():.4g} ± {sem:.2g}")
            gms = by_method.get("gms_rfc", {})
            base = by_method.get("baseline", {})
            res = by_method.get("residual_onestep", {})
            shared_b = sorted(set(gms) & set(base))
            shared_r = sorted(set(gms) & set(res))
            if len(shared_b) >= 3:
                p = paired_wilcoxon(
                    [gms[s] for s in shared_b],
                    [base[s] for s in shared_b],
                )["p_value"]
                cells.append(f"{p:.3g}")
            else:
                cells.append("—")
            if len(shared_r) >= 3:
                p = paired_wilcoxon(
                    [gms[s] for s in shared_r],
                    [res[s] for s in shared_r],
                )["p_value"]
                cells.append(f"{p:.3g}")
            else:
                cells.append("—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="sweep_records.csv paths to combine.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--combined-csv-name", type=str, default="combined_sweep_records.csv")
    parser.add_argument("--figure-name", type=str, default="figure1_nmse_vs_tau_multitask.png")
    parser.add_argument("--table-name", type=str, default="table1_multitask_results.md")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    for path in args.inputs:
        all_records.extend(_load_records_with_label(path))
    all_records = [
        row
        for row in all_records
        if row["method"] in PAPER_METHODS
    ]

    combined_csv = args.output_dir / args.combined_csv_name
    if all_records:
        with combined_csv.open("w", encoding="utf-8", newline="") as handle:
            fieldnames = list(all_records[0].keys())
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)
        print(f"Combined CSV: {combined_csv}")

    _plot_multi_task(all_records, args.output_dir / args.figure_name)
    _write_combined_table(all_records, args.output_dir / args.table_name)
    print(f"Figure: {args.output_dir / args.figure_name}")
    print(f"Table: {args.output_dir / args.table_name}")


if __name__ == "__main__":
    main()
