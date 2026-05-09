"""Generate paper-quality figures and tables from a sweep CSV.

Usage:
    PYTHONPATH=qrc_sci_residual/src python qrc_sci_residual/scripts/make_paper_figures.py \
        --from qrc_sci_residual/outputs/main_ising_nonintegrable/sweep_records.csv \
        --output-dir qrc_sci_residual/paper_draft
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import colorsys

import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np

from qrc_sci_residual.stats import aggregate_per_tau, paired_wilcoxon


def _lighten_color(hex_color: str, amount: float = 0.6) -> str:
    h, l, s = colorsys.rgb_to_hls(*mc.to_rgb(hex_color))
    rgb = colorsys.hls_to_rgb(h, min(1.0, l + amount * (1.0 - l)), s)
    return mc.to_hex(rgb)


METHOD_LABELS = {
    "baseline": "QRC Baseline (identity feedback)",
    "residual_onestep": "Residual Feedback (one-step)",
    "gms_rfc": "GMS-RFC",
    "esn_10": "ESN (10 nodes)",
    "esn_50": "ESN (50 nodes)",
    "esn_100": "ESN (100 nodes)",
}
METHOD_COLORS = {
    "baseline": "#4c72b0",
    "residual_onestep": "#dd8452",
    "gms_rfc": "#2ca02c",
    "esn_10": "#8172b2",
    "esn_50": "#937860",
    "esn_100": "#da8bc3",
}
METHOD_ORDER = [
    "baseline",
    "residual_onestep",
    "gms_rfc",
    "esn_10",
    "esn_50",
    "esn_100",
]
PAPER_METHODS = (
    "baseline",
    "residual_onestep",
    "gms_rfc",
    "esn_10",
    "esn_50",
    "esn_100",
)


def order_methods(methods: set[str] | list[str]) -> list[str]:
    rank = {method: idx for idx, method in enumerate(METHOD_ORDER)}
    return sorted(methods, key=lambda method: (rank.get(method, len(rank)), method))


def _load_records(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "dataset": row["dataset"],
                    "method": row["method"],
                    "seed": int(row["seed"]),
                    "tau_f": int(row["tau_f"]),
                    "nmse": float(row["nmse"]),
                    "mse": float(row["mse"]),
                    "mean_nmse": float(row["mean_nmse"]),
                    "mean_log_nmse": float(row["mean_log_nmse"]),
                }
            )
    return rows


def plot_nmse_vs_tau(
    records: list[dict],
    *,
    output_path: Path,
) -> None:
    datasets = sorted({r["dataset"] for r in records})
    n_datasets = len(datasets)
    fig, axes = plt.subplots(
        1, n_datasets, figsize=(5.2 * n_datasets, 4.4), sharey=False, squeeze=False
    )
    axes = axes[0]

    for ax, dataset in zip(axes, datasets):
        subset = [r for r in records if r["dataset"] == dataset]
        methods = order_methods({r["method"] for r in subset if r["method"] in PAPER_METHODS})
        tau_values = sorted({r["tau_f"] for r in subset})

        for method in methods:
            per_seed = defaultdict(list)
            for row in subset:
                if row["method"] == method:
                    per_seed[row["seed"]].append(row["nmse"])
            per_seed_matrix = []
            for seed in sorted(per_seed.keys()):
                row_vals = []
                for tau in tau_values:
                    for r in subset:
                        if r["method"] == method and r["seed"] == seed and r["tau_f"] == tau:
                            row_vals.append(r["nmse"])
                            break
                per_seed_matrix.append(row_vals)
            if not per_seed_matrix:
                continue
            aggregated = aggregate_per_tau(per_seed_matrix)

            color = METHOD_COLORS.get(method, None)
            label = METHOD_LABELS.get(method, method)
            ax.plot(
                tau_values,
                aggregated["mean"],
                marker="o",
                linewidth=2.0,
                color=color,
                label=label,
            )
            fill_color = _lighten_color(color) if color else color
            ax.fill_between(
                tau_values,
                np.maximum(aggregated["mean"] - aggregated["sem"], 1e-6),
                aggregated["mean"] + aggregated["sem"],
                color=fill_color,
                linewidth=0,
            )
        ax.set_yscale("log")
        ax.set_xlabel(r"Prediction horizon $\tau_f$")
        ax.set_ylabel("NMSE")
        ax.set_title(dataset)
        ax.grid(True, which="both", color="#cccccc", linewidth=0.5)
        ax.legend(fontsize=9, loc="best", framealpha=1.0)

    fig.suptitle("Multi-horizon prediction NMSE (mean ± SEM across seeds)", y=1.02)
    fig.tight_layout()
    suffix = output_path.suffix.lower()
    fmt = "eps" if suffix == ".eps" else suffix.lstrip(".") or "png"
    fig.savefig(output_path, dpi=600, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_training_curves(
    summary_json_path: Path,
    *,
    output_path: Path,
) -> None:
    payload = json.loads(summary_json_path.read_text(encoding="utf-8"))
    results = payload["results"]
    datasets = sorted({r["dataset"] for r in results})
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(5.2 * len(datasets), 4.0), squeeze=False
    )
    axes = axes[0]
    for ax, dataset in zip(axes, datasets):
        for row in results:
            if row["dataset"] != dataset:
                continue
            if not row["validation_score_history"]:
                continue
            color = METHOD_COLORS.get(row["method"], None)
            ax.plot(
                row["validation_score_history"],
                color=color,
                alpha=0.6,
                linewidth=1.1,
                label=f'{row["method"]} seed={row["seed"]}' if row["seed"] == 0 else None,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("validation mean_log_nmse")
        ax.set_title(f"{dataset} — validation trajectories")
        ax.grid(True, color="#cccccc", linewidth=0.5)
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        if unique:
            ax.legend(unique.values(), unique.keys(), fontsize=8)
    fig.tight_layout()
    suffix = output_path.suffix.lower()
    fmt = "eps" if suffix == ".eps" else suffix.lstrip(".") or "png"
    fig.savefig(output_path, dpi=600, bbox_inches="tight", format=fmt)
    plt.close(fig)


def write_results_table(records: list[dict], *, output_path: Path) -> None:
    datasets = sorted({r["dataset"] for r in records})
    methods = list(PAPER_METHODS)
    tau_values = sorted({r["tau_f"] for r in records})

    lines = [
        "# Results Table — NMSE by (dataset, τ_f, method)\n",
        "Mean ± SEM over seeds. Wilcoxon p-value compares GMS-RFC vs QRC baselines (paired by seed).\n",
    ]

    for dataset in datasets:
        lines.append(f"## Dataset: {dataset}\n")
        header = ["τ_f"] + methods + ["p(GMS vs baseline)", "p(GMS vs residual)"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for tau in tau_values:
            cells = [str(tau)]
            per_method: dict[str, list[tuple[int, float]]] = {m: [] for m in methods}
            for row in records:
                if row["dataset"] == dataset and row["tau_f"] == tau:
                    per_method[row["method"]].append((row["seed"], row["nmse"]))
            for method in methods:
                if not per_method[method]:
                    cells.append("—")
                    continue
                vals = np.asarray([v for _, v in per_method[method]], dtype=np.float64)
                cells.append(f"{vals.mean():.4f} ± {vals.std(ddof=1)/max(1,np.sqrt(len(vals))):.4f}")
            gms_vals = dict(per_method.get("gms_rfc", []))
            base_vals = dict(per_method.get("baseline", []))
            res_vals = dict(per_method.get("residual_onestep", []))
            shared_bs = sorted(set(gms_vals.keys()) & set(base_vals.keys()))
            shared_rs = sorted(set(gms_vals.keys()) & set(res_vals.keys()))
            if len(shared_bs) >= 3:
                p = paired_wilcoxon(
                    [gms_vals[s] for s in shared_bs],
                    [base_vals[s] for s in shared_bs],
                )["p_value"]
                cells.append(f"{p:.3g}")
            else:
                cells.append("—")
            if len(shared_rs) >= 3:
                p = paired_wilcoxon(
                    [gms_vals[s] for s in shared_rs],
                    [res_vals[s] for s in shared_rs],
                )["p_value"]
                cells.append(f"{p:.3g}")
            else:
                cells.append("—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="source_csv", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records(args.source_csv)
    records = [row for row in records if row["method"] in PAPER_METHODS]
    plot_nmse_vs_tau(records, output_path=args.output_dir / "figure1_nmse_vs_tau.png")
    write_results_table(records, output_path=args.output_dir / "table1_results.md")

    summary_path = args.summary_json or args.source_csv.parent / "sweep_summary.json"
    if summary_path.exists():
        plot_training_curves(
            summary_path,
            output_path=args.output_dir / "figureS1_validation_trajectories.png",
        )

    print(f"Figures and tables written to {args.output_dir}")


if __name__ == "__main__":
    main()
