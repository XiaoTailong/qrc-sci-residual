"""Create a supplementary figure summarizing finite-shot mitigation pilots."""
from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np

MM_TO_IN = 1.0 / 25.4
NATURE_DOUBLE_COLUMN_IN = 183.0 * MM_TO_IN

METHODS = ("baseline", "residual_onestep", "gms_rfc")
METHOD_LABELS = {
    "baseline": "QRC baseline",
    "residual_onestep": "Residual feedback",
    "gms_rfc": "GMS-RFC",
}
SHORT_METHOD_LABELS = {
    "baseline": "QRC",
    "residual_onestep": "Residual",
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
SHOT_LABELS = {
    "exact": "exact",
    "2048": "2k",
    "131072": "131k",
    "1048576": "1M",
    "4194304": "4M",
    "16777216": "16M",
}
FILTER_LABELS = {
    "none": "none",
    "deadband_c1": "deadband 1",
    "deadband_c2": "deadband 2",
    "deadband_c3": "deadband 3",
    "observer_p1e-2": "observer 1e-2",
    "observer_p1e-3": "observer 1e-3",
    "observer_p1e-4": "observer 1e-4",
}
DENOISE_LABELS = {
    "none": "none",
    "ema_a0.1": "EMA 0.1",
    "ema_a0.3": "EMA 0.3",
    "pca_k2": "PCA-2",
    "pca_k4": "PCA-4",
    "pca_k6": "PCA-6",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 6.5,
        "axes.titlesize": 7,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.7,
        "figure.titlesize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 450,
    }
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "paper_draft" / "figures_v2" / "figureS8_finite_shot_mitigation.pdf",
        help="Output PDF path. PNG and source CSV companions are also written.",
    )
    parser.add_argument(
        "--readout-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_readout_denoising_ising_dt030_seed0",
    )
    parser.add_argument(
        "--filter-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_feedback_filter_fast_ising_dt030_s2048_seed0",
    )
    parser.add_argument(
        "--large-shot-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_large_shot_sweep_ising_dt030_seed0",
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "server_large_shot_split_g4_ising_dt030_seed0",
    )
    return parser.parse_args()


def _read_mean_nmse(path: Path) -> tuple[float, int]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise ValueError(f"No rows in {path}")
    return float(rows[0]["mean_nmse"]), int(float(rows[0].get("best_epoch", "0")))


def _shot_from_dir(name: str) -> str:
    return name.removeprefix("s")


def _shot_value(label: str) -> float | None:
    if label == "exact":
        return None
    return float(label)


def collect_records(args: argparse.Namespace) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []

    for path in sorted(args.readout_root.glob("by_shots/s*/by_denoise/*/by_method/*/ising_dt030/sweep_records.csv")):
        parts = path.parts
        shot = _shot_from_dir(parts[parts.index("by_shots") + 1])
        denoise = parts[parts.index("by_denoise") + 1]
        method = parts[parts.index("by_method") + 1]
        mean, best_epoch = _read_mean_nmse(path)
        records.append(
            {
                "family": "readout_denoise",
                "shot": shot,
                "strategy": denoise,
                "method": method,
                "mean_nmse": f"{mean:.12g}",
                "best_epoch": str(best_epoch),
                "path": str(path),
            }
        )

    for path in sorted(args.filter_root.glob("by_filter/*/by_method/*/ising_dt030/sweep_records.csv")):
        parts = path.parts
        strategy = parts[parts.index("by_filter") + 1]
        method = parts[parts.index("by_method") + 1]
        mean, best_epoch = _read_mean_nmse(path)
        records.append(
            {
                "family": "feedback_filter",
                "shot": "2048",
                "strategy": strategy,
                "method": method,
                "mean_nmse": f"{mean:.12g}",
                "best_epoch": str(best_epoch),
                "path": str(path),
            }
        )

    for path in sorted(args.large_shot_root.glob("by_shots/s*/by_method/*/ising_dt030/sweep_records.csv")):
        parts = path.parts
        shot = _shot_from_dir(parts[parts.index("by_shots") + 1])
        method = parts[parts.index("by_method") + 1]
        mean, best_epoch = _read_mean_nmse(path)
        records.append(
            {
                "family": "large_shot_raw",
                "shot": shot,
                "strategy": "none",
                "method": method,
                "mean_nmse": f"{mean:.12g}",
                "best_epoch": str(best_epoch),
                "path": str(path),
            }
        )

    for path in sorted(args.split_root.glob("by_shots/s*/by_method/*/ising_dt030/sweep_records.csv")):
        parts = path.parts
        shot = _shot_from_dir(parts[parts.index("by_shots") + 1])
        method = parts[parts.index("by_method") + 1]
        mean, best_epoch = _read_mean_nmse(path)
        records.append(
            {
                "family": "large_shot_split_g4",
                "shot": shot,
                "strategy": "split_g4",
                "method": method,
                "mean_nmse": f"{mean:.12g}",
                "best_epoch": str(best_epoch),
                "path": str(path),
            }
        )

    return records


def _index(records: list[dict[str, str]]) -> dict[tuple[str, str, str, str], float]:
    return {
        (row["family"], row["shot"], row["strategy"], row["method"]): float(row["mean_nmse"])
        for row in records
    }


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.55, length=2.2, pad=1.5)
    ax.grid(False)


def _add_panel_labels(axes) -> None:
    for idx, ax in enumerate(np.asarray(axes, dtype=object).reshape(-1)):
        ax.text(
            -0.10,
            1.05,
            chr(ord("a") + idx),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )


def _plot_shot_budget(ax, data: dict[tuple[str, str, str, str], float]) -> None:
    finite_shots = ["2048", "131072", "1048576", "16777216"]
    x = np.array([_shot_value(shot) for shot in finite_shots], dtype=float)
    for method in METHODS:
        y = [
            data.get(("readout_denoise", shot, "none", method))
            for shot in finite_shots
        ]
        ax.plot(
            x,
            y,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
        exact = data.get(("readout_denoise", "exact", "none", method))
        if exact is not None:
            ax.axhline(
                exact,
                color=METHOD_COLORS[method],
                lw=0.8,
                ls=(0, (2.0, 2.0)),
                alpha=0.55,
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([SHOT_LABELS[s] for s in finite_shots], rotation=22, ha="right")
    ax.set_ylabel("Mean NMSE")
    ax.set_title("Shot budget alone")
    ax.set_ylim(0.035, 0.112)
    ax.text(
        0.03,
        0.08,
        "dashed: exact readout",
        transform=ax.transAxes,
        color="#555555",
        fontsize=5.3,
        ha="left",
        va="bottom",
    )
    _style_axis(ax)


def _plot_readout_heatmap(ax, data: dict[tuple[str, str, str, str], float]) -> None:
    method = "gms_rfc"
    shots = ["2048", "131072", "1048576", "16777216"]
    denoises = ["ema_a0.1", "ema_a0.3", "pca_k2", "pca_k4", "pca_k6"]
    matrix = []
    for denoise in denoises:
        row = []
        for shot in shots:
            baseline = data[("readout_denoise", shot, "none", method)]
            value = data[("readout_denoise", shot, denoise, method)]
            row.append(value - baseline)
        matrix.append(row)
    matrix_np = np.array(matrix)
    vmax = max(0.003, float(np.nanmax(np.abs(matrix_np))))
    im = ax.imshow(matrix_np, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(shots)))
    ax.set_xticklabels([SHOT_LABELS[s] for s in shots], rotation=22, ha="right")
    ax.set_yticks(np.arange(len(denoises)))
    ax.set_yticklabels([DENOISE_LABELS[d] for d in denoises])
    ax.set_title("Readout-feature denoising (GMS-RFC)")
    ax.set_xlabel("Measurement shots")
    for i in range(len(denoises)):
        for j in range(len(shots)):
            value = matrix_np[i, j]
            ax.text(
                j,
                i,
                f"{value:+.3f}",
                ha="center",
                va="center",
                fontsize=4.8,
                color="white" if abs(value) > 0.65 * vmax else "#222222",
            )
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(r"$\Delta$ NMSE vs none", labelpad=2)
    cbar.ax.tick_params(width=0.5, length=2, pad=1)
    _style_axis(ax)


def _plot_feedback_filters(ax, data: dict[tuple[str, str, str, str], float]) -> None:
    filters = [
        "none",
        "deadband_c1",
        "deadband_c2",
        "deadband_c3",
        "observer_p1e-2",
        "observer_p1e-3",
        "observer_p1e-4",
    ]
    x = np.arange(len(filters), dtype=float)
    offsets = {"baseline": -0.16, "residual_onestep": 0.0, "gms_rfc": 0.16}
    for method in METHODS:
        base = data[("feedback_filter", "2048", "none", method)]
        y = [
            data[("feedback_filter", "2048", strategy, method)] - base
            for strategy in filters
        ]
        ax.plot(
            x + offsets[method],
            y,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            lw=0.9,
            label=SHORT_METHOD_LABELS[method],
        )
    ax.axhline(0.0, color="#6F6F6F", lw=0.7, ls=(0, (2.0, 2.0)))
    ax.set_xticks(x)
    ax.set_xticklabels([FILTER_LABELS[f] for f in filters], rotation=35, ha="right")
    ax.set_ylabel(r"$\Delta$ NMSE vs no filter")
    ax.set_title("Feedback filtering at 2048 shots")
    ax.set_ylim(-0.0035, 0.0105)
    _style_axis(ax)


def _plot_strategy_summary(ax, data: dict[tuple[str, str, str, str], float]) -> None:
    categories = [
        ("Exact", ("readout_denoise", "exact", "none")),
        ("2048 raw", ("readout_denoise", "2048", "none")),
        ("2048 PCA-2", ("readout_denoise", "2048", "pca_k2")),
        ("2048 best filter", None),
        ("16M raw", ("readout_denoise", "16777216", "none")),
        ("16M split-g4", ("large_shot_split_g4", "16777216", "split_g4")),
    ]
    x = np.arange(len(categories), dtype=float)
    width = 0.22
    offsets = {"baseline": -width, "residual_onestep": 0.0, "gms_rfc": width}
    for method in METHODS:
        values = []
        for _label, key in categories:
            if key is None:
                candidates = [
                    data[("feedback_filter", "2048", strategy, method)]
                    for strategy in FILTER_LABELS
                    if ("feedback_filter", "2048", strategy, method) in data
                ]
                values.append(min(candidates))
            else:
                family, shot, strategy = key
                values.append(data[(family, shot, strategy, method)])
        ax.bar(
            x + offsets[method],
            values,
            width=width,
            color=METHOD_COLORS[method],
            alpha=0.88,
            label=SHORT_METHOD_LABELS[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([label for label, _key in categories], rotation=28, ha="right")
    ax.set_ylabel("Mean NMSE")
    ax.set_title("Representative mitigation outcomes")
    ax.set_ylim(0.035, 0.112)
    ax.axhline(0.105, color="#8C8C8C", lw=0.7, ls=(0, (2.0, 2.0)), alpha=0.7)
    ax.text(
        0.98,
        0.1055,
        "shot-limited floor",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=5.2,
        color="#6F6F6F",
    )
    _style_axis(ax)


def make_figure(records: list[dict[str, str]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    data = _index(records)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(NATURE_DOUBLE_COLUMN_IN, 4.85),
        gridspec_kw={"wspace": 0.35, "hspace": 0.58},
    )
    _plot_shot_budget(axes[0, 0], data)
    _plot_readout_heatmap(axes[0, 1], data)
    _plot_feedback_filters(axes[1, 0], data)
    _plot_strategy_summary(axes[1, 1], data)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=3,
        handlelength=1.5,
        columnspacing=1.3,
    )
    _add_panel_labels(axes)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(output.with_suffix(".png"), bbox_inches="tight", pad_inches=0.03, dpi=450)
    plt.close(fig)


def write_source_data(records: list[dict[str, str]], output: Path) -> None:
    source = output.with_name(f"{output.stem}_source.csv")
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("family", "shot", "strategy", "method", "mean_nmse", "best_epoch", "path"),
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    args = _parse_args()
    records = collect_records(args)
    make_figure(records, args.output)
    write_source_data(records, args.output)
    print(f"Saved: {args.output}")
    print(f"Saved: {args.output.with_suffix('.png')}")
    print(f"Saved: {args.output.with_name(args.output.stem + '_source.csv')}")
    print(f"Records: {len(records)}")
    data = _index(records)
    for method in METHODS:
        exact = data.get(("readout_denoise", "exact", "none", method), float("nan"))
        raw = data.get(("readout_denoise", "2048", "none", method), float("nan"))
        pca2 = data.get(("readout_denoise", "2048", "pca_k2", method), float("nan"))
        split = data.get(("large_shot_split_g4", "16777216", "split_g4", method), float("nan"))
        print(
            f"{method}: exact={exact:.6f} raw2048={raw:.6f} "
            f"pca2_2048={pca2:.6f} split16M={split:.6f}"
        )


if __name__ == "__main__":
    main()
