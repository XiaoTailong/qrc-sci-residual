"""Multi-seed, multi-dataset, multi-method sweeps."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from qrc_sci_residual.config import ExperimentConfig
from qrc_sci_residual.pipeline import ExperimentResult, run_single_experiment


def run_sweep(
    *,
    datasets: Sequence[str],
    methods: Sequence[str],
    seeds: Sequence[int],
    config: ExperimentConfig,
    output_dir: Path,
    task_label: str | None = None,
    log_progress: bool = True,
) -> list[ExperimentResult]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[ExperimentResult] = []
    total = len(datasets) * len(methods) * len(seeds)
    index = 0
    for dataset in datasets:
        for method in methods:
            for seed in seeds:
                index += 1
                if log_progress:
                    print(
                        f"[{index:3d}/{total}] dataset={dataset} method={method} seed={seed}",
                        flush=True,
                    )
                result = run_single_experiment(
                    dataset=dataset,
                    method=method,
                    seed=seed,
                    config=config,
                )
                results.append(result)
                if log_progress:
                    print(
                        f"    mean_nmse={result.test_metrics['mean_nmse']:.4f} "
                        f"mean_log_nmse={result.test_metrics['mean_log_nmse']:.4f} "
                        f"best_epoch={result.best_epoch}",
                        flush=True,
                    )

    _save_records_csv(results, output_dir / "sweep_records.csv", task_label=task_label)
    _save_summary_json(results, output_dir / "sweep_summary.json", config, task_label=task_label)
    return results


def _save_records_csv(
    results: list[ExperimentResult],
    path: Path,
    *,
    task_label: str | None = None,
) -> None:
    rows = []
    for res in results:
        label = task_label or res.dataset
        for tau, nmse_v, mse_v in zip(
            res.test_metrics["tau_f"],
            res.test_metrics["nmse"],
            res.test_metrics["mse"],
        ):
            rows.append(
                {
                    "task_label": label,
                    "dataset": res.dataset,
                    "method": res.method,
                    "seed": int(res.seed),
                    "tau_f": int(tau),
                    "nmse": float(nmse_v),
                    "mse": float(mse_v),
                    "mean_nmse": float(res.test_metrics["mean_nmse"]),
                    "mean_log_nmse": float(res.test_metrics["mean_log_nmse"]),
                    "best_epoch": int(res.best_epoch),
                }
            )
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_summary_json(
    results: list[ExperimentResult],
    path: Path,
    config: ExperimentConfig,
    *,
    task_label: str | None = None,
) -> None:
    payload = {
        "config": asdict(config),
        "task_label": task_label,
        "results": [
            {
                "task_label": task_label or res.dataset,
                "dataset": res.dataset,
                "method": res.method,
                "seed": int(res.seed),
                "best_epoch": int(res.best_epoch),
                "train_loss_history": [float(v) for v in res.train_loss_history],
                "validation_score_history": [
                    float(v) for v in res.validation_score_history
                ],
                "test_metrics": {
                    k: (
                        [float(x) for x in v]
                        if isinstance(v, (list, tuple))
                        else (float(v) if isinstance(v, (int, float)) else v)
                    )
                    for k, v in res.test_metrics.items()
                },
            }
            for res in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
