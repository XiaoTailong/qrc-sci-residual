"""Run one (dataset, method, seed) combination end-to-end.

Usage:
    PYTHONPATH=qrc_sci_residual/src python qrc_sci_residual/scripts/run_single_experiment.py \
        --dataset ising_nonintegrable --method gms_rfc --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from qrc_sci_residual.config import ExperimentConfig, smoke_config


def _parse_int_list(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",") if x.strip()]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "ising_nonintegrable",
            "ecg200",
            "ecg200_beatcurve",
            "power_demand",
            "power_demand_daycurve",
            "etth1",
            "synthetic_nmts",
            "synthetic_nmts_easy",
            "synthetic_nmts_medium",
            "synthetic_nmts_hard",
        ],
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "baseline",
            "residual_onestep",
            "gms_rfc",
            "esn_10",
            "esn_50",
            "esn_100",
        ],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="tiny config for quick tests")
    parser.add_argument("--rollout-k", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Early-stopping patience in epochs for learned feedback training.",
    )
    parser.add_argument(
        "--tau-values",
        type=str,
        default=None,
        help="Comma-separated prediction horizons, e.g. 1,2,5,10,20,50,100.",
    )
    parser.add_argument("--train-length", type=int, default=None)
    parser.add_argument("--test-length", type=int, default=None)
    parser.add_argument("--readout-ridge-beta", type=float, default=None)
    parser.add_argument("--feedback-ema-alpha", type=float, default=None)
    parser.add_argument(
        "--feedback-filter",
        type=str,
        choices=["none", "observer", "deadband"],
        default=None,
        help=(
            "Measurement-aware feedback filter applied before recurrent feedback. "
            "Use observer or deadband for finite-shot robustness checks."
        ),
    )
    parser.add_argument("--feedback-filter-process-var", type=float, default=None)
    parser.add_argument("--feedback-filter-deadband-c", type=float, default=None)
    parser.add_argument(
        "--readout-denoise",
        type=str,
        choices=["none", "ema", "pca"],
        default=None,
        help="Optional readout-feature denoising before linear readout fitting.",
    )
    parser.add_argument("--readout-ema-alpha", type=float, default=None)
    parser.add_argument("--readout-pca-components", type=int, default=None)
    parser.add_argument(
        "--n-qubits",
        type=int,
        default=None,
        help="Number of QRC reservoir qubits. Use even values >=4 for scaling sweeps.",
    )
    parser.add_argument(
        "--validation-interval",
        type=int,
        default=None,
        help=(
            "Evaluate validation every K epochs for learned feedback. "
            "Default K=1 preserves the original behavior."
        ),
    )
    parser.add_argument(
        "--qrc-backend",
        type=str,
        choices=["tensorcircuit"],
        default=None,
        help="Reservoir implementation. TensorCircuit/JAX is the default QRC path.",
    )
    parser.add_argument(
        "--tensorcircuit-backend",
        type=str,
        choices=["jax", "numpy", "tensorflow", "pytorch"],
        default=None,
        help="TensorCircuit numerical backend. Learned feedback requires jax.",
    )
    parser.add_argument("--qrc-depolarizing-prob", type=float, default=None)
    parser.add_argument(
        "--qrc-depolarizing-after-reservoir",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--qrc-noise-mc-samples", type=int, default=None)
    parser.add_argument("--qrc-measurement-shots", type=int, default=None)
    parser.add_argument(
        "--qrc-feedback-measurement-shots",
        type=int,
        default=None,
        help=(
            "Finite-shot budget used only for recurrent feedback observations. "
            "Overrides --qrc-measurement-shots for feedback when provided."
        ),
    )
    parser.add_argument(
        "--qrc-readout-measurement-shots",
        type=int,
        default=None,
        help=(
            "Finite-shot budget used only for readout features. "
            "Overrides --qrc-measurement-shots for readout when provided."
        ),
    )
    parser.add_argument(
        "--qrc-shot-split-groups",
        type=int,
        default=None,
        help=(
            "Split a finite measurement-shot budget into G independent "
            "trajectory/readout views; G=1 preserves the original behavior."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config: ExperimentConfig = smoke_config() if args.smoke else ExperimentConfig()

    updates = {}
    if args.rollout_k is not None:
        updates["rollout_k"] = int(args.rollout_k)
    if args.epochs is not None:
        updates["epochs"] = int(args.epochs)
    if args.patience is not None:
        updates["patience"] = int(args.patience)
    if args.tau_values is not None:
        updates["tau_values"] = tuple(_parse_int_list(args.tau_values))
    if args.train_length is not None:
        updates["train_length"] = int(args.train_length)
    if args.test_length is not None:
        updates["test_length"] = int(args.test_length)
    if args.readout_ridge_beta is not None:
        updates["readout_ridge_beta"] = float(args.readout_ridge_beta)
    if args.feedback_ema_alpha is not None:
        updates["feedback_ema_alpha"] = float(args.feedback_ema_alpha)
    if args.feedback_filter is not None:
        updates["feedback_filter"] = str(args.feedback_filter)
    if args.feedback_filter_process_var is not None:
        updates["feedback_filter_process_var"] = float(args.feedback_filter_process_var)
    if args.feedback_filter_deadband_c is not None:
        updates["feedback_filter_deadband_c"] = float(args.feedback_filter_deadband_c)
    if args.readout_denoise is not None:
        updates["readout_denoise"] = str(args.readout_denoise)
    if args.readout_ema_alpha is not None:
        updates["readout_ema_alpha"] = float(args.readout_ema_alpha)
    if args.readout_pca_components is not None:
        updates["readout_pca_components"] = int(args.readout_pca_components)
    if args.n_qubits is not None:
        updates["n_qubits"] = int(args.n_qubits)
    if args.validation_interval is not None:
        updates["validation_interval"] = int(args.validation_interval)
    if args.qrc_backend is not None:
        updates["qrc_backend"] = str(args.qrc_backend)
    if args.tensorcircuit_backend is not None:
        updates["tensorcircuit_backend"] = str(args.tensorcircuit_backend)
    if args.qrc_depolarizing_prob is not None:
        updates["qrc_depolarizing_prob"] = float(args.qrc_depolarizing_prob)
    if args.qrc_depolarizing_after_reservoir is not None:
        updates["qrc_depolarizing_after_reservoir"] = bool(
            args.qrc_depolarizing_after_reservoir
        )
    if args.qrc_noise_mc_samples is not None:
        updates["qrc_noise_mc_samples"] = int(args.qrc_noise_mc_samples)
    if args.qrc_measurement_shots is not None:
        updates["qrc_measurement_shots"] = int(args.qrc_measurement_shots)
    if args.qrc_feedback_measurement_shots is not None:
        updates["qrc_feedback_measurement_shots"] = int(
            args.qrc_feedback_measurement_shots
        )
    if args.qrc_readout_measurement_shots is not None:
        updates["qrc_readout_measurement_shots"] = int(
            args.qrc_readout_measurement_shots
        )
    if args.qrc_shot_split_groups is not None:
        updates["qrc_shot_split_groups"] = int(args.qrc_shot_split_groups)
    if updates:
        config = replace(config, **updates)

    start = time.time()
    from qrc_sci_residual.pipeline import run_single_experiment

    result = run_single_experiment(
        dataset=args.dataset,
        method=args.method,
        seed=args.seed,
        config=config,
    )
    elapsed = time.time() - start

    summary = {
        "dataset": result.dataset,
        "method": result.method,
        "seed": int(result.seed),
        "elapsed_seconds": float(elapsed),
        "best_epoch": int(result.best_epoch),
        "test_metrics": result.test_metrics,
        "train_loss_history": [float(v) for v in result.train_loss_history],
        "validation_score_history": [float(v) for v in result.validation_score_history],
    }

    print(json.dumps({k: v for k, v in summary.items() if k != "train_loss_history"}, indent=2))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        out = args.output_dir / f"{args.dataset}_{args.method}_seed{args.seed}.json"
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
