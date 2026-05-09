"""Main paper experiment across datasets, methods, and seeds.

Usage:
    PYTHONPATH=qrc_sci_residual/src python qrc_sci_residual/scripts/run_main_comparison.py \
        --datasets ising_nonintegrable \
        --seeds 0,1,2,3,4 \
        --output-dir qrc_sci_residual/outputs/main_ising_nonintegrable
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from qrc_sci_residual.config import ExperimentConfig

MAIN_DATASETS = {
    "ising_nonintegrable",
    "ecg200",
    "ecg200_beatcurve",
    "ecg5000_beatcurve",
    "power_demand",
    "power_demand_daycurve",
    "etth1",
    "solar_10min",
    "pedestrian_counts",
    "long_range_xy",
    "long_xy_sr_dt030",
    "long_xy_sr_dt060",
    "long_xy_sr_dt030_s50",
    "long_xy_sr_dt060_s50",
    "long_xy_lr_dt030",
    "long_xy_lr_dt060",
    "synthetic_nmts",
    "synthetic_nmts_easy",
    "synthetic_nmts_medium",
    "synthetic_nmts_hard",
}
MAIN_METHODS = {
    "baseline",
    "residual_onestep",
    "gms_rfc",
    "esn_10",
    "esn_50",
    "esn_100",
}


def _parse_int_list(raw: str) -> list[int]:
    return [int(x) for x in raw.split(",") if x.strip()]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        type=str,
        default="ising_nonintegrable",
        help="Comma-separated list of dataset names.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="baseline,residual_onestep,gms_rfc,esn_10",
        help="Comma-separated list of methods.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated list of integer seeds.",
    )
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
    parser.add_argument("--warmup-length", type=int, default=None)
    parser.add_argument(
        "--n-qubits",
        type=int,
        default=None,
        help="Number of QRC reservoir qubits. Use even values >=4 for scaling sweeps.",
    )
    parser.add_argument("--feedback-lr", type=float, default=None)
    parser.add_argument("--residual-alpha", type=float, default=None)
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
    parser.add_argument("--ising-time-step", type=float, default=None)
    parser.add_argument("--power-demand-cache-dir", type=str, default=None)
    parser.add_argument("--ecg200-cache-dir", type=str, default=None)
    parser.add_argument("--ecg5000-cache-dir", type=str, default=None)
    parser.add_argument("--etth1-cache-dir", type=str, default=None)
    parser.add_argument("--solar-10min-cache-dir", type=str, default=None)
    parser.add_argument("--pedestrian-counts-cache-dir", type=str, default=None)
    parser.add_argument("--power-demand-start-index", type=int, default=None)
    parser.add_argument("--etth1-start-index", type=int, default=None)
    parser.add_argument("--solar-10min-start-index", type=int, default=None)
    parser.add_argument("--solar-10min-series-index", type=int, default=None)
    parser.add_argument("--pedestrian-counts-start-index", type=int, default=None)
    parser.add_argument("--pedestrian-counts-series-index", type=int, default=None)
    parser.add_argument("--synthetic-noise-scale", type=float, default=None)
    parser.add_argument("--synthetic-trend-scale", type=float, default=None)
    parser.add_argument("--synthetic-interaction-scale", type=float, default=None)
    parser.add_argument("--long-xy-n-spins", type=int, default=None)
    parser.add_argument("--long-xy-alpha", type=float, default=None)
    parser.add_argument("--long-xy-gamma", type=float, default=None)
    parser.add_argument("--long-xy-field", type=float, default=None)
    parser.add_argument("--long-xy-coupling", type=float, default=None)
    parser.add_argument("--long-xy-time-step", type=float, default=None)
    parser.add_argument("--long-xy-initial-state", type=str, default=None)
    parser.add_argument("--long-xy-observable", type=str, default=None)
    parser.add_argument(
        "--task-label",
        type=str,
        default=None,
        help="Label written into CSV 'task_label' column; defaults to first dataset name.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = _parse_int_list(args.seeds)

    unknown_datasets = sorted(set(datasets) - MAIN_DATASETS)
    if unknown_datasets:
        allowed = ", ".join(sorted(MAIN_DATASETS))
        raise SystemExit(
            f"Unsupported paper dataset(s): {', '.join(unknown_datasets)}. "
            f"Allowed: {allowed}"
        )

    unknown_methods = sorted(set(methods) - MAIN_METHODS)
    if unknown_methods:
        allowed = ", ".join(sorted(MAIN_METHODS))
        raise SystemExit(
            f"Unsupported paper method(s): {', '.join(unknown_methods)}. "
            f"Allowed: {allowed}"
        )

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
    if args.warmup_length is not None:
        updates["warmup_length"] = int(args.warmup_length)
    if args.n_qubits is not None:
        updates["n_qubits"] = int(args.n_qubits)
    if args.feedback_lr is not None:
        updates["feedback_lr"] = float(args.feedback_lr)
    if args.residual_alpha is not None:
        updates["residual_alpha"] = float(args.residual_alpha)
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
    if args.ising_time_step is not None:
        updates["ising_time_step"] = float(args.ising_time_step)
    if args.power_demand_cache_dir is not None:
        updates["power_demand_cache_dir"] = str(args.power_demand_cache_dir)
    if args.ecg200_cache_dir is not None:
        updates["ecg200_cache_dir"] = str(args.ecg200_cache_dir)
    if args.ecg5000_cache_dir is not None:
        updates["ecg5000_cache_dir"] = str(args.ecg5000_cache_dir)
    if args.etth1_cache_dir is not None:
        updates["etth1_cache_dir"] = str(args.etth1_cache_dir)
    if args.solar_10min_cache_dir is not None:
        updates["solar_10min_cache_dir"] = str(args.solar_10min_cache_dir)
    if args.pedestrian_counts_cache_dir is not None:
        updates["pedestrian_counts_cache_dir"] = str(args.pedestrian_counts_cache_dir)
    if args.power_demand_start_index is not None:
        updates["power_demand_start_index"] = int(args.power_demand_start_index)
    if args.etth1_start_index is not None:
        updates["etth1_start_index"] = int(args.etth1_start_index)
    if args.solar_10min_start_index is not None:
        updates["solar_10min_start_index"] = int(args.solar_10min_start_index)
    if args.solar_10min_series_index is not None:
        updates["solar_10min_series_index"] = int(args.solar_10min_series_index)
    if args.pedestrian_counts_start_index is not None:
        updates["pedestrian_counts_start_index"] = int(args.pedestrian_counts_start_index)
    if args.pedestrian_counts_series_index is not None:
        updates["pedestrian_counts_series_index"] = int(args.pedestrian_counts_series_index)
    if args.synthetic_noise_scale is not None:
        updates["synthetic_noise_scale"] = float(args.synthetic_noise_scale)
    if args.synthetic_trend_scale is not None:
        updates["synthetic_trend_scale"] = float(args.synthetic_trend_scale)
    if args.synthetic_interaction_scale is not None:
        updates["synthetic_interaction_scale"] = float(args.synthetic_interaction_scale)
    if args.long_xy_n_spins is not None:
        updates["long_xy_n_spins"] = int(args.long_xy_n_spins)
    if args.long_xy_alpha is not None:
        updates["long_xy_alpha"] = float(args.long_xy_alpha)
    if args.long_xy_gamma is not None:
        updates["long_xy_gamma"] = float(args.long_xy_gamma)
    if args.long_xy_field is not None:
        updates["long_xy_field"] = float(args.long_xy_field)
    if args.long_xy_coupling is not None:
        updates["long_xy_coupling"] = float(args.long_xy_coupling)
    if args.long_xy_time_step is not None:
        updates["long_xy_time_step"] = float(args.long_xy_time_step)
    if args.long_xy_initial_state is not None:
        updates["long_xy_initial_state"] = str(args.long_xy_initial_state)
    if args.long_xy_observable is not None:
        updates["long_xy_observable"] = str(args.long_xy_observable)

    config = ExperimentConfig(**updates) if updates else ExperimentConfig()

    from qrc_sci_residual.sweeps import run_sweep

    task_label = args.task_label or datasets[0]
    results = run_sweep(
        datasets=datasets,
        methods=methods,
        seeds=seeds,
        config=config,
        output_dir=args.output_dir,
        task_label=task_label,
    )
    print(f"\nCompleted {len(results)} experiments.")
    print(f"Results: {args.output_dir}/sweep_records.csv")


if __name__ == "__main__":
    main()
