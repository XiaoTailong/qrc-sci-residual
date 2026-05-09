"""Single-experiment orchestrator: dataset × method × seed → metrics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from qrc_innovations.experiments import _search_slices
from qrc_innovations.qrc import QRCConfig, sample_haar_unitary
from qrc_innovations.readout import (
    denoise_readout_states,
    fit_readout_matrix,
    predict_readout_matrix,
)
from qrc_innovations.tensorcircuit_qrc import TensorCircuitQRCReservoir
from qrc_innovations.tensorcircuit_qrc import run_tensorcircuit_qrc_trajectory

from qrc_sci_residual.config import (
    ExperimentConfig,
    feedback_measurement_shots,
    readout_measurement_shots,
)
from qrc_sci_residual.data import build_target_matrix
from qrc_sci_residual.data import load_dataset
from qrc_sci_residual.esn_baseline import evaluate_esn_baseline, parse_esn_method
from qrc_sci_residual.metrics import direct_multihorizon_nmse

MethodName = Literal[
    "baseline",
    "residual_onestep",
    "gms_rfc",
    "esn_10",
    "esn_50",
    "esn_100",
]


_N8_FEEDBACK_PAIRS = (
    (2, 3),
    (4, 5),
    (6, 7),
    (3, 4),
    (5, 6),
    (2, 3),
    (4, 5),
    (6, 7),
)


def _input_pairs_for_n_qubits(n_qubits: int, input_dim: int) -> tuple[tuple[int, int], ...]:
    if n_qubits < 2:
        raise ValueError(f"n_qubits must be at least 2, got {n_qubits}")
    if input_dim <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}")
    max_disjoint_pairs = n_qubits // 2
    if input_dim > max_disjoint_pairs:
        raise ValueError(
            f"input_dim={input_dim} requires at least {2 * input_dim} qubits, "
            f"got n_qubits={n_qubits}"
        )
    return tuple((2 * index, 2 * index + 1) for index in range(input_dim))


def _feedback_pairs_for_n_qubits(n_qubits: int) -> tuple[tuple[int, int], ...]:
    if n_qubits == 8:
        return _N8_FEEDBACK_PAIRS
    shifted_indices = tuple(range(2, n_qubits)) + (0, 1)
    return tuple(
        (shifted_indices[index], shifted_indices[(index + 1) % n_qubits])
        for index in range(n_qubits)
    )


def _qrc_config(input_dim: int, cfg: ExperimentConfig) -> QRCConfig:
    input_pairs = _input_pairs_for_n_qubits(cfg.n_qubits, input_dim)
    return QRCConfig(
        n_qubits=cfg.n_qubits,
        a_in=cfg.a_in,
        a_fb=cfg.a_fb,
        input_pairs=input_pairs,
        feedback_pairs=_feedback_pairs_for_n_qubits(cfg.n_qubits),
    )


def _normalized_qrc_backend(config: ExperimentConfig) -> str:
    backend = config.qrc_backend.strip().lower()
    if backend != "tensorcircuit":
        raise ValueError(
            "qrc_backend must be 'tensorcircuit'. The main pipeline no longer "
            "uses a mixed PyTorch QRC backend."
        )
    return backend


def _sample_initial_feedback(*, n_qubits: int, seed: int | None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=n_qubits).astype(np.float64)


def _make_tensorcircuit_reservoir(
    *,
    u_res: np.ndarray,
    qrc_cfg: QRCConfig,
    config: ExperimentConfig,
    noise_seed: int | None,
) -> TensorCircuitQRCReservoir:
    return TensorCircuitQRCReservoir(
        u_res=u_res,
        config=qrc_cfg,
        backend=config.tensorcircuit_backend,
        depolarizing_prob=config.qrc_depolarizing_prob,
        depolarizing_after_reservoir=config.qrc_depolarizing_after_reservoir,
        noise_mc_samples=config.qrc_noise_mc_samples,
        measurement_shots=config.qrc_measurement_shots,
        feedback_measurement_shots=config.qrc_feedback_measurement_shots,
        readout_measurement_shots=config.qrc_readout_measurement_shots,
        feedback_ema_alpha=config.feedback_ema_alpha,
        feedback_filter=config.feedback_filter,
        feedback_filter_process_var=config.feedback_filter_process_var,
        feedback_filter_deadband_c=config.feedback_filter_deadband_c,
        noise_seed=noise_seed,
    )


def _shot_split_group_count(config: ExperimentConfig) -> int:
    groups = int(config.qrc_shot_split_groups)
    if groups < 1:
        raise ValueError("qrc_shot_split_groups must be at least 1")
    if groups == 1:
        return groups
    effective_readout_shots = readout_measurement_shots(config)
    if effective_readout_shots is None:
        raise ValueError(
            "qrc_shot_split_groups > 1 requires readout measurement shots to be set"
        )
    shots = int(effective_readout_shots)
    if shots < groups:
        raise ValueError("qrc_measurement_shots must be >= qrc_shot_split_groups")
    if shots % groups != 0:
        raise ValueError(
            "qrc_measurement_shots must be divisible by qrc_shot_split_groups"
        )
    return groups


def _evaluate_tensorcircuit_baseline(
    *,
    reservoir: TensorCircuitQRCReservoir,
    inputs: np.ndarray,
    target_series: np.ndarray,
    initial_feedback: np.ndarray,
    fit_window: slice,
    test_window: slice,
    tau_values: tuple[int, ...],
    config: ExperimentConfig,
) -> dict[str, object]:
    split_groups = _shot_split_group_count(config)
    if split_groups > 1:
        return _evaluate_tensorcircuit_baseline_shot_split(
            reservoir=reservoir,
            inputs=inputs,
            target_series=target_series,
            initial_feedback=initial_feedback,
            fit_window=fit_window,
            test_window=test_window,
            tau_values=tau_values,
            config=config,
        )

    trajectory = reservoir.run_trajectory(
        inputs=inputs,
        initial_feedback=initial_feedback,
    )
    readout_trajectory = denoise_readout_states(
        trajectory,
        fit_window=fit_window,
        mode=config.readout_denoise,
        ema_alpha=config.readout_ema_alpha,
        pca_components=config.readout_pca_components,
    )
    target_matrix = build_target_matrix(
        np.asarray(target_series, dtype=np.float64),
        tau_values=tau_values,
        usable_length=readout_trajectory.shape[0],
    )
    weights = fit_readout_matrix(
        readout_trajectory[fit_window],
        target_matrix[fit_window],
        ridge_beta=config.readout_ridge_beta,
    )
    predictions = predict_readout_matrix(readout_trajectory[test_window], weights)
    return direct_multihorizon_nmse(
        predictions,
        target_matrix[test_window],
        tau_values=tau_values,
    )


def _evaluate_tensorcircuit_baseline_shot_split(
    *,
    reservoir: TensorCircuitQRCReservoir,
    inputs: np.ndarray,
    target_series: np.ndarray,
    initial_feedback: np.ndarray,
    fit_window: slice,
    test_window: slice,
    tau_values: tuple[int, ...],
    config: ExperimentConfig,
) -> dict[str, object]:
    """Evaluate finite-shot QRC by splitting the total shot budget into views.

    This implements a measurement-record reorganization control inspired by
    split-ensemble readout training: each group receives ``S/G`` shots, the
    readout is fit on all group trajectories, and test predictions are averaged
    over groups. The total measurement budget per time step remains ``S``.
    """
    split_groups = _shot_split_group_count(config)
    readout_shots = readout_measurement_shots(config)
    shots_per_group = int(readout_shots) // split_groups
    rng = np.random.default_rng(reservoir.noise_seed)
    trajectories = []
    for _ in range(split_groups):
        group_seed = int(rng.integers(0, 2**32 - 1))
        legacy_shared_shots = (
            config.qrc_measurement_shots is not None
            and config.qrc_feedback_measurement_shots is None
            and config.qrc_readout_measurement_shots is None
        )
        trajectories.append(
            run_tensorcircuit_qrc_trajectory(
                inputs=inputs,
                u_res=reservoir.u_res,
                config=reservoir.config,
                initial_feedback=initial_feedback,
                backend=reservoir.backend,
                depolarizing_prob=reservoir.depolarizing_prob,
                depolarizing_after_reservoir=reservoir.depolarizing_after_reservoir,
                noise_mc_samples=reservoir.noise_mc_samples,
                measurement_shots=shots_per_group if legacy_shared_shots else None,
                feedback_measurement_shots=(
                    None if legacy_shared_shots else config.qrc_feedback_measurement_shots
                ),
                readout_measurement_shots=None if legacy_shared_shots else shots_per_group,
                feedback_ema_alpha=reservoir.feedback_ema_alpha,
                feedback_filter=reservoir.feedback_filter,
                feedback_filter_process_var=reservoir.feedback_filter_process_var,
                feedback_filter_deadband_c=reservoir.feedback_filter_deadband_c,
                seed=group_seed,
            )
        )

    readout_trajectories = [
        denoise_readout_states(
            trajectory,
            fit_window=fit_window,
            mode=config.readout_denoise,
            ema_alpha=config.readout_ema_alpha,
            pca_components=config.readout_pca_components,
        )
        for trajectory in trajectories
    ]
    target_matrix = build_target_matrix(
        np.asarray(target_series, dtype=np.float64),
        tau_values=tau_values,
        usable_length=readout_trajectories[0].shape[0],
    )
    fit_states = np.concatenate(
        [trajectory[fit_window] for trajectory in readout_trajectories],
        axis=0,
    )
    fit_targets = np.concatenate(
        [target_matrix[fit_window] for _ in readout_trajectories],
        axis=0,
    )
    weights = fit_readout_matrix(
        fit_states,
        fit_targets,
        ridge_beta=config.readout_ridge_beta,
    )
    group_predictions = [
        predict_readout_matrix(trajectory[test_window], weights)
        for trajectory in readout_trajectories
    ]
    predictions = np.mean(np.stack(group_predictions, axis=0), axis=0)
    return direct_multihorizon_nmse(
        predictions,
        target_matrix[test_window],
        tau_values=tau_values,
    )


@dataclass
class ExperimentResult:
    dataset: str
    method: str
    seed: int
    test_metrics: dict
    train_loss_history: list[float]
    validation_score_history: list[float]
    best_epoch: int
    config: dict


def _run_curve_experiment(
    *,
    dataset: Literal["power_demand_daycurve", "ecg200_beatcurve", "ecg5000_beatcurve"],
    method: MethodName,
    seed: int,
    config: ExperimentConfig,
) -> ExperimentResult:
    from qrc_sci_residual.daycurve_numpy import (
        evaluate_daycurve_esn,
        evaluate_daycurve_tensorcircuit_baseline,
        load_daycurve_problem,
    )

    rng = np.random.default_rng(seed)
    train_curves, test_curves, windows = load_daycurve_problem(config, dataset=dataset)

    qrc_cfg = _qrc_config(1, config)
    u_seed = int(rng.integers(0, 2**32 - 1))
    init_fb_seed = int(rng.integers(0, 2**32 - 1))
    train_seed = int(rng.integers(0, 2**32 - 1))

    esn_nodes = parse_esn_method(method)
    if esn_nodes is not None:
        esn_result = evaluate_daycurve_esn(
            train_curves=train_curves,
            test_curves=test_curves,
            n_nodes=esn_nodes,
            windows=windows,
            tau_values=config.tau_values,
            spectral_radii=config.esn_spectral_radii,
            learning_rates=config.esn_learning_rates,
            ridge_beta=config.esn_ridge_beta,
            seed=train_seed,
        )
        return ExperimentResult(
            dataset=dataset,
            method=method,
            seed=seed,
            test_metrics=esn_result.test_metrics,
            train_loss_history=[],
            validation_score_history=[esn_result.validation_score],
            best_epoch=0,
            config=asdict(config),
        )

    u_res = sample_haar_unitary(qrc_cfg.n_qubits, seed=u_seed)
    initial_feedback = _sample_initial_feedback(
        n_qubits=qrc_cfg.n_qubits, seed=init_fb_seed
    )

    if method == "baseline":
        reservoir = _make_tensorcircuit_reservoir(
            u_res=u_res,
            qrc_cfg=qrc_cfg,
            config=config,
            noise_seed=train_seed,
        )
        test_metrics = evaluate_daycurve_tensorcircuit_baseline(
            reservoir=reservoir,
            train_curves=train_curves,
            test_curves=test_curves,
            initial_feedback=initial_feedback,
            train_indices=windows.final_train_indices,
            tau_values=config.tau_values,
        )
        return ExperimentResult(
            dataset=dataset,
            method=method,
            seed=seed,
            test_metrics=test_metrics,
            train_loss_history=[],
            validation_score_history=[],
            best_epoch=0,
            config=asdict(config),
        )

    if method == "residual_onestep":
        from qrc_sci_residual.jax_feedback import train_and_evaluate_jax_feedback_episodes

        trained = train_and_evaluate_jax_feedback_episodes(
            method=method,
            train_curves=train_curves,
            test_curves=test_curves,
            windows=windows,
            u_res=u_res,
            qrc_config=qrc_cfg,
            initial_feedback=initial_feedback,
            tau_values=config.tau_values,
            config=config,
            seed=train_seed,
        )
        return ExperimentResult(
            dataset=dataset,
            method=method,
            seed=seed,
            test_metrics=trained.test_metrics,
            train_loss_history=trained.train_loss_history,
            validation_score_history=trained.validation_score_history,
            best_epoch=trained.best_epoch,
            config=asdict(config),
        )

    if method == "gms_rfc":
        from qrc_sci_residual.jax_feedback import train_and_evaluate_jax_feedback_episodes

        trained = train_and_evaluate_jax_feedback_episodes(
            method=method,
            train_curves=train_curves,
            test_curves=test_curves,
            windows=windows,
            u_res=u_res,
            qrc_config=qrc_cfg,
            initial_feedback=initial_feedback,
            tau_values=config.tau_values,
            config=config,
            seed=train_seed,
        )
        return ExperimentResult(
            dataset=dataset,
            method=method,
            seed=seed,
            test_metrics=trained.test_metrics,
            train_loss_history=trained.train_loss_history,
            validation_score_history=trained.validation_score_history,
            best_epoch=trained.best_epoch,
            config=asdict(config),
        )

    raise ValueError(f"Unknown method for {dataset}: {method}")


def run_single_experiment(
    *,
    dataset: str,
    method: MethodName,
    seed: int,
    config: ExperimentConfig,
) -> ExperimentResult:
    _shot_split_group_count(config)
    if dataset in {"power_demand_daycurve", "ecg200_beatcurve", "ecg5000_beatcurve"}:
        return _run_curve_experiment(
            dataset=dataset,
            method=method,
            seed=seed,
            config=config,
        )

    rng = np.random.default_rng(seed)

    inputs, target_series = load_dataset(dataset, config, seed=seed)
    if inputs.ndim == 1:
        input_dim = 1
    else:
        input_dim = int(inputs.shape[1])

    qrc_cfg = _qrc_config(input_dim, config)
    qrc_backend = _normalized_qrc_backend(config)

    u_seed = int(rng.integers(0, 2**32 - 1))
    init_fb_seed = int(rng.integers(0, 2**32 - 1))
    train_seed = int(rng.integers(0, 2**32 - 1))

    u_res = sample_haar_unitary(qrc_cfg.n_qubits, seed=u_seed)
    initial_feedback = _sample_initial_feedback(
        n_qubits=qrc_cfg.n_qubits, seed=init_fb_seed
    )

    fit_window, validation_window, final_train_window, test_window = _search_slices(
        warmup_length=config.warmup_length,
        train_length=config.train_length,
        test_length=config.test_length,
        validation_fraction=config.validation_fraction,
    )

    esn_nodes = parse_esn_method(method)
    if esn_nodes is not None:
        esn_result = evaluate_esn_baseline(
            inputs=inputs,
            target_series=target_series,
            n_nodes=esn_nodes,
            fit_window=fit_window,
            validation_window=validation_window,
            final_train_window=final_train_window,
            test_window=test_window,
            tau_values=config.tau_values,
            spectral_radii=config.esn_spectral_radii,
            learning_rates=config.esn_learning_rates,
            ridge_beta=config.esn_ridge_beta,
            seed=train_seed,
        )
        return ExperimentResult(
            dataset=dataset,
            method=method,
            seed=seed,
            test_metrics=esn_result.test_metrics,
            train_loss_history=[],
            validation_score_history=[esn_result.validation_score],
            best_epoch=0,
            config=asdict(config),
        )

    if method == "baseline":
        reservoir = _make_tensorcircuit_reservoir(
            u_res=u_res,
            qrc_cfg=qrc_cfg,
            config=config,
            noise_seed=train_seed,
        )
        test_metrics = _evaluate_tensorcircuit_baseline(
            reservoir=reservoir,
            inputs=inputs,
            target_series=target_series,
            initial_feedback=initial_feedback,
            fit_window=final_train_window,
            test_window=test_window,
            tau_values=tuple(int(t) for t in config.tau_values),
            config=config,
        )
        return ExperimentResult(
            dataset=dataset,
            method=method,
            seed=seed,
            test_metrics=test_metrics,
            train_loss_history=[],
            validation_score_history=[],
            best_epoch=0,
            config=asdict(config),
        )

    if method in {"residual_onestep", "gms_rfc"}:
        from qrc_sci_residual.jax_feedback import train_and_evaluate_jax_feedback

        trained = train_and_evaluate_jax_feedback(
            method=method,
            inputs=inputs,
            target_series=target_series,
            u_res=u_res,
            qrc_config=qrc_cfg,
            initial_feedback=initial_feedback,
            fit_window=fit_window,
            validation_window=validation_window,
            final_train_window=final_train_window,
            test_window=test_window,
            tau_values=config.tau_values,
            config=config,
            seed=train_seed,
        )
        return ExperimentResult(
            dataset=dataset,
            method=method,
            seed=seed,
            test_metrics=trained.test_metrics,
            train_loss_history=trained.train_loss_history,
            validation_score_history=trained.validation_score_history,
            best_epoch=trained.best_epoch,
            config=asdict(config),
        )

    raise ValueError(f"Unknown method: {method}")
