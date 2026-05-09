"""Framework-free episode utilities for fixed-length curve forecasting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from qrc_innovations.esn import (
    ESNConfig,
    fit_ridge_readout_matrix,
    predict_esn_readout_matrix,
    run_esn_trajectory,
    sample_esn_weights,
)
from qrc_innovations.readout import fit_readout_matrix, predict_readout_matrix
from qrc_innovations.tensorcircuit_qrc import TensorCircuitQRCReservoir

from qrc_sci_residual.config import ExperimentConfig
from qrc_sci_residual.data import (
    load_ecg200_beatcurves,
    load_ecg5000_beatcurves,
    load_power_demand_daycurves,
)
from qrc_sci_residual.esn_baseline import ESNBaselineResult
from qrc_sci_residual.metrics import direct_multihorizon_nmse


@dataclass(frozen=True)
class DaycurveWindows:
    fit_indices: np.ndarray
    validation_indices: np.ndarray
    final_train_indices: np.ndarray


def episode_windows(n_train: int, validation_fraction: float) -> DaycurveWindows:
    n_val = int(round(float(n_train) * float(validation_fraction)))
    n_val = min(max(n_val, 1), n_train - 1)
    split = n_train - n_val
    return DaycurveWindows(
        fit_indices=np.arange(0, split, dtype=np.int64),
        validation_indices=np.arange(split, n_train, dtype=np.int64),
        final_train_indices=np.arange(0, n_train, dtype=np.int64),
    )


def anchor_indices(day_length: int, tau_values: Sequence[int]) -> np.ndarray:
    max_tau = max(int(tau) for tau in tau_values)
    stop = int(day_length) - max_tau
    if stop <= 0:
        raise ValueError(f"day_length={day_length} is too short for max tau={max_tau}")
    return np.arange(stop, dtype=np.int64)


def targets_for(
    curves: np.ndarray,
    *,
    episode_indices: np.ndarray,
    anchors: np.ndarray,
    tau_values: Sequence[int],
) -> np.ndarray:
    episode_curves = curves[episode_indices]
    columns = [
        episode_curves[:, anchors + int(tau)].reshape(-1) for tau in tau_values
    ]
    return np.column_stack(columns).astype(np.float64)


def states_for_np(
    states: np.ndarray,
    *,
    episode_indices: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    return states[episode_indices][:, anchors, :].reshape(-1, states.shape[-1])


def load_daycurve_problem(
    config: ExperimentConfig,
    *,
    dataset: str,
) -> tuple[np.ndarray, np.ndarray, DaycurveWindows]:
    if dataset == "power_demand_daycurve":
        train_curves, test_curves = load_power_demand_daycurves(config=config)
    elif dataset == "ecg200_beatcurve":
        train_curves, test_curves = load_ecg200_beatcurves(config=config)
    elif dataset == "ecg5000_beatcurve":
        train_curves, test_curves = load_ecg5000_beatcurves(config=config)
    else:
        raise ValueError(f"Unknown curve dataset: {dataset}")
    return train_curves, test_curves, episode_windows(
        train_curves.shape[0],
        config.validation_fraction,
    )


def rollout_tensorcircuit_episodes(
    *,
    reservoir: TensorCircuitQRCReservoir,
    curves: np.ndarray,
    initial_feedback: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [
            reservoir.run_trajectory(
                inputs=np.asarray(curve, dtype=np.float64)[:, None],
                initial_feedback=initial_feedback,
            )
            for curve in np.asarray(curves, dtype=np.float64)
        ],
        axis=0,
    )


def evaluate_daycurve_tensorcircuit_baseline(
    *,
    reservoir: TensorCircuitQRCReservoir,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    initial_feedback: np.ndarray,
    train_indices: np.ndarray,
    tau_values: Sequence[int],
) -> dict[str, object]:
    anchors = anchor_indices(train_curves.shape[1], tau_values)
    train_states = rollout_tensorcircuit_episodes(
        reservoir=reservoir,
        curves=train_curves,
        initial_feedback=initial_feedback,
    )
    test_states = rollout_tensorcircuit_episodes(
        reservoir=reservoir,
        curves=test_curves,
        initial_feedback=initial_feedback,
    )
    fit_states = states_for_np(
        train_states,
        episode_indices=train_indices,
        anchors=anchors,
    )
    fit_targets = targets_for(
        train_curves,
        episode_indices=train_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    weights = fit_readout_matrix(fit_states, fit_targets)
    test_indices = np.arange(test_curves.shape[0], dtype=np.int64)
    test_preds = predict_readout_matrix(
        states_for_np(test_states, episode_indices=test_indices, anchors=anchors),
        weights,
    )
    test_targets = targets_for(
        test_curves,
        episode_indices=test_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    return direct_multihorizon_nmse(test_preds, test_targets, tau_values=tau_values)


def _rollout_esn_episodes(curves: np.ndarray, *, weights, config: ESNConfig) -> np.ndarray:
    return np.stack(
        [
            run_esn_trajectory(inputs=curve[:, None], weights=weights, config=config)
            for curve in curves
        ],
        axis=0,
    )


def evaluate_daycurve_esn(
    *,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    n_nodes: int,
    windows: DaycurveWindows,
    tau_values: Sequence[int],
    spectral_radii: Sequence[float],
    learning_rates: Sequence[float],
    ridge_beta: float,
    seed: int | None,
) -> ESNBaselineResult:
    anchors = anchor_indices(train_curves.shape[1], tau_values)
    weights = sample_esn_weights(n_nodes=int(n_nodes), input_dim=1, seed=seed)
    fit_targets = targets_for(
        train_curves,
        episode_indices=windows.fit_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    val_targets = targets_for(
        train_curves,
        episode_indices=windows.validation_indices,
        anchors=anchors,
        tau_values=tau_values,
    )

    best: dict[str, object] | None = None
    for spectral_radius in spectral_radii:
        for learning_rate in learning_rates:
            cfg = ESNConfig(
                n_nodes=int(n_nodes),
                spectral_radius=float(spectral_radius),
                learning_rate=float(learning_rate),
                ridge_beta=float(ridge_beta),
            )
            states = _rollout_esn_episodes(train_curves, weights=weights, config=cfg)
            readout = fit_ridge_readout_matrix(
                states_for_np(
                    states,
                    episode_indices=windows.fit_indices,
                    anchors=anchors,
                ),
                fit_targets,
                beta=float(ridge_beta),
            )
            val_preds = predict_esn_readout_matrix(
                states_for_np(
                    states,
                    episode_indices=windows.validation_indices,
                    anchors=anchors,
                ),
                readout,
            )
            val_metrics = direct_multihorizon_nmse(
                val_preds,
                val_targets,
                tau_values=tau_values,
            )
            score = float(val_metrics["mean_nmse"])
            if best is None or score < float(best["score"]):
                best = {
                    "score": score,
                    "config": cfg,
                    "spectral_radius": float(spectral_radius),
                    "learning_rate": float(learning_rate),
                }

    if best is None:
        raise RuntimeError("No ESN candidates evaluated")

    best_config = best["config"]
    assert isinstance(best_config, ESNConfig)
    train_states = _rollout_esn_episodes(train_curves, weights=weights, config=best_config)
    test_states = _rollout_esn_episodes(test_curves, weights=weights, config=best_config)
    final_targets = targets_for(
        train_curves,
        episode_indices=windows.final_train_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    readout = fit_ridge_readout_matrix(
        states_for_np(
            train_states,
            episode_indices=windows.final_train_indices,
            anchors=anchors,
        ),
        final_targets,
        beta=float(ridge_beta),
    )
    test_indices = np.arange(test_curves.shape[0], dtype=np.int64)
    test_targets = targets_for(
        test_curves,
        episode_indices=test_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    test_preds = predict_esn_readout_matrix(
        states_for_np(test_states, episode_indices=test_indices, anchors=anchors),
        readout,
    )
    return ESNBaselineResult(
        test_metrics=direct_multihorizon_nmse(
            test_preds,
            test_targets,
            tau_values=tau_values,
        ),
        validation_score=float(best["score"]),
        selected_spectral_radius=float(best["spectral_radius"]),
        selected_learning_rate=float(best["learning_rate"]),
    )
