"""Classical ESN baselines for the QRC residual-feedback study."""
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

from qrc_sci_residual.data import build_target_matrix
from qrc_sci_residual.metrics import direct_multihorizon_nmse


@dataclass(frozen=True)
class ESNBaselineResult:
    test_metrics: dict[str, object]
    validation_score: float
    selected_spectral_radius: float
    selected_learning_rate: float


def parse_esn_method(method: str) -> int | None:
    """Return node count for method names like ``esn_50``."""
    if not method.startswith("esn_"):
        return None
    raw_nodes = method.removeprefix("esn_")
    if not raw_nodes.isdigit():
        raise ValueError(f"Invalid ESN method name: {method}")
    n_nodes = int(raw_nodes)
    if n_nodes <= 0:
        raise ValueError(f"ESN node count must be positive, got {n_nodes}")
    return n_nodes


def evaluate_esn_baseline(
    *,
    inputs: np.ndarray,
    target_series: np.ndarray,
    n_nodes: int,
    fit_window: slice,
    validation_window: slice,
    final_train_window: slice,
    test_window: slice,
    tau_values: Sequence[int],
    spectral_radii: Sequence[float],
    learning_rates: Sequence[float],
    ridge_beta: float,
    seed: int | None,
) -> ESNBaselineResult:
    """Run one ESN baseline with validation-selected dynamics.

    The readout and metric match the QRC direct multi-horizon evaluation:
    fit readout weights on the training window, then evaluate all horizons
    on the held-out test window.
    """
    input_matrix = np.asarray(inputs, dtype=np.float64)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    if input_matrix.ndim != 2:
        raise ValueError("inputs must be 1D or 2D")

    tau_values_tuple = tuple(int(t) for t in tau_values)
    target_matrix = build_target_matrix(
        np.asarray(target_series, dtype=np.float64),
        tau_values=tau_values_tuple,
        usable_length=input_matrix.shape[0],
    )

    weights = sample_esn_weights(
        n_nodes=int(n_nodes),
        input_dim=input_matrix.shape[1],
        seed=seed,
    )

    best: dict[str, object] | None = None
    for spectral_radius in spectral_radii:
        for learning_rate in learning_rates:
            config = ESNConfig(
                n_nodes=int(n_nodes),
                spectral_radius=float(spectral_radius),
                learning_rate=float(learning_rate),
                ridge_beta=float(ridge_beta),
            )
            states = run_esn_trajectory(
                inputs=input_matrix,
                weights=weights,
                config=config,
            )
            readout = fit_ridge_readout_matrix(
                states[fit_window],
                target_matrix[fit_window],
                beta=float(ridge_beta),
            )
            val_preds = predict_esn_readout_matrix(
                states[validation_window],
                readout,
            )
            val_metrics = direct_multihorizon_nmse(
                val_preds,
                target_matrix[validation_window],
                tau_values=tau_values_tuple,
            )
            score = float(val_metrics["mean_nmse"])
            if best is None or score < float(best["score"]):
                best = {
                    "score": score,
                    "states": states,
                    "spectral_radius": float(spectral_radius),
                    "learning_rate": float(learning_rate),
                }

    if best is None:
        raise RuntimeError("No ESN hyperparameter candidates were evaluated")

    best_states = np.asarray(best["states"], dtype=np.float64)
    final_readout = fit_ridge_readout_matrix(
        best_states[final_train_window],
        target_matrix[final_train_window],
        beta=float(ridge_beta),
    )
    test_preds = predict_esn_readout_matrix(
        best_states[test_window],
        final_readout,
    )
    test_metrics = direct_multihorizon_nmse(
        test_preds,
        target_matrix[test_window],
        tau_values=tau_values_tuple,
    )
    return ESNBaselineResult(
        test_metrics=test_metrics,
        validation_score=float(best["score"]),
        selected_spectral_radius=float(best["spectral_radius"]),
        selected_learning_rate=float(best["learning_rate"]),
    )
