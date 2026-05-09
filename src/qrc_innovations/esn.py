from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qrc_innovations.readout import augment_states


@dataclass(frozen=True)
class ESNConfig:
    n_nodes: int
    spectral_radius: float
    learning_rate: float
    ridge_beta: float = 1e-5


@dataclass(frozen=True)
class ESNWeights:
    input_weights: np.ndarray
    recurrent_base: np.ndarray
    base_spectral_radius: float


def sample_esn_weights(
    *,
    n_nodes: int,
    input_dim: int = 1,
    seed: int | None = None,
) -> ESNWeights:
    rng = np.random.default_rng(seed)
    input_weights = rng.choice(
        np.array([-1.0, 1.0], dtype=np.float64),
        size=(n_nodes, input_dim),
    )
    recurrent_base = rng.normal(size=(n_nodes, n_nodes)).astype(np.float64)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(recurrent_base))))
    if np.isclose(spectral_radius, 0.0):
        spectral_radius = 1.0
    return ESNWeights(
        input_weights=input_weights,
        recurrent_base=recurrent_base,
        base_spectral_radius=spectral_radius,
    )


def _scaled_recurrent_matrix(weights: ESNWeights, spectral_radius: float) -> np.ndarray:
    return weights.recurrent_base * (spectral_radius / weights.base_spectral_radius)


def run_esn_trajectory(
    *,
    inputs: np.ndarray,
    weights: ESNWeights,
    config: ESNConfig,
) -> np.ndarray:
    input_matrix = np.asarray(inputs, dtype=np.float64)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    if input_matrix.ndim != 2:
        raise ValueError("inputs must be a 1D or 2D array")
    if input_matrix.shape[1] != weights.input_weights.shape[1]:
        raise ValueError("input dimension does not match sampled ESN weights")

    recurrent = _scaled_recurrent_matrix(weights, config.spectral_radius)
    state = np.zeros(config.n_nodes, dtype=np.float64)
    trajectory = np.zeros((input_matrix.shape[0], config.n_nodes), dtype=np.float64)

    for index, input_vector in enumerate(input_matrix):
        preactivation = weights.input_weights @ input_vector + recurrent @ state
        state = (1.0 - config.learning_rate) * state + config.learning_rate * np.tanh(
            preactivation
        )
        trajectory[index] = state

    return trajectory


def fit_ridge_readout_matrix(z: np.ndarray, y: np.ndarray, beta: float = 1e-5) -> np.ndarray:
    x = augment_states(z)
    targets = np.asarray(y, dtype=np.float64)
    if targets.ndim != 2:
        raise ValueError("y must be a 2D array")
    identity = np.eye(x.shape[1], dtype=np.float64)
    return np.linalg.solve(x.T @ x + beta * identity, x.T @ targets)


def predict_esn_readout_matrix(z: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return augment_states(z) @ np.asarray(weights, dtype=np.float64)
