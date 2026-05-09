from __future__ import annotations

import numpy as np


ReadoutDenoiseMode = str


def augment_states(z: np.ndarray) -> np.ndarray:
    states = np.asarray(z, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("z must be a 2D array")
    bias = np.ones((states.shape[0], 1), dtype=np.float64)
    return np.concatenate([states, bias], axis=1)


def fit_readout_matrix(z: np.ndarray, y: np.ndarray, ridge_beta: float = 0.0) -> np.ndarray:
    x = augment_states(z)
    targets = np.asarray(y, dtype=np.float64)
    if targets.ndim != 2:
        raise ValueError("y must be a 2D array")
    beta = float(ridge_beta)
    if beta < 0.0:
        raise ValueError("ridge_beta must be non-negative")
    if beta > 0.0:
        regularizer = beta * np.eye(x.shape[1], dtype=np.float64)
        regularizer[-1, -1] = 0.0
        return np.linalg.solve(x.T @ x + regularizer, x.T @ targets)
    return np.linalg.pinv(x) @ targets


def predict_readout_matrix(z: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return augment_states(z) @ np.asarray(weights, dtype=np.float64)


def causal_ema_states(z: np.ndarray, *, alpha: float) -> np.ndarray:
    states = np.asarray(z, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("z must be a 2D array")
    weight = float(alpha)
    if not 0.0 < weight <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    filtered = np.empty_like(states)
    filtered[0] = states[0]
    for index in range(1, states.shape[0]):
        filtered[index] = weight * states[index] + (1.0 - weight) * filtered[index - 1]
    return filtered


def _fit_pca_projection(
    z: np.ndarray,
    *,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray]:
    states = np.asarray(z, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("z must be a 2D array")
    components = int(n_components)
    if components <= 0:
        raise ValueError("pca_components must be positive")
    components = min(components, states.shape[1], states.shape[0])
    center = np.mean(states, axis=0)
    _, _, vh = np.linalg.svd(states - center, full_matrices=False)
    return center, vh[:components].T


def denoise_readout_states(
    z: np.ndarray,
    *,
    fit_window: slice,
    mode: ReadoutDenoiseMode = "none",
    ema_alpha: float = 0.3,
    pca_components: int = 4,
) -> np.ndarray:
    states = np.asarray(z, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("z must be a 2D array")
    if mode == "none":
        return states
    if mode == "ema":
        return causal_ema_states(states, alpha=ema_alpha)
    if mode == "pca":
        fit_states = states[fit_window]
        center, projection = _fit_pca_projection(
            fit_states,
            n_components=pca_components,
        )
        return (states - center) @ projection
    raise ValueError("mode must be one of: none, ema, pca")
