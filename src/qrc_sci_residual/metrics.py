"""Shared forecasting metrics with no framework dependency."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def direct_multihorizon_nmse(
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    tau_values: Sequence[int],
    floor: float = 1e-12,
) -> dict[str, object]:
    per_tau_nmse = []
    per_tau_mse = []
    prediction_array = np.asarray(predictions, dtype=np.float64)
    target_array = np.asarray(targets, dtype=np.float64)
    for idx, tau in enumerate(tau_values):
        pred = prediction_array[:, idx]
        true = target_array[:, idx]
        mse = float(np.mean((pred - true) ** 2))
        denom = float(np.mean(true**2))
        nmse = mse / max(denom, floor)
        per_tau_nmse.append(nmse)
        per_tau_mse.append(mse)
    per_tau_nmse_arr = np.asarray(per_tau_nmse, dtype=np.float64)
    return {
        "tau_f": [int(t) for t in tau_values],
        "nmse": per_tau_nmse,
        "mse": per_tau_mse,
        "mean_nmse": float(per_tau_nmse_arr.mean()),
        "mean_log_nmse": float(
            np.mean(np.log10(np.maximum(per_tau_nmse_arr, floor)))
        ),
    }
