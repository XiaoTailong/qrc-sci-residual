"""Statistical utilities for multi-seed aggregation and significance tests."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats


def aggregate_per_tau(
    per_seed_nmse: Sequence[Sequence[float]],
) -> dict[str, np.ndarray]:
    """per_seed_nmse: shape (n_seeds, n_tau). Returns mean, std, sem, q25, q75."""
    arr = np.asarray(per_seed_nmse, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("per_seed_nmse must be 2D")
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    sem = std / max(1, np.sqrt(arr.shape[0]))
    q25 = np.quantile(arr, 0.25, axis=0)
    q75 = np.quantile(arr, 0.75, axis=0)
    return {"mean": mean, "std": std, "sem": sem, "q25": q25, "q75": q75}


def paired_wilcoxon(
    a: Sequence[float],
    b: Sequence[float],
) -> dict[str, float]:
    """Two-sided paired Wilcoxon: is a significantly different from b?"""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape:
        raise ValueError("shapes must match")
    if a_arr.size < 3:
        return {"statistic": float("nan"), "p_value": float("nan"), "n": int(a_arr.size)}
    try:
        result = stats.wilcoxon(a_arr, b_arr, zero_method="wilcox")
    except ValueError:
        return {"statistic": float("nan"), "p_value": float("nan"), "n": int(a_arr.size)}
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(a_arr.size),
    }


def paired_ttest(
    a: Sequence[float],
    b: Sequence[float],
) -> dict[str, float]:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape:
        raise ValueError("shapes must match")
    if a_arr.size < 2:
        return {"statistic": float("nan"), "p_value": float("nan"), "n": int(a_arr.size)}
    result = stats.ttest_rel(a_arr, b_arr)
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(a_arr.size),
    }
