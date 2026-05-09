"""Unified dataset loaders for the feedback-corrected QRC study.

All loaders return (inputs, target_series) where:
  - inputs shape: (usable_length, input_dim)
  - target_series shape: (usable_length + max_tau,)
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import Sequence

import numpy as np

from qrc_sci_residual.config import ExperimentConfig


def _required_series_length(
    *,
    usable_length: int,
    max_tau: int,
    rollout_k: int,
) -> int:
    return max(usable_length + max_tau, usable_length + rollout_k) + 1


def load_ising_series(
    *,
    regime: str,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a normalized Ising series for the given regime.

    ``regime`` is one of {"integrable", "nonintegrable"}.
    The series is the same for input and target (univariate autoregression).
    """
    from qrc_innovations.datasets import (
        generate_normalized_quantum_ising_series,
        paper_quantum_ising_regime,
    )

    regime_spec = paper_quantum_ising_regime(regime)
    usable_length = config.warmup_length + config.train_length + config.test_length
    max_tau = max(config.tau_values)
    total = _required_series_length(
        usable_length=usable_length,
        max_tau=max_tau,
        rollout_k=config.rollout_k,
    )
    series = generate_normalized_quantum_ising_series(
        length=total,
        transverse_field=regime_spec.transverse_field,
        longitudinal_field=regime_spec.longitudinal_field,
        time_step=config.ising_time_step,
        n_spins=config.ising_n_spins,
        discard=config.ising_discard,
    )
    inputs = series[:usable_length].astype(np.float64)
    return inputs, series.astype(np.float64)


def _parse_ucr_ts_file(path) -> np.ndarray:
    """Parse a UCR .ts file into a (n_instances, series_length) array.

    Each data line has the form 'v1,v2,...,vN:class'. We discard the class
    label and keep only the numeric values.
    """
    import io
    from pathlib import Path as _Path

    rows: list[list[float]] = []
    in_data = False
    with _Path(path).open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower() == "@data":
                    in_data = True
                continue
            values_part = line.split(":")[0]
            rows.append([float(x) for x in values_part.split(",")])
    if not rows:
        raise RuntimeError(f"No data rows parsed from {path}")
    return np.asarray(rows, dtype=np.float64)


def _resolve_power_demand_cache(cache_dir: str | None) -> "Path":
    from pathlib import Path as _Path

    if cache_dir is None:
        return _Path(__file__).resolve().parents[2] / "data_cache" / "italy_power"
    return _Path(cache_dir)


def _ensure_italy_power_demand(cache_dir) -> tuple["Path", "Path"]:
    from pathlib import Path as _Path
    import urllib.request
    import zipfile

    cache = _Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    train_path = cache / "ItalyPowerDemand_TRAIN.ts"
    test_path = cache / "ItalyPowerDemand_TEST.ts"
    if not (train_path.exists() and test_path.exists()):
        zip_path = cache / "ItalyPowerDemand.zip"
        if not zip_path.exists():
            url = "https://www.timeseriesclassification.com/aeon-toolkit/ItalyPowerDemand.zip"
            with urllib.request.urlopen(url, timeout=60) as resp:
                zip_path.write_bytes(resp.read())
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(cache)
    return train_path, test_path


def _resolve_ecg200_cache(cache_dir: str | None) -> "Path":
    from pathlib import Path as _Path

    if cache_dir is None:
        return _Path(__file__).resolve().parents[2] / "data_cache" / "ecg200"
    return _Path(cache_dir)


def _resolve_ecg5000_cache(cache_dir: str | None) -> "Path":
    from pathlib import Path as _Path

    if cache_dir is None:
        return _Path(__file__).resolve().parents[2] / "data_cache" / "ecg5000"
    return _Path(cache_dir)


def _ensure_ecg200(cache_dir) -> tuple["Path", "Path"]:
    from pathlib import Path as _Path
    import urllib.request

    cache = _Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    train_path = cache / "ECG200_TRAIN.ts"
    test_path = cache / "ECG200_TEST.ts"
    if not train_path.exists():
        url = "https://zenodo.org/records/11186675/files/ECG200_TRAIN.ts?download=1"
        with urllib.request.urlopen(url, timeout=60) as resp:
            train_path.write_bytes(resp.read())
    if not test_path.exists():
        url = "https://zenodo.org/records/11186675/files/ECG200_TEST.ts?download=1"
        with urllib.request.urlopen(url, timeout=60) as resp:
            test_path.write_bytes(resp.read())
    return train_path, test_path


def _ensure_ecg5000(cache_dir) -> tuple["Path", "Path"]:
    from pathlib import Path as _Path
    import urllib.request

    cache = _Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    train_path = cache / "ECG5000_TRAIN.ts"
    test_path = cache / "ECG5000_TEST.ts"
    if not train_path.exists():
        url = "https://zenodo.org/records/11186692/files/ECG5000_TRAIN.ts?download=1"
        with urllib.request.urlopen(url, timeout=60) as resp:
            train_path.write_bytes(resp.read())
    if not test_path.exists():
        url = "https://zenodo.org/records/11186692/files/ECG5000_TEST.ts?download=1"
        with urllib.request.urlopen(url, timeout=60) as resp:
            test_path.write_bytes(resp.read())
    return train_path, test_path


def load_ecg5000_matrices(
    *,
    cache_dir: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load UCR ECG5000 train/test heartbeat matrices without class labels."""
    cache = _resolve_ecg5000_cache(cache_dir)
    train_path, test_path = _ensure_ecg5000(cache)
    train_mat = _parse_ucr_ts_file(train_path).astype(np.float64)
    test_mat = _parse_ucr_ts_file(test_path).astype(np.float64)
    return train_mat, test_mat


def load_ecg200_matrices(
    *,
    cache_dir: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load UCR ECG200 train/test matrices without class labels.

    ECG200 contains 100 train and 100 test single-heartbeat traces, each with
    96 samples. Labels are intentionally ignored because the QRC benchmark
    uses the traces as forecasting/imputation-style signals.
    """
    cache = _resolve_ecg200_cache(cache_dir)
    train_path, test_path = _ensure_ecg200(cache)
    train_mat = _parse_ucr_ts_file(train_path).astype(np.float64)
    test_mat = _parse_ucr_ts_file(test_path).astype(np.float64)
    return train_mat, test_mat


def load_ecg200_concatenated(
    *,
    cache_dir: str | None = None,
    order: str = "train_then_test",
) -> np.ndarray:
    """Load ECG200 and concatenate heartbeat traces into one 1D series."""
    train_mat, test_mat = load_ecg200_matrices(cache_dir=cache_dir)
    if order == "train_then_test":
        mat = np.concatenate([train_mat, test_mat], axis=0)
    elif order == "test_then_train":
        mat = np.concatenate([test_mat, train_mat], axis=0)
    else:
        raise ValueError(f"Unknown order: {order}")
    return mat.reshape(-1).astype(np.float64)


def load_ecg200_series(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ECG200 as a concatenated univariate forecasting series."""
    del seed
    series = load_ecg200_concatenated(
        cache_dir=getattr(config, "ecg200_cache_dir", None),
    )
    usable_length = config.warmup_length + config.train_length + config.test_length
    max_tau = max(config.tau_values)
    required = max(
        usable_length + max_tau,
        usable_length + config.rollout_k,
    ) + 1
    if required > series.shape[0]:
        raise ValueError(
            f"ECG200 concatenated series too short: need {required}, "
            f"have {series.shape[0]} points."
        )
    window = series[:required].astype(np.float64)
    fit_end = config.warmup_length + config.train_length
    ref = window[:fit_end]
    ref_mean = float(ref.mean())
    ref_std = float(ref.std())
    if ref_std < 1e-12:
        ref_std = 1.0
    normalized = (window - ref_mean) / ref_std
    inputs = normalized[:usable_length].astype(np.float64)
    return inputs, normalized.astype(np.float64)


def load_ecg200_beatcurves(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ECG200 as independent 96-sample heartbeat episodes."""
    del seed
    train_mat, test_mat = load_ecg200_matrices(
        cache_dir=getattr(config, "ecg200_cache_dir", None),
    )
    ref = train_mat.reshape(-1)
    ref_mean = float(ref.mean())
    ref_std = float(ref.std())
    if ref_std < 1e-12:
        ref_std = 1.0
    train_norm = (train_mat - ref_mean) / ref_std
    test_norm = (test_mat - ref_mean) / ref_std
    return train_norm.astype(np.float64), test_norm.astype(np.float64)


def load_ecg5000_beatcurves(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ECG5000 as independent heartbeat episodes.

    ECG5000 provides 500 train and 4500 test 140-sample heartbeat traces. Labels
    are ignored because this study uses each trace as a forecasting curve.
    """
    del seed
    train_mat, test_mat = load_ecg5000_matrices(
        cache_dir=getattr(config, "ecg5000_cache_dir", None),
    )
    ref = train_mat.reshape(-1)
    ref_mean = float(ref.mean())
    ref_std = float(ref.std())
    if ref_std < 1e-12:
        ref_std = 1.0
    train_norm = (train_mat - ref_mean) / ref_std
    test_norm = (test_mat - ref_mean) / ref_std
    return train_norm.astype(np.float64), test_norm.astype(np.float64)


def _resolve_monash_cache(cache_dir: str | None, dataset_name: str) -> "Path":
    from pathlib import Path as _Path

    if cache_dir is None:
        return _Path(__file__).resolve().parents[2] / "data_cache" / dataset_name
    return _Path(cache_dir)


def _ensure_monash_file(
    *,
    cache_dir,
    filename: str,
    url: str,
) -> "Path":
    from pathlib import Path as _Path
    import urllib.request

    cache = _Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / filename
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as resp:
            path.write_bytes(resp.read())
    return path


def _parse_monash_tsf_file(path) -> list[np.ndarray]:
    """Parse a Monash repository .ts/.tsf file into a list of series arrays."""
    from pathlib import Path as _Path

    series_list: list[np.ndarray] = []
    in_data = False
    with _Path(path).open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower() == "@data":
                    in_data = True
                continue
            values_part = line.rsplit(":", maxsplit=1)[-1]
            values: list[float] = []
            for raw_value in values_part.split(","):
                value = raw_value.strip()
                if value in {"", "?", "NaN", "nan"}:
                    values.append(np.nan)
                else:
                    values.append(float(value))
            arr = np.asarray(values, dtype=np.float64)
            if arr.size:
                series_list.append(_fill_missing_values(arr))
    if not series_list:
        raise RuntimeError(f"No data rows parsed from {path}")
    return series_list


def _fill_missing_values(series: np.ndarray) -> np.ndarray:
    arr = np.asarray(series, dtype=np.float64).copy()
    if not np.isnan(arr).any():
        return arr
    good = np.isfinite(arr)
    if not good.any():
        raise ValueError("Cannot fill a series with no finite values")
    indices = np.arange(arr.shape[0], dtype=np.float64)
    arr[~good] = np.interp(indices[~good], indices[good], arr[good])
    return arr


def _select_real_series_window(
    *,
    raw: np.ndarray,
    config: ExperimentConfig,
    start_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    usable_length = config.warmup_length + config.train_length + config.test_length
    max_tau = max(config.tau_values)
    required = _required_series_length(
        usable_length=usable_length,
        max_tau=max_tau,
        rollout_k=config.rollout_k,
    )
    start = int(start_index)
    end = start + required
    if start < 0:
        raise ValueError(f"start_index must be nonnegative, got {start}")
    if end > raw.shape[0]:
        raise ValueError(
            f"Real series window too short: requested {start}:{end}, "
            f"have {raw.shape[0]} points."
        )
    window = np.asarray(raw[start:end], dtype=np.float64)
    fit_end = config.warmup_length + config.train_length
    ref = window[:fit_end]
    ref_mean = float(ref.mean())
    ref_std = float(ref.std())
    if ref_std < 1e-12:
        ref_std = 1.0
    normalized = (window - ref_mean) / ref_std
    inputs = normalized[:usable_length].astype(np.float64)
    return inputs, normalized.astype(np.float64)


def load_monash_series(
    dataset: str,
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load selected Monash real-world forecasting series.

    Supported datasets:
      - ``solar_10min``: 10-minute solar power production, default series 0.
      - ``pedestrian_counts``: hourly Melbourne pedestrian counts, default
        sensor series 0.
    """
    del seed
    if dataset == "solar_10min":
        cache = _resolve_monash_cache(
            getattr(config, "solar_10min_cache_dir", None),
            "solar_10min",
        )
        path = _ensure_monash_file(
            cache_dir=cache,
            filename="solar_10_minutes_dataset.ts",
            url="https://zenodo.org/records/3889974/files/solar_10_minutes_dataset.ts?download=1",
        )
        series_index = int(getattr(config, "solar_10min_series_index", 0))
        start_index = int(getattr(config, "solar_10min_start_index", 0))
    elif dataset == "pedestrian_counts":
        cache = _resolve_monash_cache(
            getattr(config, "pedestrian_counts_cache_dir", None),
            "pedestrian_counts",
        )
        path = _ensure_monash_file(
            cache_dir=cache,
            filename="pedestrian_counts_dataset.ts",
            url="https://zenodo.org/records/3892749/files/pedestrian_counts_dataset.ts?download=1",
        )
        series_index = int(getattr(config, "pedestrian_counts_series_index", 0))
        start_index = int(getattr(config, "pedestrian_counts_start_index", 0))
    else:
        raise ValueError(f"Unknown Monash dataset: {dataset}")

    all_series = _parse_monash_tsf_file(path)
    if series_index < 0 or series_index >= len(all_series):
        raise ValueError(
            f"{dataset} series_index={series_index} out of range; "
            f"available series: {len(all_series)}"
        )
    return _select_real_series_window(
        raw=all_series[series_index],
        config=config,
        start_index=start_index,
    )


def load_italy_power_demand_concatenated(
    *,
    cache_dir: str | None = None,
    order: str = "train_then_test",
) -> np.ndarray:
    """Load ItalyPowerDemand and concatenate all 1096 daily series into a
    single 26,304-point series. Order is train-then-test by default.

    Values are kept on the file's z-score scale; downstream code is
    responsible for any additional normalization.
    """
    cache = _resolve_power_demand_cache(cache_dir)
    train_path, test_path = _ensure_italy_power_demand(cache)
    train_mat = _parse_ucr_ts_file(train_path)
    test_mat = _parse_ucr_ts_file(test_path)
    if order == "train_then_test":
        mat = np.concatenate([train_mat, test_mat], axis=0)
    elif order == "test_then_train":
        mat = np.concatenate([test_mat, train_mat], axis=0)
    else:
        raise ValueError(f"Unknown order: {order}")
    return mat.reshape(-1)


def load_power_demand_series(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ItalyPowerDemand concatenated into a 1D univariate forecasting
    series. Inputs and target are the same (autoregressive)."""
    series = load_italy_power_demand_concatenated(
        cache_dir=getattr(config, "power_demand_cache_dir", None),
    )
    usable_length = config.warmup_length + config.train_length + config.test_length
    max_tau = max(config.tau_values)
    required = max(
        usable_length + max_tau,
        usable_length + config.rollout_k,
    ) + 1
    start = int(getattr(config, "power_demand_start_index", 0))
    end = start + required
    if end > series.shape[0]:
        raise ValueError(
            f"Power demand series too short: requested window {start}:{end}, "
            f"have {series.shape[0]} points."
        )
    window = series[start:end].astype(np.float64)
    # Normalize using only the (warmup+train) reference window so the test
    # distribution does not leak into normalization.
    fit_end = config.warmup_length + config.train_length
    ref = window[:fit_end]
    ref_min = float(ref.min())
    ref_max = float(ref.max())
    span = ref_max - ref_min if ref_max - ref_min > 1e-12 else 1.0
    normalized = (window - ref_min) / span
    inputs = normalized[:usable_length].astype(np.float64)
    return inputs, normalized.astype(np.float64)


def load_power_demand_daycurves(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ItalyPowerDemand as independent 24-point daily curves.

    Unlike ``load_power_demand_series``, this does not concatenate days into a
    long artificial sequence. Normalization uses train-day values only and is
    applied to train/test curves consistently.
    """
    cache = _resolve_power_demand_cache(getattr(config, "power_demand_cache_dir", None))
    train_path, test_path = _ensure_italy_power_demand(cache)
    train_mat = _parse_ucr_ts_file(train_path).astype(np.float64)
    test_mat = _parse_ucr_ts_file(test_path).astype(np.float64)

    ref = train_mat.reshape(-1)
    ref_min = float(ref.min())
    ref_max = float(ref.max())
    span = ref_max - ref_min if ref_max - ref_min > 1e-12 else 1.0
    train_norm = (train_mat - ref_min) / span
    test_norm = (test_mat - ref_min) / span
    return train_norm.astype(np.float64), test_norm.astype(np.float64)


def _resolve_etth1_cache(cache_dir: str | None) -> "Path":
    from pathlib import Path as _Path

    if cache_dir is None:
        return _Path(__file__).resolve().parents[2] / "data_cache" / "etth1"
    return _Path(cache_dir)


def _ensure_etth1(cache_dir) -> "Path":
    from pathlib import Path as _Path
    import urllib.request

    cache = _Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    csv_path = cache / "ETTh1.csv"
    if not csv_path.exists():
        url = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
        with urllib.request.urlopen(url, timeout=60) as resp:
            csv_path.write_bytes(resp.read())
    return csv_path


def load_etth1_series(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ETTh1 OT (oil temperature) column as a univariate autoregressive series.

    ETTh1 has 17,420 hourly records. We predict OT from its own history.
    Normalization uses only the warmup+train reference window (z-score).
    """
    import csv as _csv

    cache_dir = _resolve_etth1_cache(getattr(config, "etth1_cache_dir", None))
    csv_path = _ensure_etth1(cache_dir)

    ot_values: list[float] = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = _csv.DictReader(fh)
        for row in reader:
            ot_values.append(float(row["OT"]))
    series = np.array(ot_values, dtype=np.float64)

    usable_length = config.warmup_length + config.train_length + config.test_length
    max_tau = max(config.tau_values)
    required = max(usable_length + max_tau, usable_length + config.rollout_k) + 1
    start = int(getattr(config, "etth1_start_index", 0))
    end = start + required
    if end > series.shape[0]:
        raise ValueError(
            f"ETTh1 series too short: requested window {start}:{end}, "
            f"have {series.shape[0]} points."
        )

    window = series[start:end].astype(np.float64)
    fit_end = config.warmup_length + config.train_length
    ref = window[:fit_end]
    ref_mean = float(ref.mean())
    ref_std = float(ref.std())
    if ref_std < 1e-12:
        ref_std = 1.0
    normalized = (window - ref_mean) / ref_std
    inputs = normalized[:usable_length].astype(np.float64)
    return inputs, normalized.astype(np.float64)


def generate_noisy_multiscale_trendy_sinusoid(
    *,
    length: int,
    seed: int | None,
    short_period: float,
    mid_period: float,
    long_period: float,
    amp_period: float,
    noise_scale: float,
    trend_scale: float,
    interaction_scale: float,
) -> np.ndarray:
    """Generate a synthetic multi-scale, trended, noisy sinusoid.

    The signal extends the simple noisy trendy sinusoid with amplitude
    modulation, medium/long periods, weak nonlinear interaction, and colored
    observation noise. This is designed to stress multi-scale feedback context.
    """
    rng = np.random.default_rng(0 if seed is None else int(seed))
    t = np.arange(length, dtype=np.float64)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=4)
    slope = rng.uniform(-float(trend_scale), float(trend_scale))

    short = np.sin(2.0 * np.pi * t / float(short_period) + phases[0])
    mid = np.sin(2.0 * np.pi * t / float(mid_period) + phases[1])
    long = np.sin(2.0 * np.pi * t / float(long_period) + phases[2])
    amp = 1.0 + 0.35 * np.sin(2.0 * np.pi * t / float(amp_period) + phases[3])
    trend = slope * (t / max(1.0, float(length - 1)) - 0.5)
    interaction = float(interaction_scale) * short * long

    white = rng.normal(0.0, 1.0, size=length)
    colored = np.empty(length, dtype=np.float64)
    prev = 0.0
    for idx, value in enumerate(white):
        prev = 0.65 * prev + value
        colored[idx] = prev
    colored = colored / max(float(colored.std()), 1e-12)

    return (
        amp * short
        + 0.55 * mid
        + 0.30 * long
        + interaction
        + trend
        + float(noise_scale) * colored
    ).astype(np.float64)


def load_synthetic_nmts_series(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a synthetic noisy multi-scale trendy sinusoid forecasting series."""
    usable_length = config.warmup_length + config.train_length + config.test_length
    max_tau = max(config.tau_values)
    required = _required_series_length(
        usable_length=usable_length,
        max_tau=max_tau,
        rollout_k=config.rollout_k,
    )
    raw = generate_noisy_multiscale_trendy_sinusoid(
        length=required,
        seed=seed,
        short_period=config.synthetic_short_period,
        mid_period=config.synthetic_mid_period,
        long_period=config.synthetic_long_period,
        amp_period=config.synthetic_amp_period,
        noise_scale=config.synthetic_noise_scale,
        trend_scale=config.synthetic_trend_scale,
        interaction_scale=config.synthetic_interaction_scale,
    )

    fit_end = config.warmup_length + config.train_length
    ref = raw[:fit_end]
    ref_mean = float(ref.mean())
    ref_std = float(ref.std())
    if ref_std < 1e-12:
        ref_std = 1.0
    normalized = (raw - ref_mean) / ref_std
    inputs = normalized[:usable_length].astype(np.float64)
    return inputs, normalized.astype(np.float64)


def _single_site_operator(
    op: np.ndarray,
    *,
    site: int,
    n_spins: int,
) -> np.ndarray:
    identity = np.eye(2, dtype=np.complex128)
    factors = [identity] * n_spins
    factors[site] = op
    result = factors[0]
    for factor in factors[1:]:
        result = np.kron(result, factor)
    return result


@lru_cache(maxsize=32)
def _long_range_xy_raw_series(
    *,
    length: int,
    n_spins: int,
    alpha: float,
    gamma: float,
    field: float,
    coupling: float,
    time_step: float,
    initial_state: str,
    observable: str,
) -> np.ndarray:
    """Generate a long-range XY dynamics series by exact diagonalization.

    The default observable is staggered magnetization, which remains dynamic
    even in total-magnetization-conserving XY limits.
    """
    if n_spins <= 1:
        raise ValueError(f"long_xy_n_spins must be at least 2, got {n_spins}")
    if n_spins > 10:
        raise ValueError(
            "Dense exact diagonalization is intended for long_xy_n_spins <= 10; "
            f"got {n_spins}."
        )
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")

    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    x_ops = [_single_site_operator(sx, site=i, n_spins=n_spins) for i in range(n_spins)]
    y_ops = [_single_site_operator(sy, site=i, n_spins=n_spins) for i in range(n_spins)]
    z_ops = [_single_site_operator(sz, site=i, n_spins=n_spins) for i in range(n_spins)]

    dim = 2**n_spins
    hamiltonian = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(n_spins):
        for j in range(i + 1, n_spins):
            distance = float(j - i)
            strength = float(coupling) / (distance ** float(alpha))
            hamiltonian += strength * (
                (1.0 + float(gamma)) * (x_ops[i] @ x_ops[j])
                + (1.0 - float(gamma)) * (y_ops[i] @ y_ops[j])
            )
    for i in range(n_spins):
        hamiltonian += float(field) * z_ops[i]

    if initial_state == "neel":
        bits = [(i % 2) for i in range(n_spins)]
    elif initial_state == "domain_wall":
        bits = [0 if i < n_spins // 2 else 1 for i in range(n_spins)]
    else:
        raise ValueError(
            "long_xy_initial_state must be one of {'neel', 'domain_wall'}, "
            f"got {initial_state!r}."
        )
    basis_index = 0
    for bit in bits:
        basis_index = (basis_index << 1) | bit
    psi0 = np.zeros(dim, dtype=np.complex128)
    psi0[basis_index] = 1.0

    if observable == "staggered_z":
        obs = sum(((-1.0) ** i) * z_ops[i] for i in range(n_spins)) / float(n_spins)
    elif observable == "site0_z":
        obs = z_ops[0]
    else:
        raise ValueError(
            "long_xy_observable must be one of {'staggered_z', 'site0_z'}, "
            f"got {observable!r}."
        )

    evals, evecs = np.linalg.eigh(hamiltonian)
    coeff0 = evecs.conj().T @ psi0
    obs_eigen = evecs.conj().T @ obs @ evecs

    times = float(time_step) * np.arange(length, dtype=np.float64)
    series = np.empty(length, dtype=np.float64)
    for idx, time in enumerate(times):
        coeff_t = coeff0 * np.exp(-1.0j * evals * time)
        series[idx] = float(np.real(np.vdot(coeff_t, obs_eigen @ coeff_t)))
    return series


def load_long_range_xy_series(
    *,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the long-range XY spin-chain forecasting benchmark.

    The target is a normalized exact-dynamics observable. Inputs and targets
    are the same univariate series, so the task is direct autoregressive
    multi-horizon forecasting.
    """
    del seed  # The physical trajectory is fixed; method seeds sample reservoirs.
    usable_length = config.warmup_length + config.train_length + config.test_length
    max_tau = max(config.tau_values)
    required = _required_series_length(
        usable_length=usable_length,
        max_tau=max_tau,
        rollout_k=config.rollout_k,
    )
    raw = _long_range_xy_raw_series(
        length=required,
        n_spins=int(config.long_xy_n_spins),
        alpha=float(config.long_xy_alpha),
        gamma=float(config.long_xy_gamma),
        field=float(config.long_xy_field),
        coupling=float(config.long_xy_coupling),
        time_step=float(config.long_xy_time_step),
        initial_state=str(config.long_xy_initial_state),
        observable=str(config.long_xy_observable),
    )

    fit_end = config.warmup_length + config.train_length
    ref = raw[:fit_end]
    ref_mean = float(ref.mean())
    ref_std = float(ref.std())
    if ref_std < 1e-12:
        ref_std = 1.0
    normalized = (raw - ref_mean) / ref_std
    inputs = normalized[:usable_length].astype(np.float64)
    return inputs, normalized.astype(np.float64)


def resolve_long_range_xy_config(
    dataset: str,
    config: ExperimentConfig,
) -> ExperimentConfig:
    """Resolve named long-range XY benchmark presets.

    The four formal XY tasks isolate two factors:
      - interaction range: shorter-range (alpha=2.5) vs long-range (alpha=0.5)
      - temporal sampling: dt=0.3 vs dt=0.6
    Other physical knobs are held fixed so the effect is interpretable.
    """
    fixed = {
        "long_xy_gamma": 0.8,
        "long_xy_field": 0.3,
        "long_xy_coupling": 1.0,
        "long_xy_initial_state": "domain_wall",
        "long_xy_observable": "site0_z",
    }
    if dataset == "long_range_xy":
        return config
    if dataset in {"long_xy_sr_dt030", "long_xy_sr_dt030_s50"}:
        return replace(config, long_xy_alpha=2.5, long_xy_time_step=0.3, **fixed)
    if dataset in {"long_xy_sr_dt060", "long_xy_sr_dt060_s50"}:
        return replace(config, long_xy_alpha=2.5, long_xy_time_step=0.6, **fixed)
    if dataset == "long_xy_lr_dt030":
        return replace(config, long_xy_alpha=0.5, long_xy_time_step=0.3, **fixed)
    if dataset == "long_xy_lr_dt060":
        return replace(config, long_xy_alpha=0.5, long_xy_time_step=0.6, **fixed)
    raise ValueError(f"Unknown long-range XY preset: {dataset}")


def resolve_synthetic_nmts_config(
    dataset: str,
    config: ExperimentConfig,
) -> ExperimentConfig:
    if dataset == "synthetic_nmts":
        return config
    if dataset == "synthetic_nmts_easy":
        return replace(
            config,
            synthetic_noise_scale=0.02,
            synthetic_trend_scale=0.10,
            synthetic_interaction_scale=0.05,
        )
    if dataset == "synthetic_nmts_medium":
        return replace(
            config,
            synthetic_noise_scale=0.05,
            synthetic_trend_scale=0.30,
            synthetic_interaction_scale=0.20,
        )
    if dataset == "synthetic_nmts_hard":
        return replace(
            config,
            synthetic_noise_scale=0.08,
            synthetic_trend_scale=0.45,
            synthetic_interaction_scale=0.35,
        )
    raise ValueError(f"Unknown synthetic NMTS preset: {dataset}")


def load_dataset(
    dataset: str,
    config: ExperimentConfig,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "ising_nonintegrable":
        return load_ising_series(regime="nonintegrable", config=config, seed=seed)
    if dataset == "ecg200":
        return load_ecg200_series(config=config, seed=seed)
    if dataset == "power_demand":
        return load_power_demand_series(config=config, seed=seed)
    if dataset == "etth1":
        return load_etth1_series(config=config, seed=seed)
    if dataset in {"solar_10min", "pedestrian_counts"}:
        return load_monash_series(dataset, config=config, seed=seed)
    if dataset in {
        "long_range_xy",
        "long_xy_sr_dt030",
        "long_xy_sr_dt060",
        "long_xy_sr_dt030_s50",
        "long_xy_sr_dt060_s50",
        "long_xy_lr_dt030",
        "long_xy_lr_dt060",
    }:
        return load_long_range_xy_series(
            config=resolve_long_range_xy_config(dataset, config),
            seed=seed,
        )
    if dataset in {
        "synthetic_nmts",
        "synthetic_nmts_easy",
        "synthetic_nmts_medium",
        "synthetic_nmts_hard",
    }:
        return load_synthetic_nmts_series(
            config=resolve_synthetic_nmts_config(dataset, config),
            seed=seed,
        )
    raise ValueError(f"Unknown dataset: {dataset}")


def build_target_matrix(
    target_series: np.ndarray,
    *,
    tau_values: Sequence[int],
    usable_length: int,
) -> np.ndarray:
    """Columns correspond to targets shifted by tau_f relative to anchor time t."""
    return np.column_stack(
        [target_series[tau_f : tau_f + usable_length] for tau_f in tau_values]
    ).astype(np.float64)
