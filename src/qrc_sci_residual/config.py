"""Experiment configuration dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class ExperimentConfig:
    """All knobs for a single training+evaluation run.

    Kept flat so sweeps can serialize to CSV/JSON cleanly.
    """

    # Data windows
    warmup_length: int = 50
    train_length: int = 400
    test_length: int = 300
    validation_fraction: float = 0.2

    # Forecasting targets
    tau_values: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

    # Feedback model
    context_mode: str = "z_history"
    context_history: int = 4
    feedback_hidden_dim: int = 32
    residual_alpha: float = 0.1

    # Extra lookahead margin used when sizing generated/cached series.
    rollout_k: int = 5
    grad_clip: float | None = 1.0

    # Training
    epochs: int = 60
    patience: int = 10
    validation_interval: int = 1
    feedback_lr: float = 5e-4
    weight_decay: float = 1e-4
    feedback_l2_on_deltas: float = 1e-3
    early_stop_metric: str = "mean_log_nmse"
    readout_ridge_beta: float = 0.0
    feedback_ema_alpha: float | None = None
    feedback_filter: str = "none"
    feedback_filter_process_var: float = 1e-3
    feedback_filter_deadband_c: float = 2.0
    readout_denoise: str = "none"
    readout_ema_alpha: float = 0.3
    readout_pca_components: int = 4

    # GMS-RFC: multi-scale context + gated feedback
    gms_short_delay: int = 4
    gms_long_delay: int = 16
    gms_gate_l1_penalty: float = 0.0

    # ESN baselines
    esn_spectral_radii: tuple[float, ...] = (0.5, 0.75, 0.95)
    esn_learning_rates: tuple[float, ...] = (0.4, 0.8, 1.0)
    esn_ridge_beta: float = 1e-5

    # Reservoir
    n_qubits: int = 8
    a_in: float = 0.001
    a_fb: float = 2.5
    qrc_backend: str = "tensorcircuit"
    tensorcircuit_backend: str = "jax"
    qrc_depolarizing_prob: float = 0.0
    qrc_depolarizing_after_reservoir: bool = True
    qrc_noise_mc_samples: int = 1
    qrc_measurement_shots: int | None = None
    qrc_feedback_measurement_shots: int | None = None
    qrc_readout_measurement_shots: int | None = None
    qrc_shot_split_groups: int = 1

    # Dataset-specific
    ising_time_step: float = 0.05
    ising_n_spins: int = 5
    ising_discard: int = 0
    power_demand_start_index: int = 0
    power_demand_cache_dir: str | None = None
    ecg200_cache_dir: str | None = None
    ecg5000_cache_dir: str | None = None
    etth1_start_index: int = 0
    etth1_cache_dir: str | None = None
    solar_10min_start_index: int = 0
    solar_10min_series_index: int = 0
    solar_10min_cache_dir: str | None = None
    pedestrian_counts_start_index: int = 0
    pedestrian_counts_series_index: int = 0
    pedestrian_counts_cache_dir: str | None = None
    synthetic_short_period: float = 12.0
    synthetic_mid_period: float = 32.0
    synthetic_long_period: float = 96.0
    synthetic_amp_period: float = 160.0
    synthetic_noise_scale: float = 0.05
    synthetic_trend_scale: float = 0.3
    synthetic_interaction_scale: float = 0.2

    # Long-range XY spin-chain benchmark
    long_xy_n_spins: int = 8
    long_xy_alpha: float = 1.0
    long_xy_gamma: float = 0.5
    long_xy_field: float = 0.7
    long_xy_coupling: float = 1.0
    long_xy_time_step: float = 0.1
    long_xy_initial_state: str = "neel"
    long_xy_observable: str = "staggered_z"


def smoke_config() -> ExperimentConfig:
    """Tiny config for CI/smoke tests: runs end-to-end in <60s."""
    return ExperimentConfig(
        warmup_length=20,
        train_length=80,
        test_length=60,
        validation_fraction=0.25,
        tau_values=(1, 2, 3, 5),
        rollout_k=3,
        epochs=5,
        patience=3,
    )


def feedback_measurement_shots(config: ExperimentConfig) -> int | None:
    """Effective finite-shot budget for recurrent feedback observations."""
    if config.qrc_feedback_measurement_shots is not None:
        return int(config.qrc_feedback_measurement_shots)
    return config.qrc_measurement_shots


def readout_measurement_shots(config: ExperimentConfig) -> int | None:
    """Effective finite-shot budget for readout features."""
    if config.qrc_readout_measurement_shots is not None:
        return int(config.qrc_readout_measurement_shots)
    return config.qrc_measurement_shots
