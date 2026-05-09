"""Smoke tests: verify that each module imports and runs end-to-end on tiny data."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from qrc_innovations.readout import fit_readout_matrix, predict_readout_matrix
from qrc_sci_residual.config import (
    ExperimentConfig,
    feedback_measurement_shots,
    readout_measurement_shots,
    smoke_config,
)
from qrc_sci_residual.data import (
    build_target_matrix,
    load_ecg200_beatcurves,
    load_ecg200_series,
    load_ecg5000_beatcurves,
    load_ising_series,
    load_dataset,
    load_long_range_xy_series,
    load_monash_series,
    resolve_synthetic_nmts_config,
    resolve_long_range_xy_config,
    load_synthetic_nmts_series,
)
from qrc_sci_residual.stats import aggregate_per_tau, paired_wilcoxon
from qrc_sci_residual.pipeline import _qrc_config


def test_smoke_config_produces_reasonable_windows():
    cfg = smoke_config()
    assert cfg.warmup_length + cfg.train_length + cfg.test_length == 20 + 80 + 60
    assert cfg.rollout_k <= cfg.train_length
    assert cfg.qrc_backend == "tensorcircuit"
    assert cfg.tensorcircuit_backend == "jax"


def test_measurement_shot_channels_preserve_legacy_shared_budget():
    cfg = replace(
        smoke_config(),
        qrc_measurement_shots=2048,
        qrc_feedback_measurement_shots=None,
        qrc_readout_measurement_shots=None,
    )

    assert feedback_measurement_shots(cfg) == 2048
    assert readout_measurement_shots(cfg) == 2048


def test_measurement_shot_channels_allow_feedback_readout_ablation():
    cfg = replace(
        smoke_config(),
        qrc_measurement_shots=None,
        qrc_feedback_measurement_shots=2048,
        qrc_readout_measurement_shots=None,
    )
    assert feedback_measurement_shots(cfg) == 2048
    assert readout_measurement_shots(cfg) is None

    cfg = replace(
        smoke_config(),
        qrc_measurement_shots=None,
        qrc_feedback_measurement_shots=None,
        qrc_readout_measurement_shots=2048,
    )
    assert feedback_measurement_shots(cfg) is None
    assert readout_measurement_shots(cfg) == 2048


def test_qrc_config_uses_requested_qubit_count_and_valid_feedback_pairs():
    cfg = replace(smoke_config(), n_qubits=6)
    qrc_cfg = _qrc_config(1, cfg)
    assert qrc_cfg.n_qubits == 6
    assert len(qrc_cfg.feedback_pairs) == 6
    assert all(0 <= left < cfg.n_qubits for left, _ in qrc_cfg.feedback_pairs)
    assert all(0 <= right < cfg.n_qubits for _, right in qrc_cfg.feedback_pairs)


def test_ising_loader_shapes():
    cfg = smoke_config()
    inputs, series = load_ising_series(regime="nonintegrable", config=cfg, seed=0)
    usable = cfg.warmup_length + cfg.train_length + cfg.test_length
    max_tau = max(cfg.tau_values)
    assert inputs.ndim == 1
    assert inputs.shape[0] == usable
    assert series.shape[0] >= usable + max_tau


def test_synthetic_nmts_loader_shapes_and_seed_reproducibility():
    cfg = smoke_config()
    inputs_a, series_a = load_synthetic_nmts_series(config=cfg, seed=0)
    inputs_b, series_b = load_synthetic_nmts_series(config=cfg, seed=0)
    inputs_c, series_c = load_synthetic_nmts_series(config=cfg, seed=1)
    usable = cfg.warmup_length + cfg.train_length + cfg.test_length
    max_tau = max(cfg.tau_values)
    assert inputs_a.ndim == 1
    assert inputs_a.shape[0] == usable
    assert series_a.shape[0] >= usable + max_tau
    np.testing.assert_allclose(inputs_a, inputs_b)
    np.testing.assert_allclose(series_a, series_b)
    assert not np.allclose(inputs_a, inputs_c)


def test_synthetic_nmts_named_presets_increase_difficulty():
    cfg = smoke_config()
    easy = resolve_synthetic_nmts_config("synthetic_nmts_easy", cfg)
    medium = resolve_synthetic_nmts_config("synthetic_nmts_medium", cfg)
    hard = resolve_synthetic_nmts_config("synthetic_nmts_hard", cfg)

    assert easy.synthetic_noise_scale < medium.synthetic_noise_scale < hard.synthetic_noise_scale
    assert easy.synthetic_trend_scale < medium.synthetic_trend_scale < hard.synthetic_trend_scale
    assert easy.synthetic_interaction_scale < medium.synthetic_interaction_scale < hard.synthetic_interaction_scale


def test_named_synthetic_nmts_presets_load_from_dataset_name():
    cfg = smoke_config()
    for dataset in ("synthetic_nmts_easy", "synthetic_nmts_medium", "synthetic_nmts_hard"):
        inputs, series = load_dataset(dataset, cfg, seed=0)
        assert inputs.ndim == 1
        assert series.ndim == 1
        assert inputs.shape[0] == cfg.warmup_length + cfg.train_length + cfg.test_length
        assert series.shape[0] >= inputs.shape[0] + max(cfg.tau_values)


def _write_ucr_ts(path, rows: list[list[float]]) -> None:
    lines = [
        "@problemName ECG200",
        "@timestamps false",
        "@univariate true",
        "@classLabel true -1 1",
        "@data",
    ]
    for idx, values in enumerate(rows):
        label = "1" if idx % 2 == 0 else "-1"
        lines.append(",".join(str(v) for v in values) + f":{label}")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_monash_tsf(path, rows: list[list[float]]) -> None:
    lines = [
        "@attribute series_name string",
        "@attribute start_timestamp date",
        "@frequency hourly",
        "@horizon 24",
        "@missing false",
        "@equallength false",
        "@data",
    ]
    for idx, values in enumerate(rows):
        series = ",".join("?" if value is None else str(value) for value in values)
        lines.append(f"s{idx}:2020-01-01 00-00-00:{series}")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_ecg200_loaders_use_cached_ucr_ts_files(tmp_path):
    train_rows = [[float(i + j) for j in range(12)] for i in range(6)]
    test_rows = [[float(100 + i + j) for j in range(12)] for i in range(6)]
    _write_ucr_ts(tmp_path / "ECG200_TRAIN.ts", train_rows)
    _write_ucr_ts(tmp_path / "ECG200_TEST.ts", test_rows)

    cfg = ExperimentConfig(
        warmup_length=2,
        train_length=5,
        test_length=4,
        tau_values=(1, 2),
        rollout_k=2,
        ecg200_cache_dir=str(tmp_path),
    )

    inputs, series = load_ecg200_series(config=cfg, seed=0)
    assert inputs.ndim == 1
    assert inputs.shape[0] == cfg.warmup_length + cfg.train_length + cfg.test_length
    assert series.shape[0] >= inputs.shape[0] + max(cfg.tau_values)

    train_curves, test_curves = load_ecg200_beatcurves(config=cfg)
    assert train_curves.shape == (6, 12)
    assert test_curves.shape == (6, 12)
    assert np.isfinite(train_curves).all()
    assert np.isfinite(test_curves).all()

    dataset_inputs, dataset_series = load_dataset("ecg200", cfg, seed=0)
    np.testing.assert_allclose(dataset_inputs, inputs)
    np.testing.assert_allclose(dataset_series, series)


def test_ecg5000_beatcurve_loader_uses_cached_ucr_ts_files(tmp_path):
    train_rows = [[float(i + j) for j in range(16)] for i in range(8)]
    test_rows = [[float(50 + i + j) for j in range(16)] for i in range(7)]
    _write_ucr_ts(tmp_path / "ECG5000_TRAIN.ts", train_rows)
    _write_ucr_ts(tmp_path / "ECG5000_TEST.ts", test_rows)

    cfg = ExperimentConfig(
        warmup_length=2,
        train_length=5,
        test_length=4,
        tau_values=(1, 2),
        rollout_k=2,
        ecg5000_cache_dir=str(tmp_path),
    )

    train_curves, test_curves = load_ecg5000_beatcurves(config=cfg)
    assert train_curves.shape == (8, 16)
    assert test_curves.shape == (7, 16)
    assert abs(float(train_curves.mean())) < 1e-12
    assert np.isfinite(test_curves).all()


def test_monash_real_series_loaders_use_cached_tsf_files(tmp_path):
    solar_cache = tmp_path / "solar"
    pedestrian_cache = tmp_path / "pedestrian"
    solar_cache.mkdir()
    pedestrian_cache.mkdir()
    _write_monash_tsf(
        solar_cache / "solar_10_minutes_dataset.ts",
        [
            [0.0, 0.0, 0.2, 0.5, 0.7, 0.2, 0.0, 0.0] * 12,
            [0.1, 0.4, 0.8, 0.4, 0.1, 0.0] * 16,
        ],
    )
    _write_monash_tsf(
        pedestrian_cache / "pedestrian_counts_dataset.ts",
        [
            [2.0, 3.0, 5.0, 8.0, 5.0, 3.0] * 16,
            [10.0, 9.0, 8.0, None, 6.0, 5.0] * 16,
        ],
    )

    cfg = ExperimentConfig(
        warmup_length=8,
        train_length=32,
        test_length=24,
        tau_values=(1, 2, 3),
        rollout_k=3,
        solar_10min_cache_dir=str(solar_cache),
        pedestrian_counts_cache_dir=str(pedestrian_cache),
        solar_10min_series_index=1,
        pedestrian_counts_series_index=0,
    )

    solar_inputs, solar_series = load_monash_series(
        "solar_10min",
        config=cfg,
    )
    pedestrian_inputs, pedestrian_series = load_dataset(
        "pedestrian_counts",
        cfg,
        seed=0,
    )

    assert solar_inputs.shape[0] == cfg.warmup_length + cfg.train_length + cfg.test_length
    assert solar_series.shape[0] >= solar_inputs.shape[0] + max(cfg.tau_values)
    assert pedestrian_inputs.shape == solar_inputs.shape
    assert np.isfinite(solar_inputs).all()
    assert np.isfinite(pedestrian_series).all()


def test_long_range_xy_loader_shapes():
    cfg = replace(smoke_config(), long_xy_n_spins=4)
    inputs, series = load_long_range_xy_series(config=cfg, seed=0)
    usable = cfg.warmup_length + cfg.train_length + cfg.test_length
    max_tau = max(cfg.tau_values)
    assert inputs.ndim == 1
    assert inputs.shape[0] == usable
    assert series.shape[0] >= usable + max_tau
    assert np.isfinite(inputs).all()


def test_long_range_xy_loads_from_dataset_name():
    cfg = replace(smoke_config(), long_xy_n_spins=4)
    inputs, series = load_dataset("long_range_xy", cfg, seed=0)
    assert inputs.shape[0] == cfg.warmup_length + cfg.train_length + cfg.test_length
    assert series.ndim == 1


def test_named_long_range_xy_presets_load_from_dataset_name():
    cfg = replace(smoke_config(), long_xy_n_spins=4)
    expected = {
        "long_xy_sr_dt030": (2.5, 0.3),
        "long_xy_sr_dt060": (2.5, 0.6),
        "long_xy_sr_dt030_s50": (2.5, 0.3),
        "long_xy_sr_dt060_s50": (2.5, 0.6),
        "long_xy_lr_dt030": (0.5, 0.3),
        "long_xy_lr_dt060": (0.5, 0.6),
    }
    for dataset, (alpha, dt) in expected.items():
        resolved = resolve_long_range_xy_config(dataset, cfg)
        assert resolved.long_xy_alpha == alpha
        assert resolved.long_xy_time_step == dt
        assert resolved.long_xy_gamma == 0.8
        assert resolved.long_xy_field == 0.3
        assert resolved.long_xy_initial_state == "domain_wall"
        assert resolved.long_xy_observable == "site0_z"
        inputs, series = load_dataset(dataset, cfg, seed=0)
        assert inputs.shape[0] == cfg.warmup_length + cfg.train_length + cfg.test_length
        assert series.ndim == 1


def test_build_target_matrix_shapes():
    series = np.arange(200, dtype=np.float64)
    tau_values = (1, 2, 5)
    usable = 100
    matrix = build_target_matrix(series, tau_values=tau_values, usable_length=usable)
    assert matrix.shape == (usable, len(tau_values))
    assert matrix[0, 0] == 1.0
    assert matrix[0, 1] == 2.0
    assert matrix[0, 2] == 5.0


def test_readout_ridge_regularizes_features_but_not_bias():
    states = np.zeros((6, 2), dtype=np.float64)
    targets = np.full((6, 1), 0.75, dtype=np.float64)

    weights = fit_readout_matrix(states, targets, ridge_beta=1.0)
    predictions = predict_readout_matrix(states, weights)

    np.testing.assert_allclose(weights[:-1], 0.0, atol=1e-12)
    np.testing.assert_allclose(weights[-1], 0.75, atol=1e-12)
    np.testing.assert_allclose(predictions, targets, atol=1e-12)


def test_readout_causal_ema_denoises_features_without_future_leakage():
    from qrc_innovations.readout import causal_ema_states

    states = np.array([[0.0], [1.0], [0.0]], dtype=np.float64)
    filtered = causal_ema_states(states, alpha=0.5)

    np.testing.assert_allclose(filtered[:, 0], [0.0, 0.5, 0.25], atol=1e-12)


def test_readout_pca_denoising_fits_basis_only_on_fit_window():
    from qrc_innovations.readout import denoise_readout_states

    train_rows = np.array(
        [
            [0.0, 0.0, 3.0],
            [1.0, 1.0, 2.0],
            [2.0, 2.0, 1.0],
            [3.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    states_a = np.vstack([train_rows, np.array([[10.0, -10.0, 100.0]])])
    states_b = np.vstack([train_rows, np.array([[-20.0, 20.0, -100.0]])])

    denoised_a = denoise_readout_states(
        states_a,
        fit_window=slice(0, 4),
        mode="pca",
        pca_components=1,
    )
    denoised_b = denoise_readout_states(
        states_b,
        fit_window=slice(0, 4),
        mode="pca",
        pca_components=1,
    )

    assert denoised_a.shape == (5, 1)
    np.testing.assert_allclose(denoised_a[:4], denoised_b[:4], atol=1e-12)


def _skip_if_tensorcircuit_unusable() -> None:
    try:
        import tensorcircuit  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment guard
        pytest.skip(f"tensorcircuit is not usable in this Python environment: {exc}")


def test_tensorcircuit_qrc_matches_exact_numpy_cycle():
    _skip_if_tensorcircuit_unusable()
    from qrc_innovations.qrc import QRCConfig, run_qrc_cycle, sample_haar_unitary
    from qrc_innovations.tensorcircuit_qrc import run_tensorcircuit_qrc_cycle

    config = QRCConfig(input_pairs=((0, 1), (2, 3)))
    u_res = sample_haar_unitary(config.n_qubits, seed=123)
    input_vector = np.array([0.25, -0.5], dtype=np.float64)
    feedback_vector = np.linspace(-0.75, 0.75, config.n_qubits, dtype=np.float64)

    expected = run_qrc_cycle(
        input_vector=input_vector,
        z_prev=feedback_vector,
        u_res=u_res,
        config=config,
    )
    actual = run_tensorcircuit_qrc_cycle(
        input_vector=input_vector,
        z_prev=feedback_vector,
        u_res=u_res,
        config=config,
        backend="numpy",
    )
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)


def test_tensorcircuit_qrc_supports_seeded_depolarizing_and_shots():
    _skip_if_tensorcircuit_unusable()
    from qrc_innovations.qrc import QRCConfig, sample_haar_unitary
    from qrc_innovations.tensorcircuit_qrc import run_tensorcircuit_qrc_cycle

    config = QRCConfig(input_pairs=((0, 1), (2, 3)))
    u_res = sample_haar_unitary(config.n_qubits, seed=321)
    input_vector = np.array([0.4, -0.2], dtype=np.float64)
    feedback_vector = np.linspace(-0.5, 0.5, config.n_qubits, dtype=np.float64)

    exact = run_tensorcircuit_qrc_cycle(
        input_vector=input_vector,
        z_prev=feedback_vector,
        u_res=u_res,
        config=config,
        backend="numpy",
    )
    noisy_a = run_tensorcircuit_qrc_cycle(
        input_vector=input_vector,
        z_prev=feedback_vector,
        u_res=u_res,
        config=config,
        backend="numpy",
        depolarizing_prob=0.5,
        noise_mc_samples=4,
        measurement_shots=32,
        seed=77,
    )
    noisy_b = run_tensorcircuit_qrc_cycle(
        input_vector=input_vector,
        z_prev=feedback_vector,
        u_res=u_res,
        config=config,
        backend="numpy",
        depolarizing_prob=0.5,
        noise_mc_samples=4,
        measurement_shots=32,
        seed=77,
    )

    assert noisy_a.shape == (config.n_qubits,)
    assert np.all(noisy_a >= -1.0)
    assert np.all(noisy_a <= 1.0)
    np.testing.assert_allclose(noisy_a, noisy_b)
    assert not np.allclose(noisy_a, exact)


def test_tensorcircuit_qrc_jax_noise_avoids_python_depolarizing_loop(monkeypatch):
    _skip_if_tensorcircuit_unusable()
    pytest.importorskip("jax")
    from qrc_innovations.qrc import QRCConfig, sample_haar_unitary
    import qrc_innovations.tensorcircuit_qrc as tc_qrc

    def fail_if_python_noise_loop_is_used(**_kwargs):
        raise AssertionError("JAX noisy MC should be vectorized and jitted")

    monkeypatch.setattr(
        tc_qrc,
        "_apply_depolarizing2_layer",
        fail_if_python_noise_loop_is_used,
    )

    config = QRCConfig(input_pairs=((0, 1), (2, 3)))
    u_res = sample_haar_unitary(config.n_qubits, seed=333)

    actual = tc_qrc.run_tensorcircuit_qrc_cycle(
        input_vector=np.array([0.3, -0.1], dtype=np.float64),
        z_prev=np.linspace(-0.4, 0.4, config.n_qubits, dtype=np.float64),
        u_res=u_res,
        config=config,
        backend="jax",
        depolarizing_prob=0.2,
        noise_mc_samples=3,
        measurement_shots=None,
        seed=99,
    )

    assert actual.shape == (config.n_qubits,)
    assert np.all(actual >= -1.0)
    assert np.all(actual <= 1.0)


def test_tensorcircuit_qrc_rejects_invalid_noise_settings():
    _skip_if_tensorcircuit_unusable()
    from qrc_innovations.qrc import QRCConfig, sample_haar_unitary
    from qrc_innovations.tensorcircuit_qrc import run_tensorcircuit_qrc_cycle

    config = QRCConfig()
    u_res = sample_haar_unitary(config.n_qubits, seed=22)
    kwargs = {
        "input_vector": np.array([0.1], dtype=np.float64),
        "z_prev": np.zeros(config.n_qubits, dtype=np.float64),
        "u_res": u_res,
        "config": config,
        "backend": "numpy",
    }

    with pytest.raises(ValueError, match="depolarizing_prob"):
        run_tensorcircuit_qrc_cycle(**kwargs, depolarizing_prob=-0.1)
    with pytest.raises(ValueError, match="noise_mc_samples"):
        run_tensorcircuit_qrc_cycle(**kwargs, noise_mc_samples=0)
    with pytest.raises(ValueError, match="measurement_shots"):
        run_tensorcircuit_qrc_cycle(**kwargs, measurement_shots=0)


def test_tensorcircuit_feedback_filters_are_measurement_confidence_aware():
    from qrc_innovations.tensorcircuit_qrc import _filter_feedback_observation

    previous = np.array([0.0, 0.0], dtype=np.float64)
    observed = np.array([0.01, 0.5], dtype=np.float64)

    deadband = _filter_feedback_observation(
        previous=previous,
        observed=observed,
        measurement_shots=100,
        mode="deadband",
        process_var=1e-3,
        deadband_c=2.0,
    )
    np.testing.assert_allclose(deadband, [0.0, 0.5])

    observer_low_process = _filter_feedback_observation(
        previous=previous,
        observed=observed,
        measurement_shots=100,
        mode="observer",
        process_var=1e-4,
        deadband_c=2.0,
    )
    observer_high_process = _filter_feedback_observation(
        previous=previous,
        observed=observed,
        measurement_shots=100,
        mode="observer",
        process_var=1e-2,
        deadband_c=2.0,
    )
    assert np.all(np.abs(observer_high_process) > np.abs(observer_low_process))
    assert np.all(np.abs(observer_high_process) <= np.abs(observed))


def test_shot_split_config_requires_measurement_shots():
    from qrc_sci_residual.pipeline import run_single_experiment

    cfg = replace(
        smoke_config(),
        qrc_measurement_shots=None,
        qrc_shot_split_groups=2,
    )

    with pytest.raises(ValueError, match="qrc_shot_split_groups"):
        run_single_experiment(
            dataset="ising_nonintegrable",
            method="baseline",
            seed=0,
            config=cfg,
        )


def test_shot_split_groups_preserve_total_shot_budget(monkeypatch):
    from qrc_sci_residual.pipeline import run_single_experiment
    import qrc_sci_residual.pipeline as pipeline

    seen_shots = []

    def fake_trajectory(*, inputs, u_res, config, initial_feedback, **kwargs):
        del u_res, config, initial_feedback, kwargs
        seen_shots.append(kwargs["measurement_shots"])
        return np.ones((len(inputs), 2), dtype=np.float64)

    monkeypatch.setattr(pipeline, "run_tensorcircuit_qrc_trajectory", fake_trajectory)

    cfg = replace(
        smoke_config(),
        n_qubits=2,
        qrc_measurement_shots=12,
        qrc_shot_split_groups=3,
        qrc_backend="tensorcircuit",
        tensorcircuit_backend="numpy",
    )
    result = run_single_experiment(
        dataset="ising_nonintegrable",
        method="baseline",
        seed=0,
        config=cfg,
    )

    assert result.config["qrc_shot_split_groups"] == 3
    assert seen_shots == [4, 4, 4]
    assert result.test_metrics["mean_nmse"] > 0


def test_jax_feedback_observation_impairments_are_seeded():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy")
    from qrc_sci_residual.jax_feedback import _apply_observation_impairments

    values = jnp.asarray([1.0, 0.25, -0.5], dtype=jnp.float64)
    noisy_cfg = replace(
        smoke_config(),
        qrc_depolarizing_prob=0.3,
        qrc_measurement_shots=None,
    )
    attenuated = _apply_observation_impairments(
        jax,
        jnp,
        values,
        cfg=noisy_cfg,
        key=jax.random.PRNGKey(0),
    )
    np.testing.assert_allclose(
        np.asarray(attenuated),
        np.asarray(values) * (1.0 - 4.0 * 0.3 / 3.0),
    )

    shot_cfg = replace(
        smoke_config(),
        qrc_depolarizing_prob=0.0,
        qrc_measurement_shots=8,
    )
    sampled_a = _apply_observation_impairments(
        jax,
        jnp,
        values,
        cfg=shot_cfg,
        key=jax.random.PRNGKey(7),
    )
    sampled_b = _apply_observation_impairments(
        jax,
        jnp,
        values,
        cfg=shot_cfg,
        key=jax.random.PRNGKey(7),
    )
    np.testing.assert_allclose(np.asarray(sampled_a), np.asarray(sampled_b))
    assert np.all(np.asarray(sampled_a) >= -1.0)
    assert np.all(np.asarray(sampled_a) <= 1.0)


def test_jax_feedback_ema_filters_observations_not_controlled_feedback(monkeypatch):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy")
    from qrc_innovations.qrc import QRCConfig
    import qrc_sci_residual.jax_feedback as jax_feedback

    cfg = replace(smoke_config(), n_qubits=2, feedback_ema_alpha=0.5, residual_alpha=1.0)
    qrc_cfg = QRCConfig(
        n_qubits=2,
        input_pairs=((0, 1),),
        feedback_pairs=((0, 1), (0, 1)),
    )

    observations = [
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
    ]

    feedback_inputs = []

    def recording_forward_step(**kwargs):
        step_index = len(feedback_inputs)
        feedback_inputs.append(np.asarray(kwargs["feedback_vector"]))
        return observations[step_index]

    monkeypatch.setattr(jax_feedback, "_forward_step", recording_forward_step)
    monkeypatch.setattr(
        jax_feedback,
        "_residual_mlp",
        lambda _jnp, _params, _features: jnp.ones((2,), dtype=jnp.float64),
    )

    states, _, _ = jax_feedback._rollout_residual(
        jax=jax,
        tc=None,
        jnp=jnp,
        params={},
        input_matrix=jnp.zeros((2, 1), dtype=jnp.float64),
        initial_feedback=jnp.zeros((2,), dtype=jnp.float64),
        u_res=jnp.eye(4, dtype=jnp.complex128),
        qrc_config=qrc_cfg,
        cfg=cfg,
    )

    np.testing.assert_allclose(np.asarray(states[0]), [0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.asarray(states[1]), [0.25, 0.5], atol=1e-12)
    np.testing.assert_allclose(feedback_inputs[1], [1.0, 1.0], atol=1e-12)


def test_jax_feedback_deadband_filter_suppresses_small_innovations():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jnp = pytest.importorskip("jax.numpy")
    from qrc_sci_residual.jax_feedback import _filter_feedback_observation

    cfg = replace(
        smoke_config(),
        qrc_measurement_shots=100,
        feedback_filter="deadband",
        feedback_filter_deadband_c=2.0,
    )
    filtered = _filter_feedback_observation(
        jnp,
        observed=jnp.asarray([0.01, 0.5], dtype=jnp.float64),
        previous=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        cfg=cfg,
    )
    np.testing.assert_allclose(np.asarray(filtered), [0.0, 0.5], atol=1e-12)


def test_baseline_smoke_runs():
    from qrc_sci_residual.pipeline import run_single_experiment

    result = run_single_experiment(
        dataset="ising_nonintegrable",
        method="baseline",
        seed=0,
        config=smoke_config(),
    )
    assert result.test_metrics["mean_nmse"] > 0
    assert len(result.test_metrics["nmse"]) == len(smoke_config().tau_values)


def test_tensorcircuit_baseline_smoke_runs():
    _skip_if_tensorcircuit_unusable()
    from qrc_sci_residual.pipeline import run_single_experiment

    cfg = replace(
        smoke_config(),
        qrc_backend="tensorcircuit",
        tensorcircuit_backend="numpy",
    )
    result = run_single_experiment(
        dataset="ising_nonintegrable",
        method="baseline",
        seed=0,
        config=cfg,
    )
    assert result.method == "baseline"
    assert result.config["qrc_backend"] == "tensorcircuit"
    assert result.test_metrics["mean_nmse"] > 0
    assert len(result.test_metrics["nmse"]) == len(cfg.tau_values)


def test_esn_10_smoke_runs():
    from qrc_sci_residual.pipeline import run_single_experiment

    result = run_single_experiment(
        dataset="ising_nonintegrable",
        method="esn_10",
        seed=0,
        config=smoke_config(),
    )
    assert result.method == "esn_10"
    assert result.test_metrics["mean_nmse"] > 0
    assert len(result.test_metrics["nmse"]) == len(smoke_config().tau_values)


@pytest.mark.slow
def test_gms_rfc_smoke_runs():
    from qrc_sci_residual.pipeline import run_single_experiment

    result = run_single_experiment(
        dataset="ising_nonintegrable",
        method="gms_rfc",
        seed=0,
        config=smoke_config(),
    )
    assert result.method == "gms_rfc"
    assert result.test_metrics["mean_nmse"] > 0
    assert len(result.train_loss_history) >= 1
    assert len(result.validation_score_history) >= 1


def test_aggregate_per_tau_basic():
    per_seed = [[1.0, 2.0, 3.0], [1.2, 2.1, 2.9], [0.8, 1.9, 3.1]]
    agg = aggregate_per_tau(per_seed)
    np.testing.assert_allclose(agg["mean"], [1.0, 2.0, 3.0], atol=0.01)
    assert agg["std"].shape == (3,)


def test_paired_wilcoxon_handles_small_samples():
    r = paired_wilcoxon([1.0], [2.0])
    assert np.isnan(r["p_value"])
