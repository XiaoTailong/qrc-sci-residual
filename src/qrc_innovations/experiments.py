from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from qrc_innovations.datasets import (
    generate_normalized_mackey_glass,
    generate_normalized_random_field_xxz_observables,
    generate_normalized_quantum_ising_series,
    generate_normalized_random_field_xxz_series,
    load_normalized_steel_forecasting_window,
    make_delay_embedding,
    paper_quantum_ising_regime,
)
from qrc_innovations.esn import (
    ESNConfig,
    fit_ridge_readout_matrix,
    predict_esn_readout_matrix,
    run_esn_trajectory,
    sample_esn_weights,
)
from qrc_innovations.qrc import QRCConfig, run_qrc_trajectory, sample_haar_unitary
from qrc_innovations.readout import fit_readout_matrix, predict_readout_matrix


_INPUT_PAIR_LIBRARY = ((0, 1), (2, 3), (4, 5), (6, 7))


def compute_nmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    denominator = np.linalg.norm(targets) ** 2
    if np.isclose(denominator, 0.0):
        return 0.0
    return float(np.linalg.norm(predictions - targets) ** 2 / denominator)


def _normalize_tau_values(tau_values: Sequence[int]) -> list[int]:
    normalized = [int(tau) for tau in tau_values]
    if not normalized:
        raise ValueError("tau_values must not be empty")
    return normalized


def _default_xxz_multi_input_sites(chain_length: int) -> tuple[int, int]:
    center_site = chain_length // 2
    auxiliary_site = center_site - 1 if center_site > 0 else center_site + 1
    if auxiliary_site < 0 or auxiliary_site >= chain_length:
        raise ValueError("chain_length must support at least two observable sites")
    if auxiliary_site == center_site:
        raise ValueError("multi-input observable sites must be distinct")
    return (center_site, auxiliary_site)


def _build_target_matrix(
    series: np.ndarray,
    *,
    tau_values: Sequence[int],
    usable_length: int,
    anchor_offset: int = 0,
) -> np.ndarray:
    return np.column_stack(
        [
            series[anchor_offset + tau_f : anchor_offset + tau_f + usable_length]
            for tau_f in tau_values
        ]
    ).astype(np.float64)


def _qrc_config_for_input_dim(
    input_dim: int,
    *,
    a_in: float = 0.001,
    a_fb: float = 2.5,
) -> QRCConfig:
    if input_dim <= 0:
        raise ValueError("input_dim must be positive")
    if input_dim > len(_INPUT_PAIR_LIBRARY):
        raise ValueError("This study supports at most 4 input channels")
    return QRCConfig(
        a_in=a_in,
        a_fb=a_fb,
        input_pairs=_INPUT_PAIR_LIBRARY[:input_dim],
    )


def _summarize_records(
    records: list[dict[str, float | int]],
    tau_values: Sequence[int],
) -> dict[str, np.ndarray]:
    means = []
    stds = []
    for tau_f in tau_values:
        values = np.array(
            [float(record["nmse"]) for record in records if record["tau_f"] == tau_f],
            dtype=np.float64,
        )
        means.append(float(values.mean()))
        stds.append(float(values.std()))
    return {
        "tau_f": np.asarray(tau_values, dtype=np.int64),
        "nmse_mean": np.asarray(means, dtype=np.float64),
        "nmse_std": np.asarray(stds, dtype=np.float64),
    }


def _run_prediction_experiment(
    *,
    inputs: np.ndarray,
    target_matrix: np.ndarray,
    tau_values: Sequence[int],
    n_realizations: int,
    warmup_length: int,
    train_length: int,
    test_length: int,
    shots: int | None,
    seed: int | None,
) -> dict[str, np.ndarray | list[dict[str, float | int]]]:
    input_matrix = np.asarray(inputs, dtype=np.float64)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    config = _qrc_config_for_input_dim(input_matrix.shape[1])
    rng = np.random.default_rng(seed)
    train_slice = slice(warmup_length, warmup_length + train_length)
    test_slice = slice(
        warmup_length + train_length,
        warmup_length + train_length + test_length,
    )

    records: list[dict[str, float | int]] = []
    for realization in range(n_realizations):
        u_seed = int(rng.integers(0, 2**32 - 1))
        traj_seed = int(rng.integers(0, 2**32 - 1))
        u_res = sample_haar_unitary(config.n_qubits, seed=u_seed)
        trajectory = run_qrc_trajectory(
            inputs=input_matrix,
            u_res=u_res,
            config=config,
            shots=shots,
            seed=traj_seed,
        )
        weight_matrix = fit_readout_matrix(
            trajectory[train_slice],
            target_matrix[train_slice],
        )
        prediction_matrix = predict_readout_matrix(trajectory[test_slice], weight_matrix)
        targets = target_matrix[test_slice]
        for tau_index, tau_f in enumerate(tau_values):
            records.append(
                {
                    "realization": realization,
                    "tau_f": int(tau_f),
                    "nmse": compute_nmse(
                        prediction_matrix[:, tau_index],
                        targets[:, tau_index],
                    ),
                }
            )

    summary = _summarize_records(records, tau_values)
    return {"records": records, **summary}


def _mean_nmse_across_tau(
    prediction_matrix: np.ndarray,
    target_matrix: np.ndarray,
) -> float:
    return float(
        np.mean(
            [
                compute_nmse(prediction_matrix[:, tau_index], target_matrix[:, tau_index])
                for tau_index in range(target_matrix.shape[1])
            ]
        )
    )


def _mean_log_nmse(
    nmse_values: np.ndarray | Sequence[float],
    *,
    floor: float = 1e-12,
) -> float:
    clipped = np.maximum(np.asarray(nmse_values, dtype=np.float64), float(floor))
    return float(np.mean(np.log10(clipped)))


def _prediction_horizon(
    tau_values: np.ndarray | Sequence[int],
    nmse_values: np.ndarray | Sequence[float],
    *,
    threshold: float,
) -> int:
    tau_array = np.asarray(tau_values, dtype=np.int64)
    nmse_array = np.asarray(nmse_values, dtype=np.float64)
    valid_tau = tau_array[nmse_array <= float(threshold)]
    if valid_tau.size == 0:
        return -1
    return int(valid_tau.max())


def _search_slices(
    *,
    warmup_length: int,
    train_length: int,
    test_length: int,
    validation_fraction: float,
) -> tuple[slice, slice, slice, slice]:
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    if train_length <= 0:
        raise ValueError("train_length must be positive")

    validation_length = int(round(train_length * validation_fraction))
    if validation_length >= train_length:
        validation_length = train_length - 1
    if validation_fraction > 0.0 and validation_length == 0 and train_length >= 2:
        validation_length = 1

    fit_length = train_length - validation_length
    fit_slice = slice(warmup_length, warmup_length + fit_length)
    validation_slice = slice(
        warmup_length + fit_length,
        warmup_length + train_length,
    )
    final_train_slice = slice(warmup_length, warmup_length + train_length)
    test_slice = slice(
        warmup_length + train_length,
        warmup_length + train_length + test_length,
    )
    return fit_slice, validation_slice, final_train_slice, test_slice


def _run_qrc_hyperparameter_search(
    *,
    candidate_specs: Sequence[dict[str, object]],
    tau_values: Sequence[int],
    n_realizations: int,
    warmup_length: int,
    train_length: int,
    test_length: int,
    validation_fraction: float,
    shots: int | None,
    seed: int | None,
) -> dict[str, np.ndarray | list[dict[str, float | int]]]:
    fit_slice, validation_slice, final_train_slice, test_slice = _search_slices(
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
    )
    rng = np.random.default_rng(seed)
    records: list[dict[str, float | int]] = []
    selected_a_in = []
    selected_a_fb = []
    selected_window_size = []
    validation_nmse = []

    for realization in range(n_realizations):
        u_seed = int(rng.integers(0, 2**32 - 1))
        traj_seed = int(rng.integers(0, 2**32 - 1))
        u_res = sample_haar_unitary(8, seed=u_seed)
        best_candidate: dict[str, object] | None = None

        for candidate in candidate_specs:
            inputs = np.asarray(candidate["inputs"], dtype=np.float64)
            target_matrix = np.asarray(candidate["target_matrix"], dtype=np.float64)
            config = _qrc_config_for_input_dim(
                inputs.shape[1] if inputs.ndim == 2 else 1,
                a_in=float(candidate["a_in"]),
                a_fb=float(candidate["a_fb"]),
            )
            trajectory = run_qrc_trajectory(
                inputs=inputs,
                u_res=u_res,
                config=config,
                shots=shots,
                seed=traj_seed,
            )
            if validation_slice.start == validation_slice.stop:
                score = 0.0
            else:
                validation_weights = fit_readout_matrix(
                    trajectory[fit_slice],
                    target_matrix[fit_slice],
                )
                validation_prediction = predict_readout_matrix(
                    trajectory[validation_slice],
                    validation_weights,
                )
                score = _mean_nmse_across_tau(
                    validation_prediction,
                    target_matrix[validation_slice],
                )
            if best_candidate is None or score < float(best_candidate["score"]):
                best_candidate = {
                    "score": score,
                    "trajectory": trajectory,
                    "target_matrix": target_matrix,
                    "a_in": float(candidate["a_in"]),
                    "a_fb": float(candidate["a_fb"]),
                    "window_size": int(candidate["window_size"]),
                }

        assert best_candidate is not None
        selected_a_in.append(float(best_candidate["a_in"]))
        selected_a_fb.append(float(best_candidate["a_fb"]))
        selected_window_size.append(int(best_candidate["window_size"]))
        validation_nmse.append(float(best_candidate["score"]))

        final_weights = fit_readout_matrix(
            best_candidate["trajectory"][final_train_slice],
            best_candidate["target_matrix"][final_train_slice],
        )
        prediction_matrix = predict_readout_matrix(
            best_candidate["trajectory"][test_slice],
            final_weights,
        )
        targets = best_candidate["target_matrix"][test_slice]
        for tau_index, tau_f in enumerate(tau_values):
            records.append(
                {
                    "realization": realization,
                    "tau_f": int(tau_f),
                    "nmse": compute_nmse(
                        prediction_matrix[:, tau_index],
                        targets[:, tau_index],
                    ),
                }
            )

    summary = _summarize_records(records, tau_values)
    return {
        "records": records,
        **summary,
        "selected_a_in": np.asarray(selected_a_in, dtype=np.float64),
        "selected_a_fb": np.asarray(selected_a_fb, dtype=np.float64),
        "selected_window_size": np.asarray(selected_window_size, dtype=np.int64),
        "validation_nmse": np.asarray(validation_nmse, dtype=np.float64),
    }


def _run_esn_prediction_experiment(
    *,
    inputs: np.ndarray,
    target_matrix: np.ndarray,
    tau_values: Sequence[int],
    n_realizations: int,
    warmup_length: int,
    train_length: int,
    test_length: int,
    validation_fraction: float,
    n_nodes: int,
    spectral_radii: Sequence[float],
    learning_rates: Sequence[float],
    ridge_beta: float,
    seed: int | None,
) -> dict[str, np.ndarray | list[dict[str, float | int]]]:
    input_matrix = np.asarray(inputs, dtype=np.float64)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    fit_slice, validation_slice, final_train_slice, test_slice = _search_slices(
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
    )
    rng = np.random.default_rng(seed)
    spectral_radii = [float(value) for value in spectral_radii]
    learning_rates = [float(value) for value in learning_rates]
    records: list[dict[str, float | int]] = []
    selected_spectral_radii = []
    selected_learning_rates = []
    validation_nmse = []

    for realization in range(n_realizations):
        esn_seed = int(rng.integers(0, 2**32 - 1))
        weights = sample_esn_weights(
            n_nodes=n_nodes,
            input_dim=input_matrix.shape[1],
            seed=esn_seed,
        )
        best_candidate: dict[str, object] | None = None
        for spectral_radius in spectral_radii:
            for learning_rate in learning_rates:
                trajectory = run_esn_trajectory(
                    inputs=input_matrix,
                    weights=weights,
                    config=ESNConfig(
                        n_nodes=n_nodes,
                        spectral_radius=spectral_radius,
                        learning_rate=learning_rate,
                        ridge_beta=ridge_beta,
                    ),
                )
                if validation_slice.start == validation_slice.stop:
                    score = 0.0
                else:
                    validation_weights = fit_ridge_readout_matrix(
                        trajectory[fit_slice],
                        target_matrix[fit_slice],
                        beta=ridge_beta,
                    )
                    validation_prediction = predict_esn_readout_matrix(
                        trajectory[validation_slice],
                        validation_weights,
                    )
                    score = _mean_nmse_across_tau(
                        validation_prediction,
                        target_matrix[validation_slice],
                    )
                if best_candidate is None or score < float(best_candidate["score"]):
                    best_candidate = {
                        "score": score,
                        "trajectory": trajectory,
                        "spectral_radius": spectral_radius,
                        "learning_rate": learning_rate,
                    }

        assert best_candidate is not None
        selected_spectral_radii.append(float(best_candidate["spectral_radius"]))
        selected_learning_rates.append(float(best_candidate["learning_rate"]))
        validation_nmse.append(float(best_candidate["score"]))

        final_readout = fit_ridge_readout_matrix(
            best_candidate["trajectory"][final_train_slice],
            target_matrix[final_train_slice],
            beta=ridge_beta,
        )
        prediction_matrix = predict_esn_readout_matrix(
            best_candidate["trajectory"][test_slice],
            final_readout,
        )
        targets = target_matrix[test_slice]
        for tau_index, tau_f in enumerate(tau_values):
            records.append(
                {
                    "realization": realization,
                    "tau_f": int(tau_f),
                    "nmse": compute_nmse(
                        prediction_matrix[:, tau_index],
                        targets[:, tau_index],
                    ),
                }
            )

    summary = _summarize_records(records, tau_values)
    return {
        "records": records,
        **summary,
        "selected_spectral_radius": np.asarray(
            selected_spectral_radii, dtype=np.float64
        ),
        "selected_learning_rate": np.asarray(
            selected_learning_rates, dtype=np.float64
        ),
        "validation_nmse": np.asarray(validation_nmse, dtype=np.float64),
    }


def _generate_dataset_series(
    *,
    dataset: str,
    total_length: int,
    seed: int | None,
    backend: str,
    disorder_strength: float,
    chain_length: int,
    xxz_time_step: float,
    mg_discard: int,
    ising_time_step: float,
    ising_discard: int,
    n_spins: int,
) -> np.ndarray:
    normalized = dataset.strip().lower()
    if normalized == "mackey_glass":
        return generate_normalized_mackey_glass(
            length=total_length,
            discard=mg_discard,
        )
    if normalized in {"ising_integrable", "ising_nonintegrable"}:
        regime_name = normalized.split("_", maxsplit=1)[1]
        regime = paper_quantum_ising_regime(regime_name)
        return generate_normalized_quantum_ising_series(
            length=total_length,
            transverse_field=regime.transverse_field,
            longitudinal_field=regime.longitudinal_field,
            time_step=ising_time_step,
            n_spins=n_spins,
            discard=ising_discard,
        )
    if normalized == "xxz":
        return generate_normalized_random_field_xxz_series(
            length=total_length,
            disorder_strength=disorder_strength,
            chain_length=chain_length,
            time_step=xxz_time_step,
            backend=backend,
            seed=seed,
        )
    raise ValueError(
        "dataset must be one of 'mackey_glass', 'ising_integrable', "
        "'ising_nonintegrable', 'steel', or 'xxz'"
    )


def run_dataset_mode_comparison(
    *,
    dataset: str,
    tau_values: Sequence[int],
    n_realizations: int = 4,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    window_size: int = 3,
    shots: int = 128,
    backend: str = "ed",
    disorder_strength: float = 1.5,
    chain_length: int = 8,
    xxz_time_step: float = 0.2,
    mg_discard: int = 1000,
    ising_time_step: float = 0.05,
    ising_discard: int = 0,
    n_spins: int = 5,
    esn_n_nodes: int = 50,
    esn_spectral_radii: Sequence[float] = (0.5, 0.75, 0.95),
    esn_learning_rates: Sequence[float] = (0.4, 0.8, 1.0),
    esn_ridge_beta: float = 1e-5,
    qrc_a_in_values: Sequence[float] = (0.001,),
    qrc_a_fb_values: Sequence[float] = (2.5,),
    delayed_window_sizes: Sequence[int] | None = None,
    include_xxz_multi_input: bool = False,
    xxz_multi_input_sites: Sequence[int] | None = None,
    steel_cache_dir: str | None = None,
    steel_archive_url: str | None = None,
    steel_start_index: int = 0,
    validation_fraction: float = 0.25,
    seed: int | None = None,
) -> dict[str, dict[str, np.ndarray | list[dict[str, float | int]]]]:
    tau_values = _normalize_tau_values(tau_values)
    usable_length = warmup_length + train_length + test_length
    max_tau = max(tau_values)
    normalized_dataset = dataset.strip().lower()
    delayed_window_sizes = (
        tuple(int(value) for value in delayed_window_sizes)
        if delayed_window_sizes is not None
        else (int(window_size),)
    )
    if any(delayed_window_size <= 0 for delayed_window_size in delayed_window_sizes):
        raise ValueError("delayed_window_sizes must contain only positive integers")
    if max(delayed_window_sizes) > len(_INPUT_PAIR_LIBRARY):
        raise ValueError(
            f"delayed_window_sizes may not exceed {len(_INPUT_PAIR_LIBRARY)} "
            "because the current QRC supports at most 4 simultaneous input channels"
        )
    if normalized_dataset == "steel":
        fit_length = warmup_length + train_length
        baseline_inputs, steel_target_series = load_normalized_steel_forecasting_window(
            usable_length=usable_length,
            target_horizon=max_tau,
            fit_length=fit_length,
            start_index=steel_start_index,
            cache_dir=steel_cache_dir,
            archive_url=steel_archive_url or "https://archive.ics.uci.edu/static/public/851/steel%2Bindustry%2Benergy%2Bconsumption.zip",
        )
        baseline_targets = _build_target_matrix(
            steel_target_series,
            tau_values=tau_values,
            usable_length=usable_length,
            anchor_offset=0,
        )
        delayed_candidates = []
    else:
        max_window_size = max([int(window_size), *delayed_window_sizes])
        total_length = usable_length + max_tau + max_window_size - 1
        series = _generate_dataset_series(
            dataset=dataset,
            total_length=total_length,
            seed=seed,
            backend=backend,
            disorder_strength=disorder_strength,
            chain_length=chain_length,
            xxz_time_step=xxz_time_step,
            mg_discard=mg_discard,
            ising_time_step=ising_time_step,
            ising_discard=ising_discard,
            n_spins=n_spins,
        )

        baseline_inputs = series[:usable_length]
        baseline_targets = _build_target_matrix(
            series,
            tau_values=tau_values,
            usable_length=usable_length,
            anchor_offset=0,
        )

    qrc_a_in_values = [float(value) for value in qrc_a_in_values]
    qrc_a_fb_values = [float(value) for value in qrc_a_fb_values]
    baseline_candidates = [
        {
            "inputs": baseline_inputs,
            "target_matrix": baseline_targets,
            "a_in": a_in,
            "a_fb": a_fb,
            "window_size": 1,
        }
        for a_in in qrc_a_in_values
        for a_fb in qrc_a_fb_values
    ]
    if normalized_dataset != "steel":
        delayed_candidates = []
        for delayed_window_size in delayed_window_sizes:
            delayed_inputs = make_delay_embedding(series, delayed_window_size)[:usable_length]
            delayed_targets = _build_target_matrix(
                series,
                tau_values=tau_values,
                usable_length=usable_length,
                anchor_offset=delayed_window_size - 1,
            )
            for a_in in qrc_a_in_values:
                for a_fb in qrc_a_fb_values:
                    delayed_candidates.append(
                        {
                            "inputs": delayed_inputs,
                            "target_matrix": delayed_targets,
                            "a_in": a_in,
                            "a_fb": a_fb,
                            "window_size": delayed_window_size,
                        }
                    )
    result = {
        "baseline": _run_qrc_hyperparameter_search(
            candidate_specs=baseline_candidates,
            tau_values=tau_values,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            validation_fraction=validation_fraction,
            shots=None,
            seed=seed,
        ),
        "finite_shot": _run_qrc_hyperparameter_search(
            candidate_specs=baseline_candidates,
            tau_values=tau_values,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            validation_fraction=validation_fraction,
            shots=shots,
            seed=None if seed is None else seed + 101,
        ),
        "esn": _run_esn_prediction_experiment(
            inputs=baseline_inputs,
            target_matrix=baseline_targets,
            tau_values=tau_values,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            validation_fraction=validation_fraction,
            n_nodes=esn_n_nodes,
            spectral_radii=esn_spectral_radii,
            learning_rates=esn_learning_rates,
            ridge_beta=esn_ridge_beta,
            seed=None if seed is None else seed + 404,
        ),
    }
    if normalized_dataset != "steel":
        result["delayed"] = _run_qrc_hyperparameter_search(
            candidate_specs=delayed_candidates,
            tau_values=tau_values,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            validation_fraction=validation_fraction,
            shots=None,
            seed=None if seed is None else seed + 202,
        )
        result["delayed_finite_shot"] = _run_qrc_hyperparameter_search(
            candidate_specs=delayed_candidates,
            tau_values=tau_values,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            validation_fraction=validation_fraction,
            shots=shots,
            seed=None if seed is None else seed + 303,
        )
    if normalized_dataset == "steel":
        return result
    if normalized_dataset == "xxz" and include_xxz_multi_input:
        multi_input_sites = (
            _default_xxz_multi_input_sites(chain_length)
            if xxz_multi_input_sites is None
            else tuple(int(site) for site in xxz_multi_input_sites)
        )
        multi_input_series = generate_normalized_random_field_xxz_observables(
            length=total_length,
            disorder_strength=disorder_strength,
            chain_length=chain_length,
            time_step=xxz_time_step,
            observable_sites=multi_input_sites,
            backend=backend,
            seed=seed,
        )
        if multi_input_series.shape[1] > len(_INPUT_PAIR_LIBRARY):
            raise ValueError(
                "multi-input XXZ mode exceeds available QRC input channels"
            )
        multi_input_targets = _build_target_matrix(
            multi_input_series[:, 0],
            tau_values=tau_values,
            usable_length=usable_length,
            anchor_offset=0,
        )
        multi_input_candidates = [
            {
                "inputs": multi_input_series[:usable_length],
                "target_matrix": multi_input_targets,
                "a_in": a_in,
                "a_fb": a_fb,
                "window_size": multi_input_series.shape[1],
            }
            for a_in in qrc_a_in_values
            for a_fb in qrc_a_fb_values
        ]
        result["multi_input"] = _run_qrc_hyperparameter_search(
            candidate_specs=multi_input_candidates,
            tau_values=tau_values,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            validation_fraction=validation_fraction,
            shots=None,
            seed=None if seed is None else seed + 505,
        )
        result["multi_input_finite_shot"] = _run_qrc_hyperparameter_search(
            candidate_specs=multi_input_candidates,
            tau_values=tau_values,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            validation_fraction=validation_fraction,
            shots=shots,
            seed=None if seed is None else seed + 606,
        )
    return result


def run_xxz_mode_comparison(
    *,
    tau_values: Sequence[int],
    disorder_strength: float,
    n_realizations: int = 4,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    chain_length: int = 8,
    window_size: int = 3,
    shots: int = 128,
    backend: str = "ed",
    qrc_a_in_values: Sequence[float] = (0.001,),
    qrc_a_fb_values: Sequence[float] = (2.5,),
    delayed_window_sizes: Sequence[int] | None = None,
    include_multi_input: bool = False,
    multi_input_observable_sites: Sequence[int] | None = None,
    validation_fraction: float = 0.25,
    seed: int | None = None,
) -> dict[str, dict[str, np.ndarray | list[dict[str, float | int]]]]:
    generic_result = run_dataset_mode_comparison(
        dataset="xxz",
        tau_values=tau_values,
        n_realizations=n_realizations,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        window_size=window_size,
        shots=shots,
        backend=backend,
        disorder_strength=disorder_strength,
        chain_length=chain_length,
        qrc_a_in_values=qrc_a_in_values,
        qrc_a_fb_values=qrc_a_fb_values,
        delayed_window_sizes=delayed_window_sizes,
        include_xxz_multi_input=include_multi_input,
        xxz_multi_input_sites=multi_input_observable_sites,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    return {key: value for key, value in generic_result.items() if key != "esn"}


def run_xxz_disorder_sweep(
    *,
    disorder_values: Sequence[float],
    tau_probe: int,
    n_realizations: int = 4,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    chain_length: int = 8,
    window_size: int = 3,
    shots: int = 128,
    backend: str = "ed",
    qrc_a_in_values: Sequence[float] = (0.001,),
    qrc_a_fb_values: Sequence[float] = (2.5,),
    delayed_window_sizes: Sequence[int] | None = None,
    validation_fraction: float = 0.25,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    methods = ["baseline", "finite_shot", "delayed", "delayed_finite_shot"]
    rows = {method: [] for method in methods}
    normalized_disorder = [float(value) for value in disorder_values]
    for index, disorder_strength in enumerate(normalized_disorder):
        result = run_xxz_mode_comparison(
            tau_values=[tau_probe],
            disorder_strength=disorder_strength,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            chain_length=chain_length,
            window_size=window_size,
            shots=shots,
            backend=backend,
            qrc_a_in_values=qrc_a_in_values,
            qrc_a_fb_values=qrc_a_fb_values,
            delayed_window_sizes=delayed_window_sizes,
            validation_fraction=validation_fraction,
            seed=None if seed is None else seed + index,
        )
        for method in methods:
            rows[method].append(float(result[method]["nmse_mean"][0]))

    payload: dict[str, np.ndarray] = {
        "disorder_strength": np.asarray(normalized_disorder, dtype=np.float64)
    }
    for method in methods:
        payload[f"{method}_nmse_mean"] = np.asarray(rows[method], dtype=np.float64)
    return payload


def run_xxz_shot_sweep(
    *,
    shot_values: Sequence[int],
    disorder_strength: float,
    tau_probe: int,
    n_realizations: int = 4,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    chain_length: int = 8,
    window_size: int = 3,
    backend: str = "ed",
    qrc_a_in_values: Sequence[float] = (0.001,),
    qrc_a_fb_values: Sequence[float] = (2.5,),
    delayed_window_sizes: Sequence[int] | None = None,
    validation_fraction: float = 0.25,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    shots_list = [int(value) for value in shot_values]
    finite_shot = []
    delayed_finite_shot = []
    baseline_reference = []
    delayed_reference = []

    for index, shot_count in enumerate(shots_list):
        result = run_xxz_mode_comparison(
            tau_values=[tau_probe],
            disorder_strength=disorder_strength,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            chain_length=chain_length,
            window_size=window_size,
            shots=shot_count,
            backend=backend,
            qrc_a_in_values=qrc_a_in_values,
            qrc_a_fb_values=qrc_a_fb_values,
            delayed_window_sizes=delayed_window_sizes,
            validation_fraction=validation_fraction,
            seed=seed,
        )
        baseline_reference.append(float(result["baseline"]["nmse_mean"][0]))
        delayed_reference.append(float(result["delayed"]["nmse_mean"][0]))
        finite_shot.append(float(result["finite_shot"]["nmse_mean"][0]))
        delayed_finite_shot.append(float(result["delayed_finite_shot"]["nmse_mean"][0]))

    return {
        "shots": np.asarray(shots_list, dtype=np.int64),
        "baseline_nmse_mean": np.asarray(baseline_reference, dtype=np.float64),
        "delayed_nmse_mean": np.asarray(delayed_reference, dtype=np.float64),
        "finite_shot_nmse_mean": np.asarray(finite_shot, dtype=np.float64),
        "delayed_finite_shot_nmse_mean": np.asarray(
            delayed_finite_shot, dtype=np.float64
        ),
    }


def run_xxz_phase_diagnosis(
    *,
    disorder_values: Sequence[float],
    tau_values: Sequence[int],
    horizon_threshold: float = 0.1,
    n_realizations: int = 4,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    chain_length: int = 8,
    window_size: int = 3,
    shots: int = 128,
    backend: str = "ed",
    qrc_a_in_values: Sequence[float] = (0.001,),
    qrc_a_fb_values: Sequence[float] = (2.5,),
    delayed_window_sizes: Sequence[int] | None = None,
    include_multi_input: bool = False,
    multi_input_observable_sites: Sequence[int] | None = None,
    validation_fraction: float = 0.25,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    tau_values = _normalize_tau_values(tau_values)
    normalized_disorder = [float(value) for value in disorder_values]
    if horizon_threshold <= 0.0:
        raise ValueError("horizon_threshold must be positive")

    baseline_mean_log_nmse = []
    delayed_mean_log_nmse = []
    baseline_horizon = []
    delayed_horizon = []
    delay_gain = []
    finite_shot_penalty = []
    delayed_finite_shot_penalty = []
    multi_input_mean_log_nmse = []
    multi_input_horizon = []
    multi_input_gain = []
    multi_input_finite_shot_penalty = []

    for index, disorder_strength in enumerate(normalized_disorder):
        result = run_xxz_mode_comparison(
            tau_values=tau_values,
            disorder_strength=disorder_strength,
            n_realizations=n_realizations,
            warmup_length=warmup_length,
            train_length=train_length,
            test_length=test_length,
            chain_length=chain_length,
            window_size=window_size,
            shots=shots,
            backend=backend,
            qrc_a_in_values=qrc_a_in_values,
            qrc_a_fb_values=qrc_a_fb_values,
            delayed_window_sizes=delayed_window_sizes,
            include_multi_input=include_multi_input,
            multi_input_observable_sites=multi_input_observable_sites,
            validation_fraction=validation_fraction,
            seed=None if seed is None else seed + index,
        )
        baseline_curve = np.asarray(result["baseline"]["nmse_mean"], dtype=np.float64)
        delayed_curve = np.asarray(result["delayed"]["nmse_mean"], dtype=np.float64)
        finite_shot_curve = np.asarray(
            result["finite_shot"]["nmse_mean"], dtype=np.float64
        )
        delayed_finite_shot_curve = np.asarray(
            result["delayed_finite_shot"]["nmse_mean"],
            dtype=np.float64,
        )

        baseline_score = _mean_log_nmse(baseline_curve)
        delayed_score = _mean_log_nmse(delayed_curve)
        baseline_mean_log_nmse.append(baseline_score)
        delayed_mean_log_nmse.append(delayed_score)
        baseline_horizon.append(
            _prediction_horizon(
                tau_values,
                baseline_curve,
                threshold=horizon_threshold,
            )
        )
        delayed_horizon.append(
            _prediction_horizon(
                tau_values,
                delayed_curve,
                threshold=horizon_threshold,
            )
        )
        delay_gain.append(baseline_score - delayed_score)
        finite_shot_penalty.append(_mean_log_nmse(finite_shot_curve) - baseline_score)
        delayed_finite_shot_penalty.append(
            _mean_log_nmse(delayed_finite_shot_curve) - delayed_score
        )
        if include_multi_input:
            multi_input_curve = np.asarray(
                result["multi_input"]["nmse_mean"],
                dtype=np.float64,
            )
            multi_input_shot_curve = np.asarray(
                result["multi_input_finite_shot"]["nmse_mean"],
                dtype=np.float64,
            )
            multi_input_score = _mean_log_nmse(multi_input_curve)
            multi_input_mean_log_nmse.append(multi_input_score)
            multi_input_horizon.append(
                _prediction_horizon(
                    tau_values,
                    multi_input_curve,
                    threshold=horizon_threshold,
                )
            )
            multi_input_gain.append(baseline_score - multi_input_score)
            multi_input_finite_shot_penalty.append(
                _mean_log_nmse(multi_input_shot_curve) - multi_input_score
            )

    payload = {
        "disorder_strength": np.asarray(normalized_disorder, dtype=np.float64),
        "baseline_mean_log_nmse": np.asarray(
            baseline_mean_log_nmse, dtype=np.float64
        ),
        "delayed_mean_log_nmse": np.asarray(
            delayed_mean_log_nmse, dtype=np.float64
        ),
        "baseline_horizon": np.asarray(baseline_horizon, dtype=np.int64),
        "delayed_horizon": np.asarray(delayed_horizon, dtype=np.int64),
        "delay_gain": np.asarray(delay_gain, dtype=np.float64),
        "finite_shot_penalty": np.asarray(finite_shot_penalty, dtype=np.float64),
        "delayed_finite_shot_penalty": np.asarray(
            delayed_finite_shot_penalty, dtype=np.float64
        ),
    }
    if include_multi_input:
        payload["multi_input_mean_log_nmse"] = np.asarray(
            multi_input_mean_log_nmse,
            dtype=np.float64,
        )
        payload["multi_input_horizon"] = np.asarray(
            multi_input_horizon,
            dtype=np.int64,
        )
        payload["multi_input_gain"] = np.asarray(
            multi_input_gain,
            dtype=np.float64,
        )
        payload["multi_input_finite_shot_penalty"] = np.asarray(
            multi_input_finite_shot_penalty,
            dtype=np.float64,
        )
    return payload
