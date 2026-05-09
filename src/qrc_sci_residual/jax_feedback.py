"""JAX/TensorCircuit feedback training for QRC methods.

This module intentionally has no top-level JAX import. The project can still
import its CLI and NumPy/TensorCircuit baseline paths in environments where the
JAX runtime is not installed yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from qrc_innovations.qrc import QRCConfig
from qrc_innovations.readout import fit_readout_matrix, predict_readout_matrix

from qrc_sci_residual.config import (
    ExperimentConfig,
    feedback_measurement_shots,
    readout_measurement_shots,
)
from qrc_sci_residual.daycurve_numpy import (
    DaycurveWindows,
    anchor_indices,
    states_for_np,
    targets_for,
)
from qrc_sci_residual.metrics import direct_multihorizon_nmse


@dataclass(frozen=True)
class JaxFeedbackResult:
    test_metrics: dict[str, object]
    train_loss_history: list[float]
    validation_score_history: list[float]
    best_epoch: int


def _require_jax_stack(*, tensorcircuit_backend: str):
    if tensorcircuit_backend != "jax":
        raise ValueError(
            "Learned TensorCircuit feedback requires tensorcircuit_backend='jax'. "
            "Use backend='numpy' only for non-differentiated baseline checks."
        )
    try:
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import optax
        import tensorcircuit as tc
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise ImportError(
            "Full TensorCircuit feedback training requires jax, jaxlib, optax, and "
            "tensorcircuit. Install project dependencies before running learned "
            "QRC methods."
        ) from exc

    tc.set_backend("jax")
    tc.set_dtype("complex128")
    return jax, jnp, optax, tc


def _apply_r_gate(circuit, pair: tuple[int, int], theta: Any) -> None:
    left, right = pair
    circuit.rx(left, theta=theta)
    circuit.rx(right, theta=theta)
    circuit.cnot(left, right)
    circuit.rz(right, theta=theta)
    circuit.cnot(left, right)


def _forward_step(*, tc, jnp, input_vector, feedback_vector, u_res, qrc_config: QRCConfig):
    circuit = tc.Circuit(qrc_config.n_qubits)
    for value, pair in zip(input_vector, qrc_config.input_pairs, strict=False):
        _apply_r_gate(circuit, pair, qrc_config.a_in * value)
    for pair, feedback_value in zip(
        qrc_config.feedback_pairs,
        feedback_vector,
        strict=True,
    ):
        _apply_r_gate(circuit, pair, qrc_config.a_fb * feedback_value)
    circuit.unitary(*range(qrc_config.n_qubits), unitary=u_res, name="u_res")
    return jnp.real(
        jnp.stack(
            [
                circuit.expectation([tc.gates.z(), [qubit]])
                for qubit in range(qrc_config.n_qubits)
            ]
        )
    )


def _apply_observation_impairments(
    jax,
    jnp,
    values,
    *,
    cfg: ExperimentConfig,
    key=None,
    measurement_shots: int | None = None,
):
    """Apply first-stage physical observation impairments to JAX states."""
    observed = values
    if cfg.qrc_depolarizing_prob > 0.0:
        if not 0.0 <= float(cfg.qrc_depolarizing_prob) <= 1.0:
            raise ValueError("qrc_depolarizing_prob must be between 0 and 1")
        # For px=py=pz=p/3, a Z expectation is scaled by 1 - 2(px + py).
        observed = observed * (1.0 - 4.0 * float(cfg.qrc_depolarizing_prob) / 3.0)
    if measurement_shots is None:
        return observed
    shots = int(measurement_shots)
    if shots <= 0:
        raise ValueError("qrc_measurement_shots must be positive when provided")
    if key is None:
        key = jax.random.PRNGKey(0)
    probabilities = jnp.clip((observed + 1.0) / 2.0, 0.0, 1.0)
    counts = jax.random.binomial(key, n=shots, p=probabilities, shape=observed.shape)
    sampled = (2.0 * counts.astype(jnp.float64) / float(shots)) - 1.0
    return observed + jax.lax.stop_gradient(sampled - observed)


def _shot_split_group_count(cfg: ExperimentConfig) -> int:
    groups = int(cfg.qrc_shot_split_groups)
    if groups < 1:
        raise ValueError("qrc_shot_split_groups must be at least 1")
    if groups == 1:
        return groups
    effective_readout_shots = readout_measurement_shots(cfg)
    if effective_readout_shots is None:
        raise ValueError(
            "qrc_shot_split_groups > 1 requires readout measurement shots to be set"
        )
    shots = int(effective_readout_shots)
    if shots < groups:
        raise ValueError("qrc_measurement_shots must be >= qrc_shot_split_groups")
    if shots % groups != 0:
        raise ValueError(
            "qrc_measurement_shots must be divisible by qrc_shot_split_groups"
        )
    return groups


def _split_group_config(cfg: ExperimentConfig) -> ExperimentConfig:
    groups = _shot_split_group_count(cfg)
    if groups == 1:
        return cfg
    from dataclasses import replace
    readout_shots = readout_measurement_shots(cfg)

    if (
        cfg.qrc_measurement_shots is not None
        and cfg.qrc_feedback_measurement_shots is None
        and cfg.qrc_readout_measurement_shots is None
    ):
        return replace(
            cfg,
            qrc_measurement_shots=int(readout_shots) // groups,
            qrc_shot_split_groups=1,
        )

    return replace(
        cfg,
        qrc_measurement_shots=None,
        qrc_feedback_measurement_shots=cfg.qrc_feedback_measurement_shots,
        qrc_readout_measurement_shots=int(readout_shots) // groups,
        qrc_shot_split_groups=1,
    )


def _feedback_measurement_variance(jnp, observed, *, cfg: ExperimentConfig):
    shots = feedback_measurement_shots(cfg)
    if shots is None:
        return jnp.zeros_like(observed)
    return jnp.maximum(0.0, 1.0 - jnp.square(observed)) / float(int(shots))


def _filter_feedback_observation(jnp, *, observed, previous, cfg: ExperimentConfig):
    mode = str(cfg.feedback_filter)
    if mode == "none" or feedback_measurement_shots(cfg) is None:
        return observed
    measurement_var = _feedback_measurement_variance(jnp, observed, cfg=cfg)
    residual = observed - previous
    if mode == "observer":
        process_var = float(cfg.feedback_filter_process_var)
        if process_var <= 0.0:
            raise ValueError("feedback_filter_process_var must be positive")
        gain = process_var / (process_var + measurement_var)
        return jnp.clip(previous + gain * residual, -1.0, 1.0)
    if mode == "deadband":
        deadband_c = float(cfg.feedback_filter_deadband_c)
        if deadband_c < 0.0:
            raise ValueError("feedback_filter_deadband_c must be non-negative")
        threshold = deadband_c * jnp.sqrt(measurement_var)
        return jnp.where(jnp.abs(residual) < threshold, previous, observed)
    raise ValueError("feedback_filter must be one of: none, observer, deadband")


def _target_matrix(jnp, target_series, *, tau_values: Sequence[int], usable_length: int):
    return jnp.stack(
        [target_series[int(tau) : int(tau) + usable_length] for tau in tau_values],
        axis=1,
    )


def _augment_states(jnp, states):
    return jnp.concatenate([states, jnp.ones((states.shape[0], 1), dtype=states.dtype)], axis=1)


def _fit_readout(jnp, states, targets, *, ridge_beta: float = 0.0):
    features = _augment_states(jnp, states)
    beta = float(ridge_beta)
    if beta < 0.0:
        raise ValueError("readout_ridge_beta must be non-negative")
    if beta > 0.0:
        regularizer = beta * jnp.eye(features.shape[1], dtype=features.dtype)
        regularizer = regularizer.at[-1, -1].set(0.0)
        return jnp.linalg.solve(features.T @ features + regularizer, features.T @ targets)
    return jnp.linalg.pinv(features) @ targets


def _predict_readout(jnp, states, weights):
    return _augment_states(jnp, states) @ weights


def _causal_ema_states(jnp, states, *, alpha: float):
    weight = float(alpha)
    if not 0.0 < weight <= 1.0:
        raise ValueError("readout_ema_alpha must be in (0, 1]")
    filtered = [states[0]]
    for index in range(1, states.shape[0]):
        filtered.append(weight * states[index] + (1.0 - weight) * filtered[-1])
    return jnp.stack(filtered, axis=0)


def _denoise_readout_states(jnp, states, *, fit_window: slice, cfg: ExperimentConfig):
    mode = str(cfg.readout_denoise)
    if mode == "none":
        return states
    if mode == "ema":
        return _causal_ema_states(jnp, states, alpha=cfg.readout_ema_alpha)
    if mode == "pca":
        fit_states = states[fit_window]
        components = int(cfg.readout_pca_components)
        if components <= 0:
            raise ValueError("readout_pca_components must be positive")
        components = min(components, int(states.shape[1]), int(fit_states.shape[0]))
        center = jnp.mean(fit_states, axis=0)
        _, _, vh = jnp.linalg.svd(fit_states - center, full_matrices=False)
        projection = vh[:components].T
        return (states - center) @ projection
    raise ValueError("readout_denoise must be one of: none, ema, pca")


def _init_residual_params(jax, jnp, *, key, input_dim: int, hidden_dim: int, n_qubits: int):
    k1, k2 = jax.random.split(key)
    scale1 = jnp.sqrt(2.0 / max(input_dim + hidden_dim, 1))
    scale2 = jnp.sqrt(2.0 / max(hidden_dim + n_qubits, 1))
    return {
        "w1": scale1 * jax.random.normal(k1, (input_dim, hidden_dim), dtype=jnp.float64),
        "b1": jnp.zeros((hidden_dim,), dtype=jnp.float64),
        "w2": scale2 * jax.random.normal(k2, (hidden_dim, n_qubits), dtype=jnp.float64),
        "b2": jnp.zeros((n_qubits,), dtype=jnp.float64),
    }


def _init_gms_params(jax, jnp, *, key, input_dim: int, hidden_dim: int, n_qubits: int):
    k1, k2, k3 = jax.random.split(key, 3)
    scale1 = jnp.sqrt(2.0 / max(input_dim + hidden_dim, 1))
    scale2 = jnp.sqrt(2.0 / max(hidden_dim + n_qubits, 1))
    return {
        "shared_w": scale1 * jax.random.normal(k1, (input_dim, hidden_dim), dtype=jnp.float64),
        "shared_b": jnp.zeros((hidden_dim,), dtype=jnp.float64),
        "delta_w": scale2 * jax.random.normal(k2, (hidden_dim, n_qubits), dtype=jnp.float64),
        "delta_b": jnp.zeros((n_qubits,), dtype=jnp.float64),
        "gate_w": scale2 * jax.random.normal(k3, (hidden_dim, n_qubits), dtype=jnp.float64),
        "gate_b": jnp.zeros((n_qubits,), dtype=jnp.float64),
    }


def _residual_mlp(jnp, params, features):
    hidden = jnp.tanh(features @ params["w1"] + params["b1"])
    return jnp.tanh(hidden @ params["w2"] + params["b2"])


def _gms_mlp(jnp, params, features):
    hidden = jnp.tanh(features @ params["shared_w"] + params["shared_b"])
    delta = jnp.tanh(hidden @ params["delta_w"] + params["delta_b"])
    gate = 1.0 / (1.0 + jnp.exp(-(hidden @ params["gate_w"] + params["gate_b"])))
    return delta, gate


def _history_context(jnp, z_history, u_history, *, mode: str, history_length: int, n_qubits: int, input_dim: int):
    zero_z = jnp.zeros((n_qubits,), dtype=jnp.float64)
    zero_u = jnp.zeros((input_dim,), dtype=jnp.float64)
    if mode == "z":
        return z_history[-1] if z_history else zero_z

    selected_z = list(z_history[-history_length:])
    while len(selected_z) < history_length:
        selected_z.insert(0, zero_z)
    z_context = jnp.concatenate(selected_z, axis=0)
    if mode == "z_history":
        return z_context

    selected_u = list(u_history[-history_length:])
    while len(selected_u) < history_length:
        selected_u.insert(0, zero_u)
    return jnp.concatenate([z_context, jnp.concatenate(selected_u, axis=0)], axis=0)


def _multiscale_context(jnp, z_history, *, short_delay: int, long_delay: int, n_qubits: int):
    zero = jnp.zeros((n_qubits,), dtype=jnp.float64)
    z_t = z_history[-1] if z_history else zero
    z_tm1 = z_history[-2] if len(z_history) >= 2 else zero
    z_short = z_history[-1 - short_delay] if len(z_history) >= short_delay + 1 else zero
    z_long = z_history[-1 - long_delay] if len(z_history) >= long_delay + 1 else zero
    return jnp.concatenate([z_t, z_t - z_tm1, z_short, z_long], axis=0)


def _feedback_observation(jnp, *, observed, previous, alpha: float | None):
    if alpha is None:
        return observed
    weight = float(alpha)
    if not 0.0 < weight <= 1.0:
        raise ValueError("feedback_ema_alpha must be in (0, 1] when provided")
    return weight * observed + (1.0 - weight) * previous


def _rollout_residual(*, jax, tc, jnp, params, input_matrix, initial_feedback, u_res, qrc_config: QRCConfig, cfg: ExperimentConfig, rng_key=None):
    feedback_prev = initial_feedback
    observation_prev = initial_feedback
    key = rng_key
    z_history = []
    u_history = []
    states = []
    deltas = []
    feedback_shots = feedback_measurement_shots(cfg)
    readout_shots = readout_measurement_shots(cfg)
    legacy_shared_measurement = (
        cfg.qrc_measurement_shots is not None
        and cfg.qrc_feedback_measurement_shots is None
        and cfg.qrc_readout_measurement_shots is None
    )
    for t in range(input_matrix.shape[0]):
        input_vector = input_matrix[t].reshape(-1)
        feedback_step_key = None
        readout_step_key = None
        if key is not None:
            key, feedback_step_key, readout_step_key = jax.random.split(key, 3)
        z_t = _forward_step(
            tc=tc,
            jnp=jnp,
            input_vector=input_vector,
            feedback_vector=feedback_prev,
            u_res=u_res,
            qrc_config=qrc_config,
        )
        feedback_observed = _apply_observation_impairments(
            jax,
            jnp,
            z_t,
            cfg=cfg,
            key=feedback_step_key,
            measurement_shots=feedback_shots,
        )
        if legacy_shared_measurement:
            readout_observed = feedback_observed
        else:
            readout_observed = _apply_observation_impairments(
                jax,
                jnp,
                z_t,
                cfg=cfg,
                key=readout_step_key,
                measurement_shots=readout_shots,
            )
        feedback_observed = _filter_feedback_observation(
            jnp,
            observed=feedback_observed,
            previous=observation_prev,
            cfg=cfg,
        )
        feedback_observed = _feedback_observation(
            jnp,
            observed=feedback_observed,
            previous=observation_prev,
            alpha=cfg.feedback_ema_alpha,
        )
        observation_prev = feedback_observed
        z_history.append(feedback_observed)
        u_history.append(input_vector)
        features = _history_context(
            jnp,
            z_history,
            u_history,
            mode=cfg.context_mode,
            history_length=cfg.context_history,
            n_qubits=qrc_config.n_qubits,
            input_dim=input_matrix.shape[1],
        )
        delta = _residual_mlp(jnp, params, features)
        states.append(readout_observed)
        deltas.append(delta)
        feedback_prev = jnp.clip(
            feedback_observed + cfg.residual_alpha * delta,
            -1.0,
            1.0,
        )
    return jnp.stack(states, axis=0), jnp.stack(deltas, axis=0), None


def _rollout_gms(*, jax, tc, jnp, params, input_matrix, initial_feedback, u_res, qrc_config: QRCConfig, cfg: ExperimentConfig, rng_key=None):
    feedback_prev = initial_feedback
    observation_prev = initial_feedback
    key = rng_key
    z_history = []
    states = []
    deltas = []
    gates = []
    feedback_shots = feedback_measurement_shots(cfg)
    readout_shots = readout_measurement_shots(cfg)
    legacy_shared_measurement = (
        cfg.qrc_measurement_shots is not None
        and cfg.qrc_feedback_measurement_shots is None
        and cfg.qrc_readout_measurement_shots is None
    )
    for t in range(input_matrix.shape[0]):
        input_vector = input_matrix[t].reshape(-1)
        feedback_step_key = None
        readout_step_key = None
        if key is not None:
            key, feedback_step_key, readout_step_key = jax.random.split(key, 3)
        z_t = _forward_step(
            tc=tc,
            jnp=jnp,
            input_vector=input_vector,
            feedback_vector=feedback_prev,
            u_res=u_res,
            qrc_config=qrc_config,
        )
        feedback_observed = _apply_observation_impairments(
            jax,
            jnp,
            z_t,
            cfg=cfg,
            key=feedback_step_key,
            measurement_shots=feedback_shots,
        )
        if legacy_shared_measurement:
            readout_observed = feedback_observed
        else:
            readout_observed = _apply_observation_impairments(
                jax,
                jnp,
                z_t,
                cfg=cfg,
                key=readout_step_key,
                measurement_shots=readout_shots,
            )
        feedback_observed = _filter_feedback_observation(
            jnp,
            observed=feedback_observed,
            previous=observation_prev,
            cfg=cfg,
        )
        feedback_observed = _feedback_observation(
            jnp,
            observed=feedback_observed,
            previous=observation_prev,
            alpha=cfg.feedback_ema_alpha,
        )
        observation_prev = feedback_observed
        z_history.append(feedback_observed)
        features = _multiscale_context(
            jnp,
            z_history,
            short_delay=cfg.gms_short_delay,
            long_delay=cfg.gms_long_delay,
            n_qubits=qrc_config.n_qubits,
        )
        delta, gate = _gms_mlp(jnp, params, features)
        states.append(readout_observed)
        deltas.append(delta)
        gates.append(gate)
        feedback_prev = jnp.clip(
            feedback_observed + gate * (cfg.residual_alpha * delta),
            -1.0,
            1.0,
        )
    return jnp.stack(states, axis=0), jnp.stack(deltas, axis=0), jnp.stack(gates, axis=0)


def _make_optimizer(optax, *, lr: float, weight_decay: float, grad_clip: float | None):
    transforms = []
    if grad_clip is not None:
        transforms.append(optax.clip_by_global_norm(float(grad_clip)))
    transforms.append(
        optax.adamw(
            learning_rate=float(lr),
            weight_decay=float(weight_decay),
        )
    )
    return optax.chain(*transforms)


def _rollout_curve_batch(
    *,
    rollout,
    jax,
    tc,
    jnp,
    params,
    curves,
    initial_feedback,
    u_res,
    qrc_config: QRCConfig,
    cfg: ExperimentConfig,
    rng_key=None,
):
    states = []
    deltas = []
    gates = []
    key = rng_key
    for episode in range(curves.shape[0]):
        episode_key = None
        if key is not None:
            key, episode_key = jax.random.split(key)
        episode_states, episode_deltas, episode_gates = rollout(
            jax=jax,
            tc=tc,
            jnp=jnp,
            params=params,
            input_matrix=curves[episode, :, None],
            initial_feedback=initial_feedback,
            u_res=u_res,
            qrc_config=qrc_config,
            cfg=cfg,
            rng_key=episode_key,
        )
        states.append(episode_states)
        deltas.append(episode_deltas)
        if episode_gates is not None:
            gates.append(episode_gates)
    return (
        jnp.stack(states, axis=0),
        jnp.stack(deltas, axis=0),
        jnp.stack(gates, axis=0) if gates else None,
    )


def _episode_rows(jnp, values, *, episode_indices: np.ndarray, anchors: np.ndarray):
    return values[jnp.asarray(episode_indices), :, :][:, jnp.asarray(anchors), :].reshape(
        -1,
        values.shape[-1],
    )


def _episode_targets(jnp, curves, *, episode_indices: np.ndarray, anchors: np.ndarray, tau_values: Sequence[int]):
    selected = curves[jnp.asarray(episode_indices), :]
    return jnp.stack(
        [
            selected[:, jnp.asarray(anchors) + int(tau)].reshape(-1)
            for tau in tau_values
        ],
        axis=1,
    )


def train_and_evaluate_jax_feedback(
    *,
    method: str,
    inputs: np.ndarray,
    target_series: np.ndarray,
    u_res: np.ndarray,
    qrc_config: QRCConfig,
    initial_feedback: np.ndarray,
    fit_window: slice,
    validation_window: slice,
    final_train_window: slice,
    test_window: slice,
    tau_values: Sequence[int],
    config: ExperimentConfig,
    seed: int | None,
) -> JaxFeedbackResult:
    jax, jnp, optax, tc = _require_jax_stack(
        tensorcircuit_backend=config.tensorcircuit_backend
    )
    input_matrix = np.asarray(inputs, dtype=np.float64)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    if input_matrix.ndim != 2:
        raise ValueError("inputs must be a 1D or 2D array")

    input_jax = jnp.asarray(input_matrix, dtype=jnp.float64)
    target_jax = jnp.asarray(np.asarray(target_series, dtype=np.float64), dtype=jnp.float64)
    u_res_jax = jnp.asarray(np.asarray(u_res, dtype=np.complex128), dtype=jnp.complex128)
    initial_feedback_jax = jnp.asarray(initial_feedback, dtype=jnp.float64).reshape(-1)
    tau_values_tuple = tuple(int(t) for t in tau_values)
    targets = _target_matrix(
        jnp,
        target_jax,
        tau_values=tau_values_tuple,
        usable_length=input_jax.shape[0],
    )

    key = jax.random.PRNGKey(0 if seed is None else int(seed))
    key, param_key, train_noise_key, eval_noise_key = jax.random.split(key, 4)
    if method == "residual_onestep":
        feature_dim = (
            qrc_config.n_qubits
            if config.context_mode == "z"
            else config.context_history * qrc_config.n_qubits
        )
        if config.context_mode == "zu_history":
            feature_dim += config.context_history * input_jax.shape[1]
        params = _init_residual_params(
            jax,
            jnp,
            key=param_key,
            input_dim=feature_dim,
            hidden_dim=config.feedback_hidden_dim,
            n_qubits=qrc_config.n_qubits,
        )
        rollout = _rollout_residual
    elif method == "gms_rfc":
        params = _init_gms_params(
            jax,
            jnp,
            key=param_key,
            input_dim=4 * qrc_config.n_qubits,
            hidden_dim=config.feedback_hidden_dim,
            n_qubits=qrc_config.n_qubits,
        )
        rollout = _rollout_gms
    else:
        raise ValueError(f"JAX feedback supports residual_onestep and gms_rfc, got {method}")

    def rollout_states(current_params):
        rollout_cfg = _split_group_config(config)
        return rollout(
            jax=jax,
            tc=tc,
            jnp=jnp,
            params=current_params,
            input_matrix=input_jax,
            initial_feedback=initial_feedback_jax,
            u_res=u_res_jax,
            qrc_config=qrc_config,
            cfg=rollout_cfg,
            rng_key=train_noise_key,
        )

    def loss_fn(current_params):
        states, deltas, gates = rollout_states(current_params)
        weights = _fit_readout(
            jnp,
            states[fit_window],
            targets[fit_window],
            ridge_beta=config.readout_ridge_beta,
        )
        preds = _predict_readout(jnp, states[fit_window], weights)
        prediction_loss = jnp.mean(jnp.square(preds - targets[fit_window]))
        delta_penalty = jnp.mean(jnp.square(deltas[fit_window]))
        gate_penalty = (
            jnp.mean(jnp.abs(gates[fit_window]))
            if gates is not None and config.gms_gate_l1_penalty > 0.0
            else 0.0
        )
        return (
            prediction_loss
            + config.feedback_l2_on_deltas * delta_penalty
            + config.gms_gate_l1_penalty * gate_penalty
        )

    loss_and_grad = jax.value_and_grad(loss_fn)
    optimizer = _make_optimizer(
        optax,
        lr=config.feedback_lr,
        weight_decay=config.weight_decay,
        grad_clip=config.grad_clip,
    )
    opt_state = optimizer.init(params)
    best_params = params
    best_score = float("inf")
    best_epoch = -1
    train_history: list[float] = []
    validation_history: list[float] = []
    validation_interval = max(1, int(config.validation_interval))

    def score_params(current_params, window: slice) -> float:
        rollout_cfg = _split_group_config(config)
        states, _, _ = rollout(
            jax=jax,
            tc=tc,
            jnp=jnp,
            params=current_params,
            input_matrix=input_jax,
            initial_feedback=initial_feedback_jax,
            u_res=u_res_jax,
            qrc_config=qrc_config,
            cfg=rollout_cfg,
            rng_key=eval_noise_key,
        )
        weights = _fit_readout(
            jnp,
            states[fit_window],
            targets[fit_window],
            ridge_beta=config.readout_ridge_beta,
        )
        preds = _predict_readout(jnp, states[window], weights)
        pred_np = np.asarray(jax.device_get(preds), dtype=np.float64)
        target_np = np.asarray(jax.device_get(targets[window]), dtype=np.float64)
        metrics = direct_multihorizon_nmse(
            pred_np,
            target_np,
            tau_values=tau_values_tuple,
        )
        return float(metrics.get(config.early_stop_metric, metrics["mean_nmse"]))

    for epoch in range(int(config.epochs)):
        loss_value, grads = loss_and_grad(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        train_history.append(float(jax.device_get(loss_value)))
        should_validate = (
            epoch == 0
            or epoch == int(config.epochs) - 1
            or (epoch + 1) % validation_interval == 0
        )
        if should_validate:
            val_score = score_params(params, validation_window)
        else:
            val_score = validation_history[-1] if validation_history else float("inf")
        validation_history.append(val_score)
        if np.isfinite(val_score) and val_score < best_score - 1e-9:
            best_score = val_score
            best_params = params
            best_epoch = epoch
        if best_epoch >= 0 and epoch - best_epoch >= int(config.patience):
            break

    split_groups = _shot_split_group_count(config)
    rollout_cfg = _split_group_config(config)
    split_key = eval_noise_key
    readout_state_views = []
    for _ in range(split_groups):
        split_key, view_key = jax.random.split(split_key)
        states, _, _ = rollout(
            jax=jax,
            tc=tc,
            jnp=jnp,
            params=best_params,
            input_matrix=input_jax,
            initial_feedback=initial_feedback_jax,
            u_res=u_res_jax,
            qrc_config=qrc_config,
            cfg=rollout_cfg,
            rng_key=view_key,
        )
        readout_state_views.append(
            _denoise_readout_states(
                jnp,
                states,
                fit_window=final_train_window,
                cfg=config,
            )
        )
    fit_states = jnp.concatenate(
        [states[final_train_window] for states in readout_state_views],
        axis=0,
    )
    fit_targets = jnp.concatenate(
        [targets[final_train_window] for _ in readout_state_views],
        axis=0,
    )
    weights = _fit_readout(
        jnp,
        fit_states,
        fit_targets,
        ridge_beta=config.readout_ridge_beta,
    )
    preds = jnp.mean(
        jnp.stack(
            [
                _predict_readout(jnp, states[test_window], weights)
                for states in readout_state_views
            ],
            axis=0,
        ),
        axis=0,
    )
    test_metrics = direct_multihorizon_nmse(
        np.asarray(jax.device_get(preds), dtype=np.float64),
        np.asarray(jax.device_get(targets[test_window]), dtype=np.float64),
        tau_values=tau_values_tuple,
    )
    return JaxFeedbackResult(
        test_metrics=test_metrics,
        train_loss_history=train_history,
        validation_score_history=validation_history,
        best_epoch=max(best_epoch, 0),
    )


def train_and_evaluate_jax_feedback_episodes(
    *,
    method: str,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    windows: DaycurveWindows,
    u_res: np.ndarray,
    qrc_config: QRCConfig,
    initial_feedback: np.ndarray,
    tau_values: Sequence[int],
    config: ExperimentConfig,
    seed: int | None,
) -> JaxFeedbackResult:
    jax, jnp, optax, tc = _require_jax_stack(
        tensorcircuit_backend=config.tensorcircuit_backend
    )
    train_curve_jax = jnp.asarray(np.asarray(train_curves, dtype=np.float64), dtype=jnp.float64)
    test_curve_jax = jnp.asarray(np.asarray(test_curves, dtype=np.float64), dtype=jnp.float64)
    u_res_jax = jnp.asarray(np.asarray(u_res, dtype=np.complex128), dtype=jnp.complex128)
    initial_feedback_jax = jnp.asarray(initial_feedback, dtype=jnp.float64).reshape(-1)
    tau_values_tuple = tuple(int(t) for t in tau_values)
    anchors = anchor_indices(train_curves.shape[1], tau_values_tuple)

    key = jax.random.PRNGKey(0 if seed is None else int(seed))
    key, param_key, train_noise_key, eval_noise_key = jax.random.split(key, 4)
    if method == "residual_onestep":
        feature_dim = (
            qrc_config.n_qubits
            if config.context_mode == "z"
            else config.context_history * qrc_config.n_qubits
        )
        if config.context_mode == "zu_history":
            feature_dim += config.context_history
        params = _init_residual_params(
            jax,
            jnp,
            key=param_key,
            input_dim=feature_dim,
            hidden_dim=config.feedback_hidden_dim,
            n_qubits=qrc_config.n_qubits,
        )
        rollout = _rollout_residual
    elif method == "gms_rfc":
        params = _init_gms_params(
            jax,
            jnp,
            key=param_key,
            input_dim=4 * qrc_config.n_qubits,
            hidden_dim=config.feedback_hidden_dim,
            n_qubits=qrc_config.n_qubits,
        )
        rollout = _rollout_gms
    else:
        raise ValueError(f"JAX feedback supports residual_onestep and gms_rfc, got {method}")

    def rollout_train(current_params):
        return _rollout_curve_batch(
            rollout=rollout,
            jax=jax,
            tc=tc,
            jnp=jnp,
            params=current_params,
            curves=train_curve_jax,
            initial_feedback=initial_feedback_jax,
            u_res=u_res_jax,
            qrc_config=qrc_config,
            cfg=config,
            rng_key=train_noise_key,
        )

    def loss_fn(current_params):
        states, deltas, gates = rollout_train(current_params)
        fit_states = _episode_rows(
            jnp,
            states,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        fit_targets = _episode_targets(
            jnp,
            train_curve_jax,
            episode_indices=windows.fit_indices,
            anchors=anchors,
            tau_values=tau_values_tuple,
        )
        weights = _fit_readout(
            jnp,
            fit_states,
            fit_targets,
            ridge_beta=config.readout_ridge_beta,
        )
        preds = _predict_readout(jnp, fit_states, weights)
        prediction_loss = jnp.mean(jnp.square(preds - fit_targets))
        fit_deltas = _episode_rows(
            jnp,
            deltas,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        delta_penalty = jnp.mean(jnp.square(fit_deltas))
        gate_penalty = 0.0
        if gates is not None and config.gms_gate_l1_penalty > 0.0:
            fit_gates = _episode_rows(
                jnp,
                gates,
                episode_indices=windows.fit_indices,
                anchors=anchors,
            )
            gate_penalty = jnp.mean(jnp.abs(fit_gates))
        return (
            prediction_loss
            + config.feedback_l2_on_deltas * delta_penalty
            + config.gms_gate_l1_penalty * gate_penalty
        )

    loss_and_grad = jax.value_and_grad(loss_fn)
    optimizer = _make_optimizer(
        optax,
        lr=config.feedback_lr,
        weight_decay=config.weight_decay,
        grad_clip=config.grad_clip,
    )
    opt_state = optimizer.init(params)
    best_params = params
    best_score = float("inf")
    best_epoch = -1
    train_history: list[float] = []
    validation_history: list[float] = []
    validation_interval = max(1, int(config.validation_interval))

    def score_params(current_params, episode_indices: np.ndarray) -> float:
        states, _, _ = _rollout_curve_batch(
            rollout=rollout,
            jax=jax,
            tc=tc,
            jnp=jnp,
            params=current_params,
            curves=train_curve_jax,
            initial_feedback=initial_feedback_jax,
            u_res=u_res_jax,
            qrc_config=qrc_config,
            cfg=config,
            rng_key=eval_noise_key,
        )
        fit_states = _episode_rows(
            jnp,
            states,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        fit_targets = _episode_targets(
            jnp,
            train_curve_jax,
            episode_indices=windows.fit_indices,
            anchors=anchors,
            tau_values=tau_values_tuple,
        )
        weights = _fit_readout(
            jnp,
            fit_states,
            fit_targets,
            ridge_beta=config.readout_ridge_beta,
        )
        val_states = _episode_rows(
            jnp,
            states,
            episode_indices=episode_indices,
            anchors=anchors,
        )
        val_targets = _episode_targets(
            jnp,
            train_curve_jax,
            episode_indices=episode_indices,
            anchors=anchors,
            tau_values=tau_values_tuple,
        )
        preds = _predict_readout(jnp, val_states, weights)
        metrics = direct_multihorizon_nmse(
            np.asarray(jax.device_get(preds), dtype=np.float64),
            np.asarray(jax.device_get(val_targets), dtype=np.float64),
            tau_values=tau_values_tuple,
        )
        return float(metrics.get(config.early_stop_metric, metrics["mean_nmse"]))

    for epoch in range(int(config.epochs)):
        loss_value, grads = loss_and_grad(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        train_history.append(float(jax.device_get(loss_value)))
        should_validate = (
            epoch == 0
            or epoch == int(config.epochs) - 1
            or (epoch + 1) % validation_interval == 0
        )
        if should_validate:
            val_score = score_params(params, windows.validation_indices)
        else:
            val_score = validation_history[-1] if validation_history else float("inf")
        validation_history.append(val_score)
        if np.isfinite(val_score) and val_score < best_score - 1e-9:
            best_score = val_score
            best_params = params
            best_epoch = epoch
        if best_epoch >= 0 and epoch - best_epoch >= int(config.patience):
            break

    train_states, _, _ = _rollout_curve_batch(
        rollout=rollout,
        jax=jax,
        tc=tc,
        jnp=jnp,
        params=best_params,
        curves=train_curve_jax,
        initial_feedback=initial_feedback_jax,
        u_res=u_res_jax,
        qrc_config=qrc_config,
        cfg=config,
        rng_key=eval_noise_key,
    )
    test_states, _, _ = _rollout_curve_batch(
        rollout=rollout,
        jax=jax,
        tc=tc,
        jnp=jnp,
        params=best_params,
        curves=test_curve_jax,
        initial_feedback=initial_feedback_jax,
        u_res=u_res_jax,
        qrc_config=qrc_config,
        cfg=config,
        rng_key=eval_noise_key,
    )
    fit_states_np = states_for_np(
        np.asarray(jax.device_get(train_states), dtype=np.float64),
        episode_indices=windows.final_train_indices,
        anchors=anchors,
    )
    fit_targets_np = targets_for(
        np.asarray(train_curves, dtype=np.float64),
        episode_indices=windows.final_train_indices,
        anchors=anchors,
        tau_values=tau_values_tuple,
    )
    weights = fit_readout_matrix(
        fit_states_np,
        fit_targets_np,
        ridge_beta=config.readout_ridge_beta,
    )
    test_indices = np.arange(test_curves.shape[0], dtype=np.int64)
    test_rows = states_for_np(
        np.asarray(jax.device_get(test_states), dtype=np.float64),
        episode_indices=test_indices,
        anchors=anchors,
    )
    test_preds = predict_readout_matrix(test_rows, weights)
    test_targets = targets_for(
        np.asarray(test_curves, dtype=np.float64),
        episode_indices=test_indices,
        anchors=anchors,
        tau_values=tau_values_tuple,
    )
    return JaxFeedbackResult(
        test_metrics=direct_multihorizon_nmse(
            test_preds,
            test_targets,
            tau_values=tau_values_tuple,
        ),
        train_loss_history=train_history,
        validation_score_history=validation_history,
        best_epoch=max(best_epoch, 0),
    )
