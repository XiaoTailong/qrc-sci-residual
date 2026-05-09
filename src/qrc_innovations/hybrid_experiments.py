from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np

from qrc_innovations._torch_support import require_torch, torch
from qrc_innovations.datasets import (
    generate_normalized_mackey_glass,
    generate_normalized_quantum_ising_series,
    load_normalized_steel_forecasting_window,
    paper_quantum_ising_regime,
)
from qrc_innovations.experiments import (
    compute_nmse,
    _build_target_matrix,
    _mean_log_nmse,
    _normalize_tau_values,
    _prediction_horizon,
    _search_slices,
)
from qrc_innovations.hybrid_models import (
    FeedbackContextSpec,
    FeedbackMLP,
    build_feedback_context,
)
from qrc_innovations.qrc import QRCConfig, sample_haar_unitary
from qrc_innovations.readout import fit_readout_matrix, predict_readout_matrix
from qrc_innovations.torch_qrc import FixedQRCReservoir, sample_initial_feedback


@dataclass(frozen=True)
class HybridTrainingConfig:
    warmup_length: int = 50
    train_length: int = 200
    test_length: int = 200
    validation_fraction: float = 0.25
    epochs: int = 30
    patience: int = 8
    readout_hidden_dim: int = 32
    feedback_hidden_dim: int = 32
    readout_lr: float = 1e-3
    feedback_lr: float = 1e-3
    readout_steps_per_epoch: int = 3
    feedback_steps_per_epoch: int = 1
    feedback_l2: float = 1e-3
    mg_discard: int = 1000
    seed: int | None = None


def _slice_length(window: slice) -> int:
    return int((window.stop or 0) - (window.start or 0))


def _qrc_config_for_input_dim(
    input_dim: int,
    *,
    a_in: float = 0.001,
    a_fb: float = 2.5,
) -> QRCConfig:
    input_pair_library = ((0, 1), (2, 3), (4, 5), (6, 7))
    if input_dim <= 0:
        raise ValueError("input_dim must be positive")
    if input_dim > len(input_pair_library):
        raise ValueError("This learned-feedback study supports at most 4 input channels")
    return QRCConfig(
        a_in=a_in,
        a_fb=a_fb,
        input_pairs=input_pair_library[:input_dim],
    )


def _slice_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    if predictions.size == 0 or targets.size == 0:
        return {"mse": 0.0, "nmse": 0.0}
    mse = float(np.mean((predictions - targets) ** 2))
    nmse = compute_nmse(predictions.reshape(-1), targets.reshape(-1))
    return {"mse": mse, "nmse": nmse}


def _targets_tensor(series: np.ndarray):
    return torch.tensor(series[:, None], dtype=torch.float64)


def _augment_torch_states(states):
    bias = torch.ones((states.shape[0], 1), dtype=states.dtype, device=states.device)
    return torch.cat([states, bias], dim=1)


def _fit_torch_readout_matrix(states, targets):
    return torch.linalg.pinv(_augment_torch_states(states)) @ targets


def _predict_torch_readout_matrix(states, weights):
    return _augment_torch_states(states) @ weights


def _evaluate_linear_readout(trajectory: np.ndarray, targets: np.ndarray, fit_window: slice, window: slice):
    weights = fit_readout_matrix(trajectory[fit_window], targets[fit_window, None])
    predictions = predict_readout_matrix(trajectory[window], weights).reshape(-1)
    return _slice_metrics(predictions, targets[window])


def _validation_window(fit_window: slice, validation_window: slice) -> slice:
    if _slice_length(validation_window) > 0:
        return validation_window
    return fit_window


def _rollout_learned_feedback(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    feedback_model,
    context_spec: FeedbackContextSpec,
    initial_feedback,
):
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]

    feedback_prev = torch.as_tensor(
        initial_feedback,
        dtype=torch.float64,
        device=reservoir.device,
    ).reshape(-1)
    z_history = []
    u_history = []
    measurements = []
    feedbacks = []

    for input_vector in input_matrix:
        z_t = reservoir.forward_step(
            input_vector=input_vector,
            feedback_vector=feedback_prev,
        )
        measurements.append(z_t)
        z_history.append(z_t)
        u_history.append(input_vector.reshape(-1))
        feedback_prev = feedback_model(
            build_feedback_context(
                z_history,
                u_history,
                spec=context_spec,
                n_qubits=reservoir.n_qubits,
                input_dim=input_matrix.shape[1],
                device=reservoir.device,
            )
        )
        feedbacks.append(feedback_prev)

    return torch.stack(measurements, dim=0), torch.stack(feedbacks, dim=0)


def _evaluate_learned_feedback_model(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    feedback_model,
    context_spec: FeedbackContextSpec,
    initial_feedback,
    targets,
    fit_window: slice,
    window: slice,
) -> dict[str, float]:
    with torch.no_grad():
        states, _ = _rollout_learned_feedback(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=initial_feedback,
        )
        weights = _fit_torch_readout_matrix(states[fit_window], targets[fit_window])
        predictions = (
            _predict_torch_readout_matrix(states[window], weights)
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
    target_array = targets[window].detach().cpu().numpy().reshape(-1)
    return _slice_metrics(predictions, target_array)


def _train_learned_feedback_pair(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    targets,
    context_spec: FeedbackContextSpec,
    initial_feedback: np.ndarray,
    config: HybridTrainingConfig,
):
    feedback_model = FeedbackMLP(
        input_dim=context_spec.feature_dim(n_qubits=reservoir.n_qubits, input_dim=1),
        output_dim=reservoir.n_qubits,
        hidden_dim=config.feedback_hidden_dim,
    ).to(dtype=torch.float64, device=reservoir.device)

    feedback_optimizer = torch.optim.Adam(feedback_model.parameters(), lr=config.feedback_lr)
    criterion = torch.nn.MSELoss()
    fit_window, validation_window, _, test_window = _search_slices(
        warmup_length=config.warmup_length,
        train_length=config.train_length,
        test_length=config.test_length,
        validation_fraction=config.validation_fraction,
    )
    effective_validation = _validation_window(fit_window, validation_window)

    best_state = {
        "feedback": copy.deepcopy(feedback_model.state_dict()),
    }
    best_value = float("inf")
    best_epoch = -1
    train_history: list[float] = []
    validation_history: list[float] = []

    for epoch in range(config.epochs):
        for _ in range(config.feedback_steps_per_epoch):
            feedback_model.train()
            feedback_optimizer.zero_grad()
            states, feedbacks = _rollout_learned_feedback(
                reservoir=reservoir,
                inputs=inputs,
                feedback_model=feedback_model,
                context_spec=context_spec,
                initial_feedback=initial_feedback,
            )
            weights = _fit_torch_readout_matrix(states[fit_window], targets[fit_window])
            prediction = _predict_torch_readout_matrix(states[fit_window], weights)
            feedback_loss = criterion(prediction, targets[fit_window])
            feedback_penalty = feedbacks[fit_window].pow(2).mean()
            total_loss = feedback_loss + config.feedback_l2 * feedback_penalty
            total_loss.backward()
            feedback_optimizer.step()

        train_metrics = _evaluate_learned_feedback_model(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            targets=targets,
            fit_window=fit_window,
            window=fit_window,
        )
        validation_metrics = _evaluate_learned_feedback_model(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            targets=targets,
            fit_window=fit_window,
            window=effective_validation,
        )
        train_history.append(train_metrics["mse"])
        validation_history.append(validation_metrics["mse"])
        if not np.isfinite(validation_metrics["mse"]):
            break
        if validation_metrics["mse"] < best_value:
            best_value = validation_metrics["mse"]
            best_state = {
                "feedback": copy.deepcopy(feedback_model.state_dict()),
            }
            best_epoch = epoch
        if epoch - best_epoch >= config.patience:
            break

    feedback_model.load_state_dict(best_state["feedback"])

    return {
        "feedback_model": feedback_model,
        "train_loss_history": train_history,
        "validation_loss_history": validation_history,
        "fit_window": fit_window,
        "validation_window": validation_window,
        "test_window": test_window,
    }


def run_mackey_glass_learned_feedback_study(
    *,
    context_mode: str = "z_history",
    context_history: int = 2,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    validation_fraction: float = 0.25,
    epochs: int = 30,
    patience: int = 8,
    readout_hidden_dim: int = 32,
    feedback_hidden_dim: int = 32,
    readout_lr: float = 1e-3,
    feedback_lr: float = 1e-3,
    readout_steps_per_epoch: int = 3,
    feedback_steps_per_epoch: int = 1,
    feedback_l2: float = 1e-3,
    mg_discard: int = 1000,
    seed: int | None = None,
    qrc_config: QRCConfig | None = None,
    device: str | None = None,
) -> dict[str, object]:
    require_torch()
    inferred_input_dim = 1 if np.asarray(inputs).ndim == 1 else int(np.asarray(inputs).shape[1])
    qrc_config = qrc_config or _qrc_config_for_input_dim(inferred_input_dim)
    if inferred_input_dim > len(qrc_config.input_pairs):
        raise ValueError(
            "input feature dimension exceeds configured input_pairs in qrc_config"
        )
    training_config = HybridTrainingConfig(
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
        epochs=epochs,
        patience=patience,
        readout_hidden_dim=readout_hidden_dim,
        feedback_hidden_dim=feedback_hidden_dim,
        readout_lr=readout_lr,
        feedback_lr=feedback_lr,
        readout_steps_per_epoch=readout_steps_per_epoch,
        feedback_steps_per_epoch=feedback_steps_per_epoch,
        feedback_l2=feedback_l2,
        mg_discard=mg_discard,
        seed=seed,
    )
    fit_window, validation_window, _, test_window = _search_slices(
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
    )
    effective_validation = _validation_window(fit_window, validation_window)

    usable_length = warmup_length + train_length + test_length
    series = generate_normalized_mackey_glass(
        length=usable_length + 1,
        discard=mg_discard,
    )
    inputs = series[:-1]
    targets_array = series[1:]
    targets = _targets_tensor(targets_array)

    u_seed = None if seed is None else seed + 11
    feedback_seed = None if seed is None else seed + 17
    u_res = sample_haar_unitary(qrc_config.n_qubits, seed=u_seed)
    initial_feedback = sample_initial_feedback(
        n_qubits=qrc_config.n_qubits,
        seed=feedback_seed,
    )
    reservoir = FixedQRCReservoir(u_res=u_res, config=qrc_config, device=device)
    fixed_states = reservoir.run_trajectory(
        inputs=inputs,
        initial_feedback=initial_feedback,
    )
    fixed_states_array = fixed_states.detach().cpu().numpy().astype(np.float64)

    baseline_linear = {
        "train": _evaluate_linear_readout(
            fixed_states_array,
            targets_array,
            fit_window,
            fit_window,
        ),
        "validation": _evaluate_linear_readout(
            fixed_states_array,
            targets_array,
            fit_window,
            effective_validation,
        ),
        "test": _evaluate_linear_readout(
            fixed_states_array,
            targets_array,
            fit_window,
            test_window,
        ),
    }

    context_spec = FeedbackContextSpec(mode=context_mode, history_length=context_history)
    learned_feedback_result = _train_learned_feedback_pair(
        reservoir=reservoir,
        inputs=inputs,
        targets=targets.to(device=reservoir.device),
        context_spec=context_spec,
        initial_feedback=initial_feedback,
        config=training_config,
    )
    learned_feedback = {
        "context_mode": context_spec.mode,
        "context_history": context_spec.history_length,
        "train": _evaluate_learned_feedback_model(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=learned_feedback_result["feedback_model"],
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            targets=targets.to(device=reservoir.device),
            fit_window=fit_window,
            window=fit_window,
        ),
        "validation": _evaluate_learned_feedback_model(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=learned_feedback_result["feedback_model"],
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            targets=targets.to(device=reservoir.device),
            fit_window=fit_window,
            window=effective_validation,
        ),
        "test": _evaluate_learned_feedback_model(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=learned_feedback_result["feedback_model"],
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            targets=targets.to(device=reservoir.device),
            fit_window=fit_window,
            window=test_window,
        ),
        "readout_type": "closed_form",
        "train_loss_history": learned_feedback_result["train_loss_history"],
        "validation_loss_history": learned_feedback_result["validation_loss_history"],
    }
    learned_feedback["test_nmse_gain_vs_linear"] = (
        baseline_linear["test"]["nmse"] - learned_feedback["test"]["nmse"]
    )

    return {
        "baseline_linear": baseline_linear,
        "learned_feedback": learned_feedback,
        "metadata": {
            "context_spec": asdict(context_spec),
            "training_config": asdict(training_config),
            "qrc_config": {
                "n_qubits": qrc_config.n_qubits,
                "a_in": qrc_config.a_in,
                "a_fb": qrc_config.a_fb,
                "input_pairs": [list(pair) for pair in qrc_config.input_pairs],
                "feedback_pairs": [list(pair) for pair in qrc_config.feedback_pairs],
            },
        },
    }


def _direct_multihorizon_metrics(
    prediction_matrix: np.ndarray,
    target_matrix: np.ndarray,
    *,
    tau_values,
) -> dict[str, object]:
    predictions = np.asarray(prediction_matrix, dtype=np.float64)
    targets = np.asarray(target_matrix, dtype=np.float64)
    tau_list = [int(tau) for tau in tau_values]
    nmse_values = []
    mse_values = []
    for tau_index, _tau in enumerate(tau_list):
        tau_predictions = predictions[:, tau_index]
        tau_targets = targets[:, tau_index]
        mse_values.append(float(np.mean((tau_predictions - tau_targets) ** 2)))
        nmse_values.append(compute_nmse(tau_predictions, tau_targets))
    return {
        "tau_f": tau_list,
        "mse": mse_values,
        "nmse": nmse_values,
        "mean_mse": float(np.mean(mse_values)),
        "mean_nmse": float(np.mean(nmse_values)),
        "mean_log_nmse": _mean_log_nmse(nmse_values),
    }


def _evaluate_direct_multihorizon_numpy(
    *,
    trajectory: np.ndarray,
    target_matrix: np.ndarray,
    fit_window: slice,
    window: slice,
    tau_values,
) -> tuple[dict[str, object], np.ndarray]:
    weights = fit_readout_matrix(trajectory[fit_window], target_matrix[fit_window])
    prediction_matrix = predict_readout_matrix(trajectory[window], weights)
    metrics = _direct_multihorizon_metrics(
        prediction_matrix,
        target_matrix[window],
        tau_values=tau_values,
    )
    return metrics, weights


def _apply_residual_feedback(z_t, delta_t, *, residual_alpha: float):
    alpha = torch.as_tensor(
        float(residual_alpha),
        dtype=torch.float64,
        device=z_t.device,
    )
    return torch.clamp(z_t + alpha * delta_t, min=-1.0, max=1.0)


def _rollout_residual_feedback(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    feedback_model,
    context_spec: FeedbackContextSpec,
    initial_feedback,
    residual_alpha: float,
):
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]

    feedback_prev = torch.as_tensor(
        initial_feedback,
        dtype=torch.float64,
        device=reservoir.device,
    ).reshape(-1)
    z_history = []
    u_history = []
    measurements = []
    deltas = []
    feedbacks = []

    for input_vector in input_matrix:
        z_t = reservoir.forward_step(
            input_vector=input_vector,
            feedback_vector=feedback_prev,
        )
        measurements.append(z_t)
        z_history.append(z_t)
        u_history.append(input_vector.reshape(-1))
        delta_t = feedback_model(
            build_feedback_context(
                z_history,
                u_history,
                spec=context_spec,
                n_qubits=reservoir.n_qubits,
                input_dim=input_matrix.shape[1],
                device=reservoir.device,
            )
        )
        deltas.append(delta_t)
        feedback_prev = _apply_residual_feedback(
            z_t,
            delta_t,
            residual_alpha=residual_alpha,
        )
        feedbacks.append(feedback_prev)

    return (
        torch.stack(measurements, dim=0),
        torch.stack(deltas, dim=0),
        torch.stack(feedbacks, dim=0),
    )


def _evaluate_direct_multihorizon_residual(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    feedback_model,
    context_spec: FeedbackContextSpec,
    initial_feedback,
    residual_alpha: float,
    target_matrix,
    fit_window: slice,
    window: slice,
    tau_values,
) -> tuple[dict[str, object], torch.Tensor]:
    with torch.no_grad():
        states, _, _ = _rollout_residual_feedback(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            residual_alpha=residual_alpha,
        )
        weights = _fit_torch_readout_matrix(states[fit_window], target_matrix[fit_window])
        prediction_matrix = _predict_torch_readout_matrix(states[window], weights)
    metrics = _direct_multihorizon_metrics(
        prediction_matrix.detach().cpu().numpy(),
        target_matrix[window].detach().cpu().numpy(),
        tau_values=tau_values,
    )
    return metrics, weights


def _prime_fixed_feedback_prefix(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    initial_feedback,
    prefix_length: int,
):
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    feedback_prev = torch.as_tensor(
        initial_feedback,
        dtype=torch.float64,
        device=reservoir.device,
    ).reshape(-1)
    with torch.no_grad():
        for input_vector in input_matrix[:prefix_length]:
            z_t = reservoir.forward_step(
                input_vector=input_vector,
                feedback_vector=feedback_prev,
            )
            feedback_prev = z_t
    return feedback_prev


def _prime_residual_feedback_prefix(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    feedback_model,
    context_spec: FeedbackContextSpec,
    initial_feedback,
    prefix_length: int,
    residual_alpha: float,
):
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    feedback_prev = torch.as_tensor(
        initial_feedback,
        dtype=torch.float64,
        device=reservoir.device,
    ).reshape(-1)
    z_history = []
    u_history = []
    with torch.no_grad():
        for input_vector in input_matrix[:prefix_length]:
            z_t = reservoir.forward_step(
                input_vector=input_vector,
                feedback_vector=feedback_prev,
            )
            z_history.append(z_t)
            u_history.append(input_vector.reshape(-1))
            delta_t = feedback_model(
                build_feedback_context(
                    z_history,
                    u_history,
                    spec=context_spec,
                    n_qubits=reservoir.n_qubits,
                    input_dim=input_matrix.shape[1],
                    device=reservoir.device,
                )
            )
            feedback_prev = _apply_residual_feedback(
                z_t,
                delta_t,
                residual_alpha=residual_alpha,
            )
    return feedback_prev, z_history, u_history


def _autoregressive_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    threshold: float,
) -> dict[str, object]:
    prediction_array = np.asarray(predictions, dtype=np.float64).reshape(-1)
    target_array = np.asarray(targets, dtype=np.float64).reshape(-1)
    prefix_nmse = [
        compute_nmse(prediction_array[: index + 1], target_array[: index + 1])
        for index in range(prediction_array.shape[0])
    ]
    steps = list(range(1, prediction_array.shape[0] + 1))
    return {
        "steps": steps,
        "predictions": prediction_array.tolist(),
        "targets": target_array.tolist(),
        "prefix_nmse": [float(value) for value in prefix_nmse],
        "mse": float(np.mean((prediction_array - target_array) ** 2)),
        "nmse": compute_nmse(prediction_array, target_array),
        "horizon": _prediction_horizon(steps, prefix_nmse, threshold=threshold),
    }


def _run_autoregressive_baseline(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    target_series: np.ndarray,
    initial_feedback,
    one_step_weights,
    start_index: int,
    rollout_length: int,
    horizon_threshold: float,
) -> dict[str, object]:
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    feedback_prev = _prime_fixed_feedback_prefix(
        reservoir=reservoir,
        inputs=input_matrix,
        initial_feedback=initial_feedback,
        prefix_length=start_index,
    )
    current_input = input_matrix[start_index].reshape(-1)
    predictions = []
    with torch.no_grad():
        for _ in range(rollout_length):
            z_t = reservoir.forward_step(
                input_vector=current_input,
                feedback_vector=feedback_prev,
            )
            one_step_prediction = _predict_torch_readout_matrix(
                z_t[None, :],
                one_step_weights,
            )[0, 0]
            predictions.append(float(one_step_prediction.detach().cpu().item()))
            feedback_prev = z_t
            current_input = one_step_prediction.reshape(1)
    return _autoregressive_metrics(
        np.asarray(predictions, dtype=np.float64),
        target_series,
        threshold=horizon_threshold,
    )


def _run_autoregressive_residual_feedback(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    target_series: np.ndarray,
    feedback_model,
    context_spec: FeedbackContextSpec,
    initial_feedback,
    one_step_weights,
    residual_alpha: float,
    start_index: int,
    rollout_length: int,
    horizon_threshold: float,
) -> dict[str, object]:
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    feedback_prev, z_history, u_history = _prime_residual_feedback_prefix(
        reservoir=reservoir,
        inputs=input_matrix,
        feedback_model=feedback_model,
        context_spec=context_spec,
        initial_feedback=initial_feedback,
        prefix_length=start_index,
        residual_alpha=residual_alpha,
    )
    current_input = input_matrix[start_index].reshape(-1)
    predictions = []
    with torch.no_grad():
        for _ in range(rollout_length):
            z_t = reservoir.forward_step(
                input_vector=current_input,
                feedback_vector=feedback_prev,
            )
            one_step_prediction = _predict_torch_readout_matrix(
                z_t[None, :],
                one_step_weights,
            )[0, 0]
            predictions.append(float(one_step_prediction.detach().cpu().item()))
            z_history.append(z_t)
            u_history.append(current_input.reshape(-1))
            delta_t = feedback_model(
                build_feedback_context(
                    z_history,
                    u_history,
                    spec=context_spec,
                    n_qubits=reservoir.n_qubits,
                    input_dim=input_matrix.shape[1],
                    device=reservoir.device,
                )
            )
            feedback_prev = _apply_residual_feedback(
                z_t,
                delta_t,
                residual_alpha=residual_alpha,
            )
            current_input = one_step_prediction.reshape(1)
    return _autoregressive_metrics(
        np.asarray(predictions, dtype=np.float64),
        target_series,
        threshold=horizon_threshold,
    )


def _run_teacher_forced_baseline(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    target_series: np.ndarray,
    initial_feedback,
    one_step_weights,
    start_index: int,
    rollout_length: int,
    horizon_threshold: float,
) -> dict[str, object]:
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    feedback_prev = _prime_fixed_feedback_prefix(
        reservoir=reservoir,
        inputs=input_matrix,
        initial_feedback=initial_feedback,
        prefix_length=start_index,
    )
    predictions = []
    with torch.no_grad():
        for step in range(rollout_length):
            current_input = input_matrix[start_index + step].reshape(-1)
            z_t = reservoir.forward_step(
                input_vector=current_input,
                feedback_vector=feedback_prev,
            )
            one_step_prediction = _predict_torch_readout_matrix(
                z_t[None, :],
                one_step_weights,
            )[0, 0]
            predictions.append(float(one_step_prediction.detach().cpu().item()))
            feedback_prev = z_t
    return _autoregressive_metrics(
        np.asarray(predictions, dtype=np.float64),
        target_series,
        threshold=horizon_threshold,
    )


def _run_teacher_forced_residual_feedback(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    target_series: np.ndarray,
    feedback_model,
    context_spec: FeedbackContextSpec,
    initial_feedback,
    one_step_weights,
    residual_alpha: float,
    start_index: int,
    rollout_length: int,
    horizon_threshold: float,
) -> dict[str, object]:
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=reservoir.device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    feedback_prev, z_history, u_history = _prime_residual_feedback_prefix(
        reservoir=reservoir,
        inputs=input_matrix,
        feedback_model=feedback_model,
        context_spec=context_spec,
        initial_feedback=initial_feedback,
        prefix_length=start_index,
        residual_alpha=residual_alpha,
    )
    predictions = []
    with torch.no_grad():
        for step in range(rollout_length):
            current_input = input_matrix[start_index + step].reshape(-1)
            z_t = reservoir.forward_step(
                input_vector=current_input,
                feedback_vector=feedback_prev,
            )
            one_step_prediction = _predict_torch_readout_matrix(
                z_t[None, :],
                one_step_weights,
            )[0, 0]
            predictions.append(float(one_step_prediction.detach().cpu().item()))
            z_history.append(z_t)
            u_history.append(current_input.reshape(-1))
            delta_t = feedback_model(
                build_feedback_context(
                    z_history,
                    u_history,
                    spec=context_spec,
                    n_qubits=reservoir.n_qubits,
                    input_dim=input_matrix.shape[1],
                    device=reservoir.device,
                )
            )
            feedback_prev = _apply_residual_feedback(
                z_t,
                delta_t,
                residual_alpha=residual_alpha,
            )
    return _autoregressive_metrics(
        np.asarray(predictions, dtype=np.float64),
        target_series,
        threshold=horizon_threshold,
    )


def _train_residual_feedback_multistep(
    *,
    reservoir: FixedQRCReservoir,
    inputs,
    target_matrix,
    tau_values,
    context_spec: FeedbackContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    warmup_length: int,
    train_length: int,
    test_length: int,
    validation_fraction: float,
    epochs: int,
    patience: int,
    feedback_hidden_dim: int,
    feedback_lr: float,
    feedback_steps_per_epoch: int,
    feedback_l2: float,
):
    input_array = np.asarray(inputs, dtype=np.float64)
    input_dim = 1 if input_array.ndim == 1 else int(input_array.shape[1])
    feedback_model = FeedbackMLP(
        input_dim=context_spec.feature_dim(
            n_qubits=reservoir.n_qubits,
            input_dim=input_dim,
        ),
        output_dim=reservoir.n_qubits,
        hidden_dim=feedback_hidden_dim,
    ).to(dtype=torch.float64, device=reservoir.device)
    optimizer = torch.optim.Adam(feedback_model.parameters(), lr=feedback_lr)
    criterion = torch.nn.MSELoss()
    fit_window, validation_window, final_train_window, test_window = _search_slices(
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
    )
    effective_validation = _validation_window(fit_window, validation_window)

    best_state = copy.deepcopy(feedback_model.state_dict())
    best_value = float("inf")
    best_epoch = -1
    train_history: list[float] = []
    validation_history: list[float] = []

    for epoch in range(epochs):
        for _ in range(feedback_steps_per_epoch):
            feedback_model.train()
            optimizer.zero_grad()
            states, deltas, _ = _rollout_residual_feedback(
                reservoir=reservoir,
                inputs=inputs,
                feedback_model=feedback_model,
                context_spec=context_spec,
                initial_feedback=initial_feedback,
                residual_alpha=residual_alpha,
            )
            weights = _fit_torch_readout_matrix(states[fit_window], target_matrix[fit_window])
            prediction_matrix = _predict_torch_readout_matrix(states[fit_window], weights)
            prediction_loss = criterion(prediction_matrix, target_matrix[fit_window])
            delta_penalty = deltas[fit_window].pow(2).mean()
            total_loss = prediction_loss + feedback_l2 * delta_penalty
            total_loss.backward()
            optimizer.step()

        feedback_model.eval()
        train_metrics, _ = _evaluate_direct_multihorizon_residual(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            residual_alpha=residual_alpha,
            target_matrix=target_matrix,
            fit_window=fit_window,
            window=fit_window,
            tau_values=tau_values,
        )
        validation_metrics, _ = _evaluate_direct_multihorizon_residual(
            reservoir=reservoir,
            inputs=inputs,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            residual_alpha=residual_alpha,
            target_matrix=target_matrix,
            fit_window=fit_window,
            window=effective_validation,
            tau_values=tau_values,
        )
        train_history.append(float(train_metrics["mean_mse"]))
        validation_history.append(float(validation_metrics["mean_mse"]))
        if not np.isfinite(validation_metrics["mean_mse"]):
            break
        if validation_metrics["mean_mse"] < best_value:
            best_value = float(validation_metrics["mean_mse"])
            best_state = copy.deepcopy(feedback_model.state_dict())
            best_epoch = epoch
        if epoch - best_epoch >= patience:
            break

    feedback_model.load_state_dict(best_state)
    return {
        "feedback_model": feedback_model,
        "train_loss_history": train_history,
        "validation_loss_history": validation_history,
        "fit_window": fit_window,
        "validation_window": validation_window,
        "final_train_window": final_train_window,
        "test_window": test_window,
    }


def _required_residual_series_length(
    *,
    tau_values,
    warmup_length: int,
    train_length: int,
    test_length: int,
    autoregressive_rollout_length: int | None,
) -> int:
    normalized_tau_values = _normalize_tau_values(tau_values)
    rollout_length = (
        test_length
        if autoregressive_rollout_length is None
        else int(autoregressive_rollout_length)
    )
    usable_length = warmup_length + train_length + test_length
    return max(
        usable_length + max(normalized_tau_values),
        warmup_length + train_length + rollout_length + 1,
    )


def _run_residual_feedback_multistep_study(
    *,
    inputs,
    target_series: np.ndarray,
    dataset_name: str,
    tau_values,
    context_mode: str,
    context_history: int,
    residual_alpha: float,
    autoregressive_horizon_threshold: float,
    autoregressive_rollout_length: int | None,
    warmup_length: int,
    train_length: int,
    test_length: int,
    validation_fraction: float,
    epochs: int,
    patience: int,
    feedback_hidden_dim: int,
    feedback_lr: float,
    feedback_steps_per_epoch: int,
    feedback_l2: float,
    seed: int | None,
    qrc_config: QRCConfig | None,
    device: str | None,
    dataset_config: dict[str, object] | None = None,
    training_config_extra: dict[str, object] | None = None,
    rollout_mode: str = "autoregressive",
) -> dict[str, object]:
    require_torch()
    normalized_tau_values = _normalize_tau_values(tau_values)
    if min(normalized_tau_values) <= 0:
        raise ValueError("tau_values must contain only positive future offsets")
    if residual_alpha < 0.0:
        raise ValueError("residual_alpha must be non-negative")

    input_array = np.asarray(inputs, dtype=np.float64)
    if input_array.ndim == 1:
        input_array = input_array[:, None]
    if input_array.ndim != 2:
        raise ValueError("inputs must be a 1D or 2D array")
    inferred_input_dim = int(input_array.shape[1])
    qrc_config = qrc_config or _qrc_config_for_input_dim(inferred_input_dim)
    if inferred_input_dim > len(qrc_config.input_pairs):
        raise ValueError(
            "input feature dimension exceeds configured input_pairs in qrc_config"
        )

    rollout_length = (
        test_length
        if autoregressive_rollout_length is None
        else int(autoregressive_rollout_length)
    )
    if rollout_length <= 0:
        raise ValueError("autoregressive_rollout_length must be positive")

    target_array = np.asarray(target_series, dtype=np.float64).reshape(-1)
    required_target_length = _required_residual_series_length(
        tau_values=normalized_tau_values,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        autoregressive_rollout_length=rollout_length,
    )
    usable_length = warmup_length + train_length + test_length
    if input_array.shape[0] < usable_length:
        raise ValueError(
            f"inputs are too short for the requested windows: need at least {usable_length}, "
            f"got {input_array.shape[0]}"
        )
    if target_array.shape[0] < required_target_length:
        raise ValueError(
            f"target_series is too short for the requested windows: need at least "
            f"{required_target_length}, got {target_array.shape[0]}"
        )

    input_window = input_array[:usable_length]
    target_matrix_np = _build_target_matrix(
        target_array,
        tau_values=normalized_tau_values,
        usable_length=usable_length,
        anchor_offset=0,
    )
    target_matrix = torch.tensor(target_matrix_np, dtype=torch.float64)
    fit_window, validation_window, final_train_window, test_window = _search_slices(
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
    )
    effective_validation = _validation_window(fit_window, validation_window)
    test_start_index = warmup_length + train_length
    rollout_targets = target_array[
        test_start_index + 1 : test_start_index + 1 + rollout_length
    ].astype(np.float64)

    u_seed = None if seed is None else seed + 311
    feedback_seed = None if seed is None else seed + 317
    u_res = sample_haar_unitary(qrc_config.n_qubits, seed=u_seed)
    initial_feedback = sample_initial_feedback(
        n_qubits=qrc_config.n_qubits,
        seed=feedback_seed,
    )
    reservoir = FixedQRCReservoir(u_res=u_res, config=qrc_config, device=device)
    fixed_states = reservoir.run_trajectory(
        inputs=input_window,
        initial_feedback=initial_feedback,
    )
    fixed_states_np = fixed_states.detach().cpu().numpy().astype(np.float64)

    baseline_validation_direct, _ = _evaluate_direct_multihorizon_numpy(
        trajectory=fixed_states_np,
        target_matrix=target_matrix_np,
        fit_window=fit_window,
        window=effective_validation,
        tau_values=normalized_tau_values,
    )
    baseline_test_direct, baseline_test_weights = _evaluate_direct_multihorizon_numpy(
        trajectory=fixed_states_np,
        target_matrix=target_matrix_np,
        fit_window=final_train_window,
        window=test_window,
        tau_values=normalized_tau_values,
    )
    baseline_one_step_weights = torch.tensor(
        baseline_test_weights[:, :1],
        dtype=torch.float64,
        device=reservoir.device,
    )
    if rollout_mode == "autoregressive":
        baseline_autoregressive = _run_autoregressive_baseline(
            reservoir=reservoir,
            inputs=input_window,
            target_series=rollout_targets,
            initial_feedback=initial_feedback,
            one_step_weights=baseline_one_step_weights,
            start_index=test_start_index,
            rollout_length=rollout_length,
            horizon_threshold=autoregressive_horizon_threshold,
        )
    elif rollout_mode == "teacher_forced_exogenous":
        baseline_autoregressive = _run_teacher_forced_baseline(
            reservoir=reservoir,
            inputs=input_window,
            target_series=rollout_targets,
            initial_feedback=initial_feedback,
            one_step_weights=baseline_one_step_weights,
            start_index=test_start_index,
            rollout_length=rollout_length,
            horizon_threshold=autoregressive_horizon_threshold,
        )
    else:
        raise ValueError(
            "rollout_mode must be either 'autoregressive' or 'teacher_forced_exogenous'"
        )

    context_spec = FeedbackContextSpec(mode=context_mode, history_length=context_history)
    residual_training = _train_residual_feedback_multistep(
        reservoir=reservoir,
        inputs=input_window,
        target_matrix=target_matrix.to(device=reservoir.device),
        tau_values=normalized_tau_values,
        context_spec=context_spec,
        initial_feedback=initial_feedback,
        residual_alpha=residual_alpha,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
        epochs=epochs,
        patience=patience,
        feedback_hidden_dim=feedback_hidden_dim,
        feedback_lr=feedback_lr,
        feedback_steps_per_epoch=feedback_steps_per_epoch,
        feedback_l2=feedback_l2,
    )
    residual_validation_direct, _ = _evaluate_direct_multihorizon_residual(
        reservoir=reservoir,
        inputs=input_window,
        feedback_model=residual_training["feedback_model"],
        context_spec=context_spec,
        initial_feedback=initial_feedback,
        residual_alpha=residual_alpha,
        target_matrix=target_matrix.to(device=reservoir.device),
        fit_window=fit_window,
        window=effective_validation,
        tau_values=normalized_tau_values,
    )
    residual_test_direct, residual_test_weights = _evaluate_direct_multihorizon_residual(
        reservoir=reservoir,
        inputs=input_window,
        feedback_model=residual_training["feedback_model"],
        context_spec=context_spec,
        initial_feedback=initial_feedback,
        residual_alpha=residual_alpha,
        target_matrix=target_matrix.to(device=reservoir.device),
        fit_window=final_train_window,
        window=test_window,
        tau_values=normalized_tau_values,
    )
    if rollout_mode == "autoregressive":
        residual_autoregressive = _run_autoregressive_residual_feedback(
            reservoir=reservoir,
            inputs=input_window,
            target_series=rollout_targets,
            feedback_model=residual_training["feedback_model"],
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            one_step_weights=residual_test_weights[:, :1],
            residual_alpha=residual_alpha,
            start_index=test_start_index,
            rollout_length=rollout_length,
            horizon_threshold=autoregressive_horizon_threshold,
        )
    else:
        residual_autoregressive = _run_teacher_forced_residual_feedback(
            reservoir=reservoir,
            inputs=input_window,
            target_series=rollout_targets,
            feedback_model=residual_training["feedback_model"],
            context_spec=context_spec,
            initial_feedback=initial_feedback,
            one_step_weights=residual_test_weights[:, :1],
            residual_alpha=residual_alpha,
            start_index=test_start_index,
            rollout_length=rollout_length,
            horizon_threshold=autoregressive_horizon_threshold,
        )

    baseline_linear = {
        "readout_type": "closed_form",
        "validation_direct": baseline_validation_direct,
        "test_direct": baseline_test_direct,
        "autoregressive": baseline_autoregressive,
    }
    residual_feedback = {
        "context_mode": context_spec.mode,
        "context_history": context_spec.history_length,
        "readout_type": "closed_form",
        "feedback_type": "residual",
        "residual_alpha": float(residual_alpha),
        "validation_direct": residual_validation_direct,
        "test_direct": residual_test_direct,
        "autoregressive": residual_autoregressive,
        "train_loss_history": [float(value) for value in residual_training["train_loss_history"]],
        "validation_loss_history": [
            float(value) for value in residual_training["validation_loss_history"]
        ],
    }
    residual_feedback["direct_mean_log_nmse_gain_vs_linear"] = (
        baseline_test_direct["mean_log_nmse"] - residual_test_direct["mean_log_nmse"]
    )
    residual_feedback["autoregressive_nmse_gain_vs_linear"] = (
        baseline_autoregressive["nmse"] - residual_autoregressive["nmse"]
    )
    residual_feedback["autoregressive_horizon_gain_vs_linear"] = int(
        residual_autoregressive["horizon"] - baseline_autoregressive["horizon"]
    )

    training_config = {
        "warmup_length": warmup_length,
        "train_length": train_length,
        "test_length": test_length,
        "validation_fraction": validation_fraction,
        "epochs": epochs,
        "patience": patience,
        "feedback_hidden_dim": feedback_hidden_dim,
        "feedback_lr": feedback_lr,
        "feedback_steps_per_epoch": feedback_steps_per_epoch,
        "feedback_l2": feedback_l2,
        "residual_alpha": float(residual_alpha),
        "autoregressive_rollout_length": rollout_length,
        "autoregressive_horizon_threshold": float(
            autoregressive_horizon_threshold
        ),
        "seed": seed,
    }
    if training_config_extra is not None:
        training_config.update(training_config_extra)

    metadata = {
        "dataset": dataset_name,
        "tau_values": [int(value) for value in normalized_tau_values],
        "context_spec": asdict(context_spec),
        "training_config": training_config,
        "qrc_config": {
            "n_qubits": qrc_config.n_qubits,
            "a_in": qrc_config.a_in,
            "a_fb": qrc_config.a_fb,
            "input_pairs": [list(pair) for pair in qrc_config.input_pairs],
            "feedback_pairs": [list(pair) for pair in qrc_config.feedback_pairs],
        },
    }
    if dataset_config is not None:
        metadata["dataset_config"] = dataset_config

    return {
        "baseline_linear": baseline_linear,
        "residual_feedback_closed_form": residual_feedback,
        "metadata": metadata,
    }


def run_mackey_glass_residual_feedback_multistep_study(
    *,
    tau_values,
    context_mode: str = "z_history",
    context_history: int = 2,
    residual_alpha: float = 0.1,
    autoregressive_horizon_threshold: float = 0.1,
    autoregressive_rollout_length: int | None = None,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    validation_fraction: float = 0.25,
    epochs: int = 30,
    patience: int = 8,
    feedback_hidden_dim: int = 32,
    feedback_lr: float = 1e-3,
    feedback_steps_per_epoch: int = 1,
    feedback_l2: float = 1e-3,
    mg_discard: int = 1000,
    seed: int | None = None,
    qrc_config: QRCConfig | None = None,
    device: str | None = None,
) -> dict[str, object]:
    required_length = _required_residual_series_length(
        tau_values=tau_values,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        autoregressive_rollout_length=autoregressive_rollout_length,
    )
    series = generate_normalized_mackey_glass(
        length=required_length,
        discard=mg_discard,
    )
    return _run_residual_feedback_multistep_study(
        inputs=series,
        target_series=series,
        dataset_name="mackey_glass",
        tau_values=tau_values,
        context_mode=context_mode,
        context_history=context_history,
        residual_alpha=residual_alpha,
        autoregressive_horizon_threshold=autoregressive_horizon_threshold,
        autoregressive_rollout_length=autoregressive_rollout_length,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
        epochs=epochs,
        patience=patience,
        feedback_hidden_dim=feedback_hidden_dim,
        feedback_lr=feedback_lr,
        feedback_steps_per_epoch=feedback_steps_per_epoch,
        feedback_l2=feedback_l2,
        seed=seed,
        qrc_config=qrc_config,
        device=device,
        dataset_config={"mg_discard": int(mg_discard)},
        training_config_extra={"mg_discard": int(mg_discard)},
        rollout_mode="autoregressive",
    )


def run_ising_residual_feedback_study(
    *,
    regime: str,
    tau_values,
    context_mode: str = "z_history",
    context_history: int = 4,
    residual_alpha: float = 0.1,
    autoregressive_horizon_threshold: float = 0.1,
    autoregressive_rollout_length: int | None = None,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    validation_fraction: float = 0.25,
    epochs: int = 30,
    patience: int = 8,
    feedback_hidden_dim: int = 32,
    feedback_lr: float = 1e-3,
    feedback_steps_per_epoch: int = 1,
    feedback_l2: float = 1e-3,
    ising_time_step: float = 0.05,
    ising_discard: int = 0,
    n_spins: int = 5,
    seed: int | None = None,
    qrc_config: QRCConfig | None = None,
    device: str | None = None,
) -> dict[str, object]:
    required_length = _required_residual_series_length(
        tau_values=tau_values,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        autoregressive_rollout_length=autoregressive_rollout_length,
    )
    normalized_regime = paper_quantum_ising_regime(regime)
    series = generate_normalized_quantum_ising_series(
        length=required_length,
        transverse_field=normalized_regime.transverse_field,
        longitudinal_field=normalized_regime.longitudinal_field,
        time_step=ising_time_step,
        n_spins=n_spins,
        discard=ising_discard,
    )
    return _run_residual_feedback_multistep_study(
        inputs=series,
        target_series=series,
        dataset_name=f"ising_{normalized_regime.name}",
        tau_values=tau_values,
        context_mode=context_mode,
        context_history=context_history,
        residual_alpha=residual_alpha,
        autoregressive_horizon_threshold=autoregressive_horizon_threshold,
        autoregressive_rollout_length=autoregressive_rollout_length,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
        epochs=epochs,
        patience=patience,
        feedback_hidden_dim=feedback_hidden_dim,
        feedback_lr=feedback_lr,
        feedback_steps_per_epoch=feedback_steps_per_epoch,
        feedback_l2=feedback_l2,
        seed=seed,
        qrc_config=qrc_config,
        device=device,
        dataset_config={
            "regime": normalized_regime.name,
            "transverse_field": float(normalized_regime.transverse_field),
            "longitudinal_field": float(normalized_regime.longitudinal_field),
            "ising_time_step": float(ising_time_step),
            "ising_discard": int(ising_discard),
            "n_spins": int(n_spins),
        },
        training_config_extra={
            "ising_time_step": float(ising_time_step),
            "ising_discard": int(ising_discard),
            "n_spins": int(n_spins),
        },
        rollout_mode="autoregressive",
    )


def run_steel_residual_feedback_study(
    *,
    tau_values,
    context_mode: str = "z_history",
    context_history: int = 4,
    residual_alpha: float = 0.1,
    autoregressive_horizon_threshold: float = 0.1,
    autoregressive_rollout_length: int | None = None,
    warmup_length: int = 50,
    train_length: int = 200,
    test_length: int = 200,
    validation_fraction: float = 0.25,
    epochs: int = 30,
    patience: int = 8,
    feedback_hidden_dim: int = 32,
    feedback_lr: float = 1e-3,
    feedback_steps_per_epoch: int = 1,
    feedback_l2: float = 1e-3,
    steel_cache_dir: str | None = None,
    steel_archive_url: str | None = None,
    steel_start_index: int = 0,
    seed: int | None = None,
    qrc_config: QRCConfig | None = None,
    device: str | None = None,
) -> dict[str, object]:
    normalized_tau_values = _normalize_tau_values(tau_values)
    rollout_length = (
        test_length
        if autoregressive_rollout_length is None
        else int(autoregressive_rollout_length)
    )
    usable_length = warmup_length + train_length + test_length
    target_horizon = max(
        max(normalized_tau_values),
        rollout_length - test_length + 1,
    )
    inputs, target_series = load_normalized_steel_forecasting_window(
        usable_length=usable_length,
        target_horizon=target_horizon,
        fit_length=warmup_length + train_length,
        start_index=steel_start_index,
        cache_dir=steel_cache_dir,
        archive_url=(
            steel_archive_url
            or "https://archive.ics.uci.edu/static/public/851/steel%2Bindustry%2Benergy%2Bconsumption.zip"
        ),
    )
    return _run_residual_feedback_multistep_study(
        inputs=inputs,
        target_series=target_series,
        dataset_name="steel",
        tau_values=normalized_tau_values,
        context_mode=context_mode,
        context_history=context_history,
        residual_alpha=residual_alpha,
        autoregressive_horizon_threshold=autoregressive_horizon_threshold,
        autoregressive_rollout_length=rollout_length,
        warmup_length=warmup_length,
        train_length=train_length,
        test_length=test_length,
        validation_fraction=validation_fraction,
        epochs=epochs,
        patience=patience,
        feedback_hidden_dim=feedback_hidden_dim,
        feedback_lr=feedback_lr,
        feedback_steps_per_epoch=feedback_steps_per_epoch,
        feedback_l2=feedback_l2,
        seed=seed,
        qrc_config=qrc_config,
        device=device,
        dataset_config={
            "target_column": "Usage_kWh",
            "feature_columns": [
                "Lagging_Current_Reactive.Power_kVarh",
                "Leading_Current_Reactive_Power_kVarh",
                "CO2(tCO2)",
                "Lagging_Current_Power_Factor",
            ],
            "steel_start_index": int(steel_start_index),
        },
        training_config_extra={
            "steel_start_index": int(steel_start_index),
            "steel_cache_dir": steel_cache_dir,
            "steel_archive_url": steel_archive_url,
        },
        rollout_mode="teacher_forced_exogenous",
    )
