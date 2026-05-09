"""Episode-based fixed-length curve forecasting.

Each curve is treated as an independent episode. Reservoir feedback and ESN
state are reset at the start of each episode, and targets never cross episode
boundaries.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from qrc_innovations.esn import (
    ESNConfig,
    fit_ridge_readout_matrix,
    predict_esn_readout_matrix,
    run_esn_trajectory,
    sample_esn_weights,
)
from qrc_innovations.hybrid_experiments import (
    _fit_torch_readout_matrix,
    _predict_torch_readout_matrix,
)
from qrc_innovations.hybrid_models import FeedbackContextSpec, build_feedback_context
from qrc_innovations.torch_qrc import FixedQRCReservoir

from qrc_sci_residual.config import ExperimentConfig
from qrc_sci_residual.data import (
    load_ecg200_beatcurves,
    load_ecg5000_beatcurves,
    load_power_demand_daycurves,
)
from qrc_sci_residual.esn_baseline import ESNBaselineResult
from qrc_sci_residual.gms_rfc import (
    GatedFeedbackMLP,
    MultiScaleContextSpec,
    _apply_gated,
    build_multiscale_context,
)
from qrc_sci_residual.models import make_feedback_model
from qrc_sci_residual.training import (
    FeedbackTrainingResult,
    _apply_alpha,
    _direct_multihorizon_nmse,
)


@dataclass(frozen=True)
class DaycurveWindows:
    fit_indices: np.ndarray
    validation_indices: np.ndarray
    final_train_indices: np.ndarray


def _episode_windows(n_train: int, validation_fraction: float) -> DaycurveWindows:
    n_val = int(round(float(n_train) * float(validation_fraction)))
    n_val = min(max(n_val, 1), n_train - 1)
    split = n_train - n_val
    return DaycurveWindows(
        fit_indices=np.arange(0, split, dtype=np.int64),
        validation_indices=np.arange(split, n_train, dtype=np.int64),
        final_train_indices=np.arange(0, n_train, dtype=np.int64),
    )


def _anchor_indices(day_length: int, tau_values: Sequence[int]) -> np.ndarray:
    max_tau = max(int(tau) for tau in tau_values)
    stop = int(day_length) - max_tau
    if stop <= 0:
        raise ValueError(
            f"day_length={day_length} is too short for max tau={max_tau}"
        )
    return np.arange(stop, dtype=np.int64)


def _targets_for(
    curves: np.ndarray,
    *,
    episode_indices: np.ndarray,
    anchors: np.ndarray,
    tau_values: Sequence[int],
) -> np.ndarray:
    episode_curves = curves[episode_indices]
    columns = [
        episode_curves[:, anchors + int(tau)].reshape(-1)
        for tau in tau_values
    ]
    return np.column_stack(columns).astype(np.float64)


def _states_for(
    states: torch.Tensor,
    *,
    episode_indices: np.ndarray,
    anchors: np.ndarray,
) -> torch.Tensor:
    index = torch.as_tensor(
        episode_indices,
        dtype=torch.long,
        device=states.device,
    )
    selected = states.index_select(0, index)[:, anchors, :]
    return selected.reshape(-1, states.shape[-1])


def _deltas_for(
    deltas: torch.Tensor,
    *,
    episode_indices: np.ndarray,
    anchors: np.ndarray,
) -> torch.Tensor:
    index = torch.as_tensor(
        episode_indices,
        dtype=torch.long,
        device=deltas.device,
    )
    selected = deltas.index_select(0, index)[:, anchors, :]
    return selected.reshape(-1, deltas.shape[-1])


def _target_tensor(
    curves: np.ndarray,
    *,
    episode_indices: np.ndarray,
    anchors: np.ndarray,
    tau_values: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    return torch.as_tensor(
        _targets_for(
            curves,
            episode_indices=episode_indices,
            anchors=anchors,
            tau_values=tau_values,
        ),
        dtype=torch.float64,
        device=device,
    )


def _rollout_plain_episodes(
    *,
    reservoir: FixedQRCReservoir,
    curves: np.ndarray,
    initial_feedback: torch.Tensor,
) -> torch.Tensor:
    curve_tensor = torch.as_tensor(curves, dtype=torch.float64, device=reservoir.device)
    all_states: list[torch.Tensor] = []
    for day in range(curve_tensor.shape[0]):
        feedback_prev = initial_feedback.reshape(-1)
        states: list[torch.Tensor] = []
        for t in range(curve_tensor.shape[1]):
            z_t = reservoir.forward_step(
                input_vector=curve_tensor[day, t].reshape(1),
                feedback_vector=feedback_prev,
            )
            states.append(z_t)
            feedback_prev = z_t
        all_states.append(torch.stack(states, dim=0))
    return torch.stack(all_states, dim=0)


def _rollout_residual_episodes(
    *,
    reservoir: FixedQRCReservoir,
    curves: np.ndarray,
    feedback_model: nn.Module,
    context_spec: FeedbackContextSpec,
    initial_feedback: torch.Tensor,
    residual_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    curve_tensor = torch.as_tensor(curves, dtype=torch.float64, device=reservoir.device)
    all_states: list[torch.Tensor] = []
    all_deltas: list[torch.Tensor] = []
    for day in range(curve_tensor.shape[0]):
        feedback_prev = initial_feedback.reshape(-1)
        z_history: list[torch.Tensor] = []
        u_history: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        for t in range(curve_tensor.shape[1]):
            u_t = curve_tensor[day, t].reshape(1)
            z_t = reservoir.forward_step(
                input_vector=u_t,
                feedback_vector=feedback_prev,
            )
            z_history.append(z_t)
            u_history.append(u_t)
            ctx = build_feedback_context(
                z_history,
                u_history,
                spec=context_spec,
                n_qubits=reservoir.n_qubits,
                input_dim=1,
                device=reservoir.device,
            )
            delta_t = feedback_model(ctx)
            states.append(z_t)
            deltas.append(delta_t)
            feedback_prev = _apply_alpha(
                z_t,
                delta_t,
                alpha_module=None,
                residual_alpha=residual_alpha,
            )
        all_states.append(torch.stack(states, dim=0))
        all_deltas.append(torch.stack(deltas, dim=0))
    return torch.stack(all_states, dim=0), torch.stack(all_deltas, dim=0)


def _rollout_gms_episodes(
    *,
    reservoir: FixedQRCReservoir,
    curves: np.ndarray,
    feedback_model: GatedFeedbackMLP,
    context_spec: MultiScaleContextSpec,
    initial_feedback: torch.Tensor,
    residual_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    curve_tensor = torch.as_tensor(curves, dtype=torch.float64, device=reservoir.device)
    all_states: list[torch.Tensor] = []
    all_deltas: list[torch.Tensor] = []
    all_gates: list[torch.Tensor] = []
    for day in range(curve_tensor.shape[0]):
        feedback_prev = initial_feedback.reshape(-1)
        z_history: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        deltas: list[torch.Tensor] = []
        gates: list[torch.Tensor] = []
        for t in range(curve_tensor.shape[1]):
            u_t = curve_tensor[day, t].reshape(1)
            z_t = reservoir.forward_step(
                input_vector=u_t,
                feedback_vector=feedback_prev,
            )
            z_history.append(z_t)
            ctx = build_multiscale_context(
                z_history,
                spec=context_spec,
                n_qubits=reservoir.n_qubits,
                device=reservoir.device,
            )
            delta_t, gate_t = feedback_model(ctx)
            states.append(z_t)
            deltas.append(delta_t)
            gates.append(gate_t)
            feedback_prev = _apply_gated(
                z_t,
                delta_t,
                gate_t,
                alpha=residual_alpha,
            )
        all_states.append(torch.stack(states, dim=0))
        all_deltas.append(torch.stack(deltas, dim=0))
        all_gates.append(torch.stack(gates, dim=0))
    return (
        torch.stack(all_states, dim=0),
        torch.stack(all_deltas, dim=0),
        torch.stack(all_gates, dim=0),
    )


def _evaluate_from_states(
    *,
    train_states: torch.Tensor,
    test_states: torch.Tensor,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    train_indices: np.ndarray,
    tau_values: Sequence[int],
) -> dict[str, object]:
    anchors = _anchor_indices(train_curves.shape[1], tau_values)
    fit_states = _states_for(
        train_states,
        episode_indices=train_indices,
        anchors=anchors,
    )
    fit_targets = _target_tensor(
        train_curves,
        episode_indices=train_indices,
        anchors=anchors,
        tau_values=tau_values,
        device=train_states.device,
    )
    readout = _fit_torch_readout_matrix(fit_states, fit_targets)

    test_indices = np.arange(test_curves.shape[0], dtype=np.int64)
    test_state_rows = _states_for(
        test_states,
        episode_indices=test_indices,
        anchors=anchors,
    )
    test_targets = _targets_for(
        test_curves,
        episode_indices=test_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    preds = _predict_torch_readout_matrix(test_state_rows, readout)
    return _direct_multihorizon_nmse(
        preds.detach().cpu().numpy(),
        test_targets,
        tau_values=tau_values,
    )


def evaluate_daycurve_baseline(
    *,
    reservoir: FixedQRCReservoir,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    initial_feedback: np.ndarray,
    train_indices: np.ndarray,
    tau_values: Sequence[int],
) -> dict[str, object]:
    init_feedback = torch.as_tensor(
        initial_feedback,
        dtype=torch.float64,
        device=reservoir.device,
    )
    with torch.no_grad():
        train_states = _rollout_plain_episodes(
            reservoir=reservoir,
            curves=train_curves,
            initial_feedback=init_feedback,
        )
        test_states = _rollout_plain_episodes(
            reservoir=reservoir,
            curves=test_curves,
            initial_feedback=init_feedback,
        )
        return _evaluate_from_states(
            train_states=train_states,
            test_states=test_states,
            train_curves=train_curves,
            test_curves=test_curves,
            train_indices=train_indices,
            tau_values=tau_values,
        )


def train_daycurve_residual(
    *,
    reservoir: FixedQRCReservoir,
    train_curves: np.ndarray,
    context_spec: FeedbackContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    windows: DaycurveWindows,
    tau_values: Sequence[int],
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    feedback_hidden_dim: int,
    feedback_l2_on_deltas: float,
    grad_clip: float | None,
    early_stop_metric: str,
    seed: int | None,
) -> FeedbackTrainingResult:
    if seed is not None:
        torch.manual_seed(int(seed))
    device = reservoir.device
    anchors = _anchor_indices(train_curves.shape[1], tau_values)
    feedback_model = make_feedback_model(
        context_spec=context_spec,
        n_qubits=reservoir.n_qubits,
        input_dim=1,
        hidden_dim=feedback_hidden_dim,
        device=str(device),
    )
    params = list(feedback_model.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    init_feedback = torch.as_tensor(initial_feedback, dtype=torch.float64, device=device)

    best_state = copy.deepcopy(feedback_model.state_dict())
    best_value = float("inf")
    best_epoch = -1
    train_loss_history: list[float] = []
    val_score_history: list[float] = []

    fit_targets = _target_tensor(
        train_curves,
        episode_indices=windows.fit_indices,
        anchors=anchors,
        tau_values=tau_values,
        device=device,
    )
    val_targets_np = _targets_for(
        train_curves,
        episode_indices=windows.validation_indices,
        anchors=anchors,
        tau_values=tau_values,
    )

    for epoch in range(epochs):
        feedback_model.train()
        optimizer.zero_grad()
        states, deltas = _rollout_residual_episodes(
            reservoir=reservoir,
            curves=train_curves,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback,
            residual_alpha=residual_alpha,
        )
        fit_states = _states_for(
            states,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        readout = _fit_torch_readout_matrix(fit_states, fit_targets)
        preds = _predict_torch_readout_matrix(fit_states, readout)
        prediction_loss = torch.mean((preds - fit_targets) ** 2)
        fit_deltas = _deltas_for(
            deltas,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        total_loss = prediction_loss + feedback_l2_on_deltas * fit_deltas.pow(2).mean()
        total_loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        train_loss_history.append(float(total_loss.detach().cpu().item()))

        feedback_model.eval()
        with torch.no_grad():
            val_states, _ = _rollout_residual_episodes(
                reservoir=reservoir,
                curves=train_curves,
                feedback_model=feedback_model,
                context_spec=context_spec,
                initial_feedback=init_feedback,
                residual_alpha=residual_alpha,
            )
            val_fit_states = _states_for(
                val_states,
                episode_indices=windows.fit_indices,
                anchors=anchors,
            )
            val_readout = _fit_torch_readout_matrix(val_fit_states, fit_targets)
            val_state_rows = _states_for(
                val_states,
                episode_indices=windows.validation_indices,
                anchors=anchors,
            )
            val_preds = _predict_torch_readout_matrix(val_state_rows, val_readout)
            val_metrics = _direct_multihorizon_nmse(
                val_preds.detach().cpu().numpy(),
                val_targets_np,
                tau_values=tau_values,
            )
        val_score = float(val_metrics.get(early_stop_metric, val_metrics["mean_nmse"]))
        val_score_history.append(val_score)

        improved = np.isfinite(val_score) and val_score < best_value - 1e-9
        if improved:
            best_value = val_score
            best_state = copy.deepcopy(feedback_model.state_dict())
            best_epoch = epoch
        if best_epoch >= 0 and (epoch - best_epoch) >= patience:
            break

    feedback_model.load_state_dict(best_state)
    return FeedbackTrainingResult(
        feedback_model=feedback_model,
        alpha_module=None,
        train_loss_history=train_loss_history,
        validation_score_history=val_score_history,
        best_epoch=max(best_epoch, 0),
    )


def evaluate_daycurve_residual(
    *,
    reservoir: FixedQRCReservoir,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    feedback_model: nn.Module,
    context_spec: FeedbackContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    train_indices: np.ndarray,
    tau_values: Sequence[int],
) -> dict[str, object]:
    init_feedback = torch.as_tensor(
        initial_feedback,
        dtype=torch.float64,
        device=reservoir.device,
    )
    with torch.no_grad():
        feedback_model.eval()
        train_states, _ = _rollout_residual_episodes(
            reservoir=reservoir,
            curves=train_curves,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback,
            residual_alpha=residual_alpha,
        )
        test_states, _ = _rollout_residual_episodes(
            reservoir=reservoir,
            curves=test_curves,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback,
            residual_alpha=residual_alpha,
        )
        return _evaluate_from_states(
            train_states=train_states,
            test_states=test_states,
            train_curves=train_curves,
            test_curves=test_curves,
            train_indices=train_indices,
            tau_values=tau_values,
        )


def train_daycurve_gms(
    *,
    reservoir: FixedQRCReservoir,
    train_curves: np.ndarray,
    context_spec: MultiScaleContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    windows: DaycurveWindows,
    tau_values: Sequence[int],
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    feedback_hidden_dim: int,
    feedback_l2_on_deltas: float,
    gate_l1_penalty: float,
    grad_clip: float | None,
    early_stop_metric: str,
    seed: int | None,
) -> FeedbackTrainingResult:
    if seed is not None:
        torch.manual_seed(int(seed))
    device = reservoir.device
    anchors = _anchor_indices(train_curves.shape[1], tau_values)
    feedback_model = GatedFeedbackMLP(
        input_dim=context_spec.feature_dim(n_qubits=reservoir.n_qubits),
        n_qubits=reservoir.n_qubits,
        hidden_dim=feedback_hidden_dim,
    ).to(dtype=torch.float64, device=device)
    params = list(feedback_model.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    init_feedback = torch.as_tensor(initial_feedback, dtype=torch.float64, device=device)

    best_state = copy.deepcopy(feedback_model.state_dict())
    best_value = float("inf")
    best_epoch = -1
    train_loss_history: list[float] = []
    val_score_history: list[float] = []

    fit_targets = _target_tensor(
        train_curves,
        episode_indices=windows.fit_indices,
        anchors=anchors,
        tau_values=tau_values,
        device=device,
    )
    val_targets_np = _targets_for(
        train_curves,
        episode_indices=windows.validation_indices,
        anchors=anchors,
        tau_values=tau_values,
    )

    for epoch in range(epochs):
        feedback_model.train()
        optimizer.zero_grad()
        states, deltas, gates = _rollout_gms_episodes(
            reservoir=reservoir,
            curves=train_curves,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback,
            residual_alpha=residual_alpha,
        )
        fit_states = _states_for(
            states,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        readout = _fit_torch_readout_matrix(fit_states, fit_targets)
        preds = _predict_torch_readout_matrix(fit_states, readout)
        prediction_loss = torch.mean((preds - fit_targets) ** 2)
        fit_deltas = _deltas_for(
            deltas,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        fit_gates = _deltas_for(
            gates,
            episode_indices=windows.fit_indices,
            anchors=anchors,
        )
        total_loss = prediction_loss + feedback_l2_on_deltas * fit_deltas.pow(2).mean()
        if gate_l1_penalty:
            total_loss = total_loss + float(gate_l1_penalty) * fit_gates.abs().mean()
        total_loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        train_loss_history.append(float(total_loss.detach().cpu().item()))

        feedback_model.eval()
        with torch.no_grad():
            val_states, _, _ = _rollout_gms_episodes(
                reservoir=reservoir,
                curves=train_curves,
                feedback_model=feedback_model,
                context_spec=context_spec,
                initial_feedback=init_feedback,
                residual_alpha=residual_alpha,
            )
            val_fit_states = _states_for(
                val_states,
                episode_indices=windows.fit_indices,
                anchors=anchors,
            )
            val_readout = _fit_torch_readout_matrix(val_fit_states, fit_targets)
            val_state_rows = _states_for(
                val_states,
                episode_indices=windows.validation_indices,
                anchors=anchors,
            )
            val_preds = _predict_torch_readout_matrix(val_state_rows, val_readout)
            val_metrics = _direct_multihorizon_nmse(
                val_preds.detach().cpu().numpy(),
                val_targets_np,
                tau_values=tau_values,
            )
        val_score = float(val_metrics.get(early_stop_metric, val_metrics["mean_nmse"]))
        val_score_history.append(val_score)

        improved = np.isfinite(val_score) and val_score < best_value - 1e-9
        if improved:
            best_value = val_score
            best_state = copy.deepcopy(feedback_model.state_dict())
            best_epoch = epoch
        if best_epoch >= 0 and (epoch - best_epoch) >= patience:
            break

    feedback_model.load_state_dict(best_state)
    return FeedbackTrainingResult(
        feedback_model=feedback_model,
        alpha_module=None,
        train_loss_history=train_loss_history,
        validation_score_history=val_score_history,
        best_epoch=max(best_epoch, 0),
    )


def evaluate_daycurve_gms(
    *,
    reservoir: FixedQRCReservoir,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    feedback_model: GatedFeedbackMLP,
    context_spec: MultiScaleContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    train_indices: np.ndarray,
    tau_values: Sequence[int],
) -> dict[str, object]:
    init_feedback = torch.as_tensor(
        initial_feedback,
        dtype=torch.float64,
        device=reservoir.device,
    )
    with torch.no_grad():
        feedback_model.eval()
        train_states, _, _ = _rollout_gms_episodes(
            reservoir=reservoir,
            curves=train_curves,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback,
            residual_alpha=residual_alpha,
        )
        test_states, _, _ = _rollout_gms_episodes(
            reservoir=reservoir,
            curves=test_curves,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback,
            residual_alpha=residual_alpha,
        )
        return _evaluate_from_states(
            train_states=train_states,
            test_states=test_states,
            train_curves=train_curves,
            test_curves=test_curves,
            train_indices=train_indices,
            tau_values=tau_values,
        )


def _rollout_esn_episodes(
    curves: np.ndarray,
    *,
    weights,
    config: ESNConfig,
) -> np.ndarray:
    return np.stack(
        [
            run_esn_trajectory(
                inputs=curve[:, None],
                weights=weights,
                config=config,
            )
            for curve in curves
        ],
        axis=0,
    )


def _states_for_np(
    states: np.ndarray,
    *,
    episode_indices: np.ndarray,
    anchors: np.ndarray,
) -> np.ndarray:
    return states[episode_indices][:, anchors, :].reshape(-1, states.shape[-1])


def evaluate_daycurve_esn(
    *,
    train_curves: np.ndarray,
    test_curves: np.ndarray,
    n_nodes: int,
    windows: DaycurveWindows,
    tau_values: Sequence[int],
    spectral_radii: Sequence[float],
    learning_rates: Sequence[float],
    ridge_beta: float,
    seed: int | None,
) -> ESNBaselineResult:
    anchors = _anchor_indices(train_curves.shape[1], tau_values)
    weights = sample_esn_weights(n_nodes=int(n_nodes), input_dim=1, seed=seed)
    fit_targets = _targets_for(
        train_curves,
        episode_indices=windows.fit_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    val_targets = _targets_for(
        train_curves,
        episode_indices=windows.validation_indices,
        anchors=anchors,
        tau_values=tau_values,
    )

    best: dict[str, object] | None = None
    for spectral_radius in spectral_radii:
        for learning_rate in learning_rates:
            cfg = ESNConfig(
                n_nodes=int(n_nodes),
                spectral_radius=float(spectral_radius),
                learning_rate=float(learning_rate),
                ridge_beta=float(ridge_beta),
            )
            states = _rollout_esn_episodes(train_curves, weights=weights, config=cfg)
            readout = fit_ridge_readout_matrix(
                _states_for_np(
                    states,
                    episode_indices=windows.fit_indices,
                    anchors=anchors,
                ),
                fit_targets,
                beta=float(ridge_beta),
            )
            val_preds = predict_esn_readout_matrix(
                _states_for_np(
                    states,
                    episode_indices=windows.validation_indices,
                    anchors=anchors,
                ),
                readout,
            )
            val_metrics = _direct_multihorizon_nmse(
                val_preds,
                val_targets,
                tau_values=tau_values,
            )
            score = float(val_metrics["mean_nmse"])
            if best is None or score < float(best["score"]):
                best = {
                    "score": score,
                    "config": cfg,
                    "spectral_radius": float(spectral_radius),
                    "learning_rate": float(learning_rate),
                }

    if best is None:
        raise RuntimeError("No ESN candidates evaluated")

    best_config = best["config"]
    assert isinstance(best_config, ESNConfig)
    train_states = _rollout_esn_episodes(train_curves, weights=weights, config=best_config)
    test_states = _rollout_esn_episodes(test_curves, weights=weights, config=best_config)
    final_targets = _targets_for(
        train_curves,
        episode_indices=windows.final_train_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    readout = fit_ridge_readout_matrix(
        _states_for_np(
            train_states,
            episode_indices=windows.final_train_indices,
            anchors=anchors,
        ),
        final_targets,
        beta=float(ridge_beta),
    )
    test_indices = np.arange(test_curves.shape[0], dtype=np.int64)
    test_targets = _targets_for(
        test_curves,
        episode_indices=test_indices,
        anchors=anchors,
        tau_values=tau_values,
    )
    test_preds = predict_esn_readout_matrix(
        _states_for_np(test_states, episode_indices=test_indices, anchors=anchors),
        readout,
    )
    return ESNBaselineResult(
        test_metrics=_direct_multihorizon_nmse(
            test_preds,
            test_targets,
            tau_values=tau_values,
        ),
        validation_score=float(best["score"]),
        selected_spectral_radius=float(best["spectral_radius"]),
        selected_learning_rate=float(best["learning_rate"]),
    )


def load_daycurve_problem(
    config: ExperimentConfig,
    *,
    dataset: str = "power_demand_daycurve",
) -> tuple[np.ndarray, np.ndarray, DaycurveWindows]:
    if dataset == "power_demand_daycurve":
        train_curves, test_curves = load_power_demand_daycurves(config=config)
    elif dataset == "ecg200_beatcurve":
        train_curves, test_curves = load_ecg200_beatcurves(config=config)
    elif dataset == "ecg5000_beatcurve":
        train_curves, test_curves = load_ecg5000_beatcurves(config=config)
    else:
        raise ValueError(f"Unknown curve dataset: {dataset}")
    return (
        train_curves,
        test_curves,
        _episode_windows(train_curves.shape[0], config.validation_fraction),
    )
