"""Training helpers for QEC feedback correction in QRC."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from qrc_innovations.hybrid_experiments import (
    _apply_residual_feedback,
    _fit_torch_readout_matrix,
    _predict_torch_readout_matrix,
)
from qrc_innovations.hybrid_models import FeedbackContextSpec, build_feedback_context
from qrc_innovations.torch_qrc import FixedQRCReservoir

from qrc_sci_residual.models import PerQubitAlpha, make_feedback_model


def _apply_alpha(
    z_t: torch.Tensor,
    delta_t: torch.Tensor,
    *,
    alpha_module: PerQubitAlpha | None,
    residual_alpha: float,
) -> torch.Tensor:
    if alpha_module is None:
        return _apply_residual_feedback(z_t, delta_t, residual_alpha=residual_alpha)
    scaled = alpha_module(delta_t)
    return torch.clamp(z_t + scaled, min=-1.0, max=1.0)


def _rollout_closed_loop(
    *,
    reservoir: FixedQRCReservoir,
    inputs: torch.Tensor,
    feedback_model: nn.Module,
    context_spec: FeedbackContextSpec,
    initial_feedback: torch.Tensor,
    residual_alpha: float,
    alpha_module: PerQubitAlpha | None,
    input_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Teacher-forced (on inputs) residual-feedback rollout across the full series.

    Returns (states, deltas, z_history, u_history) — last two lists are
    kept so downstream code can continue unrolling from any anchor.
    """
    feedback_prev = initial_feedback.reshape(-1)
    z_history: list[torch.Tensor] = []
    u_history: list[torch.Tensor] = []
    states = []
    deltas = []
    for t in range(inputs.shape[0]):
        u_t = inputs[t].reshape(-1)
        z_t = reservoir.forward_step(input_vector=u_t, feedback_vector=feedback_prev)
        z_history.append(z_t)
        u_history.append(u_t)
        ctx = build_feedback_context(
            z_history,
            u_history,
            spec=context_spec,
            n_qubits=reservoir.n_qubits,
            input_dim=input_dim,
            device=reservoir.device,
        )
        delta_t = feedback_model(ctx)
        states.append(z_t)
        deltas.append(delta_t)
        feedback_prev = _apply_alpha(
            z_t,
            delta_t,
            alpha_module=alpha_module,
            residual_alpha=residual_alpha,
        )
    return (
        torch.stack(states, dim=0),
        torch.stack(deltas, dim=0),
        z_history,
        u_history,
    )


def _direct_multihorizon_nmse(
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    tau_values: Sequence[int],
    floor: float = 1e-12,
) -> dict[str, object]:
    per_tau_nmse = []
    per_tau_mse = []
    for idx, tau in enumerate(tau_values):
        pred = predictions[:, idx]
        true = targets[:, idx]
        mse = float(np.mean((pred - true) ** 2))
        denom = float(np.mean(true**2))
        nmse = mse / max(denom, floor)
        per_tau_nmse.append(nmse)
        per_tau_mse.append(mse)
    per_tau_nmse_arr = np.asarray(per_tau_nmse, dtype=np.float64)
    return {
        "tau_f": list(int(t) for t in tau_values),
        "nmse": per_tau_nmse,
        "mse": per_tau_mse,
        "mean_nmse": float(per_tau_nmse_arr.mean()),
        "mean_log_nmse": float(
            np.mean(np.log10(np.maximum(per_tau_nmse_arr, floor)))
        ),
    }


@dataclass
class FeedbackTrainingResult:
    feedback_model: nn.Module
    alpha_module: PerQubitAlpha | None
    train_loss_history: list[float]
    validation_score_history: list[float]
    best_epoch: int


def train_residual_onestep_baseline(
    *,
    reservoir: FixedQRCReservoir,
    inputs: np.ndarray,
    target_series: np.ndarray,
    context_spec: FeedbackContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    fit_window: slice,
    validation_window: slice,
    tau_values: Sequence[int],
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    feedback_hidden_dim: int,
    feedback_l2_on_deltas: float,
    grad_clip: float | None,
    early_stop_metric: str = "mean_log_nmse",
    seed: int | None = None,
) -> FeedbackTrainingResult:
    """Strong baseline: same MLP architecture, but only trained with the
    teacher-forced multi-horizon direct prediction loss (no K-step unroll).

    This is the existing `qrc_innovations` approach — our main comparison
    target.
    """
    if seed is not None:
        torch.manual_seed(int(seed))
    device = reservoir.device

    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    input_dim = int(input_matrix.shape[1])
    target_tensor = torch.as_tensor(target_series, dtype=torch.float64, device=device)

    feedback_model = make_feedback_model(
        context_spec=context_spec,
        n_qubits=reservoir.n_qubits,
        input_dim=input_dim,
        hidden_dim=feedback_hidden_dim,
        device=str(device),
    )

    params = list(feedback_model.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    init_feedback_tensor = torch.as_tensor(
        initial_feedback, dtype=torch.float64, device=device
    )

    tau_values_tuple = tuple(int(t) for t in tau_values)
    best_state = copy.deepcopy(feedback_model.state_dict())
    best_value = float("inf")
    best_epoch = -1
    train_loss_history: list[float] = []
    val_score_history: list[float] = []

    for epoch in range(epochs):
        feedback_model.train()
        optimizer.zero_grad()
        states, deltas, _, _ = _rollout_closed_loop(
            reservoir=reservoir,
            inputs=input_matrix,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback_tensor,
            residual_alpha=residual_alpha,
            alpha_module=None,
            input_dim=input_dim,
        )
        target_matrix = torch.stack(
            [target_tensor[tau : tau + states.shape[0]] for tau in tau_values_tuple],
            dim=1,
        )
        fit_states = states[fit_window]
        fit_targets = target_matrix[fit_window]
        readout_weights = _fit_torch_readout_matrix(fit_states, fit_targets)
        preds = _predict_torch_readout_matrix(fit_states, readout_weights)
        prediction_loss = torch.mean((preds - fit_targets) ** 2)
        delta_penalty = deltas[fit_window].pow(2).mean()
        total_loss = prediction_loss + feedback_l2_on_deltas * delta_penalty
        total_loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        train_loss_history.append(float(total_loss.detach().cpu().item()))

        feedback_model.eval()
        with torch.no_grad():
            val_states, _, _, _ = _rollout_closed_loop(
                reservoir=reservoir,
                inputs=input_matrix,
                feedback_model=feedback_model,
                context_spec=context_spec,
                initial_feedback=init_feedback_tensor,
                residual_alpha=residual_alpha,
                alpha_module=None,
                input_dim=input_dim,
            )
            val_readout = _fit_torch_readout_matrix(
                val_states[fit_window], target_matrix[fit_window]
            )
            val_preds = _predict_torch_readout_matrix(
                val_states[validation_window], val_readout
            )
            val_metrics = _direct_multihorizon_nmse(
                val_preds.detach().cpu().numpy(),
                target_matrix[validation_window].detach().cpu().numpy(),
                tau_values=tau_values_tuple,
            )
        val_score = float(val_metrics.get(early_stop_metric, val_metrics["mean_nmse"]))
        val_score_history.append(val_score)

        improved = np.isfinite(val_score) and val_score < best_value - 1e-9
        if improved:
            best_value = val_score
            best_state = copy.deepcopy(feedback_model.state_dict())
            best_epoch = epoch
        if (epoch - best_epoch) >= patience and best_epoch >= 0:
            break

    feedback_model.load_state_dict(best_state)
    return FeedbackTrainingResult(
        feedback_model=feedback_model,
        alpha_module=None,
        train_loss_history=train_loss_history,
        validation_score_history=val_score_history,
        best_epoch=max(best_epoch, 0),
    )
