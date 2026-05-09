"""GMS-RFC: Gated Multi-Scale Residual Feedback Correction.

Two improvements on top of residual_onestep:

A. Multi-Scale Context
   Replace the 4-adjacent-frame context with complementary features:
     ctx = [z_t, z_t - z_{t-1}, z_{t-short}, z_{t-long}]
   Same dim (4·n_qubits), but carries velocity + medium + long-range phase.

B. Gated Feedback
   MLP produces both Δ_t (direction) and g_t (per-qubit gate, ∈ (0,1)^8).
   Final feedback:
     feedback_{t+1} = clamp(z_t + g_t ⊙ (α · Δ_t), [-1, 1])
   When g_t → 0, reduces to baseline identity feedback.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from qrc_innovations.hybrid_experiments import (
    _fit_torch_readout_matrix,
    _predict_torch_readout_matrix,
)
from qrc_innovations.torch_qrc import FixedQRCReservoir

from qrc_sci_residual.training import (
    FeedbackTrainingResult,
    _direct_multihorizon_nmse,
)


# -------------------------------------------------------------
# Multi-scale context
# -------------------------------------------------------------


@dataclass(frozen=True)
class MultiScaleContextSpec:
    """Multi-scale temporal context.

    Produces a 4·n_qubits feature vector at each step:
      [z_t,  z_t - z_{t-1},  z_{t-short_delay},  z_{t-long_delay}]

    ``short_delay`` and ``long_delay`` count steps back from the current time.
    The default (4, 16) suits Ising with time_step ≈ 0.3 where the dominant
    oscillation is ~6–10 steps.
    """

    short_delay: int = 4
    long_delay: int = 16

    def feature_dim(self, *, n_qubits: int) -> int:
        return 4 * n_qubits


def build_multiscale_context(
    z_history: list[torch.Tensor],
    *,
    spec: MultiScaleContextSpec,
    n_qubits: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    target_device = device
    if target_device is None and z_history:
        target_device = z_history[-1].device
    if target_device is None:
        target_device = torch.device("cpu")
    zero = torch.zeros(n_qubits, dtype=torch.float64, device=target_device)

    z_t = z_history[-1] if z_history else zero
    z_tm1 = z_history[-2] if len(z_history) >= 2 else zero
    velocity = z_t - z_tm1
    z_short = (
        z_history[-1 - spec.short_delay]
        if len(z_history) >= spec.short_delay + 1
        else zero
    )
    z_long = (
        z_history[-1 - spec.long_delay]
        if len(z_history) >= spec.long_delay + 1
        else zero
    )
    return torch.cat([z_t, velocity, z_short, z_long], dim=0)


# -------------------------------------------------------------
# Gated feedback MLP
# -------------------------------------------------------------


class GatedFeedbackMLP(nn.Module):
    """Produces both a residual direction Δ_t and a per-qubit gate g_t.

    The gate is sigmoid-activated so g_t ∈ (0,1)^n_qubits. The combined
    correction is applied as:  z_t + g_t ⊙ (α · Δ_t).
    When g_t → 0, the model falls back to identity feedback. This makes the
    architecture a strict generalization of residual_onestep (which has
    g_t ≡ 1).
    """

    def __init__(
        self,
        *,
        input_dim: int,
        n_qubits: int,
        hidden_dim: int = 32,
        gate_bias_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(hidden_dim, n_qubits),
            nn.Tanh(),
        )
        self.gate_head = nn.Linear(hidden_dim, n_qubits)
        # Initialization so that at epoch 0 the model produces zero correction
        # (identity feedback == baseline). This way training can only improve.
        # Zero the final layer of delta_head -> delta = tanh(0) = 0.
        # Zero gate_head (weights + bias near 0) -> gate = sigmoid(0) = 0.5.
        nn.init.zeros_(self.delta_head[0].weight)
        nn.init.zeros_(self.delta_head[0].bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, float(gate_bias_init))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(features)
        delta = self.delta_head(h)
        gate = torch.sigmoid(self.gate_head(h))
        return delta, gate


# -------------------------------------------------------------
# Closed-loop rollout with GMS-RFC
# -------------------------------------------------------------


def _apply_gated(
    z_t: torch.Tensor, delta_t: torch.Tensor, gate_t: torch.Tensor, *, alpha: float
) -> torch.Tensor:
    return torch.clamp(z_t + gate_t * (float(alpha) * delta_t), min=-1.0, max=1.0)


def _rollout_gms(
    *,
    reservoir: FixedQRCReservoir,
    inputs: torch.Tensor,
    feedback_model: GatedFeedbackMLP,
    context_spec: MultiScaleContextSpec,
    initial_feedback: torch.Tensor,
    residual_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = reservoir.device
    feedback_prev = initial_feedback.reshape(-1)
    z_history: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    deltas: list[torch.Tensor] = []
    gates: list[torch.Tensor] = []

    for t in range(inputs.shape[0]):
        u_t = inputs[t].reshape(-1)
        z_t = reservoir.forward_step(input_vector=u_t, feedback_vector=feedback_prev)
        z_history.append(z_t)
        ctx = build_multiscale_context(
            z_history,
            spec=context_spec,
            n_qubits=reservoir.n_qubits,
            device=device,
        )
        delta_t, gate_t = feedback_model(ctx)
        states.append(z_t)
        deltas.append(delta_t)
        gates.append(gate_t)
        feedback_prev = _apply_gated(
            z_t, delta_t, gate_t, alpha=residual_alpha
        )
    return (
        torch.stack(states, dim=0),
        torch.stack(deltas, dim=0),
        torch.stack(gates, dim=0),
    )


# -------------------------------------------------------------
# Training
# -------------------------------------------------------------


def train_gms_rfc(
    *,
    reservoir: FixedQRCReservoir,
    inputs: np.ndarray,
    target_series: np.ndarray,
    context_spec: MultiScaleContextSpec,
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
    gate_l1_penalty: float = 0.0,
    grad_clip: float | None = 1.0,
    early_stop_metric: str = "mean_log_nmse",
    seed: int | None = None,
) -> FeedbackTrainingResult:
    """Train the gated multi-scale residual-feedback model.

    Uses teacher-forced inputs + multi-horizon closed-form readout, like
    residual_onestep, but with multi-scale context and a gated MLP.
    """
    if seed is not None:
        torch.manual_seed(int(seed))
    device = reservoir.device

    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    target_tensor = torch.as_tensor(target_series, dtype=torch.float64, device=device)

    feedback_model = GatedFeedbackMLP(
        input_dim=context_spec.feature_dim(n_qubits=reservoir.n_qubits),
        n_qubits=reservoir.n_qubits,
        hidden_dim=feedback_hidden_dim,
    ).to(dtype=torch.float64, device=device)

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
        states, deltas, gates = _rollout_gms(
            reservoir=reservoir,
            inputs=input_matrix,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback_tensor,
            residual_alpha=residual_alpha,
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
        gate_penalty = gates[fit_window].abs().mean() if gate_l1_penalty > 0 else 0.0
        total_loss = (
            prediction_loss
            + feedback_l2_on_deltas * delta_penalty
            + gate_l1_penalty * gate_penalty
        )
        total_loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        train_loss_history.append(float(total_loss.detach().cpu().item()))

        feedback_model.eval()
        with torch.no_grad():
            val_states, _, _ = _rollout_gms(
                reservoir=reservoir,
                inputs=input_matrix,
                feedback_model=feedback_model,
                context_spec=context_spec,
                initial_feedback=init_feedback_tensor,
                residual_alpha=residual_alpha,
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


# -------------------------------------------------------------
# Evaluation
# -------------------------------------------------------------


def evaluate_gms_rfc(
    *,
    reservoir: FixedQRCReservoir,
    inputs: np.ndarray,
    target_series: np.ndarray,
    feedback_model: GatedFeedbackMLP,
    context_spec: MultiScaleContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    fit_window: slice,
    test_window: slice,
    tau_values: Sequence[int],
) -> dict[str, object]:
    device = reservoir.device
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    target_tensor = torch.as_tensor(target_series, dtype=torch.float64, device=device)
    init_feedback_tensor = torch.as_tensor(
        initial_feedback, dtype=torch.float64, device=device
    )
    tau_values_tuple = tuple(int(t) for t in tau_values)

    feedback_model.eval()
    with torch.no_grad():
        states, _, _ = _rollout_gms(
            reservoir=reservoir,
            inputs=input_matrix,
            feedback_model=feedback_model,
            context_spec=context_spec,
            initial_feedback=init_feedback_tensor,
            residual_alpha=residual_alpha,
        )
        target_matrix = torch.stack(
            [target_tensor[tau : tau + states.shape[0]] for tau in tau_values_tuple],
            dim=1,
        )
        weights = _fit_torch_readout_matrix(
            states[fit_window], target_matrix[fit_window]
        )
        preds = _predict_torch_readout_matrix(states[test_window], weights)
        return _direct_multihorizon_nmse(
            preds.detach().cpu().numpy(),
            target_matrix[test_window].detach().cpu().numpy(),
            tau_values=tau_values_tuple,
        )
