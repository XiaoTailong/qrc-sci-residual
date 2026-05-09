"""Evaluation: direct multi-horizon NMSE on test window."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from qrc_innovations.hybrid_experiments import (
    _fit_torch_readout_matrix,
    _predict_torch_readout_matrix,
)
from qrc_innovations.hybrid_models import FeedbackContextSpec
from qrc_innovations.readout import fit_readout_matrix, predict_readout_matrix
from qrc_innovations.tensorcircuit_qrc import TensorCircuitQRCReservoir
from qrc_innovations.torch_qrc import FixedQRCReservoir

from qrc_sci_residual.metrics import direct_multihorizon_nmse
from qrc_sci_residual.models import PerQubitAlpha
from qrc_sci_residual.training import (
    _direct_multihorizon_nmse,
    _rollout_closed_loop,
)


def evaluate_residual_model(
    *,
    reservoir: FixedQRCReservoir,
    inputs: np.ndarray,
    target_series: np.ndarray,
    feedback_model: nn.Module | None,
    alpha_module: PerQubitAlpha | None,
    context_spec: FeedbackContextSpec,
    initial_feedback: np.ndarray,
    residual_alpha: float,
    fit_window: slice,
    test_window: slice,
    tau_values: Sequence[int],
) -> dict[str, object]:
    """Evaluate a (possibly trained) model on test window with direct readout.

    If feedback_model is None → this is the pure Baseline (identity feedback).
    """
    device = reservoir.device
    input_matrix = torch.as_tensor(inputs, dtype=torch.float64, device=device)
    if input_matrix.ndim == 1:
        input_matrix = input_matrix[:, None]
    input_dim = int(input_matrix.shape[1])
    target_tensor = torch.as_tensor(target_series, dtype=torch.float64, device=device)
    init_feedback_tensor = torch.as_tensor(
        initial_feedback, dtype=torch.float64, device=device
    )

    tau_values_tuple = tuple(int(t) for t in tau_values)

    with torch.no_grad():
        if feedback_model is None:
            states = _plain_baseline_rollout(
                reservoir=reservoir,
                inputs=input_matrix,
                initial_feedback=init_feedback_tensor,
            )
        else:
            feedback_model.eval()
            if alpha_module is not None:
                alpha_module.eval()
            states, _, _, _ = _rollout_closed_loop(
                reservoir=reservoir,
                inputs=input_matrix,
                feedback_model=feedback_model,
                context_spec=context_spec,
                initial_feedback=init_feedback_tensor,
                residual_alpha=residual_alpha,
                alpha_module=alpha_module,
                input_dim=input_dim,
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


def evaluate_tensorcircuit_baseline(
    *,
    reservoir: TensorCircuitQRCReservoir,
    inputs: np.ndarray,
    target_series: np.ndarray,
    initial_feedback: np.ndarray,
    fit_window: slice,
    test_window: slice,
    tau_values: Sequence[int],
) -> dict[str, object]:
    """Baseline identity-feedback QRC using TensorCircuit/JAX or another TC backend."""
    trajectory = reservoir.run_trajectory(
        inputs=inputs,
        initial_feedback=initial_feedback,
    )
    target_array = np.asarray(target_series, dtype=np.float64)
    tau_values_tuple = tuple(int(t) for t in tau_values)
    target_matrix = np.stack(
        [target_array[tau : tau + trajectory.shape[0]] for tau in tau_values_tuple],
        axis=1,
    )
    weights = fit_readout_matrix(trajectory[fit_window], target_matrix[fit_window])
    preds = predict_readout_matrix(trajectory[test_window], weights)
    return direct_multihorizon_nmse(
        preds,
        target_matrix[test_window],
        tau_values=tau_values_tuple,
    )


def _plain_baseline_rollout(
    *,
    reservoir: FixedQRCReservoir,
    inputs: torch.Tensor,
    initial_feedback: torch.Tensor,
) -> torch.Tensor:
    """Identity-feedback rollout: feedback_{t+1} = z_t. No MLP."""
    feedback_prev = initial_feedback.reshape(-1)
    states = []
    for t in range(inputs.shape[0]):
        u_t = inputs[t].reshape(-1)
        z_t = reservoir.forward_step(input_vector=u_t, feedback_vector=feedback_prev)
        states.append(z_t)
        feedback_prev = z_t
    return torch.stack(states, dim=0)
