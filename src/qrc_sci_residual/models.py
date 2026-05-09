"""Feedback network + optional per-qubit alpha scaling.

We reuse `FeedbackMLP` and `FeedbackContextSpec` from the vendored
qrc_innovations package (the architecture is fine; only the training loop
needs replacement).

`PerQubitAlpha` is a new ablation component: instead of a global residual
strength `alpha`, we learn a per-qubit scalar. This is a small capacity bump
that lets the feedback correction be bit-specific.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from qrc_innovations.hybrid_models import (
    FeedbackContextSpec,
    FeedbackMLP,
    build_feedback_context,
)


class PerQubitAlpha(nn.Module):
    """Learnable per-qubit residual scaling.

    Output = softplus(raw_alpha) * delta, so the effective alpha stays
    positive. We also cap the absolute value via tanh() pre-softplus if
    ``bounded=True`` (default) — this prevents runaway amplification during
    the unrolled rollout.
    """

    def __init__(self, *, n_qubits: int, init_value: float = 0.1, bounded: bool = True) -> None:
        super().__init__()
        inv = torch.log(torch.expm1(torch.tensor(float(init_value))))
        self.raw_alpha = nn.Parameter(inv * torch.ones(n_qubits, dtype=torch.float64))
        self.bounded = bounded

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        if self.bounded:
            base = 0.5 * torch.tanh(self.raw_alpha)  # [-0.5, 0.5]
            alpha = torch.nn.functional.softplus(base)
        else:
            alpha = torch.nn.functional.softplus(self.raw_alpha)
        return alpha * delta


def make_feedback_model(
    *,
    context_spec: FeedbackContextSpec,
    n_qubits: int,
    input_dim: int,
    hidden_dim: int,
    device: str | None = None,
    dtype: torch.dtype = torch.float64,
) -> FeedbackMLP:
    model = FeedbackMLP(
        input_dim=context_spec.feature_dim(n_qubits=n_qubits, input_dim=input_dim),
        output_dim=n_qubits,
        hidden_dim=hidden_dim,
    ).to(dtype=dtype, device=device)
    return model


__all__ = [
    "FeedbackContextSpec",
    "FeedbackMLP",
    "PerQubitAlpha",
    "build_feedback_context",
    "make_feedback_model",
]
