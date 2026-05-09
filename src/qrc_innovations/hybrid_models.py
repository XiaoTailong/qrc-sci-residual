from __future__ import annotations

from dataclasses import dataclass

from qrc_innovations._torch_support import nn, require_torch, torch


@dataclass(frozen=True)
class FeedbackContextSpec:
    mode: str = "z_history"
    history_length: int = 2

    def __post_init__(self) -> None:
        normalized_mode = self.mode.strip().lower()
        if normalized_mode not in {"z", "z_history", "zu_history"}:
            raise ValueError("mode must be 'z', 'z_history', or 'zu_history'")
        if self.history_length <= 0:
            raise ValueError("history_length must be positive")
        object.__setattr__(self, "mode", normalized_mode)

    def feature_dim(self, *, n_qubits: int, input_dim: int) -> int:
        if self.mode == "z":
            return n_qubits
        if self.mode == "z_history":
            return self.history_length * n_qubits
        return self.history_length * (n_qubits + input_dim)


def build_feedback_context(
    z_history,
    u_history,
    *,
    spec: FeedbackContextSpec,
    n_qubits: int,
    input_dim: int,
    device=None,
):
    require_torch()
    target_device = device
    if target_device is None and z_history:
        target_device = z_history[-1].device
    if target_device is None and u_history:
        target_device = u_history[-1].device
    if target_device is None:
        target_device = torch.device("cpu")

    if spec.mode == "z":
        if z_history:
            return z_history[-1].reshape(-1)
        return torch.zeros(n_qubits, dtype=torch.float64, device=target_device)

    def _pad_and_flatten(history, width: int):
        selected = [item.reshape(-1) for item in history[-spec.history_length :]]
        while len(selected) < spec.history_length:
            selected.insert(
                0,
                torch.zeros(width, dtype=torch.float64, device=target_device),
            )
        return torch.cat(selected, dim=0)

    z_context = _pad_and_flatten(z_history, n_qubits)
    if spec.mode == "z_history":
        return z_context

    u_context = _pad_and_flatten(u_history, input_dim)
    return torch.cat([z_context, u_context], dim=0)


if nn is not None:

    class FeedbackMLP(nn.Module):
        def __init__(
            self,
            *,
            input_dim: int,
            output_dim: int,
            hidden_dim: int = 32,
        ) -> None:
            super().__init__()
            if hidden_dim <= 0:
                self.network = nn.Sequential(
                    nn.Linear(input_dim, output_dim),
                    nn.Tanh(),
                )
            else:
                self.network = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, output_dim),
                    nn.Tanh(),
                )

        def forward(self, features):
            return self.network(features)


    class ReadoutMLP(nn.Module):
        def __init__(
            self,
            *,
            input_dim: int,
            hidden_dim: int = 32,
        ) -> None:
            super().__init__()
            if hidden_dim <= 0:
                self.network = nn.Linear(input_dim, 1)
            else:
                self.network = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, 1),
                )

        def forward(self, features):
            return self.network(features)

else:

    class FeedbackMLP:  # pragma: no cover - exercised when torch missing
        def __init__(self, *args, **kwargs) -> None:
            require_torch()


    class ReadoutMLP:  # pragma: no cover - exercised when torch missing
        def __init__(self, *args, **kwargs) -> None:
            require_torch()
