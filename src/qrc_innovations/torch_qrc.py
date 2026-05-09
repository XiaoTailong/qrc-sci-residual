from __future__ import annotations

from functools import lru_cache

import numpy as np

from qrc_innovations._torch_support import nn, require_torch, torch
from qrc_innovations.qrc import QRCConfig


@lru_cache(maxsize=None)
def _two_qubit_layout(pair: tuple[int, int], n_qubits: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    permutation = [pair[0], pair[1]] + [index for index in range(n_qubits) if index not in pair]
    inverse = tuple(int(index) for index in np.argsort(permutation))
    return tuple(permutation), inverse


@lru_cache(maxsize=None)
def _z_diagonals(n_qubits: int) -> np.ndarray:
    dimension = 2**n_qubits
    return np.stack(
        [
            (
                1.0
                - 2.0 * ((np.arange(dimension) >> (n_qubits - 1 - qubit)) & 1)
            ).astype(np.float64)
            for qubit in range(n_qubits)
        ],
        axis=0,
    )


if nn is not None:

    class FixedQRCReservoir(nn.Module):
        def __init__(
            self,
            *,
            u_res: np.ndarray,
            config: QRCConfig,
            device: str | None = None,
        ) -> None:
            super().__init__()
            if config.n_qubits != 8:
                raise NotImplementedError(
                    "The learned-feedback prototype currently supports only N=8"
                )
            dimension = 2**config.n_qubits
            unitary = np.asarray(u_res, dtype=np.complex128)
            if unitary.shape != (dimension, dimension):
                raise ValueError(
                    f"u_res must have shape {(dimension, dimension)}, got {unitary.shape}"
                )

            target_device = torch.device(device) if device is not None else None
            self.config = config
            self.register_buffer(
                "u_res",
                torch.tensor(unitary, dtype=torch.complex128, device=target_device),
            )
            self.register_buffer(
                "z_diagonals",
                torch.tensor(
                    _z_diagonals(config.n_qubits),
                    dtype=torch.float64,
                    device=target_device,
                ),
            )
            self.register_buffer(
                "identity2",
                torch.eye(2, dtype=torch.complex128, device=target_device),
            )
            self.register_buffer(
                "cnot",
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    dtype=torch.complex128,
                    device=target_device,
                ),
            )

        @property
        def n_qubits(self) -> int:
            return self.config.n_qubits

        @property
        def device(self):
            return self.u_res.device

        def _zero_state(self):
            state = torch.zeros(
                2**self.config.n_qubits,
                dtype=torch.complex128,
                device=self.device,
            )
            state[0] = 1.0 + 0.0j
            return state

        def _normalize_input_vector(self, input_vector):
            vector = torch.as_tensor(
                input_vector,
                dtype=torch.float64,
                device=self.device,
            ).reshape(-1)
            if vector.shape[0] > len(self.config.input_pairs):
                raise ValueError("input_vector has more channels than configured input_pairs")
            return vector

        def _normalize_feedback_vector(self, feedback_vector):
            vector = torch.as_tensor(
                feedback_vector,
                dtype=torch.float64,
                device=self.device,
            ).reshape(-1)
            if vector.shape != (self.config.n_qubits,):
                raise ValueError(
                    f"feedback_vector must have shape ({self.config.n_qubits},), got {tuple(vector.shape)}"
                )
            return vector

        def _r_gate_matrix(self, theta):
            half_theta = theta / 2.0
            zero = torch.zeros((), dtype=torch.float64, device=self.device)
            zero_complex = torch.zeros((), dtype=torch.complex128, device=self.device)
            cos_term = torch.cos(half_theta)
            sin_term = torch.sin(half_theta)
            rx = torch.stack(
                [
                    torch.stack(
                        [
                            torch.complex(cos_term, zero),
                            torch.complex(zero, -sin_term),
                        ]
                    ),
                    torch.stack(
                        [
                            torch.complex(zero, -sin_term),
                            torch.complex(cos_term, zero),
                        ]
                    ),
                ]
            )
            rz = torch.stack(
                [
                    torch.stack(
                        [
                            torch.exp(torch.complex(zero, -half_theta)),
                            zero_complex,
                        ]
                    ),
                    torch.stack(
                        [
                            zero_complex,
                            torch.exp(torch.complex(zero, half_theta)),
                        ]
                    ),
                ]
            )
            return self.cnot @ torch.kron(self.identity2, rz) @ self.cnot @ torch.kron(rx, rx)

        def _apply_two_qubit_gate(self, state, gate, pair: tuple[int, int]):
            permutation, inverse = _two_qubit_layout(pair, self.config.n_qubits)
            state_tensor = state.reshape([2] * self.config.n_qubits)
            state_tensor = state_tensor.permute(*permutation)
            state_tensor = state_tensor.reshape(4, 2 ** (self.config.n_qubits - 2))
            state_tensor = gate @ state_tensor
            state_tensor = state_tensor.reshape([2, 2] + [2] * (self.config.n_qubits - 2))
            state_tensor = state_tensor.permute(*inverse)
            return state_tensor.reshape(2**self.config.n_qubits)

        def forward_step(self, *, input_vector, feedback_vector):
            input_values = self._normalize_input_vector(input_vector)
            feedback_values = self._normalize_feedback_vector(feedback_vector)

            state = self._zero_state()
            for value, pair in zip(input_values, self.config.input_pairs, strict=False):
                state = self._apply_two_qubit_gate(
                    state,
                    self._r_gate_matrix(self.config.a_in * value),
                    pair,
                )
            for pair, feedback_value in zip(
                self.config.feedback_pairs,
                feedback_values,
                strict=True,
            ):
                state = self._apply_two_qubit_gate(
                    state,
                    self._r_gate_matrix(self.config.a_fb * feedback_value),
                    pair,
                )
            state = self.u_res @ state
            probabilities = (state.conj() * state).real
            return self.z_diagonals @ probabilities

        def run_trajectory(
            self,
            *,
            inputs,
            initial_feedback=None,
        ):
            input_matrix = torch.as_tensor(
                inputs,
                dtype=torch.float64,
                device=self.device,
            )
            if input_matrix.ndim == 1:
                input_matrix = input_matrix[:, None]
            if input_matrix.ndim != 2:
                raise ValueError("inputs must be a 1D or 2D array")

            if initial_feedback is None:
                feedback_prev = torch.zeros(
                    self.config.n_qubits,
                    dtype=torch.float64,
                    device=self.device,
                )
            else:
                feedback_prev = self._normalize_feedback_vector(initial_feedback)

            measurements = []
            for input_vector in input_matrix:
                z_next = self.forward_step(
                    input_vector=input_vector,
                    feedback_vector=feedback_prev,
                )
                measurements.append(z_next)
                feedback_prev = z_next
            return torch.stack(measurements, dim=0)

else:

    class FixedQRCReservoir:  # pragma: no cover - exercised when torch missing
        def __init__(self, *args, **kwargs) -> None:
            require_torch()


def sample_initial_feedback(
    *,
    n_qubits: int,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=n_qubits).astype(np.float64)


def run_torch_qrc_trajectory(
    *,
    inputs: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
    initial_feedback: np.ndarray | None = None,
    seed: int | None = None,
    device: str | None = None,
) -> np.ndarray:
    require_torch()
    reservoir = FixedQRCReservoir(u_res=u_res, config=config, device=device)
    feedback = (
        sample_initial_feedback(n_qubits=config.n_qubits, seed=seed)
        if initial_feedback is None
        else np.asarray(initial_feedback, dtype=np.float64)
    )
    with torch.no_grad():
        trajectory = reservoir.run_trajectory(inputs=inputs, initial_feedback=feedback)
    return trajectory.detach().cpu().numpy().astype(np.float64)
