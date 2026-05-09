from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


_DEFAULT_FEEDBACK_PAIRS = (
    (2, 3),
    (4, 5),
    (6, 7),
    (3, 4),
    (5, 6),
    (2, 3),
    (4, 5),
    (6, 7),
)


@dataclass(frozen=True)
class QRCConfig:
    n_qubits: int = 8
    a_in: float = 0.001
    a_fb: float = 2.5
    input_pairs: tuple[tuple[int, int], ...] = field(default_factory=lambda: ((0, 1),))
    feedback_pairs: tuple[tuple[int, int], ...] = field(
        default_factory=lambda: _DEFAULT_FEEDBACK_PAIRS
    )


def sample_haar_unitary(n_qubits: int, seed: int | None = None) -> np.ndarray:
    dimension = 2**n_qubits
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(
        size=(dimension, dimension)
    )
    q_matrix, r_matrix = np.linalg.qr(matrix)
    diagonal = np.diag(r_matrix)
    phases = np.where(np.abs(diagonal) > 0.0, diagonal / np.abs(diagonal), 1.0)
    return (q_matrix * phases.conj()).astype(np.complex128)


def _kron2(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.kron(left, right)


def _r_gate_matrix(theta: float) -> np.ndarray:
    half_theta = float(theta) / 2.0
    cos_term = np.cos(half_theta)
    sin_term = np.sin(half_theta)
    rx = np.array(
        [
            [cos_term, -1j * sin_term],
            [-1j * sin_term, cos_term],
        ],
        dtype=np.complex128,
    )
    rz = np.array(
        [
            [np.exp(-0.5j * theta), 0.0],
            [0.0, np.exp(0.5j * theta)],
        ],
        dtype=np.complex128,
    )
    cnot = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.complex128,
    )
    identity = np.eye(2, dtype=np.complex128)
    return cnot @ _kron2(identity, rz) @ cnot @ _kron2(rx, rx)


@lru_cache(maxsize=None)
def _two_qubit_layout(pair: tuple[int, int], n_qubits: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    permutation = [pair[0], pair[1]] + [index for index in range(n_qubits) if index not in pair]
    inverse = tuple(int(index) for index in np.argsort(permutation))
    return tuple(permutation), inverse


@lru_cache(maxsize=None)
def _z_diagonals(n_qubits: int) -> tuple[np.ndarray, ...]:
    dimension = 2**n_qubits
    return tuple(
        (1.0 - 2.0 * ((np.arange(dimension) >> (n_qubits - 1 - qubit)) & 1)).astype(
            np.float64
        )
        for qubit in range(n_qubits)
    )


def _apply_two_qubit_gate(
    state: np.ndarray,
    gate: np.ndarray,
    pair: tuple[int, int],
    n_qubits: int,
) -> np.ndarray:
    permutation, inverse = _two_qubit_layout(pair, n_qubits)
    state_tensor = state.reshape([2] * n_qubits)
    state_tensor = np.transpose(state_tensor, axes=permutation)
    state_tensor = state_tensor.reshape(4, 2 ** (n_qubits - 2))
    state_tensor = gate @ state_tensor
    state_tensor = state_tensor.reshape([2, 2] + [2] * (n_qubits - 2))
    state_tensor = np.transpose(state_tensor, axes=inverse)
    return state_tensor.reshape(2**n_qubits)


def _normalize_input_matrix(inputs: np.ndarray) -> np.ndarray:
    array = np.asarray(inputs, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("inputs must be a 1D or 2D array")
    return array


def _exact_expectations(
    *,
    input_vector: np.ndarray,
    z_prev: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
) -> np.ndarray:
    if config.n_qubits != 8:
        raise NotImplementedError("This innovation study currently supports only N=8")

    input_vector = np.asarray(input_vector, dtype=np.float64)
    z_prev = np.asarray(z_prev, dtype=np.float64)
    if input_vector.ndim != 1:
        raise ValueError("input_vector must be 1D")
    if z_prev.shape != (config.n_qubits,):
        raise ValueError("z_prev must have shape (n_qubits,)")
    if input_vector.shape[0] > len(config.input_pairs):
        raise ValueError("input_vector has more channels than configured input_pairs")

    state = np.zeros(2**config.n_qubits, dtype=np.complex128)
    state[0] = 1.0

    for value, pair in zip(input_vector, config.input_pairs, strict=False):
        state = _apply_two_qubit_gate(
            state,
            _r_gate_matrix(config.a_in * float(value)),
            pair,
            config.n_qubits,
        )

    for pair, z_value in zip(config.feedback_pairs, z_prev, strict=True):
        state = _apply_two_qubit_gate(
            state,
            _r_gate_matrix(config.a_fb * float(z_value)),
            pair,
            config.n_qubits,
        )

    state = u_res @ state
    probabilities = np.real(state * state.conj())
    expectations = np.array(
        [float(diagonal @ probabilities) for diagonal in _z_diagonals(config.n_qubits)],
        dtype=np.float64,
    )
    return expectations


def _sample_measurement_estimates(
    expectations: np.ndarray,
    *,
    shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    probabilities = np.clip((expectations + 1.0) / 2.0, 0.0, 1.0)
    counts = rng.binomial(shots, probabilities)
    return (2.0 * counts.astype(np.float64) / shots) - 1.0


def run_qrc_cycle(
    *,
    input_vector: np.ndarray,
    z_prev: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
    shots: int | None = None,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    expectations = _exact_expectations(
        input_vector=input_vector,
        z_prev=z_prev,
        u_res=u_res,
        config=config,
    )
    if shots is None:
        return expectations
    if shots <= 0:
        raise ValueError("shots must be positive when provided")
    return _sample_measurement_estimates(expectations, shots=shots, rng=rng)


def run_qrc_trajectory(
    *,
    inputs: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
    shots: int | None = None,
    seed: int | None = None,
) -> np.ndarray:
    input_matrix = _normalize_input_matrix(inputs)
    if input_matrix.shape[1] > len(config.input_pairs):
        raise ValueError("input feature dimension exceeds available input_pairs")

    rng = np.random.default_rng(seed)
    z_prev = rng.uniform(0.0, 1.0, size=config.n_qubits).astype(np.float64)
    trajectory = np.zeros((input_matrix.shape[0], config.n_qubits), dtype=np.float64)

    for index, input_vector in enumerate(input_matrix):
        expectations = _exact_expectations(
            input_vector=input_vector,
            z_prev=z_prev,
            u_res=u_res,
            config=config,
        )
        if shots is None:
            z_prev = expectations
        else:
            if shots <= 0:
                raise ValueError("shots must be positive when provided")
            z_prev = _sample_measurement_estimates(expectations, shots=shots, rng=rng)
        trajectory[index] = z_prev

    return trajectory
