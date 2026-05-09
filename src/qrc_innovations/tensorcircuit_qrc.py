from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

from qrc_innovations.qrc import QRCConfig


TensorCircuitBackend = Literal["jax", "numpy", "tensorflow", "pytorch"]


@dataclass(frozen=True)
class TensorCircuitQRCReservoir:
    u_res: np.ndarray
    config: QRCConfig
    backend: TensorCircuitBackend = "jax"
    depolarizing_prob: float = 0.0
    depolarizing_after_reservoir: bool = True
    noise_mc_samples: int = 1
    measurement_shots: int | None = None
    feedback_measurement_shots: int | None = None
    readout_measurement_shots: int | None = None
    noise_seed: int | None = None
    feedback_ema_alpha: float | None = None
    feedback_filter: str = "none"
    feedback_filter_process_var: float = 1e-3
    feedback_filter_deadband_c: float = 2.0

    def __post_init__(self) -> None:
        if self.config.n_qubits < 2:
            raise ValueError("TensorCircuit QRC requires at least two qubits")
        _validate_noise_settings(
            depolarizing_prob=self.depolarizing_prob,
            noise_mc_samples=self.noise_mc_samples,
            measurement_shots=self.measurement_shots,
        )
        _validate_measurement_shots(self.feedback_measurement_shots)
        _validate_measurement_shots(self.readout_measurement_shots)
        _validate_feedback_ema_alpha(self.feedback_ema_alpha)
        _validate_feedback_filter(
            mode=self.feedback_filter,
            process_var=self.feedback_filter_process_var,
            deadband_c=self.feedback_filter_deadband_c,
        )
        dimension = 2**self.config.n_qubits
        unitary = np.asarray(self.u_res, dtype=np.complex128)
        if unitary.shape != (dimension, dimension):
            raise ValueError(
                f"u_res must have shape {(dimension, dimension)}, got {unitary.shape}"
            )
        object.__setattr__(self, "u_res", unitary)
        object.__setattr__(self, "_tc", _configure_tensorcircuit(self.backend))

    def forward_step(
        self,
        *,
        input_vector: np.ndarray,
        feedback_vector: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        feedback_shots = _effective_feedback_measurement_shots(
            shared_shots=self.measurement_shots,
            feedback_shots=self.feedback_measurement_shots,
        )
        return _run_tensorcircuit_qrc_cycle_with_tc(
            tc=self._tc,
            input_vector=input_vector,
            z_prev=feedback_vector,
            u_res=self.u_res,
            config=self.config,
            depolarizing_prob=self.depolarizing_prob,
            depolarizing_after_reservoir=self.depolarizing_after_reservoir,
            noise_mc_samples=self.noise_mc_samples,
            measurement_shots=feedback_shots,
            seed=None if rng is not None else self.noise_seed,
            rng=rng,
        )

    def run_trajectory(
        self,
        *,
        inputs: np.ndarray,
        initial_feedback: np.ndarray | None = None,
    ) -> np.ndarray:
        input_matrix = _normalize_input_matrix(inputs)
        if input_matrix.shape[1] > len(self.config.input_pairs):
            raise ValueError("input feature dimension exceeds available input_pairs")

        if initial_feedback is None:
            feedback_prev = np.zeros(self.config.n_qubits, dtype=np.float64)
        else:
            feedback_prev = _normalize_feedback_vector(
                initial_feedback,
                n_qubits=self.config.n_qubits,
            )

        rng = np.random.default_rng(self.noise_seed)
        readout_trajectory = np.zeros(
            (input_matrix.shape[0], self.config.n_qubits),
            dtype=np.float64,
        )
        feedback_trajectory = np.zeros_like(readout_trajectory)
        filtered_feedback = feedback_prev
        feedback_shots = _effective_feedback_measurement_shots(
            shared_shots=self.measurement_shots,
            feedback_shots=self.feedback_measurement_shots,
        )
        readout_shots = _effective_readout_measurement_shots(
            shared_shots=self.measurement_shots,
            readout_shots=self.readout_measurement_shots,
        )
        legacy_shared_measurement = (
            self.measurement_shots is not None
            and self.feedback_measurement_shots is None
            and self.readout_measurement_shots is None
        )
        for index, input_vector in enumerate(input_matrix):
            exact_or_noisy_expectation = _run_tensorcircuit_qrc_cycle_with_tc(
                tc=self._tc,
                input_vector=input_vector,
                z_prev=filtered_feedback,
                u_res=self.u_res,
                config=self.config,
                depolarizing_prob=self.depolarizing_prob,
                depolarizing_after_reservoir=self.depolarizing_after_reservoir,
                noise_mc_samples=self.noise_mc_samples,
                measurement_shots=None,
                rng=rng,
            )
            feedback_observed = _apply_measurement_sampling(
                exact_or_noisy_expectation,
                measurement_shots=feedback_shots,
                rng=rng,
            )
            if legacy_shared_measurement:
                readout_observed = feedback_observed
            else:
                readout_observed = _apply_measurement_sampling(
                    exact_or_noisy_expectation,
                    measurement_shots=readout_shots,
                    rng=rng,
                )
            filtered_feedback = _filter_feedback_observation(
                previous=filtered_feedback,
                observed=feedback_observed,
                measurement_shots=feedback_shots,
                mode=self.feedback_filter,
                process_var=self.feedback_filter_process_var,
                deadband_c=self.feedback_filter_deadband_c,
            )
            filtered_feedback = _ema_update(
                previous=feedback_prev,
                observed=filtered_feedback,
                alpha=self.feedback_ema_alpha,
            )
            feedback_prev = filtered_feedback
            feedback_trajectory[index] = filtered_feedback
            readout_trajectory[index] = readout_observed
        if (
            self.readout_measurement_shots is None
            and self.feedback_measurement_shots is None
        ):
            return feedback_trajectory
        return readout_trajectory


def _configure_tensorcircuit(backend: TensorCircuitBackend):
    try:
        import tensorcircuit as tc
    except ImportError as exc:  # pragma: no cover - exercised only without dependency
        raise ImportError(
            "TensorCircuit QRC requires tensorcircuit. Install tensorcircuit first."
        ) from exc

    if backend == "jax":
        try:
            import jax  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on local environment
            raise ImportError(
                "TensorCircuit backend='jax' requires jax. Install jax and jaxlib first."
            ) from exc

    tc.set_backend(backend)
    tc.set_dtype("complex128")
    return tc


def _normalize_input_vector(input_vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(input_vector, dtype=np.float64).reshape(-1)
    if vector.ndim != 1:
        raise ValueError("input_vector must be 1D")
    return vector


def _normalize_feedback_vector(z_prev: np.ndarray, *, n_qubits: int) -> np.ndarray:
    vector = np.asarray(z_prev, dtype=np.float64).reshape(-1)
    if vector.shape != (n_qubits,):
        raise ValueError(f"z_prev must have shape ({n_qubits},), got {vector.shape}")
    return vector


def _normalize_input_matrix(inputs: np.ndarray) -> np.ndarray:
    array = np.asarray(inputs, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("inputs must be a 1D or 2D array")
    return array


def _apply_r_gate(circuit, pair: tuple[int, int], theta: float) -> None:
    left, right = pair
    circuit.rx(left, theta=theta)
    circuit.rx(right, theta=theta)
    circuit.cnot(left, right)
    circuit.rz(right, theta=theta)
    circuit.cnot(left, right)


def _validate_noise_settings(
    *,
    depolarizing_prob: float,
    noise_mc_samples: int,
    measurement_shots: int | None,
) -> None:
    if not 0.0 <= float(depolarizing_prob) <= 1.0:
        raise ValueError("depolarizing_prob must be between 0 and 1")
    if int(noise_mc_samples) < 1:
        raise ValueError("noise_mc_samples must be at least 1")
    if measurement_shots is not None and int(measurement_shots) <= 0:
        raise ValueError("measurement_shots must be positive when provided")


def _validate_measurement_shots(shots: int | None) -> None:
    if shots is not None and int(shots) <= 0:
        raise ValueError("measurement_shots must be positive when provided")


def _effective_feedback_measurement_shots(
    *,
    shared_shots: int | None,
    feedback_shots: int | None,
) -> int | None:
    if feedback_shots is not None:
        return int(feedback_shots)
    return shared_shots


def _effective_readout_measurement_shots(
    *,
    shared_shots: int | None,
    readout_shots: int | None,
) -> int | None:
    if readout_shots is not None:
        return int(readout_shots)
    return shared_shots


def _validate_feedback_ema_alpha(alpha: float | None) -> None:
    if alpha is None:
        return
    if not 0.0 < float(alpha) <= 1.0:
        raise ValueError("feedback_ema_alpha must be in (0, 1] when provided")


def _validate_feedback_filter(*, mode: str, process_var: float, deadband_c: float) -> None:
    if str(mode) not in {"none", "observer", "deadband"}:
        raise ValueError("feedback_filter must be one of: none, observer, deadband")
    if float(process_var) <= 0.0:
        raise ValueError("feedback_filter_process_var must be positive")
    if float(deadband_c) < 0.0:
        raise ValueError("feedback_filter_deadband_c must be non-negative")


def _ema_update(
    *,
    previous: np.ndarray,
    observed: np.ndarray,
    alpha: float | None,
) -> np.ndarray:
    if alpha is None:
        return np.asarray(observed, dtype=np.float64)
    weight = float(alpha)
    return weight * np.asarray(observed, dtype=np.float64) + (1.0 - weight) * np.asarray(
        previous,
        dtype=np.float64,
    )


def _shot_variance(observed: np.ndarray, *, measurement_shots: int | None) -> np.ndarray:
    if measurement_shots is None:
        return np.zeros_like(np.asarray(observed, dtype=np.float64))
    shots = int(measurement_shots)
    observed_array = np.asarray(observed, dtype=np.float64)
    return np.maximum(0.0, 1.0 - np.square(observed_array)) / float(shots)


def _filter_feedback_observation(
    *,
    previous: np.ndarray,
    observed: np.ndarray,
    measurement_shots: int | None,
    mode: str,
    process_var: float,
    deadband_c: float,
) -> np.ndarray:
    observed_array = np.asarray(observed, dtype=np.float64)
    previous_array = np.asarray(previous, dtype=np.float64)
    if mode == "none" or measurement_shots is None:
        return observed_array
    measurement_var = _shot_variance(
        observed_array,
        measurement_shots=measurement_shots,
    )
    residual = observed_array - previous_array
    if mode == "observer":
        process = float(process_var)
        gain = process / (process + measurement_var)
        return np.clip(previous_array + gain * residual, -1.0, 1.0)
    if mode == "deadband":
        threshold = float(deadband_c) * np.sqrt(measurement_var)
        return np.where(np.abs(residual) < threshold, previous_array, observed_array)
    raise ValueError("feedback_filter must be one of: none, observer, deadband")


def _apply_depolarizing2_layer(
    *,
    circuit,
    n_qubits: int,
    probability: float,
    rng: np.random.Generator,
) -> None:
    if probability <= 0.0:
        return
    pauli_probability = float(probability) / 3.0
    for qubit, status in enumerate(rng.random(n_qubits)):
        circuit.depolarizing2(
            qubit,
            px=pauli_probability,
            py=pauli_probability,
            pz=pauli_probability,
            status=float(status),
        )


def _sample_measurement_estimates(
    expectations: np.ndarray,
    *,
    shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    probabilities = np.clip((expectations + 1.0) / 2.0, 0.0, 1.0)
    counts = rng.binomial(int(shots), probabilities)
    return (2.0 * counts.astype(np.float64) / float(shots)) - 1.0


def _apply_measurement_sampling(
    values: np.ndarray,
    *,
    measurement_shots: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if measurement_shots is None:
        return np.asarray(values, dtype=np.float64)
    return _sample_measurement_estimates(
        np.asarray(values, dtype=np.float64),
        shots=int(measurement_shots),
        rng=rng,
    )


def _is_jax_tensorcircuit_backend(tc) -> bool:
    return getattr(getattr(tc, "backend", None), "name", None) == "jax"


def _depolarizing_layer_count(
    *,
    input_size: int,
    feedback_pair_count: int,
    depolarizing_after_reservoir: bool,
) -> int:
    if depolarizing_after_reservoir:
        return 1
    return int(input_size) + int(feedback_pair_count)


@lru_cache(maxsize=32)
def _get_jax_noisy_qrc_cycle(
    *,
    n_qubits: int,
    input_pairs: tuple[tuple[int, int], ...],
    feedback_pairs: tuple[tuple[int, int], ...],
    a_in: float,
    a_fb: float,
    depolarizing_after_reservoir: bool,
):
    import tensorcircuit as tc

    K = tc.backend

    def apply_r_gate(circuit, pair: tuple[int, int], theta):
        left, right = pair
        circuit.rx(left, theta=theta)
        circuit.rx(right, theta=theta)
        circuit.cnot(left, right)
        circuit.rz(right, theta=theta)
        circuit.cnot(left, right)

    def apply_noise_layer(circuit, statuses, pauli_probability) -> None:
        for qubit in range(n_qubits):
            circuit.depolarizing2(
                qubit,
                px=pauli_probability,
                py=pauli_probability,
                pz=pauli_probability,
                status=statuses[qubit],
            )

    def one_mc_sample(input_vector, z_prev, u_res, status, pauli_probability):
        circuit = tc.Circuit(n_qubits)
        layer_index = 0

        for feature_index, pair in enumerate(input_pairs):
            apply_r_gate(circuit, pair, a_in * input_vector[feature_index])
            if not depolarizing_after_reservoir:
                apply_noise_layer(circuit, status[layer_index], pauli_probability)
                layer_index += 1

        for feedback_index, pair in enumerate(feedback_pairs):
            apply_r_gate(circuit, pair, a_fb * z_prev[feedback_index])
            if not depolarizing_after_reservoir:
                apply_noise_layer(circuit, status[layer_index], pauli_probability)
                layer_index += 1

        circuit.unitary(
            *range(n_qubits),
            unitary=u_res,
            name="u_res",
        )
        if depolarizing_after_reservoir:
            apply_noise_layer(circuit, status[0], pauli_probability)

        expectations = [
            circuit.expectation([tc.gates.z(), [qubit]]) for qubit in range(n_qubits)
        ]
        return K.real(K.stack(expectations))

    batched_mc = K.vmap(one_mc_sample, vectorized_argnums=3)

    def averaged_mc(input_vector, z_prev, u_res, status, pauli_probability):
        return K.mean(
            batched_mc(input_vector, z_prev, u_res, status, pauli_probability),
            axis=0,
        )

    return K.jit(averaged_mc)


def _run_jax_noisy_tensorcircuit_qrc_cycle(
    *,
    input_values: np.ndarray,
    feedback_values: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
    depolarizing_prob: float,
    depolarizing_after_reservoir: bool,
    noise_mc_samples: int,
    measurement_shots: int | None,
    random_generator: np.random.Generator,
) -> np.ndarray:
    input_pairs = tuple(config.input_pairs[: input_values.shape[0]])
    feedback_pairs = tuple(config.feedback_pairs)
    layer_count = _depolarizing_layer_count(
        input_size=input_values.shape[0],
        feedback_pair_count=len(feedback_pairs),
        depolarizing_after_reservoir=depolarizing_after_reservoir,
    )
    status = random_generator.random(
        (int(noise_mc_samples), layer_count, config.n_qubits),
        dtype=np.float64,
    )
    compiled_cycle = _get_jax_noisy_qrc_cycle(
        n_qubits=config.n_qubits,
        input_pairs=input_pairs,
        feedback_pairs=feedback_pairs,
        a_in=float(config.a_in),
        a_fb=float(config.a_fb),
        depolarizing_after_reservoir=bool(depolarizing_after_reservoir),
    )
    averaged_tensor = compiled_cycle(
        np.asarray(input_values, dtype=np.float64),
        np.asarray(feedback_values, dtype=np.float64),
        np.asarray(u_res, dtype=np.complex128),
        status,
        float(depolarizing_prob) / 3.0,
    )
    averaged = np.asarray(averaged_tensor, dtype=np.float64)
    if measurement_shots is None:
        return averaged
    return _sample_measurement_estimates(
        averaged,
        shots=int(measurement_shots),
        rng=random_generator,
    )


def run_tensorcircuit_qrc_cycle(
    *,
    input_vector: np.ndarray,
    z_prev: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
    backend: TensorCircuitBackend = "jax",
    depolarizing_prob: float = 0.0,
    depolarizing_after_reservoir: bool = True,
    noise_mc_samples: int = 1,
    measurement_shots: int | None = None,
    seed: int | None = None,
) -> np.ndarray:
    if config.n_qubits != 8:
        raise NotImplementedError("TensorCircuit QRC currently supports only N=8")
    _validate_noise_settings(
        depolarizing_prob=depolarizing_prob,
        noise_mc_samples=noise_mc_samples,
        measurement_shots=measurement_shots,
    )

    input_values = _normalize_input_vector(input_vector)
    feedback_values = _normalize_feedback_vector(z_prev, n_qubits=config.n_qubits)
    if input_values.shape[0] > len(config.input_pairs):
        raise ValueError("input_vector has more channels than configured input_pairs")

    tc = _configure_tensorcircuit(backend)
    return _run_tensorcircuit_qrc_cycle_with_tc(
        tc=tc,
        input_vector=input_values,
        z_prev=feedback_values,
        u_res=u_res,
        config=config,
        depolarizing_prob=depolarizing_prob,
        depolarizing_after_reservoir=depolarizing_after_reservoir,
        noise_mc_samples=noise_mc_samples,
        measurement_shots=measurement_shots,
        seed=seed,
    )


def _run_tensorcircuit_qrc_cycle_with_tc(
    *,
    tc,
    input_vector: np.ndarray,
    z_prev: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
    depolarizing_prob: float = 0.0,
    depolarizing_after_reservoir: bool = True,
    noise_mc_samples: int = 1,
    measurement_shots: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    input_values = _normalize_input_vector(input_vector)
    feedback_values = _normalize_feedback_vector(z_prev, n_qubits=config.n_qubits)
    if input_values.shape[0] > len(config.input_pairs):
        raise ValueError("input_vector has more channels than configured input_pairs")
    _validate_noise_settings(
        depolarizing_prob=depolarizing_prob,
        noise_mc_samples=noise_mc_samples,
        measurement_shots=measurement_shots,
    )

    random_generator = rng if rng is not None else np.random.default_rng(seed)
    if depolarizing_prob > 0.0 and _is_jax_tensorcircuit_backend(tc):
        return _run_jax_noisy_tensorcircuit_qrc_cycle(
            input_values=input_values,
            feedback_values=feedback_values,
            u_res=u_res,
            config=config,
            depolarizing_prob=depolarizing_prob,
            depolarizing_after_reservoir=depolarizing_after_reservoir,
            noise_mc_samples=noise_mc_samples,
            measurement_shots=measurement_shots,
            random_generator=random_generator,
        )

    sample_count = int(noise_mc_samples) if depolarizing_prob > 0.0 else 1
    sample_expectations = []

    for _ in range(sample_count):
        circuit = tc.Circuit(config.n_qubits)

        for value, pair in zip(input_values, config.input_pairs, strict=False):
            _apply_r_gate(circuit, pair, config.a_in * float(value))
            if not depolarizing_after_reservoir:
                _apply_depolarizing2_layer(
                    circuit=circuit,
                    n_qubits=config.n_qubits,
                    probability=float(depolarizing_prob),
                    rng=random_generator,
                )

        for pair, z_value in zip(config.feedback_pairs, feedback_values, strict=True):
            _apply_r_gate(circuit, pair, config.a_fb * float(z_value))
            if not depolarizing_after_reservoir:
                _apply_depolarizing2_layer(
                    circuit=circuit,
                    n_qubits=config.n_qubits,
                    probability=float(depolarizing_prob),
                    rng=random_generator,
                )

        circuit.unitary(
            *range(config.n_qubits),
            unitary=np.asarray(u_res, dtype=np.complex128),
            name="u_res",
        )
        if depolarizing_after_reservoir:
            _apply_depolarizing2_layer(
                circuit=circuit,
                n_qubits=config.n_qubits,
                probability=float(depolarizing_prob),
                rng=random_generator,
            )
        expectations = [
            circuit.expectation([tc.gates.z(), [qubit]])
            for qubit in range(config.n_qubits)
        ]
        sample_expectations.append(
            np.asarray(expectations, dtype=np.complex128).real.astype(np.float64)
        )

    averaged = np.mean(np.stack(sample_expectations, axis=0), axis=0)
    if measurement_shots is None:
        return averaged
    return _sample_measurement_estimates(
        averaged,
        shots=int(measurement_shots),
        rng=random_generator,
    )


def run_tensorcircuit_qrc_trajectory(
    *,
    inputs: np.ndarray,
    u_res: np.ndarray,
    config: QRCConfig,
    initial_feedback: np.ndarray | None = None,
    backend: TensorCircuitBackend = "jax",
    depolarizing_prob: float = 0.0,
    depolarizing_after_reservoir: bool = True,
    noise_mc_samples: int = 1,
    measurement_shots: int | None = None,
    feedback_measurement_shots: int | None = None,
    readout_measurement_shots: int | None = None,
    feedback_ema_alpha: float | None = None,
    feedback_filter: str = "none",
    feedback_filter_process_var: float = 1e-3,
    feedback_filter_deadband_c: float = 2.0,
    seed: int | None = None,
) -> np.ndarray:
    input_matrix = _normalize_input_matrix(inputs)
    if input_matrix.shape[1] > len(config.input_pairs):
        raise ValueError("input feature dimension exceeds available input_pairs")

    if initial_feedback is None:
        feedback_prev = np.zeros(config.n_qubits, dtype=np.float64)
    else:
        feedback_prev = _normalize_feedback_vector(
            initial_feedback,
            n_qubits=config.n_qubits,
        )

    reservoir = TensorCircuitQRCReservoir(
        u_res=u_res,
        config=config,
        backend=backend,
        depolarizing_prob=depolarizing_prob,
        depolarizing_after_reservoir=depolarizing_after_reservoir,
        noise_mc_samples=noise_mc_samples,
        measurement_shots=measurement_shots,
        feedback_measurement_shots=feedback_measurement_shots,
        readout_measurement_shots=readout_measurement_shots,
        feedback_ema_alpha=feedback_ema_alpha,
        feedback_filter=feedback_filter,
        feedback_filter_process_var=feedback_filter_process_var,
        feedback_filter_deadband_c=feedback_filter_deadband_c,
        noise_seed=seed,
    )
    return reservoir.run_trajectory(
        inputs=input_matrix,
        initial_feedback=feedback_prev,
    )
