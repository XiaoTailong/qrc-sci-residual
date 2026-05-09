from __future__ import annotations

import csv
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen
import zipfile

import numpy as np


_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_PAULI_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_IDENTITY = np.eye(2, dtype=np.complex128)
_SUPPORTED_BACKENDS = {"ed", "itensor"}
_SUBPROJECT_ROOT = Path(__file__).resolve().parents[2]
_JULIA_BACKEND_SCRIPT = _SUBPROJECT_ROOT / "julia_backend" / "generate_xxz_series.jl"
_DEFAULT_JULIA_DEPOT = _SUBPROJECT_ROOT / ".julia_depot"
_STEEL_ARCHIVE_URL = (
    "https://archive.ics.uci.edu/static/public/851/"
    "steel%2Bindustry%2Benergy%2Bconsumption.zip"
)
_DEFAULT_STEEL_CACHE_DIR = _SUBPROJECT_ROOT / "data_cache" / "steel"
_STEEL_ARCHIVE_NAME = "steel_industry_energy_consumption.zip"
_STEEL_CSV_NAME = "Steel_industry_data.csv"
_DEFAULT_STEEL_FEATURE_COLUMNS = (
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
)


def _kron_all(operators: list[np.ndarray]) -> np.ndarray:
    product = operators[0]
    for operator in operators[1:]:
        product = np.kron(product, operator)
    return product


def _normalize_backend(backend: str) -> str:
    normalized = str(backend).strip().lower()
    if normalized not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"backend must be one of {sorted(_SUPPORTED_BACKENDS)}, got {backend!r}"
        )
    return normalized


def _sample_random_fields(
    *,
    chain_length: int,
    disorder_strength: float,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-disorder_strength, disorder_strength, size=chain_length).astype(
        np.float64
    )


def _validate_fields(chain_length: int, fields: np.ndarray) -> np.ndarray:
    array = np.asarray(fields, dtype=np.float64)
    if array.shape != (chain_length,):
        raise ValueError(
            f"fields must have shape ({chain_length},), got {array.shape}"
        )
    return array


@lru_cache(maxsize=None)
def _single_site_operator(chain_length: int, site: int, pauli_key: str) -> np.ndarray:
    pauli = {"x": _PAULI_X, "y": _PAULI_Y, "z": _PAULI_Z}[pauli_key]
    operators = [_IDENTITY for _ in range(chain_length)]
    operators[site] = pauli
    return _kron_all(operators)


@lru_cache(maxsize=None)
def _two_site_operator(
    chain_length: int,
    left_site: int,
    right_site: int,
    left_key: str,
    right_key: str,
) -> np.ndarray:
    left = {"x": _PAULI_X, "y": _PAULI_Y, "z": _PAULI_Z}[left_key]
    right = {"x": _PAULI_X, "y": _PAULI_Y, "z": _PAULI_Z}[right_key]
    operators = [_IDENTITY for _ in range(chain_length)]
    operators[left_site] = left
    operators[right_site] = right
    return _kron_all(operators)


def build_random_field_xxz_hamiltonian(
    *,
    chain_length: int,
    delta: float,
    disorder_strength: float,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    fields = _sample_random_fields(
        chain_length=chain_length,
        disorder_strength=disorder_strength,
        seed=seed,
    )
    hamiltonian = build_random_field_xxz_hamiltonian_from_fields(
        chain_length=chain_length,
        delta=delta,
        fields=fields,
    )
    return hamiltonian, fields


def build_random_field_xxz_hamiltonian_from_fields(
    *,
    chain_length: int,
    delta: float,
    fields: np.ndarray,
) -> np.ndarray:
    if chain_length <= 1:
        raise ValueError("chain_length must be at least 2")
    fields = _validate_fields(chain_length, fields)
    dimension = 2**chain_length
    hamiltonian = np.zeros((dimension, dimension), dtype=np.complex128)

    for site in range(chain_length - 1):
        hamiltonian += _two_site_operator(chain_length, site, site + 1, "x", "x")
        hamiltonian += _two_site_operator(chain_length, site, site + 1, "y", "y")
        hamiltonian += delta * _two_site_operator(
            chain_length, site, site + 1, "z", "z"
        )

    for site, field in enumerate(fields):
        hamiltonian += field * _single_site_operator(chain_length, site, "z")

    return hamiltonian


def _neel_state(chain_length: int) -> np.ndarray:
    basis_zero = np.array([1.0, 0.0], dtype=np.complex128)
    basis_one = np.array([0.0, 1.0], dtype=np.complex128)
    state = basis_zero if chain_length > 0 else np.array([1.0], dtype=np.complex128)
    for site in range(1, chain_length):
        basis = basis_zero if site % 2 == 0 else basis_one
        state = np.kron(state, basis)
    return state.astype(np.complex128)


def _normalize_columns(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        min_value = float(array.min())
        max_value = float(array.max())
        if np.isclose(min_value, max_value):
            return np.zeros_like(array)
        return (array - min_value) / (max_value - min_value)

    minimum = array.min(axis=0, keepdims=True)
    maximum = array.max(axis=0, keepdims=True)
    span = maximum - minimum
    span[span < 1e-12] = 1.0
    return (array - minimum) / span


@dataclass(frozen=True)
class QuantumIsingRegime:
    name: str
    transverse_field: float
    longitudinal_field: float


def paper_quantum_ising_regime(regime: str) -> QuantumIsingRegime:
    normalized = regime.strip().lower()
    if normalized == "integrable":
        return QuantumIsingRegime(
            name="integrable",
            transverse_field=1.0,
            longitudinal_field=0.0,
        )
    if normalized == "nonintegrable":
        return QuantumIsingRegime(
            name="nonintegrable",
            transverse_field=1.05,
            longitudinal_field=-0.5,
        )
    raise ValueError("regime must be 'integrable' or 'nonintegrable'")


def generate_normalized_mackey_glass(
    length: int,
    discard: int,
    *,
    alpha: float = 0.2,
    beta: float = 10.0,
    gamma: float = 0.1,
    delay: int = 17,
    initial_value: float = 1.2,
) -> np.ndarray:
    if length <= 0:
        raise ValueError("length must be positive")
    if discard < 0:
        raise ValueError("discard must be non-negative")
    if delay <= 0:
        raise ValueError("delay must be positive")

    total = length + discard
    history = np.full(total + delay + 1, initial_value, dtype=np.float64)

    for time_index in range(delay, total + delay):
        delayed = history[time_index - delay]
        derivative = (
            alpha * delayed / (1.0 + delayed**beta) - gamma * history[time_index]
        )
        history[time_index + 1] = history[time_index] + derivative

    series = history[delay + discard + 1 : delay + discard + 1 + length]
    min_value = float(series.min())
    max_value = float(series.max())
    if np.isclose(max_value, min_value):
        return np.zeros_like(series)
    return (series - min_value) / (max_value - min_value)


def build_quantum_ising_hamiltonian(
    *,
    n_spins: int = 5,
    coupling: float = 1.0,
    transverse_field: float,
    longitudinal_field: float,
) -> np.ndarray:
    if n_spins <= 0:
        raise ValueError("n_spins must be positive")

    dimension = 2**n_spins
    hamiltonian = np.zeros((dimension, dimension), dtype=np.complex128)

    for site in range(n_spins - 1):
        hamiltonian -= coupling * _two_site_operator(
            n_spins,
            site,
            site + 1,
            "z",
            "z",
        )
    for site in range(n_spins):
        hamiltonian += transverse_field * _single_site_operator(
            n_spins,
            site,
            "x",
        )
        hamiltonian += longitudinal_field * _single_site_operator(
            n_spins,
            site,
            "z",
        )

    return hamiltonian


def generate_quantum_ising_series(
    *,
    length: int,
    transverse_field: float,
    longitudinal_field: float,
    coupling: float = 1.0,
    time_step: float = 0.05,
    n_spins: int = 5,
    central_site: int | None = None,
    discard: int = 0,
) -> np.ndarray:
    if length <= 0:
        raise ValueError("length must be positive")
    if discard < 0:
        raise ValueError("discard must be non-negative")
    if time_step <= 0.0:
        raise ValueError("time_step must be positive")

    central_site = n_spins // 2 if central_site is None else int(central_site)
    if not 0 <= central_site < n_spins:
        raise ValueError("central_site must index a valid spin")

    total_steps = length + discard
    hamiltonian = build_quantum_ising_hamiltonian(
        n_spins=n_spins,
        coupling=coupling,
        transverse_field=transverse_field,
        longitudinal_field=longitudinal_field,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    phases = np.exp(-1j * eigenvalues * time_step)
    propagator = eigenvectors @ np.diag(phases) @ eigenvectors.conj().T
    observable = _single_site_operator(n_spins, central_site, "z")

    state = np.zeros(2**n_spins, dtype=np.complex128)
    state[0] = 1.0
    series = np.zeros(total_steps, dtype=np.float64)

    for step in range(total_steps):
        expectation = np.vdot(state, observable @ state)
        series[step] = float(np.real_if_close(expectation))
        state = propagator @ state

    return series[discard:]


def generate_normalized_quantum_ising_series(
    *,
    length: int,
    transverse_field: float,
    longitudinal_field: float,
    coupling: float = 1.0,
    time_step: float = 0.05,
    n_spins: int = 5,
    central_site: int | None = None,
    discard: int = 0,
) -> np.ndarray:
    series = generate_quantum_ising_series(
        length=length,
        transverse_field=transverse_field,
        longitudinal_field=longitudinal_field,
        coupling=coupling,
        time_step=time_step,
        n_spins=n_spins,
        central_site=central_site,
        discard=discard,
    )
    min_value = float(series.min())
    max_value = float(series.max())
    if np.isclose(max_value, min_value):
        return np.zeros_like(series)
    return (series - min_value) / (max_value - min_value)


def _resolve_steel_cache_dir(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    return _DEFAULT_STEEL_CACHE_DIR if cache_dir is None else Path(cache_dir)


def _download_bytes(url: str) -> bytes:
    with urlopen(url) as response:
        return response.read()


def fetch_steel_industry_csv(
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    archive_url: str = _STEEL_ARCHIVE_URL,
    force_download: bool = False,
) -> Path:
    resolved_cache_dir = _resolve_steel_cache_dir(cache_dir)
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolved_cache_dir / _STEEL_CSV_NAME
    archive_path = resolved_cache_dir / _STEEL_ARCHIVE_NAME

    if csv_path.exists() and not force_download:
        return csv_path

    archive_bytes = _download_bytes(archive_url)
    archive_path.write_bytes(archive_bytes)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extract(_STEEL_CSV_NAME, path=resolved_cache_dir)
    if not csv_path.exists():
        raise RuntimeError(f"Steel CSV was not found after extraction: {csv_path}")
    return csv_path


def load_steel_industry_arrays(
    *,
    feature_columns: tuple[str, ...] = _DEFAULT_STEEL_FEATURE_COLUMNS,
    target_column: str = "Usage_kWh",
    cache_dir: str | os.PathLike[str] | None = None,
    archive_url: str = _STEEL_ARCHIVE_URL,
) -> tuple[np.ndarray, np.ndarray]:
    csv_path = fetch_steel_industry_csv(
        cache_dir=cache_dir,
        archive_url=archive_url,
    )
    feature_rows: list[list[float]] = []
    target_values: list[float] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = [
            column
            for column in [*feature_columns, target_column]
            if column not in (reader.fieldnames or [])
        ]
        if missing_columns:
            raise ValueError(f"Steel dataset is missing columns: {missing_columns}")
        for row in reader:
            feature_rows.append([float(row[column]) for column in feature_columns])
            target_values.append(float(row[target_column]))
    features = np.asarray(feature_rows, dtype=np.float64)
    targets = np.asarray(target_values, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("Steel features must be a non-empty 2D array")
    if targets.shape != (features.shape[0],):
        raise ValueError("Steel targets must align with feature rows")
    return features, targets


def _minmax_normalize_with_reference(
    values: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if array.ndim == 1:
        min_value = float(reference_array.min())
        max_value = float(reference_array.max())
        if np.isclose(min_value, max_value):
            return np.zeros_like(array)
        return (array - min_value) / (max_value - min_value)

    minimum = reference_array.min(axis=0, keepdims=True)
    maximum = reference_array.max(axis=0, keepdims=True)
    span = maximum - minimum
    span[span < 1e-12] = 1.0
    return (array - minimum) / span


def load_normalized_steel_forecasting_window(
    *,
    usable_length: int,
    target_horizon: int,
    fit_length: int,
    start_index: int = 0,
    feature_columns: tuple[str, ...] = _DEFAULT_STEEL_FEATURE_COLUMNS,
    target_column: str = "Usage_kWh",
    cache_dir: str | os.PathLike[str] | None = None,
    archive_url: str = _STEEL_ARCHIVE_URL,
) -> tuple[np.ndarray, np.ndarray]:
    if usable_length <= 0:
        raise ValueError("usable_length must be positive")
    if target_horizon < 0:
        raise ValueError("target_horizon must be non-negative")
    if fit_length <= 0:
        raise ValueError("fit_length must be positive")
    if start_index < 0:
        raise ValueError("start_index must be non-negative")

    features, targets = load_steel_industry_arrays(
        feature_columns=feature_columns,
        target_column=target_column,
        cache_dir=cache_dir,
        archive_url=archive_url,
    )
    required_target_length = usable_length + target_horizon
    feature_stop = start_index + usable_length
    target_stop = start_index + required_target_length
    fit_stop = start_index + fit_length
    if feature_stop > features.shape[0]:
        raise ValueError(
            f"Steel feature window exceeds dataset length: need {feature_stop}, "
            f"got {features.shape[0]}"
        )
    if target_stop > targets.shape[0]:
        raise ValueError(
            f"Steel target window exceeds dataset length: need {target_stop}, "
            f"got {targets.shape[0]}"
        )
    if fit_stop > features.shape[0]:
        raise ValueError(
            f"Steel fit window exceeds dataset length: need {fit_stop}, got {features.shape[0]}"
        )

    input_window = features[start_index:feature_stop]
    target_window = targets[start_index:target_stop]
    feature_reference = features[start_index:fit_stop]
    target_reference = targets[start_index:fit_stop]
    normalized_inputs = _minmax_normalize_with_reference(input_window, feature_reference)
    normalized_targets = _minmax_normalize_with_reference(target_window, target_reference)
    return normalized_inputs.astype(np.float64), normalized_targets.astype(np.float64)


def _generate_random_field_xxz_observables_ed(
    *,
    length: int,
    chain_length: int,
    delta: float,
    time_step: float,
    observable_sites: tuple[int, ...],
    discard: int,
    fields: np.ndarray,
) -> np.ndarray:
    total_steps = length + discard
    hamiltonian = build_random_field_xxz_hamiltonian_from_fields(
        chain_length=chain_length,
        delta=delta,
        fields=fields,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    phases = np.exp(-1j * eigenvalues * time_step)
    propagator = eigenvectors @ np.diag(phases) @ eigenvectors.conj().T
    observables = [
        _single_site_operator(chain_length, int(site), "z") for site in observable_sites
    ]

    state = _neel_state(chain_length)
    values = np.zeros((total_steps, len(observables)), dtype=np.float64)
    for step in range(total_steps):
        for observable_index, observable in enumerate(observables):
            expectation = np.vdot(state, observable @ state)
            values[step, observable_index] = float(np.real_if_close(expectation))
        state = propagator @ state

    return values[discard:]


def _generate_random_field_xxz_observables_itensor(
    *,
    length: int,
    chain_length: int,
    delta: float,
    time_step: float,
    observable_sites: tuple[int, ...],
    discard: int,
    fields: np.ndarray,
) -> np.ndarray:
    if not _JULIA_BACKEND_SCRIPT.exists():
        raise RuntimeError(
            f"ITensor backend script is missing: {_JULIA_BACKEND_SCRIPT}"
        )

    field_string = ",".join(f"{field:.18g}" for field in fields)
    site_string = ",".join(str(int(site)) for site in observable_sites)
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "xxz_observables.csv"
        command = [
            "julia",
            str(_JULIA_BACKEND_SCRIPT),
            "--length",
            str(length),
            "--chain-length",
            str(chain_length),
            "--delta",
            f"{delta:.18g}",
            "--time-step",
            f"{time_step:.18g}",
            "--discard",
            str(discard),
            "--observable-sites",
            site_string,
            "--fields",
            field_string,
            "--output",
            str(output_path),
        ]
        env = dict(os.environ)
        env.setdefault("JULIA_DEPOT_PATH", str(_DEFAULT_JULIA_DEPOT))
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                cwd=_SUBPROJECT_ROOT,
                env=env,
            )
        except FileNotFoundError as error:
            raise RuntimeError(
                "ITensor backend requires a working Julia executable on PATH"
            ) from error

        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"ITensor backend failed: {message}")

        return np.loadtxt(output_path, delimiter=",", ndmin=2, dtype=np.float64)


def generate_random_field_xxz_observables(
    *,
    length: int,
    disorder_strength: float,
    chain_length: int = 8,
    delta: float = 1.0,
    time_step: float = 0.2,
    observable_sites: tuple[int, ...] | None = None,
    discard: int = 0,
    backend: str = "ed",
    seed: int | None = None,
) -> np.ndarray:
    if length <= 0:
        raise ValueError("length must be positive")
    if discard < 0:
        raise ValueError("discard must be non-negative")
    if time_step <= 0.0:
        raise ValueError("time_step must be positive")
    backend = _normalize_backend(backend)

    observable_sites = (
        (chain_length // 2,) if observable_sites is None else tuple(observable_sites)
    )
    fields = _sample_random_fields(
        chain_length=chain_length,
        disorder_strength=disorder_strength,
        seed=seed,
    )
    if backend == "ed":
        return _generate_random_field_xxz_observables_ed(
            length=length,
            chain_length=chain_length,
            delta=delta,
            time_step=time_step,
            observable_sites=observable_sites,
            discard=discard,
            fields=fields,
        )
    return _generate_random_field_xxz_observables_itensor(
        length=length,
        chain_length=chain_length,
        delta=delta,
        time_step=time_step,
        observable_sites=observable_sites,
        discard=discard,
        fields=fields,
    )


def generate_normalized_random_field_xxz_observables(
    *,
    length: int,
    disorder_strength: float,
    chain_length: int = 8,
    delta: float = 1.0,
    time_step: float = 0.2,
    observable_sites: tuple[int, ...] | None = None,
    discard: int = 0,
    backend: str = "ed",
    seed: int | None = None,
) -> np.ndarray:
    values = generate_random_field_xxz_observables(
        length=length,
        disorder_strength=disorder_strength,
        chain_length=chain_length,
        delta=delta,
        time_step=time_step,
        observable_sites=observable_sites,
        discard=discard,
        backend=backend,
        seed=seed,
    )
    return _normalize_columns(values)


def generate_normalized_random_field_xxz_series(
    *,
    length: int,
    disorder_strength: float,
    chain_length: int = 8,
    delta: float = 1.0,
    time_step: float = 0.2,
    center_site: int | None = None,
    discard: int = 0,
    backend: str = "ed",
    seed: int | None = None,
) -> np.ndarray:
    center_site = chain_length // 2 if center_site is None else int(center_site)
    values = generate_normalized_random_field_xxz_observables(
        length=length,
        disorder_strength=disorder_strength,
        chain_length=chain_length,
        delta=delta,
        time_step=time_step,
        observable_sites=(center_site,),
        discard=discard,
        backend=backend,
        seed=seed,
    )
    return values[:, 0]


def make_delay_embedding(inputs: np.ndarray, window_size: int) -> np.ndarray:
    array = np.asarray(inputs, dtype=np.float64)
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError("inputs must be a 1D or 2D array")
    if array.shape[0] < window_size:
        raise ValueError("window_size must not exceed the number of time steps")

    rows = []
    for end_index in range(window_size - 1, array.shape[0]):
        block = array[end_index - window_size + 1 : end_index + 1][::-1]
        rows.append(block.reshape(-1))
    return np.asarray(rows, dtype=np.float64)
