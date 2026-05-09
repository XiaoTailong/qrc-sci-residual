# QRC Residual Feedback Code

This repository contains the code for quantum reservoir computing (QRC)
experiments with residual and gated multi-scale feedback correction.

The public code release intentionally excludes generated data, cached datasets,
paper figures, logs, and manuscript files. Experiment outputs are written to
`outputs/` by default and should not be committed.

## Contents

```text
src/
  qrc_sci_residual/      Main experiment pipeline, datasets, metrics, JAX feedback training
  qrc_innovations/       Vendored QRC utilities used by the experiments
scripts/                 CLI, plotting, and SLURM helper scripts
tests/                   Smoke tests and server-script checks
pyproject.toml           Python package metadata and dependencies
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

The default learned-feedback backend uses TensorCircuit with JAX. A local CPU
JAX installation is sufficient for small smoke tests; large sweeps were run on
compute nodes through the SLURM scripts in `scripts/`.

## Smoke Test

```bash
python scripts/run_single_experiment.py \
  --dataset ising_nonintegrable \
  --method gms_rfc \
  --seed 0 \
  --smoke
```

If JAX/TensorCircuit is unavailable and you only want to check the baseline
path, use the NumPy TensorCircuit backend:

```bash
python scripts/run_single_experiment.py \
  --dataset ising_nonintegrable \
  --method baseline \
  --seed 0 \
  --smoke \
  --tensorcircuit-backend numpy
```

## Main Entry Points

- `scripts/run_single_experiment.py`: run one dataset, method, and seed.
- `scripts/run_main_comparison.py`: run multi-method, multi-seed comparisons.
- `scripts/slurm_*.sh`: cluster submission helpers used for large sweeps.
- `scripts/make_*figure*.py`: regenerate figures from completed CSV outputs.

## Notes

Some real-world dataset loaders expect local cache directories. These caches are
not included in the code release. Synthetic and quantum-dynamics tasks can be
generated directly from code.

