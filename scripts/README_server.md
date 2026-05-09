# Server Workflow

This directory keeps only the current workflow: fixed-method Slurm arrays plus
one combiner for all intermediate CSVs.

## Environment

The fixed-method Slurm scripts request `partition=normal`, `nodelist=cn3`,
`cpus-per-task=8`, `mem=20G`, `gres=gpu:1`, and activate the `lqsqnn` conda
environment with:

```bash
module load anaconda3/latest
conda activate lqsqnn
```

Override the conda environment only if needed:

```bash
sbatch --export=ALL,CONDA_ENV_NAME=my_env scripts/slurm_baseline.sh
```

Common runtime overrides:

```bash
export SEEDS=0,1,2,3,4
export TASKS="synthetic_nmts_easy synthetic_nmts_medium synthetic_nmts_hard ising_dt030 ising_dt080 ecg200_beatcurve etth1"
export SERVER_OUTPUT_ROOT=/scratch/$USER/qrc_server_paper
export ECG200_CACHE_DIR=/scratch/$USER/qrc_cache/ecg200
export POWER_DEMAND_CACHE_DIR=/scratch/$USER/qrc_cache/italy_power
export ETTH1_CACHE_DIR=/scratch/$USER/qrc_cache/etth1
```

`server_env.sh` sets `PYTHONPATH=qrc_sci_residual/src`. The required
`qrc_innovations` source is vendored under `src/qrc_innovations`.

## Submit Methods

Submit one fixed-method array per method:

```bash
sbatch scripts/slurm_baseline.sh
sbatch scripts/slurm_residual_onestep.sh
sbatch scripts/slurm_gms_rfc.sh
sbatch scripts/slurm_esn_10.sh
```

Optional larger ESN baselines:

```bash
sbatch scripts/slurm_esn_50.sh
sbatch scripts/slurm_esn_100.sh
```

## Long-Range XY Benchmark

The long-range XY spin-chain task is kept as a separate Slurm script so it can
be run without changing the main 8-task paper arrays:

```bash
sbatch scripts/slurm_long_range_xy.sh
```

This submits the formal 2 x 2 XY matrix:

| Task label | `alpha` | `dt` | Fixed parameters |
|---|---:|---:|---|
| `long_xy_sr_dt030` | 2.5 | 0.3 | `gamma=0.8`, `field=0.3`, `domain_wall`, `site0_z` |
| `long_xy_sr_dt060` | 2.5 | 0.6 | `gamma=0.8`, `field=0.3`, `domain_wall`, `site0_z` |
| `long_xy_lr_dt030` | 0.5 | 0.3 | `gamma=0.8`, `field=0.3`, `domain_wall`, `site0_z` |
| `long_xy_lr_dt060` | 0.5 | 0.6 | `gamma=0.8`, `field=0.3`, `domain_wall`, `site0_z` |

The array is task-major over 4 tasks x 6 methods. Default methods are:

```text
baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100
```

Useful submissions:

```bash
# First XY task, all methods
sbatch --array=0-5 scripts/slurm_long_range_xy.sh

# GMS-RFC for all four XY tasks
sbatch --array=2,8,14,20 scripts/slurm_long_range_xy.sh

# Baseline, GMS-RFC, and ESN-100 for all four XY tasks
sbatch --array=0,2,5,6,8,11,12,14,17,18,20,23 scripts/slurm_long_range_xy.sh
```

Use `LONG_XY_N_SPINS=10` only if you are comfortable with the heavier exact
diagonalization cost.

Each Slurm array index runs one configured task. Results are preserved as:

```text
$SERVER_OUTPUT_ROOT/by_method/<method>/<task>/sweep_records.csv
$SERVER_OUTPUT_ROOT/by_method/<method>/<task>/sweep_summary.json
$SERVER_OUTPUT_ROOT/by_method/<method>/logs/<task>.log
```

## Combine Results

After any subset of method arrays finishes, combine available split results:

```bash
./scripts/server_combine_by_method.sh
```

Set `STRICT_COMBINE=1` if missing method/task CSVs should be treated as an
error. By default, missing CSVs are reported but available results are still
combined.

The combine step writes:

```text
paper_draft/split_method_records.csv
paper_draft/split_method_comparison.png
paper_draft/split_method_table.md
```
