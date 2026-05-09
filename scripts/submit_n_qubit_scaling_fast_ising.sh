#!/usr/bin/env bash
# Fast manuscript N-scaling submission for Ising dt=0.30.
#
# This wrapper avoids passing comma-separated method lists through sbatch
# --export, where commas are interpreted as variable separators.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QRC_SCI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

export QRC_SCI_DIR
export N_SCALING_VALUES=${N_SCALING_VALUES:-"4 6 10 12"}
export N_SCALING_TASKS=${N_SCALING_TASKS:-"ising_dt030"}
export N_SCALING_METHODS=${N_SCALING_METHODS:-"baseline,residual_onestep,gms_rfc"}
export N_SCALING_SEEDS=${N_SCALING_SEEDS:-"0"}
export N_SCALING_ARRAY_CONCURRENCY=${N_SCALING_ARRAY_CONCURRENCY:-4}
export N_SCALING_SKIP_EXISTING=${N_SCALING_SKIP_EXISTING:-"0"}

read -r -a n_values <<< "$N_SCALING_VALUES"
read -r -a task_values <<< "$N_SCALING_TASKS"
total_jobs=$(( ${#n_values[@]} * ${#task_values[@]} ))
array_max=$(( total_jobs - 1 ))

echo "Submitting fast Ising N-scaling sweep"
echo "QRC_SCI_DIR=$QRC_SCI_DIR"
echo "N_SCALING_VALUES=$N_SCALING_VALUES"
echo "N_SCALING_TASKS=$N_SCALING_TASKS"
echo "N_SCALING_METHODS=$N_SCALING_METHODS"
echo "N_SCALING_SEEDS=$N_SCALING_SEEDS"
echo "N_SCALING_SKIP_EXISTING=$N_SCALING_SKIP_EXISTING"
echo "Array spec=0-${array_max}%${N_SCALING_ARRAY_CONCURRENCY}"

exec sbatch \
  --array="0-${array_max}%${N_SCALING_ARRAY_CONCURRENCY}" \
  "$SCRIPT_DIR/slurm_n_qubit_scaling.sh"
