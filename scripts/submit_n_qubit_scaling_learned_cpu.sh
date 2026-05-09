#!/usr/bin/env bash
# Submit CPU-only learned-feedback supplement jobs for N-scaling.
#
# Example:
#   N_SCALING_VALUES="4 6 10 12" ./scripts/submit_n_qubit_scaling_learned_cpu.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QRC_SCI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

export QRC_SCI_DIR
export N_SCALING_VALUES=${N_SCALING_VALUES:-"4 6 10 12"}
export N_SCALING_TASKS=${N_SCALING_TASKS:-"ising_dt030"}
export N_SCALING_METHODS=${N_SCALING_METHODS:-"residual_onestep gms_rfc"}
export N_SCALING_SEEDS=${N_SCALING_SEEDS:-"0"}
export N_SCALING_ARRAY_CONCURRENCY=${N_SCALING_ARRAY_CONCURRENCY:-4}
export N_SCALING_SKIP_EXISTING=${N_SCALING_SKIP_EXISTING:-"1"}

read -r -a n_values <<< "$N_SCALING_VALUES"
read -r -a task_values <<< "$N_SCALING_TASKS"
read -r -a method_values <<< "$N_SCALING_METHODS"

if (( ${#n_values[@]} == 0 )); then
  echo "N_SCALING_VALUES is empty" >&2
  exit 2
fi
if (( ${#task_values[@]} == 0 )); then
  echo "N_SCALING_TASKS is empty" >&2
  exit 2
fi
if (( ${#method_values[@]} == 0 )); then
  echo "N_SCALING_METHODS is empty" >&2
  exit 2
fi

total_jobs=$(( ${#n_values[@]} * ${#task_values[@]} * ${#method_values[@]} ))
array_max=$(( total_jobs - 1 ))

echo "Submitting CPU-only learned N-scaling supplement"
echo "QRC_SCI_DIR=$QRC_SCI_DIR"
echo "N_SCALING_VALUES=$N_SCALING_VALUES"
echo "N_SCALING_TASKS=$N_SCALING_TASKS"
echo "N_SCALING_METHODS=$N_SCALING_METHODS"
echo "N_SCALING_SEEDS=$N_SCALING_SEEDS"
echo "N_SCALING_SKIP_EXISTING=$N_SCALING_SKIP_EXISTING"
echo "Total array jobs=$total_jobs"
echo "Array spec=0-${array_max}%${N_SCALING_ARRAY_CONCURRENCY}"

exec sbatch \
  --array="0-${array_max}%${N_SCALING_ARRAY_CONCURRENCY}" \
  "$SCRIPT_DIR/slurm_n_qubit_scaling_learned_cpu.sh"
