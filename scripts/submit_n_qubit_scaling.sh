#!/usr/bin/env bash
# Submit N-scaling Slurm jobs with an array size derived from the requested
# qubit values and task list.
#
# Example:
#   N_SCALING_VALUES="4 6 10 12" N_SCALING_SEEDS=0 ./scripts/submit_n_qubit_scaling.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QRC_SCI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

N_SCALING_VALUES=${N_SCALING_VALUES:-"4 6 8 10"}
N_SCALING_TASKS=${N_SCALING_TASKS:-"synthetic_nmts_hard ising_dt030"}
N_SCALING_ARRAY_CONCURRENCY=${N_SCALING_ARRAY_CONCURRENCY:-6}

read -r -a n_values <<< "$N_SCALING_VALUES"
read -r -a task_values <<< "$N_SCALING_TASKS"

if (( ${#n_values[@]} == 0 )); then
  echo "N_SCALING_VALUES is empty" >&2
  exit 2
fi
if (( ${#task_values[@]} == 0 )); then
  echo "N_SCALING_TASKS is empty" >&2
  exit 2
fi

total_jobs=$(( ${#n_values[@]} * ${#task_values[@]} ))
array_max=$(( total_jobs - 1 ))

echo "Submitting N-scaling sweep"
echo "N_SCALING_VALUES=$N_SCALING_VALUES"
echo "N_SCALING_TASKS=$N_SCALING_TASKS"
echo "Total array jobs=$total_jobs"
echo "Array spec=0-${array_max}%${N_SCALING_ARRAY_CONCURRENCY}"

exec sbatch \
  --export=ALL,QRC_SCI_DIR="$QRC_SCI_DIR" \
  --array="0-${array_max}%${N_SCALING_ARRAY_CONCURRENCY}" \
  "$SCRIPT_DIR/slurm_n_qubit_scaling.sh"
