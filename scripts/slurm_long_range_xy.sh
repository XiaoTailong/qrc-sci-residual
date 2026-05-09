#!/usr/bin/env bash
# Run the formal long-range XY 2 x 2 benchmark as a task x method array.
#
# Default tasks:
#   long_xy_sr_dt030, long_xy_sr_dt060, long_xy_lr_dt030, long_xy_lr_dt060
# Default methods:
#   baseline, residual_onestep, gms_rfc, esn_10, esn_50, esn_100
#
# Array mapping is task-major:
#   array_id = task_index * n_methods + method_index
#
# Submit all 24 task-method jobs:
#   sbatch scripts/slurm_long_range_xy.sh
#
# Submit only the first task with all six methods:
#   sbatch --array=0-5 scripts/slurm_long_range_xy.sh
#
# Submit only GMS-RFC for all four tasks:
#   sbatch --array=2,8,14,20 scripts/slurm_long_range_xy.sh
#
# Submit only baseline, GMS-RFC, and ESN-100 for all four tasks:
#   sbatch --array=0,2,5,6,8,11,12,14,17,18,20,23 scripts/slurm_long_range_xy.sh
#SBATCH --job-name=long-xy
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --array=0-23%6
#SBATCH --output=outputs/slurm/long_xy-%A_%a.out
#SBATCH --error=outputs/slurm/long_xy-%A_%a.err

set -euo pipefail

resolve_script_dir() {
  local candidate
  if [[ -n "${QRC_SCI_DIR:-}" ]]; then
    candidate="$QRC_SCI_DIR/scripts"
    if [[ -f "$candidate/server_env.sh" ]]; then
      cd "$candidate"
      pwd
      return 0
    fi
  fi
  if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    for candidate in \
      "$SLURM_SUBMIT_DIR/scripts" \
      "$SLURM_SUBMIT_DIR/qrc_sci_residual/scripts"
    do
      if [[ -f "$candidate/server_env.sh" ]]; then
        cd "$candidate"
        pwd
        return 0
      fi
    done
  fi
  for candidate in \
    "$(pwd)/scripts" \
    "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  do
    if [[ -f "$candidate/server_env.sh" ]]; then
      cd "$candidate"
      pwd
      return 0
    fi
  done
  return 1
}

SCRIPT_DIR="$(resolve_script_dir)" || {
  echo "Could not locate server_env.sh. Submit from qrc_sci_residual/ or set QRC_SCI_DIR=/path/to/qrc_sci_residual." >&2
  exit 2
}
source "$SCRIPT_DIR/server_env.sh"

if type module >/dev/null 2>&1; then
  module load anaconda3/latest
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME:-lqsqnn}"
PY=python
export PY

METHODS_CSV="${LONG_XY_METHODS_CSV:-baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100}"
IFS=',' read -r -a method_array <<< "$METHODS_CSV"
TASKS_CSV="${LONG_XY_TASKS_CSV:-long_xy_sr_dt030,long_xy_sr_dt060,long_xy_lr_dt030,long_xy_lr_dt060}"
IFS=',' read -r -a task_array <<< "$TASKS_CSV"

array_index=${SLURM_ARRAY_TASK_ID:-0}
method_count=${#method_array[@]}
task_count=${#task_array[@]}
total_count=$((method_count * task_count))

if (( array_index < 0 || array_index >= total_count )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_index for $task_count tasks x $method_count methods." >&2
  echo "LONG_XY_TASKS_CSV=$TASKS_CSV" >&2
  echo "LONG_XY_METHODS_CSV=$METHODS_CSV" >&2
  exit 2
fi

task_index=$((array_index / method_count))
method_index=$((array_index % method_count))

task_name="${task_array[$task_index]//[[:space:]]/}"
method_name="${method_array[$method_index]//[[:space:]]/}"
if [[ -z "$task_name" ]]; then
  echo "Empty task at index $task_index in LONG_XY_TASKS_CSV=$TASKS_CSV" >&2
  exit 2
fi
if [[ -z "$method_name" ]]; then
  echo "Empty method at index $method_index in LONG_XY_METHODS_CSV=$METHODS_CSV" >&2
  exit 2
fi

method_output_root="$SERVER_OUTPUT_ROOT/by_method/$method_name"
method_log_root="$method_output_root/logs"
mkdir -p "$QRC_SCI_DIR/outputs/slurm" "$method_output_root" "$method_log_root"

echo "Long-range XY Slurm job"
echo "Array index: $array_index"
echo "Task index: $task_index"
echo "Method index: $method_index"
echo "Method: $method_name"
echo "Task: $task_name"
echo "Output root: $method_output_root"
echo "LONG_XY_N_SPINS=$LONG_XY_N_SPINS"
echo "LONG_XY_TASKS_CSV=$TASKS_CSV"
echo "LONG_XY_METHODS_CSV=$METHODS_CSV"

METHODS="$method_name" \
SERVER_OUTPUT_ROOT="$method_output_root" \
SERVER_LOG_ROOT="$method_log_root" \
  "$SCRIPT_DIR/server_run_task.sh" "$task_name"
