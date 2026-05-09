#!/usr/bin/env bash
# Common body for fixed-method Slurm array jobs. Method-specific scripts set
# SLURM_METHOD_NAME before sourcing this file.
set -euo pipefail

if [[ -z "${SLURM_METHOD_NAME:-}" ]]; then
  echo "SLURM_METHOD_NAME must be set before sourcing slurm_method_common.sh" >&2
  exit 2
fi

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

SLURM_CPU_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$SLURM_CPU_THREADS}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$SLURM_CPU_THREADS}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$SLURM_CPU_THREADS}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-$SLURM_CPU_THREADS}
export XLA_FLAGS=${XLA_FLAGS:-"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPU_THREADS"}

mkdir -p "$QRC_SCI_DIR/outputs/slurm"

read -r -a task_array <<< "$TASKS"
task_index=${SLURM_ARRAY_TASK_ID:-0}

if (( task_index < 0 || task_index >= ${#task_array[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$task_index for TASKS=$TASKS" >&2
  exit 2
fi

task_name="${task_array[$task_index]}"
method_output_root="$SERVER_OUTPUT_ROOT/by_method/$SLURM_METHOD_NAME"
method_log_root="$method_output_root/logs"
mkdir -p "$method_output_root" "$method_log_root"

echo "Slurm method job"
echo "Method: $SLURM_METHOD_NAME"
echo "Task index: $task_index"
echo "Task: $task_name"
echo "Output root: $method_output_root"
echo "CPU threads: $SLURM_CPU_THREADS"

METHODS="$SLURM_METHOD_NAME" \
SERVER_OUTPUT_ROOT="$method_output_root" \
SERVER_LOG_ROOT="$method_log_root" \
  "$SCRIPT_DIR/server_run_task.sh" "$task_name"
