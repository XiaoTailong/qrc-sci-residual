#!/usr/bin/env bash
# Sweep QRC reservoir size N for representative tasks and QRC-family methods.
#
# Submit from the repository root via the wrapper, e.g.
#   ./scripts/submit_n_qubit_scaling.sh
#
# Useful overrides:
#   N_SCALING_VALUES="4 6 8 10" N_SCALING_SEEDS=0,1,2,3,4 ./scripts/submit_n_qubit_scaling.sh
#   N_SCALING_TASKS="synthetic_nmts_hard ising_dt030" N_SCALING_METHODS=baseline,residual_onestep,gms_rfc ./scripts/submit_n_qubit_scaling.sh
#SBATCH --job-name=qrc_n_scaling
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --array=0-7%4
#SBATCH --output=outputs/slurm/n_scaling_%A_%a.out
#SBATCH --error=outputs/slurm/n_scaling_%A_%a.err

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
PY=${PY:-python}
export PY

SLURM_CPU_THREADS=${SLURM_CPUS_PER_TASK:-10}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$SLURM_CPU_THREADS}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$SLURM_CPU_THREADS}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$SLURM_CPU_THREADS}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-$SLURM_CPU_THREADS}
export XLA_FLAGS=${XLA_FLAGS:-"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPU_THREADS"}

N_SCALING_VALUES=${N_SCALING_VALUES:-"4 6 8 10"}
N_SCALING_TASKS=${N_SCALING_TASKS:-"synthetic_nmts_hard ising_dt030"}
N_SCALING_METHODS=${N_SCALING_METHODS:-baseline,residual_onestep,gms_rfc}
N_SCALING_SEEDS=${N_SCALING_SEEDS:-0,1,2,3,4,5,6,7,8,9}
N_SCALING_OUTPUT_ROOT=${N_SCALING_OUTPUT_ROOT:-"$QRC_SCI_DIR/outputs/server_n_qubit_scaling"}
N_SCALING_EPOCHS=${N_SCALING_EPOCHS:-60}
N_SCALING_PATIENCE=${N_SCALING_PATIENCE:-10}
N_SCALING_VALIDATION_INTERVAL=${N_SCALING_VALIDATION_INTERVAL:-1}
N_SCALING_SKIP_EXISTING=${N_SCALING_SKIP_EXISTING:-1}

read -r -a n_values <<< "$N_SCALING_VALUES"
read -r -a task_values <<< "$N_SCALING_TASKS"
total_jobs=$(( ${#n_values[@]} * ${#task_values[@]} ))
task_index=${SLURM_ARRAY_TASK_ID:-0}

if (( task_index < 0 || task_index >= total_jobs )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$task_index for total_jobs=$total_jobs" >&2
  exit 2
fi

n_index=$(( task_index / ${#task_values[@]} ))
task_slot=$(( task_index % ${#task_values[@]} ))
n_qubits="${n_values[$n_index]}"
task_name="${task_values[$task_slot]}"

out_dir="$N_SCALING_OUTPUT_ROOT/N${n_qubits}/${task_name}"
log_dir="$N_SCALING_OUTPUT_ROOT/logs"
mkdir -p "$out_dir" "$log_dir" "$QRC_SCI_DIR/outputs/slurm"

if [[ "$N_SCALING_SKIP_EXISTING" == "1" && -s "$out_dir/sweep_records.csv" ]]; then
  echo "Skipping N=$n_qubits task=$task_name because $out_dir/sweep_records.csv already exists."
  exit 0
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$N_SCALING_METHODS"
  --seeds "$N_SCALING_SEEDS"
  --n-qubits "$n_qubits"
  --epochs "$N_SCALING_EPOCHS"
  --patience "$N_SCALING_PATIENCE"
  --validation-interval "$N_SCALING_VALIDATION_INTERVAL"
  --task-label "$task_name"
  --output-dir "$out_dir"
)

case "$task_name" in
  ising_dt030)
    cmd+=(--datasets ising_nonintegrable --ising-time-step 0.3)
    ;;
  ising_dt080)
    cmd+=(--datasets ising_nonintegrable --ising-time-step 0.8)
    ;;
  synthetic_nmts|synthetic_nmts_easy|synthetic_nmts_medium|synthetic_nmts_hard)
    cmd+=(--datasets "$task_name")
    ;;
  *)
    echo "Unknown N-scaling task: $task_name" >&2
    exit 2
    ;;
esac

{
  echo "Started: $(date)"
  echo "N qubits: $n_qubits"
  echo "Task: $task_name"
  echo "Methods: $N_SCALING_METHODS"
  echo "Seeds: $N_SCALING_SEEDS"
  echo "Epochs: $N_SCALING_EPOCHS"
  echo "Patience: $N_SCALING_PATIENCE"
  echo "Validation interval: $N_SCALING_VALIDATION_INTERVAL"
  echo "Output: $out_dir"
  echo "CPU threads: $SLURM_CPU_THREADS"
  server_check_python_dependencies
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
} 2>&1 | tee "$log_dir/N${n_qubits}_${task_name}.log"
