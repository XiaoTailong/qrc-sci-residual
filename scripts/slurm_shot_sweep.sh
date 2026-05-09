#!/usr/bin/env bash
# Finite-measurement shot sweep for the Ising dt=0.30 QRC noise analysis.
# Default layout: 5 shot values x 3 QRC methods = 15 array tasks.
#
# Example:
#   sbatch scripts/slurm_shot_sweep.sh
#
# Useful overrides:
#   SHOT_SWEEP_VALUES="512 2048 8192 32768 131072" \
#   SHOT_SWEEP_SEEDS=0,1,2,3,4,5,6,7,8,9 \
#   sbatch scripts/slurm_shot_sweep.sh
#SBATCH --job-name=qrc-shot-sweep
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=20G
#SBATCH --array=0-14%9
#SBATCH --output=outputs/slurm/shot_sweep_%A_%a.out
#SBATCH --error=outputs/slurm/shot_sweep_%A_%a.err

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

SLURM_CPU_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$SLURM_CPU_THREADS}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$SLURM_CPU_THREADS}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$SLURM_CPU_THREADS}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-$SLURM_CPU_THREADS}
export XLA_FLAGS=${XLA_FLAGS:-"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPU_THREADS"}

SHOT_SWEEP_VALUES=${SHOT_SWEEP_VALUES:-"512 2048 8192 32768 131072"}
SHOT_SWEEP_METHODS=${SHOT_SWEEP_METHODS:-"baseline residual_onestep gms_rfc"}
SHOT_SWEEP_SEEDS=${SHOT_SWEEP_SEEDS:-"0,1,2,3,4,5,6,7,8,9"}
SHOT_SWEEP_TASK=${SHOT_SWEEP_TASK:-"ising_dt030"}
SHOT_SWEEP_OUTPUT_ROOT=${SHOT_SWEEP_OUTPUT_ROOT:-"$QRC_SCI_DIR/outputs/server_shot_sweep_ising_dt030_10seeds"}
SHOT_SWEEP_READOUT_RIDGE_BETA=${SHOT_SWEEP_READOUT_RIDGE_BETA:-$READOUT_RIDGE_BETA}
SHOT_SWEEP_FEEDBACK_EMA_ALPHA=${SHOT_SWEEP_FEEDBACK_EMA_ALPHA:-$FEEDBACK_EMA_ALPHA}
SHOT_SWEEP_SPLIT_GROUPS=${SHOT_SWEEP_SPLIT_GROUPS:-$QRC_SHOT_SPLIT_GROUPS}

read -r -a shot_values <<< "$SHOT_SWEEP_VALUES"
read -r -a method_values <<< "$SHOT_SWEEP_METHODS"

array_id=${SLURM_ARRAY_TASK_ID:-0}
num_methods=${#method_values[@]}
num_shots=${#shot_values[@]}
total_tasks=$((num_methods * num_shots))

if (( array_id < 0 || array_id >= total_tasks )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_id for $total_tasks shot-sweep tasks." >&2
  echo "SHOT_SWEEP_VALUES=$SHOT_SWEEP_VALUES" >&2
  echo "SHOT_SWEEP_METHODS=$SHOT_SWEEP_METHODS" >&2
  exit 2
fi

shot_index=$((array_id / num_methods))
method_index=$((array_id % num_methods))
shots=${shot_values[$shot_index]}
method=${method_values[$method_index]}

if [[ "$SHOT_SWEEP_TASK" != "ising_dt030" ]]; then
  echo "This script currently supports SHOT_SWEEP_TASK=ising_dt030 only." >&2
  exit 2
fi

output_dir="$SHOT_SWEEP_OUTPUT_ROOT/by_shots/s${shots}/by_method/$method/$SHOT_SWEEP_TASK"
log_dir="$SHOT_SWEEP_OUTPUT_ROOT/by_shots/s${shots}/by_method/$method/logs"
log_file="$log_dir/${SHOT_SWEEP_TASK}.log"
mkdir -p "$output_dir" "$log_dir" "$QRC_SCI_DIR/outputs/slurm"

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$output_dir/sweep_records.csv" ]]; then
  echo "Skipping because $output_dir/sweep_records.csv already exists."
  exit 0
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$method"
  --seeds "$SHOT_SWEEP_SEEDS"
  --task-label "$SHOT_SWEEP_TASK"
  --output-dir "$output_dir"
  --qrc-depolarizing-prob 0.0
  --qrc-noise-mc-samples 1
  --qrc-measurement-shots "$shots"
  --qrc-shot-split-groups "$SHOT_SWEEP_SPLIT_GROUPS"
  --readout-ridge-beta "$SHOT_SWEEP_READOUT_RIDGE_BETA"
  --datasets ising_nonintegrable
  --ising-time-step 0.3
  --validation-interval "$FEEDBACK_VALIDATION_INTERVAL"
  --patience "$FEEDBACK_PATIENCE"
)

if [[ -n "$SHOT_SWEEP_FEEDBACK_EMA_ALPHA" ]]; then
  cmd+=(--feedback-ema-alpha "$SHOT_SWEEP_FEEDBACK_EMA_ALPHA")
fi

{
  echo "Finite-shot sweep job"
  echo "Started: $(date)"
  echo "Task: $SHOT_SWEEP_TASK"
  echo "Method: $method"
  echo "Shots: $shots"
  echo "Seeds: $SHOT_SWEEP_SEEDS"
  echo "Readout ridge beta: $SHOT_SWEEP_READOUT_RIDGE_BETA"
  echo "Feedback EMA alpha: $SHOT_SWEEP_FEEDBACK_EMA_ALPHA"
  echo "Shot split groups: $SHOT_SWEEP_SPLIT_GROUPS"
  echo "Output: $output_dir"
  echo "CPU threads: $SLURM_CPU_THREADS"
  server_check_python_dependencies
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
  echo "Results: $output_dir/sweep_records.csv"
} 2>&1 | tee "$log_file"
