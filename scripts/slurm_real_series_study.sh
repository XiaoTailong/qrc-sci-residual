#!/usr/bin/env bash
# Run the real-series follow-up benchmark as a task x method Slurm array.
#
# Default tasks:
#   ecg5000_beatcurve, solar_10min, pedestrian_counts
# Default methods:
#   baseline, residual_onestep, gms_rfc, esn_10, esn_50, esn_100
#
# Array mapping is task-major:
#   array_id = task_index * n_methods + method_index
#
# Submit all 18 task-method jobs:
#   sbatch scripts/slurm_real_series_study.sh
#
# Dry-run one array element locally:
#   REAL_SERIES_DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash scripts/slurm_real_series_study.sh
#
# Submit only GMS-RFC for all three tasks:
#   sbatch --array=2,8,14 scripts/slurm_real_series_study.sh
#
# Defaults to 10 seeds for this follow-up study. Override SEEDS if needed:
#   SEEDS=0,1,2,3,4 sbatch scripts/slurm_real_series_study.sh
#SBATCH --job-name=real-series
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --array=0-17%6
#SBATCH --output=outputs/slurm/real_series-%A_%a.out
#SBATCH --error=outputs/slurm/real_series-%A_%a.err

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
USER_SEEDS="${SEEDS:-}"
source "$SCRIPT_DIR/server_env.sh"

if [[ -z "$USER_SEEDS" ]]; then
  SEEDS="${REAL_SERIES_SEEDS:-0,1,2,3,4,5,6,7,8,9}"
fi

if [[ "${REAL_SERIES_DRY_RUN:-0}" != "1" ]]; then
  if type module >/dev/null 2>&1; then
    module load anaconda3/latest
  fi
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV_NAME:-lqsqnn}"
  PY=python
  export PY
fi

METHODS_CSV="${REAL_SERIES_METHODS_CSV:-baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100}"
TASKS_CSV="${REAL_SERIES_TASKS_CSV:-ecg5000_beatcurve,solar_10min,pedestrian_counts}"
OUTPUT_ROOT="${REAL_SERIES_OUTPUT_ROOT:-$QRC_SCI_DIR/outputs/real_series_slurm}"
TRAIN_LENGTH="${REAL_SERIES_TRAIN_LENGTH:-$INDUSTRIAL_TRAIN_LENGTH}"
TEST_LENGTH="${REAL_SERIES_TEST_LENGTH:-$INDUSTRIAL_TEST_LENGTH}"
REAL_SERIES_PATIENCE="${REAL_SERIES_PATIENCE:-$FEEDBACK_PATIENCE}"
REAL_SERIES_VALIDATION_INTERVAL="${REAL_SERIES_VALIDATION_INTERVAL:-$FEEDBACK_VALIDATION_INTERVAL}"

IFS=',' read -r -a method_array <<< "$METHODS_CSV"
IFS=',' read -r -a task_array <<< "$TASKS_CSV"

array_index=${SLURM_ARRAY_TASK_ID:-0}
method_count=${#method_array[@]}
task_count=${#task_array[@]}
total_count=$((method_count * task_count))

if (( array_index < 0 || array_index >= total_count )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_index for $task_count tasks x $method_count methods." >&2
  echo "REAL_SERIES_TASKS_CSV=$TASKS_CSV" >&2
  echo "REAL_SERIES_METHODS_CSV=$METHODS_CSV" >&2
  exit 2
fi

task_index=$((array_index / method_count))
method_index=$((array_index % method_count))

task_name="${task_array[$task_index]//[[:space:]]/}"
method_name="${method_array[$method_index]//[[:space:]]/}"
if [[ -z "$task_name" || -z "$method_name" ]]; then
  echo "Empty task or method in real-series grid." >&2
  echo "REAL_SERIES_TASKS_CSV=$TASKS_CSV" >&2
  echo "REAL_SERIES_METHODS_CSV=$METHODS_CSV" >&2
  exit 2
fi

method_output_root="$OUTPUT_ROOT/by_method/$method_name"
method_log_root="$method_output_root/logs"
out_dir="$method_output_root/$task_name"
log_file="$method_log_root/${task_name}.log"

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$method_name"
  --seeds "$SEEDS"
  --datasets "$task_name"
  --task-label "$task_name"
  --output-dir "$out_dir"
  --train-length "$TRAIN_LENGTH"
  --test-length "$TEST_LENGTH"
  --patience "$REAL_SERIES_PATIENCE"
  --validation-interval "$REAL_SERIES_VALIDATION_INTERVAL"
  --ecg5000-cache-dir "$ECG5000_CACHE_DIR"
  --solar-10min-cache-dir "$SOLAR_10MIN_CACHE_DIR"
  --solar-10min-series-index "$SOLAR_10MIN_SERIES_INDEX"
  --solar-10min-start-index "$SOLAR_10MIN_START_INDEX"
  --pedestrian-counts-cache-dir "$PEDESTRIAN_COUNTS_CACHE_DIR"
  --pedestrian-counts-series-index "$PEDESTRIAN_COUNTS_SERIES_INDEX"
  --pedestrian-counts-start-index "$PEDESTRIAN_COUNTS_START_INDEX"
)

echo "Real-series Slurm job"
echo "Array index: $array_index"
echo "Task index: $task_index"
echo "Method index: $method_index"
echo "Method: $method_name"
echo "Task: $task_name"
echo "Output: $out_dir"
echo "REAL_SERIES_TASKS_CSV=$TASKS_CSV"
echo "REAL_SERIES_METHODS_CSV=$METHODS_CSV"
echo "REAL_SERIES_TRAIN_LENGTH=$TRAIN_LENGTH"
echo "REAL_SERIES_TEST_LENGTH=$TEST_LENGTH"
echo "REAL_SERIES_PATIENCE=$REAL_SERIES_PATIENCE"
echo "REAL_SERIES_VALIDATION_INTERVAL=$REAL_SERIES_VALIDATION_INTERVAL"
echo "ECG5000_CACHE_DIR=$ECG5000_CACHE_DIR"
echo "SOLAR_10MIN_CACHE_DIR=$SOLAR_10MIN_CACHE_DIR"
echo "SOLAR_10MIN_SERIES_INDEX=$SOLAR_10MIN_SERIES_INDEX"
echo "SOLAR_10MIN_START_INDEX=$SOLAR_10MIN_START_INDEX"
echo "PEDESTRIAN_COUNTS_CACHE_DIR=$PEDESTRIAN_COUNTS_CACHE_DIR"
echo "PEDESTRIAN_COUNTS_SERIES_INDEX=$PEDESTRIAN_COUNTS_SERIES_INDEX"
echo "PEDESTRIAN_COUNTS_START_INDEX=$PEDESTRIAN_COUNTS_START_INDEX"
echo "Command: ${cmd[*]}"

if [[ "${REAL_SERIES_DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run: not executing."
  exit 0
fi

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$out_dir/sweep_records.csv" ]]; then
  echo "Skipping $task_name/$method_name because $out_dir/sweep_records.csv already exists."
  exit 0
fi

mkdir -p "$QRC_SCI_DIR/outputs/slurm" "$out_dir" "$method_log_root"

{
  echo "Started: $(date)"
  server_check_python_dependencies
  "${cmd[@]}"
  echo "Finished: $(date)"
} 2>&1 | tee "$log_file"
