#!/usr/bin/env bash
# Run a clean long-range XY alpha sweep as an alpha x dt x method array.
#
# Default grid:
#   alpha: 0.5, 1.0, 1.5, 2.5
#   dt:    0.3, 0.6
#   methods: baseline, residual_onestep, gms_rfc, esn_10, esn_50, esn_100
#
# Array mapping is alpha/dt-major:
#   combo_index = array_id / n_methods
#   method_index = array_id % n_methods
#   alpha_index = combo_index / n_dt
#   dt_index = combo_index % n_dt
#
# Submit the default 4 x 2 x 6 sweep:
#   sbatch scripts/slurm_long_xy_alpha_sweep.sh
#
# Dry-run one array element locally:
#   LONG_XY_ALPHA_SWEEP_DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 \
#     bash scripts/slurm_long_xy_alpha_sweep.sh
#
# Override the grid. Remember to adjust --array if the total size changes:
#   LONG_XY_ALPHA_VALUES_CSV=0.5,1.0,2.0 LONG_XY_DT_VALUES_CSV=0.3 \
#     sbatch --array=0-17%6 scripts/slurm_long_xy_alpha_sweep.sh
#SBATCH --job-name=long-xy-alpha
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --array=0-47%6
#SBATCH --output=outputs/slurm/long_xy_alpha-%A_%a.out
#SBATCH --error=outputs/slurm/long_xy_alpha-%A_%a.err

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

tag_number() {
  local tag="${1//[[:space:]]/}"
  tag="${tag/#-/m}"
  tag="${tag//./p}"
  tag="${tag//+/}"
  echo "$tag"
}

SCRIPT_DIR="$(resolve_script_dir)" || {
  echo "Could not locate server_env.sh. Submit from qrc_sci_residual/ or set QRC_SCI_DIR=/path/to/qrc_sci_residual." >&2
  exit 2
}
source "$SCRIPT_DIR/server_env.sh"

if [[ "${LONG_XY_ALPHA_SWEEP_DRY_RUN:-0}" != "1" ]]; then
  if type module >/dev/null 2>&1; then
    module load anaconda3/latest
  fi
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV_NAME:-lqsqnn}"
  PY=python
  export PY
fi

METHODS_CSV="${LONG_XY_METHODS_CSV:-baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100}"
ALPHAS_CSV="${LONG_XY_ALPHA_VALUES_CSV:-0.5,1.0,1.5,2.5}"
DTS_CSV="${LONG_XY_DT_VALUES_CSV:-0.3,0.6}"
IFS=',' read -r -a method_array <<< "$METHODS_CSV"
IFS=',' read -r -a alpha_array <<< "$ALPHAS_CSV"
IFS=',' read -r -a dt_array <<< "$DTS_CSV"

array_index=${SLURM_ARRAY_TASK_ID:-0}
method_count=${#method_array[@]}
alpha_count=${#alpha_array[@]}
dt_count=${#dt_array[@]}
combo_count=$((alpha_count * dt_count))
total_count=$((combo_count * method_count))

if (( array_index < 0 || array_index >= total_count )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_index for $alpha_count alphas x $dt_count dts x $method_count methods." >&2
  echo "LONG_XY_ALPHA_VALUES_CSV=$ALPHAS_CSV" >&2
  echo "LONG_XY_DT_VALUES_CSV=$DTS_CSV" >&2
  echo "LONG_XY_METHODS_CSV=$METHODS_CSV" >&2
  exit 2
fi

combo_index=$((array_index / method_count))
method_index=$((array_index % method_count))
alpha_index=$((combo_index / dt_count))
dt_index=$((combo_index % dt_count))

method_name="${method_array[$method_index]//[[:space:]]/}"
alpha_value="${alpha_array[$alpha_index]//[[:space:]]/}"
dt_value="${dt_array[$dt_index]//[[:space:]]/}"
if [[ -z "$method_name" || -z "$alpha_value" || -z "$dt_value" ]]; then
  echo "Empty method, alpha, or dt in sweep grid." >&2
  echo "LONG_XY_ALPHA_VALUES_CSV=$ALPHAS_CSV" >&2
  echo "LONG_XY_DT_VALUES_CSV=$DTS_CSV" >&2
  echo "LONG_XY_METHODS_CSV=$METHODS_CSV" >&2
  exit 2
fi

alpha_tag="$(tag_number "$alpha_value")"
dt_tag="$(tag_number "$dt_value")"
task_label="long_xy_alpha${alpha_tag}_dt${dt_tag}_s50"

sweep_gamma="${LONG_XY_ALPHA_SWEEP_GAMMA:-0.8}"
sweep_field="${LONG_XY_ALPHA_SWEEP_FIELD:-0.3}"
sweep_initial_state="${LONG_XY_ALPHA_SWEEP_INITIAL_STATE:-domain_wall}"
sweep_observable="${LONG_XY_ALPHA_SWEEP_OBSERVABLE:-site0_z}"
sweep_coupling="${LONG_XY_ALPHA_SWEEP_COUPLING:-1.0}"
sweep_patience="${LONG_XY_ALPHA_SWEEP_PATIENCE:-$FEEDBACK_PATIENCE}"
sweep_validation_interval="${LONG_XY_ALPHA_SWEEP_VALIDATION_INTERVAL:-$FEEDBACK_VALIDATION_INTERVAL}"

method_output_root="$SERVER_OUTPUT_ROOT/by_method/$method_name"
method_log_root="$method_output_root/logs"
out_dir="$method_output_root/$task_label"
log_file="$method_log_root/${task_label}.log"

# Command includes: --datasets long_range_xy --task-label "$task_label"
cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$method_name"
  --seeds "$SEEDS"
  --datasets long_range_xy
  --task-label "$task_label"
  --output-dir "$out_dir"
  --train-length "$LONG_XY_TRAIN_LENGTH"
  --test-length "$LONG_XY_TEST_LENGTH"
  --patience "$sweep_patience"
  --validation-interval "$sweep_validation_interval"
  --long-xy-n-spins "$LONG_XY_N_SPINS"
  --long-xy-alpha "$alpha_value"
  --long-xy-gamma "$sweep_gamma"
  --long-xy-field "$sweep_field"
  --long-xy-coupling "$sweep_coupling"
  --long-xy-time-step "$dt_value"
  --long-xy-initial-state "$sweep_initial_state"
  --long-xy-observable "$sweep_observable"
)

echo "Long-range XY alpha sweep Slurm job"
echo "Array index: $array_index"
echo "Alpha index: $alpha_index"
echo "dt index: $dt_index"
echo "Method index: $method_index"
echo "Method: $method_name"
echo "Task label: $task_label"
echo "Output: $out_dir"
echo "LONG_XY_ALPHA_VALUES_CSV=$ALPHAS_CSV"
echo "LONG_XY_DT_VALUES_CSV=$DTS_CSV"
echo "LONG_XY_METHODS_CSV=$METHODS_CSV"
echo "LONG_XY_N_SPINS=$LONG_XY_N_SPINS"
echo "LONG_XY_ALPHA=$alpha_value"
echo "LONG_XY_GAMMA=$sweep_gamma"
echo "LONG_XY_FIELD=$sweep_field"
echo "LONG_XY_TIME_STEP=$dt_value"
echo "LONG_XY_INITIAL_STATE=$sweep_initial_state"
echo "LONG_XY_OBSERVABLE=$sweep_observable"
echo "LONG_XY_ALPHA_SWEEP_PATIENCE=$sweep_patience"
echo "LONG_XY_ALPHA_SWEEP_VALIDATION_INTERVAL=$sweep_validation_interval"
echo "Command: ${cmd[*]}"

if [[ "${LONG_XY_ALPHA_SWEEP_DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run: not executing."
  exit 0
fi

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$out_dir/sweep_records.csv" ]]; then
  echo "Skipping $task_label because $out_dir/sweep_records.csv already exists."
  exit 0
fi

mkdir -p "$QRC_SCI_DIR/outputs/slurm" "$out_dir" "$method_log_root"

{
  echo "Started: $(date)"
  server_check_python_dependencies
  "${cmd[@]}"
  echo "Finished: $(date)"
} 2>&1 | tee "$log_file"
