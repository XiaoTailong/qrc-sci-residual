#!/usr/bin/env bash
# Four-quadrant finite-shot ablation for QRC feedback vs readout noise.
#
# Default layout: 4 ablation conditions x 3 QRC methods = 12 array tasks.
# Conditions:
#   exact_fb_exact_ro: exact feedback, exact readout
#   exact_fb_noisy_ro: exact feedback, finite-shot readout
#   noisy_fb_exact_ro: finite-shot feedback, exact readout
#   noisy_fb_noisy_ro: finite-shot feedback, finite-shot readout
#
# Submit:
#   sbatch scripts/slurm_readout_feedback_ablation.sh
#
# Useful overrides:
#   RF_ABLATION_TASK=ising_nonintegrable RF_ABLATION_TASK_LABEL=ising_dt030 \
#   sbatch scripts/slurm_readout_feedback_ablation.sh
#
#   RF_ABLATION_TASK=synthetic_nmts_hard RF_ABLATION_SHOTS=2048 \
#   sbatch scripts/slurm_readout_feedback_ablation.sh
#SBATCH --job-name=qrc-rf-ablate
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --array=0-11%9
#SBATCH --output=outputs/slurm/rf_ablation_%A_%a.out
#SBATCH --error=outputs/slurm/rf_ablation_%A_%a.err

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
export JAX_PLATFORM_NAME=${JAX_PLATFORM_NAME:-cpu}
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}
export XLA_FLAGS=${XLA_FLAGS:-"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPU_THREADS"}

RF_ABLATION_TASK=${RF_ABLATION_TASK:-synthetic_nmts_hard}
RF_ABLATION_TASK_LABEL=${RF_ABLATION_TASK_LABEL:-$RF_ABLATION_TASK}
RF_ABLATION_METHODS=${RF_ABLATION_METHODS:-"baseline residual_onestep gms_rfc"}
RF_ABLATION_SEEDS=${RF_ABLATION_SEEDS:-"0"}
RF_ABLATION_CONDITIONS=${RF_ABLATION_CONDITIONS:-"exact_fb_exact_ro exact_fb_noisy_ro noisy_fb_exact_ro noisy_fb_noisy_ro"}
RF_ABLATION_SHOTS=${RF_ABLATION_SHOTS:-2048}
RF_ABLATION_DEPOLARIZING_PROB=${RF_ABLATION_DEPOLARIZING_PROB:-0.0}
RF_ABLATION_MC_SAMPLES=${RF_ABLATION_MC_SAMPLES:-1}
RF_ABLATION_READOUT_RIDGE_BETA=${RF_ABLATION_READOUT_RIDGE_BETA:-$READOUT_RIDGE_BETA}
RF_ABLATION_OUTPUT_ROOT=${RF_ABLATION_OUTPUT_ROOT:-"$QRC_SCI_DIR/outputs/server_readout_feedback_ablation_${RF_ABLATION_TASK_LABEL}_s${RF_ABLATION_SHOTS}_seed0"}

read -r -a condition_values <<< "$RF_ABLATION_CONDITIONS"
read -r -a method_values <<< "$RF_ABLATION_METHODS"

array_id=${SLURM_ARRAY_TASK_ID:-0}
num_methods=${#method_values[@]}
num_conditions=${#condition_values[@]}
total_tasks=$((num_methods * num_conditions))

if (( array_id < 0 || array_id >= total_tasks )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_id for $total_tasks readout/feedback ablation tasks." >&2
  echo "RF_ABLATION_CONDITIONS=$RF_ABLATION_CONDITIONS" >&2
  echo "RF_ABLATION_METHODS=$RF_ABLATION_METHODS" >&2
  exit 2
fi

condition_index=$((array_id / num_methods))
method_index=$((array_id % num_methods))
condition=${condition_values[$condition_index]}
method=${method_values[$method_index]}

feedback_shots=exact
readout_shots=exact

case "$condition" in
  exact_fb_exact_ro)
    ;;
  exact_fb_noisy_ro)
    readout_shots="$RF_ABLATION_SHOTS"
    ;;
  noisy_fb_exact_ro)
    feedback_shots="$RF_ABLATION_SHOTS"
    ;;
  noisy_fb_noisy_ro)
    feedback_shots="$RF_ABLATION_SHOTS"
    readout_shots="$RF_ABLATION_SHOTS"
    ;;
  *)
    echo "Unknown RF_ABLATION condition: $condition" >&2
    echo "Allowed: exact_fb_exact_ro exact_fb_noisy_ro noisy_fb_exact_ro noisy_fb_noisy_ro" >&2
    exit 2
    ;;
esac

task_label="${RF_ABLATION_TASK_LABEL}_${condition}_seed${RF_ABLATION_SEEDS//,/p}"
output_dir="$RF_ABLATION_OUTPUT_ROOT/by_condition/$condition/by_method/$method/$RF_ABLATION_TASK_LABEL"
log_dir="$RF_ABLATION_OUTPUT_ROOT/by_condition/$condition/by_method/$method/logs"
log_file="$log_dir/${RF_ABLATION_TASK_LABEL}.log"
mkdir -p "$output_dir" "$log_dir" "$QRC_SCI_DIR/outputs/slurm"

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$output_dir/sweep_records.csv" ]]; then
  echo "Skipping because $output_dir/sweep_records.csv already exists."
  exit 0
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --datasets "$RF_ABLATION_TASK"
  --methods "$method"
  --seeds "$RF_ABLATION_SEEDS"
  --task-label "$task_label"
  --output-dir "$output_dir"
  --qrc-depolarizing-prob "$RF_ABLATION_DEPOLARIZING_PROB"
  --qrc-noise-mc-samples "$RF_ABLATION_MC_SAMPLES"
  --readout-ridge-beta "$RF_ABLATION_READOUT_RIDGE_BETA"
  --feedback-filter none
  --validation-interval "$FEEDBACK_VALIDATION_INTERVAL"
  --patience "$FEEDBACK_PATIENCE"
)

if [[ "$feedback_shots" != "exact" ]]; then
  cmd+=(--qrc-feedback-measurement-shots "$feedback_shots")
fi
if [[ "$readout_shots" != "exact" ]]; then
  cmd+=(--qrc-readout-measurement-shots "$readout_shots")
fi

if [[ "$RF_ABLATION_TASK_LABEL" == "ising_dt030" ]]; then
  cmd+=(--ising-time-step 0.3)
elif [[ "$RF_ABLATION_TASK_LABEL" == "ising_dt080" ]]; then
  cmd+=(--ising-time-step 0.8)
fi

if [[ -n "$FEEDBACK_EMA_ALPHA" ]]; then
  cmd+=(--feedback-ema-alpha "$FEEDBACK_EMA_ALPHA")
fi

{
  echo "QRC readout/feedback finite-shot ablation"
  echo "Started: $(date)"
  echo "Task: $RF_ABLATION_TASK"
  echo "Task label: $RF_ABLATION_TASK_LABEL"
  echo "Condition: $condition"
  echo "Method: $method"
  echo "Seeds: $RF_ABLATION_SEEDS"
  echo "Feedback shots: $feedback_shots"
  echo "Readout shots: $readout_shots"
  echo "Depolarizing probability: $RF_ABLATION_DEPOLARIZING_PROB"
  echo "MC samples: $RF_ABLATION_MC_SAMPLES"
  echo "Readout ridge beta: $RF_ABLATION_READOUT_RIDGE_BETA"
  echo "Output: $output_dir"
  echo "CPU threads per task: $SLURM_CPU_THREADS"
  server_check_python_dependencies
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
  echo "Results: $output_dir/sweep_records.csv"
} 2>&1 | tee "$log_file"
