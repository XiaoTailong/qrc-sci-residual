#!/usr/bin/env bash
# Noise diagnostic for the hard synthetic nonlinear multiscale time-series task.
#
# Default layout: 4 noise conditions x 3 QRC methods = 12 array tasks.
# Conditions:
#   clean_exact: q=0, exact expectation readout/feedback
#   shots2048: q=0, finite measurement shots S=2048
#   depol_q002_mc64: depolarizing q=0.02, MC=64, exact measurement
#   depol_q002_mc64_shots2048: q=0.02, MC=64, finite shots S=2048
#
# Submit:
#   sbatch scripts/slurm_synthetic_hard_noise.sh
#
# Useful overrides:
#   SYNTH_NOISE_SEEDS=0 \
#   SYNTH_NOISE_CONDITIONS="clean_exact shots2048" \
#   sbatch --array=0-5%6 scripts/slurm_synthetic_hard_noise.sh
#
#   SYNTH_NOISE_SHOTS=8192 \
#   SYNTH_NOISE_DEPOLARIZING_PROB=0.02 \
#   SYNTH_NOISE_MC_SAMPLES=64 \
#   sbatch scripts/slurm_synthetic_hard_noise.sh
#SBATCH --job-name=qrc-synth-noise
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --array=0-11%9
#SBATCH --output=outputs/slurm/synth_noise_%A_%a.out
#SBATCH --error=outputs/slurm/synth_noise_%A_%a.err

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

SYNTH_NOISE_TASK=${SYNTH_NOISE_TASK:-synthetic_nmts_hard}
SYNTH_NOISE_METHODS=${SYNTH_NOISE_METHODS:-"baseline residual_onestep gms_rfc"}
SYNTH_NOISE_SEEDS=${SYNTH_NOISE_SEEDS:-"0"}
SYNTH_NOISE_CONDITIONS=${SYNTH_NOISE_CONDITIONS:-"clean_exact shots2048 depol_q002_mc64 depol_q002_mc64_shots2048"}
SYNTH_NOISE_SHOTS=${SYNTH_NOISE_SHOTS:-2048}
SYNTH_NOISE_DEPOLARIZING_PROB=${SYNTH_NOISE_DEPOLARIZING_PROB:-0.02}
SYNTH_NOISE_MC_SAMPLES=${SYNTH_NOISE_MC_SAMPLES:-64}
SYNTH_NOISE_READOUT_RIDGE_BETA=${SYNTH_NOISE_READOUT_RIDGE_BETA:-$READOUT_RIDGE_BETA}
SYNTH_NOISE_SPLIT_GROUPS=${SYNTH_NOISE_SPLIT_GROUPS:-$QRC_SHOT_SPLIT_GROUPS}
SYNTH_NOISE_OUTPUT_ROOT=${SYNTH_NOISE_OUTPUT_ROOT:-"$QRC_SCI_DIR/outputs/server_synthetic_nmts_hard_noise_seed0"}

read -r -a condition_values <<< "$SYNTH_NOISE_CONDITIONS"
read -r -a method_values <<< "$SYNTH_NOISE_METHODS"

array_id=${SLURM_ARRAY_TASK_ID:-0}
num_methods=${#method_values[@]}
num_conditions=${#condition_values[@]}
total_tasks=$((num_methods * num_conditions))

if (( array_id < 0 || array_id >= total_tasks )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_id for $total_tasks synthetic-noise tasks." >&2
  echo "SYNTH_NOISE_CONDITIONS=$SYNTH_NOISE_CONDITIONS" >&2
  echo "SYNTH_NOISE_METHODS=$SYNTH_NOISE_METHODS" >&2
  exit 2
fi

condition_index=$((array_id / num_methods))
method_index=$((array_id % num_methods))
condition=${condition_values[$condition_index]}
method=${method_values[$method_index]}

depolarizing_prob=0.0
mc_samples=1
shot_label=exact

case "$condition" in
  clean_exact)
    ;;
  shots2048)
    shot_label="$SYNTH_NOISE_SHOTS"
    ;;
  depol_q002_mc64)
    depolarizing_prob="$SYNTH_NOISE_DEPOLARIZING_PROB"
    mc_samples="$SYNTH_NOISE_MC_SAMPLES"
    ;;
  depol_q002_mc64_shots2048)
    depolarizing_prob="$SYNTH_NOISE_DEPOLARIZING_PROB"
    mc_samples="$SYNTH_NOISE_MC_SAMPLES"
    shot_label="$SYNTH_NOISE_SHOTS"
    ;;
  *)
    echo "Unknown SYNTH_NOISE condition: $condition" >&2
    echo "Allowed: clean_exact shots2048 depol_q002_mc64 depol_q002_mc64_shots2048" >&2
    exit 2
    ;;
esac

task_label="${SYNTH_NOISE_TASK}_${condition}_seed${SYNTH_NOISE_SEEDS//,/p}"
output_dir="$SYNTH_NOISE_OUTPUT_ROOT/by_condition/$condition/by_method/$method/$SYNTH_NOISE_TASK"
log_dir="$SYNTH_NOISE_OUTPUT_ROOT/by_condition/$condition/by_method/$method/logs"
log_file="$log_dir/${SYNTH_NOISE_TASK}.log"
mkdir -p "$output_dir" "$log_dir" "$QRC_SCI_DIR/outputs/slurm"

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$output_dir/sweep_records.csv" ]]; then
  echo "Skipping because $output_dir/sweep_records.csv already exists."
  exit 0
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --datasets "$SYNTH_NOISE_TASK"
  --methods "$method"
  --seeds "$SYNTH_NOISE_SEEDS"
  --task-label "$task_label"
  --output-dir "$output_dir"
  --qrc-depolarizing-prob "$depolarizing_prob"
  --qrc-noise-mc-samples "$mc_samples"
  --readout-ridge-beta "$SYNTH_NOISE_READOUT_RIDGE_BETA"
  --feedback-filter none
  --validation-interval "$FEEDBACK_VALIDATION_INTERVAL"
  --patience "$FEEDBACK_PATIENCE"
)

if [[ "$shot_label" != "exact" ]]; then
  cmd+=(--qrc-measurement-shots "$shot_label")
  cmd+=(--qrc-shot-split-groups "$SYNTH_NOISE_SPLIT_GROUPS")
fi

if [[ -n "$FEEDBACK_EMA_ALPHA" ]]; then
  cmd+=(--feedback-ema-alpha "$FEEDBACK_EMA_ALPHA")
fi

{
  echo "Synthetic hard-task QRC noise diagnostic"
  echo "Started: $(date)"
  echo "Task: $SYNTH_NOISE_TASK"
  echo "Condition: $condition"
  echo "Method: $method"
  echo "Seeds: $SYNTH_NOISE_SEEDS"
  echo "Depolarizing probability: $depolarizing_prob"
  echo "MC samples: $mc_samples"
  echo "Shot label: $shot_label"
  echo "Shot split groups: $SYNTH_NOISE_SPLIT_GROUPS"
  echo "Readout ridge beta: $SYNTH_NOISE_READOUT_RIDGE_BETA"
  echo "Feedback filter: none"
  echo "Output: $output_dir"
  echo "CPU threads per task: $SLURM_CPU_THREADS"
  server_check_python_dependencies
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
  echo "Results: $output_dir/sweep_records.csv"
} 2>&1 | tee "$log_file"
