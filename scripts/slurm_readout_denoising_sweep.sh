#!/usr/bin/env bash
# Readout-feature denoising diagnostic for finite-shot QRC.
#
# This sweep borrows the finite-sampling mitigation idea from SVD/signal-filter
# QRC studies: keep the QRC dynamics fixed, but denoise reservoir activations
# before fitting the linear readout.
#
# Default layout: 5 shot settings x 6 denoising settings x 3 methods = 90
# array tasks.
#
# Submit:
#   sbatch scripts/slurm_readout_denoising_sweep.sh
#
# Useful overrides:
#   READOUT_DENOISE_SEEDS=0 \
#   READOUT_DENOISE_SHOTS="exact 2048 131072 1048576 16777216" \
#   sbatch scripts/slurm_readout_denoising_sweep.sh
#SBATCH --job-name=qrc-readout-denoise
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --array=0-89%15
#SBATCH --output=outputs/slurm/readout_denoise_%A_%a.out
#SBATCH --error=outputs/slurm/readout_denoise_%A_%a.err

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

READOUT_DENOISE_TASK=${READOUT_DENOISE_TASK:-"ising_dt030"}
READOUT_DENOISE_METHODS=${READOUT_DENOISE_METHODS:-"baseline residual_onestep gms_rfc"}
READOUT_DENOISE_SEEDS=${READOUT_DENOISE_SEEDS:-"0"}
READOUT_DENOISE_SHOTS=${READOUT_DENOISE_SHOTS:-"exact 2048 131072 1048576 16777216"}
READOUT_DENOISE_VALUES=${READOUT_DENOISE_VALUES:-"none ema_a0.1 ema_a0.3 pca_k2 pca_k4 pca_k6"}
READOUT_DENOISE_DEPOLARIZING_PROB=${READOUT_DENOISE_DEPOLARIZING_PROB:-0.0}
READOUT_DENOISE_MC_SAMPLES=${READOUT_DENOISE_MC_SAMPLES:-1}
READOUT_DENOISE_READOUT_RIDGE_BETA=${READOUT_DENOISE_READOUT_RIDGE_BETA:-0.0}
READOUT_DENOISE_OUTPUT_ROOT=${READOUT_DENOISE_OUTPUT_ROOT:-"$QRC_SCI_DIR/outputs/server_readout_denoising_ising_dt030_seed0"}

read -r -a shot_values <<< "$READOUT_DENOISE_SHOTS"
read -r -a denoise_values <<< "$READOUT_DENOISE_VALUES"
read -r -a method_values <<< "$READOUT_DENOISE_METHODS"

array_id=${SLURM_ARRAY_TASK_ID:-0}
num_methods=${#method_values[@]}
num_denoise=${#denoise_values[@]}
num_shots=${#shot_values[@]}
total_tasks=$((num_methods * num_denoise * num_shots))

if (( array_id < 0 || array_id >= total_tasks )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_id for $total_tasks readout-denoising tasks." >&2
  echo "READOUT_DENOISE_SHOTS=$READOUT_DENOISE_SHOTS" >&2
  echo "READOUT_DENOISE_VALUES=$READOUT_DENOISE_VALUES" >&2
  echo "READOUT_DENOISE_METHODS=$READOUT_DENOISE_METHODS" >&2
  exit 2
fi

shot_index=$((array_id / (num_methods * num_denoise)))
remainder=$((array_id % (num_methods * num_denoise)))
denoise_index=$((remainder / num_methods))
method_index=$((remainder % num_methods))

shot_label=${shot_values[$shot_index]}
denoise_label=${denoise_values[$denoise_index]}
method=${method_values[$method_index]}

readout_denoise=none
readout_ema_alpha=0.3
readout_pca_components=4
case "$denoise_label" in
  none)
    readout_denoise=none
    ;;
  ema_a0.1)
    readout_denoise=ema
    readout_ema_alpha=0.1
    ;;
  ema_a0.3)
    readout_denoise=ema
    readout_ema_alpha=0.3
    ;;
  pca_k2)
    readout_denoise=pca
    readout_pca_components=2
    ;;
  pca_k4)
    readout_denoise=pca
    readout_pca_components=4
    ;;
  pca_k6)
    readout_denoise=pca
    readout_pca_components=6
    ;;
  *)
    echo "Unsupported denoise label: $denoise_label" >&2
    exit 2
    ;;
esac

if [[ "$READOUT_DENOISE_TASK" != "ising_dt030" ]]; then
  echo "This script currently supports READOUT_DENOISE_TASK=ising_dt030 only." >&2
  exit 2
fi

output_dir="$READOUT_DENOISE_OUTPUT_ROOT/by_shots/s${shot_label}/by_denoise/$denoise_label/by_method/$method/$READOUT_DENOISE_TASK"
log_dir="$READOUT_DENOISE_OUTPUT_ROOT/by_shots/s${shot_label}/by_denoise/$denoise_label/by_method/$method/logs"
log_file="$log_dir/${READOUT_DENOISE_TASK}.log"
mkdir -p "$output_dir" "$log_dir" "$QRC_SCI_DIR/outputs/slurm"

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$output_dir/sweep_records.csv" ]]; then
  echo "Skipping because $output_dir/sweep_records.csv already exists."
  exit 0
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$method"
  --seeds "$READOUT_DENOISE_SEEDS"
  --task-label "$READOUT_DENOISE_TASK"
  --output-dir "$output_dir"
  --qrc-depolarizing-prob "$READOUT_DENOISE_DEPOLARIZING_PROB"
  --qrc-noise-mc-samples "$READOUT_DENOISE_MC_SAMPLES"
  --readout-ridge-beta "$READOUT_DENOISE_READOUT_RIDGE_BETA"
  --feedback-filter none
  --readout-denoise "$readout_denoise"
  --readout-ema-alpha "$readout_ema_alpha"
  --readout-pca-components "$readout_pca_components"
  --datasets ising_nonintegrable
  --ising-time-step 0.3
  --validation-interval "$FEEDBACK_VALIDATION_INTERVAL"
  --patience "$FEEDBACK_PATIENCE"
)

if [[ "$shot_label" != "exact" ]]; then
  cmd+=(--qrc-measurement-shots "$shot_label")
fi

if [[ -n "$FEEDBACK_EMA_ALPHA" ]]; then
  cmd+=(--feedback-ema-alpha "$FEEDBACK_EMA_ALPHA")
fi

{
  echo "Readout-feature denoising diagnostic"
  echo "Started: $(date)"
  echo "Task: $READOUT_DENOISE_TASK"
  echo "Method: $method"
  echo "Shot label: $shot_label"
  echo "Denoise label: $denoise_label"
  echo "Readout denoise: $readout_denoise"
  echo "Readout EMA alpha: $readout_ema_alpha"
  echo "Readout PCA components: $readout_pca_components"
  echo "Seeds: $READOUT_DENOISE_SEEDS"
  echo "Depolarizing probability: $READOUT_DENOISE_DEPOLARIZING_PROB"
  echo "MC samples: $READOUT_DENOISE_MC_SAMPLES"
  echo "Readout ridge beta: $READOUT_DENOISE_READOUT_RIDGE_BETA"
  echo "Output: $output_dir"
  echo "CPU threads per task: $SLURM_CPU_THREADS"
  server_check_python_dependencies
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
  echo "Results: $output_dir/sweep_records.csv"
} 2>&1 | tee "$log_file"
