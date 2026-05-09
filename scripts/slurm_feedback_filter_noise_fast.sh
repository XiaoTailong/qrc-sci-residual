#!/usr/bin/env bash
# High-throughput variant of slurm_feedback_filter_noise.sh.
#
# This script keeps the same 7 filter settings x 3 QRC methods experiment, but
# uses fewer CPU threads per task and higher array concurrency. The current
# learned-feedback workload is dominated by Python/TensorCircuit step overhead
# and small N=8 kernels, so running more independent array cells is usually
# faster than giving each cell 10 CPU threads.
#
# Submit:
#   sbatch scripts/slurm_feedback_filter_noise_fast.sh
#
# Useful overrides:
#   FEEDBACK_FILTER_SEEDS=0 \
#   FEEDBACK_FILTER_SHOTS=2048 \
#   FEEDBACK_FILTER_OUTPUT_ROOT=outputs/server_feedback_filter_fast_s2048_seed0 \
#   sbatch scripts/slurm_feedback_filter_noise_fast.sh
#SBATCH --job-name=qrc-fb-filter-fast
#SBATCH --partition=normal
#SBATCH --time=3-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --array=0-20%21
#SBATCH --output=outputs/slurm/fb_filter_fast_%A_%a.out
#SBATCH --error=outputs/slurm/fb_filter_fast_%A_%a.err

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

FEEDBACK_FILTER_TASK=${FEEDBACK_FILTER_TASK:-"ising_dt030"}
FEEDBACK_FILTER_METHODS=${FEEDBACK_FILTER_METHODS:-"baseline residual_onestep gms_rfc"}
FEEDBACK_FILTER_SEEDS=${FEEDBACK_FILTER_SEEDS:-"0"}
FEEDBACK_FILTER_SHOTS=${FEEDBACK_FILTER_SHOTS:-2048}
FEEDBACK_FILTER_DEPOLARIZING_PROB=${FEEDBACK_FILTER_DEPOLARIZING_PROB:-0.0}
FEEDBACK_FILTER_MC_SAMPLES=${FEEDBACK_FILTER_MC_SAMPLES:-1}
FEEDBACK_FILTER_READOUT_RIDGE_BETA=${FEEDBACK_FILTER_READOUT_RIDGE_BETA:-$READOUT_RIDGE_BETA}
FEEDBACK_FILTER_OUTPUT_ROOT=${FEEDBACK_FILTER_OUTPUT_ROOT:-"$QRC_SCI_DIR/outputs/server_feedback_filter_fast_ising_dt030_s${FEEDBACK_FILTER_SHOTS}_seed0"}

filter_labels=(
  none
  observer_p1e-4
  observer_p1e-3
  observer_p1e-2
  deadband_c1
  deadband_c2
  deadband_c3
)
filter_modes=(
  none
  observer
  observer
  observer
  deadband
  deadband
  deadband
)
filter_process_vars=(
  1e-3
  1e-4
  1e-3
  1e-2
  1e-3
  1e-3
  1e-3
)
filter_deadband_cs=(
  2.0
  2.0
  2.0
  2.0
  1.0
  2.0
  3.0
)

read -r -a method_values <<< "$FEEDBACK_FILTER_METHODS"

array_id=${SLURM_ARRAY_TASK_ID:-0}
num_methods=${#method_values[@]}
num_filters=${#filter_labels[@]}
total_tasks=$((num_methods * num_filters))

if (( array_id < 0 || array_id >= total_tasks )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=$array_id for $total_tasks feedback-filter tasks." >&2
  exit 2
fi

filter_index=$((array_id / num_methods))
method_index=$((array_id % num_methods))
filter_label=${filter_labels[$filter_index]}
filter_mode=${filter_modes[$filter_index]}
filter_process_var=${filter_process_vars[$filter_index]}
filter_deadband_c=${filter_deadband_cs[$filter_index]}
method=${method_values[$method_index]}

if [[ "$FEEDBACK_FILTER_TASK" != "ising_dt030" ]]; then
  echo "This script currently supports FEEDBACK_FILTER_TASK=ising_dt030 only." >&2
  exit 2
fi

output_dir="$FEEDBACK_FILTER_OUTPUT_ROOT/by_filter/$filter_label/by_method/$method/$FEEDBACK_FILTER_TASK"
log_dir="$FEEDBACK_FILTER_OUTPUT_ROOT/by_filter/$filter_label/by_method/$method/logs"
log_file="$log_dir/${FEEDBACK_FILTER_TASK}.log"
mkdir -p "$output_dir" "$log_dir" "$QRC_SCI_DIR/outputs/slurm"

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$output_dir/sweep_records.csv" ]]; then
  echo "Skipping because $output_dir/sweep_records.csv already exists."
  exit 0
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$method"
  --seeds "$FEEDBACK_FILTER_SEEDS"
  --task-label "$FEEDBACK_FILTER_TASK"
  --output-dir "$output_dir"
  --qrc-depolarizing-prob "$FEEDBACK_FILTER_DEPOLARIZING_PROB"
  --qrc-noise-mc-samples "$FEEDBACK_FILTER_MC_SAMPLES"
  --qrc-measurement-shots "$FEEDBACK_FILTER_SHOTS"
  --readout-ridge-beta "$FEEDBACK_FILTER_READOUT_RIDGE_BETA"
  --feedback-filter "$filter_mode"
  --feedback-filter-process-var "$filter_process_var"
  --feedback-filter-deadband-c "$filter_deadband_c"
  --datasets ising_nonintegrable
  --ising-time-step 0.3
  --validation-interval "$FEEDBACK_VALIDATION_INTERVAL"
  --patience "$FEEDBACK_PATIENCE"
)

if [[ -n "$FEEDBACK_EMA_ALPHA" ]]; then
  cmd+=(--feedback-ema-alpha "$FEEDBACK_EMA_ALPHA")
fi

{
  echo "High-throughput measurement-aware feedback-filter job"
  echo "Started: $(date)"
  echo "Task: $FEEDBACK_FILTER_TASK"
  echo "Method: $method"
  echo "Filter label: $filter_label"
  echo "Filter mode: $filter_mode"
  echo "Filter process var: $filter_process_var"
  echo "Filter deadband c: $filter_deadband_c"
  echo "Shots: $FEEDBACK_FILTER_SHOTS"
  echo "Depolarizing probability: $FEEDBACK_FILTER_DEPOLARIZING_PROB"
  echo "MC samples: $FEEDBACK_FILTER_MC_SAMPLES"
  echo "Seeds: $FEEDBACK_FILTER_SEEDS"
  echo "Readout ridge beta: $FEEDBACK_FILTER_READOUT_RIDGE_BETA"
  echo "Output: $output_dir"
  echo "CPU threads per task: $SLURM_CPU_THREADS"
  echo "Array concurrency: 21"
  server_check_python_dependencies
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
  echo "Results: $output_dir/sweep_records.csv"
} 2>&1 | tee "$log_file"
