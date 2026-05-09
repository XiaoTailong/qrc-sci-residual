#!/usr/bin/env bash
#SBATCH --job-name=qrc-longseq
#SBATCH --partition=normal
#SBATCH --time=5-00:00
#SBATCH -N 1
#SBATCH --nodelist=cn2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=20G
#SBATCH --array=0-17%9
#SBATCH --output=outputs/slurm/longseq-%A_%a.out
#SBATCH --error=outputs/slurm/longseq-%A_%a.err

# Long controlled-data experiment for paper subsections.
# Defaults cover the controllable toy and Ising tasks with 10 seeds,
# train_length=3000, and long prediction horizons.
set -euo pipefail

resolve_project_root() {
  local candidate
  if [[ -n "${QRC_SCI_DIR:-}" && -f "$QRC_SCI_DIR/scripts/run_main_comparison.py" ]]; then
    cd "$QRC_SCI_DIR"
    pwd
    return 0
  fi
  if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/run_main_comparison.py" ]]; then
    cd "$SLURM_SUBMIT_DIR"
    pwd
    return 0
  fi
  candidate="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  if [[ -f "$candidate/scripts/run_main_comparison.py" ]]; then
    cd "$candidate"
    pwd
    return 0
  fi
  return 1
}

QRC_SCI_DIR="$(resolve_project_root)" || {
  echo "Could not locate qrc_sci_residual project root." >&2
  exit 2
}

if type module >/dev/null 2>&1; then
  module load anaconda3/latest
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME:-lqsqnn}"

PY=${PY:-python}
export PYTHONPATH="$QRC_SCI_DIR/src:${PYTHONPATH:-}"

LONG_SEQ_SEEDS=${LONG_SEQ_SEEDS:-0,1,2,3,4,5,6,7,8,9}
LONG_SEQ_TASKS_CSV=${LONG_SEQ_TASKS_CSV:-synthetic_nmts_hard,ising_dt030,ising_dt080}
LONG_SEQ_METHODS_CSV=${LONG_SEQ_METHODS_CSV:-baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100}
LONG_SEQ_TRAIN_LENGTH=${LONG_SEQ_TRAIN_LENGTH:-3000}
LONG_SEQ_TEST_LENGTH=${LONG_SEQ_TEST_LENGTH:-1000}
LONG_SEQ_WARMUP_LENGTH=${LONG_SEQ_WARMUP_LENGTH:-50}
LONG_SEQ_TAU_VALUES=${LONG_SEQ_TAU_VALUES:-1,2,5,10,20,50,100}
LONG_SEQ_OUTPUT_ROOT=${LONG_SEQ_OUTPUT_ROOT:-"$QRC_SCI_DIR/outputs/long_sequence_controlled"}
LONG_SEQ_EPOCHS=${LONG_SEQ_EPOCHS:-60}
LONG_SEQ_PATIENCE=${LONG_SEQ_PATIENCE:-10}
LONG_SEQ_VALIDATION_INTERVAL=${LONG_SEQ_VALIDATION_INTERVAL:-1}
LONG_SEQ_JAX_PLATFORMS=${LONG_SEQ_JAX_PLATFORMS:-cpu}
SKIP_EXISTING=${SKIP_EXISTING:-1}

IFS=',' read -r -a TASKS <<< "$LONG_SEQ_TASKS_CSV"
IFS=',' read -r -a METHODS <<< "$LONG_SEQ_METHODS_CSV"

total=$(( ${#TASKS[@]} * ${#METHODS[@]} ))
array_index=${SLURM_ARRAY_TASK_ID:-0}
if (( array_index >= total )); then
  echo "Array index $array_index is outside configured total $total; exiting."
  exit 0
fi

task_index=$(( array_index / ${#METHODS[@]} ))
method_index=$(( array_index % ${#METHODS[@]} ))
task_name="${TASKS[$task_index]}"
method_name="${METHODS[$method_index]}"
task_label="${task_name}_L${LONG_SEQ_TRAIN_LENGTH}_T${LONG_SEQ_TEST_LENGTH}_tau100"
out_dir="$LONG_SEQ_OUTPUT_ROOT/by_method/$method_name/$task_label"
log_dir="$LONG_SEQ_OUTPUT_ROOT/logs"
mkdir -p "$out_dir" "$log_dir" "$QRC_SCI_DIR/outputs/slurm"

if [[ "$SKIP_EXISTING" == "1" && -s "$out_dir/sweep_records.csv" ]]; then
  echo "Skipping existing result: $out_dir/sweep_records.csv"
  exit 0
fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export XLA_FLAGS=${XLA_FLAGS:-"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-1}"}
export JAX_PLATFORMS="$LONG_SEQ_JAX_PLATFORMS"
if [[ "$LONG_SEQ_JAX_PLATFORMS" == "cpu" ]]; then
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$method_name"
  --seeds "$LONG_SEQ_SEEDS"
  --train-length "$LONG_SEQ_TRAIN_LENGTH"
  --test-length "$LONG_SEQ_TEST_LENGTH"
  --warmup-length "$LONG_SEQ_WARMUP_LENGTH"
  --tau-values "$LONG_SEQ_TAU_VALUES"
  --epochs "$LONG_SEQ_EPOCHS"
  --patience "$LONG_SEQ_PATIENCE"
  --validation-interval "$LONG_SEQ_VALIDATION_INTERVAL"
  --tensorcircuit-backend jax
  --task-label "$task_label"
  --output-dir "$out_dir"
)

case "$task_name" in
  synthetic_nmts|synthetic_nmts_easy|synthetic_nmts_medium|synthetic_nmts_hard)
    cmd+=(--datasets "$task_name")
    ;;
  ising_dt030)
    cmd+=(--datasets ising_nonintegrable --ising-time-step 0.3)
    ;;
  ising_dt080)
    cmd+=(--datasets ising_nonintegrable --ising-time-step 0.8)
    ;;
  *)
    echo "Unsupported controlled long-sequence task: $task_name" >&2
    exit 2
    ;;
esac

log_file="$log_dir/${task_label}_${method_name}.log"
{
  echo "Started: $(date)"
  echo "Task: $task_name"
  echo "Task label: $task_label"
  echo "Method: $method_name"
  echo "Seeds: $LONG_SEQ_SEEDS"
  echo "Train length: $LONG_SEQ_TRAIN_LENGTH"
  echo "Test length: $LONG_SEQ_TEST_LENGTH"
  echo "Tau values: $LONG_SEQ_TAU_VALUES"
  echo "Epochs: $LONG_SEQ_EPOCHS"
  echo "Patience: $LONG_SEQ_PATIENCE"
  echo "Validation interval: $LONG_SEQ_VALIDATION_INTERVAL"
  echo "CPU threads: ${SLURM_CPUS_PER_TASK:-1}"
  echo "JAX platforms: $JAX_PLATFORMS"
  echo "Output: $out_dir"
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
} 2>&1 | tee "$log_file"
