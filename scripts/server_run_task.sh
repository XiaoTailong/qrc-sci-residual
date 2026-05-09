#!/usr/bin/env bash
# Run one paper task on a server. Usage:
#   ./scripts/server_run_task.sh ising_dt030
#   TASK=etth1 ./scripts/server_run_task.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/server_env.sh"

TASK_NAME=${1:-${TASK:-}}
if [[ -z "$TASK_NAME" ]]; then
  echo "Usage: $0 {synthetic_nmts_easy|synthetic_nmts_medium|synthetic_nmts_hard|ising_dt030|ising_dt080|ecg200|ecg200_beatcurve|power_demand|power_demand_daycurve|etth1|long_range_xy|long_xy_sr_dt030|long_xy_sr_dt060|long_xy_sr_dt030_s50|long_xy_sr_dt060_s50|long_xy_lr_dt030|long_xy_lr_dt060|synthetic_nmts}" >&2
  exit 2
fi

OUT_DIR="$SERVER_OUTPUT_ROOT/$TASK_NAME"
LOG_FILE="$SERVER_LOG_ROOT/${TASK_NAME}.log"
mkdir -p "$OUT_DIR" "$SERVER_LOG_ROOT"

if [[ "${SKIP_EXISTING:-1}" == "1" && -s "$OUT_DIR/sweep_records.csv" ]]; then
  echo "Skipping $TASK_NAME because $OUT_DIR/sweep_records.csv already exists."
  exit 0
fi

cmd=(
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py"
  --methods "$METHODS"
  --seeds "$SEEDS"
  --task-label "$TASK_NAME"
  --output-dir "$OUT_DIR"
  --qrc-depolarizing-prob "$QRC_DEPOLARIZING_PROB"
  --qrc-noise-mc-samples "$QRC_NOISE_MC_SAMPLES"
  --readout-ridge-beta "$READOUT_RIDGE_BETA"
  --feedback-filter "$FEEDBACK_FILTER"
  --feedback-filter-process-var "$FEEDBACK_FILTER_PROCESS_VAR"
  --feedback-filter-deadband-c "$FEEDBACK_FILTER_DEADBAND_C"
  --validation-interval "$FEEDBACK_VALIDATION_INTERVAL"
  --patience "$FEEDBACK_PATIENCE"
)

if [[ "$QRC_DEPOLARIZING_AFTER_RESERVOIR" == "0" ]]; then
  cmd+=(--no-qrc-depolarizing-after-reservoir)
fi
if [[ -n "$QRC_MEASUREMENT_SHOTS" ]]; then
  cmd+=(--qrc-measurement-shots "$QRC_MEASUREMENT_SHOTS")
fi
if [[ "$QRC_SHOT_SPLIT_GROUPS" != "1" ]]; then
  cmd+=(--qrc-shot-split-groups "$QRC_SHOT_SPLIT_GROUPS")
fi
if [[ -n "$FEEDBACK_EMA_ALPHA" ]]; then
  cmd+=(--feedback-ema-alpha "$FEEDBACK_EMA_ALPHA")
fi

case "$TASK_NAME" in
  ising_dt030)
    cmd+=(--datasets ising_nonintegrable --ising-time-step 0.3)
    ;;
  ising_dt080)
    cmd+=(--datasets ising_nonintegrable --ising-time-step 0.8)
    ;;
  power_demand)
    cmd+=(
      --datasets power_demand
      --train-length "$INDUSTRIAL_TRAIN_LENGTH"
      --test-length "$INDUSTRIAL_TEST_LENGTH"
      --power-demand-cache-dir "$POWER_DEMAND_CACHE_DIR"
      --power-demand-start-index "$POWER_DEMAND_START_INDEX"
    )
    ;;
  power_demand_daycurve)
    cmd+=(
      --datasets power_demand_daycurve
      --power-demand-cache-dir "$POWER_DEMAND_CACHE_DIR"
    )
    ;;
  ecg200)
    cmd+=(
      --datasets ecg200
      --train-length "$INDUSTRIAL_TRAIN_LENGTH"
      --test-length "$INDUSTRIAL_TEST_LENGTH"
      --ecg200-cache-dir "$ECG200_CACHE_DIR"
    )
    ;;
  ecg200_beatcurve)
    cmd+=(
      --datasets ecg200_beatcurve
      --ecg200-cache-dir "$ECG200_CACHE_DIR"
    )
    ;;
  etth1)
    cmd+=(
      --datasets etth1
      --train-length "$INDUSTRIAL_TRAIN_LENGTH"
      --test-length "$INDUSTRIAL_TEST_LENGTH"
      --etth1-cache-dir "$ETTH1_CACHE_DIR"
      --etth1-start-index "$ETTH1_START_INDEX"
    )
    ;;
  long_range_xy)
    cmd+=(
      --datasets long_range_xy
      --train-length "$LONG_XY_TRAIN_LENGTH"
      --test-length "$LONG_XY_TEST_LENGTH"
      --long-xy-n-spins "$LONG_XY_N_SPINS"
      --long-xy-alpha "$LONG_XY_ALPHA"
      --long-xy-gamma "$LONG_XY_GAMMA"
      --long-xy-field "$LONG_XY_FIELD"
      --long-xy-coupling "$LONG_XY_COUPLING"
      --long-xy-time-step "$LONG_XY_TIME_STEP"
      --long-xy-initial-state "$LONG_XY_INITIAL_STATE"
      --long-xy-observable "$LONG_XY_OBSERVABLE"
    )
    ;;
  long_xy_sr_dt030|long_xy_sr_dt060|long_xy_sr_dt030_s50|long_xy_sr_dt060_s50|long_xy_lr_dt030|long_xy_lr_dt060)
    cmd+=(
      --datasets "$TASK_NAME"
      --train-length "$LONG_XY_TRAIN_LENGTH"
      --test-length "$LONG_XY_TEST_LENGTH"
      --long-xy-n-spins "$LONG_XY_N_SPINS"
    )
    ;;
  synthetic_nmts|synthetic_nmts_easy|synthetic_nmts_medium|synthetic_nmts_hard)
    cmd+=(
      --datasets "$TASK_NAME"
      --train-length "$INDUSTRIAL_TRAIN_LENGTH"
      --test-length "$INDUSTRIAL_TEST_LENGTH"
    )
    ;;
  *)
    echo "Unknown task: $TASK_NAME" >&2
    exit 2
    ;;
esac

{
  echo "Started: $(date)"
  echo "Task: $TASK_NAME"
  echo "Output: $OUT_DIR"
  server_check_python_dependencies
  echo "Command: ${cmd[*]}"
  "${cmd[@]}"
  echo "Finished: $(date)"
} 2>&1 | tee "$LOG_FILE"
