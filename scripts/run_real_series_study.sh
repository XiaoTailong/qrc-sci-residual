#!/usr/bin/env bash
# Run the three real-series follow-up tasks proposed for GMS-RFC analysis.
#
# Defaults to a 10-seed study. Override SEEDS_CSV if needed:
#   SEEDS_CSV=0,1,2,3,4 bash scripts/run_real_series_study.sh
#
# Optional knobs:
#   METHODS_CSV=baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100
#   TASKS_CSV=ecg5000_beatcurve,solar_10min,pedestrian_counts
#   SOLAR_10MIN_SERIES_INDEX=0
#   PEDESTRIAN_COUNTS_SERIES_INDEX=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QRC_SCI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="${PY:-python}"

METHODS_CSV="${METHODS_CSV:-baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100}"
TASKS_CSV="${TASKS_CSV:-ecg5000_beatcurve,solar_10min,pedestrian_counts}"
SEEDS_CSV="${SEEDS_CSV:-0,1,2,3,4,5,6,7,8,9}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$QRC_SCI_DIR/outputs/real_series_s10}"
FEEDBACK_PATIENCE="${FEEDBACK_PATIENCE:-10}"
FEEDBACK_VALIDATION_INTERVAL="${FEEDBACK_VALIDATION_INTERVAL:-1}"

ECG5000_CACHE_DIR="${ECG5000_CACHE_DIR:-$QRC_SCI_DIR/data_cache/ecg5000}"
SOLAR_10MIN_CACHE_DIR="${SOLAR_10MIN_CACHE_DIR:-$QRC_SCI_DIR/data_cache/solar_10min}"
PEDESTRIAN_COUNTS_CACHE_DIR="${PEDESTRIAN_COUNTS_CACHE_DIR:-$QRC_SCI_DIR/data_cache/pedestrian_counts}"

SOLAR_10MIN_SERIES_INDEX="${SOLAR_10MIN_SERIES_INDEX:-0}"
SOLAR_10MIN_START_INDEX="${SOLAR_10MIN_START_INDEX:-0}"
PEDESTRIAN_COUNTS_SERIES_INDEX="${PEDESTRIAN_COUNTS_SERIES_INDEX:-0}"
PEDESTRIAN_COUNTS_START_INDEX="${PEDESTRIAN_COUNTS_START_INDEX:-0}"

mkdir -p "$OUTPUT_ROOT"

IFS=',' read -r -a TASKS <<< "$TASKS_CSV"
for task in "${TASKS[@]}"; do
  task="$(echo "$task" | xargs)"
  [[ -n "$task" ]] || continue

  out_dir="$OUTPUT_ROOT/$task"
  mkdir -p "$out_dir"
  echo "Running real-series task: $task"
  "$PY" "$QRC_SCI_DIR/scripts/run_main_comparison.py" \
    --datasets "$task" \
    --methods "$METHODS_CSV" \
    --seeds "$SEEDS_CSV" \
    --task-label "$task" \
    --output-dir "$out_dir" \
    --patience "$FEEDBACK_PATIENCE" \
    --validation-interval "$FEEDBACK_VALIDATION_INTERVAL" \
    --ecg5000-cache-dir "$ECG5000_CACHE_DIR" \
    --solar-10min-cache-dir "$SOLAR_10MIN_CACHE_DIR" \
    --solar-10min-series-index "$SOLAR_10MIN_SERIES_INDEX" \
    --solar-10min-start-index "$SOLAR_10MIN_START_INDEX" \
    --pedestrian-counts-cache-dir "$PEDESTRIAN_COUNTS_CACHE_DIR" \
    --pedestrian-counts-series-index "$PEDESTRIAN_COUNTS_SERIES_INDEX" \
    --pedestrian-counts-start-index "$PEDESTRIAN_COUNTS_START_INDEX"
done

echo "Real-series study complete. Outputs: $OUTPUT_ROOT"
