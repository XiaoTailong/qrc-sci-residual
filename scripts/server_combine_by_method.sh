#!/usr/bin/env bash
# Combine split method/task sweep CSVs produced by the fixed-method Slurm jobs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/server_env.sh"

SPLIT_OUTPUT_ROOT=${SPLIT_OUTPUT_ROOT:-"$SERVER_OUTPUT_ROOT/by_method"}
METHODS_TO_COMBINE=${METHODS_TO_COMBINE:-baseline,residual_onestep,gms_rfc,esn_10,esn_50,esn_100}
STRICT_COMBINE=${STRICT_COMBINE:-0}

IFS=',' read -r -a method_array <<< "$METHODS_TO_COMBINE"

inputs=()
missing=0
for method_name in "${method_array[@]}"; do
  method_name="${method_name//[[:space:]]/}"
  if [[ -z "$method_name" ]]; then
    continue
  fi
  for task_name in $TASKS; do
    csv_path="$SPLIT_OUTPUT_ROOT/$method_name/$task_name/sweep_records.csv"
    if [[ -s "$csv_path" ]]; then
      inputs+=("$csv_path")
    else
      echo "Missing split sweep CSV: $csv_path" >&2
      missing=1
    fi
  done
done

if [[ "${#inputs[@]}" == "0" ]]; then
  echo "No split sweep CSVs found under $SPLIT_OUTPUT_ROOT" >&2
  exit 1
fi

if [[ "$missing" == "1" && "$STRICT_COMBINE" == "1" ]]; then
  echo "Cannot combine because STRICT_COMBINE=1 and some split CSVs are missing." >&2
  exit 1
fi

"$PY" "$QRC_SCI_DIR/scripts/combine_and_plot.py" \
  --inputs "${inputs[@]}" \
  --output-dir "$PAPER_OUTPUT_DIR" \
  --combined-csv-name split_method_records.csv \
  --figure-name split_method_comparison.png \
  --table-name split_method_table.md

echo "Combined split-method outputs written under $PAPER_OUTPUT_DIR"
