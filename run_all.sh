#!/usr/bin/env bash
# Runs the analysis scripts in order. Inputs are read from, and outputs written to, $THESIS_BASE.
set -euo pipefail

if [ -z "${THESIS_BASE:-}" ]; then
  echo "Set THESIS_BASE to the folder that holds the <subject>_pipeline_table.csv files." >&2
  exit 1
fi

PY="${PYTHON:-python3}"
DIR="$(cd "$(dirname "$0")/scripts" && pwd)"

"$PY" "$DIR/02_lag_curves.py"
"$PY" "$DIR/03_three_conditions.py"
"$PY" "$DIR/04_sensitivity.py"
"$PY" "$DIR/05_extra_tests.py"
