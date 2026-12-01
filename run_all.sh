#!/usr/bin/env bash
# Runs the analysis scripts in order. Inputs are read from, and outputs written to, $THESIS_BASE.
#   ./run_all.sh            start from existing <subject>_pipeline_table.csv files in $THESIS_BASE
#   ./run_all.sh --prepare  first download the PhysioCGM files and (re)build those tables (step 01);
#                           this overwrites any pipeline tables already in $THESIS_BASE
set -euo pipefail

if [ -z "${THESIS_BASE:-}" ]; then
  echo "Set THESIS_BASE to the folder that holds (or will hold) the <subject>_pipeline_table.csv files." >&2
  exit 1
fi

PY="${PYTHON:-python3}"
DIR="$(cd "$(dirname "$0")/scripts" && pwd)"

if [ "${1:-}" = "--prepare" ]; then
  "$PY" "$DIR/01_prepare_and_permutation.py"
fi

"$PY" "$DIR/00_counts.py"
"$PY" "$DIR/02_lag_curves.py"
"$PY" "$DIR/03_three_conditions.py"
"$PY" "$DIR/04_sensitivity.py"
"$PY" "$DIR/05_extra_tests.py"
"$PY" "$DIR/06_fig43.py"
