#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" -m fedgauss.summarize_results \
  --results-dir results \
  --output results/summary.csv \
  --rounds-output results/rounds.csv

"${PYTHON_BIN}" -m fedgauss.summarize_seeds \
  --summary results/summary.csv \
  --out results/seed_summary.csv
