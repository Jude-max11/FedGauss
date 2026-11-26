#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
RAW_PATH="${1:-data/MachineLearningCSV.zip}"
TASK="${CICIDS_TASK:-binary}"

"${PYTHON_BIN}" -m fedgauss.prepare_cicids2017 \
  --raw "${RAW_PATH}" \
  --output-dir data \
  --task "${TASK}" \
  --test-size 0.2 \
  --seed 7 \
  --overwrite

"${PYTHON_BIN}" -m fedgauss.prepare_cicids2017 \
  --raw "${RAW_PATH}" \
  --output-dir data \
  --validate-only
