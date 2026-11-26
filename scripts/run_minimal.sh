#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${1:-configs/unsw_nb15.yaml}"

methods=(
  fedlora
  dp_fedavg
  nbafl
  dp_fedlora
  median_fedlora
  trimmed_mean_fedlora
  krum_fedlora
  fltrust_fedlora
  fedgauss_subspace_dp
  fedgauss_subspace_dp_perclient
)

for method in "${methods[@]}"; do
  echo "Running ${method}"
  "${PYTHON_BIN}" -m fedgauss.run_experiment --config "${CONFIG}" --method "${method}"
done
