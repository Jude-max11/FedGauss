#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

for config in "$@"; do
  checkpoint=$("${PYTHON_BIN}" -c \
    "import yaml; cfg=yaml.safe_load(open('${config}', encoding='utf-8')); print(cfg['model'].get('pretrained_checkpoint', ''))")
  required=$("${PYTHON_BIN}" -c \
    "import yaml; cfg=yaml.safe_load(open('${config}', encoding='utf-8')); print(int(bool(cfg['model'].get('require_pretrained', False))))")
  if [[ "${required}" == "1" && -n "${checkpoint}" && ! -f "${checkpoint}" ]]; then
    echo "Pretraining backbone for ${config}"
    "${PYTHON_BIN}" -m fedgauss.pretrain_backbone --config "${config}"
  fi
done
