#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/activate_distillm2_mainline.sh"

cd "$REPO_ROOT"

CONFIGS=(
  "configs/smoke_sft_qwen35_9b_to_4b.yaml"
  "configs/smoke_linear_qwen35_9b_to_4b.yaml"
  "configs/smoke_semiorth_qwen35_9b_to_4b.yaml"
  "configs/smoke_procrustes_qwen35_9b_to_4b.yaml"
  "configs/smoke_mercator_qwen35_9b_to_4b.yaml"
)

for config_path in "${CONFIGS[@]}"; do
  echo "==> Running smoke config: ${config_path}"
  "${DISTILLM2_MAINLINE_PYTHON}" src/train.py --config "${config_path}"
done
