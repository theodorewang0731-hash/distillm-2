#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${1:-${REPO_ROOT}/configs/mercator.yaml}"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "Config not found: $CONFIG_PATH" >&2
  exit 1
fi

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/activate_distillm2_mainline.sh"

cd "$REPO_ROOT"
exec "${DISTILLM2_MAINLINE_PYTHON}" src/train.py --config "$CONFIG_PATH"
