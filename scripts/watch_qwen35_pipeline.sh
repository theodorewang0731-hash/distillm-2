#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOG_LINES="${1:-12}"

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/activate_distillm2_mainline.sh" >/dev/null

cd "${REPO_ROOT}"
exec "${DISTILLM2_MAINLINE_PYTHON}" scripts/show_qwen35_pipeline_status.py --log-lines "${LOG_LINES}"
