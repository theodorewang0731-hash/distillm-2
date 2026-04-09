#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/activate_distillm2_mainline.sh" >/dev/null

cd "${REPO_ROOT}"
exec "${DISTILLM2_MAINLINE_PYTHON}" scripts/launch_qwen35_pipeline.py "$@"
