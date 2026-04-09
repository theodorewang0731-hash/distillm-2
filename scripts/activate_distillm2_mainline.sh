#!/bin/bash
set -euo pipefail

_return_or_exit() {
  return "$1" 2>/dev/null || exit "$1"
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEFAULT_ENV_ROOT="/home/rpwang/miniconda3/envs/distillm2_mainline"
ENV_ROOT="${DISTILLM2_MAINLINE_ENV:-$DEFAULT_ENV_ROOT}"
PYTHON_BIN="${DISTILLM2_MAINLINE_PYTHON:-${ENV_ROOT}/bin/python}"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "distillm2 mainline python not found: $PYTHON_BIN" >&2
  echo "Set DISTILLM2_MAINLINE_ENV or DISTILLM2_MAINLINE_PYTHON before sourcing this script." >&2
  _return_or_exit 1
fi

export DISTILLM2_MAINLINE_ENV="$ENV_ROOT"
export DISTILLM2_MAINLINE_PYTHON="$PYTHON_BIN"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${ENV_ROOT}/bin:${PATH}"

echo "distillm2 mainline environment ready"
echo "repo_root=${REPO_ROOT}"
echo "python=${DISTILLM2_MAINLINE_PYTHON}"
