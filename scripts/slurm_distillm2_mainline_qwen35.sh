#!/bin/bash
#SBATCH -J distillm2-qwen35
#SBATCH -p compute
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH -o logs/%x-%j.out

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CONFIG_PATH="${1:-${REPO_ROOT}/configs/mercator.yaml}"

mkdir -p "${REPO_ROOT}/logs"

# shellcheck source=/dev/null
source "${SCRIPT_DIR}/activate_distillm2_mainline.sh"

cd "$REPO_ROOT"
"${DISTILLM2_MAINLINE_PYTHON}" -m py_compile src/train.py src/trainer.py scripts/evaluate.py
exec "${DISTILLM2_MAINLINE_PYTHON}" src/train.py --config "$CONFIG_PATH"
