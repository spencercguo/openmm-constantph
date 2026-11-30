#!/usr/bin/env bash
# End-to-end Pixi-powered CUDA build, test, and O(1) scaling benchmark verification
# script for Google Colab (T4/L4/A100) or GCP/Linux CUDA GPU instances.
#
# Usage:
#   bash scripts/colab_cuda_verify.sh
#
# Optional environment overrides:
#   CPH_REPO=https://github.com/spencercguo/openmm-constantph.git
#   CPH_BRANCH=main
#   OPENMM_BRANCH=cphmd-aho2022
#   OPENMM_REPO=https://github.com/spencercguo/openmm.git
#   BUILD_JOBS=$(nproc)
#   BUILD_TESTING=OFF
#   BUILD_OPENCL=OFF
#   BENCH_WATERS=3000
#   BENCH_STEPS=2000

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPH_REPO="${CPH_REPO:-https://github.com/spencercguo/openmm-constantph.git}"
CPH_BRANCH="${CPH_BRANCH:-main}"

if [[ -n "${REPO_ROOT:-}" ]]; then
    :
elif [[ -d "${SCRIPT_DIR}/../omm_cph" && -d "${SCRIPT_DIR}/../tests" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -d "/content" ]]; then
    REPO_ROOT="/content/openmm-constantph"
else
    REPO_ROOT="${PWD}/openmm-constantph"
fi

if [[ ! -d "${REPO_ROOT}/omm_cph" || ! -d "${REPO_ROOT}/tests" ]]; then
    echo "Cloning openmm-constantph (${CPH_BRANCH}) into ${REPO_ROOT}..."
    git clone -b "${CPH_BRANCH}" "${CPH_REPO}" "${REPO_ROOT}"
fi
cd "${REPO_ROOT}"

OPENMM_REPO="${OPENMM_REPO:-https://github.com/spencercguo/openmm.git}"
OPENMM_BRANCH="${OPENMM_BRANCH:-cphmd-aho2022}"
OPENMM_DIR="${OPENMM_DIR:-${REPO_ROOT}/openmm}"
BENCH_WATERS="${BENCH_WATERS:-3000}"
BENCH_STEPS="${BENCH_STEPS:-2000}"

echo "=== [1/5] Checking GPU & CUDA Toolkit ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Run this script on a CUDA-enabled GPU instance." >&2
    exit 1
fi
nvidia-smi
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
    nvcc --version
else
    echo "ERROR: CUDA toolkit (nvcc) not found." >&2
    exit 1
fi

echo "=== [2/5] Installing Pixi & Resolving Environment (no apt-get / venv needed) ==="
if ! command -v pixi >/dev/null 2>&1; then
    if [[ -x "${HOME}/.pixi/bin/pixi" ]]; then
        export PATH="${HOME}/.pixi/bin:${PATH}"
    else
        curl -fsSL https://pixi.sh/install.sh | bash
        export PATH="${HOME}/.pixi/bin:${PATH}"
    fi
fi
pixi --version
pixi install

echo "=== [3/5] Syncing & Building OpenMM Fork (${OPENMM_BRANCH}) via Pixi ==="
if [[ -d "${OPENMM_DIR}/.git" ]]; then
    echo "Existing OpenMM checkout found at ${OPENMM_DIR}; ensuring branch ${OPENMM_BRANCH}..."
    git -C "${OPENMM_DIR}" fetch origin
    git -C "${OPENMM_DIR}" checkout "${OPENMM_BRANCH}"
    git -C "${OPENMM_DIR}" pull --ff-only origin "${OPENMM_BRANCH}" || true
fi

OPENMM_REPO="${OPENMM_REPO}" \
OPENMM_BRANCH="${OPENMM_BRANCH}" \
OPENMM_DIR="${OPENMM_DIR}" \
pixi run build

echo "=== [4/5] Verifying Platforms & Running Multi-Platform Pytest Suite ==="
pixi run verify-platforms
OMM_CPH_PLATFORMS=Reference,CPU,CUDA pixi run test

echo "=== [5/5] Running CUDA O(1) Scaling Benchmark ==="
pixi run benchmark \
    --n-waters "${BENCH_WATERS}" \
    --steps "${BENCH_STEPS}" \
    --json-out "${REPO_ROOT}/cuda_scaling_benchmark.json"

echo "=== CUDA Verification & O(1) Benchmark Complete ==="
