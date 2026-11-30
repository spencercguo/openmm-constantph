#!/usr/bin/env bash
# End-to-end CUDA build, test, and O(1) scaling benchmark verification script
# for Google Colab (T4/L4/A100) or GCP CUDA VM instances.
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
#   SKIP_APT=0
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
BUILD_DIR="${OPENMM_DIR}/build"
INSTALL_DIR="${OPENMM_DIR}/install"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
BUILD_TESTING="${BUILD_TESTING:-OFF}"
BUILD_OPENCL="${BUILD_OPENCL:-OFF}"
SKIP_APT="${SKIP_APT:-0}"
BENCH_WATERS="${BENCH_WATERS:-3000}"
BENCH_STEPS="${BENCH_STEPS:-2000}"

echo "=== [1/6] Checking GPU & CUDA Toolkit ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Run this script on a CUDA-enabled GPU instance." >&2
    exit 1
fi
nvidia-smi
if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
else
    echo "WARNING: nvcc not on PATH; checking /usr/local/cuda/bin"
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
        export PATH="/usr/local/cuda/bin:${PATH}"
        nvcc --version
    else
        echo "ERROR: CUDA toolkit (nvcc) not found." >&2
        exit 1
    fi
fi

echo "=== [2/6] Installing System Build Dependencies ==="
if [[ "${SKIP_APT}" != "1" ]] && command -v apt-get >/dev/null 2>&1; then
    SUDO=""
    if [[ "${EUID:-$(id -u)}" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        SUDO="sudo"
    fi
    ${SUDO} apt-get update -y
    ${SUDO} apt-get install -y \
        git cmake ninja-build swig doxygen python3-venv python3-dev build-essential
else
    echo "Skipping apt-get dependency installation."
fi

echo "=== [3/6] Setting Up Python Virtual Environment & Packages ==="
if [[ ! -d "${VENV_DIR}" || ! -x "${VENV_DIR}/bin/python" ]]; then
    rm -rf "${VENV_DIR}"
    if ! python3 -m venv "${VENV_DIR}" 2>/dev/null; then
        rm -rf "${VENV_DIR}"
        python3 -m pip install --quiet virtualenv
        python3 -m virtualenv "${VENV_DIR}"
    fi
fi
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools
python -m pip install --upgrade cython numpy scipy pytest

echo "=== [4/6] Cloning & Building OpenMM Fork (${OPENMM_BRANCH}) ==="
if [[ ! -d "${OPENMM_DIR}/.git" ]]; then
    git clone -b "${OPENMM_BRANCH}" "${OPENMM_REPO}" "${OPENMM_DIR}"
else
    echo "Existing OpenMM checkout found at ${OPENMM_DIR}; ensuring branch ${OPENMM_BRANCH}..."
    git -C "${OPENMM_DIR}" fetch origin
    git -C "${OPENMM_DIR}" checkout "${OPENMM_BRANCH}"
    git -C "${OPENMM_DIR}" pull --ff-only origin "${OPENMM_BRANCH}" || true
fi

mkdir -p "${BUILD_DIR}" "${INSTALL_DIR}"
SWIG_BIN="$(command -v swig)"
PYTHON_BIN="$(command -v python)"

cmake -S "${OPENMM_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
    -DPYTHON_EXECUTABLE="${PYTHON_BIN}" \
    -DSWIG_EXECUTABLE="${SWIG_BIN}" \
    -DBUILD_TESTING="${BUILD_TESTING}" \
    -DOPENMM_BUILD_EXAMPLES=OFF \
    -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF \
    -DOPENMM_BUILD_CUDA_LIB=ON \
    -DOPENMM_BUILD_OPENCL_LIB="${BUILD_OPENCL}" \
    -DOPENMM_BUILD_CPU_LIB=ON \
    -DOPENMM_BUILD_PME_PLUGIN=ON \
    -DOPENMM_BUILD_PYTHON_WRAPPERS=ON

cmake --build "${BUILD_DIR}" --target install -j"${BUILD_JOBS}"
cmake --build "${BUILD_DIR}" --target PythonInstall -j"${BUILD_JOBS}"

export LD_LIBRARY_PATH="${INSTALL_DIR}/lib:${LD_LIBRARY_PATH:-}"
export OPENMM_PLUGIN_DIR="${INSTALL_DIR}/lib/plugins"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "=== [5/6] Verifying Platforms & Running Multi-Platform Pytest Suite ==="
python -c "import openmm; print('openmm:', openmm.__file__); print('platforms:', [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"

OMM_CPH_PLATFORMS=Reference,CPU,CUDA pytest -v "${REPO_ROOT}/tests/"

echo "=== [6/6] Running CUDA O(1) Scaling Benchmark ==="
python "${REPO_ROOT}/scripts/benchmark_scaling.py" \
    --platform CUDA \
    --n-waters "${BENCH_WATERS}" \
    --steps "${BENCH_STEPS}" \
    --json-out "${REPO_ROOT}/cuda_scaling_benchmark.json"

echo "=== CUDA Verification & O(1) Benchmark Complete ==="
