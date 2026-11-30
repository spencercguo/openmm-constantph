#!/usr/bin/env bash
# Cross-platform OpenMM ConstantPHForce build helper invoked by Pixi tasks.
#
# Usage:
#   bash scripts/build_openmm.sh [clone|configure|build|all]
#
# Optional environment overrides:
#   OPENMM_REPO=https://github.com/spencercguo/openmm.git
#   OPENMM_BRANCH=cphmd-aho2022
#   OPENMM_DIR=<repo>/openmm
#   BUILD_DIR=<openmm>/build
#   INSTALL_DIR=$CONDA_PREFIX (defaults to active Pixi prefix, or <openmm>/install)
#   BUILD_JOBS=<auto>
#   BUILD_TESTING=OFF
#   BUILD_C_FORTRAN_WRAPPERS=OFF
#   BUILD_OPENCL=<ON on macOS, OFF on Linux>
#   BUILD_CUDA=<ON on Linux if nvcc found, else OFF>
#   BUILD_METAL=<ON on arm64 macOS, else OFF>

set -euo pipefail

ACTION="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OPENMM_REPO="${OPENMM_REPO:-https://github.com/spencercguo/openmm.git}"
OPENMM_BRANCH="${OPENMM_BRANCH:-cphmd-aho2022}"
OPENMM_DIR="${OPENMM_DIR:-${REPO_ROOT}/openmm}"
BUILD_DIR="${BUILD_DIR:-${OPENMM_DIR}/build}"
INSTALL_DIR="${INSTALL_DIR:-${CONDA_PREFIX:-${OPENMM_DIR}/install}}"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [[ -z "${BUILD_JOBS:-}" ]]; then
    if command -v nproc >/dev/null 2>&1; then
        BUILD_JOBS="$(nproc)"
    elif command -v sysctl >/dev/null 2>&1; then
        BUILD_JOBS="$(sysctl -n hw.ncpu)"
    else
        BUILD_JOBS=4
    fi
fi

BUILD_TESTING="${BUILD_TESTING:-OFF}"
BUILD_C_FORTRAN_WRAPPERS="${BUILD_C_FORTRAN_WRAPPERS:-OFF}"

if [[ "${OS_NAME}" == "Darwin" ]]; then
    BUILD_CUDA="${BUILD_CUDA:-OFF}"
    BUILD_OPENCL="${BUILD_OPENCL:-ON}"
    if [[ "${ARCH_NAME}" == "arm64" ]]; then
        BUILD_METAL="${BUILD_METAL:-ON}"
    else
        BUILD_METAL="${BUILD_METAL:-OFF}"
    fi
else
    BUILD_METAL="${BUILD_METAL:-OFF}"
    BUILD_OPENCL="${BUILD_OPENCL:-OFF}"
    if [[ -z "${BUILD_CUDA:-}" ]]; then
        if command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
            BUILD_CUDA="ON"
        else
            BUILD_CUDA="OFF"
        fi
    fi
fi

do_clone() {
    if [[ ! -d "${OPENMM_DIR}/.git" ]]; then
        echo "Cloning OpenMM fork (${OPENMM_BRANCH}) into ${OPENMM_DIR}..."
        git clone -b "${OPENMM_BRANCH}" "${OPENMM_REPO}" "${OPENMM_DIR}"
    else
        echo "OpenMM checkout already exists at ${OPENMM_DIR} (branch: $(git -C "${OPENMM_DIR}" rev-parse --abbrev-ref HEAD))."
    fi
}

do_configure() {
    if [[ "${BUILD_CUDA}" == "ON" ]] && ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
        export PATH="/usr/local/cuda/bin:${PATH}"
    fi

    PYTHON_BIN="$(command -v python)"
    SWIG_BIN="$(command -v swig)"
    DOXYGEN_BIN="$(command -v doxygen)"

    # If switching build directory from a previous Python/install prefix (e.g. .venv -> .pixi),
    # clear CMakeCache.txt so CMake picks up the active Pixi toolchain cleanly.
    if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
        CACHED_PREFIX="$(grep '^CMAKE_INSTALL_PREFIX:PATH=' "${BUILD_DIR}/CMakeCache.txt" | cut -d= -f2- || true)"
        CACHED_PYTHON="$(grep '^PYTHON_EXECUTABLE:FILEPATH=' "${BUILD_DIR}/CMakeCache.txt" | cut -d= -f2- || true)"
        if [[ "${CACHED_PREFIX}" != "${INSTALL_DIR}" || "${CACHED_PYTHON}" != "${PYTHON_BIN}" ]]; then
            echo "Detected prefix/Python change (${CACHED_PREFIX} -> ${INSTALL_DIR}); resetting CMakeCache.txt..."
            rm -f "${BUILD_DIR}/CMakeCache.txt"
            rm -rf "${BUILD_DIR}/CMakeFiles" "${BUILD_DIR}/python"
        fi
    fi

    mkdir -p "${BUILD_DIR}" "${INSTALL_DIR}"
    echo "Configuring OpenMM (${OS_NAME}/${ARCH_NAME}): CUDA=${BUILD_CUDA}, OpenCL=${BUILD_OPENCL}, Metal=${BUILD_METAL}"
    echo "  Install prefix: ${INSTALL_DIR}"
    echo "  Python:         ${PYTHON_BIN}"
    echo "  SWIG:           ${SWIG_BIN}"
    echo "  Doxygen:        ${DOXYGEN_BIN}"

    cmake -S "${OPENMM_DIR}" -B "${BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
        -DPYTHON_EXECUTABLE="${PYTHON_BIN}" \
        -DSWIG_EXECUTABLE="${SWIG_BIN}" \
        -DDOXYGEN_EXECUTABLE="${DOXYGEN_BIN}" \
        -DBUILD_TESTING="${BUILD_TESTING}" \
        -DOPENMM_BUILD_EXAMPLES=OFF \
        -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS="${BUILD_C_FORTRAN_WRAPPERS}" \
        -DOPENMM_BUILD_CUDA_LIB="${BUILD_CUDA}" \
        -DOPENMM_BUILD_OPENCL_LIB="${BUILD_OPENCL}" \
        -DOPENMM_BUILD_METAL_LIB="${BUILD_METAL}" \
        -DOPENMM_BUILD_CPU_LIB=ON \
        -DOPENMM_BUILD_PME_PLUGIN=ON \
        -DOPENMM_BUILD_PYTHON_WRAPPERS=ON
}

do_build() {
    if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
        do_configure
    fi
    echo "Building and installing OpenMM C++ libraries (-j${BUILD_JOBS})..."
    cmake --build "${BUILD_DIR}" --target install -j"${BUILD_JOBS}"
    echo "Building and installing OpenMM Python bindings (-j${BUILD_JOBS})..."
    cmake --build "${BUILD_DIR}" --target PythonInstall -j"${BUILD_JOBS}"
}

case "${ACTION}" in
    clone)
        do_clone
        ;;
    configure)
        do_clone
        do_configure
        ;;
    build)
        do_build
        ;;
    all)
        do_clone
        do_configure
        do_build
        ;;
    *)
        echo "Usage: $0 [clone|configure|build|all]" >&2
        exit 1
        ;;
esac
