#!/usr/bin/env bash
# End-to-end Pixi-powered Protein pKa Benchmark runner for Google Colab (T4/L4/A100)
# or GCP/Linux CUDA GPU instances.
#
# Automatically checks CUDA, installs Pixi, resolves the environment, builds the
# OpenMM ConstantPHForce fork with CUDA (skipped if already installed unless
# FORCE_REBUILD=1), and runs pH-REMD or pH-series protein pKa validation.
#
# Usage:
#   bash scripts/colab_benchmark_protein_pka.sh [extra benchmark_protein_pka.py args...]
#
# Optional environment overrides:
#   BENCHMARK=cardiotoxinv    # cardiotoxinv (1CVO), bbl (1W4H), or hewl (2LZT)
#   MODE=remd                 # remd or series
#   REMD_CYCLES=2000          # 2.0 ns production per pH replica (at 500 steps/cycle)
#   REMD_EQUIL_CYCLES=200     # 0.2 ns pH-REMD equilibration per replica
#   STEPS_PER_CYCLE=500       # 1.0 ps per exchange cycle
#   SERIES_STEPS=1000000      # 2.0 ns per pH in series mode
#   EQUIL_STEPS=25000         # 50 ps frozen-lambda NPT equilibration per replica
#   LIBRARY=...               # Path to calibrated JSON (auto-uses SAVE_DIR copy if present)
#   SAVE_DIR=/content/drive/MyDrive/openmm-constantph  # Auto-detected if Drive is mounted
#   FORCE_REBUILD=0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPH_REPO="${CPH_REPO:-https://github.com/spencercguo/openmm-constantph.git}"
CPH_BRANCH="${CPH_BRANCH:-main}"

if [[ -n "${REPO_ROOT:-}" ]]; then
    :
elif [[ -d "${SCRIPT_DIR}/../omm_cph" && -d "${SCRIPT_DIR}/../scripts" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -d "/content" ]]; then
    REPO_ROOT="/content/openmm-constantph"
else
    REPO_ROOT="${PWD}/openmm-constantph"
fi

if [[ ! -d "${REPO_ROOT}/omm_cph" || ! -d "${REPO_ROOT}/scripts" ]]; then
    echo "Cloning openmm-constantph (${CPH_BRANCH}) into ${REPO_ROOT}..."
    git clone -b "${CPH_BRANCH}" "${CPH_REPO}" "${REPO_ROOT}"
fi
cd "${REPO_ROOT}"

OPENMM_REPO="${OPENMM_REPO:-https://github.com/spencercguo/openmm.git}"
OPENMM_BRANCH="${OPENMM_BRANCH:-cphmd-aho2022}"
OPENMM_DIR="${OPENMM_DIR:-${REPO_ROOT}/openmm}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"

BENCHMARK="${BENCHMARK:-cardiotoxinv}"
MODE="${MODE:-remd}"
EQUIL_STEPS="${EQUIL_STEPS:-25000}"
REMD_CYCLES="${REMD_CYCLES:-2000}"
REMD_EQUIL_CYCLES="${REMD_EQUIL_CYCLES:-200}"
STEPS_PER_CYCLE="${STEPS_PER_CYCLE:-500}"
SERIES_STEPS="${SERIES_STEPS:-1000000}"

# Auto-detect mounted Google Drive on Colab so trajectories & reports survive disconnects
if [[ -z "${SAVE_DIR:-}" && -d "/content/drive/MyDrive" ]]; then
    SAVE_DIR="/content/drive/MyDrive/openmm-constantph"
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    mkdir -p "${SAVE_DIR}"
    OUTPUT_DIR="${OUTPUT_DIR:-${SAVE_DIR}/protein_pka_${BENCHMARK}}"
    if [[ -z "${LIBRARY:-}" ]]; then
        if [[ -f "${SAVE_DIR}/charmm36m_tip3p_calibrated.json" ]]; then
            LIBRARY="${SAVE_DIR}/charmm36m_tip3p_calibrated.json"
        else
            LIBRARY="${REPO_ROOT}/omm_cph/data/charmm36m_tip3p_calibrated.json"
        fi
    fi
    echo "Persistent output enabled (SAVE_DIR=${SAVE_DIR}):"
    echo "  LIBRARY=${LIBRARY}"
    echo "  OUTPUT_DIR=${OUTPUT_DIR}"
else
    OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/protein_pka_${BENCHMARK}}"
    LIBRARY="${LIBRARY:-${REPO_ROOT}/omm_cph/data/charmm36m_tip3p_calibrated.json}"
    if [[ -d "/content" ]]; then
        echo "NOTE: Google Drive is not mounted at /content/drive/MyDrive."
        echo "      Mount Drive before running (drive.mount('/content/drive')) to auto-save trajectories & reports!"
    fi
fi

echo "=== [1/4] Checking GPU & CUDA Toolkit ==="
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

echo "=== [2/4] Installing Pixi & Resolving Environment ==="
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

echo "=== [3/4] Ensuring OpenMM Fork (${OPENMM_BRANCH}) with CUDA is Installed ==="
NEED_BUILD=0
if [[ "${FORCE_REBUILD}" == "1" ]]; then
    NEED_BUILD=1
elif ! pixi run python -c "import openmm; assert hasattr(openmm, 'ConstantPHForce'); openmm.Platform.getPlatformByName('CUDA')" >/dev/null 2>&1; then
    NEED_BUILD=1
fi

if [[ "${NEED_BUILD}" == "1" ]]; then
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
else
    echo "OpenMM ConstantPHForce with CUDA platform already installed in Pixi environment; skipping rebuild (set FORCE_REBUILD=1 to rebuild)."
fi
pixi run verify-platforms

echo "=== [4/4] Running Protein pKa Benchmark (${BENCHMARK}, mode=${MODE}) on CUDA ==="
BENCH_ARGS=(
    --benchmark "${BENCHMARK}"
    --platform CUDA
    --mode "${MODE}"
    --library "${LIBRARY}"
    --equil-steps "${EQUIL_STEPS}"
    --remd-cycles "${REMD_CYCLES}"
    --remd-equil-cycles "${REMD_EQUIL_CYCLES}"
    --steps-per-cycle "${STEPS_PER_CYCLE}"
    --series-steps "${SERIES_STEPS}"
    --output-dir "${OUTPUT_DIR}"
)
if [[ $# -gt 0 ]]; then
    BENCH_ARGS+=("$@")
fi

pixi run benchmark-protein -- "${BENCH_ARGS[@]}"

echo "=== Protein pKa Benchmark (${BENCHMARK}) Complete ==="
echo "  Output dir: ${OUTPUT_DIR}"
echo "  Report:     ${OUTPUT_DIR}/pka_report_${BENCHMARK}.json"
