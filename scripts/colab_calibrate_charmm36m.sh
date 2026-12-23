#!/usr/bin/env bash
# End-to-end Pixi-powered CHARMM36m + TIP3P model-compound calibration & pKa
# validation runner for Google Colab (T4/L4/A100) or GCP/Linux CUDA GPU instances
# (~600-1000 ns/day).
#
# Automatically checks CUDA, installs Pixi, resolves the environment, builds the
# OpenMM ConstantPHForce fork with CUDA (skipped if already installed unless
# FORCE_REBUILD=1), and runs multi-ns TI + IBR calibration and pKa validation.
#
# Usage:
#   bash scripts/colab_calibrate_charmm36m.sh [extra calibrate_charmm36m.py args...]
#
# Optional environment overrides:
#   CPH_REPO=https://github.com/spencercguo/openmm-constantph.git
#   CPH_BRANCH=main
#   OPENMM_REPO=https://github.com/spencercguo/openmm.git
#   OPENMM_BRANCH=cphmd-aho2022
#   FORCE_REBUILD=0
#   RESIDUES="BUF ASP GLU LYS TYR CYS HIS"
#   TI_PROD_STEPS=100000      # 200 ps/window -> 2.2 ns TI per residue
#   IBR_ROUNDS=3
#   IBR_PROD_STEPS=500000     # 1.0 ns/round -> 3.0 ns IBR per residue
#   VAL_PROD_STEPS=1000000    # 2.0 ns/pH -> 6.0 ns validation per residue
#   OUTPUT_LIB=omm_cph/data/charmm36m_tip3p_calibrated.json
#   REPORT_JSON=benchmarks/calibration_charmm36m_report.json
#   SAVE_DIR=/content/drive/MyDrive/openmm-constantph  # Auto-detected if Google Drive is mounted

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

RESIDUES="${RESIDUES:-BUF ASP GLU LYS TYR CYS HIS}"
TI_EQUIL_STEPS="${TI_EQUIL_STEPS:-15000}"
TI_PROD_STEPS="${TI_PROD_STEPS:-100000}"
IBR_ROUNDS="${IBR_ROUNDS:-3}"
IBR_EQUIL_STEPS="${IBR_EQUIL_STEPS:-15000}"
IBR_PROD_STEPS="${IBR_PROD_STEPS:-500000}"
VAL_EQUIL_STEPS="${VAL_EQUIL_STEPS:-25000}"
VAL_PROD_STEPS="${VAL_PROD_STEPS:-1000000}"
REPO_OUTPUT_LIB="${REPO_ROOT}/omm_cph/data/charmm36m_tip3p_calibrated.json"
REPO_REPORT_JSON="${REPO_ROOT}/benchmarks/calibration_charmm36m_report.json"

# Auto-detect mounted Google Drive on Colab so per-residue checkpoints survive disconnects
if [[ -z "${SAVE_DIR:-}" && -d "/content/drive/MyDrive" ]]; then
    SAVE_DIR="/content/drive/MyDrive/openmm-constantph"
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    mkdir -p "${SAVE_DIR}"
    OUTPUT_LIB="${OUTPUT_LIB:-${SAVE_DIR}/charmm36m_tip3p_calibrated.json}"
    REPORT_JSON="${REPORT_JSON:-${SAVE_DIR}/calibration_charmm36m_report.json}"
    if [[ -z "${INPUT_LIB:-}" ]]; then
        if [[ -f "${OUTPUT_LIB}" ]]; then
            INPUT_LIB="${OUTPUT_LIB}"
        else
            INPUT_LIB="${REPO_OUTPUT_LIB}"
        fi
    fi
    echo "Persistent output enabled (SAVE_DIR=${SAVE_DIR}):"
    echo "  OUTPUT_LIB=${OUTPUT_LIB}"
    echo "  REPORT_JSON=${REPORT_JSON}"
else
    OUTPUT_LIB="${OUTPUT_LIB:-${REPO_OUTPUT_LIB}}"
    INPUT_LIB="${INPUT_LIB:-${OUTPUT_LIB}}"
    REPORT_JSON="${REPORT_JSON:-${REPO_REPORT_JSON}}"
    if [[ -d "/content" ]]; then
        echo "NOTE: Google Drive is not mounted at /content/drive/MyDrive."
        echo "      Mount Drive before running (drive.mount('/content/drive')) to auto-save every residue checkpoint!"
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

echo "=== [4/4] Running Production CHARMM36m + TIP3P Calibration on CUDA ==="
CALIBRATE_ARGS=(
    --platform CUDA
    --box-nm 3.2
    --npt-equil-steps 25000
    --ti-equil-steps "${TI_EQUIL_STEPS}"
    --ti-prod-steps "${TI_PROD_STEPS}"
    --ibr-rounds "${IBR_ROUNDS}"
    --ibr-equil-steps "${IBR_EQUIL_STEPS}"
    --ibr-prod-steps "${IBR_PROD_STEPS}"
    --val-equil-steps "${VAL_EQUIL_STEPS}"
    --val-prod-steps "${VAL_PROD_STEPS}"
    --sample-interval 100
    --output-lib "${OUTPUT_LIB}"
    --report-json "${REPORT_JSON}"
)
if [[ -f "${INPUT_LIB}" ]]; then
    CALIBRATE_ARGS+=(--input-lib "${INPUT_LIB}")
fi

read -r -a RESIDUE_ARRAY <<< "${RESIDUES}"
CALIBRATE_ARGS+=(--residues "${RESIDUE_ARRAY[@]}")
if [[ $# -gt 0 ]]; then
    CALIBRATE_ARGS+=("$@")
fi

pixi run calibrate -- "${CALIBRATE_ARGS[@]}"

if [[ "${OUTPUT_LIB}" != "${REPO_OUTPUT_LIB}" && -f "${OUTPUT_LIB}" ]]; then
    cp "${OUTPUT_LIB}" "${REPO_OUTPUT_LIB}"
fi
if [[ "${REPORT_JSON}" != "${REPO_REPORT_JSON}" && -f "${REPORT_JSON}" ]]; then
    cp "${REPORT_JSON}" "${REPO_REPORT_JSON}"
fi

echo "=== Production CHARMM36m + TIP3P Calibration Complete ==="
echo "  Library: ${OUTPUT_LIB}"
echo "  Report:  ${REPORT_JSON}"
