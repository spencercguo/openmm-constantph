#!/usr/bin/env bash
# Turnkey Google Colab / Linux CUDA runner for Amber ff14SB + TIP3P:
#   Stage 1: Multi-ns TI + IBR calibration & pKa validation (BUF, ASP, GLU, LYS, TYR, CYS, HIS)
#   Stage 2 (optional): Protein pKa benchmarks (Cardiotoxin V 1CVO, BBL 1W4H, HEWL 2LZT)
#
# Automatically checks CUDA, installs Pixi, builds/reuses the OpenMM ConstantPHForce
# fork with CUDA, and checkpoints outputs to Google Drive when mounted
# (/content/drive/MyDrive/openmm-constantph/amber14sb_sidechain_v2).
#
# Usage:
#   bash scripts/colab_calibrate_amber14sb.sh
#
# Optional environment overrides:
#   RUN_CALIBRATE=1            # 1 to run Amber ff14SB TI/IBR calibration + validation (default 1)
#   RUN_PROTEIN_BENCHMARKS=0   # 1 to enable all protein benchmarks (default 0)
#   RUN_1CVO=0                 # 1 to run Cardiotoxin V (1CVO) pH-REMD benchmark
#   RUN_BBL=0                  # 1 to run BBL (1W4H) pH-REMD benchmark
#   RUN_HEWL=0                 # 1 to run HEWL (2LZT) pH-REMD benchmark
#   RESIDUES="BUF ASP GLU LYS TYR CYS HIS"
#   TI_PROD_STEPS=100000       # 200 ps/window
#   IBR_ROUNDS=3
#   IBR_ROUNDS_MULTISITE=4
#   IBR_PROD_STEPS=500000            # 1.0 ns/round (2-state)
#   IBR_PROD_STEPS_MULTISITE=1000000 # 2.0 ns/round (3-state HIS)
#   VAL_PROD_STEPS=1000000           # 2.0 ns/pH (2-state)
#   VAL_PROD_STEPS_MULTISITE=2000000 # 4.0 ns/pH (3-state HIS)
#   VAL_POLISH_ROUNDS=3              # Post-validation bracketed linear-offset polish rounds if |err| > VAL_PKA_TOL
#   VAL_PKA_TOL=0.25           # Model-compound |pKa error| gate (pH units) before protein benchmarks
#   REMD_CYCLES=2000           # 2000 x 500 steps = 2.0 ns/replica
#   FORCE_REBUILD=0
#   FORCE_RERUN=0
#   SAVE_DIR=/content/drive/MyDrive/openmm-constantph/amber14sb_sidechain_v2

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
FORCE_RERUN="${FORCE_RERUN:-0}"

RUN_CALIBRATE="${RUN_CALIBRATE:-1}"
RUN_PROTEIN_BENCHMARKS="${RUN_PROTEIN_BENCHMARKS:-0}"
RUN_1CVO="${RUN_1CVO:-${RUN_PROTEIN_BENCHMARKS}}"
RUN_BBL="${RUN_BBL:-${RUN_PROTEIN_BENCHMARKS}}"
RUN_HEWL="${RUN_HEWL:-${RUN_PROTEIN_BENCHMARKS}}"

RESIDUES="${RESIDUES:-BUF ASP GLU LYS TYR CYS HIS}"
TI_EQUIL_STEPS="${TI_EQUIL_STEPS:-15000}"
TI_PROD_STEPS="${TI_PROD_STEPS:-100000}"
IBR_ROUNDS="${IBR_ROUNDS:-3}"
IBR_ROUNDS_MULTISITE="${IBR_ROUNDS_MULTISITE:-4}"
IBR_EQUIL_STEPS="${IBR_EQUIL_STEPS:-15000}"
IBR_PROD_STEPS="${IBR_PROD_STEPS:-500000}"
IBR_PROD_STEPS_MULTISITE="${IBR_PROD_STEPS_MULTISITE:-1000000}"
VAL_EQUIL_STEPS="${VAL_EQUIL_STEPS:-25000}"
VAL_PROD_STEPS="${VAL_PROD_STEPS:-1000000}"
VAL_PROD_STEPS_MULTISITE="${VAL_PROD_STEPS_MULTISITE:-2000000}"
VAL_POLISH_ROUNDS="${VAL_POLISH_ROUNDS:-3}"
VAL_PKA_TOL="${VAL_PKA_TOL:-0.25}"
REMD_CYCLES="${REMD_CYCLES:-2000}"

REPO_OUTPUT_LIB="${REPO_ROOT}/omm_cph/data/amber14sb_tip3p_calibrated.json"
REPO_REPORT_JSON="${REPO_ROOT}/benchmarks/calibration_amber14sb_report.json"
SEED_LIB="${REPO_ROOT}/omm_cph/data/amber14sb_tip3p_seed.json"
SEED_REPORT_JSON="${REPO_ROOT}/benchmarks/calibration_amber14sb_seed_report.json"

if [[ -z "${SAVE_DIR:-}" && -d "/content/drive/MyDrive" ]]; then
    SAVE_DIR="/content/drive/MyDrive/openmm-constantph/amber14sb_sidechain_v2"
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    mkdir -p "${SAVE_DIR}"
    OUTPUT_LIB="${OUTPUT_LIB:-${SAVE_DIR}/amber14sb_tip3p_calibrated.json}"
    REPORT_JSON="${REPORT_JSON:-${SAVE_DIR}/calibration_amber14sb_report.json}"
    echo "Persistent output enabled (SAVE_DIR=${SAVE_DIR})"
else
    SAVE_DIR="${REPO_ROOT}/colab_outputs/amber14sb_sidechain_v2"
    mkdir -p "${SAVE_DIR}"
    OUTPUT_LIB="${OUTPUT_LIB:-${REPO_OUTPUT_LIB}}"
    REPORT_JSON="${REPORT_JSON:-${REPO_REPORT_JSON}}"
fi

echo "=== [Bootstrap 1/3] Checking GPU & CUDA Toolkit ==="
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

echo "=== [Bootstrap 2/3] Installing Pixi & Resolving Environment ==="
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

echo "=== [Bootstrap 3/3] Ensuring OpenMM Fork (${OPENMM_BRANCH}) with CUDA is Installed ==="
NEED_BUILD=0
if [[ "${FORCE_REBUILD}" == "1" ]]; then
    NEED_BUILD=1
elif ! pixi run python -c "import openmm; assert hasattr(openmm, 'ConstantPHForce'); openmm.Platform.getPlatformByName('CUDA')" >/dev/null 2>&1; then
    NEED_BUILD=1
fi

if [[ "${NEED_BUILD}" == "1" ]]; then
    if [[ -d "${OPENMM_DIR}/.git" ]]; then
        git -C "${OPENMM_DIR}" fetch origin
        git -C "${OPENMM_DIR}" checkout "${OPENMM_BRANCH}"
        git -C "${OPENMM_DIR}" pull --ff-only origin "${OPENMM_BRANCH}" || true
    fi
    OPENMM_REPO="${OPENMM_REPO}" \
    OPENMM_BRANCH="${OPENMM_BRANCH}" \
    OPENMM_DIR="${OPENMM_DIR}" \
    pixi run build
else
    echo "OpenMM ConstantPHForce with CUDA already installed; skipping rebuild."
fi
pixi run verify-platforms

# ---------------------------------------------------------------------------
# Stage 1: Amber ff14SB + TIP3P Model-Compound TI/IBR Calibration & Validation
# ---------------------------------------------------------------------------
if [[ "${RUN_CALIBRATE}" == "1" ]]; then
    echo "=== [Stage 1/2] Running Amber ff14SB + TIP3P Sidechain-Only Calibration (${RESIDUES}) ==="
    if [[ "${FORCE_RERUN}" != "1" && ! -f "${OUTPUT_LIB}" && -f "${SEED_LIB}" ]]; then
        mkdir -p "$(dirname "${OUTPUT_LIB}")"
        cp "${SEED_LIB}" "${OUTPUT_LIB}"
        if [[ ! -f "${REPORT_JSON}" && -f "${SEED_REPORT_JSON}" ]]; then
            mkdir -p "$(dirname "${REPORT_JSON}")"
            cp "${SEED_REPORT_JSON}" "${REPORT_JSON}"
        fi
        echo "Seeded verified BUF/ASP/TYR/GLU/LYS/CYS calibrations from ${SEED_LIB} (reused via --resume)."
    fi
    CALIBRATE_ARGS=(
        --forcefield amber14sb
        --platform CUDA
        --box-nm 3.2
        --npt-equil-steps 25000
        --ti-equil-steps "${TI_EQUIL_STEPS}"
        --ti-prod-steps "${TI_PROD_STEPS}"
        --ibr-rounds "${IBR_ROUNDS}"
        --ibr-rounds-multisite "${IBR_ROUNDS_MULTISITE}"
        --ibr-equil-steps "${IBR_EQUIL_STEPS}"
        --ibr-prod-steps "${IBR_PROD_STEPS}"
        --ibr-prod-steps-multisite "${IBR_PROD_STEPS_MULTISITE}"
        --val-equil-steps "${VAL_EQUIL_STEPS}"
        --val-prod-steps "${VAL_PROD_STEPS}"
        --val-prod-steps-multisite "${VAL_PROD_STEPS_MULTISITE}"
        --val-polish-rounds "${VAL_POLISH_ROUNDS}"
        --val-pka-tol "${VAL_PKA_TOL}"
        --fail-on-val-error
        --sample-interval 100
        --output-lib "${OUTPUT_LIB}"
        --report-json "${REPORT_JSON}"
    )
    if [[ "${FORCE_RERUN}" != "1" ]]; then
        CALIBRATE_ARGS+=(--resume)
    fi
    if [[ -f "${OUTPUT_LIB}" && "${FORCE_RERUN}" != "1" ]]; then
        CALIBRATE_ARGS+=(--input-lib "${OUTPUT_LIB}")
    elif [[ -f "${REPO_OUTPUT_LIB}" && "${FORCE_RERUN}" != "1" ]]; then
        CALIBRATE_ARGS+=(--input-lib "${REPO_OUTPUT_LIB}")
    fi
    read -r -a RESIDUE_ARRAY <<< "${RESIDUES}"
    CALIBRATE_ARGS+=(--residues "${RESIDUE_ARRAY[@]}")
    pixi run calibrate-compound -- "${CALIBRATE_ARGS[@]}"

    if [[ "${OUTPUT_LIB}" != "${REPO_OUTPUT_LIB}" && -f "${OUTPUT_LIB}" ]]; then
        cp "${OUTPUT_LIB}" "${REPO_OUTPUT_LIB}"
    fi
    if [[ "${REPORT_JSON}" != "${REPO_REPORT_JSON}" && -f "${REPORT_JSON}" ]]; then
        cp "${REPORT_JSON}" "${REPO_REPORT_JSON}"
    fi
fi

# ---------------------------------------------------------------------------
# Stage 2 (optional): Amber ff14SB Protein pKa Benchmarks
# ---------------------------------------------------------------------------
run_protein() {
    local bench="$1"
    local out_dir="${SAVE_DIR}/${bench}"
    local report_file="${out_dir}/pka_report_${bench}.json"
    if [[ "${FORCE_RERUN}" != "1" && -f "${report_file}" ]]; then
        echo "=== Skipping Amber ${bench} (already exists: ${report_file}) ==="
        return
    fi
    echo "=== Running Amber ff14SB ${bench} pH-REMD Benchmark ==="
    local lib_arg="${OUTPUT_LIB}"
    if [[ ! -f "${lib_arg}" ]]; then
        if [[ -f "${REPO_OUTPUT_LIB}" ]]; then
            lib_arg="${REPO_OUTPUT_LIB}"
        else
            echo "ERROR: Calibrated Amber ff14SB library not found (${OUTPUT_LIB} or ${REPO_OUTPUT_LIB})." >&2
            return 1
        fi
    fi
    mkdir -p "${out_dir}"
    pixi run benchmark-protein -- \
        --forcefield amber14sb \
        --benchmark "${bench}" \
        --platform CUDA \
        --mode remd \
        --library "${lib_arg}" \
        --remd-cycles "${REMD_CYCLES}" \
        --output-dir "${out_dir}"
    cp "${report_file}" "${REPO_ROOT}/benchmarks/pka_report_${bench}_amber14sb.json"
}

if [[ "${RUN_1CVO}" == "1" ]]; then
    run_protein cardiotoxinv
fi
if [[ "${RUN_BBL}" == "1" ]]; then
    run_protein bbl
fi
if [[ "${RUN_HEWL}" == "1" ]]; then
    run_protein hewl
fi

echo "=== Amber ff14SB Colab Runner Complete ==="
echo "  Library: ${OUTPUT_LIB}"
echo "  Report:  ${REPORT_JSON}"
