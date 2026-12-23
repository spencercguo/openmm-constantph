#!/usr/bin/env bash
# Turnkey Google Colab / GCP CUDA runner for:
#   1. CUDA ConstantPHForce kernel ablation + Nsight Systems (nsys) profiling (~1-2 min)
#   2. CHARMM36m + TIP3P model-compound validation polish (TYR, CYS, GLU) (~35-45 min)
#   3. BBL (1W4H) 6-replica pH-REMD protein pKa benchmark (~1-1.5 hr)
#   4. HEWL (2LZT) 7-replica pH-REMD protein pKa benchmark (~2-3 hr)
#
# Automatically checks CUDA, installs Pixi, builds the OpenMM ConstantPHForce
# fork if not yet installed, and checkpoints every stage to Google Drive
# (auto-detected at /content/drive/MyDrive/openmm-constantph) so disconnects
# never lose completed stages.
#
# Usage on Colab:
#   !git clone https://github.com/spencercguo/openmm-constantph.git /content/openmm-constantph
#   !bash /content/openmm-constantph/scripts/colab_benchmark_and_profile.sh
#
# Optional environment overrides:
#   RUN_PROFILE=1            # 1 to run CUDA ablation + nsys profiler (default 1)
#   RUN_CUDA_TESTS=0         # 1 to run OMM_CPH_PLATFORMS=CUDA pytest suite (default 0)
#   RUN_VAL_POLISH=1         # 1 to run TYR/CYS/GLU validation polish (default 1)
#   RUN_BBL=1                # 1 to run BBL (1W4H) pH-REMD benchmark (default 1)
#   RUN_HEWL=1               # 1 to run HEWL (2LZT) pH-REMD benchmark (default 1)
#   VAL_RESIDUES="TYR CYS GLU"
#   VAL_PROD_STEPS=1000000   # 2.0 ns/pH
#   REMD_CYCLES=2000         # 2000 cycles x 500 steps = 2.0 ns/replica
#   FORCE_RERUN=0            # 1 to overwrite already-completed stage reports in SAVE_DIR
#   FORCE_REBUILD=0          # 1 to force OpenMM CUDA rebuild
#   SAVE_DIR=/content/drive/MyDrive/openmm-constantph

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

RUN_PROFILE="${RUN_PROFILE:-1}"
RUN_CUDA_TESTS="${RUN_CUDA_TESTS:-0}"
RUN_VAL_POLISH="${RUN_VAL_POLISH:-1}"
RUN_BBL="${RUN_BBL:-1}"
RUN_HEWL="${RUN_HEWL:-1}"
VAL_RESIDUES="${VAL_RESIDUES:-TYR CYS GLU}"
VAL_PROD_STEPS="${VAL_PROD_STEPS:-1000000}"
REMD_CYCLES="${REMD_CYCLES:-2000}"

if [[ -z "${SAVE_DIR:-}" && -d "/content/drive/MyDrive" ]]; then
    SAVE_DIR="/content/drive/MyDrive/openmm-constantph"
fi
SAVE_DIR="${SAVE_DIR:-${REPO_ROOT}/colab_outputs}"
mkdir -p "${SAVE_DIR}"
echo "Output & checkpoint directory: ${SAVE_DIR}"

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

if [[ "${RUN_CUDA_TESTS}" == "1" ]]; then
    echo "=== Running CUDA Test Suite ==="
    OMM_CPH_PLATFORMS=CUDA pixi run test
fi

# ---------------------------------------------------------------------------
# Stage 1: CUDA Kernel Ablation + Optional Nsight Systems (nsys) Profiling
# ---------------------------------------------------------------------------
PROFILE_JSON="${SAVE_DIR}/cuda_profile_report.json"
if [[ "${RUN_PROFILE}" == "1" ]]; then
    if [[ "${FORCE_RERUN}" != "1" && -f "${PROFILE_JSON}" ]]; then
        echo "=== [Stage 1/4] Skipping CUDA profiler (already exists: ${PROFILE_JSON}) ==="
    else
        echo "=== [Stage 1/4] Running CUDA Kernel Ablation & Profiling ==="
        NSYS_FLAG=()
        if command -v nsys >/dev/null 2>&1; then
            NSYS_FLAG+=(--nsys)
            echo "  nsys detected: $(which nsys) — capturing kernel breakdown."
        else
            echo "  nsys not in PATH — running Python ablation timing only."
        fi
        pixi run profile-cuda -- \
            --platform CUDA \
            --n-waters 3000 6000 \
            --steps 2000 \
            --warmup-steps 200 \
            "${NSYS_FLAG[@]}" \
            --json-out "${PROFILE_JSON}"
        cp "${PROFILE_JSON}" "${REPO_ROOT}/benchmarks/cuda_profile_report.json"
    fi
fi

# ---------------------------------------------------------------------------
# Stage 2: Model-Compound Validation Polish (TYR, CYS, GLU)
# ---------------------------------------------------------------------------
REPORT_JSON="${SAVE_DIR}/calibration_charmm36m_report.json"
LIB_JSON="${REPO_ROOT}/omm_cph/data/charmm36m_tip3p_calibrated.json"
if [[ "${RUN_VAL_POLISH}" == "1" ]]; then
    echo "=== [Stage 2/4] Running Model-Compound Validation Polish (${VAL_RESIDUES}) ==="
    if [[ ! -f "${REPORT_JSON}" && -f "${REPO_ROOT}/benchmarks/calibration_charmm36m_report.json" ]]; then
        cp "${REPO_ROOT}/benchmarks/calibration_charmm36m_report.json" "${REPORT_JSON}"
    fi
    read -r -a VAL_ARRAY <<< "${VAL_RESIDUES}"
    pixi run calibrate -- \
        --platform CUDA \
        --validate-only \
        --box-nm 3.2 \
        --npt-equil-steps 25000 \
        --val-equil-steps 25000 \
        --val-prod-steps "${VAL_PROD_STEPS}" \
        --sample-interval 100 \
        --input-lib "${LIB_JSON}" \
        --output-lib "${SAVE_DIR}/charmm36m_tip3p_calibrated.json" \
        --report-json "${REPORT_JSON}" \
        --residues "${VAL_ARRAY[@]}"
    cp "${REPORT_JSON}" "${REPO_ROOT}/benchmarks/calibration_charmm36m_report.json"
fi

# ---------------------------------------------------------------------------
# Stage 3: BBL (1W4H) Protein pKa Benchmark (pH-REMD)
# ---------------------------------------------------------------------------
BBL_DIR="${SAVE_DIR}/bbl"
if [[ "${RUN_BBL}" == "1" ]]; then
    if [[ "${FORCE_RERUN}" != "1" && -f "${BBL_DIR}/pka_report_bbl.json" ]]; then
        echo "=== [Stage 3/4] Skipping BBL (already exists: ${BBL_DIR}/pka_report_bbl.json) ==="
    else
        echo "=== [Stage 3/4] Running BBL (1W4H) pH-REMD Benchmark ==="
        mkdir -p "${BBL_DIR}"
        pixi run benchmark-protein -- \
            --benchmark bbl \
            --platform CUDA \
            --mode remd \
            --library "${LIB_JSON}" \
            --remd-cycles "${REMD_CYCLES}" \
            --output-dir "${BBL_DIR}"
        cp "${BBL_DIR}/pka_report_bbl.json" "${REPO_ROOT}/benchmarks/pka_report_bbl.json"
    fi
fi

# ---------------------------------------------------------------------------
# Stage 4: HEWL (2LZT) Protein pKa Benchmark (pH-REMD)
# ---------------------------------------------------------------------------
HEWL_DIR="${SAVE_DIR}/hewl"
if [[ "${RUN_HEWL}" == "1" ]]; then
    if [[ "${FORCE_RERUN}" != "1" && -f "${HEWL_DIR}/pka_report_hewl.json" ]]; then
        echo "=== [Stage 4/4] Skipping HEWL (already exists: ${HEWL_DIR}/pka_report_hewl.json) ==="
    else
        echo "=== [Stage 4/4] Running HEWL (2LZT) pH-REMD Benchmark ==="
        mkdir -p "${HEWL_DIR}"
        pixi run benchmark-protein -- \
            --benchmark hewl \
            --platform CUDA \
            --mode remd \
            --library "${LIB_JSON}" \
            --remd-cycles "${REMD_CYCLES}" \
            --output-dir "${HEWL_DIR}"
        cp "${HEWL_DIR}/pka_report_hewl.json" "${REPO_ROOT}/benchmarks/pka_report_hewl.json"
    fi
fi

echo "=== All Requested Colab Stages Complete! ==="
echo "Saved outputs in: ${SAVE_DIR}"
ls -lh "${SAVE_DIR}"
