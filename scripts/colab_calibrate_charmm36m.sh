#!/usr/bin/env bash
# High-precision production CHARMM36m + TIP3P model-compound calibration & pKa
# validation runner for Google Colab / GCP NVIDIA CUDA GPU instances (~600-1000 ns/day).
#
# Usage:
#   bash scripts/colab_calibrate_charmm36m.sh
#
# Optional environment overrides:
#   RESIDUES="BUF ASP GLU LYS TYR CYS HIS"
#   TI_PROD_STEPS=100000      # 200 ps/window -> 2.2 ns TI per residue
#   IBR_ROUNDS=3
#   IBR_PROD_STEPS=500000     # 1.0 ns/round -> 3.0 ns IBR per residue
#   VAL_PROD_STEPS=1000000    # 2.0 ns/pH -> 6.0 ns validation per residue

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

RESIDUES="${RESIDUES:-BUF ASP GLU LYS TYR CYS HIS}"
TI_EQUIL_STEPS="${TI_EQUIL_STEPS:-15000}"
TI_PROD_STEPS="${TI_PROD_STEPS:-100000}"
IBR_ROUNDS="${IBR_ROUNDS:-3}"
IBR_EQUIL_STEPS="${IBR_EQUIL_STEPS:-15000}"
IBR_PROD_STEPS="${IBR_PROD_STEPS:-500000}"
VAL_EQUIL_STEPS="${VAL_EQUIL_STEPS:-25000}"
VAL_PROD_STEPS="${VAL_PROD_STEPS:-1000000}"

echo "=== Running Production CHARMM36m + TIP3P Calibration on CUDA ==="
# shellcheck disable=SC2086
pixi run calibrate \
    --platform CUDA \
    --residues ${RESIDUES} \
    --box-nm 3.2 \
    --npt-equil-steps 25000 \
    --ti-equil-steps "${TI_EQUIL_STEPS}" \
    --ti-prod-steps "${TI_PROD_STEPS}" \
    --ibr-rounds "${IBR_ROUNDS}" \
    --ibr-equil-steps "${IBR_EQUIL_STEPS}" \
    --ibr-prod-steps "${IBR_PROD_STEPS}" \
    --val-equil-steps "${VAL_EQUIL_STEPS}" \
    --val-prod-steps "${VAL_PROD_STEPS}" \
    --sample-interval 100 \
    --output-lib omm_cph/data/charmm36m_tip3p_calibrated.json \
    --report-json docs/calibration_charmm36m_report.json
