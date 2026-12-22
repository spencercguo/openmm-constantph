#!/bin/bash
#SBATCH --job=calibrate_a14sb
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --time=12:00:00

module load gcc/11.2.0
export CC=$(which gcc) CXX=$(which g++)
module load cuda12.0/toolkit
cd /projects/users/guosx6/cphmd/openmm-constantph
save_dir=/projects/users/guosx6/cphmd/openmm-constantph/
RUN_PROTEIN_BENCHMARKS=1 SAVE_DIR=$save_dir bash scripts/colab_calibrate_amber14sb.sh
