#!/bin/bash
#SBATCH --job-name=planar488-native
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --partition=mig
#SBATCH --gres=gpu:1
#SBATCH --signal=USR1@180
#SBATCH --output=verification/native-%j.out
#SBATCH --error=verification/native-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
TRAINING_PYTHON="${TRAINING_PYTHON:-$PWD/.venv/bin/python}"
NATIVE_TRAINING_OUTPUT="${NATIVE_TRAINING_OUTPUT:-$PWD/.runtime/native/$SLURM_JOB_ID}"
srun --cpu-bind=cores "$TRAINING_PYTHON" -u -B \
    -m training_data.planar_488.jobs.train_native \
    --output "$NATIVE_TRAINING_OUTPUT" "$@"
