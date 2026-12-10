#!/bin/bash
#SBATCH --job-name=planar488-atomic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --partition=mig
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --signal=USR1@180
#SBATCH --output=verification/atomic-%j.out
#SBATCH --error=verification/atomic-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
TRAINING_PYTHON="${TRAINING_PYTHON:-$PWD/.venv/bin/python}"
ATOMIC_TRAINING_OUTPUT="${ATOMIC_TRAINING_OUTPUT:-$PWD/.runtime/atomic/$SLURM_JOB_ID}"
timeout --signal=TERM --kill-after=30s 2640s \
    srun --cpu-bind=cores "$TRAINING_PYTHON" -u -B \
    -m training_data.planar_488.jobs.train_atomic \
    --output "$ATOMIC_TRAINING_OUTPUT" "$@"
