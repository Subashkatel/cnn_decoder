#!/bin/bash
#SBATCH --job-name=atomic-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --partition=mig
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --signal=USR1@180
#SBATCH --output=verification/atomic-prepare-%j.out
#SBATCH --error=verification/atomic-prepare-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
TRAINING_PYTHON="${TRAINING_PYTHON:-$PWD/.venv/bin/python}"
timeout --signal=TERM --kill-after=30s 2640s \
    srun --cpu-bind=cores "$TRAINING_PYTHON" -u -B \
    -m training_data.planar_488.jobs.prepare_atomic_comparison "$@"
