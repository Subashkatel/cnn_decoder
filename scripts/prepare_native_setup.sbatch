#!/bin/bash
#SBATCH --job-name=planar488-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --signal=USR1@180
#SBATCH --output=verification/native-setup-%j.out
#SBATCH --error=verification/native-setup-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
if (( $# < 1 )); then
    printf 'Usage: sbatch scripts/prepare_native_setup.sbatch OUTPUT_DIRECTORY [options]\n' >&2
    exit 64
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
TRAINING_PYTHON="${TRAINING_PYTHON:-$PWD/.venv/bin/python}"
SETUP_OUTPUT="$1"
shift
timeout --signal=TERM --kill-after=15s 2520s \
    srun --cpu-bind=cores "$TRAINING_PYTHON" -u -B \
    -m training_data.planar_488.jobs.prepare_native_setup --output "$SETUP_OUTPUT" "$@"
