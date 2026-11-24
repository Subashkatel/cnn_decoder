#!/bin/bash
#SBATCH --job-name=planar488-native-compare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --partition=mig
#SBATCH --gres=gpu:1
#SBATCH --output=verification/native-compare-%j.out
#SBATCH --error=verification/native-compare-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
if (( $# < 1 || $# > 2 )); then
    printf 'Usage: sbatch scripts/compare_native.sbatch TRAINING_DIRECTORY [OUTPUT_DIRECTORY]\n' >&2
    exit 64
fi
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
TRAINING_PYTHON="${TRAINING_PYTHON:-$PWD/.venv/bin/python}"
GPU_CLEANUP_PYTHON="${GPU_CLEANUP_PYTHON:-$PWD/.venv-gpu-cleanup/bin/python}"
NATIVE_TRAINING_DIRECTORY="$1"
NATIVE_COMPARISON_OUTPUT="${2:-$PWD/.runtime/native_comparisons/$SLURM_JOB_ID}"
NATIVE_VALIDATION_SHOTS="${NATIVE_VALIDATION_SHOTS:-16384}"
NATIVE_TEST_SHOTS="${NATIVE_TEST_SHOTS:-25000}"
NATIVE_PHYSICAL_CHUNK_SIZE="${NATIVE_PHYSICAL_CHUNK_SIZE:-128}"
NATIVE_INFERENCE_BATCH_SIZE="${NATIVE_INFERENCE_BATCH_SIZE:-128}"
NATIVE_INFERENCE_PRECISION="${NATIVE_INFERENCE_PRECISION:-fp32}"
NATIVE_CLEANUP_PRESET="${NATIVE_CLEANUP_PRESET:-bp10-minllr-jobs}"
NATIVE_JOB_SECONDS="${NATIVE_JOB_SECONDS:-2520}"
NATIVE_RESUME_ARGUMENTS=()
if [[ "${NATIVE_RESUME:-0}" == 1 ]]; then
    NATIVE_RESUME_ARGUMENTS=(--resume)
fi
NATIVE_STARTED_SECONDS=$SECONDS

run_stage() {
    local remaining_seconds=$((NATIVE_JOB_SECONDS - SECONDS + NATIVE_STARTED_SECONDS))
    if (( remaining_seconds < 180 )); then
        printf 'Comparison saved. Resume with the same output directory.\n'
        exit 75
    fi
    srun --cpu-bind=cores "$@" --seconds "$remaining_seconds" "${NATIVE_RESUME_ARGUMENTS[@]}"
}
NATIVE_SETUP_ARGUMENTS=()
if [[ -n "${NATIVE_SETUP_CACHE:-}" ]]; then
    NATIVE_SETUP_ARGUMENTS=(--setup-cache "$NATIVE_SETUP_CACHE")
fi
NATIVE_POLICY_ARGUMENTS=()
if [[ -n "${NATIVE_CORRECTION_POLICIES:-}" ]]; then
    read -r -a NATIVE_POLICY_NAMES <<< "$NATIVE_CORRECTION_POLICIES"
    NATIVE_POLICY_ARGUMENTS=(--policies "${NATIVE_POLICY_NAMES[@]}")
fi

run_stage "$TRAINING_PYTHON" -u -B \
    -m training_data.planar_488.jobs.prepare_native_comparison \
    --training-output "$NATIVE_TRAINING_DIRECTORY" \
    --output "$NATIVE_COMPARISON_OUTPUT/validation" \
    --phase validation --shots-per-case "$NATIVE_VALIDATION_SHOTS" \
    --chunk-size "$NATIVE_PHYSICAL_CHUNK_SIZE" \
    --inference-batch-size "$NATIVE_INFERENCE_BATCH_SIZE" \
    --inference-precision "$NATIVE_INFERENCE_PRECISION" \
    "${NATIVE_SETUP_ARGUMENTS[@]}" \
    "${NATIVE_POLICY_ARGUMENTS[@]}"

run_stage "$GPU_CLEANUP_PYTHON" -u -B \
    -m training_data.planar_488.jobs.compare_native \
    --prepared "$NATIVE_COMPARISON_OUTPUT/validation" \
    --output "$NATIVE_COMPARISON_OUTPUT/selection" --phase select \
    --presets "$NATIVE_CLEANUP_PRESET"

run_stage "$TRAINING_PYTHON" -u -B \
    -m training_data.planar_488.jobs.prepare_native_comparison \
    --training-output "$NATIVE_TRAINING_DIRECTORY" \
    --output "$NATIVE_COMPARISON_OUTPUT/test" \
    --selection "$NATIVE_COMPARISON_OUTPUT/selection/comparison.json" \
    --phase test --shots-per-case "$NATIVE_TEST_SHOTS" \
    --chunk-size "$NATIVE_PHYSICAL_CHUNK_SIZE" \
    --inference-batch-size "$NATIVE_INFERENCE_BATCH_SIZE" \
    --inference-precision "$NATIVE_INFERENCE_PRECISION" \
    "${NATIVE_SETUP_ARGUMENTS[@]}"

run_stage "$GPU_CLEANUP_PYTHON" -u -B \
    -m training_data.planar_488.jobs.compare_native \
    --prepared "$NATIVE_COMPARISON_OUTPUT/test" \
    --output "$NATIVE_COMPARISON_OUTPUT/comparison" \
    --selection "$NATIVE_COMPARISON_OUTPUT/selection/comparison.json" --phase test
