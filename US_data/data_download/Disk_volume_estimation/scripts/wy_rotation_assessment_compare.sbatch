#!/usr/bin/env bash
#SBATCH --job-name=flashnh-wyrot-stagec-compare
#SBATCH --partition=glacier
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
#SBATCH --output=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_assessment_v001/logs/%x-%j.out
#SBATCH --error=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_assessment_v001/logs/%x-%j.err
#
# Stage C comparison (C1-C4 tables + 2026-11-18 headline) over the five
# out/cycle<k>/scores/assessment_scores.json files. CPU only, reads score
# files only, writes out/comparison (write-once). No verdict.
# Submit by hand after the five cycle jobs have been inspected:
#   sbatch --export=ALL,EXPECTED_COMMIT=<40-hex> scripts/wy_rotation_assessment_compare.sbatch
set -euo pipefail
: "${EXPECTED_COMMIT:?set the full 40-hex git commit this job is pinned to}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "EXPECTED_COMMIT is not a 40-hex commit" >&2; exit 1; }
FLASHNH_BASE=/sci/labs/efratmorin/omripo/Flash-NH
REPO_WORKDIR="${FLASHNH_BASE}/repos/flash-nh/US_data/data_download/Disk_volume_estimation"
CANONICAL_PYTHON="${FLASHNH_BASE}/envs/flashnh-moriah/bin/python"
JOB_ROOT="${REPO_WORKDIR}/.scratch_local/wy_rotation_assessment_v001"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="${JOB_ROOT}/cache" MPLCONFIGDIR="${JOB_ROOT}/cache/matplotlib" TMPDIR="${JOB_ROOT}/tmp/${SLURM_JOB_ID:?}"
mkdir -p "${MPLCONFIGDIR}" "${TMPDIR}"
cd "${REPO_WORKDIR}"
[[ "$(git rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || { echo "checkout HEAD is not EXPECTED_COMMIT" >&2; exit 1; }
git diff --quiet HEAD || { echo "tracked tree differs from HEAD (or git failed); refusing" >&2; exit 1; }
[ ! -e "${JOB_ROOT}/out/comparison" ] || { echo "${JOB_ROOT}/out/comparison exists; refusing" >&2; exit 1; }
"${CANONICAL_PYTHON}" scripts/wy_rotation_assessment_compare.py --out "${JOB_ROOT}/out/comparison"
date -u
