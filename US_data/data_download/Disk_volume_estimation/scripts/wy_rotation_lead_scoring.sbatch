#!/usr/bin/env bash
#SBATCH --partition=glacier
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
#SBATCH --output=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_lead_scoring_v001/logs/%x-%A_%a.out
#SBATCH --error=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_lead_scoring_v001/logs/%x-%A_%a.err
#
# Scoring of the lead-time runs of one rotation cycle beside the 6 h run, CPU
# steps. One script, four modes; scripts/wy_rotation_lead_scoring_submit.sh
# submits them in order, each starting only if the one before it succeeded:
#
#   MODE=eligibility  array task = lead: admitted hours of that lead, from the
#                     observations only. Skipped if the table is there already.
#   MODE=pick         array task = lead: technical check of the finished run,
#                     then flood pick and NSE pick on the checkpoint year.
#   (test-year predictions: scripts/wy_rotation_lead_evaluate.sbatch, GPU)
#   MODE=score        array task = lead (6 h included, read-only).
#   MODE=compare      single job: the 6 h numbers must first reproduce the saved
#                     ones; then all leads on shared hours, table and figures.
#
# Never opens WY2026 or the held-out basins. The log carries picks, counts and
# gates only, never a score.
#
# Runtime estimate: eligibility under 1 h per lead; pick 1-2 h per lead (12
# epochs, 5-11 min each); score 15-30 min per lead; compare 1-2 h (it
# reads the observations of all basins again).
#
# PREPARED FOR REVIEW ONLY -- submit after Omri's go on a reviewed, pushed commit.
set -euo pipefail

: "${EXPECTED_COMMIT:?set the full 40-hex git commit this job is pinned to}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "EXPECTED_COMMIT is not a 40-hex commit" >&2; exit 1; }
: "${MODE:?set MODE=eligibility|pick|score|compare}"
: "${CYCLE:?set CYCLE (1-5)}"
[[ "${CYCLE}" =~ ^[1-5]$ ]] || { echo "CYCLE ${CYCLE} outside 1-5" >&2; exit 1; }
: "${MANIFEST:?set MANIFEST (campaign manifest of the lead-time runs)}"
: "${MANIFEST_SHA:?set MANIFEST_SHA (its sha256)}"

FLASHNH_BASE=/sci/labs/efratmorin/omripo/Flash-NH
REPO_WORKDIR="${FLASHNH_BASE}/repos/flash-nh/US_data/data_download/Disk_volume_estimation"
CANONICAL_PYTHON="${FLASHNH_BASE}/envs/flashnh-moriah/bin/python"
PACKAGE_ROOT="${FLASHNH_BASE}/data/stage1_scientific_package_v002"
JOB_ROOT="${REPO_WORKDIR}/.scratch_local/wy_rotation_lead_scoring_v001"
OUT_ROOT="${JOB_ROOT}/out"

export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="${JOB_ROOT}/cache" MPLCONFIGDIR="${JOB_ROOT}/cache/matplotlib"
export TMPDIR="${JOB_ROOT}/tmp/${SLURM_JOB_ID:?}"
mkdir -p "${MPLCONFIGDIR}" "${TMPDIR}" "${OUT_ROOT}"

echo "=== lead-time scoring MODE=${MODE} CYCLE=${CYCLE} task=${SLURM_ARRAY_TASK_ID:-none} ==="; hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID} EXPECTED_COMMIT=${EXPECTED_COMMIT} MANIFEST=${MANIFEST}"
cd "${REPO_WORKDIR}"
test -x "${CANONICAL_PYTHON}" || { echo "canonical python missing" >&2; exit 1; }
[[ "$(git rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || { echo "checkout HEAD is not EXPECTED_COMMIT" >&2; exit 1; }
git diff --quiet HEAD || { echo "tracked tree differs from HEAD (or git failed); refusing" >&2; exit 1; }
git fetch --quiet origin master || echo "WARN: git fetch failed on the node; checking the last fetched origin/master"
git merge-base --is-ancestor "${EXPECTED_COMMIT}" origin/master \
    || { echo "EXPECTED_COMMIT is not on origin/master; refusing" >&2; exit 1; }
echo "${MANIFEST_SHA}  ${MANIFEST}" | sha256sum -c - || { echo "campaign manifest is not the pinned one" >&2; exit 1; }

PY=("${CANONICAL_PYTHON}" scripts/wy_rotation_lead_scoring.py)
COMMON=(--manifest "${MANIFEST}" --out-root "${OUT_ROOT}")
T0=$(date +%s)
case "${MODE}" in
eligibility)
    L="${SLURM_ARRAY_TASK_ID:?submit as an array job, one task per lead}"
    if [ -e "${OUT_ROOT}/eligibility/lead$(printf %02d "${L}")/lead.json" ]; then
        echo "the ${L} h table is there already; its lead and contract are checked whenever it is used"
    else
        "${PY[@]}" eligibility "${COMMON[@]}" --lead "${L}" --package-root "${PACKAGE_ROOT}"
    fi ;;
pick)
    L="${SLURM_ARRAY_TASK_ID:?submit as an array job, one task per lead}"
    "${PY[@]}" check-run "${COMMON[@]}" --cycle "${CYCLE}" --lead "${L}"
    "${PY[@]}" pick "${COMMON[@]}" --cycle "${CYCLE}" --lead "${L}" ;;
score)
    L="${SLURM_ARRAY_TASK_ID:?submit as an array job, one task per lead}"
    "${PY[@]}" score "${COMMON[@]}" --cycle "${CYCLE}" --lead "${L}" ;;
compare)
    : "${LEADS:?set LEADS, e.g. '1 3 6 12'}"
    read -r -a LEAD_LIST <<<"${LEADS}"
    if [ -e "${OUT_ROOT}/cycle${CYCLE}/comparison" ]; then
        echo "cycle ${CYCLE} is compared already; its files are checked again and only the summary is made"
    else
        "${PY[@]}" compare "${COMMON[@]}" --cycle "${CYCLE}" --leads "${LEAD_LIST[@]}"
    fi
    "${PY[@]}" summary "${COMMON[@]}" --cycles "${CYCLE}" ;;
*)  echo "unknown MODE ${MODE}" >&2; exit 1 ;;
esac
echo "RUN wall_s=$(( $(date +%s) - T0 ))"
date -u
