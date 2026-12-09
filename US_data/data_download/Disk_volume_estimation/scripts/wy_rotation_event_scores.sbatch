#!/usr/bin/env bash
#SBATCH --partition=glacier
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
#SBATCH --output=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_event_scores_v001/logs/%x-%A_%a.out
#SBATCH --error=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_event_scores_v001/logs/%x-%A_%a.err
#
# Event scores of the water-year rotation (design of 2026-12-03), CPU only.
# One script, three modes, submitted ONLY by scripts/wy_rotation_event_scores_submit.sh
# (which sets --job-name, and --array=1-5 for MODE=score):
#
#   MODE=freeze   observations only: per-basin 2-year / 5-year thresholds,
#                 observed events and counts per region and cycle, written once
#                 with a sha256 manifest into out/frozen. Opens no prediction.
#   MODE=score    one array task per cycle (1-5): reads the kept stage-C NH
#                 result files through the stage-C reading code; the score file is
#                 checked against STAGEC_SHA_<k> here and again in Python before any read,
#                 builds predicted events, writes out/cycle<k>/cycle<k>_event_scores.json.
#   MODE=compare  pools the five score files: recall / precision / CSI per region,
#                 arm minus reference with a basin bootstrap (2,000 resamples,
#                 seed 20261115) and k-of-5; C1 headline with C2 beside it.
#                 Writes out/comparison. Reports only, no verdict.
#
# Every mode needs FLOOR_MM_H: "out" above is floor_<FLOOR_MM_H>/out, one output
# root (and one frozen manifest) per threshold floor.
#
# Never opens WY2026, the spatial holdout or California; the log carries counts,
# paths and sha256 values only, never a metric value.
#
# Runtime estimate: freeze ~1-2 h on 8 workers (2,307 basins x 5 cycles of
# package reads); score ~0.5-1 h per cycle; compare minutes. 6 h asked.
#
# PREPARED FOR REVIEW ONLY -- submit after Omri's go on a reviewed, pushed commit.
set -euo pipefail

: "${EXPECTED_COMMIT:?set the full 40-hex git commit this job is pinned to}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "EXPECTED_COMMIT is not a 40-hex commit" >&2; exit 1; }
: "${MODE:?set MODE=freeze|score|compare}"
: "${FLOOR_MM_H:?set FLOOR_MM_H (decided threshold floor, mm/h; it names the output root)}"
[[ "${FLOOR_MM_H}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "FLOOR_MM_H is not a plain decimal" >&2; exit 1; }

FLASHNH_BASE=/sci/labs/efratmorin/omripo/Flash-NH
REPO_WORKDIR="${FLASHNH_BASE}/repos/flash-nh/US_data/data_download/Disk_volume_estimation"
CANONICAL_PYTHON="${FLASHNH_BASE}/envs/flashnh-moriah/bin/python"
SL="${REPO_WORKDIR}/.scratch_local"
JOB_ROOT="${SL}/wy_rotation_event_scores_v001"
OUT_ROOT="${JOB_ROOT}/floor_${FLOOR_MM_H}/out"
FROZEN_DIR="${OUT_ROOT}/frozen"
SPLIT_CONTRACT="${SL}/wy_rotation_runs_v001/campaign/split_contract_v001.json"
STAGEC_OUT="${SL}/wy_rotation_assessment_v001/out"

export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="${JOB_ROOT}/cache" MPLCONFIGDIR="${JOB_ROOT}/cache/matplotlib"
export TMPDIR="${JOB_ROOT}/tmp/${SLURM_JOB_ID:?}"
mkdir -p "${MPLCONFIGDIR}" "${TMPDIR}"

echo "=== wy_rotation event scores MODE=${MODE} ==="; hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID} ARRAY=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-} EXPECTED_COMMIT=${EXPECTED_COMMIT}"
cd "${REPO_WORKDIR}"
test -x "${CANONICAL_PYTHON}" || { echo "canonical python missing" >&2; exit 1; }
[[ "$(git rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || { echo "checkout HEAD is not EXPECTED_COMMIT" >&2; exit 1; }
git diff --quiet HEAD || { echo "tracked tree differs from HEAD (or git failed); refusing" >&2; exit 1; }
git fetch --quiet origin master || echo "WARN: git fetch failed on the node; checking the last fetched origin/master"
git merge-base --is-ancestor "${EXPECTED_COMMIT}" origin/master \
    || { echo "EXPECTED_COMMIT is not on origin/master; refusing" >&2; exit 1; }
PY=("${CANONICAL_PYTHON}" -m src.baseline.wy_rotation_event_scores)
T0=$(date +%s)

case "${MODE}" in
freeze)
    : "${DATA_DIR:?set DATA_DIR (the NH package folder the stage-C runs read)}"
    : "${THRESHOLDS:?set THRESHOLDS (frozen per-basin 2-year/5-year threshold CSV)}"
    : "${THRESHOLDS_SHA:?set THRESHOLDS_SHA}"
    : "${BASIN_META:?set BASIN_META (basin_meta CSV: STAID, HUC02, DRAIN_SQKM, frac_snow)}"
    : "${BASIN_META_SHA:?set BASIN_META_SHA}"
    : "${SLOPE:?set SLOPE (basin slope file, STAID or gauge_id)}"
    : "${SLOPE_SHA:?set SLOPE_SHA}"
    FLASH_ARGS=()
    if [ -n "${FLASHINESS:-}" ] || [ -n "${FLASHINESS_SHA:-}" ]; then
        { [ -n "${FLASHINESS:-}" ] && [ -n "${FLASHINESS_SHA:-}" ]; } \
            || { echo "FLASHINESS and FLASHINESS_SHA go together" >&2; exit 1; }
        echo "${FLASHINESS_SHA}  ${FLASHINESS}" | sha256sum -c - || { echo "flashiness file is not the pinned one" >&2; exit 1; }
        FLASH_ARGS=(--flashiness "${FLASHINESS}" --flashiness-sha256 "${FLASHINESS_SHA}"
                    --flashiness-column "${FLASHINESS_COLUMN:-rbi}")
    fi
    LIFT=()
    [ -z "${LIFT_SHARE_ACCEPT:-}" ] || LIFT=(--accept-lift-share "${LIFT_SHARE_ACCEPT}")
    [ ! -e "${FROZEN_DIR}/freeze_manifest.json" ] || { echo "${FROZEN_DIR} already frozen; written once" >&2; exit 1; }
    echo "${THRESHOLDS_SHA}  ${THRESHOLDS}" | sha256sum -c - || { echo "threshold file is not the pinned one" >&2; exit 1; }
    echo "${BASIN_META_SHA}  ${BASIN_META}" | sha256sum -c - || { echo "basin_meta is not the pinned one" >&2; exit 1; }
    echo "${SLOPE_SHA}  ${SLOPE}" | sha256sum -c - || { echo "slope file is not the pinned one" >&2; exit 1; }
    "${PY[@]}" freeze --project-root "${REPO_WORKDIR}" --split-contract "${SPLIT_CONTRACT}" \
        --data-dir "${DATA_DIR}" --thresholds "${THRESHOLDS}" --thresholds-sha256 "${THRESHOLDS_SHA}" \
        --floor-mm-h "${FLOOR_MM_H}" --basin-meta "${BASIN_META}" --basin-meta-sha256 "${BASIN_META_SHA}" \
        --slope "${SLOPE}" --slope-sha256 "${SLOPE_SHA}" --slope-column "${SLOPE_COLUMN:-SLOPE_PCT}" \
        ${FLASH_ARGS[@]+"${FLASH_ARGS[@]}"} ${LIFT[@]+"${LIFT[@]}"} --out-dir "${FROZEN_DIR}" --workers "${SLURM_CPUS_PER_TASK:-8}"
    sha256sum "${FROZEN_DIR}"/*
    ;;
score)
    : "${SLURM_ARRAY_TASK_ID:?submit MODE=score as an array job (--array=1-5)}"
    [[ "${SLURM_ARRAY_TASK_ID}" =~ ^[1-5]$ ]] || { echo "array index ${SLURM_ARRAY_TASK_ID} outside 1-5" >&2; exit 1; }
    : "${FROZEN_MANIFEST_SHA:?set FROZEN_MANIFEST_SHA (sha256 of out/frozen/freeze_manifest.json)}"
    K="${SLURM_ARRAY_TASK_ID}"
    SHA_VAR="STAGEC_SHA_${K}"
    STAGEC_SHA="${!SHA_VAR:-}"
    [[ "${STAGEC_SHA}" =~ ^[0-9a-f]{64}$ ]] || { echo "set ${SHA_VAR} (64 lower-case hex)" >&2; exit 1; }
    STAGEC_FILE="${STAGEC_OUT}/cycle${K}/scores/assessment_scores.json"
    echo "${STAGEC_SHA}  ${STAGEC_FILE}" | sha256sum -c - \
        || { echo "stage-C cycle ${K} score file is not the pinned one" >&2; exit 1; }
    echo "${FROZEN_MANIFEST_SHA}  ${FROZEN_DIR}/freeze_manifest.json" | sha256sum -c - \
        || { echo "frozen manifest is not the pinned one" >&2; exit 1; }
    [ ! -e "${OUT_ROOT}/cycle${K}/cycle${K}_event_scores.json" ] \
        || { echo "cycle ${K} event scores exist; a cycle is scored once" >&2; exit 1; }
    ACK=()
    [ -z "${SMALL_CELLS_ACK:-}" ] || ACK=(--small-cells-ack "${SMALL_CELLS_ACK}")
    "${PY[@]}" score --project-root "${REPO_WORKDIR}" --cycle "${K}" --frozen-dir "${FROZEN_DIR}" \
        --frozen-manifest-sha256 "${FROZEN_MANIFEST_SHA}" \
        --assessment-scores "${STAGEC_FILE}" --assessment-scores-sha256 "${STAGEC_SHA}" \
        --expected-floor-mm-h "${FLOOR_MM_H}" ${ACK[@]+"${ACK[@]}"} --out-dir "${OUT_ROOT}/cycle${K}"
    ;;
compare)
    : "${FROZEN_MANIFEST_SHA:?set FROZEN_MANIFEST_SHA}"
    [ ! -e "${OUT_ROOT}/comparison" ] || { echo "${OUT_ROOT}/comparison exists; refusing" >&2; exit 1; }
    SCORE_FILES=()
    for k in 1 2 3 4 5; do SCORE_FILES+=("${OUT_ROOT}/cycle${k}/cycle${k}_event_scores.json"); done
    "${PY[@]}" compare --frozen-dir "${FROZEN_DIR}" --frozen-manifest-sha256 "${FROZEN_MANIFEST_SHA}" \
        --score-files "${SCORE_FILES[@]}" --expected-floor-mm-h "${FLOOR_MM_H}" \
        --out-dir "${OUT_ROOT}/comparison"
    ;;
*)
    echo "unknown MODE=${MODE}" >&2; exit 1 ;;
esac
echo "wall_s=$(( $(date +%s) - T0 ))"
date -u
