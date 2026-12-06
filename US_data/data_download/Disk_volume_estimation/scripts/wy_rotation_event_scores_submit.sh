#!/usr/bin/env bash
# Submit the water-year-rotation event scores on Moriah (CPU, glacier).
# PREPARED FOR REVIEW ONLY -- run only after Omri's go on a reviewed, pushed commit.
# Two launches, one at a time, each its own go:
#
#   1. freeze (observations only; opens no prediction):
#      MODE=freeze EXPECTED_COMMIT=<40-hex> DATA_DIR=<package> \
#        THRESHOLDS=<csv> THRESHOLDS_SHA=<sha256> BASIN_META=<csv> BASIN_META_SHA=<sha256> \
#        FLOOR_MM_H=<decided floor> bash -l scripts/wy_rotation_event_scores_submit.sh
#
#   2. score + compare, after the frozen lists and counts were inspected:
#      MODE=score EXPECTED_COMMIT=<40-hex> FROZEN_MANIFEST_SHA=<sha256> \
#        [SMALL_CELLS_ACK=<sha256 of out/frozen/observed_counts.csv>] \
#        bash -l scripts/wy_rotation_event_scores_submit.sh
#      (five cycle tasks, then the comparison with --dependency=afterok)
#
# Refuses unless: the tracked tree is clean; a fast-forward pull lands on
# EXPECTED_COMMIT; that commit is on origin/master (pushed); squeue answers
# (a failed squeue is a refusal, never "nothing queued") and no event-score job
# is queued; the outputs of this mode do not exist yet; the pinned inputs match.
set -euo pipefail
: "${EXPECTED_COMMIT:?set the full 40-hex git commit to launch}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSE: EXPECTED_COMMIT is not a 40-hex commit"; exit 2; }
: "${MODE:?set MODE=freeze or MODE=score}"
ROOT=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
J="${ROOT}/.scratch_local/wy_rotation_event_scores_v001"
STAGEC_OUT="${ROOT}/.scratch_local/wy_rotation_assessment_v001/out"
cd "${ROOT}"
DIRTY=$(git status --porcelain --untracked-files=no)
[ -z "${DIRTY}" ] || { echo "REFUSE: tracked tree differs from HEAD:"; echo "${DIRTY}"; exit 2; }
git pull --ff-only
git log --oneline -1
HEAD=$(git rev-parse HEAD)
[ "${HEAD}" = "${EXPECTED_COMMIT}" ] || { echo "REFUSE: checkout is ${HEAD}, expected ${EXPECTED_COMMIT}"; exit 2; }
git fetch --quiet origin master
git merge-base --is-ancestor "${EXPECTED_COMMIT}" origin/master \
    || { echo "REFUSE: ${EXPECTED_COMMIT} is not on origin/master (push it first)"; exit 2; }
if ! queued=$(squeue -u "${USER}" -h -o '%j'); then
    echo "REFUSE: squeue failed; cannot tell whether an event-score job is queued" >&2; exit 2
fi
if grep -q '^flashnh-wyrot-events' <<<"${queued}"; then
    echo "REFUSE: an event-score job is already queued"; exit 2
fi
mkdir -p "${J}/logs"
sha256sum scripts/wy_rotation_event_scores.sbatch src/baseline/wy_rotation_event_scores.py \
    src/baseline/wy_rotation_scoring.py src/baseline/wy_rotation_assessment.py
COMMON="ALL,EXPECTED_COMMIT=${EXPECTED_COMMIT}"

case "${MODE}" in
freeze)
    for v in DATA_DIR THRESHOLDS THRESHOLDS_SHA BASIN_META BASIN_META_SHA FLOOR_MM_H; do
        [ -n "${!v:-}" ] || { echo "REFUSE: MODE=freeze needs ${v}"; exit 2; }
    done
    [ ! -e "${J}/out/frozen" ] || { echo "REFUSE: ${J}/out/frozen exists (frozen once)"; exit 2; }
    [ -d "${DATA_DIR}/time_series" ] || { echo "REFUSE: ${DATA_DIR}/time_series is not a package folder"; exit 2; }
    echo "${THRESHOLDS_SHA}  ${THRESHOLDS}" | sha256sum -c - || { echo "REFUSE: threshold file is not the pinned one"; exit 2; }
    echo "${BASIN_META_SHA}  ${BASIN_META}" | sha256sum -c - || { echo "REFUSE: basin_meta is not the pinned one"; exit 2; }
    sbatch --job-name=flashnh-wyrot-events-freeze \
        --export="${COMMON},MODE=freeze,DATA_DIR=${DATA_DIR},THRESHOLDS=${THRESHOLDS},THRESHOLDS_SHA=${THRESHOLDS_SHA},BASIN_META=${BASIN_META},BASIN_META_SHA=${BASIN_META_SHA},FLOOR_MM_H=${FLOOR_MM_H}" \
        scripts/wy_rotation_event_scores.sbatch
    ;;
score)
    : "${FROZEN_MANIFEST_SHA:?MODE=score needs FROZEN_MANIFEST_SHA}"
    echo "${FROZEN_MANIFEST_SHA}  ${J}/out/frozen/freeze_manifest.json" | sha256sum -c - \
        || { echo "REFUSE: frozen manifest is not the pinned one"; exit 2; }
    for k in 1 2 3 4 5; do
        [ -f "${STAGEC_OUT}/cycle${k}/scores/assessment_scores.json" ] \
            || { echo "REFUSE: stage-C cycle ${k} has no kept score file"; exit 2; }
        [ ! -e "${J}/out/cycle${k}" ] || { echo "REFUSE: ${J}/out/cycle${k} exists"; exit 2; }
    done
    [ ! -e "${J}/out/comparison" ] || { echo "REFUSE: ${J}/out/comparison exists"; exit 2; }
    SCORE_EXPORT="${COMMON},MODE=score,FROZEN_MANIFEST_SHA=${FROZEN_MANIFEST_SHA}"
    [ -z "${SMALL_CELLS_ACK:-}" ] || SCORE_EXPORT="${SCORE_EXPORT},SMALL_CELLS_ACK=${SMALL_CELLS_ACK}"
    SCORE_JOB=$(sbatch --parsable --job-name=flashnh-wyrot-events-score --array=1-5 \
        --export="${SCORE_EXPORT}" scripts/wy_rotation_event_scores.sbatch)
    echo "score array job ${SCORE_JOB}"
    sbatch --job-name=flashnh-wyrot-events-compare --dependency="afterok:${SCORE_JOB}" --time=01:00:00 \
        --cpus-per-task=2 --mem=16G \
        --export="${COMMON},MODE=compare,FROZEN_MANIFEST_SHA=${FROZEN_MANIFEST_SHA}" \
        scripts/wy_rotation_event_scores.sbatch
    ;;
*)
    echo "REFUSE: unknown MODE=${MODE} (freeze or score)"; exit 2 ;;
esac
