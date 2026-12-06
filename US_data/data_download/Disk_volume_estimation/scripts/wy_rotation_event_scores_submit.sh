#!/usr/bin/env bash
# Submit the water-year-rotation event scores on Moriah (CPU, glacier).
# PREPARED FOR REVIEW ONLY -- run only after Omri's go on a reviewed, pushed commit.
# Two launches, one at a time, each its own go. Every mode needs FLOOR_MM_H: each
# floor has its own output root .scratch_local/wy_rotation_event_scores_v001/floor_<FLOOR_MM_H>/out
# with its own frozen manifest.
#
#   1. freeze (observations only; opens no prediction):
#      MODE=freeze EXPECTED_COMMIT=<40-hex> FLOOR_MM_H=<decided floor> DATA_DIR=<package> \
#        THRESHOLDS=<csv> THRESHOLDS_SHA=<sha256> BASIN_META=<csv> BASIN_META_SHA=<sha256> \
#        SLOPE=<csv> SLOPE_SHA=<sha256> [SLOPE_COLUMN=SLOPE_PCT] \
#        [FLASHINESS=<csv> FLASHINESS_SHA=<sha256> [FLASHINESS_COLUMN=rbi]] \
#        bash -l scripts/wy_rotation_event_scores_submit.sh
#      SLOPE: basin attribute file with STAID or gauge_id (e.g. the package attributes/attributes.csv).
#      FLASHINESS is optional (observation-only, from the threshold session) and refuses without its sha.
#
#   2. score + compare, after the frozen lists and counts were inspected:
#      MODE=score EXPECTED_COMMIT=<40-hex> FLOOR_MM_H=<same floor> FROZEN_MANIFEST_SHA=<sha256> \
#        STAGEC_SHA_1=... STAGEC_SHA_2=... STAGEC_SHA_3=... STAGEC_SHA_4=... STAGEC_SHA_5=... \
#        [SMALL_CELLS_ACK=<sha256 of floor_<FLOOR_MM_H>/out/frozen/observed_counts.csv>] \
#        bash -l scripts/wy_rotation_event_scores_submit.sh
#      (five cycle tasks, then the comparison with --dependency=afterok)
#
#      STAGEC_SHA_k pins .scratch_local/wy_rotation_assessment_v001/out/cycle<k>/scores/assessment_scores.json.
#      The canonical stage-C evidence set is Moriah array job 46935449 (local copy:
#      .scratch_local/wy_rotation_assessment_v001/evidence_job46935449/), whose sha256 values are
#        STAGEC_SHA_1=8def7805412df5e4eb0ad7cd63f1782838694255b8d85612a60a70abe0d927d7
#        STAGEC_SHA_2=e7368368df9e198bc8990e55c597f2cf6dde8c67388e2188c08440559fd7291b
#        STAGEC_SHA_3=bd13d453365848f21916109a6538aeaa13b5753b602d614181f17fe83c49cf66
#        STAGEC_SHA_4=056da2cbc64f12f54793c4f266303f4effb1d0f33809327df2110c533e042188
#        STAGEC_SHA_5=e8c2f8d9ead262e287779723121ec3f3eacd306ecd6cb24104f51f01ffd7381e
#      They are required variables, not defaults: the launch states them explicitly.
#
# Refuses unless: the tracked tree is clean; a fast-forward pull lands on
# EXPECTED_COMMIT; that commit is on origin/master (pushed); squeue answers
# (a failed squeue is a refusal, never "nothing queued") and no event-score job
# is queued; the outputs of this mode do not exist yet; the pinned inputs match.
set -euo pipefail
: "${EXPECTED_COMMIT:?set the full 40-hex git commit to launch}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSE: EXPECTED_COMMIT is not a 40-hex commit"; exit 2; }
: "${MODE:?set MODE=freeze or MODE=score}"
: "${FLOOR_MM_H:?set FLOOR_MM_H (the decided threshold floor, mm/h; it names the output root)}"
[[ "${FLOOR_MM_H}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "REFUSE: FLOOR_MM_H=${FLOOR_MM_H} is not a plain decimal"; exit 2; }
ROOT=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
J="${ROOT}/.scratch_local/wy_rotation_event_scores_v001"
OUT="${J}/floor_${FLOOR_MM_H}/out"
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
COMMON="ALL,EXPECTED_COMMIT=${EXPECTED_COMMIT},FLOOR_MM_H=${FLOOR_MM_H}"

case "${MODE}" in
freeze)
    for v in DATA_DIR THRESHOLDS THRESHOLDS_SHA BASIN_META BASIN_META_SHA SLOPE SLOPE_SHA; do
        [ -n "${!v:-}" ] || { echo "REFUSE: MODE=freeze needs ${v}"; exit 2; }
    done
    if [ -n "${FLASHINESS:-}" ] || [ -n "${FLASHINESS_SHA:-}" ]; then
        [ -n "${FLASHINESS:-}" ] && [ -n "${FLASHINESS_SHA:-}" ] \
            || { echo "REFUSE: FLASHINESS and FLASHINESS_SHA go together (the flashiness file must be pinned)"; exit 2; }
    fi
    [ ! -e "${OUT}/frozen" ] || { echo "REFUSE: ${OUT}/frozen exists (frozen once)"; exit 2; }
    [ -d "${DATA_DIR}/time_series" ] || { echo "REFUSE: ${DATA_DIR}/time_series is not a package folder"; exit 2; }
    echo "${THRESHOLDS_SHA}  ${THRESHOLDS}" | sha256sum -c - || { echo "REFUSE: threshold file is not the pinned one"; exit 2; }
    echo "${BASIN_META_SHA}  ${BASIN_META}" | sha256sum -c - || { echo "REFUSE: basin_meta is not the pinned one"; exit 2; }
    echo "${SLOPE_SHA}  ${SLOPE}" | sha256sum -c - || { echo "REFUSE: slope file is not the pinned one"; exit 2; }
    FREEZE_EXPORT="${COMMON},MODE=freeze,DATA_DIR=${DATA_DIR},THRESHOLDS=${THRESHOLDS},THRESHOLDS_SHA=${THRESHOLDS_SHA},BASIN_META=${BASIN_META},BASIN_META_SHA=${BASIN_META_SHA},SLOPE=${SLOPE},SLOPE_SHA=${SLOPE_SHA},SLOPE_COLUMN=${SLOPE_COLUMN:-SLOPE_PCT}"
    if [ -n "${FLASHINESS:-}" ]; then
        echo "${FLASHINESS_SHA}  ${FLASHINESS}" | sha256sum -c - || { echo "REFUSE: flashiness file is not the pinned one"; exit 2; }
        FREEZE_EXPORT="${FREEZE_EXPORT},FLASHINESS=${FLASHINESS},FLASHINESS_SHA=${FLASHINESS_SHA},FLASHINESS_COLUMN=${FLASHINESS_COLUMN:-rbi}"
    fi
    sbatch --job-name=flashnh-wyrot-events-freeze --export="${FREEZE_EXPORT}" \
        scripts/wy_rotation_event_scores.sbatch
    ;;
score)
    : "${FROZEN_MANIFEST_SHA:?MODE=score needs FROZEN_MANIFEST_SHA}"
    echo "${FROZEN_MANIFEST_SHA}  ${OUT}/frozen/freeze_manifest.json" | sha256sum -c - \
        || { echo "REFUSE: frozen manifest is not the pinned one"; exit 2; }
    SHA_EXPORT=""
    for k in 1 2 3 4 5; do
        v="STAGEC_SHA_${k}"
        sha="${!v:-}"
        [[ "${sha}" =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSE: MODE=score needs ${v} (64 lower-case hex)"; exit 2; }
        f="${STAGEC_OUT}/cycle${k}/scores/assessment_scores.json"
        [ -f "${f}" ] || { echo "REFUSE: stage-C cycle ${k} has no kept score file"; exit 2; }
        echo "${sha}  ${f}" | sha256sum -c - || { echo "REFUSE: stage-C cycle ${k} score file is not the pinned one"; exit 2; }
        [ ! -e "${OUT}/cycle${k}" ] || { echo "REFUSE: ${OUT}/cycle${k} exists"; exit 2; }
        SHA_EXPORT="${SHA_EXPORT},${v}=${sha}"
    done
    [ ! -e "${OUT}/comparison" ] || { echo "REFUSE: ${OUT}/comparison exists"; exit 2; }
    SCORE_EXPORT="${COMMON},MODE=score,FROZEN_MANIFEST_SHA=${FROZEN_MANIFEST_SHA}${SHA_EXPORT}"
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
