#!/usr/bin/env bash
# Submit the steps of one sealed-scope opening on Moriah (W5).
# PREPARED FOR REVIEW ONLY -- run only after Omri's approval file and go.
#
# Two submissions, with the ledger commit between them:
#   PHASE=claim    EXPECTED_COMMIT=<approved 40-hex> STAGE_ID=stage1 SCOPE=wy2026_development \
#                  MANIFEST=... PROCEDURE=... CLAIM_ARGS="--approval ... --package ... ..." \
#                  bash -l scripts/sealed_opening_submit.sh
#     then: copy the receipt here, scripts/record_sealed_opening.py on the copy, commit and push the ledger;
#   PHASE=evaluate EXPECTED_COMMIT=<the ledger commit> STAGE_ID=... SCOPE=... MANIFEST=... PROCEDURE=... \
#                  bash -l scripts/sealed_opening_submit.sh
#     submits the 5-task cycle array and the finalise job (afterok on the whole array).
# After finalise, per slot (sealed event scores, Omri 2026-12-08 choices 1-6):
#   PHASE=events-freeze EXPECTED_COMMIT=... STAGE_ID=... SCOPE=... MANIFEST=... PROCEDURE=... SLOT=<slot> \
#                  DEV_FREEZE_DIR=<WY2021-25 event freeze> DEV_FREEZE_SHA256=<its manifest sha256> \
#                  bash -l scripts/sealed_opening_submit.sh
#                  [HOLDOUT_TABLE=<held-out basin table> HOLDOUT_TABLE_SHA256=<its sha256>]   (held-out slots)
#                  [LIFT_SHARE_ACCEPTANCE=<acceptance .json> LIFT_SHARE_ACCEPTANCE_SHA256=<its sha256>]
#     then Omri reads the slot's observed counts (the pause, choice 6) and gives their sha256 as ACK;
#   PHASE=events-score (the same variables) ACK=<observed_counts.csv sha256> bash -l scripts/sealed_opening_submit.sh
#
# Refuses unless: the tracked tree is clean; a fast-forward pull lands on EXPECTED_COMMIT; that commit is
# on origin/master; no sealed-opening job is queued; for claim, the scope has no claim in the stage's folder;
# for evaluate, the scope is claimed and not finalised; for events-*, the scope is finalised, the slot belongs
# to it and the slot's event-score folder does not exist (events-freeze: nor its frozen counts).
set -euo pipefail
: "${PHASE:?claim|evaluate|events-freeze|events-score}" "${STAGE_ID:?}" "${SCOPE:?}" "${MANIFEST:?}" "${PROCEDURE:?}"
: "${EXPECTED_COMMIT:?set the full 40-hex git commit to launch}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSE: EXPECTED_COMMIT is not a 40-hex commit"; exit 2; }
[[ "${STAGE_ID}" =~ ^stage[1-3]$ ]] || { echo "REFUSE: STAGE_ID ${STAGE_ID}"; exit 2; }
[[ "${SCOPE}" =~ ^(wy2026_development|spatial_holdout_nonca)$ ]] || { echo "REFUSE: SCOPE ${SCOPE}"; exit 2; }
# Review 2026-12-08, item O4: sbatch --export splits on commas, and the job splits CLAIM_ARGS on spaces
# (a * or ? there would glob); refuse those characters rather than pass a silently changed value.
for NAME in MANIFEST PROCEDURE CLAIM_ARGS SLOT DEV_FREEZE_DIR DEV_FREEZE_SHA256 ACK \
    HOLDOUT_TABLE HOLDOUT_TABLE_SHA256 LIFT_SHARE_ACCEPTANCE LIFT_SHARE_ACCEPTANCE_SHA256; do
    VALUE="${!NAME-}"
    if [[ "${VALUE}" == *[,*?]* ]]; then
        echo "REFUSE: ${NAME} holds a comma, * or ? (sbatch --export splits on commas; the job word-splits CLAIM_ARGS)"
        exit 2
    fi
done
ROOT=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
J="${ROOT}/.scratch_local/sealed_opening_jobs"
S="${ROOT}/.scratch_local/sealed_openings/${STAGE_ID}/${SCOPE}"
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
    echo "REFUSE: squeue failed; cannot tell whether a sealed-opening job is queued" >&2; exit 2
fi
if grep -q '^flashnh-sealed-open' <<<"${queued}"; then
    echo "REFUSE: a sealed-opening job is already queued"; exit 2
fi
case "${PHASE}" in
    claim|evaluate) [ ! -e "${S}/opening" ] || { echo "REFUSE: ${S}/opening exists (finalised)"; exit 2; } ;;
    events-freeze|events-score)
        [ -d "${S}/opening" ] || { echo "REFUSE: ${S}/opening does not exist (not finalised)"; exit 2; }
        : "${SLOT:?}" "${DEV_FREEZE_DIR:?}" "${DEV_FREEZE_SHA256:?}"
        case "${SCOPE}:${SLOT}" in
            wy2026_development:dev_wy2026) SD=dev26 ;;
            spatial_holdout_nonca:holdout_rotation_year) SD=horot ;;
            spatial_holdout_nonca:holdout_wy2026) SD=ho26 ;;
            *) echo "REFUSE: slot ${SLOT} does not belong to scope ${SCOPE}"; exit 2 ;;
        esac
        [ ! -e "${S}/event_scores/${SD}" ] || { echo "REFUSE: ${S}/event_scores/${SD} exists (written)"; exit 2; }
        if [ "${PHASE}" = events-freeze ]; then
            [ -z "${ACK:-}" ] || { echo "REFUSE: the freeze takes no ACK"; exit 2; }
            [ ! -e "${S}/event_scores/${SD}.staging/frozen/freeze_manifest.json" ] \
                || { echo "REFUSE: slot ${SLOT} is already frozen; next is PHASE=events-score"; exit 2; }
        else
            : "${ACK:?the observed counts sha256 Omri acknowledged}"
            [ -e "${S}/event_scores/${SD}.staging/frozen/freeze_manifest.json" ] \
                || { echo "REFUSE: slot ${SLOT} is not frozen; run PHASE=events-freeze first"; exit 2; }
        fi ;;
esac
mkdir -p "${J}/logs"
# Review 2026-12-08, item O5: a log line only. Nothing compares these; each step checks the scoring
# procedure's files itself (verify_scoring_procedure) and the claim/ledger commits (step_cycle, step_finalise).
echo "sha256 of the launch files (log line only; each step checks the procedure's files itself):"
sha256sum scripts/sealed_opening.sbatch scripts/sealed_opening_run.py src/baseline/sealed_opening_runner.py \
    src/baseline/sealed_opening_hour_scores.py src/baseline/sealed_scope_opening.py src/baseline/wy2026_opening.py \
    src/baseline/sealed_event_scores.py src/baseline/wy_rotation_event_scores.py
EXPORT="ALL,EXPECTED_COMMIT=${EXPECTED_COMMIT},STAGE_ID=${STAGE_ID},SCOPE=${SCOPE},MANIFEST=${MANIFEST},PROCEDURE=${PROCEDURE}"
case "${PHASE}" in
    claim)
        : "${CLAIM_ARGS:?the claim --approval/--package/--slot-package/--dev-freeze-dir and --threshold-table (or the held-out --holdout-basin-file/--holdout-table/--holdout-table-sha256/--holdout-threshold-table/--holdout-threshold-table-sha256, plus --holdout-accept-lift-share only with the written acceptance of Omri) arguments}"
        [ ! -e "${S}" ] || { echo "REFUSE: ${S} exists (already claimed in this stage)"; exit 2; }
        sbatch --export="${EXPORT},STEP=claim,CLAIM_ARGS=${CLAIM_ARGS}" scripts/sealed_opening.sbatch ;;
    evaluate)
        [ -e "${S}/SEALED_SCOPE_OPENED.json" ] || { echo "REFUSE: ${SCOPE} is not claimed in ${STAGE_ID}"; exit 2; }
        # Review 2026-12-08, M2: the claim step finished (thresholds frozen); step_cycle checks it in full.
        [ -e "${S}/SCOPE_THRESHOLDS_FROZEN.json" ] \
            || { echo "REFUSE: ${SCOPE} thresholds are not frozen; the claim step did not finish"; exit 2; }
        A=$(sbatch --parsable --array=1-5 --export="${EXPORT},STEP=cycle" scripts/sealed_opening.sbatch)
        echo "cycle array ${A}"
        F=$(sbatch --parsable --dependency="afterok:${A}" --export="${EXPORT},STEP=finalise" \
            scripts/sealed_opening.sbatch)
        echo "finalise ${F} (afterok:${A})" ;;
    events-freeze|events-score)
        EV="${EXPORT},SLOT=${SLOT},DEV_FREEZE_DIR=${DEV_FREEZE_DIR},DEV_FREEZE_SHA256=${DEV_FREEZE_SHA256}"
        if [ "${PHASE}" = events-freeze ]; then
            # Optional held-out / acceptance variables: added only when set (review 2026-12-13, S1).
            for NAME in HOLDOUT_TABLE HOLDOUT_TABLE_SHA256 LIFT_SHARE_ACCEPTANCE LIFT_SHARE_ACCEPTANCE_SHA256; do
                [ -z "${!NAME:-}" ] || EV="${EV},${NAME}=${!NAME}"
            done
            sbatch --export="${EV},STEP=event-scores-freeze" scripts/sealed_opening.sbatch
        else
            for NAME in HOLDOUT_TABLE HOLDOUT_TABLE_SHA256 LIFT_SHARE_ACCEPTANCE LIFT_SHARE_ACCEPTANCE_SHA256; do
                [ -z "${!NAME:-}" ] || { echo "REFUSE: ${NAME} belongs to PHASE=events-freeze only"; exit 2; }
            done
            sbatch --export="${EV},ACK=${ACK},STEP=event-scores-score" scripts/sealed_opening.sbatch
        fi ;;
    *) echo "REFUSE: PHASE ${PHASE}"; exit 2 ;;
esac
