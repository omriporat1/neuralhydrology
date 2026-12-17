#!/usr/bin/env bash
#SBATCH --job-name=flashnh-sealed-open
#SBATCH --partition=catfish
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
#SBATCH --output=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/sealed_opening_jobs/logs/%x-%A_%a.out
#SBATCH --error=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/sealed_opening_jobs/logs/%x-%A_%a.err
#
# One step of a sealed-scope opening (W5). STEP selects it:
#   claim     -- CPU-light; claim, freeze thresholds, materialise run folders.
#   cycle     -- array 1-5, one cycle per task: NH test evaluation of the
#                listed epochs in every slot of the scope, then the scoring
#                record and the hour-based scores (gates G1-G4).
#   finalise  -- after the array (afterok): comparison per slot, hash every
#                staging file, staging -> opening/.
#   event-scores-freeze -- after finalise, one slot (SLOT): the slot's frozen
#                floods and observed counts (sealed_event_scores.freeze_slot);
#                then the pause: Omri reads the counts (choice 6).
#   event-scores-score  -- one slot, with Omri's acknowledgement ACK (the
#                observed counts' sha256): the five cycles, the comparison and
#                the slot's folder moved into place (score_slot).
# Every step needs the catfish GPU header (a cpu-light job without --gres is
# tagged cpuonly and dies BadConstraints, 2026-09-27); the claim and finalise
# use it only to get scheduled. The log carries identities, counts and timings
# only -- never a metric value.
#
# PREPARED FOR REVIEW ONLY -- submit with scripts/sealed_opening_submit.sh after
# Omri's approval file and go, on a reviewed, pushed commit.
#
# Required environment:
#   EXPECTED_COMMIT  full 40-hex commit (HEAD of the checkout, on origin/master)
#   STEP             claim | cycle | finalise | event-scores-freeze | event-scores-score
#   STAGE_ID SCOPE   e.g. stage1 wy2026_development
#   MANIFEST PROCEDURE   checkpoint manifest and frozen scoring-procedure record
#   CLAIM_ARGS       (claim only) the rest of the claim's command line
#   SLOT DEV_FREEZE_DIR DEV_FREEZE_SHA256   (event-scores-* only) the slot, the
#                    WY2021-25 development event freeze and its manifest sha256
#   ACK              (event-scores-score only) the acknowledged counts sha256
#   HOLDOUT_TABLE HOLDOUT_TABLE_SHA256   (event-scores-freeze only, optional, both or neither) the
#                    held-out basin information table the claim checked and its sha256 (held-out slots)
#   LIFT_SHARE_ACCEPTANCE LIFT_SHARE_ACCEPTANCE_SHA256   (event-scores-freeze only, optional, both or
#                    neither) Omri's acceptance record of the lifted share above 3 % and its sha256
set -euo pipefail

: "${EXPECTED_COMMIT:?set the full 40-hex git commit this launch is pinned to}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "EXPECTED_COMMIT is not a 40-hex commit" >&2; exit 1; }
: "${STEP:?claim|cycle|finalise|event-scores-freeze|event-scores-score}" "${STAGE_ID:?}" "${SCOPE:?}" "${MANIFEST:?}" "${PROCEDURE:?}"
case "${STEP}" in
    claim|finalise|event-scores-freeze|event-scores-score)
        [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]] || { echo "${STEP} is not an array job" >&2; exit 1; } ;;
    cycle) [[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[1-5]$ ]] || { echo "cycle needs --array=1-5" >&2; exit 1; } ;;
    *) echo "unknown STEP ${STEP}" >&2; exit 1 ;;
esac

FLASHNH_BASE=/sci/labs/efratmorin/omripo/Flash-NH
REPO_WORKDIR="${FLASHNH_BASE}/repos/flash-nh/US_data/data_download/Disk_volume_estimation"
CANONICAL_PYTHON="${FLASHNH_BASE}/envs/flashnh-moriah/bin/python"
JOB_ROOT="${REPO_WORKDIR}/.scratch_local/sealed_opening_jobs"

export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="${JOB_ROOT}/cache" MPLCONFIGDIR="${JOB_ROOT}/cache/matplotlib"
mkdir -p "${MPLCONFIGDIR}"
# User-approved narrow exception (2026-10-16): per-job IPC TMPDIR in the node's /tmp.
IPC_TMPDIR="/tmp/fnh-$(id -un)-${SLURM_JOB_ID:?}"
(( ${#IPC_TMPDIR} <= 74 )) || { echo "IPC TMPDIR too long: ${IPC_TMPDIR}" >&2; exit 97; }
mkdir -m 700 "${IPC_TMPDIR}"
cleanup() { [[ "${IPC_TMPDIR}" == /tmp/fnh-* && -d "${IPC_TMPDIR}" ]] && rm -rf -- "${IPC_TMPDIR}"; return 0; }
trap cleanup EXIT
trap 'exit 143' TERM
export TMPDIR="${IPC_TMPDIR}"

echo "=== sealed opening ${STEP} ${STAGE_ID} ${SCOPE} task ${SLURM_ARRAY_TASK_ID:-none} ==="; hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID} EXPECTED_COMMIT=${EXPECTED_COMMIT}"
cd "${REPO_WORKDIR}"
test -x "${CANONICAL_PYTHON}" || { echo "canonical python missing" >&2; exit 1; }
[[ "$(git rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || { echo "checkout HEAD is not EXPECTED_COMMIT" >&2; exit 1; }
git diff --quiet HEAD || { echo "tracked tree differs from HEAD (or git failed); refusing" >&2; exit 1; }
git fetch --quiet origin master || echo "WARN: git fetch failed on the node; checking the last fetched origin/master"
git merge-base --is-ancestor "${EXPECTED_COMMIT}" origin/master \
    || { echo "EXPECTED_COMMIT is not on origin/master; refusing" >&2; exit 1; }

case "${STEP}" in
    event-scores-freeze) SUB=(event-scores freeze) ;;
    event-scores-score) SUB=(event-scores score) ;;
    *) SUB=("${STEP}") ;;
esac
RUN=(scripts/sealed_opening_run.py "${SUB[@]}" --stage-id "${STAGE_ID}" --scope "${SCOPE}"
     --manifest "${MANIFEST}" --scoring-procedure "${PROCEDURE}")
case "${STEP}" in
    claim)
        : "${CLAIM_ARGS:?the claim --approval/--package/--slot-package/--dev-freeze-dir and --threshold-table (or the held-out --holdout-basin-file/--holdout-table/--holdout-table-sha256/--holdout-threshold-table/--holdout-threshold-table-sha256, plus --holdout-accept-lift-share only with the written acceptance of Omri) arguments}"
        [[ "${CLAIM_ARGS}" != *[*?]* ]] || { echo "CLAIM_ARGS holds * or ?; refusing" >&2; exit 1; }
        set -f  # no globbing while CLAIM_ARGS is split (review 2026-12-08, item O4)
        # shellcheck disable=SC2206  # CLAIM_ARGS holds space-free paths and names, split on purpose
        RUN+=(${CLAIM_ARGS} --job-id "${SLURM_JOB_ID}")
        set +f ;;
    cycle) RUN+=(--cycle "${SLURM_ARRAY_TASK_ID}") ;;
    event-scores-*)
        : "${SLOT:?}" "${DEV_FREEZE_DIR:?}" "${DEV_FREEZE_SHA256:?}"
        [[ "${DEV_FREEZE_SHA256}" =~ ^[0-9a-f]{64}$ ]] || { echo "DEV_FREEZE_SHA256 is not a sha256" >&2; exit 1; }
        RUN+=(--slot "${SLOT}" --dev-freeze-dir "${DEV_FREEZE_DIR}" --dev-freeze-sha256 "${DEV_FREEZE_SHA256}")
        if [[ "${STEP}" == event-scores-score ]]; then
            : "${ACK:?the observed counts sha256 Omri acknowledged}"
            [[ "${ACK}" =~ ^[0-9a-f]{64}$ ]] || { echo "ACK is not a sha256" >&2; exit 1; }
            RUN+=(--ack "${ACK}")
            [[ -z "${HOLDOUT_TABLE:-}${HOLDOUT_TABLE_SHA256:-}${LIFT_SHARE_ACCEPTANCE:-}${LIFT_SHARE_ACCEPTANCE_SHA256:-}" ]] \
                || { echo "the held-out table and acceptance variables belong to the freeze only" >&2; exit 1; }
        else
            [[ -z "${ACK:-}" ]] || { echo "the freeze takes no ACK" >&2; exit 1; }
            RUN+=(--workers "${SLURM_CPUS_PER_TASK:-1}")
            # Held-out slots (and an A4 acceptance): each pair is passed only when set (review 2026-12-13, S1).
            if [[ -n "${HOLDOUT_TABLE:-}${HOLDOUT_TABLE_SHA256:-}" ]]; then
                : "${HOLDOUT_TABLE:?}" "${HOLDOUT_TABLE_SHA256:?}"
                [[ "${HOLDOUT_TABLE_SHA256}" =~ ^[0-9a-f]{64}$ ]] || { echo "HOLDOUT_TABLE_SHA256 is not a sha256" >&2; exit 1; }
                RUN+=(--holdout-table "${HOLDOUT_TABLE}" --holdout-table-sha256 "${HOLDOUT_TABLE_SHA256}")
            fi
            if [[ -n "${LIFT_SHARE_ACCEPTANCE:-}${LIFT_SHARE_ACCEPTANCE_SHA256:-}" ]]; then
                : "${LIFT_SHARE_ACCEPTANCE:?}" "${LIFT_SHARE_ACCEPTANCE_SHA256:?}"
                [[ "${LIFT_SHARE_ACCEPTANCE_SHA256}" =~ ^[0-9a-f]{64}$ ]] || { echo "LIFT_SHARE_ACCEPTANCE_SHA256 is not a sha256" >&2; exit 1; }
                RUN+=(--lift-share-acceptance "${LIFT_SHARE_ACCEPTANCE}"
                      --lift-share-acceptance-sha256 "${LIFT_SHARE_ACCEPTANCE_SHA256}")
            fi
        fi ;;
esac
T0=$(date +%s)
"${CANONICAL_PYTHON}" "${RUN[@]}"
echo "${STEP} wall_s=$(( $(date +%s) - T0 ))"
date -u
