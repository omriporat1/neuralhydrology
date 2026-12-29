#!/usr/bin/env bash
# Submit the scoring of the lead-time runs of one rotation cycle on Moriah.
# PREPARED FOR REVIEW ONLY -- run only after Omri's go.
#
#   EXPECTED_COMMIT=<40-hex> bash -l scripts/wy_rotation_lead_scoring_submit.sh
#
# Defaults are the pilot: cycle 3, leads 1, 3 and 12 h, beside the 6 h run.
# Another rotation: set CYCLE, MANIFEST, MANIFEST_SHA (and NEW_LEADS).
#
# Five steps, each starting only if every task of the one before it succeeded:
# eligibility -> run check and epoch choice -> test-year predictions (GPU)
# -> scoring -> comparison. After a failure, fix the cause and submit again with
# FROM=eligibility|pick|evaluate|score|compare (the step to start from).
#
# Does not pull: the checkout must be at EXPECTED_COMMIT already, and it must
# not have been moved while training runs were still going. Refuses while any
# rotation, lead-time training or scoring job of this account is queued or running.
#
# A lead is scored once. If FROM=score is needed after some leads were scored,
# name only the missing ones, e.g. SCORE_LEADS=12 (or SCORE_LEADS=6,12).
set -euo pipefail
: "${EXPECTED_COMMIT:?set the full 40-hex git commit to launch}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSE: EXPECTED_COMMIT is not a 40-hex commit"; exit 2; }
ROOT=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
J="${ROOT}/.scratch_local/wy_rotation_lead_scoring_v001"
CYCLE="${CYCLE:-3}"
NEW_LEADS="${NEW_LEADS:-1 3 12}"
MANIFEST="${MANIFEST:-${ROOT}/.scratch_local/wy_rotation_lead_pilot_v001/campaign/campaign_manifest.json}"
MANIFEST_SHA="${MANIFEST_SHA:-3bf8fe93c49648fb42a782a4070d2ccb0cfce122f996853e3a8c66d43b44de1b}"
FROM="${FROM:-eligibility}"
[[ "${CYCLE}" =~ ^[1-5]$ ]] || { echo "REFUSE: CYCLE ${CYCLE} outside 1-5"; exit 2; }
[[ "${NEW_LEADS}" =~ ^[0-9]+(\ [0-9]+)*$ ]] || { echo "REFUSE: NEW_LEADS must be numbers separated by one space"; exit 2; }
for l in ${NEW_LEADS}; do [ "${l}" != 6 ] || { echo "REFUSE: 6 h is added by itself"; exit 2; }; done
STEPS=(eligibility pick evaluate score compare)
START=-1
for i in "${!STEPS[@]}"; do [ "${STEPS[$i]}" != "${FROM}" ] || START=$i; done
[ "${START}" -ge 0 ] || { echo "REFUSE: FROM=${FROM} is not one of ${STEPS[*]}"; exit 2; }

cd "${ROOT}"
DIRTY=$(git status --porcelain --untracked-files=no)
[ -z "${DIRTY}" ] || { echo "REFUSE: tracked tree differs from HEAD:"; echo "${DIRTY}"; exit 2; }
HEAD=$(git rev-parse HEAD)
[ "${HEAD}" = "${EXPECTED_COMMIT}" ] || { echo "REFUSE: checkout is ${HEAD}, expected ${EXPECTED_COMMIT}"; exit 2; }
git fetch --quiet origin master
git merge-base --is-ancestor "${EXPECTED_COMMIT}" origin/master \
    || { echo "REFUSE: ${EXPECTED_COMMIT} is not on origin/master (push it first)"; exit 2; }
echo "${MANIFEST_SHA}  ${MANIFEST}" | sha256sum -c - || { echo "REFUSE: not the pinned campaign manifest"; exit 2; }
if ! queued=$(squeue -u "${USER}" -h -o '%j'); then
    echo "REFUSE: squeue failed; cannot tell what is queued"; exit 2
fi
if grep -Eq '^flashnh-(lead|wyrot)' <<<"${queued}"; then
    echo "REFUSE: a rotation, lead-time training or lead-scoring job is still queued or running:"; echo "${queued}"; exit 2
fi
[ ! -e "${J}/out/summary_cycle${CYCLE}" ] || { echo "REFUSE: cycle ${CYCLE} is finished already"; exit 2; }
if [ -e "${J}/out/cycle${CYCLE}/comparison" ] && [ "${FROM}" != compare ]; then
    echo "REFUSE: cycle ${CYCLE} is compared already; FROM=compare makes only the missing summary"; exit 2
fi
mkdir -p "${J}/logs"
sha256sum scripts/wy_rotation_lead_scoring.sbatch scripts/wy_rotation_lead_evaluate.sbatch \
    scripts/wy_rotation_lead_scoring.py src/baseline/wy_rotation_lead_*.py

NEW_ARRAY="${NEW_LEADS// /,}"
export EXPECTED_COMMIT CYCLE MANIFEST MANIFEST_SHA LEADS="${NEW_LEADS} 6"
PREV=""
for i in "${!STEPS[@]}"; do
    [ "$i" -ge "${START}" ] || continue
    step="${STEPS[$i]}"
    args=(--parsable --job-name="flashnh-leadscore-${step}")
    [ -z "${PREV}" ] || args+=(--dependency="afterok:${PREV}" --kill-on-invalid-dep=yes)
    case "${step}" in
        eligibility|pick) args+=(--array="${NEW_ARRAY}" --export="ALL,MODE=${step}" scripts/wy_rotation_lead_scoring.sbatch) ;;
        evaluate) args+=(--array="${NEW_ARRAY}" --export=ALL scripts/wy_rotation_lead_evaluate.sbatch) ;;
        score) args+=(--array="${SCORE_LEADS:-${NEW_ARRAY},6}" --export="ALL,MODE=score" scripts/wy_rotation_lead_scoring.sbatch) ;;
        compare) args+=(--export="ALL,MODE=compare" scripts/wy_rotation_lead_scoring.sbatch) ;;
    esac
    PREV=$(sbatch "${args[@]}")
    PREV="${PREV%%;*}"
    echo "submitted ${step}: job ${PREV}"
done
echo "logs: ${J}/logs   results: ${J}/out/summary_cycle${CYCLE}"
