#!/usr/bin/env bash
# Submit the scoring of the 6 h runs without the nine gauge-based attributes on Moriah.
# Run only after the five training runs are complete.
#
#   EXPECTED_COMMIT=<40-hex> MANIFEST_SHA=<sha256> bash -l scripts/wy_rotation_attribute_scoring_submit.sh
#
# Five steps, each starting only if every task of the one before it succeeded:
# run check and epoch choice -> test-year predictions (GPU) -> scoring ->
# comparison -> summary over all test years. All five rotations by default;
# CYCLES="1 2" takes only some, and the approved rule is then not applied.
# After a failure, fix the cause and submit again with
# FROM=pick|evaluate|score|compare|summary; what is finished is kept.
#
# Does not pull: the checkout must be at EXPECTED_COMMIT already, and it must
# not have been moved while training runs were still going. Refuses while any
# rotation, lead-time or attribute job of this account is queued or running.
set -euo pipefail
: "${EXPECTED_COMMIT:?set the full 40-hex git commit to launch}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSE: EXPECTED_COMMIT is not a 40-hex commit"; exit 2; }
: "${MANIFEST_SHA:?set MANIFEST_SHA, the campaign_manifest_sha256 printed by the preparation script}"
ROOT=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
J="${ROOT}/.scratch_local/wy_rotation_attribute_scoring_v001"
MANIFEST="${MANIFEST:-${ROOT}/.scratch_local/wy_rotation_no_gauge_attributes_v001/campaign/campaign_manifest.json}"
CYCLES="${CYCLES:-1 2 3 4 5}"
FROM="${FROM:-pick}"
[[ "${CYCLES}" =~ ^[1-5](\ [1-5])*$ ]] || { echo "REFUSE: CYCLES must be numbers 1-5 separated by one space"; exit 2; }
[ "$(tr ' ' '\n' <<<"${CYCLES}" | sort -nu | xargs)" = "${CYCLES}" ] || { echo "REFUSE: CYCLES must be in increasing order, each once"; exit 2; }
STEPS=(pick evaluate score compare summary)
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
if grep -Eq '^flashnh-(lead|wyrot|nogauge)' <<<"${queued}"; then
    echo "REFUSE: a rotation, lead-time or attribute job is still queued or running:"; echo "${queued}"; exit 2
fi
[ ! -e "${J}/out/summary_cycle${CYCLES// /}" ] || { echo "REFUSE: these cycles are finished already"; exit 2; }
mkdir -p "${J}/logs"
sha256sum scripts/wy_rotation_attribute_scoring.sbatch scripts/wy_rotation_attribute_evaluate.sbatch \
    scripts/wy_rotation_attribute_scoring.py scripts/wy_rotation_lead_scoring.py \
    src/baseline/wy_rotation_attribute_comparison.py src/baseline/wy_rotation_lead_*.py

ARRAY="${CYCLES// /,}"
export EXPECTED_COMMIT MANIFEST MANIFEST_SHA CYCLES
PREV=""
for i in "${!STEPS[@]}"; do
    [ "$i" -ge "${START}" ] || continue
    step="${STEPS[$i]}"
    args=(--parsable --job-name="flashnh-nogauge-${step}")
    [ -z "${PREV}" ] || args+=(--dependency="afterok:${PREV}" --kill-on-invalid-dep=yes)
    case "${step}" in
        pick|score|compare) args+=(--array="${ARRAY}" --export="ALL,MODE=${step}" scripts/wy_rotation_attribute_scoring.sbatch) ;;
        evaluate) args+=(--array="${ARRAY}" --export=ALL scripts/wy_rotation_attribute_evaluate.sbatch) ;;
        summary) args+=(--export="ALL,MODE=summary" scripts/wy_rotation_attribute_scoring.sbatch) ;;
    esac
    PREV=$(sbatch "${args[@]}")
    PREV="${PREV%%;*}"
    echo "submitted ${step}: job ${PREV}"
done
echo "logs: ${J}/logs   results: ${J}/out/summary_cycle${CYCLES// /}"
