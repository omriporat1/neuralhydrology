#!/usr/bin/env bash
# Submit stage C (five cycle tasks) of the water-year rotation on Moriah.
# PREPARED FOR REVIEW ONLY -- run only after Omri's go.
#
#   EXPECTED_COMMIT=<40-hex> bash -l scripts/wy_rotation_assessment_submit.sh
#
# Refuses unless: the tracked tree is clean; a fast-forward pull lands on
# EXPECTED_COMMIT; that commit is on origin/master (pushed); the tracked
# presentation list has the pinned sha256 (decision Q1 (c), always required);
# no stage-C job is queued; no cycle output folder exists yet.
set -euo pipefail
: "${EXPECTED_COMMIT:?set the full 40-hex git commit to launch}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "REFUSE: EXPECTED_COMMIT is not a 40-hex commit"; exit 2; }
PRESENTATION_SHA=75b50375340b8c8a98fc593a38dfaa0bc2650fd5f3527ae4a667cf2eb09f9205
ROOT=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
J="${ROOT}/.scratch_local/wy_rotation_assessment_v001"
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
echo "${PRESENTATION_SHA}  docs/wy_rotation_presentation_list_v001.md" | sha256sum -c - \
    || { echo "REFUSE: docs/wy_rotation_presentation_list_v001.md is not the pinned presentation list"; exit 2; }
for k in 1 2 3 4 5; do
    [ ! -e "${J}/out/cycle${k}/scores" ] || { echo "REFUSE: ${J}/out/cycle${k}/scores exists"; exit 2; }
done
if ! queued=$(squeue -u "${USER}" -h -o '%j'); then
    echo "REFUSE: squeue failed; cannot tell whether a stage-C job is queued" >&2; exit 2
fi
if grep -q '^flashnh-wyrot-stagec' <<<"${queued}"; then
    echo "REFUSE: a stage-C job is already queued"; exit 2
fi
mkdir -p "${J}/logs"
sha256sum scripts/wy_rotation_assessment.sbatch scripts/wy_rotation_assessment_cycle.py \
    src/baseline/wy_rotation_assessment.py src/baseline/wy_rotation_scoring.py
sbatch --export=ALL,EXPECTED_COMMIT="${EXPECTED_COMMIT}" scripts/wy_rotation_assessment.sbatch
