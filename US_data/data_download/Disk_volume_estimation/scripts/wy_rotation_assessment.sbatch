#!/usr/bin/env bash
#SBATCH --job-name=flashnh-wyrot-stagec
#SBATCH --partition=catfish
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=1-5
#SBATCH --no-requeue
#SBATCH --chdir=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
#SBATCH --output=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_assessment_v001/logs/%x-%A_%a.out
#SBATCH --error=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_assessment_v001/logs/%x-%A_%a.err
#
# flashnh_wy_rotation_assessment_v001 -- STAGE C (assessment year) of the
# water-year rotation. One array task per cycle; SLURM_ARRAY_TASK_ID = cycle
# (1-5). Assessment year of cycle k = checkpoint year of cycle k-1 (cycle 1:
# WY2021, checkpoints from cycle 5); NH period "test" of each picked run.
#
#   1. preflight: inputs copy, stage-C lock (unlock_stage_c + reverify),
#      stale-pick re-derivation, per-run sealing/config check -- no test-period
#      data opened;
#   2. full run: NH test evaluation of the PICKED epochs only (<= 4 runs x <= 2
#      epochs), then raw-space scoring, gates G1-G4 and the assessment-year
#      round-E check, written into out/cycle<k>/scores.staging and renamed to
#      out/cycle<k>/scores only when complete (a refused attempt is moved aside
#      to scores.failed_attemptNN, never deleted, so a rerun starts clean).
# NH writes test/model_epochNNN results and a test-period sealing receipt into
# the real run folders (decision Q2 (a), accepted): afterwards the committed
# score-blind check (verify_score_blind_run) flags those runs' test/ folders.
# The log carries picks, counts, gates and timings only -- never a metric value.
# Never touches WY2026, the spatial holdout or California.
#
# Runtime estimate per cycle (catfish L4, from the baseline/arm-2 receipts:
# first NH evaluation of a run ~2,000 s incl. data loading, each further epoch
# ~480 s; raw-space scoring 5-11 min per evaluation set): ~3-4.5 h; 12 h asked.
# Five cycles in parallel: ~15-22 GPU-h in total.
#
# PREPARED FOR REVIEW ONLY -- submit with scripts/wy_rotation_assessment_submit.sh
# after Omri's go on a reviewed, pushed commit.
#
# Required environment:
#   EXPECTED_COMMIT     full 40-hex commit this launch is pinned to; must be
#                       HEAD of the checkout and on origin/master
# The presentation list is always required (decision Q1 (c)): the tracked
# docs/wy_rotation_presentation_list_v001.md with the sha256 pinned below.
# Epoch budget pinned to 12 (decision B2).
set -euo pipefail

: "${EXPECTED_COMMIT:?set the full 40-hex git commit this launch is pinned to}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "EXPECTED_COMMIT is not a 40-hex commit" >&2; exit 1; }
: "${SLURM_ARRAY_TASK_ID:?submit as an array job (--array=1-5)}"
[[ "${SLURM_ARRAY_TASK_ID}" =~ ^[1-5]$ ]] || { echo "array index ${SLURM_ARRAY_TASK_ID} outside 1-5" >&2; exit 1; }
K="${SLURM_ARRAY_TASK_ID}"

FLASHNH_BASE=/sci/labs/efratmorin/omripo/Flash-NH
REPO_WORKDIR="${FLASHNH_BASE}/repos/flash-nh/US_data/data_download/Disk_volume_estimation"
CANONICAL_PYTHON="${FLASHNH_BASE}/envs/flashnh-moriah/bin/python"
JOB_ROOT="${REPO_WORKDIR}/.scratch_local/wy_rotation_assessment_v001"
OUT_ROOT="${JOB_ROOT}/out"
ELIGIBILITY_CSV="${REPO_WORKDIR}/.scratch_local/wy_rotation_eligibility_v002/out/wy_rotation_eligibility_v002.csv"
ELIGIBILITY_SHA=ab068fc53044d1030aa28d38ba6b0d3344caae8a109f5f9c945cfd790e2dde01
PRESENTATION_LIST="${REPO_WORKDIR}/docs/wy_rotation_presentation_list_v001.md"
PRESENTATION_SHA=75b50375340b8c8a98fc593a38dfaa0bc2650fd5f3527ae4a667cf2eb09f9205
BUDGET_EPOCHS=12

export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="${JOB_ROOT}/cache" MPLCONFIGDIR="${JOB_ROOT}/cache/matplotlib"
mkdir -p "${MPLCONFIGDIR}"
# User-approved narrow exception (2026-10-16): per-job IPC TMPDIR in the node's /tmp.
IPC_TMPDIR="/tmp/fnh-$(id -un)-${SLURM_JOB_ID:?}"
(( ${#IPC_TMPDIR} <= 74 )) || { echo "IPC TMPDIR too long: ${IPC_TMPDIR}" >&2; exit 97; }
mkdir -m 700 "${IPC_TMPDIR}"
CYCLE_LOCK="${JOB_ROOT}/.cycle${K}.lock"
HAVE_LOCK=0
cleanup() {
    [[ "${IPC_TMPDIR}" == /tmp/fnh-* && -d "${IPC_TMPDIR}" ]] && rm -rf -- "${IPC_TMPDIR}"
    [[ "${HAVE_LOCK}" == 1 ]] && rm -rf -- "${CYCLE_LOCK}"
    return 0
}
trap cleanup EXIT
mkdir "${CYCLE_LOCK}" 2>/dev/null \
    || { echo "cycle ${K} locked by $(cat "${CYCLE_LOCK}/owner" 2>/dev/null); refusing" >&2; exit 1; }
HAVE_LOCK=1
echo "${SLURM_JOB_ID} $(hostname) $(date -u +%FT%TZ)" > "${CYCLE_LOCK}/owner"
trap 'exit 143' TERM
export TMPDIR="${IPC_TMPDIR}"

echo "=== wy_rotation stage C cycle ${K} ==="; hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID} ARRAY=${SLURM_ARRAY_JOB_ID:-}_${K} EXPECTED_COMMIT=${EXPECTED_COMMIT}"
echo "PRESENTATION_LIST=${PRESENTATION_LIST} PRESENTATION_SHA=${PRESENTATION_SHA} BUDGET_EPOCHS=${BUDGET_EPOCHS}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
cd "${REPO_WORKDIR}"
test -x "${CANONICAL_PYTHON}" || { echo "canonical python missing" >&2; exit 1; }
[[ "$(git rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || { echo "checkout HEAD is not EXPECTED_COMMIT" >&2; exit 1; }
git diff --quiet HEAD || { echo "tracked tree differs from HEAD (or git failed); refusing" >&2; exit 1; }
# The submit script fetched origin/master on the login node; a compute node may lack network, so a failed
# fetch falls back to that already-fetched ref (it can only be older, never contain unpushed commits).
git fetch --quiet origin master || echo "WARN: git fetch failed on the node; checking the last fetched origin/master"
git merge-base --is-ancestor "${EXPECTED_COMMIT}" origin/master \
    || { echo "EXPECTED_COMMIT is not on origin/master; refusing" >&2; exit 1; }
echo "${PRESENTATION_SHA}  ${PRESENTATION_LIST}" | sha256sum -c - \
    || { echo "presentation list is not the pinned one; refusing" >&2; exit 1; }
echo "${ELIGIBILITY_SHA}  ${ELIGIBILITY_CSV}" | sha256sum -c - \
    || { echo "eligibility table v002 is not the pinned one; refusing" >&2; exit 1; }
[ ! -e "${OUT_ROOT}/cycle${K}/scores" ] || { echo "${OUT_ROOT}/cycle${K}/scores exists; a cycle is scored once" >&2; exit 1; }
[ ! -e "${OUT_ROOT}/cycle${K}/scores.staging" ] \
    || echo "NOTE: ${OUT_ROOT}/cycle${K}/scores.staging exists (an unfinished attempt); the scorer moves it aside"

echo "IPC TMPDIR=${TMPDIR} (len ${#TMPDIR})"
timeout 900 "${CANONICAL_PYTHON}" -I -c '
import torch
from multiprocessing.connection import Listener
from torch.utils.data import DataLoader, Dataset
class WorkerSocket(Dataset):
    def __len__(self): return 8
    def __getitem__(self, i):
        with Listener() as listener:
            return len(listener.address.encode())
lengths = torch.cat(list(DataLoader(WorkerSocket(), batch_size=1, num_workers=4, timeout=60))).tolist()
assert len(lengths) == 8 and max(lengths) <= 107, lengths
print(f"IPC_PREFLIGHT_OK worker_socket_path_bytes_max={max(lengths)} limit=107", flush=True)
' || { echo "IPC preflight failed under TMPDIR=${TMPDIR}" >&2; exit 97; }

DRIVER=(scripts/wy_rotation_assessment_cycle.py --cycle "${K}" --out-root "${OUT_ROOT}"
        --eligibility-csv "${ELIGIBILITY_CSV}" --budget-epochs "${BUDGET_EPOCHS}"
        --presentation-list "${PRESENTATION_LIST}" --presentation-sha256 "${PRESENTATION_SHA}")
echo "=== PREFLIGHT cycle ${K}"
"${CANONICAL_PYTHON}" "${DRIVER[@]}" --preflight
echo "=== RUN cycle ${K}"; T0=$(date +%s)
"${CANONICAL_PYTHON}" "${DRIVER[@]}"
echo "RUN wall_s=$(( $(date +%s) - T0 ))"
date -u
