#!/usr/bin/env bash
#SBATCH --job-name=flashnh-nogauge-evaluate
#SBATCH --partition=catfish
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
#SBATCH --output=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_attribute_scoring_v001/logs/%x-%A_%a.out
#SBATCH --error=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_attribute_scoring_v001/logs/%x-%A_%a.err
#
# Test-year predictions of the 6 h runs without the nine gauge-based attributes,
# for the PICKED epochs only (at most two per run). Array task = rotation cycle.
# This is the one GPU step of the scoring; it computes no score. Submitted by
# scripts/wy_rotation_attribute_scoring_submit.sh after MODE=pick succeeded.
#
#   1. preflight: contract, run and pick locks; opens no test-year data;
#   2. NH predictions into the run's own test/ folder, as for the 6 h run.
#      Predictions that are there and readable are kept, so a rerun continues.
#
# Afterwards the score-blind check flags these runs' test/ folders, as it does
# for the 6 h runs. Never touches WY2026 or the held-out basins.
#
# Runtime estimate per cycle: up to about 90 min per picked epoch, usually less;
# the 6 h run of cycle 3 took 40-90 min per epoch. 8 h asked.
#
# PREPARED FOR REVIEW ONLY -- submit after Omri's go on a reviewed, pushed commit.
set -euo pipefail

: "${EXPECTED_COMMIT:?set the full 40-hex git commit this job is pinned to}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "EXPECTED_COMMIT is not a 40-hex commit" >&2; exit 1; }
CYCLE="${SLURM_ARRAY_TASK_ID:?submit as an array job, one task per cycle}"
[[ "${CYCLE}" =~ ^[1-5]$ ]] || { echo "CYCLE ${CYCLE} outside 1-5" >&2; exit 1; }
: "${MANIFEST:?set MANIFEST (campaign manifest of the runs without gauge-based attributes)}"
: "${MANIFEST_SHA:?set MANIFEST_SHA (its sha256)}"

FLASHNH_BASE=/sci/labs/efratmorin/omripo/Flash-NH
REPO_WORKDIR="${FLASHNH_BASE}/repos/flash-nh/US_data/data_download/Disk_volume_estimation"
CANONICAL_PYTHON="${FLASHNH_BASE}/envs/flashnh-moriah/bin/python"
JOB_ROOT="${REPO_WORKDIR}/.scratch_local/wy_rotation_attribute_scoring_v001"
OUT_ROOT="${JOB_ROOT}/out"

export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export XDG_CACHE_HOME="${JOB_ROOT}/cache" MPLCONFIGDIR="${JOB_ROOT}/cache/matplotlib"
mkdir -p "${MPLCONFIGDIR}"
# User-approved narrow exception (2026-10-16): per-job IPC TMPDIR in the node's /tmp.
IPC_TMPDIR="/tmp/fnh-$(id -un)-${SLURM_JOB_ID:?}"
(( ${#IPC_TMPDIR} <= 74 )) || { echo "IPC TMPDIR too long: ${IPC_TMPDIR}" >&2; exit 97; }
mkdir -m 700 "${IPC_TMPDIR}"
RUN_LOCK="${JOB_ROOT}/.evaluate_cycle${CYCLE}.lock"
HAVE_LOCK=0
cleanup() {
    [[ "${IPC_TMPDIR}" == /tmp/fnh-* && -d "${IPC_TMPDIR}" ]] && rm -rf -- "${IPC_TMPDIR}"
    [[ "${HAVE_LOCK}" == 1 ]] && rm -rf -- "${RUN_LOCK}"
    return 0
}
trap cleanup EXIT
mkdir "${RUN_LOCK}" 2>/dev/null \
    || { echo "cycle ${CYCLE} locked by $(cat "${RUN_LOCK}/owner" 2>/dev/null); refusing" >&2; exit 1; }
HAVE_LOCK=1
echo "${SLURM_JOB_ID} $(hostname) $(date -u +%FT%TZ)" > "${RUN_LOCK}/owner"
trap 'exit 143' TERM
export TMPDIR="${IPC_TMPDIR}"

echo "=== test-year predictions without gauge-based attributes CYCLE=${CYCLE} ==="; hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID} EXPECTED_COMMIT=${EXPECTED_COMMIT} MANIFEST=${MANIFEST}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
cd "${REPO_WORKDIR}"
test -x "${CANONICAL_PYTHON}" || { echo "canonical python missing" >&2; exit 1; }
[[ "$(git rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || { echo "checkout HEAD is not EXPECTED_COMMIT" >&2; exit 1; }
git diff --quiet HEAD || { echo "tracked tree differs from HEAD (or git failed); refusing" >&2; exit 1; }
git fetch --quiet origin master || echo "WARN: git fetch failed on the node; checking the last fetched origin/master"
git merge-base --is-ancestor "${EXPECTED_COMMIT}" origin/master \
    || { echo "EXPECTED_COMMIT is not on origin/master; refusing" >&2; exit 1; }
echo "${MANIFEST_SHA}  ${MANIFEST}" | sha256sum -c - || { echo "campaign manifest is not the pinned one" >&2; exit 1; }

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

RUN=("${CANONICAL_PYTHON}" scripts/wy_rotation_attribute_scoring.py evaluate --manifest "${MANIFEST}"
     --out-root "${OUT_ROOT}" --cycle "${CYCLE}")
echo "=== PREFLIGHT"
"${RUN[@]}" --preflight
echo "=== RUN"; T0=$(date +%s)
"${RUN[@]}"
echo "RUN wall_s=$(( $(date +%s) - T0 ))"
date -u
