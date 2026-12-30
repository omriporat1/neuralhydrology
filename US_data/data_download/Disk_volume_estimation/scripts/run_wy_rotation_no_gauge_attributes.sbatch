#!/usr/bin/env bash
#SBATCH --job-name=flashnh-wyrot-nogauge
#SBATCH --partition=catfish
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0
#SBATCH --no-requeue
#SBATCH --chdir=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation
#SBATCH --output=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_no_gauge_attributes_v001/logs/%x-%A_%a.out
#SBATCH --error=/sci/labs/efratmorin/omripo/Flash-NH/repos/flash-nh/US_data/data_download/Disk_volume_estimation/.scratch_local/wy_rotation_no_gauge_attributes_v001/logs/%x-%A_%a.err
#
# 6 h model WITHOUT the nine attributes that rest on river gauges -- one array
# task per rotation cycle: index 0..4 = cycle 1..5 (test years WY2021..WY2025).
# Everything else is the existing 6 h run of the same cycle.
# The header runs INDEX 0 ONLY; the other four follow with --array=1-4 after the
# first shows a finite loss of a finished epoch.
# Follows the lead-time job file: only names, folder, index range and where the
# manifest sha comes from differ. About 4 h 40 min per run on one L4.
#
# A row that already holds a receipt, evidence, an archive, runs/ or wandb/ is
# REFUSED by the runner. No score is computed or printed. WY2026 and the
# held-out basins are outside every contract window and population.
#
# SUBMIT ONLY after the 12 lead-time runs have finished, on the reviewed and
# pushed commit.
#
# Required environment:
#   EXPECTED_COMMIT        full 40-hex commit this launch is pinned to
#   EXPECTED_MANIFEST_SHA  sha256 of the reviewed campaign_manifest.json
set -euo pipefail

: "${EXPECTED_COMMIT:?set the full 40-hex git commit this launch is pinned to}"
[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || { echo "EXPECTED_COMMIT is not a 40-hex commit" >&2; exit 1; }
: "${EXPECTED_MANIFEST_SHA:?set the sha256 of the reviewed campaign_manifest.json}"
[[ "${EXPECTED_MANIFEST_SHA}" =~ ^[0-9a-f]{64}$ ]] || { echo "EXPECTED_MANIFEST_SHA is not a sha256" >&2; exit 1; }
: "${SLURM_ARRAY_TASK_ID:?submit as an array job (--array=0, then --array=1-4)}"
[[ "${SLURM_ARRAY_TASK_ID}" =~ ^[0-4]$ ]] || { echo "array index ${SLURM_ARRAY_TASK_ID} outside 0-4" >&2; exit 1; }

FLASHNH_BASE=/sci/labs/efratmorin/omripo/Flash-NH
REPO_WORKDIR="${FLASHNH_BASE}/repos/flash-nh/US_data/data_download/Disk_volume_estimation"
CANONICAL_PYTHON="${FLASHNH_BASE}/envs/flashnh-moriah/bin/python"
WYROT_ROOT="${REPO_WORKDIR}/.scratch_local/wy_rotation_no_gauge_attributes_v001"
CAMPAIGN_DIR="${WYROT_ROOT}/campaign"
CAMPAIGN_MANIFEST="${CAMPAIGN_DIR}/campaign_manifest.json"
POLICY="${REPO_WORKDIR}/config/wy_rotation_wandb_policy_v001.yaml"

# All W&B local state under the project root (run files go to <config_dir>/wandb via dir=).
export XDG_CACHE_HOME="${WYROT_ROOT}/cache" MPLCONFIGDIR="${WYROT_ROOT}/cache/matplotlib"
export WANDB_CACHE_DIR="${WYROT_ROOT}/wandb_home/cache" WANDB_CONFIG_DIR="${WYROT_ROOT}/wandb_home/config"
export WANDB_DATA_DIR="${WYROT_ROOT}/wandb_home/data" WANDB_ARTIFACT_DIR="${WYROT_ROOT}/wandb_home/artifacts"
unset WANDB_MODE WANDB_DISABLED
mkdir -p "${MPLCONFIGDIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${WANDB_DATA_DIR}" "${WANDB_ARTIFACT_DIR}"
# User-approved narrow exception (2026-10-16): TMPDIR is a private per-job
# directory in the compute node's /tmp, for ephemeral multiprocessing / torch
# DataLoader IPC and the wandb-core service socket only (AF_UNIX path <= 107
# bytes). Datasets, logs, checkpoints, results and W&B run files never go here.
IPC_TMPDIR="/tmp/fnh-$(id -un)-${SLURM_JOB_ID:?}"
(( ${#IPC_TMPDIR} <= 74 )) || { echo "IPC TMPDIR too long: ${IPC_TMPDIR}" >&2; exit 97; }
mkdir -m 700 "${IPC_TMPDIR}"
# Per-row lock (atomic mkdir on the shared FS): a second job on the same row
# refuses instead of training in parallel (e.g. an accidental double submit).
# A lock left by a killed job (SIGKILL) must be removed by hand after checking
# that no job of this row is running.
ROW_LOCK="${CAMPAIGN_DIR}/.row${SLURM_ARRAY_TASK_ID}.lock"
HAVE_LOCK=0
cleanup() {
    [[ "${IPC_TMPDIR}" == /tmp/fnh-* && -d "${IPC_TMPDIR}" ]] && rm -rf -- "${IPC_TMPDIR}"
    [[ "${HAVE_LOCK}" == 1 ]] && rm -rf -- "${ROW_LOCK}"
    return 0
}
trap cleanup EXIT
mkdir "${ROW_LOCK}" 2>/dev/null \
    || { echo "row ${SLURM_ARRAY_TASK_ID} locked by $(cat "${ROW_LOCK}/owner" 2>/dev/null); refusing" >&2; exit 1; }
HAVE_LOCK=1
echo "${SLURM_JOB_ID} $(hostname) $(date -u +%FT%TZ)" > "${ROW_LOCK}/owner"
trap 'exit 143' TERM
export TMPDIR="${IPC_TMPDIR}"

# Read-only WANDB_API_KEY resolution, as in the RD1 launchers (never printed):
# inherited env, else $HOME/.netrc, else refuse before any W&B contact.
# Three tries, 20 s apart: on 2026-12-30 two runs stopped here on a short fault
# reading the home folder. Only the type of the error is printed.
for try in 1 2 3; do
    [ -z "${WANDB_API_KEY:-}" ] || break
    [ "${try}" = 1 ] || sleep 20
    WANDB_API_KEY="$("${CANONICAL_PYTHON}" -c 'import netrc, sys
try:
    a = netrc.netrc().authenticators("api.wandb.ai")
except Exception as e:
    print("W&B key lookup failed:", type(e).__name__, file=sys.stderr)
    a = None
sys.stdout.write(a[2] if a and a[2] else "")')" || WANDB_API_KEY=""
    export WANDB_API_KEY
done
[ -n "${WANDB_API_KEY:-}" ] || { echo "FATAL: no W&B API key available; refusing before any W&B contact" >&2; exit 1; }

echo "=== 6 h without gauge-based attributes, row ${SLURM_ARRAY_TASK_ID} ==="; hostname; date -u
echo "SLURM_JOB_ID=${SLURM_JOB_ID} ARRAY=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID} EXPECTED_COMMIT=${EXPECTED_COMMIT}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
cd "${REPO_WORKDIR}"
test -x "${CANONICAL_PYTHON}" || { echo "canonical python missing" >&2; exit 1; }
[[ "$(git rev-parse HEAD)" == "${EXPECTED_COMMIT}" ]] || { echo "checkout HEAD is not EXPECTED_COMMIT" >&2; exit 1; }
git diff --quiet HEAD || { echo "tracked tree differs from HEAD (or git failed); refusing" >&2; exit 1; }
test -f "${POLICY}" || { echo "W&B policy missing" >&2; exit 1; }
echo "${EXPECTED_MANIFEST_SHA}  ${CAMPAIGN_MANIFEST}" | sha256sum -c - \
    || { echo "campaign_manifest.json is not the reviewed one; refusing" >&2; exit 1; }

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

echo "=== RUN row ${SLURM_ARRAY_TASK_ID}"; T0=$(date +%s)
# No exec: the EXIT trap must run to remove this job's IPC directory.
# The runner reads the row index from $SLURM_ARRAY_TASK_ID.
"${CANONICAL_PYTHON}" scripts/run_wy_rotation_cycle.py \
    --manifest "${CAMPAIGN_MANIFEST}" \
    --expected-commit "${EXPECTED_COMMIT}" \
    --expected-runtime-python "${CANONICAL_PYTHON}" \
    --wandb-policy "${POLICY}"
echo "RUN wall_s=$(( $(date +%s) - T0 ))"
"${CANONICAL_PYTHON}" -c 'import json, sys
row = json.load(open(sys.argv[1]))["runs"][int(sys.argv[2])]
r = json.load(open(row["config_dir"] + "/wy_rotation_run_receipt.json"))
print(json.dumps({"run_id": row["run_id"], "status": r["status"], "wandb": r.get("wandb")}))' \
    "${CAMPAIGN_MANIFEST}" "${SLURM_ARRAY_TASK_ID}" || true
date -u
