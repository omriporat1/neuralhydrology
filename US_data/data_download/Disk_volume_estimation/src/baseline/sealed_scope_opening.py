"""One-time opening of Flash-NH's sealed evaluation scopes, one scope at a time,
all scored by one frozen scoring procedure.

Omri, 2026-12-06 (corrected the same day): the protected test year (WY2026, on
the development basins) and the spatial-holdout basins outside California are
each opened once per model stage, for the same models and picks, and reported
separately on the same criteria, never pooled. The two openings are independent
in time -- each scope opens when it is ready -- but "scoring is identical for
both skill measurements": the scoring procedure (scoring code, metrics, event
rule, threshold method, comparisons, presentation) is frozen and recorded
before the FIRST opening, and every later opening of the same stage must use
exactly that record. This module is the stage-agnostic guard for those rules.
It reads no observation or prediction.

The guards are sized for our own honest slips (Omri, 2026-12-06: "The guards
and caution measures are for us"): a relaunch in another folder, a scoring-code
edit after seeing sealed numbers, a dirty checkout, the wrong basin list, a
forgotten output. They are not an access control.

Every stage has one fixed folder, set here and not by the caller::

    <project>/.scratch_local/sealed_openings/<stage_id>/          stage root
        <scope_id>/SEALED_SCOPE_OPENED.json      receipt (exclusive create)
        <scope_id>/SCOPE_THRESHOLDS_FROZEN.json  frozen flood-threshold table (sha256)
        <scope_id>/scoring_records/              one record per verified scoring call
        <scope_id>/RESCORE_REQUIRED.json         only after an approved override
        <scope_id>/opening.staging/ -> opening/  outputs, renamed once at the end
        <scope_id>/opening.failed_attemptNN/     a crashed attempt, moved aside by
                                                 a code-checked technical retry

Stage ids are fixed too (:data:`STAGE_IDS`). Every opening is recorded twice
(Omri, 2026-12-06, Q4 = both): the receipt in the fixed folder, and one line in
the tracked, append-only ledger ``docs/sealed_openings_ledger.tsv``, committed
right after the launch (:func:`append_ledger_entry`). The claim refuses if
either shows the scope already opened in the stage.

A crashed attempt may be retried once it is shown, by the code, to have left
no prediction or score file (Omri, 2026-12-06, Q5 = checked retry): the new
approval file names the crashed attempt's receipt sha256
(``supersedes_receipt_sha256``); the claim moves the old receipt, threshold
record and staging folder into ``opening.failed_attemptNN`` and records the
retry in the new receipt (and so in the ledger). If any prediction or score
file exists, it refuses: going further is a second opening, which needs its
own logged decision.

* :func:`build_scoring_procedure` / :func:`verify_scoring_procedure` -- the
  checksummed scoring-procedure record (frozen commit, sha256 of every scoring
  file, threshold method, metric spec, event rule, comparisons, presentation).
  Omri, 2026-12-06 (B-Q5 = two tiers): this record is "Tier 1", locked when the
  WY2026 opening is approved and reused unchanged for the held-out opening;
  a later change goes through the override path. Its scoring files always
  include :data:`MIN_SCORING_FILES` (review finding 11), so the event scores,
  the hour-based scores, their metrics and the raw-space inverse conversion
  can never be left out of the freeze. Loading and driver code outside that
  list may change between openings. Extra figures or analyses added later
  ("Tier 2") use this locked code on the saved predictions; that is a report
  rule, not checked here.
* :func:`claim_scope_opening` -- before any sealed value of that scope is
  read: the checkout must be clean at the approved commit; the scoring files
  must equal the record; Omri's approval file must name exactly this launch;
  no receipt of this scope may exist anywhere under ``.scratch_local`` for
  this stage or for the same checkpoint manifest; every opening of the same
  stage already made (other scope) must carry the same scoring procedure,
  frozen commit, threshold method and checkpoint manifest, unless a logged
  decision file allows the difference (then the earlier scope is marked
  RESCORE_REQUIRED). Then an exclusive-create receipt and the staging folder.
* :func:`read_ledger` / :func:`ledger_line` / :func:`append_ledger_entry` --
  the tracked opening ledger.
* :func:`freeze_scope_thresholds` -- copies the scope's flood-threshold table
  into the scope folder and records it (sha256) once, before any prediction
  file exists there; its basin ids must lie in the scope's population.
* :func:`verify_scope_for_scoring` -- the first call of every scoring entry
  point: re-checks the scoring files, the procedure and the threshold table,
  and writes a scoring record.
* :func:`finalise_scope_opening` -- the staging folder must hold exactly the
  listed outputs; records their sha256 with the receipt's and threshold
  record's sha256, then renames staging to final.

California is never a sealed scope here and stays sealed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .atomic_shard_store import canonical_json_sha256, sha256_path

SEALED_SCOPES = ("wy2026_development", "spatial_holdout_nonca")
NEVER_OPENED_HERE = ("california",)
STAGE_IDS = ("stage1", "stage2", "stage3")

# The project folder; every path below is derived from it, never passed in.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIR = ".scratch_local"
STAGE_ROOT_DIR = "sealed_openings"

RECEIPT_NAME = "SEALED_SCOPE_OPENED.json"
RECEIPT_FORMAT = 2
THRESHOLDS_NAME = "SCOPE_THRESHOLDS_FROZEN.json"
# The frozen threshold table, copied into the scope folder (review 2026-12-07, item 5).
THRESHOLDS_TABLE_NAME = "SCOPE_THRESHOLDS_TABLE.csv"
RESCORE_NAME = "RESCORE_REQUIRED.json"
SCORING_RECORDS_DIR = "scoring_records"
STAGING_NAME = "opening.staging"
FINAL_NAME = "opening"
FAILED_PREFIX = "opening.failed_attempt"
FAILED_RECORD_NAME = "FAILED_ATTEMPT.json"
OUTPUTS_MANIFEST_NAME = "SEALED_SCOPE_OUTPUTS.json"
PREDICTION_FILE_NAME = "test_results.p"
# The folder record of one opening run folder (written by wy2026_opening).
RUN_FOLDER_MANIFEST_NAME = "wy2026_run_folder_manifest.json"

# The tracked, append-only ledger (Omri, 2026-12-06, Q4 = both): one line per
# opening, committed right after each launch; the claim reads it too.
LEDGER_REL = "docs/sealed_openings_ledger.tsv"
LEDGER_COLUMNS = ("scope_id", "stage_id", "manifest_sha256", "claimed_at_utc", "receipt_sha256", "kind",
                  "supersedes_receipt_sha256")
LEDGER_KINDS = ("opening", "technical_retry")

SCORING_PROCEDURE_ID = "flashnh_sealed_scope_scoring_procedure"
# Omri, 2026-12-06 (B-Q5, review finding 11): the scoring files every scoring
# procedure freezes, whatever else it lists -- the event-score module, the
# hour-based scoring, the metric modules (raw-space metrics and the Q98
# high-flow scores they use) and the raw-space inverse conversion with its unit
# conversion. Project-relative paths.
# Omri, 2026-12-07 (review 2026-12-07, item 3: "Yes, freeze them"): also the
# code the hour-based scores run through for area, masking, eligibility and
# the split -- nh_seed_evaluation, wy_rotation_runs, validity_mask,
# gap_mask_io and wy_rotation_split.
# Omri, 2026-12-08 (sealed event-score step; build plan interface point D):
# also the sealed event-score entry, before any claim freezes the list.
# Review 2026-12-13, finding 8: also the two modules that entry imports and
# runs through (the opening's hour-based scoring and the WY2026 opening layout).
# Review 2026-12-13, F1: the layout is its own small module, sealed_slot_layout,
# frozen instead of the whole opening runner module wy2026_opening. F2: also the
# two modules the event-score code imports (its SHARED_FILES must all be here).
MIN_SCORING_FILES = (
    "src/baseline/wy_rotation_event_scores.py",                 # event scores
    "src/baseline/wy_rotation_scoring.py",                      # hour-based scores
    "src/baseline/nh_raw_space_evaluation.py",                  # inverse conversion + raw_space_metrics
    "src/baseline/stage1_v2_12plus12_hydrological_consumer.py", # Q98 high-flow metrics
    "src/baseline/units.py",                                    # mm/h -> m3/s
    "src/baseline/nh_seed_evaluation.py",                       # area handling, masking, readability
    "src/baseline/wy_rotation_runs.py",                         # eligibility reader
    "src/baseline/validity_mask.py",                            # validity masks
    "src/baseline/gap_mask_io.py",                              # gap masks
    "src/baseline/wy_rotation_split.py",                        # split periods
    "src/baseline/sealed_event_scores.py",                      # sealed event-score entry (2026-12-08, point D)
    "src/baseline/sealed_opening_hour_scores.py",               # imported by the entry (review 2026-12-13, finding 8)
    "src/baseline/sealed_slot_layout.py",                       # slot layout the entry imports (review 2026-12-13, F1)
    "src/baseline/wy_rotation_assessment.py",                   # imported by the event scores (review 2026-12-13, F2)
    "src/baseline/compact_selection.py",                        # imported by the event scores (review 2026-12-13, F2)
)
# Kept on purpose (Omri 2026-12-13, round 2 item 5): the sealed score path reads each run's sealing through
# nh_raw_space_evaluation._opening_sealing (a private helper of a frozen file above), not through a copy in the
# entry. It stays that way: nh_raw_space_evaluation.py is in this list, so the helper is frozen with the scores.
SCORING_PROCEDURE_KEYS = ("procedure_id", "stage_id", "scoring_commit", "scoring_files", "threshold_method",
                          "threshold_method_sha256", "metric_spec", "event_rule", "comparisons", "presentation")
# What every opening of one stage must share; a difference needs a logged decision.
CONSISTENCY_KEYS = ("scoring_procedure_sha256", "scoring_commit", "threshold_method_sha256", "manifest_sha256")
# ``project_root``: the approval names the project folder it opens in, so the
# same file cannot open the scope again in a second clone at the same commit
# before that clone has the ledger line (review 2026-12-07, item 4).
APPROVAL_KEYS = ("stage_id", "scope_id", "scope_contract_sha256", "manifest_sha256", "scoring_procedure_sha256",
                 "expected_commit", "packages", "project_root", "approved_by", "approved_at_utc")
OVERRIDE_KEYS = ("decision_ref", "stage_id", "scope_id", "allows", "applies_to", "approved_by", "approved_at_utc")

_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_TS = "%Y-%m-%dT%H:%M:%SZ"


class SealedScopeOpeningError(RuntimeError):
    """Raised whenever a sealed-scope opening step must refuse."""


def project_root() -> Path:
    """This repository's project folder (read at call time)."""
    return Path(_PROJECT_ROOT)


def _project_id() -> str:
    return project_root().resolve().as_posix()


def _dump(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def _now(now: Optional[datetime]) -> str:
    return (now or datetime.now(timezone.utc)).strftime(_TS)


def _checksum_ok(obj: Mapping, what: str) -> str:
    got = obj.get("checksum_sha256")
    body = {k: v for k, v in obj.items() if k != "checksum_sha256"}
    if not got or canonical_json_sha256(body) != got:
        raise SealedScopeOpeningError(f"{what}: checksum does not match its content")
    return got


def _check_stage(stage_id) -> None:
    if stage_id not in STAGE_IDS:
        raise SealedScopeOpeningError(f"stage_id {stage_id!r} is not one of the fixed stages {list(STAGE_IDS)}")


def _check_scope(scope_id) -> None:
    if scope_id not in SEALED_SCOPES:
        raise SealedScopeOpeningError(f"unknown scope {scope_id!r}; sealed scopes are {list(SEALED_SCOPES)} "
                                      f"and {list(NEVER_OPENED_HERE)} is never opened here")


def _exclusive_write(path: Path, obj, what: str) -> None:
    _exclusive_write_bytes(path, _dump(obj), what)


def _exclusive_write_bytes(path: Path, data: bytes, what: str) -> None:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        raise SealedScopeOpeningError(f"{path} appeared during the {what}; another process won") from exc
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _read_json(path, what: str) -> dict:
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SealedScopeOpeningError(f"cannot read {what} {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise SealedScopeOpeningError(f"{what} {path} is not a JSON object")
    return obj


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", "-C", str(project_root()), *args], capture_output=True, text=True,
                             timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SealedScopeOpeningError(f"cannot run git in {project_root()}: {exc}") from exc
    if out.returncode != 0:
        raise SealedScopeOpeningError(f"git {' '.join(args)} failed in {project_root()}: {out.stderr.strip()}")
    return out.stdout


def checkout_state() -> dict:
    """HEAD of this repository and its modified tracked files (untracked files
    are ignored: generated evidence lives untracked under the project)."""
    head = _git("rev-parse", "HEAD").strip()
    changed = [ln for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip()]
    return {"head": head, "dirty_tracked_files": changed}


def modified_src_files(dirty_tracked_files: Sequence[str], project_prefix: str) -> list[str]:
    """The paths among ``git status --porcelain`` lines that lie under this
    project's ``src/`` (``project_prefix``: the project folder relative to the
    repository root, as ``git rev-parse --show-prefix`` gives it). A rename
    counts by either name."""
    src = f"{project_prefix}src/"
    out = []
    for line in dirty_tracked_files:
        for name in line[3:].split(" -> "):
            name = name.strip().strip('"')
            if name.startswith(src):
                out.append(name)
    return sorted(set(out))


# --------------------------------------------------------------------------- scoring procedure

def build_scoring_procedure(*, stage_id: str, scoring_commit: str, scoring_files: Sequence[str],
                            threshold_method: Mapping, metric_spec: Mapping, event_rule: Mapping,
                            comparisons: Sequence, presentation: Mapping) -> dict:
    """The frozen scoring procedure of one model stage, written before the
    stage's first opening. ``scoring_files`` are project-relative paths of the
    code that turns saved predictions into the reported scores (their sha256
    is taken in this project); ``threshold_method`` names how flood thresholds
    are computed (return periods, fit, floor, code) -- its sha256 is what both
    scopes share, since the per-basin tables differ by scope."""
    root = project_root()
    files = {}
    for rel in sorted(set(scoring_files) | set(MIN_SCORING_FILES)):
        _check_scoring_path(rel)
        p = root / rel
        if not p.is_file():
            raise SealedScopeOpeningError(f"scoring file {rel} not found under {root}")
        files[Path(rel).as_posix()] = sha256_path(p)
    body = {"procedure_id": SCORING_PROCEDURE_ID, "stage_id": stage_id, "scoring_commit": scoring_commit,
            "scoring_files": files, "threshold_method": dict(threshold_method),
            "threshold_method_sha256": canonical_json_sha256(dict(threshold_method)),
            "metric_spec": dict(metric_spec), "event_rule": dict(event_rule), "comparisons": list(comparisons),
            "presentation": dict(presentation)}
    body["checksum_sha256"] = canonical_json_sha256(body)
    return verify_scoring_procedure(body)


#: The key of the scoring procedure's ``event_rule`` that pins the WY2021-25 development freeze (the 0.02-floor
#: freeze) by its manifest sha256 (Omri 2026-12-13). The claim records the procedure's sha256 in the receipt,
#: so the pin is part of the claim; every event-score job refuses any other development freeze.
DEV_FREEZE_PIN_KEY = "dev_freeze_manifest_sha256"


def procedure_dev_freeze_pin(proc: Mapping) -> str:
    """The development freeze manifest sha256 the scoring procedure pins (``event_rule[DEV_FREEZE_PIN_KEY]``);
    refuses a procedure without a well-formed pin."""
    rule = proc.get("event_rule")
    pin = rule.get(DEV_FREEZE_PIN_KEY) if isinstance(rule, Mapping) else None
    if not isinstance(pin, str) or not _HEX64.match(pin):
        raise SealedScopeOpeningError(f"scoring procedure event_rule.{DEV_FREEZE_PIN_KEY} must pin the WY2021-25 "
                                      f"development freeze by its manifest sha256 (64 lower-case hex); got {pin!r}")
    return pin


def _check_scoring_path(rel) -> None:
    """A scoring file is named by a plain project-relative path with forward
    slashes: not absolute, no ``..``, no drive or backslash (so the same name
    means the same file on the PC and on Moriah)."""
    text = str(rel)
    if (not text or "\\" in text or ":" in text or text.startswith("/")
            or any(part in ("", ".", "..") for part in text.split("/"))):
        raise SealedScopeOpeningError(f"scoring file {text!r} is not a plain project-relative path")


def verify_scoring_procedure(proc: Mapping, *, check_files: bool = False) -> dict:
    """Checksum, completeness and (with ``check_files``) that every scoring
    file in this project has the recorded sha256 -- so a later launch commit
    that changes only loading code still scores identically, and one that
    changes scoring code refuses."""
    _checksum_ok(proc, "scoring procedure")
    missing = [k for k in SCORING_PROCEDURE_KEYS if not proc.get(k)]
    if missing:
        raise SealedScopeOpeningError(f"scoring procedure lacks {missing}")
    if proc["procedure_id"] != SCORING_PROCEDURE_ID:
        raise SealedScopeOpeningError(f"not a scoring procedure: {proc['procedure_id']!r}")
    _check_stage(proc["stage_id"])
    if not _HEX40.match(str(proc["scoring_commit"])):
        raise SealedScopeOpeningError("scoring procedure scoring_commit is not a 40-hex commit")
    if canonical_json_sha256(dict(proc["threshold_method"])) != proc["threshold_method_sha256"]:
        raise SealedScopeOpeningError("scoring procedure threshold_method_sha256 does not match its method")
    left_out = [rel for rel in MIN_SCORING_FILES if rel not in proc["scoring_files"]]
    if left_out:
        raise SealedScopeOpeningError(f"scoring procedure leaves out required scoring files {left_out}")
    for rel, sha in proc["scoring_files"].items():
        _check_scoring_path(rel)
        if not isinstance(sha, str) or not _HEX64.match(sha):
            raise SealedScopeOpeningError(f"scoring file {rel}: recorded sha256 is not a sha256")
        if check_files:
            p = project_root() / rel
            got = sha256_path(p) if p.is_file() else "missing"
            if got != sha:
                raise SealedScopeOpeningError(f"scoring file {rel} differs from the frozen scoring procedure "
                                              f"(checkout {got}, frozen {sha}); scoring must be identical")
    return dict(proc)


# --------------------------------------------------------------------------- fixed places and scans

def stage_root(stage_id: str) -> Path:
    """The one folder of a model stage's openings."""
    _check_stage(stage_id)
    return project_root() / SCAN_DIR / STAGE_ROOT_DIR / stage_id


def scope_root(stage_id: str, scope_id: str) -> Path:
    _check_scope(scope_id)
    return stage_root(stage_id) / scope_id


def opening_state(stage_id: str, scope_id: str) -> dict:
    """What of one scope's opening exists in its fixed folder (names only)."""
    root = scope_root(stage_id, scope_id)
    failed = sorted(p.name for p in root.glob(f"{FAILED_PREFIX}*")) if root.is_dir() else []
    return {"receipt": (root / RECEIPT_NAME).exists(), "thresholds": (root / THRESHOLDS_NAME).exists(),
            "staging": (root / STAGING_NAME).exists(), "final": (root / FINAL_NAME).exists(),
            "failed_attempts": failed}


def check_not_opened(stage_id: str, scope_id: str) -> None:
    """Refuse if any trace of an opening of this scope exists in its fixed folder."""
    state = opening_state(stage_id, scope_id)
    if any(state[k] for k in ("receipt", "thresholds", "staging", "final", "failed_attempts")):
        raise SealedScopeOpeningError(f"scope {scope_id} was already opened (or an attempt exists) in "
                                      f"{stage_id}: {state}; a second opening needs Omri's explicit decision")


def _superseded_receipts() -> dict[str, str]:
    """Receipts moved aside by a code-checked technical retry, as {path:
    sha256}: each lies in ``<fixed folder>/<stage>/<scope>/opening.failed_attemptNN/``
    next to the record the retry wrote, which names its sha256."""
    fixed = project_root() / SCAN_DIR / STAGE_ROOT_DIR
    out = {}
    if not fixed.is_dir():
        return out
    for rec_path in sorted(fixed.glob(f"*/*/{FAILED_PREFIX}*/{FAILED_RECORD_NAME}")):
        folder = rec_path.parent
        rec = _read_json(rec_path, "failed-attempt record")
        receipt = folder / RECEIPT_NAME
        if (receipt.is_file() and sha256_path(receipt) == rec.get("receipt_sha256")
                and folder.parent.name == rec.get("scope_id") and folder.parent.parent.name == rec.get("stage_id")):
            out[receipt.as_posix()] = rec["receipt_sha256"]
    return out


def project_receipts(unreadable: Optional[list] = None) -> list[tuple[str, dict]]:
    """Every opening receipt of THIS project anywhere under
    ``<project>/.scratch_local`` (wherever it was moved or renamed to), as
    (path, receipt). Receipts of the current format that record another
    project folder (test runs in temporary projects) and receipts without a
    format number (made by the 865124b code, which was never used for a real
    opening) are not this project's and are skipped. Reads receipts only,
    never an output.

    A receipt file that cannot be read refuses inside the fixed folder
    ``.scratch_local/sealed_openings`` (the only place a real receipt is
    written). Outside it, an unreadable file cannot be shown to be a receipt
    of any scope (a real receipt that was moved stays readable): it is
    skipped and its path appended to ``unreadable`` (when given), so the
    caller can report it. Old test runs left such empty files behind.

    Receipts of crashed attempts moved aside by a code-checked technical retry
    are superseded and not listed (the retry's receipt names them)."""
    base = project_root() / SCAN_DIR
    fixed = base / STAGE_ROOT_DIR
    me = _project_id()
    found = []
    if not base.is_dir():
        return found
    superseded = _superseded_receipts()
    for dirpath, _dirs, files in os.walk(base):
        if RECEIPT_NAME not in files:
            continue
        p = Path(dirpath) / RECEIPT_NAME
        if p.as_posix() in superseded:
            continue
        try:
            rec = _read_json(p, "opening receipt")
        except SealedScopeOpeningError:
            if p.is_relative_to(fixed):
                raise
            if unreadable is not None:
                unreadable.append(p.as_posix())
            continue
        if "receipt_format" not in rec:
            continue
        if rec.get("receipt_format") != RECEIPT_FORMAT:
            raise SealedScopeOpeningError(f"{p}: unknown receipt format {rec.get('receipt_format')!r}")
        if rec.get("project_root") != me:
            continue
        found.append((p.as_posix(), rec))
    return sorted(found, key=lambda x: x[0])


def find_existing_openings(*, stage_id: Optional[str] = None, scope_id: Optional[str] = None) -> list[str]:
    """Paths of this project's receipts, optionally of one stage and/or scope."""
    return [p for p, rec in project_receipts()
            if (stage_id is None or rec.get("stage_id") == stage_id)
            and (scope_id is None or rec.get("scope_id") == scope_id)]


# --------------------------------------------------------------------------- tracked opening ledger

def ledger_path() -> Path:
    """The tracked, append-only opening ledger of this project."""
    return project_root() / LEDGER_REL


def _parse_ledger_row(line: str, where: str) -> dict:
    cells = line.split("\t")
    if len(cells) != len(LEDGER_COLUMNS):
        raise SealedScopeOpeningError(f"{where}: {len(cells)} tab-separated fields, expected {len(LEDGER_COLUMNS)}")
    row = dict(zip(LEDGER_COLUMNS, cells))
    if row["scope_id"] not in SEALED_SCOPES or row["stage_id"] not in STAGE_IDS:
        raise SealedScopeOpeningError(f"{where}: unknown scope or stage {row['scope_id']!r}/{row['stage_id']!r}")
    if not (_HEX64.match(row["manifest_sha256"]) and _HEX64.match(row["receipt_sha256"])):
        raise SealedScopeOpeningError(f"{where}: manifest or receipt sha256 is not a sha256")
    try:
        datetime.strptime(row["claimed_at_utc"], _TS)
    except ValueError as exc:
        raise SealedScopeOpeningError(f"{where}: claimed_at_utc {row['claimed_at_utc']!r} is not {_TS}") from exc
    if row["kind"] not in LEDGER_KINDS:
        raise SealedScopeOpeningError(f"{where}: kind {row['kind']!r} is not one of {list(LEDGER_KINDS)}")
    sup = row["supersedes_receipt_sha256"]
    if (row["kind"] == "opening") != (sup == "-") or (sup != "-" and not _HEX64.match(sup)):
        raise SealedScopeOpeningError(f"{where}: an opening supersedes nothing ('-'); a technical retry names "
                                      f"the crashed attempt's receipt sha256")
    return row


def read_ledger() -> list[dict]:
    """The rows of the tracked opening ledger. Refuses if the file is
    missing, not tracked by git, or has a malformed line. Lines starting with
    ``#`` are comments; the first other line is the header."""
    path = ledger_path()
    if not path.is_file():
        raise SealedScopeOpeningError(f"the opening ledger {LEDGER_REL} is missing; it is tracked in the repository")
    try:
        _git("ls-files", "--error-unmatch", "--", LEDGER_REL)
    except SealedScopeOpeningError as exc:
        raise SealedScopeOpeningError(f"the opening ledger {LEDGER_REL} is not tracked by git") from exc
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SealedScopeOpeningError(f"cannot read the opening ledger {path}: {exc}") from exc
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines or lines[0].split("\t") != list(LEDGER_COLUMNS):
        raise SealedScopeOpeningError(f"the opening ledger {LEDGER_REL} has no header {list(LEDGER_COLUMNS)}")
    return [_parse_ledger_row(ln, f"{LEDGER_REL} entry {i}") for i, ln in enumerate(lines[1:], start=1)]


def _ledger_blocking(rows: Sequence[Mapping], *, stage_id: str, scope_id: str, manifest_sha: str,
                     superseded=frozenset()) -> list[dict]:
    """Ledger rows showing this scope already opened in this stage or with
    this checkpoint manifest; rows of attempts superseded by a technical retry
    (named by a later retry row or in ``superseded``) do not count."""
    gone = set(superseded) | {r["supersedes_receipt_sha256"] for r in rows if r["kind"] == "technical_retry"}
    return [dict(r) for r in rows if r["scope_id"] == scope_id and r["receipt_sha256"] not in gone
            and (r["stage_id"] == stage_id or r["manifest_sha256"] == manifest_sha)]


def ledger_line(receipt: Mapping) -> str:
    """The ledger line of one receipt (the job prints it after the claim):
    scope, stage, manifest sha256, claim time (UTC), the receipt file's
    sha256, kind, and the receipt a technical retry supersedes ('-' if none)."""
    if receipt.get("receipt_format") != RECEIPT_FORMAT:
        raise SealedScopeOpeningError(f"receipt format {receipt.get('receipt_format')!r} is not {RECEIPT_FORMAT}")
    retry = receipt.get("technical_retry")
    line = "\t".join([str(receipt.get("scope_id")), str(receipt.get("stage_id")), str(receipt.get("manifest_sha256")),
                      str(receipt.get("claimed_at_utc")), hashlib.sha256(_dump(receipt)).hexdigest(),
                      "technical_retry" if retry else "opening",
                      str(retry["supersedes_receipt_sha256"]) if retry else "-"])
    _parse_ledger_row(line, "ledger line of the receipt")
    return line


def append_ledger_entry(receipt_path) -> str:
    """Append the ledger line of one receipt (a copy of the file the claim
    wrote, e.g. fetched from Moriah) to the tracked ledger, for a commit right
    after the launch. Refuses if the file is not the claim's own bytes, if the
    receipt is already recorded, or if the ledger already shows this scope
    opened in this stage or with this manifest (unless this receipt is the
    technical retry that supersedes that row). Returns the line."""
    rec = _read_json(receipt_path, "opening receipt")
    line = ledger_line(rec)
    row = _parse_ledger_row(line, "ledger line of the receipt")
    if sha256_path(receipt_path) != row["receipt_sha256"]:
        raise SealedScopeOpeningError(f"{receipt_path} is not the bytes the claim wrote (sha256 differs)")
    rows = read_ledger()
    if any(r["receipt_sha256"] == row["receipt_sha256"] for r in rows):
        raise SealedScopeOpeningError(f"receipt {row['receipt_sha256']} is already in the ledger")
    sup = {row["supersedes_receipt_sha256"]} if row["kind"] == "technical_retry" else set()
    blocking = _ledger_blocking(rows, stage_id=row["stage_id"], scope_id=row["scope_id"],
                                manifest_sha=row["manifest_sha256"], superseded=sup)
    if blocking:
        raise SealedScopeOpeningError(f"the ledger already shows {row['scope_id']} opened for {row['stage_id']} or "
                                      f"with this manifest: {blocking}")
    path = ledger_path()
    text = path.read_text(encoding="utf-8")
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(("" if text.endswith("\n") else "\n") + line + "\n")
    return line


# --------------------------------------------------------------------------- approval and override

def load_approval(path, *, expected: Mapping) -> dict:
    """Omri's approval file for one scope's opening; refuses unless every
    field of ``expected`` matches exactly (dict fields compared whole; the
    claim's ``expected`` includes this project folder, ``project_root``). A
    technical retry's approval also names the crashed attempt's receipt
    sha256 in ``supersedes_receipt_sha256``."""
    approval = _read_json(path, "approval file")
    missing = [k for k in APPROVAL_KEYS if not approval.get(k)]
    if missing:
        raise SealedScopeOpeningError(f"approval file {path} lacks {missing}")
    for key, value in expected.items():
        if approval.get(key) != value:
            raise SealedScopeOpeningError(f"approval file {path}: {key} is {approval.get(key)!r}, "
                                          f"launch has {value!r}")
    if not _HEX40.match(str(approval["expected_commit"])):
        raise SealedScopeOpeningError("approval expected_commit is not a 40-hex commit")
    for name, sha in [("manifest_sha256", approval["manifest_sha256"]),
                      ("scope_contract_sha256", approval["scope_contract_sha256"]),
                      ("scoring_procedure_sha256", approval["scoring_procedure_sha256"]),
                      *approval["packages"].items()]:
        if not isinstance(sha, str) or not _HEX64.match(sha):
            raise SealedScopeOpeningError(f"approval {name} is not a sha256")
    sup = approval.get("supersedes_receipt_sha256")
    if sup is not None and (not isinstance(sup, str) or not _HEX64.match(sup)):
        raise SealedScopeOpeningError("approval supersedes_receipt_sha256 is not a sha256")
    return approval


def check_approval_ahead(approval_path, *, stage_id: str, scope_id: str, scope_contract_sha256: str,
                         manifest_sha256: str, scoring_procedure_sha256: str) -> dict:
    """The claim's approval check run ahead of the claim (the preflight;
    review 2026-12-07): every field the claim compares -- stage, scope,
    contract, manifest, scoring procedure, this checkout's HEAD and this
    project folder -- except the package identities, which the claim takes
    from the launch. Also refuses a checkout with modified tracked files."""
    _check_stage(stage_id)
    _check_scope(scope_id)
    checkout = checkout_state()
    expected = {"stage_id": stage_id, "scope_id": scope_id, "scope_contract_sha256": scope_contract_sha256,
                "manifest_sha256": manifest_sha256, "scoring_procedure_sha256": scoring_procedure_sha256,
                "expected_commit": checkout["head"], "project_root": _project_id()}
    approval = load_approval(approval_path, expected=expected)
    if checkout["dirty_tracked_files"]:
        raise SealedScopeOpeningError(f"the checkout has modified tracked files {checkout['dirty_tracked_files'][:5]}; "
                                      f"an opening runs from a clean checkout")
    return approval


def _differences(launch: Mapping, earlier: Mapping[str, Mapping]) -> list[dict]:
    diffs = []
    for sid, rec in sorted(earlier.items()):
        for key in CONSISTENCY_KEYS:
            if rec.get(key) != launch[key]:
                diffs.append({"earlier_scope": sid, "key": key, "earlier": rec.get(key), "now": launch[key]})
    return diffs


def _load_override(path, *, stage_id: str, scope_id: str, diffs: Sequence[Mapping]) -> dict:
    """A logged decision that allows this opening to differ from an earlier
    opening of the same stage. It must name the decision-log entry, this stage
    and scope, every difference exactly (key, earlier value, new value), and
    state that it applies to both reports (the earlier scope is rescored)."""
    ov = _read_json(path, "override decision file")
    missing = [k for k in OVERRIDE_KEYS if not ov.get(k)]
    if missing:
        raise SealedScopeOpeningError(f"override decision file {path} lacks {missing}")
    if ov["stage_id"] != stage_id or ov["scope_id"] != scope_id:
        raise SealedScopeOpeningError(f"override decision file {path} is for {ov['stage_id']}/{ov['scope_id']}")
    if ov["applies_to"] != "both_reports":
        raise SealedScopeOpeningError("an override must apply to both reports (applies_to: both_reports)")
    want = sorted(json.dumps(d, sort_keys=True) for d in diffs)
    got = sorted(json.dumps(d, sort_keys=True) for d in ov["allows"]) if isinstance(ov["allows"], list) else None
    if got != want:
        raise SealedScopeOpeningError(f"override decision file {path} does not allow exactly the differences "
                                      f"found: {list(diffs)}")
    return ov


# --------------------------------------------------------------------------- technical retry (Q5)

_CHECKPOINT_FILE = re.compile(r"^model_epoch\d{3}\.pt$")


def _allowed_before_predictions(parts: Sequence[str]) -> bool:
    """Whether a file (path parts relative to a scope's folder) is one a
    claim may leave before any prediction: the receipt and threshold record;
    in the staging folder, per run folder ``<slot>/runs/<run>/``, the copied
    checkpoints, ``train_data/``, ``config.yml`` and the run-folder manifest;
    and the same inside an attempt already moved aside, with its record."""
    if not parts or parts[-1] == PREDICTION_FILE_NAME:
        return False
    if parts[0].startswith(FAILED_PREFIX):
        return list(parts[1:]) == [FAILED_RECORD_NAME] or _allowed_before_predictions(parts[1:])
    if len(parts) == 1:
        return parts[0] in (RECEIPT_NAME, THRESHOLDS_NAME, THRESHOLDS_TABLE_NAME)
    if parts[0] != STAGING_NAME or len(parts) < 5 or parts[2] != "runs":
        return False
    inner = parts[4:]
    if len(inner) == 1:
        return inner[0] in ("config.yml", RUN_FOLDER_MANIFEST_NAME) or bool(_CHECKPOINT_FILE.match(inner[0]))
    return inner[0] == "train_data"


def _outputs_in_scope_folder(root: Path) -> list[str]:
    """Files in a scope's folder (relative paths) that a claim does not
    leave before any prediction -- an allow-list (review 2026-12-07, item 6),
    so a prediction, score, figure or event table blocks a retry whatever its
    name or folder; so does a run log (it may hold scores)."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and not _allowed_before_predictions(p.relative_to(root).parts))


def _check_technical_retry(root: Path, *, stage_id: str, scope_id: str, supersedes: str,
                           expected: Mapping) -> dict:
    """The checks of a technical retry (Q5): the crashed attempt's receipt is
    in the fixed folder with the sha256 the approval names, the launch is the
    same (scope contract, manifest, scoring procedure, packages), the opening
    was never finalised, no re-score is pending, and the scope folder holds no
    prediction or score file. Returns where the attempt is moved to."""
    rpath = root / RECEIPT_NAME
    if not rpath.is_file():
        raise SealedScopeOpeningError(f"a technical retry needs the crashed attempt's receipt in {root}; none found")
    got = sha256_path(rpath)
    if got != supersedes:
        raise SealedScopeOpeningError(f"the approval supersedes receipt {supersedes}; the receipt in {root} has "
                                      f"sha256 {got}")
    _, old = _receipt(stage_id, scope_id)
    for key in ("scope_contract_sha256", "manifest_sha256", "scoring_procedure_sha256", "packages"):
        if old.get(key) != expected[key]:
            raise SealedScopeOpeningError(f"a technical retry repeats the crashed launch; {key} differs "
                                          f"({old.get(key)!r} -> {expected[key]!r})")
    if (root / FINAL_NAME).exists():
        raise SealedScopeOpeningError(f"scope {scope_id} was finalised in {stage_id}; that is not a crash to retry")
    if (root / RESCORE_NAME).exists():
        raise SealedScopeOpeningError(f"a re-score is pending for {scope_id}; a technical retry cannot follow it")
    outputs = _outputs_in_scope_folder(root)
    if outputs:
        raise SealedScopeOpeningError(f"the crashed attempt of {scope_id} left files other than its receipt, "
                                      f"thresholds and run-folder copies {outputs[:5]}; going further is a second opening, which needs its own "
                                      f"logged decision")
    n = len(opening_state(stage_id, scope_id)["failed_attempts"]) + 1
    folder = root / f"{FAILED_PREFIX}{n:02d}"
    if folder.exists():
        raise SealedScopeOpeningError(f"{folder} exists")
    return {"receipt_path": rpath.as_posix(), "folder": folder, "attempt": n}


def _move_failed_attempt(root: Path, retry: Mapping, *, stage_id: str, scope_id: str, supersedes: str,
                         approval_path, stamp: str) -> list[str]:
    """Move the crashed attempt's receipt, threshold record and table and
    staging folder into ``opening.failed_attemptNN`` and write the record that
    names the receipt (only this code moves an attempt; never by hand)."""
    folder = retry["folder"]
    folder.mkdir()
    moved = []
    for name in (STAGING_NAME, THRESHOLDS_TABLE_NAME, THRESHOLDS_NAME, RECEIPT_NAME):
        if (root / name).exists():
            _rename_folder(root / name, folder / name)
            moved.append(name)
    _exclusive_write(folder / FAILED_RECORD_NAME, {
        "what": "a crashed attempt moved aside by a code-checked technical retry; it left no prediction or "
                "score file", "stage_id": stage_id, "scope_id": scope_id, "receipt_sha256": supersedes,
        "attempt": retry["attempt"], "moved": moved, "retry_approval_sha256": sha256_path(approval_path),
        "moved_at_utc": stamp}, "failed-attempt record")
    return moved


# --------------------------------------------------------------------------- claim

def _check_earlier(stage_id: str, scope_id: str, manifest_sha: str, unreadable: list,
                   retry_receipt: Optional[Path] = None) -> dict:
    """Scan this project's receipts: refuse any receipt of this scope in this
    stage or with this checkpoint manifest (under any stage), wherever it
    lies; return the receipts of the stage's other scope(s), by scope.
    Unreadable files outside the fixed folder are appended to ``unreadable``.
    ``retry_receipt``: the crashed attempt's receipt a checked technical retry
    is about to move aside (not counted)."""
    blocking, earlier = [], {}
    skip = Path(retry_receipt).resolve() if retry_receipt is not None else None
    for p, rec in project_receipts(unreadable):
        if skip is not None and Path(p).resolve() == skip:
            continue
        if rec.get("scope_id") == scope_id and (rec.get("stage_id") == stage_id
                                                or rec.get("manifest_sha256") == manifest_sha):
            blocking.append(p)
        elif rec.get("stage_id") == stage_id:
            sid = rec.get("scope_id")
            if sid in earlier:
                raise SealedScopeOpeningError(f"two receipts of {stage_id}/{sid}: {earlier[sid][0]} and {p}")
            earlier[sid] = (p, rec)
    if blocking:
        raise SealedScopeOpeningError(f"scope {scope_id} was already opened for {stage_id} or with this checkpoint "
                                      f"manifest: {blocking}; a second opening needs Omri's explicit decision")
    return earlier


def claim_scope_opening(*, stage_id: str, scope_id: str, approval_path, scope_contract: Mapping,
                        manifest: Mapping, scoring_procedure: Mapping, packages: Mapping[str, str],
                        package_dirs: Mapping[str, str], override_decision_path=None,
                        job_id: Optional[str] = None, now: Optional[datetime] = None,
                        package_files: Optional[Mapping[str, Mapping]] = None,
                        slot_packages: Optional[Mapping[str, str]] = None,
                        holdout_attribute_coverage: Optional[Mapping[str, Any]] = None) -> dict:
    """Write one scope's one-time receipt (exclusive create) in the stage's
    fixed folder, and its staging folder. Call before any sealed value of
    that scope is read. Refuses if the fixed folder or the tracked ledger
    shows the scope already opened in this stage (a checked technical retry
    of a crashed attempt excepted: see the module notes). The ledger line of
    the new receipt is added by :func:`append_ledger_entry` and committed
    right after the launch.

    ``packages``: package name -> sha256 identity of every data package read;
    ``package_dirs``: package name -> its folder (the same names). The
    approval's commit must be this checkout's HEAD, with no modified tracked
    file.

    ``package_files`` (optional, the same names): package name ->
    ``{"manifest_sha256": <the package identity>, "files": {basin:
    {"relative_path", "sha256"}}}``, every package file the opening reads,
    hashed before the claim; ``slot_packages`` (optional): evaluation slot ->
    package name. Both are recorded in the receipt as given, so a later job
    that reads a package file again checks its sha256 against the receipt
    (Omri 2026-12-08, sealed event-score design choice 1).

    ``holdout_attribute_coverage`` (held-out scope only): the record of the
    attribute coverage check run before the claim (attribute files and their
    sha256, basins without a value, the approved gap list's sha256), kept in
    the receipt as given (Omri 2026-12-13)."""
    _check_stage(stage_id)
    _check_scope(scope_id)
    root = scope_root(stage_id, scope_id)
    if scope_contract.get("scope_id") != scope_id:
        raise SealedScopeOpeningError(f"scope {scope_id}: contract is for {scope_contract.get('scope_id')!r}")
    contract_sha = _checksum_ok(scope_contract, f"scope contract {scope_id}")
    # The scope's basin population, which the threshold freeze checks its
    # table against (review 2026-12-07, item 5).
    pop = scope_contract.get("basin_population") or {}
    if (type(pop.get("count")) is not int or pop["count"] <= 0
            or not re.fullmatch(r"[0-9a-f]{64}", str(pop.get("membership_sha256", "")))):
        raise SealedScopeOpeningError(f"scope contract {scope_id} names no basin population (count and "
                                      f"membership sha256)")
    population = {"count": pop["count"], "membership_sha256": pop["membership_sha256"]}
    manifest_sha = _checksum_ok(manifest, "checkpoint manifest")
    proc = verify_scoring_procedure(scoring_procedure, check_files=True)
    if proc["stage_id"] != stage_id:
        raise SealedScopeOpeningError(f"scoring procedure is for {proc['stage_id']}, launch is {stage_id}")
    if not packages:
        raise SealedScopeOpeningError("no data package named")
    if set(package_dirs) != set(packages):
        raise SealedScopeOpeningError(f"package folders {sorted(package_dirs)} do not match the packages "
                                      f"{sorted(packages)}")
    if package_files is not None:
        if set(package_files) != set(packages):
            raise SealedScopeOpeningError(f"package files are given for {sorted(package_files)}, the packages are "
                                          f"{sorted(packages)}")
        for name, entry in package_files.items():
            if entry.get("manifest_sha256") != packages[name]:
                raise SealedScopeOpeningError(f"package {name}: file identities are for "
                                              f"{entry.get('manifest_sha256')!r}, the package is {packages[name]}")
            files = entry.get("files")
            if not files or any(not _HEX64.match(str(f.get("sha256", ""))) or not f.get("relative_path")
                                for f in files.values()):
                raise SealedScopeOpeningError(f"package {name}: no files, or a file without a sha256 and path")
            level = entry.get("package_level_files", {})
            if not isinstance(level, Mapping) or any(not _HEX64.match(str(v)) or not k for k, v in level.items()):
                raise SealedScopeOpeningError(f"package {name}: package_level_files must map a relative path to a "
                                              "sha256")
    if holdout_attribute_coverage is not None and (scope_id != SEALED_SCOPES[1]
                                                   or not isinstance(holdout_attribute_coverage, Mapping)):
        raise SealedScopeOpeningError(f"scope {scope_id}: an attribute coverage record belongs to the held-out "
                                      f"scope {SEALED_SCOPES[1]} only, as a mapping")
    if slot_packages is not None and set(slot_packages.values()) - set(packages):
        raise SealedScopeOpeningError(f"slot packages {dict(slot_packages)} name a package not given")
    dirs = {}
    for name, d in sorted(package_dirs.items()):
        if not Path(d).is_dir():
            raise SealedScopeOpeningError(f"package {name}: folder {d} not found")
        dirs[name] = Path(d).resolve().as_posix()
    checkout = checkout_state()
    if checkout["dirty_tracked_files"]:
        raise SealedScopeOpeningError(f"the checkout has modified tracked files {checkout['dirty_tracked_files'][:5]}; "
                                      f"an opening runs from a clean checkout")
    proc_sha = proc["checksum_sha256"]
    expected = {"stage_id": stage_id, "scope_id": scope_id, "scope_contract_sha256": contract_sha,
                "manifest_sha256": manifest_sha, "scoring_procedure_sha256": proc_sha,
                "expected_commit": checkout["head"], "packages": dict(sorted(packages.items())),
                "project_root": _project_id()}
    approval = load_approval(approval_path, expected=expected)
    supersedes = approval.get("supersedes_receipt_sha256")
    ledger_rows = read_ledger()
    retry = None
    if supersedes is None:
        check_not_opened(stage_id, scope_id)
    else:
        retry = _check_technical_retry(root, stage_id=stage_id, scope_id=scope_id, supersedes=supersedes,
                                       expected=expected)
    superseded = set(_superseded_receipts().values()) | ({supersedes} if supersedes else set())
    in_ledger = _ledger_blocking(ledger_rows, stage_id=stage_id, scope_id=scope_id, manifest_sha=manifest_sha,
                                 superseded=superseded)
    if in_ledger:
        raise SealedScopeOpeningError(f"the opening ledger {LEDGER_REL} shows {scope_id} already opened for "
                                      f"{stage_id} or with this checkpoint manifest: {in_ledger}; a second "
                                      f"opening needs Omri's explicit decision")

    launch = {"scoring_procedure_sha256": proc_sha, "scoring_commit": proc["scoring_commit"],
              "threshold_method_sha256": proc["threshold_method_sha256"], "manifest_sha256": manifest_sha}
    unreadable: list = []
    earlier_found = _check_earlier(stage_id, scope_id, manifest_sha, unreadable,
                                   retry_receipt=None if retry is None else retry["receipt_path"])
    earlier = {sid: rec for sid, (_p, rec) in earlier_found.items()}
    diffs = _differences(launch, earlier)
    override = None
    if diffs:
        if override_decision_path is None:
            raise SealedScopeOpeningError(
                f"scope {scope_id} would be scored differently from the earlier opening(s) of {stage_id}: "
                f"{diffs}; scoring must be identical unless a logged decision allows it")
        override = _load_override(override_decision_path, stage_id=stage_id, scope_id=scope_id, diffs=diffs)
        rescore_targets = sorted({Path(earlier_found[d["earlier_scope"]][0]).parent for d in diffs})
        taken = [t.as_posix() for t in rescore_targets if (t / RESCORE_NAME).exists()]
        if taken:
            raise SealedScopeOpeningError(f"a re-score is already pending in {taken}; settle it first")
    elif override_decision_path is not None:
        raise SealedScopeOpeningError("an override decision file was given but nothing differs; drop it")

    stamp = _now(now)
    retry_record = None
    if retry is not None:
        moved = _move_failed_attempt(root, retry, stage_id=stage_id, scope_id=scope_id, supersedes=supersedes,
                                     approval_path=approval_path, stamp=stamp)
        retry_record = {"supersedes_receipt_sha256": supersedes, "failed_attempt_folder": retry["folder"].name,
                        "attempt": retry["attempt"], "moved": moved,
                        "checked_no_prediction_or_score_files": True}
    receipt = {
        "what": "one sealed scope opened once for this stage; every later claim of it refuses",
        "receipt_format": RECEIPT_FORMAT,
        "project_root": _project_id(),
        **expected, **launch,
        # The test-period contract the run folders must use (the held-out
        # contract names the WY2026 opening contract it was derived with).
        "dates_contract_sha256": scope_contract.get("wy2026_opening_contract_sha256", contract_sha),
        "basin_population": population,
        "package_dirs": dirs,
        "scoring_files": dict(sorted(proc["scoring_files"].items())),
        "unreadable_files_skipped": unreadable,
        "technical_retry": retry_record,
        "earlier_openings_same_stage": {sid: {k: rec.get(k) for k in ("claimed_at_utc", *CONSISTENCY_KEYS)}
                                        for sid, rec in sorted(earlier.items())},
        "override": None if override is None else {
            "decision_ref": override["decision_ref"], "allows": override["allows"],
            "applies_to": override["applies_to"], "file_sha256": sha256_path(override_decision_path)},
        "approval_file": Path(approval_path).as_posix(),
        "approval_sha256": sha256_path(approval_path),
        "approved_by": approval["approved_by"],
        "approved_at_utc": approval["approved_at_utc"],
        "n_evaluations": manifest.get("n_evaluations"),
        "host": socket.gethostname(),
        "job_id": job_id if job_id is not None else os.environ.get("SLURM_JOB_ID"),
        "claimed_at_utc": stamp,
    }
    if package_files is not None:
        receipt["package_files"] = {n: {"manifest_sha256": e["manifest_sha256"],
                                         "files": {b: {"relative_path": f["relative_path"], "sha256": f["sha256"]}
                                                   for b, f in sorted(e["files"].items())},
                                         **({"package_level_files": dict(sorted(e["package_level_files"].items()))}
                                            if e.get("package_level_files") else {})}
                                    for n, e in sorted(package_files.items())}
    if slot_packages is not None:
        receipt["slot_packages"] = dict(sorted(slot_packages.items()))
    if holdout_attribute_coverage is not None:
        receipt["holdout_attribute_coverage"] = json.loads(json.dumps(dict(holdout_attribute_coverage)))
    root.mkdir(parents=True, exist_ok=True)
    _exclusive_write(root / RECEIPT_NAME, receipt, "claim")
    (root / STAGING_NAME).mkdir()
    if override is not None:
        for target in rescore_targets:
            _exclusive_write(target / RESCORE_NAME, {
                "what": "this scope must be re-scored with the procedure below before its report is used",
                "stage_id": stage_id, "scope_id": target.name, "required_procedure_sha256": proc_sha,
                "decision_ref": override["decision_ref"], "caused_by_scope": scope_id,
                "written_at_utc": receipt["claimed_at_utc"]}, "re-score marker")
    return receipt


# --------------------------------------------------------------------------- after the claim

def _receipt(stage_id: str, scope_id: str) -> tuple[Path, dict]:
    root = scope_root(stage_id, scope_id)
    path = root / RECEIPT_NAME
    if not path.is_file():
        raise SealedScopeOpeningError(f"no claimed opening of {scope_id} in {stage_id}")
    rec = _read_json(path, "opening receipt")
    if (rec.get("receipt_format") != RECEIPT_FORMAT or rec.get("stage_id") != stage_id
            or rec.get("scope_id") != scope_id or rec.get("project_root") != _project_id()):
        raise SealedScopeOpeningError(f"{path} is not this project's receipt of {stage_id}/{scope_id}")
    return path, rec


def _claimed(stage_id: str, scope_id: str) -> tuple[Path, Path]:
    receipt, _ = _receipt(stage_id, scope_id)
    staging = receipt.parent / STAGING_NAME
    if not staging.is_dir():
        raise SealedScopeOpeningError(f"no open staging folder of {scope_id} in {stage_id}")
    return receipt, staging


def scope_staging_dir(stage_id: str, scope_id: str) -> Path:
    """The staging folder of one claimed (not yet finalised) scope opening."""
    return _claimed(stage_id, scope_id)[1]


def claimed_receipt(stage_id: str, scope_id: str) -> dict:
    """The receipt of one claimed scope opening (refuses if there is none)."""
    return _receipt(stage_id, scope_id)[1]


def check_open_run_folder(stage_id, scope_id, run_dir) -> Path:
    """Refuse an opening-mode load or scoring of ``run_dir`` unless it lies
    inside the staging folder of a claimed, not yet finalised opening of
    ``scope_id`` in ``stage_id`` (review 2026-12-07, must-fix 1): a config
    that merely names an opening slot must not read the sealed values again
    or write predictions outside the one recorded opening. Returns the
    staging folder."""
    _check_stage(stage_id)
    _check_scope(scope_id)
    receipt, staging = _claimed(stage_id, scope_id)
    if (receipt.parent / FINAL_NAME).exists():
        raise SealedScopeOpeningError(f"the opening of {scope_id} in {stage_id} is finalised; its run folders are "
                                      f"not loaded or scored again")
    if run_dir is None:
        raise SealedScopeOpeningError("an opening-mode run must name its run folder")
    run, stage = Path(run_dir).resolve(), staging.resolve()
    if run == stage or not run.is_relative_to(stage):
        raise SealedScopeOpeningError(f"run folder {run_dir} is not inside the claimed staging folder {staging} of "
                                      f"{scope_id} in {stage_id}")
    return staging


def check_finalised_run_folder(stage_id, scope_id, run_dir, *, scoring_record: Mapping,
                               cache: Optional[dict] = None) -> Path:
    """The read mode for a finalised opening (interface point A, option (i);
    Omri 2026-12-13): allow reading ``run_dir`` inside ``<scope>/opening/``
    only after :func:`verify_scope_for_scoring` has written this job's scoring
    record, and only if every file in the run folder is listed in the outputs
    manifest with the same sha256. Everything else refuses: no receipt, not
    finalised, a staging folder or a re-score marker present, a scoring record
    of another scope, process or host or not on disk, a receipt changed since
    that record, a run folder outside ``opening/``, an unlisted, missing or
    changed file. ``cache`` (one dict per job) skips rehashing a run folder
    whose files' names, sizes and times are unchanged. Returns the final folder.

    Only the event-score job asks for this mode (through
    ``nh_raw_space_evaluation.finalised_opening_reads``); every other caller
    keeps :func:`check_open_run_folder`."""
    _check_stage(stage_id)
    _check_scope(scope_id)
    receipt_path, _ = _receipt(stage_id, scope_id)
    root = receipt_path.parent
    final = root / FINAL_NAME
    where = f"{scope_id} in {stage_id}"
    if not final.is_dir():
        raise SealedScopeOpeningError(f"the opening of {where} is not finalised; the finalised-opening read mode "
                                      f"does not apply")
    if (root / STAGING_NAME).exists():
        raise SealedScopeOpeningError(f"the opening of {where} still has a staging folder")
    if (root / RESCORE_NAME).exists():
        raise SealedScopeOpeningError(f"the opening of {where} has a pending re-score marker")
    rec = dict(scoring_record or {})
    if rec.get("stage_id") != stage_id or rec.get("scope_id") != scope_id or rec.get("rescore"):
        raise SealedScopeOpeningError(f"the finalised-opening read mode needs a scoring record of {where}")
    if rec.get("pid") != os.getpid() or rec.get("host") != socket.gethostname():
        raise SealedScopeOpeningError(f"the scoring record of {where} was written by another process or host; "
                                      f"verify_scope_for_scoring must run in this job")
    rec_dir = root / SCORING_RECORDS_DIR
    on_disk = rec_dir.is_dir() and any(_read_json(p, "scoring record") == rec
                                       for p in rec_dir.glob(f"*_{rec['pid']}_*.json"))
    if not on_disk:
        raise SealedScopeOpeningError(f"the scoring record is not in {rec_dir}; verify_scope_for_scoring must "
                                      f"have written it")
    if rec.get("receipt_sha256") != sha256_path(receipt_path):
        raise SealedScopeOpeningError(f"the receipt of {where} changed after verify_scope_for_scoring")
    om = _read_json(final / OUTPUTS_MANIFEST_NAME, "outputs manifest")
    if om.get("scope_id") != scope_id or om.get("receipt_sha256") != rec["receipt_sha256"]:
        raise SealedScopeOpeningError(f"the outputs manifest of {where} does not name this receipt")
    if run_dir is None:
        raise SealedScopeOpeningError("an opening-mode run must name its run folder")
    run, fin = Path(run_dir).resolve(), final.resolve()
    if run == fin or not run.is_relative_to(fin) or not run.is_dir():
        raise SealedScopeOpeningError(f"run folder {run_dir} is not a folder inside the finalised opening {final} "
                                      f"of {where}")
    files = sorted(p for p in run.rglob("*") if p.is_file())
    if not files:
        raise SealedScopeOpeningError(f"run folder {run_dir} holds no file")
    listed = om.get("outputs_sha256") or {}
    signature = (sha256_path(final / OUTPUTS_MANIFEST_NAME),
                 tuple((p.relative_to(fin).as_posix(), p.stat().st_size, p.stat().st_mtime_ns) for p in files))
    if cache is not None and cache.get(run) == signature:
        return final
    for p, (rel, _, _) in zip(files, signature[1]):
        if rel not in listed:
            raise SealedScopeOpeningError(f"{rel} is not in the outputs manifest of {where}; it is not read")
        if sha256_path(p) != listed[rel]:
            raise SealedScopeOpeningError(f"{rel} differs from the outputs manifest of {where}; it is not read")
    if cache is not None:
        cache[run] = signature
    return final


def _membership_sha256(basin_ids: Sequence[str]) -> str:
    """The membership hash the scope contracts carry: sorted unique ids, one
    per line, newline-terminated -- the same as
    ``devpop_common120_audit_contract.canonical_membership_sha256`` (a test
    checks they agree), kept here so this module imports nothing heavy."""
    return hashlib.sha256("".join(f"{b}\n" for b in sorted({str(b) for b in basin_ids})).encode("utf-8")).hexdigest()


# The promoted spatial held-out list (non-California): ids only, one per line.
# spatial_holdout_opening takes its constants from here.
HELD_OUT_LIST_REL = "config/stage1_baseline_splits_v001/spatial_holdout_nonca.txt"
HELD_OUT_COUNT = 250
HELD_OUT_MEMBERSHIP_SHA256 = "76d1c546e703b1b5aa8f4a3ead971327de0151dae4fcce0c90b1272da0f587b7"


def held_out_basins_not_sealed(basin_ids: Sequence[str], sealed_basin_ids: Optional[Sequence[str]],
                               project_root=None) -> list[str]:
    """The spatial held-out basins among ``basin_ids`` that
    ``sealed_basin_ids`` does not list (review 2026-12-07, item 7): a package
    build or audit that includes held-out basins must seal every one of them,
    so that no QC copy or detailed message of their values leaves the
    package. Reads the held-out list's ids only and refuses unless it is the
    promoted list."""
    path = Path(project_root if project_root is not None else _PROJECT_ROOT) / HELD_OUT_LIST_REL
    try:
        ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError as exc:
        raise SealedScopeOpeningError(f"cannot read the held-out list {path}: {exc}") from exc
    if len(ids) != HELD_OUT_COUNT or len(set(ids)) != len(ids) or _membership_sha256(ids) != HELD_OUT_MEMBERSHIP_SHA256:
        raise SealedScopeOpeningError(f"{path} is not the promoted held-out list")
    present = {str(b) for b in basin_ids} & set(ids)
    return sorted(present - {str(b) for b in (sealed_basin_ids or ())})


def _table_ids(data: bytes, id_column: str, what: str) -> list[str]:
    """The ``id_column`` value of each non-empty row of a CSV table; refuses
    a missing column, an empty id or a repeated id."""
    import csv
    import io

    try:
        rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise SealedScopeOpeningError(f"{what} is not a readable CSV table: {exc}") from exc
    if not rows or id_column not in [c.strip() for c in rows[0]]:
        raise SealedScopeOpeningError(f"{what} has no {id_column!r} column")
    i = [c.strip() for c in rows[0]].index(id_column)
    ids = [(r[i].strip() if i < len(r) else "") for r in rows[1:] if any(c.strip() for c in r)]
    if "" in ids:
        raise SealedScopeOpeningError(f"{what} has a row with no {id_column}")
    seen, repeated = set(), set()
    for b in ids:
        (repeated if b in seen else seen).add(b)
    if repeated:
        raise SealedScopeOpeningError(f"{what} repeats {id_column} {sorted(repeated)[:5]}")
    return ids


def _check_frozen_table(root: Path, trec: Mapping) -> None:
    table = root / THRESHOLDS_TABLE_NAME
    if (trec.get("table_file") != THRESHOLDS_TABLE_NAME or not table.is_file()
            or sha256_path(table) != trec.get("table_sha256")):
        raise SealedScopeOpeningError(f"threshold table {table} changed or vanished after it was frozen")


def freeze_scope_thresholds(stage_id: str, scope_id: str, *, table_path, basin_ids: Sequence[str],
                            id_column: str = "STAID", now: Optional[datetime] = None) -> dict:
    """Freeze the scope's per-basin flood-threshold table once, before any
    prediction is read: refuses if a prediction file already exists anywhere
    in the scope's folder. The table is computed by the frozen threshold
    method (development scope: the frozen through-WY2025 table; held-out
    scope: from each basin's own record before WY2026).

    The table is copied into the scope's folder (``THRESHOLDS_TABLE_NAME``)
    and recorded by sha256, so scoring and finalising check the copy, not a
    file elsewhere that may move or be rewritten (review 2026-12-07, item 5).
    ``basin_ids``: the scope's basin population, which must be the one the
    receipt names (count and membership sha256). The table's ``id_column``
    ids must be unique and all in the population; a population basin with no
    row is allowed (the event scores exclude it as "no threshold row") and
    counted in the record. On a technical retry the table must be the same
    bytes as the one the moved attempt froze, if it froze one."""
    receipt_path, _staging = _claimed(stage_id, scope_id)
    root = receipt_path.parent
    if (root / THRESHOLDS_NAME).exists() or (root / THRESHOLDS_TABLE_NAME).exists():
        raise SealedScopeOpeningError(f"thresholds of {scope_id} are already frozen; they are frozen once")
    early = sorted(p.as_posix() for p in root.rglob(PREDICTION_FILE_NAME))
    if early:
        raise SealedScopeOpeningError(f"prediction files exist before the thresholds were frozen: {early[:3]}")
    table = Path(table_path)
    if not table.is_file():
        raise SealedScopeOpeningError(f"threshold table {table} not found")
    receipt = _read_json(receipt_path, "opening receipt")
    pop = receipt.get("basin_population") or {}
    population = [str(b) for b in basin_ids]
    if (len(set(population)) != len(population) or len(population) != pop.get("count")
            or _membership_sha256(population) != pop.get("membership_sha256")):
        raise SealedScopeOpeningError(f"the basin list given for {scope_id} is not the population its receipt "
                                      f"names ({pop.get('count')} basins, membership {pop.get('membership_sha256')})")
    data = table.read_bytes()
    rows = _table_ids(data, id_column, f"threshold table {table}")
    outside = sorted(set(rows) - set(population))
    if outside:
        raise SealedScopeOpeningError(f"threshold table {table} has {len(outside)} row(s) for basins outside the "
                                      f"{scope_id} population, e.g. {outside[:5]}")
    sha = hashlib.sha256(data).hexdigest()
    retry = receipt.get("technical_retry")
    if retry:
        moved = root / retry["failed_attempt_folder"] / THRESHOLDS_NAME
        if moved.is_file():
            before = _read_json(moved, "moved threshold record").get("table_sha256")
            if before != sha:
                raise SealedScopeOpeningError(f"threshold table {table} ({sha}) is not the table the crashed attempt "
                                              f"froze ({before}); a technical retry freezes the same table")
    copy = root / THRESHOLDS_TABLE_NAME
    _exclusive_write_bytes(copy, data, "threshold freeze")
    if sha256_path(copy) != sha:
        raise SealedScopeOpeningError(f"the copy {copy} of the threshold table differs from its source")
    record = {"scope_id": scope_id, "stage_id": receipt["stage_id"], "table_file": THRESHOLDS_TABLE_NAME,
              "source_table_path": table.as_posix(), "table_sha256": sha, "id_column": id_column,
              "n_rows": len(rows), "population_count": len(population),
              "population_membership_sha256": pop["membership_sha256"],
              "population_basins_without_row": len(population) - len(rows),
              "receipt_sha256": sha256_path(receipt_path),
              "threshold_method_sha256": receipt["threshold_method_sha256"], "frozen_at_utc": _now(now)}
    _exclusive_write(root / THRESHOLDS_NAME, record, "threshold freeze")
    return record


def _rescore_marker(root: Path) -> Optional[dict]:
    p = root / RESCORE_NAME
    return _read_json(p, "re-score marker") if p.exists() else None


def verify_scope_for_scoring(stage_id: str, scope_id: str, *, scoring_procedure: Mapping, entry_point: str,
                             now: Optional[datetime] = None) -> dict:
    """The first call of every scoring entry point of a sealed scope (the
    hour-based scores, the event scores, a re-score). Refuses unless the scope
    was claimed, the scoring files in this checkout equal the procedure's,
    the procedure is the one the receipt names (or, after an approved
    override, the one its re-score marker requires), and the frozen threshold
    table is unchanged. Then writes a scoring record (commit, modified tracked
    files, procedure, entry point, time) in ``<scope>/scoring_records/``."""
    if not entry_point:
        raise SealedScopeOpeningError("entry_point must name the scoring code that calls this")
    receipt_path, receipt = _receipt(stage_id, scope_id)
    root = receipt_path.parent
    proc = verify_scoring_procedure(scoring_procedure, check_files=True)
    marker = _rescore_marker(root)
    want = marker["required_procedure_sha256"] if marker else receipt["scoring_procedure_sha256"]
    if proc["checksum_sha256"] != want:
        raise SealedScopeOpeningError(f"scope {scope_id}: scoring procedure {proc['checksum_sha256']} is not the "
                                      f"one this scope is scored with ({want})")
    if marker is None and proc["scoring_files"] != receipt["scoring_files"]:
        raise SealedScopeOpeningError(f"scope {scope_id}: scoring files differ from the receipt's")
    tpath = root / THRESHOLDS_NAME
    if not tpath.is_file():
        raise SealedScopeOpeningError(f"thresholds of {scope_id} were never frozen; nothing is scored without them")
    trec = _read_json(tpath, "threshold record")
    if trec.get("receipt_sha256") != sha256_path(receipt_path):
        raise SealedScopeOpeningError(f"threshold record of {scope_id} names another receipt")
    _check_frozen_table(root, trec)
    checkout = checkout_state()
    # Review 2026-12-07, item 3: scoring code imports more of src/ than the
    # frozen list names, so an edited tracked file there refuses (it was only
    # recorded); files elsewhere are still only recorded.
    edited_src = modified_src_files(checkout["dirty_tracked_files"], _git("rev-parse", "--show-prefix").strip())
    if edited_src:
        raise SealedScopeOpeningError(f"scope {scope_id}: modified tracked file(s) under src/ {edited_src[:5]}; "
                                      f"a sealed scope is scored only with src/ as committed")
    stamp = _now(now)
    record = {"stage_id": stage_id, "scope_id": scope_id, "entry_point": entry_point,
              "procedure_sha256": proc["checksum_sha256"], "receipt_sha256": sha256_path(receipt_path),
              "thresholds_sha256": sha256_path(tpath), "rescore": marker is not None,
              "head": checkout["head"], "dirty_tracked_files": checkout["dirty_tracked_files"],
              "host": socket.gethostname(), "pid": os.getpid(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"), "verified_at_utc": stamp}
    rec_dir = root / SCORING_RECORDS_DIR
    rec_dir.mkdir(exist_ok=True)
    # Review 2026-12-08, item O3: array tasks verify at the same moment on
    # different hosts, so the name carries host, Slurm job and array task and
    # pid, never a count of the files already there; order comes from the
    # recorded time (scoring_records).
    _exclusive_write(rec_dir / scoring_record_name(record), record, "scoring record")
    return record


def scoring_record_name(record: Mapping) -> str:
    """File name of one scoring record: time, host, Slurm job id, array task
    id ('-' when absent), pid and a random token (one process may verify
    twice within the recorded second), so two calls never pick the same name."""
    def part(v) -> str:
        return re.sub(r"[^A-Za-z0-9.-]+", "-", str(v)) if v not in (None, "") else "-"
    return (f"{str(record['verified_at_utc']).replace(':', '')}_{part(record.get('host'))}_"
            f"{part(record.get('slurm_job_id'))}_{part(record.get('slurm_array_task_id'))}_{record['pid']}_"
            f"{uuid.uuid4().hex[:8]}.json")


def scoring_records(stage_id: str, scope_id: str) -> list[dict]:
    """The scoring records of one scope, oldest first (by the recorded time,
    then file name; the name is never a sequence number)."""
    rec_dir = scope_root(stage_id, scope_id) / SCORING_RECORDS_DIR
    if not rec_dir.is_dir():
        return []
    recs = [(p.name, _read_json(p, "scoring record")) for p in rec_dir.glob("*.json")]
    return [r for _, r in sorted(recs, key=lambda nr: (str(nr[1].get("verified_at_utc")), nr[0]))]


def _rename_folder(src: Path, dst: Path, *, attempts: int = 5) -> None:
    """Rename a folder; on Windows a just-written folder can be briefly held
    by another process (indexer, antivirus), so a refused rename is retried a
    few times before the error is raised."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.2 * (i + 1))


def finalise_scope_opening(stage_id: str, scope_id: str, *, outputs: Mapping[str, str]) -> Path:
    """``outputs``: {path relative to the scope's staging folder: sha256},
    naming every file in staging (nothing more, nothing less). Needs the
    frozen threshold record (whose table must be unchanged). Writes the
    outputs manifest with the receipt's and threshold record's sha256, then
    renames staging to final."""
    receipt, staging = _claimed(stage_id, scope_id)
    root = receipt.parent
    final, thresholds = root / FINAL_NAME, root / THRESHOLDS_NAME
    if final.exists():
        raise SealedScopeOpeningError(f"{final} exists; an opening is finalised once")
    if not thresholds.is_file():
        raise SealedScopeOpeningError(f"thresholds of {scope_id} were never frozen; nothing is finalised "
                                      f"without them")
    _check_frozen_table(root, _read_json(thresholds, "threshold record"))
    if not outputs:
        raise SealedScopeOpeningError(f"scope {scope_id} has no outputs")
    target = staging / OUTPUTS_MANIFEST_NAME
    if target.exists():
        raise SealedScopeOpeningError(f"{target} exists")
    listed = {Path(rel).as_posix() for rel in outputs}
    present = {p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()}
    if listed != present:
        raise SealedScopeOpeningError(f"{scope_id}: staging and the outputs list differ; unlisted "
                                      f"{sorted(present - listed)[:5]}, missing {sorted(listed - present)[:5]}")
    for rel, sha in outputs.items():
        got = sha256_path(staging / rel)
        if got != sha:
            raise SealedScopeOpeningError(f"{scope_id} output {rel}: sha256 {got}, recorded {sha}")
    record = {"scope_id": scope_id, "receipt_sha256": sha256_path(receipt),
              "thresholds_sha256": sha256_path(thresholds),
              "outputs_sha256": dict(sorted((Path(k).as_posix(), v) for k, v in outputs.items()))}
    target.write_bytes(_dump(record))
    _rename_folder(staging, final)
    return final


def scope_report(stage_id: str, scope_id: str) -> dict:
    """The finalised output folder of one scope: its own report, never pooled
    with another scope's. Refuses while a re-score is pending (an approved
    override changed the scoring after this scope was opened) and no scoring
    record with the required procedure exists."""
    root = scope_root(stage_id, scope_id)
    marker = _rescore_marker(root)
    if marker is not None:
        done = [r for r in scoring_records(stage_id, scope_id)
                if r.get("rescore") and r.get("procedure_sha256") == marker["required_procedure_sha256"]]
        if not done:
            raise SealedScopeOpeningError(f"scope {scope_id} must be re-scored with procedure "
                                          f"{marker['required_procedure_sha256']} ({marker['decision_ref']}) "
                                          f"before its report is used")
    final = root / FINAL_NAME
    rec = _read_json(final / OUTPUTS_MANIFEST_NAME, "outputs manifest")
    return {"scope_id": scope_id, "folder": final.as_posix(), "files": sorted(rec["outputs_sha256"]),
            "rescore_pending": False, "rescored": marker is not None}
