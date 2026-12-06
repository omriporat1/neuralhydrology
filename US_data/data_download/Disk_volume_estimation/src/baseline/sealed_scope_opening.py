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

Stage ids are fixed too (:data:`STAGE_IDS`).

* :func:`build_scoring_procedure` / :func:`verify_scoring_procedure` -- the
  checksummed scoring-procedure record (frozen commit, sha256 of every scoring
  file, threshold method, metric spec, event rule, comparisons, presentation).
* :func:`claim_scope_opening` -- before any sealed value of that scope is
  read: the checkout must be clean at the approved commit; the scoring files
  must equal the record; Omri's approval file must name exactly this launch;
  no receipt of this scope may exist anywhere under ``.scratch_local`` for
  this stage or for the same checkpoint manifest; every opening of the same
  stage already made (other scope) must carry the same scoring procedure,
  frozen commit, threshold method and checkpoint manifest, unless a logged
  decision file allows the difference (then the earlier scope is marked
  RESCORE_REQUIRED). Then an exclusive-create receipt and the staging folder.
* :func:`freeze_scope_thresholds` -- records the scope's flood-threshold table
  (sha256) once, before any prediction file exists in the scope folder.
* :func:`verify_scope_for_scoring` -- the first call of every scoring entry
  point: re-checks the scoring files, the procedure and the threshold table,
  and writes a scoring record.
* :func:`finalise_scope_opening` -- the staging folder must hold exactly the
  listed outputs; records their sha256 with the receipt's and threshold
  record's sha256, then renames staging to final.

California is never a sealed scope here and stays sealed.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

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
RESCORE_NAME = "RESCORE_REQUIRED.json"
SCORING_RECORDS_DIR = "scoring_records"
STAGING_NAME = "opening.staging"
FINAL_NAME = "opening"
FAILED_PREFIX = "opening.failed_attempt"
OUTPUTS_MANIFEST_NAME = "SEALED_SCOPE_OUTPUTS.json"
PREDICTION_FILE_NAME = "test_results.p"

SCORING_PROCEDURE_ID = "flashnh_sealed_scope_scoring_procedure"
SCORING_PROCEDURE_KEYS = ("procedure_id", "stage_id", "scoring_commit", "scoring_files", "threshold_method",
                          "threshold_method_sha256", "metric_spec", "event_rule", "comparisons", "presentation")
# What every opening of one stage must share; a difference needs a logged decision.
CONSISTENCY_KEYS = ("scoring_procedure_sha256", "scoring_commit", "threshold_method_sha256", "manifest_sha256")
APPROVAL_KEYS = ("stage_id", "scope_id", "scope_contract_sha256", "manifest_sha256", "scoring_procedure_sha256",
                 "expected_commit", "packages", "approved_by", "approved_at_utc")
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
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        raise SealedScopeOpeningError(f"{path} appeared during the {what}; another process won") from exc
    with os.fdopen(fd, "wb") as fh:
        fh.write(_dump(obj))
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
    for rel in sorted(set(scoring_files)):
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
    for rel, sha in proc["scoring_files"].items():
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
    caller can report it. Old test runs left such empty files behind."""
    base = project_root() / SCAN_DIR
    fixed = base / STAGE_ROOT_DIR
    me = _project_id()
    found = []
    if not base.is_dir():
        return found
    for dirpath, _dirs, files in os.walk(base):
        if RECEIPT_NAME not in files:
            continue
        p = Path(dirpath) / RECEIPT_NAME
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


# --------------------------------------------------------------------------- approval and override

def load_approval(path, *, expected: Mapping) -> dict:
    """Omri's approval file for one scope's opening; refuses unless every
    field of ``expected`` matches exactly (dict fields compared whole)."""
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


# --------------------------------------------------------------------------- claim

def _check_earlier(stage_id: str, scope_id: str, manifest_sha: str, unreadable: list) -> dict:
    """Scan this project's receipts: refuse any receipt of this scope in this
    stage or with this checkpoint manifest (under any stage), wherever it
    lies; return the receipts of the stage's other scope(s), by scope.
    Unreadable files outside the fixed folder are appended to ``unreadable``."""
    blocking, earlier = [], {}
    for p, rec in project_receipts(unreadable):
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
                        job_id: Optional[str] = None, now: Optional[datetime] = None) -> dict:
    """Write one scope's one-time receipt (exclusive create) in the stage's
    fixed folder, and its staging folder. Call before any sealed value of
    that scope is read.

    ``packages``: package name -> sha256 identity of every data package read;
    ``package_dirs``: package name -> its folder (the same names). The
    approval's commit must be this checkout's HEAD, with no modified tracked
    file."""
    _check_stage(stage_id)
    _check_scope(scope_id)
    root = scope_root(stage_id, scope_id)
    check_not_opened(stage_id, scope_id)
    if scope_contract.get("scope_id") != scope_id:
        raise SealedScopeOpeningError(f"scope {scope_id}: contract is for {scope_contract.get('scope_id')!r}")
    contract_sha = _checksum_ok(scope_contract, f"scope contract {scope_id}")
    manifest_sha = _checksum_ok(manifest, "checkpoint manifest")
    proc = verify_scoring_procedure(scoring_procedure, check_files=True)
    if proc["stage_id"] != stage_id:
        raise SealedScopeOpeningError(f"scoring procedure is for {proc['stage_id']}, launch is {stage_id}")
    if not packages:
        raise SealedScopeOpeningError("no data package named")
    if set(package_dirs) != set(packages):
        raise SealedScopeOpeningError(f"package folders {sorted(package_dirs)} do not match the packages "
                                      f"{sorted(packages)}")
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
                "expected_commit": checkout["head"], "packages": dict(sorted(packages.items()))}
    approval = load_approval(approval_path, expected=expected)

    launch = {"scoring_procedure_sha256": proc_sha, "scoring_commit": proc["scoring_commit"],
              "threshold_method_sha256": proc["threshold_method_sha256"], "manifest_sha256": manifest_sha}
    unreadable: list = []
    earlier_found = _check_earlier(stage_id, scope_id, manifest_sha, unreadable)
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

    receipt = {
        "what": "one sealed scope opened once for this stage; every later claim of it refuses",
        "receipt_format": RECEIPT_FORMAT,
        "project_root": _project_id(),
        **expected, **launch,
        # The test-period contract the run folders must use (the held-out
        # contract names the WY2026 opening contract it was derived with).
        "dates_contract_sha256": scope_contract.get("wy2026_opening_contract_sha256", contract_sha),
        "package_dirs": dirs,
        "scoring_files": dict(sorted(proc["scoring_files"].items())),
        "unreadable_files_skipped": unreadable,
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
        "claimed_at_utc": _now(now),
    }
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


def freeze_scope_thresholds(stage_id: str, scope_id: str, *, table_path, now: Optional[datetime] = None) -> dict:
    """Record the scope's per-basin flood-threshold table once, by sha256,
    before any prediction is read: refuses if a prediction file already exists
    anywhere in the scope's folder. The table is computed by the frozen
    threshold method (development scope: the frozen through-WY2025 table;
    held-out scope: from each basin's own record before WY2026)."""
    receipt_path, _staging = _claimed(stage_id, scope_id)
    root = receipt_path.parent
    if (root / THRESHOLDS_NAME).exists():
        raise SealedScopeOpeningError(f"thresholds of {scope_id} are already frozen; they are frozen once")
    early = sorted(p.as_posix() for p in root.rglob(PREDICTION_FILE_NAME))
    if early:
        raise SealedScopeOpeningError(f"prediction files exist before the thresholds were frozen: {early[:3]}")
    table = Path(table_path)
    if not table.is_file():
        raise SealedScopeOpeningError(f"threshold table {table} not found")
    receipt = _read_json(receipt_path, "opening receipt")
    record = {"scope_id": scope_id, "stage_id": receipt["stage_id"], "table_path": table.as_posix(),
              "table_sha256": sha256_path(table), "receipt_sha256": sha256_path(receipt_path),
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
    table = Path(trec["table_path"])
    if not table.is_file() or sha256_path(table) != trec["table_sha256"]:
        raise SealedScopeOpeningError(f"threshold table {table} changed or vanished after it was frozen")
    checkout = checkout_state()
    stamp = _now(now)
    record = {"stage_id": stage_id, "scope_id": scope_id, "entry_point": entry_point,
              "procedure_sha256": proc["checksum_sha256"], "receipt_sha256": sha256_path(receipt_path),
              "thresholds_sha256": sha256_path(tpath), "rescore": marker is not None,
              "head": checkout["head"], "dirty_tracked_files": checkout["dirty_tracked_files"],
              "host": socket.gethostname(), "pid": os.getpid(), "verified_at_utc": stamp}
    rec_dir = root / SCORING_RECORDS_DIR
    rec_dir.mkdir(exist_ok=True)
    n = len(list(rec_dir.glob("*.json")))
    _exclusive_write(rec_dir / f"{n + 1:04d}_{stamp.replace(':', '')}_{os.getpid()}.json", record,
                     "scoring record")
    return record


def scoring_records(stage_id: str, scope_id: str) -> list[dict]:
    """The scoring records of one scope, oldest first."""
    rec_dir = scope_root(stage_id, scope_id) / SCORING_RECORDS_DIR
    return [_read_json(p, "scoring record") for p in sorted(rec_dir.glob("*.json"))] if rec_dir.is_dir() else []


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
    trec = _read_json(thresholds, "threshold record")
    table = Path(trec["table_path"])
    if not table.is_file() or sha256_path(table) != trec["table_sha256"]:
        raise SealedScopeOpeningError(f"threshold table {table} changed or vanished after it was frozen")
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
