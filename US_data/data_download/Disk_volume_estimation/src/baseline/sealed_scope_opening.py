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

Layout under one stage root (one root per model stage)::

    <stage_root>/<scope_id>/SEALED_SCOPE_OPENED.json      receipt (exclusive create)
    <stage_root>/<scope_id>/SCOPE_THRESHOLDS_FROZEN.json  frozen flood-threshold table (sha256)
    <stage_root>/<scope_id>/opening.staging/ -> opening/  outputs, renamed once at the end

* :func:`build_scoring_procedure` / :func:`verify_scoring_procedure` -- the
  checksummed scoring-procedure record (frozen commit, sha256 of every scoring
  file, threshold method, metric spec, event rule, comparisons, presentation).
* :func:`claim_scope_opening` -- before any sealed value of that scope is
  read: the scoring files at the launch checkout must equal the record; Omri's
  approval file must name exactly this launch (stage, scope, scope contract,
  checkpoint manifest, scoring procedure, commit, packages); every opening of
  the same stage already made (any scope) must carry the same scoring
  procedure, frozen commit, threshold method and checkpoint manifest, unless a
  logged decision file allows the difference (it then applies to both
  reports). Then an exclusive-create receipt and the scope's staging folder.
* :func:`freeze_scope_thresholds` -- records the scope's flood-threshold table
  (sha256) once, before any prediction file exists in staging.
* :func:`finalise_scope_opening` -- records the scope's outputs (sha256) with
  the receipt's and threshold record's sha256, then renames staging to final.

California is never a sealed scope here and stays sealed.
"""
from __future__ import annotations

import json
import os
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

from .atomic_shard_store import canonical_json_sha256, sha256_path

SEALED_SCOPES = ("wy2026_development", "spatial_holdout_nonca")
NEVER_OPENED_HERE = ("california",)

RECEIPT_NAME = "SEALED_SCOPE_OPENED.json"
THRESHOLDS_NAME = "SCOPE_THRESHOLDS_FROZEN.json"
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
_STAGE = re.compile(r"^stage[1-9][a-z0-9_]*$")
_TS = "%Y-%m-%dT%H:%M:%SZ"


class SealedScopeOpeningError(RuntimeError):
    """Raised whenever a sealed-scope opening step must refuse."""


def _dump(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def _checksum_ok(obj: Mapping, what: str) -> str:
    got = obj.get("checksum_sha256")
    body = {k: v for k, v in obj.items() if k != "checksum_sha256"}
    if not got or canonical_json_sha256(body) != got:
        raise SealedScopeOpeningError(f"{what}: checksum does not match its content")
    return got


def _check_stage(stage_id) -> None:
    if not _STAGE.match(str(stage_id)):
        raise SealedScopeOpeningError(f"stage_id {stage_id!r} is not a stage identifier")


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


# --------------------------------------------------------------------------- scoring procedure

def build_scoring_procedure(repo_root, *, stage_id: str, scoring_commit: str, scoring_files: Sequence[str],
                            threshold_method: Mapping, metric_spec: Mapping, event_rule: Mapping,
                            comparisons: Sequence, presentation: Mapping) -> dict:
    """The frozen scoring procedure of one model stage, written before the
    stage's first opening. ``scoring_files`` are repo-relative paths of the
    code that turns saved predictions into the reported scores (their sha256
    is taken from ``repo_root``); ``threshold_method`` names how flood
    thresholds are computed (return periods, fit, floor, code) -- its sha256 is
    what both scopes share, since the per-basin tables differ by scope."""
    root = Path(repo_root)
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


def verify_scoring_procedure(proc: Mapping, *, repo_root=None) -> dict:
    """Checksum, completeness and (with ``repo_root``) that every scoring file
    at this checkout has the recorded sha256 -- so a later launch commit that
    changes only loading code still scores identically, and one that changes
    scoring code refuses."""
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
        if repo_root is not None:
            p = Path(repo_root) / rel
            got = sha256_path(p) if p.is_file() else "missing"
            if got != sha:
                raise SealedScopeOpeningError(f"scoring file {rel} differs from the frozen scoring procedure "
                                              f"(checkout {got}, frozen {sha}); scoring must be identical")
    return dict(proc)


# --------------------------------------------------------------------------- state and scans

def scope_root(stage_root, scope_id: str) -> Path:
    _check_scope(scope_id)
    return Path(stage_root) / scope_id


def opening_state(stage_root, scope_id: str) -> dict:
    """What of one scope's opening exists (names only; no content read)."""
    root = scope_root(stage_root, scope_id)
    failed = sorted(p.name for p in root.glob(f"{FAILED_PREFIX}*")) if root.is_dir() else []
    return {"receipt": (root / RECEIPT_NAME).exists(), "thresholds": (root / THRESHOLDS_NAME).exists(),
            "staging": (root / STAGING_NAME).exists(), "final": (root / FINAL_NAME).exists(),
            "failed_attempts": failed}


def check_not_opened(stage_root, scope_id: str) -> None:
    """Refuse if any trace of an opening of this scope exists in this stage root."""
    state = opening_state(stage_root, scope_id)
    if any(state[k] for k in ("receipt", "thresholds", "staging", "final", "failed_attempts")):
        raise SealedScopeOpeningError(f"scope {scope_id} was already opened (or an attempt exists) under "
                                      f"{stage_root}: {state}; a second opening needs Omri's explicit decision")


def find_existing_openings(scan_root, *, stage_id: Optional[str] = None,
                           scope_id: Optional[str] = None) -> list[str]:
    """Every opening receipt below ``scan_root``, optionally only those of one
    stage and/or scope (an earlier stage's opening does not block a later
    stage's). A receipt whose stage or scope cannot be read counts as a match
    (fail closed). Reads receipts only, never an output."""
    found = []
    for p in sorted(Path(scan_root).rglob(RECEIPT_NAME)):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            got = (rec.get("stage_id"), rec.get("scope_id"))
        except (OSError, ValueError, AttributeError):
            got = (None, None)
        if stage_id is not None and got[0] is not None and got[0] != stage_id:
            continue
        if scope_id is not None and got[1] is not None and got[1] != scope_id:
            continue
        found.append(p.as_posix())
    return found


def stage_receipts(stage_root, *, stage_id: str) -> dict:
    """Receipts of the given stage already present under ``stage_root``, by
    scope. Refuses on an unreadable receipt or one of another stage."""
    out = {}
    for sid in SEALED_SCOPES:
        p = Path(stage_root) / sid / RECEIPT_NAME
        if p.exists():
            rec = _read_json(p, "opening receipt")
            if rec.get("stage_id") != stage_id or rec.get("scope_id") != sid:
                raise SealedScopeOpeningError(f"{p} is for stage {rec.get('stage_id')!r} scope "
                                              f"{rec.get('scope_id')!r}; one stage root holds one stage")
            out[sid] = rec
    return out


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


# --------------------------------------------------------------------------- claim, thresholds, finalise

def claim_scope_opening(stage_root, *, scope_id: str, stage_id: str, approval_path, scope_contract: Mapping,
                        manifest: Mapping, scoring_procedure: Mapping, repo_root, expected_commit: str,
                        packages: Mapping[str, str], override_decision_path=None,
                        job_id: Optional[str] = None, now: Optional[datetime] = None) -> dict:
    """Write one scope's one-time receipt (exclusive create) and its staging
    folder. Call before any sealed value of that scope is read.

    ``packages``: package name -> sha256 identity of every data package read.
    ``repo_root``: the launch checkout (its scoring files must equal the record)."""
    _check_stage(stage_id)
    _check_scope(scope_id)
    root = scope_root(stage_root, scope_id)
    check_not_opened(stage_root, scope_id)
    if scope_contract.get("scope_id") != scope_id:
        raise SealedScopeOpeningError(f"scope {scope_id}: contract is for {scope_contract.get('scope_id')!r}")
    contract_sha = _checksum_ok(scope_contract, f"scope contract {scope_id}")
    manifest_sha = _checksum_ok(manifest, "checkpoint manifest")
    proc = verify_scoring_procedure(scoring_procedure, repo_root=repo_root)
    if proc["stage_id"] != stage_id:
        raise SealedScopeOpeningError(f"scoring procedure is for {proc['stage_id']}, launch is {stage_id}")
    if not packages:
        raise SealedScopeOpeningError("no data package named")
    proc_sha = proc["checksum_sha256"]
    expected = {"stage_id": stage_id, "scope_id": scope_id, "scope_contract_sha256": contract_sha,
                "manifest_sha256": manifest_sha, "scoring_procedure_sha256": proc_sha,
                "expected_commit": expected_commit, "packages": dict(sorted(packages.items()))}
    approval = load_approval(approval_path, expected=expected)

    launch = {"scoring_procedure_sha256": proc_sha, "scoring_commit": proc["scoring_commit"],
              "threshold_method_sha256": proc["threshold_method_sha256"], "manifest_sha256": manifest_sha}
    earlier = stage_receipts(stage_root, stage_id=stage_id)
    diffs = _differences(launch, earlier)
    override = None
    if diffs:
        if override_decision_path is None:
            raise SealedScopeOpeningError(
                f"scope {scope_id} would be scored differently from the earlier opening(s) of {stage_id}: "
                f"{diffs}; scoring must be identical unless a logged decision allows it")
        override = _load_override(override_decision_path, stage_id=stage_id, scope_id=scope_id, diffs=diffs)
    elif override_decision_path is not None:
        raise SealedScopeOpeningError("an override decision file was given but nothing differs; drop it")

    receipt = {
        "what": "one sealed scope opened once for this stage; every later claim of it refuses",
        **expected, **launch,
        "scoring_files": dict(sorted(proc["scoring_files"].items())),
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
        "claimed_at_utc": (now or datetime.now(timezone.utc)).strftime(_TS),
    }
    root.mkdir(parents=True, exist_ok=True)
    _exclusive_write(root / RECEIPT_NAME, receipt, "claim")
    (root / STAGING_NAME).mkdir()
    return receipt


def _claimed(stage_root, scope_id: str) -> tuple[Path, Path]:
    root = scope_root(stage_root, scope_id)
    receipt, staging = root / RECEIPT_NAME, root / STAGING_NAME
    if not receipt.is_file() or not staging.is_dir():
        raise SealedScopeOpeningError(f"no claimed opening of {scope_id} under {stage_root}")
    return receipt, staging


def scope_staging_dir(stage_root, scope_id: str) -> Path:
    """The staging folder of one claimed (not yet finalised) scope opening."""
    return _claimed(stage_root, scope_id)[1]


def freeze_scope_thresholds(stage_root, scope_id: str, *, table_path, now: Optional[datetime] = None) -> dict:
    """Record the scope's per-basin flood-threshold table once, by sha256,
    before any prediction is read: refuses if a prediction file already exists
    in the scope's staging folder. The table is computed by the frozen
    threshold method (development scope: the frozen through-WY2025 table;
    held-out scope: from each basin's own record before WY2026)."""
    receipt_path, staging = _claimed(stage_root, scope_id)
    root = receipt_path.parent
    if (root / THRESHOLDS_NAME).exists():
        raise SealedScopeOpeningError(f"thresholds of {scope_id} are already frozen; they are frozen once")
    early = sorted(p.as_posix() for p in staging.rglob(PREDICTION_FILE_NAME))
    if early:
        raise SealedScopeOpeningError(f"prediction files exist before the thresholds were frozen: {early[:3]}")
    table = Path(table_path)
    if not table.is_file():
        raise SealedScopeOpeningError(f"threshold table {table} not found")
    receipt = _read_json(receipt_path, "opening receipt")
    record = {"scope_id": scope_id, "stage_id": receipt["stage_id"], "table_path": table.as_posix(),
              "table_sha256": sha256_path(table), "receipt_sha256": sha256_path(receipt_path),
              "threshold_method_sha256": receipt["threshold_method_sha256"],
              "frozen_at_utc": (now or datetime.now(timezone.utc)).strftime(_TS)}
    _exclusive_write(root / THRESHOLDS_NAME, record, "threshold freeze")
    return record


def finalise_scope_opening(stage_root, scope_id: str, *, outputs: Mapping[str, str]) -> Path:
    """``outputs``: {path relative to the scope's staging folder: sha256}.
    Needs the frozen threshold record (whose table must be unchanged). Writes
    the outputs manifest with the receipt's and threshold record's sha256,
    then renames staging to final."""
    receipt, staging = _claimed(stage_root, scope_id)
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
    for rel, sha in outputs.items():
        p = staging / rel
        got = sha256_path(p) if p.is_file() else "missing"
        if got != sha:
            raise SealedScopeOpeningError(f"{scope_id} output {rel}: sha256 {got}, recorded {sha}")
    record = {"scope_id": scope_id, "receipt_sha256": sha256_path(receipt),
              "thresholds_sha256": sha256_path(thresholds), "outputs_sha256": dict(sorted(outputs.items()))}
    target = staging / OUTPUTS_MANIFEST_NAME
    if target.exists():
        raise SealedScopeOpeningError(f"{target} exists")
    target.write_bytes(_dump(record))
    os.replace(staging, final)
    return final


def scope_report(stage_root, scope_id: str) -> dict:
    """The finalised output folder of one scope: its own report, never pooled
    with another scope's."""
    final = scope_root(stage_root, scope_id) / FINAL_NAME
    rec = _read_json(final / OUTPUTS_MANIFEST_NAME, "outputs manifest")
    return {"scope_id": scope_id, "folder": final.as_posix(), "files": sorted(rec["outputs_sha256"])}
