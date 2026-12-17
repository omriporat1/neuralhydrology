"""Step-runner of one sealed-scope opening (W5 of DESIGN_WY2026.md, part B9).

One scope per opening; the steps run in this order, each refusing unless the
one before it is done:

1. :func:`step_claim` (CPU job): refuse a finalised scope or a pending re-score
   (re-check point a); for the held-out scope, refuse unless every held-out
   basin has an area and a slope value (or an approved gap list names it),
   and check the held-out threshold table the way the held-out event freeze
   will read it (:func:`check_holdout_threshold_table`);
   hash every package file a slot reads against its package manifest (the
   receipt records each file's sha256, D16); claim
   (``sealed_scope_opening.claim_scope_opening``, the one-time receipt);
   freeze the threshold table; materialise every run folder of the scope's
   evaluation slots inside the claimed staging folder. Returns the ledger
   line, which is added locally with ``append_ledger_entry`` and committed.
2. :func:`step_cycle` (one GPU array task per cycle): HEAD is the claim
   commit plus the ledger commit (:func:`check_head_is_claim_plus_ledger`);
   the claim finished (:func:`check_claim_complete`); then a first pass checks
   every slot's run folders of the cycle (re-check point b: the config NH
   loads is ``<run_dir>/config.yml`` and names that same folder as its
   run_dir) and a second pass evaluates the listed epochs on NH's ``test``
   period and checks the loader's sealing receipts; then
   ``verify_scope_for_scoring`` (the scoring record) and the hour-based scores
   of :mod:`sealed_opening_hour_scores`.
3. :func:`step_finalise` (CPU job after the array): HEAD is the claim commit
   plus the ledger commit; every cycle scored per slot; verify again; the per-slot comparison
   (``wy_rotation_assessment.compare_assessment``) with one S-variance
   cut-off per slot and year, recorded in a sidecar (review O1);
   hash every staging file; ``finalise_scope_opening`` (staging -> opening/).
4. :func:`run_event_scores_step` (separate CPU jobs per slot, after finalise):
   checks the scope is finalised and no re-score is pending, then runs one of
   the slot's two sub-steps in :mod:`sealed_event_scores` (Omri 2026-12-08,
   sealed event-score choices 1-6): ``freeze`` (frozen floods and observed
   counts, then the pause for Omri's acknowledgement, choice 6) or ``score``
   (the five cycles, the comparison and the move into place). Both call
   ``verify_scope_for_scoring`` first.

Nothing here reads an observation or prediction except through the sealed
readers the hour-based scorer uses; NH's evaluation reads the opened test
period through the loader's opening mode.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import yaml

from . import nh_raw_space_evaluation as nre
from . import sealed_opening_finalise_amendment as fa
from . import sealed_opening_hour_scores as hs
from . import sealed_scope_opening as sealed
from . import wy2026_opening as w
from . import wy_rotation_assessment as wa
from . import wy_rotation_runs as rot
from . import wy_rotation_scoring as sc
from .atomic_shard_store import sha256_path
from .nh_seed_evaluation import period_results_path

RUNNER_VERSION = "sealed_opening_runner_v001"
PACKAGE_MANIFEST_REL = Path("manifests") / "package_manifest.json"
PERIOD = w.OPENING_NH_PERIOD
CYCLES = tuple(range(1, sc.N_CYCLES + 1))
ENTRY_CYCLE = "src.baseline.sealed_opening_runner.step_cycle"
ENTRY_FINALISE = "src.baseline.sealed_opening_runner.step_finalise"


class SealedOpeningRunnerError(RuntimeError):
    """A refused step of a sealed-scope opening."""


# ----------------------------------------------------------------------------- scope facts

def scope_slots(scope_id: str) -> list[str]:
    """The evaluation slots of one scope, in a fixed order."""
    slots = [s for s, spec in w.EVALUATION_SLOTS.items() if spec["scope_id"] == scope_id]
    if not slots:
        raise SealedOpeningRunnerError(f"no evaluation slot belongs to scope {scope_id!r}")
    return sorted(slots)


def threshold_source(scope_id: str) -> str:
    """How the scope's per-basin flood thresholds are obtained (decision draft
    D4). The development scope uses the frozen through-WY2025 table, given as
    a file. The held-out scope's table is built from each basin's own record
    through WY2025 (DESIGN B-Q2) by the frozen threshold build
    (``scripts/build_flood_thresholds.py``, then ``apply-floor``) in a
    separate job before the claim; the claim takes that table pinned by
    sha256, checks it (:func:`check_holdout_threshold_table`) and freezes it
    in the scope's folder before any prediction is read."""
    if scope_id == w.SCOPE_ID:
        return "frozen_table"
    if scope_id == w.HOLDOUT_SCOPE_ID:
        return "built_table"
    raise SealedOpeningRunnerError(f"unknown scope {scope_id!r}")


def check_no_rescore_path_needed(stage_id: str, scope_id: str) -> None:
    """Re-check point (a), decision draft D1: refuse a finalised scope and a
    scope with a pending re-score marker. The loader and the hour-based
    scorer refuse a finalised opening, so re-scoring one needs an approved,
    built override path (a new stage id, or a step that reopens a copy);
    none is built."""
    root = sealed.scope_root(stage_id, scope_id)
    if (root / sealed.FINAL_NAME).exists():
        raise SealedOpeningRunnerError(f"scope {scope_id} of {stage_id} is finalised; a re-score of a finalised "
                                       "opening needs an approved override path, which is not built")
    if (root / sealed.RESCORE_NAME).exists():
        raise SealedOpeningRunnerError(f"scope {scope_id} of {stage_id} has a pending re-score marker "
                                       f"({sealed.RESCORE_NAME}); the re-score path is not built")


def _load_json(path, what: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SealedOpeningRunnerError(f"cannot read {what} {path}: {exc}") from exc


def load_manifest(path) -> dict:
    return w.verify_checkpoint_manifest(_load_json(path, "checkpoint manifest"))


def load_scoring_procedure(path) -> dict:
    return sealed.verify_scoring_procedure(_load_json(path, "scoring procedure"), check_files=True)


def _check_launch(stage_id: str, scope_id: str, manifest: Mapping, procedure: Mapping) -> dict:
    """The receipt of the claimed scope; the manifest and procedure must be its own."""
    receipt = sealed.claimed_receipt(stage_id, scope_id)
    if receipt.get("manifest_sha256") != manifest["checksum_sha256"]:
        raise SealedOpeningRunnerError(f"checkpoint manifest {manifest['checksum_sha256']} is not the one the "
                                       f"receipt names ({receipt.get('manifest_sha256')})")
    if receipt.get("scoring_procedure_sha256") != procedure["checksum_sha256"]:
        raise SealedOpeningRunnerError(f"scoring procedure {procedure['checksum_sha256']} is not the one the "
                                       f"receipt names ({receipt.get('scoring_procedure_sha256')})")
    return receipt


def check_head_is_claim_plus_ledger(receipt: Mapping, amendment: Optional[Mapping] = None) -> dict:
    """Review 2026-12-08, must-fix M1: the code that evaluates and scores is
    the code the claim ran on. Refuses unless the only file changed from the
    receipt's ``expected_commit`` (HEAD at the claim) to HEAD is the ledger
    (``docs/sealed_openings_ledger.tsv``), or nothing changed, and the ledger
    at HEAD holds this receipt's line. Repository-wide (the NH library lives
    at the repository root, outside this project). Any other commit between
    the claim and the ledger commit refuses, even one that touches only
    documents (decision draft D17). Uncommitted edits are the scoring
    record's check (``verify_scope_for_scoring``).

    ``amendment``: an approved amendment record already checked by
    ``sealed_opening_finalise_amendment.verify_amendment`` (decision log
    2026-12-15, choice C1; finalise only). HEAD may then differ from the claim
    commit in the ledger plus exactly the listed files, HEAD must equal the
    record's fix commit apart from the ledger, and the claim commit -> fix
    commit -> HEAD must be in history."""
    claimed = str(receipt.get("expected_commit") or "")
    if not claimed:
        raise SealedOpeningRunnerError("the receipt names no claim commit (expected_commit)")
    head = sealed._git("rev-parse", "HEAD").strip()
    ledger = sealed._git("rev-parse", "--show-prefix").strip() + sealed.LEDGER_REL
    changed = sorted({ln.strip() for ln in sealed._git("diff", "--name-only", "--no-renames", claimed, head)
                      .splitlines() if ln.strip()})
    other = [f for f in changed if f != ledger]
    if amendment is not None:
        try:
            fa.check_amendment_commits(amendment, claimed=claimed, head=head, changed=changed, ledger=ledger)
        except fa.SealedOpeningAmendmentError as exc:
            raise SealedOpeningRunnerError(f"amendment record: {exc}") from exc
    elif other:
        raise SealedOpeningRunnerError(f"HEAD {head[:12]} differs from the claim commit {claimed[:12]} in "
                                       f"{len(other)} file(s) other than the ledger, e.g. {other[:5]}; a claimed "
                                       "scope is evaluated and scored on the claim's code plus the ledger commit only")
    try:
        text = sealed._git("show", f"{head}:{ledger}")
    except sealed.SealedScopeOpeningError as exc:
        raise SealedOpeningRunnerError(f"no ledger {ledger} at HEAD {head[:12]}: {exc}") from exc
    line = sealed.ledger_line(receipt)
    if line not in text.splitlines():
        raise SealedOpeningRunnerError(f"the ledger at HEAD {head[:12]} does not hold this receipt's line; commit "
                                       "the line the claim printed before evaluating")
    return {"claim_commit": claimed, "head": head, "changed": changed,
            "amended_files": sorted(amendment["files"]) if amendment is not None else []}


def check_claim_complete(stage_id: str, scope_id: str, manifest: Mapping) -> dict:
    """Review 2026-12-08, must-fix M2: the claim step finished before anything
    is evaluated. Refuses unless the thresholds are frozen and name this
    receipt (the frozen table unchanged) and every run folder of every slot,
    all cycles, holds the ``config.yml`` the claim wrote (sha256 in its
    run-folder manifest). Writes nothing, so a refusal leaves no scoring
    record (decision draft D18: this check stands in for a "claim complete"
    marker file)."""
    receipt_path, _ = sealed._receipt(stage_id, scope_id)
    root = receipt_path.parent
    tpath = root / sealed.THRESHOLDS_NAME
    if not tpath.is_file():
        raise SealedOpeningRunnerError(f"scope {scope_id}: the thresholds were never frozen; the claim step did "
                                       "not finish")
    trec = _load_json(tpath, "threshold record")
    if trec.get("receipt_sha256") != sha256_path(receipt_path):
        raise SealedOpeningRunnerError(f"scope {scope_id}: the threshold record names another receipt")
    try:
        sealed._check_frozen_table(root, trec)
    except sealed.SealedScopeOpeningError as exc:
        raise SealedOpeningRunnerError(str(exc)) from exc
    staging = sealed.scope_staging_dir(stage_id, scope_id)
    problems = []
    runs = w.runs_from_manifest(manifest)
    for slot in scope_slots(scope_id):
        for r in runs:
            d = staging / w.SLOT_DIRS[slot] / "runs" / w.run_folder_name(r)
            cfg, fm = d / "config.yml", d / w.RUN_FOLDER_MANIFEST_NAME
            if not (cfg.is_file() and fm.is_file()):
                problems.append(f"{slot}/{d.name}: {'no config.yml' if not cfg.is_file() else 'no folder manifest'}")
            elif _load_json(fm, "run-folder manifest").get("config_sha256") != sha256_path(cfg):
                problems.append(f"{slot}/{d.name}: config.yml is not the one the claim wrote")
    if problems:
        raise SealedOpeningRunnerError(f"scope {scope_id}: the claim step did not finish: {len(problems)} run "
                                       f"folder problem(s), e.g. {problems[:5]}")
    return {"thresholds_sha256": sha256_path(tpath), "n_run_folders": len(runs) * len(scope_slots(scope_id))}


def _population_ids(contract: Mapping, project_root: Path) -> list[str]:
    pop = contract["basin_population"]
    ids = w._basin_list(Path(project_root) / pop["path"])
    if len(ids) != pop["count"] or sealed._membership_sha256(ids) != pop["membership_sha256"]:
        raise SealedOpeningRunnerError(f"basin list {pop['path']} is not the contract's population")
    return ids


# ----------------------------------------------------------------------------- step 1: claim

def package_file_identities(packages: Mapping[str, Mapping[str, str]], slot_packages: Mapping[str, str],
                            slot_basins: Mapping[str, Sequence[str]]) -> dict:
    """Before the claim (decision draft D16; Omri 2026-12-08, sealed event-score
    design choice 1): the sha256 of every package file a slot reads, so the
    receipt records them and any later reader checks a file against it.

    A package's identity is the sha256 of its ``manifests/package_manifest.json``.
    Every package named must be read by a slot. For each basin of each slot
    reading it: one NetCDF under ``time_series/``, listed once in the manifest's
    ``per_basin_time_series`` with the same relative path, and its sha256 equal
    to the manifest's; and the package's gap-hour file
    (:func:`_gap_file_identity`). Bytes are hashed, no value is read. Returns
    {name: {"manifest_sha256", "files": {basin: {"relative_path", "sha256"}},
    "package_level_files": {relative_path: sha256}}}."""
    unread = sorted(set(packages) - set(slot_packages.values()))
    if unread:
        raise SealedOpeningRunnerError(f"packages {unread} are named but no slot reads them")
    out = {}
    for name in sorted(packages):
        folder = Path(packages[name]["dir"])
        mpath = folder / PACKAGE_MANIFEST_REL
        if not mpath.is_file():
            raise SealedOpeningRunnerError(f"package {name}: no package manifest at {mpath}")
        msha = sha256_path(mpath)
        if msha != packages[name]["sha256"]:
            raise SealedOpeningRunnerError(f"package {name}: its manifest sha256 is {msha}, the approval names "
                                           f"{packages[name]['sha256']}")
        listed: dict = {}
        for entry in _load_json(mpath, f"package {name} manifest").get("per_basin_time_series") or []:
            basin = str(entry.get("basin_id"))
            if basin in listed:
                raise SealedOpeningRunnerError(f"package {name}: basin {basin} is listed twice in its manifest")
            listed[basin] = entry
        basins = sorted({b for slot, n in slot_packages.items() if n == name for b in slot_basins[slot]})
        files, problems = {}, []
        for basin in basins:
            entry = listed.get(basin)
            try:
                path = rot.package_series_path(folder, basin)
            except rot.WyRotationRunsError as exc:
                problems.append(str(exc))
                continue
            if entry is None or path is None:
                problems.append(f"{basin}: {'no NetCDF' if path is None else 'not in the package manifest'}")
                continue
            rel = path.relative_to(folder).as_posix()
            if entry.get("relative_path") != rel:
                problems.append(f"{basin}: manifest lists {entry.get('relative_path')!r}, the file is {rel}")
                continue
            sha = sha256_path(path)
            if sha != entry.get("sha256"):
                problems.append(f"{basin}: {rel} sha256 differs from the package manifest")
                continue
            files[basin] = {"relative_path": rel, "sha256": sha}
        if problems:
            raise SealedOpeningRunnerError(f"package {name}: {len(problems)} file problem(s), e.g. {problems[:5]}")
        out[name] = {"manifest_sha256": msha, "files": files,
                     "package_level_files": _gap_file_identity(name, folder, mpath)}
    return out


def _gap_file_identity(name: str, folder: Path, mpath: Path) -> dict[str, str]:
    """Review 2026-12-08, item O2: the event scores read the package's gap-hour
    file (``masks/gap_timestamps.json``) too, so its sha256 goes into the
    receipt beside the per-basin files. It must be the one the package
    manifest's ``gap_timestamp_artifact`` names, at that path with that
    sha256. (The static attributes file is not added: the event scores read
    it pinned by its own sha256, not from the package; decision draft D19.)"""
    art = _load_json(mpath, f"package {name} manifest").get("gap_timestamp_artifact")
    if not isinstance(art, Mapping) or art.get("relative_path") != sc.GAP_TIMESTAMPS_RELATIVE:
        raise SealedOpeningRunnerError(f"package {name}: its manifest names no gap-hour file "
                                       f"{sc.GAP_TIMESTAMPS_RELATIVE} (gap_timestamp_artifact)")
    path = folder / sc.GAP_TIMESTAMPS_RELATIVE
    if not path.is_file():
        raise SealedOpeningRunnerError(f"package {name}: no gap-hour file at {path}")
    sha = sha256_path(path)
    if sha != art.get("sha256"):
        raise SealedOpeningRunnerError(f"package {name}: {sc.GAP_TIMESTAMPS_RELATIVE} sha256 differs from the "
                                       "package manifest")
    return {sc.GAP_TIMESTAMPS_RELATIVE: sha}


ATTRIBUTE_ID_COLUMNS = ("STAID", "gauge_id")
GAP_LIST_FORMAT = "flashnh_holdout_attribute_gap_list_v1"
GAP_LIST_DRAFT_SUFFIX = ".attribute_gap_list_draft.json"


def holdout_gap_list_draft_path(stage_id: str, scope_id: str) -> Path:
    """Where a refused held-out coverage check writes its gap list draft: beside the scope's fixed folder in the
    stage folder, never inside it (nothing of the scope exists before the claim)."""
    return sealed.stage_root(stage_id) / f"{scope_id}{GAP_LIST_DRAFT_SUFFIX}"


def _attribute_values(path, *, sha256: str, column: str, what: str) -> dict[str, str]:
    """{basin id: text value} of one column of a CSV pinned by sha256 (id column ``STAID`` or ``gauge_id``,
    as the event freeze reads it). Reads the whole file: the caller keeps only the ids it asks about."""
    path = Path(path)
    if not sha256 or sha256_path(path) != str(sha256).lower():
        raise SealedOpeningRunnerError(f"{what} file {path}: sha256 differs from the pinned {sha256!r}")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        ids = [c for c in ATTRIBUTE_ID_COLUMNS if c in header]
        if len(ids) != 1 or column not in header:
            raise SealedOpeningRunnerError(f"{what} file {path} needs exactly one id column of "
                                           f"{ATTRIBUTE_ID_COLUMNS} and a column {column!r}")
        out: dict[str, str] = {}
        for row in reader:
            b = str(row[ids[0]]).strip()
            if b in out:
                raise SealedOpeningRunnerError(f"{what} file {path} has a duplicate row for {b}")
            out[b] = row[column]
    return out


def _has_value(text) -> bool:
    try:
        return math.isfinite(float(text))
    except (TypeError, ValueError):
        return False


def check_holdout_table_rows(path, sha256: str, basin_ids: Sequence[str], columns: Sequence[str]) -> None:
    """The pinned held-out basin information table (Omri 2026-12-13, "Separate held-out table"): its sha256 is
    the pin, it has every column the held-out freeze reads (``columns``, the first being the id column) and
    one row per held-out basin, no other row. A basin without a value keeps its row with the value empty:
    the coverage check then names it."""
    path = Path(path)
    if not sha256 or not path.is_file() or sha256_path(path) != str(sha256).lower():
        raise SealedOpeningRunnerError(f"held-out basin information table {path}: missing, or its sha256 differs "
                                       f"from the pinned {sha256!r}")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        absent = [c for c in columns if c not in (reader.fieldnames or [])]
        if absent:
            raise SealedOpeningRunnerError(f"held-out basin information table {path} lacks the column(s) {absent} "
                                           f"(needs {list(columns)})")
        rows = [str(r[columns[0]]).strip() for r in reader]
    ids = {str(b).strip() for b in basin_ids}
    dup = sorted({b for b in rows if rows.count(b) > 1})
    if dup or set(rows) != ids:
        raise SealedOpeningRunnerError(
            f"held-out basin information table {path} must have one row per held-out basin and no other: "
            f"repeated {dup}, missing {sorted(ids - set(rows))}, not held-out {sorted(set(rows) - ids)}")


def check_holdout_table_freeze_values(path, basin_ids: Sequence[str], *, id_column: str, area_column: str,
                                      snow_column: str) -> None:
    """After the coverage check, the values the held-out freeze cannot do without (review round 2, S2): a
    positive finite area and a finite snow fraction for every held-out basin. The freeze's threshold table
    needs both for every basin, so a gap list cannot excuse them: once the claim pins the table, it cannot
    be corrected. (A missing slope stays excusable: the freeze puts that basin in no slope bin.)"""
    ids = {str(b).strip() for b in basin_ids}
    bad_area, bad_snow = [], []
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            b = str(r[id_column]).strip()
            if b not in ids:
                continue
            if not (_has_value(r.get(area_column)) and float(r[area_column]) > 0):
                bad_area.append(b)
            if not _has_value(r.get(snow_column)):
                bad_snow.append(b)
    if bad_area or bad_snow:
        raise SealedOpeningRunnerError(
            f"held-out basin information table {path}: the held-out freeze needs a positive {area_column} and a "
            f"finite {snow_column} for every basin, and a gap list cannot excuse them; no positive "
            f"{area_column}: {sorted(bad_area)}; no finite {snow_column}: {sorted(bad_snow)}")


def check_holdout_attribute_coverage(basin_ids: Sequence[str], *, area_file, area_sha256: str,
                                     area_column: str, slope_file, slope_sha256: str, slope_column: str,
                                     gap_list=None, gap_list_sha256: Optional[str] = None,
                                     gap_list_out=None) -> dict[str, Any]:
    """Before a held-out slot can be claimed (Omri 2026-12-13): every held-out basin needs a finite area value
    and a finite slope value in the basin attribute files the held-out freeze uses, each pinned by sha256.
    Otherwise it refuses and names the basins without one, unless an Omri-approved gap list is given, pinned by
    sha256: a JSON file ``{"format": GAP_LIST_FORMAT, "basin_ids": [...], "omri_words": ..., "date": ...}``
    that names every basin without a value (it may not name a basin outside ``basin_ids``). Returns the record
    that the claim keeps in its receipt and result: the files and their sha256, the basins without a value and
    the gap list's sha256. On a refusal with ``gap_list_out`` given, the gap list is written there as a draft
    (every basin without a value, ``omri_words`` and ``date`` empty) for Omri to read, fill in and pin."""
    ids = sorted({str(b).strip() for b in basin_ids})
    if not ids:
        raise SealedOpeningRunnerError("the held-out attribute check needs the held-out basin ids")
    area = _attribute_values(area_file, sha256=area_sha256, column=area_column, what="area")
    slope = _attribute_values(slope_file, sha256=slope_sha256, column=slope_column, what="slope")
    missing = {"area": [b for b in ids if not _has_value(area.get(b))],
               "slope": [b for b in ids if not _has_value(slope.get(b))]}
    uncovered = sorted(set(missing["area"]) | set(missing["slope"]))
    gaps: list[str] = []
    if (gap_list is None) != (gap_list_sha256 is None):
        raise SealedOpeningRunnerError("the gap list and its sha256 go together: give both or neither")
    if gap_list is not None:
        if sha256_path(Path(gap_list)) != str(gap_list_sha256).lower():
            raise SealedOpeningRunnerError(f"gap list {gap_list}: sha256 differs from the pinned {gap_list_sha256!r}")
        g = json.loads(Path(gap_list).read_text(encoding="utf-8"))
        if (not isinstance(g, dict) or g.get("format") != GAP_LIST_FORMAT or not isinstance(g.get("basin_ids"), list)
                or not str(g.get("omri_words") or "").strip() or not str(g.get("date") or "").strip()):
            raise SealedOpeningRunnerError(f"gap list {gap_list} needs format {GAP_LIST_FORMAT!r}, basin_ids, "
                                           "omri_words and date")
        gaps = sorted({str(b).strip() for b in g["basin_ids"]})
        outside = sorted(set(gaps) - set(ids))
        if outside:
            raise SealedOpeningRunnerError(f"gap list {gap_list} names basin(s) outside the held-out list: {outside}")
    not_approved = sorted(set(uncovered) - set(gaps))
    if not_approved:
        detail = "; ".join(f"no {a} value: {[b for b in m if b in not_approved]}" for a, m in missing.items()
                           if any(b in not_approved for b in m))
        written = ""
        if gap_list_out is not None:
            out = Path(gap_list_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            draft = {"format": GAP_LIST_FORMAT, "basin_ids": uncovered, "missing": missing,
                     "area": {"path": Path(area_file).as_posix(), "sha256": str(area_sha256).lower()},
                     "slope": {"path": Path(slope_file).as_posix(), "sha256": str(slope_sha256).lower()},
                     "omri_words": "", "date": "",
                     "what": "draft: Omri's words and the date make it an approved gap list; then pin its sha256"}
            out.write_text(json.dumps(draft, indent=1) + "\n", encoding="utf-8")
            written = f"; gap list draft written to {out.as_posix()}"
        raise SealedOpeningRunnerError(
            f"{len(not_approved)} held-out basin(s) lack an attribute value the held-out freeze needs ({detail}); "
            f"the held-out slot is not claimed without an Omri-approved gap list naming them{written}")
    return {"area": {"path": Path(area_file).as_posix(), "sha256": str(area_sha256).lower(), "column": area_column},
            "slope": {"path": Path(slope_file).as_posix(), "sha256": str(slope_sha256).lower(),
                      "column": slope_column},
            "n_basins": len(ids), "missing": missing,
            "gap_list_sha256": None if gap_list is None else str(gap_list_sha256).lower()}


def check_holdout_threshold_table(path, sha256: str, basin_ids: Sequence[str], *, holdout_table,
                                  holdout_table_sha256: str, dev_freeze_dir,
                                  dev_freeze_manifest_sha256: str,
                                  accept_lift_share: Optional[float] = None) -> dict[str, Any]:
    """Before the held-out claim: the held-out threshold table, pinned by ``sha256``, read exactly as the
    held-out event freeze will read it (``wy_rotation_event_scores.load_thresholds``), so a table that freeze
    would refuse stops the claim instead of the freeze after the opening (the claim freezes the table once).

    The table must be the final floored tiered table (``flood_thresholds_final.csv``); its floor must be the
    development freeze's ``floor_mm_h`` (the freeze manifest in ``dev_freeze_dir``, pinned by
    ``dev_freeze_manifest_sha256``); it has one row per held-out basin (``basin_ids``) and no other; its area
    and HUC02 must match the pinned held-out basin information table (``holdout_table``, the freeze's
    basin_meta), and every HUC02 must have a macro region in the development freeze's selection policy.

    The q2-lifted share (rule A4) is judged here too (Omri 2026-12-17, held-out question 3), before any model
    runs: above the 3 % limit the table is refused unless ``accept_lift_share`` is that share as Omri accepted
    it in writing (the reader's own check: equal to 4 decimals); an acceptance given for a share that is not
    above the limit is refused as well. The held-out event freeze still judges it with his acceptance record.
    Writes nothing. The returned record holds counts and sha256 only (no basin id, no threshold value); a
    refusal passes on the reader's own message, which may name basins and, for a row not floored as the reader
    would floor it, its values. A malformed input (an unreadable or non-UTF-8 file, a missing manifest key, a
    column that is not what the reader expects) is refused with this function's error, not a raw traceback
    (review 2026-12-16, NIT 2)."""
    import pandas as pd

    from . import sealed_event_scores as se
    from . import wy_rotation_event_scores as ev
    from .compact_selection import SelectionError, build_macro_region_map, load_selection_policy

    path = Path(path)
    if not sha256 or not path.is_file() or sha256_path(path) != str(sha256).lower():
        raise SealedOpeningRunnerError(f"held-out threshold table {path}: missing, or its sha256 differs from the "
                                       f"pinned {sha256!r}")
    # defensive: check_dev_freeze_for_claim has already checked this manifest and its policy; read again here
    # so this function does not depend on being called after it
    mpath = Path(dev_freeze_dir) / ev.FROZEN_MANIFEST
    if not mpath.is_file() or sha256_path(mpath) != dev_freeze_manifest_sha256:
        raise SealedOpeningRunnerError(f"development freeze manifest {mpath} is missing or is not the checked one "
                                       f"({dev_freeze_manifest_sha256})")
    dm = _load_json(mpath, "development freeze manifest")
    try:
        floor = float(dm["constants"]["floor_mm_h"])
        pol = dm["inputs"]["selection_policy"]
        policy = se._resolve(pol["path"], sealed.project_root())  # as the event freeze resolves it
        pol_sha = pol["sha256"]
    except (KeyError, TypeError, ValueError) as exc:
        raise SealedOpeningRunnerError(f"development freeze manifest {mpath}: no usable floor_mm_h or "
                                       f"selection_policy ({exc!r})") from exc
    if not policy.is_file() or sha256_path(policy) != pol_sha:
        raise SealedOpeningRunnerError(f"selection policy {policy} differs from the development freeze's")
    if accept_lift_share is not None and (isinstance(accept_lift_share, bool)
                                          or not isinstance(accept_lift_share, (int, float))):
        raise SealedOpeningRunnerError(f"the accepted lift share must be a number, not {accept_lift_share!r}")
    population = [str(b).strip() for b in basin_ids]
    try:
        fmt = ev.threshold_table_format(pd.read_csv(path, nrows=0).columns)
        if fmt != ev.THRESHOLD_FORMAT_FINAL:
            raise SealedOpeningRunnerError(f"held-out threshold table {path} is in the {fmt!r} form; the held-out "
                                           f"scope takes the final floored tiered table ({ev.THRESHOLD_FORMAT_FINAL})")
        region_map = build_macro_region_map(load_selection_policy(policy))
        # the share first, for a plain refusal above the limit (rule A4); a malformed column is refused by the
        # reader below
        thr = pd.read_csv(path, dtype={"STAID": str, "HUC02": str}, float_precision="round_trip")
        share, n_has, n_lift = None, None, None
        if thr["has_threshold"].dtype == bool and thr["q2_lifted"].dtype == bool:
            n_has = int(thr["has_threshold"].sum())
            n_lift = int((thr["has_threshold"] & thr["q2_lifted"]).sum())
            share = (n_lift / n_has) if n_has else None
        if share is not None and share > ev.LIFT_SHARE_LIMIT and accept_lift_share is None:
            raise SealedOpeningRunnerError(
                f"held-out threshold table {path}: {n_lift} of {n_has} held-out basins with a threshold "
                f"({share:.2%}, share {share:.4f}) have their 2-year threshold lifted to the floor, above the "
                f"{ev.LIFT_SHARE_LIMIT:.0%} limit (rule A4); the held-out claim refuses unless Omri's written "
                f"acceptance of this share is given (--holdout-accept-lift-share {share:.4f}); nothing is claimed")
        # the frozen reader checks the acceptance (equal to the share to 4 decimals) and every other rule
        loaded = ev.load_thresholds(path, expected_sha256=str(sha256).lower(), floor_mm_h=floor,
                                    basin_meta=holdout_table, basin_meta_sha256=str(holdout_table_sha256).lower(),
                                    population=population, region_map=region_map,
                                    accept_lift_share=accept_lift_share)
    except (ev.WyRotationEventScoreError, SelectionError, pd.errors.ParserError, pd.errors.EmptyDataError,
            KeyError, ValueError, TypeError, UnicodeDecodeError, OSError) as exc:
        what = "" if isinstance(exc, (ev.WyRotationEventScoreError, SelectionError)) else f"{type(exc).__name__}: "
        raise SealedOpeningRunnerError(f"held-out threshold table {path}: the held-out event freeze would refuse "
                                       f"it: {what}{exc}") from exc
    lift = loaded["lift_check"]
    if accept_lift_share is not None and not lift["above_limit"]:
        raise SealedOpeningRunnerError(
            f"held-out threshold table {path}: an accepted lift share ({accept_lift_share!r}) was given, but the "
            f"table's q2-lifted share {lift['share']} is not above the {ev.LIFT_SHARE_LIMIT:.0%} limit; rule A4 "
            "needs no acceptance here, so this may be another table than the one accepted; nothing is claimed")
    return {"path": path.as_posix(), "sha256": str(sha256).lower(), "format": fmt,
            "floor_mm_h": floor, "n_rows": len(thr), "n_population": len(population),
            "holdout_table_sha256": str(holdout_table_sha256).lower(),
            "selection_policy_sha256": pol_sha,
            "q2_lift_share": {"n_with_threshold": lift["n_with_threshold"], "n_q2_lifted": lift["n_q2_lifted"],
                              "share": lift["share"], "limit": ev.LIFT_SHARE_LIMIT,
                              "above_limit": lift["above_limit"], "accepted_share": lift["accepted_share"],
                              "accepted": lift["accepted"],
                              "judged_by": "the claim (rule A4, Omri 2026-12-17 held-out question 3) and again "
                                           "the held-out event freeze, with Omri's acceptance record"}}


def _holdout_scope_population(holdout_basin_file, project_root: Path) -> tuple[dict, dict, list[str]]:
    """The WY2026 dates contract (of every slot's run folders), the held-out scope contract and its population;
    ``holdout_basin_file`` must hold exactly that population, without repeats."""
    from . import spatial_holdout_opening as sho

    contract = w.verify_opening_contract(w.build_opening_contract())
    scope_contract = sho.build_holdout_scope_contract(project_root)
    if scope_contract.get("wy2026_opening_contract_sha256") != contract["checksum_sha256"]:
        raise SealedOpeningRunnerError(f"scope {w.HOLDOUT_SCOPE_ID}: its contract's WY2026 dates contract "
                                       f"{scope_contract.get('wy2026_opening_contract_sha256')} is not the one "
                                       f"the run folders use ({contract['checksum_sha256']})")
    population = _population_ids(scope_contract, project_root)
    try:
        given = w._basin_list(Path(holdout_basin_file))
    except (w.Wy2026OpeningError, UnicodeDecodeError) as exc:
        raise SealedOpeningRunnerError(f"held-out basin file {holdout_basin_file}: cannot be read: {exc}") from exc
    if len(given) != len(set(given)) or sealed._membership_sha256(given) != sealed._membership_sha256(population):
        raise SealedOpeningRunnerError(f"held-out basin file {holdout_basin_file} does not hold exactly the "
                                       f"{len(population)} held-out basins of the scope contract")
    return contract, scope_contract, list(population)


def step_claim(*, stage_id: str, scope_id: str, approval_path, manifest: Mapping, scoring_procedure: Mapping,
               packages: Mapping[str, Mapping[str, str]], slot_packages: Mapping[str, str], threshold_table,
               dev_freeze_dir, holdout_basin_file=None, holdout_table=None,
               holdout_table_sha256: Optional[str] = None, holdout_gap_list=None,
               holdout_gap_list_sha256: Optional[str] = None, holdout_gap_list_out=None,
               holdout_threshold_table=None, holdout_threshold_table_sha256: Optional[str] = None,
               holdout_accept_lift_share: Optional[float] = None,
               job_id: Optional[str] = None, project_root=None) -> dict:
    """Claim, freeze the thresholds, materialise every run folder.

    ``packages``: {name: {"dir": folder, "sha256": identity}} of every data
    package read, the identity being the sha256 of its package manifest;
    ``slot_packages``: {slot: package name} for each slot of the scope.
    Every file a slot reads is hashed before the claim
    (:func:`package_file_identities`) and the receipt records each sha256.
    The scoring procedure must pin the development freeze
    (``event_rule[sealed.DEV_FREEZE_PIN_KEY]``, Omri 2026-12-13); the receipt
    records the procedure's sha256, so the pin is part of the claim. The claim
    checks that pin fully against the freeze in ``dev_freeze_dir`` before
    anything is written (round 2 item 1,
    ``sealed_event_scores.check_dev_freeze_for_claim``); for the development
    scope the threshold table must be that freeze's table.
    For the held-out scope the pinned held-out basin information table
    (``holdout_table`` and ``holdout_table_sha256``, Omri 2026-12-13
    "Separate held-out table") is required: :func:`check_holdout_table_rows`
    and :func:`check_holdout_attribute_coverage` (area ``DRAIN_SQKM`` and slope
    ``SLOPE_PCT`` of that one table, optionally an approved gap list pinned by
    sha256) run before anything else of the scope is read. The coverage record
    goes into the receipt and the result; the held-out freeze later takes the
    same table and refuses another. A refusal writes the gap list draft to
    ``holdout_gap_list_out`` (default :func:`holdout_gap_list_draft_path`).
    Then, for the held-out scope (Omri 2026-12-14, the claim-step fix of the
    held-out opening plan): the scope contract is the held-out one
    (``spatial_holdout_opening.build_holdout_scope_contract``, whose WY2026
    dates contract must be the one the run folders use); the population is
    its 250 held-out ids, and ``holdout_basin_file`` must hold exactly them;
    the held-out threshold table (``holdout_threshold_table`` and its
    ``holdout_threshold_table_sha256``, built before the claim) is checked by
    :func:`check_holdout_threshold_table` and then frozen. ``threshold_table``
    is the development scope's argument and is refused for the held-out one.
    The basin file is checked against the held-out scope contract before any
    attribute check (review 2026-12-16, NIT 1). If more than 3 % of the
    held-out basins with a threshold have their 2-year threshold lifted to
    the floor, the claim refuses unless ``holdout_accept_lift_share`` gives
    that share, as Omri accepted it in writing (rule A4; Omri 2026-12-17,
    held-out question 3); the held-out event freeze judges it again with his
    acceptance record.
    Returns {receipt, ledger_line, thresholds, run_folders, dev_freeze} (and
    holdout_attribute_coverage and holdout_threshold_check for the held-out
    scope)."""
    from . import sealed_event_scores as se  # the development freeze check and the held-out table columns
    project_root = Path(project_root or sealed.project_root())
    check_no_rescore_path_needed(stage_id, scope_id)
    if scope_id == w.SCOPE_ID and threshold_table is None:  # the freeze check below compares it
        raise SealedOpeningRunnerError(f"scope {scope_id}: the frozen threshold table is required")
    dev_freeze = se.check_dev_freeze_for_claim(scoring_procedure, dev_freeze_dir, scope_id=scope_id,
                                               threshold_table=threshold_table)
    holdout_given = [x for x in (holdout_table, holdout_table_sha256, holdout_gap_list, holdout_gap_list_sha256,
                                 holdout_threshold_table, holdout_threshold_table_sha256,
                                 holdout_accept_lift_share) if x is not None]
    if scope_id == w.HOLDOUT_SCOPE_ID:
        if holdout_basin_file is None or holdout_table is None or holdout_table_sha256 is None:
            raise SealedOpeningRunnerError(f"scope {scope_id}: the held-out basin file and the pinned held-out "
                                           "basin information table (and its sha256) are required before the claim")
        # review 2026-12-16 NIT 1: the given basin file is checked against the held-out scope contract first,
        # so a wrong file is refused as such (and no gap-list draft is written for the wrong basins)
        contract, scope_contract, population = _holdout_scope_population(holdout_basin_file, project_root)
        ids = population
        check_holdout_table_rows(holdout_table, holdout_table_sha256, ids, se.HOLDOUT_TABLE_COLUMNS)
        coverage = check_holdout_attribute_coverage(
            ids, area_file=holdout_table, area_sha256=holdout_table_sha256, area_column=se.HOLDOUT_AREA_COLUMN,
            slope_file=holdout_table, slope_sha256=holdout_table_sha256, slope_column=se.HOLDOUT_SLOPE_COLUMN,
            gap_list=holdout_gap_list, gap_list_sha256=holdout_gap_list_sha256,
            gap_list_out=holdout_gap_list_out or holdout_gap_list_draft_path(stage_id, scope_id))
        check_holdout_table_freeze_values(holdout_table, ids, id_column=se.HOLDOUT_TABLE_COLUMNS[0],
                                          area_column=se.HOLDOUT_AREA_COLUMN,
                                          snow_column=se.HOLDOUT_SNOW_COLUMN)
        if threshold_table is not None:
            raise SealedOpeningRunnerError(f"scope {scope_id}: --threshold-table is the development scope's frozen "
                                           "table; the held-out scope takes its own built table "
                                           "(holdout_threshold_table and its sha256)")
        if holdout_threshold_table is None or holdout_threshold_table_sha256 is None:
            raise SealedOpeningRunnerError(f"scope {scope_id}: the held-out threshold table (built before the claim) "
                                           "and its sha256 are required")
    elif holdout_given or holdout_gap_list_out is not None:
        raise SealedOpeningRunnerError(f"scope {scope_id}: the held-out basin information table, gap list, "
                                       f"threshold table and accepted lift share apply to {w.HOLDOUT_SCOPE_ID} only")
    else:
        coverage = None
    if threshold_source(scope_id) == "frozen_table" and threshold_table is None:
        raise SealedOpeningRunnerError(f"scope {scope_id}: the frozen threshold table is required")
    slots = scope_slots(scope_id)
    if set(slot_packages) != set(slots) or set(slot_packages.values()) - set(packages):
        raise SealedOpeningRunnerError(f"slot packages {dict(slot_packages)} must name a given package for each "
                                       f"slot {slots}")
    threshold_check = None
    if scope_id == w.SCOPE_ID:
        contract = w.verify_opening_contract(w.build_opening_contract())  # the WY2026 dates of the run folders
        scope_contract, table = contract, threshold_table
        population = _population_ids(contract, project_root)
    else:  # contract, scope contract and population checked at the top of the held-out branch (NIT 1)
        table = holdout_threshold_table
    slot_basins = {}
    for slot in slots:
        if w.EVALUATION_SLOTS[slot]["scope_id"] == w.HOLDOUT_SCOPE_ID:
            if holdout_basin_file is None:
                raise SealedOpeningRunnerError(f"slot {slot}: the held-out basin file is required")
            slot_basins[slot] = w._basin_list(Path(holdout_basin_file))
        else:
            slot_basins[slot] = population
    files = package_file_identities(packages, slot_packages, slot_basins)
    if scope_id == w.HOLDOUT_SCOPE_ID:  # last, right before the claim (review 2026-12-14, SHOULD-FIX 2)
        threshold_check = check_holdout_threshold_table(
            holdout_threshold_table, holdout_threshold_table_sha256, population, holdout_table=holdout_table,
            holdout_table_sha256=holdout_table_sha256, dev_freeze_dir=dev_freeze_dir,
            dev_freeze_manifest_sha256=dev_freeze["manifest_sha256"], accept_lift_share=holdout_accept_lift_share)
    receipt = sealed.claim_scope_opening(
        stage_id=stage_id, scope_id=scope_id, approval_path=approval_path, scope_contract=scope_contract,
        manifest=manifest, scoring_procedure=scoring_procedure,
        packages={n: p["sha256"] for n, p in packages.items()},
        package_dirs={n: p["dir"] for n, p in packages.items()}, job_id=job_id,
        package_files=files, slot_packages=dict(slot_packages), holdout_attribute_coverage=coverage)
    thresholds = sealed.freeze_scope_thresholds(stage_id, scope_id, table_path=table, basin_ids=population)
    if threshold_check is not None and thresholds.get("table_sha256") != threshold_check["sha256"]:
        # the table changed between the check and the freeze: the frozen copy is not the checked table
        raise SealedOpeningRunnerError(f"scope {scope_id}: the frozen threshold table's sha256 "
                                       f"{thresholds.get('table_sha256')} is not the checked "
                                       f"{threshold_check['sha256']}; the claim is made, so this needs the "
                                       "re-score path")
    folders = []
    for slot in slots:
        basins = holdout_basin_file if w.EVALUATION_SLOTS[slot]["scope_id"] == w.HOLDOUT_SCOPE_ID else None
        for run in w.runs_from_manifest(manifest):
            plan = w.opening_run_folder_plan(run, slot=slot, stage_id=stage_id,
                                             package_dir=packages[slot_packages[slot]]["dir"],
                                             opening_contract=contract, test_basin_file=basins)
            rec = w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)
            folders.append({"slot": slot, "run_id": rec["run_id"], "folder": plan["opening_dir"],
                            "config_sha256": rec["config_sha256"]})
    out = {"receipt": receipt, "ledger_line": sealed.ledger_line(receipt), "thresholds": thresholds,
           "run_folders": folders, "dev_freeze": dev_freeze}
    if coverage is not None:
        out["holdout_attribute_coverage"] = coverage
    if threshold_check is not None:
        out["holdout_threshold_check"] = threshold_check
    return out


# ----------------------------------------------------------------------------- step 2: one cycle

def check_run_folder_for_evaluation(run_dir, *, slot: str, stage_id: str, run: Mapping, contract: Mapping,
                                    project_root) -> tuple[dict, nre.RotationSealing]:
    """Before NH loads a run folder: re-check point (b) and the runner's own
    config check (decision draft D2, D14).

    * the config NH loads is ``<run_dir>/config.yml``, its ``run_dir`` resolves
      to ``run_dir`` (the loader checks the folder the config names, NH writes
      to the folder it is given: they must be one), and it is the config the
      claim wrote (its sha256 in the run-folder manifest);
    * it names this slot and stage, its test dates are the slot's, it sets no
      forbidden key;
    * the folder is inside the claimed, not finalised staging folder;
    * its ``test/`` folder holds no epoch outside the run's listed epochs."""
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.yml"
    if not cfg_path.is_file():
        raise SealedOpeningRunnerError(f"{run_dir}: no config.yml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not cfg.get("run_dir") or Path(str(cfg["run_dir"])).resolve() != run_dir.resolve():
        raise SealedOpeningRunnerError(f"{cfg_path}: run_dir {cfg.get('run_dir')!r} is not this folder; the loader "
                                       "would check another folder than the one NH writes to")
    folder_manifest = _load_json(run_dir / w.RUN_FOLDER_MANIFEST_NAME, "run-folder manifest")
    if folder_manifest.get("config_sha256") != sha256_path(cfg_path):
        raise SealedOpeningRunnerError(f"{cfg_path}: not the config the claim wrote (sha256 differs)")
    if (folder_manifest.get("run_id"), folder_manifest.get("slot")) != (run["run_id"], slot):
        raise SealedOpeningRunnerError(f"{run_dir}: folder manifest is for {folder_manifest.get('run_id')} "
                                       f"slot {folder_manifest.get('slot')}")
    if cfg.get(nre.SEALED_OPENING_CONFIG_KEY) != slot or cfg.get(nre.SEALED_OPENING_STAGE_CONFIG_KEY) != stage_id:
        raise SealedOpeningRunnerError(f"{cfg_path}: not slot {slot} of {stage_id}")
    try:
        rot._check_forbidden(cfg, f"run config {cfg_path}")
    except rot.WyRotationRunsError as exc:
        raise SealedOpeningRunnerError(str(exc)) from exc
    want = w.slot_test_dates(slot, int(run["cycle"]), contract)
    for key, value in want.items():
        if w._norm_dates(cfg.get(key)) != w._norm_dates(value):
            raise SealedOpeningRunnerError(f"{cfg_path}: {key} {cfg.get(key)!r} is not the slot's {value!r}")
    try:
        nre.check_opening_run_folder(cfg, run_dir)
    except nre.RawSpaceEvaluationError as exc:
        raise SealedOpeningRunnerError(str(exc)) from exc
    sealing = nre.read_run_rotation_sealing(run_dir, project_root=project_root)
    if sealing is None or sealing.opening is None or int(sealing.cycle) != int(run["cycle"]):
        raise SealedOpeningRunnerError(f"{run_dir}: not an opening-mode run folder of cycle {run['cycle']}")
    for key, value in want.items():
        if w._norm_dates(sealing.nh_dates.get(key)) != w._norm_dates(value):
            raise SealedOpeningRunnerError(f"{run_dir}: sealing {key} {sealing.nh_dates.get(key)!r} is not the "
                                           f"slot's {value!r}")
    try:
        stray = [e for e in wa._existing_test_epochs(run_dir) if e not in run["epochs"]]
    except wa.WyRotationAssessmentError as exc:
        raise SealedOpeningRunnerError(str(exc)) from exc
    if stray:
        raise SealedOpeningRunnerError(f"{run_dir / PERIOD}: holds unlisted epoch(s) {stray}")
    return cfg, sealing


def default_tester_factory(run_dir: Path):
    """NH's tester of the run folder's ``test`` period, built from
    ``<run_dir>/config.yml`` with ``run_dir`` = that folder."""
    return wa._default_assessment_tester_factory(Path(run_dir))


def evaluate_run_epochs(run_dir, epochs: Sequence[int], *, sealing: nre.RotationSealing,
                        tester_factory: Optional[Callable] = None,
                        clock: Callable[[], float] = time.monotonic) -> list[dict[str, Any]]:
    """NH ``test`` results of the listed epochs of one run folder, one tester
    (stage C's loop: a loadable existing pickle is skipped, one that does not
    load is deleted and redone, decision draft D10). ``metrics=[]``. After: the
    pickle sits under this folder (point b) and the train and test sealing
    receipts match."""
    run_dir = Path(run_dir)
    tester, records = None, []
    for epoch in sorted({int(e) for e in epochs}):
        path = period_results_path(run_dir, PERIOD, epoch)
        redone = {}
        if path.is_file():
            problem = rot.results_pickle_problem(path)
            if problem is None:
                records.append({"epoch": epoch, "skipped_existing": True})
                continue
            path.unlink()
            redone = {"redone_existing": problem}
        t0 = clock()
        if tester is None:
            tester = (tester_factory or default_tester_factory)(run_dir)
        t1 = clock()
        tester.evaluate(epoch=epoch, save_results=True, metrics=[])
        t2 = clock()
        if not path.is_file():
            raise SealedOpeningRunnerError(f"NH evaluation of epoch {epoch} wrote no {path}")
        records.append({"epoch": epoch, "skipped_existing": False, "tester_setup_s": round(t1 - t0, 3),
                        "evaluate_s": round(t2 - t1, 3), **redone})
    nre.verify_run_sealing_receipts(run_dir, sealing, ("train", PERIOD))
    return records


def _slot_population(cfgs: Sequence[Mapping]) -> list[str]:
    files = {str(c.get("test_basin_file")) for c in cfgs}
    lists = {tuple(w._basin_list(f)) for f in files}
    if len(lists) != 1:
        raise SealedOpeningRunnerError(f"the runs of one slot and cycle test different basin lists: {sorted(files)}")
    return list(lists.pop())


def step_cycle(*, stage_id: str, scope_id: str, cycle: int, manifest: Mapping, scoring_procedure: Mapping,
               tester_factory: Optional[Callable] = None, project_root=None,
               missing_counter: Optional[Callable] = None) -> dict:
    """Evaluate and score one cycle in every slot of the scope. Returns
    {slot: summary path} and the evaluation records."""
    project_root = Path(project_root or sealed.project_root())
    if int(cycle) not in CYCLES:
        raise SealedOpeningRunnerError(f"cycle {cycle} outside {CYCLES}")
    check_no_rescore_path_needed(stage_id, scope_id)
    receipt = _check_launch(stage_id, scope_id, manifest, scoring_procedure)
    check_head_is_claim_plus_ledger(receipt)
    check_claim_complete(stage_id, scope_id, manifest)
    contract = w.verify_opening_contract(w.build_opening_contract())
    if receipt.get("dates_contract_sha256") != contract["checksum_sha256"]:
        raise SealedOpeningRunnerError("the opening contract is not the one the receipt names")
    staging = sealed.scope_staging_dir(stage_id, scope_id)
    roles = hs.cycle_roles(manifest, cycle)
    runs = [r for r in w.runs_from_manifest(manifest) if int(r["cycle"]) == int(cycle)]
    for r in runs:
        role_epochs = sorted({int(v["epoch"]) for v in roles.values() if v["run_id"] == r["run_id"]})
        if role_epochs != list(r["epochs"]):
            raise SealedOpeningRunnerError(f"{r['run_id']}: listed epochs {r['epochs']} are not its roles' "
                                           f"epochs {role_epochs}")
    # The scoring files must still be the frozen ones before the opened period is read (no record yet).
    sealed.verify_scoring_procedure(scoring_procedure, check_files=True)

    # Pass 1 (review 2026-12-08, M2): every slot's run folders of this cycle
    # are checked before any of them is evaluated.
    checked: dict[str, list] = {}
    for slot in scope_slots(scope_id):
        slot_dir = staging / w.SLOT_DIRS[slot]
        checked[slot] = []
        for r in runs:
            run_dir = slot_dir / "runs" / w.run_folder_name(r)
            cfg, sealing = check_run_folder_for_evaluation(run_dir, slot=slot, stage_id=stage_id, run=r,
                                                           contract=contract, project_root=project_root)
            checked[slot].append((r, run_dir, cfg, sealing))
    # Pass 2: evaluate.
    evaluated: dict[str, dict] = {}
    for slot in scope_slots(scope_id):
        recs = {r["run_id"]: evaluate_run_epochs(run_dir, r["epochs"], sealing=sealing,
                                                 tester_factory=tester_factory)
                for r, run_dir, _cfg, sealing in checked[slot]}
        evaluated[slot] = {"cfgs": [c for _r, _d, c, _s in checked[slot]], "records": recs,
                           "slot_dir": staging / w.SLOT_DIRS[slot]}

    record = sealed.verify_scope_for_scoring(stage_id, scope_id, scoring_procedure=scoring_procedure,
                                             entry_point=ENTRY_CYCLE)
    out = {"cycle": int(cycle), "scoring_record": record, "summaries": {}, "evaluations": {}}
    for slot in scope_slots(scope_id):
        ev = evaluated[slot]
        provenance = {"runner_version": RUNNER_VERSION, "receipt_sha256": record["receipt_sha256"],
                      "thresholds_sha256": record["thresholds_sha256"],
                      "procedure_sha256": record["procedure_sha256"], "manifest_sha256": manifest["checksum_sha256"],
                      "scoring_record": {k: record[k] for k in ("entry_point", "head", "verified_at_utc", "pid")},
                      "evaluations": ev["records"]}
        summary = hs.score_slot_cycle(
            slot=slot, cycle=int(cycle), stage_id=stage_id, slot_dir=ev["slot_dir"],
            run_dirs={r["run_id"]: ev["slot_dir"] / "runs" / w.run_folder_name(r) for r in runs},
            run_folders={r["run_id"]: w.run_folder_name(r) for r in runs}, roles=roles,
            population=_slot_population(ev["cfgs"]), project_root=project_root, provenance=provenance,
            missing_counter=missing_counter)
        out["summaries"][slot] = summary.as_posix()
        out["evaluations"][slot] = ev["records"]
    return out


# ----------------------------------------------------------------------------- step 3: finalise

def staging_outputs(staging: Path) -> dict[str, str]:
    """{path relative to staging: sha256} of every file in staging."""
    return {p.relative_to(staging).as_posix(): sha256_path(p) for p in sorted(staging.rglob("*")) if p.is_file()}


def step_finalise(*, stage_id: str, scope_id: str, manifest: Mapping, scoring_procedure: Mapping) -> dict:
    """Every cycle scored per slot; verify; the per-slot comparison and the
    variance sidecar; finalise.

    Decision log 2026-12-15 (choices A1, B1, C1): a slot whose cycles all
    score one water year gets the tolerant, area-aware cut-off check of
    ``sealed_opening_finalise_amendment`` in place of the frozen pair
    (``s_variance_cutoff`` / ``check_comparison_cutoff``); a slot whose cycles
    each score their own year keeps the frozen pair. An approved amendment
    record in the scope's folder lets HEAD carry the listed fix files; its
    sha256 goes into the one-year sidecars and a byte copy into staging (so
    the final outputs manifest carries it).

    Held-out scope only (Omri 2026-12-17, held-out question 2; record, do
    not stop, control 2026-12-17 under Omri's standing rule): the last cycle
    may lack basins that are all on its own area-excluded list; its own
    cut-off stays the applied one, and the cut-off over every basin (the
    missing ones filled from the other cycles), their gap and the scored
    basins on a different side of the two are recorded, never refused. The
    sidecar records the ids, the return value counts only."""
    check_no_rescore_path_needed(stage_id, scope_id)
    receipt = _check_launch(stage_id, scope_id, manifest, scoring_procedure)
    try:
        amendment = fa.load_verified_amendment(stage_id, scope_id, step="finalise", receipt=receipt,
                                               scoring_procedure=scoring_procedure)
    except fa.SealedOpeningAmendmentError as exc:
        raise SealedOpeningRunnerError(f"amendment record: {exc}") from exc
    check_head_is_claim_plus_ledger(receipt, amendment=amendment[0] if amendment else None)
    staging = sealed.scope_staging_dir(stage_id, scope_id)
    paths: dict[str, list[Path]] = {}
    for slot in scope_slots(scope_id):
        scores = staging / w.SLOT_DIRS[slot] / hs.SCORES_DIR
        want = [scores / f"c{k}" / hs.SUMMARY_TEMPLATE.format(cycle=k) for k in CYCLES]
        missing = [p.as_posix() for p in want if not p.is_file()]
        if missing:
            raise SealedOpeningRunnerError(f"slot {slot}: cycle score files missing {missing}")
        pending = sorted(p.name for p in scores.iterdir() if p.name.endswith(wa.STAGING_SUFFIX))
        if pending:
            raise SealedOpeningRunnerError(f"slot {slot}: unfinished score folders {pending}")
        paths[slot] = want
    record = sealed.verify_scope_for_scoring(stage_id, scope_id, scoring_procedure=scoring_procedure,
                                             entry_point=ENTRY_FINALISE)
    last_cycle_fill: dict[str, dict] = {}  # counts only; the ids are in the sealed sidecar
    for slot, want in paths.items():
        final = staging / w.SLOT_DIRS[slot] / hs.COMPARISON_DIR
        for old in (final, final.with_name(final.name + wa.STAGING_SUFFIX)):
            if old.exists():  # an earlier finalise attempt that did not finish (D13)
                wa.set_aside_staging(old)
        work = final.with_name(final.name + wa.STAGING_SUFFIX)
        if fa.slot_water_year_mode(want) == "one_year":  # decision log 2026-12-15
            cutoff = fa.one_year_s_variance_cutoff(  # refuses before anything is written
                want, fill_last_area_excluded=(scope_id == w.HOLDOUT_SCOPE_ID))  # Omri 2026-12-17, held-out Q2
            fill = cutoff.get(fa.LAST_CYCLE_FILL_KEY)
            if fill is not None:
                last_cycle_fill[slot] = {"n_basins_missing": fill["n_basins_missing"], "rel_gap": fill["rel_gap"],
                                         "n_basins_changing_side":
                                             fill["n_basins_changing_side_between_the_two_cutoffs"]}
            cutoff = fa.check_one_year_comparison_cutoff(
                wa.compare_assessment(want, work, require_all_cycles=True), cutoff)
            cutoff["amendment"] = (None if amendment is None else
                                   {"file": fa.AMENDMENT_NAME, "sha256": amendment[1],
                                    "fix_commit": amendment[0]["fix_commit"]})
            cutoff["finalise_scoring_record"] = {"sha256": fa.record_sha256(record), "record": record}
        else:
            cutoff = hs.s_variance_cutoff(want)  # refuses before anything is written (O1)
            hs.check_comparison_cutoff(wa.compare_assessment(want, work, require_all_cycles=True), cutoff)
        sc._write_new(work / hs.VARIANCE_SIDECAR_NAME, cutoff)
        sealed._rename_folder(work, final)
    if amendment is not None:
        fa.place_amendment_copy(staging, stage_id, scope_id, amendment[1])
    outputs = staging_outputs(staging)
    final_dir = sealed.finalise_scope_opening(stage_id, scope_id, outputs=outputs)
    return {"final": final_dir.as_posix(), "n_outputs": len(outputs), "scoring_record": record,
            "amendment_sha256": amendment[1] if amendment else None, "last_cycle_area_excluded_fill": last_cycle_fill}


# ----------------------------------------------------------------------------- step 4: event scores (seam)

EVENT_SCORE_SUBSTEPS = ("freeze", "score")


def run_event_scores_step(*, stage_id: str, scope_id: str, slot: str, substep: str, manifest: Mapping,
                          scoring_procedure: Mapping, dev_freeze_dir, dev_freeze_sha256: str,
                          ack_counts_sha256: Optional[str] = None, workers: int = 1,
                          series_reader: Optional[Callable] = None, lift_share_acceptance_path=None,
                          lift_share_acceptance_sha256: Optional[str] = None, holdout_table_path=None,
                          holdout_table_sha256: Optional[str] = None) -> dict:
    """The event scores of one slot of a finalised opening (decision draft D7,
    D22; Omri 2026-12-08, sealed event-score choices 1-6), as two sub-steps
    (build plan BUILD_PLAN_sealed_entry.md, interface point B):

    - ``freeze``: :func:`sealed_event_scores.freeze_slot`, the frozen floods
      and observed counts in ``<scope>/event_scores/<slot folder>.staging``;
    - ``score`` (after Omri has seen the counts and given their sha256 as
      ``ack_counts_sha256``, choice 6): :func:`sealed_event_scores.score_slot`,
      the five cycles, the comparison, the slot's closing record and the move
      into place as ``<scope>/event_scores/<slot folder>/``.

    Each slot has its own folder and runs, fails and reruns on its own (choices
    2 and 3). The first call of each sub-step that reads the scope is
    ``verify_scope_for_scoring``; before it, this checks only the slot, the
    sub-step and that the scope is finalised, has no re-score marker and no
    final folder for this slot. ``series_reader``: the reader of the finalised
    opening's result files; ``None`` is the reviewed reader in the
    finalised-opening read mode (interface point A, option (i), Omri
    2026-12-13); another reader is for tests only.
    ``lift_share_acceptance_path`` / ``_sha256`` (freeze only): Omri's
    acceptance record of the slot's own threshold table's q2-lifted share
    above 3 % (rule A4, ``sealed_event_scores.lift_share_acceptance``).
    ``holdout_table_path`` / ``_sha256`` (freeze of a held-out slot only):
    the pinned held-out basin information table, the file the claim's
    coverage check used (Omri 2026-12-13; ``sealed_event_scores.holdout_table``)."""
    if slot not in scope_slots(scope_id):
        raise SealedOpeningRunnerError(f"slot {slot!r} does not belong to scope {scope_id!r} "
                                       f"(its slots: {scope_slots(scope_id)})")
    if substep not in EVENT_SCORE_SUBSTEPS:
        raise SealedOpeningRunnerError(f"unknown event-score sub-step {substep!r} (sub-steps: {EVENT_SCORE_SUBSTEPS})")
    root = sealed.scope_root(stage_id, scope_id)
    if not (root / sealed.FINAL_NAME).is_dir():
        raise SealedOpeningRunnerError(f"scope {scope_id} of {stage_id} is not finalised; event scores run after "
                                       "finalise")
    if (root / sealed.RESCORE_NAME).exists():
        raise SealedOpeningRunnerError(f"scope {scope_id} of {stage_id} has a pending re-score marker")
    out_dir = w.event_scores_slot_dir(stage_id, slot)
    if out_dir.exists():
        raise SealedOpeningRunnerError(f"slot {slot}: event scores already written ({out_dir}); a slot's event "
                                       "scores are written once")
    from . import sealed_event_scores as se  # imported here: it is not part of steps 1-3
    common = {"stage_id": stage_id, "slot": slot, "manifest": manifest, "scoring_procedure": scoring_procedure,
              "dev_freeze_dir": dev_freeze_dir, "dev_freeze_sha256": dev_freeze_sha256}
    if substep == "freeze":
        if ack_counts_sha256 is not None:
            raise SealedOpeningRunnerError("the freeze sub-step takes no acknowledgement; it is given to the score "
                                           "sub-step after the counts were seen")
        return se.freeze_slot(**common, workers=workers, lift_share_acceptance_path=lift_share_acceptance_path,
                              lift_share_acceptance_sha256=lift_share_acceptance_sha256,
                              holdout_table_path=holdout_table_path, holdout_table_sha256=holdout_table_sha256)
    if lift_share_acceptance_path is not None or lift_share_acceptance_sha256 is not None:
        raise SealedOpeningRunnerError("the lift-share acceptance record is given to the freeze sub-step only")
    if holdout_table_path is not None or holdout_table_sha256 is not None:
        raise SealedOpeningRunnerError("the held-out basin information table is given to the freeze sub-step only")
    return se.score_slot(**common, ack_counts_sha256=ack_counts_sha256, series_reader=series_reader)
