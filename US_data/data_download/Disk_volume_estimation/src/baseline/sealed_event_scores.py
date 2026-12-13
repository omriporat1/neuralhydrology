"""Event scores on a sealed evaluation slot (build plan BUILD_PLAN_sealed_entry.md; design
DESIGN_sealed_entry.md, its six choices decided by Omri on 2026-12-08, decision log entry
"Sealed event-score step").

The development steps of :mod:`wy_rotation_event_scores` (freeze, score each cycle, compare) run on one
sealed slot at a time, after the scope's opening is finalised. The code, rules and constants are the
development ones; only the inputs change. Because of choice 6 (the pause) each slot has two jobs:

1. :func:`freeze_slot` writes the frozen floods and the observed counts per group and cycle into the
   slot's temporary folder ``<scope>/event_scores/<slot folder>.staging/frozen/``. Omri sees the counts
   (observations only) and acknowledges them.
2. :func:`score_slot`, started with that acknowledgement (the counts file's sha256), scores the five
   cycles, writes the comparison, the slot's closing record, and moves the temporary folder into place as
   ``<scope>/event_scores/<slot folder>/`` in one step.

Order of checks in each job (build plan, section 4): an unknown slot refuses before anything; the first
call that reads the scope is ``sealed_scope_opening.verify_scope_for_scoring`` (it writes the job's
scoring record); then the opening is finalised (``opening/`` present, ``opening.staging`` absent, no
re-score marker), the receipt names the checkpoint manifest, the slot's final folder is absent, the
outputs manifest names this receipt and threshold record, every file read from ``opening/`` (run
configs, prediction files, hour-based score files, eligibility tables) is checked by sha256 against the
outputs manifest before it is read, and every package file and the gap file against the receipt
(:class:`wy_rotation_event_scores.PackageFiles`). Then the freeze, or the scores and the comparison.

Folder rule (choices 2 and 3, with the pause of choice 6; build plan, section 5):

=============================================  ===========================  =====================================
State                                          freeze job                   score job
=============================================  ===========================  =====================================
final folder exists                            refuse                       refuse
no temporary folder                            create it, freeze            refuse (nothing frozen)
temporary folder, frozen manifest complete     refuse (already frozen)      score if the acknowledgement matches
temporary folder, no frozen manifest (crash)   set it aside, freeze again   refuse
temporary folder with partial scores (crash)   refuse                       set ``scores`` aside, score again
=============================================  ===========================  =====================================

Interface point A, decided by Omri on 2026-12-13 (option (i)): the score job reads the prediction files
with the reviewed reader (``wy_rotation_scoring.sealed_period_series``, no new pickle reader). That reader
refuses a run folder outside an open staging folder, so :func:`score_slot` runs the cycles inside
``nh_raw_space_evaluation.finalised_opening_reads``: after ``verify_scope_for_scoring`` has written this
job's scoring record, a run folder of the finalised opening is read only if every file in it matches the
outputs manifest (``sealed_scope_opening.check_finalised_run_folder``). The freeze job reads no
prediction.

Open point C, decided by Omri on 2026-12-13: a sealed slot takes its slope-bin edges from the WY2021-25
development freeze, pinned by that freeze's manifest sha256, the same as the area edges (choice 5);
flashiness stays off (no flashiness file, no flashiness bins). See :func:`_bin_edges`.

Rule A4 on a sealed slot's own threshold table (Omri 2026-12-13): if the table is not the development
freeze's, its q2-lifted share is computed on that table alone; above 3 % the freeze stops, and it goes on only
with an Omri-approved acceptance record pinned by sha256 (:func:`lift_share_acceptance`), recorded in the
freeze manifest's ``slot`` entry and in the closing record. Without the record the stop is final.

The development freeze (the 0.02-floor WY2021-25 freeze) is pinned in the scoring procedure the claim
records (``event_rule[sealed.DEV_FREEZE_PIN_KEY]``, Omri 2026-12-13); both jobs refuse any other.

Held-out basin information (Omri 2026-12-13, "Separate held-out table"): the held-out slots' freeze reads
the basins' area, HUC02, snow fraction and slope from one separate held-out table, built before the
held-out claim with the development table's builder and sources (static attributes only) and pinned by
sha256. The claim's attribute coverage check ran on that same file and the receipt keeps its record
(``holdout_attribute_coverage``); the freeze takes the table as an argument and refuses it unless its sha256
is the one in that record (:func:`holdout_table`). The development slot keeps the development freeze's
``basin_meta`` and slope files.
"""
from __future__ import annotations

import json
import math
import os
import re
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from . import nh_raw_space_evaluation as nre
from . import sealed_opening_hour_scores as hs
from . import sealed_scope_opening as sealed
from . import sealed_slot_layout as w
from . import wy_rotation_event_scores as ev
from . import wy_rotation_scoring as sc
from .atomic_shard_store import sha256_path

SEALED_EVENT_SCORES_VERSION = "sealed_event_scores_v001"
ENTRY_FREEZE = "src.baseline.sealed_event_scores.freeze_slot"
ENTRY_SCORE = "src.baseline.sealed_event_scores.score_slot"
CYCLES = (1, 2, 3, 4, 5)
FROZEN_DIR = "frozen"
SCORES_DIR = "scores"
COMPARE_DIR = "compare"
FAILED_SUFFIX = ".failed_attempt"
FAILED_RECORD_NAME = "FAILED_ATTEMPT.json"
#: The slot's lock, ``<slot folder>.lock`` beside the slot's folders: one event-score job (freeze or score) per
#: slot at a time. Both jobs take the same lock, so a freeze and a score of one slot never overlap either.
SLOT_LOCK_SUFFIX = ".lock"
#: The jobs that take the slot's lock (the holder names which one holds it).
LOCK_JOBS = ("freeze", "score")

#: Open point C (build plan, section 3.4), decided by Omri on 2026-12-13: the attributes whose bin edges a
#: sealed slot takes from the development freeze (pinned by its manifest sha256). Flashiness stays off.
DEV_EDGE_ATTRIBUTES = ("area", "slope")
#: The pinned held-out basin information table (Omri 2026-12-13, "Separate held-out table"): the freeze's
#: basin columns and the slope column, one row per held-out basin. The claim's coverage check reads area from
#: ``HOLDOUT_AREA_COLUMN`` and slope from ``HOLDOUT_SLOPE_COLUMN`` of this same file.
HOLDOUT_TABLE_COLUMNS = tuple(ev.BASIN_META_COLUMNS) + (ev.DEFAULT_SLOPE_COLUMN,)
HOLDOUT_AREA_COLUMN = "DRAIN_SQKM"
HOLDOUT_SLOPE_COLUMN = ev.DEFAULT_SLOPE_COLUMN
HOLDOUT_SNOW_COLUMN = "frac_snow"
#: The form of Omri's acceptance of a sealed table's q2-lifted share above 3 % (rule A4, Omri 2026-12-13).
LIFT_SHARE_ACCEPTANCE_FORMAT = "flashnh_sealed_lift_share_acceptance_v1"
#: The freeze manifest's ``slot`` entry key that records the acceptance (None when there is none).
LIFT_SHARE_ACCEPTANCE_KEY = "lift_share_acceptance"


class SealedEventScoresError(RuntimeError):
    """A refused event-score job on a sealed slot."""


# ----------------------------------------------------------------------------- slot facts

def _check_slot(slot: str) -> str:
    if slot not in w.EVALUATION_SLOTS:
        raise SealedEventScoresError(f"unknown evaluation slot {slot!r} (slots: {sorted(w.EVALUATION_SLOTS)})")
    return w.EVALUATION_SLOTS[slot]["scope_id"]


def one_year(slot: str) -> bool:
    """Whether the slot scores one water year for every cycle (the WY2026 slots; choice 4)."""
    return w.EVALUATION_SLOTS[slot]["period"] == "wy2026"


def slot_paths(stage_id: str, slot: str) -> dict[str, Path]:
    """The slot's folders: the final folder, its temporary folder and the parts of the temporary folder."""
    final = w.event_scores_slot_dir(stage_id, slot)
    temp = final.parent / f"{final.name}{w.EVENT_SCORES_TEMP_SUFFIX}"
    return {"final": final, "temp": temp, "frozen": temp / FROZEN_DIR, "scores": temp / SCORES_DIR,
            "compare": temp / SCORES_DIR / COMPARE_DIR,
            "lock": final.parent / f"{final.name}{SLOT_LOCK_SUFFIX}"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _set_aside(folder: Path, *, reason: str, job: str) -> Path:
    """Move a crashed attempt's folder aside as ``<name>.failed_attemptNN`` (never read as output) and write
    its failure record inside it."""
    pat = re.compile(re.escape(folder.name + FAILED_SUFFIX) + r"(\d{2})$")
    taken = [int(m.group(1)) for p in folder.parent.iterdir() if (m := pat.match(p.name))]
    dst = folder.parent / f"{folder.name}{FAILED_SUFFIX}{max(taken, default=0) + 1:02d}"
    sealed._rename_folder(folder, dst)
    sealed._exclusive_write(dst / FAILED_RECORD_NAME,
                            {"set_aside_from": folder.name, "reason": reason, "job": job,
                             "set_aside_at_utc": _utc_now()}, "failure record")
    return dst


def _take_slot_lock(lock: Path, slot: str, job: str) -> str:
    """Create the slot's lock (exclusive create) or refuse: a second event-score job on the same slot would
    set the running job's temporary folder (freeze) or scores folder (score) aside as a crashed attempt.
    ``job`` is ``"freeze"`` or ``"score"``, recorded in the lock. Returns the text written into it."""
    if job not in LOCK_JOBS:
        raise ValueError(f"lock job {job!r} is not one of {LOCK_JOBS}")
    lock.parent.mkdir(parents=True, exist_ok=True)
    holder = json.dumps({"job": job, "host": socket.gethostname(), "pid": os.getpid(),
                         "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "taken_at_utc": _utc_now()},
                        sort_keys=True)
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        try:
            held = lock.read_text(encoding="utf-8").strip() or "empty"
        except OSError as exc:
            held = f"unreadable: {exc}"
        raise SealedEventScoresError(
            f"slot {slot}: another event-score job (freeze or score) holds the lock {lock} ({held}); this {job} "
            "job did not start. If no event-score job for this slot is still running (check squeue, or the host "
            "and pid named in the lock), that job was killed before it could clear the lock: delete "
            f"{lock} by hand and run the {job} again; the retry sets the killed attempt's folder aside.") from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(holder + "\n")
    except BaseException:
        lock.unlink(missing_ok=True)
        raise
    return holder


def _release_slot_lock(lock: Path, holder: str) -> None:
    """Remove the lock if it is still this job's (it may have been cleared by hand and taken by another job).
    A lock that cannot be removed stays, and the next job names it with the way to clear it."""
    try:
        if lock.read_text(encoding="utf-8").strip() == holder:
            lock.unlink()
    except OSError:
        pass


# ----------------------------------------------------------------------------- the opening's checks

def _check_opening(stage_id: str, slot: str, manifest: Mapping, record: Mapping) -> dict[str, Any]:
    """After ``verify_scope_for_scoring``: the opening is finalised, no re-score is pending, the receipt
    names the checkpoint manifest and the procedure, the slot's final folder is absent and the outputs
    manifest names this receipt and threshold record. Returns the receipt, the outputs and the paths."""
    scope = w.EVALUATION_SLOTS[slot]["scope_id"]
    root = sealed.scope_root(stage_id, scope)
    final = root / sealed.FINAL_NAME
    if not final.is_dir():
        raise SealedEventScoresError(f"scope {scope} of {stage_id} is not finalised; event scores run after "
                                     "finalise")
    if (root / sealed.STAGING_NAME).exists():
        raise SealedEventScoresError(f"scope {scope} of {stage_id} still has a staging folder")
    if (root / sealed.RESCORE_NAME).exists() or record.get("rescore"):
        raise SealedEventScoresError(f"scope {scope} of {stage_id} has a pending re-score marker")
    receipt = sealed.claimed_receipt(stage_id, scope)
    inputs = w.event_score_inputs(manifest, stage_id=stage_id, slot=slot)
    if receipt.get("manifest_sha256") != inputs["manifest_sha256"]:
        raise SealedEventScoresError(f"the receipt names manifest {receipt.get('manifest_sha256')}, not "
                                     f"{inputs['manifest_sha256']}")
    if record.get("procedure_sha256") != receipt.get("scoring_procedure_sha256"):
        raise SealedEventScoresError("the scoring record's procedure is not the receipt's")
    if record.get("receipt_sha256") != sha256_path(root / sealed.RECEIPT_NAME):
        raise SealedEventScoresError("the receipt changed after verify_scope_for_scoring")
    paths = slot_paths(stage_id, slot)
    if paths["final"].exists():
        raise SealedEventScoresError(f"slot {slot}: event scores already written ({paths['final']}); a slot's "
                                     "event scores are written once")
    om = sealed._read_json(final / sealed.OUTPUTS_MANIFEST_NAME, "outputs manifest")
    if (om.get("scope_id") != scope or om.get("receipt_sha256") != record["receipt_sha256"]
            or om.get("thresholds_sha256") != record.get("thresholds_sha256")):
        raise SealedEventScoresError("the outputs manifest does not name this scope's receipt and threshold record")
    return {"scope": scope, "root": root, "final": final, "receipt": receipt, "inputs": inputs,
            "outputs": dict(om["outputs_sha256"]), "paths": paths}


def _check_output(op: Mapping[str, Any], rel: str, what: str) -> Path:
    """One file of ``opening/``, checked by sha256 against the outputs manifest before it is read."""
    if rel not in op["outputs"]:
        raise SealedEventScoresError(f"{what}: {rel} is not in the outputs manifest")
    path = op["final"] / rel
    if not path.is_file() or sha256_path(path) != op["outputs"][rel]:
        raise SealedEventScoresError(f"{what}: {rel} differs from the outputs manifest (or is missing)")
    return path


def _check_slot_outputs(op: Mapping[str, Any], slot: str, manifest: Mapping) -> dict[str, Any]:
    """Every file the job reads from ``opening/`` for this slot, checked before it is read: per cycle the
    hour-based score folder (summary, eligibility table, per-basin files) and per run its ``config.yml``
    and the prediction files of the manifest. Returns the paths per cycle."""
    sd = w.SLOT_DIRS[slot]
    runs = w.runs_from_manifest(manifest)
    out: dict[int, dict[str, Any]] = {}
    for k in CYCLES:
        prefix = f"{sd}/{hs.SCORES_DIR}/c{k}/"
        summary_rel = prefix + hs.SUMMARY_TEMPLATE.format(cycle=k)
        elig_rel = prefix + hs.ELIGIBILITY_NAME
        for rel in (summary_rel, elig_rel):
            _check_output(op, rel, f"slot {slot} cycle {k} hour-based score folder")
        for rel in sorted(r for r in op["outputs"] if r.startswith(prefix)):
            _check_output(op, rel, f"slot {slot} cycle {k} hour-based score folder")
        run_dirs = {}
        for r in runs:
            if int(r["cycle"]) != k:
                continue
            rel_dir = f"{sd}/runs/{w.run_folder_name(r)}"
            _check_output(op, f"{rel_dir}/config.yml", f"run {r['run_id']} config")
            run_dirs[r["run_id"]] = op["final"] / rel_dir
        out[k] = {"summary": op["final"] / summary_rel, "summary_sha256": op["outputs"][summary_rel],
                  "eligibility_sha256": op["outputs"][elig_rel], "run_dirs": run_dirs}
    for p in op["inputs"]["predictions"]:
        rel = Path(p["path"]).relative_to(op["final"]).as_posix()
        _check_output(op, rel, f"prediction file of {p['evaluation_id']}")
    return out


def _read_summaries(slot: str, per_cycle: Mapping[int, Mapping[str, Any]]) -> dict[int, dict]:
    out = {}
    for k, c in per_cycle.items():
        s = sealed._read_json(c["summary"], "hour-based score file")
        if (s.get("slot") != slot or int(s.get("cycle", -1)) != k
                or int(s.get("water_year", -1)) != hs.slot_water_year(slot, k)):
            raise SealedEventScoresError(f"{c['summary']} is not the hour-based score file of slot {slot} cycle {k}")
        if s.get("eligibility_sha256") != c["eligibility_sha256"]:
            raise SealedEventScoresError(f"{c['summary']}: its eligibility table is not the outputs manifest's")
        out[k] = s
    return out


def _population(op: Mapping[str, Any], summaries: Mapping[int, Mapping]) -> list[str]:
    """The slot's population: the hour-based score files' basin list (equal in every cycle), which must be
    the receipt's population (count and membership sha256)."""
    lists = {k: sorted(str(b) for b in s["population_basin_ids"]) for k, s in summaries.items()}
    first = lists[CYCLES[0]]
    if any(v != first for v in lists.values()):
        raise SealedEventScoresError("the hour-based score files list different populations across cycles")
    if len(set(first)) != len(first):
        raise SealedEventScoresError("the hour-based score files list a basin twice")
    pop = op["receipt"].get("basin_population") or {}
    if int(pop.get("count", -1)) != len(first) or pop.get("membership_sha256") != sealed._membership_sha256(first):
        raise SealedEventScoresError("the hour-based score files' population is not the receipt's")
    return first


def _sealings(slot: str, per_cycle: Mapping[int, Mapping[str, Any]], summaries: Mapping[int, Mapping],
              population: Sequence[str], project_root: Path) -> dict[int, dict[str, Any]]:
    """Per cycle: the opening-mode sealing read from the slot's run folders (``read_run_rotation_sealing``,
    allowed after finalise), its identity (equal across the cycle's runs and to the hour-based score file's)
    and the slot's water year."""
    members = sealed._membership_sha256(population)
    out = {}
    for k, c in per_cycle.items():
        found = []
        for run_id, d in sorted(c["run_dirs"].items()):
            s = nre.read_run_rotation_sealing(d, project_root=project_root)
            if s is None or s.opening is None or s.opening.get("slot") != slot or int(s.cycle) != k:
                raise SealedEventScoresError(f"run {run_id}: not an opening-mode run of slot {slot} cycle {k}")
            found.append((s, hs.sealing_identity(s)))
        if not found:
            raise SealedEventScoresError(f"slot {slot} cycle {k}: no run in the manifest")
        sealing, ident = found[0]
        if any(i != ident for _, i in found) or ident != summaries[k].get("sealing"):
            raise SealedEventScoresError(f"slot {slot} cycle {k}: the runs' sealings differ from each other or "
                                         "from the hour-based score file's")
        tp = sealing.opening.get("test_basin_population") or {}
        if int(tp.get("count", -1)) != len(population) or tp.get("membership_sha256") != members:
            raise SealedEventScoresError(f"slot {slot} cycle {k}: the sealing's test population is not the slot's")
        out[k] = {"sealing": sealing, "identity": ident, "water_year": hs.slot_water_year(slot, k)}
    paths = {s["sealing"].contract_path for s in out.values()}
    if len(paths) != 1:
        raise SealedEventScoresError(f"slot {slot}: the runs name different split contracts {sorted(paths)}")
    return out


def _package(op: Mapping[str, Any], slot: str, per_cycle: Mapping[int, Mapping[str, Any]]) -> tuple:
    """The slot's package (receipt ``slot_packages``/``package_dirs``/``package_files``) as a
    :class:`wy_rotation_event_scores.PackageFiles`; every run's ``data_dir`` must be that package."""
    r = op["receipt"]
    name = (r.get("slot_packages") or {}).get(slot)
    if name is None or name not in (r.get("package_dirs") or {}) or name not in (r.get("package_files") or {}):
        raise SealedEventScoresError(f"the receipt names no package for slot {slot}")
    pdir = Path(r["package_dirs"][name]).resolve()
    entry = r["package_files"][name]
    files = {v["relative_path"]: v["sha256"] for v in entry["files"].values()}
    files.update(entry.get("package_level_files") or {})
    for k, c in per_cycle.items():
        for run_id, d in c["run_dirs"].items():
            dd = hs.read_run_config(d).get("data_dir")
            if dd is None or Path(str(dd)).resolve() != pdir:
                raise SealedEventScoresError(f"run {run_id}: data_dir {dd!r} is not the receipt's package {pdir}")
    return pdir, ev.PackageFiles(pdir, files)


def _resolve(path: str, project_root: Path) -> Path:
    p = Path(str(path))
    return p if p.is_absolute() else project_root / p


def _dev_freeze(dev_freeze_dir, dev_freeze_sha256: str) -> dict[str, Any]:
    """The WY2021-25 development freeze, pinned by its manifest sha256 (choice 5): its area-bin edges,
    floor, threshold table sha256, basin_meta, selection policy, attribute files and year-start rule."""
    dev = ev.load_frozen(dev_freeze_dir, dev_freeze_sha256)
    if "slot" in dev["manifest"]:
        raise SealedEventScoresError(f"{dev_freeze_dir} is a sealed slot's freeze, not the development freeze")
    return dev


def check_dev_freeze_for_claim(scoring_procedure: Mapping, dev_freeze_dir, *, scope_id: str,
                               threshold_table=None) -> dict[str, Any]:
    """The full check of the development freeze the scoring procedure pins, run by the claim before the
    receipt is written (Omri 2026-12-13, round 2 item 1), so a wrong or broken pin stops the claim instead of
    the first event-score job after the opening. The event-score jobs repeat these checks.

    Checks: the pin's form (``sealed.procedure_dev_freeze_pin``); the freeze in ``dev_freeze_dir`` has that
    manifest sha256 and every output matches (``ev.load_frozen``); it is the development freeze, not a slot's;
    it has area and slope edges and no flashiness (:func:`_bin_edges`); it records a positive finite floor
    and the year-start rule; its selection policy still matches its sha256. For the development scope
    (whose slot freezes with the development basin files and threshold table) also the ``basin_meta`` and
    slope files, and the threshold table given to the claim must be the freeze's table.
    Returns {"dir", "manifest_sha256", "thresholds_sha256"}."""
    if dev_freeze_dir is None:
        raise SealedEventScoresError("the claim needs the development freeze folder (the scoring procedure pins its "
                                     "manifest sha256)")
    pin = sealed.procedure_dev_freeze_pin(scoring_procedure)
    dev = _dev_freeze(dev_freeze_dir, pin)
    _bin_edges(dev)
    m = dev["manifest"]
    floor = m.get("constants", {}).get("floor_mm_h")
    if (not isinstance(floor, (int, float)) or isinstance(floor, bool) or not math.isfinite(floor) or floor <= 0
            or not isinstance(m["constants"].get("year_start_hours_are_gap"), bool)):
        raise SealedEventScoresError(f"development freeze {dev_freeze_dir}: needs a positive floor_mm_h and the "
                                     "year_start_hours_are_gap rule")
    root = sealed.project_root()
    di = m["inputs"]
    keys = ("selection_policy",) + (("basin_meta", "slope") if scope_id == w.SCOPE_ID else ())
    for key in keys:
        entry = di.get(key) or {}
        p = _resolve(entry.get("path", ""), root)
        if not entry.get("path") or not p.is_file() or sha256_path(p) != entry.get("sha256"):
            raise SealedEventScoresError(f"development freeze {dev_freeze_dir}: its {key} file {p} is missing or "
                                         "differs from its recorded sha256")
    table_sha = di["thresholds"]["sha256"]
    if scope_id != w.SCOPE_ID and (di.get("slope") or {}).get("column") != HOLDOUT_SLOPE_COLUMN:
        # the held-out freeze bins the held-out table's slope column on the edges the development freeze
        # computed on its own slope column: the two must be the same quantity (review round 2, N1)
        raise SealedEventScoresError(f"development freeze {dev_freeze_dir}: its slope edges come from column "
                                     f"{(di.get('slope') or {}).get('column')!r}, not the held-out table's "
                                     f"{HOLDOUT_SLOPE_COLUMN!r}")
    if scope_id == w.SCOPE_ID:
        if threshold_table is None or not Path(threshold_table).is_file() or sha256_path(threshold_table) != table_sha:
            raise SealedEventScoresError(f"scope {scope_id}: the threshold table given to the claim "
                                         f"({threshold_table}) is not the development freeze's table {table_sha}")
    return {"dir": Path(dev_freeze_dir).as_posix(), "manifest_sha256": dev["manifest_sha256"],
            "thresholds_sha256": table_sha}


def _thresholds(op: Mapping[str, Any], slot: str, dev: Mapping[str, Any], population: Sequence[str]) -> dict:
    """The scope's frozen threshold table (path and sha256 from the threshold record; never an argument).
    For ``dev_wy2026`` it must be the development freeze's table."""
    trec = sealed._read_json(op["root"] / sealed.THRESHOLDS_NAME, "threshold record")
    if trec.get("table_file") != sealed.THRESHOLDS_TABLE_NAME:
        raise SealedEventScoresError(f"the threshold record names table {trec.get('table_file')!r}")
    if trec.get("population_membership_sha256") != sealed._membership_sha256(population):
        raise SealedEventScoresError("the threshold record's population is not the slot's")
    sha = str(trec["table_sha256"]).lower()
    if slot == "dev_wy2026" and sha != dev["manifest"]["inputs"]["thresholds"]["sha256"]:
        raise SealedEventScoresError(f"slot {slot}: the scope's threshold table {sha} is not the WY2021-25 "
                                     f"freeze's {dev['manifest']['inputs']['thresholds']['sha256']}")
    return {"path": op["root"] / sealed.THRESHOLDS_TABLE_NAME, "sha256": sha}


def slot_record(stage_id: str, slot: str, op: Mapping[str, Any], dev: Mapping[str, Any],
                thresholds: Mapping[str, Any]) -> dict[str, Any]:
    """The ``slot`` entry every frozen manifest, score file and comparison of this slot carries; the same
    in both jobs (no job-specific field)."""
    return {"slot": slot, "scope_id": op["scope"], "stage_id": stage_id,
            "sealed_event_scores_version": SEALED_EVENT_SCORES_VERSION,
            "receipt_sha256": sha256_path(op["root"] / sealed.RECEIPT_NAME),
            "manifest_sha256": op["inputs"]["manifest_sha256"],
            "procedure_sha256": op["receipt"]["scoring_procedure_sha256"],
            "thresholds_table_sha256": thresholds["sha256"],
            "dev_freeze_manifest_sha256": dev["manifest_sha256"], "one_year": one_year(slot)}


def _bin_edges(dev: Mapping[str, Any]) -> dict[str, Any]:
    """The bin edges the slot's freeze uses: area (choice 5) and slope (open point C, Omri 2026-12-13) from
    the development freeze, pinned by its manifest sha256; flashiness off. Refuses a development freeze
    without area or slope edges, or with a flashiness file (the decision assumed none: a new one is needed)."""
    constants = dev["manifest"]["constants"]["attribute_bin_edges"]
    for a in DEV_EDGE_ATTRIBUTES:
        if constants.get(a) is None:
            raise SealedEventScoresError(f"the development freeze has no {a}-bin edges")
    if dev["manifest"]["inputs"].get("flashiness") is not None or constants.get("flashiness") is not None:
        raise SealedEventScoresError("flashiness is off for sealed slots (Omri 2026-12-13, open point C), but the "
                                     "development freeze has flashiness bins: a new decision is needed")
    return {"area": constants["area"], "slope": constants["slope"], "flashiness": None}


def lift_share_acceptance(path, sha256: Optional[str], *, scope_id: str, thresholds: Mapping[str, Any],
                          dev: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Omri's acceptance of the slot's threshold table's q2-lifted share above 3 % (rule A4, Omri
    2026-12-13), or None without one. A JSON file pinned by ``sha256``: ``{"format":
    LIFT_SHARE_ACCEPTANCE_FORMAT, "scope_id", "thresholds_table_sha256", "observed_share", "omri_words",
    "date"}``, naming this scope and this table. It applies only to a table other than the development
    freeze's (that table's own acceptance is in the development freeze). The share itself is recomputed by the
    freeze on this table alone (``wy_rotation_event_scores.lift_share_check``), which refuses an
    ``observed_share`` that is not the table's."""
    if path is None and sha256 is None:
        return None
    if path is None or not sha256:
        raise SealedEventScoresError("the lift-share acceptance record and its sha256 go together")
    if thresholds["sha256"] == dev["manifest"]["inputs"]["thresholds"]["sha256"]:
        raise SealedEventScoresError("a lift-share acceptance record applies to a table other than the "
                                     "development freeze's; this slot uses that table")
    path = Path(path)
    if sha256_path(path) != str(sha256).lower():
        raise SealedEventScoresError(f"lift-share acceptance record {path}: sha256 differs from the pinned {sha256}")
    rec = sealed._read_json(path, "lift-share acceptance record")
    share = rec.get("observed_share")
    ok = (rec.get("format") == LIFT_SHARE_ACCEPTANCE_FORMAT and isinstance(share, (int, float))
          and not isinstance(share, bool) and math.isfinite(share) and 0 < share <= 1
          and str(rec.get("omri_words") or "").strip() and str(rec.get("date") or "").strip())
    if not ok:
        raise SealedEventScoresError(f"lift-share acceptance record {path} needs format "
                                     f"{LIFT_SHARE_ACCEPTANCE_FORMAT!r}, observed_share in (0, 1], omri_words and "
                                     "date")
    if rec.get("scope_id") != scope_id or rec.get("thresholds_table_sha256") != thresholds["sha256"]:
        raise SealedEventScoresError(f"lift-share acceptance record {path} names scope {rec.get('scope_id')!r} "
                                     f"and table {rec.get('thresholds_table_sha256')!r}, not this slot's "
                                     f"{scope_id!r} and {thresholds['sha256']!r}")
    return {"sha256": str(sha256).lower(), "observed_share": float(share), "omri_words": str(rec["omri_words"]),
            "date": str(rec["date"])}


def holdout_table(slot: str, receipt: Mapping[str, Any], path, sha256: Optional[str]) -> Optional[dict[str, Any]]:
    """The pinned held-out basin information table the freeze of a held-out slot reads (Omri 2026-12-13,
    "Separate held-out table"), or None for the development slot (which takes neither argument).

    For a held-out slot, ``path`` and ``sha256`` are required; ``sha256`` must be the one the claim's coverage
    check recorded in the receipt (``holdout_attribute_coverage``) for both area and slope, with the columns
    :data:`HOLDOUT_AREA_COLUMN` and :data:`HOLDOUT_SLOPE_COLUMN`, and the file must hash to it."""
    held_out = w.EVALUATION_SLOTS[slot]["scope_id"] == w.HOLDOUT_SCOPE_ID
    if not held_out:
        if path is not None or sha256 is not None:
            raise SealedEventScoresError(f"slot {slot}: a held-out basin information table applies to the held-out "
                                         "slots only; this slot uses the development freeze's basin files")
        return None
    if path is None or not sha256:
        raise SealedEventScoresError(f"slot {slot}: the freeze needs the pinned held-out basin information table "
                                     "and its sha256 (the file the claim's attribute coverage check used)")
    sha = str(sha256).lower()
    cov = receipt.get("holdout_attribute_coverage")
    if not isinstance(cov, Mapping):
        raise SealedEventScoresError(f"slot {slot}: the receipt has no held-out attribute coverage record")
    parts = {a: cov.get(a) if isinstance(cov.get(a), Mapping) else {} for a in ("area", "slope")}
    recorded = {a: (str(v.get("sha256") or "").lower(), v.get("column")) for a, v in parts.items()}
    expected = {"area": (sha, HOLDOUT_AREA_COLUMN), "slope": (sha, HOLDOUT_SLOPE_COLUMN)}
    if recorded != expected:
        raise SealedEventScoresError(f"slot {slot}: held-out table {sha} (area column {HOLDOUT_AREA_COLUMN}, slope "
                                     f"column {HOLDOUT_SLOPE_COLUMN}) is not the one the claim's coverage check "
                                     f"recorded in the receipt: {recorded}")
    path = Path(path)
    if not path.is_file() or sha256_path(path) != sha:
        raise SealedEventScoresError(f"held-out table {path}: missing, or its sha256 differs from the pinned {sha}")
    return {"path": path, "sha256": sha}


# ----------------------------------------------------------------------------- shared preparation

def _prepare(*, stage_id: str, slot: str, manifest: Mapping, scoring_procedure: Mapping, entry_point: str,
             dev_freeze_dir, dev_freeze_sha256: str) -> dict[str, Any]:
    """The checks both jobs share, in the order of the build plan, section 4. Nothing from the opening, the
    package or the slot's folder is read before ``verify_scope_for_scoring`` has passed."""
    scope = _check_slot(slot)
    record = sealed.verify_scope_for_scoring(stage_id, scope, scoring_procedure=scoring_procedure,
                                             entry_point=entry_point)
    pin = sealed.procedure_dev_freeze_pin(scoring_procedure)  # the claimed procedure's pin (Omri 2026-12-13)
    if str(dev_freeze_sha256).lower() != pin:
        raise SealedEventScoresError(f"development freeze {dev_freeze_sha256} is not the one the claimed scoring "
                                     f"procedure pins ({pin})")
    op = _check_opening(stage_id, slot, manifest, record)
    per_cycle = _check_slot_outputs(op, slot, manifest)
    summaries = _read_summaries(slot, per_cycle)
    population = _population(op, summaries)
    dev = _dev_freeze(dev_freeze_dir, dev_freeze_sha256)
    thresholds = _thresholds(op, slot, dev, population)
    return {"scope": scope, "record": record, "op": op, "per_cycle": per_cycle, "summaries": summaries,
            "population": population, "dev": dev, "thresholds": thresholds,
            "slot_record": slot_record(stage_id, slot, op, dev, thresholds)}


# ----------------------------------------------------------------------------- job 1: freeze

def freeze_slot(*, stage_id: str, slot: str, manifest: Mapping, scoring_procedure: Mapping, dev_freeze_dir,
                dev_freeze_sha256: str, workers: int = 1, lift_share_acceptance_path=None,
                lift_share_acceptance_sha256: Optional[str] = None, holdout_table_path=None,
                holdout_table_sha256: Optional[str] = None) -> dict[str, Any]:
    """Job 1 of a slot: the frozen floods and observed counts in ``<slot folder>.staging/frozen/``.

    ``holdout_table_path`` / ``_sha256`` (held-out slots only, required there): the pinned held-out basin
    information table, read as the freeze's basin table and slope file (:func:`holdout_table`).

    ``lift_share_acceptance_path`` / ``_sha256``: Omri's acceptance record of the slot's own threshold table's
    q2-lifted share above 3 % (rule A4; :func:`lift_share_acceptance`). Without it such a table stops the freeze.

    One event-score job per slot: the job holds ``<slot folder>.lock`` (beside the slot's folders; the score
    job takes the same lock) from just before it looks at the temporary folder until it ends, and a second
    freeze or score job on the same slot refuses while the lock is there. The lock is removed when the job
    ends, also when it fails with an error, so a retry after an ordinary crash is not blocked and sets the
    crashed attempt's folder aside as before. Only a job killed outright (out of time, node loss) leaves the
    lock behind; the refusal then names the lock's holder (job, host, pid, Slurm job id) and says how to clear
    it: confirm that no event-score job for the slot is still running, delete the lock file by hand and run
    the job again.

    Returns the frozen manifest's sha256 and the counts file's sha256 (the acknowledgement Omri gives to
    job 2 after seeing the counts)."""
    _check_slot(slot)
    p = _prepare(stage_id=stage_id, slot=slot, manifest=manifest, scoring_procedure=scoring_procedure,
                 entry_point=ENTRY_FREEZE, dev_freeze_dir=dev_freeze_dir, dev_freeze_sha256=dev_freeze_sha256)
    edges = _bin_edges(p["dev"])  # before anything is set aside or frozen (verify's scoring record is written)
    acceptance = lift_share_acceptance(lift_share_acceptance_path, lift_share_acceptance_sha256, scope_id=p["scope"],
                                       thresholds=p["thresholds"], dev=p["dev"])
    basins = holdout_table(slot, p["op"]["receipt"], holdout_table_path, holdout_table_sha256)
    paths = p["op"]["paths"]
    lock = paths["lock"]
    holder = _take_slot_lock(lock, slot, "freeze")
    try:
        return _freeze_locked(slot, p, paths, acceptance, edges, workers, basins)
    finally:
        _release_slot_lock(lock, holder)


def _freeze_locked(slot: str, p: Mapping[str, Any], paths: Mapping[str, Path], acceptance, edges,
                   workers: int, basins: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The part of the freeze job that runs under the slot's lock."""
    set_aside = None
    if paths["temp"].exists():
        if paths["scores"].exists():
            raise SealedEventScoresError(f"slot {slot}: {paths['temp']} holds scores; the freeze is done")
        if (paths["frozen"] / ev.FROZEN_MANIFEST).exists():
            raise SealedEventScoresError(f"slot {slot}: already frozen ({paths['frozen'] / ev.FROZEN_MANIFEST})")
        set_aside = _set_aside(paths["temp"], reason="freeze job ended without a frozen manifest", job="freeze")
    root = sealed.project_root()
    sealings = _sealings(slot, p["per_cycle"], p["summaries"], p["population"], root)
    data_dir, package_files = _package(p["op"], slot, p["per_cycle"])
    dm = p["dev"]["manifest"]
    di = dm["inputs"]
    policy = _resolve(di["selection_policy"]["path"], root)
    if sha256_path(policy) != di["selection_policy"]["sha256"]:
        raise SealedEventScoresError(f"selection policy {policy} differs from the development freeze's")
    accept = dm["lift_check"].get("accepted_share") if dm.get("lift_check") else None
    if p["thresholds"]["sha256"] != di["thresholds"]["sha256"]:
        # another table: its own share, computed on it alone; above 3 % only Omri's record lets it go on (A4)
        accept = None if acceptance is None else acceptance["observed_share"]
    if basins is None:  # the development slot: the development freeze's basin and slope files
        meta = {"basin_meta": _resolve(di["basin_meta"]["path"], root), "basin_meta_sha256": di["basin_meta"]["sha256"],
                "slope_path": _resolve(di["slope"]["path"], root), "slope_sha256": di["slope"]["sha256"],
                "slope_column": di["slope"]["column"]}
    else:  # a held-out slot: the one pinned held-out table (Omri 2026-12-13)
        meta = {"basin_meta": basins["path"], "basin_meta_sha256": basins["sha256"], "slope_path": basins["path"],
                "slope_sha256": basins["sha256"], "slope_column": HOLDOUT_SLOPE_COLUMN}
    paths["frozen"].mkdir(parents=True)
    out = ev.freeze(
        project_root=root, contract_path=next(iter(sealings.values()))["sealing"].contract_path, data_dir=data_dir,
        thresholds_path=p["thresholds"]["path"], thresholds_sha256=p["thresholds"]["sha256"],
        floor_mm_h=float(dm["constants"]["floor_mm_h"]),
        **meta, out_dir=paths["frozen"],
        flashiness_path=None, flashiness_sha256=None, flashiness_column=ev.DEFAULT_FLASHINESS_COLUMN,  # off (point C)
        selection_policy=policy, workers=workers,
        year_start_hours_are_gap=bool(dm["constants"]["year_start_hours_are_gap"]), accept_lift_share=accept,
        slot={"population": p["population"], "cycles": sealings, "package_files": package_files,
              "scoring_record": p["record"], "attribute_bin_edges": edges,
              "record": {**p["slot_record"], LIFT_SHARE_ACCEPTANCE_KEY: acceptance}})
    return {"frozen_dir": paths["frozen"], "manifest_sha256": out["manifest_sha256"],
            "counts_sha256": out["manifest"]["outputs"][ev.FROZEN_COUNTS_CSV],
            "n_small_cells": out["manifest"]["n_small_cells"], "n_cells": out["manifest"]["n_cells"],
            "set_aside": None if set_aside is None else set_aside.as_posix(), "scoring_record": p["record"]}


# ----------------------------------------------------------------------------- job 2: score and compare

def score_slot(*, stage_id: str, slot: str, manifest: Mapping, scoring_procedure: Mapping, dev_freeze_dir,
               dev_freeze_sha256: str, ack_counts_sha256: Optional[str],
               series_reader: Optional[Callable] = None) -> dict[str, Any]:
    """Job 2 of a slot: score the five cycles against the slot's freeze, compare, write the closing record
    and move the temporary folder into place as the slot's final folder.

    ``ack_counts_sha256``: Omri's acknowledgement of the frozen counts (choice 6), always required.
    ``series_reader``: the reader of the finalised opening's result files; ``None`` (the default) is the
    reviewed reader ``wy_rotation_scoring.sealed_period_series`` (interface point A, option (i), Omri
    2026-12-13). Another reader is for tests only. Either way the cycles run inside
    ``nh_raw_space_evaluation.finalised_opening_reads`` with this job's scoring record.

    The job holds the slot's lock (``<slot folder>.lock``, shared with the freeze job; see
    :func:`freeze_slot`) from just before it looks at the frozen folder until it ends, with the same
    behaviour: a second job on the slot refuses, an ordinary crash clears the lock, and a lock left by a killed
    job is named with the way to clear it."""
    _check_slot(slot)
    reader = sc.sealed_period_series if series_reader is None else series_reader
    if not ack_counts_sha256:
        raise SealedEventScoresError(f"slot {slot}: the score job needs the acknowledgement of the frozen counts "
                                     "(their sha256; choice 6)")
    p = _prepare(stage_id=stage_id, slot=slot, manifest=manifest, scoring_procedure=scoring_procedure,
                 entry_point=ENTRY_SCORE, dev_freeze_dir=dev_freeze_dir, dev_freeze_sha256=dev_freeze_sha256)
    paths = p["op"]["paths"]
    lock = paths["lock"]
    holder = _take_slot_lock(lock, slot, "score")
    try:
        return _score_locked(stage_id, slot, p, paths, ack_counts_sha256, reader)
    finally:
        _release_slot_lock(lock, holder)


def _score_locked(stage_id: str, slot: str, p: Mapping[str, Any], paths: Mapping[str, Path],
                  ack_counts_sha256: str, reader: Callable) -> dict[str, Any]:
    """The part of the score job that runs under the slot's lock."""
    fm = paths["frozen"] / ev.FROZEN_MANIFEST
    if not paths["temp"].is_dir() or not fm.is_file():
        raise SealedEventScoresError(f"slot {slot}: nothing frozen ({fm} missing); run the freeze job first")
    fm_sha = sha256_path(fm)
    frozen = ev.load_frozen(paths["frozen"], fm_sha)
    m = frozen["manifest"]
    frozen_slot = dict(m.get("slot") or {})
    acceptance = frozen_slot.pop(LIFT_SHARE_ACCEPTANCE_KEY, None)
    if {k: v for k, v in frozen_slot.items() if k != "water_years"} != p["slot_record"]:
        raise SealedEventScoresError(f"slot {slot}: the freeze was made for other inputs than this job's")
    counts_sha = m["outputs"][ev.FROZEN_COUNTS_CSV]
    if ack_counts_sha256.lower() != counts_sha:
        raise SealedEventScoresError(f"slot {slot}: the acknowledgement {ack_counts_sha256} is not the frozen "
                                     f"counts' sha256 {counts_sha}")
    floor = float(p["dev"]["manifest"]["constants"]["floor_mm_h"])
    if float(m["constants"]["floor_mm_h"]) != floor:
        raise SealedEventScoresError(f"slot {slot}: the frozen floor {m['constants']['floor_mm_h']} is not the "
                                     f"development floor {floor}")
    set_aside = []
    if paths["scores"].exists():
        set_aside.append(_set_aside(paths["scores"], reason="score job ended before the slot was moved into "
                                                            "place", job="score").name)
    root = sealed.project_root()
    sealings = _sealings(slot, p["per_cycle"], p["summaries"], p["population"], root)
    _data_dir, package_files = _package(p["op"], slot, p["per_cycle"])
    paths["scores"].mkdir()
    score_paths = []
    with nre.finalised_opening_reads(stage_id=stage_id, scope_id=p["scope"], scoring_record=p["record"]):
        for k in CYCLES:
            c = p["per_cycle"][k]
            r = ev.score_cycle(
                cycle=k, frozen_dir=paths["frozen"], frozen_manifest_sha256=fm_sha, assessment_scores=c["summary"],
                assessment_scores_sha256=c["summary_sha256"], out_dir=paths["scores"], project_root=root,
                small_cells_ack=ack_counts_sha256, expected_floor_mm_h=floor,
                slot={"water_year": sealings[k]["water_year"], "run_dirs": c["run_dirs"],
                      "sealing_identity": hs.sealing_identity, "series_reader": reader,
                      "package_files": package_files, "record": p["slot_record"]})
            score_paths.append(r["path"])
    cmp_ = ev.compare(frozen_dir=paths["frozen"], frozen_manifest_sha256=fm_sha, score_paths=score_paths,
                      out_dir=paths["compare"], expected_floor_mm_h=floor,
                      slot={"record": p["slot_record"], "one_year": one_year(slot),
                            "water_years": {k: s["water_year"] for k, s in sealings.items()}})
    outputs = {q.relative_to(paths["temp"]).as_posix(): sha256_path(q) for q in sorted(paths["temp"].rglob("*"))
               if q.is_file() and not any(part.startswith(SCORES_DIR + FAILED_SUFFIX)
                                          for part in q.relative_to(paths["temp"]).parts)}
    closing = {"schema": "flashnh_sealed_event_scores_written", "version": SEALED_EVENT_SCORES_VERSION,
               **p["slot_record"], "head": p["record"]["head"], "frozen_manifest_sha256": fm_sha,
               "acknowledged_counts_sha256": counts_sha, LIFT_SHARE_ACCEPTANCE_KEY: acceptance,
               "scoring_record": p["record"],
               "outputs_sha256": outputs, "set_aside": set_aside, "written_at_utc": _utc_now()}
    sealed._exclusive_write(paths["temp"] / w.EVENT_SCORES_RECORD_NAME, closing, "event-score closing record")
    if paths["final"].exists():
        raise SealedEventScoresError(f"slot {slot}: {paths['final']} appeared during the job")
    sealed._rename_folder(paths["temp"], paths["final"])
    return {"final": paths["final"], "comparison_sha256": cmp_["sha256"], "n_outputs": len(outputs),
            "set_aside": set_aside, "scoring_record": p["record"]}
