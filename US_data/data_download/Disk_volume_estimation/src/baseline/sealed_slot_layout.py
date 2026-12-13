"""Where the sealed evaluation slots and their event scores live (layout only).

Moved out of :mod:`wy2026_opening` (review 2026-12-13, F1; Omri 2026-12-13):
the sealed event-score entry and the opening's hour-based scorer import only
these pieces, so only this small module is frozen in the scoring procedure
(``sealed_scope_opening.MIN_SCORING_FILES``), not the opening runner's code.
:mod:`wy2026_opening` re-exports every name, so its callers are unchanged.

What is here: the evaluation slots and their short folder names, the NH
period the opening writes, the event-score folder names, the run folder name
of one run, the runs of a checkpoint manifest, and
:func:`event_score_inputs` (what the event-score job reads for one slot).
Nothing here reads a flow or prediction value.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from . import sealed_scope_opening as sealed
from . import wy_rotation_split as split

SCOPE_ID = "wy2026_development"
WY2026 = split.TEST_WATER_YEAR
OPENING_NH_PERIOD = "test"

HOLDOUT_SCOPE_ID = "spatial_holdout_nonca"
HOLDOUT_LIST_NAME = "spatial_holdout_nonca.txt"
# Where each run is evaluated when its scope is opened: (scope, test period, basins).
# The held-out slots exist only if Omri keeps them (design note question B1).
EVALUATION_SLOTS = {
    "dev_wy2026": {"scope_id": SCOPE_ID, "period": "wy2026", "basins": "development (the run's own list)"},
    "holdout_rotation_year": {"scope_id": HOLDOUT_SCOPE_ID, "period": "rotation_years",
                              "basins": HOLDOUT_LIST_NAME},
    "holdout_wy2026": {"scope_id": HOLDOUT_SCOPE_ID, "period": "wy2026", "basins": HOLDOUT_LIST_NAME},
}
if {v["scope_id"] for v in EVALUATION_SLOTS.values()} != set(sealed.SEALED_SCOPES):
    raise ImportError("evaluation slots do not cover exactly the sealed scopes")

# Event scores (question (f) = (b)): written once per slot, next to (never
# inside) the finalised opening folder, whose outputs manifest is already
# sealed. One folder per slot, <scope>/event_scores/<slot folder>/, each with
# its own closing record (choice 3 of 2026-12-08); each written into a
# temporary <slot folder>.staging and moved into place at the end (choice 2).
EVENT_SCORES_DIR = "event_scores"
EVENT_SCORES_RECORD_NAME = "EVENT_SCORES_WRITTEN.json"
EVENT_SCORES_TEMP_SUFFIX = ".staging"


class Wy2026OpeningError(RuntimeError):
    """Raised whenever a WY2026 opening step must refuse."""


SLOT_DIRS = {"dev_wy2026": "dev26", "holdout_rotation_year": "horot", "holdout_wy2026": "ho26"}
if set(SLOT_DIRS) != set(EVALUATION_SLOTS):
    raise ImportError("every evaluation slot needs a short folder name")


def run_folder_name(run: Mapping) -> str:
    """Short folder name of one run (paths stay well under the Windows limit):
    ``c<cycle>_base`` or ``c<cycle>_l<lambda>``; the full run id is in the
    folder manifest."""
    if run["family"] == "base":
        return f"c{int(run['cycle'])}_base"
    if run["family"] == "magw":
        return f"c{int(run['cycle'])}_l{float(run['lambda']):g}"
    raise Wy2026OpeningError(f"{run['run_id']}: unknown family {run['family']!r}")


def runs_from_manifest(manifest: Mapping) -> list[dict]:
    """One entry per run: cycle, run_id, family, lambda, nh_run_dir, sorted epochs."""
    runs: dict[tuple, dict] = {}
    for r in manifest["evaluations"]:
        run = runs.setdefault((r["cycle"], r["run_id"]), {k: r[k] for k in ("cycle", "run_id", "family",
                                                                            "lambda", "nh_run_dir")} | {"epochs": []})
        run["epochs"].append(r["epoch"])
    return [dict(v, epochs=sorted(v["epochs"])) for _, v in sorted(runs.items())]


# --------------------------------------------------------------------------- event-score plug-in

def event_scores_slot_dir(stage_id: str, slot: str) -> Path:
    """The final event-score folder of one slot:
    ``<scope>/event_scores/<slot folder>/`` (Omri 2026-12-08, sealed
    event-score design choice 3: one folder per slot)."""
    if slot not in EVALUATION_SLOTS:
        raise Wy2026OpeningError(f"unknown evaluation slot {slot!r}")
    return sealed.scope_root(stage_id, EVALUATION_SLOTS[slot]["scope_id"]) / EVENT_SCORES_DIR / SLOT_DIRS[slot]


def event_score_inputs(manifest: Mapping, *, stage_id: str, slot: str) -> dict:
    """What the event-score job reads for one slot.

    Omri 2026-12-06, question (f) = (b): the event scores run **after** the
    opening is finalised, as a separate small CPU job (the hour-based scores
    stay inside the opening job). Its first call must be
    ``sealed_scope_opening.verify_scope_for_scoring(stage_id, scope_id,
    scoring_procedure=..., entry_point=...)``, which refuses unless the scope
    was claimed, the scoring files equal the frozen procedure and the frozen
    threshold table is unchanged, and writes a scoring record. Then it checks
    the rest of ``must_verify`` and reads only the checksummed predictions in
    the finalised ``opening/`` folder.

    Each slot has its own event-score folder,
    ``<scope>/event_scores/<slot folder>/`` beside ``opening/`` (never inside
    it), with its own closing record of HEAD, the procedure sha256 and every
    output's sha256; each slot runs, fails and reruns on its own (Omri
    2026-12-08, sealed event-score design choice 3). A slot's outputs are
    written into the temporary ``<slot folder>.staging`` and moved into place
    at the end; the job refuses if that slot's final folder exists (choice 2).
    A failed event-score job (no final folder for its slot) is a technical
    rerun on the same locked predictions, not a second opening; the temporary
    folder it left is set aside, never read as output, except that the score
    job of the same slot reads its own frozen inputs from ``staging/frozen/``
    after Omri's acknowledgement (review 2026-12-13, finding 7). Each scope has its own opening (opened when ready,
    independently of the other scope); the two are reported separately, never
    pooled.

    Omri 2026-12-08 (sealed event-score design, choice 1): the job reads the
    slot's package again, after ``verify_scope_for_scoring``. ``package_files``
    says where: the receipt's ``slot_packages[slot]`` names the package and
    its ``package_files[<package>]`` lists every file with the sha256 hashed
    before the claim; each file is checked against it before it is read, and
    the result files' observed series against the package hour by hour."""
    out_dir = event_scores_slot_dir(stage_id, slot)  # refuses an unknown slot
    scope = EVALUATION_SLOTS[slot]["scope_id"]
    root = sealed.scope_root(stage_id, scope)
    base = root / sealed.FINAL_NAME / SLOT_DIRS[slot]
    runs = {(r["cycle"], r["run_id"]): run_folder_name(r) for r in runs_from_manifest(manifest)}
    return {
        "slot": slot, "scope_id": scope, "stage_id": stage_id,
        "first_call": "sealed_scope_opening.verify_scope_for_scoring",
        "runs_after": "finalise_scope_opening (separate CPU job; question (f) = (b))",
        "event_scores_set_dir": (root / EVENT_SCORES_DIR).as_posix(),
        "event_scores_dir": out_dir.as_posix(),
        "event_scores_temp_dir": (out_dir.parent / f"{out_dir.name}{EVENT_SCORES_TEMP_SUFFIX}").as_posix(),
        "event_scores_record": (out_dir / EVENT_SCORES_RECORD_NAME).as_posix(),
        "event_scores_record_fields": ["head", "procedure_sha256", "outputs_sha256"],
        "rerun_rule": "one folder per slot (choice 3): this slot's outputs are written into event_scores_temp_dir "
                      "and moved into place as event_scores_dir at the end; a job refuses if this slot's "
                      "event_scores_dir exists, so a failed job (no final folder for this slot) reruns on the "
                      "same locked predictions, without touching another slot's folder (Omri 2026-12-08, "
                      "choices 2 and 3)",
        "receipt": (root / sealed.RECEIPT_NAME).as_posix(),
        "thresholds_record": (root / sealed.THRESHOLDS_NAME).as_posix(),
        "thresholds_table": (root / sealed.THRESHOLDS_TABLE_NAME).as_posix(),
        "outputs_manifest": (root / sealed.FINAL_NAME / sealed.OUTPUTS_MANIFEST_NAME).as_posix(),
        "must_verify": ["first call: verify_scope_for_scoring (receipt, scoring files, scoring procedure, "
                        "threshold table; writes a scoring record)",
                        "receipt names the manifest sha256 below",
                        "opening finalised (final folder present, staging absent)",
                        "every prediction file sha256 equals the outputs manifest",
                        "eligibility table sha256 equals the outputs manifest",
                        "every package file read: its sha256 equals the receipt's package_files entry "
                        "(before it is read); the result files' observed series equal the package's, hour by hour",
                        "the package's gap-hour file masks/gap_timestamps.json: its sha256 equals the receipt's "
                        "package_files[<package>]['package_level_files'] entry before it is read",
                        "this slot's event_scores_dir does not exist before writing; outputs written into "
                        "event_scores_temp_dir with this slot's record (HEAD, procedure sha256, output sha256s), "
                        "then moved into place as event_scores_dir; no other slot's folder is read or written"],
        "manifest_sha256": manifest["checksum_sha256"],
        "package_files": {"receipt": (root / sealed.RECEIPT_NAME).as_posix(),
                          "package": f"receipt['slot_packages'][{slot!r}]",
                          "files": "receipt['package_files'][<package>]['files']: basin -> relative_path, sha256",
                          "package_level_files": "receipt['package_files'][<package>]['package_level_files']: "
                                                 "relative_path -> sha256 (the gap-hour file "
                                                 "masks/gap_timestamps.json)",
                          "package_dir": "receipt['package_dirs'][<package>]"},
        "predictions": [{"evaluation_id": r["evaluation_id"], "roles": r["roles"],
                         "path": (base / "runs" / runs[(r["cycle"], r["run_id"])] / "test"
                                  / f"model_epoch{r['epoch']:03d}" / sealed.PREDICTION_FILE_NAME).as_posix()}
                        for r in manifest["evaluations"]],
    }
