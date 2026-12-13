"""Score-blind preparation for opening the protected test year (WY2026) once.

Design note: ``.scratch_local/wy2026_setup_20261206/DESIGN_WY2026.md``.
PREPARED FOR REVIEW ONLY -- nothing here reads a WY2026 flow or prediction
value. The loader reads WY2026 (test period only) solely in the opening mode
of the shared sealing code (``nh_raw_space_evaluation.SEALED_OPENING_CONFIG_KEY``,
Omri 2026-12-06, Q3 = B-Q3 = (a)), which re-derives this contract and checks
its pinned checksum; :func:`opening_run_folder_plan` sets that key.

What is here:

* :func:`build_opening_contract` / :func:`verify_opening_contract` -- a
  separate one-time contract derived from the frozen split contract v001
  (which it never edits): the WY2026 observation window, the frozen training
  and checkpoint windows of each cycle, and an upper bound lifted to
  2026-09-30 23:00 for the NH test period only;
* :func:`build_checkpoint_manifest` / :func:`verify_checkpoint_manifest` --
  the scored set (every stage-C pick of both arms, overall and per lambda),
  deduplicated to distinct (run, epoch) evaluations, pinned to the pick
  records' sha256;
* :func:`training_exposure_table` -- which water years each cycle trained,
  picked and was assessed on;
* the one-time guard is not here: :mod:`sealed_scope_opening` opens each
  sealed scope once per model stage, independently in time, all scored by one
  frozen scoring procedure (Omri 2026-12-06); this contract is its
  ``wy2026_development`` scope;
* :func:`history_valid` / :func:`wy2026_history_valid` -- the score-blind part
  of the eligibility (input windows free of forcing gaps), from gap timestamps;
* :data:`EVALUATION_SLOTS`, :func:`opening_run_folder_plan` /
  :func:`materialise_opening_run_folder` -- a separate folder per run and slot,
  only inside the claimed staging folder of the slot's scope
  (development basins on WY2026; held-out basins on the rotation years and on
  WY2026), checkpoint copies verified by sha256, the run's own path entries,
  test dates and (held-out slots) test basin list rewritten; the real run
  folders are only read;
* :func:`event_score_inputs` -- what the later event-score run must verify,
  per slot. Omri 2026-12-06, question (f) = (b): event scores run after the
  opening is finalised, as a separate small CPU job on the locked predictions;
  hour-based scores stay inside the opening job.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import pandas as pd
import yaml

from .atomic_shard_store import canonical_json_sha256, sha256_path
from .devpop_common120_audit_contract import canonical_membership_sha256
from . import sealed_scope_opening as sealed
from . import wy_rotation_split as split

SCOPE_ID = "wy2026_development"
OPENING_CONTRACT_ID = "flashnh_wy2026_opening_v001"
OPENING_SCHEMA_VERSION = 1
OPENING_STATUS = "ONE_TIME_OPENING"
FROZEN_SPLIT_CHECKSUM = "125b071b261fcc8a0bbb50254dc3babf9ad0eb2cb3b15e804910ff66d7422983"

WY2026 = split.TEST_WATER_YEAR
WY2026_FIRST_HOUR = pd.Timestamp("2025-10-01 00:00:00")
WY2026_LAST_HOUR = pd.Timestamp("2026-09-30 23:00:00")
OPENING_UPPER_BOUND = WY2026_LAST_HOUR  # test period only
WY2026_NH_DATES = {"test_start_date": "01/10/2025", "test_end_date": "30/09/2026"}
OPENING_NH_PERIOD = "test"

MANIFEST_ID = "flashnh_wy2026_checkpoint_manifest_v001"
MANIFEST_SCHEMA_VERSION = 1
FAMILIES = ("base", "magw")
RULES = ("nse", "flood")
LAMBDAS = (0.5, 2.0, 8.0)
BUDGET_EPOCHS = 12
N_CYCLES = 5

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

RUN_FOLDER_MANIFEST_NAME = sealed.RUN_FOLDER_MANIFEST_NAME  # the retry allow-list names it too
# Event scores (question (f) = (b)): written once per slot, next to (never
# inside) the finalised opening folder, whose outputs manifest is already
# sealed. One folder per slot, <scope>/event_scores/<slot folder>/, each with
# its own closing record (choice 3 of 2026-12-08); each written into a
# temporary <slot folder>.staging and moved into place at the end (choice 2).
EVENT_SCORES_DIR = "event_scores"
EVENT_SCORES_RECORD_NAME = "EVENT_SCORES_WRITTEN.json"
EVENT_SCORES_TEMP_SUFFIX = ".staging"
TRAIN_DATA = "train_data"
SCALER_FILE = "train_data/train_data_scaler.yml"
TRAIN_SEALING_RECEIPT = "train_data/flashnh_split_sealing_train.json"
MAGNITUDE_WEIGHTS = "train_data/flashnh_magnitude_weights.json"
# Config entries the opening rewrites; everything else is kept byte-for-value.
# ``flashnh_sealed_opening`` names the slot: the loader reads the opened test
# period only under it (nh_raw_space_evaluation.SEALED_OPENING_CONFIG_KEY).
# ``flashnh_sealed_opening_stage`` names the stage of the claimed opening: the
# loader and scorer refuse the run folder unless it lies inside that opening's
# staging folder and the opening is not finalised (review 2026-12-07).
REWRITTEN_CONFIG_KEYS = ("test_start_date", "test_end_date", "data_dir", "run_dir", "train_dir", "img_log_dir",
                         "flashnh_sealed_opening", "flashnh_sealed_opening_stage")
# Config entries no caller-supplied extra may touch (model, data, split and training identity).
PROTECTED_CONFIG_KEYS = frozenset({
    "train_start_date", "train_end_date", "validation_start_date", "validation_end_date",
    "flashnh_rotation_cycle", "flashnh_split_contract", "seq_length", "predict_last_n", "target_variables",
    "dynamic_inputs", "static_attributes", "hidden_size", "model", "loss", "train_basin_file",
    "validation_basin_file", "test_basin_file", "experiment_name", "seed", "epochs",
    *REWRITTEN_CONFIG_KEYS})

_TS = split._TS_FORMAT


class Wy2026OpeningError(RuntimeError):
    """Raised whenever a WY2026 opening step must refuse."""


# --------------------------------------------------------------------------- helpers

def _ts(t: pd.Timestamp) -> str:
    return pd.Timestamp(t).strftime(_TS)


def _window(first: pd.Timestamp, last: pd.Timestamp) -> dict:
    return {"first_utc": _ts(first), "last_utc": _ts(last),
            "n_hours": int((pd.Timestamp(last) - pd.Timestamp(first)) / pd.Timedelta(hours=1)) + 1}


def _read_json(path, what: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
    except (OSError, ValueError) as exc:
        raise Wy2026OpeningError(f"cannot read {what} {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise Wy2026OpeningError(f"{what} {path} is not a JSON object")
    return obj


def _dump(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def _with_checksum(body: dict) -> dict:
    out = dict(body)
    out["checksum_sha256"] = canonical_json_sha256(body)
    return out


def _check_checksum(obj: Mapping, what: str) -> str:
    if not isinstance(obj, Mapping) or "checksum_sha256" not in obj:
        raise Wy2026OpeningError(f"{what} has no checksum_sha256")
    body = {k: v for k, v in obj.items() if k != "checksum_sha256"}
    got = canonical_json_sha256(body)
    if got != obj["checksum_sha256"]:
        raise Wy2026OpeningError(f"{what} checksum mismatch: stored {obj['checksum_sha256']}, computed {got}")
    return got


def _frozen_split_contract(split_contract: Optional[dict]) -> dict:
    contract = split.build_split_contract() if split_contract is None else split_contract
    split.verify_split_contract(contract)  # refuses anything but the exact v001 derivation
    if contract.get("checksum_sha256") != FROZEN_SPLIT_CHECKSUM:
        raise Wy2026OpeningError(f"split contract checksum {contract.get('checksum_sha256')} is not the "
                                 f"frozen v001 checksum {FROZEN_SPLIT_CHECKSUM}")
    return contract


# --------------------------------------------------------------------------- opening contract

def build_opening_contract(split_contract: Optional[dict] = None) -> dict:
    """The one-time WY2026 opening contract, derived from the frozen split
    contract v001 (verified, never edited)."""
    frozen = _frozen_split_contract(split_contract)
    lead = int(frozen["conventions"]["lead_hours"])
    test_window = _window(WY2026_FIRST_HOUR, WY2026_LAST_HOUR)
    frozen_test = frozen["test_water_year"]
    if int(frozen_test["water_year"]) != WY2026 or frozen_test["target_window"] != test_window:
        raise Wy2026OpeningError("the frozen contract's protected test year is not WY2026 "
                                 f"{test_window}: {frozen_test}")
    if pd.Timestamp(frozen["observation_upper_bound_utc"].rstrip("Z")) >= WY2026_FIRST_HOUR:
        raise Wy2026OpeningError("the frozen observation upper bound already reaches WY2026")
    cycles = []
    for c in frozen["cycles"]:
        cycles.append({
            "cycle": int(c["cycle"]), "train_wys": list(c["train_wys"]), "checkpoint_wy": int(c["checkpoint_wy"]),
            "assessment_wy": int(c["assessment_wy"]),
            "frozen_nh_dates": dict(c["nh_dates"]),
            "opening_nh_dates": {**{k: c["nh_dates"][k] for k in ("train_start_date", "train_end_date",
                                                                  "validation_start_date", "validation_end_date")},
                                 **WY2026_NH_DATES},
            "train_readable_observation_windows": c["periods"]["train"]["readable_observation_windows"],
            "validation_readable_observation_windows": c["periods"]["validation"]["readable_observation_windows"],
        })
    body = {
        "scope_id": SCOPE_ID,
        "contract_id": OPENING_CONTRACT_ID,
        "schema_version": OPENING_SCHEMA_VERSION,
        "status": OPENING_STATUS,
        "decision_ref": "docs/decision_log.md 2026-11-18 and 2026-12-02 (WY2026 opened once); "
                        "design note .scratch_local/wy2026_setup_20261206/DESIGN_WY2026.md, approved by Omri "
                        "2026-12-06 (Q1-Q12; entry drafted in DECISION_LOG_DRAFT_wy2026_setup.md)",
        "frozen_split_contract": {"contract_id": frozen["contract_id"],
                                  "checksum_sha256": frozen["checksum_sha256"]},
        "lead_hours": lead,
        "conventions": {
            "timezone": frozen["conventions"]["timezone"],
            "role_assignment": frozen["conventions"]["role_assignment"],
            "nh_date_resolution": frozen["conventions"]["nh_date_resolution"],
            "opening_scope": "only the NH test period reads WY2026 observations; train and validation "
                             "observations stay sealed exactly as in the frozen contract, including its "
                             "upper bound",
            "one_time": "opened once per model stage, guarded by an exclusive-create receipt written before "
                        "any value of this scope is read; scored by the stage's frozen scoring procedure, "
                        "identical to the spatial-holdout scope's",
        },
        "basin_population": frozen["basin_population"],
        "frozen_observation_upper_bound_utc": frozen["observation_upper_bound_utc"],
        "test_period": {
            "nh_period": OPENING_NH_PERIOD,
            "water_year": WY2026,
            "nh_dates": dict(WY2026_NH_DATES),
            "readable_observation_windows": [test_window],
            "admitted_target_windows": [_window(WY2026_FIRST_HOUR + pd.Timedelta(hours=lead), WY2026_LAST_HOUR)],
            "boundary_unadmitted_target_hours": {str(WY2026): lead},
            "observation_upper_bound_utc": _ts(OPENING_UPPER_BOUND),
        },
        "cycles": cycles,
    }
    return _with_checksum(body)


def verify_opening_contract(contract: dict, split_contract: Optional[dict] = None) -> dict:
    """Refuse unless ``contract`` is exactly the derivation of the frozen
    split contract (checksum included)."""
    _check_checksum(contract, "opening contract")
    expected = build_opening_contract(split_contract)
    if contract != expected:
        diff = sorted(k for k in set(contract) | set(expected) if contract.get(k) != expected.get(k))
        raise Wy2026OpeningError(f"opening contract differs from the frozen derivation in {diff}")
    return contract


# --------------------------------------------------------------------------- checkpoint manifest

def _lam_key(lam) -> str:
    return f"{float(lam):g}"


def lambda_role(lam: float, rule: str) -> str:
    """Stage-C role label (same format as ``wy_rotation_assessment.lambda_role``)."""
    return f"magw_l{float(lam):g}_{rule}"


def _check_pick_record(rec: Mapping, *, cycle: int, family: str, path) -> None:
    if rec.get("cycle") != cycle or rec.get("family") != family:
        raise Wy2026OpeningError(f"{path}: cycle/family {rec.get('cycle')}/{rec.get('family')}, "
                                 f"expected {cycle}/{family}")
    if rec.get("period") != "validation":
        raise Wy2026OpeningError(f"{path}: picks are not from the checkpoint year (period {rec.get('period')})")
    if rec.get("budget_epochs") != BUDGET_EPOCHS:
        raise Wy2026OpeningError(f"{path}: budget {rec.get('budget_epochs')}, expected {BUDGET_EPOCHS}")


def _check_epoch(epoch, path) -> int:
    if not isinstance(epoch, int) or isinstance(epoch, bool) or not 1 <= epoch <= BUDGET_EPOCHS:
        raise Wy2026OpeningError(f"{path}: epoch {epoch!r} outside 1..{BUDGET_EPOCHS}")
    return epoch


def _cycle_picks(cycle: int, inputs_dir: Path) -> tuple[list, dict]:
    """(picks, sources) of one cycle: every role -> (run_id, family, lambda, epoch)."""
    stage_c = _read_json(inputs_dir / "stage_c_inputs_manifest.json", "stage-C inputs manifest")
    if stage_c.get("cycle") != cycle:
        raise Wy2026OpeningError(f"{inputs_dir}: stage-C inputs manifest is for cycle {stage_c.get('cycle')}")
    sources = {"stage_c_inputs_manifest.json": sha256_path(inputs_dir / "stage_c_inputs_manifest.json")}
    picks = []
    for family in FAMILIES:
        name = f"checkpoint_picks_{family}.json"
        path = inputs_dir / name
        sha = sha256_path(path)
        pinned = stage_c.get("files", {}).get(name, {}).get("sha256")
        if sha != pinned:
            raise Wy2026OpeningError(f"{path}: sha256 {sha} is not the stage-C input's {pinned}")
        sources[name] = sha
        rec = _read_json(path, "pick record")
        _check_pick_record(rec, cycle=cycle, family=family, path=path)
        run_by_lambda = {_lam_key(r["lambda"]): r["run_id"] for r in rec.get("runs", [])}
        for rule in RULES:
            p = rec["picks"][rule]
            run_id = p["run_id"]
            if f"__cycle{cycle}__" not in run_id:
                raise Wy2026OpeningError(f"{path}: pick {family}/{rule} run {run_id} is not a cycle-{cycle} run")
            if run_by_lambda.get(_lam_key(p["lambda"])) != run_id:
                raise Wy2026OpeningError(f"{path}: pick {family}/{rule} run {run_id} is not the record's "
                                         f"lambda-{_lam_key(p['lambda'])} run")
            picks.append({"role": f"{family}_{rule}", "run_id": run_id, "family": family,
                          "lambda": float(p["lambda"]), "epoch": _check_epoch(p["epoch"], path)})
        if family == "base":
            if rec.get("per_lambda_picks") or any(float(r["lambda"]) != 0.0 for r in rec["runs"]) \
                    or len(rec["runs"]) != 1:
                raise Wy2026OpeningError(f"{path}: the baseline record must hold exactly one lambda-0 run")
            continue
        if sorted(rec["per_lambda_picks"]) != sorted(_lam_key(x) for x in LAMBDAS) \
                or sorted(run_by_lambda) != sorted(_lam_key(x) for x in LAMBDAS):
            raise Wy2026OpeningError(f"{path}: per-lambda picks/runs are not lambda {LAMBDAS}")
        for lam_key, by_rule in sorted(rec["per_lambda_picks"].items()):
            for rule in RULES:
                p = by_rule[rule]
                picks.append({"role": lambda_role(float(lam_key), rule), "run_id": run_by_lambda[lam_key],
                              "family": family, "lambda": float(lam_key), "epoch": _check_epoch(p["epoch"], path)})
        for rule in RULES:  # the overall pick must be one of its lambda's own picks
            overall = rec["picks"][rule]
            own = rec["per_lambda_picks"][_lam_key(overall["lambda"])][rule]
            if own["epoch"] != overall["epoch"]:
                raise Wy2026OpeningError(f"{path}: overall {rule} pick (lambda {overall['lambda']}, epoch "
                                         f"{overall['epoch']}) is not that lambda's own pick (epoch {own['epoch']})")
    return picks, sources


def build_checkpoint_manifest(inputs_root, recheck_root) -> dict:
    """The WY2026 scored set from the frozen stage-C inputs.

    ``inputs_root``: holds ``cycle<k>/inputs/`` (the stage-C input copies:
    pick records and ``stage_c_inputs_manifest.json``). ``recheck_root``:
    holds ``cycle<k>.json`` (the score-blind recheck, source of each run's NH
    folder on Moriah and of the epochs stage C evaluated). Pick values
    (checkpoint-year scores) are not copied."""
    inputs_root, recheck_root = Path(inputs_root), Path(recheck_root)
    evaluations: dict[tuple, dict] = {}
    sources: dict[str, dict] = {}
    n_picks = 0
    for cycle in range(1, N_CYCLES + 1):
        picks, cyc_sources = _cycle_picks(cycle, inputs_root / f"cycle{cycle}" / "inputs")
        recheck_path = recheck_root / f"cycle{cycle}.json"
        recheck = _read_json(recheck_path, "score-blind recheck")
        if recheck.get("cycle") != cycle or recheck.get("all_as_expected") is not True:
            raise Wy2026OpeningError(f"{recheck_path}: not an all-as-expected recheck of cycle {cycle}")
        cyc_sources[f"recheck/cycle{cycle}.json"] = sha256_path(recheck_path)
        sources[f"cycle{cycle}"] = cyc_sources
        n_picks += len(picks)
        per_run_epochs: dict[str, set] = {}
        for p in picks:
            key = (cycle, p["run_id"], p["epoch"])
            run = recheck["runs"].get(p["run_id"])
            if run is None:
                raise Wy2026OpeningError(f"{recheck_path}: no entry for picked run {p['run_id']}")
            ev = evaluations.setdefault(key, {"cycle": cycle, "run_id": p["run_id"], "family": p["family"],
                                              "lambda": p["lambda"], "epoch": p["epoch"],
                                              "nh_run_dir": run["nh_run_dir"], "roles": []})
            ev["roles"].append(p["role"])
            per_run_epochs.setdefault(p["run_id"], set()).add(p["epoch"])
        for run_id, epochs in per_run_epochs.items():
            stage_c_epochs = set(recheck["runs"][run_id].get("evaluated_epochs_stage_c", []))
            if epochs != stage_c_epochs:
                raise Wy2026OpeningError(f"{recheck_path}: run {run_id}: picked epochs {sorted(epochs)} differ "
                                         f"from the epochs stage C evaluated {sorted(stage_c_epochs)}")
    rows = []
    for key in sorted(evaluations):
        ev = evaluations[key]
        ev["roles"] = sorted(ev["roles"])
        ev["evaluation_id"] = f"c{ev['cycle']}__{ev['run_id']}__ep{ev['epoch']:03d}"
        rows.append(ev)
    body = {
        "manifest_id": MANIFEST_ID,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "PREPARED_FOR_REVIEW",
        "opening_contract_id": OPENING_CONTRACT_ID,
        "rule": "every stage-C pick (base and magw; nse and flood; overall and per lambda) of every cycle; "
                "a (run, epoch) named by several roles is evaluated once and shared",
        "budget_epochs": BUDGET_EPOCHS,
        "n_picks": n_picks,
        "n_evaluations": len(rows),
        "n_runs": len({(r["cycle"], r["run_id"]) for r in rows}),
        "sources_sha256": sources,
        "evaluations": rows,
    }
    return _with_checksum(body)


def verify_checkpoint_manifest(manifest: dict, *, inputs_root=None, recheck_root=None) -> dict:
    """Self-consistency of ``manifest``; with both roots, also equality with a
    rebuild from the frozen stage-C inputs."""
    _check_checksum(manifest, "checkpoint manifest")
    if manifest.get("manifest_id") != MANIFEST_ID or manifest.get("opening_contract_id") != OPENING_CONTRACT_ID:
        raise Wy2026OpeningError("not a WY2026 checkpoint manifest v001")
    rows = manifest["evaluations"]
    keys = [(r["cycle"], r["run_id"], r["epoch"]) for r in rows]
    if len(set(keys)) != len(keys) or manifest["n_evaluations"] != len(rows):
        raise Wy2026OpeningError("manifest evaluations are not unique or not counted")
    if sum(len(r["roles"]) for r in rows) != manifest["n_picks"]:
        raise Wy2026OpeningError("manifest roles do not add up to n_picks")
    for r in rows:
        _check_epoch(r["epoch"], "manifest")
        if f"__cycle{r['cycle']}__" not in r["run_id"]:
            raise Wy2026OpeningError(f"manifest run {r['run_id']} is not a cycle-{r['cycle']} run")
    if (inputs_root is None) != (recheck_root is None):
        raise Wy2026OpeningError("give both inputs_root and recheck_root, or neither")
    if inputs_root is not None:
        rebuilt = build_checkpoint_manifest(inputs_root, recheck_root)
        if rebuilt != manifest:
            raise Wy2026OpeningError("manifest differs from a rebuild from the frozen stage-C inputs")
    return manifest


def runs_from_manifest(manifest: Mapping) -> list[dict]:
    """One entry per run: cycle, run_id, family, lambda, nh_run_dir, sorted epochs."""
    runs: dict[tuple, dict] = {}
    for r in manifest["evaluations"]:
        run = runs.setdefault((r["cycle"], r["run_id"]), {k: r[k] for k in ("cycle", "run_id", "family",
                                                                            "lambda", "nh_run_dir")} | {"epochs": []})
        run["epochs"].append(r["epoch"])
    return [dict(v, epochs=sorted(v["epochs"])) for _, v in sorted(runs.items())]


# --------------------------------------------------------------------------- training exposure

def training_exposure_table(split_contract: Optional[dict] = None) -> list[dict]:
    """Per cycle: training, checkpoint and assessment water years, and whether
    any readable observation of the cycle reaches WY2026 (it must not)."""
    frozen = _frozen_split_contract(split_contract)
    bound = pd.Timestamp(frozen["observation_upper_bound_utc"].rstrip("Z"))
    rows = []
    for c in frozen["cycles"]:
        last = max(pd.Timestamp(w["last_utc"].rstrip("Z"))
                   for period in c["periods"].values() for w in period["readable_observation_windows"])
        rows.append({"cycle": int(c["cycle"]), "train_wys": list(c["train_wys"]),
                     "checkpoint_wy": int(c["checkpoint_wy"]), "assessment_wy": int(c["assessment_wy"]),
                     "wy2025_in_training": 2025 in c["train_wys"],
                     "last_readable_observation_utc": _ts(min(last, bound)),
                     "wy2026_readable": bool(min(last, bound) >= WY2026_FIRST_HOUR)})
    if any(r["wy2026_readable"] for r in rows):
        raise Wy2026OpeningError("a rotation cycle could read WY2026 observations")
    return rows


# --------------------------------------------------------------------------- one-time guard
# The guard is shared by both sealed scopes and every model stage:
# ``sealed_scope_opening.claim_scope_opening`` / ``freeze_scope_thresholds`` /
# ``finalise_scope_opening`` (Omri 2026-12-06: each scope opens once per model
# stage when it is ready; both are scored by one scoring procedure frozen
# before the first opening). This module supplies the WY2026 scope contract
# (``scope_id`` = :data:`SCOPE_ID`) and the checkpoint manifest.


# --------------------------------------------------------------------------- score-blind eligibility part

def history_valid(gap_timestamps: Sequence, *, nh_dates: Mapping[str, str], seq_length: int = 120):
    """Input-window validity of every issue hour of a test period (no
    forcing-gap hour in the ``seq_length`` window), from gap timestamps only
    -- the score-blind half of the eligibility rule. Same function as the
    WY2021-25 table (``wy_rotation_scoring.history_valid_mask``)."""
    from .wy_rotation_scoring import history_valid_mask

    if set(nh_dates) != {"test_start_date", "test_end_date"}:
        raise Wy2026OpeningError(f"nh_dates must hold exactly the test dates, got {sorted(nh_dates)}")
    sealing = SimpleNamespace(lead_hours=split.LEAD_HOURS, nh_dates=dict(nh_dates))
    gaps = [pd.Timestamp(g) for g in gap_timestamps]
    return history_valid_mask(sealing, gaps, seq_length=seq_length, period=OPENING_NH_PERIOD)


def wy2026_history_valid(gap_timestamps: Sequence, *, seq_length: int = 120):
    """:func:`history_valid` on the WY2026 test dates."""
    return history_valid(gap_timestamps, nh_dates=WY2026_NH_DATES, seq_length=seq_length)


# --------------------------------------------------------------------------- per-run WY2026 folders

def _norm_dates(v) -> list[str]:
    vals = v if isinstance(v, list) else [v]
    out = []
    for x in vals:
        if isinstance(x, (datetime, pd.Timestamp)):
            out.append(pd.Timestamp(x).strftime(split._NH_DATE_FORMAT))
        else:
            out.append(str(x))
    return out


def _check_source_config(cfg: Mapping, *, run: Mapping, opening_contract: Mapping) -> None:
    cyc = next(c for c in opening_contract["cycles"] if c["cycle"] == run["cycle"])
    if cfg.get("flashnh_rotation_cycle") != run["cycle"]:
        raise Wy2026OpeningError(f"{run['run_id']}: config cycle {cfg.get('flashnh_rotation_cycle')}, "
                                 f"manifest cycle {run['cycle']}")
    if cfg.get("experiment_name") != run["run_id"]:
        raise Wy2026OpeningError(f"{run['run_id']}: config experiment_name {cfg.get('experiment_name')}")
    for key, want in cyc["frozen_nh_dates"].items():
        if _norm_dates(cfg.get(key)) != _norm_dates(want):
            raise Wy2026OpeningError(f"{run['run_id']}: config {key} {cfg.get(key)!r} is not the frozen {want!r}")


def slot_test_dates(slot: str, cycle: int, opening_contract: Mapping) -> dict:
    """NH test dates of one evaluation slot for one cycle's models."""
    if slot not in EVALUATION_SLOTS:
        raise Wy2026OpeningError(f"unknown evaluation slot {slot!r}; known {sorted(EVALUATION_SLOTS)}")
    if EVALUATION_SLOTS[slot]["period"] == "wy2026":
        return dict(WY2026_NH_DATES)
    cyc = next(c for c in opening_contract["cycles"] if c["cycle"] == cycle)
    return {k: cyc["frozen_nh_dates"][k] for k in ("test_start_date", "test_end_date")}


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


def _basin_list(path) -> list[str]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise Wy2026OpeningError(f"cannot read basin list {path}: {exc}") from exc
    return [line.strip() for line in text.splitlines() if line.strip()]


def _check_basin_list(path, *, count: int, membership_sha256: str, what: str) -> None:
    ids = _basin_list(path)
    if len(ids) != count or len(set(ids)) != len(ids):
        raise Wy2026OpeningError(f"{what} {path}: expected {count} unique basins, got {len(ids)} "
                                 f"({len(set(ids))} unique)")
    if canonical_membership_sha256(ids) != membership_sha256:
        raise Wy2026OpeningError(f"{what} {path}: membership sha256 is not the frozen list's")


def opening_run_folder_plan(run: Mapping, *, slot: str, stage_id: str, package_dir: str,
                            opening_contract: Mapping, test_basin_file: Optional[str] = None,
                            extra_config: Optional[Mapping[str, Any]] = None) -> dict:
    """What the folder of one run in one evaluation slot holds (no file is
    written). The slot's scope must already be claimed for ``stage_id``: the
    run folder is ``<staging of the scope>/<slot code>/runs/<run folder name>``
    in the stage's fixed folder, ``package_dir`` must be one of the package
    folders the receipt records, and the opening contract must be the one the
    receipt names.

    ``run``: one entry of :func:`runs_from_manifest`. ``test_basin_file``:
    required for the held-out slots (the 250 held-out ids, checked by count and
    membership sha256), refused for the development slot (which keeps the
    run's own list, checked against the frozen development population when
    the folder is made). The plan sets the loader's opening key
    (``flashnh_sealed_opening`` = ``slot``). ``extra_config``: any further
    config entries; may not touch protected keys."""
    contract_sha = _check_checksum(opening_contract, "opening contract")
    spec = _slot_spec(slot)
    staging = sealed.scope_staging_dir(stage_id, spec["scope_id"])
    receipt = sealed.claimed_receipt(stage_id, spec["scope_id"])
    if receipt.get("dates_contract_sha256") != contract_sha:
        raise Wy2026OpeningError(f"opening contract {contract_sha} is not the one the {spec['scope_id']} receipt "
                                 f"names ({receipt.get('dates_contract_sha256')})")
    pkg = Path(package_dir).resolve().as_posix()
    if pkg not in set(receipt.get("package_dirs", {}).values()):
        raise Wy2026OpeningError(f"package folder {package_dir} is not one the {spec['scope_id']} receipt records "
                                 f"{sorted(receipt.get('package_dirs', {}).values())}")
    return _plan(run, slot=slot, stage_id=stage_id, staging=staging, package_dir=pkg,
                 opening_contract=opening_contract, test_basin_file=test_basin_file, extra_config=extra_config)


def preview_run_folder_plan(run: Mapping, *, slot: str, stage_id: str, package_dir: str,
                            opening_contract: Mapping, test_basin_file: Optional[str] = None) -> dict:
    """The same plan before the claim, for the preflight's dry run: the folder
    the run would get in the stage's fixed staging folder. Marked as a preview;
    :func:`materialise_opening_run_folder` refuses it."""
    _check_checksum(opening_contract, "opening contract")
    spec = _slot_spec(slot)
    staging = sealed.scope_root(stage_id, spec["scope_id"]) / sealed.STAGING_NAME
    plan = _plan(run, slot=slot, stage_id=stage_id, staging=staging,
                 package_dir=Path(package_dir).resolve().as_posix(), opening_contract=opening_contract,
                 test_basin_file=test_basin_file, extra_config=None)
    return dict(plan, preview=True)


def _slot_spec(slot: str) -> dict:
    if slot not in EVALUATION_SLOTS:
        raise Wy2026OpeningError(f"unknown evaluation slot {slot!r}; known {sorted(EVALUATION_SLOTS)}")
    return EVALUATION_SLOTS[slot]


def _plan(run: Mapping, *, slot: str, stage_id: str, staging: Path, package_dir: str, opening_contract: Mapping,
          test_basin_file: Optional[str], extra_config: Optional[Mapping[str, Any]]) -> dict:
    dates = slot_test_dates(slot, run["cycle"], opening_contract)
    spec = EVALUATION_SLOTS[slot]
    src = Path(run["nh_run_dir"])
    dst = Path(staging) / SLOT_DIRS[slot] / "runs" / run_folder_name(run)
    extra = dict(extra_config or {})
    clash = sorted(set(extra) & PROTECTED_CONFIG_KEYS)
    if clash:
        raise Wy2026OpeningError(f"extra config may not set protected keys {clash}")
    basins = {}
    if spec["scope_id"] == HOLDOUT_SCOPE_ID:
        from . import spatial_holdout_opening as holdout  # it imports this module

        if not test_basin_file:
            raise Wy2026OpeningError(f"slot {slot} needs test_basin_file = the held-out list {HOLDOUT_LIST_NAME}")
        _check_basin_list(test_basin_file, count=holdout.HOLDOUT_COUNT,
                          membership_sha256=holdout.HOLDOUT_MEMBERSHIP_SHA256, what="held-out list")
        basins = {"test_basin_file": str(test_basin_file)}
    elif test_basin_file is not None:
        raise Wy2026OpeningError(f"slot {slot} keeps the run's own test basin list")
    required = [f"model_epoch{e:03d}.pt" for e in run["epochs"]] + [SCALER_FILE, TRAIN_SEALING_RECEIPT]
    if run["family"] == "magw":
        required.append(MAGNITUDE_WEIGHTS)
    overrides = {**dates, **basins, "data_dir": package_dir, "run_dir": dst.as_posix(),
                 "train_dir": (dst / TRAIN_DATA).as_posix(), "img_log_dir": (dst / "img_log").as_posix(),
                 "flashnh_sealed_opening": slot, "flashnh_sealed_opening_stage": stage_id, **extra}
    return {"slot": slot, "scope_id": spec["scope_id"], "stage_id": stage_id, "run_id": run["run_id"],
            "cycle": run["cycle"], "epochs": list(run["epochs"]), "source_dir": src.as_posix(),
            "opening_dir": dst.as_posix(),
            "copy_checkpoints": [f"model_epoch{e:03d}.pt" for e in run["epochs"]],
            "copy_tree": TRAIN_DATA, "required_files": required, "config_overrides": overrides}


def _inside(a: Path, b: Path) -> bool:
    try:
        a.resolve().relative_to(b.resolve())
        return True
    except ValueError:
        return False


def materialise_opening_run_folder(plan: Mapping, *, opening_contract: Mapping, run: Mapping) -> dict:
    """Create the folder of one run in one slot from ``plan``: copy the picked
    checkpoints and ``train_data/`` (each file verified by sha256 against the
    source), write the rewritten config.yml and a folder manifest. The folder
    must lie inside the claimed staging folder of the plan's scope. The source
    folder is only read. Refuses if the folder exists, a required file is
    missing, or (development slot) the run's test basin list is not the
    frozen development population. Reads no observation or prediction."""
    if plan.get("preview"):
        raise Wy2026OpeningError("a preview plan is not materialised; plan again after the claim")
    src, dst = Path(plan["source_dir"]), Path(plan["opening_dir"])
    staging = sealed.scope_staging_dir(plan["stage_id"], plan["scope_id"])
    if not _inside(dst, staging) or dst.resolve() == staging.resolve():
        raise Wy2026OpeningError(f"opening folder {dst} is not inside the claimed staging folder {staging}")
    if _inside(dst, src) or _inside(src, dst):
        raise Wy2026OpeningError(f"opening folder {dst} and source {src} overlap")
    if dst.exists():
        raise Wy2026OpeningError(f"{dst} exists; an opening run folder is made once")
    missing = [r for r in plan["required_files"] if not (src / r).is_file()]
    if missing or not (src / "config.yml").is_file():
        raise Wy2026OpeningError(f"{src}: missing {missing or ['config.yml']}")
    # The source's test/ folder (stage-C assessment results) is never copied.
    with open(src / "config.yml", "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    _check_source_config(cfg, run=run, opening_contract=opening_contract)
    if plan["scope_id"] == SCOPE_ID:
        pop = opening_contract["basin_population"]
        if not cfg.get("test_basin_file"):
            raise Wy2026OpeningError(f"{run['run_id']}: config has no test_basin_file")
        _check_basin_list(cfg["test_basin_file"], count=pop["count"], membership_sha256=pop["membership_sha256"],
                          what=f"{run['run_id']} test basin list")
    files = [*plan["copy_checkpoints"],
             *sorted(p.relative_to(src).as_posix() for p in (src / plan["copy_tree"]).rglob("*") if p.is_file())]
    dst.mkdir(parents=True)
    copied = {}
    for rel in files:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst / rel)
        s, d = sha256_path(src / rel), sha256_path(dst / rel)
        if s != d:
            raise Wy2026OpeningError(f"copy of {rel} differs from its source ({d} != {s})")
        copied[rel] = s
    new_cfg = dict(cfg)
    new_cfg.update(plan["config_overrides"])
    (dst / "config.yml").write_text(yaml.safe_dump(new_cfg, sort_keys=True), encoding="utf-8")
    record = {"slot": plan["slot"], "scope_id": plan["scope_id"], "stage_id": plan["stage_id"],
              "run_id": plan["run_id"], "cycle": plan["cycle"], "epochs": plan["epochs"],
              "source_dir": src.as_posix(), "source_config_sha256": sha256_path(src / "config.yml"),
              "config_sha256": sha256_path(dst / "config.yml"),
              "config_overrides": plan["config_overrides"], "copied_sha256": copied,
              "opening_contract_sha256": opening_contract["checksum_sha256"]}
    (dst / RUN_FOLDER_MANIFEST_NAME).write_bytes(_dump(record))
    return record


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
