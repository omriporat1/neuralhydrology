"""Score-blind preparation for opening the spatial-holdout scope once.

Omri, 2026-12-06: the 250 random spatial-holdout basins outside California
are opened once per model stage, for the same models and picks as WY2026,
scored by the same frozen scoring procedure and reported separately, never
pooled ("skill for never-seen basins", over several years). The opening is
independent in time of WY2026's. Design note: ``.scratch_local/wy2026_setup_20261206/DESIGN_WY2026.md``
part B. PREPARED FOR REVIEW ONLY: nothing here reads a held-out flow, forcing
or prediction value; it reads basin ids (the tracked split lists) only. The
loader reads held-out basins (NH test period only) solely in the opening mode
of the shared sealing code (Omri 2026-12-06, Q3 = B-Q3 = (a)), which checks
this list's count and membership sha256.

* :func:`verify_holdout_membership` -- the 250 ids: count, uniqueness,
  membership sha256 as recorded at the 2026-07-16 promotion, disjoint from the
  development population and from every California list;
* :func:`build_holdout_scope_contract` / :func:`verify_holdout_scope_contract`
  -- which periods the held-out basins are scored on (an open question,
  ``scored_periods``), each with its NH test dates and windows; training and
  checkpoint picking stay on the development basins only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from .atomic_shard_store import canonical_json_sha256
from .devpop_common120_audit_contract import canonical_membership_sha256
from . import sealed_scope_opening as sealed
from . import wy_rotation_split as split
from . import wy2026_opening as wy

SCOPE_ID = "spatial_holdout_nonca"
CONTRACT_ID = "flashnh_spatial_holdout_opening_v001"
SCHEMA_VERSION = 1
# One definition, in the bookkeeping module (the package builder and audit check it too).
HOLDOUT_LIST_PATH = sealed.HELD_OUT_LIST_REL
HOLDOUT_COUNT = sealed.HELD_OUT_COUNT
# sorted unique ids, LF-terminated; equals the file sha256 recorded in docs/decision_log.md (LF checkout)
HOLDOUT_MEMBERSHIP_SHA256 = sealed.HELD_OUT_MEMBERSHIP_SHA256
CALIFORNIA_LISTS = ("config/stage1_baseline_splits_v001/california_all.txt",
                    "config/stage1_baseline_splits_v001/california_finetune_train.txt",
                    "config/stage1_baseline_splits_v001/california_holdout.txt")
PACKAGE_WITH_HOLDOUT = "stage1_scientific_package_v002"

ROTATION_YEARS = "rotation_years"  # cycle k's models on cycle k's own assessment year
WY2026_PERIOD = "wy2026"           # every cycle's models on WY2026
PERIOD_CHOICES = (ROTATION_YEARS, WY2026_PERIOD)


class SpatialHoldoutOpeningError(RuntimeError):
    """Raised whenever a spatial-holdout preparation step must refuse."""


def _ids(path: Path) -> list[str]:
    try:
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError as exc:
        raise SpatialHoldoutOpeningError(f"cannot read basin list {path}: {exc}") from exc


def verify_holdout_membership(project_root, split_contract: Optional[dict] = None) -> list[str]:
    """The held-out ids (file order); refuses unless the list is exactly the
    promoted one and shares no basin with the development population or any
    California list. Reads ids only."""
    root = Path(project_root)
    ids = _ids(root / HOLDOUT_LIST_PATH)
    if len(ids) != HOLDOUT_COUNT or len(set(ids)) != len(ids):
        raise SpatialHoldoutOpeningError(f"{HOLDOUT_LIST_PATH}: expected {HOLDOUT_COUNT} unique ids, "
                                         f"got {len(ids)} ({len(set(ids))} unique)")
    if canonical_membership_sha256(ids) != HOLDOUT_MEMBERSHIP_SHA256:
        raise SpatialHoldoutOpeningError(f"{HOLDOUT_LIST_PATH}: membership sha256 is not the promoted list's")
    frozen = wy._frozen_split_contract(split_contract)
    dev = set(split.verify_basin_population(frozen, root))
    if set(ids) & dev:
        raise SpatialHoldoutOpeningError(f"{len(set(ids) & dev)} held-out basin(s) are development basins")
    for rel in CALIFORNIA_LISTS:
        ca = set(_ids(root / rel))
        if set(ids) & ca:
            raise SpatialHoldoutOpeningError(f"{len(set(ids) & ca)} held-out basin(s) are in {rel}")
    return ids


def build_holdout_scope_contract(project_root, *, scored_periods: Sequence[str] = PERIOD_CHOICES,
                                 split_contract: Optional[dict] = None) -> dict:
    """The held-out scope contract. ``scored_periods``: a non-empty subset of
    :data:`PERIOD_CHOICES` (design note question B1)."""
    periods = list(scored_periods)
    if not periods or len(set(periods)) != len(periods) or set(periods) - set(PERIOD_CHOICES):
        raise SpatialHoldoutOpeningError(f"scored_periods must be a subset of {PERIOD_CHOICES}, got {periods}")
    periods = [p for p in PERIOD_CHOICES if p in periods]
    frozen = wy._frozen_split_contract(split_contract)
    verify_holdout_membership(project_root, frozen)
    wy26 = wy.build_opening_contract(frozen)
    cycles = []
    for c in frozen["cycles"]:
        entry = {"cycle": int(c["cycle"]), "train_wys": list(c["train_wys"]),
                 "checkpoint_wy": int(c["checkpoint_wy"]), "assessment_wy": int(c["assessment_wy"]),
                 "frozen_nh_dates": dict(c["nh_dates"]), "evaluations": {}}
        if ROTATION_YEARS in periods:
            test = c["periods"]["test"]
            entry["evaluations"][ROTATION_YEARS] = {
                "water_year": int(c["assessment_wy"]),
                "nh_dates": {k: c["nh_dates"][k] for k in ("test_start_date", "test_end_date")},
                "readable_observation_windows": test["readable_observation_windows"],
                "admitted_target_windows": test["admitted_target_windows"],
                "observation_upper_bound_utc": frozen["observation_upper_bound_utc"],
                "package": PACKAGE_WITH_HOLDOUT,
            }
        if WY2026_PERIOD in periods:
            tp = wy26["test_period"]
            entry["evaluations"][WY2026_PERIOD] = {
                "water_year": wy.WY2026, "nh_dates": dict(tp["nh_dates"]),
                "readable_observation_windows": tp["readable_observation_windows"],
                "admitted_target_windows": tp["admitted_target_windows"],
                "observation_upper_bound_utc": tp["observation_upper_bound_utc"],
                "package": "the WY2026 package (design note Q1), held-out basins included",
            }
        cycles.append(entry)
    body = {
        "scope_id": SCOPE_ID,
        "contract_id": CONTRACT_ID,
        "schema_version": SCHEMA_VERSION,
        "status": "ONE_TIME_OPENING",
        "decision_ref": "Omri 2026-12-06 (control-session draft DECISION_LOG_DRAFT_sealed_scopes_opening.md); "
                        "design note .scratch_local/wy2026_setup_20261206/DESIGN_WY2026.md part B, approved by Omri "
                        "2026-12-06 (B-Q1-B-Q7): "
                        "opened independently of WY2026, scored identically",
        "frozen_split_contract": {"contract_id": frozen["contract_id"],
                                  "checksum_sha256": frozen["checksum_sha256"]},
        "wy2026_opening_contract_sha256": wy26["checksum_sha256"],
        "basin_population": {"path": HOLDOUT_LIST_PATH, "count": HOLDOUT_COUNT,
                             "membership_sha256": HOLDOUT_MEMBERSHIP_SHA256,
                             "membership_identity": frozen["basin_population"]["membership_identity"],
                             "disjoint_from": [frozen["basin_population"]["path"], *CALIFORNIA_LISTS]},
        "roles": {"train": "never (development basins only)", "validation": "never (development basins only)",
                  "checkpoint_selection": "never", "scaler_fit": "never (scalers from each run's training)",
                  "test": "scored once, when this scope is opened, by the stage's frozen scoring procedure"},
        "lead_hours": int(frozen["conventions"]["lead_hours"]),
        "scored_periods": periods,
        "thresholds": "per-basin 2-year and 5-year floods from each basin's own sealed record through WY2025, "
                      "same threshold method (frozen in the scoring procedure) as the development basins; "
                      "computed inside the opening and frozen by sha256 before any prediction is read",
        "cycles": cycles,
    }
    body["checksum_sha256"] = canonical_json_sha256(body)
    return body


def verify_holdout_scope_contract(contract: dict, project_root, split_contract: Optional[dict] = None) -> dict:
    """Refuse unless ``contract`` is exactly the derivation for its own
    ``scored_periods`` (checksum included)."""
    body = {k: v for k, v in contract.items() if k != "checksum_sha256"}
    if canonical_json_sha256(body) != contract.get("checksum_sha256"):
        raise SpatialHoldoutOpeningError("held-out scope contract: checksum does not match its content")
    expected = build_holdout_scope_contract(project_root, scored_periods=contract.get("scored_periods") or [],
                                            split_contract=split_contract)
    if contract != expected:
        diff = sorted(k for k in set(contract) | set(expected) if contract.get(k) != expected.get(k))
        raise SpatialHoldoutOpeningError(f"held-out scope contract differs from the derivation in {diff}")
    return contract
