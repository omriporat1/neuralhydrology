"""Rule-based hydrograph reference panel for the water-year rotation (v001).

Implements the rule recorded in ``docs/decision_log.md`` (2026-11-16 addendum,
refined 2026-11-18 "Hydrograph reference panel: rule-based only"):

* about 12 development basins (split contract v001 population, 2,307 basins);
* area x flashiness strata, every cell covered;
* regions do not repeat where possible;
* a fixed-seed draw inside each cell;
* non-regulated: GAGES-II reference class where the cell has one, otherwise the
  least-disturbed basin with no regulation flag (the fallback is recorded);
* basins ineligible in any rotation year WY2021-2025 are excluded;
* chosen from attributes and observed flow only, never from model output.

Choices the rule left open are fixed in :data:`PANEL_RULE`. C1, C3 and C4 were
decided by the user on 2026-11-19 and C5 on 2026-11-22 (``decision`` notes). C5
(option C): a basin is excluded only when it is not ``eligible`` in some rotation
year; each panel basin's flood-ineligible years are recorded as an annotation
(``details["panel_flood_ineligible_years"]``), not used to select. A rule whose
reading is None is refused. No scientific math is new here:
area classes are the canonical split's ``area_class``; flashiness is the
qualified WY2024 Richards-Baker index; quartile edges reuse
``compute_skill_quartile_edges`` / ``assign_skill_stratum``; the per-cell
seeded draw reuses ``make_cell_rngs`` / ``select_within_cell``; the regulation
flag reuses the qualified final-basin-selection ``rule_D`` column.

Sealed scope: inputs are attribute tables, the WY2024 observed-flow RBI table
and a per-basin, per-water-year eligibility table restricted to WY2021-2025.
No model output, results pickle or W&B score is read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline.compact_selection import (
    SelectionError,
    build_macro_region_map,
    macro_region_for_huc02,
    make_cell_rngs,
    select_within_cell,
)
from src.baseline.devpop_common120_audit_contract import (
    DEVELOPMENT_TRAIN_MEMBERSHIP_IDS_SHA256,
    canonical_membership_sha256,
)
from src.baseline.hydrograph_atlas_selection import (
    assign_skill_stratum,
    compute_skill_quartile_edges,
)
from src.baseline.screening_subset_selection import load_flow_variability
from src.baseline.splits import sha256_of
from src.baseline.staid import normalize_staid
from src.baseline.wy_rotation_split import (
    BASIN_POPULATION_COUNT,
    BASIN_POPULATION_PATH,
    DEVELOPMENT_WATER_YEARS,
    OBSERVATION_UPPER_BOUND,
    TEST_WATER_YEAR,
)

__all__ = [
    "PANEL_ID",
    "PANEL_RULE",
    "SelectionError",
    "ELIGIBILITY_COLUMNS",
    "ELIGIBILITY_READINGS",
    "FALLBACK_ORDERS",
    "build_reference_panel",
    "code_identity",
    "eligibility_reading_effects",
    "load_eligibility_table",
    "validate_eligibility_frame",
    "load_panel_inputs",
    "panel_document",
    "write_frozen_panel",
]

PANEL_ID = "flashnh_wy_rotation_reference_panel_v001"
SCHEMA_VERSION = 1

# Relabelled RBI quartile classes (assign_skill_stratum's labels describe skill,
# so they are mapped to neutral flashiness names here).
_RBI_CLASS_LABELS = {
    "severe_failure_lower_tail": "rbi_q1_least_flashy",
    "weak": "rbi_q2",
    "typical": "rbi_q3",
    "strong": "rbi_q4_most_flashy",
}
AREA_CLASSES = ("low", "middle", "high")
RBI_CLASSES = tuple(_RBI_CLASS_LABELS.values())

TIER_REFERENCE = "gagesii_reference"
TIER_FALLBACK = "fallback_least_disturbed_nonref"

FALLBACK_ORDERS = ("fresh_region_first", "least_disturbed_first")
ELIGIBILITY_READINGS = ("eligible_only", "eligible_and_flood_eligible")

#: Modules whose code decides the panel; their sha256 and git state are frozen
#: with the list (the freeze script adds itself).
CODE_MODULES = (
    "src.baseline.wy_rotation_reference_panel",
    "src.baseline.compact_selection",
    "src.baseline.hydrograph_atlas_selection",
    "src.baseline.screening_subset_selection",
    "src.baseline.devpop_common120_audit_contract",
    "src.baseline.splits",
    "src.baseline.staid",
    "src.baseline.wy_rotation_split",
)

#: Every parameter of the rule, frozen into the output file. The ``open_choice``
#: notes mark the choices the decision log left open (flagged to the user).
PANEL_RULE = {
    "seed": 20261118,
    "target_count": 12,
    "population": {
        "path": BASIN_POPULATION_PATH,
        "count": BASIN_POPULATION_COUNT,
        "membership_ids_sha256": DEVELOPMENT_TRAIN_MEMBERSHIP_IDS_SHA256,
    },
    "area_strata": {
        "source": "config/stage1_baseline_splits_v001/split_assignment.csv:area_class",
        "classes": list(AREA_CLASSES),
        "open_choice": "canonical split area terciles (DRAIN_SQKM), reused unchanged",
    },
    "flashiness_strata": {
        "index": "Richards-Baker flashiness index (RBI), WY2024 observed hourly flow",
        "source": "reports/flashnh_usgs_rbi_screening_wy2024_v001/usgs_rbi_screening_results.csv:rbi",
        "cut": "quartiles (p25/p50/p75, numpy linear) over the full 2,307-basin development pool",
        "classes": list(RBI_CLASSES),
        "decision": "C1 decided 2026-11-19: WY2024 RBI stands for all five rotation years",
        "open_choice": "quartiles so 3 x 4 = 12 cells, one basin each",
    },
    "cells": "area_class x rbi_class = 12 cells, quota 1 per cell",
    "region": {
        "unit": "HUC02",
        "macro_region_map": "config/stage1_screening_subset_v001.yaml:geography.macro_regions",
        "rule": (
            "cells are visited most-constrained first (reference tier before fallback tier, then "
            "fewest candidates in the cell's best regulation tier, ties by cell key); in the "
            "tier_1 (GAGES-II reference) tier a cell draws only from HUC02 regions not yet used "
            "when it has any such candidate, otherwise a repeat is allowed and recorded; in the "
            "tier_2 fallback tier the choice between least disturbance and an unused HUC02 follows "
            "regulation.fallback_order, and any repeat is recorded; HUC02 regions and macro-regions "
            "of the development population that the panel leaves out are recorded (absent_huc02, "
            "absent_macro_regions); no global matching search"
        ),
        "note": (
            "cell_tier_candidates_unused_huc02 counts the cell's tier candidates in unused HUC02 "
            "regions; under fallback_order least_disturbed_first a fallback pick can repeat a region "
            "while this count is above 0, because least disturbance wins first"
        ),
        "decision": (
            "C3 decided 2026-11-19: greedy most-constrained-first order accepted; an absent "
            "region is accepted and recorded; no global matching"
        ),
    },
    "regulation": {
        "regulation_flag": (
            "reports/flashnh_final_basin_selection_v001/tables/final_basin_training_status.csv:rule_D "
            "(CANALS_PCT >= p95 or dor_pc_pva >= p95)"
        ),
        "tier_1": "GAGES-II CLASS == 'Ref' and rule_D is False",
        "tier_2_fallback": (
            "GAGES-II CLASS == 'Non-ref', rule_D is False, finite HYDRO_DISTURB_INDX; "
            "used only when the cell has no tier_1 candidate; order set by fallback_order"
        ),
        "fallback_order": "least_disturbed_first",
        "fallback_order_options": {
            "fresh_region_first": (
                "lowest HYDRO_DISTURB_INDX among fallback candidates in HUC02 regions not yet "
                "used; a region repeat (recorded) only if no fallback candidate is in an unused HUC02"
            ),
            "least_disturbed_first": (
                "lowest HYDRO_DISTURB_INDX among all fallback candidates of the cell; among those "
                "ties, an unused HUC02 if any, otherwise a region repeat (recorded)"
            ),
        },
        "decision": (
            "C4 decided 2026-11-19: rule_D is the regulation flag and also applies to GAGES-II Ref "
            "basins; C3 fallback tier decided 2026-11-19: least_disturbed_first"
        ),
    },
    "within_cell_draw": (
        "src.baseline.compact_selection.select_within_cell(quota=1) with the cell's "
        "make_cell_rngs generator: seeded HUC02 visit order, then a seeded basin inside the HUC02"
    ),
    "eligibility": {
        "water_years": list(DEVELOPMENT_WATER_YEARS),
        "rule": "exclude a basin that fails the chosen reading in any one of WY2021-WY2025",
        # C5, the user's decision (2026-11-22, option C). None would be refused.
        "reading": "eligible_only",
        "reading_options": {
            "eligible_only": "a basin-year passes if eligible == True (admitted hours, scored)",
            "eligible_and_flood_eligible": (
                "a basin-year passes if eligible == True and flood_eligible == True "
                "(metric spec section 2d option (b))"
            ),
        },
        "source": (
            "the scorer's score-blind per-basin, per-water-year eligibility table "
            "(columns STAID, water_year, eligible, flood_eligible, reason), built from observations only"
        ),
        "observation_upper_bound": OBSERVATION_UPPER_BOUND.strftime("%Y-%m-%dT%H:%M:%S"),
        "annotation": (
            "every panel basin-year with flood_eligible == False is recorded with its reason in "
            "details.panel_flood_ineligible_years (annotation for figures; not a selection criterion)"
        ),
        "decision": (
            "C5 decided 2026-11-22 (option C): reading eligible_only, plus the per-panel-basin "
            "flood-ineligible-year annotation"
        ),
    },
    "never_used": ["model output", "results pickles", "W&B scores", f"WY{TEST_WATER_YEAR}",
                   "spatial holdout", "California"],
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _normalize_or_none(value):
    try:
        return normalize_staid(value)
    except (TypeError, ValueError):
        return None


def _read_ids(path: Path) -> list[str]:
    return [normalize_staid(x.strip()) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_panel_inputs(
    project_root,
    *,
    classification_csv,
    macro_region_policy=None,
) -> tuple[pd.DataFrame, dict]:
    """Join the development population with every attribute the rule needs.

    Returns ``(frame, input_paths)``. ``frame`` is indexed by STAID and has the
    columns STATE, HUC02, macro_region, area_class, DRAIN_SQKM, rbi,
    gagesii_class, hydro_disturb_indx, rule_D. Fails loudly on any missing
    basin, wrong split role or California basin.
    """
    import yaml

    root = Path(project_root)
    paths = {
        "development_train": root / BASIN_POPULATION_PATH,
        "split_assignment": root / "config/stage1_baseline_splits_v001/split_assignment.csv",
        "rbi_wy2024": root / "reports/flashnh_usgs_rbi_screening_wy2024_v001/usgs_rbi_screening_results.csv",
        "final_basin_training_status": (
            root / "reports/flashnh_final_basin_selection_v001/tables/final_basin_training_status.csv"
        ),
        "gagesii_bas_classif": Path(classification_csv),
        "macro_region_policy": Path(macro_region_policy) if macro_region_policy
        else root / "config/stage1_screening_subset_v001.yaml",
    }
    for name, p in paths.items():
        if not p.is_file():
            raise SelectionError(f"input {name} not found: {p}")

    ids = _read_ids(paths["development_train"])
    if len(ids) != BASIN_POPULATION_COUNT or len(set(ids)) != len(ids):
        raise SelectionError(f"development population must hold {BASIN_POPULATION_COUNT} unique basins")
    if canonical_membership_sha256(ids) != DEVELOPMENT_TRAIN_MEMBERSHIP_IDS_SHA256:
        raise SelectionError("development population membership sha256 does not match split contract v001")

    sa = pd.read_csv(paths["split_assignment"], dtype=str)
    sa["STAID"] = sa["STAID"].map(normalize_staid)
    sa = sa.set_index("STAID")
    missing = sorted(set(ids) - set(sa.index))
    if missing:
        raise SelectionError(f"split_assignment lacks development basins: {missing[:10]}")
    frame = sa.loc[ids, ["split_role", "STATE", "HUC02", "area_class"]].copy()
    if (frame["split_role"] != "development_train").any():
        raise SelectionError("a population basin is not split_role == development_train")
    if (frame["STATE"] == "CA").any():
        raise SelectionError("a California basin is in the population")
    frame = frame.drop(columns="split_role")

    rbi = load_flow_variability(paths["rbi_wy2024"], staid_column="STAID", value_column="rbi")
    frame["rbi"] = rbi.reindex(frame.index)

    st = pd.read_csv(paths["final_basin_training_status"], dtype={"STAID": str})
    st["STAID"] = st["STAID"].map(normalize_staid)
    st = st.drop_duplicates("STAID").set_index("STAID")
    if not set(ids) <= set(st.index):
        raise SelectionError("final_basin_training_status lacks development basins")
    frame["DRAIN_SQKM"] = pd.to_numeric(st.loc[ids, "DRAIN_SQKM"], errors="coerce")
    rule_d = st.loc[ids, "rule_D"]
    if rule_d.isna().any():
        raise SelectionError("rule_D is missing for some development basins")
    frame["rule_D"] = rule_d.astype(str).str.lower().map({"true": True, "false": False})
    if frame["rule_D"].isna().any():
        raise SelectionError("rule_D has values other than True/False")

    cls = pd.read_csv(paths["gagesii_bas_classif"], dtype={"STAID": str})
    # The national table holds gauge-id lengths the project never uses (e.g. 10
    # digits); those rows cannot be development basins and are dropped.
    cls["STAID"] = cls["STAID"].map(_normalize_or_none)
    cls = cls.dropna(subset=["STAID"])
    cls = cls.drop_duplicates("STAID").set_index("STAID")
    if not set(ids) <= set(cls.index):
        raise SelectionError("GAGES-II classification lacks development basins")
    frame["gagesii_class"] = cls.loc[ids, "CLASS"].astype(str).str.strip()
    frame["hydro_disturb_indx"] = pd.to_numeric(cls.loc[ids, "HYDRO_DISTURB_INDX"], errors="coerce")

    with open(paths["macro_region_policy"], encoding="utf-8") as fh:
        region_map = build_macro_region_map(yaml.safe_load(fh))
    frame["macro_region"] = frame["HUC02"].map(lambda h: macro_region_for_huc02(h, region_map))
    frame.index.name = "STAID"
    return frame, paths


#: Exact columns of the scorer's score-blind eligibility table (one row per
#: development basin and water year). ``eligible``: the basin-year has admitted
#: hours and is scored; ``flood_eligible``: metric spec section 2d option (b).
ELIGIBILITY_COLUMNS = ("STAID", "water_year", "eligible", "flood_eligible", "reason")
_BOOL_COLUMNS = ("eligible", "flood_eligible")


def _parse_bool(col: pd.Series, name: str) -> pd.Series:
    out = col.astype(str).str.strip().str.lower().map({"true": True, "false": False})
    if out.isna().any():
        raise SelectionError(f"eligibility column {name!r} must be True/False")
    return out.astype(bool)


def validate_eligibility_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Check and normalise an eligibility frame with exactly ELIGIBILITY_COLUMNS.

    Water years must lie inside WY2021-WY2025 (WY2026 or any other year is
    refused, sealed). A basin-year that is flood-eligible but not eligible is
    a contradiction and is refused.
    """
    cols = set(df.columns)
    if cols != set(ELIGIBILITY_COLUMNS):
        raise SelectionError(
            f"eligibility table must have exactly the columns {list(ELIGIBILITY_COLUMNS)}; "
            f"missing={sorted(set(ELIGIBILITY_COLUMNS) - cols)}, unexpected={sorted(cols - set(ELIGIBILITY_COLUMNS))}"
        )
    df = df.loc[:, list(ELIGIBILITY_COLUMNS)].copy()
    df["STAID"] = df["STAID"].astype(str).map(normalize_staid)
    wy = pd.to_numeric(df["water_year"], errors="coerce")
    if wy.isna().any() or (wy != wy.round()).any():
        raise SelectionError("eligibility column 'water_year' must hold whole years")
    df["water_year"] = wy.astype(int)
    bad = sorted(set(df["water_year"]) - set(DEVELOPMENT_WATER_YEARS))
    if bad:
        raise SelectionError(f"eligibility table holds water years outside WY2021-2025 (sealed): {bad}")
    for name in _BOOL_COLUMNS:
        df[name] = _parse_bool(df[name], name)
    if (df["flood_eligible"] & ~df["eligible"]).any():
        raise SelectionError("eligibility table has basin-years that are flood_eligible but not eligible")
    if df.duplicated(["STAID", "water_year"]).any():
        raise SelectionError("eligibility table has duplicate (STAID, water_year) rows")
    df["reason"] = df["reason"].fillna("").astype(str)
    return df


def load_eligibility_table(path) -> pd.DataFrame:
    """Read the scorer's score-blind eligibility CSV (exactly ELIGIBILITY_COLUMNS)."""
    p = Path(path)
    if not p.is_file():
        raise SelectionError(f"eligibility table not found: {p}")
    df = pd.read_csv(p, dtype={"STAID": str, "reason": str}, keep_default_na=False)
    try:
        return validate_eligibility_frame(df)
    except SelectionError as exc:
        raise SelectionError(f"{p}: {exc}") from exc


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def _check_rule(rule: dict) -> None:
    order = rule["regulation"]["fallback_order"]
    if order not in FALLBACK_ORDERS:
        raise SelectionError(f"regulation.fallback_order must be one of {FALLBACK_ORDERS}, got {order!r}")
    reading = rule["eligibility"]["reading"]
    if reading is None:
        raise SelectionError(
            "eligibility.reading (C5) is undecided: set it to one of "
            f"{ELIGIBILITY_READINGS} once the user has chosen"
        )
    if reading not in ELIGIBILITY_READINGS:
        raise SelectionError(f"eligibility.reading must be one of {ELIGIBILITY_READINGS}, got {reading!r}")


def _passes(elig: pd.DataFrame, reading: str) -> pd.Series:
    if reading == "eligible_only":
        return elig["eligible"]
    if reading == "eligible_and_flood_eligible":
        return elig["eligible"] & elig["flood_eligible"]
    raise SelectionError(f"unknown eligibility reading {reading!r}")


def _eligibility_exclusions(frame: pd.DataFrame, eligibility: pd.DataFrame, *, require_complete: bool,
                            reading: str):
    """Return (excluded {STAID: [reasons]}, coverage dict).

    A basin-year passes under ``reading`` (see ELIGIBILITY_READINGS); one
    failing year excludes the basin.
    """
    eligibility = validate_eligibility_frame(eligibility)
    elig = eligibility[eligibility["STAID"].isin(frame.index)]
    outside = sorted(set(eligibility["STAID"]) - set(frame.index))
    if outside:
        raise SelectionError(f"eligibility table names basins outside the development population: {outside[:10]}")
    coverage = {}
    for wy in DEVELOPMENT_WATER_YEARS:
        n = int((elig["water_year"] == wy).sum())
        coverage[f"WY{wy}"] = n
    complete = all(n == len(frame) for n in coverage.values())
    if require_complete and not complete:
        raise SelectionError(
            "eligibility table does not cover every development basin in every rotation year: "
            f"{coverage} (need {len(frame)} each)"
        )
    excluded: dict[str, list[str]] = {}
    failing = elig.loc[~_passes(elig, reading)]
    for row in failing.sort_values(["STAID", "water_year"]).itertuples():
        what = "not eligible" if not row.eligible else "not flood_eligible"
        reason = f" ({row.reason})" if row.reason else ""
        excluded.setdefault(row.STAID, []).append(f"WY{row.water_year}: {what}{reason}")
    return excluded, {"rows_per_water_year": coverage, "complete": complete}


def _tier_pools(cell_df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Best non-empty regulation tier of a cell and its candidate rows."""
    ref = cell_df[(cell_df["gagesii_class"] == "Ref") & ~cell_df["rule_D"]]
    if len(ref):
        return TIER_REFERENCE, ref
    nonref = cell_df[(cell_df["gagesii_class"] == "Non-ref") & ~cell_df["rule_D"]
                     & np.isfinite(cell_df["hydro_disturb_indx"])]
    if len(nonref):
        return TIER_FALLBACK, nonref
    return "", nonref


def build_reference_panel(
    frame: pd.DataFrame,
    eligibility: pd.DataFrame,
    *,
    rule: dict = PANEL_RULE,
    require_complete_eligibility: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Apply the rule. Returns ``(panel, details)``; ``details["rule"]`` is the rule used."""
    _check_rule(rule)
    work, edges = _stratify(frame)
    eligibility = validate_eligibility_frame(eligibility)

    excluded, coverage = _eligibility_exclusions(
        work, eligibility, require_complete=require_complete_eligibility,
        reading=rule["eligibility"]["reading"],
    )
    pool = work.drop(index=list(excluded))
    fallback_order = rule["regulation"]["fallback_order"]

    cell_keys = [f"{a}|{r}" for a in AREA_CLASSES for r in RBI_CLASSES]
    if rule["target_count"] != len(cell_keys):
        raise SelectionError("target_count must equal the number of cells (one basin per cell)")
    rngs = make_cell_rngs(int(rule["seed"]), cell_keys)

    tiers = {}
    for key in cell_keys:
        tier, cands = _tier_pools(pool[pool["cell"] == key])
        if not tier:
            raise SelectionError(f"cell {key} has no admissible non-regulated candidate")
        tiers[key] = (tier, cands)
    # Most constrained first: reference tier before fallback, then fewest candidates, then key.
    order = sorted(cell_keys, key=lambda k: (tiers[k][0] != TIER_REFERENCE, len(tiers[k][1]), k))

    used_huc: set[str] = set()
    rows = []
    for visit, key in enumerate(order, start=1):
        tier, cands = tiers[key]
        fresh = cands[~cands["HUC02"].isin(used_huc)]
        if tier == TIER_FALLBACK and fallback_order == "least_disturbed_first":
            # Least disturbance wins; region freshness only breaks HDI ties.
            least_rows = cands[cands["hydro_disturb_indx"] == cands["hydro_disturb_indx"].min()]
            least_fresh = least_rows[~least_rows["HUC02"].isin(used_huc)]
            region_repeat = least_fresh.empty
            draw_from = least_rows if region_repeat else least_fresh
        else:
            # Reference tier, or fallback "fresh_region_first": region first, then least HDI.
            region_repeat = fresh.empty
            draw_from = cands if region_repeat else fresh
            if tier == TIER_FALLBACK:
                least = draw_from["hydro_disturb_indx"].min()
                draw_from = draw_from[draw_from["hydro_disturb_indx"] == least]
        picked = select_within_cell(draw_from, 1, rngs[key])
        if len(picked) != 1:
            raise SelectionError(f"cell {key}: draw returned {picked}")
        staid = picked[0]
        b = pool.loc[staid]
        used_huc.add(b["HUC02"])
        cell_all = work[work["cell"] == key]
        rows.append({
            "STAID": staid,
            "cell": key,
            "area_class": b["area_class"],
            "rbi_class": b["rbi_class"],
            "rbi_wy2024": float(b["rbi"]),
            "drain_sqkm": float(b["DRAIN_SQKM"]),
            "HUC02": b["HUC02"],
            "macro_region": b["macro_region"],
            "STATE": b["STATE"],
            "gagesii_class": b["gagesii_class"],
            "hydro_disturb_indx": float(b["hydro_disturb_indx"]),
            "regulation_flag_rule_D": bool(b["rule_D"]),
            "regulation_tier": tier,
            "fallback": tier == TIER_FALLBACK,
            "region_repeat": bool(region_repeat),
            "visit_order": visit,
            "cell_population": int(len(cell_all)),
            "cell_eligible": int((pool["cell"] == key).sum()),
            "cell_tier_candidates": int(len(cands)),
            "cell_tier_candidates_unused_huc02": int(len(fresh)),
        })
    panel = pd.DataFrame(rows).sort_values(["area_class", "rbi_class"], key=_class_order).reset_index(drop=True)
    if panel["STAID"].duplicated().any():
        raise SelectionError("duplicate basin in the panel")
    flood_ann = _panel_flood_ineligible_years(panel["STAID"], eligibility)

    details = {
        "rule": rule,
        "rbi_quartile_edges": [float(e) for e in edges],
        "cell_population_counts": {k: int((work["cell"] == k).sum()) for k in cell_keys},
        "eligibility_coverage": coverage,
        "excluded_ineligible": {k: excluded[k] for k in sorted(excluded)},
        "n_excluded_ineligible": len(excluded),
        "n_pool_after_exclusion": int(len(pool)),
        "n_distinct_huc02": int(panel["HUC02"].nunique()),
        "n_distinct_macro_region": int(panel["macro_region"].nunique()),
        "absent_huc02": sorted(set(work["HUC02"]) - set(panel["HUC02"])),
        "absent_macro_regions": sorted(set(work["macro_region"]) - set(panel["macro_region"])),
        "n_fallback": int(panel["fallback"].sum()),
        "n_region_repeat": int(panel["region_repeat"].sum()),
        "panel_flood_ineligible_years": flood_ann,
        "n_panel_flood_ineligible_basin_years": sum(len(v) for v in flood_ann.values()),
    }
    return panel, details


def _panel_flood_ineligible_years(staids, eligibility: pd.DataFrame) -> dict:
    """C5 annotation: {STAID: [{"water_year", "reason"}]} for panel basin-years with flood_eligible False.

    Read from the eligibility table only (no score); panel basins without such a year are omitted.
    """
    rows = eligibility[eligibility["STAID"].isin(set(staids)) & ~eligibility["flood_eligible"]]
    out: dict[str, list[dict]] = {}
    for row in rows.sort_values(["STAID", "water_year"]).itertuples():
        out.setdefault(row.STAID, []).append({"water_year": int(row.water_year), "reason": row.reason})
    return out


def _class_order(col: pd.Series) -> pd.Series:
    order = {v: i for i, v in enumerate(AREA_CLASSES + RBI_CLASSES)}
    return col.map(order)


def _stratify(frame: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Guard the frame, sort it by STAID and add rbi_class / cell.

    Sorting first makes every seeded step independent of the caller's row
    order (``select_within_cell`` shuffles each HUC02 group in frame order).
    Strata are defined on the full development pool, before eligibility exclusion.
    """
    if (frame["STATE"] == "CA").any():
        raise SelectionError("California basin in the selection frame")
    if frame["rbi"].isna().any() or not np.isfinite(frame["rbi"]).all():
        raise SelectionError("non-finite WY2024 RBI in the development population")
    bad_area = sorted(set(frame["area_class"]) - set(AREA_CLASSES))
    if bad_area:
        raise SelectionError(f"unknown area_class values {bad_area}")
    if not frame.index.is_unique:
        raise SelectionError("duplicate STAID in the selection frame")
    work = frame.sort_index().copy()
    edges = compute_skill_quartile_edges(work["rbi"])
    work["rbi_class"] = assign_skill_stratum(work["rbi"], edges).map(_RBI_CLASS_LABELS)
    work["cell"] = work["area_class"] + "|" + work["rbi_class"]
    return work, edges


def eligibility_reading_effects(frame: pd.DataFrame, eligibility: pd.DataFrame) -> dict:
    """Score-blind population effect of each C5 reading (attributes + eligibility flags only).

    For each reading in ELIGIBILITY_READINGS: how many development basins it
    removes, per cell and per HUC02, and how many unregulated GAGES-II Ref
    basins (the panel's first tier) are left per cell. Reads no score. Does
    not require complete coverage; ``coverage`` says whether it was.
    """
    work, _ = _stratify(frame)
    ref_ok = (work["gagesii_class"] == "Ref") & ~work["rule_D"]
    by_cell = pd.DataFrame({"n_population": work.groupby("cell").size(),
                            "n_ref_unregulated": ref_ok.groupby(work["cell"]).sum()})
    by_huc = pd.DataFrame({"n_population": work.groupby("HUC02").size()})
    coverage = None
    for reading in ELIGIBILITY_READINGS:
        excluded, coverage = _eligibility_exclusions(work, eligibility, require_complete=False, reading=reading)
        gone = work.index.isin(list(excluded))
        by_cell[f"removed_{reading}"] = pd.Series(gone, index=work.index).groupby(work["cell"]).sum()
        by_cell[f"ref_unregulated_left_{reading}"] = (
            pd.Series(ref_ok.to_numpy() & ~gone, index=work.index).groupby(work["cell"]).sum()
        )
        by_huc[f"removed_{reading}"] = pd.Series(gone, index=work.index).groupby(work["HUC02"]).sum()
    cell_keys = [f"{a}|{r}" for a in AREA_CLASSES for r in RBI_CLASSES]
    by_cell = by_cell.reindex(cell_keys).fillna(0).astype(int)
    by_cell.index.name = "cell"
    by_huc = by_huc.sort_index().astype(int)
    by_huc.index.name = "HUC02"
    totals = {f"removed_{r}": int(by_cell[f"removed_{r}"].sum()) for r in ELIGIBILITY_READINGS}
    return {"coverage": coverage, "totals": totals, "by_cell": by_cell, "by_huc02": by_huc}


def code_identity(project_root, *, extra_files=()) -> dict:
    """Git HEAD, sha256 and git status of every file whose code decides the panel.

    ``dirty`` is True when git is unavailable or any file is modified, staged,
    untracked or ignored; a FROZEN panel must be written from clean, committed code.
    """
    import subprocess
    import sys

    root = Path(project_root).resolve()
    files = [Path(sys.modules[name].__file__) for name in CODE_MODULES] + [Path(p) for p in extra_files]

    def _git(*args):
        try:
            out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout

    head = _git("rev-parse", "HEAD")
    head = head.strip() if head else None
    entries = {}
    for f in files:
        f = f.resolve()
        rel = f.relative_to(root).as_posix()
        status = _git("status", "--porcelain", "--ignored", "--untracked-files=all", "--", rel)
        # porcelain v1: two status characters (e.g. "??", " M", "!!"); "" = clean; None = git failed
        entries[rel] = {"sha256": sha256_of(f), "git_status": None if status is None else status[:2]}
    dirty = head is None or any(e["git_status"] != "" for e in entries.values())
    return {"git_head": head, "dirty": dirty, "files": entries}


# ---------------------------------------------------------------------------
# Frozen document
# ---------------------------------------------------------------------------

def panel_document(panel: pd.DataFrame, details: dict, input_paths: dict, *, project_root, status: str,
                   code: dict | None = None) -> dict:
    """The JSON document that freezes the rule actually used, the code identity and the basin list."""
    from datetime import datetime, timezone

    root = Path(project_root).resolve()
    details = dict(details)
    rule = details.pop("rule")

    def _rel(p: Path) -> str:
        p = Path(p).resolve()
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            return p.as_posix()

    inputs = {
        name: {"path": _rel(p), "sha256": sha256_of(p)} for name, p in sorted(input_paths.items())
    }
    return {
        "panel_id": PANEL_ID,
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "decision_log_entries": ["2026-11-16 reference-panel addendum", "2026-11-18 rule-based only",
                                 "2026-11-19 reference-panel open choices C1, C3, C4",
                                 "2026-11-22 reference-panel C5 (option C)"],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": rule,
        "code_identity": code,
        "inputs": inputs,
        "details": details,
        "basin_ids": panel["STAID"].tolist(),
        "basins": panel.to_dict(orient="records"),
    }


def write_frozen_panel(document: dict, out_json, *, force: bool = False) -> tuple[Path, str]:
    """Write the JSON (sorted keys, LF) and a ``.sha256`` sidecar; return (path, digest)."""
    out = Path(out_json)
    side = out.with_name(out.name + ".sha256")
    if not force and (out.exists() or side.exists()):
        raise SelectionError(f"{out} or its .sha256 already exists; the panel is frozen (use force only on purpose)")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    out.write_bytes(text.encode("utf-8"))
    digest = sha256_of(out)
    side.write_bytes(f"{digest}  {out.name}\n".encode("utf-8"))
    return out, digest
