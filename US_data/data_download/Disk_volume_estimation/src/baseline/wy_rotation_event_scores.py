"""Event scores (recall, precision, CSI) on the water-year rotation's assessment years WY2021-WY2025.

Implements the decision of 2026-12-03 (``docs/decision_log.md``, "Event scores ... record only") on the
design note ``.scratch_local/event_score_design_20261203/DESIGN_NOTE_event_scores.md``. Report only: this
module computes numbers and writes no verdict.

Three steps, each its own command, run in this order:

``freeze``  (observations only; no run folder or prediction is opened)
    Reads each basin's per-basin 2-year and 5-year thresholds from a frozen CSV (sha256 checked), applies
    the national floor, reads the assessment-year targets of every cycle from the package through the
    sealed reader (NH period ``test``), admits the hours with a finite target and a valid 120 h input
    history (the inputs-only rule of eligibility table v002), converts them to m^3/s with the basin area
    derived exactly as the sealed scorer derives it, and builds the observed events with the unchanged
    2026-11-19 rule and the 2026-12-03 gap rule. Writes, once, the threshold table, the observed event
    lists per basin-year and the counts per group-cycle, then a manifest citing every input and output by
    sha256. Nothing here depends on any model.

``score``  (one cycle; needs the frozen manifest's sha256, pinned after review)
    Verifies the frozen files, loads the stage-C score file of the cycle, and for each kept NH result file
    (sha256 must equal the one the stage-C score file cites) rebuilds the admitted series with the
    stage-C reading code (:func:`wy_rotation_scoring.sealed_period_series`), checks that the observed
    events rebuilt from it equal the frozen ones, builds the predicted events with the same threshold and
    gap rule, matches them and counts hits, misses and false alarms per basin.

``compare``  (after all five cycles)
    Pools the counts per group and cycle, forms the arm-minus-reference differences of CSI, recall and
    precision for the stage-C comparisons C1-C4 (C1 first, C2 beside it), the k-of-5 sign count, the
    basin-bootstrap interval (2,000 resamples, seed 20261115, years kept together, as stage C), the absolute
    rates per role, the dropped-event counts, the hit errors and the two descriptive near-threshold checks.

Event rule (2026-11-19, unchanged): an event is a run of hours with Q >= T, runs fewer than 24 h apart are
merged, minimum duration 1 h, the peak is the largest value of the merged span. An observed and a
predicted event match when their above-threshold spans, each widened by +-6 h, overlap; one to one, the
smallest peak-time difference first (ties by observed, then predicted event order). Events are counted
inside each water year (the grid is the water year's target-time window).

Gap rule (2026-12-03): a "bad" hour is an hour of the water-year grid without an admitted observation
(missing target or no prediction because the 120 h input history holds a gap hour). An event, observed or
predicted, whose span widened by 1 h on each side touches a run of >= 3 consecutive bad hours is dropped
from its list; the dropped counts are reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import nh_raw_space_evaluation as nre
from . import wy_rotation_assessment as wa
from . import wy_rotation_runs as rot
from . import wy_rotation_scoring as sc
from . import wy_rotation_split as wy
from .nh_raw_space_evaluation import (
    DEFAULT_MAX_RELATIVE_MAD,
    DEFAULT_MIN_AREA_SAMPLES,
    RawSpaceEvaluationError,
    derive_basin_area_km2_from_netcdf,
)
from .nh_seed_evaluation import basin_netcdf_path, period_results_path
from .units import runoff_mm_per_h_to_discharge_m3s

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVENT_SCORES_VERSION = "wy_rotation_event_scores_v001"
PERIOD = wa.PERIOD  # NH "test" = the cycle's assessment year

# 2026-11-19 rule (unchanged) and 2026-12-03 gap rule
MERGE_GAP_H = 24      # runs with fewer than 24 h between them are one event
MATCH_TAU_H = 6       # each above-threshold span widened by +-6 h for matching
MIN_DURATION_H = 1
GAP_RUN_MIN_H = 3     # a run of >= 3 consecutive bad hours ...
GAP_TOUCH_H = 1       # ... touching the event span widened by 1 h on each side drops the event
MIN_EVENTS_PER_CELL = 30
MIN_USABLE_YEARS = 15
SNOW_FRACTION_MIN = 0.3
SEQ_LENGTH = sc.ELIGIBILITY_SEQ_LENGTH  # 120: the history rule of the stage-C runs
LINES = ("q2", "q5")  # main line: 2-year flood; secondary: 5-year flood
RATES = ("csi", "recall", "precision")
NEAR_QUANTILES = (5, 10, 25, 50, 75, 90, 95)
NEAR_BIN_EDGES = (0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, math.inf)
HIT_QUANTILES = (10, 25, 50, 75, 90)

THRESHOLD_COLUMNS = ("STAID", "n_usable", "q2_m3s", "q5_m3s")
BASIN_META_COLUMNS = ("STAID", "DRAIN_SQKM", "HUC02", "frac_snow")
DEFAULT_SELECTION_POLICY = "config/stage1_compact_package_selection_v001.yaml"

FROZEN_THRESHOLDS_JSON = "event_thresholds.json"
FROZEN_THRESHOLDS_CSV = "event_thresholds.csv"
FROZEN_EVENTS_TEMPLATE = "observed_events_cycle{cycle}.json"
FROZEN_COUNTS_CSV = "observed_counts.csv"
FROZEN_MANIFEST = "freeze_manifest.json"
SCORE_TEMPLATE = "cycle{cycle}_event_scores.json"
COMPARISON_JSON = "event_score_comparison.json"
COMPARISON_MD = "event_score_comparison.md"

STATUS_SCORED = "scored"
STATUS_NO_FINITE_TARGET = "no_finite_target"   # stage-C G1 (explained missing)
STATUS_AREA_EXCLUDED = "area_excluded"         # stage-C G3

EXCLUDED_NO_ROW = "no_threshold_row"
EXCLUDED_FEW_YEARS = "fewer_than_15_usable_years"
EXCLUDED_NONFINITE = "threshold_not_finite"
EXCLUDED_NOT_POSITIVE = "threshold_not_positive"


class WyRotationEventScoreError(wa.WyRotationAssessmentError):
    """Event scoring refused (fail closed)."""


# ============================================================================ pure event functions

def runs(mask) -> tuple[np.ndarray, np.ndarray]:
    """Start and end indices (both inclusive) of the True runs of ``mask``."""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    br = np.flatnonzero(np.diff(idx) > 1)
    return np.r_[idx[0], idx[br + 1]].astype(np.int64), np.r_[idx[br], idx[-1]].astype(np.int64)


def build_events(values, threshold: float) -> list[tuple[int, int, int, float]]:
    """Events of ``values`` (one water-year grid, NaN = no value) at ``threshold``:
    runs of hours with value >= threshold, merged when fewer than :data:`MERGE_GAP_H`
    hours lie between them. Each event is ``(start, end, peak_index, peak_value)``;
    the peak is the largest value of the merged span (first hour on a tie)."""
    v = np.asarray(values, dtype=np.float64)
    t = float(threshold)
    if not math.isfinite(t) or t <= 0:
        raise WyRotationEventScoreError(f"threshold must be finite and > 0, got {threshold!r}")
    with np.errstate(invalid="ignore"):
        above = np.isfinite(v) & (v >= t)
    s, e = runs(above)
    if s.size == 0:
        return []
    ms, me = [int(s[0])], [int(e[0])]
    for a, b in zip(s[1:], e[1:]):
        if a - me[-1] - 1 < MERGE_GAP_H:
            me[-1] = int(b)
        else:
            ms.append(int(a))
            me.append(int(b))
    out = []
    for a, b in zip(ms, me):
        if b - a + 1 < MIN_DURATION_H:
            continue
        seg = v[a:b + 1]
        k = int(np.nanargmax(seg))
        out.append((a, b, a + k, float(seg[k])))
    return out


def bad_runs(bad_mask) -> list[tuple[int, int]]:
    """Runs of at least :data:`GAP_RUN_MIN_H` consecutive bad hours, as (start, end)."""
    s, e = runs(bad_mask)
    keep = (e - s + 1) >= GAP_RUN_MIN_H
    return [(int(a), int(b)) for a, b in zip(s[keep], e[keep])]


def split_gap_events(events: Sequence[tuple], gap_runs: Sequence[tuple[int, int]]) -> tuple[list, list]:
    """(kept, dropped): an event whose span widened by :data:`GAP_TOUCH_H` on each
    side touches a run in ``gap_runs`` is dropped. No widening is clipped or
    extended beyond the grid (a run cannot lie outside it)."""
    if not gap_runs:
        return list(events), []
    gs = np.array([g[0] for g in gap_runs], dtype=np.int64)
    ge = np.array([g[1] for g in gap_runs], dtype=np.int64)
    kept, dropped = [], []
    for ev in events:
        a, b = ev[0] - GAP_TOUCH_H, ev[1] + GAP_TOUCH_H
        (dropped if bool(np.any((gs <= b) & (ge >= a))) else kept).append(ev)
    return kept, dropped


def match_events(obs_events: Sequence[tuple], sim_events: Sequence[tuple],
                 tau: int = MATCH_TAU_H) -> list[tuple[int, int]]:
    """One-to-one matching: candidate pairs are those whose spans, each widened by
    ``tau`` hours, overlap; pairs are taken greedily by smallest absolute
    peak-time difference, ties by (observed index, predicted index). Returns
    the matched (observed index, predicted index) pairs, sorted."""
    cand = []
    for i, o in enumerate(obs_events):
        for j, s in enumerate(sim_events):
            if o[0] - tau <= s[1] + tau and s[0] - tau <= o[1] + tau:
                cand.append((abs(int(s[2]) - int(o[2])), i, j))
    cand.sort()
    used_o, used_s, pairs = set(), set(), []
    for _, i, j in cand:
        if i in used_o or j in used_s:
            continue
        used_o.add(i)
        used_s.add(j)
        pairs.append((i, j))
    return sorted(pairs)


def _window_max(values: np.ndarray, start: int, end: int, tau: int = MATCH_TAU_H) -> Optional[float]:
    seg = values[max(0, start - tau):min(values.size, end + tau + 1)]
    seg = seg[np.isfinite(seg)]
    return float(seg.max()) if seg.size else None


def score_basin_year(obs_grid, sim_grid, threshold: float, obs_kept: Sequence[tuple],
                     gap_runs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Hits, misses and false alarms of one basin-year at one line, with the hit
    errors and the two descriptive near-threshold ratios (decision point 7).
    ``obs_kept`` are the frozen observed events (after the gap drop); predicted
    events are built from ``sim_grid`` and gap-dropped with the same runs."""
    obs = np.asarray(obs_grid, dtype=np.float64)
    sim = np.asarray(sim_grid, dtype=np.float64)
    t = float(threshold)
    sim_all = build_events(sim, t)
    sim_kept, sim_dropped = split_gap_events(sim_all, gap_runs)
    obs_kept = [tuple(e) for e in obs_kept]
    pairs = match_events(obs_kept, sim_kept)
    mo = {i for i, _ in pairs}
    ms = {j for _, j in pairs}
    hits = []
    for i, j in pairs:
        o, s = obs_kept[i], sim_kept[j]
        hits.append([i, j, (s[3] - o[3]) / o[3], int(s[2]) - int(o[2])])
    miss_ratio = [_ratio(_window_max(sim, o[0], o[1]), t) for i, o in enumerate(obs_kept) if i not in mo]
    fa_ratio = [_ratio(_window_max(obs, s[0], s[1]), t) for j, s in enumerate(sim_kept) if j not in ms]
    return {"H": len(pairs), "M": len(obs_kept) - len(pairs), "F": len(sim_kept) - len(pairs),
            "n_sim_events": len(sim_kept), "n_sim_dropped_gap": len(sim_dropped),
            "hits": hits, "miss_ratio": miss_ratio, "fa_ratio": fa_ratio}


def _ratio(x: Optional[float], t: float) -> Optional[float]:
    return None if x is None else float(x) / t


def rates(h: float, m: float, f: float) -> dict[str, Optional[float]]:
    def div(a, b):
        return float(a) / float(b) if b > 0 else None
    return {"csi": div(h, h + m + f), "recall": div(h, h + m), "precision": div(h, h + f)}


# ============================================================================ small helpers

def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _index_sha256(idx: np.ndarray) -> str:
    return _sha_bytes(np.ascontiguousarray(np.asarray(idx, dtype=np.int64)).tobytes())


def _repo_commit(root: Path) -> Optional[str]:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None


def _check_sha(path: Path, expected: str, what: str) -> str:
    if not isinstance(expected, str) or len(expected) != 64:
        raise WyRotationEventScoreError(f"{what}: an expected sha256 (64 hex characters) is required")
    if not Path(path).is_file():
        raise WyRotationEventScoreError(f"{what} {path} not found")
    got = sc.sha256_file(path)
    if got != expected.lower():
        raise WyRotationEventScoreError(f"{what} {path} has sha256 {got}, expected {expected}")
    return got


def water_year_grid(awy: int) -> tuple[np.datetime64, int]:
    """First hour (target time) and number of hours of water year ``awy``."""
    w = wy.water_year_target_window(int(awy))
    first = np.datetime64(w.first.to_datetime64(), "ns")
    last = np.datetime64(w.last.to_datetime64(), "ns")
    return first, int((last - first) // np.timedelta64(1, "h")) + 1


def grid_index(issue_dates, *, grid_first: np.datetime64, n_hours: int, lead_hours: int) -> np.ndarray:
    """Water-year grid position of the target time (issue + lead) of each issue date; outside raises."""
    t = np.asarray(issue_dates).astype("datetime64[ns]") + np.timedelta64(int(lead_hours), "h")
    off = (t - grid_first).astype("timedelta64[ns]").astype(np.int64)
    hour = np.int64(3_600_000_000_000)
    if np.any(off % hour):
        raise WyRotationEventScoreError("a target time is not on the hourly grid")
    idx = off // hour
    if idx.size and (idx.min() < 0 or idx.max() >= n_hours):
        raise WyRotationEventScoreError("a target time lies outside the assessment water year")
    if idx.size and np.any(np.diff(idx) <= 0):
        raise WyRotationEventScoreError("target times are not strictly increasing")
    return idx.astype(np.int64)


def place_on_grid(idx: np.ndarray, values, n_hours: int) -> np.ndarray:
    g = np.full(n_hours, np.nan, dtype=np.float64)
    g[idx] = np.asarray(values, dtype=np.float64)
    return g


def _events_json(events) -> list[list]:
    return [[int(a), int(b), int(p), float(v)] for a, b, p, v in events]


def _same_events(a: Sequence, b: Sequence, rtol: float) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if tuple(int(v) for v in x[:3]) != tuple(int(v) for v in y[:3]):
            return False
        if abs(float(x[3]) - float(y[3])) > rtol * max(abs(float(x[3])), abs(float(y[3])), 1e-12):
            return False
    return True


# Package targets are read as float64 from the NetCDF; NH writes its observed series as float32 (the
# 2026-10-21 lesson: cross-run observation gates need a tolerance). Peak values of the rebuilt observed
# events must agree to this relative tolerance; event spans and peak hours must agree exactly.
OBS_PEAK_RTOL = 1e-6


# ============================================================================ thresholds

def load_thresholds(path, *, expected_sha256: str, floor_mm_h: float, basin_meta, basin_meta_sha256: str,
                    population: Sequence[str], region_map: Mapping[str, str]) -> dict[str, Any]:
    """The frozen threshold table, one row per population basin.

    T = max(q_own, floor_mm_h * DRAIN_SQKM / 3.6) per line (2026-12-03 floor rule; the area is the
    basin_meta drainage area, the one the threshold producer uses for its mm/h columns). A basin is
    excluded from a line when it has no row, fewer than 15 usable water years, a non-finite own flood,
    or T <= 0. Region from HUC02 through the selection policy's macro-region map; snow = frac_snow >= 0.3."""
    import pandas as pd

    _check_sha(Path(path), expected_sha256, "threshold file")
    _check_sha(Path(basin_meta), basin_meta_sha256, "basin_meta file")
    floor = float(floor_mm_h)
    if not math.isfinite(floor) or floor < 0:
        raise WyRotationEventScoreError(f"floor_mm_h must be finite and >= 0, got {floor_mm_h!r}")
    thr = pd.read_csv(path, dtype={"STAID": str})
    missing_cols = [c for c in THRESHOLD_COLUMNS if c not in thr.columns]
    if missing_cols:
        raise WyRotationEventScoreError(f"threshold file {path} lacks column(s) {missing_cols}")
    if thr["STAID"].duplicated().any():
        raise WyRotationEventScoreError(f"threshold file {path} has duplicate STAID rows")
    meta = pd.read_csv(basin_meta, dtype={"STAID": str, "HUC02": str})
    missing_cols = [c for c in BASIN_META_COLUMNS if c not in meta.columns]
    if missing_cols:
        raise WyRotationEventScoreError(f"basin_meta {basin_meta} lacks column(s) {missing_cols}")
    pop = sorted(map(str, population))
    if set(meta["STAID"]) != set(pop) or meta["STAID"].duplicated().any():
        raise WyRotationEventScoreError("basin_meta rows are not exactly the development population")
    meta = meta.set_index("STAID")
    thr = thr.set_index("STAID")
    rows = {}
    for b in pop:
        m = meta.loc[b]
        area = float(m["DRAIN_SQKM"])
        snow = float(m["frac_snow"])
        if not (math.isfinite(area) and area > 0):
            raise WyRotationEventScoreError(f"basin {b}: basin_meta DRAIN_SQKM {area!r} is not a positive number")
        if not math.isfinite(snow):
            raise WyRotationEventScoreError(f"basin {b}: basin_meta frac_snow is not finite")
        from .compact_selection import macro_region_for_huc02

        region = macro_region_for_huc02(str(m["HUC02"]), dict(region_map))
        floor_m3s = float(runoff_mm_per_h_to_discharge_m3s(floor, area))
        row = {"STAID": b, "region": region, "snow": bool(snow >= SNOW_FRACTION_MIN), "frac_snow": snow,
               "HUC02": str(m["HUC02"]), "DRAIN_SQKM": area, "floor_m3s": floor_m3s}
        n_usable = None
        if b in thr.index:
            nu = thr.loc[b, "n_usable"]
            n_usable = int(nu) if pd.notna(nu) else 0
        row["n_usable"] = n_usable
        for line in LINES:
            q = None
            reason = None
            if b not in thr.index:
                reason = EXCLUDED_NO_ROW
            else:
                qv = thr.loc[b, f"{line}_m3s"]
                q = float(qv) if pd.notna(qv) else None
                if n_usable < MIN_USABLE_YEARS:
                    reason = EXCLUDED_FEW_YEARS
                elif q is None or not math.isfinite(q):
                    reason = EXCLUDED_NONFINITE
            t = None
            lifted = False
            if reason is None:
                t = max(q, floor_m3s)
                lifted = floor_m3s > q
                if not (math.isfinite(t) and t > 0):
                    reason, t = EXCLUDED_NOT_POSITIVE, None
            row.update({f"{line}_own_m3s": q, f"{line}_T_m3s": t, f"{line}_floor_lifted": bool(lifted),
                        f"{line}_excluded": reason})
        rows[b] = row
    counts = {line: {"n_scored_line": sum(1 for r in rows.values() if r[f"{line}_excluded"] is None),
                     "n_floor_lifted": sum(1 for r in rows.values() if r[f"{line}_floor_lifted"]),
                     "excluded": _count_values(r[f"{line}_excluded"] for r in rows.values()
                                               if r[f"{line}_excluded"] is not None)} for line in LINES}
    return {"floor_mm_h": floor, "rows": rows, "counts": counts}


def _count_values(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def region_names(region_map: Mapping[str, str], rows: Mapping[str, Mapping]) -> list[str]:
    """The macro regions holding population basins, in the policy's order."""
    present = {r["region"] for r in rows.values()}
    seen = []
    for name in dict.fromkeys(region_map.values()):
        if name in present:
            seen.append(name)
    return seen


def group_members(rows: Mapping[str, Mapping], regions: Sequence[str]) -> dict[str, set]:
    groups = {"national": set(rows)}
    for r in regions:
        groups[f"region:{r}"] = {b for b, v in rows.items() if v["region"] == r}
    groups["snow"] = {b for b, v in rows.items() if v["snow"]}
    groups["non_snow"] = {b for b, v in rows.items() if not v["snow"]}
    return groups


# ============================================================================ freeze (observations only)

class _FreezeContext:
    """Per-cycle sealing, history mask and grid; built once per worker."""

    def __init__(self, project_root, contract_path, data_dir):
        self.root = Path(project_root)
        self.data_dir = Path(data_dir)
        gaps, self.gap_sha256 = sc.load_package_gap_timestamps(self.data_dir)
        self.cycles = {}
        for row in wy.ROTATION_TABLE_V001:
            k = int(row.cycle)
            sealing = nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(contract_path),
                                                  nre.ROTATION_CYCLE_CONFIG_KEY: k}, project_root=self.root)
            info = wa.check_assessment_sealing(sealing, cycle=k, project_root=self.root)
            history = sc.history_valid_mask(sealing, gaps, seq_length=SEQ_LENGTH, period=PERIOD)
            first, n = water_year_grid(info["assessment_wy"])
            self.cycles[k] = {"sealing": sealing, "info": info, "history": history, "grid_first": first,
                              "n_hours": n}


_CTX: dict[str, Any] = {}


def _init_worker(project_root, contract_path, data_dir, thresholds_rows):
    _CTX["ctx"] = _FreezeContext(project_root, contract_path, data_dir)
    _CTX["rows"] = thresholds_rows


def _derive_area(data_dir: Path, basin: str, sealing) -> tuple[Optional[float], Optional[str]]:
    """The sealed scorer's area derivation (``raw_space_metrics_for_run_period``), cycle-specific
    training windows; returns (area, None) or (None, reason) for an area-excluded basin."""
    try:
        res = derive_basin_area_km2_from_netcdf(
            basin_netcdf_path(data_dir, basin), basin_id=basin, target_variable=sc.TARGET,
            lead_hours=sealing.lead_hours, min_samples=DEFAULT_MIN_AREA_SAMPLES,
            max_relative_mad=DEFAULT_MAX_RELATIVE_MAD, observation_cutoff=None,
            readable_windows=sealing.training_windows, observation_upper_bound=sealing.upper_bound)
    except RawSpaceEvaluationError as exc:
        return None, str(exc)
    if not res.consistent:
        return None, f"area derivation inconsistent: relative_mad={res.relative_mad:.6g}"
    return float(res.area_km2), None


def freeze_basin(basin: str, ctx: Optional[_FreezeContext] = None,
                 thresholds_rows: Optional[Mapping] = None) -> dict[int, dict[str, Any]]:
    """Observed events of one basin in every cycle (observations only)."""
    ctx = ctx or _CTX["ctx"]
    trow = (thresholds_rows or _CTX["rows"])[basin]
    path = rot.package_series_path(ctx.data_dir, basin)
    if path is None:
        raise WyRotationEventScoreError(f"basin {basin}: no package NetCDF in {ctx.data_dir / 'time_series'}")
    out = {}
    for k, c in ctx.cycles.items():
        sealing = c["sealing"]
        dates, values = rot.read_admissible_period_targets(path, sealing=sealing, target=sc.TARGET, period=PERIOD)
        finite = np.isfinite(values)
        if not finite.any():
            out[k] = {"status": STATUS_NO_FINITE_TARGET}
            continue
        area, reason = _derive_area(ctx.data_dir, basin, sealing)
        if area is None:
            out[k] = {"status": STATUS_AREA_EXCLUDED, "area_reason": reason}
            continue
        admitted = finite & c["history"].at(dates)
        adm_dates = dates[admitted]
        obs = np.asarray(runoff_mm_per_h_to_discharge_m3s(values[admitted], area), dtype=np.float64)
        idx = grid_index(adm_dates, grid_first=c["grid_first"], n_hours=c["n_hours"],
                         lead_hours=sealing.lead_hours)
        grid = place_on_grid(idx, obs, c["n_hours"])
        gaps = bad_runs(~np.isfinite(grid))
        entry = {"status": STATUS_SCORED, "area_km2": area, "n_admitted": int(admitted.sum()),
                 "admitted_index_sha256": _index_sha256(idx),
                 "obs_fingerprint": sc.series_fingerprint(adm_dates, obs),
                 "n_bad_hours": int((~np.isfinite(grid)).sum()), "bad_runs": [list(g) for g in gaps], "lines": {}}
        for line in LINES:
            t = trow[f"{line}_T_m3s"]
            if t is None:
                entry["lines"][line] = None
                continue
            kept, dropped = split_gap_events(build_events(grid, t), gaps)
            entry["lines"][line] = {"T_m3s": t, "kept": _events_json(kept), "dropped": _events_json(dropped)}
        out[k] = entry
    return out


def observed_counts(per_cycle: Mapping[int, Mapping[str, Mapping]], groups: Mapping[str, set]) -> list[dict]:
    """Counts per (line, group, cycle): basins scored on the line, kept events, gap-dropped events."""
    rows = []
    for line in LINES:
        for gname, members in groups.items():
            for k in sorted(per_cycle):
                n_b = n_ev = n_dr = 0
                for b in sorted(members):
                    e = per_cycle[k].get(b)
                    if not e or e["status"] != STATUS_SCORED or e["lines"].get(line) is None:
                        continue
                    n_b += 1
                    n_ev += len(e["lines"][line]["kept"])
                    n_dr += len(e["lines"][line]["dropped"])
                rows.append({"line": line, "group": gname, "cycle": int(k),
                             "water_year": int(wa.assessment_wy(k)), "n_basins": n_b, "n_events": n_ev,
                             "n_dropped_gap": n_dr, "below_min_events": bool(n_ev < MIN_EVENTS_PER_CELL)})
    return rows


def _counts_csv_bytes(rows: Sequence[Mapping]) -> bytes:
    cols = ("line", "group", "cycle", "water_year", "n_basins", "n_events", "n_dropped_gap", "below_min_events")
    lines = [",".join(cols)] + [",".join(str(r[c]) for c in cols) for r in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _thresholds_csv_bytes(rows: Mapping[str, Mapping]) -> bytes:
    cols = ["STAID", "region", "HUC02", "snow", "frac_snow", "DRAIN_SQKM", "n_usable", "floor_m3s"]
    for line in LINES:
        cols += [f"{line}_own_m3s", f"{line}_T_m3s", f"{line}_floor_lifted", f"{line}_excluded"]

    def fmt(v):
        if v is None:
            return ""
        if isinstance(v, float):
            return repr(v)
        return str(v)
    out = [",".join(cols)] + [",".join(fmt(rows[b][c]) for c in cols) for b in sorted(rows)]
    return ("\n".join(out) + "\n").encode("utf-8")


def freeze(*, project_root, contract_path, data_dir, thresholds_path, thresholds_sha256: str, floor_mm_h: float,
           basin_meta, basin_meta_sha256: str, out_dir, selection_policy=None, workers: int = 1) -> dict[str, Any]:
    """Write the frozen threshold table, observed event lists and counts, then the manifest (last)."""
    from .compact_selection import build_macro_region_map, load_selection_policy

    root = Path(project_root).resolve()
    out = Path(out_dir).resolve()
    if root not in out.parents:
        raise WyRotationEventScoreError(f"out_dir {out} is not below the project root {root}")
    if (out / FROZEN_MANIFEST).exists():
        raise WyRotationEventScoreError(f"{out / FROZEN_MANIFEST} exists; the frozen lists are written once")
    contract = wy.load_split_contract(contract_path)
    population = [str(b) for b in wy.verify_basin_population(contract, root)]
    policy_path = Path(selection_policy) if selection_policy else root / DEFAULT_SELECTION_POLICY
    region_map = build_macro_region_map(load_selection_policy(policy_path))
    thr = load_thresholds(thresholds_path, expected_sha256=thresholds_sha256, floor_mm_h=floor_mm_h,
                          basin_meta=basin_meta, basin_meta_sha256=basin_meta_sha256, population=population,
                          region_map=region_map)
    regions = region_names(region_map, thr["rows"])
    groups = group_members(thr["rows"], regions)

    basins = sorted(population)
    ctx = _FreezeContext(root, contract_path, data_dir)  # also checks every cycle's sealing up front
    if workers and workers > 1:
        from multiprocessing import Pool

        with Pool(int(workers), initializer=_init_worker,
                  initargs=(root, str(contract_path), str(data_dir), thr["rows"])) as pool:
            results = pool.map(freeze_basin, basins, chunksize=8)
    else:
        results = [freeze_basin(b, ctx, thr["rows"]) for b in basins]
    per_cycle: dict[int, dict[str, Any]] = {k: {} for k in ctx.cycles}
    for b, res in zip(basins, results):
        for k, entry in res.items():
            per_cycle[k][b] = entry

    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    thr_record = {"schema": "flashnh_wy_rotation_event_thresholds", "schema_version": 1,
                  "event_scores_version": EVENT_SCORES_VERSION, "floor_mm_h": thr["floor_mm_h"],
                  "min_usable_years": MIN_USABLE_YEARS, "snow_fraction_min": SNOW_FRACTION_MIN,
                  "regions": regions, "counts": thr["counts"], "rows": thr["rows"]}
    outputs[FROZEN_THRESHOLDS_JSON] = sc._write_new(out / FROZEN_THRESHOLDS_JSON, thr_record)
    outputs[FROZEN_THRESHOLDS_CSV] = sc._write_bytes_once(out / FROZEN_THRESHOLDS_CSV,
                                                          _thresholds_csv_bytes(thr["rows"]))
    status_counts = {}
    for k in sorted(per_cycle):
        c = ctx.cycles[k]
        name = FROZEN_EVENTS_TEMPLATE.format(cycle=k)
        status = {b: e["status"] for b, e in per_cycle[k].items()}
        status_counts[str(k)] = _count_values(status.values())
        record = {"schema": "flashnh_wy_rotation_observed_events", "schema_version": 1,
                  "event_scores_version": EVENT_SCORES_VERSION, "cycle": int(k),
                  "water_year": int(c["info"]["assessment_wy"]), "period": PERIOD, "sealing": c["info"],
                  "grid_first_utc": str(np.datetime_as_string(c["grid_first"], unit="s")),
                  "n_grid_hours": c["n_hours"], "lead_hours": int(c["sealing"].lead_hours),
                  "seq_length": SEQ_LENGTH, "history_mask": c["history"].info,
                  "no_finite_target": sorted(b for b, s in status.items() if s == STATUS_NO_FINITE_TARGET),
                  "area_excluded": sorted(b for b, s in status.items() if s == STATUS_AREA_EXCLUDED),
                  "basins": per_cycle[k]}
        outputs[name] = sc._write_new(out / name, record)
    counts = observed_counts(per_cycle, groups)
    outputs[FROZEN_COUNTS_CSV] = sc._write_bytes_once(out / FROZEN_COUNTS_CSV, _counts_csv_bytes(counts))
    small = [{k: r[k] for k in ("line", "group", "cycle", "n_events")} for r in counts if r["below_min_events"]]
    manifest = {
        "schema": "flashnh_wy_rotation_event_freeze_manifest", "schema_version": 1,
        "event_scores_version": EVENT_SCORES_VERSION, "module_sha256": sc.sha256_file(__file__),
        "repo_commit": _repo_commit(root), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "inputs": {"thresholds": {"path": str(thresholds_path), "sha256": thresholds_sha256.lower()},
                   "basin_meta": {"path": str(basin_meta), "sha256": basin_meta_sha256.lower()},
                   "selection_policy": {"path": str(policy_path), "sha256": sc.sha256_file(policy_path)},
                   "split_contract": {"path": str(contract_path), "contract_id": contract.get("contract_id"),
                                      "checksum_sha256": contract["checksum_sha256"]},
                   "data_dir": str(Path(data_dir).resolve()), "gap_timestamps_sha256": ctx.gap_sha256},
        "population": {"n_basins": len(population), "sha256": wa.population_sha256(population)},
        "constants": {"floor_mm_h": thr["floor_mm_h"], "merge_gap_h": MERGE_GAP_H, "match_tau_h": MATCH_TAU_H,
                      "min_duration_h": MIN_DURATION_H, "gap_run_min_h": GAP_RUN_MIN_H,
                      "gap_touch_h": GAP_TOUCH_H, "min_events_per_cell": MIN_EVENTS_PER_CELL,
                      "min_usable_years": MIN_USABLE_YEARS, "snow_fraction_min": SNOW_FRACTION_MIN,
                      "seq_length": SEQ_LENGTH, "target": sc.TARGET, "period": PERIOD, "lines": list(LINES)},
        "regions": regions, "status_counts_per_cycle": status_counts, "threshold_counts": thr["counts"],
        "small_cells": small, "n_small_cells": len(small), "n_cells": len(counts),
        "outputs": outputs,
    }
    sha = sc._write_new(out / FROZEN_MANIFEST, manifest)
    return {"manifest": manifest, "manifest_sha256": sha}


def load_frozen(frozen_dir, expected_manifest_sha256: str) -> dict[str, Any]:
    """The frozen manifest (sha256 must equal the pinned value) with every output verified."""
    d = Path(frozen_dir)
    _check_sha(d / FROZEN_MANIFEST, expected_manifest_sha256, "frozen manifest")
    manifest = sc._read_json(d / FROZEN_MANIFEST, "frozen manifest")
    if manifest.get("schema") != "flashnh_wy_rotation_event_freeze_manifest":
        raise WyRotationEventScoreError(f"{d / FROZEN_MANIFEST} is not an event freeze manifest")
    for name, sha in manifest["outputs"].items():
        _check_sha(d / name, sha, f"frozen file {name}")
    thresholds = sc._read_json(d / FROZEN_THRESHOLDS_JSON, "frozen thresholds")
    return {"dir": d, "manifest": manifest, "manifest_sha256": expected_manifest_sha256.lower(),
            "thresholds": thresholds}


def _frozen_cycle(frozen: Mapping[str, Any], cycle: int) -> dict[str, Any]:
    name = FROZEN_EVENTS_TEMPLATE.format(cycle=int(cycle))
    if name not in frozen["manifest"]["outputs"]:
        raise WyRotationEventScoreError(f"the frozen manifest has no {name}")
    rec = sc._read_json(frozen["dir"] / name, "frozen observed events")
    if int(rec["cycle"]) != int(cycle):
        raise WyRotationEventScoreError(f"{name} holds cycle {rec['cycle']}")
    return rec


def small_cell_gate(frozen: Mapping[str, Any], ack_counts_sha256: Optional[str]) -> dict[str, Any]:
    """Decision point 6: before any score, cells under 30 observed events go back to Omri. Scoring is
    refused while any cell is under 30 unless ``ack_counts_sha256`` names the frozen counts file
    (an explicit acknowledgement that those counts were seen)."""
    m = frozen["manifest"]
    if not m["small_cells"]:
        return {"n_small_cells": 0, "acknowledged": None}
    counts_sha = m["outputs"][FROZEN_COUNTS_CSV]
    if ack_counts_sha256 is None or ack_counts_sha256.lower() != counts_sha:
        raise WyRotationEventScoreError(
            f"{len(m['small_cells'])} of {m['n_cells']} cells hold fewer than {MIN_EVENTS_PER_CELL} observed "
            f"events (e.g. {m['small_cells'][:3]}); decision 2026-12-03 point 6 sends them to Omri before any "
            f"score. Pass the frozen counts sha256 {counts_sha} as the acknowledgement to proceed")
    return {"n_small_cells": len(m["small_cells"]), "acknowledged": counts_sha}


# ============================================================================ score (one cycle)

def _run_config(nh_run_dir: Path) -> dict:
    cfg = nre._read_run_config(nh_run_dir)
    if not cfg:
        raise WyRotationEventScoreError(f"{nh_run_dir}: no config.yml")
    return cfg


def score_cycle(*, cycle: int, frozen_dir, frozen_manifest_sha256: str, assessment_scores, out_dir,
                project_root=None, small_cells_ack: Optional[str] = None) -> dict[str, Any]:
    """Event scores of every stage-C evaluation of one cycle; written once."""
    root = Path(project_root or _PROJECT_ROOT)
    cycle = int(cycle)
    awy = wa.assessment_wy(cycle)
    frozen = load_frozen(frozen_dir, frozen_manifest_sha256)
    gate = small_cell_gate(frozen, small_cells_ack)
    fz = _frozen_cycle(frozen, cycle)
    m = frozen["manifest"]
    summary, _rows = wa._load_assessment(Path(assessment_scores))
    if int(summary["cycle"]) != cycle or int(summary["water_year"]) != awy:
        raise WyRotationEventScoreError(f"{assessment_scores} is cycle {summary['cycle']}, not {cycle}")
    population = list(summary["population_basin_ids"])
    if wa.population_sha256(population) != summary["population_sha256"] \
            or summary["population_sha256"] != m["population"]["sha256"]:
        raise WyRotationEventScoreError("the stage-C population differs from the frozen population")
    if sorted(summary["gates"]["G3_area_excluded"]) != fz["area_excluded"]:
        raise WyRotationEventScoreError(f"stage-C area exclusions {summary['gates']['G3_area_excluded']} differ "
                                        f"from the frozen ones {fz['area_excluded']}")
    if sorted(summary["gates"]["G1_missing_explained"]) != fz["no_finite_target"]:
        raise WyRotationEventScoreError("stage-C explained-missing basins differ from the frozen no-target basins")
    missing = set(fz["no_finite_target"])
    expected = [b for b in population if b not in missing]

    # the result-file sha256 each evaluation must have: every role citing it must agree
    cited: dict[tuple[str, int], str] = {}
    roles_by_eval: dict[tuple[str, int], list[str]] = {}
    for role, info in summary["roles"].items():
        key = (info["run_id"], int(info["epoch"]))
        sha = info["per_basin"]["results_sha256"]
        if cited.setdefault(key, sha) != sha:
            raise WyRotationEventScoreError(f"roles cite two result sha256 values for {key}")
        roles_by_eval.setdefault(key, []).append(role)
    evaluations = [(e["run_id"], int(e["epoch"])) for e in summary["evaluations"]]
    if set(evaluations) != set(cited):
        raise WyRotationEventScoreError("stage-C evaluations and role picks differ")

    grid_first = np.datetime64(np.datetime64(fz["grid_first_utc"]), "ns")
    n_hours = int(fz["n_grid_hours"])
    lead = int(fz["lead_hours"])
    basins_fz = fz["basins"]
    evals_out = {}
    for run_id, epoch in evaluations:
        nh_run_dir = Path(summary["run_receipts"][run_id]["nh_run_dir"])
        pkl = period_results_path(nh_run_dir, PERIOD, epoch)
        if not pkl.is_file():
            raise WyRotationEventScoreError(f"{pkl}: result file not found")
        before = sc.sha256_file(pkl)
        if before != cited[(run_id, epoch)]:
            raise WyRotationEventScoreError(f"{pkl}: sha256 {before} differs from the stage-C score file's "
                                            f"{cited[(run_id, epoch)]}")
        cfg = _run_config(nh_run_dir)
        seq = cfg.get("seq_length")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq != int(fz["seq_length"]):
            raise WyRotationEventScoreError(f"{nh_run_dir}: seq_length {seq!r} is not the frozen "
                                            f"{fz['seq_length']}; the frozen blanking would not cover it")
        if isinstance(cfg.get("predict_last_n"), bool) or cfg.get("predict_last_n") != 1:
            raise WyRotationEventScoreError(f"{nh_run_dir}: predict_last_n is not 1")
        package_root = cfg.get("data_dir")
        if package_root is None or Path(str(package_root)).resolve() != Path(m["inputs"]["data_dir"]):
            raise WyRotationEventScoreError(f"{nh_run_dir}: data_dir {package_root!r} is not the frozen "
                                            f"{m['inputs']['data_dir']}")
        if sc.sha256_file(Path(str(package_root)) / sc.GAP_TIMESTAMPS_RELATIVE) != m["inputs"]["gap_timestamps_sha256"]:
            raise WyRotationEventScoreError("the package gap file differs from the frozen one")
        sealing = nre.read_run_rotation_sealing(nh_run_dir, project_root=root)
        info = wa.check_assessment_sealing(sealing, cycle=cycle, project_root=root)
        if info != fz["sealing"]:
            raise WyRotationEventScoreError(f"{nh_run_dir}: sealing differs from the frozen cycle-{cycle} sealing")
        got = sc.sealed_period_series(run_dir=nh_run_dir, period=PERIOD, epoch=epoch, package_root=package_root,
                                      basin_ids=expected, target_variable=sc.TARGET, lead_hours=lead)
        series = got["series"]
        if set(got["results_keys"]) != set(expected):
            raise WyRotationEventScoreError(f"G1 {run_id} epoch {epoch}: results keys differ from the population "
                                            "minus the explained-missing basins")
        area_excluded = sorted(e["basin_id"] for e in got["sealed"]["area_derivation_excluded"])
        if area_excluded != fz["area_excluded"] or set(series) | set(area_excluded) != set(expected):
            raise WyRotationEventScoreError(f"G3 {run_id} epoch {epoch}: area exclusions differ from the frozen")
        nonfinite = sorted(b for b, s in series.items() if s.n_sim_nonfinite_at_admitted)
        if nonfinite:
            raise WyRotationEventScoreError(f"G2 {run_id} epoch {epoch}: non-finite predictions in {nonfinite[:5]}")
        per_basin = {}
        n_bit_identical = 0
        for b in sorted(series):
            s = series[b]
            f = basins_fz.get(b)
            if f is None or f["status"] != STATUS_SCORED:
                raise WyRotationEventScoreError(f"basin {b}: scored by stage C but not frozen as scored")
            if s.area_km2 != f["area_km2"]:
                raise WyRotationEventScoreError(f"basin {b}: area {s.area_km2} differs from the frozen {f['area_km2']}")
            idx = grid_index(s.dates, grid_first=grid_first, n_hours=n_hours, lead_hours=lead)
            if idx.size != f["n_admitted"] or _index_sha256(idx) != f["admitted_index_sha256"]:
                raise WyRotationEventScoreError(f"basin {b}: admitted hours differ from the frozen ones")
            n_bit_identical += int(sc.series_fingerprint(s.dates, s.obs_m3s) == f["obs_fingerprint"])
            obs_grid = place_on_grid(idx, s.obs_m3s, n_hours)
            sim_grid = place_on_grid(idx, s.sim_m3s, n_hours)
            gaps = [tuple(g) for g in f["bad_runs"]]
            lines = {}
            for line in LINES:
                fl = f["lines"].get(line)
                if fl is None:
                    lines[line] = None
                    continue
                kept, dropped = split_gap_events(build_events(obs_grid, fl["T_m3s"]), gaps)
                if not (_same_events(_events_json(kept), fl["kept"], OBS_PEAK_RTOL)
                        and _same_events(_events_json(dropped), fl["dropped"], OBS_PEAK_RTOL)):
                    raise WyRotationEventScoreError(f"basin {b} line {line}: observed events rebuilt from the "
                                                    f"result file differ from the frozen events")
                lines[line] = score_basin_year(obs_grid, sim_grid, fl["T_m3s"], fl["kept"], gaps)
            per_basin[b] = lines
        if sc.sha256_file(pkl) != before:
            raise WyRotationEventScoreError(f"{pkl} changed while it was read")
        evals_out[f"{run_id}:{epoch}"] = {"run_id": run_id, "epoch": epoch, "results_sha256": before,
                                          "roles": sorted(roles_by_eval[(run_id, epoch)]),
                                          "n_basins": len(per_basin), "n_obs_bit_identical": n_bit_identical,
                                          "per_basin": per_basin}
    record = {
        "schema": "flashnh_wy_rotation_event_scores", "schema_version": 1,
        "event_scores_version": EVENT_SCORES_VERSION, "module_sha256": sc.sha256_file(__file__),
        "repo_commit": _repo_commit(root), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cycle": cycle, "water_year": awy, "period": PERIOD,
        "frozen_manifest_sha256": frozen["manifest_sha256"], "small_cell_gate": gate,
        "assessment_scores": {"path": str(assessment_scores), "sha256": sc.sha256_file(assessment_scores)},
        "population_sha256": summary["population_sha256"],
        "roles": {role: {"run_id": i["run_id"], "epoch": int(i["epoch"]), "evaluation": f"{i['run_id']}:{int(i['epoch'])}"}
                  for role, i in sorted(summary["roles"].items())},
        "evaluations": evals_out,
    }
    out = Path(out_dir) / SCORE_TEMPLATE.format(cycle=cycle)
    sha = sc._write_new(out, record)
    return {"path": out, "sha256": sha, "record": record}


# ============================================================================ compare

def bootstrap_weights(n_basins: int, *, seed: int = wa.BOOTSTRAP_SEED, n_boot: int = wa.N_BOOT) -> np.ndarray:
    """(n_boot, n_basins) draw counts, the stage-C resampling sequence: a fresh
    ``default_rng(seed)``, one ``bincount(rng.integers(0, nb, nb))`` per resample."""
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, n_basins), dtype=np.int64)
    for i in range(n_boot):
        w[i] = np.bincount(rng.integers(0, n_basins, n_basins), minlength=n_basins)
    return w


def bootstrap_rate_difference(arm: np.ndarray, ref: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> dict:
    """Basin bootstrap of the pooled rate differences. ``arm``/``ref``: (n_basins, 3)
    H, M, F summed over the cycles of each population basin (a drawn basin brings
    all its years); ``mask`` keeps the group's basins (others contribute nothing,
    as stage C's resampling of the whole population). Returns per rate the
    2.5/97.5 percentiles and the number of resamples with an undefined rate."""
    a = weights @ (arm * mask[:, None])
    r = weights @ (ref * mask[:, None])
    out = {}
    for name in RATES:
        ra, rr = _rate_arrays(a, name), _rate_arrays(r, name)
        d = ra - rr
        ok = d[np.isfinite(d)]
        out[name] = {"interval": [float(np.percentile(ok, p)) for p in wa.BOOT_PERCENTILES] if ok.size else None,
                     "n_undefined": int(d.size - ok.size)}
    return out


def _rate_arrays(s: np.ndarray, name: str) -> np.ndarray:
    h, m, f = s[:, 0].astype(np.float64), s[:, 1].astype(np.float64), s[:, 2].astype(np.float64)
    den = {"csi": h + m + f, "recall": h + m, "precision": h + f}[name]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, h / np.where(den > 0, den, 1), np.nan)


def _diff(a: Mapping, b: Mapping) -> dict[str, Optional[float]]:
    return {k: (None if a[k] is None or b[k] is None else a[k] - b[k]) for k in RATES}


def _quantiles(x: Sequence[float], qs: Sequence[float]) -> Optional[dict[str, float]]:
    v = np.asarray([y for y in x if y is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return {f"q{q:g}": float(np.percentile(v, q)) for q in qs}


def _histogram(x: Sequence[float]) -> dict[str, Any]:
    v = np.asarray([y for y in x if y is not None], dtype=np.float64)
    counts, _ = np.histogram(v, bins=np.array(NEAR_BIN_EDGES[:-1] + (np.finfo(float).max,)))
    return {"edges": [e if math.isfinite(e) else None for e in NEAR_BIN_EDGES], "counts": counts.tolist(),
            "n": int(v.size)}


def compare(*, frozen_dir, frozen_manifest_sha256: str, score_paths: Sequence, out_dir) -> dict[str, Any]:
    """Pool the five cycles' counts and write the comparison (numbers only, no verdict)."""
    frozen = load_frozen(frozen_dir, frozen_manifest_sha256)
    thr = frozen["thresholds"]
    rows_thr = thr["rows"]
    population = sorted(rows_thr)
    if wa.population_sha256(population) != frozen["manifest"]["population"]["sha256"]:
        raise WyRotationEventScoreError("the frozen threshold rows are not the frozen population")
    pos = {b: i for i, b in enumerate(population)}
    nb = len(population)
    groups = group_members(rows_thr, thr["regions"])
    masks = {g: np.array([b in mem for b in population], dtype=np.int64) for g, mem in groups.items()}

    loaded = {}
    for p in score_paths:
        rec = sc._read_json(p, "event scores")
        if rec.get("schema") != "flashnh_wy_rotation_event_scores":
            raise WyRotationEventScoreError(f"{p} is not an event score file")
        if rec["frozen_manifest_sha256"] != frozen["manifest_sha256"]:
            raise WyRotationEventScoreError(f"{p} was scored against another frozen manifest")
        if rec["population_sha256"] != frozen["manifest"]["population"]["sha256"]:
            raise WyRotationEventScoreError(f"{p} has another population")
        c = int(rec["cycle"])
        if c in loaded:
            raise WyRotationEventScoreError(f"two score files for cycle {c}")
        loaded[c] = (rec, Path(p))
    cycles = sorted(loaded)
    if cycles != list(range(1, sc.N_CYCLES + 1)):
        raise WyRotationEventScoreError(f"cycles {cycles}: the comparison needs all {sc.N_CYCLES} cycles")
    frozen_cycles = {c: _frozen_cycle(frozen, c) for c in cycles}

    # counts[role][line] -> (n_cycles, n_basins, 3) H, M, F; plus the per-role extras
    counts: dict[str, dict[str, np.ndarray]] = {}
    extras: dict[str, dict[str, dict[str, list]]] = {}
    sim_dropped: dict[str, dict[str, dict[int, int]]] = {}
    for ci, c in enumerate(cycles):
        rec = loaded[c][0]
        for role, rinfo in rec["roles"].items():
            ev = rec["evaluations"][rinfo["evaluation"]]
            arr = counts.setdefault(role, {line: np.zeros((len(cycles), nb, 3), dtype=np.int64) for line in LINES})
            ex = extras.setdefault(role, {line: {"rel_peak_error": [], "peak_time_error_h": [], "miss_ratio": [],
                                                 "fa_ratio": []} for line in LINES})
            sd = sim_dropped.setdefault(role, {line: {} for line in LINES})
            for b, lines in ev["per_basin"].items():
                fb = frozen_cycles[c]["basins"][b]
                for line in LINES:
                    v = lines.get(line)
                    if v is None:
                        continue
                    if v["H"] + v["M"] != len(fb["lines"][line]["kept"]):
                        raise WyRotationEventScoreError(f"cycle {c} {role} basin {b} {line}: H+M differs from the "
                                                        "frozen observed event count")
                    arr[line][ci, pos[b]] = (v["H"], v["M"], v["F"])
                    ex[line]["rel_peak_error"] += [h[2] for h in v["hits"]]
                    ex[line]["peak_time_error_h"] += [h[3] for h in v["hits"]]
                    ex[line]["miss_ratio"] += v["miss_ratio"]
                    ex[line]["fa_ratio"] += v["fa_ratio"]
                    sd[line][c] = sd[line].get(c, 0) + v["n_sim_dropped_gap"]

    for cname, cdef in wa.COMPARISONS.items():
        for role in (cdef["arm"], cdef["base"]):
            for c in cycles:
                if role not in loaded[c][0]["roles"]:
                    raise WyRotationEventScoreError(f"cycle {c}: role {role} ({cname}) not scored")

    weights = bootstrap_weights(nb)

    def cell(a: np.ndarray, r: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        sa, sr = (a * mask[:, None]).sum(axis=0), (r * mask[:, None]).sum(axis=0)
        n_obs = int(sr[0] + sr[1])
        if int(sa[0] + sa[1]) != n_obs:
            raise WyRotationEventScoreError("arm and reference have different observed event counts")
        base = {"n_obs_events": n_obs, "arm_HMF": sa.tolist(), "ref_HMF": sr.tolist()}
        if n_obs < MIN_EVENTS_PER_CELL:
            return {**base, "counts_only": True, "arm": None, "ref": None, "difference": None}
        ra, rr = rates(*sa), rates(*sr)
        return {**base, "counts_only": False, "arm": ra, "ref": rr, "difference": _diff(ra, rr)}

    comparisons = {}
    for cname, cdef in wa.COMPARISONS.items():
        entry = {"arm": cdef["arm"], "base": cdef["base"], "kind": cdef["kind"], "lines": {}}
        for line in LINES:
            A, R = counts[cdef["arm"]][line], counts[cdef["base"]][line]
            lres = {}
            for g, mask in masks.items():
                per_cycle = {str(c): {"water_year": int(wa.assessment_wy(c)), **cell(A[ci], R[ci], mask)}
                             for ci, c in enumerate(cycles)}
                pooled = cell(A.sum(axis=0), R.sum(axis=0), mask)
                k5 = {}
                for rate in RATES:
                    pd_ = None if pooled["difference"] is None else pooled["difference"][rate]
                    ds = [v["difference"][rate] for v in per_cycle.values()
                          if v["difference"] is not None and v["difference"][rate] is not None]
                    k5[rate] = {"k_sign_agrees_with_pooled": (None if pd_ is None else
                                                              int(sum(np.sign(d) == np.sign(pd_) for d in ds))),
                                "n_cycles_with_value": len(ds)}
                boot = (bootstrap_rate_difference(A.sum(axis=0), R.sum(axis=0), weights, mask)
                        if not pooled["counts_only"] else None)
                lres[g] = {"pooled": pooled, "per_cycle": per_cycle, "k5": k5, "bootstrap": boot}
            entry["lines"][line] = lres
        comparisons[cname] = entry

    absolute = {}
    for role in sorted(counts):
        absolute[role] = {}
        for line in LINES:
            arr = counts[role][line]
            absolute[role][line] = {}
            for g, mask in masks.items():
                per = {}
                for ci, c in enumerate(cycles):
                    s = (arr[ci] * mask[:, None]).sum(axis=0)
                    per[str(c)] = {"HMF": s.tolist(), "rates": rates(*s) if s[0] + s[1] >= MIN_EVENTS_PER_CELL
                                   else None}
                s = (arr.sum(axis=0) * mask[:, None]).sum(axis=0)
                absolute[role][line][g] = {"pooled_HMF": s.tolist(), "pooled_rates": rates(*s) if s[0] + s[1] >=
                                           MIN_EVENTS_PER_CELL else None, "per_cycle": per}
    hit_errors = {role: {line: {k: _quantiles(extras[role][line][k], HIT_QUANTILES)
                                for k in ("rel_peak_error", "peak_time_error_h")} |
                         {"n_hits": len(extras[role][line]["rel_peak_error"])} for line in LINES}
                  for role in sorted(extras)}
    near = {role: {line: {k: {"quantiles": _quantiles(extras[role][line][k], NEAR_QUANTILES),
                              "histogram": _histogram(extras[role][line][k])} for k in ("miss_ratio", "fa_ratio")}
                   for line in LINES} for role in sorted(extras)}
    obs_counts = {}
    for c in cycles:
        fb = frozen_cycles[c]["basins"]
        for line in LINES:
            for g, mem in groups.items():
                kept = dropped = 0
                for b in mem:
                    e = fb.get(b)
                    if e and e["status"] == STATUS_SCORED and e["lines"].get(line):
                        kept += len(e["lines"][line]["kept"])
                        dropped += len(e["lines"][line]["dropped"])
                obs_counts.setdefault(line, {}).setdefault(g, {})[str(c)] = {"kept": kept, "dropped_gap": dropped}
    record = {
        "schema": "flashnh_wy_rotation_event_comparison", "schema_version": 1,
        "event_scores_version": EVENT_SCORES_VERSION, "module_sha256": sc.sha256_file(__file__),
        "frozen_manifest_sha256": frozen["manifest_sha256"], "cycles": cycles,
        "score_files": {str(c): {"path": str(p), "sha256": sc.sha256_file(p)} for c, (_, p) in loaded.items()},
        "population": frozen["manifest"]["population"], "groups": {g: len(m) for g, m in groups.items()},
        "definitions": {
            "rates": "pooled over the basins of a group (and the cycles, for 'pooled'): CSI = H/(H+M+F), "
                     "recall = H/(H+M), precision = H/(H+F)",
            "difference": "arm minus reference, on the same frozen observed events",
            "counts_only": f"a cell with fewer than {MIN_EVENTS_PER_CELL} observed events reports counts only",
            "k5": "cycles whose difference has the sign of the pooled difference (np.sign; 0 matches only 0), "
                  "over the cycles with a value (stage-C convention)",
            "bootstrap": f"{wa.N_BOOT} resamples of all population basins with replacement, default_rng("
                         f"{wa.BOOTSTRAP_SEED}) (stage-C sequence); a drawn basin brings all its cycles; basins "
                         "outside the group contribute nothing; 2.5/97.5 percentiles of the resampled pooled "
                         "difference; resamples with an undefined rate are counted and left out",
            "near_threshold": f"miss: highest predicted flow within the observed event's +-{MATCH_TAU_H} h window / T; "
                              f"false alarm: highest observed flow within its +-{MATCH_TAU_H} h window / T; "
                              "descriptive only",
            "hit_errors": "relative peak error (sim - obs) / obs; peak-time error sim - obs in hours"},
        "comparisons": comparisons, "absolute_rates": absolute, "observed_event_counts": obs_counts,
        "predicted_events_dropped_gap": {r: {l: {str(c): n for c, n in sorted(v.items())} for l, v in d.items()}
                                         for r, d in sim_dropped.items()},
        "hit_errors": hit_errors, "near_threshold": near,
    }
    out = Path(out_dir)
    sha = sc._write_new(out / COMPARISON_JSON, record)
    sc._write_bytes_once(out / COMPARISON_MD, render_markdown(record).encode("utf-8"))
    return {"record": record, "sha256": sha}


def _f(x, nd: int = 3) -> str:
    return "-" if x is None else f"{x:+.{nd}f}"


def render_markdown(record: Mapping[str, Any]) -> str:
    """Numbers only, C1 first with C2 beside it; no verdict."""
    out = ["# Event scores WY2021-2025 (rotation assessment years): numbers only, no verdict", "",
           f"Frozen manifest sha256 `{record['frozen_manifest_sha256']}`. Differences are arm minus reference "
           "on the same observed events; 95% interval from a basin bootstrap; k = cycles of 5 agreeing in sign.",
           ""]
    for line in LINES:
        label = "2-year flood (main line)" if line == "q2" else "5-year flood (secondary line)"
        out += [f"## {label}", "", "### National, pooled over five cycles: C1 (headline) and C2 beside it", "",
                "| rate | C1 diff | C1 95% | C1 k | C2 diff | C2 95% | C2 k |", "|---|---|---|---|---|---|---|"]
        for rate in RATES:
            cells = []
            for c in ("C1", "C2"):
                g = record["comparisons"][c]["lines"][line]["national"]
                d = None if g["pooled"]["difference"] is None else g["pooled"]["difference"][rate]
                ci = None if g["bootstrap"] is None else g["bootstrap"][rate]["interval"]
                k = g["k5"][rate]
                cells += [_f(d), "-" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
                          "-" if k["k_sign_agrees_with_pooled"] is None else
                          f"{k['k_sign_agrees_with_pooled']}/{k['n_cycles_with_value']}"]
            out.append(f"| {rate} | " + " | ".join(cells) + " |")
        out += ["", "### All comparisons by group, pooled CSI difference (counts only below "
                f"{MIN_EVENTS_PER_CELL} events)", ""]
        groups = list(record["comparisons"]["C1"]["lines"][line])
        out += ["| group | n obs events | " + " | ".join(record["comparisons"]) + " |",
                "|---|---|" + "---|" * len(record["comparisons"])]
        for g in groups:
            n = record["comparisons"]["C1"]["lines"][line][g]["pooled"]["n_obs_events"]
            vals = []
            for c in record["comparisons"]:
                p = record["comparisons"][c]["lines"][line][g]["pooled"]
                vals.append("counts only" if p["counts_only"] else _f(p["difference"]["csi"]))
            out.append(f"| {g} | {n} | " + " | ".join(vals) + " |")
        out += ["", "### Observed events per cycle (kept / dropped by the gap rule), national", ""]
        oc = record["observed_event_counts"][line]["national"]
        out.append("| cycle | kept | dropped |")
        out.append("|---|---|---|")
        for c, v in oc.items():
            out.append(f"| {c} | {v['kept']} | {v['dropped_gap']} |")
        out.append("")
    return "\n".join(out) + "\n"


# ============================================================================ CLI

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="observations only: thresholds, observed events, counts, manifest")
    f.add_argument("--project-root", required=True)
    f.add_argument("--split-contract", required=True)
    f.add_argument("--data-dir", required=True)
    f.add_argument("--thresholds", required=True)
    f.add_argument("--thresholds-sha256", required=True)
    f.add_argument("--floor-mm-h", required=True, type=float)
    f.add_argument("--basin-meta", required=True)
    f.add_argument("--basin-meta-sha256", required=True)
    f.add_argument("--selection-policy", default=None)
    f.add_argument("--out-dir", required=True)
    f.add_argument("--workers", type=int, default=1)
    s = sub.add_parser("score", help="one cycle's event scores from the kept stage-C result files")
    s.add_argument("--project-root", required=True)
    s.add_argument("--cycle", required=True, type=int)
    s.add_argument("--frozen-dir", required=True)
    s.add_argument("--frozen-manifest-sha256", required=True)
    s.add_argument("--assessment-scores", required=True)
    s.add_argument("--small-cells-ack", default=None)
    s.add_argument("--out-dir", required=True)
    c = sub.add_parser("compare", help="pool the five cycles")
    c.add_argument("--frozen-dir", required=True)
    c.add_argument("--frozen-manifest-sha256", required=True)
    c.add_argument("--score-files", required=True, nargs="+")
    c.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        r = freeze(project_root=a.project_root, contract_path=a.split_contract, data_dir=a.data_dir,
                   thresholds_path=a.thresholds, thresholds_sha256=a.thresholds_sha256, floor_mm_h=a.floor_mm_h,
                   basin_meta=a.basin_meta, basin_meta_sha256=a.basin_meta_sha256, out_dir=a.out_dir,
                   selection_policy=a.selection_policy, workers=a.workers)
        print(json.dumps({"manifest_sha256": r["manifest_sha256"], "small_cells": r["manifest"]["n_small_cells"],
                          "status_counts": r["manifest"]["status_counts_per_cycle"]}, indent=1))
    elif a.cmd == "score":
        r = score_cycle(cycle=a.cycle, frozen_dir=a.frozen_dir, frozen_manifest_sha256=a.frozen_manifest_sha256,
                        assessment_scores=a.assessment_scores, out_dir=a.out_dir, project_root=a.project_root,
                        small_cells_ack=a.small_cells_ack)
        print(json.dumps({"path": str(r["path"]), "sha256": r["sha256"]}, indent=1))
    else:
        r = compare(frozen_dir=a.frozen_dir, frozen_manifest_sha256=a.frozen_manifest_sha256,
                    score_paths=a.score_files, out_dir=a.out_dir)
        print(json.dumps({"sha256": r["sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
