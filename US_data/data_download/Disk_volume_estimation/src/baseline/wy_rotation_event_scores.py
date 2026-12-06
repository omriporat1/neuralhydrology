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

``score``  (one cycle; needs the frozen manifest's and the stage-C score file's sha256, pinned after review)
    Verifies the stage-C score file's sha256 before reading it, then the frozen files; for each kept NH
    result file (sha256 must equal the one the stage-C score file cites) rebuilds the admitted series with
    the stage-C reading code (:func:`wy_rotation_scoring.sealed_period_series`). The frozen observed events
    stay authoritative: the package observations are re-read exactly as the freeze read them (their
    fingerprint and events must equal the frozen ones), and the result file's observed series must agree
    with them hour by hour within a relative :data:`OBS_GRID_RTOL` (NH stores float32). Predicted events
    are built with the same threshold, matched to the frozen observed events, and hits, misses and false
    alarms are counted per basin with the gap rule below.

``compare``  (after all five cycles)
    Pools the counts per group and cycle, forms the arm-minus-reference differences of CSI, recall and
    precision for the stage-C comparisons C1-C4 (C1 first, C2 beside it), the k-of-5 sign count, the
    basin-bootstrap interval (2,000 resamples, seed 20261115, years kept together, as stage C), the absolute
    rates per role, the dropped-event counts, the hit errors, the two descriptive near-threshold checks and
    the per-model timing summaries below.

Timing (addendum of 2026-12-06, items 1-3 approved by Omri): per hit, the peak lag (predicted minus observed
peak hour, positive = late; event-wide peak, first hour on a tie) and the threshold-crossing lag (predicted
minus observed event start), with the matching slack, the observed event's flat-top and multi-pulse flags;
per miss, the signed peak offset of the nearest unmatched predicted event. The model-vs-model timing
comparison (item 4), the basin-attribute analysis (items 5-6) and a small-cell rule for lags are open and
not implemented; hits keep the frozen observed event number so that common hits can be formed later.

Event rule (2026-11-19, unchanged): an event is a run of hours with Q >= T, runs fewer than 24 h apart are
merged, minimum duration 1 h, the peak is the largest value of the merged span. An observed and a
predicted event match when their above-threshold spans, each widened by +-6 h, overlap; one to one, the
smallest peak-time difference first (ties by observed, then predicted event order). Events are counted
inside each water year (the grid is the water year's target-time window).

Gap rule (2026-12-03): a "bad" hour is an hour of the water-year grid without an admitted observation
(missing target or no prediction because the 120 h input history holds a gap hour). An event, observed or
predicted, whose span widened by 1 h on each side touches a run of >= 3 consecutive bad hours "touches a
gap". Matching runs on the full lists, before any gap drop (Omri, 2026-12-06). A matched pair in which
either event touches a gap is dropped whole; an unmatched event that touches a gap is dropped. H counts the
kept pairs, M the kept observed events without a match, F the kept predicted events without a match. All
dropped counts are reported. The first 6 grid hours of each water year (no issue time) are bad hours by
default; whether they should be is open (:data:`YEAR_START_HOURS_ARE_GAP`, a hook).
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
# OPEN (draft C7, review finding 6): the first lead_hours grid hours of each water year have no issue time and
# are bad hours, so an event starting on Oct 1 is dropped. Kept as built until Omri decides; recorded in the
# freeze manifest. Set False to let those hours not count as bad.
YEAR_START_HOURS_ARE_GAP = True
# Package targets are read as float64; NH stores its observed series as float32 (the 2026-10-21 lesson: a
# cross-run observation gate needs a tolerance). Hour by hour, the result file's observations must agree with
# the package's within this relative tolerance; the frozen events come from the package values.
OBS_GRID_RTOL = 1e-5
GAP_COUNT_KEYS = ("n_sim_gap_touch", "n_pairs_dropped_gap", "n_obs_dropped_with_partner", "n_sim_dropped_with_partner")
MIN_EVENTS_PER_CELL = 30
MIN_USABLE_YEARS = 15
SNOW_FRACTION_MIN = 0.3
SEQ_LENGTH = sc.ELIGIBILITY_SEQ_LENGTH  # 120: the history rule of the stage-C runs
LINES = ("q2", "q5")  # main line: 2-year flood; secondary: 5-year flood
RATES = ("csi", "recall", "precision")
NEAR_QUANTILES = (5, 10, 25, 50, 75, 90, 95)
NEAR_BIN_EDGES = (0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, math.inf)
HIT_QUANTILES = (10, 25, 50, 75, 90)
# one hit, as stored in the score files (timing addendum items 1-3)
HIT_FIELDS = ("obs_event", "sim_event", "rel_peak_error", "peak_lag_h", "crossing_lag_h", "match_slack_h",
              "obs_flat_top", "obs_multi_pulse")
TIMING_QUANTILES = (25, 50, 75)
NEAR_BOUND_SLACK_H = 2     # a hit with a matching slack of <= 2 h is "near the matching bound"
NEAR_MISS_WINDOW_H = 24    # a miss with an unmatched predicted peak within 24 h is a near miss (descriptive)
MIN_HITS_TIMING = 30       # flag only: the small-cell rule for lags is open (no suppression)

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


def grid_gap_runs(grid, *, lead_hours: int,
                  year_start_hours_are_gap: bool = YEAR_START_HOURS_ARE_GAP) -> list[tuple[int, int]]:
    """Gap runs of one water-year grid: bad hours are hours without a value. With
    ``year_start_hours_are_gap`` False, the first ``lead_hours`` hours (no issue
    time in the water year) do not count as bad (hook for the open year-start
    question)."""
    bad = ~np.isfinite(np.asarray(grid, dtype=np.float64))
    if not year_start_hours_are_gap:
        bad = bad.copy()
        bad[:int(lead_hours)] = False
    return bad_runs(bad)


def touches_gap(events: Sequence[tuple], gap_runs: Sequence[tuple[int, int]]) -> list[bool]:
    """Per event: does its span widened by :data:`GAP_TOUCH_H` on each side touch a
    run in ``gap_runs``? No widening is clipped or extended beyond the grid (a run
    cannot lie outside it)."""
    if not gap_runs:
        return [False] * len(events)
    gs = np.array([g[0] for g in gap_runs], dtype=np.int64)
    ge = np.array([g[1] for g in gap_runs], dtype=np.int64)
    return [bool(np.any((gs <= ev[1] + GAP_TOUCH_H) & (ge >= ev[0] - GAP_TOUCH_H))) for ev in events]


def split_gap_events(events: Sequence[tuple], gap_runs: Sequence[tuple[int, int]]) -> tuple[list, list]:
    """(kept, dropped) by :func:`touches_gap`."""
    touch = touches_gap(events, gap_runs)
    return ([e for e, t in zip(events, touch) if not t], [e for e, t in zip(events, touch) if t])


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


def event_shape(values: np.ndarray, event: Sequence, threshold: float) -> tuple[int, int]:
    """(hours at the peak value, above-threshold pulses) of ``event`` on ``values``: a flat top has more
    than one hour at the maximum; a multi-pulse event was merged from more than one run of hours at or
    above ``threshold``."""
    a, b, k = int(event[0]), int(event[1]), int(event[2])
    seg = values[a:b + 1]
    with np.errstate(invalid="ignore"):
        n_peak = int(np.sum(seg == values[k]))
        n_pulses = int(runs(np.isfinite(seg) & (seg >= threshold))[0].size)
    return n_peak, n_pulses


def match_slack(o: Sequence, s: Sequence, tau: int = MATCH_TAU_H) -> int:
    """Length in hours of the overlap of the two spans each widened by ``tau`` (>= 1 for a candidate
    pair): how much further the pair could shift and still match."""
    return int(min(o[1], s[1]) + tau - (max(o[0], s[0]) - tau) + 1)


def nearest_offset(o: Sequence, sim_events: Sequence[tuple], candidates: Sequence[int]) -> Optional[int]:
    """Signed peak offset (predicted minus observed, h) of the nearest predicted event among
    ``candidates`` (smallest absolute offset, then smallest index), or None."""
    best = None
    for j in candidates:
        d = int(sim_events[j][2]) - int(o[2])
        if best is None or (abs(d), j) < (abs(best[0]), best[1]):
            best = (d, j)
    return None if best is None else best[0]


def score_basin_year(obs_grid, sim_grid, threshold: float, obs_events: Sequence[tuple],
                     obs_gap_touch: Sequence[bool], gap_runs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Hits, misses and false alarms of one basin-year at one line, with the hit
    errors and the two descriptive near-threshold ratios (decision point 7).

    ``obs_events`` are the frozen observed events (all of them, the list index is
    the frozen event number) and ``obs_gap_touch`` their frozen gap flags.
    Predicted events are built from ``sim_grid`` and flagged with the same gap
    runs. Matching runs on the full lists; a pair with either event touching a gap
    is dropped whole (Omri, 2026-12-06); unmatched events touching a gap are
    dropped. Identity: H + M + n_obs_dropped_with_partner = number of observed
    events not touching a gap.

    Each hit is a list with the fields of :data:`HIT_FIELDS`; ``miss_near_offset_h`` gives, per miss, the
    signed peak offset of the nearest unmatched predicted event not touching a gap (None if none)."""
    obs = np.asarray(obs_grid, dtype=np.float64)
    sim = np.asarray(sim_grid, dtype=np.float64)
    t = float(threshold)
    obs_events = [tuple(e) for e in obs_events]
    otouch = [bool(x) for x in obs_gap_touch]
    if len(otouch) != len(obs_events):
        raise WyRotationEventScoreError("one gap flag per observed event is required")
    sim_events = build_events(sim, t)
    stouch = touches_gap(sim_events, gap_runs)
    pairs = match_events(obs_events, sim_events)
    kept_pairs = [(i, j) for i, j in pairs if not otouch[i] and not stouch[j]]
    dropped_pairs = [(i, j) for i, j in pairs if otouch[i] or stouch[j]]
    paired_o = {i for i, _ in pairs}
    paired_s = {j for _, j in pairs}
    miss_idx = [i for i in range(len(obs_events)) if not otouch[i] and i not in paired_o]
    fa_idx = [j for j in range(len(sim_events)) if not stouch[j] and j not in paired_s]
    hits = []
    for i, j in kept_pairs:
        o, s = obs_events[i], sim_events[j]
        n_peak, n_pulses = event_shape(obs, o, t)
        hits.append([i, j, (s[3] - o[3]) / o[3], int(s[2]) - int(o[2]), int(s[0]) - int(o[0]),
                     match_slack(o, s), n_peak > 1, n_pulses > 1])
    miss_ratio = [_ratio(_window_max(sim, obs_events[i][0], obs_events[i][1]), t) for i in miss_idx]
    fa_ratio = [_ratio(_window_max(obs, sim_events[j][0], sim_events[j][1]), t) for j in fa_idx]
    return {"H": len(kept_pairs), "M": len(miss_idx), "F": len(fa_idx),
            "n_sim_events": len(sim_events), "n_sim_gap_touch": int(sum(stouch)),
            "n_pairs_dropped_gap": len(dropped_pairs),
            "n_obs_dropped_with_partner": sum(1 for i, _ in dropped_pairs if not otouch[i]),
            "n_sim_dropped_with_partner": sum(1 for _, j in dropped_pairs if not stouch[j]),
            "hits": hits, "miss_obs": miss_idx, "miss_ratio": miss_ratio, "fa_ratio": fa_ratio,
            "miss_near_offset_h": [nearest_offset(obs_events[i], sim_events, fa_idx) for i in miss_idx]}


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


def _package_obs(path: Path, sealing, history, area: float, grid_first: np.datetime64, n_hours: int,
                 read: Optional[tuple] = None):
    """Admitted package observations of one basin-cycle in m3/s, exactly as the freeze reads them:
    (admitted issue dates, observations, grid index, grid). The freeze and the score step share it;
    ``read`` passes an already-read (dates, values) pair of the same file and sealing."""
    if read is None:
        read = rot.read_admissible_period_targets(path, sealing=sealing, target=sc.TARGET, period=PERIOD)
    dates, values = read
    admitted = np.isfinite(values) & history.at(dates)
    adm_dates = dates[admitted]
    obs = np.asarray(runoff_mm_per_h_to_discharge_m3s(values[admitted], area), dtype=np.float64)
    idx = grid_index(adm_dates, grid_first=grid_first, n_hours=n_hours, lead_hours=sealing.lead_hours)
    return adm_dates, obs, idx, place_on_grid(idx, obs, n_hours)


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
    extra = sorted(set(thr["STAID"].astype(str)) - set(map(str, population)))
    if extra:
        raise WyRotationEventScoreError(
            f"threshold file {path} has {len(extra)} STAID row(s) not in the development population, "
            f"e.g. {extra[:5]}")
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

    def __init__(self, project_root, contract_path, data_dir,
                 year_start_hours_are_gap: bool = YEAR_START_HOURS_ARE_GAP):
        self.root = Path(project_root)
        self.data_dir = Path(data_dir)
        self.year_start_hours_are_gap = bool(year_start_hours_are_gap)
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


def _init_worker(project_root, contract_path, data_dir, thresholds_rows,
                 year_start_hours_are_gap=YEAR_START_HOURS_ARE_GAP):
    _CTX["ctx"] = _FreezeContext(project_root, contract_path, data_dir, year_start_hours_are_gap)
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
        adm_dates, obs, idx, grid = _package_obs(path, sealing, c["history"], area, c["grid_first"], c["n_hours"],
                                                 read=(dates, values))
        gaps = grid_gap_runs(grid, lead_hours=sealing.lead_hours,
                             year_start_hours_are_gap=ctx.year_start_hours_are_gap)
        entry = {"status": STATUS_SCORED, "area_km2": area, "n_admitted": int(idx.size),
                 "admitted_index_sha256": _index_sha256(idx),
                 "obs_fingerprint": sc.series_fingerprint(adm_dates, obs),
                 "n_bad_hours": int((~np.isfinite(grid)).sum()), "bad_runs": [list(g) for g in gaps], "lines": {}}
        for line in LINES:
            t = trow[f"{line}_T_m3s"]
            if t is None:
                entry["lines"][line] = None
                continue
            events = build_events(grid, t)
            touch = touches_gap(events, gaps)
            entry["lines"][line] = {"T_m3s": t, "events": _events_json(events), "gap_touch": touch,
                                    "n_kept": int(len(touch) - sum(touch)), "n_dropped": int(sum(touch))}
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
                    n_ev += int(e["lines"][line]["n_kept"])
                    n_dr += int(e["lines"][line]["n_dropped"])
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
           basin_meta, basin_meta_sha256: str, out_dir, selection_policy=None, workers: int = 1,
           year_start_hours_are_gap: bool = YEAR_START_HOURS_ARE_GAP) -> dict[str, Any]:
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
    # also checks every cycle's sealing up front
    ctx = _FreezeContext(root, contract_path, data_dir, year_start_hours_are_gap)
    if workers and workers > 1:
        from multiprocessing import Pool

        with Pool(int(workers), initializer=_init_worker,
                  initargs=(root, str(contract_path), str(data_dir), thr["rows"],
                            bool(year_start_hours_are_gap))) as pool:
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
                      "gap_touch_h": GAP_TOUCH_H, "year_start_hours_are_gap": bool(year_start_hours_are_gap),
                      "obs_grid_rtol": OBS_GRID_RTOL, "match_before_gap_drop": True,
                      "min_events_per_cell": MIN_EVENTS_PER_CELL,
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


def _frozen_package_obs(b: str, f: Mapping[str, Any], package_root: Path, sealing, history,
                        grid_first: np.datetime64, n_hours: int, lead: int, year_start_gap: bool):
    """Re-read the package observations of one frozen basin-cycle as the freeze did and check that they
    give exactly the frozen fingerprint, admitted hours, gap runs and observed events (the frozen events
    stay authoritative). Returns (grid, gap runs, admitted observations)."""
    path = rot.package_series_path(package_root, b)
    if path is None:
        raise WyRotationEventScoreError(f"basin {b}: no package NetCDF in {package_root / 'time_series'}")
    dates, obs, idx, grid = _package_obs(path, sealing, history, f["area_km2"], grid_first, n_hours)
    if sc.series_fingerprint(dates, obs) != f["obs_fingerprint"] or _index_sha256(idx) != f["admitted_index_sha256"]:
        raise WyRotationEventScoreError(f"basin {b}: package observations differ from the frozen ones")
    gaps = grid_gap_runs(grid, lead_hours=lead, year_start_hours_are_gap=year_start_gap)
    if [list(g) for g in gaps] != [list(g) for g in f["bad_runs"]]:
        raise WyRotationEventScoreError(f"basin {b}: package gap runs differ from the frozen ones")
    for line in LINES:
        fl = f["lines"].get(line)
        if fl is None:
            continue
        ev = build_events(grid, fl["T_m3s"])
        if _events_json(ev) != fl["events"] or touches_gap(ev, gaps) != list(fl["gap_touch"]):
            raise WyRotationEventScoreError(f"basin {b} line {line}: package observed events differ from the frozen")
    return grid, gaps, obs


def score_cycle(*, cycle: int, frozen_dir, frozen_manifest_sha256: str, assessment_scores,
                assessment_scores_sha256: str, out_dir, project_root=None, small_cells_ack: Optional[str] = None,
                expected_floor_mm_h: Optional[float] = None) -> dict[str, Any]:
    """Event scores of every stage-C evaluation of one cycle; written once.

    ``assessment_scores_sha256`` pins the stage-C score file (the canonical evidence set); it is checked
    before anything is read. ``expected_floor_mm_h``, if given, must equal the frozen floor."""
    root = Path(project_root or _PROJECT_ROOT)
    cycle = int(cycle)
    awy = wa.assessment_wy(cycle)
    stagec_sha = _check_sha(Path(assessment_scores), assessment_scores_sha256, "stage-C score file")
    frozen = load_frozen(frozen_dir, frozen_manifest_sha256)
    m = frozen["manifest"]
    if expected_floor_mm_h is not None and float(expected_floor_mm_h) != float(m["constants"]["floor_mm_h"]):
        raise WyRotationEventScoreError(f"the frozen floor is {m['constants']['floor_mm_h']} mm/h, not the "
                                        f"expected {expected_floor_mm_h}")
    year_start_gap = bool(m["constants"].get("year_start_hours_are_gap", YEAR_START_HOURS_ARE_GAP))
    gate = small_cell_gate(frozen, small_cells_ack)
    fz = _frozen_cycle(frozen, cycle)
    summary, _rows = wa._load_assessment(Path(assessment_scores))
    if sc.sha256_file(assessment_scores) != stagec_sha:
        raise WyRotationEventScoreError(f"{assessment_scores} changed while it was read")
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
    history = None          # built once per cycle from the first evaluation's (frozen-equal) sealing
    pkg_cache: dict[str, tuple] = {}   # basin -> (package grid, gap runs, package obs)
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
        if history is None:
            gap_ts, _gsha = sc.load_package_gap_timestamps(Path(str(package_root)))
            history = sc.history_valid_mask(sealing, gap_ts, seq_length=SEQ_LENGTH, period=PERIOD)
            if history.info != fz["history_mask"]:
                raise WyRotationEventScoreError("the history mask rebuilt from the package differs from the frozen")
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
        max_rel = 0.0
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
            if b not in pkg_cache:
                pkg_cache[b] = _frozen_package_obs(b, f, Path(str(package_root)), sealing, history, grid_first,
                                                   n_hours, lead, year_start_gap)
            pkg_grid, gaps, pkg_obs = pkg_cache[b]
            sobs = np.asarray(s.obs_m3s, dtype=np.float64)
            if not np.isclose(sobs, pkg_obs, rtol=OBS_GRID_RTOL, atol=0.0).all():
                raise WyRotationEventScoreError(f"basin {b}: observations in the result file differ from the "
                                                f"package beyond a relative {OBS_GRID_RTOL:g}")
            n_bit_identical += int(sc.series_fingerprint(s.dates, sobs) == f["obs_fingerprint"])
            nz = pkg_obs != 0
            if nz.any():
                max_rel = max(max_rel, float(np.max(np.abs(sobs[nz] - pkg_obs[nz]) / np.abs(pkg_obs[nz]))))
            sim_grid = place_on_grid(idx, s.sim_m3s, n_hours)
            lines = {}
            for line in LINES:
                fl = f["lines"].get(line)
                if fl is None:
                    lines[line] = None
                    continue
                lines[line] = score_basin_year(pkg_grid, sim_grid, fl["T_m3s"], fl["events"], fl["gap_touch"], gaps)
            per_basin[b] = lines
        if sc.sha256_file(pkl) != before:
            raise WyRotationEventScoreError(f"{pkl} changed while it was read")
        evals_out[f"{run_id}:{epoch}"] = {"run_id": run_id, "epoch": epoch, "results_sha256": before,
                                          "roles": sorted(roles_by_eval[(run_id, epoch)]),
                                          "n_basins": len(per_basin), "n_obs_bit_identical": n_bit_identical,
                                          "max_obs_rel_diff": max_rel, "per_basin": per_basin}
    record = {
        "schema": "flashnh_wy_rotation_event_scores", "schema_version": 1,
        "event_scores_version": EVENT_SCORES_VERSION, "module_sha256": sc.sha256_file(__file__),
        "repo_commit": _repo_commit(root), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cycle": cycle, "water_year": awy, "period": PERIOD,
        "frozen_manifest_sha256": frozen["manifest_sha256"], "small_cell_gate": gate,
        "assessment_scores": {"path": str(assessment_scores), "sha256": stagec_sha},
        "obs_grid_rtol": OBS_GRID_RTOL, "hit_fields": list(HIT_FIELDS),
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


def _lag_summary(x: np.ndarray) -> dict[str, Any]:
    if x.size == 0:
        return {"quantiles": None, "share_late": None, "share_on_time": None, "share_early": None}
    return {"quantiles": {f"q{q:g}": float(np.percentile(x, q)) for q in TIMING_QUANTILES},
            "share_late": float(np.mean(x > 0)), "share_on_time": float(np.mean(x == 0)),
            "share_early": float(np.mean(x < 0))}


def timing_summary(hits: np.ndarray, misses: np.ndarray) -> dict[str, Any]:
    """Per-model timing of one cell. ``hits``: rows (cycle index, basin pos, peak lag, crossing lag, slack,
    flat top, multi pulse); ``misses``: rows (cycle index, basin pos, near offset or NaN)."""
    n = int(hits.shape[0])
    off = misses[:, 2] if misses.size else np.empty(0)
    near = off[np.isfinite(off) & (np.abs(off) <= NEAR_MISS_WINDOW_H)]
    return {"n_hits": n, f"below_{MIN_HITS_TIMING}_hits": n < MIN_HITS_TIMING,
            "peak_lag_h": _lag_summary(hits[:, 2] if n else np.empty(0)),
            "crossing_lag_h": _lag_summary(hits[:, 3] if n else np.empty(0)),
            "share_near_bound": float(np.mean(hits[:, 4] <= NEAR_BOUND_SLACK_H)) if n else None,
            "share_obs_flat_top": float(np.mean(hits[:, 5])) if n else None,
            "share_obs_multi_pulse": float(np.mean(hits[:, 6])) if n else None,
            "n_misses": int(off.size), "n_near_miss_late": int(np.sum(near > 0)),
            "n_near_miss_early": int(np.sum(near < 0))}


def compare(*, frozen_dir, frozen_manifest_sha256: str, score_paths: Sequence, out_dir,
            expected_floor_mm_h: Optional[float] = None) -> dict[str, Any]:
    """Pool the five cycles' counts and write the comparison (numbers only, no verdict)."""
    frozen = load_frozen(frozen_dir, frozen_manifest_sha256)
    fl_ = frozen["manifest"]["constants"]["floor_mm_h"]
    if expected_floor_mm_h is not None and float(expected_floor_mm_h) != float(fl_):
        raise WyRotationEventScoreError(f"the frozen floor is {fl_} mm/h, not the expected {expected_floor_mm_h}")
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

    # kept[line] -> (n_cycles, n_basins): frozen observed events not touching a gap (the cell sizes; the
    # same for every model, so the small-cell rule does not depend on predictions)
    kept: dict[str, np.ndarray] = {line: np.zeros((len(cycles), nb), dtype=np.int64) for line in LINES}
    for ci, c in enumerate(cycles):
        for b, e in frozen_cycles[c]["basins"].items():
            if e["status"] != STATUS_SCORED:
                continue
            for line in LINES:
                if e["lines"].get(line) is not None:
                    kept[line][ci, pos[b]] = int(e["lines"][line]["n_kept"])

    # counts[role][line] -> (n_cycles, n_basins, 3) H, M, F; plus the per-role extras
    counts: dict[str, dict[str, np.ndarray]] = {}
    extras: dict[str, dict[str, dict[str, list]]] = {}
    gap_counts: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    # timing[role][line] -> {"hits": rows (cycle index, basin pos, peak lag, crossing lag, slack, flat, multi),
    #                        "misses": rows (cycle index, basin pos, near offset or NaN)}
    timing: dict[str, dict[str, dict[str, list]]] = {}
    for ci, c in enumerate(cycles):
        rec = loaded[c][0]
        if rec.get("hit_fields") != list(HIT_FIELDS):
            raise WyRotationEventScoreError(f"cycle {c}: score file hit fields {rec.get('hit_fields')} are not "
                                            f"{list(HIT_FIELDS)}")
        for role, rinfo in rec["roles"].items():
            ev = rec["evaluations"][rinfo["evaluation"]]
            arr = counts.setdefault(role, {line: np.zeros((len(cycles), nb, 3), dtype=np.int64) for line in LINES})
            ex = extras.setdefault(role, {line: {"rel_peak_error": [], "peak_time_error_h": [], "miss_ratio": [],
                                                 "fa_ratio": []} for line in LINES})
            gc = gap_counts.setdefault(role, {line: {} for line in LINES})
            tm = timing.setdefault(role, {line: {"hits": [], "misses": []} for line in LINES})
            for b, lines in ev["per_basin"].items():
                for line in LINES:
                    v = lines.get(line)
                    if v is None:
                        continue
                    if v["H"] + v["M"] + v["n_obs_dropped_with_partner"] != kept[line][ci, pos[b]]:
                        raise WyRotationEventScoreError(
                            f"cycle {c} {role} basin {b} {line}: H + M + observed events dropped with a gap-touching "
                            "partner differs from the frozen count of observed events not touching a gap")
                    arr[line][ci, pos[b]] = (v["H"], v["M"], v["F"])
                    ex[line]["rel_peak_error"] += [h[2] for h in v["hits"]]
                    ex[line]["peak_time_error_h"] += [h[3] for h in v["hits"]]
                    ex[line]["miss_ratio"] += v["miss_ratio"]
                    ex[line]["fa_ratio"] += v["fa_ratio"]
                    if len(v["miss_near_offset_h"]) != v["M"] or len(v["hits"]) != v["H"]:
                        raise WyRotationEventScoreError(f"cycle {c} {role} basin {b} {line}: one record per hit "
                                                        "and one near-miss offset per miss are required")
                    tm[line]["hits"] += [(ci, pos[b], h[3], h[4], h[5], bool(h[6]), bool(h[7])) for h in v["hits"]]
                    tm[line]["misses"] += [(ci, pos[b], np.nan if x is None else x) for x in v["miss_near_offset_h"]]
                    g = gc[line].setdefault(str(c), {k: 0 for k in GAP_COUNT_KEYS})
                    for k in GAP_COUNT_KEYS:
                        g[k] += int(v[k])

    for cname, cdef in wa.COMPARISONS.items():
        for role in (cdef["arm"], cdef["base"]):
            for c in cycles:
                if role not in loaded[c][0]["roles"]:
                    raise WyRotationEventScoreError(f"cycle {c}: role {role} ({cname}) not scored")

    weights = bootstrap_weights(nb)

    def small_reason(n_obs: int, n_per_cycle: Optional[np.ndarray] = None) -> Optional[str]:
        """Why a cell reports counts only (None = rates are reported). A pooled cell needs >= 30 events
        pooled and in every cycle (Omri, 2026-12-06: no five-cycle rate for a group with a small cycle)."""
        if n_obs < MIN_EVENTS_PER_CELL:
            return f"fewer than {MIN_EVENTS_PER_CELL} observed events"
        if n_per_cycle is not None:
            small = [int(c) for c, n in zip(cycles, n_per_cycle) if n < MIN_EVENTS_PER_CELL]
            if small:
                return f"cycle(s) {small} hold fewer than {MIN_EVENTS_PER_CELL} observed events"
        return None

    def cell(a: np.ndarray, r: np.ndarray, kept_vec: np.ndarray, mask: np.ndarray,
             n_per_cycle: Optional[np.ndarray] = None) -> dict[str, Any]:
        sa, sr = (a * mask[:, None]).sum(axis=0), (r * mask[:, None]).sum(axis=0)
        n_obs = int((kept_vec * mask).sum())
        reason = small_reason(n_obs, n_per_cycle)
        base = {"n_obs_events": n_obs, "arm_HMF": sa.tolist(), "ref_HMF": sr.tolist(),
                "arm_n_obs_evaluated": int(sa[0] + sa[1]), "ref_n_obs_evaluated": int(sr[0] + sr[1]),
                "counts_only_reason": reason}
        if reason is not None:
            return {**base, "counts_only": True, "arm": None, "ref": None, "difference": None}
        ra, rr = rates(*sa), rates(*sr)
        return {**base, "counts_only": False, "arm": ra, "ref": rr, "difference": _diff(ra, rr)}

    comparisons = {}
    for cname, cdef in wa.COMPARISONS.items():
        entry = {"arm": cdef["arm"], "base": cdef["base"], "kind": cdef["kind"], "lines": {}}
        for line in LINES:
            A, R, K = counts[cdef["arm"]][line], counts[cdef["base"]][line], kept[line]
            lres = {}
            for g, mask in masks.items():
                per_cycle = {str(c): {"water_year": int(wa.assessment_wy(c)), **cell(A[ci], R[ci], K[ci], mask)}
                             for ci, c in enumerate(cycles)}
                pooled = cell(A.sum(axis=0), R.sum(axis=0), K.sum(axis=0), mask, (K * mask).sum(axis=1))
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
            arr, K = counts[role][line], kept[line]
            absolute[role][line] = {}
            for g, mask in masks.items():
                per = {}
                n_cyc = (K * mask).sum(axis=1)
                for ci, c in enumerate(cycles):
                    s = (arr[ci] * mask[:, None]).sum(axis=0)
                    why = small_reason(int(n_cyc[ci]))
                    per[str(c)] = {"HMF": s.tolist(), "n_obs_events": int(n_cyc[ci]), "counts_only_reason": why,
                                   "rates": rates(*s) if why is None else None}
                s = (arr.sum(axis=0) * mask[:, None]).sum(axis=0)
                why = small_reason(int(n_cyc.sum()), n_cyc)
                absolute[role][line][g] = {"pooled_HMF": s.tolist(), "n_obs_events": int(n_cyc.sum()),
                                           "counts_only_reason": why,
                                           "pooled_rates": rates(*s) if why is None else None, "per_cycle": per}
    hit_errors = {role: {line: {k: _quantiles(extras[role][line][k], HIT_QUANTILES)
                                for k in ("rel_peak_error", "peak_time_error_h")} |
                         {"n_hits": len(extras[role][line]["rel_peak_error"])} for line in LINES}
                  for role in sorted(extras)}
    near = {role: {line: {k: {"quantiles": _quantiles(extras[role][line][k], NEAR_QUANTILES),
                              "histogram": _histogram(extras[role][line][k])} for k in ("miss_ratio", "fa_ratio")}
                   for line in LINES} for role in sorted(extras)}
    in_group = {g: m.astype(bool) for g, m in masks.items()}
    timing_out = {}
    for role in sorted(timing):
        timing_out[role] = {}
        for line in LINES:
            H = np.array(timing[role][line]["hits"], dtype=np.float64).reshape(-1, 7)
            M = np.array(timing[role][line]["misses"], dtype=np.float64).reshape(-1, 3)
            timing_out[role][line] = {}
            for g, gm in in_group.items():
                hg = H[gm[H[:, 1].astype(np.int64)]] if H.size else H
                mg = M[gm[M[:, 1].astype(np.int64)]] if M.size else M
                per = {str(c): timing_summary(hg[hg[:, 0] == ci], mg[mg[:, 0] == ci]) for ci, c in enumerate(cycles)}
                timing_out[role][line][g] = {"pooled": timing_summary(hg, mg), "per_cycle": per}
    obs_counts = {}
    for c in cycles:
        fb = frozen_cycles[c]["basins"]
        for line in LINES:
            for g, mem in groups.items():
                n_k = n_d = 0
                for b in mem:
                    e = fb.get(b)
                    if e and e["status"] == STATUS_SCORED and e["lines"].get(line):
                        n_k += int(e["lines"][line]["n_kept"])
                        n_d += int(e["lines"][line]["n_dropped"])
                obs_counts.setdefault(line, {}).setdefault(g, {})[str(c)] = {"kept": n_k, "dropped_gap": n_d}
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
            "gap_rule": "matching runs on the full event lists before any gap drop; a matched pair in which either "
                        "event touches a gap run is dropped whole; unmatched events touching a gap are dropped. H = "
                        "kept pairs, M = kept observed events without a match, F = kept predicted events without a "
                        "match. An observed event dropped with its gap-touching predicted partner leaves H and M, "
                        "so the observed events each model is evaluated on (arm_/ref_n_obs_evaluated) can differ "
                        "slightly; n_obs_events is the frozen count of observed events not touching a gap",
            "counts_only": f"a per-cycle cell with fewer than {MIN_EVENTS_PER_CELL} frozen observed events reports "
                           f"counts only; a pooled cell reports counts only when its pooled total or any of its "
                           f"cycles is under {MIN_EVENTS_PER_CELL} (no interval and no k then)",
            "k5": "cycles whose difference has the sign of the pooled difference (np.sign; 0 matches only 0), "
                  "over the cycles with a value (stage-C convention)",
            "bootstrap": f"{wa.N_BOOT} resamples of all population basins with replacement, default_rng("
                         f"{wa.BOOTSTRAP_SEED}) (stage-C sequence); a drawn basin brings all its cycles; basins "
                         "outside the group contribute nothing; 2.5/97.5 percentiles of the resampled pooled "
                         "difference; resamples with an undefined rate are counted and left out",
            "near_threshold": f"miss: highest predicted flow within the observed event's +-{MATCH_TAU_H} h window / T; "
                              f"false alarm: highest observed flow within its +-{MATCH_TAU_H} h window / T; "
                              "descriptive only",
            "hit_errors": "relative peak error (sim - obs) / obs; peak-time error sim - obs in hours",
            "timing": "per hit, on the target-time axis, in whole hours, positive = the model is late. Peak lag: "
                      "predicted minus observed peak hour (the peak is the largest value of the event's merged "
                      "span, the first hour on a tie). Crossing lag: predicted minus observed event start (the "
                      "first hour at or above the line's threshold). +6 h equals persistence timing at the 6 h "
                      "lead. Lags beyond about +-12 h cannot appear as hits (the +-6 h matching windows): such a "
                      "timing error shows as a miss plus a false alarm. Censoring display: the share of hits "
                      f"with a matching slack (overlap of the widened spans) of <= {NEAR_BOUND_SLACK_H} h; per "
                      "miss, the nearest unmatched predicted event not touching a gap, counted when its peak "
                      f"is within {NEAR_MISS_WINDOW_H} h, late or early (descriptive; it may be a genuine false "
                      "alarm). Checks: shares of hits whose observed peak is a flat top (more than one hour at "
                      "the maximum) and whose observed event merged several pulses. Per model, no comparison "
                      "and no suppression: the timing comparison basis and a small-cell rule for lags are open "
                      f"(cells under {MIN_HITS_TIMING} hits are flagged only)"},
        "comparisons": comparisons, "absolute_rates": absolute, "observed_event_counts": obs_counts,
        "gap_counts": {r: {l: dict(sorted(v.items())) for l, v in d.items()} for r, d in sorted(gap_counts.items())},
        "hit_errors": hit_errors, "near_threshold": near, "timing": timing_out,
        "timing_comparison": {"status": "not implemented: the comparison basis is open (timing addendum item "
                                        "4); hits carry the frozen observed event number for common hits"},
    }
    out = Path(out_dir)
    sha = sc._write_new(out / COMPARISON_JSON, record)
    sc._write_bytes_once(out / COMPARISON_MD, render_markdown(record).encode("utf-8"))
    return {"record": record, "sha256": sha}


def _f(x, nd: int = 3) -> str:
    return "-" if x is None else f"{x:+.{nd}f}"


def _cell_text(cell: Mapping[str, Any]) -> str:
    if cell["counts_only"]:
        return f"counts only (n={cell['n_obs_events']})"
    return _f(cell["difference"]["csi"])


def _share(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.2f}"


def _iqr_text(lag: Mapping[str, Any]) -> str:
    q = lag["quantiles"]
    return "-" if q is None else f"{q['q50']:+.1f} [{q['q25']:+.1f}, {q['q75']:+.1f}]"


def _shares_text(lag: Mapping[str, Any]) -> str:
    if lag["quantiles"] is None:
        return "-"
    return f"{lag['share_late']:.2f} / {lag['share_on_time']:.2f} / {lag['share_early']:.2f}"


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
        cyc = [str(c) for c in record["cycles"]]
        for c in ("C1", "C2"):
            out += ["", f"### {c}: CSI difference by group and cycle (counts only below {MIN_EVENTS_PER_CELL} "
                    "observed events; pooled needs every cycle at or above it)", "",
                    "| group | " + " | ".join(f"cycle {k}" for k in cyc) + " | pooled |",
                    "|---|" + "---|" * (len(cyc) + 1)]
            for g in groups:
                gr = record["comparisons"][c]["lines"][line][g]
                vals = [_cell_text(gr["per_cycle"][k]) for k in cyc] + [_cell_text(gr["pooled"])]
                out.append(f"| {g} | " + " | ".join(vals) + " |")
        out += ["", "### Timing per model, national, pooled over five cycles (hours, positive = late)", "",
                "Lags beyond about +-12 h cannot appear as hits; +6 h equals persistence timing. Per model "
                "only: the model-vs-model timing comparison is not implemented (its basis is open).", "",
                "| role | hits | peak lag median [IQR] | late / on time / early | crossing lag median [IQR] | "
                f"near bound (<= {NEAR_BOUND_SLACK_H} h) | flat top | multi pulse | near misses late / early |",
                "|---|---|---|---|---|---|---|---|---|"]
        for role, tl in record["timing"].items():
            t = tl[line]["national"]["pooled"]
            pk, cr = t["peak_lag_h"], t["crossing_lag_h"]
            out.append(f"| {role} | {t['n_hits']} | {_iqr_text(pk)} | {_shares_text(pk)} | {_iqr_text(cr)} | "
                       f"{_share(t['share_near_bound'])} | {_share(t['share_obs_flat_top'])} | "
                       f"{_share(t['share_obs_multi_pulse'])} | {t['n_near_miss_late']} / {t['n_near_miss_early']} |")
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
    s.add_argument("--assessment-scores-sha256", required=True)
    s.add_argument("--expected-floor-mm-h", type=float, default=None)
    s.add_argument("--small-cells-ack", default=None)
    s.add_argument("--out-dir", required=True)
    c = sub.add_parser("compare", help="pool the five cycles")
    c.add_argument("--frozen-dir", required=True)
    c.add_argument("--frozen-manifest-sha256", required=True)
    c.add_argument("--score-files", required=True, nargs="+")
    c.add_argument("--expected-floor-mm-h", type=float, default=None)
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
                        assessment_scores=a.assessment_scores, assessment_scores_sha256=a.assessment_scores_sha256,
                        out_dir=a.out_dir, project_root=a.project_root, small_cells_ack=a.small_cells_ack,
                        expected_floor_mm_h=a.expected_floor_mm_h)
        print(json.dumps({"path": str(r["path"]), "sha256": r["sha256"]}, indent=1))
    else:
        r = compare(frozen_dir=a.frozen_dir, frozen_manifest_sha256=a.frozen_manifest_sha256,
                    score_paths=a.score_files, out_dir=a.out_dir, expected_floor_mm_h=a.expected_floor_mm_h)
        print(json.dumps({"sha256": r["sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
