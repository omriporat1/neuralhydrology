"""Event scores (recall, precision, CSI) on the water-year rotation's assessment years WY2021-WY2025.

Implements the decision of 2026-12-03 (``docs/decision_log.md``, "Event scores ... record only") on the
design note ``.scratch_local/event_score_design_20261203/DESIGN_NOTE_event_scores.md``. Report only: this
module computes numbers and writes no verdict.

Three steps, each its own command, run in this order:

``freeze``  (observations only; no run folder or prediction is opened)
    Reads each basin's per-basin 2-year and 5-year thresholds from a frozen CSV (sha256 checked): either
    the tiered, already floored ``flood_thresholds_final.csv`` of ``scripts/build_flood_thresholds.py
    apply-floor`` (all three tiers kept; its floor must equal ``--floor-mm-h`` and is not applied again;
    tier and flag carried to every basin row and to tier-subset groups), or the older
    ``flood_thresholds_by_site.csv`` (standard tier only; the national floor is applied here). Reads the assessment-year targets of every cycle from the package through the
    sealed reader (NH period ``test``), admits the hours with a finite target and a valid 120 h input
    history (the inputs-only rule of eligibility table v002), converts them to m^3/s with the basin area
    from the shared rotation-run area function (``nh_raw_space_evaluation.rotation_basin_area``, the
    hour-based scorer's; the cycle's training years), and builds the observed events with the unchanged
    2026-11-19 rule and the 2026-12-03 gap rule. Writes, once, the threshold table, the observed event
    lists per basin-year and the counts per group-cycle, then a manifest citing every input and output by
    sha256. Nothing here depends on any model.

``score``  (one cycle; needs the frozen manifest's and the stage-C score file's sha256, pinned after review)
    Verifies the stage-C score file's sha256 before reading it, then the frozen files; for each kept NH
    result file (sha256 must equal the one the stage-C score file cites) rebuilds the admitted series with
    the stage-C reading code (:func:`wy_rotation_scoring.sealed_period_series`). The frozen observed events
    stay authoritative: the package observations are re-read exactly as the freeze read them (their
    fingerprint and events must equal the frozen ones), and the result file's observed series must agree
    with them hour by hour within a relative :data:`OBS_GRID_RTOL` plus :data:`OBS_GRID_ATOL_MM_H` (NH stores
    float32 and round-trips its scaler). Predicted events
    are built with the same threshold, matched to the frozen observed events, and hits, misses and false
    alarms are counted per basin with the gap rule below.

``compare``  (after all five cycles)
    Pools the counts per group and cycle, forms the arm-minus-reference differences of CSI, recall and
    precision for the stage-C comparisons C1-C4 (C1 first, C2 beside it), the k-of-5 sign count, the
    basin-bootstrap interval (2,000 resamples, seed 20261115, years kept together, as stage C), the absolute
    rates per role, the dropped-event counts, the hit errors, the two descriptive near-threshold checks, the
    per-model timing summaries, the timing comparison on common hits and the basin-attribute summaries below.

Timing (addendum of 2026-12-06, all items approved by Omri the same day): per hit, the peak lag (predicted
minus observed peak hour, positive = late; event-wide peak, first hour on a tie) and the threshold-crossing lag
(predicted minus observed event start), with the matching slack, the observed event's flat-top and multi-pulse
flags; per miss, the signed peak offset of the nearest unmatched predicted event. Two models are compared on
their common hits (observed events both hit, keyed by the frozen observed event number): the main number is
the median paired difference in absolute peak lag (candidate minus reference; negative = the candidate's peak
is closer), the signed difference beside it, with the basin bootstrap and k-of-5. The comparison is generic
over any reference and candidate scored against the same frozen manifest (stage 1 against stage 2 later),
not only the stage-C arms. A timing cell (per model, or common hits) with fewer than 30 hits reports counts
only. Basin attributes: drainage area is official and descriptive (per-basin median signed peak lag over at
least 3 hits pooled over the cycles; Spearman with a basin-bootstrap interval; k-of-5 on cycles with at least
30 basins; five area bins fixed at the freeze from the development-basin quintiles; one figure). Slope and the
Richards-Baker flashiness index are interpretation. All attribute files are pinned by sha256 in the freeze
manifest; flashiness is optional and comes from the threshold session's observation-only step, never from
sealed data.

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
dropped counts are reported. Year-start gaps (Omri, 2026-12-06): the first 6 grid hours of each water year
(no issue time) and, in WY2021, every hour before the first admitted target hour are bad hours; the freeze
reports per line and cycle how many observed events the year-start gaps alone removed (one number for WY2021's
package start and warm-up together; Omri, 2026-12-06). WY2021's year start ends at the first usable hour that
the freeze's own history mask gives (Omri, 2026-12-08, re-review O1): 2020-10-20 02:00 in package v002, whose
first 21 hours are forcing gaps, so the year start also covers them.

One scoring procedure (Omri, 2026-12-08, re-review O2, options (a) and (c)): the freeze records the sha256 of
this module and of the shared project files the event code runs through (:data:`SHARED_FILES`: the history
mask, the package readers, the basin area, the unit conversion, the split, the region map and the stage-C
reader). Each
cycle's score step refuses before reading any result file, and compare refuses, if this module or any of those
files differs from the freeze; every score file records the same fingerprints. Workflow consequence: any edit
to this module or to a shared file after the freeze, even a comment, forces a new freeze before scoring.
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
)
from .nh_seed_evaluation import basin_netcdf_path, period_results_path
from .units import discharge_m3s_to_runoff_mm_per_h, runoff_mm_per_h_to_discharge_m3s

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# v002 (2026-12-09, Omri's answers Q2/Q4/Q5/S1 to the reader-tiers review): per-group standard-only versions,
# lift-share stop, HUC02 check, stop on a missing final-table row; frozen files carry schema_version 2
EVENT_SCORES_VERSION = "wy_rotation_event_scores_v002"
SCHEMA_VERSION = 2
PERIOD = wa.PERIOD  # NH "test" = the cycle's assessment year

# 2026-11-19 rule (unchanged) and 2026-12-03 gap rule
MERGE_GAP_H = 24      # runs with fewer than 24 h between them are one event
MATCH_TAU_H = 6       # each above-threshold span widened by +-6 h for matching
MIN_DURATION_H = 1
GAP_RUN_MIN_H = 3     # a run of >= 3 consecutive bad hours ...
GAP_TOUCH_H = 1       # ... touching the event span widened by 1 h on each side drops the event
# DECIDED (Omri, 2026-12-06; draft C7, review finding 6): the first lead_hours grid hours of each water year
# (no issue time) and WY2021's hours before the first admitted target hour are bad hours. The number of
# observed events the year-start gaps alone removed is reported per line and cycle (WY2021: package start and
# warm-up as one number; Omri, 2026-12-06, review finding F1). WY2021's end is the first usable hour of the
# freeze's own history mask (Omri, 2026-12-08, re-review O1: "end 'start of year' at the first usable hour
# (20 Oct 02:00)"); grid index 458 in package v002, 437 for a package without gaps at its start. Recorded per
# cycle in the frozen events and the freeze manifest (year_start).
YEAR_START_HOURS_ARE_GAP = True
# DECIDED (Omri, 2026-12-08, re-review O2: "I accept the (a)+(c) recommendation"): the shared project files the
# event code runs through, besides this module. The freeze records their sha256 (shared_files_sha256); score and
# compare refuse when one differs. The rule: every project module this file imports (at the top or inside a
# function), plus the two the history mask and the gap-file reader import inside wy_rotation_scoring; their own
# further imports are not listed.
SHARED_FILES = (
    "src/baseline/wy_rotation_scoring.py",       # history mask, package gap timestamps, saved predictions
    "src/baseline/validity_mask.py",             # the history rule itself (compute_history_valid)
    "src/baseline/gap_mask_io.py",               # the package gap-file reader
    "src/baseline/wy_rotation_runs.py",          # the package target reader
    "src/baseline/nh_raw_space_evaluation.py",   # basin area, run sealing
    "src/baseline/nh_seed_evaluation.py",        # result-file and package paths
    "src/baseline/units.py",                     # mm/h -> m3/s
    "src/baseline/wy_rotation_split.py",         # split contract, water-year windows
    "src/baseline/wy_rotation_assessment.py",    # stage-C score reader, comparisons, bootstrap constants
    "src/baseline/compact_selection.py",         # macro-region map (the region groups)
)
# Package targets are read as float64; NH stores its observed series as float32 (the 2026-10-21 lesson: a
# cross-run observation gate needs a tolerance). Hour by hour, the result file's observations must agree with
# the package's within this relative tolerance plus a small absolute one; the frozen events come from the
# package values. The absolute part (in mm/h, converted per basin with its frozen area) covers NH's float32
# scaler round trip, (x - mean) / std and back: its error is absolute, about one float32 step at the scale of
# the scaler, so near-zero flows exceed any purely relative tolerance. Seen on the real WY-rotation runs
# (2026-12-12, cycle 1, all 8 evaluations): 322 of 2,287 basins over the relative tolerance alone, all at
# package flows <= 5.5e-4 mm/h, where the differences are about 5.6e-9 mm/h; the largest difference anywhere
# is 1.9e-6 mm/h (one float32 step at a 22.5 mm/h peak, inside the relative part). The absolute part is far
# below any threshold (floor 0.02 mm/h), while a wrong basin, a lead shift or a unit error differs by 1e-3 mm/h
# or more. In an accepted record max_obs_rel_diff can therefore exceed OBS_GRID_RTOL (about 0.5 % at the
# lowest flows); max_obs_abs_diff_mm_h is the figure to read against OBS_GRID_ATOL_MM_H.
OBS_GRID_RTOL = 1e-5
OBS_GRID_ATOL_MM_H = 1e-5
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
MIN_HITS_TIMING = 30       # a timing cell (per model hits, or common hits) under 30 reports counts only
MIN_HITS_BASIN_ATTRIBUTE = 3        # a basin enters the pooled attribute summaries with >= 3 hits
MIN_HITS_BASIN_ATTRIBUTE_CYCLE = 1  # ... and a single cycle's Spearman with >= 1 hit in that cycle
MIN_BASINS_ATTRIBUTE = 30           # a Spearman or bin cell needs >= 30 basins (else counts only)
ATTRIBUTE_BIN_QUANTILES = (20, 40, 60, 80)  # five bins from the development-basin quintiles
ATTRIBUTES = ("area", "slope", "flashiness")
OFFICIAL_ATTRIBUTES = ("area",)     # slope and flashiness are interpretation
ATTRIBUTE_ID_COLUMNS = ("STAID", "gauge_id")
DEFAULT_SLOPE_COLUMN = "SLOPE_PCT"  # GAGES-II mean watershed slope (percent) in the package attributes file
DEFAULT_FLASHINESS_COLUMN = "rbi"
FIGURE_COMPARISON = "C1"
FIGURE_LINE = "q2"

THRESHOLD_COLUMNS = ("STAID", "n_usable", "q2_m3s", "q5_m3s")   # flood_thresholds_by_site.csv (older form)
# flood_thresholds_final.csv, written by `scripts/build_flood_thresholds.py apply-floor` (decisions 2026-12-08:
# three tiers, floor on every tier, results with and without each of the two new tiers)
FINAL_THRESHOLD_COLUMNS = ("STAID", "tier", "has_threshold", "q_source", "n_usable", "DRAIN_SQKM", "HUC02",
                           "floor_mmh", "q2_m3s_raw", "q5_m3s_raw", "q2_lifted", "q5_lifted", "q2_m3s", "q5_m3s",
                           "flag_record_below_q2")
THRESHOLD_FORMAT_FINAL = "final_floored_tiered"
THRESHOLD_FORMAT_BY_SITE = "by_site_standard_only"
TIER_STANDARD, TIER_LOWER, TIER_REGIONAL = "standard", "lower_confidence", "regional_estimate"
TIERS = (TIER_STANDARD, TIER_LOWER, TIER_REGIONAL)
# the build's floor is not applied again: the table's floor must equal the reader's, and the table's area must
# equal basin_meta's (the floor in m3/s is floor * area / 3.6), both within this relative tolerance
TABLE_FLOOR_RTOL = 1e-12
TABLE_AREA_RTOL = 1e-9
# tier-subset groups (final table only): every group "national" result can be read with and without each tier
TIER_GROUPS = {"national:without_lower_confidence": (TIER_LOWER,),
               "national:without_regional_estimate": (TIER_REGIONAL,),
               "national:standard_only": (TIER_LOWER, TIER_REGIONAL)}
# DECIDED (Omri, 2026-12-09, Q2: "standard only per group"): each region group and the snow / non-snow groups get
# one extra version with standard stations only (suffix below), under the usual small-group rule, plus a count of
# their stations per tier (group_tier_counts). The three national versions stay as they are.
STANDARD_ONLY_SUFFIX = ":standard_only"
# tier and q_source of a final-table row follow from n_usable and has_threshold (build_flood_thresholds.py tier_of
# and q_source; review M1): >= 15 usable years standard, 10-14 lower_confidence, < 10 regional_estimate
TIER_MIN_USABLE = {TIER_STANDARD: 15, TIER_LOWER: 10}
Q_SOURCE_AT_SITE, Q_SOURCE_REGIONAL, Q_SOURCE_NONE = "at_site", "regional_huc02_area_ols", "none"
# DECIDED (Omri, 2026-12-09, Q4: "recompute and stop"): the reader recomputes the q2-lifted share (q2_lifted among
# has_threshold rows, all tiers; rule A4's denominator) from the pinned final table and stops above 3 %, unless the
# run passes an explicit acceptance of that share (recorded in the frozen manifest). The accepted value must equal
# the recomputed share within LIFT_SHARE_ACCEPT_ATOL (the share to 4 decimals, as the refusal prints it).
LIFT_SHARE_LIMIT = 0.03
LIFT_SHARE_ACCEPT_ATOL = 5e-5
BASIN_META_COLUMNS = ("STAID", "DRAIN_SQKM", "HUC02", "frac_snow")
DEFAULT_SELECTION_POLICY = "config/stage1_compact_package_selection_v001.yaml"

FROZEN_THRESHOLDS_JSON = "event_thresholds.json"
FROZEN_THRESHOLDS_CSV = "event_thresholds.csv"
FROZEN_EVENTS_TEMPLATE = "observed_events_cycle{cycle}.json"
FROZEN_COUNTS_CSV = "observed_counts.csv"
FROZEN_ATTRIBUTES_CSV = "basin_attributes.csv"
FIGURE_TEMPLATE = "{attribute}_vs_peak_lag_{comparison}_{line}.png"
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
EXCLUDED_NO_THRESHOLD = "no_threshold_in_table"   # final table: has_threshold False (reason in the build's list)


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
    time in the water year) do not count as bad (hook off the decided path; it
    clears only those hours: WY2021's package start and warm-up have no value and
    stay bad either way)."""
    bad = ~np.isfinite(np.asarray(grid, dtype=np.float64))
    if not year_start_hours_are_gap:
        bad = bad.copy()
        bad[:int(lead_hours)] = False
    return bad_runs(bad)


def year_start_end_from_history(history, grid_first, n_hours: int, lead_hours: int) -> tuple[int, dict[str, Any]]:
    """End (exclusive grid index) of the year-start hours of a water-year grid, and its record.

    The first ``lead_hours`` hours of every water year have no issue time in it. In WY2021, whose history is
    clipped at the package's first hour (``history.info["warm_up_clipped_at_package_start"]``), the year start
    runs on to the first admitted target hour: the first history-valid issue hour of ``history`` (the mask the
    freeze applies) plus ``lead_hours`` (Omri, 2026-12-08, re-review O1). Package v002 lists 2020-10-14
    00:00-20:00 as forcing gaps, so its first history-valid issue hour is 2020-10-19 20:00 (140 invalid issue
    hours) and the end is 2020-10-20 02:00, index 458; without those gaps it is index 437 (119 hours). The
    package start, its forcing gaps and the warm-up count as one number (review F1). These hours are gap hours
    (Omri, 2026-12-06); the end only serves the count of the observed events they remove, the drops come from
    the grid's missing values. The freeze refuses a grid with a finite value before the end
    (:func:`freeze_basin`). Refuses a mask without a history-valid issue hour or not on an hourly timeline."""
    lead, n = int(lead_hours), int(n_hours)
    info = history.info
    rec: dict[str, Any] = {"warm_up_clipped_at_package_start": bool(info["warm_up_clipped_at_package_start"]),
                           "package_first_hour_is_gap": bool(info["package_first_hour_is_gap"]),
                           "n_history_invalid_issue_hours": int(info["n_history_invalid_issue_hours"])}
    if not rec["warm_up_clipped_at_package_start"]:
        end = min(n, lead)
        rec.update({"rule": "first lead hours", "year_start_end_h": end, "first_admissible_issue_utc": None,
                    "first_admissible_target_utc": None, "n_issue_hours_before_first_admissible": 0})
        return end, rec
    pos = np.asarray(history.positions, dtype="int64")
    hour_ns = 3600 * 10**9
    if pos.size > 1 and (np.diff(pos) != hour_ns).any():
        raise WyRotationEventScoreError("the history mask's timeline is not hourly")
    lo = np.datetime64(info["first_issue_utc"], "ns").astype("int64")
    hi = np.datetime64(info["last_issue_utc"], "ns").astype("int64")
    issue = (pos >= lo) & (pos <= hi)
    ok = np.flatnonzero(issue & np.asarray(history.valid, dtype=bool))
    if ok.size == 0:
        raise WyRotationEventScoreError(f"no history-valid issue hour from {info['first_issue_utc']} to "
                                        f"{info['last_issue_utc']}: the year start has no end")
    j = int(ok[0])
    n_before = int(issue[:j].sum())
    if n_before > rec["n_history_invalid_issue_hours"]:
        raise WyRotationEventScoreError(f"{n_before} issue hours precede the first history-valid one, but the "
                                        f"mask counts only {rec['n_history_invalid_issue_hours']} invalid")
    first_valid = np.datetime64(int(pos[j]), "ns")
    target = first_valid + np.timedelta64(lead, "h")
    off = int((target - np.datetime64(grid_first, "ns")) // np.timedelta64(1, "h"))
    if not lead <= off <= n:
        raise WyRotationEventScoreError(f"the first admitted target hour {target} lies outside the water-year "
                                        f"grid (index {off}, {n} hours)")
    rec.update({"rule": "first admitted target hour (Omri, 2026-12-08, re-review O1)", "year_start_end_h": off,
                "first_admissible_issue_utc": str(np.datetime_as_string(first_valid, unit="s")),
                "first_admissible_target_utc": str(np.datetime_as_string(target, unit="s")),
                "n_issue_hours_before_first_admissible": n_before})
    return off, rec


def year_start_drop_flags(grid, events: Sequence[tuple], touch: Sequence[bool], year_start_end: int) -> list[bool]:
    """Per event: removed only because of the year-start gaps, i.e. it touches a gap run (``touch``) but
    would touch none if the hours before ``year_start_end`` were not bad."""
    bad = ~np.isfinite(np.asarray(grid, dtype=np.float64))
    bad[:int(year_start_end)] = False
    without = touches_gap(events, bad_runs(bad))
    if len(without) != len(touch):
        raise WyRotationEventScoreError("one gap flag per event is required")
    return [bool(t and not w) for t, w in zip(touch, without)]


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


def _own_sha256() -> str:
    """sha256 of this module's file."""
    return sc.sha256_file(__file__)


def shared_files_sha256() -> dict[str, str]:
    """sha256 of every :data:`SHARED_FILES` entry in this checkout (re-review O2 (c))."""
    out = {}
    for rel in SHARED_FILES:
        path = _PROJECT_ROOT / rel
        if not path.is_file():
            raise WyRotationEventScoreError(f"{path}: shared scoring file not found")
        out[rel] = sc.sha256_file(path)
    return out


def check_code_matches_freeze(manifest: Mapping[str, Any], step: str) -> dict[str, str]:
    """Refuse unless this module and every shared file equal the freeze's (Omri, 2026-12-08, re-review O2 (a)
    and (c)); returns the shared fingerprints. ``step`` names the caller in the message."""
    own = _own_sha256()
    if own != manifest.get("module_sha256"):
        raise WyRotationEventScoreError(
            f"{step}: this checkout's event-score module has sha256 {own}, but the freeze has "
            f"{manifest.get('module_sha256')!r}: freeze and {step} must come from one version of the scoring "
            "module; freeze again with this version")
    frozen = manifest.get("shared_files_sha256")
    if not isinstance(frozen, Mapping):
        raise WyRotationEventScoreError(
            f"{step}: the frozen manifest records no shared-file fingerprints (written before re-review O2); "
            "freeze again with this version")
    now = shared_files_sha256()
    changed = sorted(r for r in set(now) | set(frozen) if now.get(r) != frozen.get(r))
    if changed:
        raise WyRotationEventScoreError(
            f"{step}: shared scoring files differ from the freeze: {changed}; freeze and {step} must come from "
            "one version of the scoring procedure; freeze again with this version")
    return now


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

def threshold_table_format(columns) -> str:
    """Which threshold table this is, from its columns: the tiered floored final table, the older by-site
    table, or a refusal (an unfloored tiered table, or anything else)."""
    cols = set(columns)
    if set(FINAL_THRESHOLD_COLUMNS) <= cols:
        return THRESHOLD_FORMAT_FINAL
    marks = sorted(cols & {"tier", "has_threshold", "floor_mmh"})
    if marks:
        raise WyRotationEventScoreError(
            f"threshold table has tier/floor column(s) {marks} but lacks "
            f"{[c for c in FINAL_THRESHOLD_COLUMNS if c not in cols]}: it is not flood_thresholds_final.csv "
            "(an unfloored flood_thresholds_tiered.csv goes through `build_flood_thresholds.py apply-floor` first)")
    missing = [c for c in THRESHOLD_COLUMNS if c not in cols]
    if missing:
        raise WyRotationEventScoreError(f"threshold table lacks column(s) {missing}: neither "
                                        "flood_thresholds_final.csv nor flood_thresholds_by_site.csv")
    return THRESHOLD_FORMAT_BY_SITE


def _check_final_table(thr, path, floor: float) -> float:
    """Whole-table checks of flood_thresholds_final.csv; returns its floor (mm/h)."""
    import pandas as pd

    for c in ("has_threshold", "q2_lifted", "q5_lifted", "flag_record_below_q2"):
        if thr[c].dtype != bool:
            raise WyRotationEventScoreError(f"threshold file {path}: column {c!r} is not a True/False column")
    bad_tier = sorted(set(thr["tier"].astype(str)) - set(TIERS))
    if bad_tier:
        raise WyRotationEventScoreError(f"threshold file {path}: unknown tier value(s) {bad_tier}")
    fl = pd.to_numeric(thr["floor_mmh"], errors="coerce").unique()
    if len(fl) != 1 or not (math.isfinite(float(fl[0])) and float(fl[0]) > 0):
        raise WyRotationEventScoreError(f"threshold file {path}: floor_mmh is not one positive value: {list(fl)}")
    table_floor = float(fl[0])
    if not math.isclose(table_floor, floor, rel_tol=TABLE_FLOOR_RTOL, abs_tol=0.0):
        raise WyRotationEventScoreError(
            f"threshold file {path} was floored at {table_floor} mm/h, but floor_mm_h is {floor}: the final table "
            "is not floored again here; pass its floor, or floor the tiered table at the intended value")
    if thr["n_usable"].isna().any():
        raise WyRotationEventScoreError(f"threshold file {path}: n_usable is missing on some rows")
    has = thr["has_threshold"]
    problems = []
    for line in LINES:
        q, raw = thr[f"{line}_m3s"], thr[f"{line}_m3s_raw"]
        bad = has & ~(q.gt(0) & np.isfinite(q) & raw.ge(0) & np.isfinite(raw))
        if bad.any():
            problems.append(f"{line}: stations with a threshold but no finite positive value: "
                            f"{thr.STAID[bad].tolist()[:5]}")
        stray = ~has & (q.notna() | raw.notna() | thr[f"{line}_lifted"])
        if stray.any():
            problems.append(f"{line}: stations without a threshold but with a value or a lift: "
                            f"{thr.STAID[stray].tolist()[:5]}")
    if (~has & thr["flag_record_below_q2"]).any():
        problems.append("flagged stations without a threshold")
    if (thr["flag_record_below_q2"] & (thr["tier"] != TIER_REGIONAL)).any():
        problems.append("flagged stations outside the regional_estimate tier")
    # review M1: tier from n_usable and q_source from tier and has_threshold, as the build sets them
    nu = pd.to_numeric(thr["n_usable"], errors="coerce")
    want_tier = np.where(nu >= TIER_MIN_USABLE[TIER_STANDARD], TIER_STANDARD,
                         np.where(nu >= TIER_MIN_USABLE[TIER_LOWER], TIER_LOWER, TIER_REGIONAL))
    off_tier = thr["tier"].astype(str) != want_tier
    if off_tier.any():
        problems.append(f"tier does not follow from n_usable (>= 15 standard, 10-14 lower_confidence, < 10 "
                        f"regional_estimate): {thr.STAID[off_tier].tolist()[:5]}")
    want_src = np.where(~has, Q_SOURCE_NONE,
                        np.where(thr["tier"] == TIER_REGIONAL, Q_SOURCE_REGIONAL, Q_SOURCE_AT_SITE))
    off_src = thr["q_source"].astype(str) != want_src
    if off_src.any():
        problems.append(f"q_source does not follow from tier and has_threshold (at_site / "
                        f"regional_huc02_area_ols / none): {thr.STAID[off_src].tolist()[:5]}")
    if problems:
        raise WyRotationEventScoreError(f"threshold file {path} refused:\n  " + "\n  ".join(problems))
    return table_floor


def lift_share_check(thr, path, accept_lift_share: Optional[float]) -> dict[str, Any]:
    """Q4 (Omri, 2026-12-09): the q2-lifted share of the final table (q2_lifted among has_threshold rows, all
    tiers), recomputed here from the pinned CSV. Above LIFT_SHARE_LIMIT it stops unless ``accept_lift_share``
    equals the share (to 4 decimals); a given acceptance that does not equal the share stops too."""
    has = thr["has_threshold"]
    n_has = int(has.sum())
    n_lift = int((has & thr["q2_lifted"]).sum())
    share = (n_lift / n_has) if n_has else None
    above = bool(share is not None and share > LIFT_SHARE_LIMIT)
    acc = None if accept_lift_share is None else float(accept_lift_share)
    if acc is not None and (share is None or not math.isfinite(acc)
                            or abs(acc - share) > LIFT_SHARE_ACCEPT_ATOL):
        raise WyRotationEventScoreError(
            f"threshold file {path}: the accepted lift share {accept_lift_share!r} is not the table's q2-lifted "
            f"share {('n/a' if share is None else f'{share:.4f}')} ({n_lift} of {n_has} stations with a threshold)")
    if above and acc is None:
        raise WyRotationEventScoreError(
            f"threshold file {path}: q2 is lifted by the floor at {n_lift} of {n_has} stations with a threshold "
            f"({share:.4f}), above the {LIFT_SHARE_LIMIT:.0%} limit (rule A4); the floor value goes back to Omri. "
            f"To proceed with this table, pass the accepted share {share:.4f} explicitly (--accept-lift-share)")
    return {"rule": "q2_lifted among has_threshold rows, all tiers (rule A4 denominator); recomputed from the "
                    "pinned final table",
            "n_with_threshold": n_has, "n_q2_lifted": n_lift, "share": share, "limit": LIFT_SHARE_LIMIT,
            "above_limit": above, "accepted_share": acc,
            "accepted": bool(above and acc is not None)}


def _huc02_text(v) -> Optional[str]:
    """A HUC02 cell as text; None when blank or missing."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    t = str(v).strip()
    return t if t and t.lower() != "nan" else None


def load_thresholds(path, *, expected_sha256: str, floor_mm_h: float, basin_meta, basin_meta_sha256: str,
                    population: Sequence[str], region_map: Mapping[str, str],
                    accept_lift_share: Optional[float] = None) -> dict[str, Any]:
    """The frozen threshold table, one row per population basin. Two table forms (refuses any other):

    * ``flood_thresholds_final.csv`` (``build_flood_thresholds.py apply-floor``; decisions 2026-12-08): all three
      tiers are kept. The table is already floored: its floor must equal ``floor_mm_h`` and is not applied
      again. Per basin and line the reader verifies T = max(raw, floor_mm_h * DRAIN_SQKM / 3.6), with the
      table's area equal to basin_meta's, so the floor in m3/s is the one this module would apply. A development
      basin without a row stops the run, named (S1, Omri 2026-12-09); a basin with ``has_threshold`` False is
      excluded from both lines. ``tier``, ``q_source`` and ``flag_record_below_q2`` are carried to the row;
      ``{line}_floor_lifted`` is the table's lift. The table's HUC02 must equal basin_meta's; a blank table
      HUC02 is allowed only on standard / lower_confidence rows (Q5). The q2-lifted share is recomputed and
      stops above 3 % unless ``accept_lift_share`` accepts it (Q4; ``lift_share_check``).
    * ``flood_thresholds_by_site.csv`` (older form, standard tier only): T = max(q_own, floor_mm_h *
      DRAIN_SQKM / 3.6) per line (2026-12-03 floor rule; the area is the basin_meta drainage area, the one the
      threshold producer uses for its mm/h columns). A basin is excluded from a line when it has no row, fewer
      than 15 usable water years, a non-finite own flood, or T <= 0. ``tier``, ``q_source`` and the flag are
      None (the table has none).

    Region from basin_meta's HUC02 through the selection policy's macro-region map; a basin without a HUC02 in
    basin_meta is in no region group (Q6, Omri 2026-12-09); snow = frac_snow >= 0.3."""
    import pandas as pd

    _check_sha(Path(path), expected_sha256, "threshold file")
    _check_sha(Path(basin_meta), basin_meta_sha256, "basin_meta file")
    floor = float(floor_mm_h)
    if not math.isfinite(floor) or floor < 0:
        raise WyRotationEventScoreError(f"floor_mm_h must be finite and >= 0, got {floor_mm_h!r}")
    fmt = threshold_table_format(pd.read_csv(path, nrows=0).columns)
    final = fmt == THRESHOLD_FORMAT_FINAL
    # the final table is read exactly (it is checked against basin_meta); the older table as before
    thr = (pd.read_csv(path, dtype={"STAID": str, "HUC02": str}, float_precision="round_trip") if final
           else pd.read_csv(path, dtype={"STAID": str}))
    if thr["STAID"].duplicated().any():
        raise WyRotationEventScoreError(f"threshold file {path} has duplicate STAID rows")
    extra = sorted(set(thr["STAID"].astype(str)) - set(map(str, population)))
    if extra:
        raise WyRotationEventScoreError(
            f"threshold file {path} has {len(extra)} STAID row(s) not in the development population, "
            f"e.g. {extra[:5]}")
    table_floor = _check_final_table(thr, path, floor) if final else None
    if final:
        lift_check = lift_share_check(thr, path, accept_lift_share)
        no_row = sorted(set(map(str, population)) - set(thr["STAID"].astype(str)))
        if no_row:
            raise WyRotationEventScoreError(
                f"threshold file {path} has no row for {len(no_row)} development basin(s): {no_row[:20]}"
                f"{' ...' if len(no_row) > 20 else ''}; the final table holds every development basin (S1)")
    else:
        if accept_lift_share is not None:
            raise WyRotationEventScoreError("accept_lift_share applies to flood_thresholds_final.csv only")
        lift_check = None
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

        huc = _huc02_text(m["HUC02"])
        region = None if huc is None else macro_region_for_huc02(huc, dict(region_map))
        floor_m3s = float(runoff_mm_per_h_to_discharge_m3s(floor, area))
        row = {"STAID": b, "region": region, "snow": bool(snow >= SNOW_FRACTION_MIN), "frac_snow": snow,
               "HUC02": huc, "DRAIN_SQKM": area, "floor_m3s": floor_m3s,
               "tier": None, "q_source": None, "flag_record_below_q2": None}
        in_table = b in thr.index
        n_usable = None
        if in_table:
            nu = thr.loc[b, "n_usable"]
            n_usable = int(nu) if pd.notna(nu) else 0
        row["n_usable"] = n_usable
        has = True
        if final and in_table:
            t_ = thr.loc[b]
            has = bool(t_["has_threshold"])
            row.update({"tier": str(t_["tier"]), "q_source": str(t_["q_source"]),
                        "flag_record_below_q2": bool(t_["flag_record_below_q2"])})
            # Q5 (Omri, 2026-12-09): the table's HUC02 (the regional fit's) must be basin_meta's (the region
            # groups'); a blank table HUC02 only on at-site rows
            t_huc = _huc02_text(t_["HUC02"])
            if t_huc is None:
                # Omri 2026-12-09 (amends Q5): a regional_estimate row with no HUC02 has no threshold ("no_region"
                # in the build) and is excluded with its reason; with a threshold the table is inconsistent
                if row["tier"] not in (TIER_STANDARD, TIER_LOWER) and has:
                    raise WyRotationEventScoreError(
                        f"basin {b}: the threshold table has no HUC02 on a {row['tier']} row that has a "
                        "threshold; a blank HUC02 is allowed only on at-site rows and on rows without a threshold")
            elif t_huc != huc:
                pad = ""
                if huc is not None and t_huc.lstrip("0") == huc.lstrip("0"):
                    pad = " (the two differ only by zero-padding; make both two-character text, e.g. '02')"
                raise WyRotationEventScoreError(
                    f"basin {b}: the threshold table's HUC02 {t_huc!r} differs from basin_meta's {huc!r}{pad}; the "
                    "regional value and the region group would come from different regions")
            if has:
                ta = float(t_["DRAIN_SQKM"])
                if not (math.isfinite(ta) and math.isclose(ta, area, rel_tol=TABLE_AREA_RTOL, abs_tol=0.0)):
                    raise WyRotationEventScoreError(
                        f"basin {b}: the threshold table's DRAIN_SQKM {ta!r} differs from basin_meta's {area!r}; "
                        "the table's floor in m3/s would not be this module's")
        for line in LINES:
            q = None
            reason = None
            t = None
            lifted = False
            if not in_table:
                reason = EXCLUDED_NO_ROW
            elif final:
                if not has:
                    reason = EXCLUDED_NO_THRESHOLD
                else:
                    q = float(thr.loc[b, f"{line}_m3s_raw"])
                    t = float(thr.loc[b, f"{line}_m3s"])
                    lifted = bool(thr.loc[b, f"{line}_lifted"])
                    want = floor_m3s if lifted else q
                    ok_lift = (q < floor_m3s * (1 + TABLE_AREA_RTOL)) if lifted else (
                        q >= floor_m3s * (1 - TABLE_AREA_RTOL))
                    if not (ok_lift and math.isclose(t, want, rel_tol=TABLE_AREA_RTOL, abs_tol=0.0)):
                        raise WyRotationEventScoreError(
                            f"basin {b} {line}: table threshold {t!r} (raw {q!r}, lifted {lifted}) is not "
                            f"max(raw, floor {floor_m3s!r} m3/s): the table was not floored as this module would")
            else:
                qv = thr.loc[b, f"{line}_m3s"]
                q = float(qv) if pd.notna(qv) else None
                if n_usable < MIN_USABLE_YEARS:
                    reason = EXCLUDED_FEW_YEARS
                elif q is None or not math.isfinite(q):
                    reason = EXCLUDED_NONFINITE
                if reason is None:
                    t = max(q, floor_m3s)
                    lifted = floor_m3s > q
            if reason is None and not (math.isfinite(t) and t > 0):
                reason, t, lifted = EXCLUDED_NOT_POSITIVE, None, False
            row.update({f"{line}_own_m3s": q, f"{line}_T_m3s": t, f"{line}_floor_lifted": bool(lifted),
                        f"{line}_excluded": reason})
        rows[b] = row
    counts = {line: {"n_scored_line": sum(1 for r in rows.values() if r[f"{line}_excluded"] is None),
                     "n_floor_lifted": sum(1 for r in rows.values() if r[f"{line}_floor_lifted"]),
                     "excluded": _count_values(r[f"{line}_excluded"] for r in rows.values()
                                               if r[f"{line}_excluded"] is not None)} for line in LINES}
    if final:
        for line in LINES:
            scored = [r for r in rows.values() if r[f"{line}_excluded"] is None]
            counts[line]["n_scored_by_tier"] = {k: sum(1 for r in scored if r["tier"] == k) for k in TIERS}
            counts[line]["n_floor_lifted_by_tier"] = {
                k: sum(1 for r in scored if r["tier"] == k and r[f"{line}_floor_lifted"]) for k in TIERS}
            counts[line]["n_scored_flagged"] = sum(1 for r in scored if r["flag_record_below_q2"])
    return {"floor_mm_h": floor, "rows": rows, "counts": counts, "format": fmt, "table_floor_mm_h": table_floor,
            "lift_check": lift_check,
            "floor_applied_by": ("threshold table (build_flood_thresholds.py apply-floor); verified here, not "
                                 "applied again") if final else "this module"}


def load_attribute(path, *, expected_sha256: str, column: str, population: Sequence[str],
                   label: str) -> dict[str, Optional[float]]:
    """One basin attribute per population basin from a CSV pinned by sha256 (id column ``STAID`` or
    ``gauge_id``, read as text). Rows outside the population (e.g. held-out basins in the package file) are
    ignored and nothing of them is kept; a population basin without a row or a duplicate id refuses; a
    non-finite value is kept as None (counted, left out of the summaries)."""
    import pandas as pd

    _check_sha(Path(path), expected_sha256, f"{label} file")
    head = pd.read_csv(path, nrows=0)
    ids = [c for c in ATTRIBUTE_ID_COLUMNS if c in head.columns]
    if len(ids) != 1:
        raise WyRotationEventScoreError(f"{label} file {path} needs exactly one id column of {ATTRIBUTE_ID_COLUMNS}")
    if column not in head.columns:
        raise WyRotationEventScoreError(f"{label} file {path} has no column {column!r}")
    idc = ids[0]
    df = pd.read_csv(path, usecols=[idc, column], dtype={idc: str})
    if df[idc].duplicated().any():
        raise WyRotationEventScoreError(f"{label} file {path} has duplicate {idc} rows")
    df = df.set_index(idc)
    pop = sorted(map(str, population))
    missing = sorted(set(pop) - set(df.index))
    if missing:
        raise WyRotationEventScoreError(f"{label} file {path} lacks {len(missing)} population basin(s), "
                                        f"e.g. {missing[:5]}")
    try:
        vals = pd.to_numeric(df.loc[pop, column], errors="raise")
    except (ValueError, TypeError) as exc:
        raise WyRotationEventScoreError(f"{label} file {path} column {column!r} is not numeric: {exc}") from exc
    out: dict[str, Optional[float]] = {}
    for b, v in vals.items():
        v = float(v)
        out[str(b)] = v if math.isfinite(v) else None
    return out


def attribute_bin_edges(values: Mapping[str, Optional[float]]) -> Optional[list[float]]:
    """Quintile edges (linear percentiles 20/40/60/80) over the basins with a value; None without values."""
    v = np.array([x for x in values.values() if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return [float(x) for x in np.percentile(v, ATTRIBUTE_BIN_QUANTILES)]


def attribute_bin(value: Optional[float], edges: Optional[Sequence[float]]) -> Optional[int]:
    """Bin 0-4 of ``value`` (a value equal to an edge goes to the upper bin); None without a value."""
    if value is None or edges is None:
        return None
    return int(np.searchsorted(np.asarray(edges, dtype=np.float64), value, side="right"))


def _attributes_csv_bytes(table: Mapping[str, Mapping[str, Any]]) -> bytes:
    cols = ["STAID"] + [c for a in ATTRIBUTES for c in (a, f"{a}_bin")]

    def fmt(v):
        if v is None:
            return ""
        if isinstance(v, float):
            return repr(v)
        return str(v)
    out = [",".join(cols)] + [",".join(fmt(table[b].get(c)) for c in cols) for b in sorted(table)]
    return ("\n".join(out) + "\n").encode("utf-8")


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
    # tiered final table only (rows carry a tier): the national group without each new tier and without both,
    # so every national result can be reported with and without them (decisions 2026-12-08). A basin with no
    # row in the table has no tier and stays in every subset (it is excluded from every line anyway).
    if any(v.get("tier") is not None for v in rows.values()):
        for g, drop in TIER_GROUPS.items():
            groups[g] = {b for b, v in rows.items() if v.get("tier") not in drop}
        # Q2 (Omri, 2026-12-09): each region and the snow / non-snow groups, standard stations only
        for g in [k for k in groups if k.startswith("region:") or k in ("snow", "non_snow")]:
            groups[g + STANDARD_ONLY_SUFFIX] = {b for b in groups[g] if rows[b].get("tier") == TIER_STANDARD}
    return groups


def group_tier_counts(rows: Mapping[str, Mapping], groups: Mapping[str, set]) -> Optional[dict[str, dict]]:
    """Per group, its stations per tier and, of those, the ones with a threshold on each line (Q2: "a count of
    their stations per tier"). None for a table without tiers."""
    if not any(v.get("tier") is not None for v in rows.values()):
        return None
    out = {}
    for g, mem in groups.items():
        out[g] = {k: {"n_stations": sum(1 for b in mem if rows[b].get("tier") == k),
                      **{f"n_scored_{line}": sum(1 for b in mem if rows[b].get("tier") == k
                                                 and rows[b][f"{line}_excluded"] is None) for line in LINES}}
                  for k in TIERS}
    return out


# ============================================================================ freeze (observations only)

class PackageFiles:
    """The sealed entry's check that a package file equals the claim receipt before it is read (Omri,
    2026-12-08, sealed event-score choice 1). ``files``: {relative path (posix) below ``package_dir``:
    sha256}, the receipt's ``package_files[<package>]`` entries (basin files and package-level files such as
    the gap-hour file). A file outside the list refuses. Each file is hashed once per process, before its
    first read; the development path has no such object (``None``) and reads as before."""

    def __init__(self, package_dir, files: Mapping[str, str]):
        self.package_dir = Path(package_dir).resolve()
        self.files = {str(k).replace("\\", "/"): str(v).lower() for k, v in files.items()}
        self._checked: set[str] = set()

    def check(self, path, what: str) -> Path:
        p = Path(path).resolve()
        try:
            rel = p.relative_to(self.package_dir).as_posix()
        except ValueError:
            raise WyRotationEventScoreError(f"{what}: {p} is not below the receipt's package {self.package_dir}")
        if rel in self._checked:
            return p
        if rel not in self.files:
            raise WyRotationEventScoreError(f"{what}: {rel} is not listed in the receipt's package files")
        _check_sha(p, self.files[rel], f"{what} (receipt)")
        self._checked.add(rel)
        return p


class _FreezeContext:
    """Per-cycle sealing, history mask and grid; built once per worker. Also holds the admitted basins:
    the only basins whose package record this step reads. In development they are the development basin
    population of the split contract; the freeze passes the population it verified, so a worker uses the
    same list without reading it again; without it, the population is verified here.

    A sealed slot (``slot_cycles``; built only by ``sealed_event_scores`` after ``verify_scope_for_scoring``
    has passed, whose scoring record is ``scoring_record``) gives, per cycle, the opening-mode sealing read
    from the slot's run folder, its identity (what the frozen record stores) and the slot's water year; the
    admitted basins are then the sealing's test population, and ``package_files`` checks every package
    file and the gap file against the claim receipt before it is read. The history mask, the year-start
    rule and the gap rule are computed from these exactly as in development (build plan, section 3.1)."""

    def __init__(self, project_root, contract_path, data_dir,
                 year_start_hours_are_gap: bool = YEAR_START_HOURS_ARE_GAP,
                 admitted_basins: Optional[Sequence[str]] = None, *,
                 slot_cycles: Optional[Mapping[int, Mapping[str, Any]]] = None,
                 package_files: Optional[PackageFiles] = None,
                 scoring_record: Optional[Mapping[str, Any]] = None):
        self.root = Path(project_root)
        self.data_dir = Path(data_dir)
        self.slot = slot_cycles is not None
        if self.slot:
            if not scoring_record or not scoring_record.get("receipt_sha256"):
                raise WyRotationEventScoreError("a sealed slot is read only after verify_scope_for_scoring has "
                                                "written its scoring record; none was given")
            if admitted_basins is None or package_files is None:
                raise WyRotationEventScoreError("a sealed slot needs its admitted basins and the receipt's "
                                                "package files")
        elif package_files is not None:
            raise WyRotationEventScoreError("package files are checked against a receipt only in a sealed slot")
        if admitted_basins is None:
            admitted_basins = wy.verify_basin_population(wy.load_split_contract(contract_path), self.root)
        self.admitted_basins = frozenset(str(b) for b in admitted_basins)
        self.package_files = package_files
        self.year_start_hours_are_gap = bool(year_start_hours_are_gap)
        if package_files is not None:
            package_files.check(self.data_dir / sc.GAP_TIMESTAMPS_RELATIVE, "gap-hour file")
        gaps, self.gap_sha256 = sc.load_package_gap_timestamps(self.data_dir)
        self.cycles = {}
        if self.slot:
            if sorted(int(k) for k in slot_cycles) != [int(r.cycle) for r in wy.ROTATION_TABLE_V001]:
                raise WyRotationEventScoreError(f"a sealed slot needs every cycle; got {sorted(slot_cycles)}")
            items = [(int(k), v["sealing"], v["identity"], int(v["water_year"]))
                     for k, v in sorted(slot_cycles.items())]
        else:
            items = []
            for row in wy.ROTATION_TABLE_V001:
                k = int(row.cycle)
                sealing = nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(contract_path),
                                                      nre.ROTATION_CYCLE_CONFIG_KEY: k}, project_root=self.root)
                info = wa.check_assessment_sealing(sealing, cycle=k, project_root=self.root)
                items.append((k, sealing, info, int(info["assessment_wy"])))
        for k, sealing, info, water_year in items:
            history = sc.history_valid_mask(sealing, gaps, seq_length=SEQ_LENGTH, period=PERIOD)
            first, n = water_year_grid(water_year)
            ys_end, ys_rec = year_start_end_from_history(history, first, n, sealing.lead_hours)
            self.cycles[k] = {"sealing": sealing, "info": info, "history": history, "grid_first": first,
                              "n_hours": n, "year_start_end": ys_end, "year_start": ys_rec,
                              "water_year": water_year}


_CTX: dict[str, Any] = {}


def _init_worker(project_root, contract_path, data_dir, thresholds_rows,
                 year_start_hours_are_gap=YEAR_START_HOURS_ARE_GAP, admitted_basins=None, slot_kwargs=None):
    _CTX["ctx"] = _FreezeContext(project_root, contract_path, data_dir, year_start_hours_are_gap,
                                 admitted_basins, **(slot_kwargs or {}))
    _CTX["rows"] = thresholds_rows


def _check_development_basin(ctx: _FreezeContext, basin: str) -> None:
    """Refuse a basin outside the development population before its package record is read (review of
    e24837b, S1). The shared area function reads any NetCDF it is given; a held-out basin's record (its
    training years included) may be read only after the sealed-set check. The sealed entry
    (``sealed_event_scores``) admits a sealed slot's test population into ``ctx.admitted_basins`` only after
    ``verify_scope_for_scoring`` has passed for the claimed set (build plan, section 3.2); in development the
    admitted basins are the development population and the refusal below keeps its development wording."""
    if str(basin) not in ctx.admitted_basins:
        raise WyRotationEventScoreError(
            f"basin {basin} is not in the development population of the split contract; a held-out basin's "
            "record is read only after the sealed-set check, which this step does not run")


def _derive_area(ctx: _FreezeContext, basin: str, sealing) -> tuple[Optional[float], Optional[str]]:
    """The one rotation-run area (Omri, 2026-12-07, "Pre-2026 record"): :func:`nh_raw_space_evaluation.
    rotation_basin_area`, shared with the hour-based scorer, on the basin's package ``.nc`` file (the
    hour-based scorer's lookup) and the cycle's sealing. Returns (area, None) or (None, reason) for an
    area-excluded basin; refuses a basin outside the development population."""
    _check_development_basin(ctx, basin)
    nc = basin_netcdf_path(ctx.data_dir, basin)
    if ctx.package_files is not None:
        ctx.package_files.check(nc, f"basin {basin} package file")
    result, reason = nre.rotation_basin_area(
        nc, basin_id=basin, target_variable=sc.TARGET, sealing=sealing,
        min_samples=DEFAULT_MIN_AREA_SAMPLES, max_relative_mad=DEFAULT_MAX_RELATIVE_MAD)
    if reason is not None:
        return None, reason
    return float(result.area_km2), None


def freeze_basin(basin: str, ctx: Optional[_FreezeContext] = None,
                 thresholds_rows: Optional[Mapping] = None) -> dict[int, dict[str, Any]]:
    """Observed events of one basin in every cycle (observations only)."""
    ctx = ctx or _CTX["ctx"]
    _check_development_basin(ctx, basin)   # before any package file is looked up (S1)
    trow = (thresholds_rows or _CTX["rows"])[basin]
    path = rot.package_series_path(ctx.data_dir, basin)
    if path is None:
        raise WyRotationEventScoreError(f"basin {basin}: no package NetCDF in {ctx.data_dir / 'time_series'}")
    if ctx.package_files is not None:
        ctx.package_files.check(path, f"basin {basin} package file")
    out = {}
    for k, c in ctx.cycles.items():
        sealing = c["sealing"]
        dates, values = rot.read_admissible_period_targets(path, sealing=sealing, target=sc.TARGET, period=PERIOD)
        finite = np.isfinite(values)
        if not finite.any():
            out[k] = {"status": STATUS_NO_FINITE_TARGET}
            continue
        area, reason = _derive_area(ctx, basin, sealing)
        if area is None:
            out[k] = {"status": STATUS_AREA_EXCLUDED, "area_reason": reason}
            continue
        adm_dates, obs, idx, grid = _package_obs(path, sealing, c["history"], area, c["grid_first"], c["n_hours"],
                                                 read=(dates, values))
        if np.isfinite(grid[:c["year_start_end"]]).any():
            raise WyRotationEventScoreError(
                f"basin {basin}, cycle {k}: an admitted hour lies before the year-start end "
                f"(index {c['year_start_end']}); the year start must be one unbroken empty stretch")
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
            ys = year_start_drop_flags(grid, events, touch, c["year_start_end"])
            entry["lines"][line] = {"T_m3s": t, "events": _events_json(events), "gap_touch": touch,
                                    "n_kept": int(len(touch) - sum(touch)), "n_dropped": int(sum(touch)),
                                    "n_dropped_year_start": int(sum(ys))}
        out[k] = entry
    return out


def observed_counts(per_cycle: Mapping[int, Mapping[str, Mapping]], groups: Mapping[str, set],
                    water_years: Optional[Mapping[int, int]] = None) -> list[dict]:
    """Counts per (line, group, cycle): basins scored on the line, kept events, gap-dropped events and, of
    those, the events the year-start gaps alone removed. ``water_years``: {cycle: water year} of a sealed
    slot; by default the cycle's assessment year."""
    rows = []
    for line in LINES:
        for gname, members in groups.items():
            for k in sorted(per_cycle):
                n_b = n_ev = n_dr = n_ys = 0
                for b in sorted(members):
                    e = per_cycle[k].get(b)
                    if not e or e["status"] != STATUS_SCORED or e["lines"].get(line) is None:
                        continue
                    n_b += 1
                    n_ev += int(e["lines"][line]["n_kept"])
                    n_dr += int(e["lines"][line]["n_dropped"])
                    n_ys += int(e["lines"][line]["n_dropped_year_start"])
                wy_k = wa.assessment_wy(k) if water_years is None else water_years[k]
                rows.append({"line": line, "group": gname, "cycle": int(k),
                             "water_year": int(wy_k), "n_basins": n_b, "n_events": n_ev,
                             "n_dropped_gap": n_dr, "n_dropped_year_start": n_ys,
                             "below_min_events": bool(n_ev < MIN_EVENTS_PER_CELL)})
    return rows


def _counts_csv_bytes(rows: Sequence[Mapping]) -> bytes:
    cols = ("line", "group", "cycle", "water_year", "n_basins", "n_events", "n_dropped_gap", "n_dropped_year_start",
            "below_min_events")
    lines = [",".join(cols)] + [",".join(str(r[c]) for c in cols) for r in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _thresholds_csv_bytes(rows: Mapping[str, Mapping]) -> bytes:
    cols = ["STAID", "region", "HUC02", "snow", "frac_snow", "DRAIN_SQKM", "n_usable", "floor_m3s",
            "tier", "q_source", "flag_record_below_q2"]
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
           basin_meta, basin_meta_sha256: str, out_dir, slope_path, slope_sha256: str,
           slope_column: str = DEFAULT_SLOPE_COLUMN, flashiness_path=None, flashiness_sha256: Optional[str] = None,
           flashiness_column: str = DEFAULT_FLASHINESS_COLUMN, selection_policy=None, workers: int = 1,
           year_start_hours_are_gap: bool = YEAR_START_HOURS_ARE_GAP,
           accept_lift_share: Optional[float] = None,
           slot: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Write the frozen threshold table, observed event lists, counts and basin attributes, then the
    manifest (last). The slope file is required and pinned; the flashiness file is optional (it comes later
    from the threshold session's observation-only step) but refuses unless pinned. ``accept_lift_share``: the
    explicit acceptance of a final table's q2-lifted share above 3 % (Q4), recorded in the manifest.

    ``slot``: a sealed slot's inputs, built only by ``sealed_event_scores.freeze_slot`` after
    ``verify_scope_for_scoring`` (build plan, section 3): ``population`` (the sealing's test population),
    ``cycles`` ({cycle: {sealing, identity, water_year}}), ``package_files`` (:class:`PackageFiles`),
    ``scoring_record``, ``attribute_bin_edges`` ({attribute: edges} fixed elsewhere, at least the area edges
    of the development freeze, choice 5; an attribute not given gets edges from its own basins) and
    ``record`` (written as the manifest's ``slot`` entry). Without it, the development path runs unchanged."""
    from .compact_selection import build_macro_region_map, load_selection_policy

    if slot is not None:
        if "area" not in (slot.get("attribute_bin_edges") or {}):
            raise WyRotationEventScoreError("a sealed slot takes its area-bin edges from the development freeze "
                                            "(choice 5); none were given")
        if not slot.get("population"):
            raise WyRotationEventScoreError("a sealed slot needs its admitted population")
    if (flashiness_path is None) != (flashiness_sha256 is None):
        raise WyRotationEventScoreError("the flashiness file and its sha256 go together: give both or neither")
    if not slope_sha256:
        raise WyRotationEventScoreError("the slope file needs its sha256")
    root = Path(project_root).resolve()
    out = Path(out_dir).resolve()
    if root not in out.parents:
        raise WyRotationEventScoreError(f"out_dir {out} is not below the project root {root}")
    if (out / FROZEN_MANIFEST).exists():
        raise WyRotationEventScoreError(f"{out / FROZEN_MANIFEST} exists; the frozen lists are written once")
    contract = wy.load_split_contract(contract_path)
    if slot is None:
        population = [str(b) for b in wy.verify_basin_population(contract, root)]
    else:
        population = sorted(str(b) for b in slot["population"])
        if len(set(population)) != len(population):
            raise WyRotationEventScoreError("the sealed slot's population lists a basin twice")
    policy_path = Path(selection_policy) if selection_policy else root / DEFAULT_SELECTION_POLICY
    region_map = build_macro_region_map(load_selection_policy(policy_path))
    thr = load_thresholds(thresholds_path, expected_sha256=thresholds_sha256, floor_mm_h=floor_mm_h,
                          basin_meta=basin_meta, basin_meta_sha256=basin_meta_sha256, population=population,
                          region_map=region_map, accept_lift_share=accept_lift_share)
    regions = region_names(region_map, thr["rows"])
    groups = group_members(thr["rows"], regions)
    tier_counts = group_tier_counts(thr["rows"], groups)
    attr_values = {"area": {b: float(thr["rows"][b]["DRAIN_SQKM"]) for b in population},
                   "slope": load_attribute(slope_path, expected_sha256=slope_sha256, column=slope_column,
                                           population=population, label="slope")}
    attr_values["flashiness"] = (load_attribute(flashiness_path, expected_sha256=flashiness_sha256,
                                                column=flashiness_column, population=population,
                                                label="flashiness")
                                 if flashiness_path is not None else None)
    attr_edges = {a: (attribute_bin_edges(v) if v is not None else None) for a, v in attr_values.items()}
    if slot is not None:
        for a, e in slot["attribute_bin_edges"].items():
            if a not in attr_edges:
                raise WyRotationEventScoreError(f"unknown attribute {a!r} in the slot's bin edges")
            attr_edges[a] = None if (e is None or attr_values[a] is None) else [float(x) for x in e]
    attr_table = {b: {"STAID": b} for b in population}
    for a, vals in attr_values.items():
        for b in population:
            v = None if vals is None else vals[b]
            attr_table[b][a] = v
            attr_table[b][f"{a}_bin"] = attribute_bin(v, attr_edges[a])
    attr_missing = {a: (None if v is None else sum(1 for x in v.values() if x is None)) for a, v in attr_values.items()}

    basins = sorted(population)
    # also checks every cycle's sealing up front
    slot_kwargs = (None if slot is None else
                   {"slot_cycles": slot["cycles"], "package_files": slot["package_files"],
                    "scoring_record": slot["scoring_record"]})
    ctx = _FreezeContext(root, contract_path, data_dir, year_start_hours_are_gap, population, **(slot_kwargs or {}))
    if workers and workers > 1:
        from multiprocessing import Pool

        with Pool(int(workers), initializer=_init_worker,
                  initargs=(root, str(contract_path), str(data_dir), thr["rows"],
                            bool(year_start_hours_are_gap), list(population), slot_kwargs)) as pool:
            results = pool.map(freeze_basin, basins, chunksize=8)
    else:
        results = [freeze_basin(b, ctx, thr["rows"]) for b in basins]
    per_cycle: dict[int, dict[str, Any]] = {k: {} for k in ctx.cycles}
    for b, res in zip(basins, results):
        for k, entry in res.items():
            per_cycle[k][b] = entry

    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    # the 15-year exclusion is this module's only for the older by-site table; the final table sets tiers
    min_usable = MIN_USABLE_YEARS if thr["format"] == THRESHOLD_FORMAT_BY_SITE else None
    thr_record = {"schema": "flashnh_wy_rotation_event_thresholds", "schema_version": SCHEMA_VERSION,
                  "event_scores_version": EVENT_SCORES_VERSION, "floor_mm_h": thr["floor_mm_h"],
                  "threshold_format": thr["format"], "table_floor_mm_h": thr["table_floor_mm_h"],
                  "floor_applied_by": thr["floor_applied_by"],
                  "min_usable_years": min_usable, "snow_fraction_min": SNOW_FRACTION_MIN,
                  "lift_check": thr["lift_check"], "group_tier_counts": tier_counts,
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
        record = {"schema": "flashnh_wy_rotation_observed_events", "schema_version": SCHEMA_VERSION,
                  "event_scores_version": EVENT_SCORES_VERSION, "cycle": int(k),
                  "water_year": int(c["water_year"]), "period": PERIOD, "sealing": c["info"],
                  "grid_first_utc": str(np.datetime_as_string(c["grid_first"], unit="s")),
                  "n_grid_hours": c["n_hours"], "lead_hours": int(c["sealing"].lead_hours),
                  "year_start_end_h": int(c["year_start_end"]), "year_start": c["year_start"],
                  "seq_length": SEQ_LENGTH, "history_mask": c["history"].info,
                  "no_finite_target": sorted(b for b, s in status.items() if s == STATUS_NO_FINITE_TARGET),
                  "area_excluded": sorted(b for b, s in status.items() if s == STATUS_AREA_EXCLUDED),
                  "basins": per_cycle[k]}
        outputs[name] = sc._write_new(out / name, record)
    counts = observed_counts(per_cycle, groups,
                             None if slot is None else {k: c["water_year"] for k, c in ctx.cycles.items()})
    outputs[FROZEN_COUNTS_CSV] = sc._write_bytes_once(out / FROZEN_COUNTS_CSV, _counts_csv_bytes(counts))
    outputs[FROZEN_ATTRIBUTES_CSV] = sc._write_bytes_once(out / FROZEN_ATTRIBUTES_CSV, _attributes_csv_bytes(attr_table))
    small = [{k: r[k] for k in ("line", "group", "cycle", "n_events")} for r in counts if r["below_min_events"]]
    manifest = {
        "schema": "flashnh_wy_rotation_event_freeze_manifest", "schema_version": SCHEMA_VERSION,
        "event_scores_version": EVENT_SCORES_VERSION, "module_sha256": _own_sha256(),
        "shared_files_sha256": shared_files_sha256(),
        "repo_commit": _repo_commit(root), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "inputs": {"thresholds": {"path": str(thresholds_path), "sha256": thresholds_sha256.lower()},
                   "basin_meta": {"path": str(basin_meta), "sha256": basin_meta_sha256.lower()},
                   "selection_policy": {"path": str(policy_path), "sha256": sc.sha256_file(policy_path)},
                   "split_contract": {"path": str(contract_path), "contract_id": contract.get("contract_id"),
                                      "checksum_sha256": contract["checksum_sha256"]},
                   "data_dir": str(Path(data_dir).resolve()), "gap_timestamps_sha256": ctx.gap_sha256,
                   "slope": {"path": str(slope_path), "sha256": slope_sha256.lower(), "column": slope_column},
                   "flashiness": (None if flashiness_path is None else
                                  {"path": str(flashiness_path), "sha256": flashiness_sha256.lower(),
                                   "column": flashiness_column})},
        "population": {"n_basins": len(population), "sha256": wa.population_sha256(population)},
        "constants": {"floor_mm_h": thr["floor_mm_h"], "merge_gap_h": MERGE_GAP_H, "match_tau_h": MATCH_TAU_H,
                      "min_duration_h": MIN_DURATION_H, "gap_run_min_h": GAP_RUN_MIN_H,
                      "gap_touch_h": GAP_TOUCH_H, "year_start_hours_are_gap": bool(year_start_hours_are_gap),
                      "obs_grid_rtol": OBS_GRID_RTOL, "obs_grid_atol_mm_h": OBS_GRID_ATOL_MM_H,
                      "match_before_gap_drop": True,
                      "min_events_per_cell": MIN_EVENTS_PER_CELL,
                      "min_usable_years": min_usable, "snow_fraction_min": SNOW_FRACTION_MIN,
                      "threshold_format": thr["format"], "table_floor_mm_h": thr["table_floor_mm_h"],
                      "lift_share_limit": LIFT_SHARE_LIMIT if thr["lift_check"] is not None else None,
                      "seq_length": SEQ_LENGTH, "target": sc.TARGET, "period": PERIOD, "lines": list(LINES),
                      "min_hits_timing": MIN_HITS_TIMING, "min_hits_basin_attribute": MIN_HITS_BASIN_ATTRIBUTE,
                      "min_hits_basin_attribute_cycle": MIN_HITS_BASIN_ATTRIBUTE_CYCLE,
                      "min_basins_attribute": MIN_BASINS_ATTRIBUTE,
                      "attribute_bin_quantiles": list(ATTRIBUTE_BIN_QUANTILES),
                      "attribute_bin_edges": attr_edges, "official_attributes": list(OFFICIAL_ATTRIBUTES),
                      "area_source": "basin_meta DRAIN_SQKM (km2)"},
        "attribute_n_missing": attr_missing,
        "regions": regions, "status_counts_per_cycle": status_counts, "threshold_counts": thr["counts"],
        "lift_check": thr["lift_check"], "group_tier_counts": tier_counts,
        "year_start": {str(k): ctx.cycles[k]["year_start"] for k in sorted(ctx.cycles)},
        "small_cells": small, "n_small_cells": len(small), "n_cells": len(counts),
        "outputs": outputs,
    }
    if slot is not None:
        manifest["slot"] = {**dict(slot.get("record") or {}),
                            "water_years": {str(k): int(c["water_year"]) for k, c in sorted(ctx.cycles.items())}}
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
                        grid_first: np.datetime64, n_hours: int, lead: int, year_start_gap: bool,
                        package_files: Optional[PackageFiles] = None):
    """Re-read the package observations of one frozen basin-cycle as the freeze did and check that they
    give exactly the frozen fingerprint, admitted hours, gap runs and observed events (the frozen events
    stay authoritative). Returns (grid, gap runs, admitted observations). In a sealed slot the package file
    is checked against the claim receipt before it is read (``package_files``)."""
    path = rot.package_series_path(package_root, b)
    if path is None:
        raise WyRotationEventScoreError(f"basin {b}: no package NetCDF in {package_root / 'time_series'}")
    if package_files is not None:
        package_files.check(path, f"basin {b} package file")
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
                expected_floor_mm_h: Optional[float] = None,
                slot: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Event scores of every stage-C evaluation of one cycle; written once.

    ``assessment_scores_sha256`` pins the stage-C score file (the canonical evidence set); it is checked
    before anything is read. ``expected_floor_mm_h``, if given, must equal the frozen floor.

    ``slot``: a sealed slot's inputs, built only by ``sealed_event_scores.score_slot`` after
    ``verify_scope_for_scoring`` and the outputs-manifest checks (build plan, section 3.6):
    ``assessment_scores`` is then the opening's hour-based score file of the slot and cycle; ``slot`` gives
    ``water_year``, ``run_dirs`` ({run_id: the finalised run folder}; the hour-based summary has no run
    receipts), ``sealing_identity`` (the hour scorer's identity of an opening-mode sealing, which the
    frozen record stores), ``series_reader`` (the reader of the result files, in place of
    :func:`wy_rotation_scoring.sealed_period_series`; interface point A), ``package_files``
    (:class:`PackageFiles`; the gap file and every basin file the reader is asked for, the ``.nc`` and the
    package series file, are checked against the receipt before the reader is called; a reader settled at
    interface point A that opens other package files needs them added here) and ``record`` (written as the score file's ``slot`` entry). Without it, the
    development path runs unchanged."""
    root = Path(project_root or _PROJECT_ROOT)
    cycle = int(cycle)
    awy = wa.assessment_wy(cycle) if slot is None else int(slot["water_year"])
    stagec_sha = _check_sha(Path(assessment_scores), assessment_scores_sha256, "stage-C score file")
    frozen = load_frozen(frozen_dir, frozen_manifest_sha256)
    m = frozen["manifest"]
    if (slot is None) != ("slot" not in m) or (slot is not None and m["slot"].get("slot") != slot["record"].get("slot")):
        raise WyRotationEventScoreError("the frozen manifest and the score step disagree on the sealed slot "
                                        f"({m.get('slot', {}).get('slot')!r} frozen)")
    shared_sha = check_code_matches_freeze(m, "the scores")   # before any result file is read (re-review O2)
    if expected_floor_mm_h is not None and float(expected_floor_mm_h) != float(m["constants"]["floor_mm_h"]):
        raise WyRotationEventScoreError(f"the frozen floor is {m['constants']['floor_mm_h']} mm/h, not the "
                                        f"expected {expected_floor_mm_h}")
    year_start_gap = bool(m["constants"].get("year_start_hours_are_gap", YEAR_START_HOURS_ARE_GAP))
    gate = small_cell_gate(frozen, small_cells_ack)
    fz = _frozen_cycle(frozen, cycle)
    if slot is not None and int(fz["water_year"]) != awy:
        raise WyRotationEventScoreError(f"the frozen cycle {cycle} is water year {fz['water_year']}, not {awy}")
    summary, _rows = wa._load_assessment(Path(assessment_scores))
    if sc.sha256_file(assessment_scores) != stagec_sha:
        raise WyRotationEventScoreError(f"{assessment_scores} changed while it was read")
    if int(summary["cycle"]) != cycle or int(summary["water_year"]) != awy:
        raise WyRotationEventScoreError(f"{assessment_scores} is cycle {summary['cycle']}, not {cycle}")
    if slot is not None and summary.get("slot") != slot["record"].get("slot"):
        raise WyRotationEventScoreError(f"{assessment_scores} is slot {summary.get('slot')!r}, not "
                                        f"{slot['record'].get('slot')!r}")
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
    package_files = None if slot is None else slot["package_files"]
    reader = sc.sealed_period_series if slot is None else slot["series_reader"]
    for run_id, epoch in evaluations:
        if slot is None:
            nh_run_dir = Path(summary["run_receipts"][run_id]["nh_run_dir"])
        else:
            if run_id not in slot["run_dirs"]:
                raise WyRotationEventScoreError(f"no run folder given for run {run_id}")
            nh_run_dir = Path(slot["run_dirs"][run_id])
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
        if package_files is not None:
            package_files.check(Path(str(package_root)) / sc.GAP_TIMESTAMPS_RELATIVE, "gap-hour file")
        if sc.sha256_file(Path(str(package_root)) / sc.GAP_TIMESTAMPS_RELATIVE) != m["inputs"]["gap_timestamps_sha256"]:
            raise WyRotationEventScoreError("the package gap file differs from the frozen one")
        sealing = nre.read_run_rotation_sealing(nh_run_dir, project_root=root)
        if slot is None:
            info = wa.check_assessment_sealing(sealing, cycle=cycle, project_root=root)
        else:
            info = slot["sealing_identity"](sealing)
        if info != fz["sealing"]:
            raise WyRotationEventScoreError(f"{nh_run_dir}: sealing differs from the frozen cycle-{cycle} sealing")
        if history is None:
            gap_ts, _gsha = sc.load_package_gap_timestamps(Path(str(package_root)))
            history = sc.history_valid_mask(sealing, gap_ts, seq_length=SEQ_LENGTH, period=PERIOD)
            if history.info != fz["history_mask"]:
                raise WyRotationEventScoreError("the history mask rebuilt from the package differs from the frozen")
        if package_files is not None:
            # every basin file the reader can open (the hour scorer's .nc lookup, from which it derives the area,
            # and the package series file) equals the claim receipt before the reader runs (review 2026-12-13,
            # finding 1); each file is hashed once per process, so later evaluations only look it up
            for b in expected:
                package_files.check(basin_netcdf_path(Path(str(package_root)), b), f"basin {b} package file")
                series_path = rot.package_series_path(Path(str(package_root)), b)
                if series_path is not None:
                    package_files.check(series_path, f"basin {b} package file")
        got = reader(run_dir=nh_run_dir, period=PERIOD, epoch=epoch, package_root=package_root,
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
        max_abs_mm_h = 0.0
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
                                                   n_hours, lead, year_start_gap, package_files)
            pkg_grid, gaps, pkg_obs = pkg_cache[b]
            sobs = np.asarray(s.obs_m3s, dtype=np.float64)
            atol_m3s = float(runoff_mm_per_h_to_discharge_m3s(OBS_GRID_ATOL_MM_H, f["area_km2"]))
            if not np.isclose(sobs, pkg_obs, rtol=OBS_GRID_RTOL, atol=atol_m3s).all():
                raise WyRotationEventScoreError(f"basin {b}: observations in the result file differ from the "
                                                f"package beyond a relative {OBS_GRID_RTOL:g} plus "
                                                f"{OBS_GRID_ATOL_MM_H:g} mm/h")
            if sobs.size:
                max_abs_mm_h = max(max_abs_mm_h, float(discharge_m3s_to_runoff_mm_per_h(
                    np.max(np.abs(sobs - pkg_obs)), f["area_km2"])))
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
                                          "max_obs_rel_diff": max_rel, "max_obs_abs_diff_mm_h": max_abs_mm_h,
                                          "per_basin": per_basin}
    record = {
        "schema": "flashnh_wy_rotation_event_scores", "schema_version": SCHEMA_VERSION,
        "event_scores_version": EVENT_SCORES_VERSION, "module_sha256": _own_sha256(),
        "shared_files_sha256": shared_sha,
        "repo_commit": _repo_commit(root), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cycle": cycle, "water_year": awy, "period": PERIOD,
        "frozen_manifest_sha256": frozen["manifest_sha256"], "small_cell_gate": gate,
        "assessment_scores": {"path": str(assessment_scores), "sha256": stagec_sha},
        "obs_grid_rtol": OBS_GRID_RTOL, "obs_grid_atol_mm_h": OBS_GRID_ATOL_MM_H, "hit_fields": list(HIT_FIELDS),
        "population_sha256": summary["population_sha256"],
        "roles": {role: {"run_id": i["run_id"], "epoch": int(i["epoch"]), "evaluation": f"{i['run_id']}:{int(i['epoch'])}"}
                  for role, i in sorted(summary["roles"].items())},
        "evaluations": evals_out,
    }
    if slot is not None:
        record["slot"] = dict(slot["record"])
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


def timing_summary(hits: np.ndarray, misses: np.ndarray, counts_only_reason: Optional[str] = None) -> dict[str, Any]:
    """Per-model timing of one cell. ``hits``: rows (cycle index, basin pos, peak lag, crossing lag, slack,
    flat top, multi pulse); ``misses``: rows (cycle index, basin pos, near offset or NaN). With a
    ``counts_only_reason`` (a small cell), only the counts are reported."""
    n = int(hits.shape[0])
    off = misses[:, 2] if misses.size else np.empty(0)
    near = off[np.isfinite(off) & (np.abs(off) <= NEAR_MISS_WINDOW_H)]
    show = n > 0 and counts_only_reason is None
    return {"n_hits": n, "counts_only": counts_only_reason is not None, "counts_only_reason": counts_only_reason,
            "peak_lag_h": _lag_summary(hits[:, 2] if show else np.empty(0)),
            "crossing_lag_h": _lag_summary(hits[:, 3] if show else np.empty(0)),
            "share_near_bound": float(np.mean(hits[:, 4] <= NEAR_BOUND_SLACK_H)) if show else None,
            "share_obs_flat_top": float(np.mean(hits[:, 5])) if show else None,
            "share_obs_multi_pulse": float(np.mean(hits[:, 6])) if show else None,
            "n_misses": int(off.size), "n_near_miss_late": int(np.sum(near > 0)),
            "n_near_miss_early": int(np.sum(near < 0))}


def timing_counts_only_reason(n_hits: int, n_per_cycle: Optional[Sequence[int]] = None,
                              cycles: Optional[Sequence[int]] = None, what: str = "hits") -> Optional[str]:
    """The timing small-cell rule (Omri, 2026-12-06; the CSI rule on hits): a cell under
    :data:`MIN_HITS_TIMING` hits reports counts only; a pooled cell also when any cycle is under it."""
    if n_hits < MIN_HITS_TIMING:
        return f"fewer than {MIN_HITS_TIMING} {what}"
    if n_per_cycle is not None:
        small = [int(c) for c, n in zip(cycles, n_per_cycle) if n < MIN_HITS_TIMING]
        if small:
            return f"cycle(s) {small} hold fewer than {MIN_HITS_TIMING} {what}"
    return None


def weighted_median_bootstrap(values, pos, weights: np.ndarray) -> np.ndarray:
    """Per resample, the median of the expanded sample in which item i appears ``weights[r, pos[i]]`` times
    (a drawn basin brings all its items): the mean of the lower and upper middle values, the np.median
    convention. NaN for a resample that draws none of the items' basins."""
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    v = v[order]
    p = np.asarray(pos, dtype=np.int64)[order]
    out = np.full(weights.shape[0], np.nan)
    if v.size == 0:
        return out
    for r in range(weights.shape[0]):
        cs = np.cumsum(weights[r, p])
        total = int(cs[-1])
        if total == 0:
            continue
        lo = v[np.searchsorted(cs, (total - 1) // 2, side="right")]
        hi = v[np.searchsorted(cs, total // 2, side="right")]
        out[r] = 0.5 * (lo + hi)
    return out


def _interval(x: np.ndarray) -> dict[str, Any]:
    ok = x[np.isfinite(x)]
    return {"interval": [float(np.percentile(ok, q)) for q in wa.BOOT_PERCENTILES] if ok.size else None,
            "n_undefined": int(x.size - ok.size)}


def _paired_stats(d_abs: np.ndarray, d_sgn: np.ndarray, show: bool) -> dict[str, Any]:
    return {"median_abs_difference": float(np.median(d_abs)) if show else None,
            "median_signed_difference": float(np.median(d_sgn)) if show else None,
            "n_candidate_closer": int(np.sum(d_abs < 0)), "n_same": int(np.sum(d_abs == 0)),
            "n_candidate_further": int(np.sum(d_abs > 0))}


def paired_timing_comparison(ref_hits, cand_hits, *, cycles: Sequence[int], mask, weights: np.ndarray,
                             water_years: Optional[Mapping[int, int]] = None) -> dict:
    """Timing of a candidate model against a reference model on their common hits (Omri, 2026-12-06, timing
    addendum item 4). Generic: any two models scored against the same frozen manifest. ``ref_hits`` /
    ``cand_hits``: rows (cycle index, basin pos, frozen observed event number, peak lag, crossing lag); a
    common hit is an observed event both hit. Per common hit, the difference in absolute lag
    |candidate| - |reference| (negative = the candidate is closer to the observed timing) and the signed
    difference candidate - reference. Per cycle and pooled: the medians and the closer / same / further
    counts; counts only under :data:`MIN_HITS_TIMING` common hits (pooled: also when any cycle is under it).
    Pooled, for the peak lag and the crossing lag alike (Omri, 2026-12-06, review finding F3; timing addendum
    4B "the crossing lag gets the same treatment"): the basin bootstrap (same weights as the CSI interval) of
    the absolute and the signed median difference, and k-of-5 of the absolute difference (sign agreement with
    the pooled value, and cycles with the candidate closer). Keys: ``k5_peak_abs`` / ``bootstrap_peak`` and
    ``k5_crossing_abs`` / ``bootstrap_crossing``."""
    m = np.asarray(mask, dtype=bool)
    ref = {(int(r[0]), int(r[1]), int(r[2])): (float(r[3]), float(r[4])) for r in ref_hits if m[int(r[1])]}
    cand = {(int(r[0]), int(r[1]), int(r[2])): (float(r[3]), float(r[4])) for r in cand_hits if m[int(r[1])]}
    keys = sorted(set(ref) & set(cand))
    a = np.array([(k[0], k[1], cand[k][0], ref[k][0], cand[k][1], ref[k][1]) for k in keys],
                 dtype=np.float64).reshape(-1, 6)
    ci, pos = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64)
    pk_abs, pk_sgn = np.abs(a[:, 2]) - np.abs(a[:, 3]), a[:, 2] - a[:, 3]
    cr_abs, cr_sgn = np.abs(a[:, 4]) - np.abs(a[:, 5]), a[:, 4] - a[:, 5]

    def n_in(d, i):
        return sum(1 for k in d if k[0] == i)

    def cell(sel, reason, n_ref, n_cand):
        show = reason is None
        return {"n_common_hits": int(sel.sum()), "n_ref_hits": int(n_ref), "n_cand_hits": int(n_cand),
                "counts_only": not show, "counts_only_reason": reason,
                "peak_lag_h": _paired_stats(pk_abs[sel], pk_sgn[sel], show),
                "crossing_lag_h": _paired_stats(cr_abs[sel], cr_sgn[sel], show)}

    per_cycle = {}
    n_cyc = []
    for i, c in enumerate(cycles):
        sel = ci == i
        n_cyc.append(int(sel.sum()))
        per_cycle[str(c)] = {"water_year": int(wa.assessment_wy(c) if water_years is None else water_years[c]),
                             **cell(sel, timing_counts_only_reason(int(sel.sum()), what="common hits"),
                                    n_in(ref, i), n_in(cand, i))}
    reason = timing_counts_only_reason(len(keys), n_cyc, cycles, what="common hits")
    pooled = cell(np.ones(len(keys), dtype=bool), reason, len(ref), len(cand))

    def k5_of(lag):
        pd_ = pooled[lag]["median_abs_difference"]
        ds = [v[lag]["median_abs_difference"] for v in per_cycle.values() if v[lag]["median_abs_difference"] is not None]
        return {"k_sign_agrees_with_pooled": None if pd_ is None else int(sum(np.sign(d) == np.sign(pd_) for d in ds)),
                "k_candidate_closer": None if pd_ is None else int(sum(d < 0 for d in ds)),
                "n_cycles_with_value": len(ds)}

    def boot_of(d_abs, d_sgn):
        if reason is not None:
            return None
        return {"median_abs_difference": _interval(weighted_median_bootstrap(d_abs, pos, weights)),
                "median_signed_difference": _interval(weighted_median_bootstrap(d_sgn, pos, weights))}

    return {"pooled": pooled, "per_cycle": per_cycle,
            "k5_peak_abs": k5_of("peak_lag_h"), "bootstrap_peak": boot_of(pk_abs, pk_sgn),
            "k5_crossing_abs": k5_of("crossing_lag_h"), "bootstrap_crossing": boot_of(cr_abs, cr_sgn)}


def basin_median_lags(rows: np.ndarray, n_basins: int, min_hits: int) -> tuple[np.ndarray, np.ndarray]:
    """Per population basin: the number of hits and the median of their peak lags (NaN under ``min_hits``).
    ``rows``: (basin pos, peak lag)."""
    n = np.zeros(n_basins, dtype=np.int64)
    med = np.full(n_basins, np.nan)
    if rows.size == 0:
        return n, med
    p = rows[:, 0].astype(np.int64)
    order = np.argsort(p, kind="stable")
    p, v = p[order], rows[order, 1]
    starts = np.flatnonzero(np.r_[True, np.diff(p) > 0])
    ends = np.r_[starts[1:], p.size]
    for a, b in zip(starts, ends):
        n[p[a]] = b - a
        if b - a >= min_hits:
            med[p[a]] = float(np.median(v[a:b]))
    return n, med


def _weighted_spearman_inv(ix: np.ndarray, iy: np.ndarray, w: np.ndarray) -> float:
    w = np.asarray(w, dtype=np.float64)
    total = w.sum()
    if total < 2:
        return math.nan

    def ranks(inv):
        wu = np.bincount(inv, weights=w)
        r = np.cumsum(wu) - wu + (wu + 1.0) / 2.0   # average rank of each distinct value in the expanded sample
        return r[inv]
    rx, ry = ranks(ix), ranks(iy)
    mx, my = (w * rx).sum() / total, (w * ry).sum() / total
    vx, vy = (w * (rx - mx) ** 2).sum(), (w * (ry - my) ** 2).sum()
    if vx <= 0 or vy <= 0:
        return math.nan
    return float((w * (rx - mx) * (ry - my)).sum() / math.sqrt(vx * vy))


def weighted_spearman(x, y, w=None) -> float:
    """Spearman correlation of the sample in which item i appears ``w[i]`` times (average ranks for ties;
    equal to ``scipy.stats.spearmanr`` on the repeated sample). NaN when undefined."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    w = np.ones(x.size) if w is None else np.asarray(w)
    _, ix = np.unique(x, return_inverse=True)
    _, iy = np.unique(y, return_inverse=True)
    return _weighted_spearman_inv(ix.ravel(), iy.ravel(), w)


def attribute_lag_summary(rows: np.ndarray, attr: np.ndarray, bins: np.ndarray, edges: Optional[Sequence[float]], *,
                          cycles: Sequence[int], weights: np.ndarray,
                          water_years: Optional[Mapping[int, int]] = None) -> tuple[dict[str, Any], np.ndarray]:
    """Basin attribute against the per-basin median signed peak lag (national; descriptive). ``rows``:
    (cycle index, basin pos, peak lag) of one model and line; ``attr``: per population basin, NaN without a
    value; ``bins``: per basin 0-4, -1 without a value. Pooled: basins with >= MIN_HITS_BASIN_ATTRIBUTE hits
    over the cycles; Spearman with the basin bootstrap; per cycle, basins with >=
    MIN_HITS_BASIN_ATTRIBUTE_CYCLE hits in that cycle; k-of-5 over the cycles with >= MIN_BASINS_ATTRIBUTE
    basins; per bin, median and IQR of the basin medians. Cells under MIN_BASINS_ATTRIBUTE basins report
    counts only. Also returns the pooled per-basin medians (for the figure)."""
    nb = attr.size
    has = np.isfinite(attr)
    _, med = basin_median_lags(rows[:, 1:3] if rows.size else rows.reshape(0, 2), nb, MIN_HITS_BASIN_ATTRIBUTE)
    use = np.isfinite(med) & has

    def reason_for(n):
        return None if n >= MIN_BASINS_ATTRIBUTE else f"fewer than {MIN_BASINS_ATTRIBUTE} basins"
    n_use = int(use.sum())
    reason = reason_for(n_use)
    rho = boot = None
    if reason is None:
        _, ix = np.unique(attr[use], return_inverse=True)
        _, iy = np.unique(med[use], return_inverse=True)
        ix, iy = ix.ravel(), iy.ravel()
        rho = _weighted_spearman_inv(ix, iy, np.ones(n_use))
        sub = weights[:, use]
        boot = _interval(np.array([_weighted_spearman_inv(ix, iy, sub[r]) for r in range(sub.shape[0])]))
        rho = None if math.isnan(rho) else rho
    per_cycle = {}
    for i, c in enumerate(cycles):
        r_c = rows[rows[:, 0] == i] if rows.size else rows
        _, mc = basin_median_lags(r_c[:, 1:3] if r_c.size else r_c.reshape(0, 2), nb, MIN_HITS_BASIN_ATTRIBUTE_CYCLE)
        u = np.isfinite(mc) & has
        why = reason_for(int(u.sum()))
        val = None
        if why is None:
            val = weighted_spearman(attr[u], mc[u])
            val = None if math.isnan(val) else val
        per_cycle[str(c)] = {"water_year": int(wa.assessment_wy(c) if water_years is None else water_years[c]),
                             "n_basins": int(u.sum()),
                             "counts_only_reason": why, "spearman": val}
    ds = [v["spearman"] for v in per_cycle.values() if v["spearman"] is not None]
    k5 = {"k_sign_agrees_with_pooled": None if rho is None else int(sum(np.sign(d) == np.sign(rho) for d in ds)),
          "n_cycles_with_value": len(ds)}
    bin_rows = []
    n_bins = 0 if edges is None else len(edges) + 1
    for j in range(n_bins):
        sel = use & (bins == j)
        n = int(sel.sum())
        why = reason_for(n)
        q = None if why is not None else {f"q{x}": float(np.percentile(med[sel], x)) for x in (25, 50, 75)}
        bin_rows.append({"bin": j, "lower": None if j == 0 else float(edges[j - 1]),
                         "upper": None if j == n_bins - 1 else float(edges[j]), "n_basins": n,
                         "counts_only_reason": why, "median_lag_quantiles": q})
    summary = {"n_basins": n_use, "n_basins_without_value": int((np.isfinite(med) & ~has).sum()),
               "counts_only_reason": reason, "spearman": rho, "bootstrap": boot, "per_cycle": per_cycle,
               "k5": k5, "bins": bin_rows}
    return summary, med


def _attribute_figure(panels: Sequence[tuple], *, x_label: str, log_x: bool, edges: Optional[Sequence[float]]) -> bytes:
    """Two panels (reference, candidate): each basin's median peak lag against the attribute, with the bin
    medians and IQRs where a bin holds enough basins. PNG bytes without a timestamp (deterministic)."""
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import NullFormatter

    fig = Figure(figsize=(10, 4.2), dpi=120)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
    for ax, (title, x, y, bins_sum) in zip(axes, panels):
        ok = np.isfinite(x) & np.isfinite(y)
        if log_x:
            ok &= x > 0
        for e in (edges or []):
            ax.axvline(e, color="#d9d9d9", lw=0.8, zorder=0)
        ax.axhline(0.0, color="#555555", lw=0.9, zorder=1)
        ax.axhline(6.0, color="#555555", lw=0.8, ls=":", zorder=1)
        ax.scatter(x[ok], y[ok], s=7, color="#9aa0a6", alpha=0.55, linewidths=0, zorder=2, label="basin median")
        for b in bins_sum:
            q = b["median_lag_quantiles"]
            if q is None:
                continue
            lo = -math.inf if b["lower"] is None else b["lower"]
            hi = math.inf if b["upper"] is None else b["upper"]
            inb = ok & (x >= lo) & (x < hi)
            if not inb.any():
                continue
            xm = float(np.median(x[inb]))
            ax.errorbar([xm], [q["q50"]], yerr=[[q["q50"] - q["q25"]], [q["q75"] - q["q50"]]], fmt="o",
                        color="#1f5fa8", ms=6, lw=1.6, capsize=3, zorder=3)
        if log_x:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())   # minor labels collide on a wide range
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(x_label)
        ax.grid(True, axis="y", color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("basin median peak lag (h, + = late)")
    fig.text(0.5, 0.01, "grey: one basin (median over >= 3 hits); blue: bin median and IQR of the basin "
             "medians (bins with >= 30 basins); vertical lines: bin edges; dotted: +6 h (persistence timing)",
             ha="center", va="bottom", fontsize=7.5, color="#333333")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", metadata={"Software": None})
    return buf.getvalue()


def _read_frozen_attributes(frozen: Mapping[str, Any], population: Sequence[str]):
    import pandas as pd

    path = Path(frozen["dir"]) / FROZEN_ATTRIBUTES_CSV
    if FROZEN_ATTRIBUTES_CSV not in frozen["manifest"]["outputs"]:
        raise WyRotationEventScoreError("the frozen manifest has no basin attribute file")
    df = pd.read_csv(path, dtype={"STAID": str}).set_index("STAID")
    if sorted(df.index) != list(population):
        raise WyRotationEventScoreError("the frozen basin attributes are not the frozen population")
    df = df.loc[list(population)]
    vals = {a: pd.to_numeric(df[a], errors="coerce").to_numpy(dtype=np.float64) for a in ATTRIBUTES}
    bins = {a: pd.to_numeric(df[f"{a}_bin"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64) for a in ATTRIBUTES}
    return vals, bins


ONE_YEAR_COUNT_LABEL = "training cycles that agree on the same floods"
ONE_YEAR_NOTE = ("the five models (one per training cycle) see the same floods of one water year, so the pooled "
                 "rate is a five-model average on one year, and k counts training cycles that agree on the same "
                 "floods, not years (Omri, 2026-12-08, sealed event-score choice 4)")


def compare(*, frozen_dir, frozen_manifest_sha256: str, score_paths: Sequence, out_dir,
            expected_floor_mm_h: Optional[float] = None, slot: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Pool the five cycles' counts and write the comparison (numbers only, no verdict).

    ``slot``: a sealed slot (``sealed_event_scores.score_slot``): ``record`` (the slot entry every score
    file carries; written as the comparison's ``slot`` entry), ``water_years`` ({cycle: water year}) and
    ``one_year`` (the WY2026 slots, choice 4: the k count is relabelled and a note added; labels only, the
    numbers and the procedure are unchanged). Without it, the development path runs unchanged."""
    frozen = load_frozen(frozen_dir, frozen_manifest_sha256)
    m_slot = frozen["manifest"].get("slot")
    if (slot is None) != (m_slot is None) or (slot is not None and m_slot.get("slot") != slot["record"].get("slot")):
        raise WyRotationEventScoreError("the frozen manifest and the comparison disagree on the sealed slot")

    def wy_of(c: int) -> int:
        return int(wa.assessment_wy(c) if slot is None else slot["water_years"][c])
    water_years = None if slot is None else {int(c): int(v) for c, v in slot["water_years"].items()}
    shared_sha = check_code_matches_freeze(frozen["manifest"], "the comparison")   # re-review O2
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
        for key in ("event_scores_version", "module_sha256", "shared_files_sha256"):
            # one scoring procedure: every score file comes from the module and shared files that wrote the
            # freeze (so the five files also agree with each other; re-review O2)
            if rec.get(key) != frozen["manifest"].get(key):
                raise WyRotationEventScoreError(
                    f"{p} has {key} {rec.get(key)!r}, but the freeze has {frozen['manifest'].get(key)!r}: "
                    "freeze and scores must come from one version of the scoring module")
        c = int(rec["cycle"])
        if slot is not None and (rec.get("slot") != dict(slot["record"]) or int(rec["water_year"]) != wy_of(c)):
            raise WyRotationEventScoreError(f"{p} is not a score file of slot {slot['record'].get('slot')!r} "
                                            f"on water year {wy_of(c)}")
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
            tm = timing.setdefault(role, {line: {"hits": [], "misses": [], "lags": []} for line in LINES})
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
                    tm[line]["lags"] += [(ci, pos[b], int(h[0]), h[3], h[4]) for h in v["hits"]]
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
                per_cycle = {str(c): {"water_year": wy_of(c), **cell(A[ci], R[ci], K[ci], mask)}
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
                n_cyc_h = [int(np.sum(hg[:, 0] == ci)) for ci in range(len(cycles))]
                per = {str(c): timing_summary(hg[hg[:, 0] == ci], mg[mg[:, 0] == ci],
                                              timing_counts_only_reason(n_cyc_h[ci]))
                       for ci, c in enumerate(cycles)}
                timing_out[role][line][g] = {"pooled": timing_summary(
                    hg, mg, timing_counts_only_reason(int(hg.shape[0]), n_cyc_h, cycles)), "per_cycle": per}
    timing_cmp = {}
    for cname, cdef in wa.COMPARISONS.items():
        ref_role, cand_role = cdef["base"], cdef["arm"]
        entry = {"reference": ref_role, "candidate": cand_role, "kind": cdef["kind"], "lines": {}}
        for line in LINES:
            entry["lines"][line] = {g: paired_timing_comparison(timing[ref_role][line]["lags"],
                                                                timing[cand_role][line]["lags"], cycles=cycles,
                                                                mask=gm, weights=weights, water_years=water_years)
                                    for g, gm in in_group.items()}
        timing_cmp[cname] = entry
    attr_vals, attr_bins = _read_frozen_attributes(frozen, population)
    edges_all = frozen["manifest"]["constants"]["attribute_bin_edges"]
    attributes_out = {}
    basin_meds: dict[tuple, np.ndarray] = {}
    for role in sorted(timing):
        attributes_out[role] = {}
        for line in LINES:
            H = np.array(timing[role][line]["hits"], dtype=np.float64).reshape(-1, 7)
            rows3 = H[:, :3]
            attributes_out[role][line] = {}
            for a in ATTRIBUTES:
                if edges_all.get(a) is None:
                    attributes_out[role][line][a] = None
                    continue
                summ, med = attribute_lag_summary(rows3, attr_vals[a], attr_bins[a], edges_all[a], cycles=cycles,
                                                  weights=weights, water_years=water_years)
                attributes_out[role][line][a] = {"official": a in OFFICIAL_ATTRIBUTES, **summ}
                basin_meds[(role, line, a)] = med
    figures = {}
    fdef = wa.COMPARISONS[FIGURE_COMPARISON]
    labels = {"area": "drainage area (km2, log scale)", "slope": "mean basin slope (input column, see manifest)",
              "flashiness": "Richards-Baker flashiness index"}
    for a in ATTRIBUTES:
        if edges_all.get(a) is None:
            continue
        panels = [(f"{tag}: {role} ({FIGURE_LINE})", attr_vals[a], basin_meds[(role, FIGURE_LINE, a)],
                   attributes_out[role][FIGURE_LINE][a]["bins"])
                  for tag, role in (("reference", fdef["base"]), ("candidate", fdef["arm"]))]
        name = FIGURE_TEMPLATE.format(attribute=a, comparison=FIGURE_COMPARISON, line=FIGURE_LINE)
        figures[name] = sc._write_bytes_once(Path(out_dir) / name, _attribute_figure(
            panels, x_label=labels[a], log_x=(a == "area"), edges=edges_all[a]))
    obs_counts = {}
    for c in cycles:
        fb = frozen_cycles[c]["basins"]
        for line in LINES:
            for g, mem in groups.items():
                n_k = n_d = n_y = 0
                for b in mem:
                    e = fb.get(b)
                    if e and e["status"] == STATUS_SCORED and e["lines"].get(line):
                        n_k += int(e["lines"][line]["n_kept"])
                        n_d += int(e["lines"][line]["n_dropped"])
                        n_y += int(e["lines"][line]["n_dropped_year_start"])
                obs_counts.setdefault(line, {}).setdefault(g, {})[str(c)] = {"kept": n_k, "dropped_gap": n_d,
                                                                            "dropped_year_start": n_y}
    record = {
        "schema": "flashnh_wy_rotation_event_comparison", "schema_version": SCHEMA_VERSION,
        "event_scores_version": EVENT_SCORES_VERSION, "module_sha256": _own_sha256(),
        "shared_files_sha256": shared_sha,
        "frozen_manifest_sha256": frozen["manifest_sha256"], "cycles": cycles,
        "score_files": {str(c): {"path": str(p), "sha256": sc.sha256_file(p)} for c, (_, p) in loaded.items()},
        "population": frozen["manifest"]["population"], "groups": {g: len(m) for g, m in groups.items()},
        "group_tier_counts": group_tier_counts(rows_thr, groups),
        "definitions": {
            "rates": "pooled over the basins of a group (and the cycles, for 'pooled'): CSI = H/(H+M+F), "
                     "recall = H/(H+M), precision = H/(H+F)",
            "difference": "arm minus reference, on the same frozen observed events, less those dropped with a "
                          "gap-touching predicted partner (this can differ by model; arm_/ref_n_obs_evaluated give "
                          "the per-model number evaluated)",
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
                      "alarm; one unmatched predicted event can be the near-miss partner of several misses). "
                      "Checks: shares of hits whose observed peak is a flat top (more than one hour at "
                      "the maximum) and whose observed event merged several pulses. A cell with fewer than "
                      f"{MIN_HITS_TIMING} hits reports counts only; a pooled cell also when any cycle is under "
                      f"{MIN_HITS_TIMING}",
            "timing_comparison": "reference against candidate on their common hits (observed events both models hit, "
                                 "keyed by the frozen observed event number); per common hit |candidate lag| - "
                                 "|reference lag| (negative = the candidate is closer to the observed timing; the "
                                 "main number is its median for the peak lag) and candidate - reference (signed). "
                                 f"Counts only under {MIN_HITS_TIMING} common hits (pooled: also when any cycle is "
                                 "under it). Pooled, for the peak lag and the crossing lag alike (Omri, 2026-12-06): the "
                                 "CSI basin bootstrap of the absolute and the signed median difference (median of the "
                                 "expanded resample); k-of-5 of the absolute difference: cycles agreeing in sign "
                                 "with the pooled value (np.sign: a cycle median of exactly 0 agrees only with a "
                                 "pooled 0), and cycles with the candidate closer (negative median; 0 is not closer). "
                                 "Generic over any two models scored against the same frozen manifest. Common hits "
                                 "leave out the floods only one model caught: read beside recall and CSI",
            "attributes": f"national, per model and line: each basin's median signed peak lag over its hits pooled "
                          f"over the cycles (basins with >= {MIN_HITS_BASIN_ATTRIBUTE} hits; per cycle, >= "
                          f"{MIN_HITS_BASIN_ATTRIBUTE_CYCLE}); Spearman (average ranks) with the basin bootstrap; "
                          f"k-of-5 over the cycles with >= {MIN_BASINS_ATTRIBUTE} basins (cycles whose Spearman has "
                          f"the sign of the pooled one; np.sign, so 0 agrees only with 0); bins fixed at the freeze "
                          "(development-basin quintiles); cells under "
                          f"{MIN_BASINS_ATTRIBUTE} basins report counts only. Area is official and descriptive; "
                          "slope and flashiness are interpretation; basins without a value are counted and left out",
            "year_start": "the first lead hours of each water year and, in WY2021, every hour before the first "
                          "admitted target hour (package start, its forcing gaps and the warm-up; 2020-10-20 "
                          "02:00 in package v002; per cycle in the freeze manifest's year_start; Omri, 2026-12-08, "
                          "re-review O1) are gap hours (Omri, 2026-12-06); dropped_year_start counts the observed events "
                          "the year-start gaps alone removed (a subset of dropped_gap; WY2021's package start and "
                          "warm-up as one number)"},
        "comparisons": comparisons, "absolute_rates": absolute, "observed_event_counts": obs_counts,
        "gap_counts": {r: {l: dict(sorted(v.items())) for l, v in d.items()} for r, d in sorted(gap_counts.items())},
        "hit_errors": hit_errors, "near_threshold": near, "timing": timing_out,
        "timing_comparison": timing_cmp, "attributes": attributes_out,
        "attribute_inputs": {"slope": frozen["manifest"]["inputs"].get("slope"),
                             "flashiness": frozen["manifest"]["inputs"].get("flashiness"),
                             "bin_edges": edges_all},
        "figures": figures,
    }
    if slot is not None:
        record["slot"] = dict(slot["record"])
        record["water_years"] = {str(c): wy_of(c) for c in cycles}
        record["one_year"] = bool(slot.get("one_year"))
        if record["one_year"]:
            record["definitions"]["k5"] = (f"{ONE_YEAR_COUNT_LABEL}: cycles whose difference has the sign of the "
                                           "pooled difference (np.sign; 0 matches only 0), over the cycles with a "
                                           "value (stage-C convention)")
            record["definitions"]["one_year"] = ONE_YEAR_NOTE
            record["count_label"] = ONE_YEAR_COUNT_LABEL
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


def _ci_text(b: Optional[Mapping[str, Any]], nd: int = 1) -> str:
    if b is None or b["interval"] is None:
        return "-"
    lo, hi = b["interval"]
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def _timing_comparison_md(record: Mapping[str, Any], line: str) -> list[str]:
    out = ["", "### Timing on common hits, national, pooled over five cycles (candidate minus reference, hours)", "",
           "Common hits: observed events both models hit. Main number: median of |candidate lag| - "
           "|reference lag| (negative = the candidate is closer to the observed timing); signed difference beside "
           "it. First line of each comparison: the peak lag; second line: the crossing lag (event start), with the "
           f"same interval and k. Counts only below {MIN_HITS_TIMING} common hits (pooled: also when any cycle is "
           "below it). Common hits leave out the floods only one model caught.", "",
           "| comparison | candidate vs reference | lag | common hits | median diff abs lag | 95% | k closer | "
           "k sign | median diff signed lag | 95% | closer / same / further |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cname, e in record["timing_comparison"].items():
        g = e["lines"][line]["national"]
        p = g["pooled"]
        for lag, lag_key, k, b in (("peak", "peak_lag_h", g["k5_peak_abs"], g["bootstrap_peak"]),
                                   ("crossing", "crossing_lag_h", g["k5_crossing_abs"], g["bootstrap_crossing"])):
            x = p[lag_key]
            cnt = f"{x['n_candidate_closer']} / {x['n_same']} / {x['n_candidate_further']}"
            head = f"| {cname} | {e['candidate']} vs {e['reference']} | {lag} | {p['n_common_hits']} | "
            if p["counts_only"]:
                out.append(head + f"counts only | - | - | - | - | - | {cnt} |")
                continue
            kk = "-" if k["k_candidate_closer"] is None else f"{k['k_candidate_closer']}/{k['n_cycles_with_value']}"
            ks = ("-" if k["k_sign_agrees_with_pooled"] is None
                  else f"{k['k_sign_agrees_with_pooled']}/{k['n_cycles_with_value']}")
            out.append(head + f"{_f(x['median_abs_difference'], 1)} | {_ci_text(b['median_abs_difference'])} | "
                       f"{kk} | {ks} | {_f(x['median_signed_difference'], 1)} | "
                       f"{_ci_text(b['median_signed_difference'])} | {cnt} |")
    return out


def _attribute_rows(record: Mapping[str, Any], line: str, attr: str, roles: Sequence[str]) -> list[str]:
    out = ["| role | basins | Spearman | 95% | k |", "|---|---|---|---|---|"]
    for role in roles:
        s = record["attributes"][role][line][attr]
        if s["counts_only_reason"] is not None:
            out.append(f"| {role} | {s['n_basins']} | counts only | - | - |")
            continue
        k = s["k5"]
        kt = "-" if k["k_sign_agrees_with_pooled"] is None else f"{k['k_sign_agrees_with_pooled']}/{k['n_cycles_with_value']}"
        out.append(f"| {role} | {s['n_basins']} | {_f(s['spearman'], 2)} | {_ci_text(s['bootstrap'], 2)} | {kt} |")
    return out


def _attribute_md(record: Mapping[str, Any], line: str) -> list[str]:
    cdef = record["timing_comparison"][FIGURE_COMPARISON]
    roles = [cdef["reference"], cdef["candidate"]]
    out = ["", f"### Peak lag and basin area (official, descriptive): {FIGURE_COMPARISON} reference and candidate", "",
           f"Per basin: median signed peak lag over its hits pooled over the five cycles (basins with >= "
           f"{MIN_HITS_BASIN_ATTRIBUTE} hits). Spearman with a basin-bootstrap 95% interval; k = cycles (of those "
           f"with >= {MIN_BASINS_ATTRIBUTE} basins) agreeing in sign. Bins: development-basin area quintiles fixed "
           f"at the freeze; counts only below {MIN_BASINS_ATTRIBUTE} basins.", ""]
    out += _attribute_rows(record, line, "area", roles)
    out += ["", "| area bin (km2) | ref basins | ref median [IQR] | cand basins | cand median [IQR] |",
            "|---|---|---|---|---|"]
    bins_r = record["attributes"][roles[0]][line]["area"]["bins"]
    bins_c = record["attributes"][roles[1]][line]["area"]["bins"]

    def q_text(b):
        q = b["median_lag_quantiles"]
        return "counts only" if q is None else f"{q['q50']:+.1f} [{q['q25']:+.1f}, {q['q75']:+.1f}]"
    for br, bc in zip(bins_r, bins_c):
        lo = "min" if br["lower"] is None else f"{br['lower']:.4g}"
        hi = "max" if br["upper"] is None else f"{br['upper']:.4g}"
        out.append(f"| {lo} - {hi} | {br['n_basins']} | {q_text(br)} | {bc['n_basins']} | {q_text(bc)} |")
    if line == FIGURE_LINE:
        name = FIGURE_TEMPLATE.format(attribute="area", comparison=FIGURE_COMPARISON, line=FIGURE_LINE)
        out += ["", f"Figure: `{name}`."]
    out += ["", f"### Peak lag, slope and flashiness (interpretation only): {FIGURE_COMPARISON} reference and candidate",
            ""]
    for attr in ("slope", "flashiness"):
        if record["attributes"][roles[0]][line][attr] is None:
            out += [f"{attr}: no pinned input file at the freeze.", ""]
            continue
        out += [f"{attr}:", ""] + _attribute_rows(record, line, attr, roles) + [""]
    return out


def render_markdown(record: Mapping[str, Any]) -> str:
    """Numbers only, C1 first with C2 beside it; no verdict."""
    title = "# Event scores WY2021-2025 (rotation assessment years): numbers only, no verdict"
    k_text = "k = cycles of 5 agreeing in sign."
    if "slot" in record:
        years = sorted(set(record["water_years"].values()))
        title = (f"# Event scores, sealed slot {record['slot'].get('slot')} (water year"
                 f"{'s' if len(years) > 1 else ''} {', '.join(str(y) for y in years)}): numbers only, no verdict")
    if record.get("one_year"):
        k_text = f"k = {ONE_YEAR_COUNT_LABEL} (of 5) agreeing in sign. Note: {ONE_YEAR_NOTE}."
    out = [title, "",
           f"Frozen manifest sha256 `{record['frozen_manifest_sha256']}`. Differences are arm minus reference "
           "on the same frozen observed events, less those dropped with a gap-touching predicted partner (this can "
           "differ by model: the number each model is evaluated on is given beside); 95% interval from a basin "
           "bootstrap; " + k_text,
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
        ev_cells = []
        for c in ("C1", "C2"):
            p = record["comparisons"][c]["lines"][line]["national"]["pooled"]
            ev_cells += [f"{p['arm_n_obs_evaluated']} / {p['ref_n_obs_evaluated']}", "", ""]
        out.append("| observed events evaluated (arm / reference) | " + " | ".join(ev_cells) + " |")
        n_frozen = record["comparisons"]["C1"]["lines"][line]["national"]["pooled"]["n_obs_events"]
        out += ["", f"Frozen observed events not touching a gap (national, pooled): {n_frozen}."]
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
                "Lags beyond about +-12 h cannot appear as hits; +6 h equals persistence timing. Counts only "
                f"below {MIN_HITS_TIMING} hits (pooled: also when any cycle is below it).", "",
                "| role | hits | peak lag median [IQR] | late / on time / early | crossing lag median [IQR] | "
                f"near bound (<= {NEAR_BOUND_SLACK_H} h) | flat top | multi pulse | near misses late / early |",
                "|---|---|---|---|---|---|---|---|---|"]
        for role, tl in record["timing"].items():
            t = tl[line]["national"]["pooled"]
            pk, cr = t["peak_lag_h"], t["crossing_lag_h"]
            if t["counts_only"]:
                out.append(f"| {role} | {t['n_hits']} | counts only | - | - | - | - | - | "
                           f"{t['n_near_miss_late']} / {t['n_near_miss_early']} |")
                continue
            out.append(f"| {role} | {t['n_hits']} | {_iqr_text(pk)} | {_shares_text(pk)} | {_iqr_text(cr)} | "
                       f"{_share(t['share_near_bound'])} | {_share(t['share_obs_flat_top'])} | "
                       f"{_share(t['share_obs_multi_pulse'])} | {t['n_near_miss_late']} / {t['n_near_miss_early']} |")
        out += _timing_comparison_md(record, line)
        out += _attribute_md(record, line)
        out += ["", "### Observed events per cycle (kept / dropped by the gap rule), national", ""]
        oc = record["observed_event_counts"][line]["national"]
        out.append("| cycle | kept | dropped by gaps | of which by year-start gaps |")
        out.append("|---|---|---|---|")
        for c, v in oc.items():
            out.append(f"| {c} | {v['kept']} | {v['dropped_gap']} | {v['dropped_year_start']} |")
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
    f.add_argument("--slope", required=True, help="basin slope file (id column STAID or gauge_id), pinned")
    f.add_argument("--slope-sha256", required=True)
    f.add_argument("--slope-column", default=DEFAULT_SLOPE_COLUMN)
    f.add_argument("--flashiness", default=None, help="optional; observation-only flashiness file, pinned")
    f.add_argument("--flashiness-sha256", default=None)
    f.add_argument("--flashiness-column", default=DEFAULT_FLASHINESS_COLUMN)
    f.add_argument("--selection-policy", default=None)
    f.add_argument("--out-dir", required=True)
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--accept-lift-share", type=float, default=None,
                   help="final table only: explicit acceptance of a q2-lifted share above 3 %% (the share to 4 "
                        "decimals, as the refusal prints it); recorded in the frozen manifest")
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
                   slope_path=a.slope, slope_sha256=a.slope_sha256, slope_column=a.slope_column,
                   flashiness_path=a.flashiness, flashiness_sha256=a.flashiness_sha256,
                   flashiness_column=a.flashiness_column, selection_policy=a.selection_policy, workers=a.workers,
                   accept_lift_share=a.accept_lift_share)
        print(json.dumps({"manifest_sha256": r["manifest_sha256"], "small_cells": r["manifest"]["n_small_cells"],
                          "lift_check": r["manifest"]["lift_check"],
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
