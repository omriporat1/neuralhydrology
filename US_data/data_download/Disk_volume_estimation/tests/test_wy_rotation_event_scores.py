"""Event scores of the water-year rotation (``src/baseline/wy_rotation_event_scores.py``).

Synthetic data only: the split contract is built in memory, the package NetCDFs, threshold file,
basin table, stage-C score summaries and NH run folders are written here by the test. No real result
file, prediction or score is opened; no sealed scope is read.

Fixture: a four-basin population on a package spanning WY2021-WY2025 hourly. Each basin has a flood
bump every 80 h with heights cycling through 4, 6, 9, 30, 70 m^3/s (2-year flood 5, 5-year flood 50),
one package gap hour in WY2023 (the 120 h input-history rule blanks 120 target hours after it), a short
missing-target block in basin 01's WY2022, and basin 07 has no threshold row and no target in WY2022.
Observed events are recomputed here with plain loops from the package flows and the analytic admission
rule, independently of the module.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import wy_rotation_assessment as wa
from src.baseline import wy_rotation_event_scores as ev
from src.baseline import wy_rotation_scoring as sc
from src.baseline import wy_rotation_split as wy
from src.baseline.nh_seed_evaluation import period_results_path
from src.baseline.units import runoff_mm_per_h_to_discharge_m3s

ROOT = Path(__file__).resolve().parents[1]
TARGET = sc.TARGET
POP = ["01010101", "03030303", "05050505", "07070707"]
AREAS = {"01010101": 120.0, "03030303": 800.0, "05050505": 60.0, "07070707": 35.5}
HUC02 = {"01010101": "01", "03030303": "03", "05050505": "05", "07070707": "05"}
SNOW = {"01010101": 0.1, "03030303": 0.0, "05050505": 0.5, "07070707": 0.2}
Q2, Q5 = 5.0, 50.0
FLOOR = 0.05  # mm/h: 0.05 * 800 / 3.6 = 11.1 m^3/s lifts basin 03's 2-year line (and only that one)
HEIGHTS = (4.0, 6.0, 9.0, 30.0, 70.0)
PERIOD_H = 80
PKG_FIRST = wy.PACKAGE_FIRST_HOUR
GAP_HOUR = pd.Timestamp("2023-03-01 00:00")
PKG_GAPS_BYTES = json.dumps([GAP_HOUR.strftime("%Y-%m-%dT%H:%M:%SZ")]).encode()
PKG_LAST = pd.Timestamp("2025-09-30 23:00")
# basin 01's missing target: 5 issue hours that blank the 5 target hours right after a 70 m^3/s bump in
# WY2022 from its last bump hour on (bump at k * 80 h + 10 h from the package start; k % 5 == 4 is the 70 m^3/s height), so the gap
# rule drops that event on both lines
_K01 = next(k for k in range(10_000) if k % 5 == 4
            and PKG_FIRST + pd.Timedelta(hours=10 + 80 * k) >= pd.Timestamp("2022-02-10"))
_T01 = PKG_FIRST + pd.Timedelta(hours=10 + 80 * _K01)
NAN_BLOCK_01 = pd.date_range(_T01 - pd.Timedelta(hours=4), periods=5, freq="h")
NO_TARGET_07 = (pd.Timestamp("2021-10-01 00:00"), pd.Timestamp("2022-09-30 17:00"))
SELECTION_POLICY = ROOT / ev.DEFAULT_SELECTION_POLICY


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _safe_read_run_config(run_dir):
    path = Path(run_dir) / "config.yml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}


# ============================================================================ pure functions

def test_runs_gives_inclusive_starts_and_ends():
    s, e = ev.runs([0, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    assert s.tolist() == [1, 5, 7] and e.tolist() == [2, 5, 9]
    s, e = ev.runs([False, False])
    assert s.size == 0 and e.size == 0


def test_events_use_an_inclusive_threshold_and_merge_runs_under_24_h_apart():
    v = np.zeros(200)
    v[10] = 5.0                       # exactly at T: an event
    v[34] = 6.0                       # 23 h between 10 and 34 -> merged with the first
    v[59] = 7.0                       # 24 h between 34 and 59 -> a new event
    v[100:103] = [8.0, 9.0, 9.0]      # tie at the peak: the first hour
    assert ev.build_events(v, 5.0) == [(10, 34, 34, 6.0), (59, 59, 59, 7.0), (100, 102, 101, 9.0)]
    assert ev.build_events(v, 5.0000001)[0] == (34, 34, 34, 6.0)


def test_events_skip_missing_hours_and_refuse_a_bad_threshold():
    v = np.full(50, np.nan)
    v[5:8] = [6.0, np.nan, 7.0]
    assert ev.build_events(v, 5.0) == [(5, 7, 7, 7.0)]
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ev.WyRotationEventScoreError):
            ev.build_events(v, bad)


def test_bad_runs_keep_runs_of_at_least_three_hours():
    bad = np.zeros(30, dtype=bool)
    bad[2:4] = True      # 2 h: not a gap run
    bad[10:13] = True    # 3 h
    bad[20:30] = True    # to the grid edge
    assert ev.bad_runs(bad) == [(10, 12), (20, 29)]


def test_gap_rule_drops_an_event_whose_span_widened_by_one_hour_touches_a_run():
    events = [(5, 7, 6, 9.0), (15, 16, 15, 9.0), (25, 30, 27, 9.0)]
    kept, dropped = ev.split_gap_events(events, [(9, 11)])   # 7+1 = 8 < 9: kept; 15-1 = 14 > 11: kept
    assert kept == events and dropped == []
    kept, dropped = ev.split_gap_events(events, [(8, 10)])   # touches 7+1
    assert kept == events[1:] and dropped == events[:1]
    kept, dropped = ev.split_gap_events(events, [(12, 14)])  # touches 15-1
    assert dropped == [events[1]]
    kept, dropped = ev.split_gap_events(events, [(26, 28)])  # inside the span
    assert dropped == [events[2]]


def test_matching_widens_both_spans_by_six_hours():
    obs = [(10, 12, 11, 9.0)]
    assert ev.match_events(obs, [(25, 26, 25, 9.0)]) == []           # 12 + 6 = 18 < 25 - 6 = 19
    assert ev.match_events(obs, [(24, 26, 25, 9.0)]) == [(0, 0)]     # 18 == 24 - 6
    assert ev.match_events(obs, [(-4, -2, -3, 9.0)]) == [(0, 0)]     # -2 + 6 = 4 == 10 - 6


def test_matching_is_one_to_one_by_smallest_peak_time_difference():
    obs = [(10, 14, 12, 9.0), (30, 34, 32, 9.0)]
    sim = [(20, 22, 21, 9.0), (31, 33, 33, 9.0)]
    # sim0 is a candidate for both (dt 9 to obs0, 11 to obs1); sim1 only for obs1 (dt 1)
    assert ev.match_events(obs, sim) == [(0, 0), (1, 1)]
    # one predicted event between two observed ones at equal distance: the first observed wins the tie
    assert ev.match_events([(10, 10, 10, 9.0), (20, 20, 20, 9.0)], [(15, 15, 15, 9.0)]) == [(0, 0)]


def test_basin_year_counts_hit_errors_and_near_threshold_ratios():
    n = 300
    obs = np.ones(n)
    sim = np.ones(n)
    obs[50:53] = [6, 10, 7]       # hit: sim peaks 2 h late at 8
    sim[51:55] = [6, 7, 8, 6]
    obs[150] = 12                 # miss: sim reaches 4 within +-6 h
    sim[155] = 4.0
    sim[220] = 9.0                # false alarm: obs reaches 2.5 within +-6 h
    obs[214] = 2.5
    sim[280:283] = 9.0            # predicted event touching a gap run: dropped, not a false alarm
    obs_events = ev.build_events(obs, 5.0)
    r = ev.score_basin_year(obs, sim, 5.0, obs_events, [False, False], [(283, 290)])
    assert (r["H"], r["M"], r["F"], r["n_sim_events"], r["n_sim_gap_touch"], r["n_pairs_dropped_gap"]) == \
        (1, 1, 1, 3, 1, 0)
    # hit: peak lag +2, crossing lag +1 (starts 50 -> 51), slack = overlap of [44, 58] and [45, 60] = 14 h
    assert r["hits"] == [[0, 0, pytest.approx((8 - 10) / 10), 2, 1, 14, False, False]]
    assert r["miss_ratio"] == [pytest.approx(4 / 5)] and r["fa_ratio"] == [pytest.approx(2.5 / 5)]
    # the miss's nearest unmatched predicted event not touching a gap is the false alarm at 220 (+70 h);
    # the gap-touching one at 281 does not count
    assert r["miss_near_offset_h"] == [70]


def test_timing_fields_per_hit_and_per_miss():
    n = 400
    obs = np.ones(n)
    sim = np.ones(n)
    # hit A: observed flat top (two hours at 9) and two pulses merged (gap of 5 h < 24 h)
    obs[40:44] = [6.0, 9.0, 9.0, 6.0]
    obs[49:51] = [7.0, 6.0]
    sim[44:47] = [6.0, 8.0, 6.0]           # starts 4 h late, peaks 4 h late (first tied hour 41 -> 45)
    # hit B: near the matching bound: observed 100, predicted 112 (lag +12, slack 1 h)
    obs[100] = 9.0
    sim[112] = 9.0
    # misses: observed 200 and 300; unmatched predicted peaks at 230 (late +30 from 200) and 286 (early -14
    # from 300, nearer than the -70 of 230; too far to match)
    obs[200] = 9.0
    obs[300] = 9.0
    sim[230] = 9.0
    sim[286] = 9.0
    oe = ev.build_events(obs, 5.0)
    assert [e[:3] for e in oe] == [(40, 50, 41), (100, 100, 100), (200, 200, 200), (300, 300, 300)]
    assert ev.event_shape(obs, oe[0], 5.0) == (2, 2)
    assert ev.event_shape(obs, oe[1], 5.0) == (1, 1)
    r = ev.score_basin_year(obs, sim, 5.0, oe, [False] * 4, [])
    assert (r["H"], r["M"], r["F"]) == (2, 2, 2)
    assert dict(zip(ev.HIT_FIELDS, r["hits"][0]))["obs_flat_top"] is True
    assert [h[3:] for h in r["hits"]] == [[4, 4, 15, True, True],
                                          [12, 12, 1, False, False]]
    assert ev.match_slack(oe[0], (44, 46, 45)) == 15           # [34, 56] and [38, 52] overlap on 38..52
    assert r["miss_obs"] == [2, 3] and r["miss_near_offset_h"] == [30, -14]
    # a tie in absolute offset goes to the earlier predicted event (the smaller index)
    assert ev.nearest_offset((100, 100, 100), [(90, 90, 90), (110, 110, 110)], [0, 1]) == -10
    assert ev.nearest_offset((100, 100, 100), [(90, 90, 90)], []) is None
    # a predicted event 13 h after a one-hour observed event does not match: the +-12 h bound
    o1 = np.ones(n)
    s1 = np.ones(n)
    o1[100] = 9.0
    s1[113] = 9.0
    r1 = ev.score_basin_year(o1, s1, 5.0, ev.build_events(o1, 5.0), [False], [])
    assert (r1["H"], r1["M"], r1["F"], r1["miss_near_offset_h"]) == (0, 1, 1, [13])


def test_timing_summary_counts_shares_and_near_misses():
    hits = np.array([[0, 0, 2, 1, 14, 0, 0], [0, 1, 0, -1, 2, 1, 0], [1, 0, -3, 0, 1, 0, 1]], dtype=float)
    misses = np.array([[0, 0, 30], [0, 1, -10], [1, 0, np.nan], [1, 1, 24], [1, 1, -25]], dtype=float)
    t = ev.timing_summary(hits, misses)
    assert t["n_hits"] == 3 and t["counts_only"] is False and t["counts_only_reason"] is None
    assert t["peak_lag_h"]["quantiles"] == {"q25": -1.5, "q50": 0.0, "q75": 1.0}
    assert (t["peak_lag_h"]["share_late"], t["peak_lag_h"]["share_on_time"], t["peak_lag_h"]["share_early"]) == \
        pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert t["crossing_lag_h"]["quantiles"]["q50"] == 0.0
    assert t["share_near_bound"] == pytest.approx(2 / 3)
    assert t["share_obs_flat_top"] == pytest.approx(1 / 3) and t["share_obs_multi_pulse"] == pytest.approx(1 / 3)
    assert (t["n_misses"], t["n_near_miss_late"], t["n_near_miss_early"]) == (5, 1, 1)
    e = ev.timing_summary(np.empty((0, 7)), np.empty((0, 3)))
    assert e["n_hits"] == 0 and e["peak_lag_h"]["quantiles"] is None and e["share_near_bound"] is None
    small = ev.timing_summary(hits, misses, "fewer than 30 hits")
    assert small["counts_only"] and small["counts_only_reason"] == "fewer than 30 hits"
    assert small["peak_lag_h"]["quantiles"] is None and small["crossing_lag_h"]["quantiles"] is None
    assert small["share_near_bound"] is None and small["share_obs_flat_top"] is None
    assert (small["n_hits"], small["n_misses"], small["n_near_miss_late"], small["n_near_miss_early"]) == (3, 5, 1, 1)


def test_timing_small_cell_rule_mirrors_the_csi_rule():
    assert ev.timing_counts_only_reason(29) == "fewer than 30 hits"
    assert ev.timing_counts_only_reason(30) is None
    assert ev.timing_counts_only_reason(200, [40, 40, 29, 50, 41], [1, 2, 3, 4, 5]) == \
        "cycle(s) [3] hold fewer than 30 hits"
    assert ev.timing_counts_only_reason(200, [40] * 5, [1, 2, 3, 4, 5]) is None
    assert ev.timing_counts_only_reason(10, what="common hits") == "fewer than 30 common hits"


def test_weighted_median_bootstrap_equals_the_median_of_the_expanded_sample():
    rng = np.random.default_rng(3)
    vals = rng.integers(-8, 9, size=40).astype(float)
    pos = rng.integers(0, 7, size=40)
    w = rng.integers(0, 3, size=(50, 7))
    w[0] = 0                      # a resample that draws none of the basins
    got = ev.weighted_median_bootstrap(vals, pos, w)
    assert np.isnan(got[0])
    for r in range(1, 50):
        rep_ = np.repeat(vals, w[r, pos])
        if rep_.size:
            assert got[r] == pytest.approx(float(np.median(rep_)))
        else:
            assert np.isnan(got[r])


def test_weighted_spearman_equals_scipy_on_the_expanded_sample():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(5)
    x = rng.integers(0, 6, size=25).astype(float)     # ties on purpose
    y = rng.normal(size=25).round(1)
    assert ev.weighted_spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)
    w = rng.integers(0, 4, size=25)
    assert ev.weighted_spearman(x, y, w) == pytest.approx(spearmanr(np.repeat(x, w), np.repeat(y, w)).statistic)
    assert np.isnan(ev.weighted_spearman(np.ones(5), np.arange(5.0)))
    assert np.isnan(ev.weighted_spearman([1.0], [2.0]))


def test_basin_median_lags_needs_the_minimum_hits():
    rows = np.array([[2, 1.0], [0, -2.0], [2, 3.0], [0, 4.0], [0, 0.0], [2, 5.0]], dtype=float)
    n, med = ev.basin_median_lags(rows, 4, 3)
    assert n.tolist() == [3, 0, 3, 0]
    assert med[0] == 0.0 and med[2] == 3.0 and np.isnan(med[1]) and np.isnan(med[3])
    n1, med1 = ev.basin_median_lags(rows[:2], 4, 1)
    assert n1.tolist() == [1, 0, 1, 0] and med1[0] == -2.0 and med1[2] == 1.0


def _paired_rows(rng, n_basins, per_cycle):
    ref, cand = [], []
    for ci in range(5):
        for j in range(per_cycle[ci]):
            b = int(rng.integers(0, n_basins))
            r, c = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
            ref.append((ci, b, 1000 * ci + j, r, r + 1))
            cand.append((ci, b, 1000 * ci + j, c, c - 1))
    # hits only one model has: not common
    ref.append((0, 0, 99999, 9, 9))
    cand.append((1, 0, 88888, -9, -9))
    return ref, cand


def test_paired_timing_comparison_on_common_hits_equals_a_plain_loop():
    rng = np.random.default_rng(11)
    nb = 12
    ref, cand = _paired_rows(rng, nb, [48, 45, 50, 42, 44])
    w = ev.bootstrap_weights(nb)
    mask = np.ones(nb, dtype=bool)
    mask[11] = False              # basin 11 is outside the group
    r = ev.paired_timing_comparison(ref, cand, cycles=[1, 2, 3, 4, 5], mask=mask, weights=w)
    rk = {(x[0], x[1], x[2]): x for x in ref if x[1] != 11}
    ck = {(x[0], x[1], x[2]): x for x in cand if x[1] != 11}
    common = sorted(set(rk) & set(ck))
    d_abs = np.array([abs(ck[k][3]) - abs(rk[k][3]) for k in common], dtype=float)
    d_sgn = np.array([ck[k][3] - rk[k][3] for k in common], dtype=float)
    p = r["pooled"]
    assert p["n_common_hits"] == len(common) and p["n_ref_hits"] == len(rk) and p["n_cand_hits"] == len(ck)
    assert not p["counts_only"]
    assert p["peak_lag_h"]["median_abs_difference"] == pytest.approx(float(np.median(d_abs)))
    assert p["peak_lag_h"]["median_signed_difference"] == pytest.approx(float(np.median(d_sgn)))
    assert (p["peak_lag_h"]["n_candidate_closer"], p["peak_lag_h"]["n_same"], p["peak_lag_h"]["n_candidate_further"]) \
        == (int((d_abs < 0).sum()), int((d_abs == 0).sum()), int((d_abs > 0).sum()))
    c_abs = np.array([abs(ck[k][4]) - abs(rk[k][4]) for k in common], dtype=float)
    assert p["crossing_lag_h"]["median_abs_difference"] == pytest.approx(float(np.median(c_abs)))
    per = [float(np.median([abs(ck[k][3]) - abs(rk[k][3]) for k in common if k[0] == ci])) for ci in range(5)]
    for ci, c in enumerate([1, 2, 3, 4, 5]):
        assert r["per_cycle"][str(c)]["peak_lag_h"]["median_abs_difference"] == pytest.approx(per[ci])
    pd_ = p["peak_lag_h"]["median_abs_difference"]
    assert r["k5_peak_abs"] == {"k_sign_agrees_with_pooled": int(sum(np.sign(d) == np.sign(pd_) for d in per)),
                                "k_candidate_closer": int(sum(d < 0 for d in per)), "n_cycles_with_value": 5}
    pos = np.array([k[1] for k in common])
    boot = ev.weighted_median_bootstrap(d_abs, pos, w)
    assert r["bootstrap_peak"]["median_abs_difference"]["interval"] == pytest.approx(
        [np.percentile(boot[np.isfinite(boot)], q) for q in wa.BOOT_PERCENTILES])
    # the crossing lag gets the same treatment (Omri, 2026-12-06, review F3)
    c_sgn = np.array([ck[k][4] - rk[k][4] for k in common], dtype=float)
    assert p["crossing_lag_h"]["median_signed_difference"] == pytest.approx(float(np.median(c_sgn)))
    for name, d in (("median_abs_difference", c_abs), ("median_signed_difference", c_sgn)):
        cb = ev.weighted_median_bootstrap(d, pos, w)
        got = r["bootstrap_crossing"][name]
        assert got["interval"] == pytest.approx([np.percentile(cb[np.isfinite(cb)], q) for q in wa.BOOT_PERCENTILES])
        assert got["n_undefined"] == int((~np.isfinite(cb)).sum())
    per_c = [float(np.median([abs(ck[k][4]) - abs(rk[k][4]) for k in common if k[0] == ci])) for ci in range(5)]
    pc_ = p["crossing_lag_h"]["median_abs_difference"]
    assert r["k5_crossing_abs"] == {"k_sign_agrees_with_pooled": int(sum(np.sign(d) == np.sign(pc_) for d in per_c)),
                                    "k_candidate_closer": int(sum(d < 0 for d in per_c)), "n_cycles_with_value": 5}
    # 2,000 resamples, seed 20261115: the stage-C weights
    assert w.shape == (2000, nb) and (wa.N_BOOT, wa.BOOTSTRAP_SEED) == (2000, 20261115)
    assert np.array_equal(w, ev.bootstrap_weights(nb, seed=20261115, n_boot=2000))
    # one cycle under 30 common hits: that cycle and the pooled cell report counts only
    ref2, cand2 = _paired_rows(np.random.default_rng(12), nb, [40, 35, 29, 31, 44])
    r2 = ev.paired_timing_comparison(ref2, cand2, cycles=[1, 2, 3, 4, 5], mask=np.ones(nb, bool), weights=w)
    assert r2["per_cycle"]["3"]["counts_only"] and r2["per_cycle"]["3"]["peak_lag_h"]["median_abs_difference"] is None
    assert r2["pooled"]["counts_only"] and "cycle(s) [3]" in r2["pooled"]["counts_only_reason"]
    assert r2["pooled"]["peak_lag_h"]["median_abs_difference"] is None and r2["bootstrap_peak"] is None
    assert r2["k5_peak_abs"]["k_sign_agrees_with_pooled"] is None and r2["k5_peak_abs"]["n_cycles_with_value"] == 4
    # the same small-cell rule for the crossing lag
    assert r2["per_cycle"]["3"]["crossing_lag_h"]["median_abs_difference"] is None
    assert r2["pooled"]["crossing_lag_h"]["median_abs_difference"] is None and r2["bootstrap_crossing"] is None
    assert r2["k5_crossing_abs"]["k_sign_agrees_with_pooled"] is None
    assert r2["k5_crossing_abs"]["k_candidate_closer"] is None and r2["k5_crossing_abs"]["n_cycles_with_value"] == 4
    # generic: swapping the roles flips the signed difference
    r3 = ev.paired_timing_comparison(cand, ref, cycles=[1, 2, 3, 4, 5], mask=mask, weights=w)
    assert r3["pooled"]["peak_lag_h"]["median_signed_difference"] == pytest.approx(float(np.median(-d_sgn)))


def test_attribute_bins_are_quintiles_and_an_edge_goes_up():
    vals = {str(i): float(i) for i in range(1, 11)} | {"x": None}
    e = ev.attribute_bin_edges(vals)
    assert e == pytest.approx(list(np.percentile(np.arange(1.0, 11.0), [20, 40, 60, 80])))
    assert ev.attribute_bin(1.0, e) == 0 and ev.attribute_bin(10.0, e) == 4
    assert ev.attribute_bin(e[1], e) == 2 and ev.attribute_bin(None, e) is None
    assert ev.attribute_bin_edges({"a": None}) is None


def test_load_attribute_pins_the_file_and_keeps_the_population_only(tmp_path):
    f = tmp_path / "attrs.csv"
    f.write_text("gauge_id,SLOPE_PCT,other\n01010101,2.5,x\n03030303,,x\n05050505,7,x\n07070707,1e-1,x\n"
                 "123456789012345,3,x\n", encoding="utf-8")
    got = ev.load_attribute(f, expected_sha256=_sha(f), column="SLOPE_PCT", population=POP, label="slope")
    assert got == {"01010101": 2.5, "03030303": None, "05050505": 7.0, "07070707": 0.1}
    with pytest.raises(ev.WyRotationEventScoreError, match="slope file"):
        ev.load_attribute(f, expected_sha256="0" * 64, column="SLOPE_PCT", population=POP, label="slope")
    with pytest.raises(ev.WyRotationEventScoreError, match="no column"):
        ev.load_attribute(f, expected_sha256=_sha(f), column="rbi", population=POP, label="slope")
    with pytest.raises(ev.WyRotationEventScoreError, match="lacks 1 population"):
        ev.load_attribute(f, expected_sha256=_sha(f), column="SLOPE_PCT", population=POP + ["09090909"],
                          label="slope")
    dup = tmp_path / "dup.csv"
    dup.write_text("STAID,rbi\n01010101,0.1\n01010101,0.2\n03030303,0.1\n05050505,0.1\n07070707,0.1\n")
    with pytest.raises(ev.WyRotationEventScoreError, match="duplicate"):
        ev.load_attribute(dup, expected_sha256=_sha(dup), column="rbi", population=POP, label="flashiness")
    two = tmp_path / "two.csv"
    two.write_text("STAID,gauge_id,rbi\n01010101,01010101,0.1\n")
    with pytest.raises(ev.WyRotationEventScoreError, match="exactly one id column"):
        ev.load_attribute(two, expected_sha256=_sha(two), column="rbi", population=POP, label="flashiness")
    txt = tmp_path / "txt.csv"
    txt.write_text("STAID,rbi\n01010101,high\n03030303,0.1\n05050505,0.1\n07070707,0.1\n")
    with pytest.raises(ev.WyRotationEventScoreError, match="not numeric"):
        ev.load_attribute(txt, expected_sha256=_sha(txt), column="rbi", population=POP, label="flashiness")


def test_a_matched_pair_is_dropped_whole_when_either_event_touches_a_gap():
    n = 300
    obs = np.ones(n)
    sim = np.ones(n)
    obs[100] = 9.0                # observed event not touching a gap ...
    sim[102] = 9.0                # ... matched to a predicted event touching the run (103, 110): pair dropped
    obs[200] = 9.0                # observed event touching the run (196, 199) ...
    sim[203] = 9.0                # ... matched to a predicted event not touching: pair dropped, no false alarm
    gaps = [(103, 110), (196, 199)]
    oe = ev.build_events(obs, 5.0)
    touch = ev.touches_gap(oe, gaps)
    assert touch == [False, True]
    r = ev.score_basin_year(obs, sim, 5.0, oe, touch, gaps)
    assert (r["H"], r["M"], r["F"]) == (0, 0, 0)
    assert (r["n_pairs_dropped_gap"], r["n_obs_dropped_with_partner"], r["n_sim_dropped_with_partner"],
            r["n_sim_gap_touch"]) == (2, 1, 1, 1)
    with pytest.raises(ev.WyRotationEventScoreError, match="one gap flag"):
        ev.score_basin_year(obs, sim, 5.0, oe, [False], gaps)


def test_matching_before_the_gap_drop_changes_h_in_a_greedy_tie():
    # O0 (hour 100) touches the run (95, 99); O1 (hour 126) does not; the predicted event peaks at 113,
    # 13 h from both. Matching on the full lists takes O0 (tie -> first observed event); that pair is
    # dropped and O1 is a miss. Dropping gap events before matching would have made O1 a hit.
    n = 300
    obs = np.ones(n)
    sim = np.ones(n)
    obs[100] = 9.0
    obs[126] = 9.0
    sim[112:115] = [6.0, 9.0, 6.0]
    gaps = [(95, 99)]
    oe = ev.build_events(obs, 5.0)
    assert oe == [(100, 100, 100, 9.0), (126, 126, 126, 9.0)]
    touch = ev.touches_gap(oe, gaps)
    assert touch == [True, False]
    r = ev.score_basin_year(obs, sim, 5.0, oe, touch, gaps)
    assert (r["H"], r["M"], r["F"], r["n_pairs_dropped_gap"], r["n_sim_dropped_with_partner"]) == (0, 1, 0, 1, 1)
    assert r["miss_obs"] == [1]
    kept_o = [e for e, t in zip(oe, touch) if not t]   # the rejected order: drop first, then match
    assert ev.match_events(kept_o, ev.build_events(sim, 5.0)) == [(0, 0)]


def test_year_start_hours_count_as_a_gap_unless_the_hook_is_off():
    grid = np.ones(100)
    grid[:6] = np.nan             # no issue time in the water year for the first 6 target hours
    grid[6:9] = [6.0, 9.0, 6.0]   # an event right at the start of the water year
    e = ev.build_events(grid, 5.0)
    assert e == [(6, 8, 7, 9.0)]
    assert ev.YEAR_START_HOURS_ARE_GAP is True   # decided (Omri, 2026-12-06): year-start hours are gap hours
    on = ev.grid_gap_runs(grid, lead_hours=6)
    assert on == [(0, 5)] and ev.touches_gap(e, on) == [True]
    off = ev.grid_gap_runs(grid, lead_hours=6, year_start_hours_are_gap=False)
    assert off == [] and ev.touches_gap(e, off) == [False]
    # the event is counted as removed by the year-start gaps alone
    assert ev.year_start_drop_flags(grid, e, ev.touches_gap(e, on), 6) == [True]
    grid2 = grid.copy()
    grid2[9:12] = np.nan          # a second gap run right after the event: not the year start alone
    assert ev.year_start_drop_flags(grid2, e, ev.touches_gap(e, ev.grid_gap_runs(grid2, lead_hours=6)), 6) == [False]


def _history(start: str, end: str, gaps=()):
    from types import SimpleNamespace
    sealing = SimpleNamespace(lead_hours=6, nh_dates={"test_start_date": start, "test_end_date": end})
    return sc.history_valid_mask(sealing, list(gaps), seq_length=ev.SEQ_LENGTH, period="test")


# package v002's gap file lists every hour 2020-10-14 00:00-20:00 (wy_rotation_scoring.HistoryValidMask)
V002_START_GAPS = list(pd.date_range(PKG_FIRST, PKG_FIRST + pd.Timedelta(hours=20), freq="h"))


def test_year_start_end_is_six_hours_except_wy2021():
    assert ev.SEQ_LENGTH == 120
    for awy in (2022, 2023, 2024, 2025):
        first, n = ev.water_year_grid(awy)
        end, rec = ev.year_start_end_from_history(_history(f"01/10/{awy - 1}", f"30/09/{awy}"), first, n, 6)
        assert end == 6 and rec["rule"] == "first lead hours" and rec["first_admissible_target_utc"] is None
    first, n = ev.water_year_grid(2021)
    # no gap at the package start: package start plus the 119 h warm-up, Oct 1 00:00 - Oct 19 04:00, 2020
    end, rec = ev.year_start_end_from_history(_history(PKG_FIRST.strftime("%d/%m/%Y"), "30/09/2021"), first, n, 6)
    assert end == 18 * 24 + 5 == 437
    assert rec["first_admissible_issue_utc"] == "2020-10-18T23:00:00"
    assert rec["first_admissible_target_utc"] == "2020-10-19T05:00:00"
    assert rec["n_history_invalid_issue_hours"] == rec["n_issue_hours_before_first_admissible"] == 119
    assert rec["package_first_hour_is_gap"] is False and rec["warm_up_clipped_at_package_start"] is True


def test_wy2021_year_start_ends_at_the_first_usable_hour_of_package_v002():
    """Omri, 2026-12-08 (re-review O1): the year start ends at the first usable hour, 2020-10-20 02:00 in
    package v002, whose first 21 hours are forcing gaps (140 invalid issue hours), not at index 437."""
    first, n = ev.water_year_grid(2021)
    hist = _history(PKG_FIRST.strftime("%d/%m/%Y"), "30/09/2021", V002_START_GAPS)
    end, rec = ev.year_start_end_from_history(hist, first, n, 6)
    assert end == 19 * 24 + 2 == 458
    assert rec["first_admissible_issue_utc"] == "2020-10-19T20:00:00"
    assert rec["first_admissible_target_utc"] == "2020-10-20T02:00:00"
    assert rec["n_history_invalid_issue_hours"] == rec["n_issue_hours_before_first_admissible"] == 140
    assert rec["package_first_hour_is_gap"] is True
    # an observed event on the first admitted hour is removed by the year start alone; the old end (437)
    # left hours 437-457 a 21 h gap run and counted it as an ordinary gap drop
    issue = pd.to_datetime(np.asarray(hist.positions, dtype="int64"))
    admitted = issue[hist.valid & np.asarray(issue <= pd.Timestamp("2021-09-30 17:00"))]
    grid = np.full(n, np.nan)
    grid[ev.grid_index(admitted.values.astype("datetime64[ns]"), grid_first=first, n_hours=n, lead_hours=6)] = 1.0
    assert int(np.flatnonzero(np.isfinite(grid))[0]) == 458 and np.isfinite(grid[458:]).all()
    grid[458] = 9.0
    grid[700] = 9.0
    events = ev.build_events(grid, 5.0)
    touch = ev.touches_gap(events, ev.grid_gap_runs(grid, lead_hours=6))
    assert touch == [True, False]
    assert ev.year_start_drop_flags(grid, events, touch, end) == [True, False]
    assert ev.year_start_drop_flags(grid, events, touch, 437) == [False, False]


def test_year_start_end_refuses_a_mask_without_a_usable_hour():
    first, n = ev.water_year_grid(2021)
    # the period ends before the first history-valid issue hour (2020-10-19 20:00)
    with pytest.raises(ev.WyRotationEventScoreError, match="no history-valid issue hour"):
        ev.year_start_end_from_history(_history(PKG_FIRST.strftime("%d/%m/%Y"), "18/10/2020", V002_START_GAPS),
                                       first, n, 6)


def test_wy2021_year_start_count_on_a_grid_admitted_by_the_real_history_rule():
    """The WY2021 grid is built with the stage-C admission rule (finite target and a valid 120 h history,
    the history clipped at the package start), not by hand: its first admitted hour is the year-start end,
    and an observed event on that hour is counted as removed by the year-start gaps."""
    from types import SimpleNamespace
    first, n = ev.water_year_grid(2021)
    sealing = SimpleNamespace(lead_hours=6, nh_dates={"test_start_date": PKG_FIRST.strftime("%d/%m/%Y"),
                                                      "test_end_date": "30/09/2021"})
    hist = sc.history_valid_mask(sealing, [], seq_length=ev.SEQ_LENGTH, period="test")
    assert hist.info["warm_up_clipped_at_package_start"] is True
    issue = pd.to_datetime(np.asarray(hist.positions, dtype="int64"))
    last_issue = pd.Timestamp("2021-09-30 23:00") - pd.Timedelta(hours=6)
    admitted_issue = issue[hist.valid & np.asarray(issue <= last_issue)]
    idx = ev.grid_index(admitted_issue.values.astype("datetime64[ns]"), grid_first=first, n_hours=n,
                        lead_hours=6)
    grid = np.full(n, np.nan)
    grid[idx] = 1.0                       # every admitted hour has a finite target here
    first_ok = int(np.flatnonzero(np.isfinite(grid))[0])
    ys_end, _ = ev.year_start_end_from_history(hist, first, n, 6)
    assert first_ok == ys_end == 437
    assert pd.Timestamp(first) + pd.Timedelta(hours=first_ok) == pd.Timestamp("2020-10-19 05:00")
    assert np.isfinite(grid[first_ok:]).all()
    gaps = ev.grid_gap_runs(grid, lead_hours=6)
    assert gaps == [(0, 436)]             # package start and warm-up: one bad run
    grid[437] = 9.0                       # an observed event on the first admitted hour
    grid[600] = 9.0                       # one clear of the start
    grid[900] = 9.0                       # one next to a mid-year gap run
    grid[901:904] = np.nan
    events = ev.build_events(grid, 5.0)
    assert [e[:3] for e in events] == [(437, 437, 437), (600, 600, 600), (900, 900, 900)]
    touch = ev.touches_gap(events, ev.grid_gap_runs(grid, lead_hours=6))
    assert touch == [True, False, True]   # the drops themselves are unchanged by the count
    assert ev.year_start_drop_flags(grid, events, touch, ys_end) == [True, False, False]
    # the earlier end (package start alone) left the warm-up a 119 h gap run: the count was 0 by construction
    assert ev.year_start_drop_flags(grid, events, touch, 318) == [False, False, False]


def test_wy2021_opening_gap_drops_an_event_next_to_it_either_way():
    # WY2021 starts on 2020-10-01 but the package on 2020-10-14 00:00 (issue time): the first target hour
    # the package can fill is 13 * 24 + 6 = 318, and the 318 hours before it are one gap run.
    first, n = ev.water_year_grid(2021)
    issue0 = np.array([wy.PACKAGE_FIRST_HOUR.to_datetime64()], dtype="datetime64[ns]")
    i0 = int(ev.grid_index(issue0, grid_first=first, n_hours=n, lead_hours=6)[0])
    assert i0 == 318
    grid = np.full(n, 1.0)
    grid[:i0] = np.nan
    grid[i0] = 9.0                # its span widened by 1 h reaches i0 - 1: touches the opening run
    grid[i0 + 30] = 9.0           # a separate event later on
    near = ev.build_events(grid, 5.0)
    for flag in (True, False):    # the year-start hook does not change this: the run is longer than 6 h
        g = ev.grid_gap_runs(grid, lead_hours=6, year_start_hours_are_gap=flag)
        assert g[0][1] == i0 - 1
        assert ev.touches_gap(near, g) == [True, False]
    shifted = np.full(n, 1.0)
    shifted[:i0] = np.nan
    shifted[i0 + 2] = 9.0         # two hours later: kept
    assert ev.touches_gap(ev.build_events(shifted, 5.0), ev.grid_gap_runs(shifted, lead_hours=6)) == [False]


def test_near_threshold_window_is_clipped_to_the_grid():
    v = np.array([3.0, np.nan, np.nan])
    assert ev._window_max(v, 2, 2) == 3.0
    assert ev._window_max(np.full(4, np.nan), 1, 2) is None


def test_rates_are_undefined_without_a_denominator():
    assert ev.rates(2, 1, 1) == {"csi": 0.5, "recall": pytest.approx(2 / 3), "precision": pytest.approx(2 / 3)}
    assert ev.rates(0, 0, 3) == {"csi": 0.0, "recall": None, "precision": 0.0}
    assert ev.rates(0, 0, 0) == {"csi": None, "recall": None, "precision": None}


def test_grid_index_places_target_times_and_refuses_off_grid_or_outside():
    first, n = ev.water_year_grid(2022)
    assert n == 8760 and str(first)[:16] == "2021-10-01T00:00"
    issue = np.array(["2021-10-01T00:00", "2021-10-01T03:00", "2022-09-30T17:00"], dtype="datetime64[ns]")
    assert ev.grid_index(issue, grid_first=first, n_hours=n, lead_hours=6).tolist() == [6, 9, 8759]
    with pytest.raises(ev.WyRotationEventScoreError, match="outside"):
        ev.grid_index(np.array(["2022-09-30T18:00"], dtype="datetime64[ns]"), grid_first=first, n_hours=n,
                      lead_hours=6)
    with pytest.raises(ev.WyRotationEventScoreError, match="hourly"):
        ev.grid_index(np.array(["2021-10-02T00:30"], dtype="datetime64[ns]"), grid_first=first, n_hours=n,
                      lead_hours=6)


def test_bootstrap_weights_follow_the_stage_c_sequence_and_are_deterministic():
    w = ev.bootstrap_weights(7, n_boot=50)
    rng = np.random.default_rng(wa.BOOTSTRAP_SEED)
    for i in range(50):
        assert w[i].tolist() == np.bincount(rng.integers(0, 7, 7), minlength=7).tolist()
    assert np.array_equal(w, ev.bootstrap_weights(7, n_boot=50))
    assert (w.sum(axis=1) == 7).all()
    assert wa.BOOTSTRAP_SEED == 20261115 and wa.N_BOOT == 2000


def test_bootstrap_interval_equals_a_plain_loop():
    rng = np.random.default_rng(3)
    arm = rng.integers(0, 6, (6, 3))
    ref = rng.integers(0, 6, (6, 3))
    ref[:, :2] = arm[:, :2]
    ref[:, 0] = np.maximum(arm[:, 0] - 1, 0)
    ref[:, 1] = arm[:, 0] + arm[:, 1] - ref[:, 0]   # same observed events per basin
    mask = np.array([1, 1, 0, 1, 1, 1])
    w = ev.bootstrap_weights(6, n_boot=300)
    got = ev.bootstrap_rate_difference(arm, ref, w, mask)
    for name in ev.RATES:
        diffs = []
        for row in w:
            sa = sum(row[b] * arm[b] for b in range(6) if mask[b])
            sr = sum(row[b] * ref[b] for b in range(6) if mask[b])
            ra, rr = ev.rates(*sa)[name], ev.rates(*sr)[name]
            if ra is not None and rr is not None:
                diffs.append(ra - rr)
        assert got[name]["n_undefined"] == 300 - len(diffs)
        assert got[name]["interval"] == pytest.approx([np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)])


# ============================================================================ thresholds

def _write_inputs(d: Path, *, thr_rows=None, meta_basins=POP):
    d.mkdir(parents=True, exist_ok=True)
    if thr_rows is None:
        thr_rows = [{"STAID": "01010101", "n_usable": 30, "eligible": True, "q2_m3s": Q2, "q5_m3s": Q5},
                    {"STAID": "03030303", "n_usable": 25, "eligible": True, "q2_m3s": Q2, "q5_m3s": Q5},
                    {"STAID": "05050505", "n_usable": 20, "eligible": True, "q2_m3s": Q2, "q5_m3s": Q5}]
    thr = d / "flood_thresholds_by_site.csv"
    pd.DataFrame(thr_rows).to_csv(thr, index=False)
    meta = d / "basin_meta.csv"
    pd.DataFrame([{"STAID": b, "DRAIN_SQKM": AREAS[b], "HUC02": HUC02[b], "STATE": "XX", "frac_snow": SNOW[b]}
                  for b in meta_basins]).to_csv(meta, index=False)
    return thr, meta


def _write_slope(d: Path) -> Path:
    """Basin slope file like the package attributes file: one row outside the population, one NaN."""
    d.mkdir(parents=True, exist_ok=True)
    f = d / "attributes.csv"
    f.write_text("gauge_id,SLOPE_PCT,ELEV\n01010101,4.5,10\n03030303,1.25,20\n05050505,9.0,30\n07070707,,40\n"
                 "09090909,3.0,50\n", encoding="utf-8")
    return f


def _region_map():
    from src.baseline.compact_selection import build_macro_region_map, load_selection_policy

    return build_macro_region_map(load_selection_policy(SELECTION_POLICY))


def test_thresholds_apply_the_floor_and_the_exclusions(tmp_path):
    rows = [{"STAID": "01010101", "n_usable": 30, "q2_m3s": Q2, "q5_m3s": Q5},
            {"STAID": "03030303", "n_usable": 25, "q2_m3s": Q2, "q5_m3s": np.nan},
            {"STAID": "05050505", "n_usable": 14, "q2_m3s": Q2, "q5_m3s": Q5}]
    thr, meta = _write_inputs(tmp_path, thr_rows=rows)
    t = ev.load_thresholds(thr, expected_sha256=_sha(thr), floor_mm_h=FLOOR, basin_meta=meta,
                           basin_meta_sha256=_sha(meta), population=POP, region_map=_region_map())
    r = t["rows"]
    assert r["01010101"]["q2_T_m3s"] == Q2 and not r["01010101"]["q2_floor_lifted"]
    lifted = runoff_mm_per_h_to_discharge_m3s(FLOOR, 800.0)
    assert r["03030303"]["q2_T_m3s"] == pytest.approx(lifted) and r["03030303"]["q2_floor_lifted"]
    assert r["03030303"]["q5_excluded"] == ev.EXCLUDED_NONFINITE and r["03030303"]["q5_T_m3s"] is None
    assert r["05050505"]["q2_excluded"] == ev.EXCLUDED_FEW_YEARS
    assert r["07070707"]["q2_excluded"] == ev.EXCLUDED_NO_ROW and r["07070707"]["n_usable"] is None
    assert r["01010101"]["region"] == "northeast_mid_atlantic" and r["03030303"]["region"] == "southeast"
    assert r["05050505"]["snow"] and not r["01010101"]["snow"]
    assert t["counts"]["q2"] == {"n_scored_line": 2, "n_floor_lifted": 1,
                                 "excluded": {ev.EXCLUDED_FEW_YEARS: 1, ev.EXCLUDED_NO_ROW: 1}}


def test_thresholds_refuse_a_wrong_sha256_or_a_mismatched_population(tmp_path):
    thr, meta = _write_inputs(tmp_path)
    kw = dict(floor_mm_h=FLOOR, basin_meta=meta, basin_meta_sha256=_sha(meta), population=POP,
              region_map=_region_map())
    with pytest.raises(ev.WyRotationEventScoreError, match="threshold file .* sha256"):
        ev.load_thresholds(thr, expected_sha256="0" * 64, **kw)
    with pytest.raises(ev.WyRotationEventScoreError, match="sha256"):
        ev.load_thresholds(thr, expected_sha256=_sha(thr), **{**kw, "basin_meta_sha256": "f" * 64})
    with pytest.raises(ev.WyRotationEventScoreError, match="development population"):
        ev.load_thresholds(thr, expected_sha256=_sha(thr), **{**kw, "population": POP[:3]})
    with pytest.raises(ev.WyRotationEventScoreError, match="floor"):
        ev.load_thresholds(thr, expected_sha256=_sha(thr), **{**kw, "floor_mm_h": -1.0})


def test_thresholds_refuse_a_staid_outside_the_population(tmp_path):
    rows = [{"STAID": "01010101", "n_usable": 30, "q2_m3s": Q2, "q5_m3s": Q5},
            {"STAID": "09090909", "n_usable": 30, "q2_m3s": Q2, "q5_m3s": Q5}]
    thr, meta = _write_inputs(tmp_path, thr_rows=rows)
    with pytest.raises(ev.WyRotationEventScoreError, match="not in the development population"):
        ev.load_thresholds(thr, expected_sha256=_sha(thr), floor_mm_h=FLOOR, basin_meta=meta,
                           basin_meta_sha256=_sha(meta), population=POP, region_map=_region_map())


# ---------------------------------------------------------------- tiered, floored threshold table (2026-12-08)

def _build_script():
    import importlib.util
    import sys

    name = "build_flood_thresholds_for_event_scores"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "build_flood_thresholds.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# one station per tier plus a regional station without a threshold; at FLOOR the floor lifts basin 03's q2
# (lower_confidence, 800 km^2) and nothing else; basin 05's record is below its regional q2, so it is flagged
TIERED_ROWS = [
    ("01010101", "standard", True, "at_site", 30, Q2, Q5, 100.0),
    ("03030303", "lower_confidence", True, "at_site", 12, Q2, Q5, 60.0),
    ("05050505", "regional_estimate", True, "regional_huc02_area_ols", 4, Q2, Q5, 3.0),
    ("07070707", "regional_estimate", False, "none", 2, np.nan, np.nan, 1.0),
]


def _write_tiered(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for b, tier, has, src, nu, q2, q5, rmax in TIERED_ROWS:
        a = AREAS[b]
        rows.append({"STAID": b, "tier": tier, "has_threshold": has, "q_source": src, "n_usable": nu,
                     "DRAIN_SQKM": a, "HUC02": HUC02[b], "area_cls": "x", "q2_m3s": q2, "q5_m3s": q5,
                     "q2_mmh": q2 * 3.6 / a, "q5_mmh": q5 * 3.6 / a, "record_max_m3s": rmax})
    p = d / "flood_thresholds_tiered.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def _write_final(d: Path, floor: float = FLOOR) -> Path:
    """flood_thresholds_final.csv written by the build script's own floor step."""
    bft = _build_script()
    tiered = _write_tiered(d / "tiered")
    bft.apply_floor(tiered, floor, d / "final")
    return d / "final" / bft.FINAL_NAME


# the fixture's final table lifts q2 at 1 of its 3 stations with a threshold: far above the 3 % limit, so the
# helpers accept that share explicitly (the share check itself is tested below)
FIXTURE_LIFT_SHARE = 1 / 3


def _load_final(thr, meta, floor=FLOOR, population=POP, **kw):
    kw.setdefault("accept_lift_share", FIXTURE_LIFT_SHARE)
    return ev.load_thresholds(thr, expected_sha256=_sha(thr), floor_mm_h=floor, basin_meta=meta,
                              basin_meta_sha256=_sha(meta), population=population, region_map=_region_map(), **kw)


def _read_final(thr) -> pd.DataFrame:
    return pd.read_csv(thr, dtype={"STAID": str, "HUC02": str}, float_precision="round_trip")


def test_final_table_keeps_every_tier_and_takes_the_floor_from_the_table(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    t = _load_final(thr, meta)
    r = t["rows"]
    assert t["format"] == ev.THRESHOLD_FORMAT_FINAL and t["table_floor_mm_h"] == FLOOR
    assert "not applied again" in t["floor_applied_by"]
    # no 15-year drop: the 12-year and 4-year stations are scored
    assert {b: r[b]["tier"] for b in POP} == {"01010101": "standard", "03030303": "lower_confidence",
                                             "05050505": "regional_estimate", "07070707": "regional_estimate"}
    for b in ("01010101", "03030303", "05050505"):
        assert r[b]["q2_excluded"] is None and r[b]["q5_excluded"] is None
    lifted = runoff_mm_per_h_to_discharge_m3s(FLOOR, 800.0)
    assert r["03030303"]["q2_T_m3s"] == pytest.approx(lifted, rel=1e-12) and r["03030303"]["q2_floor_lifted"]
    assert r["03030303"]["q2_own_m3s"] == Q2 and r["03030303"]["q5_T_m3s"] == Q5
    assert r["01010101"]["q2_T_m3s"] == Q2 and not r["01010101"]["q2_floor_lifted"]
    assert r["05050505"]["flag_record_below_q2"] and r["05050505"]["q_source"] == "regional_huc02_area_ols"
    assert not r["01010101"]["flag_record_below_q2"]
    assert r["07070707"]["q2_excluded"] == ev.EXCLUDED_NO_THRESHOLD and r["07070707"]["q2_T_m3s"] is None
    c = t["counts"]
    # the lift count is the table's lift, not a second floor that finds nothing left to lift
    assert c["q2"]["n_floor_lifted"] == 1 and c["q5"]["n_floor_lifted"] == 0
    assert c["q2"]["n_floor_lifted_by_tier"] == {"standard": 0, "lower_confidence": 1, "regional_estimate": 0}
    assert c["q2"]["n_scored_by_tier"] == {"standard": 1, "lower_confidence": 1, "regional_estimate": 1}
    assert c["q2"]["n_scored_flagged"] == 1
    assert c["q2"]["excluded"] == {ev.EXCLUDED_NO_THRESHOLD: 1}


def test_final_table_refuses_a_different_floor_instead_of_flooring_again(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    with pytest.raises(ev.WyRotationEventScoreError, match="floored at 0.05 mm/h, but floor_mm_h is 0.02"):
        _load_final(thr, meta, floor=0.02)


def test_final_table_refuses_an_area_that_differs_from_basin_meta(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    m = pd.read_csv(meta, dtype={"STAID": str, "HUC02": str})
    m.loc[m.STAID == "01010101", "DRAIN_SQKM"] = 121.0
    m.to_csv(meta, index=False)
    with pytest.raises(ev.WyRotationEventScoreError, match="basin 01010101: the threshold table's DRAIN_SQKM"):
        _load_final(thr, meta)


def test_final_table_refuses_a_threshold_that_is_not_max_of_raw_and_floor(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    f = _read_final(thr)
    f.loc[f.STAID == "01010101", "q5_m3s"] = Q5 * 1.01
    f.to_csv(thr, index=False)
    with pytest.raises(ev.WyRotationEventScoreError, match="basin 01010101 q5: .* not floored as this module"):
        _load_final(thr, meta)
    f.loc[f.STAID == "01010101", "q5_m3s"] = Q5
    f.loc[f.STAID == "01010101", "q5_lifted"] = True     # a lift on a value well above the floor
    f.to_csv(thr, index=False)
    with pytest.raises(ev.WyRotationEventScoreError, match="basin 01010101 q5"):
        _load_final(thr, meta)


def test_final_table_refuses_inconsistent_rows(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    base = _read_final(thr)

    def stray_value(f):
        f.loc[f.STAID == "07070707", "q2_m3s"] = 1.0

    def unknown_tier(f):
        f["tier"] = f["tier"].replace("standard", "gold")

    def two_floors(f):
        f["floor_mmh"] = [FLOOR, FLOOR, 0.02, FLOOR]

    def not_bool(f):
        f["has_threshold"] = f["has_threshold"].astype(int).replace(0, 2)

    def flag_outside_regional(f):
        f.loc[f.STAID == "01010101", "flag_record_below_q2"] = True

    for edit, msg in ((stray_value, "without a threshold but with a value"), (unknown_tier, "unknown tier"),
                      (two_floors, "not one positive value"), (not_bool, "not a True/False column"),
                      (flag_outside_regional, "outside the regional_estimate tier")):
        f = base.copy()
        edit(f)
        f.to_csv(thr, index=False)
        with pytest.raises(ev.WyRotationEventScoreError, match=msg):
            _load_final(thr, meta)


def test_an_unfloored_tiered_table_or_an_unknown_table_is_refused(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    tiered = _write_tiered(tmp_path / "t")
    with pytest.raises(ev.WyRotationEventScoreError, match="apply-floor"):
        _load_final(tiered, meta)
    other = tmp_path / "other.csv"
    pd.DataFrame({"STAID": ["01010101"], "q2": [1.0]}).to_csv(other, index=False)
    with pytest.raises(ev.WyRotationEventScoreError, match="neither flood_thresholds_final.csv nor"):
        _load_final(other, meta)


def test_tier_subsets_are_groups_for_the_final_table_only(tmp_path):
    thr_old, meta = _write_inputs(tmp_path / "in")
    old = ev.load_thresholds(thr_old, expected_sha256=_sha(thr_old), floor_mm_h=FLOOR, basin_meta=meta,
                             basin_meta_sha256=_sha(meta), population=POP, region_map=_region_map())
    assert old["format"] == ev.THRESHOLD_FORMAT_BY_SITE and old["table_floor_mm_h"] is None
    assert all(r["tier"] is None and r["flag_record_below_q2"] is None for r in old["rows"].values())
    assert "n_scored_by_tier" not in old["counts"]["q2"]
    assert not set(ev.TIER_GROUPS) & set(ev.group_members(old["rows"], ["southeast"]))
    new = _load_final(_write_final(tmp_path), meta)
    g = ev.group_members(new["rows"], ["southeast"])
    assert g["national"] == set(POP)
    assert g["national:without_lower_confidence"] == {"01010101", "05050505", "07070707"}
    assert g["national:without_regional_estimate"] == {"01010101", "03030303"}
    assert g["national:standard_only"] == {"01010101"}


def test_freeze_on_the_final_table_records_its_format_and_carries_the_tiers(world):
    thr = _write_final(world["root"] / "final_inputs")
    out = world["root"] / "out" / "frozen_final"
    r = _freeze(world, out, thresholds_path=thr, thresholds_sha256=_sha(thr), accept_lift_share=FIXTURE_LIFT_SHARE)
    c = r["manifest"]["constants"]
    assert c["threshold_format"] == ev.THRESHOLD_FORMAT_FINAL and c["table_floor_mm_h"] == FLOOR
    assert c["min_usable_years"] is None
    rec = json.loads((out / ev.FROZEN_THRESHOLDS_JSON).read_text(encoding="utf-8"))
    assert rec["threshold_format"] == ev.THRESHOLD_FORMAT_FINAL and rec["min_usable_years"] is None
    assert rec["rows"]["05050505"]["tier"] == "regional_estimate"
    assert rec["rows"]["05050505"]["flag_record_below_q2"] is True
    csv = pd.read_csv(out / ev.FROZEN_THRESHOLDS_CSV, dtype={"STAID": str})
    assert dict(zip(csv.STAID, csv.tier)) == {row[0]: row[1] for row in TIERED_ROWS}
    frozen_rows = ev.load_frozen(out, r["manifest_sha256"])["thresholds"]["rows"]
    assert "national:standard_only" in ev.group_members(frozen_rows, [])

# ============================================================================ synthetic package

def _flow(basin: str, times: pd.DatetimeIndex) -> np.ndarray:
    """Package flow (m^3/s) at ``times``: base 1 with a 3 h bump every 80 h."""
    i = POP.index(basin)
    h = ((times - PKG_FIRST) // pd.Timedelta(hours=1)).to_numpy() - (10 + 7 * i)
    q = np.ones(len(times))
    k, pos = np.divmod(h, PERIOD_H)
    height = np.asarray(HEIGHTS)[k % len(HEIGHTS)]
    for p, f in ((0, 0.6), (1, 1.0), (2, 0.7)):
        sel = (h >= 0) & (pos == p)
        q[sel] = height[sel] * f
    return q


def _write_package(data_dir: Path) -> None:
    ts = data_dir / "time_series"
    ts.mkdir(parents=True, exist_ok=True)
    (data_dir / "masks").mkdir(exist_ok=True)
    (data_dir / sc.GAP_TIMESTAMPS_RELATIVE).write_bytes(PKG_GAPS_BYTES)
    dates = pd.date_range(PKG_FIRST, PKG_LAST, freq="h")
    for b in POP:
        q = _flow(b, dates)
        target = np.full(len(dates), np.nan)
        target[:-6] = 3.6 * q[6:] / AREAS[b]
        if b == "01010101":
            target[dates.isin(NAN_BLOCK_01)] = np.nan
        if b == "07070707":
            target[(dates >= NO_TARGET_07[0]) & (dates <= NO_TARGET_07[1])] = np.nan
        xr.Dataset({TARGET: (("date",), target), "qobs_m3s": (("date",), q)},
                   coords={"date": dates}).to_netcdf(ts / f"{b}.nc")


def _expected_admitted(basin: str, cycle: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Target-time grid of the cycle's water year and the analytic admitted mask."""
    awy = wa.assessment_wy(cycle)
    grid = pd.date_range(pd.Timestamp(f"{awy - 1}-10-01 00:00"), pd.Timestamp(f"{awy}-09-30 23:00"), freq="h")
    issue = grid - pd.Timedelta(hours=6)
    first_issue = PKG_FIRST if cycle == 1 else pd.Timestamp(f"{awy - 1}-10-01 00:00")
    ok = np.asarray(issue >= first_issue)
    ok &= ~np.asarray((issue >= GAP_HOUR) & (issue <= GAP_HOUR + pd.Timedelta(hours=119)))
    ok &= np.asarray(issue - pd.Timedelta(hours=119) >= PKG_FIRST)  # history clipped at the package start
    if basin == "01010101":
        ok &= ~np.asarray(issue.isin(NAN_BLOCK_01))
    if basin == "07070707":
        ok &= ~np.asarray((issue >= NO_TARGET_07[0]) & (issue <= NO_TARGET_07[1]))
    return grid, ok


def _loop_events(q: np.ndarray, ok: np.ndarray, t: float, flagged: bool = False):
    """Plain-loop event rule and gap rule (independent of the module). With ``flagged``, the full event
    list as (start, end, peak, touches_gap) instead of (kept, dropped)."""
    n = len(q)
    runs_, i = [], 0
    while i < n:
        if ok[i] and q[i] >= t:
            j = i
            while j + 1 < n and ok[j + 1] and q[j + 1] >= t:
                j += 1
            runs_.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, b in runs_:
        if merged and a - merged[-1][1] - 1 < 24:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    gaps, i = [], 0
    while i < n:
        if not ok[i]:
            j = i
            while j + 1 < n and not ok[j + 1]:
                j += 1
            if j - i + 1 >= 3:
                gaps.append((i, j))
            i = j + 1
        else:
            i += 1
    kept, dropped, full = [], [], []
    for a, b in merged:
        peak = max(range(a, b + 1), key=lambda k: (q[k] if ok[k] else -1, -k))
        touch = any(g0 <= b + 1 and g1 >= a - 1 for g0, g1 in gaps)
        (dropped if touch else kept).append((a, b, peak))
        full.append((a, b, peak, touch))
    return full if flagged else (kept, dropped)


@pytest.fixture(scope="module", autouse=True)
def _matplotlib_rc_from_file():
    """The figures of this module are drawn with matplotlib's settings as read at import (rcParamsOrig): another
    module imported earlier in the same pytest process can change the global rcParams (for example
    sweep_v1_review_rendering at import), which changes the PNG bytes the development regression test pins."""
    import matplotlib

    rc = {k: v for k, v in matplotlib.rcParamsOrig.items() if k != "backend"}
    with matplotlib.rc_context(rc):
        yield


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Contract, package, inputs and the module patches shared by the integration tests."""
    root = tmp_path_factory.mktemp("evroot")
    contract = wy.write_split_contract(root / "split_contract_v001.json", wy.build_split_contract())
    data_dir = root / "package"
    _write_package(data_dir)
    thr, meta = _write_inputs(root / "inputs")
    slope = _write_slope(root / "inputs")
    mp = pytest.MonkeyPatch()
    mp.setattr(nre, "_read_run_config", _safe_read_run_config)
    mp.setattr(ev.wy, "verify_basin_population", lambda contract, project_root: list(POP))
    yield {"root": root, "contract": contract, "data_dir": data_dir, "thr": thr, "meta": meta, "slope": slope,
           "mp": mp}
    mp.undo()


def _freeze(world, out, **kw):
    args = dict(project_root=world["root"], contract_path=world["contract"], data_dir=world["data_dir"],
                thresholds_path=world["thr"], thresholds_sha256=_sha(world["thr"]), floor_mm_h=FLOOR,
                basin_meta=world["meta"], basin_meta_sha256=_sha(world["meta"]), out_dir=out,
                slope_path=world["slope"], slope_sha256=_sha(world["slope"]),
                selection_policy=SELECTION_POLICY, workers=1)
    args.update(kw)
    return ev.freeze(**args)


@pytest.fixture(scope="module")
def frozen(world):
    def no_predictions(*a, **k):
        raise AssertionError("freeze opened a prediction")

    mp = pytest.MonkeyPatch()
    mp.setattr(sc, "sealed_period_series", no_predictions)
    mp.setattr(sc, "load_period_results", no_predictions)
    try:
        r = _freeze(world, world["root"] / "out" / "frozen")
    finally:
        mp.undo()
    return {"dir": world["root"] / "out" / "frozen", **r}


# ============================================================================ freeze

def test_freeze_writes_the_frozen_files_and_a_manifest_citing_them(frozen):
    d, m = frozen["dir"], frozen["manifest"]
    assert frozen["manifest_sha256"] == _sha(d / ev.FROZEN_MANIFEST)
    names = {ev.FROZEN_THRESHOLDS_JSON, ev.FROZEN_THRESHOLDS_CSV, ev.FROZEN_COUNTS_CSV, ev.FROZEN_ATTRIBUTES_CSV} | {
        ev.FROZEN_EVENTS_TEMPLATE.format(cycle=k) for k in range(1, 6)}
    assert set(m["outputs"]) == names
    for name, sha in m["outputs"].items():
        assert _sha(d / name) == sha
    # the manifest is written last
    assert all((d / ev.FROZEN_MANIFEST).stat().st_mtime_ns >= (d / n).stat().st_mtime_ns for n in names)
    assert m["population"]["n_basins"] == 4 and m["constants"]["floor_mm_h"] == FLOOR
    assert m["constants"]["merge_gap_h"] == 24 and m["constants"]["match_tau_h"] == 6
    assert m["status_counts_per_cycle"]["2"] == {ev.STATUS_NO_FINITE_TARGET: 1, ev.STATUS_SCORED: 3}
    assert m["inputs"]["gap_timestamps_sha256"] == hashlib.sha256(PKG_GAPS_BYTES).hexdigest()


def test_freeze_pins_the_attribute_files_and_fixes_the_bins(world, frozen):
    m = frozen["manifest"]
    assert m["inputs"]["slope"] == {"path": str(world["slope"]), "sha256": _sha(world["slope"]),
                                    "column": "SLOPE_PCT"}
    assert m["inputs"]["flashiness"] is None
    edges = m["constants"]["attribute_bin_edges"]
    assert edges["area"] == pytest.approx(list(np.percentile(list(AREAS.values()), [20, 40, 60, 80])))
    assert edges["slope"] == pytest.approx(list(np.percentile([4.5, 1.25, 9.0], [20, 40, 60, 80])))
    assert edges["flashiness"] is None
    assert m["attribute_n_missing"] == {"area": 0, "slope": 1, "flashiness": None}
    assert m["constants"]["official_attributes"] == ["area"] and m["constants"]["min_hits_timing"] == 30
    t = pd.read_csv(frozen["dir"] / ev.FROZEN_ATTRIBUTES_CSV, dtype={"STAID": str}).set_index("STAID")
    assert list(t.index) == POP                      # the non-population row is not kept
    assert t["area"].to_dict() == AREAS
    assert t.loc["07070707", "slope"] != t.loc["07070707", "slope"]   # NaN, no bin
    assert t.loc["07070707", "slope_bin"] != t.loc["07070707", "slope_bin"]
    assert [ev.attribute_bin(AREAS[b], edges["area"]) for b in POP] == t["area_bin"].tolist()
    assert t["flashiness"].isna().all()


def test_freeze_refuses_an_unpinned_or_wrong_attribute_file_before_writing(world, tmp_path):
    out = world["root"] / "out" / "frozen_bad_attr"
    flash = tmp_path / "rbi.csv"
    flash.write_text("STAID,rbi\n" + "".join(f"{b},0.3\n" for b in POP))
    with pytest.raises(ev.WyRotationEventScoreError, match="give both or neither"):
        _freeze(world, out, flashiness_path=flash)
    with pytest.raises(ev.WyRotationEventScoreError, match="give both or neither"):
        _freeze(world, out, flashiness_sha256=_sha(flash))
    with pytest.raises(ev.WyRotationEventScoreError, match="slope file"):
        _freeze(world, out, slope_sha256="2" * 64)
    with pytest.raises(ev.WyRotationEventScoreError, match="flashiness file"):
        _freeze(world, out, flashiness_path=flash, flashiness_sha256="2" * 64)
    with pytest.raises(ev.WyRotationEventScoreError, match="slope file needs its sha256"):
        _freeze(world, out, slope_sha256="")
    assert not out.exists()


def test_frozen_observed_events_equal_a_plain_loop_on_the_package_flows(frozen):
    thr = json.loads((frozen["dir"] / ev.FROZEN_THRESHOLDS_JSON).read_text())["rows"]
    counts = pd.read_csv(frozen["dir"] / ev.FROZEN_COUNTS_CSV, dtype={"group": str})
    n_dropped = 0
    for k in range(1, 6):
        rec = json.loads((frozen["dir"] / ev.FROZEN_EVENTS_TEMPLATE.format(cycle=k)).read_text())
        assert rec["water_year"] == 2020 + k and rec["n_grid_hours"] in (8760, 8784)
        ys_end = 437 if k == 1 else 6     # WY2021: package start plus the 119 h warm-up (the fixture has no
        assert rec["year_start_end_h"] == ys_end  # gap at the package start; package v002 gives 458, O1)
        ys = rec["year_start"]
        assert ys["year_start_end_h"] == ys_end and ys["package_first_hour_is_gap"] is False
        if k == 1:                        # (later years: the fixture's mid-year gap adds invalid hours)
            assert ys["n_history_invalid_issue_hours"] == ys["n_issue_hours_before_first_admissible"] == 119
        else:
            assert ys["n_issue_hours_before_first_admissible"] == 0
        assert ys["first_admissible_target_utc"] == ("2020-10-19T05:00:00" if k == 1 else None)
        assert frozen["manifest"]["year_start"][str(k)] == ys
        n_ys_cycle = {line: 0 for line in ev.LINES}
        for b in POP:
            e = rec["basins"][b]
            if b == "07070707" and k == 2:
                assert e == {"status": ev.STATUS_NO_FINITE_TARGET}
                assert rec["no_finite_target"] == ["07070707"]
                continue
            grid, ok = _expected_admitted(b, k)
            assert e["status"] == ev.STATUS_SCORED and e["area_km2"] == pytest.approx(AREAS[b], rel=1e-9)
            assert e["n_admitted"] == int(ok.sum())
            q = _flow(b, grid)
            for line in ev.LINES:
                t = thr[b][f"{line}_T_m3s"]
                if t is None:
                    assert e["lines"][line] is None
                    continue
                full = _loop_events(q, ok, t, flagged=True)
                fl = e["lines"][line]
                assert [tuple(x[:3]) for x in fl["events"]] == [x[:3] for x in full]
                assert fl["gap_touch"] == [x[3] for x in full]
                assert [x[3] for x in fl["events"]] == pytest.approx([q[x[2]] for x in full])
                assert fl["n_dropped"] == sum(x[3] for x in full)
                assert fl["n_kept"] == len(full) - fl["n_dropped"]
                n_dropped += fl["n_dropped"]
                # removed by the year-start gaps alone: touches a gap, but none once the hours before the
                # year-start end are not bad (the history blanking after it stays bad)
                ok2 = ok.copy()
                ok2[:ys_end] = True
                runs2 = [g for g in ev.bad_runs(~ok2)]
                n_ys = sum(1 for x in full if x[3] and not any(g0 <= x[1] + 1 and g1 >= x[0] - 1 for g0, g1 in runs2))
                assert fl["n_dropped_year_start"] == n_ys
                n_ys_cycle[line] += n_ys
        for line in ev.LINES:
            row = counts[(counts.line == line) & (counts.group == "national") & (counts.cycle == k)]
            assert int(row.n_dropped_year_start.iloc[0]) == n_ys_cycle[line]
    assert n_dropped >= 2  # basin 01's missing block drops its WY2022 bump on both lines


def test_frozen_counts_flag_cells_under_thirty_events(frozen):
    counts = pd.read_csv(frozen["dir"] / ev.FROZEN_COUNTS_CSV)
    nat = counts[(counts.group == "national") & (counts.line == "q2")]
    assert (nat.n_events >= 30).all() and (nat.n_basins == 3).all()
    assert counts.below_min_events.any()
    assert frozen["manifest"]["n_small_cells"] == int(counts.below_min_events.sum())
    snow = counts[(counts.group == "snow") & (counts.line == "q2")]
    assert (snow.n_basins == 1).all()  # 05050505 is the only basin with frac_snow >= 0.3
    q5_south = counts[(counts.group == "region:southeast") & (counts.line == "q5")]
    assert q5_south.below_min_events.all()  # one basin, about 22 five-year events a year


def test_freeze_is_written_once(world, frozen):
    with pytest.raises(ev.WyRotationEventScoreError, match="written once"):
        _freeze(world, frozen["dir"])


def test_freeze_refuses_a_wrong_threshold_sha256_before_writing(world):
    out = world["root"] / "out" / "frozen_bad_sha"
    with pytest.raises(ev.WyRotationEventScoreError, match="threshold file"):
        _freeze(world, out, thresholds_sha256="1" * 64)
    assert not out.exists()


def test_freeze_refuses_a_basin_without_a_package_series(world, tmp_path_factory):
    d = tmp_path_factory.mktemp("pkg_missing")
    _write_package(d)
    (d / "time_series" / "05050505.nc").unlink()
    with pytest.raises(ev.WyRotationEventScoreError, match="no package NetCDF"):
        _freeze(world, world["root"] / "out" / "frozen_missing_pkg", data_dir=d)


def test_freeze_refuses_an_output_folder_outside_the_project_root(world, tmp_path):
    with pytest.raises(ev.WyRotationEventScoreError, match="not below the project root"):
        _freeze(world, tmp_path / "elsewhere")


def test_parallel_freeze_writes_the_same_files(world, frozen):
    out = world["root"] / "out" / "frozen_parallel"
    r = _freeze(world, out, workers=2)
    for name, sha in frozen["manifest"]["outputs"].items():
        assert r["manifest"]["outputs"][name] == sha


# ============================================================================ score

RUNS = ("base", "l0.5", "l2", "l8")
ROLE_EVAL = {"base_nse": ("base", 1), "base_flood": ("base", 2), "magw_nse": ("l2", 1), "magw_flood": ("l8", 2)}
for _lam, _name in ((0.5, "l0.5"), (2.0, "l2"), (8.0, "l8")):
    ROLE_EVAL[wa.lambda_role(_lam, "nse")] = (_name, 1)
    ROLE_EVAL[wa.lambda_role(_lam, "flood")] = (_name, 2)
FACTOR = {("base", 1): 0.75, ("base", 2): 0.95, ("l0.5", 1): 0.8, ("l0.5", 2): 1.0, ("l2", 1): 0.85,
          ("l2", 2): 1.05, ("l8", 1): 0.9, ("l8", 2): 1.2}


def _sim_m3s(run: str, epoch: int, basin: str, cycle: int, obs: np.ndarray) -> np.ndarray:
    seed = 7 * RUNS.index(run) + 3 * epoch + 11 * POP.index(basin) + 101 * cycle
    rng = np.random.default_rng(seed)
    sim = obs * FACTOR[(run, epoch)] * (0.55 + 0.9 * rng.random(obs.size))
    fa = rng.choice(obs.size, size=12, replace=False)
    sim[fa] = 20.0
    return sim


class FakeNH:
    """Stands in for the stage-C reading code: admitted series rebuilt from the package (NH's observed
    series equals the package target) with a synthetic prediction per (run, epoch)."""

    def __init__(self, world):
        self.world = world
        self.ctx = ev._FreezeContext(world["root"], world["contract"], world["data_dir"])
        self.cache = {}
        self.obs_edit = None
        self.sim_edit = None
        self.area_excluded = []
        self.sim_nan = False

    def base(self, basin, cycle, area):
        key = (basin, cycle)
        if key not in self.cache:
            from src.baseline import wy_rotation_runs as rot

            c = self.ctx.cycles[cycle]
            dates, values = rot.read_admissible_period_targets(rot.package_series_path(self.ctx.data_dir, basin),
                                                               sealing=c["sealing"], target=TARGET, period="test")
            adm = np.isfinite(values) & c["history"].at(dates)
            self.cache[key] = (dates[adm], runoff_mm_per_h_to_discharge_m3s(values[adm], area))
        return self.cache[key]

    def __call__(self, *, run_dir, period, epoch, package_root, basin_ids, target_variable, lead_hours):
        assert period == "test" and target_variable == TARGET and lead_hours == 6
        cfg = _safe_read_run_config(run_dir)
        cycle, run = int(cfg[nre.ROTATION_CYCLE_CONFIG_KEY]), cfg["fake_run"]
        series = {}
        for b in basin_ids:
            if b in self.area_excluded:
                continue
            area = self.frozen_area[(b, cycle)]
            dates, obs = self.base(b, cycle, area)
            obs = np.array(obs, dtype=np.float64)
            if self.obs_edit:
                obs = self.obs_edit(b, cycle, obs)
            sim = _sim_m3s(run, epoch, b, cycle, obs)
            if self.sim_edit:
                sim = self.sim_edit(run, epoch, b, cycle, dates, sim)
            if self.sim_nan:
                sim[0] = np.nan
            series[b] = sc.SealedBasinSeries(basin_id=b, freq="1h", area_km2=area, dates=dates, obs_m3s=obs,
                                             sim_m3s=sim, n_total=dates.size, n_admitted=dates.size,
                                             n_sim_nonfinite_at_admitted=int((~np.isfinite(sim)).sum()),
                                             sealed_metrics={})
        return {"sealed": {"area_derivation_excluded": [{"basin_id": b, "freq": "1h", "reason": "x"}
                                                        for b in self.area_excluded]},
                "series": series, "results_keys": sorted(basin_ids)}


def _stage_c(world, cycle: int, *, seq_length=120, results_sha_edit=None, g1=None, g3=None) -> Path:
    """NH run folders (config + a result-file stand-in) and a stage-C summary for one cycle."""
    base = world["root"] / "stagec" / f"c{cycle}_s{seq_length}_{results_sha_edit}_{g1}_{g3}"
    if (base / "assessment_scores.json").is_file():
        return base / "assessment_scores.json"
    receipts, shas = {}, {}
    for run in RUNS:
        nh = base / run / "runs" / "exp"
        nh.mkdir(parents=True)
        cfg = {"dataset": "flashnh", nre.SPLIT_CONTRACT_CONFIG_KEY: Path(world["contract"]).as_posix(),
               nre.ROTATION_CYCLE_CONFIG_KEY: cycle, "data_dir": Path(world["data_dir"]).as_posix(),
               "seq_length": seq_length, "predict_last_n": 1, "fake_run": run}
        (nh / "config.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        for epoch in (1, 2):
            p = period_results_path(nh, "test", epoch)
            p.parent.mkdir(parents=True)
            p.write_bytes(pickle.dumps({"run": run, "epoch": epoch, "cycle": cycle}))
            shas[(run, epoch)] = _sha(p)
        receipts[f"wyrot-c{cycle}-{run}"] = {"nh_run_dir": str(nh)}
    roles = {}
    for role, (run, epoch) in ROLE_EVAL.items():
        sha = shas[(run, epoch)]
        if results_sha_edit == role:
            sha = "0" * 64
        roles[role] = {"run_id": f"wyrot-c{cycle}-{run}", "epoch": epoch,
                       "per_basin": {"file": "x", "results_sha256": sha, "sha256": "y"}}
    no_target = ["07070707"] if cycle == 2 else []
    summary = {"cycle": cycle, "water_year": 2020 + cycle, "population_basin_ids": list(POP),
               "population_sha256": wa.population_sha256(POP), "n_population": len(POP),
               "gates": {"G1_missing_explained": no_target if g1 is None else g1,
                         "G3_area_excluded": [] if g3 is None else g3},
               "run_receipts": receipts, "roles": roles,
               "evaluations": [{"run_id": f"wyrot-c{cycle}-{r}", "epoch": e} for r in RUNS for e in (1, 2)]}
    path = base / "assessment_scores.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def fake_nh(world, frozen):
    fake = FakeNH(world)
    fake.frozen_area = {}
    for k in range(1, 6):
        rec = json.loads((frozen["dir"] / ev.FROZEN_EVENTS_TEMPLATE.format(cycle=k)).read_text())
        for b, e in rec["basins"].items():
            if e["status"] == ev.STATUS_SCORED:
                fake.frozen_area[(b, k)] = e["area_km2"]
    mp = pytest.MonkeyPatch()
    mp.setattr(sc, "sealed_period_series", fake)
    mp.setattr(wa, "_load_assessment", lambda path: (json.loads(Path(path).read_text()), {}))
    yield fake
    mp.undo()
    fake.obs_edit, fake.sim_edit, fake.area_excluded, fake.sim_nan = None, None, [], False


def _ack(frozen):
    return frozen["manifest"]["outputs"][ev.FROZEN_COUNTS_CSV]


def _score(world, frozen, cycle, out, **kw):
    args = dict(cycle=cycle, frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                assessment_scores=_stage_c(world, cycle), out_dir=out, project_root=world["root"],
                small_cells_ack=_ack(frozen))
    args.update(kw)
    if "assessment_scores_sha256" not in args:
        args["assessment_scores_sha256"] = _sha(args["assessment_scores"])
    return ev.score_cycle(**args)


@pytest.fixture(scope="module")
def scored(world, frozen, fake_nh):
    out = world["root"] / "out" / "scores"
    return {k: _score(world, frozen, k, out) for k in range(1, 6)}


def test_score_refuses_small_cells_without_the_acknowledgement(world, frozen, fake_nh):
    with pytest.raises(ev.WyRotationEventScoreError, match="fewer than 30"):
        _score(world, frozen, 1, world["root"] / "out" / "s_noack", small_cells_ack=None)
    with pytest.raises(ev.WyRotationEventScoreError, match="fewer than 30"):
        _score(world, frozen, 1, world["root"] / "out" / "s_badack", small_cells_ack="a" * 64)


def test_score_refuses_a_wrong_frozen_manifest_or_a_changed_frozen_file(world, frozen, fake_nh, tmp_path):
    with pytest.raises(ev.WyRotationEventScoreError, match="frozen manifest"):
        _score(world, frozen, 1, tmp_path, frozen_manifest_sha256="2" * 64)
    copy_dir = world["root"] / "out" / "frozen_tampered"
    copy_dir.mkdir()
    for p in frozen["dir"].iterdir():
        (copy_dir / p.name).write_bytes(p.read_bytes())
    name = ev.FROZEN_EVENTS_TEMPLATE.format(cycle=3)
    rec = json.loads((copy_dir / name).read_text())
    rec["basins"]["01010101"]["lines"]["q2"]["events"].pop()
    (copy_dir / name).write_text(json.dumps(rec))
    with pytest.raises(ev.WyRotationEventScoreError, match=f"frozen file {name}"):
        _score(world, frozen, 3, tmp_path, frozen_dir=copy_dir)


def test_score_checks_the_stage_c_sha256_before_reading_anything(world, frozen, fake_nh, tmp_path, monkeypatch):
    def no_read(*a, **k):
        raise AssertionError("read before the stage-C sha256 check")

    monkeypatch.setattr(wa, "_load_assessment", no_read)
    monkeypatch.setattr(ev, "load_frozen", no_read)
    with pytest.raises(ev.WyRotationEventScoreError, match="stage-C score file .* has sha256"):
        _score(world, frozen, 1, tmp_path, assessment_scores_sha256="4" * 64)
    with pytest.raises(ev.WyRotationEventScoreError, match="an expected sha256"):
        _score(world, frozen, 1, tmp_path, assessment_scores_sha256=None)
    with pytest.raises(ev.WyRotationEventScoreError, match="not found"):
        _score(world, frozen, 1, tmp_path, assessment_scores=tmp_path / "none.json",
               assessment_scores_sha256="4" * 64)


def test_score_refuses_a_result_file_whose_sha256_differs_from_stage_c(world, frozen, fake_nh, tmp_path):
    path = _stage_c(world, 1, results_sha_edit="magw_flood")
    with pytest.raises(ev.WyRotationEventScoreError, match="sha256"):
        _score(world, frozen, 1, tmp_path, assessment_scores=path)


def test_score_refuses_stage_c_gates_that_differ_from_the_frozen_ones(world, frozen, fake_nh, tmp_path):
    with pytest.raises(ev.WyRotationEventScoreError, match="explained-missing"):
        _score(world, frozen, 1, tmp_path, assessment_scores=_stage_c(world, 1, g1=["07070707"]))
    with pytest.raises(ev.WyRotationEventScoreError, match="area exclusions"):
        _score(world, frozen, 1, tmp_path, assessment_scores=_stage_c(world, 1, g3=["01010101"]))


def test_score_refuses_another_history_length(world, frozen, fake_nh, tmp_path):
    with pytest.raises(ev.WyRotationEventScoreError, match="seq_length"):
        _score(world, frozen, 1, tmp_path, assessment_scores=_stage_c(world, 1, seq_length=336))


def test_score_refuses_result_file_observations_beyond_the_tolerance(world, frozen, fake_nh, tmp_path):
    def raise_one_hour(b, cycle, obs):
        if b == "05050505":
            obs = obs.copy()
            obs[int(np.argmin(obs))] = 99.0   # a new above-threshold hour
        return obs

    fake_nh.obs_edit = raise_one_hour
    try:
        with pytest.raises(ev.WyRotationEventScoreError, match="beyond a relative"):
            _score(world, frozen, 4, tmp_path)
    finally:
        fake_nh.obs_edit = None


def test_score_tolerates_float32_rounding_of_the_observations(world, frozen, fake_nh, tmp_path):
    fake_nh.obs_edit = lambda b, c, obs: obs.astype(np.float32).astype(np.float64)
    try:
        r = _score(world, frozen, 5, tmp_path)
    finally:
        fake_nh.obs_edit = None
    assert all(e["n_obs_bit_identical"] < e["n_basins"] for e in r["record"]["evaluations"].values())


def test_score_tolerates_the_float32_scaler_round_trip_at_low_flows(world, frozen, fake_nh, tmp_path):
    # NH scales the target, (x - mean) / std, in float32 and scales back: the error is absolute, about one
    # float32 step at the scaler's mean, so the lowest flows differ by far more than a relative 1e-5.
    over_rtol = []

    def round_trip(b, cycle, obs):
        per_mm_h = float(ev.runoff_mm_per_h_to_discharge_m3s(1.0, fake_nh.frozen_area[(b, cycle)]))
        x = (np.asarray(obs, dtype=np.float64) / per_mm_h).astype(np.float32)
        # a large mean so the synthetic base flows (a few hundredths of a mm/h) show the effect; the
        # error is then about 2e-6 mm/h, an upper case for the real runs (about 5.6e-9 at their lowest flows)
        mean, std = np.float32(20.0), np.float32(1.3)
        back = (((x - mean) / std) * std + mean).astype(np.float64) * per_mm_h
        back = np.where(np.asarray(obs) == 0.0, 0.0, back)
        over_rtol.append(not np.isclose(back, obs, rtol=ev.OBS_GRID_RTOL, atol=0.0).all())
        return back

    fake_nh.obs_edit = round_trip
    try:
        r = _score(world, frozen, 2, tmp_path)
    finally:
        fake_nh.obs_edit = None
    assert any(over_rtol)   # the old relative-only check would have refused these files
    for e in r["record"]["evaluations"].values():
        assert 0 < e["max_obs_abs_diff_mm_h"] <= ev.OBS_GRID_ATOL_MM_H
    assert r["record"]["obs_grid_atol_mm_h"] == ev.OBS_GRID_ATOL_MM_H


def test_score_refuses_an_absolute_difference_beyond_the_tolerance(world, frozen, fake_nh, tmp_path):
    def shift_low_hours(b, cycle, obs):
        if b == "05050505":
            per_mm_h = float(ev.runoff_mm_per_h_to_discharge_m3s(1.0, fake_nh.frozen_area[(b, cycle)]))
            obs = np.asarray(obs, dtype=np.float64).copy()
            obs[int(np.argmin(obs))] += 1e-3 * per_mm_h   # 100x the absolute tolerance
        return obs

    fake_nh.obs_edit = shift_low_hours
    try:
        with pytest.raises(ev.WyRotationEventScoreError, match="beyond a relative"):
            _score(world, frozen, 3, tmp_path)
    finally:
        fake_nh.obs_edit = None


def test_score_keeps_the_frozen_events_when_the_threshold_equals_an_observed_value(world, frozen, fake_nh):
    b = "01010101"
    dates, base_obs = fake_nh.base(b, 5, fake_nh.frozen_area[(b, 5)])
    base_obs = np.asarray(base_obs, dtype=np.float64)
    v = next(float(x) for x in base_obs if x >= 5.0 and float(np.float32(x)) < x)
    rows = [{"STAID": b, "n_usable": 30, "q2_m3s": v, "q5_m3s": Q5},
            {"STAID": "03030303", "n_usable": 25, "q2_m3s": Q2, "q5_m3s": Q5},
            {"STAID": "05050505", "n_usable": 20, "q2_m3s": Q2, "q5_m3s": Q5}]
    thr2, _ = _write_inputs(world["root"] / "inputs_t_tie", thr_rows=rows)
    fdir = world["root"] / "out" / "frozen_t_tie"
    f2 = _freeze(world, fdir, thresholds_path=thr2, thresholds_sha256=_sha(thr2))
    rec = json.loads((fdir / ev.FROZEN_EVENTS_TEMPLATE.format(cycle=5)).read_text())
    fl = rec["basins"][b]["lines"]["q2"]
    assert fl["T_m3s"] == v
    first, n = ev.water_year_grid(wa.assessment_wy(5))
    idx = ev.grid_index(np.asarray(dates), grid_first=first, n_hours=n, lead_hours=6)
    g64 = ev.place_on_grid(idx, base_obs, n)
    g32 = ev.place_on_grid(idx, base_obs.astype(np.float32).astype(np.float64), n)
    assert ev._events_json(ev.build_events(g64, v)) == fl["events"]
    assert ev.build_events(g32, v) != ev.build_events(g64, v)   # float32 values would move the events
    fake_nh.obs_edit = lambda bb, c, obs: obs.astype(np.float32).astype(np.float64)
    try:
        r = _score(world, {"dir": fdir, **f2}, 5, world["root"] / "out" / "scores_t_tie",
                   small_cells_ack=f2["manifest"]["outputs"][ev.FROZEN_COUNTS_CSV])
    finally:
        fake_nh.obs_edit = None
    for e in r["record"]["evaluations"].values():
        got = e["per_basin"][b]["q2"]
        assert got["H"] + got["M"] + got["n_obs_dropped_with_partner"] == fl["n_kept"]
        assert 0 < e["max_obs_rel_diff"] <= ev.OBS_GRID_RTOL


def test_score_refuses_non_finite_predictions(world, frozen, fake_nh, tmp_path):
    fake_nh.sim_nan = True
    try:
        with pytest.raises(ev.WyRotationEventScoreError, match="non-finite"):
            _score(world, frozen, 1, tmp_path)
    finally:
        fake_nh.sim_nan = False


def test_score_counts_equal_a_plain_loop(world, frozen, fake_nh, scored):
    thr = json.loads((frozen["dir"] / ev.FROZEN_THRESHOLDS_JSON).read_text())["rows"]
    rec = scored[3]["record"]
    assert rec["frozen_manifest_sha256"] == frozen["manifest_sha256"]
    assert set(rec["roles"]) == set(ROLE_EVAL) and len(rec["evaluations"]) == 8
    ev_ = rec["evaluations"]["wyrot-c3-l8:2"]
    assert ev_["roles"] == sorted(["magw_flood", wa.lambda_role(8.0, "flood")])
    assert ev_["n_obs_bit_identical"] == ev_["n_basins"] == 4  # 07070707 is scored too (no line)
    n_hits = 0
    for b in ("01010101", "03030303", "05050505"):
        grid, ok = _expected_admitted(b, 3)
        obs = _flow(b, grid)
        _, base_obs = fake_nh.base(b, 3, fake_nh.frozen_area[(b, 3)])
        sim = np.full(grid.size, np.nan)
        sim[ok] = _sim_m3s("l8", 2, b, 3, base_obs)
        t = thr[b]["q2_T_m3s"]
        o_f = _loop_events(obs, ok, t, flagged=True)
        s_f = _loop_events(sim, ok, t, flagged=True)
        pairs, used_o, used_s = [], set(), set()
        cand = sorted((abs(s[2] - o[2]), i, j) for i, o in enumerate(o_f) for j, s in enumerate(s_f)
                      if o[0] - 6 <= s[1] + 6 and s[0] - 6 <= o[1] + 6)
        for _, i, j in cand:   # matching on the full lists, before the gap drop
            if i not in used_o and j not in used_s:
                used_o.add(i)
                used_s.add(j)
                pairs.append((i, j))
        h = sum(1 for i, j in pairs if not o_f[i][3] and not s_f[j][3])
        m = sum(1 for i, o in enumerate(o_f) if not o[3] and i not in used_o)
        f = sum(1 for j, s_ in enumerate(s_f) if not s_[3] and j not in used_s)
        got = ev_["per_basin"][b]["q2"]
        assert (got["H"], got["M"], got["F"], got["n_sim_gap_touch"]) == (h, m, f, sum(x[3] for x in s_f))
        assert got["n_pairs_dropped_gap"] == len(pairs) - h
        kept_pairs = sorted((i, j) for i, j in pairs if not o_f[i][3] and not s_f[j][3])
        assert [x[:5] for x in got["hits"]] == [
            [i, j, pytest.approx(got["hits"][k][2]), s_f[j][2] - o_f[i][2], s_f[j][0] - o_f[i][0]]
            for k, (i, j) in enumerate(kept_pairs)]
        assert [x[5] for x in got["hits"]] == [min(o_f[i][1], s_f[j][1]) - max(o_f[i][0], s_f[j][0]) + 13
                                               for i, j in kept_pairs]
        n_hits += h
    assert n_hits > 0


def test_score_files_are_written_once(world, frozen, fake_nh, scored):
    again = _score(world, frozen, 2, world["root"] / "out" / "scores")   # identical rerun: same bytes, accepted
    assert again["sha256"] == scored[2]["sha256"]
    other = _stage_c(world, 2, g3=[])   # the same stage-C content at another path: the record differs
    with pytest.raises(sc.WyRotationScoringError, match="written once"):
        _score(world, frozen, 2, world["root"] / "out" / "scores", assessment_scores=other)


# ============================================================================ compare

@pytest.fixture(scope="module")
def compared(world, frozen, scored):
    out = world["root"] / "out" / "compare"
    r = ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                   score_paths=[scored[k]["path"] for k in range(1, 6)], out_dir=out)
    return {"out": out, **r}


def test_compare_pools_counts_and_reports_c1_first_without_a_verdict(compared, scored):
    rec = compared["record"]
    assert list(rec["comparisons"])[:3] == ["C1", "C2", "C3"]
    nat = rec["comparisons"]["C1"]["lines"]["q2"]["national"]
    # the pooled counts equal the sum of the five cycles' per-basin counts
    hmf_arm = np.zeros(3, dtype=int)
    for k in range(1, 6):
        e = scored[k]["record"]["evaluations"][f"wyrot-c{k}-l8:2"]
        for v in e["per_basin"].values():
            if v["q2"] is not None:
                hmf_arm += (v["q2"]["H"], v["q2"]["M"], v["q2"]["F"])
    assert nat["pooled"]["arm_HMF"] == hmf_arm.tolist()
    assert nat["pooled"]["difference"]["csi"] == pytest.approx(
        ev.rates(*nat["pooled"]["arm_HMF"])["csi"] - ev.rates(*nat["pooled"]["ref_HMF"])["csi"])
    assert nat["k5"]["csi"]["n_cycles_with_value"] == 5
    lo, hi = nat["bootstrap"]["csi"]["interval"]
    assert lo <= hi
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert md.index("C1 diff") < md.index("C2 diff")
    for word in ("better", "worse", "verdict:", "wins", "adopt"):
        assert word not in md.lower().replace("no verdict", "")


def test_compare_marks_small_cells_counts_only(compared):
    rec = compared["record"]
    q5 = rec["comparisons"]["C1"]["lines"]["q5"]
    # one basin: about 22 five-year events a cycle, about 110 over five cycles. Every cycle is under 30, so
    # the pooled cell is counts only too (Omri, 2026-12-06), with no interval and no k.
    for g in ("snow", "region:southeast"):
        for v in q5[g]["per_cycle"].values():
            assert v["counts_only"] and v["difference"] is None and v["n_obs_events"] < 30
        pooled = q5[g]["pooled"]
        assert pooled["n_obs_events"] >= 30
        assert pooled["counts_only"] and pooled["difference"] is None and "cycle(s)" in pooled["counts_only_reason"]
        assert q5[g]["bootstrap"] is None
        assert q5[g]["k5"]["csi"] == {"k_sign_agrees_with_pooled": None, "n_cycles_with_value": 0}
        ab = rec["absolute_rates"]["magw_flood"]["q5"][g]
        assert ab["pooled_rates"] is None and "cycle(s)" in ab["counts_only_reason"]
    nat = rec["comparisons"]["C1"]["lines"]["q2"]["national"]
    assert not nat["pooled"]["counts_only"] and nat["bootstrap"] is not None
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert "### C1: CSI difference by group and cycle" in md and "counts only (n=" in md


def test_compare_reports_near_threshold_checks_and_hit_errors(compared):
    near = compared["record"]["near_threshold"]["magw_flood"]["q2"]
    assert near["miss_ratio"]["histogram"]["n"] > 0 and near["fa_ratio"]["histogram"]["n"] > 0
    assert compared["record"]["hit_errors"]["base_flood"]["q2"]["n_hits"] > 0


def test_compare_reports_timing_per_model_from_the_score_files(compared, scored):
    rec = compared["record"]
    for role in ("magw_flood", "base_flood"):
        lags, cross, near_late, near_early, n_miss = [], [], 0, 0, 0
        per_cycle_hits = {}
        for k in range(1, 6):
            r = scored[k]["record"]
            assert r["hit_fields"] == list(ev.HIT_FIELDS)
            e = r["evaluations"][r["roles"][role]["evaluation"]]
            per_cycle_hits[str(k)] = 0
            for v in e["per_basin"].values():
                if v["q2"] is None:
                    continue
                lags += [h[3] for h in v["q2"]["hits"]]
                cross += [h[4] for h in v["q2"]["hits"]]
                per_cycle_hits[str(k)] += len(v["q2"]["hits"])
                n_miss += len(v["q2"]["miss_near_offset_h"])
                near_late += sum(1 for x in v["q2"]["miss_near_offset_h"] if x is not None and 0 < x <= 24)
                near_early += sum(1 for x in v["q2"]["miss_near_offset_h"] if x is not None and -24 <= x < 0)
        t = rec["timing"][role]["q2"]["national"]
        assert t["pooled"]["n_hits"] == len(lags) > 0
        assert min(per_cycle_hits.values()) >= 30 and not t["pooled"]["counts_only"]
        assert t["pooled"]["peak_lag_h"]["quantiles"]["q50"] == pytest.approx(float(np.median(lags)))
        assert t["pooled"]["crossing_lag_h"]["quantiles"]["q50"] == pytest.approx(float(np.median(cross)))
        assert t["pooled"]["peak_lag_h"]["share_late"] == pytest.approx(float(np.mean(np.array(lags) > 0)))
        assert (t["pooled"]["n_misses"], t["pooled"]["n_near_miss_late"], t["pooled"]["n_near_miss_early"]) == \
            (n_miss, near_late, near_early)
        assert {c: v["n_hits"] for c, v in t["per_cycle"].items()} == per_cycle_hits
        # groups split the national hits
        regions = [g for g in rec["timing"][role]["q2"] if g.startswith("region:")]
        assert sum(rec["timing"][role]["q2"][g]["pooled"]["n_hits"] for g in regions) == len(lags)
    assert "+-12 h" in rec["definitions"]["timing"] and "+6 h" in rec["definitions"]["timing"]
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert "### Timing per model, national" in md and "cannot appear as hits" in md
    # small groups: one basin, under 30 hits in a cycle -> counts only
    for g, cell in rec["timing"]["magw_flood"]["q5"].items():
        for v in cell["per_cycle"].values():
            assert v["counts_only"] == (v["n_hits"] < 30)
            if v["counts_only"]:
                assert v["peak_lag_h"]["quantiles"] is None


def _hits_by_key(scored, role, line):
    out = {}
    for k in range(1, 6):
        r = scored[k]["record"]
        e = r["evaluations"][r["roles"][role]["evaluation"]]
        for b, v in e["per_basin"].items():
            if v[line] is None:
                continue
            for h in v[line]["hits"]:
                out[(k, b, int(h[0]))] = (h[3], h[4])
    return out


def test_compare_reports_timing_on_common_hits_for_every_comparison(compared, scored):
    rec = compared["record"]
    assert list(rec["timing_comparison"]) == list(wa.COMPARISONS)
    c1 = rec["timing_comparison"]["C1"]
    assert (c1["reference"], c1["candidate"], c1["kind"]) == ("base_flood", "magw_flood", "primary")
    ref, cand = _hits_by_key(scored, "base_flood", "q2"), _hits_by_key(scored, "magw_flood", "q2")
    common = sorted(set(ref) & set(cand))
    d_abs = [abs(cand[k][0]) - abs(ref[k][0]) for k in common]
    d_sgn = [cand[k][0] - ref[k][0] for k in common]
    nat = c1["lines"]["q2"]["national"]
    p = nat["pooled"]
    assert (p["n_common_hits"], p["n_ref_hits"], p["n_cand_hits"]) == (len(common), len(ref), len(cand))
    per_cycle_common = {str(k): sum(1 for x in common if x[0] == k) for k in range(1, 6)}
    assert {c: v["n_common_hits"] for c, v in nat["per_cycle"].items()} == per_cycle_common
    # the 4-basin fixture takes the full branch nationally (>= 30 common hits in every cycle)
    assert min(per_cycle_common.values()) >= 30, per_cycle_common
    assert not p["counts_only"] and p["counts_only_reason"] is None
    assert p["peak_lag_h"]["median_abs_difference"] == pytest.approx(float(np.median(d_abs)))
    assert p["peak_lag_h"]["median_signed_difference"] == pytest.approx(float(np.median(d_sgn)))
    # the interval: the same basin bootstrap recomputed from the plain common hits
    pos = np.array([POP.index(k[1]) for k in common])
    w = ev.bootstrap_weights(len(POP))
    for name, d in (("median_abs_difference", d_abs), ("median_signed_difference", d_sgn)):
        boot = ev.weighted_median_bootstrap(np.asarray(d, dtype=float), pos, w)
        got = nat["bootstrap_peak"][name]
        assert got["interval"] == pytest.approx([np.percentile(boot[np.isfinite(boot)], q)
                                                 for q in wa.BOOT_PERCENTILES])
        assert got["n_undefined"] == int((~np.isfinite(boot)).sum())
    per_k = [float(np.median([d_abs[i] for i, x in enumerate(common) if x[0] == k])) for k in range(1, 6)]
    pd_ = p["peak_lag_h"]["median_abs_difference"]
    assert nat["k5_peak_abs"] == {"k_sign_agrees_with_pooled": int(sum(np.sign(d) == np.sign(pd_) for d in per_k)),
                                  "k_candidate_closer": int(sum(d < 0 for d in per_k)), "n_cycles_with_value": 5}
    assert "common hits" in rec["definitions"]["timing_comparison"]
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert "### Timing on common hits" in md and "| C1 | magw_flood vs base_flood |" in md
    d = rec["definitions"]
    assert "0 agrees only with a pooled 0" in d["timing_comparison"]
    assert "near-miss partner of several misses" in d["timing"]


def test_compare_gives_the_crossing_lag_the_peak_lag_treatment_for_every_comparison_and_line(compared, scored):
    """Omri, 2026-12-06 (review F3): on common hits the crossing lag gets the basin bootstrap interval of the
    absolute and the signed median difference, k-of-5 and the 30-common-hit rule, on both lines, C1-C4."""
    rec = compared["record"]
    w = ev.bootstrap_weights(len(POP))
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    n_full = 0
    for cname, cdef in wa.COMPARISONS.items():
        e = rec["timing_comparison"][cname]
        assert (e["reference"], e["candidate"]) == (cdef["base"], cdef["arm"])
        for line in ev.LINES:
            ref, cand = _hits_by_key(scored, cdef["base"], line), _hits_by_key(scored, cdef["arm"], line)
            common = sorted(set(ref) & set(cand))
            nat = e["lines"][line]["national"]
            p = nat["pooled"]
            assert p["n_common_hits"] == len(common)
            per_cycle = {k: sum(1 for x in common if x[0] == k) for k in range(1, 6)}
            small = len(common) < ev.MIN_HITS_TIMING or min(per_cycle.values()) < ev.MIN_HITS_TIMING
            assert p["counts_only"] is small
            c_abs = np.array([abs(cand[k][1]) - abs(ref[k][1]) for k in common], dtype=float)
            c_sgn = np.array([cand[k][1] - ref[k][1] for k in common], dtype=float)
            cr = p["crossing_lag_h"]
            assert (cr["n_candidate_closer"], cr["n_same"], cr["n_candidate_further"]) == (
                int((c_abs < 0).sum()), int((c_abs == 0).sum()), int((c_abs > 0).sum()))
            if small:
                assert nat["bootstrap_crossing"] is None and cr["median_abs_difference"] is None
                assert nat["k5_crossing_abs"]["k_sign_agrees_with_pooled"] is None
                assert f"| {cname} | {cdef['arm']} vs {cdef['base']} | crossing | {len(common)} | counts only |" in md
                continue
            n_full += 1
            assert cr["median_abs_difference"] == pytest.approx(float(np.median(c_abs)))
            assert cr["median_signed_difference"] == pytest.approx(float(np.median(c_sgn)))
            pos = np.array([POP.index(k[1]) for k in common])
            for name, d in (("median_abs_difference", c_abs), ("median_signed_difference", c_sgn)):
                boot = ev.weighted_median_bootstrap(d, pos, w)
                got = nat["bootstrap_crossing"][name]
                assert got["interval"] == pytest.approx([np.percentile(boot[np.isfinite(boot)], q)
                                                         for q in wa.BOOT_PERCENTILES])
                assert got["n_undefined"] == int((~np.isfinite(boot)).sum())
            per_k = [float(np.median([c_abs[i] for i, x in enumerate(common) if x[0] == k])) for k in range(1, 6)]
            pc = cr["median_abs_difference"]
            assert nat["k5_crossing_abs"] == {
                "k_sign_agrees_with_pooled": int(sum(np.sign(d) == np.sign(pc) for d in per_k)),
                "k_candidate_closer": int(sum(d < 0 for d in per_k)), "n_cycles_with_value": 5}
            if line == ev.LINES[0]:   # the markdown table is written for every line; check its crossing row once
                b = nat["bootstrap_crossing"]
                k5 = nat["k5_crossing_abs"]
                row = (f"| {cname} | {cdef['arm']} vs {cdef['base']} | crossing | {len(common)} | "
                       f"{ev._f(pc, 1)} | {ev._ci_text(b['median_abs_difference'])} | "
                       f"{k5['k_candidate_closer']}/5 | {k5['k_sign_agrees_with_pooled']}/5 | ")
                assert row in md
    assert n_full >= 1        # the fixture reaches the full branch at least once
    assert "the peak lag and the crossing lag alike" in rec["definitions"]["timing_comparison"]


def test_compare_states_the_evaluated_observed_events_per_model(compared):
    rec = compared["record"]
    assert "less those dropped with a gap-touching predicted partner" in rec["definitions"]["difference"]
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert "on the same observed events;" not in md
    assert "less those dropped with a gap-touching predicted partner" in md
    for line in ev.LINES:
        p1 = rec["comparisons"]["C1"]["lines"][line]["national"]["pooled"]
        p2 = rec["comparisons"]["C2"]["lines"][line]["national"]["pooled"]
        row = (f"| observed events evaluated (arm / reference) | {p1['arm_n_obs_evaluated']} / "
               f"{p1['ref_n_obs_evaluated']} |  |  | {p2['arm_n_obs_evaluated']} / {p2['ref_n_obs_evaluated']} |  |  |")
        assert row in md


def test_compare_refuses_score_files_from_another_module_version(world, frozen, scored, tmp_path):
    paths = [scored[k]["path"] for k in range(1, 6)]
    bad_shared = dict(frozen["manifest"]["shared_files_sha256"], **{ev.SHARED_FILES[0]: "3" * 64})
    for key, bad in (("module_sha256", "3" * 64), ("event_scores_version", "wy_rotation_event_scores_v000"),
                     ("shared_files_sha256", bad_shared)):
        rec = json.loads(Path(paths[2]).read_text(encoding="utf-8"))
        assert rec[key] == frozen["manifest"][key]
        rec[key] = bad
        alt = tmp_path / f"cycle3_{key}.json"
        alt.write_text(json.dumps(rec), encoding="utf-8")
        out = world["root"] / "out" / f"compare_bad_{key}"
        with pytest.raises(ev.WyRotationEventScoreError, match=f"{key}.*one version of the scoring module"):
            ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                       score_paths=paths[:2] + [alt] + paths[3:], out_dir=out)
        assert not out.exists()


def test_freeze_and_scores_record_the_shared_file_fingerprints(frozen, scored, compared):
    """Re-review O2 (c), Omri 2026-12-08: the freeze records the sha256 of the shared files the event code runs
    through; every score file and the comparison carry the same values."""
    want = {rel: _sha(ev._PROJECT_ROOT / rel) for rel in ev.SHARED_FILES}
    assert frozen["manifest"]["shared_files_sha256"] == want
    assert frozen["manifest"]["module_sha256"] == _sha(Path(ev.__file__))
    for k in range(1, 6):
        assert json.loads(Path(scored[k]["path"]).read_text())["shared_files_sha256"] == want
    assert compared["record"]["shared_files_sha256"] == want


def test_shared_files_cover_every_project_module_the_event_code_imports():
    """The list's rule: every project module the event module imports (at the top or inside a function, as
    compact_selection), plus validity_mask and gap_mask_io, which
    the history mask and the gap-file reader import inside wy_rotation_scoring."""
    import ast
    tree = ast.parse(Path(ev.__file__).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            mods.update([node.module] if node.module else [a.name for a in node.names])
    assert mods
    want = {f"src/baseline/{m}.py" for m in mods} | {"src/baseline/validity_mask.py", "src/baseline/gap_mask_io.py"}
    assert set(ev.SHARED_FILES) == want
    assert len(ev.SHARED_FILES) == len(set(ev.SHARED_FILES))
    sc_src = Path(sc.__file__).read_text(encoding="utf-8")
    assert "from .validity_mask import" in sc_src and "from .gap_mask_io import" in sc_src


@pytest.mark.parametrize("what", ["module", "shared", "unrecorded"])
def test_score_refuses_code_that_differs_from_the_freeze_before_reading_results(world, frozen, fake_nh,
                                                                                 monkeypatch, what):
    """Re-review O2 (a)+(c): the score step refuses before any result file is read and writes nothing."""
    out = world["root"] / "out" / f"s_code_{what}"
    if what == "module":
        monkeypatch.setattr(ev, "_own_sha256", lambda: "3" * 64)
        match = "the scores: this checkout's event-score module"
    elif what == "shared":
        now = ev.shared_files_sha256()
        monkeypatch.setattr(ev, "shared_files_sha256",
                            lambda: dict(now, **{"src/baseline/units.py": "3" * 64}))
        match = r"shared scoring files differ from the freeze: \['src/baseline/units.py'\]"
    else:
        man = dict(frozen["manifest"])
        man.pop("shared_files_sha256")
        with pytest.raises(ev.WyRotationEventScoreError, match="records no shared-file fingerprints"):
            ev.check_code_matches_freeze(man, "the scores")
        return
    monkeypatch.setattr(ev, "period_results_path",
                        lambda *a, **k: pytest.fail("a result file was looked up before the code check"))
    with pytest.raises(ev.WyRotationEventScoreError, match=match):
        _score(world, frozen, 1, out)
    assert not out.exists()


@pytest.mark.parametrize("what", ["module", "shared"])
def test_compare_refuses_when_its_own_code_differs_from_the_freeze(world, frozen, scored, monkeypatch, what):
    """Re-review O2 (a): compare checks its own module file, and (c) the shared files, against the freeze."""
    if what == "module":
        monkeypatch.setattr(ev, "_own_sha256", lambda: "3" * 64)
        match = "the comparison: this checkout's event-score module"
    else:
        now = ev.shared_files_sha256()
        monkeypatch.setattr(ev, "shared_files_sha256",
                            lambda: {r: v for r, v in now.items() if r != "src/baseline/validity_mask.py"})
        match = "shared scoring files differ from the freeze"
    out = world["root"] / "out" / f"compare_code_{what}"
    with pytest.raises(ev.WyRotationEventScoreError, match=match):
        ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                   score_paths=[scored[k]["path"] for k in range(1, 6)], out_dir=out)
    assert not out.exists()


def test_compare_a_pair_dropped_by_a_gap_for_one_model_is_not_a_common_hit(world, frozen, fake_nh, scored):
    """One model's predicted partner of observed flood O is stretched back to a gap run, so its pair is dropped;
    the other model still hits O. O must leave the first model's evaluated events and the common hits."""
    base, magw = _hits_by_key(scored, "base_flood", "q2"), _hits_by_key(scored, "magw_flood", "q2")
    pick = None
    for (k, b, o) in sorted(set(base) & set(magw)):
        if k == 1:
            continue
        rec = json.loads((frozen["dir"] / ev.FROZEN_EVENTS_TEMPLATE.format(cycle=k)).read_text())
        e = rec["basins"][b]
        o_ev = e["lines"]["q2"]["events"][o]
        before = [r for r in e["bad_runs"] if r[1] < o_ev[0] - 1]
        if not before:
            continue
        g_end = max(r[1] for r in before)
        dates, _ = fake_nh.base(b, k, fake_nh.frozen_area[(b, k)])
        c = fake_nh.ctx.cycles[k]
        idx = ev.grid_index(dates, grid_first=c["grid_first"], n_hours=c["n_hours"], lead_hours=6)
        span = np.arange(g_end + 1, o_ev[2] + 1)
        if np.isin(span, idx).all():          # admitted from the gap's end up to O's peak
            pick = (k, b, o, g_end, o_ev, idx, e["lines"])
            break
    assert pick is not None, "no flood in the fixture follows a gap run"
    k, b, o, g_end, o_ev, idx_k, lines_k = pick
    top = max(v["T_m3s"] for v in lines_k.values() if v is not None)

    def stretch(run, epoch, basin, cycle, dates, sim):
        if (run, epoch) != ROLE_EVAL["magw_flood"] or basin != b or cycle != k:
            return sim
        sim = sim.copy()
        sim[(idx_k >= g_end + 1) & (idx_k <= o_ev[2])] = 3.0 * top
        sim[idx_k == o_ev[2]] = 50.0 * top    # its peak at O's peak: the match goes to O
        return sim

    fake_nh.sim_edit = stretch
    try:
        new = _score(world, frozen, k, world["root"] / "out" / "scores_gapcase")
    finally:
        fake_nh.sim_edit = None
    sc_new = dict(scored)
    sc_new[k] = new
    base2, magw2 = _hits_by_key(sc_new, "base_flood", "q2"), _hits_by_key(sc_new, "magw_flood", "q2")
    assert (k, b, o) in base2 and (k, b, o) not in magw2
    r_new = new["record"]
    cell = r_new["evaluations"][r_new["roles"]["magw_flood"]["evaluation"]]["per_basin"][b]["q2"]
    assert cell["n_obs_dropped_with_partner"] >= 1 and o not in cell["miss_obs"]
    out = world["root"] / "out" / "compare_gapcase"
    rec = ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                     score_paths=[sc_new[c]["path"] for c in range(1, 6)], out_dir=out)["record"]
    common = set(base2) & set(magw2)
    nat = rec["timing_comparison"]["C1"]["lines"]["q2"]["national"]
    assert nat["pooled"]["n_common_hits"] == len(common)
    assert nat["per_cycle"][str(k)]["n_common_hits"] == sum(1 for x in common if x[0] == k)
    # the arm (magw_flood) is evaluated on fewer observed events than the reference here
    p = rec["comparisons"]["C1"]["lines"]["q2"]["national"]["pooled"]
    n_dropped = {role: 0 for role in ("base_flood", "magw_flood")}
    for role in n_dropped:
        for c in range(1, 6):
            r = sc_new[c]["record"]
            ev_ = r["evaluations"][r["roles"][role]["evaluation"]]
            n_dropped[role] += sum(v["q2"]["n_obs_dropped_with_partner"] for v in ev_["per_basin"].values()
                                   if v["q2"] is not None)
    assert p["arm_n_obs_evaluated"] == p["n_obs_events"] - n_dropped["magw_flood"]
    assert p["ref_n_obs_evaluated"] == p["n_obs_events"] - n_dropped["base_flood"]
    assert n_dropped["magw_flood"] >= 1
    assert p["arm_n_obs_evaluated"] < p["ref_n_obs_evaluated"]   # review O3: the asymmetry itself


def test_freeze_refuses_an_admitted_hour_before_the_year_start_end(world, frozen):
    """The year start must be one unbroken empty stretch (re-review O1): an end past the first admitted hour
    refuses the basin instead of counting its early floods wrongly."""
    ctx = ev._FreezeContext(world["root"], world["contract"], world["data_dir"])
    ctx.cycles[1]["year_start_end"] = 500
    rows = json.loads((frozen["dir"] / ev.FROZEN_THRESHOLDS_JSON).read_text())["rows"]
    with pytest.raises(ev.WyRotationEventScoreError, match="unbroken empty stretch"):
        ev.freeze_basin(POP[0], ctx, rows)


def test_event_area_is_the_shared_rotation_area_on_the_nc_file(world, monkeypatch):
    """The event scorer's area is nh_raw_space_evaluation.rotation_basin_area (Omri, 2026-12-07, "Pre-2026
    record"), called on the hour-based scorer's .nc lookup with the cycle's sealing; in development its windows
    are the cycle's training windows, so the numbers are those of the old direct derivation."""
    from src.baseline.nh_seed_evaluation import basin_netcdf_path
    ctx = ev._FreezeContext(world["root"], world["contract"], world["data_dir"])
    calls = []
    real = nre.rotation_basin_area

    def spy(nc_path, **kw):
        calls.append((Path(nc_path), kw))
        return real(nc_path, **kw)

    monkeypatch.setattr(nre, "rotation_basin_area", spy)
    for k, c in ctx.cycles.items():
        sealing = c["sealing"]
        assert sealing.area_observation_windows() == (sealing.training_windows, sealing.upper_bound)
        area, reason = ev._derive_area(ctx, POP[0], sealing)
        assert reason is None and type(area) is float and area == pytest.approx(AREAS[POP[0]], rel=1e-9)
        path, kw = calls[-1]
        assert path == Path(basin_netcdf_path(world["data_dir"], POP[0])) and path.suffix == ".nc"
        assert kw["sealing"] is sealing and kw["basin_id"] == POP[0] and kw["target_variable"] == sc.TARGET
        result, none = real(path, basin_id=POP[0], target_variable=sc.TARGET, sealing=sealing)
        assert none is None and area == float(result.area_km2)
    assert len(calls) == len(ctx.cycles)


def test_event_area_exclusion_reason_is_the_shared_function_reason(world, monkeypatch):
    ctx = ev._FreezeContext(world["root"], world["contract"], world["data_dir"])
    monkeypatch.setattr(nre, "rotation_basin_area", lambda *a, **k: (None, "area derivation inconsistent: x"))
    assert ev._derive_area(ctx, POP[0], ctx.cycles[1]["sealing"]) == (None, "area derivation inconsistent: x")


def test_freeze_refuses_a_basin_outside_the_development_population_before_reading(world, frozen, monkeypatch):
    """Review of e24837b, S1: the shared area function reads any NetCDF it is given, so the event step refuses
    a held-out (non-development) basin before it looks up or reads any package file; held-out basins wait for
    the sealed-set check of the sealed-entry wiring."""
    ctx = ev._FreezeContext(world["root"], world["contract"], world["data_dir"])
    assert ctx.admitted_basins == frozenset(POP)
    rows = json.loads((frozen["dir"] / ev.FROZEN_THRESHOLDS_JSON).read_text())["rows"]
    held_out = "09090909"
    assert held_out not in POP
    rows = dict(rows, **{held_out: rows[POP[0]]})
    for mod, name in ((ev.rot, "package_series_path"), (ev.rot, "read_admissible_period_targets"),
                      (nre, "rotation_basin_area"), (ev, "basin_netcdf_path")):
        monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail("a package file was looked up or read"))
    with pytest.raises(ev.WyRotationEventScoreError, match="not in the development population"):
        ev.freeze_basin(held_out, ctx, rows)
    with pytest.raises(ev.WyRotationEventScoreError, match="sealed-set check"):
        ev._derive_area(ctx, held_out, ctx.cycles[1]["sealing"])


def test_compare_reports_observed_events_removed_by_the_year_start_gaps(compared, frozen):
    counts = pd.read_csv(frozen["dir"] / ev.FROZEN_COUNTS_CSV, dtype={"group": str})
    oc = compared["record"]["observed_event_counts"]["q2"]["national"]
    for c, v in oc.items():
        row = counts[(counts.line == "q2") & (counts.group == "national") & (counts.cycle == int(c))]
        assert v["dropped_year_start"] == int(row.n_dropped_year_start.iloc[0]) <= v["dropped_gap"]
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert "| cycle | kept | dropped by gaps | of which by year-start gaps |" in md


def test_compare_attribute_cells_under_thirty_basins_report_counts_only(compared):
    rec = compared["record"]
    for role in ("base_flood", "magw_flood"):
        a = rec["attributes"][role]["q2"]["area"]
        assert a["official"] is True and a["counts_only_reason"] == "fewer than 30 basins"
        assert a["spearman"] is None and a["bootstrap"] is None and a["k5"]["k_sign_agrees_with_pooled"] is None
        assert all(b["median_lag_quantiles"] is None for b in a["bins"]) and len(a["bins"]) == 5
        assert rec["attributes"][role]["q2"]["slope"]["official"] is False
        assert rec["attributes"][role]["q2"]["flashiness"] is None
    names = {ev.FIGURE_TEMPLATE.format(attribute=a, comparison="C1", line="q2") for a in ("area", "slope")}
    assert set(rec["figures"]) == names
    for n, sha in rec["figures"].items():
        assert _sha(compared["out"] / n) == sha
    md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert "### Peak lag and basin area (official, descriptive)" in md
    assert "flashiness: no pinned input file at the freeze." in md


def test_compare_attribute_statistics_equal_a_plain_computation(world, frozen, scored, monkeypatch):
    from scipy.stats import spearmanr

    monkeypatch.setattr(ev, "MIN_BASINS_ATTRIBUTE", 3)
    out = world["root"] / "out" / "compare_attr"
    rec = ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                     score_paths=[scored[k]["path"] for k in range(1, 6)], out_dir=out)["record"]
    hits = _hits_by_key(scored, "magw_flood", "q2")
    lags = {}
    for (k, b, _), (pk, _) in hits.items():
        lags.setdefault(b, []).append(pk)
    med = {b: float(np.median(v)) for b, v in lags.items() if len(v) >= 3}
    bs = sorted(med)
    a = rec["attributes"]["magw_flood"]["q2"]["area"]
    assert a["n_basins"] == len(bs) >= 3
    want = spearmanr([AREAS[b] for b in bs], [med[b] for b in bs]).statistic
    if np.isnan(want):
        assert a["spearman"] is None
    else:
        assert a["spearman"] == pytest.approx(want)
        assert a["bootstrap"]["n_undefined"] >= 0
    slope = {"01010101": 4.5, "03030303": 1.25, "05050505": 9.0}
    sb = [b for b in bs if b in slope]
    s = rec["attributes"]["magw_flood"]["q2"]["slope"]
    assert s["n_basins"] == len(sb) and s["n_basins_without_value"] == len(bs) - len(sb)


def test_compare_refuses_score_files_with_another_hit_layout(world, frozen, scored, tmp_path):
    paths = []
    for k in range(1, 6):
        rec = json.loads(Path(scored[k]["path"]).read_text())
        if k == 3:
            rec["hit_fields"] = rec["hit_fields"][:4]
        q = tmp_path / f"c{k}.json"
        q.write_text(json.dumps(rec))
        paths.append(q)
    with pytest.raises(ev.WyRotationEventScoreError, match="hit fields"):
        ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"], score_paths=paths,
                   out_dir=tmp_path / "cmp")


def test_compare_is_deterministic(world, frozen, scored, compared):
    out = world["root"] / "out" / "compare_again"
    r = ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                   score_paths=[scored[k]["path"] for k in range(1, 6)], out_dir=out)
    a = json.loads((compared["out"] / ev.COMPARISON_JSON).read_text())
    b = json.loads((out / ev.COMPARISON_JSON).read_text())
    a.pop("score_files"), b.pop("score_files")
    assert a == b


def test_compare_needs_all_five_cycles_from_one_frozen_manifest(world, frozen, scored, tmp_path):
    with pytest.raises(ev.WyRotationEventScoreError, match="all 5 cycles"):
        ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                   score_paths=[scored[k]["path"] for k in range(1, 5)], out_dir=tmp_path)
    rec = copy.deepcopy(scored[5]["record"])
    rec["frozen_manifest_sha256"] = "3" * 64
    other = tmp_path / "cycle5_other.json"
    other.write_text(json.dumps(rec))
    with pytest.raises(ev.WyRotationEventScoreError, match="another frozen manifest"):
        ev.compare(frozen_dir=frozen["dir"], frozen_manifest_sha256=frozen["manifest_sha256"],
                   score_paths=[scored[k]["path"] for k in range(1, 5)] + [other], out_dir=tmp_path)


# ============================================================================ submit script

def test_submit_script_refuses_when_squeue_fails():
    text = (ROOT / "scripts" / "wy_rotation_event_scores_submit.sh").read_text(encoding="utf-8")
    assert 'if ! queued=$(squeue -u "${USER}" -h -o \'%j\'); then' in text
    assert "squeue failed" in text
    assert "EXPECTED_COMMIT" in text and "git pull --ff-only" in text


def test_scripts_tag_the_floor_and_pin_the_stage_c_score_files():
    sub = (ROOT / "scripts" / "wy_rotation_event_scores_submit.sh").read_text(encoding="utf-8")
    sb = (ROOT / "scripts" / "wy_rotation_event_scores.sbatch").read_text(encoding="utf-8")
    for text in (sub, sb):
        assert '"${FLOOR_MM_H:?' in text and "floor_${FLOOR_MM_H}/out" in text
        assert "sha256sum -c -" in text
    for k in range(1, 6):
        assert f"STAGEC_SHA_{k}=" in sub
    assert "46935449" in sub and "required variables, not defaults" in sub
    assert '--assessment-scores-sha256 "${STAGEC_SHA}"' in sb and 'SHA_VAR="STAGEC_SHA_${K}"' in sb
    assert sb.count('--expected-floor-mm-h "${FLOOR_MM_H}"') == 2


def test_scripts_pin_the_attribute_files():
    sub = (ROOT / "scripts" / "wy_rotation_event_scores_submit.sh").read_text(encoding="utf-8")
    sb = (ROOT / "scripts" / "wy_rotation_event_scores.sbatch").read_text(encoding="utf-8")
    assert "BASIN_META_SHA SLOPE SLOPE_SHA; do" in sub
    assert 'echo "${SLOPE_SHA}  ${SLOPE}" | sha256sum -c -' in sub and 'echo "${SLOPE_SHA}  ${SLOPE}" | sha256sum -c -' in sb
    assert 'echo "${FLASHINESS_SHA}  ${FLASHINESS}" | sha256sum -c -' in sub
    assert 'echo "${FLASHINESS_SHA}  ${FLASHINESS}" | sha256sum -c -' in sb
    assert "FLASHINESS and FLASHINESS_SHA go together" in sub and "FLASHINESS and FLASHINESS_SHA go together" in sb
    assert '--slope "${SLOPE}" --slope-sha256 "${SLOPE_SHA}"' in sb


# ============================================================================ Omri's answers of 2026-12-09
# (Q2 standard-only versions per group, Q4 lift-share stop, Q5 HUC02 check, S1 missing row, review M1 and M4)

def _edit_final(thr, edit):
    f = _read_final(thr)
    edit(f)
    f.to_csv(thr, index=False)


def _old_table(tmp_path):
    thr_old, meta_old = _write_inputs(tmp_path)
    return ev.load_thresholds(thr_old, expected_sha256=_sha(thr_old), floor_mm_h=FLOOR, basin_meta=meta_old,
                              basin_meta_sha256=_sha(meta_old), population=POP, region_map=_region_map())


def test_final_table_stops_on_a_development_basin_without_a_row_and_names_it(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    _edit_final(thr, lambda f: f.drop(f.index[f.STAID == "05050505"], inplace=True))
    with pytest.raises(ev.WyRotationEventScoreError, match=r"05050505"):
        _load_final(thr, meta, accept_lift_share=0.5)
    # a basin with a row but has_threshold False is still excluded with its reason, not a stop
    ok = _load_final(_write_final(tmp_path / "again"), meta)
    assert ok["rows"]["07070707"]["q2_excluded"] == ev.EXCLUDED_NO_THRESHOLD
    # the older by-site table keeps its behaviour: a basin without a row is excluded, not a stop
    old = _old_table(tmp_path / "old")
    assert any(r["q2_excluded"] == ev.EXCLUDED_NO_ROW for r in old["rows"].values())


def test_final_table_huc02_must_equal_basin_metas_and_may_be_blank_only_on_at_site_rows(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    base = _read_final(thr)
    for b, other in (("03030303", "04"), ("05050505", "07")):
        f = base.copy()
        f.loc[f.STAID == b, "HUC02"] = other
        f.to_csv(thr, index=False)
        with pytest.raises(ev.WyRotationEventScoreError, match=b):
            _load_final(thr, meta)
    f = base.copy()
    f.loc[f.STAID.isin(["01010101", "03030303"]), "HUC02"] = np.nan
    f.to_csv(thr, index=False)
    t = _load_final(thr, meta)
    assert t["rows"]["01010101"]["region"] == "northeast_mid_atlantic"
    assert t["rows"]["03030303"]["q2_excluded"] is None
    # a regional_estimate row WITH a threshold and no HUC02 is an inconsistent table: stop
    f = base.copy()
    f.loc[f.STAID == "05050505", "HUC02"] = np.nan
    f.to_csv(thr, index=False)
    with pytest.raises(ev.WyRotationEventScoreError, match="05050505"):
        _load_final(thr, meta)
    # one WITHOUT a threshold ("no_region" in the build) is excluded with its reason, not a stop (Omri 2026-12-09)
    f = base.copy()
    f.loc[f.STAID == "07070707", "HUC02"] = np.nan
    f.to_csv(thr, index=False)
    t = _load_final(thr, meta)
    assert t["rows"]["07070707"]["q2_excluded"] == ev.EXCLUDED_NO_THRESHOLD
    assert t["rows"]["07070707"]["tier"] == "regional_estimate"


def test_a_huc02_that_differs_only_by_padding_stops_and_says_so(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    f = _read_final(thr)
    f.loc[f.STAID == "01010101", "HUC02"] = "1"
    f.to_csv(thr, index=False)
    with pytest.raises(ev.WyRotationEventScoreError, match="01010101.*only by zero-padding"):
        _load_final(thr, meta)


def test_a_basin_without_a_huc02_in_basin_meta_is_in_no_region_group(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    m = pd.read_csv(meta, dtype={"STAID": str, "HUC02": str})
    m.loc[m.STAID == "03030303", "HUC02"] = np.nan
    m.to_csv(meta, index=False)
    _edit_final(thr, lambda f: f.__setitem__("HUC02", f["HUC02"].where(f.STAID != "03030303")))
    t = _load_final(thr, meta)
    assert t["rows"]["03030303"]["region"] is None
    g = ev.group_members(t["rows"], ev.region_names(_region_map(), t["rows"]))
    assert "03030303" in g["national"]
    assert not any("03030303" in m_ for k, m_ in g.items() if k.startswith("region:"))


def test_final_table_lift_share_stops_above_3_percent_unless_accepted(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)                    # q2 lifted at 1 of 3 stations with a threshold
    with pytest.raises(ev.WyRotationEventScoreError, match="3%|0.03|3 %"):
        _load_final(thr, meta, accept_lift_share=None)
    with pytest.raises(ev.WyRotationEventScoreError):
        _load_final(thr, meta, accept_lift_share=0.05)
    t = _load_final(thr, meta, accept_lift_share=0.3333)
    lc = t["lift_check"]
    assert (lc["n_with_threshold"], lc["n_q2_lifted"], lc["limit"]) == (3, 1, 0.03)
    assert lc["above_limit"] and lc["accepted"] and lc["accepted_share"] == 0.3333
    assert lc["share"] == pytest.approx(1 / 3)
    low = _load_final(_write_final(tmp_path / "low", floor=0.001), meta, floor=0.001, accept_lift_share=None)
    assert low["lift_check"]["n_q2_lifted"] == 0 and not low["lift_check"]["above_limit"]
    assert not low["lift_check"]["accepted"]
    thr_old, meta_old = _write_inputs(tmp_path / "old")
    with pytest.raises(ev.WyRotationEventScoreError):
        ev.load_thresholds(thr_old, expected_sha256=_sha(thr_old), floor_mm_h=FLOOR, basin_meta=meta_old,
                           basin_meta_sha256=_sha(meta_old), population=POP, region_map=_region_map(),
                           accept_lift_share=0.1)


def test_lift_share_exactly_3_percent_passes_and_just_above_stops(tmp_path):
    """The rule is 'stop above 3 %': 3 of 100 passes, 4 of 100 stops (a pure function check on the table)."""
    def table(n_lifted, n=100):
        return pd.DataFrame({"STAID": [f"{i:08d}" for i in range(n)], "has_threshold": True,
                             "q2_lifted": [i < n_lifted for i in range(n)]})
    assert ev.lift_share_check(table(3), "t.csv", None)["share"] == pytest.approx(0.03)
    assert not ev.lift_share_check(table(3), "t.csv", None)["above_limit"]
    with pytest.raises(ev.WyRotationEventScoreError):
        ev.lift_share_check(table(4), "t.csv", None)


def test_final_table_tier_and_source_must_follow_n_usable_and_has_threshold(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    base = _read_final(thr)

    def usable_too_low_for_standard(f):
        f.loc[f.STAID == "01010101", "n_usable"] = 12

    def usable_too_high_for_regional(f):
        f.loc[f.STAID == "05050505", "n_usable"] = 11

    def regional_source_on_at_site(f):
        f.loc[f.STAID == "01010101", "q_source"] = "regional_huc02_area_ols"

    def at_site_source_on_regional(f):
        f.loc[f.STAID == "05050505", "q_source"] = "at_site"

    def source_with_no_threshold(f):
        f.loc[f.STAID == "07070707", "q_source"] = "regional_huc02_area_ols"

    for edit in (usable_too_low_for_standard, usable_too_high_for_regional, regional_source_on_at_site,
                 at_site_source_on_regional, source_with_no_threshold):
        f = base.copy()
        edit(f)
        f.to_csv(thr, index=False)
        with pytest.raises(ev.WyRotationEventScoreError):
            _load_final(thr, meta)


def test_final_table_refusal_paths_nan_values_floor_and_columns(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    base = _read_final(thr)

    def nan_raw(f):
        f.loc[f.STAID == "01010101", "q2_m3s_raw"] = np.nan

    def nan_n_usable(f):
        f.loc[f.STAID == "01010101", "n_usable"] = np.nan

    def flag_without_threshold(f):
        f.loc[f.STAID == "07070707", "flag_record_below_q2"] = True

    def zero_floor(f):
        f["floor_mmh"] = 0.0

    def negative_floor(f):
        f["floor_mmh"] = -FLOOR

    for edit in (nan_raw, nan_n_usable, flag_without_threshold, zero_floor, negative_floor):
        f = base.copy()
        edit(f)
        f.to_csv(thr, index=False)
        with pytest.raises(ev.WyRotationEventScoreError):
            _load_final(thr, meta)
    for col in ("HUC02", "q2_lifted", "tier"):
        base.drop(columns=[col]).to_csv(thr, index=False)
        with pytest.raises(ev.WyRotationEventScoreError):
            _load_final(thr, meta)


def test_final_table_area_tolerance_sits_at_one_part_in_a_billion(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    thr = _write_final(tmp_path)
    m0 = pd.read_csv(meta, dtype={"STAID": str, "HUC02": str})

    def with_meta_area(factor):
        m = m0.copy()
        m.loc[m.STAID == "01010101", "DRAIN_SQKM"] = AREAS["01010101"] * factor
        m.to_csv(meta, index=False)

    with_meta_area(1 + 5e-10)
    _load_final(thr, meta)
    with_meta_area(1 + 2e-9)
    with pytest.raises(ev.WyRotationEventScoreError, match="01010101"):
        _load_final(thr, meta)


def test_standard_only_versions_per_region_and_snow_group_and_their_tier_counts(tmp_path):
    _, meta = _write_inputs(tmp_path / "in")
    t = _load_final(_write_final(tmp_path), meta)
    rows = t["rows"]
    regions = ev.region_names(_region_map(), rows)
    g = ev.group_members(rows, regions)
    assert g["region:northeast_mid_atlantic:standard_only"] == {"01010101"}
    assert g["region:southeast:standard_only"] == set()      # basin 03 is lower_confidence
    assert g["non_snow:standard_only"] == {"01010101"} and g["snow:standard_only"] == set()
    assert g["national:standard_only"] == {"01010101"}
    assert g["snow"] == {"05050505"}
    extra = {k for k in g if k.endswith(ev.STANDARD_ONLY_SUFFIX) and not k.startswith("national")}
    assert extra == {f"region:{r}:standard_only" for r in regions} | {"snow:standard_only", "non_snow:standard_only"}
    c = ev.group_tier_counts(rows, g)
    assert c["national"]["standard"]["n_stations"] == 1
    assert c["national"]["regional_estimate"]["n_stations"] == 2
    assert c["snow"]["regional_estimate"]["n_stations"] == 1 and c["snow"]["standard"]["n_stations"] == 0
    assert c["non_snow:standard_only"]["standard"]["n_stations"] == 1
    assert c["non_snow:standard_only"]["lower_confidence"]["n_stations"] == 0
    assert c["region:southeast"]["lower_confidence"]["n_stations"] == 1
    old = _old_table(tmp_path / "old")
    go = ev.group_members(old["rows"], ["southeast"])
    assert not any(k.endswith(ev.STANDARD_ONLY_SUFFIX) for k in go) and ev.group_tier_counts(old["rows"], go) is None


def test_freeze_records_the_lift_share_acceptance_and_the_group_tier_counts(world):
    thr = _write_final(world["root"] / "final_inputs_q4")
    refused = world["root"] / "out" / "frozen_q4_refused"
    with pytest.raises(ev.WyRotationEventScoreError):
        _freeze(world, refused, thresholds_path=thr, thresholds_sha256=_sha(thr))
    assert not refused.exists() or not any(refused.iterdir())   # nothing written before the stop
    out = world["root"] / "out" / "frozen_q4"
    r = _freeze(world, out, thresholds_path=thr, thresholds_sha256=_sha(thr), accept_lift_share=0.3333)
    m = r["manifest"]
    assert m["schema_version"] == 2 and m["event_scores_version"] == "wy_rotation_event_scores_v002"
    assert m["lift_check"]["accepted"] and m["lift_check"]["accepted_share"] == 0.3333
    assert m["constants"]["lift_share_limit"] == 0.03
    assert m["group_tier_counts"]["non_snow:standard_only"]["standard"]["n_stations"] == 1
    rec = json.loads((out / ev.FROZEN_THRESHOLDS_JSON).read_text(encoding="utf-8"))
    assert rec["lift_check"] == m["lift_check"] and rec["group_tier_counts"] == m["group_tier_counts"]
    counts = pd.read_csv(out / ev.FROZEN_COUNTS_CSV)
    assert {"snow:standard_only", "non_snow:standard_only", "region:southeast:standard_only"} <= set(counts.group)


def test_the_older_table_freeze_has_no_lift_check_and_no_tier_groups(frozen):
    m = frozen["manifest"]
    assert m["lift_check"] is None and m["group_tier_counts"] is None
    counts = pd.read_csv(frozen["dir"] / ev.FROZEN_COUNTS_CSV)
    assert not counts.group.str.endswith(ev.STANDARD_ONLY_SUFFIX).any()


@pytest.fixture(scope="module")
def compared_final(world):
    """freeze -> five scores -> compare on the tiered, floored final table, so the new groups flow through the
    scoring masks, the small-cell rule and the comparison outputs."""
    thr = _write_final(world["root"] / "final_inputs_e2e")
    out = world["root"] / "out" / "frozen_final_e2e"
    r0 = _freeze(world, out, thresholds_path=thr, thresholds_sha256=_sha(thr), accept_lift_share=0.3333)
    frozen_ = {"dir": out, **r0}
    fake = FakeNH(world)
    fake.frozen_area = {}
    for k in range(1, 6):
        rec = json.loads((out / ev.FROZEN_EVENTS_TEMPLATE.format(cycle=k)).read_text())
        for b, e in rec["basins"].items():
            if e["status"] == ev.STATUS_SCORED:
                fake.frozen_area[(b, k)] = e["area_km2"]
    mp = pytest.MonkeyPatch()
    mp.setattr(sc, "sealed_period_series", fake)
    mp.setattr(wa, "_load_assessment", lambda path: (json.loads(Path(path).read_text()), {}))
    try:
        scores = {k: _score(world, frozen_, k, world["root"] / "out" / "scores_final_e2e") for k in range(1, 6)}
        r = ev.compare(frozen_dir=out, frozen_manifest_sha256=frozen_["manifest_sha256"],
                       score_paths=[scores[k]["path"] for k in range(1, 6)],
                       out_dir=world["root"] / "out" / "compare_final_e2e")
    finally:
        mp.undo()
    return {"frozen": frozen_, **r}


def test_compare_on_the_final_table_reports_the_standard_only_groups(compared_final):
    rec = compared_final["record"]
    new = {"snow:standard_only", "non_snow:standard_only", "region:southeast:standard_only",
           "region:northeast_mid_atlantic:standard_only", "national:standard_only"}
    for line in ("q2", "q5"):
        assert new <= set(rec["comparisons"]["C1"]["lines"][line])
        assert new <= set(rec["observed_event_counts"][line])
    assert rec["group_tier_counts"]["non_snow:standard_only"]["standard"]["n_stations"] == 1
    assert rec["group_tier_counts"]["snow:standard_only"]["standard"]["n_stations"] == 0


# ============================================================================ sealed slot (sealed_event_scores)
# The inputs a sealed slot hands this module (build plan BUILD_PLAN_sealed_entry.md, section 3), on the fixture
# world: the slot's cycles carry the development sealings, so every frozen list and score must equal the
# development one, and only the slot entries, the labels and the receipt checks differ. No sealed scope exists
# here; the "receipt" is a dict of the fixture package's own sha256.

SLOT_RECORD = {"slot": "holdout_rotation_year", "scope_id": "fixture_scope", "receipt_sha256": "e" * 64}


def _package_files(data_dir, edit=None) -> "ev.PackageFiles":
    files = {p.relative_to(data_dir).as_posix(): _sha(p) for p in sorted(Path(data_dir).rglob("*")) if p.is_file()}
    if edit:
        files = edit(files)
    return ev.PackageFiles(data_dir, files)


def _slot(world, frozen, **over):
    ctx = ev._FreezeContext(world["root"], world["contract"], world["data_dir"])
    s = {"population": list(POP),
         "cycles": {k: {"sealing": c["sealing"], "identity": c["info"], "water_year": c["water_year"]}
                    for k, c in ctx.cycles.items()},
         "package_files": _package_files(world["data_dir"]),
         "scoring_record": {"receipt_sha256": "e" * 64},
         "attribute_bin_edges": {"area": frozen["manifest"]["constants"]["attribute_bin_edges"]["area"]},
         "record": dict(SLOT_RECORD)}
    s.update(over)
    return s


def _slot_ctx(world, frozen, *, admitted=POP, **over):
    s = _slot(world, frozen, **over)
    return ev._FreezeContext(world["root"], world["contract"], world["data_dir"], admitted_basins=admitted,
                             slot_cycles=s["cycles"], package_files=s["package_files"],
                             scoring_record=s["scoring_record"])


def _slot_stage_c(world, cycle: int) -> Path:
    """The development stage-C stand-in of one cycle, carrying the slot (what the opening's hour-based
    summary of the slot and cycle carries)."""
    src = _stage_c(world, cycle)
    summary = json.loads(src.read_text())
    summary["slot"] = SLOT_RECORD["slot"]
    path = src.parent / "slot_assessment_scores.json"
    if not path.is_file():
        path.write_text(json.dumps(summary), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def slot_run(world, frozen, fake_nh, scored, compared):
    """freeze -> five scores -> compare of a sealed slot on the development cycles (one_year set, so the
    relabel of choice 4 shows); the development fixtures run first, so both sets of outputs exist."""
    out = world["root"] / "out" / "slot"
    mp = pytest.MonkeyPatch()
    mp.setattr(sc, "sealed_period_series", lambda *a, **k: pytest.fail("a sealed slot read through the "
                                                                       "development reader"))
    try:
        fr = _freeze(world, out / "frozen", slot=_slot(world, frozen))
        slot_frozen = {"dir": out / "frozen", **fr}
        pf = _package_files(world["data_dir"])
        scores = {}
        for k in range(1, 6):
            stage_c = _slot_stage_c(world, k)
            summary = json.loads(stage_c.read_text())
            run_dirs = {rid: r["nh_run_dir"] for rid, r in summary["run_receipts"].items()}
            sl = {"water_year": 2020 + k, "run_dirs": run_dirs, "package_files": pf, "series_reader": fake_nh,
                  "sealing_identity": (lambda s, _k=k: wa.check_assessment_sealing(s, cycle=_k,
                                                                                   project_root=world["root"])),
                  "record": {kk: v for kk, v in fr["manifest"]["slot"].items() if kk != "water_years"}}
            scores[k] = _score(world, slot_frozen, k, out / "scores", assessment_scores=stage_c, slot=sl)
        cmp_ = ev.compare(frozen_dir=out / "frozen", frozen_manifest_sha256=fr["manifest_sha256"],
                          score_paths=[scores[k]["path"] for k in range(1, 6)], out_dir=out / "compare",
                          slot={"record": scores[1]["record"]["slot"], "one_year": True,
                                "water_years": {k: 2020 + k for k in range(1, 6)}})
    finally:
        mp.undo()
    return {"frozen": slot_frozen, "scores": scores, "compare": cmp_, "out": out}


def test_slot_freeze_writes_the_development_lists_and_a_slot_entry(frozen, slot_run):
    d_dev, d_slot = frozen["dir"], slot_run["frozen"]["dir"]
    m_dev, m_slot = frozen["manifest"], slot_run["frozen"]["manifest"]
    assert set(m_slot["outputs"]) == set(m_dev["outputs"])
    for name in m_dev["outputs"]:
        assert (d_slot / name).read_bytes() == (d_dev / name).read_bytes(), name
    assert m_slot["slot"] == {**SLOT_RECORD, "water_years": {str(k): 2020 + k for k in range(1, 6)}}
    assert "slot" not in m_dev
    assert {k: v for k, v in m_slot.items() if k != "slot"} == m_dev
    assert m_slot["constants"]["attribute_bin_edges"]["area"] == m_dev["constants"]["attribute_bin_edges"]["area"]


def test_parallel_slot_freeze_writes_the_same_files(world, frozen, slot_run):
    """The sealed entry passes its workers on: the slot's inputs reach every worker process."""
    r = _freeze(world, world["root"] / "out" / "slot_parallel", slot=_slot(world, frozen), workers=2)
    assert r["manifest"]["outputs"] == slot_run["frozen"]["manifest"]["outputs"]


def test_slot_freeze_takes_the_area_edges_it_is_given(world, frozen, tmp_path_factory):
    """Choice 5: the sealed freeze uses the development area edges, not its own basins' quintiles; a bin
    with fewer than 30 basins reports counts only, as in development (compare)."""
    out = world["root"] / "out" / "slot_edges"
    given = [50.0, 100.0, 500.0, 1000.0]
    r = _freeze(world, out, slot=_slot(world, frozen, attribute_bin_edges={"area": given}))
    edges = r["manifest"]["constants"]["attribute_bin_edges"]
    assert edges["area"] == given and edges["area"] != frozen["manifest"]["constants"]["attribute_bin_edges"]["area"]
    assert edges["slope"] == frozen["manifest"]["constants"]["attribute_bin_edges"]["slope"]  # not given: own
    t = pd.read_csv(out / ev.FROZEN_ATTRIBUTES_CSV, dtype={"STAID": str}).set_index("STAID")
    assert t["area_bin"].tolist() == [ev.attribute_bin(AREAS[b], given) for b in POP]


def test_slot_freeze_takes_the_slope_edges_it_is_given(world, frozen):
    """Open point C (Omri 2026-12-13): the sealed entry passes the development slope edges too, and
    flashiness as None (off); the freeze bins the slot's slope values with the given edges."""
    out = world["root"] / "out" / "slot_slope_edges"
    area = frozen["manifest"]["constants"]["attribute_bin_edges"]["area"]
    given = [2.0, 3.0, 5.0, 8.0]
    r = _freeze(world, out, slot=_slot(world, frozen,
                                       attribute_bin_edges={"area": area, "slope": given, "flashiness": None}))
    edges = r["manifest"]["constants"]["attribute_bin_edges"]
    assert edges == {"area": area, "slope": given, "flashiness": None}
    assert edges["slope"] != frozen["manifest"]["constants"]["attribute_bin_edges"]["slope"]
    t = pd.read_csv(out / ev.FROZEN_ATTRIBUTES_CSV, dtype={"STAID": str}).set_index("STAID")
    slopes = {"01010101": 4.5, "03030303": 1.25, "05050505": 9.0}   # 07070707 has no slope: no bin
    assert {b: int(t.loc[b, "slope_bin"]) for b in slopes} == {b: ev.attribute_bin(v, given) for b, v in slopes.items()}
    assert t.loc["07070707", "slope_bin"] != t.loc["07070707", "slope_bin"]


@pytest.mark.parametrize("edit,match", [
    (lambda s: s.pop("attribute_bin_edges"), "area-bin edges from the development freeze"),
    (lambda s: s.update(attribute_bin_edges={"slope": [1, 2, 3, 4]}), "area-bin edges"),
    (lambda s: s.update(population=[]), "admitted population"),
    (lambda s: s.update(population=POP + POP[:1]), "lists a basin twice"),
    (lambda s: s["attribute_bin_edges"].update(snow=[1, 2, 3, 4]), "unknown attribute"),
])
def test_slot_freeze_refuses_incomplete_slot_inputs_before_writing(world, frozen, edit, match):
    s = _slot(world, frozen)
    s["attribute_bin_edges"] = dict(s["attribute_bin_edges"])
    edit(s)
    out = world["root"] / "out" / "slot_bad"
    with pytest.raises(ev.WyRotationEventScoreError, match=match):
        _freeze(world, out, slot=s)
    assert not (out / ev.FROZEN_MANIFEST).exists()


def test_slot_context_needs_the_scoring_record_the_receipt_files_and_every_cycle(world, frozen):
    s = _slot(world, frozen)
    base = dict(admitted_basins=POP, slot_cycles=s["cycles"], package_files=s["package_files"],
                scoring_record=s["scoring_record"])
    new = lambda **kw: ev._FreezeContext(world["root"], world["contract"], world["data_dir"],  # noqa: E731
                                         **{**base, **kw})
    with pytest.raises(ev.WyRotationEventScoreError, match="verify_scope_for_scoring"):
        new(scoring_record=None)
    with pytest.raises(ev.WyRotationEventScoreError, match="verify_scope_for_scoring"):
        new(scoring_record={"receipt_sha256": ""})
    with pytest.raises(ev.WyRotationEventScoreError, match="package files"):
        new(package_files=None)
    with pytest.raises(ev.WyRotationEventScoreError, match="every cycle"):
        new(slot_cycles={k: v for k, v in s["cycles"].items() if k != 3})
    with pytest.raises(ev.WyRotationEventScoreError, match="only in a sealed slot"):
        ev._FreezeContext(world["root"], world["contract"], world["data_dir"], package_files=s["package_files"])
    assert new().admitted_basins == frozenset(POP)


def test_a_basin_outside_the_development_population_is_read_only_in_a_slot_that_admits_it(world, frozen,
                                                                                         monkeypatch):
    """Plan test 3: in development the c9cb6ed refusal still fires (no package file is looked up); a slot
    admits its own population, and even then a basin file is read only once it matches the receipt."""
    held_out = "09090909"
    rows = json.loads((frozen["dir"] / ev.FROZEN_THRESHOLDS_JSON).read_text())["rows"]
    rows = dict(rows, **{held_out: rows[POP[0]]})
    dev = ev._FreezeContext(world["root"], world["contract"], world["data_dir"])
    slot = _slot_ctx(world, frozen, admitted=POP + [held_out])
    assert held_out in slot.admitted_basins and held_out not in dev.admitted_basins
    for mod, name in ((ev.rot, "read_admissible_period_targets"), (nre, "rotation_basin_area")):
        monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail("a package file was read"))
    with pytest.raises(ev.WyRotationEventScoreError, match="sealed-set check"):
        ev._derive_area(dev, held_out, dev.cycles[1]["sealing"])
    with pytest.raises(ev.WyRotationEventScoreError, match="not listed in the receipt's package files"):
        ev._derive_area(slot, held_out, slot.cycles[1]["sealing"])


@pytest.mark.parametrize("what", ["basin", "gap"])
def test_slot_refuses_a_package_file_that_differs_from_the_receipt_before_reading_it(world, frozen, monkeypatch,
                                                                                    what):
    def edit(files):
        key = next(k for k in files if (k.endswith(".nc") if what == "basin" else
                                        k == Path(sc.GAP_TIMESTAMPS_RELATIVE).as_posix()))
        return dict(files, **{key: "0" * 64})

    pf = _package_files(world["data_dir"], edit)
    if what == "gap":
        s = _slot(world, frozen)
        monkeypatch.setattr(sc, "load_package_gap_timestamps", lambda *a, **k: pytest.fail("gap file read"))
        with pytest.raises(ev.WyRotationEventScoreError, match=r"gap-hour file \(receipt\)"):
            ev._FreezeContext(world["root"], world["contract"], world["data_dir"], admitted_basins=POP,
                              slot_cycles=s["cycles"], package_files=pf, scoring_record=s["scoring_record"])
        return
    ctx = _slot_ctx(world, frozen, package_files=pf)
    rows = json.loads((frozen["dir"] / ev.FROZEN_THRESHOLDS_JSON).read_text())["rows"]
    for mod, name in ((ev.rot, "read_admissible_period_targets"), (nre, "rotation_basin_area")):
        monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail("a package file was read"))
    bad = [b for b in POP if any(Path(ev.basin_netcdf_path(world["data_dir"], b)).resolve()
                                 == (Path(world["data_dir"]) / k).resolve()
                                 for k, v in pf.files.items() if v == "0" * 64)]
    assert len(bad) == 1
    with pytest.raises(ev.WyRotationEventScoreError, match=r"package file \(receipt\)"):
        ev.freeze_basin(bad[0], ctx, rows)


def _slot_score_args(world, slot_frozen, k, pf, reader):
    stage_c = _slot_stage_c(world, k)
    summary = json.loads(stage_c.read_text())
    return dict(assessment_scores=stage_c, slot={
        "water_year": 2020 + k, "run_dirs": {rid: r["nh_run_dir"] for rid, r in summary["run_receipts"].items()},
        "package_files": pf, "series_reader": reader,
        "sealing_identity": lambda s: wa.check_assessment_sealing(s, cycle=k, project_root=world["root"]),
        "record": {kk: v for kk, v in slot_frozen["manifest"]["slot"].items() if kk != "water_years"}})


def test_slot_score_checks_every_basin_file_against_the_receipt_before_the_reader(world, fake_nh, slot_run):
    """Review 2026-12-13, finding 1: the score job is a new process (an empty PackageFiles), and the reader
    derives each basin's area from its package .nc, so every basin file the reader is asked for must already
    match the receipt when the reader is called; a file that differs refuses before the reader runs."""
    data_dir = Path(world["data_dir"])
    calls = []

    def reader(pf):
        def read(**kw):
            calls.append(list(kw["basin_ids"]))
            for b in kw["basin_ids"]:
                rel = Path(ev.basin_netcdf_path(data_dir, b)).resolve().relative_to(pf.package_dir).as_posix()
                assert rel in pf._checked, f"basin {b}: package file not checked before the reader"
            return fake_nh(**kw)
        return read

    pf = _package_files(data_dir)
    _score(world, slot_run["frozen"], 1, world["root"] / "out" / "slot_rcpt_ok",
           **_slot_score_args(world, slot_run["frozen"], 1, pf, reader(pf)))
    assert calls and all(calls)

    frozen_c1 = json.loads((slot_run["frozen"]["dir"] / ev.FROZEN_EVENTS_TEMPLATE.format(cycle=1)).read_text())
    bad = next(b for b in POP if frozen_c1["basins"][b]["status"] == ev.STATUS_SCORED)
    bad_rel = Path(ev.basin_netcdf_path(data_dir, bad)).resolve().relative_to(data_dir.resolve()).as_posix()
    pf = _package_files(data_dir, lambda files: dict(files, **{bad_rel: "0" * 64}))
    calls.clear()
    out = world["root"] / "out" / "slot_rcpt_bad"
    with pytest.raises(ev.WyRotationEventScoreError, match=rf"basin {bad} package file \(receipt\)"):
        _score(world, slot_run["frozen"], 1, out, **_slot_score_args(world, slot_run["frozen"], 1, pf, reader(pf)))
    assert calls == [] and not out.exists()


def test_package_files_refuse_a_path_outside_the_package_and_hash_once(world, tmp_path, monkeypatch):
    pf = _package_files(world["data_dir"])
    with pytest.raises(ev.WyRotationEventScoreError, match="not below the receipt's package"):
        pf.check(tmp_path / "x.nc", "basin file")
    nc = next(p for p in sorted(Path(world["data_dir"]).rglob("*.nc")))
    assert pf.check(nc, "basin file") == nc.resolve()
    monkeypatch.setattr(sc, "sha256_file", lambda *a, **k: pytest.fail("hashed twice"))
    assert pf.check(nc, "basin file") == nc.resolve()


def test_slot_area_is_the_hour_scorers_area_with_the_slots_sealing(world, frozen, monkeypatch):
    """Plan test 4 (design section 4a), as far as the fixture goes: in a slot the event area is
    nh_raw_space_evaluation.rotation_basin_area on the hour scorer's .nc lookup with the slot cycle's own
    sealing object, after the receipt check of that file."""
    from src.baseline.nh_seed_evaluation import basin_netcdf_path
    ctx = _slot_ctx(world, frozen)
    calls, real = [], nre.rotation_basin_area
    checked = []
    real_check = ctx.package_files.check

    def check(path, what):
        checked.append(Path(path).resolve())
        return real_check(path, what)

    monkeypatch.setattr(ctx.package_files, "check", check)
    monkeypatch.setattr(nre, "rotation_basin_area", lambda nc, **kw: calls.append((Path(nc), kw)) or real(nc, **kw))
    for k, c in ctx.cycles.items():
        area, reason = ev._derive_area(ctx, POP[1], c["sealing"])
        nc, kw = calls[-1]
        assert reason is None and kw["sealing"] is c["sealing"]
        assert nc == Path(basin_netcdf_path(world["data_dir"], POP[1])) and checked[-1] == nc.resolve()
        result, none = real(nc, basin_id=POP[1], target_variable=sc.TARGET, sealing=c["sealing"])
        assert none is None and area == float(result.area_km2)


def test_year_start_on_wy2026_is_the_first_lead_hours():
    """Plan test 5: WY2026 has no package-start clipping, so its year start is the first lead hours."""
    first, n = ev.water_year_grid(2026)
    assert str(np.datetime_as_string(first, unit="h")) == "2025-10-01T00" and n == 365 * 24
    end, rec = ev.year_start_end_from_history(_history("01/10/2025", "30/09/2026"), first, n, 6)
    assert end == 6 and rec["rule"] == "first lead hours"


def test_slot_scores_equal_the_development_scores_apart_from_the_slot_entries(scored, slot_run):
    for k in range(1, 6):
        dev, got = scored[k]["record"], slot_run["scores"][k]["record"]
        assert got["slot"] == SLOT_RECORD
        assert got["frozen_manifest_sha256"] == slot_run["frozen"]["manifest_sha256"]
        same = lambda r: {kk: v for kk, v in r.items()  # noqa: E731
                          if kk not in ("slot", "frozen_manifest_sha256", "assessment_scores")}
        assert same(got) == same(dev)


def test_one_year_relabel_changes_labels_only(compared, slot_run):
    """Plan test 9 (choice 4): the WY2026 slots relabel k and add a note; every number is the development
    one."""
    dev, got = compared["record"], slot_run["compare"]["record"]
    differ = {k for k in set(dev) | set(got) if dev.get(k) != got.get(k)}
    assert differ <= {"frozen_manifest_sha256", "score_files", "slot", "water_years", "one_year", "count_label",
                      "definitions", "figures"}
    assert got["one_year"] is True and got["count_label"] == ev.ONE_YEAR_COUNT_LABEL
    assert got["water_years"] == {str(k): 2020 + k for k in range(1, 6)}
    d_dev, d_got = dev["definitions"], got["definitions"]
    assert {k for k in set(d_dev) | set(d_got) if d_dev.get(k) != d_got.get(k)} == {"k5", "one_year"}
    assert d_got["k5"].startswith(ev.ONE_YEAR_COUNT_LABEL) and d_got["one_year"] == ev.ONE_YEAR_NOTE
    md = (slot_run["out"] / "compare" / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert "sealed slot holdout_rotation_year" in md and ev.ONE_YEAR_NOTE in md
    dev_md = (compared["out"] / ev.COMPARISON_MD).read_text(encoding="utf-8")
    assert dev_md.splitlines()[4:] == md.splitlines()[4:]   # the tables are the development tables


def test_score_and_compare_refuse_a_freeze_of_the_other_kind(world, frozen, fake_nh, slot_run):
    with pytest.raises(ev.WyRotationEventScoreError, match="disagree on the sealed slot"):
        _score(world, slot_run["frozen"], 1, world["root"] / "out" / "slot_mixed")       # slot freeze, dev score
    with pytest.raises(ev.WyRotationEventScoreError, match="disagree on the sealed slot"):
        _score(world, frozen, 1, world["root"] / "out" / "slot_mixed2",
               slot={"record": {"slot": "dev_wy2026"}, "water_year": 2021})              # dev freeze, slot score
    with pytest.raises(ev.WyRotationEventScoreError, match="disagree on the sealed slot"):
        ev.compare(frozen_dir=slot_run["frozen"]["dir"], frozen_manifest_sha256=slot_run["frozen"]["manifest_sha256"],
                   score_paths=[slot_run["scores"][k]["path"] for k in range(1, 6)],
                   out_dir=world["root"] / "out" / "slot_mixed3")


# ============================================================================ development regression (sealed entry)

# Normalised sha256 of every development output of the fixture world (freeze, five scores and the comparison,
# on the older table and on the tiered final table). The values are those of commit 9abc5c7's module, before
# the sealed event-score entry (src/baseline/sealed_event_scores.py) refactored it; the refactored module was
# checked to write the same bytes as both 8090743 and 9abc5c7, and the development path must keep doing so.
# Normalisation replaces only what differs between checkouts and temporary
# folders, each by a named placeholder: the world and project root paths, the code fingerprints
# (module_sha256, the shared_files_sha256 values, repo_commit), and every sha256 of a file of the world, which
# becomes that file's own normalised sha256. Binary files (PNG figures, pickles, NetCDF) are hashed raw, so a
# different matplotlib version can change the PNG entries. The freeze manifest also records the sha256 of the
# project's selection policy (config/stage1_compact_package_selection_v001.yaml); it is normalised to
# <selection_policy> as well, so a checkout that rewrites that file to CRLF (a fresh Windows clone with
# core.autocrlf=true) gives the same values. repo_commit is null when pytest's temp folder lies outside a git
# checkout (e.g. --basetemp=C:/pt_rm) and the commit inside one; both normalise to <repo_commit>. Before
# 2026-12-13 these values passed only with a temp folder inside the repo. Both normalisations were added then
# and the 16 entries that carry the selection-policy sha (both freeze manifests, the ten score records, the
# four comparison files) re-recorded; the other 22 entries did not change.
DEV_OUTPUT_GOLDEN = {
    "out/compare/area_vs_peak_lag_C1_q2.png":
        "c6835d7a4545a18887ba77b217dd65bb18972b834e9bb1903bc3b71cc5ac5be8",
    "out/compare/event_score_comparison.json":
        "3cffa08f0f13a7a7163b2751d3cc9a4f854cef5958ded2ea6d582187594fe4f0",
    "out/compare/event_score_comparison.md":
        "bf222f49501a9e27100ec1352e106b304bbbc219c205819bca294f11fc3d7db0",
    "out/compare/slope_vs_peak_lag_C1_q2.png":
        "333646b50f41192a3f545b27d8a8e34db16ea096b6fde8ed93e011bd51624a84",
    "out/compare_final_e2e/area_vs_peak_lag_C1_q2.png":
        "c6835d7a4545a18887ba77b217dd65bb18972b834e9bb1903bc3b71cc5ac5be8",
    "out/compare_final_e2e/event_score_comparison.json":
        "48578267320cb00eda91af18ec6ab99727fa60311cd5b9c3c0bffbe961f88de9",
    "out/compare_final_e2e/event_score_comparison.md":
        "0d648b408e09649677802f15a93e4245591b94e910e2af078930199e16d09117",
    "out/compare_final_e2e/slope_vs_peak_lag_C1_q2.png":
        "333646b50f41192a3f545b27d8a8e34db16ea096b6fde8ed93e011bd51624a84",
    "out/frozen/basin_attributes.csv":
        "c9e04b61ffa8bc9ece51c9faef715fb26ee938141c043a375eef80e6257d2013",
    "out/frozen/event_thresholds.csv":
        "a76831ac5887176416f01be917a607e26d54d10d7b575204645456f7fa847c1b",
    "out/frozen/event_thresholds.json":
        "78ed8cbdc79f517bb75b24dc418df458817627608feb5bd60cd887853621767b",
    "out/frozen/freeze_manifest.json":
        "f7293c310d18543dee1a1644ea72013463bdac405d0925f483e8f3d6a30eb4e7",
    "out/frozen/observed_counts.csv":
        "e38881a8f69c116d01dd4edaebc0d65d4954fe720ba7c872afa5fc304f553910",
    "out/frozen/observed_events_cycle1.json":
        "18cccba999ccf49f3ce174928332e076e5e3457f8bc4181122b2d3c0daab2168",
    "out/frozen/observed_events_cycle2.json":
        "edfcc69382f7c069ad52d5df7b4e0be180ac3382e8c273cfeac9d88bce3f7d1d",
    "out/frozen/observed_events_cycle3.json":
        "db645f50aec0d37e0def211f281efc654d5b56930c569cf84926990d5e58c6ca",
    "out/frozen/observed_events_cycle4.json":
        "a4772c235b3e355bee975ba1cd4f3f068b4b71c9bcc6ddc874f53282df0d9f67",
    "out/frozen/observed_events_cycle5.json":
        "52939ff549ed216873dd4591d68fbf9c6250a889a097a3a34014dfa9d3ef4002",
    "out/frozen_final_e2e/basin_attributes.csv":
        "c9e04b61ffa8bc9ece51c9faef715fb26ee938141c043a375eef80e6257d2013",
    "out/frozen_final_e2e/event_thresholds.csv":
        "cb8fef9ea450e3a2f48bbe9aebff850f87fa75929c446fb4097ffc3309c545b7",
    "out/frozen_final_e2e/event_thresholds.json":
        "c384c33e371d1d743e5d68c497fb1b436677b26eb441a0d0e10086d389258b30",
    "out/frozen_final_e2e/freeze_manifest.json":
        "203ff5c289a4ac621e6bec7836a1c59580c4c8b14c3f3f9600b881e66280685c",
    "out/frozen_final_e2e/observed_counts.csv":
        "ad1f96b9977a00d1a71b55e3607cbbcff4a4c8195172d657873bff6e508b6c7d",
    "out/frozen_final_e2e/observed_events_cycle1.json":
        "18cccba999ccf49f3ce174928332e076e5e3457f8bc4181122b2d3c0daab2168",
    "out/frozen_final_e2e/observed_events_cycle2.json":
        "edfcc69382f7c069ad52d5df7b4e0be180ac3382e8c273cfeac9d88bce3f7d1d",
    "out/frozen_final_e2e/observed_events_cycle3.json":
        "db645f50aec0d37e0def211f281efc654d5b56930c569cf84926990d5e58c6ca",
    "out/frozen_final_e2e/observed_events_cycle4.json":
        "a4772c235b3e355bee975ba1cd4f3f068b4b71c9bcc6ddc874f53282df0d9f67",
    "out/frozen_final_e2e/observed_events_cycle5.json":
        "52939ff549ed216873dd4591d68fbf9c6250a889a097a3a34014dfa9d3ef4002",
    "out/scores/cycle1_event_scores.json":
        "32177ee97932b6ff1933f0a0762f2178780d9e31f4b2af7946e2316e4ff8f957",
    "out/scores/cycle2_event_scores.json":
        "99571724f2ad832c673a89a8baf8361948f039609da7856f7717f304c0048ef6",
    "out/scores/cycle3_event_scores.json":
        "223ff9a268b4a607e0cf3f55b7a9eef369eea01cd3107a7456a09eda5441e2fc",
    "out/scores/cycle4_event_scores.json":
        "9867dcc064917f88d9b9624340ab1a18271946d469e2ff936c02260870bb41ae",
    "out/scores/cycle5_event_scores.json":
        "62998ac6b2e774bb1521146a275b560f668f0aa299a6d7f5b5b88187b11eca58",
    "out/scores_final_e2e/cycle1_event_scores.json":
        "da2e603e08cd75ea1952184dbb6bf10243c8ab2c77efbafaf088f6ae12f83bc9",
    "out/scores_final_e2e/cycle2_event_scores.json":
        "2f9b4824556f503d49d3966871cb5e5734146e8c69a72a9d3a3688327238e388",
    "out/scores_final_e2e/cycle3_event_scores.json":
        "753540292dd0ab56c2ac8a29de83012328a7c4e5a56affa94b8934eb10d1f517",
    "out/scores_final_e2e/cycle4_event_scores.json":
        "3a103ad05ca866e459a067b62c5f9eb3b5ede56cc87898a0133f644c30227606",
    "out/scores_final_e2e/cycle5_event_scores.json":
        "87f94b0128d577990665692c82e3a0365955a46c04c84ef5fdc5f8785cff07ed",
}
_TEXT_SUFFIXES = {".json", ".csv", ".md", ".yml", ".yaml", ".txt"}


def _normalised_shas(world, files) -> dict[str, str]:
    import re

    root = Path(world["root"])
    index = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            index.setdefault(_sha(p), p)
    volatile = {ev._own_sha256(): "<module_sha256>"}
    volatile.update({v: f"<shared:{k}>" for k, v in ev.shared_files_sha256().items()})
    volatile[_sha(SELECTION_POLICY)] = "<selection_policy>"  # whatever line endings the checkout gave it
    commit = ev._repo_commit(root)
    paths = set()
    for base, tag in ((root, "<WORLD>"), (ROOT, "<PROJECT>")):
        for b in (base, base.resolve()):
            paths |= {(str(b), tag), (b.as_posix(), tag), (json.dumps(str(b))[1:-1], tag)}
    paths = sorted(paths, key=lambda x: (-len(x[0]), x))
    memo = {}

    def norm(p: Path) -> str:
        if p in memo:
            return memo[p]
        if p.suffix not in _TEXT_SUFFIXES:
            memo[p] = _sha(p)
            return memo[p]
        text = p.read_text(encoding="utf-8")
        for s, tag in paths:
            text = text.replace(s, tag)
        text = text.replace("\\\\", "/")
        if commit:
            text = text.replace(commit, "<repo_commit>")
        # outside a git checkout (a temp folder such as C:/pt_rm) the module records no commit at all
        text = text.replace('"repo_commit": null', '"repo_commit": "<repo_commit>"')

        def sub(m):
            tok = m.group(0)
            if tok in volatile:
                return volatile[tok]
            if tok in index and index[tok] != p:
                return "<file:" + norm(index[tok]) + ">"
            return tok

        memo[p] = hashlib.sha256(re.sub(r"[0-9a-f]{64}", sub, text).encode("utf-8")).hexdigest()
        return memo[p]

    return {Path(f).relative_to(root).as_posix(): norm(Path(f)) for f in files}


def test_development_outputs_are_unchanged_by_the_sealed_refactor(world, frozen, scored, compared, compared_final):
    root = Path(world["root"])
    files = [p for d in ("frozen", "compare", "frozen_final_e2e", "scores_final_e2e", "compare_final_e2e")
             for p in sorted((root / "out" / d).rglob("*")) if p.is_file()]
    files += [Path(scored[k]["path"]) for k in range(1, 6)]
    got = _normalised_shas(world, files)
    import os

    dump = os.environ.get("FLASHNH_DEV_GOLDEN_DUMP")
    if dump:
        Path(dump).write_text(json.dumps(got, indent=1, sort_keys=True), encoding="utf-8")
    if DEV_OUTPUT_GOLDEN is None:
        pytest.fail("no golden recorded")
    assert got == DEV_OUTPUT_GOLDEN
