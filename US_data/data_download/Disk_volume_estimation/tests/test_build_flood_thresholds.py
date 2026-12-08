"""Tests for scripts/build_flood_thresholds.py (flood thresholds + RBI + floor step).

Synthetic and small: tiny hourly NetCDFs in pytest's tmp_path. The method-unchanged
tests compare against the frozen scratch script by path and skip when it is absent.

2026-12-08 (usable year at 80 %, tiers, regional estimate, floor on every tier): the frozen
reference is now version 2 (flood_thresholds_v2_80pct.py). Old tests changed only where the
rule changed: the sub-threshold RBI year (85 % -> 75 % valid), the design-text comparison
(90 % -> 80 %), the manifest's min_valid_fraction (0.9 -> 0.8), synthetic site C's gap
(Jan-Feb -> Jan-Mar, so its gappy years stay below 80 %) and the floor fixture (the floor step
now reads the tiered table: has_threshold/tier instead of eligible).
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts" / "build_flood_thresholds.py"
_SCRATCH = _ROOT / ".scratch_local" / "threshold_calibration_20261203"
_FROZEN = _SCRATCH / "flood_thresholds_v2_80pct.py"  # version 2, usable year at 80 % (2026-12-08)
_FROZEN_SHA_PREFIX = "3288f533"
_FROZEN_V1 = _SCRATCH / "flood_thresholds.py"  # version 1 (90 %), kept untouched
_FROZEN_V1_SHA_PREFIX = "1eacee1f"
_DESIGN = _SCRATCH / "RBI_DESIGN_20261206.md"


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bft = _load("build_flood_thresholds", _SCRIPT)


def _frozen_available() -> bool:
    return _FROZEN.exists() and hashlib.sha256(_FROZEN.read_bytes()).hexdigest().startswith(_FROZEN_SHA_PREFIX)


needs_frozen = pytest.mark.skipif(not _frozen_available(), reason="frozen scratch script not present")


def _hours(wy_first: int, wy_last: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{wy_first - 1}-10-01", f"{wy_last}-09-30 23:00", freq="h")


def _write_nc(path: pathlib.Path, times, values) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset({"streamflow": ("time", np.asarray(values, dtype=np.float32))},
                    coords={"time": pd.DatetimeIndex(times)})
    ds.to_netcdf(path)
    return path


# ---------------------------------------------------------------------------
# RBI
# ---------------------------------------------------------------------------

def test_rbi_known_step_series():
    t = _hours(2001, 2001)  # 8760 h
    n, k = len(t), 1000
    v = np.where(np.arange(n) < k, 1.0, 3.0)
    rb = bft.rbi_by_year(pd.Series(v, index=t))
    row = rb.loc[2001]
    assert bool(row.usable)
    assert row.n_pairs == n - 1
    assert row.sum_abs_dq == 2.0
    expected_sum_q = (k - 1) * 1.0 + (n - k) * 3.0  # Q_t over t = 1..n-1
    assert row.sum_q == expected_sum_q
    assert row.rbi_y == pytest.approx(2.0 / expected_sum_q, rel=1e-15)


def test_rbi_pairs_stay_inside_water_year():
    t = _hours(2001, 2002)
    v = np.where(t < pd.Timestamp("2001-10-01"), 1.0, 5.0)  # jump exactly at the WY boundary
    rb = bft.rbi_by_year(pd.Series(v, index=t))
    assert rb.loc[2001, "n_pairs"] == 8760 - 1
    assert rb.loc[2002, "n_pairs"] == 8760 - 1
    assert rb.loc[2001, "sum_abs_dq"] == 0.0 and rb.loc[2002, "sum_abs_dq"] == 0.0
    assert rb.loc[2001, "rbi_y"] == 0.0 and rb.loc[2002, "rbi_y"] == 0.0


@pytest.mark.parametrize("gap_as", ["nan", "missing_stamp"])
def test_rbi_gap_not_bridged(gap_as):
    t = _hours(2001, 2001)
    v = np.where(np.arange(len(t)) <= 100, 1.0, 5.0)  # level change hidden by the gap at hour 100
    q = pd.Series(v, index=t)
    q.iloc[100] = np.nan
    if gap_as == "missing_stamp":
        q = q.drop(t[100])
    rb = bft.rbi_by_year(q)
    row = rb.loc[2001]
    assert row.sum_abs_dq == 0.0  # bridging 1 -> 5 across the gap would add 4
    assert row.n_pairs == 8760 - 1 - 2
    assert row.sum_q == 99 * 1.0 + (8760 - 102) * 5.0
    assert row.rbi_y == 0.0


def test_rbi_zero_flow_year_undefined_and_counted():
    t = _hours(2001, 2002)
    i = np.arange(len(t))
    v = np.where(t < pd.Timestamp("2001-10-01"), 0.0, np.where(i % 2 == 0, 1.0, 2.0))
    q = pd.Series(v, index=t)
    a = bft.annual(q)
    rb = bft.rbi_by_year(q, a)
    assert bool(rb.loc[2001, "usable"]) and rb.loc[2001, "sum_q"] == 0.0
    assert np.isnan(rb.loc[2001, "rbi_y"])
    y2 = rb.loc[2002]
    assert y2.rbi_y == pytest.approx(8759 / y2.sum_q)
    row = bft.rbi_site_row("X", "development", rb, bft.daily_rbi_by_year(q, a))
    assert row["n_usable_years"] == 2 and row["n_rbi_years"] == 1 and row["n_zero_flow_years"] == 1
    assert row["rbi_hourly_median"] == pytest.approx(y2.rbi_y)
    assert row["rbi_hourly_p25"] == row["rbi_hourly_p75"] == row["rbi_hourly_median"]


def test_rbi_year_below_80_percent_not_used():
    t = _hours(2001, 2002)
    v = np.ones(len(t))
    v[t >= pd.Timestamp("2001-10-01")] = np.where(np.arange(8760) % 2 == 0, 1.0, 9.0)  # very flashy WY2002
    q = pd.Series(v, index=t)
    wy2002 = np.flatnonzero(t >= pd.Timestamp("2001-10-01"))
    q.iloc[wy2002[: int(0.25 * 8760)]] = np.nan  # 75 % valid -> not usable
    a = bft.annual(q)
    rb = bft.rbi_by_year(q, a)
    assert not bool(rb.loc[2002, "usable"]) and np.isnan(rb.loc[2002, "rbi_y"])
    assert rb.loc[2002, "n_pairs"] > 0  # sums are still reported for the year
    row = bft.rbi_site_row("X", "development", rb, bft.daily_rbi_by_year(q, a))
    assert row["n_usable_years"] == 1 and row["n_rbi_years"] == 1
    assert row["rbi_hourly_median"] == 0.0
    assert row["first_usable_wy"] == row["last_usable_wy"] == 2001


def test_rbi_usable_years_match_annual_maxima():
    rng = np.random.default_rng(1)
    t = _hours(2001, 2003)
    q = pd.Series(rng.gamma(2.0, 1.0, len(t)), index=t)
    q[(t >= pd.Timestamp("2002-01-01")) & (t < pd.Timestamp("2002-03-01"))] = np.nan
    a = bft.annual(q)
    rb = bft.rbi_by_year(q)
    assert list(rb.index) == list(a.index)
    assert (rb.usable == a.usable).all()


def test_daily_rbi_simple_case():
    t = _hours(2001, 2001)
    day = (t - t[0]).days
    v = np.where(day % 2 == 0, 1.0, 3.0)  # daily means alternate 1, 3, 1, ...
    q = pd.Series(v, index=t)
    daily = bft.daily_rbi_by_year(q)
    n_days = 365  # days 0..364: pairs 1..364, all |diff| = 2
    sum_q = sum(1.0 if d % 2 == 0 else 3.0 for d in range(1, n_days))
    assert daily.loc[2001] == pytest.approx(2 * (n_days - 1) / sum_q)
    # one incomplete day (a single missing hour on day 10) drops pairs (9,10) and (10,11)
    q2 = q.copy()
    q2.iloc[10 * 24 + 5] = np.nan
    sum_q2 = sum_q - (1.0 if 10 % 2 == 0 else 3.0) - (1.0 if 11 % 2 == 0 else 3.0)
    assert bft.daily_rbi_by_year(q2).loc[2001] == pytest.approx(2 * (n_days - 3) / sum_q2)
    # hourly RBI of the same series: one change per day boundary
    rb = bft.rbi_by_year(q)
    assert rb.loc[2001, "sum_abs_dq"] == 2 * (n_days - 1)


def test_rbi_definition_is_verbatim_from_design():
    if not _DESIGN.exists():
        pytest.skip("design file not present")
    text = " ".join(_DESIGN.read_text(encoding="utf-8").split())
    # the design text was written under the 90 % rule; the only change is the usable-year fraction
    assert "≥ 90 % valid hours" in text
    assert bft.RBI_DEFINITION in text.replace("≥ 90 % valid hours", "≥ 80 % valid hours")


# ---------------------------------------------------------------------------
# Membership
# ---------------------------------------------------------------------------

def _sites(path: pathlib.Path, ids) -> pathlib.Path:
    pd.DataFrame({"STAID": list(ids)}).to_csv(path, index=False)
    return path


def _touch(root: pathlib.Path, shard: str, sid: str, suffix: str = "_hourly.nc") -> pathlib.Path:
    d = root / shard / "canonical"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{sid}{suffix}"
    p.write_bytes(b"x")
    return p


@pytest.fixture
def two_folder_layout(tmp_path):
    main_list = _sites(tmp_path / "sites_dev_main.csv", ["01000001", "01000002", "01000003"])
    early_list = _sites(tmp_path / "sites_dev_early.csv", ["02000001", "02000002"])
    r = tmp_path / "run"
    _touch(r / "dev_main", "shard_00", "01000001")
    _touch(r / "dev_main", "shard_01", "01000002")
    _touch(r / "dev_main_r2", "shard_00", "01000003")
    _touch(r / "dev_early", "shard_00", "02000001")
    _touch(r / "dev_early_r2", "shard_00", "02000002")
    groups = [("dev_main", main_list, [r / "dev_main", r / "dev_main_r2"]),
              ("dev_early", early_list, [r / "dev_early", r / "dev_early_r2"])]
    return r, groups


def test_membership_clean_case_and_tmp_ignored(two_folder_layout):
    r, groups = two_folder_layout
    _touch(r / "dev_main_r2", "shard_00", "01000009", suffix="_hourly.nc.tmp")  # leftover, not in any list
    files, file_group, report = bft.files_from_groups(groups)
    assert sorted(files) == ["01000001", "01000002", "01000003", "02000001", "02000002"]
    assert file_group["01000003"] == "dev_main" and file_group["02000002"] == "dev_early"
    g = {x["name"]: x for x in report["groups"]}
    assert g["dev_main"]["n_found"] == 3 and g["dev_main"]["n_missing"] == 0
    assert g["dev_main"]["n_nc_tmp_ignored"] == 1 and g["dev_early"]["n_nc_tmp_ignored"] == 0
    assert all(str(p).endswith("_hourly.nc") for p in files.values())


def test_membership_duplicate_across_folders_fails(two_folder_layout):
    r, groups = two_folder_layout
    _touch(r / "dev_main_r2", "shard_03", "01000001")
    with pytest.raises(bft.MembershipError, match="01000001 appears twice"):
        bft.files_from_groups(groups)


def test_membership_duplicate_across_shards_fails(two_folder_layout):
    r, groups = two_folder_layout
    _touch(r / "dev_early", "shard_01", "02000001")
    with pytest.raises(bft.MembershipError, match="02000001 appears twice"):
        bft.files_from_groups(groups)


def test_membership_wrong_count_reports_missing(two_folder_layout):
    r, groups = two_folder_layout
    (r / "dev_main_r2" / "shard_00" / "canonical" / "01000003_hourly.nc").unlink()
    with pytest.raises(bft.MembershipError, match=r"\[dev_main\] 2 sites with a file, expected 3; missing 1: \['01000003'\]"):
        bft.files_from_groups(groups)


def test_membership_site_outside_group_list_fails(two_folder_layout):
    r, groups = two_folder_layout
    _touch(r / "dev_early_r2", "shard_00", "09999999")
    with pytest.raises(bft.MembershipError, match=r"\[dev_early\] file site 09999999 is not in the group's site list"):
        bft.files_from_groups(groups)


def test_membership_site_of_other_group_fails(two_folder_layout):
    r, groups = two_folder_layout
    (r / "dev_main_r2" / "shard_00" / "canonical" / "01000003_hourly.nc").unlink()
    _touch(r / "dev_early_r2", "shard_00", "01000003")  # a dev_main site in a dev_early folder
    with pytest.raises(bft.MembershipError, match=r"\[dev_early\] file site 01000003 is not in the group's site list"):
        bft.files_from_groups(groups)


def test_membership_overlapping_lists_fail(tmp_path, two_folder_layout):
    r, groups = two_folder_layout
    bad = _sites(tmp_path / "early_bad.csv", ["02000001", "02000002", "01000001"])
    with pytest.raises(bft.MembershipError, match="overlap"):
        bft.files_from_groups([groups[0], ("dev_early", bad, groups[1][2])])


def test_membership_failure_exits_nonzero(tmp_path, two_folder_layout, capsys):
    r, groups = two_folder_layout
    _touch(r / "dev_main_r2", "shard_03", "01000001")
    argv = ["build", "--out-dir", str(tmp_path / "out"), "--attrs", str(tmp_path / "unused.csv"),
            "--population", "development"]
    for name, lst, roots in groups:
        argv += ["--group", name, str(lst), *map(str, roots)]
    assert bft.main(argv) == 2
    assert "MEMBERSHIP CHECK FAILED" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# Floor step
# ---------------------------------------------------------------------------

@pytest.fixture
def threshold_table(tmp_path):
    """A small flood_thresholds_tiered.csv: area 36 km2, so m3/s = mm/h * 10. The mm/h values are
    exact literals (the floor boundaries are tested on them); m3/s agree to rounding."""
    rows = [  # STAID, tier, has_threshold, q2_mmh, q5_mmh, record_max_m3s
        ("01000001", "standard", True, 0.01, 0.2, 5.0),          # q2 below every floor tested
        ("01000002", "standard", True, 0.02, 0.03, 0.4),         # q2 exactly at 0.02: not lifted at 0.02
        ("01000003", "standard", True, 1.25, 3.025, 40.0),       # never lifted
        ("01000004", "regional_estimate", False, np.nan, np.nan, np.nan),  # no threshold
        ("01000005", "lower_confidence", True, 0.05, 0.075, 3.0),  # q2 exactly at 0.05: not lifted
        ("01000006", "regional_estimate", True, 0.015, 0.04, 0.3),  # flag turns on at floor 0.05
    ]
    df = pd.DataFrame(rows, columns=["STAID", "tier", "has_threshold", "q2_mmh", "q5_mmh", "record_max_m3s"])
    df["q_source"] = np.where(~df.has_threshold, "none",
                              np.where(df.tier == "regional_estimate", "regional_huc02_area_ols", "at_site"))
    df["no_threshold_reason"] = np.where(df.has_threshold, "", "region_not_fitted")
    df["n_usable"] = [20, 18, 30, 5, 12, 3]
    df["n_years_any_data"] = df["n_usable"] + 1
    df["DRAIN_SQKM"] = 36.0
    df["HUC02"] = ["01", "01", "02", "02", "02", "01"]
    df["area_cls"] = "10-100"
    for c in ("q2", "q5"):
        df[f"{c}_m3s"] = df[f"{c}_mmh"] * 10.0
    df["regional_q2_m3s"] = np.where(df.tier == "regional_estimate", df.q2_m3s, np.nan)
    df["regional_q5_m3s"] = np.where(df.tier == "regional_estimate", df.q5_m3s, np.nan)
    df["flag_record_below_q2"] = df.has_threshold & (df.tier == "regional_estimate") & ~(df.record_max_m3s >= df.q2_m3s)
    p = tmp_path / bft.TIERED_NAME
    df[bft.TIERED_COLUMNS].to_csv(p, index=False)
    return p


def _final(out):
    return pd.read_csv(out / bft.FINAL_NAME, dtype={"STAID": str, "HUC02": str},
                       float_precision="round_trip").set_index("STAID")


def test_floor_required_and_positive(threshold_table, tmp_path, capsys):
    out = tmp_path / "final"
    with pytest.raises(SystemExit) as exc:
        bft.main(["apply-floor", "--thresholds", str(threshold_table), "--out-dir", str(out)])
    assert exc.value.code == 2
    assert "--floor-mmh" in capsys.readouterr().err
    for bad in ("0", "-0.05", "nan", "inf"):
        assert bft.main(["apply-floor", "--thresholds", str(threshold_table), "--floor-mmh", bad,
                         "--out-dir", str(out)]) == 2
    with pytest.raises(bft.FloorError):
        bft.apply_floor(threshold_table, None, out)
    assert not out.exists()


# expected lifts per floor (strict <): q2 / q5 lifted station ids
_LIFTS = {0.01: (set(), set()),
          0.02: ({"01000001", "01000006"}, set()),
          0.05: ({"01000001", "01000002", "01000006"}, {"01000002", "01000006"})}


@pytest.mark.parametrize("floor", [0.01, 0.02, 0.05])
def test_floor_lift_math_all_tiers(threshold_table, tmp_path, floor):
    out = tmp_path / f"final_{floor}"
    assert bft.main(["apply-floor", "--thresholds", str(threshold_table), "--floor-mmh", str(floor),
                     "--out-dir", str(out)]) == 0
    f = _final(out)
    raw = pd.read_csv(threshold_table, dtype={"STAID": str}, float_precision="round_trip").set_index("STAID")
    assert list(f.reset_index().columns) == bft.FINAL_COLUMNS
    q2_up, q5_up = _LIFTS[floor]
    for c, up in (("q2", q2_up), ("q5", q5_up)):
        assert set(f.index[f[f"{c}_lifted"]]) == up
        for sid in up:  # lifted: mm/h = floor, m3/s = floor * area / 3.6
            assert f.loc[sid, f"{c}_mmh"] == floor
            assert f.loc[sid, f"{c}_m3s"] == pytest.approx(floor * 36.0 / 3.6, rel=1e-15)
        for sid in set(raw.index[raw.has_threshold]) - up:  # not lifted: unchanged, bit for bit
            assert f.loc[sid, f"{c}_m3s"] == raw.loc[sid, f"{c}_m3s"]
            assert f.loc[sid, f"{c}_mmh"] == raw.loc[sid, f"{c}_mmh"]
        assert (f[f"{c}_m3s_raw"].fillna(-1) == raw[f"{c}_m3s"].fillna(-1)).all()
    # no threshold stays NaN and unlifted
    for c in ("q2_m3s", "q5_m3s", "q2_mmh", "q5_mmh", "q2_m3s_raw"):
        assert np.isnan(f.loc["01000004", c])
    assert not bool(f.loc["01000004", "has_threshold"]) and not bool(f.loc["01000004", "q2_lifted"])
    e = f[f.has_threshold]
    assert (e.q5_m3s >= e.q2_m3s).all() and (e.q5_mmh >= e.q2_mmh).all()
    assert (e[["q2_mmh", "q5_mmh"]] >= floor).all().all()
    # the regional station's flag is recomputed on the floored q2 (record 0.3 m3/s; q2 0.5 m3/s at 0.05)
    assert bool(f.loc["01000006", "flag_record_below_q2"]) == (floor == 0.05)
    assert not f.loc[f.tier != "regional_estimate", "flag_record_below_q2"].any()
    # lift counts per tier and region
    lc = pd.read_csv(out / bft.FINAL_LIFT_COUNTS, dtype={"group": str})
    def n(thr, by, group):
        r = lc[(lc.threshold == thr) & (lc.by == by) & (lc.group == group)]
        assert len(r) == 1, (thr, by, group)
        return int(r.n_lifted.iloc[0]), int(r.n_with_threshold.iloc[0])
    assert n("q2", "all", "all") == (len(q2_up), 5)
    assert n("q5", "all", "all") == (len(q5_up), 5)
    for tier in ("standard", "lower_confidence", "regional_estimate"):
        ids = set(e.index[e.tier == tier])
        assert n("q2", "tier", tier) == (len(q2_up & ids), len(ids))
    for h in ("01", "02"):
        ids = set(e.index[e.HUC02 == h])
        assert n("q2", "HUC02", h) == (len(q2_up & ids), len(ids))
    m = json.loads((out / bft.FINAL_MANIFEST).read_text(encoding="utf-8"))
    assert m["floor_mmh"] == floor
    assert m["counts"]["q2_lifted"] == len(q2_up) and m["counts"]["q5_lifted"] == len(q5_up)
    assert m["counts"]["with_threshold"] == 5
    assert m["counts"]["at_site_q2_above_record_max_after_floor"] == (1 if floor == 0.05 else 0)  # 01000002
    assert m["input_table"]["sha256"] == bft.sha256_file(threshold_table)
    assert m["output_table"]["sha256"] == bft.sha256_file(out / bft.FINAL_NAME)
    assert m["lift_counts_table"]["sha256"] == bft.sha256_file(out / bft.FINAL_LIFT_COUNTS)
    assert m["build_script"]["sha256"] == bft.sha256_file(_SCRIPT)
    # refuses to overwrite without --overwrite
    assert bft.main(["apply-floor", "--thresholds", str(threshold_table), "--floor-mmh", str(floor),
                     "--out-dir", str(out)]) == 2


def test_floor_lift_check_is_loud_but_does_not_refuse(threshold_table, tmp_path, capsys):
    # 0.02 lifts 2 of 5 q2 (40 % > 3 %): warning, exit 0, outputs written, manifest says so
    assert bft.main(["apply-floor", "--thresholds", str(threshold_table), "--floor-mmh", "0.02",
                     "--out-dir", str(tmp_path / "a")]) == 0
    err = capsys.readouterr().err
    assert "LIFT CHECK" in err and "goes back to Omri" in err
    m = json.loads((tmp_path / "a" / bft.FINAL_MANIFEST).read_text(encoding="utf-8"))
    assert m["lift_check_3pct"]["above_limit"] is True and m["lift_check_3pct"]["share_q2_lifted"] == 0.4
    assert (tmp_path / "a" / bft.FINAL_NAME).exists()
    # 0.01 lifts none: no warning
    assert bft.main(["apply-floor", "--thresholds", str(threshold_table), "--floor-mmh", "0.01",
                     "--out-dir", str(tmp_path / "b")]) == 0
    assert "LIFT CHECK" not in capsys.readouterr().err
    m = json.loads((tmp_path / "b" / bft.FINAL_MANIFEST).read_text(encoding="utf-8"))
    assert m["lift_check_3pct"]["above_limit"] is False


def _lift_table(path, n_lifted, n_with=100):
    """n_with stations with a threshold (n_lifted of them with q2 below 0.02 mm/h) and one station without
    a threshold, which must not enter the denominator; area 36 km2, so m3/s = mm/h * 10."""
    q2 = [0.01] * n_lifted + [0.5] * (n_with - n_lifted)
    df = pd.DataFrame({"STAID": [f"01{i:06d}" for i in range(n_with + 1)],
                       "tier": ["standard"] * n_with + ["regional_estimate"],
                       "has_threshold": [True] * n_with + [False],
                       "q2_mmh": q2 + [np.nan], "q5_mmh": [2 * x for x in q2] + [np.nan]})
    df["q_source"] = np.where(df.has_threshold, "at_site", "none")
    df["no_threshold_reason"] = np.where(df.has_threshold, "", "region_not_fitted")
    df["n_usable"] = np.where(df.has_threshold, 20, 3)
    df["n_years_any_data"] = df["n_usable"]
    df["DRAIN_SQKM"], df["HUC02"], df["area_cls"] = 36.0, "01", "10-100"
    for c in ("q2", "q5"):
        df[f"{c}_m3s"] = df[f"{c}_mmh"] * 10.0
    df["record_max_m3s"] = 100.0
    df["regional_q2_m3s"] = df["regional_q5_m3s"] = np.nan
    df["flag_record_below_q2"] = False
    df[bft.TIERED_COLUMNS].to_csv(path, index=False)
    return path


@pytest.mark.parametrize("n_lifted,above", [(3, False), (4, True)])
def test_floor_lift_check_boundary_is_strict_in_apply_floor(tmp_path, capsys, n_lifted, above):
    # exactly 3 % of the stations with a threshold is not above the limit; one more lifted station is
    p = _lift_table(tmp_path / bft.TIERED_NAME, n_lifted)
    m = bft.apply_floor(p, 0.02, tmp_path / "final")
    assert m["counts"]["with_threshold"] == 100 and m["counts"]["q2_lifted"] == n_lifted
    assert m["lift_check_3pct"]["share_q2_lifted"] == n_lifted / 100
    assert m["lift_check_3pct"]["above_limit"] is above
    assert ("LIFT CHECK" in capsys.readouterr().err) is above
    assert bft.LIFT_CHECK_SHARE == 0.03


def test_floor_refuses_inconsistent_table(threshold_table, tmp_path):
    df = pd.read_csv(threshold_table, dtype={"STAID": str})
    df.loc[0, "q2_mmh"] = 1.0  # no longer q2_m3s * 3.6 / area
    df.to_csv(threshold_table, index=False)
    with pytest.raises(bft.FloorError, match="differs"):
        bft.apply_floor(threshold_table, 0.05, tmp_path / "final")


def test_floor_refuses_old_untiered_table(tmp_path):
    p = tmp_path / "flood_thresholds_by_site.csv"
    pd.DataFrame({"STAID": ["01000001"], "eligible": [True], "n_usable": [20], "DRAIN_SQKM": [36.0],
                  "HUC02": ["01"], "area_cls": ["10-100"], "q2_m3s": [1.0], "q5_m3s": [2.0],
                  "q2_mmh": [0.1], "q5_mmh": [0.2]}).to_csv(p, index=False)
    with pytest.raises(bft.FloorError, match="lacks columns"):
        bft.apply_floor(p, 0.02, tmp_path / "final")


def test_floor_refuses_value_on_station_without_threshold(threshold_table, tmp_path):
    df = pd.read_csv(threshold_table, dtype={"STAID": str})
    df.loc[df.STAID == "01000004", ["q2_m3s", "q2_mmh"]] = [1.0, 0.1]
    df.to_csv(threshold_table, index=False)
    with pytest.raises(bft.FloorError, match="without a threshold but with a q2"):
        bft.apply_floor(threshold_table, 0.02, tmp_path / "final")


# ---------------------------------------------------------------------------
# Usable-year edge (80 %) and tiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("wy,n_hours,n_valid,usable", [
    (2001, 8760, 7008, True),   # exactly 80 %
    (2001, 8760, 7007, False),
    (2004, 8784, 7028, True),   # leap water year: 80 % = 7027.2 hours
    (2004, 8784, 7027, False),
])
def test_usable_year_edge_at_80_percent(wy, n_hours, n_valid, usable):
    t = _hours(wy, wy)
    assert len(t) == n_hours
    q = pd.Series(np.ones(n_hours), index=t)
    q.iloc[: n_hours - n_valid] = np.nan
    a = bft.annual(q)
    assert a.loc[wy, "n_valid"] == n_valid and a.loc[wy, "n_hours"] == n_hours
    assert bool(a.loc[wy, "usable"]) is usable
    assert bool(bft.rbi_by_year(q, a).loc[wy, "usable"]) is usable


@pytest.mark.parametrize("n,tier", [(0, "regional_estimate"), (9, "regional_estimate"), (10, "lower_confidence"),
                                    (14, "lower_confidence"), (15, "standard"), (40, "standard")])
def test_tier_boundaries(n, tier):
    assert bft.tier_of(n) == tier


def _years(sid, usable_maxima=(), unusable_maxima=(), empty_years=0):
    rows, wy = [], 1980
    for x in usable_maxima:
        rows.append({"STAID": sid, "wy": wy, "n_valid": 8000, "qmax": float(x), "usable": True}); wy += 1
    for x in unusable_maxima:
        rows.append({"STAID": sid, "wy": wy, "n_valid": 100, "qmax": float(x), "usable": False}); wy += 1
    for _ in range(empty_years):
        rows.append({"STAID": sid, "wy": wy, "n_valid": 0, "qmax": np.nan, "usable": False}); wy += 1
    return rows


_SPREAD = np.linspace(0.5, 1.5, 15)  # usable-year maxima = v * spread: q2 = v exactly (median)


@pytest.fixture
def tier_inputs():
    """Region 01: 15 standard stations on log10 q2 = 0.3 + 0.7 log10 A + noise (fit), plus lower and
    regional stations. Region 02: 14 standard stations (no fit), one lower, one regional. One
    regional station without a region."""
    rng = np.random.default_rng(7)
    rows, attrs = [], []
    area01 = 10 ** np.linspace(1, 3, 15)
    noise = rng.normal(0, 0.1, 15)
    for i, (a, e) in enumerate(zip(area01, noise)):
        sid = f"01{i:06d}"
        rows += _years(sid, 10 ** (0.3 + 0.7 * np.log10(a) + e) * _SPREAD)
        attrs.append((sid, a, "01"))
    for i in range(14):
        sid = f"02{i:06d}"
        rows += _years(sid, (5.0 + i) * _SPREAD)
        attrs.append((sid, 50.0 + i, "02"))
    extra = {
        "01L10": (_years("01L10", np.arange(1, 11)), 100.0, "01"),            # 10 usable: lower
        "01L14": (_years("01L14", np.arange(1, 15)), 100.0, "01"),            # 14 usable: lower
        "01R09": (_years("01R09", [1e6] * 9), 100.0, "01"),                   # 9 usable: regional, record huge
        "01R00": (_years("01R00", [], [0.01, 0.02]), 100.0, "01"),            # no usable year, record tiny
        "01RNA": (_years("01RNA", [], [], empty_years=3), 100.0, "01"),       # no valid hour at all
        "02L12": (_years("02L12", np.arange(1, 13)), 80.0, "02"),             # lower, region not fitted
        "02R05": (_years("02R05", np.arange(1, 6)), 80.0, "02"),              # regional, region not fitted
        "XXR03": (_years("XXR03", [1.0, 2.0, 3.0]), 80.0, None),              # regional, no region
    }
    for sid, (r, a, h) in extra.items():
        rows += r
        attrs.append((sid, a, h))
    years = pd.DataFrame(rows)
    attrs = pd.DataFrame(attrs, columns=["STAID", "DRAIN_SQKM", "HUC02"]).assign(area_cls="x").set_index("STAID")
    return years, attrs, area01


def _ols_closed(x, y):
    b = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    return y.mean() - b * x.mean(), b


def test_regional_fit_math_and_loo(tier_inputs):
    years, attrs, area01 = tier_inputs
    res = bft.tier_table(years, attrs)
    fit = res["fit"].set_index("HUC02")
    t = res["tiered"].set_index("STAID")
    assert res["fitted_here"]
    std01 = t[(t.HUC02 == "01") & (t.tier == "standard")]
    assert len(std01) == 15 and (std01.q_source == "at_site").all()
    x = np.log10(std01.DRAIN_SQKM.to_numpy())
    for c in ("q2", "q5"):
        y = np.log10(std01[f"{c}_m3s"].to_numpy())
        a, b = _ols_closed(x, y)
        assert fit.loc["01", f"{c}_intercept"] == pytest.approx(a, rel=1e-9)
        assert fit.loc["01", f"{c}_slope"] == pytest.approx(b, rel=1e-9)
        r = y - (a + b * x)
        assert fit.loc["01", f"{c}_resid_sd_log10"] == pytest.approx(np.sqrt(np.sum(r ** 2) / (len(r) - 2)), rel=1e-9)
        # leave-one-out by hand for every station
        errs = []
        for i in range(len(x)):
            k = np.arange(len(x)) != i
            ai, bi = _ols_closed(x[k], y[k])
            errs.append(ai + bi * x[i] - y[i])
        loo = res["loo"][(res["loo"].HUC02 == "01") & (res["loo"].threshold == c)].set_index("STAID")
        assert np.allclose(loo.loc[std01.index, "err_log10"].to_numpy(), errs, rtol=0, atol=1e-12)
        assert fit.loc["01", f"{c}_loo_median_abs_log10"] == pytest.approx(np.median(np.abs(errs)), abs=1e-12)
        assert fit.loc["01", f"{c}_loo_n"] == 15
    assert fit.loc["01", "q2_slope"] == pytest.approx(0.7, abs=0.15)  # sanity: near the generating slope
    assert bool(fit.loc["01", "fitted"]) and fit.loc["01", "n_standard_used"] == 15
    # 14 standard stations: not fitted, reason given; the lower-tier stations are not in the fit
    assert not bool(fit.loc["02", "fitted"]) and fit.loc["02", "n_standard"] == 14
    assert "14 standard station(s)" in fit.loc["02", "not_fitted_reason"]
    assert not np.isfinite(fit.loc["02", "q2_slope"])


def test_tiers_regional_estimate_and_no_fit(tier_inputs, tmp_path):
    years, attrs, _ = tier_inputs
    res = bft.tier_table(years, attrs)
    t = res["tiered"].set_index("STAID")
    f = res["fit"].set_index("HUC02")
    assert t.loc["01L10", "tier"] == t.loc["01L14", "tier"] == "lower_confidence"
    assert t.loc["01R09", "tier"] == "regional_estimate"
    # lower tier: at-site q2/q5 from the frozen function, even where the region has no fit
    for sid in ("01L10", "01L14", "02L12"):
        q2, q5 = bft.thresholds(years[(years.STAID == sid) & years.usable].qmax.to_numpy())
        assert t.loc[sid, "q2_m3s"] == q2 and t.loc[sid, "q5_m3s"] == q5
        assert t.loc[sid, "has_threshold"] and t.loc[sid, "q_source"] == "at_site"
    # regional tier in a fitted region: 10 ** (a + b log10 area)
    for sid in ("01R09", "01R00", "01RNA"):
        for c in ("q2", "q5"):
            expect = 10 ** (f.loc["01", f"{c}_intercept"] + f.loc["01", f"{c}_slope"] * np.log10(100.0))
            assert t.loc[sid, f"{c}_m3s"] == pytest.approx(expect, rel=1e-12)
            assert t.loc[sid, f"{c}_mmh"] == pytest.approx(expect * 3.6 / 100.0, rel=1e-12)
        assert t.loc[sid, "has_threshold"] and t.loc[sid, "q_source"] == "regional_huc02_area_ols"
    # region without a fit, or no region: no threshold, listed with the reason
    assert not t.loc["02R05", "has_threshold"] and t.loc["02R05", "no_threshold_reason"] == "region_not_fitted"
    assert not t.loc["XXR03", "has_threshold"] and t.loc["XXR03", "no_threshold_reason"] == "no_region"
    for sid in ("02R05", "XXR03"):
        assert np.isnan(t.loc[sid, "q2_m3s"]) and np.isnan(t.loc[sid, "q5_mmh"]) and t.loc[sid, "q_source"] == "none"
    # flag: record (largest valid hourly flow, usable or not) below the regional q2, or no valid hour
    assert not t.loc["01R09", "flag_record_below_q2"]
    assert t.loc["01R00", "flag_record_below_q2"] and t.loc["01R00", "record_max_m3s"] == 0.02
    assert t.loc["01RNA", "flag_record_below_q2"] and np.isnan(t.loc["01RNA", "record_max_m3s"])
    assert not t.loc[t.tier != "regional_estimate", "flag_record_below_q2"].any()
    assert t.loc["01RNA", "n_years_any_data"] == 0 and t.loc["01R00", "n_years_any_data"] == 2
    # written outputs: list and count per region of the stations without a threshold
    out = tmp_path / "tiered"
    out.mkdir()
    lines = bft.write_tiered(out, res, "development", {"fitted_here": True})
    no = pd.read_csv(out / bft.NO_THRESHOLD_NAME, dtype={"STAID": str, "HUC02": str})
    assert sorted(no.STAID) == ["02R05", "XXR03"]
    by = pd.read_csv(out / bft.NO_THRESHOLD_BY_REGION_NAME, dtype={"HUC02": str}).set_index("HUC02")
    assert by.loc["02", "n_stations"] == 1 and by.loc["none", "n_stations"] == 1
    ct = pd.read_csv(out / bft.TIER_COUNTS_NAME, dtype={"HUC02": str}).set_index("HUC02")
    assert ct.loc["all", "standard"] == 29 and ct.loc["all", "lower_confidence"] == 3
    assert ct.loc["all", "regional_estimate"] == 5 and ct.loc["all", "flagged"] == 2
    assert ct.loc["01", "regional_estimate"] == 3 and ct.loc["02", "no_threshold"] == 1
    for name in (bft.TIERED_NAME, bft.FIT_NAME, bft.LOO_NAME, bft.TIERED_MANIFEST):
        assert (out / name).exists()
    man = json.loads((out / bft.TIERED_MANIFEST).read_text(encoding="utf-8"))
    assert man["counts"]["by_tier"] == {"standard": 29, "lower_confidence": 3, "regional_estimate": 5}
    assert man["counts"]["regions_fitted"] == 1 and man["method"]["min_valid_fraction"] == 0.8
    assert man["counts"]["regional_area_outside_fit_range"] == 0 and man["regional_area_outside_fit_range"]["stations"] == []
    assert "regions fitted 1 (fitted here)" in lines[0]
    # the tiered table goes straight into the floor step at every decided floor
    for floor in (0.01, 0.02, 0.05):
        m = bft.apply_floor(out / bft.TIERED_NAME, floor, tmp_path / f"floor_{floor}")
        assert m["counts"]["with_threshold"] == 35


def _std_frame(ids, areas, q2, q5, huc="01"):
    return pd.DataFrame({"STAID": ids, "HUC02": huc, "DRAIN_SQKM": areas, "q2_m3s": q2,
                         "q5_m3s": q5}).set_index("STAID")


def test_zero_at_site_flood_is_kept_out_of_the_fit_but_counted_as_standard():
    area = 10 ** np.linspace(1, 3, 15)
    good = _std_frame([f"01{i:06d}" for i in range(15)], area, 2 * area ** 0.7, 4 * area ** 0.7)
    zeros = _std_frame(["01Z00002", "01Z00005"], [100.0, 100.0], [0.0, 3.0], [3.0, 0.0])
    fit, loo = bft.fit_regions(pd.concat([good, zeros]), ["01"])
    ref, ref_loo = bft.fit_regions(good, ["01"])
    f, r = fit.set_index("HUC02").loc["01"], ref.set_index("HUC02").loc["01"]
    assert f["n_standard"] == 17 and f["n_standard_used"] == 15 and bool(f["fitted"])
    for c in ("q2_intercept", "q2_slope", "q5_intercept", "q5_slope", "log10_area_min", "log10_area_max"):
        assert f[c] == r[c]
    assert not set(loo.STAID) & set(zeros.index) and loo.equals(ref_loo)
    # with 14 usable stations the zeros do not make up the 15: no fit
    fit14, _ = bft.fit_regions(pd.concat([good.iloc[:14], zeros]), ["01"])
    f14 = fit14.set_index("HUC02").loc["01"]
    assert f14["n_standard"] == 16 and f14["n_standard_used"] == 14 and not bool(f14["fitted"])
    assert "14 standard station(s)" in f14["not_fitted_reason"]


def test_missing_region_or_area_and_area_extrapolation(tier_inputs, tmp_path):
    years, attrs, _ = tier_inputs
    add = {
        "XXS15": (_years("XXS15", 5.0 * _SPREAD), 40.0, None),         # standard, no region: keeps at-site
        "XXL11": (_years("XXL11", np.arange(1, 12)), 40.0, None),      # lower, no region: keeps at-site
        "01SNA": (_years("01SNA", 5.0 * _SPREAD), np.nan, "01"),       # standard, no area: dropped
        "01RNO": (_years("01RNO", [1.0, 2.0]), np.nan, "01"),          # regional, no area: dropped
        "01RLO": (_years("01RLO", [1.0]), 2.0, "01"),                  # regional, below the fitted area range
        "01RHI": (_years("01RHI", [1.0]), 5000.0, "01"),               # regional, above it
        "02RHI": (_years("02RHI", [1.0]), 5000.0, "02"),               # regional, region not fitted: not listed
    }
    years = pd.concat([years, pd.DataFrame([r for r, _, _ in add.values() for r in r])], ignore_index=True)
    attrs = pd.concat([attrs, pd.DataFrame([(s, a, h) for s, (_, a, h) in add.items()],
                                           columns=["STAID", "DRAIN_SQKM", "HUC02"]).assign(area_cls="x")
                       .set_index("STAID")])
    res = bft.tier_table(years, attrs)
    t = res["tiered"].set_index("STAID")
    # a missing region removes only a regional-estimate station (finding 3)
    for sid, tier in (("XXS15", "standard"), ("XXL11", "lower_confidence")):
        q2, q5 = bft.thresholds(years[(years.STAID == sid) & years.usable].qmax.to_numpy())
        assert t.loc[sid, "tier"] == tier and t.loc[sid, "has_threshold"] and t.loc[sid, "q_source"] == "at_site"
        assert t.loc[sid, "q2_m3s"] == q2 and t.loc[sid, "q5_m3s"] == q5
        assert t.loc[sid, "q2_mmh"] == q2 * 3.6 / 40.0
    assert t.loc["XXR03", "no_threshold_reason"] == "no_region"
    # a missing area removes a station of any tier, a regional one included (finding 6c)
    for sid, tier in (("01SNA", "standard"), ("01RNO", "regional_estimate")):
        assert t.loc[sid, "tier"] == tier and not t.loc[sid, "has_threshold"]
        assert t.loc[sid, "no_threshold_reason"] == "no_valid_area" and t.loc[sid, "q_source"] == "none"
        assert np.isnan(t.loc[sid, "q2_m3s"]) and not t.loc[sid, "flag_record_below_q2"]
    # the standard station without an area is counted but not used in the fit
    f = res["fit"].set_index("HUC02").loc["01"]
    assert f["n_standard"] == 16 and f["n_standard_used"] == 15
    # extrapolation outside the fitting stations' area range: listed, prediction kept (finding 4)
    ext = res["area_extrapolation"]
    assert list(ext.columns) == bft.EXTRAPOLATION_COLUMNS
    assert dict(zip(ext.STAID, ext.side)) == {"01RHI": "above", "01RLO": "below"}
    assert f["log10_area_min"] == pytest.approx(1.0) and f["log10_area_max"] == pytest.approx(3.0)
    for sid in ("01RHI", "01RLO"):
        assert t.loc[sid, "has_threshold"] and t.loc[sid, "q_source"] == "regional_huc02_area_ols"
    out = tmp_path / "tiered"
    out.mkdir()
    lines = bft.write_tiered(out, res, "development", {"fitted_here": True})
    man = json.loads((out / bft.TIERED_MANIFEST).read_text(encoding="utf-8"))
    assert man["counts"]["regional_area_outside_fit_range"] == 2
    o = man["regional_area_outside_fit_range"]
    assert o["n"] == 2 and o["n_with_threshold"] == 2 and o["n_range_unknown"] == 0
    assert [x["STAID"] for x in o["stations"]] == ["01RHI", "01RLO"]
    assert any(l.startswith("NOTE: 2 regional-estimate station(s) lie outside") for l in lines)
    # the at-site station without a region passes the floor step
    m = bft.apply_floor(out / bft.TIERED_NAME, 0.02, tmp_path / "final")
    assert bool(_final(tmp_path / "final").loc["XXS15", "has_threshold"]) and m["counts"]["rows"] == len(t)


def test_regional_fit_reused_not_refit(tier_inputs, tmp_path):
    years, attrs, _ = tier_inputs
    first = bft.tier_table(years, attrs)
    p = tmp_path / bft.FIT_NAME
    first["fit"].to_csv(p, index=False)
    fit = bft.read_regional_fit(p)
    # drop a region-01 standard station: a refit would change the coefficients, a reuse does not
    keep = years[years.STAID != "01000000"]
    again = bft.tier_table(keep, attrs.drop(index="01000000"), fit)
    assert not again["fitted_here"] and again["loo"] is None
    a, b = first["tiered"].set_index("STAID"), again["tiered"].set_index("STAID")
    for sid in ("01R09", "01R00", "01RNA"):
        assert b.loc[sid, "q2_m3s"] == a.loc[sid, "q2_m3s"] and b.loc[sid, "q5_m3s"] == a.loc[sid, "q5_m3s"]
    refit = bft.tier_table(keep, attrs.drop(index="01000000"))
    assert refit["fit"].set_index("HUC02").loc["01", "fitted"] == False  # 14 left: a refit would drop the region


def test_regional_q5_below_q2_gets_no_threshold(tier_inputs, tmp_path):
    years, attrs, _ = tier_inputs
    p = tmp_path / "fit.csv"
    pd.DataFrame({"HUC02": ["01", "02"], "fitted": [True, False], "q2_intercept": [0.0, np.nan],
                  "q2_slope": [1.0, np.nan], "q5_intercept": [-0.1, np.nan], "q5_slope": [1.0, np.nan]}).to_csv(p, index=False)
    res = bft.tier_table(years, attrs, bft.read_regional_fit(p))
    t = res["tiered"].set_index("STAID")
    # this fit table has no log10_area_min/max: the area range of its regional stations is unknown
    assert dict(zip(res["area_extrapolation"].STAID, res["area_extrapolation"].side)) == {
        s: "range_unknown" for s in ("01R00", "01R09", "01RNA")}
    assert t.loc["01R09", "regional_q2_m3s"] == pytest.approx(100.0)
    assert not t.loc["01R09", "has_threshold"] and t.loc["01R09", "no_threshold_reason"] == "regional_q5_below_q2"


def test_read_regional_fit_refuses_bad_tables(tmp_path):
    good = {"HUC02": ["01"], "fitted": [True], "q2_intercept": [0.1], "q2_slope": [0.7],
            "q5_intercept": [0.2], "q5_slope": [0.7]}
    p = tmp_path / "f.csv"
    pd.DataFrame({k: v for k, v in good.items() if k != "q5_slope"}).to_csv(p, index=False)
    with pytest.raises(bft.RegionalFitError, match="lacks columns"):
        bft.read_regional_fit(p)
    pd.DataFrame({k: v * 2 for k, v in good.items()}).to_csv(p, index=False)
    with pytest.raises(bft.RegionalFitError, match="repeats"):
        bft.read_regional_fit(p)
    pd.DataFrame({**good, "q2_slope": [np.nan]}).to_csv(p, index=False)
    with pytest.raises(bft.RegionalFitError, match="without finite coefficients"):
        bft.read_regional_fit(p)


# ---------------------------------------------------------------------------
# Build end to end + method unchanged against the frozen script
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_set(tmp_path_factory):
    """Four development sites over WY1996-2012 in two folders (+ one site without a file)."""
    base = tmp_path_factory.mktemp("synthetic_set")
    t = _hours(1996, 2012)
    rng = np.random.default_rng(20261208)
    wy = t.year + (t.month >= 10)
    sites = {}
    # A: eligible, gamma flow with storms
    sites["01000001"] = rng.gamma(1.5, 2.0, len(t)) * (1 + 20 * (rng.random(len(t)) < 0.001))
    # B: eligible, one zero-flow year, one negative stretch, one sub-80 % year (winter gap, 79.2 % valid)
    b = rng.gamma(2.0, 0.5, len(t))
    b[wy == 2000] = 0.0
    b[(t >= pd.Timestamp("2004-12-01")) & (t < pd.Timestamp("2005-02-15"))] = np.nan
    b[5000:5010] = -1.0
    sites["01000002"] = b
    # C: ineligible, many gappy years (Jan-Mar missing: about 75 % valid, below 80 %)
    c = rng.gamma(3.0, 1.0, len(t))
    c[(t.month <= 3) & (wy % 3 != 0)] = np.nan
    sites["02000001"] = c
    # D: eligible, near-dry
    sites["02000002"] = np.where(rng.random(len(t)) < 0.002, rng.gamma(1.0, 0.0005, len(t)), 0.0)
    layout = {"01000001": ("main", "a"), "01000002": ("main", "b"),
              "02000001": ("early", "a"), "02000002": ("early", "b")}
    for sid, (grp, part) in layout.items():
        root = base / ("dev_" + grp + ("" if part == "a" else "_r2"))
        _write_nc(root / "shard_00" / "canonical" / f"{sid}_hourly.nc", t, sites[sid])
    attrs = pd.DataFrame({"STAID": ["01000001", "01000002", "02000001", "02000002", "03000001"],
                          "DRAIN_SQKM": [120.5, 15.25, 800.0, 3.5, 50.0],
                          "HUC02": ["01", "01", "02", "15", "03"],
                          "area_cls": ["100-1000", "10-100", "100-1000", "<10", "10-100"],
                          "iv_start": ["1995-10-01T00:00:00"] * 5})
    attrs.to_csv(base / "attrs.csv", index=False)
    _sites(base / "sites_dev_main.csv", ["01000001", "01000002"])
    _sites(base / "sites_dev_early.csv", ["02000001", "02000002"])
    return base


def _group_argv(base: pathlib.Path) -> list:
    return ["--group", "dev_main", str(base / "sites_dev_main.csv"), str(base / "dev_main"), str(base / "dev_main_r2"),
            "--group", "dev_early", str(base / "sites_dev_early.csv"), str(base / "dev_early"),
            str(base / "dev_early_r2")]


def _canonical_dirs(base: pathlib.Path) -> list:
    return [str(base / d / "shard_00" / "canonical") for d in ("dev_main", "dev_main_r2", "dev_early", "dev_early_r2")]


_FROZEN_OUTPUTS = ("flood_thresholds_by_site.csv", "annual_maxima_by_site_year.csv",
                   "development_sites_without_file.csv", "summary.txt", "floor_lift_counts.csv")


def _run(args, cwd):
    env = dict(os.environ)
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True)


def test_build_group_mode_writes_rbi_and_manifest(synthetic_set, tmp_path):
    out = tmp_path / "out"
    rc = bft.main(["build", "--out-dir", str(out), "--attrs", str(synthetic_set / "attrs.csv"),
                   "--population", "development", "--reader-commit", "b4913fd", *_group_argv(synthetic_set)])
    assert rc == 0
    thr = pd.read_csv(out / "flood_thresholds_by_site.csv", dtype={"STAID": str}).set_index("STAID")
    site = pd.read_csv(out / "basin_rbi_by_site.csv", dtype={"STAID": str})
    years = pd.read_csv(out / "basin_rbi_by_site_year.csv", dtype={"STAID": str})
    ann = pd.read_csv(out / "annual_maxima_by_site_year.csv", dtype={"STAID": str})
    assert list(site.columns) == bft.RBI_SITE_COLUMNS
    assert list(years.columns) == bft.RBI_YEAR_COLUMNS
    assert sorted(site.STAID) == sorted(thr.index) and len(site) == 4
    assert (site.population == "development").all()
    s = site.set_index("STAID")
    assert (s.eligible_threshold == thr.loc[s.index, "eligible"]).all()
    assert (s.n_usable_years == thr.loc[s.index, "n_usable"]).all()
    assert bool(s.loc["01000001", "eligible_threshold"]) and not bool(s.loc["02000001", "eligible_threshold"])
    assert s.loc["01000002", "n_zero_flow_years"] == 1
    assert s.loc["01000002", "n_rbi_years"] == s.loc["01000002", "n_usable_years"] - 1
    # per-year rows and usable flags are those of the annual-maxima file
    m = years.merge(ann, on=["STAID", "wy"], suffixes=("", "_ann"))
    assert len(m) == len(years) == len(ann) and (m.usable == m.usable_ann).all()
    assert years.loc[~years.usable, "rbi_y"].isna().all()
    # basin value = median of defined usable-year values
    y = years[(years.STAID == "01000001") & years.usable]
    assert s.loc["01000001", "rbi_hourly_median"] == pytest.approx(np.median(y.rbi_y))
    assert s.loc["01000001", "rbi_hourly_p25"] <= s.loc["01000001", "rbi_hourly_median"] <= s.loc["01000001", "rbi_hourly_p75"]
    assert np.isfinite(s.loc["01000001", "rbi_daily_median"])
    man = json.loads((out / "basin_rbi_manifest.json").read_text(encoding="utf-8"))
    assert man["definition"] == bft.RBI_DEFINITION
    assert man["population"] == "development" and man["reader_commit"] == "b4913fd"
    assert man["outputs"]["basin_rbi_by_site.csv"]["sha256"] == bft.sha256_file(out / "basin_rbi_by_site.csv")
    assert man["outputs"]["basin_rbi_by_site_year.csv"]["rows"] == len(years)
    assert man["threshold_file"]["sha256"] == bft.sha256_file(out / "flood_thresholds_by_site.csv")
    assert man["build_script"]["sha256"] == bft.sha256_file(_SCRIPT)
    assert man["usable_year_rule"]["min_valid_fraction"] == 0.8 and man["usable_year_rule"]["max_wy"] == 2025
    assert man["inputs"]["n_files"] == 4
    for f in man["inputs"]["files"]:
        assert f["sha256"] == bft.sha256_file(f["path"])
    assert {f["group"] for f in man["inputs"]["files"]} == {"dev_main", "dev_early"}
    assert [g["n_found"] for g in man["input_check"]["groups"]] == [2, 2]


@needs_frozen
def test_frozen_functions_are_verbatim():
    frozen = _load("frozen_flood_thresholds", _FROZEN)
    for name in ("load", "water_year", "annual", "weibull_exceedance", "lp3", "mann_kendall", "thresholds"):
        assert inspect.getsource(getattr(bft, name)) == inspect.getsource(getattr(frozen, name)), name
    for const in ("SEALED", "MIN_FRAC", "MIN_YEARS", "FLOORS", "NEAR_ZERO_M3S"):
        assert getattr(bft, const) == getattr(frozen, const), const


@needs_frozen
def test_outputs_identical_to_frozen_script(synthetic_set, tmp_path):
    attrs = str(synthetic_set / "attrs.csv")
    dirs = _canonical_dirs(synthetic_set)
    r_frozen = _run([str(_FROZEN), str(tmp_path / "frozen"), attrs, *dirs], cwd=tmp_path)
    assert r_frozen.returncode == 0, r_frozen.stderr
    r_legacy = _run([str(_SCRIPT), str(tmp_path / "legacy"), attrs, *dirs], cwd=tmp_path)
    assert r_legacy.returncode == 0, r_legacy.stderr
    r_group = _run([str(_SCRIPT), "build", "--out-dir", str(tmp_path / "group"), "--attrs", attrs,
                    "--population", "development", *_group_argv(synthetic_set)], cwd=tmp_path)
    assert r_group.returncode == 0, r_group.stderr
    # the frozen stdout is a prefix of the new stdout
    assert r_legacy.stdout.startswith(r_frozen.stdout) and r_group.stdout.endswith(r_legacy.stdout)
    thr = pd.read_csv(tmp_path / "frozen" / "flood_thresholds_by_site.csv")
    assert thr.eligible.sum() == 3 and (~thr.eligible).sum() == 1  # the set exercises both branches
    for name in _FROZEN_OUTPUTS:
        ref = (tmp_path / "frozen" / name).read_bytes()
        assert (tmp_path / "legacy" / name).read_bytes() == ref, name
        assert (tmp_path / "group" / name).read_bytes() == ref, name
    assert re.search(r"^03000001$", (tmp_path / "group" / "development_sites_without_file.csv").read_text(), re.M)


def test_build_writes_tiers_and_fit(synthetic_set, tmp_path):
    out = tmp_path / "out"
    assert bft.main(["build", "--out-dir", str(out), "--attrs", str(synthetic_set / "attrs.csv"),
                     "--population", "development", *_group_argv(synthetic_set)]) == 0
    t = pd.read_csv(out / bft.TIERED_NAME, dtype={"STAID": str, "HUC02": str}).set_index("STAID")
    assert list(t.reset_index().columns) == bft.TIERED_COLUMNS
    assert t.loc[["01000001", "01000002", "02000002"], "tier"].eq("standard").all()
    # C: 5 usable years (WY1998, 2001, 2004, 2007, 2010) -> regional estimate; region 02 has no fit -> no threshold
    assert t.loc["02000001", "tier"] == "regional_estimate" and t.loc["02000001", "n_usable"] == 5
    assert not t.loc["02000001", "has_threshold"] and t.loc["02000001", "no_threshold_reason"] == "region_not_fitted"
    # standard tier values are those of the frozen threshold file
    thr = pd.read_csv(out / "flood_thresholds_by_site.csv", dtype={"STAID": str}, float_precision="round_trip").set_index("STAID")
    tt = pd.read_csv(out / bft.TIERED_NAME, dtype={"STAID": str}, float_precision="round_trip").set_index("STAID")
    for sid in ("01000001", "01000002", "02000002"):
        assert tt.loc[sid, "q2_m3s"] == thr.loc[sid, "q2_m3s"] and tt.loc[sid, "q5_m3s"] == thr.loc[sid, "q5_m3s"]
    fit = pd.read_csv(out / bft.FIT_NAME, dtype={"HUC02": str})
    assert sorted(fit.HUC02) == ["01", "02", "15"] and not fit.fitted.any()
    man = json.loads((out / bft.TIERED_MANIFEST).read_text(encoding="utf-8"))
    assert man["regional_fit_source"]["fitted_here"] is True and man["population"] == "development"


def test_held_out_build_refused_without_frozen_fit(synthetic_set, tmp_path, capsys):
    out = tmp_path / "ho"
    argv = ["build", "--out-dir", str(out), "--attrs", str(synthetic_set / "attrs.csv"),
            "--population", "held-out", "--canonical-dir", *_canonical_dirs(synthetic_set)]
    assert bft.main(argv) == 2
    assert "never refits" in capsys.readouterr().err
    assert not out.exists()
    with pytest.raises(bft.RegionalFitError):
        bft.build(out, synthetic_set / "attrs.csv", {}, population="held-out")
    assert not out.exists()
    # a bad fit table is refused before anything is written
    bad = tmp_path / "bad_fit.csv"
    pd.DataFrame({"HUC02": ["01"]}).to_csv(bad, index=False)
    assert bft.main(argv + ["--regional-fit", str(bad)]) == 2
    assert not out.exists()


def test_held_out_build_reuses_frozen_fit(synthetic_set, tmp_path):
    fit = tmp_path / bft.FIT_NAME
    pd.DataFrame({"HUC02": ["02"], "fitted": [True], "q2_intercept": [0.0], "q2_slope": [1.0],
                  "q5_intercept": [0.1], "q5_slope": [1.0]}).to_csv(fit, index=False)
    out = tmp_path / "ho"
    assert bft.main(["build", "--out-dir", str(out), "--attrs", str(synthetic_set / "attrs.csv"),
                     "--population", "held-out", "--regional-fit", str(fit),
                     "--canonical-dir", *_canonical_dirs(synthetic_set)]) == 0
    t = pd.read_csv(out / bft.TIERED_NAME, dtype={"STAID": str}).set_index("STAID")
    assert t.loc["02000001", "has_threshold"] and t.loc["02000001", "q2_m3s"] == pytest.approx(800.0)
    assert not (out / bft.FIT_NAME).exists() and not (out / bft.LOO_NAME).exists()  # nothing refitted
    man = json.loads((out / bft.TIERED_MANIFEST).read_text(encoding="utf-8"))
    assert man["regional_fit_source"] == {"fitted_here": False, "path": str(fit.resolve()),
                                          "sha256": bft.sha256_file(fit)}


@pytest.mark.skipif(not (_frozen_available() and _FROZEN_V1.exists()), reason="frozen scripts not present")
def test_frozen_v2_differs_from_v1_only_in_usable_year_rule():
    v1, v2 = _FROZEN_V1.read_text(encoding="utf-8"), _FROZEN.read_text(encoding="utf-8")
    assert hashlib.sha256(_FROZEN_V1.read_bytes()).hexdigest().startswith(_FROZEN_V1_SHA_PREFIX)
    import difflib
    changed = [l for l in difflib.unified_diff(v1.splitlines(), v2.splitlines(), lineterm="", n=0)
               if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    removed = [l[1:] for l in changed if l.startswith("-")]
    added = [l[1:] for l in changed if l.startswith("+")]
    bullet = "  * water year = Oct 1 00:00 .. Sep 30 23:00 UTC; a usable year has >= {} % of"
    assert removed == [bullet.format(90), "MIN_FRAC = 0.90"]
    paragraph = v2.splitlines()[2:7]  # the VERSION 2 paragraph and its blank line
    assert paragraph[0].startswith("VERSION 2 (2026-12-08).") and paragraph[-1] == ""
    assert sorted(added) == sorted(paragraph + [bullet.format(80), "MIN_FRAC = 0.80"])
    assert bft.MIN_FRAC == 0.80
