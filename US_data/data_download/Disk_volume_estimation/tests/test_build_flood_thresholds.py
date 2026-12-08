"""Tests for scripts/build_flood_thresholds.py (flood thresholds + RBI + floor step).

Synthetic and small: tiny hourly NetCDFs in pytest's tmp_path. The method-unchanged
tests compare against the frozen scratch script by path and skip when it is absent.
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
_FROZEN = _SCRATCH / "flood_thresholds.py"
_FROZEN_SHA_PREFIX = "1eacee1f"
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


def test_rbi_year_below_90_percent_not_used():
    t = _hours(2001, 2002)
    v = np.ones(len(t))
    v[t >= pd.Timestamp("2001-10-01")] = np.where(np.arange(8760) % 2 == 0, 1.0, 9.0)  # very flashy WY2002
    q = pd.Series(v, index=t)
    wy2002 = np.flatnonzero(t >= pd.Timestamp("2001-10-01"))
    q.iloc[wy2002[: int(0.15 * 8760)]] = np.nan  # 85 % valid -> not usable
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
    assert bft.RBI_DEFINITION in text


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
    area = 36.0  # m3/s = mm/h * 10
    rows = [  # STAID, eligible, q2_m3s, q5_m3s
        ("01000001", True, 0.1, 2.0),     # q2 0.01 mm/h -> lifted, q5 0.2 kept
        ("01000002", True, 0.2, 0.3),     # both lifted (0.02, 0.03 mm/h)
        ("01000003", True, 12.5, 30.25),  # nothing lifted
        ("01000004", False, np.nan, np.nan),
        ("01000005", True, 0.5, 0.75),    # q2 exactly at the floor: not lifted (strict <)
    ]
    df = pd.DataFrame(rows, columns=["STAID", "eligible", "q2_m3s", "q5_m3s"])
    df["n_usable"] = [20, 18, 30, 5, 16]
    df["DRAIN_SQKM"] = area
    df["HUC02"] = "01"
    df["area_cls"] = "10-100"
    for c in ("q2", "q5"):
        df[f"{c}_mmh"] = df[f"{c}_m3s"] * 3.6 / df["DRAIN_SQKM"]
    p = tmp_path / "flood_thresholds_by_site.csv"
    df.set_index("STAID").to_csv(p)
    return p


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


def test_floor_lift_math(threshold_table, tmp_path):
    out = tmp_path / "final"
    assert bft.main(["apply-floor", "--thresholds", str(threshold_table), "--floor-mmh", "0.05",
                     "--out-dir", str(out)]) == 0
    f = pd.read_csv(out / bft.FINAL_NAME, dtype={"STAID": str}, float_precision="round_trip").set_index("STAID")
    raw = pd.read_csv(threshold_table, dtype={"STAID": str}, float_precision="round_trip").set_index("STAID")
    # lifted: mm/h = floor, m3/s = floor * area / 3.6 = 0.5
    assert bool(f.loc["01000001", "q2_lifted"]) and not bool(f.loc["01000001", "q5_lifted"])
    assert f.loc["01000001", "q2_mmh"] == 0.05
    assert f.loc["01000001", "q2_m3s"] == pytest.approx(0.5, rel=1e-15)
    assert f.loc["01000001", "q2_m3s_raw"] == 0.1 and f.loc["01000001", "q2_mmh_raw"] == raw.loc["01000001", "q2_mmh"]
    assert bool(f.loc["01000002", "q2_lifted"]) and bool(f.loc["01000002", "q5_lifted"])
    assert f.loc["01000002", "q2_m3s"] == f.loc["01000002", "q5_m3s"] == pytest.approx(0.5, rel=1e-15)
    # non-lifted values are unchanged, bit for bit
    for sid in ("01000003", "01000005"):
        for c in ("q2", "q5"):
            assert not bool(f.loc[sid, f"{c}_lifted"])
            assert f.loc[sid, f"{c}_m3s"] == raw.loc[sid, f"{c}_m3s"]
            assert f.loc[sid, f"{c}_mmh"] == raw.loc[sid, f"{c}_mmh"]
    # ineligible stays NaN and unlifted
    for c in ("q2_m3s", "q5_m3s", "q2_mmh", "q5_mmh", "q2_m3s_raw"):
        assert np.isnan(f.loc["01000004", c])
    assert not bool(f.loc["01000004", "eligible"]) and not bool(f.loc["01000004", "q2_lifted"])
    # q5 >= q2 everywhere; round trip mm/h <-> m3/s
    e = f[f.eligible]
    assert (e.q5_m3s >= e.q2_m3s).all() and (e.q5_mmh >= e.q2_mmh).all()
    assert np.allclose(e.q2_m3s * 3.6 / e.DRAIN_SQKM, e.q2_mmh, rtol=1e-12)
    m = json.loads((out / bft.FINAL_MANIFEST).read_text(encoding="utf-8"))
    assert m["floor_mmh"] == 0.05
    assert m["counts"]["q2_lifted"] == 2 and m["counts"]["q5_lifted"] == 1 and m["counts"]["eligible"] == 4
    assert m["input_table"]["sha256"] == bft.sha256_file(threshold_table)
    assert m["output_table"]["sha256"] == bft.sha256_file(out / bft.FINAL_NAME)
    assert m["build_script"]["sha256"] == bft.sha256_file(_SCRIPT)
    # refuses to overwrite without --overwrite
    assert bft.main(["apply-floor", "--thresholds", str(threshold_table), "--floor-mmh", "0.05",
                     "--out-dir", str(out)]) == 2


def test_floor_refuses_inconsistent_table(threshold_table, tmp_path):
    df = pd.read_csv(threshold_table, dtype={"STAID": str})
    df.loc[0, "q2_mmh"] = 1.0  # no longer q2_m3s * 3.6 / area
    df.to_csv(threshold_table, index=False)
    with pytest.raises(bft.FloorError, match="differs"):
        bft.apply_floor(threshold_table, 0.05, tmp_path / "final")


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
    # B: eligible, one zero-flow year, one negative stretch, one sub-90 % year (winter gap)
    b = rng.gamma(2.0, 0.5, len(t))
    b[wy == 2000] = 0.0
    b[(t >= pd.Timestamp("2004-12-01")) & (t < pd.Timestamp("2005-02-15"))] = np.nan
    b[5000:5010] = -1.0
    sites["01000002"] = b
    # C: ineligible, many gappy years
    c = rng.gamma(3.0, 1.0, len(t))
    c[(t.month <= 2) & (wy % 3 != 0)] = np.nan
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
    assert man["usable_year_rule"]["min_valid_fraction"] == 0.9 and man["usable_year_rule"]["max_wy"] == 2025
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
