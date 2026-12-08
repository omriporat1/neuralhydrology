"""Per-basin 2-year and 5-year floods from the refetched hourly observed flow.

Development sites only. Implements the approved 2026-12-03 design:
  * hourly series as built by the unchanged on-the-hour step; negatives -> missing
    (as the target package does);
  * water year = Oct 1 00:00 .. Sep 30 23:00 UTC; a usable year has >= 90 % of
    its hours valid; at least 15 usable years, else the site is left out of the
    flood-event scores (listed, not dropped from anything else);
  * 2-year flood = median of the usable-year maxima;
  * 5-year flood = Weibull plotting position, exceedance m/(n+1) with m the
    descending rank, linear interpolation in probability at 20 % exceedance;
  * cross-check only: log-Pearson III, method of moments on log10 of the
    positive maxima, station skew (bias-corrected), scipy pearson3 quantiles;
  * report only: Mann-Kendall trend test (tie-corrected, normal approximation)
    and Sen slope on the usable-year maxima; thresholds recomputed from the most
    recent 15 usable years;
  * floor inputs only (no floor applied): thresholds in mm/h with DRAIN_SQKM
    (the package-builder area), zero / near-zero maxima, and the sites a floor
    of 0.01 / 0.02 / 0.05 / 0.1 mm/h would lift, by area class and region.
Nothing on or after 2025-10-01 is read (asserted). No model output is used.
Usage: flood_thresholds.py <out_dir> <attrs_csv> <canonical_dir> [<canonical_dir> ...]

----------------------------------------------------------------------------------
Tracked build script (2026-12-08). The functions load, water_year, annual,
weibull_exceedance, lp3, mann_kendall and thresholds, and every output file of the
frozen scratch script `.scratch_local/threshold_calibration_20261203/flood_thresholds.py`
(sha256 1eacee1f...07640) are unchanged: on the same inputs this script writes
byte-identical flood_thresholds_by_site.csv, annual_maxima_by_site_year.csv,
development_sites_without_file.csv, summary.txt and floor_lift_counts.csv.
Three approved additions:

  a. Two-folder input with a membership check (`build --group ...`): per group, the
     expected site list and one or more folder roots; hourly files are
     `<root>/shard_*/canonical/*_hourly.nc` (leftover `*.nc.tmp` files are never
     read, only counted). The run stops (exit 2) if a site appears twice, if a
     file's site is not in its group's list, if a group's site count differs from
     its list (missing sites are listed), or if two group lists overlap.
  b. Per-basin hourly Richards-Baker flashiness (RBI_DESIGN_20261206.md, approved
     2026-12-06): `rbi_by_year` on the same load()/annual() usable years; writes
     basin_rbi_by_site.csv, basin_rbi_by_site_year.csv and basin_rbi_manifest.json.
  c. `apply-floor`: applies a floor (mm/h, REQUIRED, no default) to an already
     written flood_thresholds_by_site.csv and writes flood_thresholds_final.csv plus
     flood_thresholds_final_manifest.json into a required output folder.

CLI
---
  # build, real run (membership-checked groups; repeat --group per group):
  build_flood_thresholds.py build --out-dir OUT --attrs iv_record_years.csv \
      --population development [--reader-commit SHA] \
      --group dev_main  sites_dev_main.csv  R/dev_main  R/dev_main_r2 \
      --group dev_early sites_dev_early.csv R/dev_early R/dev_early_r2

  # build on plain canonical folders, no membership check (TEST runs):
  build_flood_thresholds.py build --out-dir OUT --attrs A.csv --population development \
      --canonical-dir DIR [DIR ...]
  # the frozen positional form still works and means the same (population development):
  build_flood_thresholds.py OUT A.csv DIR [DIR ...]

  # apply the floor (after the value is decided):
  build_flood_thresholds.py apply-floor --thresholds OUT/flood_thresholds_by_site.csv \
      --floor-mmh F --out-dir FINAL_OUT
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

SEALED = pd.Timestamp("2025-10-01T00:00:00")
MIN_FRAC = 0.90
MIN_YEARS = 15
FLOORS = (0.01, 0.02, 0.05, 0.1)
NEAR_ZERO_M3S = 0.001  # a usable-year maximum at or below this counts as near zero


def load(path: pathlib.Path) -> pd.Series:
    with xr.open_dataset(path) as ds:
        sub = ds["streamflow"].sel(time=slice(None, SEALED - pd.Timedelta(hours=1)))
        t = pd.DatetimeIndex(sub["time"].values)
        assert t.max() < SEALED
        v = sub.values.astype(np.float64)
    v[v < 0] = np.nan
    return pd.Series(v, index=t)


def water_year(t: pd.DatetimeIndex) -> np.ndarray:
    return t.year + (t.month >= 10)


def annual(q: pd.Series) -> pd.DataFrame:
    wy = water_year(q.index)
    g = pd.DataFrame({"q": q.values, "wy": wy}).groupby("wy")["q"]
    out = pd.DataFrame({"n_valid": g.count(), "qmax": g.max()})
    hours = pd.Series({y: (pd.Timestamp(f"{y}-10-01") - pd.Timestamp(f"{y-1}-10-01")) / pd.Timedelta(hours=1)
                       for y in out.index})
    out["n_hours"] = hours
    out["frac"] = out.n_valid / out.n_hours
    out["usable"] = out.frac >= MIN_FRAC
    return out


def weibull_exceedance(x: np.ndarray, p_exc: float) -> float:
    xs = np.sort(x)[::-1]  # descending, rank m = 1..n
    n = len(xs)
    pp = np.arange(1, n + 1) / (n + 1)
    return float(np.interp(p_exc, pp, xs))


def lp3(x: np.ndarray, p_nonexc: float) -> tuple[float, float]:
    pos = x[x > 0]
    if len(pos) < 3:
        return np.nan, np.nan
    y = np.log10(pos)
    n, m, s = len(y), y.mean(), y.std(ddof=1)
    g = n * np.sum((y - m) ** 3) / ((n - 1) * (n - 2) * s ** 3) if s > 0 else 0.0
    k = stats.pearson3.ppf(p_nonexc, g)
    return float(10 ** (m + k * s)), float(g)


def mann_kendall(x: np.ndarray) -> tuple[float, float, float]:
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, counts = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - sum(c * (c - 1) * (2 * c + 5) for c in counts)) / 18
    z = 0.0 if s == 0 or var <= 0 else (s - np.sign(s)) / math.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    slopes = [(x[j] - x[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)]
    return float(z), float(p), float(np.median(slopes))


def thresholds(qmax: np.ndarray) -> tuple[float, float]:
    return float(np.median(qmax)), weibull_exceedance(qmax, 0.20)


# ---------------------------------------------------------------------------
# b. Richards-Baker flashiness (RBI_DESIGN_20261206.md, approved 2026-12-06)
# ---------------------------------------------------------------------------

RBI_DEFINITION = (
    "Hourly Richards-Baker index per usable water year (≥ 90 % valid hours, WY ≤ 2025): sum over hour "
    "pairs (t−1, t) within the water year with both values valid of |Q_t − Q_{t−1}|, divided by the sum "
    "of Q_t over the same pairs; years with zero flow sum are undefined and excluded; basin value = median over "
    "usable years with a defined value. Hourly series = on-the-hour sample, negatives set to missing."
)
RBI_DAILY_DEFINITION = (
    "Cross-check only: daily Richards-Baker index (Baker et al. 2004) per usable water year, on the daily means "
    "(UTC days) of complete days (all 24 hourly values valid) of the same hourly series; sum over pairs of "
    "consecutive days (d−1, d) within the water year with both days complete of |q_d − q_{d−1}|, "
    "divided by the sum of q_d over the same pairs; years with zero flow sum are undefined and excluded; basin "
    "value = median over usable years with a defined value."
)
POPULATIONS = ("development", "held-out")
RBI_SITE_COLUMNS = ["STAID", "population", "n_usable_years", "n_rbi_years", "n_zero_flow_years",
                    "first_usable_wy", "last_usable_wy", "eligible_threshold",
                    "rbi_hourly_median", "rbi_hourly_p25", "rbi_hourly_p75", "rbi_daily_median"]
RBI_YEAR_COLUMNS = ["STAID", "wy", "usable", "n_pairs", "sum_abs_dq", "sum_q", "rbi_y"]


def _paired_sums(q: pd.Series, step: pd.Timedelta) -> pd.DataFrame:
    """Per water year: number of pairs (t-step, t) with both values valid and both in
    the same water year, sum |Q_t - Q_{t-step}| and sum Q_t over those pairs.
    Pairs need exactly one `step` between the two stamps, so gaps are never bridged."""
    t = q.index
    if not (t.is_monotonic_increasing and t.is_unique):
        raise ValueError("time index must be strictly increasing")
    v = q.to_numpy(dtype=np.float64)
    wy = np.asarray(water_year(t))
    ok = np.zeros(len(v), dtype=bool)
    if len(v) > 1:
        ok[1:] = ((np.diff(t.values) == step.to_timedelta64()) & (wy[1:] == wy[:-1])
                  & np.isfinite(v[1:]) & np.isfinite(v[:-1]))
    absdq = np.zeros(len(v))
    absdq[1:] = np.abs(np.diff(v))
    g = pd.DataFrame({"wy": wy[ok], "absdq": absdq[ok], "q": v[ok]}).groupby("wy")
    return pd.DataFrame({"n_pairs": g.size(), "sum_abs_dq": g["absdq"].sum(), "sum_q": g["q"].sum()})


def rbi_by_year(q: pd.Series, a: pd.DataFrame | None = None) -> pd.DataFrame:
    """Hourly paired RBI per water year (index wy), one row per year of annual(q).

    Columns usable, n_pairs, sum_abs_dq, sum_q, rbi_y. rbi_y is defined only for
    usable years with sum_q > 0 (NaN otherwise). Usable years come from annual()."""
    if a is None:
        a = annual(q)
    s = _paired_sums(q, pd.Timedelta(hours=1))
    out = pd.DataFrame(index=a.index.copy())
    out["usable"] = a["usable"].astype(bool)
    out["n_pairs"] = s["n_pairs"].reindex(out.index).fillna(0).astype(np.int64)
    out["sum_abs_dq"] = s["sum_abs_dq"].reindex(out.index).fillna(0.0)
    out["sum_q"] = s["sum_q"].reindex(out.index).fillna(0.0)
    defined = out["usable"] & (out["sum_q"] > 0)
    out["rbi_y"] = np.where(defined, out["sum_abs_dq"] / out["sum_q"].where(defined), np.nan)
    return out


def daily_rbi_by_year(q: pd.Series, a: pd.DataFrame | None = None) -> pd.Series:
    """Daily RBI per usable water year (cross-check), NaN where undefined."""
    if a is None:
        a = annual(q)
    day = q.index.floor("D")
    g = q.groupby(day)
    complete = g.count() == 24
    dm = g.mean()[complete]
    s = _paired_sums(dm, pd.Timedelta(days=1))
    s = s.reindex(a.index)
    defined = a["usable"].astype(bool) & (s["sum_q"].fillna(0.0) > 0)
    return pd.Series(np.where(defined, s["sum_abs_dq"] / s["sum_q"].where(defined), np.nan), index=a.index)


def rbi_site_row(sid: str, population: str, rb: pd.DataFrame, daily: pd.Series) -> dict:
    u = rb[rb.usable]
    d = u["rbi_y"].dropna().to_numpy()
    dd = daily[rb.usable].dropna().to_numpy()
    return {"STAID": sid, "population": population,
            "n_usable_years": int(len(u)), "n_rbi_years": int(len(d)),
            "n_zero_flow_years": int((u["sum_q"] == 0).sum()),
            "first_usable_wy": int(u.index.min()) if len(u) else pd.NA,
            "last_usable_wy": int(u.index.max()) if len(u) else pd.NA,
            "eligible_threshold": bool(len(u) >= MIN_YEARS),
            "rbi_hourly_median": float(np.median(d)) if len(d) else np.nan,
            "rbi_hourly_p25": float(np.percentile(d, 25)) if len(d) else np.nan,
            "rbi_hourly_p75": float(np.percentile(d, 75)) if len(d) else np.nan,
            "rbi_daily_median": float(np.median(dd)) if len(dd) else np.nan}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _script_identity() -> dict:
    p = pathlib.Path(__file__).resolve()
    return {"path": str(p), "sha256": sha256_file(p)}


# ---------------------------------------------------------------------------
# a. Input discovery
# ---------------------------------------------------------------------------

class MembershipError(RuntimeError):
    """The hourly files do not match the expected group membership."""


def files_from_canonical_dirs(roots) -> dict:
    """Frozen-script discovery: `<dir>/*_hourly.nc`, a duplicate site is an error."""
    files = {}
    for root in roots:
        for p in pathlib.Path(root).glob("*_hourly.nc"):
            sid = p.name.split("_")[0]
            assert sid not in files, f"duplicate {sid}"
            files[sid] = p
    return files


def _read_site_list(path) -> list:
    df = pd.read_csv(path, dtype={"STAID": str})
    if "STAID" not in df.columns:
        raise MembershipError(f"site list {path} has no STAID column")
    return [s.strip() for s in df["STAID"].tolist()]


def files_from_groups(groups) -> tuple[dict, dict, dict]:
    """groups: list of (name, site_list_csv, [root, ...]).

    Globs `<root>/shard_*/canonical/*_hourly.nc` (never `*.nc.tmp`). Returns
    (files {sid: path}, file_group {sid: group}, report). Raises MembershipError
    listing every problem found."""
    errors, report = [], {"groups": []}
    files, file_group, seen = {}, {}, {}
    expected_by_group = {}
    for name, site_csv, roots in groups:
        sites = _read_site_list(site_csv)
        dup_in_list = sorted({s for s in sites if sites.count(s) > 1}) if len(set(sites)) != len(sites) else []
        if dup_in_list:
            errors.append(f"[{name}] site list {site_csv} repeats {len(dup_in_list)} site(s): {dup_in_list[:10]}")
        expected_by_group[name] = set(sites)
    names = [g[0] for g in groups]
    if len(set(names)) != len(names):
        errors.append(f"group names repeat: {names}")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = sorted(expected_by_group[a] & expected_by_group[b])
            if ov:
                errors.append(f"site lists of {a} and {b} overlap in {len(ov)} site(s): {ov[:10]}")
    for name, site_csv, roots in groups:
        expected = expected_by_group[name]
        found, n_tmp, per_root = set(), 0, []
        for root in roots:
            root = pathlib.Path(root)
            shards = sorted(d for d in root.glob("shard_*") if d.is_dir())
            if not shards:
                errors.append(f"[{name}] no shard_* folder under {root}")
            paths = sorted(root.glob("shard_*/canonical/*_hourly.nc"))
            tmps = sorted(root.glob("shard_*/canonical/*.nc.tmp"))
            n_tmp += len(tmps)
            per_root.append({"root": str(root), "n_shards": len(shards), "n_hourly_files": len(paths),
                             "n_nc_tmp_ignored": len(tmps)})
            for p in paths:
                sid = p.name.split("_")[0]
                if sid in seen:
                    errors.append(f"site {sid} appears twice: {seen[sid]} and {p}")
                    continue
                seen[sid] = p
                if sid not in expected:
                    errors.append(f"[{name}] file site {sid} is not in the group's site list: {p}")
                    continue
                files[sid] = p
                file_group[sid] = name
                found.add(sid)
        missing = sorted(expected - found)
        if missing:
            errors.append(f"[{name}] {len(found)} sites with a file, expected {len(expected)}; "
                          f"missing {len(missing)}: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
        report["groups"].append({"name": name, "site_list": str(site_csv),
                                 "site_list_sha256": sha256_file(site_csv), "n_expected": len(expected),
                                 "n_found": len(found), "n_missing": len(missing), "n_nc_tmp_ignored": n_tmp,
                                 "roots": per_root})
    if errors:
        raise MembershipError("MEMBERSHIP CHECK FAILED (" + str(len(errors)) + " problem(s)):\n  "
                              + "\n  ".join(errors))
    return files, file_group, report


# ---------------------------------------------------------------------------
# Build (frozen method + RBI)
# ---------------------------------------------------------------------------

def build(out_dir, attrs_csv, files: dict, population: str = "development", reader_commit: str | None = None,
          input_report: dict | None = None, file_group: dict | None = None) -> None:
    if population not in POPULATIONS:
        raise ValueError(f"population must be one of {POPULATIONS}")
    out_dir = pathlib.Path(out_dir)
    attrs = pd.read_csv(attrs_csv, dtype={"STAID": str}).set_index("STAID")
    # ---- frozen main() body (unchanged apart from the RBI lines marked "RBI") ----
    missing = sorted(set(attrs.index) - set(files))
    extra = sorted(set(files) - set(attrs.index))
    assert not extra, f"non-development files: {extra[:5]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, years_rows = [], []
    rbi_rows, rbi_year_rows, input_rows = [], [], []  # RBI
    for sid in sorted(files):
        q = load(files[sid])
        a = annual(q)
        rb = rbi_by_year(q, a)  # RBI (same load()/annual() usable years)
        rbi_rows.append(rbi_site_row(sid, population, rb, daily_rbi_by_year(q, a)))  # RBI
        rbi_year_rows.append(rb.rename_axis("wy").reset_index().assign(STAID=sid)[RBI_YEAR_COLUMNS])  # RBI
        input_rows.append({"STAID": sid, "group": (file_group or {}).get(sid), "path": str(files[sid]),
                           "sha256": sha256_file(files[sid])})  # RBI manifest
        a["STAID"] = sid
        years_rows.append(a.reset_index().rename(columns={"index": "wy"}))
        u = a[a.usable]
        x = u.qmax.values
        r = {"STAID": sid, "first_valid_hour": str(q.first_valid_index()) if q.notna().any() else "",
             "grid_start": str(q.index[0]), "n_years_any_data": int((a.n_valid > 0).sum()),
             "n_usable": len(u), "first_usable_wy": int(u.index.min()) if len(u) else np.nan,
             "last_usable_wy": int(u.index.max()) if len(u) else np.nan,
             "eligible": len(u) >= MIN_YEARS,
             "n_zero_max": int((x == 0).sum()), "n_near_zero_max": int((x <= NEAR_ZERO_M3S).sum())}
        if len(u) >= MIN_YEARS:
            r["q2_m3s"], r["q5_m3s"] = thresholds(x)
            r["lp3_q2_m3s"], r["lp3_skew"] = lp3(x, 0.5)
            r["lp3_q5_m3s"], _ = lp3(x, 0.8)
            r["mk_z"], r["mk_p"], r["sen_slope_m3s_per_yr"] = mann_kendall(x)
            xr15 = u.sort_index().qmax.values[-MIN_YEARS:]
            r["recent15_q2_m3s"], r["recent15_q5_m3s"] = thresholds(xr15)
        rows.append(r)
    res = pd.DataFrame(rows).set_index("STAID")
    res = res.join(attrs[["DRAIN_SQKM", "HUC02", "area_cls", "iv_start"]], how="left")
    for c in ("q2", "q5", "lp3_q2", "lp3_q5", "recent15_q2", "recent15_q5"):
        if f"{c}_m3s" in res:
            res[f"{c}_mmh"] = res[f"{c}_m3s"] * 3.6 / res["DRAIN_SQKM"]
    # record-start check: data from the very first requested hour may mean the
    # online record starts earlier than the requested start
    res["data_at_grid_start"] = res.first_valid_hour == res.grid_start
    res.to_csv(out_dir / "flood_thresholds_by_site.csv")
    pd.concat(years_rows).to_csv(out_dir / "annual_maxima_by_site_year.csv", index=False)
    pd.Series(missing, name="STAID").to_csv(out_dir / "development_sites_without_file.csv", index=False)

    e = res[res.eligible]
    lines = [f"development sites: {len(attrs)}; files: {len(files)}; without file: {len(missing)}",
             f"eligible (>= {MIN_YEARS} usable years): {len(e)}; below: {int((~res.eligible).sum())}",
             f"data at the first requested hour (check start): {int(res.data_at_grid_start.sum())}",
             "usable-year count quantiles: " + str(res.n_usable.quantile([0, .1, .25, .5, .75, .9, 1]).round(1).to_dict())]
    for c in ("q2", "q5"):
        rat = e[f"lp3_{c}_m3s"] / e[f"{c}_m3s"]
        lines.append(f"LP3/{c} ratio quantiles: " + str(rat.quantile([.05, .25, .5, .75, .95]).round(3).to_dict()))
        rr = e[f"recent15_{c}_m3s"] / e[f"{c}_m3s"]
        lines.append(f"recent-15/{c} ratio quantiles: " + str(rr.quantile([.05, .25, .5, .75, .95]).round(3).to_dict()))
        lines.append(f"{c} mm/h quantiles: " + str(e[f"{c}_mmh"].quantile([0, .01, .05, .1, .25, .5]).round(4).to_dict()))
    lines.append(f"MK p<0.05: increasing {int(((e.mk_p < .05) & (e.mk_z > 0)).sum())}, "
                 f"decreasing {int(((e.mk_p < .05) & (e.mk_z < 0)).sum())} of {len(e)}")
    lines.append(f"eligible sites with any zero usable-year max: {int((e.n_zero_max > 0).sum())}; "
                 f"any near-zero (<= {NEAR_ZERO_M3S} m3/s): {int((e.n_near_zero_max > 0).sum())}; "
                 f"q2 == 0: {int((e.q2_m3s == 0).sum())}")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    lift = []
    for c in ("q2", "q5"):
        for f in FLOORS:
            m = e[f"{c}_mmh"] < f
            for by in ("area_cls", "HUC02"):
                for k, v in m.groupby(e[by]):
                    lift.append({"threshold": c, "floor_mmh": f, "by": by, "group": k,
                                 "n_eligible": len(v), "n_lifted": int(v.sum())})
            lift.append({"threshold": c, "floor_mmh": f, "by": "all", "group": "all",
                         "n_eligible": len(m), "n_lifted": int(m.sum())})
    pd.DataFrame(lift).to_csv(out_dir / "floor_lift_counts.csv", index=False)
    print("\n".join(lines))
    # ---- end of the frozen main() body ----

    rbi_lines = write_rbi(out_dir, population, rbi_rows, rbi_year_rows, input_rows, reader_commit, input_report)
    print("\n".join(rbi_lines))


def write_rbi(out_dir: pathlib.Path, population: str, rbi_rows, rbi_year_rows, input_rows,
              reader_commit, input_report) -> list:
    site = pd.DataFrame(rbi_rows, columns=RBI_SITE_COLUMNS)
    for c in ("first_usable_wy", "last_usable_wy"):
        site[c] = site[c].astype("Int64")
    years = (pd.concat(rbi_year_rows, ignore_index=True) if rbi_year_rows
             else pd.DataFrame(columns=RBI_YEAR_COLUMNS))
    p_site, p_year = out_dir / "basin_rbi_by_site.csv", out_dir / "basin_rbi_by_site_year.csv"
    site.to_csv(p_site, index=False)
    years.to_csv(p_year, index=False)
    p_thr = out_dir / "flood_thresholds_by_site.csv"
    n_value = int(site["rbi_hourly_median"].notna().sum())
    elig = site["eligible_threshold"]
    manifest = {
        "artifact": "basin_rbi",
        "design": "RBI_DESIGN_20261206.md (paired hourly definition approved by Omri 2026-12-06)",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "population": population,
        "definition": RBI_DEFINITION,
        "daily_cross_check_definition": RBI_DAILY_DEFINITION,
        "usable_year_rule": {"water_year": "1 Oct 00:00 to 30 Sep 23:00 UTC",
                             "min_valid_fraction": MIN_FRAC, "max_wy": 2025,
                             "cutoff_exclusive": str(SEALED), "eligible_threshold_min_usable_years": MIN_YEARS},
        "outputs": {"basin_rbi_by_site.csv": {"sha256": sha256_file(p_site), "rows": int(len(site))},
                    "basin_rbi_by_site_year.csv": {"sha256": sha256_file(p_year), "rows": int(len(years))}},
        "threshold_file": {"name": p_thr.name, "sha256": sha256_file(p_thr)},
        "build_script": _script_identity(),
        "reader_commit": reader_commit,
        "row_counts": {"sites": int(len(site)), "site_years": int(len(years)),
                       "sites_with_rbi_value": n_value,
                       "eligible_threshold_sites": int(elig.sum()),
                       "eligible_threshold_sites_with_rbi_value": int((elig & site["rbi_hourly_median"].notna()).sum()),
                       "sites_with_any_zero_flow_year": int((site["n_zero_flow_years"] > 0).sum())},
        "input_check": input_report,
        "inputs": {"n_files": len(input_rows), "files": input_rows},
    }
    (out_dir / "basin_rbi_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
    return [f"RBI ({population}): sites {len(site)}; with a value {n_value}; "
            f"eligible {int(elig.sum())}; site-years {len(years)}; "
            f"sites with any zero-flow usable year {manifest['row_counts']['sites_with_any_zero_flow_year']}"]


# ---------------------------------------------------------------------------
# c. Floor-apply step (final table)
# ---------------------------------------------------------------------------

FINAL_NAME = "flood_thresholds_final.csv"
FINAL_MANIFEST = "flood_thresholds_final_manifest.json"
FINAL_COLUMNS = ["STAID", "eligible", "n_usable", "DRAIN_SQKM", "HUC02", "area_cls", "floor_mmh",
                 "q2_m3s_raw", "q5_m3s_raw", "q2_mmh_raw", "q5_mmh_raw",
                 "q2_lifted", "q5_lifted", "q2_mmh", "q5_mmh", "q2_m3s", "q5_m3s"]


class FloorError(RuntimeError):
    """The floor step refuses its input or its result."""


def apply_floor(thresholds_csv, floor_mmh, out_dir, overwrite: bool = False) -> dict:
    """Floored thresholds: q_mmh = max(raw q_mmh, floor); lifted (raw < floor, strict, as
    in floor_lift_counts.csv) sites get q_m3s = floor * DRAIN_SQKM / 3.6, the others keep
    their raw m3/s value unchanged. Ineligible sites keep NaN thresholds."""
    if floor_mmh is None:
        raise FloorError("--floor-mmh is required (no default; the floor value is a recorded decision)")
    floor_mmh = float(floor_mmh)
    if not math.isfinite(floor_mmh) or floor_mmh <= 0:
        raise FloorError(f"--floor-mmh must be a positive finite number, got {floor_mmh!r}")
    thresholds_csv = pathlib.Path(thresholds_csv)
    out_dir = pathlib.Path(out_dir)
    t = pd.read_csv(thresholds_csv, dtype={"STAID": str, "HUC02": str}, float_precision="round_trip")
    need = ["STAID", "eligible", "n_usable", "DRAIN_SQKM", "HUC02", "area_cls",
            "q2_m3s", "q5_m3s", "q2_mmh", "q5_mmh"]
    miss = [c for c in need if c not in t.columns]
    if miss:
        raise FloorError(f"{thresholds_csv} lacks columns {miss}")
    if t["STAID"].duplicated().any():
        raise FloorError("duplicate STAID rows in the threshold table")
    if t["eligible"].dtype != bool:
        raise FloorError("column 'eligible' is not a True/False column")
    elig = t["eligible"]
    area = t["DRAIN_SQKM"].astype(float)
    problems = []
    for c in ("q2", "q5"):
        m3s, mmh = t[f"{c}_m3s"], t[f"{c}_mmh"]
        bad = elig & ~(np.isfinite(m3s) & np.isfinite(mmh) & np.isfinite(area) & (area > 0))
        if bad.any():
            problems.append(f"eligible sites without a finite {c} / positive area: {t.STAID[bad].tolist()[:10]}")
        if (~elig & (m3s.notna() | mmh.notna())).any():
            problems.append(f"ineligible sites with a {c} value: {t.STAID[~elig & m3s.notna()].tolist()[:10]}")
        recomputed = m3s * 3.6 / area
        off = elig & ~np.isclose(mmh, recomputed, rtol=1e-12, atol=0)
        if off.any():
            problems.append(f"{c}_mmh differs from {c}_m3s * 3.6 / DRAIN_SQKM: {t.STAID[off].tolist()[:10]}")
    raw_bad = elig & (t["q5_m3s"] < t["q2_m3s"])
    if raw_bad.any():
        problems.append(f"raw q5 < q2 at {t.STAID[raw_bad].tolist()[:10]}")
    if problems:
        raise FloorError("threshold table refused:\n  " + "\n  ".join(problems))

    out = t[["STAID", "eligible", "n_usable", "DRAIN_SQKM", "HUC02", "area_cls"]].copy()
    out["floor_mmh"] = floor_mmh
    for c in ("q2", "q5"):
        out[f"{c}_m3s_raw"] = t[f"{c}_m3s"]
    for c in ("q2", "q5"):
        out[f"{c}_mmh_raw"] = t[f"{c}_mmh"]
    for c in ("q2", "q5"):
        out[f"{c}_lifted"] = elig & (t[f"{c}_mmh"] < floor_mmh)
    for c in ("q2", "q5"):
        out[f"{c}_mmh"] = t[f"{c}_mmh"].where(~out[f"{c}_lifted"], floor_mmh)
    for c in ("q2", "q5"):
        out[f"{c}_m3s"] = t[f"{c}_m3s"].where(~out[f"{c}_lifted"], floor_mmh * area / 3.6)
    out = out[FINAL_COLUMNS]
    e = out[elig]
    # q5 >= q2 after flooring: exact in mm/h; in m3/s up to one rounding of the conversion
    if not (e["q5_mmh"] >= e["q2_mmh"]).all():
        raise FloorError(f"q5 < q2 (mm/h) after flooring at {e.STAID[e.q5_mmh < e.q2_mmh].tolist()[:10]}")
    viol = e["q5_m3s"] < e["q2_m3s"] * (1 - 1e-12)
    if viol.any():
        raise FloorError(f"q5 < q2 (m3/s) after flooring at {e.STAID[viol].tolist()[:10]}")
    if not (e[["q2_mmh", "q5_mmh"]] >= floor_mmh).all().all():
        raise FloorError("a floored threshold is below the floor")
    if out.loc[~elig, ["q2_mmh", "q5_mmh", "q2_m3s", "q5_m3s"]].notna().any().any():
        raise FloorError("an ineligible site got a threshold")

    out_dir.mkdir(parents=True, exist_ok=True)
    p_out, p_man = out_dir / FINAL_NAME, out_dir / FINAL_MANIFEST
    if not overwrite and (p_out.exists() or p_man.exists()):
        raise FloorError(f"{p_out} or {p_man} exists; pass --overwrite to replace")
    out.to_csv(p_out, index=False)
    counts = {"rows": int(len(out)), "eligible": int(elig.sum()),
              "q2_lifted": int(out["q2_lifted"].sum()), "q5_lifted": int(out["q5_lifted"].sum()),
              "both_lifted": int((out["q2_lifted"] & out["q5_lifted"]).sum()),
              "q5_equal_q2_after_floor": int((e["q5_mmh"] == e["q2_mmh"]).sum())}
    manifest = {
        "artifact": "flood_thresholds_final",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "floor_mmh": floor_mmh,
        "rule": ("eligible sites: q_mmh = max(raw q_mmh, floor); lifted if raw q_mmh < floor (strict, as in "
                 "floor_lift_counts.csv); lifted q_m3s = floor * DRAIN_SQKM / 3.6, non-lifted q_m3s = raw "
                 "q_m3s unchanged; ineligible sites keep NaN thresholds"),
        "input_table": {"path": str(thresholds_csv.resolve()), "sha256": sha256_file(thresholds_csv)},
        "output_table": {"name": FINAL_NAME, "sha256": sha256_file(p_out), "rows": int(len(out))},
        "build_script": _script_identity(),
        "counts": counts,
    }
    p_man.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"floor {floor_mmh} mm/h: eligible {counts['eligible']}; q2 lifted {counts['q2_lifted']}; "
          f"q5 lifted {counts['q5_lifted']}; written {p_out}")
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("CLI\n---")[0].splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="thresholds + RBI from hourly files")
    b.add_argument("--out-dir", required=True)
    b.add_argument("--attrs", required=True, help="attribute CSV (STAID, DRAIN_SQKM, HUC02, area_cls, iv_start)")
    b.add_argument("--population", required=True, choices=POPULATIONS)
    b.add_argument("--reader-commit", default=None, help="commit of the hourly reader, recorded in the RBI manifest")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--group", nargs="+", action="append", metavar="NAME SITES_CSV ROOT",
                     help="NAME SITES_CSV ROOT [ROOT ...]; files are ROOT/shard_*/canonical/*_hourly.nc")
    src.add_argument("--canonical-dir", nargs="+", metavar="DIR",
                     help="folders holding *_hourly.nc directly (frozen discovery, no membership check)")
    f = sub.add_parser("apply-floor", help="apply a decided floor and write the final table")
    f.add_argument("--thresholds", required=True, help="flood_thresholds_by_site.csv written by build")
    f.add_argument("--floor-mmh", required=True, type=float, help="floor in mm/h (required, no default)")
    f.add_argument("--out-dir", required=True)
    f.add_argument("--overwrite", action="store_true")
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in ("build", "apply-floor") and not argv[0].startswith("-"):
        # frozen positional usage: <out_dir> <attrs_csv> <canonical_dir> [<canonical_dir> ...]
        if len(argv) < 3:
            print("usage: build_flood_thresholds.py <out_dir> <attrs_csv> <canonical_dir> [...]", file=sys.stderr)
            return 2
        argv = ["build", "--out-dir", argv[0], "--attrs", argv[1], "--population", "development",
                "--canonical-dir", *argv[2:]]
    args = _parser().parse_args(argv)
    if args.cmd == "apply-floor":
        try:
            apply_floor(args.thresholds, args.floor_mmh, args.out_dir, overwrite=args.overwrite)
        except FloorError as exc:
            print(f"apply-floor refused: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.group:
        groups = []
        for g in args.group:
            if len(g) < 3:
                print(f"--group needs NAME SITES_CSV ROOT [ROOT ...], got {g}", file=sys.stderr)
                return 2
            groups.append((g[0], g[1], g[2:]))
        try:
            files, file_group, report = files_from_groups(groups)
        except MembershipError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        for gr in report["groups"]:
            print(f"input group {gr['name']}: {gr['n_found']} of {gr['n_expected']} sites; "
                  f"{gr['n_nc_tmp_ignored']} *.nc.tmp ignored")
    else:
        files, file_group, report = files_from_canonical_dirs(args.canonical_dir), None, None
    build(args.out_dir, args.attrs, files, population=args.population, reader_commit=args.reader_commit,
          input_report=report, file_group=file_group)
    return 0


if __name__ == "__main__":
    sys.exit(main())
