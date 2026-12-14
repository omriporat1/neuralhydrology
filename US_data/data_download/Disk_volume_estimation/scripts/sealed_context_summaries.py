"""Compact rain / temperature summaries per development basin, per water year and per month (WY2021-WY2026).

Context page "where the sealed data sits" (2026-12-14). Reads MODEL INPUTS ONLY (basin-average hourly MRMS rain and
RTMA 2 m temperature) and ONLY for basins listed in the development list. The id list is filtered before any file is
opened: an id that is also in any --exclude-list (held-out, California) stops the run, and every file opened is
written to files_opened.txt. No flow, target, threshold or prediction file is touched.

Sources:
  WY2021-WY2025: v001 forcing (2020-10-14 .. 2025-12-31; only hours up to 2025-09-30T23 are used here)
  WY2026:        curated WY2026 forcing (2025-10-01 .. 2026-09-30; Oct-Dec 2025 identical to v001)

Water year = Oct..Sep, named by the year it ends, on UTC hours. Missing hours are NaN (gap flags honoured).
Heavy-hour levels per basin: 99th and 99.9th percentile of wet hours (>= 0.1 mm) over WY2021-25 valid hours.
Rolling 6 h / 24 h sums need every hour in the window valid; a window belongs to the year of its last hour.

Outputs in --out: basin_year.csv, basin_month.csv, basin_levels.csv, hour_gaps.csv, files_opened.txt,
run_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

COLS = ["mrms_qpe_1h_mm", "mrms_qpe_1h_mm_gap", "rtma_2t_K", "rtma_gap"]
WY_FIRST, WY_LAST = 2021, 2026
T0 = pd.Timestamp("2020-10-01T00:00:00Z")
T_END = pd.Timestamp("2026-09-30T23:00:00Z")
WY2025_END = pd.Timestamp("2025-09-30T23:00:00Z")
WET_MM = 0.1


def read_ids(path: str) -> list[str]:
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def water_year(ts: pd.DatetimeIndex) -> np.ndarray:
    return (ts.year + (ts.month >= 10)).to_numpy()


def load_basin(sid: str, v001_dir: str, wy26_dir: str):
    p1 = os.path.join(v001_dir, f"{sid}.parquet")
    p2 = os.path.join(wy26_dir, f"{sid}.parquet")
    a = pd.read_parquet(p1, columns=COLS)  # index: valid_time_utc (UTC)
    a = a[a.index <= WY2025_END]
    b = pd.read_parquet(p2, columns=COLS)
    d = pd.concat([a, b]).sort_index()
    if d.index.duplicated().any():
        raise RuntimeError(f"{sid}: duplicated hours")
    full = pd.date_range(T0, T_END, freq="h")
    d = d.reindex(full)  # hours before the v001 start (2020-10-01..13) become missing
    rain = np.array(d.mrms_qpe_1h_mm, dtype="float64", copy=True)
    rain[np.array(d.mrms_qpe_1h_mm_gap.astype("boolean").fillna(True), dtype=bool)] = np.nan
    t = np.array(d.rtma_2t_K, dtype="float64", copy=True) - 273.15
    t[np.array(d.rtma_gap.astype("boolean").fillna(True), dtype=bool)] = np.nan
    return full, rain, t, [p1, p2]


def summarise(args):
    sid, v001_dir, wy26_dir = args
    idx, rain, t, opened = load_basin(sid, v001_dir, wy26_dir)
    wy = water_year(idx)
    ym = idx.strftime("%Y-%m").to_numpy()
    mon = idx.month.to_numpy()
    rs = pd.Series(rain)
    r6 = rs.rolling(6, min_periods=6).sum().to_numpy()
    r24 = rs.rolling(24, min_periods=24).sum().to_numpy()
    rok = ~np.isnan(rain)
    tok = ~np.isnan(t)
    base = (wy <= 2025) & rok & (rain >= WET_MM)
    wet_base = rain[base]
    p99 = float(np.percentile(wet_base, 99)) if wet_base.size >= 100 else np.nan
    p999 = float(np.percentile(wet_base, 99.9)) if wet_base.size >= 100 else np.nan
    both = rok & tok
    rows_y = []
    for y in range(WY_FIRST, WY_LAST + 1):
        m = wy == y
        rv = rain[m & rok]
        bt = m & both
        djf = m & tok & np.isin(mon, [12, 1, 2])
        rows_y.append(dict(
            STAID=sid, wy=y, n_hours=int(m.sum()), n_rain_valid=int((m & rok).sum()), n_temp_valid=int((m & tok).sum()),
            rain_valid_sum=float(rv.sum()), rain_rate_mm_per_h=float(rv.mean()) if rv.size else np.nan,
            max1h=float(np.nanmax(rain[m])) if rv.size else np.nan,
            max6h=float(np.nanmax(r6[m])) if np.isfinite(r6[m]).any() else np.nan,
            max24h=float(np.nanmax(r24[m])) if np.isfinite(r24[m]).any() else np.nan,
            wet_hours=int((rv >= WET_MM).sum()),
            heavy_p99=int((rv >= p99).sum()) if np.isfinite(p99) else -1,
            heavy_p999=int((rv >= p999).sum()) if np.isfinite(p999) else -1,
            djf_t_mean=float(t[djf].mean()) if djf.any() else np.nan,
            precip_with_t=float(rain[bt].sum()), precip_below0=float(rain[bt & (t < 0)].sum()),
        ))
    rows_m = []
    for k in pd.unique(ym):
        m = ym == k
        rows_m.append(dict(
            STAID=sid, month=k, n_hours=int(m.sum()), n_rain_valid=int((m & rok).sum()),
            rain_valid_sum=float(np.nansum(rain[m])), t_mean=float(t[m & tok].mean()) if (m & tok).any() else np.nan,
            precip_with_t=float(rain[m & both].sum()), precip_below0=float(rain[m & both & (t < 0)].sum()),
            heavy_p999=int((rain[m & rok] >= p999).sum()) if np.isfinite(p999) else -1,
        ))
    lv = dict(STAID=sid, n_wet_wy2021_25=int(wet_base.size), p99_mm=p99, p999_mm=p999)
    return rows_y, rows_m, lv, (~rok).astype(np.int32), (~tok).astype(np.int32), opened


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-list", required=True)
    ap.add_argument("--exclude-list", action="append", required=True)
    ap.add_argument("--v001-dir", required=True)
    ap.add_argument("--wy2026-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="first N ids only (smoke test)")
    a = ap.parse_args(argv)

    dev = read_ids(a.dev_list)
    excl = set()
    for p in a.exclude_list:
        excl |= set(read_ids(p))
    clash = sorted(set(dev) & excl)
    if clash:
        sys.exit(f"STOP: {len(clash)} development ids are also in an exclude list, e.g. {clash[:5]}")
    ids = dev[: a.limit] if a.limit else dev
    # filter BEFORE opening anything; every id must be a development id
    assert all(i in set(dev) and i not in excl for i in ids)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    ys, ms, lvs, opened = [], [], [], []
    n_hours = len(pd.date_range(T0, T_END, freq="h"))
    gap_r = np.zeros(n_hours, np.int32)
    gap_t = np.zeros(n_hours, np.int32)
    with ProcessPoolExecutor(a.workers) as ex:
        for ry, rm, lv, gr, gt, op in ex.map(summarise, [(i, a.v001_dir, a.wy2026_dir) for i in ids], chunksize=8):
            ys += ry; ms += rm; lvs.append(lv); gap_r += gr; gap_t += gt; opened += op
    pd.DataFrame(ys).to_csv(os.path.join(a.out, "basin_year.csv"), index=False)
    pd.DataFrame(ms).to_csv(os.path.join(a.out, "basin_month.csv"), index=False)
    pd.DataFrame(lvs).to_csv(os.path.join(a.out, "basin_levels.csv"), index=False)
    idx = pd.date_range(T0, T_END, freq="h")
    g = pd.DataFrame({"hour_utc": idx.strftime("%Y-%m-%dT%H"), "n_basins_rain_missing": gap_r, "n_basins_temp_missing": gap_t})
    g[(g.n_basins_rain_missing > 0) | (g.n_basins_temp_missing > 0)].to_csv(os.path.join(a.out, "hour_gaps.csv"), index=False)
    with open(os.path.join(a.out, "files_opened.txt"), "w") as f:
        f.write("\n".join(opened) + "\n")
    bad = [p for p in opened if os.path.basename(p)[:-8] in excl or os.path.basename(p)[:-8] not in set(dev)]
    man = dict(
        script=os.path.abspath(__file__), script_sha256=sha256(__file__),
        dev_list=a.dev_list, dev_list_sha256=sha256(a.dev_list), n_dev_ids=len(dev), n_ids_used=len(ids),
        exclude_lists={p: sha256(p) for p in a.exclude_list}, n_excluded_ids=len(excl),
        v001_dir=a.v001_dir, wy2026_dir=a.wy2026_dir, n_files_opened=len(opened), n_opened_outside_dev=len(bad),
        wet_mm=WET_MM, hours=[str(T0), str(T_END)], wall_s=round(time.time() - t_start, 1),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
    )
    with open(os.path.join(a.out, "run_manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    if bad:
        sys.exit(f"STOP: {len(bad)} opened files outside the development list")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
