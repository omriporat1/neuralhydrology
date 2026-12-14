"""Page data for "Where the sealed data sits" (held-out basins and WY2026 against what the model saw).

Part A reads basin descriptions (static attributes) and gauge coordinates only, for development
and held-out basins. It never reads flows, thresholds of held-out basins, predictions or forcing
of held-out basins. Part B reads only the compact rain/temperature tables made on h2o by
scripts/sealed_context_summaries.py from development-basin forcing.

Writes <out>/data.json, <out>/numbers.json and, when --template is given, <out>/preview.html
(the template with data.json inlined, for a local look without a web server).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

STATIC = "tmp/stage1_baseline_split_inputs_v001/stage1_baseline_split_inputs_v001_20260713T123758Z/stage1_static_attributes_v001.parquet"
CONFIG = (".scratch_local/wy_rotation_runs_v001/local_preview/flashnh_wy_rotation_baseline_v001__cycle1__L120__"
          "seedA967139__mf12x50000__attempt001/config.yaml")
SPLITS = "config/stage1_baseline_splits_v001"
FA_CSV = ".scratch_local/event_scores_discussion_20261213/fa_per_basin_floor0.02_q2.csv"
HUC_GEOJSON = ".scratch_local/wy_rotation_assessment_v001/huc02_download/wbd_hu2_simplified_0p01deg.geojson"
H2O = ".scratch_local/sealed_context_20261214/h2o_out"

# Attributes in the model input that come from gridded fields built partly from gauge flow records:
# left out of the distance space (shown in the side-by-side list, marked).
GAUGE_DERIVED = ["BFI_AVE", "RUNAVE7100"]
N_FA = 115  # top 5 % of development basins by extra false alarms (arm 2 vs baseline, floor 0.02)
N_PERM = 300

# (column, label, unit, transform) - edit this list to change Part A.2
ATTRS = [
    ("DRAIN_SQKM", "Drainage area", "km²", "log"),
    ("SLOPE_PCT", "Mean slope", "%", None),
    ("ELEV_MEAN_M_BASIN", "Mean elevation", "m", None),
    ("aridity_index", "Dryness (PET / rain)", "ratio", "log"),
    ("PPTAVG_BASIN", "Mean yearly rain", "cm", None),
    ("high_prec_freq", "Heavy-rain days per year", "days", None),
    ("high_prec_dur", "Heavy-rain spell length", "days", None),
    ("p_seasonality", "Rain seasonality (+ summer, − winter)", "index", None),
    ("frac_snow", "Share of precipitation as snow", "fraction", None),
    ("SNOW_PCT_PRECIP", "Snow share of precipitation (GAGES-II)", "%", None),
    ("T_AVG_BASIN", "Mean air temperature", "°C", None),
    ("FORESTNLCD06", "Forest cover", "%", None),
    ("DEVNLCD06", "Developed (urban) land", "%", None),
    ("IMPNLCD06", "Impervious surface", "%", None),
    ("CLAYAVE", "Clay in soil", "%", None),
    ("SANDAVE", "Sand in soil", "%", None),
    ("PERMAVE", "Soil permeability", "in/h", None),
    ("AWCAVE", "Soil water capacity", "in/in", None),
    ("NDAMS_2009", "Dams upstream", "count", "log1p"),
    ("STOR_NID_2009", "Dam storage", "ML/km²", "log1p"),
    ("MAJ_NDAMS_2009", "Major dams upstream", "count", "log1p"),
    ("BFI_AVE", "Base-flow index (gridded, partly from gauges)", "%", None),
]

HUC_NAMES = {
    "01": "New England", "02": "Mid-Atlantic", "03": "South Atlantic-Gulf", "04": "Great Lakes",
    "05": "Ohio", "06": "Tennessee", "07": "Upper Mississippi", "08": "Lower Mississippi",
    "09": "Souris-Red-Rainy", "10U": "Upper Missouri", "10L": "Lower Missouri",
    "11": "Arkansas-White-Red", "12": "Texas-Gulf", "13": "Rio Grande", "14": "Upper Colorado",
    "15": "Lower Colorado", "16": "Great Basin", "17": "Pacific Northwest", "18": "California",
}
YEARS = list(range(2021, 2027))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ids(name: str) -> list[str]:
    return [x.strip() for x in Path(SPLITS, name).read_text().split() if x.strip()]


def albers(lon, lat):
    """Albers equal-area conic for the lower 48 (standard parallels 29.5 / 45.5)."""
    lon = np.radians(np.asarray(lon, float)); lat = np.radians(np.asarray(lat, float))
    p1, p2, p0, l0 = map(math.radians, (29.5, 45.5, 23.0, -96.0))
    n = (math.sin(p1) + math.sin(p2)) / 2
    c = math.cos(p1) ** 2 + 2 * n * math.sin(p1)
    r0 = math.sqrt(c - 2 * n * math.sin(p0)) / n
    r = np.sqrt(c - 2 * n * np.sin(lat)) / n
    th = n * (lon - l0)
    return r * np.sin(th), r0 - r * np.cos(th)


class Proj:
    def __init__(self):
        x, y = albers([-124.8, -66.9, -100, -100, -124.8, -66.9], [24.4, 24.4, 49.4, 24.4, 48.5, 44.8])
        self.x0, self.x1, self.y0, self.y1 = x.min(), x.max(), y.min(), y.max()
        self.s = 1000 / (self.x1 - self.x0)
        self.h = round((self.y1 - self.y0) * self.s)

    def __call__(self, lon, lat):
        x, y = albers(lon, lat)
        return (x - self.x0) * self.s, (self.y1 - y) * self.s


def huc_paths(proj: Proj, keep: set[str]) -> list[dict]:
    g = json.loads(Path(HUC_GEOJSON).read_text())
    out = []
    for f in g["features"]:
        h = f["properties"]["huc2"]
        if h not in keep:
            continue
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        d = []
        for poly in polys:
            for ring in poly[:1]:  # outer rings only
                a = np.asarray(ring)
                x, y = proj(a[:, 0], a[:, 1])
                pts, last = [], None
                for xi, yi in zip(np.round(x, 0), np.round(y, 0)):
                    if (xi, yi) != last:
                        pts.append(f"{int(xi)} {int(yi)}"); last = (xi, yi)
                if len(pts) > 3:
                    d.append("M" + "L".join(pts) + "Z")
        lx, ly = proj([np.mean([c[0] for c in polys[0][0]])], [np.mean([c[1] for c in polys[0][0]])])
        out.append({"h": h, "d": "".join(d), "lx": round(float(lx[0])), "ly": round(float(ly[0]))})
    return out


def quant(v: np.ndarray, k=101) -> list[float]:
    v = v[np.isfinite(v)]
    return [float(f"{q:.4g}") for q in np.quantile(v, np.linspace(0, 1, k))]


def smd(a, b):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    s = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return 0.0 if s == 0 else float((b.mean() - a.mean()) / s)


def transform(v, t):
    v = np.asarray(v, float)
    if t == "log":
        return np.log10(np.where(v > 0, v, np.nan))
    if t == "log1p":
        return np.log10(1 + v)
    return v


def part_a(dev, ho, proj, rng):
    s = pd.read_parquet(STATIC)
    cfg = yaml.safe_load(Path(CONFIG).read_text())
    model_attrs = list(cfg["static_attributes"])
    assert all(a in s.columns for a in model_attrs)
    S = s.loc[dev + ho]
    lon, lat = S.LNG_GAGE.to_numpy(float), S.LAT_GAGE.to_numpy(float)
    px, py = proj(lon, lat)
    huc = S.HUC02.astype(str).to_numpy()
    nd = len(dev)

    # --- A.2 attribute comparison with a random-250 reference band
    perm = [rng.permutation(nd)[: len(ho)] for _ in range(N_PERM)]
    attrs_out = []
    for col, lab, unit, t in ATTRS:
        v = transform(S[col].to_numpy(float), t)
        a, b = v[:nd], v[nd:]
        ks = float(ks_2samp(a[np.isfinite(a)], b[np.isfinite(b)]).statistic)
        sm = smd(a, b)
        null_ks, null_smd = [], []
        for p in perm:
            m = np.zeros(nd, bool); m[p] = True
            null_ks.append(ks_2samp(a[~m][np.isfinite(a[~m])], a[m][np.isfinite(a[m])]).statistic)
            null_smd.append(abs(smd(a[~m], a[m])))
        attrs_out.append({
            "col": col, "label": lab, "unit": unit, "t": t or "", "dist": col not in GAUGE_DERIVED,
            "inModel": col in model_attrs,
            "dev": quant(a), "ho": quant(b), "smd": round(sm, 3), "ks": round(ks, 3),
            "ks95": round(float(np.quantile(null_ks, 0.95)), 3),
            "smd95": round(float(np.quantile(null_smd, 0.95)), 3),
        })

    # overview across all model attributes (raw scale), with the same random-250 band
    X = S[model_attrs].to_numpy(float)
    ov = []
    for j, col in enumerate(model_attrs):
        a, b = X[:nd, j], X[nd:, j]
        ov.append((col, smd(a, b), float(ks_2samp(a[np.isfinite(a)], b[np.isfinite(b)]).statistic)))
    sub = perm[:100]
    null_max_ks = []
    for p in sub:
        m = np.zeros(nd, bool); m[p] = True
        mx = 0.0
        for j in range(len(model_attrs)):
            a = X[:nd, j]
            fa, fb = a[~m], a[m]
            mx = max(mx, ks_2samp(fa[np.isfinite(fa)], fb[np.isfinite(fb)]).statistic)
        null_max_ks.append(mx)
    ov.sort(key=lambda r: -r[2])
    overview = {
        "n_attrs": len(model_attrs),
        "top": [{"col": c, "smd": round(m, 3), "ks": round(k, 3)} for c, m, k in ov[:15]],
        "null_max_ks_median": round(float(np.median(null_max_ks)), 3),
        "null_max_ks_95": round(float(np.quantile(null_max_ks, 0.95)), 3),
        "n_ks_above_single_95": None,
    }

    # --- A.3 nearest development basin in the model's standardized attribute space
    def nn(attrs):
        Z = S[attrs].to_numpy(float)
        mu = np.nanmean(Z[:nd], 0); sd = np.nanstd(Z[:nd], 0, ddof=0)
        Z = (Z - mu) / sd
        Z = np.where(np.isfinite(Z), Z, 0.0)
        D, H = Z[:nd], Z[nd:]
        sq = (D ** 2).sum(1)
        dd = sq[:, None] + sq[None, :] - 2 * D @ D.T
        np.fill_diagonal(dd, np.inf)
        dh = (H ** 2).sum(1)[:, None] + sq[None, :] - 2 * H @ D.T
        p = len(attrs)
        loo_i = dd.argmin(1); loo = np.sqrt(np.maximum(dd[np.arange(nd), loo_i], 0) / p)
        ho_i = dh.argmin(1); hod = np.sqrt(np.maximum(dh[np.arange(len(ho)), ho_i], 0) / p)
        return loo, loo_i, hod, ho_i
    dist_attrs = [a for a in model_attrs if a not in GAUGE_DERIVED]
    loo, loo_i, hod, ho_i = nn(dist_attrs)
    loo_all, _, hod_all, ho_i_all = nn(model_attrs)
    pct = np.array([(loo < d).mean() * 100 for d in hod])

    # how far an attribute value lies beyond the range of the other development basins (in dev SDs)
    Xd = S[dist_attrs].to_numpy(float)
    sdv = np.nanstd(Xd[:nd], 0)
    srt = np.sort(np.where(np.isfinite(Xd[:nd]), Xd[:nd], np.nan), 0)  # NaN sorted last
    nfin = np.isfinite(Xd[:nd]).sum(0)
    lo1, lo2 = srt[0], srt[1]
    hi1 = srt[nfin - 1, np.arange(len(dist_attrs))]; hi2 = srt[nfin - 2, np.arange(len(dist_attrs))]

    def beyond(v, lo, hi):
        e = np.maximum(np.maximum(v - hi, lo - v), 0) / sdv
        return np.where(np.isfinite(e), e, 0)
    ex_ho = beyond(Xd[nd:], lo1, hi1)
    lo_loo = np.where(Xd[:nd] == lo1, lo2, lo1); hi_loo = np.where(Xd[:nd] == hi1, hi2, hi1)
    ex_dev = beyond(Xd[:nd], lo_loo, hi_loo)
    outside = {
        "ho_any": int((ex_ho > 0).any(1).sum()), "dev_any": int((ex_dev > 0).any(1).sum()),
        "ho_gt1": int((ex_ho > 1).any(1).sum()), "dev_gt1": int((ex_dev > 1).any(1).sum()),
        "ho_gt10": int((ex_ho > 10).any(1).sum()), "dev_gt10": int((ex_dev > 10).any(1).sum()),
    }
    n_nan_dev = int(np.isnan(S[dist_attrs].to_numpy(float)[:nd]).any(1).sum())
    n_nan_ho = int(np.isnan(S[dist_attrs].to_numpy(float)[nd:]).any(1).sum())

    # --- A.4 false-alarm group
    fa = pd.read_csv(FA_CSV, dtype={"STAID": str}).set_index("STAID")
    assert set(fa.index) <= set(dev), "FA table must hold development basins only"
    n_fa_missing = len(set(dev) - set(fa.index))  # basins without development event scores
    fa["extra"] = fa.F_magw_flood - fa.F_base_flood
    order = fa.sort_values("extra", ascending=False, kind="stable")
    fa_set = set(order.index[:N_FA])
    cut = float(order.extra.iloc[N_FA - 1]); n_tie = int((order.extra == cut).sum())
    share_extra = float(order.extra.iloc[:N_FA].sum() / order.extra[order.extra > 0].sum())
    is_fa = np.array([d in fa_set for d in dev])
    ho_nn_fa = is_fa[ho_i]
    dev_nn_fa = is_fa[loo_i]
    ar = S.aridity_index.to_numpy(float)
    groups = {
        "ho_nn_fa": int(ho_nn_fa.sum()),
        "ho_n": len(ho),
        "dev_nonfa_nn_fa": int(dev_nn_fa[~is_fa].sum()),
        "dev_nonfa_n": int((~is_fa).sum()),
        "dev_fa_nn_fa": int(dev_nn_fa[is_fa].sum()),
        "ho_nn_fa_all473": int(is_fa[ho_i_all].sum()),
        "fa_n": N_FA, "fa_table_n": int(len(fa)), "fa_missing_dev": n_fa_missing, "fa_cut_extra": cut, "fa_ties_at_cut": n_tie,
        "fa_share_of_extra": round(share_extra, 3),
        "fa_dry3": int((ar[:nd][is_fa] > 3).sum()),
        "dev_dry3": int((ar[:nd] > 3).sum()), "ho_dry3": int((ar[nd:] > 3).sum()),
        "fa_regions": {k: int(v) for k, v in pd.Series(huc[:nd][is_fa]).value_counts().items()},
        "ho_nn_fa_regions": {k: int(v) for k, v in pd.Series(huc[nd:][ho_nn_fa]).value_counts().items()},
        "fa_median_aridity": round(float(np.median(ar[:nd][is_fa])), 2),
        "dev_median_aridity": round(float(np.median(ar[:nd])), 2),
    }

    basins = []
    for k, sid in enumerate(dev + ho):
        r = {"id": sid, "x": round(float(px[k]), 1), "y": round(float(py[k]), 1), "h": huc[k],
             "a": float(f"{S.DRAIN_SQKM.iloc[k]:.4g}"), "ar": round(float(ar[k]), 2)}
        if k < nd:
            r["g"] = "d"; r["fa"] = int(is_fa[k]); r["nn"] = round(float(loo[k]), 3)
        else:
            j = k - nd
            r["g"] = "h"; r["nn"] = round(float(hod[j]), 3); r["p"] = round(float(pct[j]), 1)
            r["nb"] = dev[ho_i[j]]; r["nbfa"] = int(ho_nn_fa[j]); r["nbh"] = huc[ho_i[j]]
        basins.append(r)

    same_region = float(np.mean(huc[nd:] == huc[:nd][ho_i]))
    dev_same_region = float(np.mean(huc[:nd] == huc[:nd][loo_i]))
    nnA = {
        "p": len(dist_attrs), "excluded": GAUGE_DERIVED,
        "not_in_model_flow_record": ["FLOW_PCT_EST_VALUES", "ACTIVE09", "FLOWYRS_1900_2009",
                                     "FLOWYRS_1950_2009", "FLOWYRS_1990_2009"],
        "n_nan_dev": n_nan_dev, "n_nan_ho": n_nan_ho,
        "loo": quant(loo), "ho": quant(hod),
        "loo_med": round(float(np.median(loo)), 3), "ho_med": round(float(np.median(hod)), 3),
        "loo_p90": round(float(np.quantile(loo, 0.9)), 3),
        "ho_above_dev_p90": int((pct > 90).sum()), "ho_above_dev_p99": int((pct > 99).sum()),
        "ks": round(float(ks_2samp(loo, hod).statistic), 3),
        "ks_p": float(f"{ks_2samp(loo, hod).pvalue:.3g}"),
        "same_region": round(same_region, 3), "dev_same_region": round(dev_same_region, 3),
        "sens473": {"loo_med": round(float(np.median(loo_all)), 3), "ho_med": round(float(np.median(hod_all)), 3),
                    "same_nb": int((ho_i == ho_i_all).sum()),
                    "corr": round(float(np.corrcoef(hod, hod_all)[0, 1]), 4)},
        "far": [{"id": ho[j], "h": huc[nd + j], "nn": round(float(hod[j]), 3), "p": round(float(pct[j]), 1),
                 "a": float(f"{S.DRAIN_SQKM.iloc[nd + j]:.4g}"), "ar": round(float(ar[nd + j]), 2),
                 "nb": dev[ho_i[j]], "top": dist_attrs[int(np.argmax(np.abs(np.nan_to_num(
                     (Xd[nd + j] - np.nanmean(Xd[:nd], 0)) / sdv))))],
                 "z": round(float(np.nanmax(np.abs((Xd[nd + j] - np.nanmean(Xd[:nd], 0)) / sdv))), 1),
                 "beyond": round(float(ex_ho[j].max()), 1)} for j in np.argsort(-hod)[:10]],
        "outside": outside,
    }
    counts = (pd.DataFrame({"h": huc, "g": ["d"] * nd + ["h"] * len(ho)})
              .groupby(["h", "g"]).size().unstack(fill_value=0))
    regions = [{"h": h, "name": HUC_NAMES.get(h, h), "d": int(counts.loc[h, "d"]), "ho": int(counts.loc[h].get("h", 0))}
               for h in sorted(counts.index, key=lambda h: (h[:2], h[2:] == "L"))]
    return {"basins": basins, "attrs": attrs_out, "overview": overview, "nn": nnA, "fa": groups,
            "regions": regions}, model_attrs


def part_b(dev, huc_of):
    Y = pd.read_csv(Path(H2O, "basin_year.csv"), dtype={"STAID": str})
    M = pd.read_csv(Path(H2O, "basin_month.csv"), dtype={"STAID": str})
    L = pd.read_csv(Path(H2O, "basin_levels.csv"), dtype={"STAID": str}).set_index("STAID")
    G = pd.read_csv(Path(H2O, "hour_gaps.csv"))
    assert set(Y.STAID) == set(dev) and set(M.STAID) == set(dev)
    Y["h"] = Y.STAID.map(huc_of)
    Y["total"] = Y.rain_rate_mm_per_h * Y.n_hours
    scale = Y.n_hours / Y.n_rain_valid
    Y["hv999"] = Y.heavy_p999 * scale
    Y["hv99"] = Y.heavy_p99 * scale
    Y["snow"] = Y.precip_below0 / Y.precip_with_t
    base = Y[Y.wy <= 2025].groupby("STAID").total.mean()
    Y["ratio"] = Y.total / Y.STAID.map(base)
    for d in ("max1h", "max6h", "max24h"):
        Y["r_" + d] = Y.groupby("STAID")[d].rank(ascending=False, method="min")
    wide = {c: Y.pivot(index="STAID", columns="wy", values=c).loc[dev] for c in
            ("ratio", "r_max1h", "r_max6h", "r_max24h", "total")}

    M["h"] = M.STAID.map(huc_of)
    mm = pd.to_datetime(M.month + "-01")
    M["hours"] = mm.dt.days_in_month * 24
    M["total"] = M.rain_valid_sum / M.n_rain_valid * M.hours
    M["wy"] = mm.dt.year + (mm.dt.month >= 10)

    def agg(y: pd.DataFrame, m: pd.DataFrame) -> dict:
        out = {"n": int(y.STAID.nunique()), "yr": {}}
        for wy in YEARS:
            a = y[y.wy == wy]
            e = {
                "ratio_med": round(float(a.ratio.median()), 3),
                "wet": round(float((a.ratio > 1.1).mean()), 3), "dry": round(float((a.ratio < 0.9).mean()), 3),
                "total_med": round(float(a.total.median()), 0),
                "hv999": round(float(a.hv999.mean()), 2), "hv99": round(float(a.hv99.mean()), 2),
                "t_djf": round(float(a.djf_t_mean.median()), 2),
                "snow": round(float(a.snow.mean()), 4),
                "miss_r": round(float(1 - a.n_rain_valid.sum() / a.n_hours.sum()), 5),
                "miss_t": round(float(1 - a.n_temp_valid.sum() / a.n_hours.sum()), 5),
            }
            for d in ("max1h", "max6h", "max24h"):
                e["top_" + d] = round(float((a["r_" + d] == 1).mean()), 3)
                e["med_" + d] = round(float(a[d].median()), 2)
            out["yr"][wy] = e
        out["month"] = [round(float(v), 1) for v in m.groupby("month").total.mean().sort_index().to_numpy()]
        return out

    groups = {"all": agg(Y, M)}
    for h in sorted(Y.h.unique()):
        groups[h] = agg(Y[Y.h == h], M[M.h == h])
    months = sorted(M.month.unique())

    # basin values for the maps
    bmap = {sid: {"r": [None if not np.isfinite(v) else round(float(v), 3) for v in wide["ratio"].loc[sid]],
                  "k": [int(wide[f"r_max{d}h"].loc[sid, 2026]) for d in (1, 6, 24)]} for sid in dev}

    # completeness: gap episodes (consecutive missing hours)
    G["t"] = pd.to_datetime(G.hour_utc, format="%Y-%m-%dT%H", utc=True)
    G = G.sort_values("t")
    G["brk"] = (G.t.diff() != pd.Timedelta("1h")) | (G.n_basins_rain_missing.diff().fillna(0) != 0) | (
        G.n_basins_temp_missing.diff().fillna(0) != 0)
    G["ep"] = G.brk.cumsum()
    eps = []
    for _, e in G.groupby("ep"):
        t0, t1 = e.t.iloc[0], e.t.iloc[-1]
        wy = t0.year + (t0.month >= 10)
        eps.append({"start": t0.strftime("%Y-%m-%d %H:00"), "end": t1.strftime("%Y-%m-%d %H:00"),
                    "hours": len(e), "rain": int(e.n_basins_rain_missing.max()),
                    "temp": int(e.n_basins_temp_missing.max()), "wy": int(wy)})
    gaps_by_year = {wy: {"rain_h": int(sum(e["hours"] for e in eps if e["wy"] == wy and e["rain"] > 0)),
                         "temp_h": int(sum(e["hours"] for e in eps if e["wy"] == wy and e["temp"] > 0))}
                    for wy in YEARS}
    levels = {"p999_med": round(float(L.p999_mm.median()), 2), "p99_med": round(float(L.p99_mm.median()), 2),
              "n_wet_med": int(L.n_wet_wy2021_25.median()), "n_nan": int(L.p999_mm.isna().sum())}
    expected = {"hv999": round(float((L.n_wet_wy2021_25 / 1000 / 5).mean()), 2),
                "hv99": round(float((L.n_wet_wy2021_25 / 100 / 5).mean()), 2)}
    # WY2026 heaviest-hour rank distribution (all basins)
    rankdist = {d: [int((wide[f"r_max{d}h"][2026] == k).sum()) for k in range(1, 7)] for d in (1, 6, 24)}
    return {"groups": groups, "months": months, "bmap": bmap, "gaps": eps, "gaps_by_year": gaps_by_year,
            "levels": levels, "expected": expected, "rankdist": rankdist,
            "regions": [{"h": h, "name": HUC_NAMES.get(h, h), "n": groups[h]["n"]} for h in groups if h != "all"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--template")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev, ho = ids("development_train.txt"), ids("spatial_holdout_nonca.txt")
    assert not set(dev) & set(ho)
    proj = Proj()
    rng = np.random.default_rng(20261214)
    A, model_attrs = part_a(dev, ho, proj, rng)
    huc_of = {b["id"]: b["h"] for b in A["basins"]}
    B = part_b(dev, huc_of)
    keep = {r["h"][:2] for r in A["regions"]}
    manifest = json.loads(Path(H2O, "run_manifest.json").read_text())
    read = {
        "static": STATIC, "static_sha256": sha(Path(STATIC)), "config": CONFIG, "n_model_attrs": len(model_attrs),
        "splits": {n: sha(Path(SPLITS, n)) for n in ("development_train.txt", "spatial_holdout_nonca.txt")},
        "fa_csv": FA_CSV, "huc": HUC_GEOJSON,
        "h2o": {k: manifest[k] for k in ("v001_dir", "wy2026_dir", "n_files_opened", "n_opened_outside_dev",
                                         "n_ids_used", "script_sha256", "started_utc")},
    }
    data = {"A": A, "B": B, "huc": huc_paths(proj, keep), "W": 1000, "H": proj.h, "read": read}
    js = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    (out / "data.json").write_text(js, encoding="utf-8")
    nums = {k: A[k] for k in ("nn", "fa", "overview")}
    nums["attrs"] = [{k: r[k] for k in ("col", "smd", "ks", "ks95", "smd95")} for r in A["attrs"]]
    nums["B_all"] = B["groups"]["all"]["yr"]; nums["B_levels"] = B["levels"]; nums["B_expected"] = B["expected"]
    nums["B_rankdist"] = B["rankdist"]; nums["B_gaps_by_year"] = B["gaps_by_year"]
    (out / "numbers.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.template:
        t = Path(a.template).read_text(encoding="utf-8")
        inline = "<script>window.__D=" + js.replace("</", "<\\/") + "</script>\n"
        (out / "preview.html").write_text(t.replace("<!--DATA-->", inline), encoding="utf-8")
    print(f"data.json {len(js) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
