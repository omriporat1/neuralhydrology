"""basin_meta for the water-year rotation event scores (Omri's answers of 2026-12-09, Q1 and Q5).

Writes one CSV with STAID, HUC02, DRAIN_SQKM, frac_snow for exactly the development population, plus a manifest
with the sha256 of every source file.

* DRAIN_SQKM and HUC02 come from the threshold build's attribute table (``--attrs``, the same file the threshold
  build used), so the reader's area / region checks compare the table with its own source.
* frac_snow comes from the static-attributes parquet (where it is defined). The snow rule (frac_snow >= 0.3) is
  applied by the reader, not here.
* Differences between the attribute table and the parquet are reported, never silently fixed. The development list
  must hold 2307 unique ids; with ``--split-contract`` (and ``--project-root``) it must equal the contract's
  development set and hold no holdout / sealed basin. Only the development basins' rows are read from the parquet.

Held-out table (Omri 2026-12-13, "Separate held-out table"): ``--holdout-list`` builds the same table for the held-out
basins instead, with one more column, SLOPE_PCT, read from the same static-attributes parquet as everything else
(the development table's area equals that parquet's, 0 differences). Static catchment properties only: no flow file is
read. A basin whose value is missing keeps its row with the value empty (the claim's coverage check names it).

Run:  python scripts/build_event_basin_meta.py --attrs <iv_record_years.csv> --static <parquet>
          --development-list config/stage1_baseline_splits_v001/development_train.txt --out-dir <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

SNOW_THRESHOLD = 0.3
OUT_CSV = "basin_meta.csv"
OUT_MANIFEST = "basin_meta_manifest.json"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


EXPECTED_COUNT = 2307
# Basin holdouts only. temporal_test.txt and validation.txt are time slices of the development basins (they hold the
# same 2,307 basins by design), so they are not basin holdouts and must not be listed here.
HOLDOUT_LISTS = ("spatial_holdout_nonca.txt", "california_all.txt", "california_holdout.txt",
                 "california_finetune_train.txt")


def _read_ids_loose(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _read_static(static: Path, pop: set) -> pd.DataFrame:
    """Only the development basins' rows and the columns needed (holdout rows are never loaded)."""
    import pyarrow.parquet as pq

    names = pq.ParquetFile(static).schema_arrow.names
    idcol = next((c for c in ("STAID", "gauge_id") if c in names), None)
    if idcol is None:
        raise SystemExit(f"{static}: no STAID / gauge_id column")
    if "frac_snow" not in names:
        raise SystemExit(f"{static}: no frac_snow column")
    cols = [idcol, "frac_snow"] + [c for c in ("DRAIN_SQKM",) if c in names]
    t = pq.read_table(static, columns=cols, filters=[(idcol, "in", sorted(pop))])
    s = t.to_pandas()
    if idcol not in s.columns:
        s = s.reset_index()
    s = s.rename(columns={idcol: "STAID", "DRAIN_SQKM": "parquet_area"})
    s["STAID"] = s["STAID"].astype(str).str.zfill(8)
    return s


def check_development_list(ids: list, expected_count: int, split_contract: Path | None, project_root: Path | None):
    """Stop, naming the ids, unless the list is the contract's development set."""
    dup = sorted({i for i in set(ids) if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"development list has duplicate ids: {dup[:20]}")
    if len(ids) != expected_count:
        raise SystemExit(f"development list holds {len(ids)} ids, expected {expected_count}")
    if split_contract is None:
        return
    if project_root is None:
        raise SystemExit("--split-contract needs --project-root (the contract's population path is relative to it)")
    sys.path.insert(0, str(Path(project_root)))
    from src.baseline import wy_rotation_split as wy

    contract = wy.load_split_contract(split_contract)
    want = [str(b) for b in wy.verify_basin_population(contract, project_root)]
    extra, missing = sorted(set(ids) - set(want)), sorted(set(want) - set(ids))
    if extra or missing:
        raise SystemExit(f"development list is not the contract's development set: not in the contract {extra[:20]}; "
                         f"missing from the list {missing[:20]}")
    held = set()
    for name in HOLDOUT_LISTS:
        f = Path(project_root) / "config" / "stage1_baseline_splits_v001" / name
        if f.is_file():
            held |= set(ids) & set(_read_ids_loose(f))
    if held:
        raise SystemExit(f"development list contains holdout / sealed basins: {sorted(held)[:20]}")


def build(attrs: Path, static: Path, development_list: Path, out_dir: Path, split_contract: Path | None = None,
          project_root: Path | None = None, expected_count: int = EXPECTED_COUNT) -> dict:
    ids = _read_ids_loose(development_list)
    check_development_list(ids, expected_count, split_contract, project_root)
    pop = set(ids)
    a = pd.read_csv(attrs, dtype={"STAID": str, "HUC02": str})
    for col in ("STAID", "DRAIN_SQKM", "HUC02"):
        if col not in a.columns:
            raise SystemExit(f"{attrs}: missing column {col}")
    a["STAID"] = a["STAID"].str.zfill(8)
    if a["STAID"].duplicated().any():
        raise SystemExit(f"{attrs}: duplicate STAID")
    missing = sorted(pop - set(a["STAID"]))
    if missing:
        raise SystemExit(f"{attrs}: no row for {len(missing)} development basin(s): {missing[:20]}")
    a = a[a["STAID"].isin(pop)].copy()
    # strip first, so a cell of spaces is blank, then pad
    huc = a["HUC02"].astype("string").str.strip()
    blank = (huc.isna() | (huc == "") | (huc.str.lower() == "nan")).fillna(True).to_numpy(dtype=bool)
    a["HUC02"] = huc.str.zfill(2)
    bad = a[~(a["DRAIN_SQKM"] > 0) | blank]
    if len(bad):
        raise SystemExit(f"{attrs}: non-positive / missing area or blank HUC02 for {sorted(bad.STAID)[:20]}")

    s = _read_static(static, pop)
    if s["STAID"].duplicated().any():
        raise SystemExit(f"{static}: duplicate basin ids")
    out = a[["STAID", "HUC02", "DRAIN_SQKM"]].merge(s[["STAID", "frac_snow"]], on="STAID", how="left")
    out = out.sort_values("STAID")
    if not out["frac_snow"].notna().all():
        raise SystemExit(f"{static}: no finite frac_snow for {sorted(out.loc[out.frac_snow.isna(), 'STAID'])[:20]}")

    report = {}
    if "parquet_area" in s.columns:
        m = out.merge(s[["STAID", "parquet_area"]], on="STAID", how="left")
        diff = m[(m["DRAIN_SQKM"] - m["parquet_area"]).abs() > 1e-6 * m["DRAIN_SQKM"]]
        report["n_area_differs_from_parquet"] = int(len(diff))
        report["area_differs_from_parquet"] = sorted(diff["STAID"])[:50]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / OUT_CSV
    out.to_csv(csv, index=False)
    manifest = {
        "script": "scripts/build_event_basin_meta.py",
        "n_basins": int(len(out)),
        "n_snow_ge_0.3": int((out["frac_snow"] >= SNOW_THRESHOLD).sum()),
        "snow_rule": f"frac_snow >= {SNOW_THRESHOLD}",
        "columns": list(out.columns),
        "development_list_checked_against_contract": split_contract is not None,
        "sources": {"attrs": {"path": str(attrs), "sha256": _sha(attrs), "provides": "HUC02, DRAIN_SQKM"},
                    "static_attributes_parquet": {"path": str(static), "sha256": _sha(static), "provides": "frac_snow"},
                    "development_list": {"path": str(development_list), "sha256": _sha(development_list)}},
        "output": {OUT_CSV: _sha(csv)},
        "report": report,
    }
    if split_contract is not None:
        manifest["sources"]["split_contract"] = {"path": str(split_contract), "sha256": _sha(Path(split_contract))}
    (out_dir / OUT_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


HOLDOUT_EXPECTED_COUNT = 250
HOLDOUT_COLUMNS = ["STAID", "DRAIN_SQKM", "HUC02", "frac_snow", "SLOPE_PCT"]  # the held-out freeze's columns


def build_holdout(static: Path, holdout_list: Path, out_dir: Path, development_list: Path | None = None,
                  expected_count: int = HOLDOUT_EXPECTED_COUNT) -> dict:
    """The held-out basin information table: STAID, DRAIN_SQKM, HUC02, frac_snow, SLOPE_PCT for exactly the held-out
    basins, from the static-attributes parquet. Stops unless the list has ``expected_count`` unique ids, one parquet
    row per id and (if given) no development basin. Missing values stay empty; nothing is filled in."""
    import pyarrow.parquet as pq

    ids = _read_ids_loose(holdout_list)
    dup = sorted({i for i in set(ids) if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"held-out list has duplicate ids: {dup[:20]}")
    if len(ids) != expected_count:
        raise SystemExit(f"held-out list holds {len(ids)} ids, expected {expected_count}")
    if development_list is not None:
        both = sorted(set(ids) & set(_read_ids_loose(development_list)))
        if both:
            raise SystemExit(f"held-out list holds development basins: {both[:20]}")
    names = pq.ParquetFile(static).schema_arrow.names
    idcol = next((c for c in ("STAID", "gauge_id") if c in names), None)
    if idcol is None:
        raise SystemExit(f"{static}: no STAID / gauge_id column")
    absent = [c for c in HOLDOUT_COLUMNS[1:] if c not in names]
    if absent:
        raise SystemExit(f"{static}: no column(s) {absent}")
    t = pq.read_table(static, columns=[idcol] + HOLDOUT_COLUMNS[1:], filters=[(idcol, "in", sorted(ids))])
    s = t.to_pandas()
    if idcol not in s.columns:
        s = s.reset_index()
    s = s.rename(columns={idcol: "STAID"})
    s["STAID"] = s["STAID"].astype(str).str.zfill(8)
    if s["STAID"].duplicated().any():
        raise SystemExit(f"{static}: duplicate basin ids")
    absent_ids = sorted(set(ids) - set(s["STAID"]))
    if absent_ids:
        raise SystemExit(f"{static}: no row for {len(absent_ids)} held-out basin(s): {absent_ids[:20]}")
    out = s[HOLDOUT_COLUMNS].sort_values("STAID")
    huc = out["HUC02"].astype("string").str.strip()
    out["HUC02"] = huc.str.zfill(2).where(huc.notna() & (huc != ""), None)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / OUT_CSV
    out.to_csv(csv, index=False)
    manifest = {
        "script": "scripts/build_event_basin_meta.py (--holdout-list)",
        "n_basins": int(len(out)),
        "columns": list(out.columns),
        "n_missing": {c: int(out[c].isna().sum()) for c in out.columns},
        "n_area_not_positive": int((out["DRAIN_SQKM"] <= 0).sum()),
        "sources": {"static_attributes_parquet": {"path": str(static), "sha256": _sha(static),
                                                  "provides": "DRAIN_SQKM, HUC02, frac_snow, SLOPE_PCT"},
                    "holdout_list": {"path": str(holdout_list), "sha256": _sha(holdout_list)}},
        "output": {OUT_CSV: _sha(csv)},
    }
    (out_dir / OUT_MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attrs", type=Path)
    p.add_argument("--static", type=Path, required=True)
    p.add_argument("--development-list", type=Path)
    p.add_argument("--holdout-list", type=Path, default=None,
                   help="build the held-out table (STAID, DRAIN_SQKM, HUC02, frac_snow, SLOPE_PCT) instead; "
                        "--attrs is not used; --development-list, if given, must share no basin with it")
    p.add_argument("--split-contract", type=Path, default=None,
                   help="check the development list is exactly the contract's development set (needs --project-root)")
    p.add_argument("--project-root", type=Path, default=None)
    p.add_argument("--expected-count", type=int, default=EXPECTED_COUNT)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if a.holdout_list is not None:
        if a.attrs is not None or a.split_contract is not None:
            p.error("--holdout-list takes --static, --development-list (optional) and --out-dir only")
        m = build_holdout(a.static, a.holdout_list, a.out_dir, a.development_list,
                          HOLDOUT_EXPECTED_COUNT if a.expected_count == EXPECTED_COUNT else a.expected_count)
        print(json.dumps({k: m[k] for k in ("n_basins", "n_missing", "n_area_not_positive", "output")}, indent=2))
        return 0
    if a.attrs is None or a.development_list is None:
        p.error("--attrs and --development-list are required (or give --holdout-list)")
    m = build(a.attrs, a.static, a.development_list, a.out_dir, a.split_contract, a.project_root,
              a.expected_count)
    print(json.dumps({k: m[k] for k in ("n_basins", "n_snow_ge_0.3", "output", "report")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
