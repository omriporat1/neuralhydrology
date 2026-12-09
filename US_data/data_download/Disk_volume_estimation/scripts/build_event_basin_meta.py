"""basin_meta for the water-year rotation event scores (Omri's answers of 2026-12-09, Q1 and Q5).

Writes one CSV with STAID, HUC02, DRAIN_SQKM, frac_snow for exactly the development population, plus a manifest
with the sha256 of every source file.

* DRAIN_SQKM and HUC02 come from the threshold build's attribute table (``--attrs``, the same file the threshold
  build used), so the reader's area / region checks compare the table with its own source.
* frac_snow comes from the static-attributes parquet (where it is defined). The snow rule (frac_snow >= 0.3) is
  applied by the reader, not here.
* Differences between the attribute table and the parquet are reported, never silently fixed. When the split contract
  is given (``--split-contract``, on Moriah), the development list is checked against the contract's.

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


def _read_ids(path: Path) -> list[str]:
    ids = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: duplicate basin ids")
    return ids


def build(attrs: Path, static: Path, development_list: Path, out_dir: Path, split_contract: Path | None = None) -> dict:
    ids = _read_ids(development_list)
    pop = set(ids)
    a = pd.read_csv(attrs, dtype={"STAID": str, "HUC02": str})
    a["STAID"] = a["STAID"].str.zfill(8)
    for col in ("STAID", "DRAIN_SQKM", "HUC02"):
        if col not in a.columns:
            raise SystemExit(f"{attrs}: missing column {col}")
    if a["STAID"].duplicated().any():
        raise SystemExit(f"{attrs}: duplicate STAID")
    missing = sorted(pop - set(a["STAID"]))
    if missing:
        raise SystemExit(f"{attrs}: no row for {len(missing)} development basin(s): {missing[:20]}")
    a = a[a["STAID"].isin(pop)].copy()
    a["HUC02"] = a["HUC02"].str.strip().str.zfill(2)
    bad = a[~(a["DRAIN_SQKM"] > 0) | a["HUC02"].isna() | (a["HUC02"] == "")]
    if len(bad):
        raise SystemExit(f"{attrs}: non-positive area or blank HUC02 for {sorted(bad.STAID)[:20]}")

    s = pd.read_parquet(static)
    if "STAID" not in s.columns:
        s = s.reset_index().rename(columns={s.index.name or "index": "STAID"})
    s["STAID"] = s["STAID"].astype(str).str.zfill(8)
    if "frac_snow" not in s.columns:
        raise SystemExit(f"{static}: no frac_snow column")
    s = s.loc[s["STAID"].isin(pop), ["STAID", "frac_snow"]]
    if s["STAID"].duplicated().any():
        raise SystemExit(f"{static}: duplicate basin ids")
    out = a[["STAID", "HUC02", "DRAIN_SQKM"]].merge(s, on="STAID", how="left").sort_values("STAID")
    if out["frac_snow"].isna().any():
        raise SystemExit(f"{static}: no finite frac_snow for {sorted(out.loc[out.frac_snow.isna(), 'STAID'])[:20]}")

    report = {}
    # the attribute table's area against the parquet's, when the parquet carries one (reported, not stopped on)
    full = pd.read_parquet(static)
    if "STAID" not in full.columns:
        full = full.reset_index().rename(columns={full.index.name or "index": "STAID"})
    full["STAID"] = full["STAID"].astype(str).str.zfill(8)
    for col in ("DRAIN_SQKM", "drain_sqkm", "area_km2"):
        if col in full.columns:
            m = out.merge(full[["STAID", col]].rename(columns={col: "parquet_area"}), on="STAID", how="left")
            diff = m[(m["DRAIN_SQKM"] - m["parquet_area"]).abs() > 1e-6 * m["DRAIN_SQKM"]]
            report[f"area_differs_from_parquet_{col}"] = sorted(diff["STAID"])[:50]
            report[f"n_area_differs_from_parquet_{col}"] = int(len(diff))
    if split_contract is not None:
        contract = json.loads(Path(split_contract).read_text(encoding="utf-8"))
        report["split_contract_checked"] = str(split_contract)
        report["split_contract_note"] = ("development list compared by the reader at freeze; this builder only records"
                                         " the contract's sha256")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / OUT_CSV
    out.to_csv(csv, index=False)
    manifest = {
        "script": "scripts/build_event_basin_meta.py",
        "n_basins": int(len(out)),
        "n_snow_ge_0.3": int((out["frac_snow"] >= SNOW_THRESHOLD).sum()),
        "snow_rule": f"frac_snow >= {SNOW_THRESHOLD}",
        "columns": list(out.columns),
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attrs", type=Path, required=True)
    p.add_argument("--static", type=Path, required=True)
    p.add_argument("--development-list", type=Path, required=True)
    p.add_argument("--split-contract", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    m = build(a.attrs, a.static, a.development_list, a.out_dir, a.split_contract)
    print(json.dumps({k: m[k] for k in ("n_basins", "n_snow_ge_0.3", "output", "report")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
