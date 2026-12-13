#!/usr/bin/env python
"""Check that package v003 equals package v002 for every hour up to a cutoff.

Package v003 is v002 rebuilt with water year 2026 added (decision log, "Q1.
Package v003"). Every hour that v002 already covers -- up to 2025-12-31T23 by
default -- must be the same in v003, basin by basin and variable by variable,
because the scorer derives each basin's area from the training-year
observations in the package.

For every basin in ``<v002-root>/basins/basin_ids.txt`` the two
``time_series/<id>.nc`` files are opened and, for each variable, the hours up
to ``--cutoff`` are compared (same dtype, same timestamps, same values; NaN
matches NaN). A lead target ``..._leadK`` is compared only for issue hours t
with t + K hours <= cutoff: in v002 the last K cells point past the end and
are NaN, while in v003 they hold water-year-2026 flows, which this check never
reads. Hours after the cutoff are never read for any variable: every variable
is sliced on the time index before its values are loaded.

Held-out (sealed) basins, listed in ``--sealed-basin-ids-file``, get only
pass/fail and a sha256 of the compared v003 bytes: no variable name, no count
of differing cells, no timestamp, no value; an error is reduced to its type
name. Development basins get per-variable counts of differing cells and the
first differing timestamp (never a value). Every held-out basin present in
v002 must be listed as sealed, or the check refuses to run.

Package-level checks: the basin list (v003 must hold every v002 basin), the
static attributes file (byte-identical) and the gap timestamps up to the
cutoff (equal lists); v003 may hold no basin that v002 lacks. Other package
files (manifests, other masks) and non-time coordinates are not compared. Only
counts and true/false are reported.

Exit codes: 0 all identical; 1 any difference or missing basin; 2 argument or
input error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline.sealed_scope_opening import (  # noqa: E402
    SealedScopeOpeningError,
    held_out_basins_not_sealed,
)

DEFAULT_CUTOFF = "2025-12-31T23:00:00"
TIME_COORD = "date"
_LEAD_RE = re.compile(r"_lead(\d+)$")

# Keys allowed in a sealed basin's JSON entry. The tests assert this set.
SEALED_ENTRY_KEYS = frozenset({"basin_id", "sealed", "pass", "sha256_v003_pre_cutoff", "error_type"})


class InputError(Exception):
    """Bad arguments or unreadable package-level inputs (exit code 2)."""


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v002-root", required=True, help="Reference package (v002).")
    p.add_argument("--v003-root", required=True, help="Package under test (v003).")
    p.add_argument("--sealed-basin-ids-file", default=None,
                   help="One held-out basin id per line; these basins get pass/fail and a "
                        "hash only.")
    p.add_argument("--cutoff", default=DEFAULT_CUTOFF,
                   help=f"Last hour compared, UTC, timezone-naive (default {DEFAULT_CUTOFF}).")
    p.add_argument("--out-json", required=True,
                   help="Result JSON path; must not be inside either package.")
    return p.parse_args(argv)


def _read_ids(path: Path, what: str) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InputError(f"cannot read {what} {path}: {exc}") from exc
    ids = [line.strip() for line in lines if line.strip()]
    if len(set(ids)) != len(ids):
        raise InputError(f"{what} {path} repeats a basin id")
    return ids


def _lead_hours(name: str) -> int:
    m = _LEAD_RE.search(name)
    if m:
        return int(m.group(1))
    if "lead" in name.lower():
        # Fail closed: an unknown lead naming could hide target cells past the cutoff.
        raise ValueError("a variable name mentions a lead but does not end in _leadK")
    return 0


def _n_rows_up_to(dates: np.ndarray, limit: np.datetime64) -> int:
    """Rows from the start whose timestamp is <= limit (dates are increasing)."""
    return int(np.searchsorted(dates, limit, side="right"))


def compare_basin(v002_path: Path, v003_path: Path, cutoff: pd.Timestamp,
                  sealed: bool) -> dict:
    """Compare one basin. A sealed basin's entry holds only the keys in
    SEALED_ENTRY_KEYS; a development basin's entry also holds counts."""
    entry: dict = {"basin_id": v002_path.stem, "sealed": sealed, "pass": False}
    if not v003_path.is_file():
        if sealed:
            entry["error_type"] = "missing_in_v003"
        else:
            entry["status"] = "missing_in_v003"
        return entry
    try:
        if sealed:
            # A decoder warning can name a variable or the file; say nothing.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = _compare_files(v002_path, v003_path, cutoff)
        else:
            result = _compare_files(v002_path, v003_path, cutoff)
    except Exception as exc:  # noqa: BLE001 -- reported, never raised
        if sealed:
            entry["error_type"] = type(exc).__name__
        else:
            entry["status"] = "error"
            entry["error"] = f"{type(exc).__name__}: {exc}"
        return entry
    entry["pass"] = result["identical"]
    if sealed:
        entry["sha256_v003_pre_cutoff"] = result["sha256_v003"]
    else:
        entry["status"] = "identical" if result["identical"] else "mismatch"
        entry["structure_problems"] = result["structure_problems"]
        entry["mismatch_cells_by_variable"] = result["mismatch_cells"]
        entry["first_mismatch_utc_by_variable"] = result["first_mismatch"]
        entry["compared_hours"] = result["compared_hours"]
    return entry


def _compare_files(v002_path: Path, v003_path: Path, cutoff: pd.Timestamp) -> dict:
    cut = np.datetime64(cutoff.to_datetime64(), "ns")
    structure: list[str] = []
    mismatch: dict[str, int] = {}
    first: dict[str, str] = {}
    digest = hashlib.sha256()
    with xr.open_dataset(v002_path) as a, xr.open_dataset(v003_path) as b:
        if TIME_COORD not in a.coords or TIME_COORD not in b.coords:
            raise ValueError(f"time coordinate '{TIME_COORD}' missing")
        # Timestamps are labels, not scientific values; reading the whole axis
        # is needed to find the cutoff row.
        da = a[TIME_COORD].values.astype("datetime64[ns]")
        db = b[TIME_COORD].values.astype("datetime64[ns]")
        # Both axes must be strictly increasing and agree up to the cutoff
        # before any value is read; otherwise the row count up to the cutoff
        # could include later hours. No value has been read at this point.
        for axis in (da, db):
            if len(axis) == 0 or not bool(np.all(np.diff(axis) > np.timedelta64(0, "ns"))):
                raise ValueError("time axis is empty or not strictly increasing")
        n_a = _n_rows_up_to(da, cut)
        if n_a == 0:
            raise ValueError("v002 holds no hour up to the cutoff")
        if _n_rows_up_to(db, cut) != n_a or not np.array_equal(da[:n_a], db[:n_a]):
            raise ValueError("time axes differ up to the cutoff")
        names_a, names_b = sorted(a.data_vars), sorted(b.data_vars)
        if names_a != names_b:
            structure.append("variable_sets_differ")
        digest.update(np.ascontiguousarray(db[:n_a]).tobytes())
        for name in names_a:
            if name not in b.data_vars:
                continue
            if a[name].dims != (TIME_COORD,) or b[name].dims != (TIME_COORD,):
                structure.append(f"dims:{name}")
                continue
            k = _lead_hours(name)
            # Rows from the v002 axis; the v003 axis is equal over them.
            n = _n_rows_up_to(da, cut - np.timedelta64(k, "h"))
            # Slice on the index first: only rows up to the limit are read.
            va = a[name].isel({TIME_COORD: slice(0, n)}).values
            vb = b[name].isel({TIME_COORD: slice(0, n)}).values
            digest.update(name.encode() + b"\0" + str(vb.dtype).encode() + b"\0")
            digest.update(np.ascontiguousarray(vb).tobytes())
            if va.dtype != vb.dtype:
                structure.append(f"dtype:{name}")
                continue
            if va.dtype.kind == "f":
                same = (va == vb) | (np.isnan(va) & np.isnan(vb))
            else:
                same = va == vb
            n_bad = int((~same).sum())
            if n_bad:
                mismatch[name] = n_bad
                first[name] = pd.Timestamp(da[int(np.argmin(same))]).isoformat()
    return {
        "identical": not structure and not mismatch,
        "structure_problems": structure,
        "mismatch_cells": mismatch,
        "first_mismatch": first,
        "compared_hours": n_a,
        "sha256_v003": digest.hexdigest(),
    }


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gap_list_up_to(path: Path, cutoff: pd.Timestamp) -> list[str] | None:
    if not path.is_file():
        return None
    stamps = json.loads(path.read_text(encoding="utf-8"))
    keep = []
    for s in stamps:
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            raise InputError(f"{path} holds an empty gap timestamp")
        ts = ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts
        if ts <= cutoff:
            keep.append(ts.isoformat())
    return sorted(keep)


def run(v002_root: Path, v003_root: Path, cutoff: pd.Timestamp,
        sealed_ids: list[str]) -> dict:
    v002_ids = _read_ids(v002_root / "basins" / "basin_ids.txt", "v002 basin list")
    if not v002_ids:
        raise InputError("v002 basin list is empty")
    v003_ids = _read_ids(v003_root / "basins" / "basin_ids.txt", "v003 basin list")
    try:
        unsealed = held_out_basins_not_sealed(sorted(set(v002_ids) | set(v003_ids)), sealed_ids)
    except SealedScopeOpeningError as exc:
        raise InputError(str(exc)) from exc
    if unsealed:
        raise InputError(f"{len(unsealed)} held-out basin(s) in v002 or v003 are not in the sealed "
                         f"list; pass --sealed-basin-ids-file with every held-out basin")
    sealed_set = set(sealed_ids)

    entries = []
    for i, bid in enumerate(v002_ids, start=1):
        entries.append(compare_basin(v002_root / "time_series" / f"{bid}.nc",
                                     v003_root / "time_series" / f"{bid}.nc",
                                     cutoff, bid in sealed_set))
        if i % 250 == 0:
            print(f"  compared {i}/{len(v002_ids)} basins", flush=True)

    dev = [e for e in entries if not e["sealed"]]
    sea = [e for e in entries if e["sealed"]]
    dev_status: dict[str, int] = {}
    for e in dev:
        dev_status[e["status"]] = dev_status.get(e["status"], 0) + 1

    attr_a = _file_sha256(v002_root / "attributes" / "attributes.csv")
    attr_b = _file_sha256(v003_root / "attributes" / "attributes.csv")
    gaps_a = _gap_list_up_to(v002_root / "masks" / "gap_timestamps.json", cutoff)
    gaps_b = _gap_list_up_to(v003_root / "masks" / "gap_timestamps.json", cutoff)
    package = {
        "v002_basins": len(v002_ids),
        "v003_basins": len(v003_ids),
        "v002_basins_missing_from_v003_list": len(set(v002_ids) - set(v003_ids)),
        "v003_basins_not_in_v002": len(set(v003_ids) - set(v002_ids)),
        "attributes_identical": attr_a is not None and attr_a == attr_b,
        "gap_timestamps_up_to_cutoff_identical": gaps_a is not None and gaps_a == gaps_b,
        "gap_timestamps_up_to_cutoff_count_v002": None if gaps_a is None else len(gaps_a),
        "gap_timestamps_up_to_cutoff_count_v003": None if gaps_b is None else len(gaps_b),
    }
    package_pass = (package["v002_basins_missing_from_v003_list"] == 0
                    and package["v003_basins_not_in_v002"] == 0
                    and package["attributes_identical"]
                    and package["gap_timestamps_up_to_cutoff_identical"])
    basins_pass = all(e["pass"] for e in entries)
    return {
        "v002_root": str(v002_root),
        "v003_root": str(v003_root),
        "cutoff_utc": cutoff.isoformat(),
        "rule": "hours <= cutoff; lead K compared only for issue hours t with t+K <= cutoff",
        "package": package,
        "development": {
            "n": len(dev),
            "counts": dict(sorted(dev_status.items())),
            "non_identical_ids": sorted(e["basin_id"] for e in dev if not e["pass"]),
        },
        "sealed": {
            "n": len(sea),
            "n_pass": sum(e["pass"] for e in sea),
            "n_fail": sum(not e["pass"] for e in sea),
        },
        "basins": entries,
        "pass": package_pass and basins_pass,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    v002_root = Path(args.v002_root).resolve()
    v003_root = Path(args.v003_root).resolve()
    out_json = Path(args.out_json).resolve()
    try:
        cutoff = pd.Timestamp(args.cutoff)
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert("UTC").tz_localize(None)
        for root in (v002_root, v003_root):
            if not (root / "time_series").is_dir():
                raise InputError(f"no time_series folder under {root}")
            if out_json == root or root in out_json.parents:
                raise InputError(f"--out-json must not be inside a package ({root})")
        sealed_ids: list[str] = []
        if args.sealed_basin_ids_file is not None:
            sealed_ids = _read_ids(Path(args.sealed_basin_ids_file), "sealed basin list")
            if not sealed_ids:
                raise InputError("the sealed basin list is empty")
        result = run(v002_root, v003_root, cutoff, sealed_ids)
    except (InputError, ValueError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    dev, sea, pkg = result["development"], result["sealed"], result["package"]
    print(f"v003 vs v002 up to {result['cutoff_utc']}: "
          f"development {dev['counts'].get('identical', 0)}/{dev['n']} identical "
          f"(counts={dev['counts']}); sealed {sea['n_pass']}/{sea['n']} pass")
    print(f"package: missing from v003 list={pkg['v002_basins_missing_from_v003_list']}, "
          f"attributes identical={pkg['attributes_identical']}, "
          f"gap timestamps identical={pkg['gap_timestamps_up_to_cutoff_identical']}")
    if dev["non_identical_ids"]:
        print(f"non-identical development ids (first 20): {dev['non_identical_ids'][:20]}")
    print(f"Wrote {out_json}")
    print("PASS" if result["pass"] else "FAIL")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
