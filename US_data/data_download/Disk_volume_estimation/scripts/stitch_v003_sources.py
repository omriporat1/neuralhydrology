#!/usr/bin/env python
"""Join the v001 sources and the water-year-2026 sources into the per-basin
input folders that build training package v003 (runbook steps B-E).

Decision D1 (approved 2026-12-14): package v003 = package v002 + WY2026, with
D2 option 1: v003 keeps the v001/v002 source values up to and including
2025-12-31T23:00Z and uses the WY2026 sources from 2026-01-01T00:00Z on. Both
boundary hours are read from the v003 policy file
(``period_extension.v001_sources_until_utc`` / ``wy2026_sources_from_utc``),
and the full hourly index comes from its ``period`` block.

Writes, under a NEW ``--output-root`` (refuses to touch an existing one):

* ``forcing/time_series/<basin>.parquet`` -- v001 curated forcing rows up to
  the cutoff, then the curated WY2026 forcing rows; same columns, dtypes and
  UTC index as the sources (the package builder reads this layout);
* ``targets/time_series/<basin>.nc`` -- the v001 target package values up to
  the cutoff (copied unchanged, float32), then the WY2026 refetch values;
  in the same NetCDF layout as the v001 target package (``qobs_m3s`` on
  ``date``). In the WY2026 part, negative flows are set to missing (counted
  per basin, values never reported); a basin with no WY2026 series (listed
  in ``stations_no_wy2026_data.txt``) gets all-missing WY2026 rows; its
  WY2026 file, if there is one, must hold only missing cells. No basin
  is dropped (WY2026 data plan U6);
* ``fullperiod_missing_hour_products_v003.csv`` -- the v002 gap inventory plus
  the January-September 2026 rows, built from the forcing month manifests by
  the existing ``scripts/generate_fullperiod_audit_tables.load_all_missing``;
  every basin's forcing gap flags in the appended part must match it;
* ``wy2026_target_negative_counts.csv`` -- per basin: whether a WY2026 series
  exists and how many negative WY2026 values were set to missing (counts only);
* ``forcing_checks.csv`` -- per basin forcing checks (gap-flag agreement with
  the inventory, Oct-Dec 2025 overlap rows that differ between the v001 and
  WY2026 curated forcing);
* ``input_checksums.csv``, ``output_checksums.csv`` and
  ``stitch_manifest.json`` (sha256 of every input and output file).

Sealed-data handling: WY2026 flow values and the held-out basins' flow
values are handled only mechanically (copied, negatives set to missing and
counted). Nothing here prints, summarises or inspects a flow value, and
held-out basin ids are never printed (messages name them by position only).

Run on h2o (read-only on every input; writes only below --output-root):

    python scripts/stitch_v003_sources.py \\
        --policy-yaml config/stage1_scientific_baseline_v003.yaml \\
        --basin-ids-file <v002 inputs>/basin_union_2557.txt \\
        --holdout-ids-file config/stage1_baseline_splits_v001/spatial_holdout_nonca.txt \\
        --v001-forcing-root <...>/stage1_basin_hourly_forcings_v001 \\
        --wy2026-forcing-root <...>/stage1_basin_hourly_forcings_wy2026_v001 \\
        --forcing-month-manifests-dir <...>/stage1_forcing_fullperiod/manifests \\
        --v001-target-root <...>/stage1_target_package_v001 \\
        --wy2026-target-root <...>/stage1_usgs_iv_wy2026_v001 \\
        --v002-gap-inventory-csv <...>/fullperiod_missing_hour_products.csv \\
        --output-root /data42/omrip/Flash-NH/tmp/stage1_v003_inputs
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baseline.gap_mask_io import (  # noqa: E402
    MRMS_PRODUCT,
    RTMA_PRODUCT,
    load_missing_hour_products,
)
from src.baseline.package_builder import (  # noqa: E402
    PackageBuilderError,
    derive_expected_index_from_policy,
    read_basin_ids_file,
)
from src.baseline.policy import load_stage1_baseline_policy  # noqa: E402
from src.baseline.splits import sha256_of  # noqa: E402

V003_POLICY_NAME = "stage1_scientific_baseline_v003"

#: Forcing gap-flag column for each gap-inventory product.
GAP_FLAG_COLUMN = {
    MRMS_PRODUCT: "mrms_qpe_1h_mm_gap",
    RTMA_PRODUCT: "rtma_gap",
}

V001_TARGET_VAR = "qobs_m3s"
WY2026_TARGET_VAR = "streamflow"
TARGET_UNITS = "m3 s-1"
TARGET_TIME_REF = "hours since 2020-10-14"
NO_WY2026_LIST_NAME = "stations_no_wy2026_data.txt"
GAP_CSV_NAME = "fullperiod_missing_hour_products_v003.csv"
GAP_COLUMNS = ["chunk_label", "product", "valid_time_utc", "reason"]
#: First hour of the WY2026 curated forcing (start of water year 2026); the
#: Oct-Dec 2025 rows overlap v001 and are compared, never used.
WY2026_FORCING_FIRST_HOUR = pd.Timestamp("2025-10-01T00:00:00")


class StitchError(RuntimeError):
    """Raised when an input does not meet the stitching contract."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _utc_naive(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _naive_index(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def _months(first: pd.Timestamp, last: pd.Timestamp) -> list:
    out, cur = [], pd.Timestamp(year=first.year, month=first.month, day=1)
    while cur <= last:
        out.append(f"{cur.year:04d}-{cur.month:02d}")
        cur = cur + pd.offsets.MonthBegin(1)
    return out


def _load_gap_table_module(scripts_dir: Path):
    """Import the existing gap-inventory script (scripts/ is not a package)."""
    path = scripts_dir / "generate_fullperiod_audit_tables.py"
    spec = importlib.util.spec_from_file_location("_flashnh_fullperiod_audit_tables", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001 -- provenance only; absence is recorded as None
        return None


def _git_dirty_paths(paths) -> list | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *map(str, paths)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return [line for line in out.stdout.splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StitchPlan:
    """The period contract, taken from the v003 policy file."""

    expected_index: pd.DatetimeIndex  # full hourly UTC-naive index
    cutoff: pd.Timestamp  # last hour taken from the v001 sources
    wy2026_from: pd.Timestamp  # first hour taken from the WY2026 sources
    #: {product: number of gap hours over the whole period}, from the policy's
    #: gap_policy block; None skips the count check (synthetic tests only).
    expected_gap_hours: dict | None = None

    def __post_init__(self):
        idx = self.expected_index
        if idx.tz is not None or len(idx) < 2 or not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all():
            raise StitchError("expected index must be a strictly hourly, tz-naive index")
        if self.wy2026_from != self.cutoff + pd.Timedelta(hours=1):
            raise StitchError(
                f"WY2026 sources must start exactly one hour after the v001 cutoff: "
                f"cutoff {self.cutoff}, WY2026 from {self.wy2026_from}"
            )
        if self.cutoff not in idx or self.wy2026_from not in idx:
            raise StitchError("cutoff and WY2026 start must both lie inside the period")

    @property
    def v001_index(self) -> pd.DatetimeIndex:
        return self.expected_index[self.expected_index <= self.cutoff]

    @property
    def wy2026_index(self) -> pd.DatetimeIndex:
        return self.expected_index[self.expected_index >= self.wy2026_from]


def plan_from_policy(policy: dict) -> StitchPlan:
    if policy.get("policy_name") != V003_POLICY_NAME:
        raise StitchError(
            f"the stitch needs the v003 policy ({V003_POLICY_NAME}), got {policy.get('policy_name')!r}"
        )
    ext = policy["period_extension"]
    return StitchPlan(
        expected_index=derive_expected_index_from_policy(policy),
        cutoff=_utc_naive(ext["v001_sources_until_utc"]),
        wy2026_from=_utc_naive(ext["wy2026_sources_from_utc"]),
        expected_gap_hours={
            MRMS_PRODUCT: policy["gap_policy"]["expected_mrms_gap_hours"],
            RTMA_PRODUCT: policy["gap_policy"]["expected_rtma_gap_hours"],
        },
    )


@dataclass
class Labeler:
    """Names basins in messages; held-out basins only by list position."""

    basin_ids: list
    holdout: frozenset
    _pos: dict = field(default_factory=dict)

    def __post_init__(self):
        self._pos = {b: i for i, b in enumerate(self.basin_ids, start=1)}

    def __call__(self, basin_id: str) -> str:
        if basin_id in self.holdout:
            return f"held-out basin at position {self._pos.get(basin_id, '?')} of the basin list"
        return f"basin {basin_id}"


# ---------------------------------------------------------------------------
# Gap inventory
# ---------------------------------------------------------------------------

def build_gap_inventory(v002_csv: Path, month_manifests_dir: Path, plan: StitchPlan,
                        gap_module=None) -> pd.DataFrame:
    """v002 inventory rows (all up to the cutoff) + appended-period rows.

    Appended-period rows come from ``<YYYY-MM>_missing_files.csv`` via the
    existing ``load_all_missing``; a month with no such CSV has no gap only
    when its ``<YYYY-MM>_manifest.json`` exists (otherwise: fail).
    """
    base = load_missing_hour_products(v002_csv)[GAP_COLUMNS].fillna("").astype(str)
    unknown_base = sorted(set(base["product"]) - set(GAP_FLAG_COLUMN))
    if unknown_base:
        raise StitchError(f"unknown product(s) in the v002 gap inventory: {unknown_base}")
    if base.duplicated(subset=["product", "valid_time_utc"]).any():
        raise StitchError("v002 gap inventory has duplicate (product, hour) rows")
    base_times = [_utc_naive(v) for v in base["valid_time_utc"]]
    late = [t for t in base_times if t > plan.cutoff or t < plan.expected_index[0]]
    if late:
        raise StitchError(f"v002 gap inventory has {len(late)} row(s) outside the v001 part of the period")

    months = _months(plan.wy2026_from, plan.expected_index[-1])
    missing_manifests = [m for m in months if not (month_manifests_dir / f"{m}_manifest.json").is_file()]
    if missing_manifests:
        raise StitchError(f"forcing month manifest(s) missing for {missing_manifests} in {month_manifests_dir}")

    module = gap_module if gap_module is not None else _load_gap_table_module(REPO_ROOT / "scripts")
    saved = module.EVIDENCE_DIR
    try:
        module.EVIDENCE_DIR = str(month_manifests_dir)
        rows = module.load_all_missing(months)
    finally:
        module.EVIDENCE_DIR = saved
    new = pd.DataFrame(rows, columns=GAP_COLUMNS).astype(str) if rows else pd.DataFrame(columns=GAP_COLUMNS)
    unknown = sorted(set(new["product"]) - set(GAP_FLAG_COLUMN))
    if unknown:
        raise StitchError(f"unknown product(s) in the 2026 month manifests: {unknown}")
    keep = [plan.wy2026_from <= _utc_naive(v) <= plan.expected_index[-1] for v in new["valid_time_utc"]]
    n_outside = len(keep) - sum(keep)
    new = new.loc[keep]
    if new.duplicated(subset=["product", "valid_time_utc"]).any():
        raise StitchError("2026 month manifests list the same (product, hour) more than once")

    combined = pd.concat([base, new], ignore_index=True)
    combined = combined.sort_values(["chunk_label", "product", "valid_time_utc"], kind="mergesort")
    combined = combined.reset_index(drop=True)
    # Rows of the Oct-Dec 2025 manifests (before the boundary) are expected here.
    combined.attrs["manifest_rows_outside_wy2026_part_dropped"] = int(n_outside)
    return combined


def gap_hours_by_product(inventory: pd.DataFrame) -> dict:
    out = {}
    for product in GAP_FLAG_COLUMN:
        sub = inventory.loc[inventory["product"] == product, "valid_time_utc"]
        out[product] = frozenset(_utc_naive(v) for v in sub)
    return out


# ---------------------------------------------------------------------------
# Per-basin stitching
# ---------------------------------------------------------------------------

def stitch_forcing(v001_path: Path, wy2026_path: Path, plan: StitchPlan, gap_hours: dict,
                   label: str) -> tuple:
    """Return (stitched frame, checks dict). Raises StitchError on any defect."""
    for name, p in (("v001", v001_path), ("WY2026", wy2026_path)):
        if not p.is_file():
            raise StitchError(f"{label}: {name} forcing file not found")
    a = pd.read_parquet(v001_path)
    b = pd.read_parquet(wy2026_path)
    for name, df in (("v001", a), ("WY2026", b)):
        if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
            raise StitchError(f"{label}: {name} forcing index must be a UTC-aware DatetimeIndex")
        if not df.index.is_unique or not df.index.is_monotonic_increasing:
            raise StitchError(f"{label}: {name} forcing index has duplicate or unordered hours")
    if list(a.columns) != list(b.columns):
        raise StitchError(f"{label}: v001 and WY2026 forcing columns differ")
    if dict(a.dtypes.astype(str)) != dict(b.dtypes.astype(str)):
        raise StitchError(f"{label}: v001 and WY2026 forcing column dtypes differ")
    if str(a.index.dtype) != str(b.index.dtype) or a.index.name != b.index.name:
        raise StitchError(f"{label}: v001 and WY2026 forcing index dtype/name differ")
    missing_flags = [c for c in GAP_FLAG_COLUMN.values() if c not in a.columns]
    if missing_flags:
        raise StitchError(f"{label}: forcing lacks gap-flag column(s) {missing_flags}")

    a_naive, b_naive = _naive_index(a.index), _naive_index(b.index)
    if not a_naive.equals(plan.v001_index):
        raise StitchError(
            f"{label}: v001 forcing does not cover exactly {plan.v001_index[0]} .. {plan.cutoff} hourly"
        )
    b_take = b_naive >= plan.wy2026_from
    if not b_naive[b_take].equals(plan.wy2026_index):
        raise StitchError(
            f"{label}: WY2026 forcing does not cover exactly {plan.wy2026_from} .. "
            f"{plan.expected_index[-1]} hourly"
        )

    out = pd.concat([a, b.loc[b_take]])
    if not _naive_index(out.index).equals(plan.expected_index):
        raise StitchError(f"{label}: stitched forcing index is not the policy period")

    checks = {}
    is_new = _naive_index(out.index) >= plan.wy2026_from
    for product, col in GAP_FLAG_COLUMN.items():
        flags = out[col].to_numpy()
        if flags.dtype != bool:
            raise StitchError(f"{label}: gap flag {col} must be boolean, got {flags.dtype}")
        flagged = set(_naive_index(out.index[flags]))
        inventory = set(gap_hours[product])
        new_mismatch = {t for t in (flagged ^ inventory) if t >= plan.wy2026_from}
        old_mismatch = {t for t in (flagged ^ inventory) if t <= plan.cutoff}
        if new_mismatch:
            raise StitchError(
                f"{label}: {col} disagrees with the gap inventory at {len(new_mismatch)} hour(s) "
                f"from {plan.wy2026_from} on"
            )
        checks[f"{product}_flagged_hours_appended"] = int(flags[is_new].sum())
        checks[f"{product}_mismatch_hours_v001_part"] = len(old_mismatch)

    # Oct-Dec 2025 overlap: v001 and WY2026 curated forcing should agree.
    ov_a = a.loc[a_naive >= WY2026_FORCING_FIRST_HOUR]
    ov_b = b.loc[(b_naive >= WY2026_FORCING_FIRST_HOUR) & (b_naive <= plan.cutoff)]
    if len(ov_a) != len(ov_b) or not _naive_index(ov_a.index).equals(_naive_index(ov_b.index)):
        checks["overlap_rows_compared"] = 0
        checks["overlap_rows_differing"] = -1  # overlap not comparable
    else:
        same = (ov_a.to_numpy() == ov_b.to_numpy()) | (pd.isna(ov_a).to_numpy() & pd.isna(ov_b).to_numpy())
        checks["overlap_rows_compared"] = int(len(ov_a))
        checks["overlap_rows_differing"] = int((~same.all(axis=1)).sum())
    return out, checks


def _read_v001_target(path: Path, plan: StitchPlan, label: str) -> np.ndarray:
    if not path.is_file():
        raise StitchError(f"{label}: v001 target file not found")
    with xr.open_dataset(path) as ds:
        if V001_TARGET_VAR not in ds.data_vars:
            raise StitchError(f"{label}: v001 target file has no {V001_TARGET_VAR}")
        coord = "date" if "date" in ds.coords else "time"
        idx = _naive_index(ds.coords[coord].values)
        var = ds[V001_TARGET_VAR]
        if var.attrs.get("units") != TARGET_UNITS:
            raise StitchError(f"{label}: v001 target units must be {TARGET_UNITS!r}")
        values = var.values
    if values.dtype != np.float32:
        raise StitchError(f"{label}: v001 target must be float32, got {values.dtype}")
    if not idx.equals(plan.v001_index):
        raise StitchError(f"{label}: v001 target does not cover exactly {plan.v001_index[0]} .. {plan.cutoff}")
    with np.errstate(invalid="ignore"):
        if np.any(~np.isnan(values) & ((values < 0) | np.isposinf(values))):
            raise StitchError(f"{label}: v001 target contains negative or infinite values (it should be cleaned)")
    return values


def _read_wy2026_target(path: Path | None, plan: StitchPlan, label: str) -> tuple:
    """Return (float32 values for the appended hours, n negatives set missing)."""
    n = len(plan.wy2026_index)
    if path is None:
        return np.full(n, np.nan, dtype=np.float32), 0
    with xr.open_dataset(path) as ds:
        if WY2026_TARGET_VAR not in ds.data_vars:
            raise StitchError(f"{label}: WY2026 target file has no {WY2026_TARGET_VAR}")
        coord = "time" if "time" in ds.coords else "date"
        idx = _naive_index(ds.coords[coord].values)
        var = ds[WY2026_TARGET_VAR]
        if var.attrs.get("units") != TARGET_UNITS:
            raise StitchError(f"{label}: WY2026 target units must be {TARGET_UNITS!r}")
        values = var.values
    if values.dtype != np.float32:
        raise StitchError(f"{label}: WY2026 target must be float32, got {values.dtype}")
    if not idx.is_unique or not idx.is_monotonic_increasing:
        raise StitchError(f"{label}: WY2026 target time axis has duplicate or unordered hours")
    take = idx >= plan.wy2026_from
    if not idx[take].equals(plan.wy2026_index):
        raise StitchError(
            f"{label}: WY2026 target does not cover exactly {plan.wy2026_from} .. {plan.expected_index[-1]}"
        )
    part = values[take].copy()
    if np.isposinf(part).any():
        raise StitchError(f"{label}: WY2026 target contains +inf values")
    with np.errstate(invalid="ignore"):
        # Same rule as the v001 target builder: (v < 0) & ~isnan, so -inf too.
        neg = ~np.isnan(part) & (part < 0)
    part[neg] = np.nan
    return part, int(neg.sum())


def _wy2026_file_has_any_value(path: Path, label: str) -> bool:
    """Whether the WY2026 file holds any non-missing cell (only yes/no, no value)."""
    with xr.open_dataset(path) as ds:
        if WY2026_TARGET_VAR not in ds.data_vars:
            raise StitchError(f"{label}: WY2026 target file has no {WY2026_TARGET_VAR}")
        return bool((~np.isnan(ds[WY2026_TARGET_VAR].values)).any())


def write_target_nc(path: Path, basin_id: str, values: np.ndarray, plan: StitchPlan,
                    wy2026_present: bool, n_negative: int) -> None:
    ds = xr.Dataset(
        {"qobs_m3s": (["date"], values.astype(np.float32, copy=False))},
        coords={"date": plan.expected_index.values},
    )
    ds["qobs_m3s"].attrs = {
        "units": TARGET_UNITS,
        "long_name": "Observed streamflow (USGS NWIS IV, cleaned per target policy)",
        "source_product": "v001 target package up to the cutoff; USGS IV WY2026 refetch after",
        "cleaning_applied": "negative_to_nan",
        "no_gap_filling": "true",
        "no_interpolation": "true",
        "no_imputation": "true",
        "nan_preserved": "true",
        "STAID": basin_id,
        "period_start_utc": plan.expected_index[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "period_end_utc": plan.expected_index[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    ds.attrs = {
        "Conventions": "CF-1.8",
        "staid": basin_id,
        "STAID": basin_id,
        "gauge_id": basin_id,
        "milestone": "v003_source_stitch",
        "policy_name": V003_POLICY_NAME,
        "v001_sources_until_utc": plan.cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wy2026_sources_from_utc": plan.wy2026_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wy2026_series_present": "true" if wy2026_present else "false",
        "n_neg_cleaned_wy2026_part": int(n_negative),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "history": "scripts/stitch_v003_sources.py",
    }
    encoding = {
        "qobs_m3s": {"dtype": "float32", "_FillValue": -9999.0},
        "date": {"units": TARGET_TIME_REF, "calendar": "proleptic_gregorian", "dtype": "float64"},
    }
    ds.to_netcdf(path, encoding=encoding)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StitchInputs:
    basin_ids_file: Path
    holdout_ids_file: Path
    v001_forcing_root: Path
    wy2026_forcing_root: Path
    forcing_month_manifests_dir: Path
    v001_target_root: Path
    wy2026_target_root: Path
    v002_gap_inventory_csv: Path


def _write_csv(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _stitch_one_basin(basin_id, lab, inputs, plan, gap_hours, no_wy2026, forcing_out, target_out, staging):
    """Stitch one basin; returns (listed, n_negative, forcing checks, input rows, output rows)."""
    f1 = inputs.v001_forcing_root / "time_series" / f"{basin_id}.parquet"
    f2 = inputs.wy2026_forcing_root / "time_series" / f"{basin_id}.parquet"
    t1 = inputs.v001_target_root / "time_series" / f"{basin_id}.nc"
    t2 = inputs.wy2026_target_root / "canonical_merged" / f"{basin_id}_hourly.nc"

    forcing, checks = stitch_forcing(f1, f2, plan, gap_hours, lab)
    fo = forcing_out / f"{basin_id}.parquet"
    forcing.to_parquet(fo)

    listed = basin_id in no_wy2026
    has_file = t2.is_file()
    if not has_file and not listed:
        raise StitchError(f"{lab}: WY2026 target file missing and not listed in {NO_WY2026_LIST_NAME}")
    # The WY2026 fetch writes a file for every station, also for those on the
    # no-data list (all hours missing). A listed station's file is accepted
    # only if it holds no non-missing cell; it then gives all-missing rows,
    # the same as a listed station without a file.
    if has_file and listed and _wy2026_file_has_any_value(t2, lab):
        raise StitchError(
            f"{lab}: listed as having no WY2026 data, but its WY2026 file holds non-missing values"
        )
    old = _read_v001_target(t1, plan, lab)
    new, n_neg = _read_wy2026_target(t2 if has_file else None, plan, lab)
    to = target_out / f"{basin_id}.nc"
    write_target_nc(to, basin_id, np.concatenate([old, new]), plan, not listed, n_neg)

    ins = [[basin_id, role, str(p), sha256_of(p)]
           for role, p in (("v001_forcing", f1), ("wy2026_forcing", f2), ("v001_target", t1))]
    if has_file:
        ins.append([basin_id, "wy2026_target", str(t2), sha256_of(t2)])
    outs = [[basin_id, role, str(p.relative_to(staging)).replace(os.sep, "/"), sha256_of(p)]
            for role, p in (("forcing", fo), ("target", to))]
    return listed, n_neg, checks, ins, outs


def _read_ids(path: Path, what: str) -> list:
    """read_basin_ids_file without echoing a bad line (it could be a held-out id)."""
    try:
        return read_basin_ids_file(path)
    except PackageBuilderError:
        raise StitchError(f"{what} is malformed (bad line not shown): {path}") from None


def run_stitch(inputs: StitchInputs, plan: StitchPlan, output_root: Path, *,
               provenance: dict | None = None, log=print, gap_module=None) -> dict:
    output_root = Path(output_root)
    staging = output_root.with_name(output_root.name + ".incomplete")
    if output_root.exists():
        raise StitchError(f"output folder already exists, refusing to overwrite: {output_root}")
    if staging.exists():
        raise StitchError(f"a previous incomplete run is in the way, remove it by hand first: {staging}")
    if not output_root.parent.is_dir():
        raise StitchError(f"output parent folder does not exist: {output_root.parent}")

    basin_ids = _read_ids(inputs.basin_ids_file, "basin ids file")
    if len(set(basin_ids)) != len(basin_ids):
        raise StitchError("basin ids file has duplicate ids")
    holdout = frozenset(_read_ids(inputs.holdout_ids_file, "held-out ids file"))
    label = Labeler(basin_ids, holdout)
    no_data_path = inputs.wy2026_target_root / NO_WY2026_LIST_NAME
    if not no_data_path.is_file():
        raise StitchError(f"WY2026 no-data list not found: {no_data_path}")
    no_wy2026 = frozenset(_read_ids(no_data_path, "WY2026 no-data list"))
    # The list covers the whole WY2026 station set, so ids outside the basin
    # list are allowed (counted). An id that matches a basin only after
    # leading zeros are dropped/added is a format slip and fails.
    basin_set = set(basin_ids)
    not_in_list = no_wy2026 - basin_set
    by_stripped = {b.lstrip("0"): b for b in basin_ids}
    near = [i for i in not_in_list if i.lstrip("0") in by_stripped]
    if near:
        # Only a count: such an id could be a held-out id.
        raise StitchError(
            f"WY2026 no-data list has {len(near)} id(s) that match a basin id only up to leading zeros"
        )
    n_listed_in_basins = len(no_wy2026 & basin_set)

    inventory = build_gap_inventory(
        inputs.v002_gap_inventory_csv, inputs.forcing_month_manifests_dir, plan, gap_module=gap_module
    )
    gap_hours = gap_hours_by_product(inventory)
    if plan.expected_gap_hours is not None:
        got = {p: len(v) for p, v in gap_hours.items()}
        if got != plan.expected_gap_hours:
            raise StitchError(
                f"combined gap inventory has {got} gap hours, the policy pins {plan.expected_gap_hours}"
            )

    forcing_out = staging / "forcing" / "time_series"
    target_out = staging / "targets" / "time_series"
    forcing_out.mkdir(parents=True)
    target_out.mkdir(parents=True)
    inventory.to_csv(staging / GAP_CSV_NAME, index=False, lineterminator="\n")

    neg_rows, check_rows, in_rows, out_rows = [], [], [], []
    check_keys = None
    n_absent = n_neg_total = n_basins_with_neg = 0
    for i, basin_id in enumerate(basin_ids, start=1):
        try:
            counts = _stitch_one_basin(basin_id, label(basin_id), inputs, plan, gap_hours,
                                       no_wy2026, forcing_out, target_out, staging)
        except Exception as exc:  # noqa: BLE001 -- re-raised; only the wording changes
            if basin_id not in holdout:
                raise
            # Paths and library messages can contain the basin id: scrub it and
            # drop the original traceback (it would print the path again).
            text = f"{type(exc).__name__}: {exc}".replace(basin_id, "<held-out id>")
            if label(basin_id) not in text:
                text = f"{label(basin_id)}: {text}"
            raise StitchError(text) from None
        listed, n_neg, checks, ins, outs = counts
        n_absent += int(listed)
        n_neg_total += n_neg
        n_basins_with_neg += int(n_neg > 0)
        neg_rows.append([basin_id, "absent" if listed else "present", n_neg])
        if check_keys is None:
            check_keys = list(checks)
        check_rows.append([basin_id] + [checks[k] for k in check_keys])
        in_rows.extend(ins)
        out_rows.extend(outs)
        if i % 250 == 0:
            log(f"  stitched {i}/{len(basin_ids)} basins")

    if n_absent != n_listed_in_basins:
        raise StitchError(
            f"{n_absent} basins without a WY2026 series, but {n_listed_in_basins} listed ids are basins"
        )
    _write_csv(staging / "wy2026_target_negative_counts.csv",
               ["basin_id", "wy2026_series", "n_negative_set_missing"], neg_rows)
    _write_csv(staging / "forcing_checks.csv", ["basin_id"] + (check_keys or []), check_rows)
    _write_csv(staging / "input_checksums.csv", ["basin_id", "role", "path", "sha256"], in_rows)
    _write_csv(staging / "output_checksums.csv", ["basin_id", "role", "relative_path", "sha256"], out_rows)

    mismatch_v001 = {
        p: sum(1 for r in check_rows if r[1 + check_keys.index(f"{p}_mismatch_hours_v001_part")] > 0)
        for p in GAP_FLAG_COLUMN
    } if check_keys else {}
    overlap_differ = (
        sum(1 for r in check_rows if r[1 + check_keys.index("overlap_rows_differing")] != 0)
        if check_keys else 0
    )
    summary = {
        "n_basins": len(basin_ids),
        "n_held_out_basins_in_list": len(holdout & set(basin_ids)),
        "n_basins_without_wy2026_series": n_absent,
        "n_no_data_list_ids": len(no_wy2026),
        "n_no_data_list_ids_not_in_basin_list": len(not_in_list),
        "n_basins_with_wy2026_negatives": n_basins_with_neg,
        "n_wy2026_negative_values_set_missing": n_neg_total,
        "gap_inventory_rows": int(len(inventory)),
        "gap_manifest_rows_outside_wy2026_part_dropped": inventory.attrs.get(
            "manifest_rows_outside_wy2026_part_dropped", 0),
        "gap_hours_by_product": {p: len(v) for p, v in gap_hours.items()},
        "basins_with_v001_part_gap_flag_mismatch": mismatch_v001,
        "basins_with_oct_dec_2025_forcing_overlap_difference": overlap_differ,
    }
    top_files = [
        GAP_CSV_NAME, "wy2026_target_negative_counts.csv", "forcing_checks.csv",
        "input_checksums.csv", "output_checksums.csv",
    ]
    manifest = {
        "artifact": "stage1_v003_inputs",
        "script": "scripts/stitch_v003_sources.py",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "period": {
            "start": plan.expected_index[0].isoformat(),
            "end": plan.expected_index[-1].isoformat(),
            "rows": int(len(plan.expected_index)),
            "v001_sources_until": plan.cutoff.isoformat(),
            "wy2026_sources_from": plan.wy2026_from.isoformat(),
        },
        "inputs": {
            "basin_ids_file": {"path": str(inputs.basin_ids_file), "sha256": sha256_of(inputs.basin_ids_file)},
            "holdout_ids_file": {"path": str(inputs.holdout_ids_file), "sha256": sha256_of(inputs.holdout_ids_file)},
            "no_wy2026_list": {"path": str(no_data_path), "sha256": sha256_of(no_data_path)},
            "v002_gap_inventory_csv": {
                "path": str(inputs.v002_gap_inventory_csv), "sha256": sha256_of(inputs.v002_gap_inventory_csv),
            },
            "v001_forcing_root": str(inputs.v001_forcing_root),
            "wy2026_forcing_root": str(inputs.wy2026_forcing_root),
            "forcing_month_manifests_dir": str(inputs.forcing_month_manifests_dir),
            "v001_target_root": str(inputs.v001_target_root),
            "wy2026_target_root": str(inputs.wy2026_target_root),
        },
        "outputs": {name: sha256_of(staging / name) for name in top_files},
        "summary": summary,
        "provenance": provenance or {},
    }
    (staging / "stitch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if output_root.exists():
        raise StitchError(f"output folder appeared during the run, refusing to overwrite: {output_root}")
    os.rename(staging, output_root)
    return manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--policy-yaml", required=True, type=Path)
    p.add_argument("--basin-ids-file", required=True, type=Path)
    p.add_argument("--holdout-ids-file", required=True, type=Path)
    p.add_argument("--v001-forcing-root", required=True, type=Path)
    p.add_argument("--wy2026-forcing-root", required=True, type=Path)
    p.add_argument("--forcing-month-manifests-dir", required=True, type=Path)
    p.add_argument("--v001-target-root", required=True, type=Path)
    p.add_argument("--wy2026-target-root", required=True, type=Path)
    p.add_argument("--v002-gap-inventory-csv", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    policy = load_stage1_baseline_policy(args.policy_yaml)
    plan = plan_from_policy(policy)
    inputs = StitchInputs(
        basin_ids_file=args.basin_ids_file,
        holdout_ids_file=args.holdout_ids_file,
        v001_forcing_root=args.v001_forcing_root,
        wy2026_forcing_root=args.wy2026_forcing_root,
        forcing_month_manifests_dir=args.forcing_month_manifests_dir,
        v001_target_root=args.v001_target_root,
        wy2026_target_root=args.wy2026_target_root,
        v002_gap_inventory_csv=args.v002_gap_inventory_csv,
    )
    script = Path(__file__).resolve()
    provenance = {
        "policy_yaml": str(args.policy_yaml),
        "policy_sha256": sha256_of(args.policy_yaml),
        "policy_name": policy["policy_name"],
        "policy_version": policy["policy_version"],
        "script_sha256": sha256_of(script),
        "git_commit": _git_commit(),
        "git_uncommitted_changes_in_script_or_policy": _git_dirty_paths([script, args.policy_yaml]),
        "argv": list(sys.argv),
    }
    try:
        manifest = run_stitch(inputs, plan, args.output_root, provenance=provenance)
    except StitchError as exc:
        print(f"STITCH FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], indent=2))
    print(f"wrote {args.output_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
