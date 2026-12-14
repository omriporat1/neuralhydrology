"""Tests for scripts/stitch_v003_sources.py on small synthetic fixtures.

The synthetic period is 2025-12-30T00 .. 2026-01-02T23 (96 hours) with the
v001/WY2026 boundary at 2025-12-31T23 / 2026-01-01T00, the same boundary the
v003 policy pins. One end-to-end test runs the command line with the real
v003 policy file. All flow values here are made up.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "stitch_v003_sources", REPO_ROOT / "scripts" / "stitch_v003_sources.py"
)
st = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = st  # dataclasses resolve annotations through sys.modules
_SPEC.loader.exec_module(st)

from src.baseline.policy import load_stage1_baseline_policy  # noqa: E402

DEV_A, DEV_B, SEALED, NODATA = "90000001", "90000002", "90000003", "90000004"
BASINS = [DEV_A, DEV_B, SEALED, NODATA]
START = pd.Timestamp("2025-12-30T00:00:00")
CUTOFF = pd.Timestamp("2025-12-31T23:00:00")
FROM = pd.Timestamp("2026-01-01T00:00:00")
END = pd.Timestamp("2026-01-02T23:00:00")
INDEX = pd.date_range(START, END, freq="h")
PLAN = st.StitchPlan(expected_index=INDEX, cutoff=CUTOFF, wy2026_from=FROM)

MRMS_GAP_OLD = pd.Timestamp("2025-12-30T05:00:00")
MRMS_GAP_NEW = pd.Timestamp("2026-01-01T07:00:00")
RTMA_GAP_NEW = pd.Timestamp("2026-01-02T03:00:00")

FORCING_COLS = [
    "mrms_qpe_1h_mm", "mrms_qpe_1h_mm_gap", "rtma_2t_K", "rtma_gap",
]


def _z(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _forcing(index: pd.DatetimeIndex, seed: int, mrms_gaps=(), rtma_gaps=()) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(index)
    df = pd.DataFrame(
        {
            "mrms_qpe_1h_mm": rng.random(n).astype(np.float32),
            "mrms_qpe_1h_mm_gap": np.zeros(n, dtype=bool),
            "rtma_2t_K": (270 + rng.random(n)).astype(np.float32),
            "rtma_gap": np.zeros(n, dtype=bool),
        },
        index=pd.DatetimeIndex(index, name="valid_time_utc").tz_localize("UTC").as_unit("us"),
    )
    naive = index
    for t in mrms_gaps:
        if t in naive:
            df.loc[df.index[naive.get_loc(t)], "mrms_qpe_1h_mm_gap"] = True
            df.loc[df.index[naive.get_loc(t)], "mrms_qpe_1h_mm"] = np.nan
    for t in rtma_gaps:
        if t in naive:
            df.loc[df.index[naive.get_loc(t)], "rtma_gap"] = True
    return df


def _v001_target(path: Path, basin: str, index: pd.DatetimeIndex, values: np.ndarray, units="m3 s-1"):
    ds = xr.Dataset({"qobs_m3s": (["date"], values.astype(np.float32))}, coords={"date": index.values})
    ds["qobs_m3s"].attrs = {"units": units, "STAID": basin}
    ds.to_netcdf(path, encoding={
        "qobs_m3s": {"dtype": "float32", "_FillValue": -9999.0},
        "date": {"units": "hours since 2020-10-14", "calendar": "proleptic_gregorian", "dtype": "float64"},
    })


def _wy2026_target(path: Path, index: pd.DatetimeIndex, values: np.ndarray, units="m3 s-1"):
    ds = xr.Dataset({"streamflow": (["time"], values.astype(np.float32))}, coords={"time": index.values})
    ds["streamflow"].attrs = {"units": units}
    ds.to_netcdf(path, encoding={"time": {"units": "hours since 2025-10-01 00:00:00", "dtype": "int64"}})


class Fixture:
    """Writes a complete synthetic input tree; individual tests then break one piece."""

    def __init__(self, root: Path, index=INDEX, cutoff=CUTOFF, wy_first=START,
                 gap_months=("2026-01",), v002_rows=None, new_gap_rows=None,
                 mrms_gaps=(MRMS_GAP_OLD, MRMS_GAP_NEW), rtma_gaps=(RTMA_GAP_NEW,)):
        self.root = root
        self.index = index
        self.cutoff = cutoff
        self.v001_index = index[index <= cutoff]
        # The curated WY2026 forcing starts before the cutoff (overlap) and runs to the end.
        self.wy_index = index[index >= wy_first]
        self.f1 = root / "f1"
        self.f2 = root / "f2"
        self.t1 = root / "t1"
        self.t2 = root / "t2"
        self.man = root / "manifests"
        for d in (self.f1 / "time_series", self.f2 / "time_series", self.t1 / "time_series",
                  self.t2 / "canonical_merged", self.man):
            d.mkdir(parents=True)
        self.basins_file = root / "basins.txt"
        self.basins_file.write_text("\n".join(BASINS) + "\n", encoding="utf-8")
        self.holdout_file = root / "holdout.txt"
        self.holdout_file.write_text(SEALED + "\n", encoding="utf-8")
        (self.t2 / st.NO_WY2026_LIST_NAME).write_text(NODATA + "\n", encoding="utf-8")

        self.v002_csv = root / "v002_gaps.csv"
        v002_rows = v002_rows if v002_rows is not None else [
            ["2025-12", st.MRMS_PRODUCT, _z(MRMS_GAP_OLD), "not_in_s3"],
        ]
        with open(self.v002_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(st.GAP_COLUMNS)
            w.writerows(v002_rows)
        for m in gap_months:
            (self.man / f"{m}_manifest.json").write_text("{}", encoding="utf-8")
        new_gap_rows = new_gap_rows if new_gap_rows is not None else {
            "2026-01": [[st.MRMS_PRODUCT, _z(MRMS_GAP_NEW), "not_in_s3"],
                        [st.RTMA_PRODUCT, _z(RTMA_GAP_NEW), "not_in_s3"]],
        }
        for m, rows in new_gap_rows.items():
            with open(self.man / f"{m}_missing_files.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh, lineterminator="\n")
                w.writerow(["product", "valid_time_utc", "reason"])
                w.writerows(rows)

        self.mrms_gaps = [t for t in mrms_gaps if t in index]
        self.rtma_gaps = [t for t in rtma_gaps if t in index]
        self.flow_old, self.flow_new = {}, {}
        for i, b in enumerate(BASINS):
            self.write_basin(b, seed=i)

    def write_basin(self, b: str, seed: int):
        _forcing(self.v001_index, seed, self.mrms_gaps, self.rtma_gaps).to_parquet(
            self.f1 / "time_series" / f"{b}.parquet")
        wy = _forcing(self.wy_index, seed + 100, self.mrms_gaps, self.rtma_gaps)
        # Overlap rows equal the v001 rows except for basin DEV_B (one differing row).
        v1 = pd.read_parquet(self.f1 / "time_series" / f"{b}.parquet")
        common = wy.index.intersection(v1.index)
        wy.loc[common] = v1.loc[common]
        if b == DEV_B and len(common):
            wy.loc[common[0], "rtma_2t_K"] = np.float32(999.0)
        wy.to_parquet(self.f2 / "time_series" / f"{b}.parquet")

        rng = np.random.default_rng(seed + 7)
        old = rng.random(len(self.v001_index)).astype(np.float32)
        old[::5] = np.nan
        self.flow_old[b] = old
        _v001_target(self.t1 / "time_series" / f"{b}.nc", b, self.v001_index, old)
        if b != NODATA:
            wy_t_index = self.index[self.index >= self.index[0]]
            new = rng.random(len(wy_t_index)).astype(np.float32)
            new[-3] = np.nan
            if b in (DEV_A, SEALED):
                new[-1] = -0.5
                new[-2] = -1.0
            self.flow_new[b] = (wy_t_index, new)
            _wy2026_target(self.t2 / "canonical_merged" / f"{b}_hourly.nc", wy_t_index, new)

    def inputs(self) -> "st.StitchInputs":
        return st.StitchInputs(
            basin_ids_file=self.basins_file,
            holdout_ids_file=self.holdout_file,
            v001_forcing_root=self.f1,
            wy2026_forcing_root=self.f2,
            forcing_month_manifests_dir=self.man,
            v001_target_root=self.t1,
            wy2026_target_root=self.t2,
            v002_gap_inventory_csv=self.v002_csv,
        )


@pytest.fixture
def fx(tmp_path):
    return Fixture(tmp_path / "in")


def _run(fx, out: Path, plan=PLAN):
    lines = []
    manifest = st.run_stitch(fx.inputs(), plan, out, log=lines.append)
    return manifest, lines


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def test_plan_requires_adjacent_boundary_hours():
    with pytest.raises(st.StitchError, match="one hour after"):
        st.StitchPlan(INDEX, CUTOFF, FROM + pd.Timedelta(hours=1))
    with pytest.raises(st.StitchError, match="one hour after"):
        st.StitchPlan(INDEX, CUTOFF, CUTOFF)


def test_plan_from_real_v003_policy():
    policy = load_stage1_baseline_policy(REPO_ROOT / "config" / "stage1_scientific_baseline_v003.yaml")
    plan = st.plan_from_policy(policy)
    assert len(plan.expected_index) == 52272
    assert plan.cutoff == pd.Timestamp("2025-12-31T23:00:00")
    assert plan.wy2026_from == pd.Timestamp("2026-01-01T00:00:00")
    assert len(plan.v001_index) == 45720 and len(plan.wy2026_index) == 6552


def test_plan_rejects_v001_policy():
    policy = load_stage1_baseline_policy(REPO_ROOT / "config" / "stage1_scientific_baseline_v001.yaml")
    with pytest.raises(st.StitchError, match="v003 policy"):
        st.plan_from_policy(policy)


# ---------------------------------------------------------------------------
# Join at the boundary hour
# ---------------------------------------------------------------------------

def test_forcing_join_at_boundary_no_duplicate_or_missing_hour(fx, tmp_path):
    out = tmp_path / "out"
    _run(fx, out)
    for b in BASINS:
        got = pd.read_parquet(out / "forcing" / "time_series" / f"{b}.parquet")
        naive = got.index.tz_convert("UTC").tz_localize(None)
        assert naive.equals(INDEX)
        assert got.index.is_unique
        assert str(got.index.dtype) == "datetime64[us, UTC]" and got.index.name == "valid_time_utc"
        v1 = pd.read_parquet(fx.f1 / "time_series" / f"{b}.parquet")
        v2 = pd.read_parquet(fx.f2 / "time_series" / f"{b}.parquet")
        pd.testing.assert_frame_equal(got.loc[naive <= CUTOFF], v1)
        pd.testing.assert_frame_equal(got.loc[naive >= FROM], v2.loc[v2.index >= pd.Timestamp(FROM, tz="UTC")])
        assert list(got.columns) == FORCING_COLS
        assert dict(got.dtypes) == dict(v1.dtypes)


def test_target_join_keeps_v001_bits_and_sets_wy2026_negatives_missing(fx, tmp_path):
    out = tmp_path / "out"
    _run(fx, out)
    for b in BASINS:
        p = out / "targets" / "time_series" / f"{b}.nc"
        with xr.open_dataset(p) as ds:
            assert pd.DatetimeIndex(ds["date"].values).equals(INDEX)
            vals = ds["qobs_m3s"].values
            assert vals.dtype == np.float32
            assert ds["qobs_m3s"].attrs["units"] == "m3 s-1"
            assert ds["qobs_m3s"].encoding["_FillValue"] == np.float32(-9999.0)
            assert ds["date"].encoding["units"] == "hours since 2020-10-14"
        old = vals[: len(fx.v001_index)]
        # bit-identical, including the missing positions
        np.testing.assert_array_equal(np.isnan(old), np.isnan(fx.flow_old[b]))
        assert np.array_equal(old[~np.isnan(old)].view(np.uint32),
                              fx.flow_old[b][~np.isnan(fx.flow_old[b])].view(np.uint32))
        new = vals[len(fx.v001_index):]
        assert len(new) == len(INDEX[INDEX >= FROM])
        if b == NODATA:
            assert np.isnan(new).all()
        else:
            src_idx, src = fx.flow_new[b]
            expect = src[src_idx >= FROM].copy()
            expect[expect < 0] = np.nan
            np.testing.assert_array_equal(new, expect)
            assert not (new < 0).any()


def test_negative_counts_and_missing_basin_csv(fx, tmp_path):
    out = tmp_path / "out"
    manifest, _ = _run(fx, out)
    rows = list(csv.DictReader(open(out / "wy2026_target_negative_counts.csv", encoding="utf-8")))
    by = {r["basin_id"]: r for r in rows}
    assert [r["basin_id"] for r in rows] == BASINS
    assert by[DEV_A]["n_negative_set_missing"] == "2" and by[SEALED]["n_negative_set_missing"] == "2"
    assert by[DEV_B]["n_negative_set_missing"] == "0"
    assert by[NODATA]["wy2026_series"] == "absent" and by[DEV_A]["wy2026_series"] == "present"
    s = manifest["summary"]
    assert s["n_basins"] == 4 and s["n_basins_without_wy2026_series"] == 1
    assert s["n_wy2026_negative_values_set_missing"] == 4 and s["n_basins_with_wy2026_negatives"] == 2
    with xr.open_dataset(out / "targets" / "time_series" / f"{NODATA}.nc") as ds:
        assert ds.attrs["wy2026_series_present"] == "false"
        assert int(ds.attrs["n_neg_cleaned_wy2026_part"]) == 0


def test_missing_wy2026_target_not_listed_fails(fx, tmp_path):
    (fx.t2 / "canonical_merged" / f"{DEV_B}_hourly.nc").unlink()
    with pytest.raises(st.StitchError, match="missing and not listed"):
        _run(fx, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_listed_basin_with_valued_wy2026_file_fails(fx, tmp_path):
    (fx.t2 / st.NO_WY2026_LIST_NAME).write_text(f"{NODATA}\n{DEV_A}\n", encoding="utf-8")
    with pytest.raises(st.StitchError, match="holds non-missing values"):
        _run(fx, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_listed_basin_with_one_value_outside_taken_hours_fails(fx, tmp_path):
    # A single non-missing cell before 2026-01-01 still contradicts the list.
    wy_idx = fx.index[fx.index >= fx.index[0]]
    vals = np.full(len(wy_idx), np.nan, dtype=np.float32)
    vals[0] = 1.0
    _wy2026_target(fx.t2 / "canonical_merged" / f"{NODATA}_hourly.nc", wy_idx, vals)
    with pytest.raises(st.StitchError, match="holds non-missing values"):
        _run(fx, tmp_path / "out")


def test_listed_basin_with_all_missing_wy2026_file_is_absent(fx, tmp_path):
    # The real WY2026 fetch writes an all-missing file for every listed station.
    wy_idx = fx.index[fx.index >= fx.index[0]]
    empty = fx.t2 / "canonical_merged" / f"{NODATA}_hourly.nc"
    _wy2026_target(empty, wy_idx, np.full(len(wy_idx), np.nan, dtype=np.float32))
    out = tmp_path / "out"
    manifest, _ = _run(fx, out)
    s = manifest["summary"]
    assert s["n_basins_without_wy2026_series"] == 1
    rows = {r["basin_id"]: r for r in csv.DictReader(open(out / "wy2026_target_negative_counts.csv",
                                                          encoding="utf-8"))}
    assert rows[NODATA]["wy2026_series"] == "absent" and rows[NODATA]["n_negative_set_missing"] == "0"
    with xr.open_dataset(out / "targets" / "time_series" / f"{NODATA}.nc") as ds:
        assert ds.attrs["wy2026_series_present"] == "false"
        vals = ds["qobs_m3s"].values
    assert np.isnan(vals[len(fx.v001_index):]).all()
    ins = list(csv.DictReader(open(out / "input_checksums.csv", encoding="utf-8")))
    assert any(r["basin_id"] == NODATA and r["role"] == "wy2026_target" for r in ins)


def test_listed_basin_all_missing_file_wrong_grid_fails(fx, tmp_path):
    wy_idx = fx.index[fx.index >= fx.index[0]][:-1]
    _wy2026_target(fx.t2 / "canonical_merged" / f"{NODATA}_hourly.nc", wy_idx,
                   np.full(len(wy_idx), np.nan, dtype=np.float32))
    with pytest.raises(st.StitchError, match="does not cover exactly"):
        _run(fx, tmp_path / "out")


def test_wy2026_units_and_coverage_checked(fx, tmp_path):
    idx, vals = fx.flow_new[DEV_A]
    _wy2026_target(fx.t2 / "canonical_merged" / f"{DEV_A}_hourly.nc", idx, vals, units="ft3 s-1")
    with pytest.raises(st.StitchError, match="units"):
        _run(fx, tmp_path / "out")
    _wy2026_target(fx.t2 / "canonical_merged" / f"{DEV_A}_hourly.nc", idx[:-1], vals[:-1])
    with pytest.raises(st.StitchError, match="does not cover exactly"):
        _run(fx, tmp_path / "out2")


def test_v001_target_must_be_clean_and_cover_v001_part(fx, tmp_path):
    bad = fx.flow_old[DEV_A].copy()
    bad[3] = -2.0
    _v001_target(fx.t1 / "time_series" / f"{DEV_A}.nc", DEV_A, fx.v001_index, bad)
    with pytest.raises(st.StitchError, match="negative"):
        _run(fx, tmp_path / "out")
    _v001_target(fx.t1 / "time_series" / f"{DEV_A}.nc", DEV_A, fx.v001_index[:-1], fx.flow_old[DEV_A][:-1])
    with pytest.raises(st.StitchError, match="does not cover exactly"):
        _run(fx, tmp_path / "out2")


# ---------------------------------------------------------------------------
# Forcing contract
# ---------------------------------------------------------------------------

def test_v001_forcing_missing_hour_fails(fx, tmp_path):
    p = fx.f1 / "time_series" / f"{DEV_A}.parquet"
    df = pd.read_parquet(p)
    df.drop(df.index[10]).to_parquet(p)
    with pytest.raises(st.StitchError, match="v001 forcing does not cover exactly"):
        _run(fx, tmp_path / "out")


def test_wy2026_forcing_duplicate_hour_fails(fx, tmp_path):
    p = fx.f2 / "time_series" / f"{DEV_A}.parquet"
    df = pd.read_parquet(p)
    pd.concat([df.iloc[:60], df.iloc[59:]]).to_parquet(p)
    with pytest.raises(st.StitchError, match="duplicate"):
        _run(fx, tmp_path / "out")


def test_wy2026_forcing_short_fails(fx, tmp_path):
    p = fx.f2 / "time_series" / f"{DEV_A}.parquet"
    df = pd.read_parquet(p)
    df.iloc[:-1].to_parquet(p)
    with pytest.raises(st.StitchError, match="WY2026 forcing does not cover exactly"):
        _run(fx, tmp_path / "out")


def test_forcing_column_or_dtype_mismatch_fails(fx, tmp_path):
    p = fx.f2 / "time_series" / f"{DEV_A}.parquet"
    df = pd.read_parquet(p)
    df.rename(columns={"rtma_2t_K": "rtma_2t"}).to_parquet(p)
    with pytest.raises(st.StitchError, match="columns differ"):
        _run(fx, tmp_path / "out")
    df.astype({"rtma_2t_K": np.float64}).to_parquet(p)
    with pytest.raises(st.StitchError, match="dtypes differ"):
        _run(fx, tmp_path / "out2")


def test_forcing_overlap_difference_recorded_not_fatal(fx, tmp_path):
    out = tmp_path / "out"
    manifest, _ = _run(fx, out)
    rows = {r["basin_id"]: r for r in csv.DictReader(open(out / "forcing_checks.csv", encoding="utf-8"))}
    assert rows[DEV_B]["overlap_rows_differing"] == "1"
    assert rows[DEV_A]["overlap_rows_differing"] == "0"
    assert rows[DEV_A]["overlap_rows_compared"] == str(len(fx.v001_index))
    assert manifest["summary"]["basins_with_oct_dec_2025_forcing_overlap_difference"] == 1


# ---------------------------------------------------------------------------
# Gap inventory
# ---------------------------------------------------------------------------

def test_gap_inventory_combines_v002_and_new_months(fx, tmp_path):
    out = tmp_path / "out"
    manifest, _ = _run(fx, out)
    inv = pd.read_csv(out / st.GAP_CSV_NAME, dtype=str)
    assert list(inv.columns) == st.GAP_COLUMNS
    assert inv.values.tolist() == [
        ["2025-12", st.MRMS_PRODUCT, _z(MRMS_GAP_OLD), "not_in_s3"],
        ["2026-01", st.MRMS_PRODUCT, _z(MRMS_GAP_NEW), "not_in_s3"],
        ["2026-01", st.RTMA_PRODUCT, _z(RTMA_GAP_NEW), "not_in_s3"],
    ]
    assert manifest["summary"]["gap_hours_by_product"] == {st.MRMS_PRODUCT: 2, st.RTMA_PRODUCT: 1}
    rows = {r["basin_id"]: r for r in csv.DictReader(open(out / "forcing_checks.csv", encoding="utf-8"))}
    assert rows[DEV_A][f"{st.MRMS_PRODUCT}_flagged_hours_appended"] == "1"
    assert rows[DEV_A][f"{st.MRMS_PRODUCT}_mismatch_hours_v001_part"] == "0"


def test_gap_flag_mismatch_in_appended_part_fails(tmp_path):
    fx = Fixture(tmp_path / "in", new_gap_rows={"2026-01": [[st.MRMS_PRODUCT, _z(MRMS_GAP_NEW), "not_in_s3"]]})
    with pytest.raises(st.StitchError, match="rtma_gap disagrees with the gap inventory"):
        _run(fx, tmp_path / "out")


def test_gap_flag_mismatch_in_v001_part_recorded_not_fatal(tmp_path):
    fx = Fixture(tmp_path / "in", v002_rows=[])
    out = tmp_path / "out"
    manifest, _ = _run(fx, out)
    rows = {r["basin_id"]: r for r in csv.DictReader(open(out / "forcing_checks.csv", encoding="utf-8"))}
    assert rows[DEV_A][f"{st.MRMS_PRODUCT}_mismatch_hours_v001_part"] == "1"
    assert manifest["summary"]["basins_with_v001_part_gap_flag_mismatch"][st.MRMS_PRODUCT] == 4


def test_missing_month_manifest_fails(tmp_path):
    fx = Fixture(tmp_path / "in", gap_months=())
    with pytest.raises(st.StitchError, match="month manifest"):
        _run(fx, tmp_path / "out")


def test_v002_gap_row_after_cutoff_fails(tmp_path):
    fx = Fixture(tmp_path / "in", v002_rows=[["2026-01", st.MRMS_PRODUCT, _z(MRMS_GAP_NEW), "not_in_s3"]])
    with pytest.raises(st.StitchError, match="outside the v001 part"):
        _run(fx, tmp_path / "out")


# ---------------------------------------------------------------------------
# Held-out basins
# ---------------------------------------------------------------------------

def test_held_out_basin_treated_identically(fx, tmp_path):
    out = tmp_path / "out"
    manifest, lines = _run(fx, out)
    assert (out / "forcing" / "time_series" / f"{SEALED}.parquet").is_file()
    assert (out / "targets" / "time_series" / f"{SEALED}.nc").is_file()
    assert manifest["summary"]["n_held_out_basins_in_list"] == 1
    assert SEALED not in json.dumps(manifest["summary"])
    assert all(SEALED not in line for line in lines)


@pytest.mark.parametrize(
    "breakage", ["target_missing", "forcing_missing", "forcing_short", "forcing_corrupt", "v001_target_missing"])
def test_held_out_basin_id_never_in_error_messages(fx, tmp_path, breakage):
    if breakage == "target_missing":
        (fx.t2 / "canonical_merged" / f"{SEALED}_hourly.nc").unlink()
    elif breakage == "forcing_missing":
        (fx.f2 / "time_series" / f"{SEALED}.parquet").unlink()
    elif breakage == "forcing_short":
        p = fx.f1 / "time_series" / f"{SEALED}.parquet"
        pd.read_parquet(p).iloc[1:].to_parquet(p)
    elif breakage == "forcing_corrupt":  # a library error whose text names the file
        (fx.f1 / "time_series" / f"{SEALED}.parquet").write_bytes(b"not a parquet file")
    else:
        (fx.t1 / "time_series" / f"{SEALED}.nc").unlink()
    with pytest.raises(st.StitchError) as err:
        _run(fx, tmp_path / "out")
    assert SEALED not in str(err.value)
    assert "held-out basin at position 3" in str(err.value)
    assert err.value.__cause__ is None and err.value.__suppress_context__


def test_regular_basin_errors_keep_their_id(fx, tmp_path):
    (fx.f2 / "time_series" / f"{DEV_B}.parquet").unlink()
    with pytest.raises(st.StitchError, match=f"basin {DEV_B}: WY2026 forcing file not found"):
        _run(fx, tmp_path / "out")


def test_labeler_names_regular_basins():
    lab = st.Labeler(BASINS, frozenset({SEALED}))
    assert lab(DEV_A) == f"basin {DEV_A}"
    assert SEALED not in lab(SEALED)


# ---------------------------------------------------------------------------
# Output folder safety and manifest
# ---------------------------------------------------------------------------

def test_refuses_existing_output_or_staging(fx, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(st.StitchError, match="already exists"):
        _run(fx, out)
    out2 = tmp_path / "out2"
    (tmp_path / "out2.incomplete").mkdir()
    with pytest.raises(st.StitchError, match="incomplete"):
        _run(fx, out2)
    assert not out2.exists()


def test_failed_run_leaves_only_staging_folder(fx, tmp_path):
    (fx.t2 / "canonical_merged" / f"{DEV_B}_hourly.nc").unlink()
    out = tmp_path / "out"
    with pytest.raises(st.StitchError):
        _run(fx, out)
    assert not out.exists() and (tmp_path / "out.incomplete").is_dir()


def test_manifest_and_checksums_match_files(fx, tmp_path):
    out = tmp_path / "out"
    manifest, _ = _run(fx, out)
    on_disk = json.loads((out / "stitch_manifest.json").read_text(encoding="utf-8"))
    assert on_disk["summary"] == manifest["summary"]
    for name, digest in on_disk["outputs"].items():
        assert _sha(out / name) == digest
    out_rows = list(csv.DictReader(open(out / "output_checksums.csv", encoding="utf-8")))
    assert len(out_rows) == 2 * len(BASINS)
    for r in out_rows:
        assert _sha(out / r["relative_path"]) == r["sha256"]
    in_rows = list(csv.DictReader(open(out / "input_checksums.csv", encoding="utf-8")))
    assert len(in_rows) == 4 * len(BASINS) - 1  # no WY2026 target file for NODATA
    for r in in_rows:
        assert _sha(Path(r["path"])) == r["sha256"]
    assert on_disk["inputs"]["holdout_ids_file"]["sha256"] == _sha(fx.holdout_file)
    assert on_disk["period"]["rows"] == len(INDEX)


# ---------------------------------------------------------------------------
# Command line, real v003 policy
# ---------------------------------------------------------------------------

REAL_MRMS_GAPS = list(pd.date_range("2021-03-01T00:00:00", periods=136, freq="7h"))
REAL_RTMA_GAPS_OLD = [pd.Timestamp("2022-05-05T05:00:00"), pd.Timestamp("2023-06-06T06:00:00")]
REAL_RTMA_GAP_NEW = pd.Timestamp("2026-09-23T19:00:00")


def _real_period_fixture(root: Path, plan, new_rtma=(REAL_RTMA_GAP_NEW,)):
    def month(t):
        return t.strftime("%Y-%m")
    v002 = [[month(t), st.MRMS_PRODUCT, _z(t), "not_in_s3"] for t in REAL_MRMS_GAPS]
    v002 += [[month(t), st.RTMA_PRODUCT, _z(t), "not_in_s3"] for t in REAL_RTMA_GAPS_OLD]
    return Fixture(
        root, index=plan.expected_index, cutoff=plan.cutoff,
        wy_first=pd.Timestamp("2025-10-01T00:00:00"),
        gap_months=[f"2026-{m:02d}" for m in range(1, 10)],
        v002_rows=v002,
        new_gap_rows={"2026-09": [[st.RTMA_PRODUCT, _z(t), "not_in_s3"] for t in new_rtma]},
        mrms_gaps=REAL_MRMS_GAPS, rtma_gaps=REAL_RTMA_GAPS_OLD + [REAL_RTMA_GAP_NEW],
    )


def test_gap_count_must_match_policy(tmp_path):
    policy_yaml = REPO_ROOT / "config" / "stage1_scientific_baseline_v003.yaml"
    plan = st.plan_from_policy(load_stage1_baseline_policy(policy_yaml))
    assert plan.expected_gap_hours == {st.MRMS_PRODUCT: 136, st.RTMA_PRODUCT: 3}
    fx = Fixture(tmp_path / "in")
    small = st.StitchPlan(INDEX, CUTOFF, FROM, expected_gap_hours={st.MRMS_PRODUCT: 2, st.RTMA_PRODUCT: 2})
    with pytest.raises(st.StitchError, match="policy pins"):
        _run(fx, tmp_path / "out", plan=small)
    ok = st.StitchPlan(INDEX, CUTOFF, FROM, expected_gap_hours={st.MRMS_PRODUCT: 2, st.RTMA_PRODUCT: 1})
    _run(fx, tmp_path / "out2", plan=ok)


def test_cli_end_to_end_with_real_v003_policy(tmp_path, capsys):
    policy_yaml = REPO_ROOT / "config" / "stage1_scientific_baseline_v003.yaml"
    plan = st.plan_from_policy(load_stage1_baseline_policy(policy_yaml))
    fx = _real_period_fixture(tmp_path / "in", plan)
    out = tmp_path / "out"
    rc = st.main([
        "--policy-yaml", str(policy_yaml),
        "--basin-ids-file", str(fx.basins_file),
        "--holdout-ids-file", str(fx.holdout_file),
        "--v001-forcing-root", str(fx.f1),
        "--wy2026-forcing-root", str(fx.f2),
        "--forcing-month-manifests-dir", str(fx.man),
        "--v001-target-root", str(fx.t1),
        "--wy2026-target-root", str(fx.t2),
        "--v002-gap-inventory-csv", str(fx.v002_csv),
        "--output-root", str(out),
    ])
    printed = capsys.readouterr()
    assert rc == 0
    assert SEALED not in printed.out and SEALED not in printed.err
    manifest = json.loads((out / "stitch_manifest.json").read_text(encoding="utf-8"))
    assert manifest["period"]["rows"] == 52272
    assert manifest["provenance"]["policy_name"] == "stage1_scientific_baseline_v003"
    assert manifest["provenance"]["policy_sha256"] == _sha(policy_yaml)
    got = pd.read_parquet(out / "forcing" / "time_series" / f"{DEV_A}.parquet")
    assert got.index.tz_convert("UTC").tz_localize(None).equals(plan.expected_index)
    with xr.open_dataset(out / "targets" / "time_series" / f"{NODATA}.nc") as ds:
        assert ds.sizes["date"] == 52272
        assert np.isnan(ds["qobs_m3s"].values[45720:]).all()
    rows = {r["basin_id"]: r for r in csv.DictReader(open(out / "forcing_checks.csv", encoding="utf-8"))}
    assert rows[DEV_A]["overlap_rows_compared"] == str(92 * 24)  # Oct-Dec 2025
    assert manifest["summary"]["gap_hours_by_product"] == {st.MRMS_PRODUCT: 136, st.RTMA_PRODUCT: 3}
    inv = pd.read_csv(out / st.GAP_CSV_NAME, dtype=str)
    assert inv.iloc[-1].tolist() == ["2026-09", st.RTMA_PRODUCT, "2026-09-23T19:00:00Z", "not_in_s3"]


def test_cli_failure_returns_nonzero_without_held_out_id(tmp_path, capsys):
    policy_yaml = REPO_ROOT / "config" / "stage1_scientific_baseline_v003.yaml"
    # The held-out basin (listed first) has one v001 forcing hour missing.
    policy_plan = st.plan_from_policy(load_stage1_baseline_policy(policy_yaml))
    fx = _real_period_fixture(tmp_path / "in", policy_plan)
    p = fx.f1 / "time_series" / f"{SEALED}.parquet"
    pd.read_parquet(p).iloc[:-1].to_parquet(p)
    (fx.basins_file).write_text(f"{SEALED}\n{DEV_A}\n", encoding="utf-8")
    rc = st.main([
        "--policy-yaml", str(policy_yaml),
        "--basin-ids-file", str(fx.basins_file),
        "--holdout-ids-file", str(fx.holdout_file),
        "--v001-forcing-root", str(fx.f1),
        "--wy2026-forcing-root", str(fx.f2),
        "--forcing-month-manifests-dir", str(fx.man),
        "--v001-target-root", str(fx.t1),
        "--wy2026-target-root", str(fx.t2),
        "--v002-gap-inventory-csv", str(fx.v002_csv),
        "--output-root", str(tmp_path / "out"),
    ])
    printed = capsys.readouterr()
    assert rc == 2
    assert "STITCH FAILED" in printed.err
    assert SEALED not in printed.out and SEALED not in printed.err


# ---------------------------------------------------------------------------
# Review follow-ups (2026-12-14)
# ---------------------------------------------------------------------------

def _rewrite_wy2026(fx, b, pos, value):
    idx, vals = fx.flow_new[b]
    vals = vals.copy()
    vals[pos] = value
    p = fx.t2 / "canonical_merged" / f"{b}_hourly.nc"
    p.unlink()
    _wy2026_target(p, idx, vals)
    fx.flow_new[b] = (idx, vals)


def test_wy2026_minus_inf_set_missing_and_counted_like_v001_rule(fx, tmp_path):
    _rewrite_wy2026(fx, DEV_B, -1, -np.inf)
    out = tmp_path / "out"
    _run(fx, out)
    with xr.open_dataset(out / "targets" / "time_series" / f"{DEV_B}.nc") as ds:
        vals = ds["qobs_m3s"].values
    assert np.isnan(vals[-1]) and np.isfinite(vals[~np.isnan(vals)]).all()
    rows = {r["basin_id"]: r for r in csv.DictReader(open(out / "wy2026_target_negative_counts.csv",
                                                          encoding="utf-8"))}
    assert rows[DEV_B]["n_negative_set_missing"] == "1"


def test_wy2026_plus_inf_fails(fx, tmp_path):
    _rewrite_wy2026(fx, DEV_B, -1, np.inf)
    with pytest.raises(st.StitchError, match=r"\+inf"):
        _run(fx, tmp_path / "out")


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_v001_target_infinite_fails(fx, tmp_path, bad):
    vals = fx.flow_old[DEV_A].copy()
    vals[1] = bad
    p = fx.t1 / "time_series" / f"{DEV_A}.nc"
    p.unlink()
    _v001_target(p, DEV_A, fx.v001_index, vals)
    with pytest.raises(st.StitchError, match="negative or infinite"):
        _run(fx, tmp_path / "out")


@pytest.mark.parametrize("which", ["holdout", "basins", "no_data"])
def test_malformed_id_file_never_prints_the_line(fx, tmp_path, which):
    target = {"holdout": fx.holdout_file, "basins": fx.basins_file,
              "no_data": fx.t2 / st.NO_WY2026_LIST_NAME}[which]
    target.write_text(f" {SEALED}\n", encoding="utf-8")
    with pytest.raises(st.StitchError, match="malformed") as err:
        _run(fx, tmp_path / "out")
    assert SEALED not in str(err.value)
    assert err.value.__cause__ is None and err.value.__suppress_context__


def test_no_data_list_ids_outside_basin_list_are_counted(fx, tmp_path):
    (fx.t2 / st.NO_WY2026_LIST_NAME).write_text(f"{NODATA}\n99999999\n", encoding="utf-8")
    manifest, lines = _run(fx, tmp_path / "out")
    s = manifest["summary"]
    assert s["n_no_data_list_ids"] == 2 and s["n_no_data_list_ids_not_in_basin_list"] == 1
    assert s["n_basins_without_wy2026_series"] == 1


@pytest.mark.parametrize("variant", ["0" + SEALED, "0" + DEV_A])
def test_no_data_list_leading_zero_slip_fails(fx, tmp_path, variant):
    (fx.t2 / st.NO_WY2026_LIST_NAME).write_text(f"{NODATA}\n{variant}\n", encoding="utf-8")
    with pytest.raises(st.StitchError, match="only up to leading zeros") as err:
        _run(fx, tmp_path / "out")
    assert SEALED not in str(err.value) and variant not in str(err.value)


def test_held_out_basin_on_no_data_list(fx, tmp_path):
    (fx.t2 / "canonical_merged" / f"{SEALED}_hourly.nc").unlink()
    (fx.t2 / st.NO_WY2026_LIST_NAME).write_text(f"{NODATA}\n{SEALED}\n", encoding="utf-8")
    out = tmp_path / "out"
    manifest, lines = _run(fx, out)
    assert manifest["summary"]["n_basins_without_wy2026_series"] == 2
    with xr.open_dataset(out / "targets" / "time_series" / f"{SEALED}.nc") as ds:
        assert np.isnan(ds["qobs_m3s"].values[len(fx.v001_index):]).all()
    assert all(SEALED not in line for line in lines)


def test_v002_inventory_unknown_product_fails(tmp_path):
    fx = Fixture(tmp_path / "in", v002_rows=[["2025-12", "some_other_product", _z(MRMS_GAP_OLD), "x"]])
    with pytest.raises(st.StitchError, match="unknown product.*v002"):
        _run(fx, tmp_path / "out")


def test_v002_inventory_duplicate_rows_fail(tmp_path):
    row = ["2025-12", st.MRMS_PRODUCT, _z(MRMS_GAP_OLD), "not_in_s3"]
    fx = Fixture(tmp_path / "in", v002_rows=[row, row])
    with pytest.raises(st.StitchError, match="duplicate"):
        _run(fx, tmp_path / "out")


def test_manifest_rows_outside_appended_part_are_counted(tmp_path):
    late = pd.Timestamp("2026-01-05T00:00:00")  # after the fixture's END
    fx = Fixture(tmp_path / "in", new_gap_rows={"2026-01": [
        [st.MRMS_PRODUCT, _z(MRMS_GAP_NEW), "not_in_s3"],
        [st.RTMA_PRODUCT, _z(RTMA_GAP_NEW), "not_in_s3"],
        [st.MRMS_PRODUCT, _z(late), "not_in_s3"]]})
    manifest, _ = _run(fx, tmp_path / "out")
    assert manifest["summary"]["gap_manifest_rows_outside_wy2026_part_dropped"] == 1
    assert manifest["summary"]["gap_hours_by_product"] == {st.MRMS_PRODUCT: 2, st.RTMA_PRODUCT: 1}


def test_default_fixture_drops_no_manifest_rows(fx, tmp_path):
    manifest, _ = _run(fx, tmp_path / "out")
    assert manifest["summary"]["gap_manifest_rows_outside_wy2026_part_dropped"] == 0


def test_output_appearing_during_run_is_not_overwritten(fx, tmp_path, monkeypatch):
    out = tmp_path / "out"
    real = st._write_csv

    def write_and_squat(path, header, rows):
        out.mkdir(exist_ok=True)
        return real(path, header, rows)

    monkeypatch.setattr(st, "_write_csv", write_and_squat)
    with pytest.raises(st.StitchError, match="appeared during the run"):
        _run(fx, out)
    assert list(out.iterdir()) == []
