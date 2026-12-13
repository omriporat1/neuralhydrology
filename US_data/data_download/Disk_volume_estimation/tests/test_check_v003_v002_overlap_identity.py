"""Tests for scripts/check_v003_v002_overlap_identity.py.

Synthetic packages only: two days in "v002" (to 2025-12-31T23) and the same
two days plus one water-year-2026 day in "v003". The mutation tests show that
a changed pre-2026 value is caught and a changed water-year-2026 value
(including lead-target cells that point past the cutoff) is ignored, and that
a held-out basin's result carries no variable, count, timestamp or value.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "check_v003_v002_overlap_identity",
    REPO_ROOT / "scripts" / "check_v003_v002_overlap_identity.py",
)
chk = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chk)

DEV_A, DEV_B, SEALED = "90000001", "90000002", "90000003"
BASINS = [DEV_A, DEV_B, SEALED]
START = pd.Timestamp("2025-12-30T00:00:00")
V002_END = pd.Timestamp("2025-12-31T23:00:00")
V003_END = pd.Timestamp("2026-01-01T23:00:00")
LEADS = (1, 3)
VARIABLES = ("mrms_qpe_1h_mm", "mrms_qpe_1h_mm_gap", "qobs_m3s",
             "qobs_mm_per_h_lead01", "qobs_mm_per_h_lead03")
MUTANT = 123.5  # a value that appears nowhere in the synthetic data


def _series(basin: str, end: pd.Timestamp) -> xr.Dataset:
    """Full-length (to V003_END) truth, cut to ``end``; lead K past ``end`` is NaN."""
    full = pd.date_range(START, V003_END, freq="h")
    seed = int(basin[-1])
    rng = np.random.default_rng(seed)
    rain = rng.uniform(0, 5, len(full)).astype(np.float32)
    rain[5] = np.nan
    gap = (np.arange(len(full)) % 17 == 0).astype(np.int8)
    q = rng.uniform(1, 9, len(full)).astype(np.float32)
    q[7] = np.nan
    n = int((full <= end).sum())
    data = {
        "mrms_qpe_1h_mm": rain[:n],
        "mrms_qpe_1h_mm_gap": gap[:n],
        "qobs_m3s": q[:n],
    }
    for k in LEADS:
        lead = np.full(n, np.nan, dtype=np.float32)
        lead[: n - k] = (q[k:n] / 10).astype(np.float32)
        data[f"qobs_mm_per_h_lead{k:02d}"] = lead
    return xr.Dataset({k: (("date",), v) for k, v in data.items()},
                      coords={"date": full[:n].to_numpy()})


def _write(ds: xr.Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = {"date": {"units": f"hours since {START.isoformat()}", "dtype": "int64",
                    "calendar": "proleptic_gregorian"}}
    for name in ds.data_vars:
        enc[name] = ({"dtype": "int8", "_FillValue": None} if ds[name].dtype == np.int8
                     else {"dtype": "float32", "_FillValue": np.float32(np.nan)})
    ds.to_netcdf(path, encoding=enc)


def _package(root: Path, end: pd.Timestamp, gaps_extra: list[str] = ()) -> Path:
    for b in BASINS:
        _write(_series(b, end), root / "time_series" / f"{b}.nc")
    (root / "basins").mkdir(parents=True, exist_ok=True)
    (root / "basins" / "basin_ids.txt").write_text("\n".join(BASINS) + "\n", encoding="utf-8")
    (root / "attributes").mkdir(parents=True, exist_ok=True)
    (root / "attributes" / "attributes.csv").write_text(
        "gauge_id,area\n" + "".join(f"{b},{i + 1}.5\n" for i, b in enumerate(BASINS)),
        encoding="utf-8")
    (root / "masks").mkdir(parents=True, exist_ok=True)
    gaps = ["2025-12-30T05:00:00Z", *gaps_extra]
    (root / "masks" / "gap_timestamps.json").write_text(json.dumps(gaps), encoding="utf-8")
    return root


@pytest.fixture()
def pkgs(tmp_path):
    v002 = _package(tmp_path / "v002", V002_END)
    v003 = _package(tmp_path / "v003", V003_END, gaps_extra=["2026-01-01T03:00:00Z"])
    sealed = tmp_path / "sealed_ids.txt"
    sealed.write_text(SEALED + "\n", encoding="utf-8")
    return v002, v003, sealed, tmp_path / "out" / "result.json"


def _mutate(v003: Path, basin: str, var: str, when: str, value=MUTANT) -> None:
    path = v003 / "time_series" / f"{basin}.nc"
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    idx = int(np.where(ds["date"].values == np.datetime64(pd.Timestamp(when)))[0][0])
    arr = ds[var].values.copy()
    arr[idx] = value
    ds[var] = (("date",), arr)
    path.unlink()
    _write(ds, path)


def _run(pkgs, *extra, sealed=True):
    v002, v003, sealed_file, out = pkgs
    argv = ["--v002-root", str(v002), "--v003-root", str(v003), "--out-json", str(out), *extra]
    if sealed:
        argv += ["--sealed-basin-ids-file", str(sealed_file)]
    return chk.main(argv)


def _result(pkgs) -> dict:
    return json.loads(pkgs[3].read_text(encoding="utf-8"))


def _entry(result: dict, basin: str) -> dict:
    return next(e for e in result["basins"] if e["basin_id"] == basin)


def test_identical_overlap_passes(pkgs):
    assert _run(pkgs) == 0
    r = _result(pkgs)
    assert r["pass"] is True
    assert r["development"]["counts"] == {"identical": 2}
    assert r["sealed"] == {"n": 1, "n_pass": 1, "n_fail": 0}
    assert r["package"]["attributes_identical"] is True
    assert r["package"]["gap_timestamps_up_to_cutoff_identical"] is True
    assert _entry(r, DEV_A)["compared_hours"] == 48


@pytest.mark.parametrize("var", ["mrms_qpe_1h_mm", "qobs_m3s", "qobs_mm_per_h_lead01"])
def test_pre_2026_change_is_caught_and_named(pkgs, var):
    _mutate(pkgs[1], DEV_A, var, "2025-12-31T10:00:00")
    assert _run(pkgs) == 1
    e = _entry(_result(pkgs), DEV_A)
    assert e["status"] == "mismatch"
    assert e["mismatch_cells_by_variable"] == {var: 1}
    assert e["first_mismatch_utc_by_variable"] == {var: "2025-12-31T10:00:00"}
    assert str(MUTANT) not in pkgs[3].read_text(encoding="utf-8")


def test_gap_flag_change_is_caught(pkgs):
    _mutate(pkgs[1], DEV_B, "mrms_qpe_1h_mm_gap", "2025-12-30T01:00:00", value=1)
    assert _run(pkgs) == 1
    assert _entry(_result(pkgs), DEV_B)["mismatch_cells_by_variable"] == {"mrms_qpe_1h_mm_gap": 1}


def test_last_compared_lead_cell_is_caught(pkgs):
    # lead03 at issue 2025-12-31T20 points to 23:00, still inside the cutoff.
    _mutate(pkgs[1], DEV_A, "qobs_mm_per_h_lead03", "2025-12-31T20:00:00")
    assert _run(pkgs) == 1
    assert _entry(_result(pkgs), DEV_A)["mismatch_cells_by_variable"] == {"qobs_mm_per_h_lead03": 1}


def test_nan_to_value_before_cutoff_is_caught(pkgs):
    _mutate(pkgs[1], DEV_A, "qobs_m3s", "2025-12-30T07:00:00", value=2.0)  # was NaN
    assert _run(pkgs) == 1


@pytest.mark.parametrize("basin", [DEV_A, SEALED])
def test_wy2026_changes_are_ignored(pkgs, basin):
    for var in VARIABLES:
        if var.endswith("_gap"):
            _mutate(pkgs[1], basin, var, "2026-01-01T04:00:00", value=1)
        else:
            _mutate(pkgs[1], basin, var, "2026-01-01T04:00:00")
    # Lead cells whose target hour is in 2026: issue 23:00 for lead01,
    # 21:00..23:00 for lead03. v003 holds 2026 flows there; change them too.
    _mutate(pkgs[1], basin, "qobs_mm_per_h_lead01", "2025-12-31T23:00:00")
    for h in (21, 22, 23):
        _mutate(pkgs[1], basin, "qobs_mm_per_h_lead03", f"2025-12-31T{h}:00:00")
    assert _run(pkgs) == 0
    assert _result(pkgs)["pass"] is True


def test_wy2026_lead_cells_are_not_hashed(pkgs, tmp_path):
    assert _run(pkgs) == 0
    before = _entry(_result(pkgs), SEALED)["sha256_v003_pre_cutoff"]
    _mutate(pkgs[1], SEALED, "qobs_mm_per_h_lead03", "2025-12-31T22:00:00")
    _mutate(pkgs[1], SEALED, "qobs_m3s", "2026-01-01T00:00:00")
    assert _run(pkgs) == 0
    assert _entry(_result(pkgs), SEALED)["sha256_v003_pre_cutoff"] == before


def test_sealed_change_reports_pass_fail_and_hash_only(pkgs, capsys):
    _mutate(pkgs[1], SEALED, "qobs_mm_per_h_lead01", "2025-12-31T05:00:00")
    assert _run(pkgs) == 1
    text = pkgs[3].read_text(encoding="utf-8")
    out = capsys.readouterr()
    r = json.loads(text)
    e = _entry(r, SEALED)
    assert set(e) <= chk.SEALED_ENTRY_KEYS
    assert e["pass"] is False and e["sealed"] is True
    assert len(e["sha256_v003_pre_cutoff"]) == 64
    assert r["sealed"] == {"n": 1, "n_pass": 0, "n_fail": 1}
    assert SEALED not in r["development"]["non_identical_ids"]
    for leak in (*VARIABLES, str(MUTANT), "2025-12-31T05", "lead01"):
        assert leak not in text
        assert leak not in out.out and leak not in out.err


def test_sealed_error_reports_type_only(pkgs):
    (pkgs[1] / "time_series" / f"{SEALED}.nc").write_bytes(b"not a netcdf file")
    assert _run(pkgs) == 1
    e = _entry(_result(pkgs), SEALED)
    assert set(e) == {"basin_id", "sealed", "pass", "error_type"}
    assert e["pass"] is False


def test_sealed_missing_in_v003(pkgs):
    (pkgs[1] / "time_series" / f"{SEALED}.nc").unlink()
    assert _run(pkgs) == 1
    assert _entry(_result(pkgs), SEALED)["error_type"] == "missing_in_v003"


def test_missing_development_basin_fails(pkgs):
    (pkgs[1] / "time_series" / f"{DEV_B}.nc").unlink()
    assert _run(pkgs) == 1
    r = _result(pkgs)
    assert _entry(r, DEV_B)["status"] == "missing_in_v003"
    assert r["development"]["non_identical_ids"] == [DEV_B]


def test_dtype_change_fails(pkgs):
    path = pkgs[1] / "time_series" / f"{DEV_A}.nc"
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds["mrms_qpe_1h_mm_gap"] = ds["mrms_qpe_1h_mm_gap"].astype(np.float32)
    path.unlink()
    _write(ds, path)
    assert _run(pkgs) == 1
    assert "dtype:mrms_qpe_1h_mm_gap" in _entry(_result(pkgs), DEV_A)["structure_problems"]


def test_missing_variable_fails(pkgs):
    path = pkgs[1] / "time_series" / f"{DEV_A}.nc"
    with xr.open_dataset(path) as ds:
        ds = ds.load().drop_vars("qobs_m3s")
    path.unlink()
    _write(ds, path)
    assert _run(pkgs) == 1
    assert "variable_sets_differ" in _entry(_result(pkgs), DEV_A)["structure_problems"]


def test_attributes_change_fails(pkgs):
    p = pkgs[1] / "attributes" / "attributes.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("1.5", "1.6"), encoding="utf-8")
    assert _run(pkgs) == 1
    assert _result(pkgs)["package"]["attributes_identical"] is False


def test_pre_cutoff_gap_change_fails(pkgs):
    p = pkgs[1] / "masks" / "gap_timestamps.json"
    p.write_text(json.dumps(["2025-12-30T06:00:00Z", "2026-01-01T03:00:00Z"]), encoding="utf-8")
    assert _run(pkgs) == 1
    assert _result(pkgs)["package"]["gap_timestamps_up_to_cutoff_identical"] is False


def test_basin_missing_from_v003_list_fails(pkgs):
    (pkgs[1] / "basins" / "basin_ids.txt").write_text(f"{DEV_A}\n{SEALED}\n", encoding="utf-8")
    assert _run(pkgs) == 1
    assert _result(pkgs)["package"]["v002_basins_missing_from_v003_list"] == 1


def test_earlier_cutoff_ignores_later_change(pkgs):
    _mutate(pkgs[1], DEV_A, "qobs_m3s", "2025-12-31T10:00:00")
    assert _run(pkgs, "--cutoff", "2025-12-30T23:00:00") == 0


def test_empty_sealed_file_is_an_input_error(pkgs):
    pkgs[2].write_text("\n", encoding="utf-8")
    assert _run(pkgs) == 2


def test_out_json_inside_package_is_refused(pkgs):
    v002, v003, sealed, _ = pkgs
    rc = chk.main(["--v002-root", str(v002), "--v003-root", str(v003),
                   "--sealed-basin-ids-file", str(sealed),
                   "--out-json", str(v003 / "result.json")])
    assert rc == 2
    assert not (v003 / "result.json").exists()


def test_unsealed_held_out_basin_is_refused(pkgs):
    held_out = (REPO_ROOT / "config" / "stage1_baseline_splits_v001" /
                "spatial_holdout_nonca.txt").read_text(encoding="utf-8").split()[0]
    v002, v003, _, _ = pkgs
    for root, end in ((v002, V002_END), (v003, V003_END)):
        _write(_series(SEALED, end), root / "time_series" / f"{held_out}.nc")
        ids = root / "basins" / "basin_ids.txt"
        ids.write_text(ids.read_text(encoding="utf-8") + held_out + "\n", encoding="utf-8")
    assert _run(pkgs) == 2  # held_out is not in the sealed list


# --- review 2026-12-13 fixes -------------------------------------------------


def _rewrite_with_order(v003: Path, basin: str, order) -> None:
    path = v003 / "time_series" / f"{basin}.nc"
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    path.unlink()
    _write(ds.isel(date=order), path)


@pytest.mark.parametrize("basin", [DEV_A, SEALED])
def test_unsorted_v003_axis_fails_before_reading_values(pkgs, basin, monkeypatch):
    # WY2026 day first, then the two v002 days: a binary search would count
    # 2026 rows as "up to the cutoff". The check must refuse first.
    _rewrite_with_order(pkgs[1], basin, list(range(48, 72)) + list(range(48)))
    read = []
    real_values = xr.DataArray.values.fget

    def spy(self):
        if self.name != "date":
            read.append(self.name)
        return real_values(self)

    monkeypatch.setattr(xr.DataArray, "values", property(spy))
    assert _run(pkgs) == 1
    e = _entry(_result(pkgs), basin)
    assert e["pass"] is False
    if basin == SEALED:
        assert set(e) == {"basin_id", "sealed", "pass", "error_type"}
        assert e["error_type"] == "ValueError"
    else:
        assert e["status"] == "error"
    # Other basins are read normally; this basin's data variables were not.
    n_other_reads = 2 * len(VARIABLES) * (len(BASINS) - 1)
    assert len(read) == n_other_reads


def test_sealed_decoder_warnings_are_silenced(pkgs, monkeypatch):
    # A decoder warning can name a variable and the file. Inject one from
    # inside the per-basin comparison: only the development basins' may show.
    import warnings

    real = chk._compare_files

    def noisy(v002_path, v003_path, cutoff):
        warnings.warn(f"variable 'qobs_m3s' in {v003_path} has multiple fill values")
        return real(v002_path, v003_path, cutoff)

    monkeypatch.setattr(chk, "_compare_files", noisy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _run(pkgs) == 0
    msgs = [str(w.message) for w in caught]
    assert sum(SEALED in m for m in msgs) == 0
    assert sum(DEV_A in m for m in msgs) == 1 and sum(DEV_B in m for m in msgs) == 1


def test_extra_basin_in_v003_fails(pkgs):
    extra = "90000009"
    _write(_series(SEALED, V003_END), pkgs[1] / "time_series" / f"{extra}.nc")
    ids = pkgs[1] / "basins" / "basin_ids.txt"
    ids.write_text(ids.read_text(encoding="utf-8") + extra + "\n", encoding="utf-8")
    assert _run(pkgs) == 1
    assert _result(pkgs)["package"]["v003_basins_not_in_v002"] == 1


def test_unknown_lead_name_fails_closed(pkgs):
    for root in (pkgs[0], pkgs[1]):
        path = root / "time_series" / f"{DEV_A}.nc"
        with xr.open_dataset(path) as ds:
            ds = ds.load().rename({"qobs_mm_per_h_lead03": "qobs_lead03_mm"})
        path.unlink()
        _write(ds, path)
    assert _run(pkgs) == 1
    assert _entry(_result(pkgs), DEV_A)["status"] == "error"


def test_null_gap_timestamp_is_an_input_error(pkgs):
    for root in (pkgs[0], pkgs[1]):
        (root / "masks" / "gap_timestamps.json").write_text(
            json.dumps(["2025-12-30T05:00:00Z", None]), encoding="utf-8")
    assert _run(pkgs) == 2


def test_malformed_gap_file_is_an_input_error(pkgs):
    (pkgs[0] / "masks" / "gap_timestamps.json").write_text("5", encoding="utf-8")
    assert _run(pkgs) == 2
