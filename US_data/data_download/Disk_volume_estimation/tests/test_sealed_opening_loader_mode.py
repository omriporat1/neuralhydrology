"""One-time opening mode of the sealed loader and scorer (Omri 2026-12-06,
Q3 = B-Q3 = (a)): config key ``flashnh_sealed_opening`` = an opening slot.

Code under test: ``nh_raw_space_evaluation.parse_rotation_sealing`` /
``RotationSealing`` (opening fields), ``verify_run_sealing_receipts``,
``nh_dataset.FlashNHDataset`` (population, test-only, opened bound, receipts,
neutral magnitude weights), ``nh_seed_evaluation.raw_space_metrics_for_run_period``
and the ``nh_register`` key check; and (review 2026-12-07, must-fix 1) that the
loader and scorer refuse the opening mode unless the run folder lies inside the
staging folder of a claimed, not yet finalised opening of the slot's scope in
the stage named by ``flashnh_sealed_opening_stage``. A stand-in claim of both
scopes (receipt + staging folder in a temporary project folder) serves the
module; one test makes a real claim with the bookkeeping module.

Synthetic package over 2020-10-14 00:00 .. 2026-10-02 23:00 (so WY2026 is
present), two real development ids and two real held-out ids (ids only; every
value is synthetic). As in ``test_nh_split_sealing``, every observation value
encodes its own observation time; observations after the opening bound
(2026-09-30 23:00) hold the sentinel 1e6. The frozen path (no opening key) is
covered unchanged by ``test_nh_split_sealing``; here it is checked again on a
package that does contain WY2026 values.
"""
from __future__ import annotations

import itertools
import json
import pickle
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import sealed_scope_opening as sealed
from src.baseline import spatial_holdout_opening as sho
from src.baseline import wy2026_opening as wo
from src.baseline import wy_rotation_split as wy
from src.baseline.nh_raw_space_evaluation import (
    RawSpaceEvaluationError, parse_rotation_sealing, verify_run_sealing_receipts,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nh_synthetic import build_synthetic_package, prepare_run_dirs  # noqa: E402

DEV = ("01019000", "01022500")       # in the frozen development population
HELD = ("01060000", "01068910")      # in config/stage1_baseline_splits_v001/spatial_holdout_nonca.txt
SEQ = 3
LEAD = wy.LEAD_HOURS
TARGET = f"qobs_mm_per_h_lead{LEAD:02d}"
FORCING = "mrms_qpe_1h_mm"
GAP = "mrms_qpe_1h_mm_gap"
OBS_VARIABLES = ("qobs_m3s",) + tuple(f"qobs_mm_per_h_lead{k:02d}" for k in (1, 3, 6, 12))
SENTINEL = 1.0e6
PKG_START = pd.Timestamp("2020-10-14 00:00")
PKG_END = pd.Timestamp("2026-10-02 23:00")
DATES = pd.date_range(PKG_START, PKG_END, freq="h")
FROZEN_BOUND = wy.OBSERVATION_UPPER_BOUND                      # 2025-09-30 23:00
OPENING_BOUND = pd.Timestamp("2026-09-30 23:00")
WY2026 = (wy.TimeWindow(pd.Timestamp("2025-10-01 00:00"), OPENING_BOUND),)
WY2026_DATES = {"test_start_date": "01/10/2025", "test_end_date": "30/09/2026"}
CYCLES = {c.cycle: c for c in wy.ROTATION_TABLE_V001}
CYCLE = 2
HOUR = pd.Timedelta(hours=1)
STAGE = "stage1"


def _code(times) -> np.ndarray:
    return ((pd.DatetimeIndex(times) - PKG_START) / HOUR).to_numpy(dtype=np.float64) + 1.0


def _decode(values) -> pd.DatetimeIndex:
    return PKG_START + pd.to_timedelta(np.rint(np.asarray(values, dtype=np.float64) - 1.0), unit="h")


def _offset(name) -> int:
    return 0 if name == "qobs_m3s" else int(name.rsplit("lead", 1)[1])


def _inside(times, windows, bound) -> np.ndarray:
    times = pd.DatetimeIndex(times)
    inside = np.zeros(len(times), dtype=bool)
    for w in windows:
        inside |= (times >= w.first) & (times <= w.last)
    return inside & (times <= bound)


def _forcing() -> np.ndarray:
    return (np.arange(len(DATES)) % 997) / 997.0


def _write_basin_file(path: Path) -> None:
    data = {FORCING: _forcing(), GAP: np.zeros(len(DATES))}
    for name in OBS_VARIABLES:
        obs_times = DATES + pd.Timedelta(hours=_offset(name))
        values = _code(obs_times)
        values[obs_times > OPENING_BOUND] = SENTINEL
        values[obs_times > PKG_END] = np.nan
        data[name] = values
    xr.Dataset({k: ("time", v) for k, v in data.items()}, coords={"time": DATES}).to_netcdf(path)


@contextmanager
def _spy_reads():
    from xarray.backends.netCDF4_ import NetCDF4ArrayWrapper

    reads = []
    original = NetCDF4ArrayWrapper._getitem

    def spy(self, key):
        index = key[0] if isinstance(key, tuple) else key
        reads.append((self.variable_name, np.arange(self.shape[0])[index]))
        return original(self, key)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(NetCDF4ArrayWrapper, "_getitem", spy)
        yield reads


def _assert_reads_inside(reads, windows, bound) -> None:
    n = 0
    for name, rows in reads:
        if name in OBS_VARIABLES:
            obs_times = DATES[np.atleast_1d(rows)] + pd.Timedelta(hours=_offset(name))
            assert _inside(obs_times, windows, bound).all(), f"{name}: row outside the readable windows read"
            n += np.atleast_1d(rows).size
    assert n > 0, "no observation read (vacuous)"


def _assert_frame_inside(df: pd.DataFrame, windows, bound) -> None:
    for name in OBS_VARIABLES:
        values = df[name].to_numpy(dtype=np.float64)
        finite = np.isfinite(values)
        assert not (values[finite] >= SENTINEL).any(), name
        obs_times = DATES + pd.Timedelta(hours=_offset(name))
        np.testing.assert_array_equal(finite, _inside(obs_times, windows, bound), err_msg=name)
        assert _decode(values[finite]).equals(obs_times[finite]), name


def _sealing(contract_path, slot=None, cycle=CYCLE):
    cfg = {"flashnh_split_contract": str(contract_path), "flashnh_rotation_cycle": cycle}
    if slot is not None:
        cfg[nre.SEALED_OPENING_CONFIG_KEY] = slot
    return parse_rotation_sealing(cfg)


# --------------------------------------------------------------------------- fixtures

def _staging(slot, stage=STAGE) -> Path:
    return sealed.scope_root(stage, wo.EVALUATION_SLOTS[slot]["scope_id"]) / sealed.STAGING_NAME


@pytest.fixture(scope="module", autouse=True)
def claimed(tmp_path_factory):
    """Stand-in claim of both scopes in ``STAGE``: a receipt of this
    (temporary) project and an open staging folder per scope."""
    proj = tmp_path_factory.mktemp("proj")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sealed, "_PROJECT_ROOT", proj)
        for scope in sealed.SEALED_SCOPES:
            root = sealed.scope_root(STAGE, scope)
            (root / sealed.STAGING_NAME).mkdir(parents=True)
            (root / sealed.RECEIPT_NAME).write_text(json.dumps(
                {"receipt_format": sealed.RECEIPT_FORMAT, "stage_id": STAGE, "scope_id": scope,
                 "project_root": sealed._project_id()}))
        yield proj


@pytest.fixture(scope="module")
def contract_path(tmp_path_factory) -> Path:
    return wy.write_split_contract(tmp_path_factory.mktemp("contract") / "split_contract_v001.json",
                                   wy.build_split_contract())


@pytest.fixture(scope="module")
def package(tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("opening_pkg")
    cfg_path = build_synthetic_package(
        base, basins=list(DEV), seq_length=SEQ, lead_hours=LEAD, coordinate_name="time",
        dynamic_input_values={FORCING: {b: _forcing() for b in DEV}},
        research_start=str(PKG_START), n_hours=len(DATES))
    for b in DEV + HELD:
        _write_basin_file(base / "time_series" / f"{b}.nc")
    held_list = base / "held_out_test.txt"
    held_list.write_text("\n".join(HELD) + "\n")
    text = cfg_path.read_text()
    text, n = re.subn(rf"qobs_lead{LEAD}\b", TARGET, text)
    assert n == 1
    text, n = re.subn(r"^loss:.*$", "loss: NSE", text, flags=re.M)
    assert n == 1
    return {"root": base, "cfg_text": text, "held_list": held_list}


def _render(text: str, dates: dict) -> str:
    for key, value in dates.items():
        rendered = "[" + ", ".join(f'"{v}"' for v in value) + "]" if isinstance(value, list) else f'"{value}"'
        text, n = re.subn(rf"^{key}:.*$", f"{key}: {rendered}", text, flags=re.M)
        assert n == 1, key
    return text


def _config(package, contract_path, tmp_dir: Path, tag: str, *, slot=None, dates=None, held=False,
            extra: str = "", loss: str = None, stage=STAGE, run_root=None):
    """``slot``: the run folder is placed in the slot's claimed staging folder
    (or under ``run_root``); ``stage=None`` leaves the stage key out."""
    from neuralhydrology.utils.config import Config

    nh_dates = dict(wy.cycle_nh_dates(CYCLES[CYCLE]))
    nh_dates.update(dates or {})
    text = _render(package["cfg_text"], nh_dates)
    if held:
        text, n = re.subn(r"^test_basin_file:.*$", f"test_basin_file: {package['held_list'].as_posix()}", text,
                          flags=re.M)
        assert n == 1
    if loss is not None:
        text = re.sub(r"^loss:.*$", f"loss: {loss}", text, flags=re.M)
    text += (f"\nsave_train_data: True\nflashnh_split_contract: '{Path(contract_path).as_posix()}'\n"
             f"flashnh_rotation_cycle: {CYCLE}\n")
    if slot is not None:
        text += f"flashnh_sealed_opening: {slot}\n"
        if stage is not None:
            text += f"flashnh_sealed_opening_stage: {stage}\n"
    path = tmp_dir / f"cfg_{tag}.yml"
    path.write_text(text + extra)
    cfg = Config(path)
    prepare_run_dirs(cfg, tmp_dir, tag)
    if slot is not None:
        cfg.run_dir = Path(run_root if run_root is not None else _staging(slot) / "runs") / tag
    return cfg


@pytest.fixture(scope="module")
def trained(package, contract_path, tmp_path_factory):
    """A frozen (no opening key) training load of cycle 2: its scaler and its
    train receipt are what every opening load below sits beside."""
    from src.baseline.nh_dataset import FlashNHDataset
    from src.baseline.nh_register import register_flashnh_dataset

    register_flashnh_dataset()
    tmp = tmp_path_factory.mktemp("opening_runs")
    cfg = _config(package, contract_path, tmp, "train")
    with _spy_reads() as reads:
        ds = FlashNHDataset(cfg=cfg, is_train=True, period="train", scaler={})
    receipt = Path(cfg.train_dir) / "flashnh_split_sealing_train.json"
    return {"tmp": tmp, "cfg": cfg, "scaler": ds.scaler, "reads": reads, "train_dir": Path(cfg.train_dir),
            "receipt_text": receipt.read_text(encoding="utf-8")}


def _opening_dataset(package, contract_path, trained, tag, *, slot, held=None, period="test", is_train=False,
                     loss=None, extra="", stage=STAGE, run_root=None):
    from src.baseline.nh_dataset import FlashNHDataset

    held = OPENING_SLOT_HELD[slot] if held is None else held
    dates = WY2026_DATES if nre.OPENING_SLOTS[slot][0] == "wy2026" else None
    cfg = _config(package, contract_path, trained["tmp"], tag, slot=slot, dates=dates, held=held, loss=loss,
                  extra=extra, stage=stage, run_root=run_root)
    cfg.train_dir = trained["train_dir"]
    frames = {}
    orig = FlashNHDataset._load_basin_data

    def load_spy(self, basin):
        df = orig(self, basin)
        frames[basin] = df.copy()
        return df

    with _spy_reads() as reads, pytest.MonkeyPatch.context() as mp:
        mp.setattr(FlashNHDataset, "_load_basin_data", load_spy)
        ds = FlashNHDataset(cfg=cfg, is_train=is_train, period=period,
                            scaler={} if is_train else trained["scaler"])
    return ds, frames, reads


OPENING_SLOT_HELD = {"dev_wy2026": False, "holdout_rotation_year": True, "holdout_wy2026": True}


# --------------------------------------------------------------------------- pinned constants

def test_pinned_constants_match_the_opening_modules(contract_path):
    opening = wo.build_opening_contract(json.loads(contract_path.read_text()))
    assert nre.FROZEN_OPENING_CONTRACT_CHECKSUMS == {opening["contract_id"]: opening["checksum_sha256"]}
    assert nre.HOLDOUT_TEST_POPULATION == {"name": "spatial_holdout", "path": sho.HOLDOUT_LIST_PATH,
                                           "count": sho.HOLDOUT_COUNT,
                                           "membership_sha256": sho.HOLDOUT_MEMBERSHIP_SHA256}
    assert set(nre.OPENING_SLOTS) == set(wo.EVALUATION_SLOTS)
    for slot, (period, population) in nre.OPENING_SLOTS.items():
        spec = wo.EVALUATION_SLOTS[slot]
        assert (period == "wy2026") == (spec["period"] == "wy2026")
        assert (population == "spatial_holdout") == (spec["scope_id"] == wo.HOLDOUT_SCOPE_ID)
    assert nre.SEALED_OPENING_CONFIG_KEY in wo.REWRITTEN_CONFIG_KEYS
    assert nre.SEALED_OPENING_STAGE_CONFIG_KEY in wo.REWRITTEN_CONFIG_KEYS
    from src.baseline import nh_register

    assert (nh_register.SEALED_OPENING_CONFIG_KEY, nh_register.SEALED_OPENING_STAGE_CONFIG_KEY) \
        == (nre.SEALED_OPENING_CONFIG_KEY, nre.SEALED_OPENING_STAGE_CONFIG_KEY)


# --------------------------------------------------------------------------- parsing (no NH)

def test_without_the_key_the_sealing_is_the_frozen_one(contract_path):
    for absent in ({}, {nre.SEALED_OPENING_CONFIG_KEY: None}, {nre.SEALED_OPENING_CONFIG_KEY: "None"}):
        cfg = {"flashnh_split_contract": str(contract_path), "flashnh_rotation_cycle": CYCLE, **absent}
        s = parse_rotation_sealing(cfg)
        assert s.opening is None and s.test_upper_bound is None and s.frozen is None
        assert s.upper_bound_for("test") == s.upper_bound == FROZEN_BOUND
        assert s.area_observation_windows() == (s.training_windows, FROZEN_BOUND)
        assert "sealed_opening" not in s.receipt() and s.training_identity_receipt() == s.receipt()
        assert s.readable_windows("test") == wy.readable_observation_windows(CYCLES[CYCLE], "test")
        assert s.nh_dates == wy.cycle_nh_dates(CYCLES[CYCLE])


@pytest.mark.parametrize("cycle", sorted(CYCLES))
@pytest.mark.parametrize("slot", sorted(nre.OPENING_SLOTS))
def test_each_slot_opens_only_its_test_period(contract_path, slot, cycle):
    frozen = _sealing(contract_path, cycle=cycle)
    s = _sealing(contract_path, slot, cycle=cycle)
    period, population = nre.OPENING_SLOTS[slot]
    for p in ("train", "validation"):
        assert s.readable_windows(p) == frozen.readable_windows(p)
        assert s.upper_bound_for(p) == FROZEN_BOUND
        for k in (f"{p}_start_date", f"{p}_end_date"):
            assert s.nh_dates[k] == frozen.nh_dates[k]
    assert s.upper_bound == FROZEN_BOUND and s.frozen == frozen
    assert s.training_identity_receipt() == frozen.receipt()
    if period == "wy2026":
        assert s.readable_windows("test") == WY2026
        assert s.upper_bound_for("test") == OPENING_BOUND
        assert {k: s.nh_dates[k] for k in WY2026_DATES} == WY2026_DATES
    else:
        assert s.readable_windows("test") == frozen.readable_windows("test")
        assert s.upper_bound_for("test") == FROZEN_BOUND
        assert s.nh_dates == frozen.nh_dates
    record = s.receipt()["sealed_opening"]
    assert record["slot"] == slot and record["test_period"] == period
    assert record["opening_contract_checksum_sha256"] == nre.FROZEN_OPENING_CONTRACT_CHECKSUMS[
        record["opening_contract_id"]]
    assert record["test_basin_population"]["name"] == population
    # Omri 2026-12-07, "Pre-2026 record": every slot, held-out ones included,
    # reads the basin area from the run's training years under the frozen bound.
    assert s.area_observation_windows() == (frozen.training_windows, FROZEN_BOUND)
    if population == "development":
        assert record["test_basin_population"]["count"] == json.loads(
            contract_path.read_text())["basin_population"]["count"]
    else:
        assert record["test_basin_population"] == nre.HOLDOUT_TEST_POPULATION


@pytest.mark.parametrize("cycle", sorted(CYCLES))
def test_one_area_function_reads_the_training_years_in_every_mode(contract_path, tmp_path, cycle):
    """The shared rotation-run area (Omri 2026-12-07, "Pre-2026 record").
    qobs_m3s is multiplied by 7 at every hour outside the cycle's training
    windows, so an area read from any other year (the opened test year
    included) is 7 times too large. Without the opening key and in every slot
    the area equals the development derivation as it was before this change
    (training windows, frozen bound): same area, same samples."""
    path = tmp_path / "b.nc"
    _write_basin_file(path)
    frozen = _sealing(contract_path, cycle=cycle)
    with xr.open_dataset(path) as data:
        ds = data.load()
    ds["qobs_m3s"].values[~_inside(DATES, frozen.training_windows, FROZEN_BOUND)] *= 7.0
    ds.to_netcdf(path)
    before = nre.derive_basin_area_km2_from_netcdf(
        path, basin_id=DEV[0], target_variable=TARGET, lead_hours=LEAD,
        readable_windows=frozen.training_windows, observation_upper_bound=FROZEN_BOUND)
    assert before.consistent and before.area_km2 == pytest.approx(3.6, rel=1e-12)
    assert before.n_samples == _area_samples(frozen.training_windows, FROZEN_BOUND)
    for slot in (None, *sorted(nre.OPENING_SLOTS)):
        s = _sealing(contract_path, slot, cycle=cycle)
        result, reason = nre.rotation_basin_area(path, basin_id=DEV[0], target_variable=TARGET, sealing=s)
        assert reason is None and result == before, slot


def test_the_shared_area_function_returns_the_reason_a_basin_is_left_out(contract_path, tmp_path):
    path = tmp_path / "b.nc"
    s = _sealing(contract_path, "holdout_wy2026")
    kwargs = dict(basin_id=HELD[0], target_variable=TARGET, sealing=s)
    assert nre.rotation_basin_area(path, **kwargs) == (None, f"basin NetCDF not found: {path}")
    _write_basin_file(path)
    result, reason = nre.rotation_basin_area(path, min_samples=10 ** 9, **kwargs)
    assert result is None and re.search(r"only \d+ valid area-estimate sample", reason)
    result, reason = nre.rotation_basin_area(path, max_relative_mad=-1.0, **kwargs)
    assert result is None and reason.startswith("area derivation inconsistent: relative_mad=0 > max_relative_mad=-1")
    result, reason = nre.rotation_basin_area(path, basin_id=HELD[0], target_variable="nope", sealing=s)
    assert result is None and "missing target variable 'nope'" in reason


@pytest.mark.parametrize("slot", ["holdout", "", 1, "DEV_WY2026"])
def test_unknown_slots_are_refused(contract_path, slot):
    with pytest.raises(RawSpaceEvaluationError, match="not an opening slot"):
        _sealing(contract_path, slot)


def test_an_unpinned_opening_contract_is_refused(contract_path, monkeypatch):
    monkeypatch.setattr(nre, "FROZEN_OPENING_CONTRACT_CHECKSUMS", {"flashnh_wy2026_opening_v001": "0" * 64})
    with pytest.raises(RawSpaceEvaluationError, match="not a pinned opening contract"):
        _sealing(contract_path, "dev_wy2026")
    assert _sealing(contract_path).opening is None  # the frozen path does not consult it


def test_receipt_verification_in_the_opening_mode(contract_path, tmp_path):
    frozen = _sealing(contract_path)
    s = _sealing(contract_path, "holdout_wy2026")
    run = tmp_path / "run"
    (run / "train_data").mkdir(parents=True)

    def write(period, sealing):
        (run / "train_data" / f"flashnh_split_sealing_{period}.json").write_text(
            json.dumps(dict(sealing.receipt(), period=period)))

    write("train", frozen)
    write("test", s)
    verify_run_sealing_receipts(run, s, ("train", "test"))
    write("test", frozen)  # an old frozen test receipt
    with pytest.raises(RawSpaceEvaluationError, match="does not match"):
        verify_run_sealing_receipts(run, s, ("train", "test"))
    write("test", _sealing(contract_path, "dev_wy2026"))  # another slot's receipt
    with pytest.raises(RawSpaceEvaluationError, match="does not match"):
        verify_run_sealing_receipts(run, s, ("train", "test"))
    write("test", s)
    write("train", s)  # a training receipt claiming the opening
    with pytest.raises(RawSpaceEvaluationError, match="does not match"):
        verify_run_sealing_receipts(run, s, ("train", "test"))


def test_register_refuses_the_key_without_a_flashnh_contract():
    from src.baseline.nh_register import check_split_contract_dataset

    base = {"dataset": "flashnh", "flashnh_split_contract": "c.json", "flashnh_rotation_cycle": 1}
    check_split_contract_dataset(dict(base, flashnh_sealed_opening="dev_wy2026", flashnh_sealed_opening_stage=STAGE))
    for half in ({"flashnh_sealed_opening": "dev_wy2026"}, {"flashnh_sealed_opening_stage": STAGE}):
        with pytest.raises(ValueError, match="are set together"):
            check_split_contract_dataset(dict(base, **half))
    with pytest.raises(ValueError, match="load unsealed"):
        check_split_contract_dataset({"dataset": "generic", "flashnh_sealed_opening_stage": STAGE})
    with pytest.raises(ValueError, match="load unsealed"):
        check_split_contract_dataset({"dataset": "generic", "flashnh_sealed_opening": "dev_wy2026"})
    with pytest.raises(ValueError, match="only with a water-year rotation split contract"):
        check_split_contract_dataset({"dataset": "flashnh", "flashnh_sealed_opening": "dev_wy2026"})
    with pytest.raises(ValueError, match="only with a water-year rotation split contract"):
        check_split_contract_dataset({"dataset": "flashnh", "flashnh_rotation_cycle": 1,
                                      "flashnh_sealed_opening": "dev_wy2026"})


# --------------------------------------------------------------------------- loader (NH)

def test_frozen_training_load_reads_no_wy2026_value(trained):
    """No opening key: on a package that holds WY2026 values the training load
    still reads only its own windows under the frozen bound."""
    windows = wy.readable_observation_windows(CYCLES[CYCLE], "train")
    _assert_reads_inside(trained["reads"], windows, FROZEN_BOUND)
    receipt = json.loads(trained["receipt_text"])
    assert "sealed_opening" not in receipt and receipt["period"] == "train"


@pytest.mark.parametrize("slot", sorted(nre.OPENING_SLOTS))
def test_opening_test_load_reads_only_the_opened_test_period(package, contract_path, trained, slot):
    ds, frames, reads = _opening_dataset(package, contract_path, trained, f"open_{slot}", slot=slot)
    s = _sealing(contract_path, slot)
    windows, bound = s.readable_windows("test"), s.upper_bound_for("test")
    _assert_reads_inside(reads, windows, bound)
    expected = HELD if OPENING_SLOT_HELD[slot] else DEV
    assert sorted(frames) == sorted(expected)
    for df in frames.values():
        _assert_frame_inside(df, windows, bound)
    # receipts: the training receipt is untouched, the test receipt records the opening
    assert (trained["train_dir"] / "flashnh_split_sealing_train.json").read_text(encoding="utf-8") \
        == trained["receipt_text"]
    test_receipt = json.loads((trained["train_dir"] / "flashnh_split_sealing_test.json").read_text())
    assert test_receipt["sealed_opening"] == s.receipt()["sealed_opening"] and test_receipt["period"] == "test"
    verify_run_sealing_receipts(trained["train_dir"].parent, s, ("train", "test"))


def test_an_old_frozen_test_receipt_is_replaced(package, contract_path, trained):
    path = trained["train_dir"] / "flashnh_split_sealing_test.json"
    path.write_text(json.dumps(dict(_sealing(contract_path).receipt(), period="test")))
    _opening_dataset(package, contract_path, trained, "replace", slot="dev_wy2026")
    assert json.loads(path.read_text())["sealed_opening"]["slot"] == "dev_wy2026"


def test_the_opening_test_receipt_needs_the_frozen_train_receipt(package, contract_path, trained, tmp_path,
                                                               caplog):
    from src.baseline.nh_dataset import FlashNHDataset

    cfg = _config(package, contract_path, trained["tmp"], "no_train_receipt", slot="dev_wy2026",
                  dates=WY2026_DATES)
    cfg.train_dir = tmp_path / "train_data"
    cfg.train_dir.mkdir()
    (cfg.train_dir / "flashnh_split_sealing_train.json").write_text(json.dumps(dict(
        _sealing(contract_path, "dev_wy2026").receipt(), period="train")))  # claims the opening: wrong
    FlashNHDataset(cfg=cfg, is_train=False, period="test", scaler=trained["scaler"])
    assert not (cfg.train_dir / "flashnh_split_sealing_test.json").exists()
    assert "not written" in caplog.text


@pytest.mark.parametrize("period, is_train", [("train", True), ("train", False), ("validation", False)])
def test_the_opening_mode_refuses_every_load_but_test_evaluation(package, contract_path, trained, period,
                                                                 is_train):
    from src.baseline.nh_dataset import FlashNHDatasetError

    with pytest.raises(FlashNHDatasetError, match="allows only an evaluation load of the test period"):
        _opening_dataset(package, contract_path, trained, f"refuse_{period}_{is_train}", slot="dev_wy2026",
                         period=period, is_train=is_train)


def test_held_out_basins_only_in_held_out_slots(package, contract_path, trained):
    from src.baseline.nh_dataset import FlashNHDatasetError

    with pytest.raises(FlashNHDatasetError, match="not in the contract population"):
        _opening_dataset(package, contract_path, trained, "dev_slot_held", slot="dev_wy2026", held=True)
    for slot in ("holdout_wy2026", "holdout_rotation_year"):
        with pytest.raises(FlashNHDatasetError, match="not in the contract population"):
            _opening_dataset(package, contract_path, trained, f"{slot}_dev", slot=slot, held=False)


def test_the_held_out_population_is_verified(package, contract_path, trained, monkeypatch):
    from src.baseline import nh_dataset
    from src.baseline.nh_dataset import FlashNHDatasetError

    def refuse(*_a, **_k):
        raise sho.SpatialHoldoutOpeningError("membership sha256 is not the promoted list's")

    monkeypatch.setattr(sho, "verify_holdout_membership", refuse)
    monkeypatch.setattr(nh_dataset, "_SEALING_VERIFICATION_CACHE", {})
    with pytest.raises(FlashNHDatasetError, match="held-out population refused"):
        _opening_dataset(package, contract_path, trained, "held_refused", slot="holdout_wy2026")


def test_the_verification_cache_keys_on_the_opening_slot(contract_path):
    from src.baseline.nh_dataset import _verified_sealing_and_population

    base = {"flashnh_split_contract": str(contract_path), "flashnh_rotation_cycle": CYCLE}
    frozen, dev = _verified_sealing_and_population(base)
    opened, held = _verified_sealing_and_population(dict(base, flashnh_sealed_opening="holdout_wy2026"))
    again, dev2 = _verified_sealing_and_population(base)
    assert frozen.opening is None and again.opening is None and opened.opening["slot"] == "holdout_wy2026"
    assert dev == dev2 and len(held) == 250 and not (held & dev) and set(HELD) <= held and set(DEV) <= dev


def test_magnitude_weights_are_neutral_in_the_opening_mode(package, contract_path, trained):
    from src.baseline import nh_magnitude_weighted_loss as mwl

    ds, _, _ = _opening_dataset(package, contract_path, trained, "magw", slot="holdout_wy2026",
                                loss=mwl.LOSS_NAME, extra=f"{mwl.STRENGTH_CONFIG_KEY}: 0.5\n")
    assert len(ds) > 0
    for basin, tensors in ds._flashnh_magnitude_tensors.items():
        a, b, inv_m = (float(tensors[k].reshape(-1)[0]) for k in mwl.SAMPLE_KEYS)
        assert (a, b, inv_m) == (0.0, 0.0, 1.0), basin
    sample = ds[0]
    assert all(k in sample for k in mwl.SAMPLE_KEYS)
    assert not (trained["train_dir"] / mwl.CONSTANTS_FILE_NAME).exists()  # nothing written, nothing read


# --------------------------------------------------------------------------- scorer

_SCORED_RUNS = itertools.count()  # short folder names (Windows path limit)


def _scored_run(tmp_path, contract_path, slot, name, *, stage=STAGE, run_root=None) -> Path:
    """A scored opening run folder in the slot's claimed staging folder (or
    under ``run_root``); ``stage=None`` leaves the stage key out."""
    run = Path(run_root if run_root is not None else _staging(slot) / "runs") / f"s{next(_SCORED_RUNS)}"
    (run / "train_data").mkdir(parents=True)
    (run / "config.yml").write_text(
        f"experiment_name: opened\ndataset: flashnh\nflashnh_split_contract: '{contract_path.as_posix()}'\n"
        f"flashnh_rotation_cycle: {CYCLE}\nflashnh_sealed_opening: {slot}\n"
        + ("" if stage is None else f"flashnh_sealed_opening_stage: {stage}\n"))
    for period, sealing in (("train", _sealing(contract_path)), ("test", _sealing(contract_path, slot))):
        (run / "train_data" / f"flashnh_split_sealing_{period}.json").write_text(
            json.dumps(dict(sealing.receipt(), period=period)))
    return run


def _write_results(run_dir, period, issue, obs, sim, basin) -> None:
    from src.baseline.nh_seed_evaluation import period_results_path

    path = period_results_path(run_dir, period, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = xr.Dataset({f"{TARGET}_obs": (("date", "time_step"), np.asarray(obs, dtype=np.float64)[:, None]),
                       f"{TARGET}_sim": (("date", "time_step"), np.asarray(sim, dtype=np.float64)[:, None])},
                      coords={"date": pd.DatetimeIndex(issue), "time_step": [0]})
    with path.open("wb") as fh:
        pickle.dump({basin: {"1h": {"xr": data}}}, fh)


def _area_samples(windows, bound) -> int:
    times = DATES[_inside(DATES, windows, bound)]
    return int((times >= PKG_START + pd.Timedelta(hours=LEAD)).sum())


@pytest.mark.parametrize("slot, basin", [("dev_wy2026", DEV[0]), ("holdout_wy2026", HELD[0])])
def test_scorer_in_the_opening_mode(package, contract_path, tmp_path, slot, basin):
    from src.baseline.nh_seed_evaluation import NHSeedEvaluationError, raw_space_metrics_for_run_period

    run = _scored_run(tmp_path, contract_path, slot, slot)
    issue = pd.date_range("2025-10-01 00:00", "2026-09-30 23:00", freq="h")
    obs = _code(issue + pd.Timedelta(hours=LEAD))
    obs[-LEAD:] = np.nan  # the last issue hours point past the opening bound
    _write_results(run, "test", issue, obs, obs * 0.9, basin)
    common = dict(run_dir=run, epoch=1, package_root=package["root"], target_variable=TARGET, lead_hours=LEAD)
    result = raw_space_metrics_for_run_period(period="test", **common)
    (row,) = result["per_basin"] if "per_basin" in result else result["per_basin_metrics"]
    s = _sealing(contract_path, slot)
    # Both populations: the area from the run's training years (Omri 2026-12-07, "Pre-2026 record").
    assert row["area_n_samples"] == _area_samples(s.frozen.training_windows, FROZEN_BOUND)

    leaked = obs.copy()
    leaked[-1] = _code([issue[-1] + pd.Timedelta(hours=LEAD)])[0]  # a WY2027 hour
    _write_results(run, "test", issue, leaked, leaked * 0.9, basin)
    with pytest.raises(NHSeedEvaluationError, match="outside the period's readable windows"):
        raw_space_metrics_for_run_period(period="test", **common)
    with pytest.raises(NHSeedEvaluationError, match="test period only"):
        raw_space_metrics_for_run_period(period="validation", **common)


# ------------------------------------------- explained-missing / eligibility reader

def test_the_eligibility_reader_does_not_mask_the_opened_test_year(package, contract_path):
    """wy_rotation_runs.read_admissible_period_targets must follow the opening's
    bound: with the frozen bound it would read the whole opened year as missing."""
    from src.baseline import wy_rotation_runs as rot

    path = package["root"] / "time_series" / f"{DEV[0]}.nc"
    s = _sealing(contract_path, "dev_wy2026")
    dates, values = rot.read_admissible_period_targets(path, sealing=s, target=TARGET, period="test")
    issue = pd.date_range("2025-10-01 00:00", OPENING_BOUND - pd.Timedelta(hours=LEAD), freq="h")
    assert pd.DatetimeIndex(dates).equals(issue)
    assert np.isfinite(values).all(), "opened test year read as missing"
    assert not (values >= SENTINEL).any(), "an hour past the opening bound was read"
    assert _decode(values).equals(issue + pd.Timedelta(hours=LEAD))

    # The held-out rotation-year slot opens the frozen assessment year: same output as the
    # frozen sealing's test read. Without an opening the validation read is unchanged.
    frozen = _sealing(contract_path)
    for period, opened in (("test", _sealing(contract_path, "holdout_rotation_year")), ("validation", frozen)):
        got = rot.read_admissible_period_targets(path, sealing=opened, target=TARGET, period=period)
        want = rot.read_admissible_period_targets(path, sealing=frozen, target=TARGET, period=period)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        assert np.isfinite(want[1]).any() and not (want[1] >= SENTINEL).any()
        assert _decode(want[1][np.isfinite(want[1])]).max() <= FROZEN_BOUND


# ------------------------------------------- only inside a claimed, unfinalised opening (must-fix 1)

def _issue_and_obs():
    issue = pd.date_range("2025-10-01 00:00", "2026-09-30 23:00", freq="h")
    obs = _code(issue + pd.Timedelta(hours=LEAD))
    obs[-LEAD:] = np.nan
    return issue, obs


def test_the_scorer_refuses_an_opening_run_outside_a_claimed_unfinalised_opening(package, contract_path,
                                                                                 tmp_path):
    from src.baseline.nh_seed_evaluation import NHSeedEvaluationError, raw_space_metrics_for_run_period

    issue, obs = _issue_and_obs()
    common = dict(epoch=1, package_root=package["root"], target_variable=TARGET, lead_hours=LEAD, period="test")
    cases = [("outside", dict(run_root=tmp_path / "loose"), "not inside the claimed staging folder"),
             ("no_stage", dict(stage=None), "without flashnh_sealed_opening_stage"),
             ("unclaimed_stage", dict(stage="stage2"), "no claimed opening"),
             ("unknown_stage", dict(stage="stage9"), "not one of the fixed stages")]
    for name, kw, match in cases:
        run = _scored_run(tmp_path, contract_path, "dev_wy2026", name, **kw)
        _write_results(run, "test", issue, obs, obs * 0.9, DEV[0])
        with pytest.raises(NHSeedEvaluationError, match=match):
            raw_space_metrics_for_run_period(run_dir=run, **common)

    # a finalised opening is not scored again (its staging folder kept here only to show the check)
    run = _scored_run(tmp_path, contract_path, "holdout_wy2026", "final")
    _write_results(run, "test", issue, obs, obs * 0.9, HELD[0])
    raw_space_metrics_for_run_period(run_dir=run, **common)
    final = _staging("holdout_wy2026").parent / sealed.FINAL_NAME
    final.mkdir()
    try:
        with pytest.raises(NHSeedEvaluationError, match="is finalised"):
            raw_space_metrics_for_run_period(run_dir=run, **common)
    finally:
        final.rmdir()


def test_the_loader_refuses_an_opening_load_outside_a_claimed_unfinalised_opening(package, contract_path, trained,
                                                                                 tmp_path):
    from src.baseline.nh_dataset import FlashNHDatasetError

    with pytest.raises(FlashNHDatasetError, match="not inside the claimed staging folder"):
        _opening_dataset(package, contract_path, trained, "loose", slot="dev_wy2026", run_root=tmp_path / "loose")
    with pytest.raises(FlashNHDatasetError, match="no claimed opening"):
        _opening_dataset(package, contract_path, trained, "stage2", slot="holdout_wy2026", stage="stage2")
    # another scope's staging folder is not this slot's
    with pytest.raises(FlashNHDatasetError, match="not inside the claimed staging folder"):
        _opening_dataset(package, contract_path, trained, "cross", slot="holdout_wy2026",
                         run_root=_staging("dev_wy2026") / "runs")


def test_a_real_claim_opens_the_loader_until_the_opening_is_finalised(package, contract_path, trained, tmp_path,
                                                                     tmp_path_factory, monkeypatch):
    """The bookkeeping module's own claim, threshold freeze and finalise
    (synthetic launch, as in test_sealed_scope_opening) with the loader."""
    from src.baseline.atomic_shard_store import sha256_path
    from src.baseline.nh_dataset import FlashNHDatasetError
    from test_sealed_scope_opening import POP, Launch

    L = Launch(tmp_path, tmp_path_factory, monkeypatch)
    scope = wo.EVALUATION_SLOTS["dev_wy2026"]["scope_id"]
    with pytest.raises(FlashNHDatasetError, match="no claimed opening"):
        _opening_dataset(package, contract_path, trained, "before_claim", slot="dev_wy2026")
    L.claim(scope)
    staging = sealed.scope_staging_dir(STAGE, scope)
    ds, frames, _ = _opening_dataset(package, contract_path, trained, "claimed", slot="dev_wy2026")
    assert sorted(frames) == sorted(DEV) and len(ds) > 0
    sealed.freeze_scope_thresholds(STAGE, scope, table_path=L.table(scope), basin_ids=POP)
    (staging / "report.json").write_text("{}", encoding="utf-8")
    outputs = {p.relative_to(staging).as_posix(): sha256_path(p) for p in staging.rglob("*") if p.is_file()}
    sealed.finalise_scope_opening(STAGE, scope, outputs=outputs)
    with pytest.raises(FlashNHDatasetError, match="no open staging folder"):
        _opening_dataset(package, contract_path, trained, "after_final", slot="dev_wy2026",
                         run_root=sealed.scope_root(STAGE, scope) / sealed.FINAL_NAME / "runs")
