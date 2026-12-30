"""Second count behind the explained-missing rule: at how many of a missing
basin's target values a forecast was possible
(``wy_rotation_runs.count_forecast_possible_targets``), its use in the final
check of a finished run and in the reader of that check's evidence.

Synthetic data only, on the builders of ``test_wy_rotation_runs`` and
``test_wy_rotation_scoring``. The gap hours are those of the real package at
the turn of WY2021/22 (2021-09-29 04:00-08:00), so with 120 h of input the
first possible issue hour of WY2022 is 2021-10-04 08:00. No real run,
prediction or package file is read.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import wy_rotation_lead_contracts as lcon
from src.baseline import wy_rotation_runs as rot
from src.baseline import wy_rotation_scoring as sc
from src.baseline import wy_rotation_split as wy
from src.baseline.wy_rotation_lead_pilot import lead_target


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("_missing_basin_run_fixtures", "test_wy_rotation_runs.py")
F = _load("_missing_basin_scoring_fixtures", "test_wy_rotation_scoring.py")
GAPS = [f"2021-09-29T{h:02d}:00:00Z" for h in range(4, 9)]
FIRST_POSSIBLE = pd.Timestamp("2021-10-04 08:00")
LAST_IMPOSSIBLE = FIRST_POSSIBLE - pd.Timedelta(hours=1)
EARLY = ["2021-10-01 00:00", "2021-10-01 01:00", "2021-10-02 13:00", "2021-10-03 05:00", str(LAST_IMPOSSIBLE)]
B1, B2, B3 = "01010101", "02020202", "03030303"
CONFIG = {"seq_length": 120, "predict_last_n": 1}
EVIDENCE_KEY = "missing_basin_forecast_possible_target_counts"


@pytest.fixture(autouse=True)
def _plain_yaml(monkeypatch):
    monkeypatch.setattr(nre, "_read_run_config", R._safe_read_run_config)


def _contract(path: Path, lead: int) -> Path:
    if lead == 6:
        return Path(wy.write_split_contract(path, wy.build_split_contract()))
    path.write_bytes(lcon.lead_contract_text(lead).encode("utf-8"))
    return path


def _target(lead: int) -> str:
    return R.TARGET if lead == 6 else lead_target(lead)


def _world(tmp_path, monkeypatch, targets: dict, *, lead=1, missing=(B1,), config=CONFIG, gaps=GAPS, epochs=(1, 2)):
    """A finished run of rotation 1 whose results lack ``missing`` in every
    epoch, and its package: ``targets`` = {basin: issue hours with a target}."""
    monkeypatch.setattr(R, "TARGET", _target(lead))
    data = tmp_path / "package"
    for basin, hours in targets.items():
        R._write_package_basin(data, basin, hours)
    if gaps is not None:
        (data / "masks").mkdir(parents=True, exist_ok=True)
        (data / sc.GAP_TIMESTAMPS_RELATIVE).write_text(json.dumps(gaps), encoding="utf-8")
    run = R._synthetic_run(tmp_path, _contract(tmp_path / "contract.json", lead), cycle=1, epochs=epochs,
                           extra_config={"data_dir": data.as_posix(), **config})
    R._drop_in_all_epochs(run, missing, epochs=epochs)
    return dict(run, lead=lead, target=_target(lead), data=data)


def _verify(run, **kw):
    return rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1, 2], population=run["basins"],
                                      target=run["target"], **kw)


def _count(run, basins, **kw):
    return rot.count_forecast_possible_targets(run["nh_run_dir"], basins, sealing=run["sealing"],
                                               target=run["target"], **kw)


# --------------------------------------------------------------------------- the final check of a finished run

@pytest.mark.parametrize("lead", (1, 3, 6, 12))
def test_a_basin_whose_every_target_had_no_possible_forecast_is_explained(tmp_path, monkeypatch, lead):
    """The case of rotation 1, 1 h: two basins with 5 values each, all before the first possible issue hour."""
    run = _world(tmp_path, monkeypatch, {B1: EARLY, B2: EARLY}, lead=lead, missing=(B1, B2))
    evidence = _verify(run)
    assert evidence["passed"], evidence["problems"]
    assert evidence["missing_basins"] == [B1, B2] and evidence["n_basins_evaluated"] == 1
    assert evidence["missing_basin_admissible_target_counts"] == {B1: 5, B2: 5}  # both counts are kept
    assert evidence[EVIDENCE_KEY] == {B1: 0, B2: 0}
    json.dumps(evidence)


@pytest.mark.parametrize("lead", (1, 3, 6, 12))
def test_one_possible_hour_is_enough_to_reject(tmp_path, monkeypatch, lead):
    run = _world(tmp_path, monkeypatch, {B1: EARLY + [str(FIRST_POSSIBLE)], B2: EARLY}, lead=lead, missing=(B1, B2))
    evidence = _verify(run)
    assert not evidence["passed"]
    assert len(evidence["problems"]) == 1 and f"{B1}=6 (forecast possible: 1)" in evidence["problems"][0]
    assert B2 not in evidence["problems"][0]
    assert evidence["missing_basin_admissible_target_counts"] == {B1: 6, B2: 5}
    assert evidence[EVIDENCE_KEY] == {B1: 1, B2: 0}


def test_a_basin_that_is_really_missing_is_rejected(tmp_path, monkeypatch):
    every = list(pd.date_range("2021-10-01", "2022-09-30 23:00", freq="h"))
    evidence = _verify(_world(tmp_path, monkeypatch, {B1: every}))
    impossible = int((FIRST_POSSIBLE - pd.Timestamp("2021-10-01")) / pd.Timedelta(hours=1))
    assert not evidence["passed"]
    assert evidence["missing_basin_admissible_target_counts"] == {B1: 8759}
    assert evidence[EVIDENCE_KEY] == {B1: 8759 - impossible}


def test_absence_from_the_results_is_not_evidence(tmp_path, monkeypatch):
    """The count is the same whether the basin is in the results, missing, or no result exists at all."""
    run = _world(tmp_path, monkeypatch, {B1: EARLY + ["2022-03-01 12:00"]}, missing=())
    want = {B1: 1}
    assert _count(run, [B1]) == want
    R._drop_in_all_epochs(run, {B1})
    assert _count(run, [B1]) == want
    for e in (1, 2):
        rot.results_pickle_path(run["nh_run_dir"], e).unlink()
    assert _count(run, [B1]) == want


def test_without_a_listed_gap_the_same_targets_reject(tmp_path, monkeypatch):
    evidence = _verify(_world(tmp_path, monkeypatch, {B1: EARLY}, gaps=["2019-06-01T00:00:00Z"]))
    assert not evidence["passed"] and evidence[EVIDENCE_KEY] == {B1: 5}


def test_the_runs_own_input_length_decides(tmp_path, monkeypatch):
    """With 24 h of input the gap has no effect after 2021-09-30 08:00, so all five hours were possible."""
    evidence = _verify(_world(tmp_path, monkeypatch, {B1: EARLY}, config={"seq_length": 24, "predict_last_n": 1}))
    assert not evidence["passed"] and evidence[EVIDENCE_KEY] == {B1: 5}


def test_a_missing_set_that_differs_between_epochs_still_fails(tmp_path, monkeypatch):
    run = _world(tmp_path, monkeypatch, {B1: EARLY})
    R._write_results(run["nh_run_dir"], 2, run["basins"], run["dates"])
    evidence = _verify(run)
    assert not evidence["passed"] and any("differs between epochs" in p for p in evidence["problems"])


# --------------------------------------------------------------------------- a count that cannot be made rejects

@pytest.mark.parametrize("damage", ["no_gap_file", "broken_gap_file", "gap_file_not_a_list", "off_grid_gap",
                                    "no_seq_length", "seq_length_text", "seq_length_true", "seq_length_zero",
                                    "no_predict_last_n", "predict_last_n_2", "predict_last_n_true"])
def test_a_failed_second_count_rejects_and_keeps_the_first(tmp_path, monkeypatch, damage):
    config = {"no_seq_length": {"predict_last_n": 1}, "seq_length_text": {"seq_length": "120", "predict_last_n": 1},
              "seq_length_true": {"seq_length": True, "predict_last_n": 1},
              "seq_length_zero": {"seq_length": 0, "predict_last_n": 1}, "no_predict_last_n": {"seq_length": 120},
              "predict_last_n_2": {"seq_length": 120, "predict_last_n": 2},
              "predict_last_n_true": {"seq_length": 120, "predict_last_n": True}}.get(damage, CONFIG)
    gaps = {"no_gap_file": None, "gap_file_not_a_list": {"a": 1},
            "off_grid_gap": ["2021-10-02T04:30:00Z"]}.get(damage, GAPS)
    run = _world(tmp_path, monkeypatch, {B1: EARLY}, config=config, gaps=gaps)
    if damage == "broken_gap_file":
        (run["data"] / sc.GAP_TIMESTAMPS_RELATIVE).write_text('["2021-09-29T04', encoding="utf-8")
    evidence = _verify(run)
    assert not evidence["passed"]
    assert any("count of targets with a possible forecast failed" in p for p in evidence["problems"])
    assert any(f"{B1}=5 (forecast possible: None)" in p for p in evidence["problems"])
    assert evidence["missing_basins"] == [B1] and evidence[EVIDENCE_KEY] == {}
    assert evidence["missing_basin_admissible_target_counts"] == {B1: 5}


@pytest.mark.parametrize("second", [{B1: None}, {}, {B1: -1}, {B1: 2}, {B1: False}, {B1: 0.0}, {B1: "0"}, None])
def test_an_unusable_second_count_rejects(tmp_path, monkeypatch, second):
    run = _world(tmp_path, monkeypatch, {B1: EARLY})
    evidence = _verify(run, forecast_possible_counter=lambda *a, **k: second)
    assert not evidence["passed"] and any(f"{B1}=5" in p for p in evidence["problems"])


def test_a_failed_first_count_rejects_without_a_second(tmp_path, monkeypatch):
    run = _world(tmp_path, monkeypatch, {B1: EARLY})
    (run["data"] / "time_series" / f"{B1}.nc").unlink()

    def never(*a, **k):
        raise AssertionError("no first count, nothing to explain")

    evidence = _verify(run, forecast_possible_counter=never)
    assert not evidence["passed"] and any("missing-basin count failed" in p for p in evidence["problems"])
    with pytest.raises(rot.WyRotationRunsError, match="expected one NetCDF"):
        _count(run, [B1])


def test_the_package_start_is_refused_when_the_loader_would_differ(tmp_path, monkeypatch):
    """WY2021 only: the two history rules agree only if the package's first hour is a listed gap."""
    run = _world(tmp_path, monkeypatch, {B1: EARLY})
    with pytest.raises(rot.WyRotationRunsError, match="package start"):
        _count(run, [B1], period="test")
    (run["data"] / sc.GAP_TIMESTAMPS_RELATIVE).write_text(json.dumps(["2020-10-14T00:00:00Z"] + GAPS))
    assert _count(run, [B1], period="test") == {B1: 0}  # the file holds no WY2021 target


@pytest.mark.parametrize("n, possible, want", [
    (0, 0, True), (0, None, True), (5, 0, True), (5, 1, False), (5, None, False), (None, None, False),
    (None, 0, False), (-1, 0, False), (0, 1, False), (5, -1, False), (True, 0, False), (5, False, False),
    (0.0, 0, False), ("0", 0, False)])
def test_the_rule_for_one_basin(n, possible, want):
    assert rot.missing_basin_explained(n, possible) is want


# --------------------------------------------------------------------------- runs that already passed

def test_basins_without_any_target_pass_as_before_and_need_no_gap_file(tmp_path, monkeypatch):
    """All missing basins of the finished 6 h runs are of this kind: same result, and no new input is read."""
    run = _world(tmp_path, monkeypatch, {B1: [], B2: ["2021-09-30 18:00", "2022-10-02 00:00"]}, lead=6,
                 missing=(B1, B2), config={}, gaps=None)
    evidence = _verify(run)
    assert evidence["passed"], evidence["problems"]
    assert evidence["missing_basin_admissible_target_counts"] == {B1: 0, B2: 0} == evidence[EVIDENCE_KEY]


def test_a_run_without_missing_basins_makes_no_count(tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("no missing basin, no read")

    run = _world(tmp_path, monkeypatch, {}, missing=(), config={}, gaps=None)
    evidence = _verify(run, missing_basin_counter=never, forecast_possible_counter=never)
    assert evidence["passed"] and evidence["missing_basins"] == [] and evidence[EVIDENCE_KEY] == {}


# --------------------------------------------------------------------------- the scorer reads the evidence

@pytest.fixture(scope="module")
def scored_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("scored")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(nre, "_read_run_config", F._safe_read_run_config)
        return F.make_run(root, _contract(root / "contract.json", 6), name="base")


_OLD = object()


@pytest.mark.parametrize("n, possible, ok", [
    (0, _OLD, True), (5, _OLD, False),  # evidence written before the second count: the old rule
    (0, 0, True), (5, 0, True), (5, 1, False), (5, None, False), (None, 0, False)])
def test_the_scorer_applies_the_same_rule_to_the_evidence(scored_run, n, possible, ok):
    path = scored_run / sc.EVIDENCE_NAME
    before = path.read_bytes()
    record = dict(json.loads(before), missing_basin_admissible_target_counts={F.MISSING: n})
    if possible is not _OLD:
        record[EVIDENCE_KEY] = {F.MISSING: possible}
    try:
        path.write_text(json.dumps(record), encoding="utf-8")
        if ok:
            assert F.MISSING in sc._load_run_inputs(scored_run, F.POP, len(F.EPOCHS))["missing"]
        else:
            with pytest.raises(sc.WyRotationScoringError, match="G1: missing basin"):
                sc._load_run_inputs(scored_run, F.POP, len(F.EPOCHS))
    finally:
        path.write_bytes(before)


# --------------------------------------------------------------------------- the count equals NH's own admission

@pytest.mark.parametrize("lead", (1, 3, 12))
def test_the_count_equals_the_samples_the_real_loader_admits(tmp_path, monkeypatch, lead):
    """``FlashNHDataset`` itself, sealed for rotation 1 with 120 h of input: samples per basin of the
    epoch-choice year (WY2022) and the test year (WY2021, package start), against the count."""
    pytest.importorskip("neuralhydrology")
    monkeypatch.undo()  # NH's own config reader
    from src.baseline.nh_dataset import FlashNHDataset
    from src.baseline.nh_register import register_flashnh_dataset

    seal = _load("_missing_basin_seal_fixtures", "test_nh_split_sealing.py")
    register_flashnh_dataset()
    a, b = seal.BASINS
    target, dates = lead_target(lead), seal.DATES
    base = tmp_path / "pkg"
    base.mkdir()
    gap_times = list(pd.date_range("2020-10-14", periods=21, freq="h")) + [pd.Timestamp(g[:-1]) for g in GAPS] \
        + [pd.Timestamp("2022-04-05 06:00")]
    rain = np.arange(len(dates), dtype=float) % 7
    rain[dates.isin(gap_times)] = np.nan
    cfg_path = seal.build_synthetic_package(
        base, basins=[a, b], seq_length=120, lead_hours=lead, coordinate_name="time",
        dynamic_input_values={seal.FORCING: {x: rain for x in (a, b)}}, research_start=str(seal.PKG_START),
        n_hours=len(dates), declared_gap_hours=[dates.get_loc(t) for t in gap_times])
    rng = np.random.default_rng(lead)
    values = {}
    for x in (a, b):
        q = rng.random(len(dates))
        q[(dates > pd.Timestamp("2025-09-30 23:00") - pd.Timedelta(hours=lead))] = np.nan
        if x == a:  # only hours without a possible forecast before WY2023
            keep = dates.isin(pd.DatetimeIndex(EARLY)) | dates.isin(pd.date_range("2020-10-14", periods=30, freq="h"))
            q[(dates < "2022-10-01") & ~keep] = np.nan
        else:
            q[rng.random(len(dates)) < 0.3] = np.nan
            q[dates.isin([FIRST_POSSIBLE, LAST_IMPOSSIBLE])] = 0.5
        values[x] = q
        xr.Dataset({seal.FORCING: ("time", rain), target: ("time", q)}, coords={"time": dates}).to_netcdf(
            base / "time_series" / f"{x}.nc")
    text, n = re.subn(rf"qobs_lead0*{lead}\b", target, cfg_path.read_text())
    assert n == 1
    text = re.sub(r"^loss:.*$", "loss: NSE", text, flags=re.M)
    cfg = seal._config({"root": base, "cfg_text": text}, _contract(tmp_path / "contract.json", lead), tmp_path, "c1",
                       cycle=1)
    run_dir = tmp_path / "nh_run"
    run_dir.mkdir()
    (run_dir / "config.yml").write_text((tmp_path / "cfg_c1.yml").read_text())
    sealing = nre.read_run_rotation_sealing(run_dir)
    train = FlashNHDataset(cfg=cfg, is_train=True, period="train", scaler={})
    for period in ("validation", "test"):
        ds = FlashNHDataset(cfg=cfg, is_train=False, period=period, scaler=train.scaler)
        got = {x: 0 for x in (a, b)}
        for x, _ in ds.lookup_table.values():
            got[x] += 1
        assert rot.count_forecast_possible_targets(run_dir, [a, b], sealing=sealing, target=target,
                                                   period=period) == got
        assert got[a] == 0 and got[b] > 4000
