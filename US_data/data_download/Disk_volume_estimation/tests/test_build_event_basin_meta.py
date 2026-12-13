"""Refusal paths and the happy path of scripts/build_event_basin_meta.py, on small synthetic files (no real data)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline import wy_rotation_split as wy

_SPEC = importlib.util.spec_from_file_location(
    "build_event_basin_meta", Path(__file__).resolve().parents[1] / "scripts" / "build_event_basin_meta.py")
bm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bm)

IDS = ["01010101", "03030303", "05050505", "07070707"]


def _inputs(tmp_path, ids=IDS):
    attrs = pd.DataFrame({"STAID": ids, "HUC02": ["01", "03", "05", "10L"][:len(ids)],
                          "DRAIN_SQKM": [120.0, 800.0, 60.0, 35.5][:len(ids)]})
    attrs.to_csv(tmp_path / "attrs.csv", index=False)
    # the static table is indexed by gauge_id and also holds a holdout basin, as the real one does
    static = pd.DataFrame({"frac_snow": [0.1, 0.0, 0.5, 0.2, 0.9], "DRAIN_SQKM": [120.0, 800.0, 60.0, 35.5, 10.0]},
                          index=pd.Index(IDS + ["09090909"], name="gauge_id"))
    static.to_parquet(tmp_path / "static.parquet")
    (tmp_path / "dev.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return tmp_path / "attrs.csv", tmp_path / "static.parquet", tmp_path / "dev.txt"


def _build(tmp_path, attrs, static, dev, **kw):
    kw.setdefault("expected_count", len(IDS))
    return bm.build(attrs, static, dev, tmp_path / "out", **kw)


def test_builds_exactly_the_development_basins_with_source_hashes(tmp_path):
    m = _build(tmp_path, *_inputs(tmp_path))
    out = pd.read_csv(tmp_path / "out" / "basin_meta.csv", dtype={"STAID": str, "HUC02": str})
    assert list(out.columns) == ["STAID", "HUC02", "DRAIN_SQKM", "frac_snow"]
    assert out.STAID.tolist() == IDS and "09090909" not in set(out.STAID)       # the holdout row is not carried
    assert out.HUC02.tolist() == ["01", "03", "05", "10L"]
    assert m["n_snow_ge_0.3"] == 1 and m["report"]["n_area_differs_from_parquet"] == 0
    assert {"attrs", "static_attributes_parquet", "development_list"} <= set(m["sources"])
    assert json.loads((tmp_path / "out" / "basin_meta_manifest.json").read_text())["n_basins"] == 4


def test_refuses_a_basin_missing_from_the_attribute_table(tmp_path):
    attrs, static, dev = _inputs(tmp_path)
    pd.read_csv(attrs, dtype=str).iloc[:3].to_csv(attrs, index=False)
    with pytest.raises(SystemExit, match="07070707"):
        _build(tmp_path, attrs, static, dev)


@pytest.mark.parametrize("edit", ["zero", "negative", "nan_area", "blank_huc", "space_huc"])
def test_refuses_a_blank_or_non_positive_area_or_a_blank_huc02(tmp_path, edit):
    attrs, static, dev = _inputs(tmp_path)
    a = pd.read_csv(attrs, dtype={"STAID": str, "HUC02": str})
    if edit == "zero":
        a.loc[1, "DRAIN_SQKM"] = 0.0
    elif edit == "negative":
        a.loc[1, "DRAIN_SQKM"] = -5.0
    elif edit == "nan_area":
        a.loc[1, "DRAIN_SQKM"] = np.nan
    elif edit == "blank_huc":
        a.loc[1, "HUC02"] = np.nan
    else:
        a.loc[1, "HUC02"] = "  "
    a.to_csv(attrs, index=False)
    with pytest.raises(SystemExit, match="03030303"):
        _build(tmp_path, attrs, static, dev)


def test_refuses_a_missing_frac_snow(tmp_path):
    attrs, static, dev = _inputs(tmp_path)
    s = pd.read_parquet(static)
    s.loc["05050505", "frac_snow"] = np.nan
    s.to_parquet(static)
    with pytest.raises(SystemExit, match="05050505"):
        _build(tmp_path, attrs, static, dev)
    s = pd.read_parquet(static).drop(columns=["frac_snow"])
    s.to_parquet(static)
    with pytest.raises(SystemExit, match="frac_snow"):
        _build(tmp_path, attrs, static, dev)


def test_refuses_a_basin_missing_from_the_static_table(tmp_path):
    attrs, static, dev = _inputs(tmp_path)
    pd.read_parquet(static).drop(index="07070707").to_parquet(static)
    with pytest.raises(SystemExit, match="07070707"):
        _build(tmp_path, attrs, static, dev)


def test_refuses_duplicate_ids_in_the_list_the_attribute_table_and_the_static_table(tmp_path):
    attrs, static, dev = _inputs(tmp_path)
    dev.write_text("\n".join(IDS + ["01010101"]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate ids.*01010101"):
        _build(tmp_path, attrs, static, dev, expected_count=5)
    attrs, static, dev = _inputs(tmp_path)
    a = pd.read_csv(attrs, dtype=str)
    pd.concat([a, a.iloc[[0]]]).to_csv(attrs, index=False)
    with pytest.raises(SystemExit, match="duplicate STAID"):
        _build(tmp_path, attrs, static, dev)
    attrs, static, dev = _inputs(tmp_path)
    s = pd.read_parquet(static)
    pd.concat([s, s.iloc[[0]]]).to_parquet(static)
    with pytest.raises(SystemExit, match="duplicate basin ids"):
        _build(tmp_path, attrs, static, dev)


def test_refuses_a_list_of_the_wrong_size(tmp_path):
    attrs, static, dev = _inputs(tmp_path)
    with pytest.raises(SystemExit, match="holds 4 ids, expected 2307"):
        bm.build(attrs, static, dev, tmp_path / "out", expected_count=2307)


def test_refuses_a_list_that_is_not_the_contracts_development_set(tmp_path, monkeypatch):
    attrs, static, dev = _inputs(tmp_path)
    monkeypatch.setattr(wy, "load_split_contract", lambda p: {"x": 1})
    contract = tmp_path / "contract.json"
    contract.write_text("{}", encoding="utf-8")
    # the contract's set lacks 07070707 and holds 09090909: both are named
    monkeypatch.setattr(wy, "verify_basin_population", lambda c, root: IDS[:3] + ["09090909"])
    with pytest.raises(SystemExit, match=r"not in the contract \['07070707'\].*missing from the list \['09090909'\]"):
        _build(tmp_path, attrs, static, dev, split_contract=contract, project_root=tmp_path)
    # a list that equals the contract's set passes
    monkeypatch.setattr(wy, "verify_basin_population", lambda c, root: list(reversed(IDS)))
    assert _build(tmp_path, attrs, static, dev, split_contract=contract, project_root=tmp_path)[
        "development_list_checked_against_contract"]
    with pytest.raises(SystemExit, match="--project-root"):
        _build(tmp_path, attrs, static, dev, split_contract=contract)


def test_refuses_a_list_holding_a_holdout_basin_even_if_the_contract_agrees(tmp_path, monkeypatch):
    attrs, static, dev = _inputs(tmp_path)
    cfg = tmp_path / "config" / "stage1_baseline_splits_v001"
    cfg.mkdir(parents=True)
    (cfg / "spatial_holdout_nonca.txt").write_text("05050505\n", encoding="utf-8")
    contract = tmp_path / "contract.json"
    contract.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(wy, "load_split_contract", lambda p: {})
    monkeypatch.setattr(wy, "verify_basin_population", lambda c, root: list(IDS))
    with pytest.raises(SystemExit, match=r"holdout / sealed basins: \['05050505'\]"):
        _build(tmp_path, attrs, static, dev, split_contract=contract, project_root=tmp_path)


def _contract_fixture(tmp_path, monkeypatch):
    attrs, static, dev = _inputs(tmp_path)
    cfg = tmp_path / "config" / "stage1_baseline_splits_v001"
    cfg.mkdir(parents=True)
    contract = tmp_path / "contract.json"
    contract.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(wy, "load_split_contract", lambda p: {})
    monkeypatch.setattr(wy, "verify_basin_population", lambda c, root: list(IDS))
    return attrs, static, dev, cfg, contract


def test_time_slice_lists_equal_to_the_development_list_do_not_stop_the_build(tmp_path, monkeypatch):
    """temporal_test.txt / validation.txt hold the development basins by design (time slices, not basin holdouts)."""
    attrs, static, dev, cfg, contract = _contract_fixture(tmp_path, monkeypatch)
    for name in ("temporal_test.txt", "validation.txt"):
        (cfg / name).write_text("\n".join(IDS) + "\n", encoding="utf-8")
    m = _build(tmp_path, attrs, static, dev, split_contract=contract, project_root=tmp_path)
    assert m["development_list_checked_against_contract"]


@pytest.mark.parametrize("name", list(bm.HOLDOUT_LISTS))
def test_every_basin_holdout_list_overlapping_the_development_list_still_stops(tmp_path, monkeypatch, name):
    attrs, static, dev, cfg, contract = _contract_fixture(tmp_path, monkeypatch)
    (cfg / "temporal_test.txt").write_text("\n".join(IDS) + "\n", encoding="utf-8")
    (cfg / name).write_text("07070707\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"holdout / sealed basins: \['07070707'\]"):
        _build(tmp_path, attrs, static, dev, split_contract=contract, project_root=tmp_path)


def test_holdout_lists_exclude_the_development_time_slices():
    assert set(bm.HOLDOUT_LISTS) == {"spatial_holdout_nonca.txt", "california_all.txt", "california_holdout.txt",
                                     "california_finetune_train.txt"}
