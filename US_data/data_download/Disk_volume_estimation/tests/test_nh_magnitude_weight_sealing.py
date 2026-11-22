"""Water-year rotation arm 2: weight constants come only from training observations.

Spec: ``docs/wy_rotation_metric_spec_v001.md`` §3a-3d, route (i). Code under
test: the arm-2 parts of ``src/baseline/nh_dataset.py`` (``FlashNHDataset``
under ``loss: flashnh_magnitude_weighted_nse``) and their use by NH's trainer
and tester.

Synthetic package over the real WY dates and the two real development basins of
``tests/test_nh_split_sealing.py`` (same sealing sentinel: observations later
than the contract's upper bound hold 1e6). Basin ``01019000`` has a skewed flow
series with rare spikes (so the cap c = 5 binds); basin ``01022500`` is dry
(all observations 0, so Q98 = 0). The sealing proof: a second package in which
every observation outside the cycle's **training** readable windows is changed
(x1000 + 3) gives the same constants (identical except the package manifest
sha256 the file is bound to, which must differ), while the checkpoint- and
assessment-year datasets of that package do see the changed values.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from src.baseline import nh_magnitude_weighted_loss as mwl
from src.baseline import wy_rotation_split as wy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nh_synthetic import build_synthetic_package, prepare_run_dirs  # noqa: E402
from test_nh_split_sealing import (  # noqa: E402 -- shared synthetic-package helpers, not fixtures
    BASINS, BOUND, CYCLES, DATES, FORCING, GAP, LEAD, OBS_VARIABLES, PKG_END, PKG_START, SENTINEL, TARGET,
    UNKNOWN, SEQ, _code, _forcing, _inside, _offset, _render_dates,
)

WET, DRY = BASINS
STRENGTH = 2.0
TEST_CYCLES = (1, 4)


def _wet_values(obs_times) -> np.ndarray:
    code = _code(obs_times)
    values = (code % 97) / 97.0 + 0.01 * (code % 13)
    values[(code % 401) == 0] = 40.0  # rare spikes, well above c * Q98
    return values


def _obs_column(basin: str, offset: int, perturb_outside=None) -> np.ndarray:
    obs_times = DATES + pd.Timedelta(hours=offset)
    out = _wet_values(obs_times) if basin == WET else np.zeros(len(DATES))
    if perturb_outside is not None:
        outside = ~_inside(obs_times, perturb_outside)
        out[outside] = out[outside] * 1000.0 + 3.0
    out[obs_times > BOUND] = SENTINEL
    out[obs_times > PKG_END] = np.nan
    return out


def _write_basin_file(path: Path, basin: str, perturb_outside=None) -> None:
    data = {FORCING: _forcing(), GAP: np.zeros(len(DATES)), UNKNOWN: np.full(len(DATES), SENTINEL)}
    for name in OBS_VARIABLES:
        data[name] = _obs_column(basin, _offset(name), perturb_outside)
    xr.Dataset({k: ("time", v) for k, v in data.items()}, coords={"time": DATES}).to_netcdf(path)


def _write_package_manifest(base: Path) -> None:
    """A package manifest like package_builder's: a sha256 per basin file."""
    entries = [{"basin_id": b, "relative_path": f"time_series/{b}.nc",
                "sha256": hashlib.sha256((base / "time_series" / f"{b}.nc").read_bytes()).hexdigest()}
               for b in BASINS]
    (base / "manifests").mkdir(exist_ok=True)
    (base / "manifests" / "package_manifest.json").write_text(
        json.dumps({"per_basin_time_series": entries}, indent=2, sort_keys=True), encoding="utf-8")


def _manifest_sha(root: Path) -> str:
    return hashlib.sha256((Path(root) / "manifests" / "package_manifest.json").read_bytes()).hexdigest()


def _package(base: Path, perturb_outside=None) -> dict:
    cfg_path = build_synthetic_package(
        base, basins=list(BASINS), seq_length=SEQ, lead_hours=LEAD, coordinate_name="time",
        dynamic_input_values={FORCING: {b: _forcing() for b in BASINS}},
        research_start=str(PKG_START), n_hours=len(DATES))
    for b in BASINS:
        _write_basin_file(base / "time_series" / f"{b}.nc", b, perturb_outside)
    _write_package_manifest(base)
    text = cfg_path.read_text()
    text, n = re.subn(rf"qobs_lead{LEAD}\b", TARGET, text)
    assert n == 1
    text, n = re.subn(r"^loss:.*$", f"loss: {mwl.LOSS_NAME}", text, flags=re.M)
    assert n == 1
    return {"root": base, "cfg_text": text}


def _config(package, contract_path, tmp_dir: Path, tag: str, *, cycle: int, strength=STRENGTH, extra=""):
    from neuralhydrology.utils.config import Config

    text = _render_dates(package["cfg_text"], wy.cycle_nh_dates(CYCLES[cycle]))
    text += (f"\nsave_train_data: True\nflashnh_split_contract: '{Path(contract_path).as_posix()}'\n"
             f"flashnh_rotation_cycle: {cycle}\n{mwl.STRENGTH_CONFIG_KEY}: {strength}\n{extra}")
    path = tmp_dir / f"cfg_{tag}.yml"
    path.write_text(text)
    cfg = Config(path)
    prepare_run_dirs(cfg, tmp_dir, tag)
    return cfg


def _train_windows(cycle: int):
    return wy.readable_observation_windows(CYCLES[cycle], "train")


@pytest.fixture(scope="module")
def contract_path(tmp_path_factory) -> Path:
    return wy.write_split_contract(tmp_path_factory.mktemp("contract") / "split_contract_v001.json",
                                   wy.build_split_contract())


@pytest.fixture(scope="module")
def packages(tmp_path_factory) -> dict:
    out = {"clean": _package(tmp_path_factory.mktemp("pkg_clean"))}
    for c in TEST_CYCLES:
        out[("perturbed", c)] = _package(tmp_path_factory.mktemp(f"pkg_pert_c{c}"), _train_windows(c))
    return out


@pytest.fixture(scope="module")
def built(packages, contract_path, tmp_path_factory):
    """Lazily build and cache FlashNHDataset per (package, cycle, period),
    recording the pre-normalisation xarray and every weight-constant
    computation (``basin_weight_constants``) made while building."""
    from src.baseline.nh_dataset import FlashNHDataset
    from src.baseline.nh_register import register_flashnh_dataset

    register_flashnh_dataset()
    tmp = tmp_path_factory.mktemp("mw_runs")
    cache, cfgs = {}, {}

    def get(pkg_key, cycle: int, period: str) -> dict:
        key = (pkg_key, cycle, period)
        if key in cache:
            return cache[key]
        scaler = {} if period == "train" else get(pkg_key, cycle, "train")["dataset"].scaler
        if (pkg_key, cycle) not in cfgs:
            tag = f"{'p' if pkg_key != 'clean' else 'c'}{cycle}"
            cfgs[(pkg_key, cycle)] = _config(packages[pkg_key], contract_path, tmp, tag, cycle=cycle)
        raw, computed = [], []
        orig_xr = FlashNHDataset._load_or_create_xarray_dataset
        orig_constants = mwl.basin_weight_constants

        def xr_spy(self):
            out = orig_xr(self)
            raw.append(out.copy(deep=True))
            return out

        def constants_spy(values, strength, cap=mwl.WEIGHT_CAP):
            computed.append(np.asarray(values).size)
            return orig_constants(values, strength, cap)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(FlashNHDataset, "_load_or_create_xarray_dataset", xr_spy)
            mp.setattr(mwl, "basin_weight_constants", constants_spy)
            ds = FlashNHDataset(cfg=cfgs[(pkg_key, cycle)], is_train=(period == "train"), period=period,
                                scaler=scaler)
        cache[key] = {"dataset": ds, "raw": raw[0], "computed": computed, "cfg": cfgs[(pkg_key, cycle)]}
        return cache[key]

    return get


def _constants_path(entry) -> Path:
    return Path(entry["cfg"].train_dir) / mwl.CONSTANTS_FILE_NAME


def _saved(entry) -> dict:
    return json.loads(_constants_path(entry).read_text(encoding="utf-8"))


def _wet_train_targets(entry) -> np.ndarray:
    values = entry["raw"][TARGET].transpose("basin", "date").sel(basin=WET).values.astype(np.float64)
    return values[np.isfinite(values)]


# --------------------------------------------------------------------------- training constants

@pytest.mark.parametrize("cycle", TEST_CYCLES)
def test_training_writes_constants_with_the_receipt_fields(built, cycle):
    entry = built("clean", cycle, "train")
    saved = _saved(entry)
    from src.baseline.nh_dataset import SPLIT_SEALING_RECEIPT_TEMPLATE

    receipt = json.loads((Path(entry["cfg"].train_dir)
                          / SPLIT_SEALING_RECEIPT_TEMPLATE.format(period="train")).read_text(encoding="utf-8"))
    assert saved["period"] == "train" and saved["loss"] == mwl.LOSS_NAME
    assert saved["strength_lambda"] == STRENGTH and saved["cap"] == 5.0
    assert saved["quantile"] == 0.98 and saved["quantile_method"] == "linear"
    assert saved["rotation_cycle"] == cycle and saved["target_variable"] == TARGET
    assert saved["n_basins"] == 2 and saved["dry_basins"] == [DRY] and saved["no_finite_target_basins"] == []
    wet = saved["basins"][WET]
    assert wet["status"] == "weighted" and wet["q98"] > 0 and wet["n_capped"] > 0
    assert 0 < wet["capped_fraction"] < 0.01
    assert saved["basins"][DRY] == {"status": "dry", "q98": 0.0, "mean_weight": 1.0,
                                    "n_finite": saved["basins"][DRY]["n_finite"], "n_capped": 0,
                                    "capped_fraction": 0.0}
    realised = saved["realised_mean_weight_over_sampled_hours"]
    assert realised["n_sampled_loss_hours"] > 0 and np.isfinite(realised["pooled"])  # reported, not tested
    for key in ("contract_id", "contract_checksum_sha256", "rotation_cycle", "lead_hours"):
        assert receipt[key] == saved[key], key
    assert saved["train_readable_observation_windows"] == receipt["readable_observation_windows"]["train"]
    assert saved["experiment_name"] == entry["cfg"].experiment_name
    assert saved["data_package_manifest_sha256"] == _manifest_sha(entry["cfg"].data_dir)


@pytest.mark.parametrize("cycle", TEST_CYCLES)
def test_mean_weight_is_one_over_the_finite_blanked_training_targets(built, cycle):
    entry = built("clean", cycle, "train")
    saved = _saved(entry)["basins"][WET]
    q = _wet_train_targets(entry)
    assert q.size == saved["n_finite"] > 0
    assert saved["q98"] == float(np.quantile(q, 0.98, method="linear"))
    w = (1 + STRENGTH * np.minimum(q / saved["q98"], 5.0)) / saved["mean_weight"]
    assert w.mean() == pytest.approx(1.0, abs=1e-12)
    # the series is the blanked one: every finite training target has its observation inside the train windows
    dates = pd.DatetimeIndex(entry["raw"]["date"].values)
    values = entry["raw"][TARGET].transpose("basin", "date").sel(basin=WET).values
    obs_times = dates[np.isfinite(values)] + pd.Timedelta(hours=LEAD)
    assert _inside(obs_times, _train_windows(cycle)).all()


@pytest.mark.parametrize("cycle", TEST_CYCLES)
def test_no_checkpoint_or_assessment_observation_enters_a_weight(built, cycle):
    clean = built("clean", cycle, "train")
    perturbed = built(("perturbed", cycle), cycle, "train")
    a, b = _saved(clean), _saved(perturbed)
    # the files are bound to their own (different) package manifests ...
    assert a.pop("data_package_manifest_sha256") != b.pop("data_package_manifest_sha256")
    # ... and are otherwise identical: no non-training observation enters a constant
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    # not vacuous: the evaluation periods of the perturbed package read the changed observations
    for period in ("validation", "test"):
        a = built("clean", cycle, period)["raw"][TARGET].sel(basin=WET).values.astype(np.float64)
        b = built(("perturbed", cycle), cycle, period)["raw"][TARGET].sel(basin=WET).values.astype(np.float64)
        both = np.isfinite(a) & np.isfinite(b)
        assert both.sum() > 0 and not np.array_equal(a[both], b[both]), period


# --------------------------------------------------------------------------- evaluation reuse

@pytest.mark.parametrize("period", ["validation", "test"])
def test_evaluation_datasets_reuse_the_saved_training_constants(built, period):
    cycle = TEST_CYCLES[0]
    train = built("clean", cycle, "train")
    evaluation = built("clean", cycle, period)
    assert train["computed"] and evaluation["computed"] == []  # never recomputed outside training
    assert evaluation["dataset"]._flashnh_magnitude_constants == _saved(train)
    for basin in BASINS:
        for k in mwl.SAMPLE_KEYS:
            assert torch.equal(evaluation["dataset"]._flashnh_magnitude_tensors[basin][k],
                               train["dataset"]._flashnh_magnitude_tensors[basin][k])
    sample = evaluation["dataset"][0]
    assert all(sample[k].shape == (1, 1) for k in (*mwl.SAMPLE_KEYS, "per_basin_target_stds"))


def test_samples_carry_the_weight_tensors_that_reproduce_q_over_q98(built):
    entry = built("clean", TEST_CYCLES[0], "train")
    ds, saved = entry["dataset"], _saved(entry)
    target = TARGET
    center = float(ds.scaler["xarray_feature_center"][target])
    scale = float(ds.scaler["xarray_feature_scale"][target])
    for item in range(0, len(ds), max(1, len(ds) // 50)):
        sample = ds[item]
        basin = ds.lookup_table[item][0]
        y = sample["y"][-1:, 0]
        if not torch.isfinite(y).all():
            continue
        ratio = sample[mwl.RATIO_SCALE_KEY][0, 0] * y + sample[mwl.RATIO_OFFSET_KEY][0, 0]
        q98 = saved["basins"][basin]["q98"]
        if q98:
            expected = (float(y) * scale + center) / q98
            assert float(ratio) == pytest.approx(expected, rel=1e-4, abs=1e-5)
            assert float(sample[mwl.INV_MEAN_KEY]) == pytest.approx(1 / saved["basins"][basin]["mean_weight"])
        else:
            assert float(ratio) == 0.0 and float(sample[mwl.INV_MEAN_KEY]) == 1.0


def test_evaluation_fails_closed_without_matching_training_constants(built, packages, contract_path, tmp_path):
    from src.baseline.nh_dataset import FlashNHDataset, FlashNHDatasetError

    cycle = TEST_CYCLES[0]
    train = built("clean", cycle, "train")
    scaler = train["dataset"].scaler

    missing = _config(packages["clean"], contract_path, tmp_path, "missing", cycle=cycle)
    with pytest.raises(FlashNHDatasetError, match="not found"):
        FlashNHDataset(cfg=missing, is_train=False, period="validation", scaler=scaler)

    other = _config(packages["clean"], contract_path, tmp_path, "other_lambda", cycle=cycle, strength=8.0)
    shutil.copy(_constants_path(train), Path(other.train_dir) / mwl.CONSTANTS_FILE_NAME)
    with pytest.raises(FlashNHDatasetError, match="strength_lambda"):
        FlashNHDataset(cfg=other, is_train=False, period="test", scaler=scaler)

    not_train = _config(packages["clean"], contract_path, tmp_path, "not_train", cycle=cycle)
    saved = _saved(train)
    saved["period"] = "validation"
    (Path(not_train.train_dir) / mwl.CONSTANTS_FILE_NAME).write_text(json.dumps(saved))
    with pytest.raises(FlashNHDatasetError, match="not a training"):
        FlashNHDataset(cfg=not_train, is_train=False, period="validation", scaler=scaler)


def test_evaluation_fails_closed_for_another_run_or_data_package(built, packages, contract_path, tmp_path):
    """The constants are bound to the run (experiment_name) and the data (package
    manifest sha256): a copied constants file is refused for another experiment
    or a package whose manifest differs."""
    from src.baseline.nh_dataset import FlashNHDataset, FlashNHDatasetError

    cycle = TEST_CYCLES[0]
    train = built("clean", cycle, "train")
    scaler = train["dataset"].scaler
    clean = packages["clean"]

    other_run = dict(clean, cfg_text=clean["cfg_text"].replace("experiment_name: flashnh_test_seq",
                                                                 "experiment_name: another_run_seq", 1))
    assert other_run["cfg_text"] != clean["cfg_text"]
    cfg = _config(other_run, contract_path, tmp_path, "other_run", cycle=cycle)
    shutil.copy(_constants_path(train), Path(cfg.train_dir) / mwl.CONSTANTS_FILE_NAME)
    with pytest.raises(FlashNHDatasetError, match=r"experiment_name"):
        FlashNHDataset(cfg=cfg, is_train=False, period="validation", scaler=scaler)

    copy_root = tmp_path / "pkg_copy"
    shutil.copytree(clean["root"], copy_root, ignore=shutil.ignore_patterns("runs"))
    manifest = copy_root / "manifests" / "package_manifest.json"
    manifest.write_text(manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # another package
    root_text = str(clean["root"])
    assert root_text in clean["cfg_text"]
    other_pkg = {"root": copy_root, "cfg_text": clean["cfg_text"].replace(root_text, str(copy_root))}
    cfg = _config(other_pkg, contract_path, tmp_path, "other_pkg", cycle=cycle)
    shutil.copy(_constants_path(train), Path(cfg.train_dir) / mwl.CONSTANTS_FILE_NAME)
    with pytest.raises(FlashNHDatasetError, match=r"data_package_manifest_sha256"):
        FlashNHDataset(cfg=cfg, is_train=False, period="test", scaler=scaler)

    manifest.unlink()
    with pytest.raises(FlashNHDatasetError, match="package manifest .* not found"):
        FlashNHDataset(cfg=cfg, is_train=False, period="test", scaler=scaler)


def test_training_refuses_to_overwrite_different_constants(packages, contract_path, tmp_path):
    from src.baseline.nh_dataset import FlashNHDataset, FlashNHDatasetError

    cfg = _config(packages["clean"], contract_path, tmp_path, "overwrite", cycle=TEST_CYCLES[0])
    (Path(cfg.train_dir) / mwl.CONSTANTS_FILE_NAME).write_text("{}")
    with pytest.raises(FlashNHDatasetError, match="refusing to overwrite"):
        FlashNHDataset(cfg=cfg, is_train=True, period="train", scaler={})


def test_dataset_refuses_the_loss_without_a_split_contract(packages, tmp_path):
    """Defence in depth behind the Config check: a dev_mode config skips NH's
    key check, so the dataset refuses on its own."""
    from neuralhydrology.utils.config import Config
    from src.baseline.nh_dataset import FlashNHDataset, FlashNHDatasetError
    from src.baseline.nh_register import register_flashnh_dataset

    register_flashnh_dataset()
    text = _render_dates(packages["clean"]["cfg_text"], wy.cycle_nh_dates(CYCLES[1]))
    path = tmp_path / "cfg.yml"
    path.write_text(text + f"\ndev_mode: True\n{mwl.STRENGTH_CONFIG_KEY}: 2.0\n")
    cfg = Config(path, dev_mode=True)
    prepare_run_dirs(cfg, tmp_path, "nocontract")
    with pytest.raises(FlashNHDatasetError, match="split contract"):
        FlashNHDataset(cfg=cfg, is_train=True, period="train", scaler={})


# --------------------------------------------------------------------------- trainer + tester end to end

def test_nh_training_and_validation_use_the_weighted_loss_and_saved_constants(packages, contract_path, tmp_path):
    """A real (tiny) NH run: the trainer's loss is the arm-2 loss, the
    per-epoch checkpoint-year validation (NH's tester) resolves it too, and
    the validation datasets load the training constants instead of computing them."""
    from neuralhydrology.training.train import start_training
    from src.baseline.nh_dataset import FlashNHDataset
    from src.baseline.nh_register import register_flashnh_dataset

    register_flashnh_dataset()
    cfg = _config(packages["clean"], contract_path, tmp_path, "e2e", cycle=TEST_CYCLES[0],
                  extra="max_updates_per_epoch: 3\n")
    cfg.update_config({"log_tensorboard": False, "validate_n_random_basins": 2})
    runs_root = Path(cfg.run_dir)  # NH creates <run_dir>/<experiment>_<timestamp> below it

    calls = {"loss": [], "computed": [], "loaded": []}
    orig_loss = mwl.MagnitudeWeightedNSELoss._get_loss
    orig_constants = mwl.basin_weight_constants
    orig_load = FlashNHDataset._load_magnitude_constants

    def loss_spy(self, prediction, ground_truth, **kwargs):
        calls["loss"].append(self.training if hasattr(self, "training") else None)
        return orig_loss(self, prediction, ground_truth, **kwargs)

    def constants_spy(values, strength, cap=mwl.WEIGHT_CAP):
        calls["computed"].append(strength)
        return orig_constants(values, strength, cap)

    def load_spy(self, path, identity):
        calls["loaded"].append(self.period)
        return orig_load(self, path, identity)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mwl.MagnitudeWeightedNSELoss, "_get_loss", loss_spy)
        mp.setattr(mwl, "basin_weight_constants", constants_spy)
        mp.setattr(FlashNHDataset, "_load_magnitude_constants", load_spy)
        start_training(cfg)

    run_dirs = [p for p in runs_root.iterdir() if p.is_dir() and p.name != "train_data"]
    assert len(run_dirs) == 1
    saved = json.loads((run_dirs[0] / "train_data" / mwl.CONSTANTS_FILE_NAME).read_text())
    assert saved["strength_lambda"] == STRENGTH and saved["rotation_cycle"] == TEST_CYCLES[0]
    assert len(calls["computed"]) == 2  # one per basin, training dataset only
    assert calls["loaded"] and set(calls["loaded"]) == {"validation"}
    assert len(calls["loss"]) > 3  # 3 training updates + validation batches
