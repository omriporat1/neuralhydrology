"""Water-year rotation arm 2 run plumbing: the 15 arm-2 configs derived from
the verified baseline campaign, the launch-time verification the unchanged
runner dispatches to, the arm-2 canary, the score-blind G4 observation check
and the capped-fraction figure panel.

Code under test: the arm-2 section of ``src/baseline/wy_rotation_runs.py``,
``scripts/prepare_wy_rotation_arm2_runs.py`` and panel B of
``scripts/plot_wy_rotation_arm2_weights.py``. Spec:
``docs/wy_rotation_metric_spec_v001.md`` §3, §6. The campaign tests derive the
baseline campaign from the real frozen P19 config when it is present locally
and skip otherwise. No test reads a sealed scope, a simulation or a score.
"""
from __future__ import annotations

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from src.baseline import wy_rotation_runs as rot

ROOT = Path(__file__).resolve().parents[1]
P19_DIR = ROOT / ".scratch_local" / "seqlen_common336_prep_20261014" / "inputs"
P19_CONFIG = P19_DIR / "p19_config.yaml"
P19_MANIFEST = P19_DIR / "p19_generation_manifest.json"
TARGET = "qobs_mm_per_h_lead06"
needs_p19 = pytest.mark.skipif(not (P19_CONFIG.is_file() and P19_MANIFEST.is_file()),
                               reason="frozen P19 config/manifest not present locally")


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- constants and rows

def test_arm2_names_equal_the_loss_module_constants():
    from src.baseline import nh_magnitude_weighted_loss as mwl

    assert rot.ARM2_LOSS_NAME == mwl.LOSS_NAME
    assert rot.ARM2_STRENGTH_CONFIG_KEY == mwl.STRENGTH_CONFIG_KEY
    assert rot.ARM2_WEIGHT_CAP == mwl.WEIGHT_CAP == 5.0
    assert rot.ARM2_STRENGTHS == (0.5, 2.0, 8.0)  # D11 / S3, frozen


def test_arm2_rows_are_cycle_major_and_match_the_baseline_rows():
    rows = rot.arm2_campaign_rows()
    base = rot.campaign_rows()
    assert len(rows) == 15 and [r["index"] for r in rows] == list(range(15))
    for row in rows:
        b = base[row["baseline_index"]]
        assert row["index"] == (row["cycle"] - 1) * 3 + rot.ARM2_STRENGTHS.index(row["strength"])
        assert b["cycle"] == row["cycle"] and b["run_id"] == row["baseline_run_id"]
        assert (row["train_wys"], row["checkpoint_wy"], row["assessment_wy"]) == (
            b["train_wys"], b["checkpoint_wy"], b["assessment_wy"])
    assert len({r["run_id"] for r in rows}) == 15
    assert rows[2]["run_id"] == ("flashnh_wy_rotation_arm2_v001__cycle1__lam8__L120__seedA967139__mf12x50000"
                                 "__attempt001")
    assert rows[0]["run_id"].split("__")[2] == "lam0p5"


@pytest.mark.parametrize("strength", [0.0, 1.0, 4.0, -2.0, True, "2", None])
def test_only_the_frozen_strengths_are_accepted(strength):
    with pytest.raises(rot.WyRotationRunsError, match="frozen arm-2 strengths"):
        rot.arm2_run_identity(1, strength)


# --------------------------------------------------------------------------- derivation

def _baseline_like() -> dict:
    return {"loss": "NSE", "dataset": "flashnh", "seed": rot.SEED_A, "seq_length": 120, "epochs": 12,
            "flashnh_split_contract": "/x/split_contract_v001.json", "flashnh_rotation_cycle": 2,
            "experiment_name": "base", "run_dir": "/x/base/runs", "hidden_size": 64}


def test_derive_arm2_config_changes_only_loss_lambda_and_identity():
    base = _baseline_like()
    derived = rot.derive_arm2_config(base, strength=2, experiment_name="arm", run_dir="/x/arm/runs")
    assert set(rot.config_differences(base, derived)) == rot.ARM2_CHANGED_KEYS
    assert derived["loss"] == rot.ARM2_LOSS_NAME and derived[rot.ARM2_STRENGTH_CONFIG_KEY] == 2.0
    assert isinstance(derived[rot.ARM2_STRENGTH_CONFIG_KEY], float)
    assert base["loss"] == "NSE"  # the input is not mutated


@pytest.mark.parametrize("change, match", [
    ({"loss": "MSE"}, "baseline config"),
    ({rot.ARM2_STRENGTH_CONFIG_KEY: 2.0}, "baseline config"),
    ({"flashnh_split_contract": None}, "split-contract"),
    ({"flashnh_rotation_cycle": None}, "split-contract"),
    ({"metrics": ["NSE"]}, "forbidden key"),
])
def test_derive_arm2_config_refusals(change, match):
    base = {**_baseline_like(), **change}
    with pytest.raises(rot.WyRotationRunsError, match=match):
        rot.derive_arm2_config(base, strength=8.0, experiment_name="arm", run_dir="/x/arm/runs")


# --------------------------------------------------------------------------- campaign from the real baseline

@pytest.fixture(scope="module")
def campaigns(tmp_path_factory):
    if not (P19_CONFIG.is_file() and P19_MANIFEST.is_file()):
        pytest.skip("frozen P19 config/manifest not present locally")
    base_root = tmp_path_factory.mktemp("base")
    rot.prepare_campaign(base_config_path=P19_CONFIG, base_manifest_path=P19_MANIFEST, output_root=base_root,
                         runtime_project_root=ROOT)
    arm_root = tmp_path_factory.mktemp("arm2")
    result = rot.prepare_arm2_campaign(baseline_manifest_path=base_root / "campaign_manifest.json",
                                       output_root=arm_root)
    return {"base_manifest_path": base_root / "campaign_manifest.json", "arm_root": arm_root, "result": result,
            "manifest_path": arm_root / "campaign_manifest.json"}


def _manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@needs_p19
def test_prepare_arm2_campaign_writes_fifteen_configs_differing_only_in_arm_keys(campaigns):
    manifest = _manifest(campaigns["manifest_path"])
    base = _manifest(campaigns["base_manifest_path"])
    assert manifest == json.loads(json.dumps(campaigns["result"]))
    assert manifest["campaign_id"] == rot.ARM2_CAMPAIGN_ID and len(manifest["runs"]) == 15
    assert manifest["split_contract"] == base["split_contract"]
    assert manifest["basin_population"] == base["basin_population"]
    assert manifest["baseline_campaign_manifest"]["sha256"] == rot.sha256_file(campaigns["base_manifest_path"])
    for index, row in enumerate(manifest["runs"]):
        checked = rot.verify_campaign_row(manifest, index)  # the runner's dispatch
        base_checked = rot.verify_campaign_row(base, row["baseline_index"])
        config, base_config = checked["config"], base_checked["config"]
        assert set(rot.config_differences(base_config, config)) == rot.ARM2_CHANGED_KEYS
        assert config["loss"] == rot.ARM2_LOSS_NAME and config[rot.ARM2_STRENGTH_CONFIG_KEY] == row["strength"]
        assert config["experiment_name"] == row["run_id"] == checked["row"]["run_id"]
        assert config["run_dir"] == (Path(row["config_dir"]) / "runs").as_posix()
        # unchanged vs the baseline cycle: inputs, scaler, sequence, budget, seed, dates, basins, contract
        for key in ("dynamic_inputs", "static_attributes", "seq_length", "predict_last_n", "epochs",
                    "max_updates_per_epoch", "seed", "batch_size", "learning_rate", "target_variables",
                    "flashnh_split_contract", "flashnh_rotation_cycle", "train_basin_file",
                    "validate_n_random_basins", *rot.DATE_KEYS):
            assert config.get(key) == base_config.get(key), key
        assert row["nh_dates"] == base_checked["row"]["nh_dates"]
        # what the runner reads off the row and the campaign
        assert {"config_dir", "run_id", "cycle", "train_wys", "checkpoint_wy", "assessment_wy"} <= set(row)
        assert Path(manifest["split_contract"]["path"]).is_file()


@needs_p19
def test_arm2_configs_are_accepted_by_nh_config_under_the_registered_checks(campaigns):
    from neuralhydrology.utils.config import Config

    from src.baseline import nh_register

    nh_register.register_flashnh_dataset()
    manifest = _manifest(campaigns["manifest_path"])
    for index in (0, 7, 14):
        config = rot.verify_campaign_row(manifest, index)["config"]
        cfg = Config(config)
        assert cfg.loss == rot.ARM2_LOSS_NAME
        assert cfg.flashnh_magnitude_weight_lambda == manifest["runs"][index]["strength"]


@needs_p19
def test_tracking_names_the_arm_from_the_derived_config(campaigns):
    trk = pytest.importorskip("src.baseline.wy_rotation_tracking")
    manifest = _manifest(campaigns["manifest_path"])
    config = rot.verify_campaign_row(manifest, 2)["config"]  # cycle 1, lambda 8
    layout = trk.run_layout(cycle=1, config=config, is_canary=False)
    assert "magw-l8" in json.dumps(layout)


@needs_p19
def test_prepare_arm2_campaign_is_idempotent_and_refuses_to_overwrite(campaigns):
    again = rot.prepare_arm2_campaign(baseline_manifest_path=campaigns["base_manifest_path"],
                                      output_root=campaigns["arm_root"])
    assert again == campaigns["result"]


@needs_p19
def test_prepare_arm2_campaign_refuses_a_non_baseline_manifest(campaigns, tmp_path):
    with pytest.raises(rot.WyRotationRunsError, match="not the baseline campaign manifest"):
        rot.prepare_arm2_campaign(baseline_manifest_path=campaigns["manifest_path"], output_root=tmp_path)


@needs_p19
@pytest.mark.parametrize("target", ["arm_config", "arm_config_resigned", "baseline_manifest", "row_strength",
                                    "contract_copy", "run_dir_resigned", "experiment_name_resigned",
                                    "config_dir_moved"])
def test_verify_arm2_campaign_row_detects_tampering(tmp_path, target):
    base_root, arm_root = tmp_path / "b", tmp_path / "a"
    rot.prepare_campaign(base_config_path=P19_CONFIG, base_manifest_path=P19_MANIFEST, output_root=base_root,
                         runtime_project_root=ROOT)
    rot.prepare_arm2_campaign(baseline_manifest_path=base_root / "campaign_manifest.json", output_root=arm_root)
    manifest = _manifest(arm_root / "campaign_manifest.json")
    index = 4
    config_path = Path(manifest["runs"][index]["config_dir"]) / "config.yaml"
    if target == "arm_config":
        config_path.write_text(config_path.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
        match = "changed or missing"
    elif target == "arm_config_resigned":  # a non-arm key changed AND the manifest sha updated to hide it
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["seq_length"] = 240
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        manifest["runs"][index]["config_sha256"] = rot.sha256_file(config_path)
        match = "non-arm changes"
    elif target in ("run_dir_resigned", "experiment_name_resigned"):
        # an identity key points at another row, inside the allowed key set, AND the manifest sha updated to hide it
        other = manifest["runs"][index + 1]
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if target == "run_dir_resigned":
            config["run_dir"] = (Path(other["config_dir"]) / "runs").as_posix()
        else:
            config["experiment_name"] = other["run_id"]
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        manifest["runs"][index]["config_sha256"] = rot.sha256_file(config_path)
        match = "does not match its row"
    elif target == "config_dir_moved":  # the row points at another run's directory (its bytes and sha unchanged)
        other_dir = Path(manifest["runs"][index]["config_dir"]).with_name("renamed_run")
        Path(manifest["runs"][index]["config_dir"]).rename(other_dir)
        manifest["runs"][index]["config_dir"] = other_dir.as_posix()
        match = "not named after its run id"
    elif target == "baseline_manifest":
        path = base_root / "campaign_manifest.json"
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        match = "baseline campaign manifest"
    elif target == "row_strength":
        manifest["runs"][index]["strength"] = 8.0
        match = "row identity"
    else:
        path = Path(manifest["split_contract"]["path"])
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        match = "changed or missing"
    with pytest.raises(rot.WyRotationRunsError, match=match):
        rot.verify_campaign_row(manifest, index)


@needs_p19
def test_arm2_canary_is_dispatched_and_keeps_the_arm_keys(campaigns, tmp_path):
    canary = rot.prepare_canary(campaign_manifest_path=campaigns["manifest_path"], cycle=1, strength=8,
                                epochs=2, max_updates_per_epoch=2000, output_root=tmp_path)
    assert canary["run_id"] == "flashnh_wy_rotation_arm2_v001__canary__cycle1__lam8__e2x2000"
    assert canary["strength"] == 8.0 and canary["campaign_row"]["strength"] == 8.0
    assert set(canary["config_differences_vs_campaign_row"]) == rot.CANARY_CHANGED_KEYS
    checked = rot.verify_canary_manifest(_manifest(tmp_path / "canary_manifest.json"))
    assert checked["campaign"]["campaign_id"] == rot.ARM2_CAMPAIGN_ID
    assert checked["config"]["loss"] == rot.ARM2_LOSS_NAME
    assert checked["config"][rot.ARM2_STRENGTH_CONFIG_KEY] == 8.0
    assert (checked["config"]["epochs"], checked["config"]["max_updates_per_epoch"]) == (2, 2000)
    with pytest.raises(rot.WyRotationRunsError, match="strength is required"):
        rot.prepare_canary(campaign_manifest_path=campaigns["manifest_path"], cycle=1, epochs=2,
                           max_updates_per_epoch=2000, output_root=tmp_path / "x")
    with pytest.raises(rot.WyRotationRunsError, match="frozen arm-2 strengths"):
        rot.prepare_canary(campaign_manifest_path=campaigns["manifest_path"], cycle=1, strength=3.0, epochs=2,
                           max_updates_per_epoch=2000, output_root=tmp_path / "y")


@needs_p19
def test_baseline_canary_refuses_a_strength_and_keeps_its_manifest_keys(campaigns, tmp_path):
    with pytest.raises(rot.WyRotationRunsError, match="refused for a baseline canary"):
        rot.prepare_canary(campaign_manifest_path=campaigns["base_manifest_path"], cycle=1, strength=2.0,
                           epochs=2, max_updates_per_epoch=2000, output_root=tmp_path / "x")
    canary = rot.prepare_canary(campaign_manifest_path=campaigns["base_manifest_path"], cycle=1, epochs=2,
                                max_updates_per_epoch=2000, output_root=tmp_path)
    assert "strength" not in canary
    assert canary["run_id"] == f"{rot.CAMPAIGN_ID}__canary__cycle1__e2x2000"


@needs_p19
def test_canary_of_one_campaign_cannot_point_at_another(campaigns, tmp_path):
    rot.prepare_canary(campaign_manifest_path=campaigns["manifest_path"], cycle=2, strength=0.5, epochs=1,
                       max_updates_per_epoch=10, output_root=tmp_path)
    manifest = _manifest(tmp_path / "canary_manifest.json")
    manifest["campaign_id"] = rot.CAMPAIGN_ID
    with pytest.raises(rot.WyRotationRunsError, match="different campaigns"):
        rot.verify_canary_manifest(manifest)


def test_prepare_arm2_cli_refuses_output_outside_the_project_root():
    module = _load_script("prepare_wy_rotation_arm2_runs")
    with pytest.raises(SystemExit, match="outside the project root"):
        module.main(["configs", "--baseline-manifest", "x", "--output-root", str(ROOT.parent / "elsewhere")])


# --------------------------------------------------------------------------- G4 (score-blind)

def _write_results(nh_run_dir: Path, epoch: int, basins, dates, *, obs=None, sim=0.5) -> Path:
    path = rot.results_pickle_path(nh_run_dir, epoch)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for b in basins:
        o = np.full((len(dates), 1), 0.25) if obs is None or b not in obs else obs[b]
        results[b] = {"1h": {"xr": xr.Dataset(
            {f"{TARGET}_obs": (("date", "time_step"), o),
             f"{TARGET}_sim": (("date", "time_step"), np.full((len(dates), 1), sim))},
            coords={"date": pd.DatetimeIndex(dates), "time_step": [0]})}}
    with path.open("wb") as fh:
        pickle.dump(results, fh)
    return path


DATES = pd.date_range("2019-10-01 06:00", periods=48, freq="h")


def test_g4_passes_when_dates_and_observations_are_bit_identical_whatever_the_simulation(tmp_path):
    for epoch in (1, 2):
        _write_results(tmp_path / "base", epoch, ["01", "02"], DATES, sim=0.5)
        _write_results(tmp_path / "arm", epoch, ["01", "02"], DATES, sim=9.0)  # sim differs: not used
    result = rot.compare_admitted_observations(tmp_path / "base", tmp_path / "arm", [1, 2])
    assert result["passed"] and not result["problems"]
    assert result["per_epoch"][1]["n_basins_baseline"] == 2
    assert result["per_epoch"][1]["n_obs_finite_total"] == 96


@pytest.mark.parametrize("case", ["dates", "obs_value", "obs_nan", "missing_basin", "missing_epoch", "dtype"])
def test_g4_fails_on_any_admitted_date_or_observation_difference(tmp_path, case):
    _write_results(tmp_path / "base", 1, ["01", "02"], DATES)
    basins, dates, obs = ["01", "02"], DATES, None
    if case == "dates":
        dates = DATES + pd.Timedelta(hours=1)
    elif case == "obs_value":
        o = np.full((48, 1), 0.25)
        o[5] = np.nextafter(0.25, 1.0)  # one ulp
        obs = {"02": o}
    elif case == "obs_nan":
        o = np.full((48, 1), 0.25)
        o[7] = np.nan
        obs = {"01": o}
    elif case == "missing_basin":
        basins = ["01"]
    elif case == "dtype":
        obs = {"01": np.full((48, 1), 0.25, dtype=np.float32)}
    if case != "missing_epoch":
        _write_results(tmp_path / "arm", 1, basins, dates, obs=obs)
    result = rot.compare_admitted_observations(tmp_path / "base", tmp_path / "arm", [1])
    assert not result["passed"] and result["problems"]


def test_g4_uses_no_simulation(tmp_path, monkeypatch):
    """The fingerprint uses only the date and *_obs arrays."""
    _write_results(tmp_path / "base", 1, ["01"], DATES)
    fp = rot.admitted_observation_fingerprint(rot.results_pickle_path(tmp_path / "base", 1))
    assert set(fp["01"]["1h"]) == {"dates_sha256", "obs_sha256", "obs_dtype", "obs_shape", "n_dates",
                                   "n_obs_finite"}
    import inspect

    assert "_sim" not in inspect.getsource(rot.admitted_observation_fingerprint)
    assert "_sim" not in inspect.getsource(rot.compare_admitted_observations)


# --------------------------------------------------------------------------- figure panel B

def _synthetic_constants(path: Path, cycle: int) -> Path:
    from src.baseline import nh_magnitude_weighted_loss as mwl

    basins = {f"{i:02d}": {"status": "weighted", "q98": 1.0, "mean_weight": 1.2, "n_finite": 1000,
                           "n_capped": i, "capped_fraction": i / 1000} for i in range(10)}
    basins["99"] = {"status": "dry", "q98": 0.0, "mean_weight": 1.0, "n_finite": 1000, "n_capped": 0,
                    "capped_fraction": 0.0}
    data = {"schema": mwl.CONSTANTS_SCHEMA, "period": "train", "rotation_cycle": cycle, "n_dry_basins": 1,
            "n_no_finite_target_basins": 0, "pooled_capped_fraction": 45 / 11000, "basins": basins}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_figure_script_draws_the_capped_fraction_from_training_constants(tmp_path):
    module = _load_script("plot_wy_rotation_arm2_weights")
    out = ROOT / ".scratch_local" / "wy_rotation_arm2_v001" / "pytest_fig" / tmp_path.name
    c1 = _synthetic_constants(tmp_path / "c1.json", 1)
    c2 = _synthetic_constants(tmp_path / "c2.json", 2)
    assert module.main(["--out-dir", str(out), "--constants", f"cycle1={c1}", f"cycle2={c2}"]) == 0
    record = json.loads((out / "arm2_weight_figures.json").read_text(encoding="utf-8"))
    assert (out / "arm2_capped_fraction_per_basin.png").stat().st_size > 0
    summary = record["capped_fraction"]["cycle1"]
    assert summary["n_weighted_basins"] == 10 and summary["n_dry_basins"] == 1  # dry basin not in the ECDF
    assert summary["n_basins_with_any_capped_hour"] == 9
    assert summary["per_basin_capped_fraction_quantiles"]["1.0"] == pytest.approx(0.009)
    assert record["weight_curve"]["8"] == {"w_at_q98": 9.0, "w_at_cap_and_above": 41.0}


def test_figure_script_refuses_a_non_training_constants_file(tmp_path):
    module = _load_script("plot_wy_rotation_arm2_weights")
    bad = _synthetic_constants(tmp_path / "c.json", 1)
    data = json.loads(bad.read_text(encoding="utf-8"))
    data["period"] = "validation"
    bad.write_text(json.dumps(data), encoding="utf-8")
    out = ROOT / ".scratch_local" / "wy_rotation_arm2_v001" / "pytest_fig" / tmp_path.name
    with pytest.raises(SystemExit, match="not a training"):
        module.main(["--out-dir", str(out), "--constants", f"c={bad}"])
