"""Water-year rotation run configs, score-blind per-epoch evaluation and the
runner (``src/baseline/wy_rotation_runs.py``, ``scripts/run_wy_rotation_cycle.py``,
``scripts/prepare_wy_rotation_runs.py``).

NeuralHydrology is not needed: training and the NH tester are replaced by
fakes that leave the same files NH and the sealed loader leave (run dir,
``model_epochNNN.pt``, ``output.log``, sealing receipts,
``validation/model_epochNNN/validation_results.p``). The campaign tests use
the real frozen P19 config + generation manifest when present locally and
skip otherwise. No test reads a sealed scope or compares sim with obs.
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

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import pilot_orchestration as po
from src.baseline import wy_rotation_runs as rot
from src.baseline import wy_rotation_split as wy

ROOT = Path(__file__).resolve().parents[1]
P19_DIR = ROOT / ".scratch_local" / "seqlen_common336_prep_20261014" / "inputs"
P19_CONFIG = P19_DIR / "p19_config.yaml"
P19_MANIFEST = P19_DIR / "p19_generation_manifest.json"
TARGET = "qobs_mm_per_h_lead06"
needs_p19 = pytest.mark.skipif(not (P19_CONFIG.is_file() and P19_MANIFEST.is_file()),
                               reason="frozen P19 config/manifest not present locally")


# --------------------------------------------------------------------------- helpers

def _safe_read_run_config(run_dir):
    path = Path(run_dir) / "config.yml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}


@pytest.fixture(autouse=True)
def _no_ruamel(monkeypatch):
    # The local venv has no ruamel.yaml (NH's reader); the run config is plain YAML.
    monkeypatch.setattr(nre, "_read_run_config", _safe_read_run_config)


@pytest.fixture(scope="module")
def contract_path(tmp_path_factory) -> Path:
    return wy.write_split_contract(tmp_path_factory.mktemp("contract") / "split_contract_v001.json",
                                   wy.build_split_contract())


def _results_dataset(dates, *, sim_finite=True, obs_finite=True) -> xr.Dataset:
    n = len(dates)
    sim = np.full((n, 1), 0.5) if sim_finite else np.full((n, 1), np.nan)
    obs = np.full((n, 1), 0.25) if obs_finite else np.full((n, 1), np.nan)
    return xr.Dataset({f"{TARGET}_obs": (("date", "time_step"), obs),
                       f"{TARGET}_sim": (("date", "time_step"), sim)},
                      coords={"date": pd.DatetimeIndex(dates), "time_step": [0]})


def _write_results(nh_run_dir: Path, epoch: int, basins, dates, *, drop=(), nan_sim=(), nan_obs=()) -> Path:
    path = rot.results_pickle_path(nh_run_dir, epoch)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {b: {"1h": {"xr": _results_dataset(dates, sim_finite=b not in nan_sim, obs_finite=b not in nan_obs)}}
               for b in basins if b not in drop}
    with path.open("wb") as fh:
        pickle.dump(results, fh)
    return path


def _write_receipts(nh_run_dir: Path, sealing, n_basins: int, periods=("train", "validation")) -> None:
    for period in periods:
        receipt = dict(sealing.receipt(), period=period)
        if period == "train":
            receipt.update(n_basins=n_basins, n_train_targets_masked_outside_period=0)
        path = nre.split_sealing_receipt_path(nh_run_dir, period)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=1, sort_keys=True), encoding="utf-8")


def _log_text(epochs) -> str:
    lines = ["2026-11-15 10:00:00,001: Logging to output.log initialized."]
    lines += [f"2026-11-15 1{e}:00:00,123: Epoch {e} average loss: avg_loss: 0.12345, avg_total_loss: 0.12345"
              for e in epochs]
    return "\n".join(lines) + "\n"


def _synthetic_run(tmp_path: Path, contract_path: Path, *, cycle=1, basins=("01010101", "02020202", "03030303"),
                   epochs=(1, 2), dates=None, extra_config=None) -> dict:
    nh_run_dir = tmp_path / "runs" / "exp_1511_120000"
    nh_run_dir.mkdir(parents=True)
    config = {"dataset": "flashnh", nre.SPLIT_CONTRACT_CONFIG_KEY: contract_path.as_posix(),
              nre.ROTATION_CYCLE_CONFIG_KEY: cycle, "validate_n_random_basins": wy.BASIN_POPULATION_COUNT,
              "validate_every": None, **(extra_config or {})}
    (nh_run_dir / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    sealing = nre.read_run_rotation_sealing(nh_run_dir)
    _write_receipts(nh_run_dir, sealing, len(basins))
    if dates is None:
        start = pd.to_datetime(sealing.nh_dates["validation_start_date"], format="%d/%m/%Y")
        dates = pd.date_range(start, periods=48, freq="h")
    for e in epochs:
        _write_results(nh_run_dir, e, basins, dates)
    (nh_run_dir / "output.log").write_text(_log_text(epochs), encoding="utf-8")
    return {"nh_run_dir": nh_run_dir, "sealing": sealing, "basins": list(basins), "dates": dates}


class FakeTester:
    """Stands in for NH's tester: writes validation_results.p for the epoch."""

    def __init__(self, nh_run_dir, basins, dates):
        self.nh_run_dir, self.basins, self.dates = Path(nh_run_dir), list(basins), dates
        self.calls = []

    def evaluate(self, *, epoch, save_results, metrics):
        self.calls.append({"epoch": epoch, "save_results": save_results, "metrics": metrics})
        _write_results(self.nh_run_dir, epoch, self.basins, self.dates)


# --------------------------------------------------------------------------- identity and derivation

def test_campaign_rows_follow_the_frozen_table():
    rows = rot.campaign_rows()
    assert [r["cycle"] for r in rows] == [c.cycle for c in wy.ROTATION_TABLE_V001] == [1, 2, 3, 4, 5]
    assert [r["index"] for r in rows] == [0, 1, 2, 3, 4]
    assert len({r["run_id"] for r in rows}) == 5
    for r in rows:
        assert r["run_id"] == f"flashnh_wy_rotation_baseline_v001__cycle{r['cycle']}__L120__seedA967139__mf12x50000__attempt001"
        assert r["checkpoint_wy"] not in r["train_wys"] and r["assessment_wy"] not in r["train_wys"]
        assert 2026 not in (*r["train_wys"], r["checkpoint_wy"], r["assessment_wy"])
    with pytest.raises(rot.WyRotationRunsError):
        rot.run_identity(6)


def _base():
    return {"experiment_name": "p19", "run_dir": "/x/runs", "seed": rot.SEED_A, "epochs": 12,
            "max_updates_per_epoch": 50000, "validate_every": 3, "validate_n_random_basins": 1000,
            **{k: "/x/p19_basins.txt" for k in rot.BASIN_FILE_KEYS}, **{k: "01/01/2000" for k in rot.DATE_KEYS},
            "hidden_size": 256}


@pytest.mark.parametrize("cycle", [1, 2, 3, 4, 5])
def test_derive_cycle_config_changes_only_whitelisted_keys(cycle, contract_path):
    derived = rot.derive_cycle_config(_base(), cycle=cycle, contract_path=contract_path.as_posix(),
                                      basin_file="/y/development_train.txt", experiment_name="e", run_dir="/y/runs")
    assert set(rot.config_differences(_base(), derived)) <= rot.ALLOWED_CHANGED_KEYS
    table = {c.cycle: c for c in wy.ROTATION_TABLE_V001}
    assert {k: derived[k] for k in rot.DATE_KEYS} == wy.cycle_nh_dates(table[cycle])
    assert derived["validate_n_random_basins"] == 2307 and derived["validate_every"] is None
    assert derived[nre.ROTATION_CYCLE_CONFIG_KEY] == cycle and type(derived[nre.ROTATION_CYCLE_CONFIG_KEY]) is int
    assert all(derived[k] == "/y/development_train.txt" for k in rot.BASIN_FILE_KEYS)
    assert derived["hidden_size"] == 256 and derived["epochs"] == 12 and derived["max_updates_per_epoch"] == 50000


@pytest.mark.parametrize("edit, match", [
    ({"metrics": ["NSE"]}, "forbidden"),
    ({"experiment_logger": "wandb"}, "forbidden"),
    ({"per_basin_train_periods_file": "/p.pkl"}, "forbidden"),
    ({nre.SPLIT_CONTRACT_CONFIG_KEY: "/c.json"}, "already carries"),
])
def test_derive_cycle_config_refusals(edit, match, contract_path):
    with pytest.raises(rot.WyRotationRunsError, match=match):
        rot.derive_cycle_config({**_base(), **edit}, cycle=1, contract_path=contract_path.as_posix(),
                                basin_file="/b", experiment_name="e", run_dir="/r")
    with pytest.raises(rot.WyRotationRunsError, match="not in the frozen rotation table"):
        rot.derive_cycle_config(_base(), cycle=0, contract_path="/c", basin_file="/b", experiment_name="e",
                                run_dir="/r")


def test_derive_canary_config_changes_only_budget_and_identity():
    cycle_config = {**_base(), "validate_every": None}
    canary = rot.derive_canary_config(cycle_config, epochs=2, max_updates_per_epoch=2000, experiment_name="c",
                                      run_dir="/c/runs")
    assert set(rot.config_differences(cycle_config, canary)) == rot.CANARY_CHANGED_KEYS
    for epochs, updates in [(13, 10), (2, 50001), (0, 10)]:
        with pytest.raises(rot.WyRotationRunsError, match="budget"):
            rot.derive_canary_config(cycle_config, epochs=epochs, max_updates_per_epoch=updates,
                                     experiment_name="c", run_dir="/c/runs")


# --------------------------------------------------------------------------- campaign from the real P19 config

def _prepare(output_root: Path) -> dict:
    return rot.prepare_campaign(base_config_path=P19_CONFIG, base_manifest_path=P19_MANIFEST,
                                output_root=output_root, runtime_project_root=ROOT)


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    if not (P19_CONFIG.is_file() and P19_MANIFEST.is_file()):
        pytest.skip("frozen P19 config/manifest not present locally")
    out = tmp_path_factory.mktemp("campaign")
    result = _prepare(out)
    return {"root": out, "result": result, "manifest_path": out / "campaign_manifest.json"}


@needs_p19
def test_prepare_campaign_writes_five_sealed_cycle_configs(campaign):
    result = campaign["result"]
    manifest = json.loads(campaign["manifest_path"].read_text(encoding="utf-8"))
    assert manifest == json.loads(json.dumps(result))
    assert manifest["split_contract"]["checksum_sha256"] == nre.FROZEN_SPLIT_CONTRACT_CHECKSUMS[wy.CONTRACT_ID]
    assert manifest["basin_population"]["count"] == 2307 and manifest["p19_basin_files_opened"] is False
    table = {c.cycle: c for c in wy.ROTATION_TABLE_V001}
    p19 = yaml.safe_load(P19_CONFIG.read_text(encoding="utf-8"))
    for index, row in enumerate(manifest["runs"]):
        checked = rot.verify_campaign_row(manifest, index)
        config = checked["config"]
        assert rot.sha256_file(checked["config_path"]) == row["config_sha256"]
        assert set(rot.config_differences(p19, config)) <= rot.ALLOWED_CHANGED_KEYS
        assert {k: config[k] for k in rot.DATE_KEYS} == wy.cycle_nh_dates(table[row["cycle"]]) == row["nh_dates"]
        # never WY2026: every date ends by 30/09/2025
        ends = [pd.to_datetime(d, format="%d/%m/%Y") for k in ("train_end_date", "validation_end_date",
                                                                "test_end_date")
                for d in (config[k] if isinstance(config[k], list) else [config[k]])]
        assert max(ends) <= pd.Timestamp("2025-09-30")
        assert (config["epochs"], config["max_updates_per_epoch"], config["seed"]) == (12, 50000, rot.SEED_A)
        assert config["dataset"] == "flashnh" and config["validate_every"] is None
        assert config["validate_n_random_basins"] == 2307
        sealing = nre.parse_rotation_sealing(config)
        assert sealing.cycle == row["cycle"] and sealing.lead_hours == 6
        assert not any(k in config for k in ("metrics", "experiment_logger", "use_wandb"))


@needs_p19
def test_prepare_campaign_is_idempotent_and_refuses_to_overwrite(tmp_path):
    first = _prepare(tmp_path)
    assert _prepare(tmp_path) == first  # identical bytes: accepted, nothing rewritten
    config_path = Path(first["runs"][2]["config_dir"]) / "config.yaml"
    config_path.write_text(config_path.read_text(encoding="utf-8").replace("hidden_size", "hidden_size_x"),
                           encoding="utf-8")
    with pytest.raises(rot.WyRotationRunsError, match="refusing to overwrite"):
        _prepare(tmp_path)


@needs_p19
@pytest.mark.parametrize("target", ["config", "contract", "population_path"])
def test_verify_campaign_row_detects_tampering(tmp_path, target):
    result = _prepare(tmp_path)
    manifest = json.loads((tmp_path / "campaign_manifest.json").read_text(encoding="utf-8"))
    if target == "config":
        path = Path(result["runs"][0]["config_dir"]) / "config.yaml"
        path.write_text(path.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
        index, match = 0, "changed or missing"
    elif target == "contract":
        path = Path(manifest["split_contract"]["path"])
        path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        index, match = 3, "changed or missing"
    else:
        manifest["basin_population"]["path"] = (tmp_path / "missing.txt").as_posix()
        index, match = 1, "changed or missing"
    with pytest.raises(rot.WyRotationRunsError, match=match):
        rot.verify_campaign_row(manifest, index)


@needs_p19
def test_prepare_campaign_refuses_a_base_that_is_not_p19(tmp_path):
    other = tmp_path / "p19_edited.yaml"
    other.write_text(P19_CONFIG.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(rot.WyRotationRunsError, match="not the frozen P19 config"):
        rot.prepare_campaign(base_config_path=other, base_manifest_path=P19_MANIFEST, output_root=tmp_path / "o",
                             runtime_project_root=ROOT)


@needs_p19
def test_prepare_and_verify_canary(campaign, tmp_path):
    canary = rot.prepare_canary(campaign_manifest_path=campaign["manifest_path"], cycle=1, epochs=2,
                                max_updates_per_epoch=2000, output_root=tmp_path)
    assert set(canary["config_differences_vs_campaign_row"]) == rot.CANARY_CHANGED_KEYS
    manifest = json.loads((tmp_path / "canary_manifest.json").read_text(encoding="utf-8"))
    checked = rot.verify_canary_manifest(manifest)
    assert checked["row"]["is_canary"] is True and checked["config"]["epochs"] == 2
    assert checked["config"]["max_updates_per_epoch"] == 2000
    assert checked["config"]["validate_n_random_basins"] == 2307
    with pytest.raises(rot.WyRotationRunsError, match="budget"):
        rot.prepare_canary(campaign_manifest_path=campaign["manifest_path"], cycle=1, epochs=13,
                           max_updates_per_epoch=10, output_root=tmp_path / "too_big")
    config_path = checked["config_path"]
    config_path.write_text(config_path.read_text(encoding="utf-8").replace("seed: 967139", "seed: 1"),
                           encoding="utf-8")
    with pytest.raises(rot.WyRotationRunsError, match="changed or missing"):
        rot.verify_canary_manifest(manifest)


def test_prepare_cli_refuses_output_outside_the_project_root():
    spec = importlib.util.spec_from_file_location("prepare_wy_rotation_runs",
                                                  ROOT / "scripts" / "prepare_wy_rotation_runs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match="outside the project root"):
        module.main(["configs", "--base-config", "x", "--base-manifest", "y", "--output-root",
                     str(ROOT.parent / "elsewhere")])


# --------------------------------------------------------------------------- per-epoch evaluation (score-blind)

def test_evaluate_all_epochs_uses_one_tester_no_metrics_and_skips_done_epochs(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, epochs=(1,))
    built = []

    def factory(nh_run_dir):
        built.append(nh_run_dir)
        return FakeTester(nh_run_dir, run["basins"], run["dates"])

    records = rot.evaluate_all_epochs(run["nh_run_dir"], [3, 1, 2], tester_factory=factory)
    assert len(built) == 1
    assert [r["epoch"] for r in records] == [1, 2, 3]
    assert [r["skipped_existing"] for r in records] == [True, False, False]
    assert all(rot.results_pickle_path(run["nh_run_dir"], e).is_file() for e in (1, 2, 3))
    assert not list(run["nh_run_dir"].rglob("*metrics*"))
    # nothing left to do: no tester is built at all
    assert all(r["skipped_existing"] for r in rot.evaluate_all_epochs(run["nh_run_dir"], [1, 2, 3],
                                                                      tester_factory=factory))
    assert len(built) == 1


def test_evaluate_all_epochs_passes_empty_metrics(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, epochs=())
    tester = FakeTester(run["nh_run_dir"], run["basins"], run["dates"])
    rot.evaluate_all_epochs(run["nh_run_dir"], [1, 2], tester_factory=lambda _: tester)
    assert tester.calls == [{"epoch": 1, "save_results": True, "metrics": []},
                            {"epoch": 2, "save_results": True, "metrics": []}]


@pytest.mark.parametrize("extra, match", [
    ({"validate_n_random_basins": 1000}, "validate_n_random_basins must be 2307"),
    ({"metrics": ["NSE"]}, "forbidden"),
    ({"experiment_logger": "wandb"}, "forbidden"),
])
def test_evaluate_all_epochs_refuses_unsafe_run_configs(tmp_path, contract_path, extra, match):
    run = _synthetic_run(tmp_path, contract_path, epochs=(), extra_config=extra)
    with pytest.raises(rot.WyRotationRunsError, match=match):
        rot.evaluate_all_epochs(run["nh_run_dir"], [1], tester_factory=lambda _: pytest.fail("built a tester"))


def test_evaluate_all_epochs_fails_when_nh_writes_nothing(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, epochs=())

    class Silent:
        def evaluate(self, **kwargs):
            pass

    with pytest.raises(rot.WyRotationRunsError, match="wrote no"):
        rot.evaluate_all_epochs(run["nh_run_dir"], [1], tester_factory=lambda _: Silent())


def _damage_pickle(path: Path, damage: str) -> None:
    if damage == "truncated":  # NH writes in place: a kill mid-write leaves a prefix of the file
        path.write_bytes(path.read_bytes()[: len(path.read_bytes()) // 2])
    elif damage == "empty":
        path.write_bytes(b"")
    else:  # loads, but is not an NH results dict
        path.write_bytes(pickle.dumps(["not", "a", "dict"]))


@pytest.mark.parametrize("damage, why", [("truncated", "does not load"), ("empty", "does not load"),
                                         ("not_a_dict", "not an NH results dict")])
def test_evaluate_all_epochs_redoes_an_existing_pickle_that_does_not_load(tmp_path, contract_path, damage, why):
    run = _synthetic_run(tmp_path, contract_path, epochs=(1, 2))
    good = rot.results_pickle_path(run["nh_run_dir"], 1).read_bytes()
    _damage_pickle(rot.results_pickle_path(run["nh_run_dir"], 2), damage)
    assert rot.results_pickle_problem(rot.results_pickle_path(run["nh_run_dir"], 1)) is None
    assert why in rot.results_pickle_problem(rot.results_pickle_path(run["nh_run_dir"], 2))
    tester = FakeTester(run["nh_run_dir"], run["basins"], run["dates"])
    records = rot.evaluate_all_epochs(run["nh_run_dir"], [1, 2], tester_factory=lambda _: tester)
    assert [c["epoch"] for c in tester.calls] == [2]  # only the bad one, never the loadable one
    assert records[0] == {"epoch": 1, "skipped_existing": True}
    assert records[1]["skipped_existing"] is False and why in records[1]["redone_existing"]
    assert rot.results_pickle_path(run["nh_run_dir"], 1).read_bytes() == good
    assert rot.results_pickle_problem(rot.results_pickle_path(run["nh_run_dir"], 2)) is None


def test_evaluate_all_epochs_leaves_no_bad_pickle_when_the_redo_dies(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, epochs=(1,))
    path = rot.results_pickle_path(run["nh_run_dir"], 1)
    _damage_pickle(path, "truncated")

    class Dying:
        def evaluate(self, **kwargs):
            raise RuntimeError("killed")

    with pytest.raises(RuntimeError, match="killed"):
        rot.evaluate_all_epochs(run["nh_run_dir"], [1], tester_factory=lambda _: Dying())
    assert not path.exists()  # the next resume sees a missing epoch, not the truncated file


def test_delete_results_pickles_deletes_only_the_pickles(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, epochs=(1, 3))
    before = {p for p in run["nh_run_dir"].rglob("*") if p.is_file()}
    assert rot.delete_results_pickles(run["nh_run_dir"], [3, 2, 1]) == [1, 3]
    after = {p for p in run["nh_run_dir"].rglob("*") if p.is_file()}
    assert before - after == {rot.results_pickle_path(run["nh_run_dir"], e) for e in (1, 3)}


@pytest.mark.parametrize("fault", [MemoryError("oom"), ModuleNotFoundError("no module named 'xarray'"),
                                   ImportError("cannot import name")])
def test_a_job_or_environment_fault_never_deletes_a_valid_pickle(tmp_path, contract_path, monkeypatch, fault):
    run = _synthetic_run(tmp_path, contract_path, epochs=(1,))
    path = rot.results_pickle_path(run["nh_run_dir"], 1)
    good = path.read_bytes()

    def broken_load(fh):
        raise fault

    monkeypatch.setattr(rot.pickle, "load", broken_load)
    with pytest.raises(type(fault)):
        rot.results_pickle_problem(path)
    tester = FakeTester(run["nh_run_dir"], run["basins"], run["dates"])
    with pytest.raises(type(fault)):
        rot.evaluate_all_epochs(run["nh_run_dir"], [1], tester_factory=lambda _: tester)
    assert path.read_bytes() == good and tester.calls == []  # kept, not re-evaluated


def test_a_permission_error_stops_the_run_and_never_deletes_a_pickle(tmp_path, contract_path, monkeypatch):
    """Omri, 2026-11-19 (gate-4 Q2): not a "does not load, redo it" problem."""
    run = _synthetic_run(tmp_path, contract_path, epochs=(1,))
    path = rot.results_pickle_path(run["nh_run_dir"], 1)
    good = path.read_bytes()
    real_open = Path.open

    def denied_open(self, *args, **kwargs):
        if self == path:
            raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied_open)
    with pytest.raises(PermissionError):
        rot.results_pickle_problem(path)
    tester = FakeTester(run["nh_run_dir"], run["basins"], run["dates"])
    with pytest.raises(PermissionError):
        rot.evaluate_all_epochs(run["nh_run_dir"], [1], tester_factory=lambda _: tester)
    monkeypatch.undo()
    assert path.read_bytes() == good and tester.calls == []


def test_log_epoch_timestamps_returns_times_only(tmp_path):
    log = tmp_path / "output.log"
    log.write_text(_log_text([1, 2, 3]) + "2026-11-15 13:30:00,000: something else\n", encoding="utf-8")
    stamps = rot.log_epoch_timestamps(log)
    assert stamps == {1: "2026-11-15 11:00:00", 2: "2026-11-15 12:00:00", 3: "2026-11-15 13:00:00"}


def test_describe_results_pickle_counts_only(tmp_path):
    dates = pd.date_range("2021-10-01", periods=5, freq="h")
    path = _write_results(tmp_path, 1, ["a", "b"], dates, nan_sim={"b"})
    described = rot.describe_results_pickle(path, target=TARGET)
    assert described["a"]["1h"] == {"n_dates": 5, "first_date": str(dates[0].to_datetime64()),
                                    "last_date": str(dates[-1].to_datetime64()), "sim_shape": [5, 1],
                                    "n_sim_finite": 5, "n_obs_finite": 5, "extra_keys": [],
                                    "dates_increasing": True}
    assert described["b"]["1h"]["n_sim_finite"] == 0


def test_verify_score_blind_run_passes_a_clean_run(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1, 2))
    evidence = rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1, 2], population=run["basins"])
    assert evidence["passed"], evidence["problems"]
    assert set(evidence["per_epoch"]) == {1, 2}
    assert all(r["n_basins"] == 3 and r["basins_equal_population"] for r in evidence["per_epoch"].values())
    assert evidence["checkpoint_window"] == ["2021-10-01 00:00:00", "2022-09-30 23:00:00"]
    # 48 synthetic hours: coverage of the year is recorded (every basin partial), not gated.
    assert all(r["n_basins_partial_window"] == 3 and r["n_basins_dates_not_increasing"] == 0
               for r in evidence["per_epoch"].values())
    flat = json.dumps(evidence, default=str).lower()
    assert "nse" not in flat and "loss" not in flat


@pytest.mark.parametrize("damage, match", [
    ("missing_basin", "differs between epochs"),
    ("extra_basin", "outside the population"),
    ("nan_obs", "no finite observation"),
    ("nan_sim", "no finite simulation"),
    ("outside_window", "leave the checkpoint-year window"),
    ("metrics_file", "metric file"),
    ("score_line", "score line"),
    ("test_folder", "test-period"),
    ("missing_epoch", "no validation_results.p"),
    ("train_count", "train receipt n_basins"),
    ("unsorted_dates", "not strictly increasing"),
])
def test_verify_score_blind_run_reports_problems(tmp_path, contract_path, damage, match):
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1, 2))
    d, basins = run["nh_run_dir"], run["basins"]
    if damage == "missing_basin":
        _write_results(d, 2, basins, run["dates"], drop={basins[0]})
    elif damage == "extra_basin":
        _write_results(d, 2, basins + ["09090909"], run["dates"])
    elif damage == "nan_obs":
        _write_results(d, 2, basins, run["dates"], nan_obs={basins[1]})
    elif damage == "nan_sim":
        _write_results(d, 2, basins, run["dates"], nan_sim={basins[1]})
    elif damage == "outside_window":
        _write_results(d, 2, basins, pd.date_range("2021-09-30 22:00", periods=4, freq="h"))
    elif damage == "metrics_file":
        (rot.results_pickle_path(d, 1).parent / "validation_metrics.csv").write_text("x", encoding="utf-8")
    elif damage == "score_line":
        with (d / "output.log").open("a", encoding="utf-8") as fh:
            fh.write("2026-11-15 14:00:00,000: Epoch 2 average validation loss: 0.3\n")
    elif damage == "test_folder":
        (d / "test").mkdir()
    elif damage == "missing_epoch":
        rot.results_pickle_path(d, 2).unlink()
    elif damage == "train_count":
        _write_receipts(d, run["sealing"], 2, periods=("train",))
    elif damage == "unsorted_dates":
        _write_results(d, 2, basins, run["dates"][::-1])
    evidence = rot.verify_score_blind_run(d, cycle=1, epochs=[1, 2], population=basins)
    assert not evidence["passed"]
    assert any(match in p for p in evidence["problems"]), evidence["problems"]


def _drop_in_all_epochs(run, dropped, epochs=(1, 2)):
    for e in epochs:
        _write_results(run["nh_run_dir"], e, run["basins"], run["dates"], drop=set(dropped))


def test_verify_accepts_missing_basins_explained_by_zero_admissible_targets(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1, 2))
    _drop_in_all_epochs(run, {run["basins"][0], run["basins"][2]})
    calls = []

    def counter(nh_run_dir, basins, *, sealing, target, project_root):
        calls.append((list(basins), target, sealing.cycle))
        return {b: 0 for b in basins}

    evidence = rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1, 2], population=run["basins"],
                                          missing_basin_counter=counter)
    assert evidence["passed"], evidence["problems"]
    assert calls == [([run["basins"][0], run["basins"][2]], TARGET, 1)]  # only the missing ones, once
    assert evidence["missing_basins"] == [run["basins"][0], run["basins"][2]]
    assert evidence["missing_basin_admissible_target_counts"] == {run["basins"][0]: 0, run["basins"][2]: 0}
    assert evidence["n_basins_evaluated"] == 1
    assert all(r["n_basins_missing"] == 2 and not r["basins_equal_population"]
               for r in evidence["per_epoch"].values())


def test_verify_clean_run_never_calls_the_counter(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1, 2))

    def counter(*a, **k):
        raise AssertionError("no missing basin, no read")

    evidence = rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1, 2], population=run["basins"],
                                          missing_basin_counter=counter)
    assert evidence["passed"] and evidence["missing_basins"] == [] and evidence["n_basins_evaluated"] == 3


@pytest.mark.parametrize("counts", [{"01010101": 5}, {}, {"01010101": None}])
def test_verify_rejects_unexplained_missing_basins(tmp_path, contract_path, counts):
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1, 2))
    _drop_in_all_epochs(run, {"01010101"})
    evidence = rot.verify_score_blind_run(
        run["nh_run_dir"], cycle=1, epochs=[1, 2], population=run["basins"],
        missing_basin_counter=lambda *a, **k: {b: (-1 if n is None else n) for b, n in counts.items()})
    assert not evidence["passed"]
    assert any("have admissible checkpoint-year targets" in p and "01010101" in p for p in evidence["problems"])
    assert evidence["missing_basins"] == ["01010101"]


def _write_package_basin(data_dir: Path, basin: str, finite_rows) -> None:
    dates = pd.date_range("2021-09-25 00:00", "2022-10-05 23:00", freq="h")
    lead = np.full(len(dates), np.nan)
    qobs = np.full(len(dates), 1.0)  # raw discharge finite everywhere: must not count
    for ts in finite_rows:
        lead[dates.get_loc(pd.Timestamp(ts))] = 0.3
    ts_dir = data_dir / "time_series"
    ts_dir.mkdir(parents=True, exist_ok=True)
    xr.Dataset({TARGET: (("date",), lead), "qobs_m3s": (("date",), qobs),
                "precip_mm": (("date",), np.zeros(len(dates)))},
               coords={"date": dates}).to_netcdf(ts_dir / f"{basin}.nc")


def test_default_counter_counts_only_admissible_issue_times(tmp_path, contract_path):
    data_dir = tmp_path / "package"
    # Finite lead-06 targets only where the issue time or the observation time leaves WY2022, or in
    # the sealed years: none is admissible.
    _write_package_basin(data_dir, "01010101", ["2021-09-30 18:00", "2021-09-30 23:00", "2022-09-30 18:00",
                                                "2022-09-30 23:00", "2022-10-02 00:00"])
    # Admissible: first and last issue times of the window, and one mid-year hour.
    _write_package_basin(data_dir, "02020202", ["2021-10-01 00:00", "2022-03-01 12:00", "2022-09-30 17:00",
                                                "2022-09-30 18:00"])
    _write_package_basin(data_dir, "03030303", [])
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1,),
                         extra_config={"data_dir": data_dir.as_posix()})
    counts = rot.count_admissible_checkpoint_targets(run["nh_run_dir"], ["03030303", "01010101", "02020202"],
                                                     sealing=run["sealing"], target=TARGET)
    assert counts == {"01010101": 0, "02020202": 3, "03030303": 0}

    _drop_in_all_epochs(run, {"01010101", "03030303"}, epochs=(1,))
    evidence = rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1], population=run["basins"])
    assert evidence["passed"], evidence["problems"]
    _drop_in_all_epochs(run, {"02020202"}, epochs=(1,))
    evidence = rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1], population=run["basins"])
    assert not evidence["passed"] and "02020202=3" in " ".join(evidence["problems"])


def test_default_counter_fails_closed_without_a_netcdf(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1,),
                         extra_config={"data_dir": (tmp_path / "nowhere").as_posix()})
    with pytest.raises(rot.WyRotationRunsError, match="expected one NetCDF"):
        rot.count_admissible_checkpoint_targets(run["nh_run_dir"], ["01010101"], sealing=run["sealing"],
                                                target=TARGET)
    # Inside the verifier the failure is a problem, and the missing list is still recorded.
    _drop_in_all_epochs(run, {"01010101"}, epochs=(1,))
    evidence = rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1], population=run["basins"])
    assert not evidence["passed"]
    assert evidence["missing_basins"] == ["01010101"]
    assert any("missing-basin count failed" in p and "expected one NetCDF" in p for p in evidence["problems"])


def test_default_counter_issue_times_match_the_split_admission_rule(tmp_path, contract_path):
    # A target finite at every row: the count must equal the issue hours whose target hour the
    # split contract's slice rule admits (admitted_target_windows shifted back by the lead).
    data_dir = tmp_path / "package"
    dates = pd.date_range("2021-09-25 00:00", "2022-10-05 23:00", freq="h")
    _write_package_basin(data_dir, "01010101", list(dates))
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1,),
                         extra_config={"data_dir": data_dir.as_posix()})
    cycle = next(c for c in wy.ROTATION_TABLE_V001 if c.cycle == 1)
    lead = pd.Timedelta(hours=run["sealing"].lead_hours)
    expected = sum(len(pd.date_range(w.first - lead, w.last - lead, freq="h"))
                   for w in wy.admitted_target_windows(cycle, "validation"))
    counts = rot.count_admissible_checkpoint_targets(run["nh_run_dir"], ["01010101"], sealing=run["sealing"],
                                                     target=TARGET)
    assert counts == {"01010101": expected}
    assert expected == 365 * 24 - 6


def test_verify_score_blind_run_fails_closed_on_sealing(tmp_path, contract_path):
    run = _synthetic_run(tmp_path, contract_path, cycle=1, epochs=(1,))
    with pytest.raises(rot.WyRotationRunsError, match="not sealed for cycle 2"):
        rot.verify_score_blind_run(run["nh_run_dir"], cycle=2, epochs=[1], population=run["basins"])
    nre.split_sealing_receipt_path(run["nh_run_dir"], "validation").unlink()
    with pytest.raises(nre.RawSpaceEvaluationError, match="no split-sealing receipt for the validation"):
        rot.verify_score_blind_run(run["nh_run_dir"], cycle=1, epochs=[1], population=run["basins"])


# --------------------------------------------------------------------------- runner end to end (fake NH)

def _load_runner():
    spec = importlib.util.spec_from_file_location("run_wy_rotation_cycle",
                                                  ROOT / "scripts" / "run_wy_rotation_cycle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def canary(tmp_path, monkeypatch):
    """A 2-epoch canary of cycle 1 from the real P19 config. On Windows the
    NH run tree (<canary>/runs/<run_id>_DDMM_HHMMSS/validation/model_epochNNN/
    validation_results.p) overflows MAX_PATH under this deep project root, so
    the campaign id is shortened for the test (all identity checks still run
    against the patched id); Moriah (Linux) has no such limit."""
    if not (P19_CONFIG.is_file() and P19_MANIFEST.is_file()):
        pytest.skip("frozen P19 config/manifest not present locally")
    monkeypatch.setattr(rot, "CAMPAIGN_ID", "wyr")
    run_id = "wyr__canary__cycle1__e2x2000"
    longest = tmp_path / "k" / run_id / "runs" / f"{run_id}_1511_120000" / "validation" / "model_epoch002" / \
        "validation_results.p.tmp"
    if len(str(longest)) >= 260 and __import__("os").name == "nt":
        pytest.skip(f"Windows MAX_PATH: {len(str(longest))} chars; use a shorter --basetemp")
    _prepare(tmp_path / "c")
    rot.prepare_canary(campaign_manifest_path=tmp_path / "c" / "campaign_manifest.json", cycle=1, epochs=2,
                       max_updates_per_epoch=2000, output_root=tmp_path / "k")
    return tmp_path / "k" / "canary_manifest.json"


@needs_p19
def test_runner_end_to_end_with_fake_nh(canary, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    population = wy.verify_basin_population(wy.load_split_contract(manifest["split_contract"]["path"]), ROOT)
    calls = {"train": 0, "tester": 0}
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})

    def fake_train(request):
        calls["train"] += 1
        config = yaml.safe_load(Path(request.config_path).read_text(encoding="utf-8"))
        nh_run_dir = Path(config["run_dir"]) / f"{config['experiment_name']}_1511_120000"
        nh_run_dir.mkdir(parents=True)
        (nh_run_dir / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        for e in range(1, request.additional_epochs + 1):
            (nh_run_dir / f"model_epoch{e:03d}.pt").write_bytes(b"w")
        (nh_run_dir / "output.log").write_text(_log_text(range(1, request.additional_epochs + 1)), encoding="utf-8")
        _write_receipts(nh_run_dir, nre.read_run_rotation_sealing(nh_run_dir), len(population), periods=("train",))

    def fake_tester_factory(nh_run_dir):
        calls["tester"] += 1
        sealing = nre.read_run_rotation_sealing(nh_run_dir)
        _write_receipts(nh_run_dir, sealing, len(population), periods=("validation",))
        start = pd.to_datetime(sealing.nh_dates["validation_start_date"], format="%d/%m/%Y")
        return FakeTester(nh_run_dir, population, pd.date_range(start, periods=3, freq="h"))

    monkeypatch.setattr(po, "default_train_chunk", fake_train)
    monkeypatch.setattr(runner, "_tester_factory", fake_tester_factory)
    assert runner.main(["--manifest", str(canary), "--expected-commit", "abc"]) == 0
    config_dir = Path(manifest["config_dir"])
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    evidence = json.loads((config_dir / runner.EVIDENCE_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and receipt["is_canary"] and receipt["trained_in_this_job"]
    assert receipt["git_commit"] == "abc" and set(receipt["epoch_end_timestamps"]) == {"1", "2"}
    assert evidence["passed"] and {r["n_basins"] for r in evidence["per_epoch"].values()} == {2307}
    assert calls == {"train": 1, "tester": 1}
    # a COMPLETE run is never rerun, not even with --resume-from-job; nothing is touched
    before = (config_dir / runner.RECEIPT_NAME).read_bytes()
    with pytest.raises(runner.RunRefused, match="COMPLETE; a rerun needs a new attempt id"):
        runner.main(["--manifest", str(canary), "--expected-commit", "abc"])
    with pytest.raises(runner.RunRefused, match="the receipt is COMPLETE"):
        runner.main(["--manifest", str(canary), "--expected-commit", "abc", "--resume-from-job", "none"])
    assert calls == {"train": 1, "tester": 1}
    assert (config_dir / runner.RECEIPT_NAME).read_bytes() == before
    assert not list(config_dir.glob("*.job*.json"))


@needs_p19
def test_runner_refuses_an_incomplete_checkpoint_set_and_records_failed(canary, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest, train_epochs=1)  # training stopped after epoch 1 of 2
    with pytest.raises(rot.WyRotationRunsError, match="not the flat 1..2 set"):
        runner.main(["--manifest", str(canary), "--expected-commit", "abc"])
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED" and receipt["trained_in_this_job"] is True
    # ... and that run cannot be resumed: a resume never trains
    with pytest.raises(runner.RunRefused, match="not the flat 1..2 set of a completed training"):
        runner.main(["--manifest", str(canary), "--expected-commit", "abc", "--resume-from-job", "none"])


def _cli(canary, *extra):
    return ["--manifest", str(canary), "--expected-commit", "abc", *extra]


@needs_p19
@pytest.mark.parametrize("leftover", ["runs", "wandb", "receipt", "evidence", "archive"])
def test_runner_refuses_any_leftover_of_an_earlier_attempt_before_writing(canary, monkeypatch, leftover):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setattr(po, "default_train_chunk", lambda request: pytest.fail("trained over a leftover"))
    path = {"runs": config_dir / "runs" / f"{manifest['run_id']}_1511_120000" / "model_epoch001.pt",
            "wandb": config_dir / "wandb" / "debug.log",
            "receipt": config_dir / runner.RECEIPT_NAME,
            "evidence": config_dir / runner.EVIDENCE_NAME,
            "archive": config_dir / "wy_rotation_run_receipt.job123.json"}[leftover]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"status": "FAILED", "slurm_job_id": "77"}', encoding="utf-8")
    listing = sorted(p.relative_to(config_dir).as_posix() for p in config_dir.rglob("*"))
    with pytest.raises(runner.RunRefused, match="refusing to run: .* already has"):
        runner.main(_cli(canary))
    assert sorted(p.relative_to(config_dir).as_posix() for p in config_dir.rglob("*")) == listing
    assert path.read_text(encoding="utf-8") == '{"status": "FAILED", "slurm_job_id": "77"}'


@needs_p19
def test_a_permission_error_fails_the_run_as_a_defect_for_inspection(canary, monkeypatch):
    """Omri, 2026-11-19 (gate-4 Q2); an ordinary failure carries no such marker."""
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    calls = _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=2)
    calls["fail_with"] = PermissionError(13, "Permission denied", "validation_results.p")
    with pytest.raises(PermissionError):
        runner.main(_cli(canary))
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED" and "PermissionError" in receipt["error"]
    assert "another job may own this run directory" in receipt["stopped_as_defect"]
    assert runner._defect_marker(RuntimeError("x")) == {}
    try:
        try:
            raise PermissionError(13, "denied")
        except PermissionError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert "PermissionError" in runner._defect_marker(outer)["stopped_as_defect"]


@needs_p19
def test_a_defect_stop_is_resumed_only_with_its_own_acknowledgement(canary, monkeypatch):
    """Decision C (Omri, 2026-11-19): --resume-from-job alone does not resume a
    run stopped as a defect; --acknowledge-defect-stop must name the same job,
    is refused without a resume and on a receipt without a defect stop, and is
    recorded in the new receipt. Every refusal leaves the config dir as it was."""
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    calls = _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=2)
    calls["fail_with"] = PermissionError(13, "Permission denied", "validation_results.p")
    with pytest.raises(PermissionError):
        runner.main(_cli(canary))
    receipt_path = config_dir / runner.RECEIPT_NAME
    failed_bytes = receipt_path.read_bytes()
    marker = json.loads(failed_bytes)["stopped_as_defect"]
    assert "another job may own this run directory" in marker

    def unchanged():
        assert receipt_path.read_bytes() == failed_bytes
        assert not list(config_dir.glob("*.job*.json")) and calls["train"] == 1
        assert not (config_dir / runner.LOCK_NAME).exists()

    with pytest.raises(runner.RunRefused, match=r"job 111 stopped as a defect .*--acknowledge-defect-stop 111"):
        runner.main(_cli(canary, "--resume-from-job", "111"))
    unchanged()
    with pytest.raises(runner.RunRefused, match="the defect stop to acknowledge is job 111's"):
        runner.main(_cli(canary, "--resume-from-job", "111", "--acknowledge-defect-stop", "112"))
    unchanged()
    with pytest.raises(runner.RunRefused, match="only valid with --resume-from-job"):
        runner.main(_cli(canary, "--acknowledge-defect-stop", "111"))
    unchanged()

    monkeypatch.setenv("SLURM_JOB_ID", "222")
    calls["fail_on_epoch"], calls["fail_with"] = None, None
    assert runner.main(_cli(canary, "--resume-from-job", "111", "--acknowledge-defect-stop", "111")) == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and receipt["resumed_from_job"] == "111"
    assert receipt["defect_acknowledged_job"] == "111" and receipt["acknowledged_stopped_as_defect"] == marker
    assert "stopped_as_defect" not in receipt
    assert (config_dir / "wy_rotation_run_receipt.job111.json").read_bytes() == failed_bytes
    from src.baseline import wy_rotation_scoring as sc

    chain = sc.resume_chain(config_dir)
    assert [(j["slurm_job_id"], j["stopped_as_defect"], j["defect_acknowledged_job"]) for j in chain] == [
        ("111", marker, None), ("222", None, "111")]


def _defect_setup(canary, monkeypatch, job="111"):
    """A run whose job ``job`` (None: no Slurm id) stopped as a defect at epoch 2."""
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    if job is None:
        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    else:
        monkeypatch.setenv("SLURM_JOB_ID", job)
    calls = _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=2)
    calls["fail_with"] = PermissionError(13, "Permission denied", "validation_results.p")
    with pytest.raises(PermissionError):
        runner.main(_cli(canary))
    return runner, config_dir, calls


@needs_p19
def test_two_defect_stops_are_resumed_each_under_its_own_acknowledgement(canary, monkeypatch):
    """111 stops as a defect; 222 resumes it acknowledged and stops as a defect
    itself; 333 must acknowledge 222 (not 111) and then completes. The runner and
    the scorer agree on the chain."""
    from src.baseline import wy_rotation_scoring as sc

    runner, config_dir, calls = _defect_setup(canary, monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    with pytest.raises(PermissionError):
        runner.main(_cli(canary, "--resume-from-job", "111", "--acknowledge-defect-stop", "111"))
    second = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert second["status"] == "FAILED" and second["defect_acknowledged_job"] == "111"
    assert "another job may own this run directory" in second["stopped_as_defect"]
    second_bytes = (config_dir / runner.RECEIPT_NAME).read_bytes()

    monkeypatch.setenv("SLURM_JOB_ID", "333")
    for extra in ((), ("--acknowledge-defect-stop", "111")):
        with pytest.raises(runner.RunRefused, match="job 222 stopped as a defect|defect stop to acknowledge is job 222"):
            runner.main(_cli(canary, "--resume-from-job", "222", *extra))
        assert (config_dir / runner.RECEIPT_NAME).read_bytes() == second_bytes
        assert not (config_dir / runner.LOCK_NAME).exists()
    calls["fail_on_epoch"], calls["fail_with"] = None, None
    assert runner.main(_cli(canary, "--resume-from-job", "222", "--acknowledge-defect-stop", "222")) == 0
    chain = sc.resume_chain(config_dir)
    assert [(j["slurm_job_id"], j["defect_acknowledged_job"], j["status"]) for j in chain] == [
        ("111", None, "FAILED"), ("222", "111", "FAILED"), ("333", "222", "COMPLETE")]
    assert chain[0]["stopped_as_defect"] and chain[1]["stopped_as_defect"] and chain[2]["stopped_as_defect"] is None
    assert calls["train"] == 1


@needs_p19
def test_a_resume_is_refused_when_the_scorer_would_refuse_the_existing_chain(canary, monkeypatch):
    """Hardening 1 (the reviewer's counterexample): 111 stops as a defect, 222
    resumed it without acknowledgement (as code before 39c478b allowed) and then
    failed normally. Resuming 222 is refused before anything is moved or written,
    because the scorer would refuse the chain."""
    runner, config_dir, calls = _defect_setup(canary, monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    calls["fail_with"] = None  # 222 fails normally at epoch 2
    with pytest.raises(RuntimeError, match="evaluation died at epoch 2"):
        runner.main(_cli(canary, "--resume-from-job", "111", "--acknowledge-defect-stop", "111"))
    receipt_path = config_dir / runner.RECEIPT_NAME
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    # what code before decision C wrote: no acknowledgement in 222's receipt
    del receipt["defect_acknowledged_job"], receipt["acknowledged_stopped_as_defect"]
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in config_dir.iterdir() if p.is_file()}
    evaluated = list(calls["evaluated"])
    monkeypatch.setenv("SLURM_JOB_ID", "333")
    calls["fail_on_epoch"] = None
    with pytest.raises(runner.RunRefused, match="the scorer would refuse this run's resume chain.*did not acknowledge"):
        runner.main(_cli(canary, "--resume-from-job", "222"))
    assert {p.name: p.read_bytes() for p in config_dir.iterdir() if p.is_file()} == before
    assert not (config_dir / runner.LOCK_NAME).exists() and calls["evaluated"] == evaluated


@needs_p19
def test_a_defect_stop_of_a_job_without_a_slurm_id_is_acknowledged_as_none(canary, monkeypatch):
    """The ``none`` job id (no SLURM_JOB_ID) works with the flag like any other."""
    from src.baseline import wy_rotation_scoring as sc

    runner, config_dir, calls = _defect_setup(canary, monkeypatch, job=None)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    with pytest.raises(runner.RunRefused, match="the defect stop to acknowledge is job none's"):
        runner.main(_cli(canary, "--resume-from-job", "none", "--acknowledge-defect-stop", "111"))
    calls["fail_on_epoch"], calls["fail_with"] = None, None
    assert runner.main(_cli(canary, "--resume-from-job", "none", "--acknowledge-defect-stop", "none")) == 0
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["resumed_from_job"] == "none" and receipt["defect_acknowledged_job"] == "none"
    chain = sc.resume_chain(config_dir)
    assert [(j["slurm_job_id"], j["defect_acknowledged_job"]) for j in chain] == [(None, None), ("222", "none")]


def test_the_flag_without_a_resume_is_refused_before_any_check_or_write(tmp_path, monkeypatch):
    """Hardening 5: refused right after parsing, before provenance, manifest or lock."""
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()

    def no_provenance(**kw):
        raise AssertionError("provenance must not be checked")

    monkeypatch.setattr(rc, "verify_commit_and_interpreter", no_provenance)
    missing = tmp_path / "no_such_manifest.json"
    with pytest.raises(runner.RunRefused, match="only valid with --resume-from-job"):
        runner.main(["--manifest", str(missing), "--expected-commit", "abc", "--acknowledge-defect-stop", "111"])
    assert list(tmp_path.iterdir()) == []


@needs_p19
def test_acknowledging_a_failure_that_was_no_defect_stop_is_refused(canary, monkeypatch):
    """Decision C: an acknowledgement is recorded only for a real defect stop."""
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    calls = _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=2)
    with pytest.raises(RuntimeError, match="evaluation died at epoch 2"):
        runner.main(_cli(canary))
    failed_bytes = (config_dir / runner.RECEIPT_NAME).read_bytes()
    with pytest.raises(runner.RunRefused, match="records no defect stop; there is nothing to acknowledge"):
        runner.main(_cli(canary, "--resume-from-job", "111", "--acknowledge-defect-stop", "111"))
    assert (config_dir / runner.RECEIPT_NAME).read_bytes() == failed_bytes
    assert not list(config_dir.glob("*.job*.json")) and calls["train"] == 1


@needs_p19
def test_runner_resume_re_evaluates_a_trained_run_only_when_the_failed_job_is_named(canary, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    calls = _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=2)  # e.g. time limit while evaluating
    with pytest.raises(RuntimeError, match="evaluation died at epoch 2"):
        runner.main(_cli(canary))
    receipt_path = config_dir / runner.RECEIPT_NAME
    failed_bytes = receipt_path.read_bytes()
    assert json.loads(failed_bytes)["status"] == "FAILED" and calls["train"] == 1
    assert "stopped_as_defect" not in json.loads(failed_bytes)

    # a plain rerun is refused and points at the explicit resume; nothing is touched
    with pytest.raises(runner.RunRefused, match="--resume-from-job 111"):
        runner.main(_cli(canary))
    # the wrong job, a malformed id, or another manifest are refused too
    with pytest.raises(runner.RunRefused, match="written by job 111"):
        runner.main(_cli(canary, "--resume-from-job", "112"))
    with pytest.raises(runner.RunRefused, match="not a Slurm job id"):
        runner.main(_cli(canary, "--resume-from-job", "../x"))
    tampered = json.loads(failed_bytes)
    tampered["manifest_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(runner.RunRefused, match="are not this run's"):
        runner.main(_cli(canary, "--resume-from-job", "111"))
    receipt_path.write_bytes(failed_bytes)
    assert not list(config_dir.glob("*.job*.json")) and calls["train"] == 1

    monkeypatch.setenv("SLURM_JOB_ID", "222")
    calls["fail_on_epoch"] = None
    assert runner.main(_cli(canary, "--resume-from-job", "111")) == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and receipt["trained_in_this_job"] is False and calls["train"] == 1
    assert (receipt["slurm_job_id"], receipt["resumed_from_job"], receipt["previous_status"]) == ("222", "111",
                                                                                                  "FAILED")
    assert receipt["previous_receipt_sha256"] == __import__("hashlib").sha256(failed_bytes).hexdigest()
    assert receipt["archived"] == {runner.RECEIPT_NAME: "wy_rotation_run_receipt.job111.json"}
    assert (config_dir / "wy_rotation_run_receipt.job111.json").read_bytes() == failed_bytes
    # epoch 1's pickle from job 111 is kept; only epoch 2 is evaluated by the resume
    assert [r["skipped_existing"] for r in receipt["evaluation"]] == [True, False]
    assert calls["evaluated"] == [1, 2]
    assert "defect_acknowledged_job" not in receipt  # an ordinary failure needs no acknowledgement
    # the resumed run is now COMPLETE: never again
    with pytest.raises(runner.RunRefused, match="the receipt is COMPLETE"):
        runner.main(_cli(canary, "--resume-from-job", "222"))


@needs_p19
def test_runner_resume_archives_the_previous_evidence_and_refuses_a_different_archive(canary, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    _fake_nh(monkeypatch, runner, manifest)
    real_verify = rot.verify_score_blind_run
    monkeypatch.setattr(rot, "verify_score_blind_run",
                        lambda *a, **k: {"passed": False, "problems": ["fake"], "per_epoch": {}, "missing_basins": []})
    with pytest.raises(rot.WyRotationRunsError, match="score-blind verification failed"):
        runner.main(_cli(canary))
    evidence_bytes = (config_dir / runner.EVIDENCE_NAME).read_bytes()
    (config_dir / "wy_rotation_score_blind_evidence.jobnone.json").write_text("other", encoding="utf-8")
    with pytest.raises(runner.RunRefused, match="a different wy_rotation_score_blind_evidence.jobnone.json"):
        runner.main(_cli(canary, "--resume-from-job", "none"))
    assert json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))["status"] == "FAILED"
    (config_dir / "wy_rotation_score_blind_evidence.jobnone.json").unlink()
    monkeypatch.setattr(rot, "verify_score_blind_run", real_verify)
    assert runner.main(_cli(canary, "--resume-from-job", "none")) == 0
    assert (config_dir / "wy_rotation_score_blind_evidence.jobnone.json").read_bytes() == evidence_bytes
    assert json.loads((config_dir / runner.EVIDENCE_NAME).read_text(encoding="utf-8"))["passed"]


def _failed_job_111(canary, monkeypatch, runner):
    """Job 111 on commit abc trains, writes epoch 1's pickle and dies evaluating epoch 2."""
    from src.baseline import sweep_v1_runtime_contract as rc

    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    calls = _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=2)
    with pytest.raises(RuntimeError, match="evaluation died at epoch 2"):
        runner.main(_cli(canary))
    assert not (config_dir / runner.LOCK_NAME).exists()  # released on the failure path too
    nh_run_dir = po.discover_nh_run_dir(config_dir, manifest["run_id"])
    assert rot.results_pickle_path(nh_run_dir, 1).is_file() and not rot.results_pickle_path(nh_run_dir, 2).exists()
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    calls["fail_on_epoch"] = None
    calls["evaluated"].clear()
    return config_dir, nh_run_dir, calls


@needs_p19
def test_runner_resume_on_the_same_commit_redoes_a_truncated_pickle(canary, monkeypatch):
    runner = _load_runner()
    config_dir, nh_run_dir, calls = _failed_job_111(canary, monkeypatch, runner)
    _damage_pickle(rot.results_pickle_path(nh_run_dir, 1), "truncated")  # killed while NH wrote epoch 1
    assert runner.main(_cli(canary, "--resume-from-job", "111")) == 0
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and calls["evaluated"] == [1, 2] and calls["train"] == 1
    assert receipt["previous_git_commit"] == "abc" == receipt["git_commit"]
    policy = receipt["resume_evaluation_policy"]
    assert policy["mode"] == "reuse_loadable" and "deleted_pickle_epochs" not in policy
    assert set(receipt["resume_reevaluated_epochs"]) == {"1", "2"}
    assert receipt["resume_reevaluated_epochs"]["1"].startswith("existing pickle does not load")
    assert receipt["resume_reevaluated_epochs"]["2"] == "no pickle present when this resume started"
    assert all(rot.results_pickle_problem(rot.results_pickle_path(nh_run_dir, e)) is None for e in (1, 2))
    assert not (config_dir / runner.LOCK_NAME).exists()


_RESUME_ON_DEF = ("--expected-commit", "def", "--resume-from-job", "111")
_REEVALUATE_ALL = "re-evaluated: commit differs, reevaluate_all"


@needs_p19
def test_runner_resume_on_another_commit_reevaluates_every_epoch(canary, monkeypatch):
    runner = _load_runner()
    config_dir, nh_run_dir, calls = _failed_job_111(canary, monkeypatch, runner)
    assert runner.main(["--manifest", str(canary), *_RESUME_ON_DEF]) == 0
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and calls["evaluated"] == [1, 2] and calls["train"] == 1
    assert (receipt["previous_git_commit"], receipt["git_commit"]) == ("abc", "def")
    policy = receipt["resume_evaluation_policy"]
    assert (policy["mode"], policy["deleted_pickle_epochs"]) == ("reevaluate_all", [1])  # job 111's epoch 1
    assert policy["deleted_pickle_epochs_meaning"].startswith("pickles present when this job started and deleted")
    assert receipt["resume_reevaluated_epochs"] == {"1": _REEVALUATE_ALL, "2": _REEVALUATE_ALL}
    assert [r["skipped_existing"] for r in receipt["evaluation"]] == [False, False]


@needs_p19
def test_a_killed_cross_commit_resume_leaves_an_honest_receipt_for_the_next(canary, monkeypatch):
    runner = _load_runner()
    config_dir, nh_run_dir, calls = _failed_job_111(canary, monkeypatch, runner)
    failed_bytes = (config_dir / runner.RECEIPT_NAME).read_bytes()

    # job 222 (def) is killed after deleting job 111's pickles, before archiving its
    # receipt: that receipt (commit abc) stays, so the next resume on def decides the same way
    real_archive = runner._archive_previous

    def killed(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "_archive_previous", killed)
    with pytest.raises(KeyboardInterrupt):
        runner.main(["--manifest", str(canary), *_RESUME_ON_DEF])
    assert (config_dir / runner.RECEIPT_NAME).read_bytes() == failed_bytes
    assert not rot.results_pickle_path(nh_run_dir, 1).exists() and calls["evaluated"] == []
    assert not (config_dir / runner.LOCK_NAME).exists()
    monkeypatch.setattr(runner, "_archive_previous", real_archive)

    # no pickle re-written: job 111 DID write epoch 1, and the receipt must not deny it
    assert runner.main(["--manifest", str(canary), *_RESUME_ON_DEF]) == 0
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and calls["evaluated"] == [1, 2]
    policy = receipt["resume_evaluation_policy"]
    assert (policy["mode"], policy["deleted_pickle_epochs"]) == ("reevaluate_all", [])
    assert receipt["resume_reevaluated_epochs"] == {"1": _REEVALUATE_ALL, "2": _REEVALUATE_ALL}
    assert not any("earlier job" in why for why in receipt["resume_reevaluated_epochs"].values())


@needs_p19
def test_a_resume_killed_after_archiving_points_to_the_archive(canary, monkeypatch):
    runner = _load_runner()
    config_dir, nh_run_dir, calls = _failed_job_111(canary, monkeypatch, runner)
    failed_bytes = (config_dir / runner.RECEIPT_NAME).read_bytes()
    real_write = runner._write_json

    def killed_before_started(path, payload):
        if Path(path).name == runner.RECEIPT_NAME and payload.get("status") == "STARTED":
            raise KeyboardInterrupt
        real_write(path, payload)

    monkeypatch.setattr(runner, "_write_json", killed_before_started)
    with pytest.raises(KeyboardInterrupt):
        runner.main(_cli(canary, "--resume-from-job", "111"))
    monkeypatch.setattr(runner, "_write_json", real_write)
    archive = config_dir / "wy_rotation_run_receipt.job111.json"
    assert not (config_dir / runner.RECEIPT_NAME).exists() and archive.read_bytes() == failed_bytes

    with pytest.raises(runner.RunRefused, match=r"Archived receipts here: wy_rotation_run_receipt\.job111\.json "
                                                r"\(job 111, status FAILED\)\. .*check that no job for this run is "
                                                r"alive.*restore by hand: rename wy_rotation_run_receipt\.job111\."
                                                r"json back to wy_rotation_run_receipt\.json.*--resume-from-job 111$"):
        runner.main(_cli(canary, "--resume-from-job", "111"))
    assert archive.read_bytes() == failed_bytes and not (config_dir / runner.LOCK_NAME).exists()
    archive.rename(config_dir / runner.RECEIPT_NAME)  # the operator's restore, as the message says
    assert runner.main(_cli(canary, "--resume-from-job", "111")) == 0
    assert calls["evaluated"] == [2]  # same commit: job 111's valid epoch 1 pickle is kept


def test_resume_evaluation_policy_is_one_decision():
    runner = _load_runner()
    assert runner._resume_evaluation_policy("abc", "abc")["mode"] == "reuse_loadable"
    assert runner._resume_evaluation_policy("abc", "def")["mode"] == "reevaluate_all"
    assert runner._resume_evaluation_policy(None, "def")["mode"] == "reevaluate_all"  # unrecorded: assume differs
    assert runner._resume_evaluation_policy(None, None)["mode"] == "reevaluate_all"


@needs_p19
def test_runner_refuses_a_second_runner_while_the_first_holds_the_lock(canary, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setenv("SLURM_JOB_ID", "333")
    calls = _fake_nh(monkeypatch, runner, manifest)
    train = po.default_train_chunk
    seen = {}

    def train_while_a_second_runner_starts(request):
        owner = json.loads((config_dir / runner.LOCK_NAME / "owner.json").read_text(encoding="utf-8"))
        seen["owner"] = owner
        for argv in (_cli(canary), _cli(canary, "--resume-from-job", "333")):
            with pytest.raises(runner.RunRefused, match=r"job 333 on host .* \(pid \d+\), since .*remove .* by hand"):
                runner.main(argv)
        train(request)

    monkeypatch.setattr(po, "default_train_chunk", train_while_a_second_runner_starts)
    assert runner.main(_cli(canary)) == 0
    assert seen["owner"]["slurm_job_id"] == "333" and seen["owner"]["pid"] == __import__("os").getpid()
    assert calls["train"] == 1 and not (config_dir / runner.LOCK_NAME).exists()
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE"  # the refused runners changed nothing


@needs_p19
@pytest.mark.parametrize("owner_record", ["valid", "missing", "garbled"])
def test_runner_refuses_a_stale_lock_and_leaves_it_for_the_operator(canary, monkeypatch, owner_record):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    config_dir = Path(manifest["config_dir"])
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setattr(po, "default_train_chunk", lambda request: pytest.fail("trained under a held lock"))
    lock = config_dir / runner.LOCK_NAME
    lock.mkdir()  # e.g. left by job 999, SIGKILLed
    if owner_record == "valid":
        (lock / "owner.json").write_text(json.dumps({"slurm_job_id": "999", "host": "n7", "pid": 42,
                                                     "acquired_utc": "2026-11-18T10:00:00Z", "token": "t"}))
        who = r"job 999 on host n7 \(pid 42\), since 2026-11-18T10:00:00Z"
    else:
        if owner_record == "garbled":
            (lock / "owner.json").write_text("{not json")
        who = "an owner whose record is missing or unreadable"
    listing = sorted(p.relative_to(config_dir).as_posix() for p in config_dir.rglob("*"))
    with pytest.raises(runner.RunRefused, match=f"{who}.*SIGKILL.*check that the job is dead.*by hand"):
        runner.main(_cli(canary))
    assert sorted(p.relative_to(config_dir).as_posix() for p in config_dir.rglob("*")) == listing
    assert not (config_dir / runner.RECEIPT_NAME).exists()


def test_release_run_lock_leaves_a_lock_that_is_not_its_own(tmp_path, capsys):
    runner = _load_runner()
    mine = runner._acquire_run_lock(tmp_path)
    lock = tmp_path / runner.LOCK_NAME
    (lock / "owner.json").write_text(json.dumps({**mine, "token": "someone-else"}), encoding="utf-8")
    runner._release_run_lock(tmp_path, mine)
    assert lock.is_dir() and "left in place" in capsys.readouterr().err
    (lock / "owner.json").write_text(json.dumps(mine), encoding="utf-8")
    runner._release_run_lock(tmp_path, mine)
    assert not lock.exists()


@pytest.mark.parametrize("record", ["[]", "null", "\"token\"", "42", "{\"token\": 1"])
def test_release_run_lock_survives_a_malformed_owner_file(tmp_path, capsys, record):
    # review N3 (2026-11-18): valid JSON that is not an object made held.get raise
    runner = _load_runner()
    mine = runner._acquire_run_lock(tmp_path)
    lock = tmp_path / runner.LOCK_NAME
    (lock / "owner.json").write_text(record, encoding="utf-8")
    runner._release_run_lock(tmp_path, mine)  # no exception
    assert lock.is_dir() and (lock / "owner.json").read_text(encoding="utf-8") == record
    assert "left in place" in capsys.readouterr().err


@pytest.mark.parametrize("record", ["[]", "null", "\"x\""])
def test_acquire_run_lock_refuses_cleanly_over_a_malformed_owner_file(tmp_path, record):
    runner = _load_runner()
    lock = tmp_path / runner.LOCK_NAME
    lock.mkdir()
    (lock / "owner.json").write_text(record, encoding="utf-8")
    with pytest.raises(runner.RunRefused, match="an owner whose record is missing or unreadable"):
        runner._acquire_run_lock(tmp_path)
    assert (lock / "owner.json").read_text(encoding="utf-8") == record


def _archive_receipt(config_dir, runner, job, *, resumed_from=None, status="FAILED", evidence=False):
    payload = {"status": status, "slurm_job_id": job, "resumed_from_job": resumed_from}
    (config_dir / runner._archive_name(runner.RECEIPT_NAME, job)).write_text(json.dumps(payload), encoding="utf-8")
    if evidence:
        (config_dir / runner._archive_name(runner.EVIDENCE_NAME, job)).write_text("{}", encoding="utf-8")


def test_restore_hint_names_the_archive_of_the_requested_job_when_it_is_the_head(tmp_path):
    # review S1 (2026-11-18): name the archive to restore, not a <JOBID> placeholder
    runner = _load_runner()
    _archive_receipt(tmp_path, runner, "111")
    _archive_receipt(tmp_path, runner, "222", resumed_from="111")
    hint = runner._archive_restore_hint(tmp_path, "222")
    assert "rename wy_rotation_run_receipt.job222.json back to wy_rotation_run_receipt.json" in hint
    assert "(there is no wy_rotation_score_blind_evidence.job222.json)" in hint
    assert hint.endswith("--resume-from-job 222") and "<JOBID>" not in hint and "not the head" not in hint


def test_restore_hint_names_a_stale_requested_job_and_chooses_the_head(tmp_path):
    # gate-4 review R6: job 111 was resumed by 222, so restoring 111 would roll the run back
    runner = _load_runner()
    _archive_receipt(tmp_path, runner, "111", evidence=True)
    _archive_receipt(tmp_path, runner, "222", resumed_from="111", evidence=True)
    hint = runner._archive_restore_hint(tmp_path, "111")
    assert "Job 111 is not the head of the resume chain; the head is job 222." in hint
    assert "rename wy_rotation_run_receipt.job222.json back to wy_rotation_run_receipt.json" in hint
    assert "rename wy_rotation_run_receipt.job111.json" not in hint
    assert hint.endswith("--resume-from-job 222")


def test_restore_hint_names_a_requested_job_that_is_not_a_head_when_the_head_is_ambiguous(tmp_path):
    runner = _load_runner()
    _archive_receipt(tmp_path, runner, "111")
    _archive_receipt(tmp_path, runner, "222", resumed_from="111")
    _archive_receipt(tmp_path, runner, "333", resumed_from="111")  # two heads
    hint = runner._archive_restore_hint(tmp_path, "111")
    assert "Job 111 is not the head of the resume chain." in hint
    assert "No single one is the latest" in hint and "rename" not in hint


def test_restore_hint_without_a_job_names_the_head_of_the_resume_chain(tmp_path):
    runner = _load_runner()
    _archive_receipt(tmp_path, runner, "111")
    _archive_receipt(tmp_path, runner, "222", resumed_from="111", evidence=True)
    hint = runner._archive_restore_hint(tmp_path)
    assert ("rename wy_rotation_run_receipt.job222.json back to wy_rotation_run_receipt.json and "
            "wy_rotation_score_blind_evidence.job222.json back to wy_rotation_score_blind_evidence.json") in hint
    assert hint.endswith("--resume-from-job 222")
    # a requested job without an archive also falls back to the chain head
    assert runner._archive_restore_hint(tmp_path, "999").endswith("--resume-from-job 222")


def test_restore_hint_chooses_none_when_the_chain_head_is_ambiguous(tmp_path):
    runner = _load_runner()
    _archive_receipt(tmp_path, runner, "111")
    _archive_receipt(tmp_path, runner, "333")  # two unrelated archives: neither names the other
    (tmp_path / runner._archive_name(runner.RECEIPT_NAME, "444")).write_text("[1]", encoding="utf-8")
    hint = runner._archive_restore_hint(tmp_path)
    assert "No single one is the latest" in hint and "rename" not in hint
    assert "job 444, status unreadable" in hint
    assert runner._archive_restore_hint(tmp_path / "nothing_here_dir") == ""


def test_refusal_of_an_existing_run_without_a_receipt_names_the_archive(tmp_path):
    runner = _load_runner()
    _archive_receipt(tmp_path, runner, "111")
    with pytest.raises(runner.RunRefused, match=r"inspect it by hand; nothing was written\. Archived receipts here: "
                                                r".*rename wy_rotation_run_receipt\.job111\.json back"):
        runner._refuse_existing_run(tmp_path, "r1")


@pytest.mark.parametrize("fails", ["write", "replace"])
def test_acquire_run_lock_takes_the_lock_back_down_when_the_owner_write_fails(tmp_path, monkeypatch, fails):
    import os

    runner = _load_runner()
    if fails == "write":  # e.g. quota: nothing (or half a file) written
        real_write_text = Path.write_text

        def write_text(self, *a, **k):
            if self.name == "owner.json.tmp":
                real_write_text(self, "{\"slurm_job_id\": ", encoding="utf-8")
                raise OSError("Disk quota exceeded")
            return real_write_text(self, *a, **k)

        monkeypatch.setattr(Path, "write_text", write_text)
    else:
        def replace(*a, **k):
            raise OSError("I/O error")

        monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="quota|I/O"):
        runner._acquire_run_lock(tmp_path)
    assert list(tmp_path.iterdir()) == []  # no empty or half-written lock left to block later runners


def test_release_run_lock_never_raises_and_leaves_what_it_cannot_remove(tmp_path, monkeypatch, capsys):
    runner = _load_runner()
    mine = runner._acquire_run_lock(tmp_path)

    def rmdir(self):
        raise OSError("Device or resource busy")

    monkeypatch.setattr(Path, "rmdir", rmdir)
    runner._release_run_lock(tmp_path, mine)  # no exception
    assert (tmp_path / runner.LOCK_NAME).is_dir()
    assert "could not remove" in capsys.readouterr().err


@needs_p19
def test_a_lock_release_failure_never_hides_the_runs_own_error(canary, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=1)
    real_rmdir = Path.rmdir

    def rmdir(self):
        if self.name == runner.LOCK_NAME:
            raise OSError("Device or resource busy")
        return real_rmdir(self)

    monkeypatch.setattr(Path, "rmdir", rmdir)
    with pytest.raises(RuntimeError, match="evaluation died at epoch 1"):
        runner.main(_cli(canary))
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED"


def test_runner_refuses_on_provenance_failure(tmp_path, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc

    runner = _load_runner()

    def refuse(**kw):
        raise rc.RuntimeContractError("dirty tree")

    monkeypatch.setattr(rc, "verify_commit_and_interpreter", refuse)
    with pytest.raises(SystemExit, match="provenance"):
        runner.main(["--manifest", str(tmp_path / "none.json"), "--expected-commit", "abc"])


# --------------------------------------------------------------------------- runner with W&B stage A (fake wandb)

def _tracked_policy(tmp_path) -> Path:
    policy = yaml.safe_load((ROOT / "config" / "wy_rotation_wandb_policy_v001.yaml").read_text(encoding="utf-8"))
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    return path


def _fake_nh(monkeypatch, runner, manifest, *, train_epochs=None, fail_on_epoch=None) -> dict:
    """Fake NH training + tester. ``train_epochs`` < the config's epochs leaves
    an interrupted checkpoint set; ``calls["fail_on_epoch"]`` makes the tester
    die at that epoch (settable between runs)."""
    population = wy.verify_basin_population(wy.load_split_contract(manifest["split_contract"]["path"]), ROOT)
    calls = {"train": 0, "evaluated": [], "fail_on_epoch": fail_on_epoch}

    def fake_train(request):
        calls["train"] += 1
        n = request.additional_epochs if train_epochs is None else train_epochs
        config = yaml.safe_load(Path(request.config_path).read_text(encoding="utf-8"))
        nh_run_dir = Path(config["run_dir"]) / f"{config['experiment_name']}_1511_120000"
        nh_run_dir.mkdir(parents=True)
        (nh_run_dir / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        for e in range(1, n + 1):
            (nh_run_dir / f"model_epoch{e:03d}.pt").write_bytes(b"w")
        (nh_run_dir / "output.log").write_text(_log_text(range(1, n + 1)), encoding="utf-8")
        _write_receipts(nh_run_dir, nre.read_run_rotation_sealing(nh_run_dir), len(population), periods=("train",))

    class DyingTester(FakeTester):
        def evaluate(self, *, epoch, save_results, metrics):
            if epoch == calls["fail_on_epoch"]:
                raise calls.get("fail_with") or RuntimeError(f"evaluation died at epoch {epoch}")
            calls["evaluated"].append(epoch)
            super().evaluate(epoch=epoch, save_results=save_results, metrics=metrics)

    def fake_tester_factory(nh_run_dir):
        sealing = nre.read_run_rotation_sealing(nh_run_dir)
        _write_receipts(nh_run_dir, sealing, len(population), periods=("validation",))
        start = pd.to_datetime(sealing.nh_dates["validation_start_date"], format="%d/%m/%Y")
        return DyingTester(nh_run_dir, population, pd.date_range(start, periods=3, freq="h"))

    monkeypatch.setattr(po, "default_train_chunk", fake_train)
    monkeypatch.setattr(runner, "_tester_factory", fake_tester_factory)
    return calls


@needs_p19
def test_runner_with_wandb_policy_tracks_stage_a_only(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from src.baseline import wy_rotation_tracking as trk
    from tests.test_wy_rotation_tracking import install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setenv("SLURM_JOB_ID", "46800001")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "46800000")
    monkeypatch.setenv("SLURM_JOB_NAME", "wyrot")
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    _fake_nh(monkeypatch, runner, manifest)
    assert runner.main(["--manifest", str(canary), "--expected-commit", "abc",
                        "--wandb-policy", str(_tracked_policy(tmp_path))]) == 0
    config_dir = Path(manifest["config_dir"])
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE"
    assert receipt["wandb"]["backend"] == "wandb" and not receipt["wandb"]["degraded"]
    assert receipt["wandb"]["id"] == trk.wandb_run_id(manifest["run_id"])
    (run,) = fake.runs
    kw = run.init_kwargs
    assert (kw["name"], kw["group"], kw["job_type"]) == ("canary-c1-base", "canary", "canary")
    assert kw["dir"] == str(config_dir / "wandb") and kw["config"]["checkpoint_wy"] == 2022
    assert kw["config"]["git_commit"] == "abc" and kw["config"]["hyperparameters"]["seq_length"] == 120
    # x_disable_meta keeps the Slurm env out of W&B: the job's ids come through the run config
    assert {k: v for k, v in kw["config"].items() if k.startswith("slurm")} == {
        "slurm_job_id": "46800001", "slurm_array_job_id": "46800000"}
    assert (receipt["slurm_job_id"], receipt["slurm_array_job_id"]) == ("46800001", "46800000")
    losses = [p for p in run.logs if "train/avg_total_loss" in p]
    assert [p["epoch"] for p in losses] == [1, 2]
    for payload in run.logs:  # every key sent passed the stage-A gate
        trk.check_metric_keys(payload)
    trk.check_metric_keys(run.summary)
    assert run.summary["verify/passed"] is True and run.summary["status/receipt"] == "COMPLETE"
    assert run.uploaded_names() == sorted(
        ["flashnh/config.yaml", f"flashnh/{runner.EVIDENCE_NAME}", f"flashnh/{runner.RECEIPT_NAME}"])
    assert run.exit_code == 0
    # the fake W&B finish writes its own files/config.yaml through any link, as
    # real W&B did in smoke job 46762307: the frozen config must be untouched
    assert rot.sha256_file(config_dir / "config.yaml") == manifest["config_sha256"]
    rot.verify_canary_manifest(manifest)


@needs_p19
def test_runner_completes_when_wandb_init_fails(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from tests.test_wy_rotation_tracking import install_fake_wandb

    install_fake_wandb(monkeypatch, fail_init=True)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest)
    with pytest.warns(RuntimeWarning):
        assert runner.main(["--manifest", str(canary), "--expected-commit", "abc",
                            "--wandb-policy", str(_tracked_policy(tmp_path))]) == 0
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE"
    assert receipt["wandb"]["degraded"] and "rotation_init" in receipt["wandb"]["degraded_operations"]


@needs_p19
def test_runner_failure_finishes_the_wandb_run_as_failed(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from tests.test_wy_rotation_tracking import install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest, train_epochs=1)
    with pytest.raises(rot.WyRotationRunsError, match="not the flat 1..2 set"):
        runner.main(["--manifest", str(canary), "--expected-commit", "abc",
                     "--wandb-policy", str(_tracked_policy(tmp_path))])
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    (run,) = fake.runs
    assert receipt["status"] == "FAILED" and run.exit_code == 1 and run.summary["status/receipt"] == "FAILED"
    assert run.uploaded_names() == [f"flashnh/{runner.RECEIPT_NAME}"]  # no stale evidence uploaded
    assert receipt["wandb"]["finished"] is True and "finished_in_finally" not in receipt["wandb"]


def _counting_finish(run):
    """Wrap a fake run's finish to count calls."""
    original = run.finish
    run.finish_calls = 0

    def finish(exit_code=0):
        run.finish_calls += 1
        original(exit_code=exit_code)

    run.finish = finish


@needs_p19
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, lambda: SystemExit("terminated by signal 15")])
def test_runner_finishes_wandb_in_finally_when_a_signal_hits_the_complete_close(canary, monkeypatch, tmp_path,
                                                                                interrupt):
    from src.baseline import sweep_v1_runtime_contract as rc
    from src.baseline import wy_rotation_tracking as trk
    from tests.test_wy_rotation_tracking import install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest)

    def summary_interrupted(self, receipt, evidence=None):
        _counting_finish(self.run._wandb_run)
        raise interrupt()  # before _close_tracker reaches finish()

    monkeypatch.setattr(trk.RotationTracker, "log_receipt_summary", summary_interrupted)
    with pytest.raises((KeyboardInterrupt, SystemExit)):
        runner.main(_cli(canary, "--wandb-policy", str(_tracked_policy(tmp_path))))
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    (run,) = fake.runs
    assert receipt["status"] == "COMPLETE" and "post_complete_error" in receipt
    assert run.exit_code == 0 and run.finish_calls == 1
    assert receipt["wandb"]["finished"] is True and receipt["wandb"]["finished_in_finally"] is True


@needs_p19
def test_runner_finishes_wandb_in_finally_when_a_signal_hits_the_failed_close(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from src.baseline import wy_rotation_tracking as trk
    from tests.test_wy_rotation_tracking import install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest, fail_on_epoch=1)

    def save_interrupted(self, path):
        _counting_finish(self.run._wandb_run)
        runner._raise_on_sigterm(15, None)  # Slurm time limit while uploading the FAILED receipt

    monkeypatch.setattr(trk.RotationTracker, "save_file", save_interrupted)
    with pytest.raises(SystemExit, match="signal 15"):
        runner.main(_cli(canary, "--wandb-policy", str(_tracked_policy(tmp_path))))
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    (run,) = fake.runs
    assert receipt["status"] == "FAILED" and "evaluation died at epoch 1" in receipt["error"]
    assert run.exit_code == 1 and run.finish_calls == 1 and receipt["wandb"]["finished_in_finally"] is True


@needs_p19
def test_runner_finishes_wandb_once_when_the_close_raises_an_ordinary_error(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from src.baseline import wy_rotation_tracking as trk
    from tests.test_wy_rotation_tracking import install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest)

    def summary_broken(self, receipt, evidence=None):
        _counting_finish(self.run._wandb_run)
        raise OSError("disk full")

    monkeypatch.setattr(trk.RotationTracker, "log_receipt_summary", summary_broken)
    assert runner.main(_cli(canary, "--wandb-policy", str(_tracked_policy(tmp_path)))) == 0
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    (run,) = fake.runs
    assert receipt["status"] == "COMPLETE" and "disk full" in receipt["wandb"]["close_error"]
    assert run.exit_code == 0 and run.finish_calls == 1 and receipt["wandb"]["finished_in_finally"] is True


@needs_p19
def test_runner_finishes_an_orphan_wandb_run_when_a_signal_ends_init(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from tests.test_wy_rotation_tracking import FakeRun, install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    runner = _load_runner()

    def init(**kwargs):  # the run started, then SIGTERM before init_rotation_tracker returned
        fake.run = FakeRun(**kwargs)
        runner._raise_on_sigterm(15, None)

    fake.init = init
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setattr(po, "default_train_chunk", lambda request: pytest.fail("trained after a signal"))
    with pytest.raises(SystemExit, match="signal 15"):
        runner.main(_cli(canary, "--wandb-policy", str(_tracked_policy(tmp_path))))
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED" and fake.run.exit_code == 1


def test_runner_refuses_a_missing_wandb_policy_before_writing_anything(tmp_path, monkeypatch):
    from src.baseline import sweep_v1_runtime_contract as rc
    from src.baseline.wandb_tracking import TrackingError

    runner = _load_runner()
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    with pytest.raises(TrackingError, match="not found"):
        runner.main(["--manifest", str(tmp_path / "none.json"), "--expected-commit", "abc",
                     "--wandb-policy", str(tmp_path / "absent.yaml")])


@needs_p19
def test_runner_keeps_complete_when_a_signal_arrives_during_wandb_close(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from tests.test_wy_rotation_tracking import install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    _fake_nh(monkeypatch, runner, manifest)
    original_init = fake.init

    def init(**kwargs):
        run = original_init(**kwargs)
        run.finish = lambda exit_code=0: runner._raise_on_sigterm(15, None)  # Slurm time limit mid-finish
        return run

    fake.init = init
    with pytest.raises(SystemExit, match="signal 15"):
        runner.main(["--manifest", str(canary), "--expected-commit", "abc",
                     "--wandb-policy", str(_tracked_policy(tmp_path))])
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and "signal 15" in receipt["post_complete_error"]


@needs_p19
def test_runner_records_failed_when_a_signal_arrives_during_wandb_init(canary, monkeypatch, tmp_path):
    from src.baseline import sweep_v1_runtime_contract as rc
    from tests.test_wy_rotation_tracking import install_fake_wandb

    fake = install_fake_wandb(monkeypatch)
    fake.init = lambda **kwargs: runner._raise_on_sigterm(15, None)
    runner = _load_runner()
    manifest = json.loads(canary.read_text(encoding="utf-8"))
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    monkeypatch.setattr(po, "default_train_chunk", lambda request: pytest.fail("trained after a signal"))
    with pytest.raises(SystemExit, match="signal 15"):
        runner.main(["--manifest", str(canary), "--expected-commit", "abc",
                     "--wandb-policy", str(_tracked_policy(tmp_path))])
    receipt = json.loads((Path(manifest["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "FAILED" and "signal 15" in receipt["error"]


@pytest.mark.parametrize("os_name, failures, expect_written", [("nt", 2, True), ("nt", 99, False), ("posix", 1, False)])
def test_write_json_retries_a_brief_windows_replace_lock_only(tmp_path, monkeypatch, os_name, failures, expect_written):
    runner = _load_runner()
    calls = {"n": 0}
    real_replace = Path.replace

    def flaky_replace(self, target):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise PermissionError(13, "Access is denied")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr(runner.os, "name", os_name)
    monkeypatch.setattr(runner.time, "sleep", lambda _s: None)
    target = tmp_path / "receipt.json"
    if expect_written:
        runner._write_json(target, {"status": "COMPLETE"})
        assert json.loads(target.read_text(encoding="utf-8")) == {"status": "COMPLETE"}
        assert calls["n"] == failures + 1
    else:
        with pytest.raises(PermissionError):
            runner._write_json(target, {"status": "COMPLETE"})
        assert not target.exists()
        assert calls["n"] == (runner._REPLACE_TRIES if os_name == "nt" else 1)
