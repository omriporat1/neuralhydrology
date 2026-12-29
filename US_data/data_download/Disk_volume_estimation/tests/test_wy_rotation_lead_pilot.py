"""Lead-time pilot (1, 3 and 12 h beside the 6 h baseline of one cycle).

Code under test: ``wy_rotation_lead_contracts``, ``wy_rotation_lead_pilot``,
the places that accept a pilot contract (``nh_raw_space_evaluation``,
``nh_dataset``, ``wy_rotation_runs.verify_campaign_row``,
``wy_rotation_tracking``, ``scripts/run_wy_rotation_cycle.py``) and the places
that must keep refusing one (one-time openings, scorers, canaries).

The loader tests use the synthetic package of ``test_nh_split_sealing``: every
observation value names its own observation time, and sealed or WY2026 hours
hold a sentinel. No test reads a real package file, a simulation or a score.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import wy_rotation_lead_contracts as lc
from src.baseline import wy_rotation_lead_pilot as lp
from src.baseline import wy_rotation_runs as rot
from src.baseline import wy_rotation_split as wy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_nh_split_sealing as seal  # noqa: E402
import test_wy_rotation_runs as rt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V001_SHA = "125b071b261fcc8a0bbb50254dc3babf9ad0eb2cb3b15e804910ff66d7422983"
FROZEN_FILE = ROOT / ".scratch_local" / "wy_rotation_split_v001" / "split_contract_v001_FROZEN.json"
LOCAL_BASELINE = ROOT / ".scratch_local" / "wy_rotation_runs_v001" / "local_preview" / "campaign_manifest.json"
LEADS = (1, 3, 12)
CYCLES = {c.cycle: c for c in wy.ROTATION_TABLE_V001}
HOUR = pd.Timedelta(hours=1)
needs_p19 = rt.needs_p19


# --------------------------------------------------------------------------- the 6 h path is unchanged

def test_the_6h_contract_is_byte_identical(tmp_path):
    contract = wy.build_split_contract()
    assert contract["checksum_sha256"] == V001_SHA == nre.FROZEN_SPLIT_CONTRACT_CHECKSUMS[contract["contract_id"]]
    path = wy.write_split_contract(tmp_path / "c.json", contract)
    if FROZEN_FILE.is_file():
        assert json.loads(path.read_text()) == json.loads(FROZEN_FILE.read_text())
    assert lc.load_rotation_contract(path) == wy.load_split_contract(path) == contract


@needs_p19
@pytest.mark.skipif(not LOCAL_BASELINE.is_file(), reason="recorded baseline configs not present locally")
def test_the_6h_configs_are_byte_identical_to_the_recorded_ones():
    recorded = json.loads(LOCAL_BASELINE.read_text(encoding="utf-8"))
    again = rot.prepare_campaign(base_config_path=rt.P19_CONFIG, base_manifest_path=rt.P19_MANIFEST,
                                 output_root=LOCAL_BASELINE.parent, runtime_project_root=ROOT, write=False)
    assert [r["config_sha256"] for r in again["runs"]] == [r["config_sha256"] for r in recorded["runs"]]
    for row in recorded["runs"]:
        assert rot.sha256_file(Path(row["config_dir"]) / "config.yaml") == row["config_sha256"]


# --------------------------------------------------------------------------- pilot contracts

def _differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in _differences(a.get(k), b.get(k), f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for x, y in zip(a, b) for d in _differences(x, y, f"{path}/N")]
    return [] if type(a) is type(b) and a == b else [path]


@pytest.mark.parametrize("lead", LEADS)
def test_a_pilot_contract_differs_from_v001_only_where_the_lead_enters(lead):
    v001, pilot = wy.build_split_contract(), lc.build_lead_contract(lead)
    allowed = re.compile(r"/(checksum_sha256|contract_id|decision_ref|conventions/lead_hours)"
                         r"|/cycles/N/periods/(train|validation|test)/"
                         r"(admitted_target_windows/N/(first_utc|n_hours)|boundary_unadmitted_target_hours/N)")
    differing = set(_differences(v001, pilot))
    assert {"/contract_id", "/conventions/lead_hours"} <= differing
    # boundary counts are keyed by water year, so replace the year before matching
    assert not [d for d in differing if not allowed.fullmatch(re.sub(r"/20\d\d$", "/N", d))]
    assert pilot["conventions"]["lead_hours"] == lead
    assert pilot["checksum_sha256"] == nre.FROZEN_SPLIT_CONTRACT_CHECKSUMS[pilot["contract_id"]]
    for cycle in pilot["cycles"]:
        for period, entry in cycle["periods"].items():
            readable, admitted = entry["readable_observation_windows"], entry["admitted_target_windows"]
            assert len(readable) == len(admitted)
            for r, a in zip(readable, admitted):
                # the partial WY2021 slice starts with the package, not with the water year
                start = max(pd.Timestamp(r["first_utc"][:-1]), wy.PACKAGE_FIRST_HOUR)
                assert pd.Timestamp(a["first_utc"][:-1]) == start + lead * HOUR and a["last_utc"] == r["last_utc"]
                assert pd.Timestamp(a["last_utc"][:-1]) <= wy.OBSERVATION_UPPER_BOUND


@pytest.mark.parametrize("lead", [0, 2, 6, 24, -1, True, 1.0, "3", None])
def test_no_other_lead_has_a_contract_a_target_or_a_run_name(lead):
    with pytest.raises(wy.WyRotationSplitError, match="no pilot split contract"):
        lc.build_lead_contract(lead)
    with pytest.raises(rot.WyRotationRunsError, match="not one of the pilot leads"):
        lp.lead_target(lead)
    with pytest.raises(rot.WyRotationRunsError, match="not one of the pilot leads"):
        lp.lead_pilot_run_identity(3, lead)


def _write_contract(path: Path, contract) -> Path:
    path.write_text(contract if isinstance(contract, str) else json.dumps(contract), encoding="utf-8")
    return path


@pytest.mark.parametrize("resign", [False, True])
@pytest.mark.parametrize("edit", ["lead", "window", "population", "upper_bound", "type"])
def test_an_edited_pilot_contract_is_refused_even_when_rechecksummed(tmp_path, edit, resign):
    contract = lc.build_lead_contract(3)
    if edit == "lead":
        contract["conventions"]["lead_hours"] = 1
    elif edit == "window":
        contract["cycles"][2]["periods"]["train"]["readable_observation_windows"][-1]["last_utc"] = \
            "2025-10-31T23:00:00Z"
    elif edit == "population":
        contract["basin_population"]["count"] = 2557
    elif edit == "upper_bound":
        contract["observation_upper_bound_utc"] = "2025-12-31T23:00:00Z"
    else:
        contract["conventions"]["lead_hours"] = 3.0
    if resign:
        contract["checksum_sha256"] = wy.canonical_json_sha256(
            {k: v for k, v in contract.items() if k != "checksum_sha256"})
    path = _write_contract(tmp_path / "c.json", contract)
    with pytest.raises(wy.WyRotationSplitError, match="differs from the 3 h pilot derivation"):
        lc.load_rotation_contract(path)
    with pytest.raises(wy.WyRotationSplitError):
        lc.verify_rotation_population(contract, ROOT)
    with pytest.raises(nre.RawSpaceEvaluationError, match="refused"):
        nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(path), nre.ROTATION_CYCLE_CONFIG_KEY: 3})


def test_a_v001_contract_with_another_lead_or_a_foreign_id_is_still_refused(tmp_path):
    for change in ({"conventions": {**wy.build_split_contract()["conventions"], "lead_hours": 3}},
                   {"contract_id": "flashnh_wy_rotation_split_lead02_v001"}):
        path = _write_contract(tmp_path / "c.json", {**wy.build_split_contract(), **change})
        with pytest.raises(wy.WyRotationSplitError):
            lc.load_rotation_contract(path)
    for text in ("not json", "[1]"):
        with pytest.raises(wy.WyRotationSplitError):
            lc.load_rotation_contract(_write_contract(tmp_path / "c.json", text))


@pytest.mark.parametrize("lead", LEADS)
def test_the_population_of_a_pilot_contract_is_the_2307_development_basins(lead):
    basins = lc.verify_rotation_population(lc.build_lead_contract(lead), ROOT)
    assert basins == wy.verify_basin_population(wy.build_split_contract(), ROOT) and len(basins) == 2307


# --------------------------------------------------------------------------- still closed for a pilot contract

@pytest.mark.parametrize("lead", LEADS)
def test_openings_and_scorers_refuse_a_pilot_contract(tmp_path, lead):
    from src.baseline import spatial_holdout_opening as sho
    from src.baseline import wy2026_opening

    contract = lc.build_lead_contract(lead)
    path = _write_contract(tmp_path / "c.json", contract)
    with pytest.raises(wy.WyRotationSplitError):
        wy.load_split_contract(path)  # what every scoring script and the opening code read a contract with
    with pytest.raises((wy2026_opening.Wy2026OpeningError, wy.WyRotationSplitError)):
        wy2026_opening.build_opening_contract(contract)
    with pytest.raises((wy2026_opening.Wy2026OpeningError, sho.SpatialHoldoutOpeningError, wy.WyRotationSplitError)):
        sho.verify_holdout_membership(ROOT, contract)
    for slot in nre.OPENING_SLOTS:
        with pytest.raises(nre.RawSpaceEvaluationError, match="opening contract refused"):
            nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(path), nre.ROTATION_CYCLE_CONFIG_KEY: 3,
                                        nre.SEALED_OPENING_CONFIG_KEY: slot})


# --------------------------------------------------------------------------- loader: what is read and admitted

@pytest.fixture(scope="module", params=LEADS)
def loaded(request, tmp_path_factory):
    """FlashNHDataset per (cycle, period) under the pilot contract of one lead,
    with the disk reads, loader frames and raw xarray recorded."""
    from src.baseline.nh_dataset import FlashNHDataset
    from src.baseline.nh_register import register_flashnh_dataset

    lead = request.param
    target = lp.lead_target(lead)
    register_flashnh_dataset()
    base, tmp = tmp_path_factory.mktemp(f"pkg{lead}"), tmp_path_factory.mktemp(f"run{lead}")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(seal, "LEAD", lead)
        mp.setattr(seal, "TARGET", target)
        cfg_path = seal.build_synthetic_package(
            base, basins=list(seal.BASINS), seq_length=seal.SEQ, lead_hours=lead, coordinate_name="time",
            dynamic_input_values={seal.FORCING: {b: seal._forcing() for b in seal.BASINS}},
            research_start=str(seal.PKG_START), n_hours=len(seal.DATES))
        for b in seal.BASINS:
            seal._write_basin_file(base / "time_series" / f"{b}.nc")
        text, n = re.subn(rf"qobs_lead0*{lead}\b", target, cfg_path.read_text())
        assert n == 1
        text, n = re.subn(r"^loss:.*$", "loss: NSE", text, flags=re.M)
        assert n == 1
        package = {"root": base, "cfg_text": text}
        contract = _write_contract(tmp / "contract.json", lc.lead_contract_text(lead))
        cache = {}

        def get(cycle, period):
            if (cycle, period) in cache:
                return cache[cycle, period]
            scaler = {} if period == "train" else get(cycle, "train")["dataset"].scaler
            cfg = (seal._config(package, contract, tmp, f"c{cycle}", cycle=cycle) if period == "train"
                   else get(cycle, "train")["cfg"])
            frames, raw = {}, []
            load, make = FlashNHDataset._load_basin_data, FlashNHDataset._load_or_create_xarray_dataset

            def load_spy(self, basin):
                frames[basin] = load(self, basin).copy()
                return frames[basin].copy()

            def make_spy(self):
                raw.append(make(self).copy(deep=True))
                return raw[-1].copy(deep=True)

            with seal._spy_reads() as reads, pytest.MonkeyPatch.context() as inner:
                inner.setattr(FlashNHDataset, "_load_basin_data", load_spy)
                inner.setattr(FlashNHDataset, "_load_or_create_xarray_dataset", make_spy)
                ds = FlashNHDataset(cfg=cfg, is_train=(period == "train"), period=period, scaler=scaler)
            cache[cycle, period] = {"dataset": ds, "reads": list(reads), "frames": frames, "raw": raw[0], "cfg": cfg}
            return cache[cycle, period]

        yield {"lead": lead, "target": target, "get": get, "package": package, "contract": contract, "tmp": tmp}


def _slices(cycle: int, period: str):
    """(first hour, last hour) of each slice, from the NH dates alone."""
    dates = wy.cycle_nh_dates(CYCLES[cycle])
    starts, ends = dates[f"{period}_start_date"], dates[f"{period}_end_date"]
    if isinstance(starts, str):
        starts, ends = [starts], [ends]
    day = lambda s: pd.to_datetime(s, format="%d/%m/%Y")  # noqa: E731
    return [(day(a), day(b) + 23 * HOUR) for a, b in zip(starts, ends)]


# Cycle 3 is the proposed one; in cycle 4 the checkpoint year and in cycle 5 the assessment year end at the
# protected WY2026, and cycles 3 and 4 train on the partial WY2021.
@pytest.mark.parametrize("cycle, period", [(c, p) for c in (3, 4, 5) for p in ("train", "validation", "test")])
def test_only_samples_with_issue_and_target_hour_in_one_slice_are_admitted(loaded, cycle, period):
    lead, target = loaded["lead"], loaded["target"]
    got = loaded["get"](cycle, period)
    ds = got["dataset"]
    windows = wy.readable_observation_windows(CYCLES[cycle], period)
    seal._assert_reads_sealed(got["reads"], windows)
    for basin in seal.BASINS:
        seal._assert_frame_sealed(got["frames"][basin], windows)
    seal._assert_target_sealed(got["raw"], windows)

    # Training needs a full input history. Evaluation keeps the first SEQ - 1 hours of the package (WY2021 only),
    # whose inputs are partly missing, exactly as with the 6 h contract.
    first_with_history = seal.PKG_START + ((seal.SEQ - 1) if period == "train" else 0) * HOUR
    expected = pd.DatetimeIndex([])
    for first, last in _slices(cycle, period):
        # issue hour t from the slice's first hour, target hour t + lead up to its last hour
        expected = expected.append(pd.date_range(max(first, first_with_history), last - lead * HOUR, freq="h"))
    assert expected.max() + lead * HOUR <= wy.OBSERVATION_UPPER_BOUND
    freq = ds.frequencies[0]
    for basin in seal.BASINS:
        dates = ds._dates[basin][freq]
        admitted = pd.DatetimeIndex(sorted(dates[idx[0]] for b, idx in ds.lookup_table.values() if b == basin))
        assert admitted.equals(expected)
        # the target of each admitted sample is the observation lead hours after its issue hour
        values = got["raw"][target].sel(basin=basin).to_series().reindex(admitted).to_numpy(dtype=np.float64)
        assert np.isfinite(values).all() and seal._decode(values).equals(admitted + lead * HOUR)


def test_the_sealing_receipt_names_the_pilot_contract_and_lead(loaded):
    got = loaded["get"](3, "train")
    receipt = json.loads((Path(got["cfg"].train_dir) / "flashnh_split_sealing_train.json").read_text())
    pilot = lc.build_lead_contract(loaded["lead"])
    text = json.dumps(receipt)
    assert pilot["contract_id"] in text and pilot["checksum_sha256"] in text and V001_SHA not in text


def test_the_loader_refuses_a_target_of_another_lead(loaded, tmp_path):
    from src.baseline.nh_dataset import FlashNHDataset, FlashNHDatasetError

    for other in (1, 3, 6, 12):
        if other == loaded["lead"]:
            continue
        cfg = seal._config(loaded["package"], loaded["contract"], tmp_path, f"w{other}", cycle=3,
                           text_edit=lambda t: t.replace(loaded["target"], f"qobs_mm_per_h_lead{other:02d}"))
        with seal._spy_reads() as reads, pytest.raises(FlashNHDatasetError, match=f"target lead {other} h differs"):
            FlashNHDataset(cfg=cfg, is_train=True, period="train", scaler={})
        assert not [n for n, _ in reads if n in seal.OBS_VARIABLES]
    # and the 6 h contract refuses a pilot target
    v001 = wy.write_split_contract(tmp_path / "v001.json", wy.build_split_contract())
    cfg = seal._config(loaded["package"], v001, tmp_path, "v1", cycle=3)
    with pytest.raises(FlashNHDatasetError, match=f"target lead {loaded['lead']} h differs"):
        FlashNHDataset(cfg=cfg, is_train=True, period="train", scaler={})


# --------------------------------------------------------------------------- configs and manifest

def _prepare(tmp: Path, cycle: int = 3) -> dict:
    rot.prepare_campaign(base_config_path=rt.P19_CONFIG, base_manifest_path=rt.P19_MANIFEST, output_root=tmp / "b",
                         runtime_project_root=ROOT)
    lp.prepare_lead_pilot(baseline_manifest_path=tmp / "b" / "campaign_manifest.json", output_root=tmp / "p",
                          cycle=cycle)
    return json.loads((tmp / "p" / "campaign_manifest.json").read_text(encoding="utf-8"))


@needs_p19
@pytest.mark.parametrize("cycle", [1, 2, 3, 4, 5])
def test_the_three_configs_differ_from_the_6h_config_only_in_target_contract_and_names(tmp_path, cycle):
    manifest = _prepare(tmp_path, cycle)
    base_manifest = json.loads((tmp_path / "b" / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert [r["lead_hours"] for r in manifest["runs"]] == [1, 3, 12]
    for index, row in enumerate(manifest["runs"]):
        config = rot.verify_campaign_row(manifest, index)["config"]  # the runner's dispatch
        base = rot.verify_campaign_row(base_manifest, cycle - 1)["config"]
        changed = {k for k in set(base) | set(config) if base.get(k, "absent") != config.get(k, "absent")}
        assert changed == {"target_variables", "flashnh_split_contract", "experiment_name", "run_dir"}
        assert list(config) == list(base)
        assert config["target_variables"] == [f"qobs_mm_per_h_lead{row['lead_hours']:02d}"]
        assert config["experiment_name"] == row["run_id"] and Path(config["run_dir"]).parent == Path(row["config_dir"])
        assert (config["seq_length"], config["epochs"], config["loss"], config["seed"]) == (120, 12, "NSE", rot.SEED_A)
        sealing = nre.parse_rotation_sealing(config)
        assert (sealing.cycle, sealing.lead_hours) == (cycle, row["lead_hours"])
    # preparing again changes nothing
    before = {p: p.read_bytes() for p in (tmp_path / "p").rglob("*") if p.is_file()}
    lp.prepare_lead_pilot(baseline_manifest_path=tmp_path / "b" / "campaign_manifest.json",
                          output_root=tmp_path / "p", cycle=cycle)
    assert before == {p: p.read_bytes() for p in (tmp_path / "p").rglob("*") if p.is_file()}


@needs_p19
def test_prepare_refuses_the_baseline_folder_other_manifests_and_different_bytes(tmp_path):
    manifest = _prepare(tmp_path)
    base = tmp_path / "b" / "campaign_manifest.json"
    with pytest.raises(rot.WyRotationRunsError, match="its own output folder"):
        lp.prepare_lead_pilot(baseline_manifest_path=base, output_root=tmp_path / "b", cycle=3)
    with pytest.raises(rot.WyRotationRunsError, match="not the baseline campaign manifest"):
        lp.prepare_lead_pilot(baseline_manifest_path=tmp_path / "p" / "campaign_manifest.json",
                              output_root=tmp_path / "q", cycle=3)
    for cycle in (0, 6, True, "3"):
        with pytest.raises(rot.WyRotationRunsError, match="not in the rotation table"):
            lp.lead_pilot_rows(cycle)
    config = Path(manifest["runs"][0]["config_dir"]) / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    with pytest.raises(rot.WyRotationRunsError):
        lp.prepare_lead_pilot(baseline_manifest_path=base, output_root=tmp_path / "p", cycle=3)


@pytest.mark.parametrize("change", [{"loss": "MSE"}, {"target_variables": ["qobs_mm_per_h_lead03"]},
                                    {"flashnh_split_contract": None}, {"flashnh_rotation_cycle": None},
                                    {"metrics": ["NSE"]}])
def test_a_pilot_config_is_derived_only_from_a_6h_nse_rotation_config(change):
    base = {"loss": "NSE", "target_variables": [lp.BASELINE_TARGET], "flashnh_split_contract": "/x/c.json",
            "flashnh_rotation_cycle": 3, "experiment_name": "b", "run_dir": "/x/b/runs"}
    kwargs = dict(lead_hours=3, contract_path="/x/l.json", experiment_name="p", run_dir="/x/p/runs")
    before = copy.deepcopy(base)
    assert lp.derive_lead_config(base, **kwargs)["target_variables"] == ["qobs_mm_per_h_lead03"] and base == before
    with pytest.raises(rot.WyRotationRunsError):
        lp.derive_lead_config({**base, **change}, **kwargs)


def _edit_config(manifest, index, change):
    path = Path(manifest["runs"][index]["config_dir"]) / "config.yaml"
    config = {**yaml.safe_load(path.read_text(encoding="utf-8")), **change}
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    manifest["runs"][index]["config_sha256"] = rot.sha256_file(path)


@needs_p19
@pytest.mark.parametrize("tamper", ["config", "seq_length", "target", "contract_of_other_lead", "contract_key", "run_dir",
                                    "experiment_name", "baseline_manifest", "contract_file", "row_lead", "swapped_rows",
                                    "cycle", "population", "config_dir", "index", "schema"])
def test_a_changed_pilot_manifest_config_or_contract_is_refused_at_launch(tmp_path, tamper):
    manifest = _prepare(tmp_path)
    index, rows = 1, manifest["runs"]
    row = rows[index]
    config = Path(row["config_dir"]) / "config.yaml"
    if tamper == "config":
        config.write_text(config.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    elif tamper == "seq_length":  # re-signed edits: the manifest's sha follows the changed config
        _edit_config(manifest, index, {"seq_length": 240})
    elif tamper == "target":
        _edit_config(manifest, index, {"target_variables": ["qobs_mm_per_h_lead12"]})
    elif tamper == "contract_of_other_lead":
        row["split_contract"] = dict(rows[2]["split_contract"])
        _edit_config(manifest, index, {"flashnh_split_contract": rows[2]["split_contract"]["path"]})
    elif tamper == "contract_key":
        _edit_config(manifest, index, {"flashnh_split_contract": rows[0]["split_contract"]["path"]})
    elif tamper == "run_dir":
        _edit_config(manifest, index, {"run_dir": (Path(rows[0]["config_dir"]) / "runs").as_posix()})
    elif tamper == "experiment_name":
        _edit_config(manifest, index, {"experiment_name": rows[0]["run_id"]})
    elif tamper == "baseline_manifest":
        path = tmp_path / "b" / "campaign_manifest.json"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif tamper == "contract_file":
        path = Path(row["split_contract"]["path"])
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif tamper == "row_lead":
        row["lead_hours"] = 6
    elif tamper == "swapped_rows":
        rows[0], rows[1] = rows[1], rows[0]
    elif tamper == "cycle":
        manifest["cycle"] = 2
    elif tamper == "population":
        manifest["basin_population"] = {**manifest["basin_population"], "count": 2557}
    elif tamper == "config_dir":
        row["config_dir"] = rows[0]["config_dir"]
        row["config_sha256"] = rows[0]["config_sha256"]
    elif tamper == "index":
        index = 3
    else:
        manifest["schema_version"] = "other"
    with pytest.raises((rot.WyRotationRunsError, wy.WyRotationSplitError)):
        rot.verify_campaign_row(manifest, index)


@needs_p19
def test_there_is_no_pilot_canary(tmp_path):
    _prepare(tmp_path)
    with pytest.raises(rot.WyRotationRunsError):
        rot.prepare_canary(campaign_manifest_path=tmp_path / "p" / "campaign_manifest.json", cycle=3, epochs=2,
                           max_updates_per_epoch=2000, output_root=tmp_path / "k")


# --------------------------------------------------------------------------- W&B names, prepare script, runner

def test_wandb_names_carry_the_pilot_lead_and_the_6h_names_are_unchanged():
    from src.baseline import wy_rotation_tracking as trk

    def layout(target, **extra):
        return trk.run_layout(cycle=3, config={"loss": "NSE", "target_variables": [target], **extra}, is_canary=False)

    assert layout("qobs_mm_per_h_lead06") == {"name": "c3-base", "group": "base", "job_type": "train"}
    for lead in LEADS:
        assert layout(lp.lead_target(lead)) == {"name": f"c3-base-lead{lead:02d}", "group": f"base-lead{lead:02d}",
                                                "job_type": "train"}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_p19
def test_the_prepare_script_writes_the_same_campaign_and_only_below_the_project_root(tmp_path, capsys):
    manifest = _prepare(tmp_path)
    script = _script("prepare_wy_rotation_lead_pilot")
    argv = ["--baseline-manifest", str(tmp_path / "b" / "campaign_manifest.json"), "--cycle", "3", "--output-root"]
    if ROOT not in tmp_path.resolve().parents:
        pytest.skip("run with --basetemp below the project root")
    assert script.main([*argv, str(tmp_path / "p")]) == 0
    assert manifest == json.loads((tmp_path / "p" / "campaign_manifest.json").read_text(encoding="utf-8"))
    out = capsys.readouterr().out
    assert rot.sha256_file(tmp_path / "p" / "campaign_manifest.json") in out
    with pytest.raises(SystemExit, match="outside the project root"):
        script.main([*argv, str(ROOT.parent / "x")])


@needs_p19
@pytest.mark.parametrize("index", [0, 2])
def test_the_runner_uses_the_contract_and_target_of_the_row(tmp_path, monkeypatch, index):
    """The real runner on one pilot row with NH's training and tester faked.
    The campaign ids and the run name are shortened for Windows' path limit."""
    from src.baseline import pilot_orchestration as po
    from src.baseline import sweep_v1_runtime_contract as rc
    from tests.test_wy_rotation_tracking import install_fake_wandb

    monkeypatch.setattr(nre, "_read_run_config", rt._safe_read_run_config)
    monkeypatch.setattr(rot, "CAMPAIGN_ID", "wyr")
    monkeypatch.setattr(lp, "CAMPAIGN_ID", "wyr")
    monkeypatch.setattr(lp, "lead_pilot_run_identity", lambda cycle, lead: f"wyp__cycle{cycle}__lead{lead:02d}")
    manifest = _prepare(tmp_path)
    row = manifest["runs"][index]
    target = lp.lead_target(row["lead_hours"])
    monkeypatch.setattr(rt, "TARGET", target)  # the faked results hold this lead's variables
    fake = install_fake_wandb(monkeypatch)
    runner = rt._load_runner()
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    population = wy.verify_basin_population(wy.build_split_contract(), ROOT)

    def fake_train(request):
        config = yaml.safe_load(Path(request.config_path).read_text(encoding="utf-8"))
        run = Path(config["run_dir"]) / f"{config['experiment_name']}_1511_120000"
        run.mkdir(parents=True)
        (run / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        epochs = range(1, request.additional_epochs + 1)
        for e in epochs:
            (run / f"model_epoch{e:03d}.pt").write_bytes(b"w")
        stamps = "".join(f"2026-11-15 {8 + e:02d}:00:00,123: Epoch {e} average loss: avg_loss: 0.12345, "
                         "avg_total_loss: 0.12345\n" for e in epochs)
        (run / "output.log").write_text(stamps, encoding="utf-8")
        rt._write_receipts(run, nre.read_run_rotation_sealing(run), len(population), periods=("train",))

    def fake_tester(run):
        sealing = nre.read_run_rotation_sealing(run)
        assert sealing.lead_hours == row["lead_hours"]
        rt._write_receipts(run, sealing, len(population), periods=("validation",))
        start = pd.to_datetime(sealing.nh_dates["validation_start_date"], format="%d/%m/%Y")
        return rt.FakeTester(run, population, pd.date_range(start, periods=3, freq="h"))

    monkeypatch.setattr(po, "default_train_chunk", fake_train)
    monkeypatch.setattr(runner, "_tester_factory", fake_tester)
    argv = ["--manifest", str(tmp_path / "p" / "campaign_manifest.json"), "--index", str(index),
            "--expected-commit", "abc", "--wandb-policy", str(rt._tracked_policy(tmp_path))]
    assert runner.main(argv) == 0
    config_dir = Path(row["config_dir"])
    receipt = json.loads((config_dir / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    evidence = json.loads((config_dir / runner.EVIDENCE_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE" and evidence["passed"] and len(evidence["per_epoch"]) == 12
    (run,) = fake.runs
    config = run.init_kwargs["config"]
    assert run.init_kwargs["name"] == f"c3-base-lead{row['lead_hours']:02d}"
    assert (config["split_contract_id"], config["lead_hours"]) == (row["split_contract"]["contract_id"],
                                                                  row["lead_hours"])
    with pytest.raises(runner.RunRefused, match="COMPLETE"):  # never into an existing run
        runner.main(argv)
