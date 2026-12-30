"""The 6 h rotation runs without the nine attributes that rest on river gauges.

Code under test: ``wy_rotation_no_gauge_attributes``, its branch in
``wy_rotation_runs.verify_campaign_row``, its label in ``wy_rotation_tracking``,
the preparation script and the job file. Reads configs and manifests only; no
package file, prediction or score.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.baseline import wy_rotation_no_gauge_attributes as ng
from src.baseline import wy_rotation_runs as rot
from src.baseline import wy_rotation_split as wy
from src.baseline import wy_rotation_tracking as trk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_wy_rotation_runs as rt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SL = ROOT / ".scratch_local"
needs_p19 = rt.needs_p19
# Written out here on purpose, not imported: this is the list Omri approved (PLAN.md, 2026-12-30).
NINE = {"BFI_AVE", "RUNAVE7100", "dis_m3_pyr", "dis_m3_pmn", "dis_m3_pmx", "run_mm_syr", "ria_ha_usu", "riv_tc_usu",
        "dor_pc_pva"}
ATTRIBUTE_CHECK = SL / "static_attr_test_20261230" / "ATTRIBUTE_CHECK.csv"
# Copies of the configs the five published 6 h runs were launched with.
MORIAH_COPIES = {3: SL / "lead_time_pilot_20261229" / "moriah_copy" / "cycle3_config.yaml",
                 **{c: SL / "lead_time_full_20261229" / "moriah_copy" / f"cycle{c}_config.yaml" for c in (1, 2, 4, 5)}}


def _only_the_nine_are_gone(base: dict, config: dict) -> None:
    before, after = base["static_attributes"], config["static_attributes"]
    assert (len(before), len(after)) == (473, 464)
    assert set(before) - set(after) == NINE and len(NINE) == 9
    assert after == [a for a in before if a not in NINE]  # nothing added, the order of the others is kept
    assert list(config) == list(base)  # same keys, same order
    changed = {k for k in base if base[k] != config[k] or type(base[k]) is not type(config[k])}
    assert changed == {"static_attributes", "experiment_name", "run_dir"}


# --------------------------------------------------------------------------- exactly the nine, nothing else

@pytest.mark.parametrize("cycle", sorted(MORIAH_COPIES))
def test_exactly_nine_attributes_leave_the_real_config_and_nothing_else_changes(cycle):
    path = MORIAH_COPIES[cycle]
    if not path.is_file():
        pytest.skip("copies of the published configs not present locally")
    base = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = ng.derive_no_gauge_config(base, experiment_name="n", run_dir="/x/n/runs")
    _only_the_nine_are_gone(base, config)
    assert (config["experiment_name"], config["run_dir"]) == ("n", "/x/n/runs")
    again = yaml.safe_load(yaml.safe_dump(config, sort_keys=False, default_flow_style=False))
    _only_the_nine_are_gone(base, again)  # also after writing and reading


def test_the_nine_are_the_ones_of_the_approved_plan():
    assert set(ng.GAUGE_BASED_ATTRIBUTES) == NINE and len(ng.GAUGE_BASED_ATTRIBUTES) == 9
    plan = ATTRIBUTE_CHECK.with_name("PLAN.md")
    if plan.is_file():
        assert all(f"`{a}`" in plan.read_text(encoding="utf-8") for a in NINE)


def _prepare(tmp: Path) -> dict:
    rot.prepare_campaign(base_config_path=rt.P19_CONFIG, base_manifest_path=rt.P19_MANIFEST, output_root=tmp / "b",
                         runtime_project_root=ROOT)
    ng.prepare_no_gauge_campaign(baseline_manifest_path=tmp / "b" / "campaign_manifest.json", output_root=tmp / "n")
    return json.loads((tmp / "n" / "campaign_manifest.json").read_text(encoding="utf-8"))


@needs_p19
def test_the_five_prepared_runs_mirror_the_five_baseline_runs(tmp_path):
    manifest = _prepare(tmp_path)
    baseline = json.loads((tmp_path / "b" / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert [r["cycle"] for r in manifest["runs"]] == [1, 2, 3, 4, 5]
    assert [r["assessment_wy"] for r in manifest["runs"]] == [2021, 2022, 2023, 2024, 2025]
    for i, row in enumerate(manifest["runs"]):
        got = rot.verify_campaign_row(manifest, i)  # the runner's dispatch
        base = rot.verify_campaign_row(baseline, i)
        _only_the_nine_are_gone(base["config"], got["config"])
        config = got["config"]
        assert config["experiment_name"] == row["run_id"] != base["row"]["run_id"]
        assert Path(config["run_dir"]) == Path(row["config_dir"]) / "runs"
        assert (config["seed"], config["epochs"], config["seq_length"], config["loss"]) == (967139, 12, 120, "NSE")
        assert row["nh_dates"] == base["row"]["nh_dates"]
        diff = row["config_differences_vs_baseline"]["static_attributes"]
        assert (set(diff["removed"]), diff["added"], diff["n_baseline"], diff["n_this_run"]) == (NINE, [], 473, 464)
    for key in ("split_contract", "basin_population"):
        assert manifest[key] == baseline[key]
    before = {p: p.read_bytes() for p in (tmp_path / "n").rglob("*") if p.is_file()}
    _prepare(tmp_path)  # preparing again changes nothing
    assert before == {p: p.read_bytes() for p in (tmp_path / "n").rglob("*") if p.is_file()}


# --------------------------------------------------------------------------- refusals

BASE = {"loss": "NSE", "target_variables": [ng.BASELINE_TARGET], "flashnh_split_contract": "/x/c.json",
        "flashnh_rotation_cycle": 3, "experiment_name": "b", "run_dir": "/x/b/runs",
        "static_attributes": sorted(NINE) + [f"a{i}" for i in range(464)]}


@pytest.mark.parametrize("change, why", [
    ({"loss": "MSE"}, "6 h baseline config with the NSE loss"),
    ({"target_variables": ["qobs_mm_per_h_lead03"]}, "6 h baseline config with the NSE loss"),
    ({"flashnh_split_contract": None}, "split-contract"), ({"flashnh_rotation_cycle": None}, "split-contract"),
    ({"metrics": ["NSE"]}, "forbidden key"), ({"static_attributes": None}, "has None static attributes"),
    ({"static_attributes": BASE["static_attributes"][:-1]}, "has 472 static attributes"),
    ({"static_attributes": BASE["static_attributes"][:-1] + ["a0"]}, "names a static attribute twice"),
    ({"static_attributes": [f"a{i}" for i in range(473)]}, "attributes to remove are not in"),  # none of the nine
    ({"static_attributes": [a for a in BASE["static_attributes"] if a != "BFI_AVE"] + ["other"]},
     r"attributes to remove are not in the baseline config: \['BFI_AVE'\]")])
def test_only_the_6h_nse_baseline_with_its_473_attributes_is_accepted(change, why):
    before = json.dumps(BASE)
    assert len(ng.derive_no_gauge_config(BASE, experiment_name="n", run_dir="/x/n")["static_attributes"]) == 464
    assert json.dumps(BASE) == before  # the baseline config itself is not touched
    with pytest.raises(rot.WyRotationRunsError, match=why):
        ng.derive_no_gauge_config({**BASE, **change}, experiment_name="n", run_dir="/x/n")


def _edit_config(manifest, index, change):
    path = Path(manifest["runs"][index]["config_dir"]) / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config.update(change(config) if callable(change) else change)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    manifest["runs"][index]["config_sha256"] = rot.sha256_file(path)  # re-signed


@needs_p19
@pytest.mark.parametrize("tamper, why", [
    ("bytes", "frozen launch inputs changed"), ("one_more_removed", r"nine attributes: \['static_attributes'\]"),
    ("one_put_back", r"nine attributes: \['static_attributes'\]"), ("order", r"nine attributes: \['static_attributes'\]"),
    ("seed", r"nine attributes: \['seed'\]"), ("hidden_size", r"nine attributes: \['hidden_size'\]"),
    ("experiment_name", r"nine attributes: \['experiment_name'\]"), ("run_dir", r"nine attributes: \['run_dir'\]"),
    ("baseline_manifest", "baseline campaign manifest .* changed or missing"),
    ("baseline_config", "frozen launch inputs changed"), ("swapped_rows", "manifest row identity"),
    ("removed_list", "removes other attributes"), ("population", "basin_population differs"),
    ("contract", "split_contract differs"), ("schema", "not a campaign manifest"), ("index", "index 5 out of range")])
def test_a_changed_manifest_or_config_is_refused_at_launch(tmp_path, tamper, why):
    manifest, i = _prepare(tmp_path), 1
    rows, attrs = manifest["runs"], "static_attributes"
    config = Path(rows[i]["config_dir"]) / "config.yaml"
    if tamper == "bytes":
        config.write_text(config.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    elif tamper == "one_more_removed":
        _edit_config(manifest, i, lambda c: {attrs: c[attrs][1:]})
    elif tamper == "one_put_back":
        _edit_config(manifest, i, lambda c: {attrs: c[attrs] + ["BFI_AVE"]})
    elif tamper == "order":
        _edit_config(manifest, i, lambda c: {attrs: c[attrs][::-1]})
    elif tamper == "seed":
        _edit_config(manifest, i, {"seed": 1})
    elif tamper == "hidden_size":
        _edit_config(manifest, i, {"hidden_size": 128})
    elif tamper == "experiment_name":
        _edit_config(manifest, i, {"experiment_name": rows[0]["run_id"]})
    elif tamper == "run_dir":
        _edit_config(manifest, i, {"run_dir": (Path(rows[0]["config_dir"]) / "runs").as_posix()})
    elif tamper == "baseline_manifest":
        path = tmp_path / "b" / "campaign_manifest.json"
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif tamper == "baseline_config":
        path = Path(rows[i]["baseline_config_path"])
        path.write_text(path.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    elif tamper == "swapped_rows":
        rows[0], rows[1] = rows[1], rows[0]
    elif tamper == "removed_list":
        manifest["removed_static_attributes"] = manifest["removed_static_attributes"][:-1]
    elif tamper == "population":
        manifest["basin_population"] = {**manifest["basin_population"], "count": 2557}
    elif tamper == "contract":
        manifest["split_contract"] = {**manifest["split_contract"], "path": "/elsewhere.json"}
    elif tamper == "schema":
        manifest["schema_version"] = "other"
    else:
        i = 5
    with pytest.raises(rot.WyRotationRunsError, match=why):
        rot.verify_campaign_row(manifest, i)


@needs_p19
def test_prepare_refuses_the_baseline_folder_and_another_manifest(tmp_path):
    _prepare(tmp_path)
    base = tmp_path / "b" / "campaign_manifest.json"
    with pytest.raises(rot.WyRotationRunsError, match="their own output folder"):
        ng.prepare_no_gauge_campaign(baseline_manifest_path=base, output_root=tmp_path / "b")
    with pytest.raises(rot.WyRotationRunsError, match="not the baseline campaign manifest"):
        ng.prepare_no_gauge_campaign(baseline_manifest_path=tmp_path / "n" / "campaign_manifest.json",
                                     output_root=tmp_path / "q")


# --------------------------------------------------------------------------- the network sees 464 numbers

def test_the_first_layer_takes_464_attributes_and_the_rest_keeps_its_size():
    """The real NeuralHydrology model on both configs of cycle 3."""
    if not MORIAH_COPIES[3].is_file():
        pytest.skip("copies of the published configs not present locally")
    pytest.importorskip("neuralhydrology")
    from neuralhydrology.modelzoo import get_model
    from neuralhydrology.utils.config import Config

    base = yaml.safe_load(MORIAH_COPIES[3].read_text(encoding="utf-8"))
    derived = ng.derive_no_gauge_config(base, experiment_name="n", run_dir="/x/n/runs")
    shapes = []
    for config in (base, derived):
        config = {k: v for k, v in config.items() if not k.startswith("flashnh_")}
        shapes.append({k: tuple(v.shape) for k, v in get_model(Config(config)).state_dict().items()})
    differing = {k: (shapes[0][k], shapes[1][k]) for k in shapes[0] if shapes[0][k] != shapes[1][k]}
    assert set(shapes[0]) == set(shapes[1])
    assert list(differing.values()) == [((128, 473), (128, 464))]


# --------------------------------------------------------------------------- label, script, runner, job file

def test_the_run_label_is_new_and_the_old_labels_are_unchanged():
    assert trk.NO_GAUGE_CAMPAIGN_ID == rot.NO_GAUGE_CAMPAIGN_ID == ng.NO_GAUGE_CAMPAIGN_ID

    def layout(name, target="qobs_mm_per_h_lead06"):
        return trk.run_layout(cycle=3, is_canary=False,
                              config={"loss": "NSE", "target_variables": [target], "experiment_name": name})

    old = {"name": "c3-base", "group": "base", "job_type": "train"}
    assert layout(rot.campaign_rows()[2]["run_id"]) == layout(None) == old
    assert layout("x", "qobs_mm_per_h_lead12")["name"] == "c3-base-lead12"
    assert layout(ng.no_gauge_run_identity(3)) == {"name": "c3-base-nogauge", "group": "base-nogauge",
                                                   "job_type": "train"}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_p19
def test_the_prepare_script_writes_the_same_campaign_and_only_below_the_project_root(tmp_path, capsys):
    if ROOT not in tmp_path.resolve().parents:
        pytest.skip("run with --basetemp below the project root")
    manifest = _prepare(tmp_path)
    script = _script("prepare_wy_rotation_no_gauge_attributes")
    argv = ["--baseline-manifest", str(tmp_path / "b" / "campaign_manifest.json"), "--output-root"]
    assert script.main([*argv, str(tmp_path / "n")]) == 0
    assert manifest == json.loads((tmp_path / "n" / "campaign_manifest.json").read_text(encoding="utf-8"))
    assert rot.sha256_file(tmp_path / "n" / "campaign_manifest.json") in capsys.readouterr().out
    with pytest.raises(SystemExit, match="outside the project root"):
        script.main([*argv, str(ROOT.parent / "x")])


@needs_p19
def test_the_runner_trains_the_shorter_list_under_the_new_label(tmp_path, monkeypatch):
    """The real runner on one row with NH's training and tester faked. Ids are
    shortened for Windows' path limit."""
    import pandas as pd

    from src.baseline import nh_raw_space_evaluation as nre
    from src.baseline import pilot_orchestration as po
    from src.baseline import sweep_v1_runtime_contract as rc
    from tests.test_wy_rotation_tracking import install_fake_wandb

    monkeypatch.setattr(nre, "_read_run_config", rt._safe_read_run_config)
    monkeypatch.setattr(rot, "CAMPAIGN_ID", "wyr")
    monkeypatch.setattr(ng, "CAMPAIGN_ID", "wyr")
    for module in (rot, ng, trk):
        monkeypatch.setattr(module, "NO_GAUGE_CAMPAIGN_ID", "wyn")
    monkeypatch.setattr(ng, "no_gauge_run_identity", lambda cycle: f"wyn__cycle{cycle}")
    manifest = _prepare(tmp_path)
    row = manifest["runs"][0]
    fake = install_fake_wandb(monkeypatch)
    runner = rt._load_runner()
    monkeypatch.setattr(rc, "verify_commit_and_interpreter",
                        lambda **kw: {"git_commit": kw["expected_commit"], "runtime_python": "fake"})
    population = wy.verify_basin_population(wy.build_split_contract(), ROOT)
    trained = {}

    def fake_train(request):
        config = yaml.safe_load(Path(request.config_path).read_text(encoding="utf-8"))
        trained.update(config)
        run = Path(config["run_dir"]) / f"{config['experiment_name']}_1511_120000"
        run.mkdir(parents=True)
        (run / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
        epochs = range(1, request.additional_epochs + 1)
        for e in epochs:
            (run / f"model_epoch{e:03d}.pt").write_bytes(b"w")
        (run / "output.log").write_text("".join(
            f"2026-11-15 {8 + e:02d}:00:00,123: Epoch {e} average loss: avg_loss: 0.12345, avg_total_loss: 0.12345\n"
            for e in epochs), encoding="utf-8")
        rt._write_receipts(run, nre.read_run_rotation_sealing(run), len(population), periods=("train",))

    def fake_tester(run):
        sealing = nre.read_run_rotation_sealing(run)
        rt._write_receipts(run, sealing, len(population), periods=("validation",))
        start = pd.to_datetime(sealing.nh_dates["validation_start_date"], format="%d/%m/%Y")
        return rt.FakeTester(run, population, pd.date_range(start, periods=3, freq="h"))

    monkeypatch.setattr(po, "default_train_chunk", fake_train)
    monkeypatch.setattr(runner, "_tester_factory", fake_tester)
    argv = ["--manifest", str(tmp_path / "n" / "campaign_manifest.json"), "--index", "0", "--expected-commit", "abc",
            "--wandb-policy", str(rt._tracked_policy(tmp_path))]
    assert runner.main(argv) == 0
    assert len(trained["static_attributes"]) == 464 and not NINE & set(trained["static_attributes"])
    receipt = json.loads((Path(row["config_dir"]) / runner.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETE"
    (run,) = fake.runs
    config = run.init_kwargs["config"]
    assert run.init_kwargs["name"] == "c1-base-nogauge"
    assert (config["without_gauge_attributes"], config["n_static_attributes"]) == (True, 464)
    with pytest.raises(runner.RunRefused, match="COMPLETE"):  # never into an existing run
        runner.main(argv)


def test_the_job_file_trains_only_from_its_own_folder():
    path = ROOT / "scripts" / "run_wy_rotation_no_gauge_attributes.sbatch"
    data = path.read_bytes()
    text = data.decode("utf-8")
    assert b"\r" not in data and "SUBMIT ONLY after the 12 lead-time runs have finished" in text
    assert "scripts/run_wy_rotation_cycle.py" in text and "wy_rotation_no_gauge_attributes_v001" in text
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "lead_pilot" not in code and "lead_time" not in code
    assert not re.search(r"git (pull|checkout|reset|merge |switch|stash)", code)
    assert "EXPECTED_COMMIT" in code and "EXPECTED_MANIFEST_SHA" in code and "sha256sum" in code
    for line in ("partition=catfish", "gres=gpu:l4:1", "cpus-per-task=8", "mem=128G", "time=12:00:00", "array=0"):
        assert re.search(rf"^#SBATCH --{line}$", text, re.M), line  # the resources of the lead-time jobs
    if shutil.which("bash"):
        assert subprocess.run([shutil.which("bash"), "-n"], input=data, capture_output=True).returncode == 0


def test_the_attribute_check_table_marks_the_nine():
    if not ATTRIBUTE_CHECK.is_file():
        pytest.skip("attribute check table not present locally")
    rows = list(csv.DictReader(ATTRIBUTE_CHECK.open(encoding="utf-8")))
    marked = {r["attribute"] for r in rows if r["removed_in_proposed_version"] == "yes"}
    assert len({r["attribute"] for r in rows}) == len(rows) == 473 and marked == NINE


def _key_lookup_block() -> str:
    text = (ROOT / "scripts" / "run_wy_rotation_no_gauge_attributes.sbatch").read_text(encoding="utf-8")
    return re.search(r"^for try in 1 2 3; do\n.*?^\[ -n .*?$", text, re.M | re.S).group(0)


@pytest.mark.parametrize("works_at_try, tries", [(1, 1), (3, 3), (9, 3)])
def test_the_wandb_key_is_looked_up_three_times_and_never_printed(works_at_try, tries, tmp_path):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    block = _key_lookup_block()
    fakes = f"""set -euo pipefail
unset WANDB_API_KEY; CANONICAL_PYTHON=lookup
sleep() {{ echo "sleep $1"; }}
lookup() {{ echo x >> tries; [ "$(wc -l < tries)" -ge {works_at_try} ] || exit 1; printf SECRET; }}
"""
    r = subprocess.run([bash], input=(fakes + block + '\n[ "$WANDB_API_KEY" = SECRET ] && echo KEY_SET\n').encode(),
                       capture_output=True, cwd=tmp_path)
    out = (r.stdout + r.stderr).decode()
    assert (tmp_path / "tries").read_text().count("x") == tries and out.count("sleep 20") == tries - 1
    assert "SECRET" not in out
    assert (r.returncode == 0 and "KEY_SET" in out) if works_at_try <= 3 else (r.returncode == 1 and "FATAL" in out)


@pytest.mark.parametrize("entry, found", [("machine api.wandb.ai login user password MADEUPKEY", True),
                                          ("machine api.wandb.ai login user MADEUPKEY", False)])
def test_a_broken_key_file_does_not_show_the_key(entry, found, tmp_path):
    """The real lookup on a made-up key file; the error text of a broken one contains the key."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    (tmp_path / ".netrc").write_text(entry + "\n", encoding="utf-8")
    (tmp_path / ".netrc").chmod(0o600)
    script = "set -euo pipefail\nunset WANDB_API_KEY\nsleep() { :; }\n" + _key_lookup_block() + \
             '\n[ "$WANDB_API_KEY" = MADEUPKEY ] && echo KEY_SET\n'
    r = subprocess.run([bash], input=script.encode(), capture_output=True, cwd=tmp_path,
                       env={**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path),
                            "CANONICAL_PYTHON": Path(sys.executable).as_posix()})
    out = (r.stdout + r.stderr).decode()
    assert "MADEUPKEY" not in out
    if found:
        assert r.returncode == 0 and "KEY_SET" in out, out
    else:
        assert r.returncode == 1 and out.count("key lookup failed: NetrcParseError") == 3 and "FATAL" in out, out
