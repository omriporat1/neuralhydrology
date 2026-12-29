"""Scoring of the lead-time runs beside the 6 h run, per lead
(``src/baseline/wy_rotation_lead_scoring.py`` and its script and job files).

Synthetic data only: the run, prediction and package builders of
``test_wy_rotation_scoring``, ``test_wy_rotation_assessment`` and
``test_wy_rotation_event_scores`` with another lead's target. No real run,
prediction, package file or score is read; no closed scope is opened.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import wy_rotation_assessment as wa
from src.baseline import wy_rotation_lead_contracts as lcon
from src.baseline import wy_rotation_lead_scoring as ls
from src.baseline import wy_rotation_scoring as sc
from src.baseline import wy_rotation_split as wy
from src.baseline.wy_rotation_lead_pilot import lead_target

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("_lead_assessment_fixtures", Path(__file__).with_name("test_wy_rotation_assessment.py"))
F = A.F
CLI = _load("_lead_scoring_cli", ROOT / "scripts" / "wy_rotation_lead_scoring.py")
LEADS = (1, 3, 12)
BUDGET = len(F.EPOCHS)


def _target(lead):
    return sc.TARGET if lead == 6 else lead_target(lead)


@pytest.fixture(scope="module", autouse=True)
def _no_ruamel():
    mp = pytest.MonkeyPatch()
    mp.setattr(nre, "_read_run_config", F._safe_read_run_config)
    yield
    mp.undo()


def write_contract(path: Path, lead: int) -> Path:
    if lead == 6:
        return Path(wy.write_split_contract(path, wy.build_split_contract()))
    path.write_bytes(lcon.lead_contract_text(lead).encode("utf-8"))
    return path


def write_package(data_dir: Path) -> None:
    """The scoring fixture's package with every lead's target in one file."""
    F._write_package(data_dir, F.AREAS)
    for b, area in F.AREAS.items():
        path = data_dir / "time_series" / f"{b}.nc"
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        q = ds["qobs_m3s"].values
        for lead in LEADS:
            t = np.full(q.size, np.nan)
            t[:-lead] = 3.6 * q[lead:] / area
            ds[lead_target(lead)] = (("date",), t)
        path.unlink()
        ds.to_netcdf(path)


def table(folder: Path, spec: ls.LeadSpec, *, stamp=True) -> Path:
    rows = [{"STAID": b, "water_year": y, "eligible": b != F.MISSING, "flood_eligible": b in F.STD_FLOOD,
             "reasons": [] if b in F.STD_FLOOD else
             [sc.NOT_SCORED_MISSING if b == F.MISSING else sc.INELIGIBLE_TOO_FEW]}
            for b in F.POP for y in (2021, 2022)]
    csv = Path(sc.write_eligibility_table(F._elig_rows(rows), folder, provenance={"note": "synthetic"})["csv"])
    if stamp:
        sc._write_new(folder / "lead.json", {
            "lead_hours": spec.lead_hours, "target": spec.target, "contract_id": spec.contract_id,
            "contract_checksum_sha256": spec.contract_checksum, "csv_sha256": sc.sha256_file(csv)})
    return csv


def make_run(root: Path, contract: Path, lead: int) -> Path:
    """A finished run of one lead: receipts, predictions, saved models and training log."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(F, "TARGET", _target(lead))
        config_dir = A.make_run(root, contract, name=f"base-lead{lead:02d}")
    d = A._nh_run_dir(config_dir)
    config = dict(A._config(d), target_variables=[_target(lead)])
    A._write_config(d, config)
    for e in F.EPOCHS:
        (d / f"model_epoch{e:03d}.pt").write_bytes(b"weights")
    (d / "output.log").write_text("".join(
        f"2026-12-29 16:33:48,933: Epoch {e} average loss: avg_loss: {4 - e / 10:.5f}, avg_total_loss: {4 - e / 10:.5f}\n"
        for e in F.EPOCHS), encoding="utf-8")
    return config_dir


class World:
    """One campaign of three leads in cycle 1 and the script's folders."""

    def __init__(self, root: Path):
        self.root, self.out = root, root / "out"
        write_package(root / "package")
        rows = []
        for lead in LEADS:
            c = write_contract(root / f"contract_lead{lead:02d}.json", lead)
            d = make_run(root, c, lead)
            rows.append({"cycle": 1, "lead_hours": lead, "run_id": A._run_id(d), "config_dir": str(d),
                         "split_contract": {"path": str(c)}})
        self.manifest = root / "campaign_manifest.json"
        self.manifest.write_text(json.dumps({"runs": rows}), encoding="utf-8")

    def row(self, lead):
        return json.loads(self.manifest.read_text())["runs"][LEADS.index(lead)]

    def spec(self, lead):
        return ls.lead_spec(self.row(lead)["split_contract"]["path"], cycle=1, expect_lead=lead)

    def verify(self, manifest, index):
        d = A._nh_run_dir(manifest["runs"][index]["config_dir"])
        return {"config": dict(A._config(d), run_dir="elsewhere")}

    def main(self, step, *extra):
        return CLI.main([step, "--manifest", str(self.manifest), "--out-root", str(self.out),
                         "--budget-epochs", str(BUDGET), *map(str, extra)])


def _patch(mp, world, tester=A.FakeTester):
    """The script on the fixture's five basins, NH's tester and the package count replaced."""
    mp.setattr(CLI, "population", lambda path: list(F.POP))
    mp.setattr(ls, "check_finished_run", partial(ls.check_finished_run, verify_row=world.verify))
    mp.setattr(ls, "evaluate_test_year", partial(ls.evaluate_test_year, tester_factory=tester))
    mp.setattr(ls, "score_test_year", partial(ls.score_test_year, missing_counter=A.no_missing_targets))


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """All per-lead steps through the script, in the order of the job files."""
    world = World(tmp_path_factory.mktemp("lead"))
    with pytest.MonkeyPatch.context() as mp:
        _patch(mp, world)
        for lead in LEADS:
            table(world.out / "eligibility" / f"lead{lead:02d}", world.spec(lead))
            args = ("--cycle", 1, "--lead", lead)
            assert world.main("check-run", *args) == 0
            assert world.main("pick", *args) == 0
            A.FakeTester.calls = []
            assert world.main("evaluate", *args, "--preflight") == 0
            assert A.FakeTester.calls == []  # the preflight predicts nothing
            mp.setattr(F, "TARGET", lead_target(lead))
            assert world.main("evaluate", *args) == 0
            mp.setattr(F, "TARGET", sc.TARGET)
            assert world.main("score", *args) == 0
    return world


# --------------------------------------------------------------------------- lead and target from the contract

@pytest.mark.parametrize("lead", (1, 3, 6, 12))
def test_target_and_lead_come_from_the_contract(tmp_path, lead):
    path = write_contract(tmp_path / "c.json", lead)
    spec = ls.lead_spec(path, cycle=3, expect_lead=lead)
    assert (spec.lead_hours, spec.target, spec.cycle) == (lead, f"qobs_mm_per_h_lead{lead:02d}", 3)
    with pytest.raises(ls.LeadScoringError, match="not"):
        ls.lead_spec(path, cycle=3, expect_lead=lead + 1)


def test_an_edited_contract_is_refused(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(lcon.lead_contract_text(3).replace('"lead_hours": 3', '"lead_hours": 4'), encoding="utf-8")
    with pytest.raises((wy.WyRotationSplitError, nre.RawSpaceEvaluationError)):
        ls.lead_spec(path, cycle=3)


# --------------------------------------------------------------------------- eligibility table per lead

@pytest.mark.parametrize("lead", (1, 12))
def test_the_eligibility_table_counts_the_hours_of_its_own_lead(tmp_path, monkeypatch, lead):
    """One basin, full years: an hour counts when its target and the 120 h of input are there."""
    b, area = "01010101", 120.0
    data = tmp_path / "package"
    (data / "time_series").mkdir(parents=True)
    (data / "masks").mkdir()
    (data / sc.GAP_TIMESTAMPS_RELATIVE).write_bytes(F.PKG_GAPS_BYTES)
    dates = pd.date_range(wy.PACKAGE_FIRST_HOUR, "2025-09-30 23:00", freq="h")
    q = 1.0 + np.random.default_rng(3).random(dates.size)
    ds = xr.Dataset({"qobs_m3s": (("date",), q)}, coords={"date": dates})
    for x in (1, 6, 12):
        t = np.full(q.size, np.nan)
        t[:-x] = 3.6 * q[x:] / area
        ds[_target(x)] = (("date",), t)
    ds.to_netcdf(data / "time_series" / f"{b}.nc")
    spec = ls.lead_spec(write_contract(tmp_path / "c.json", lead), cycle=3)
    monkeypatch.setattr(ls, "verify_rotation_population", lambda contract, root: [b])
    got = ls.build_lead_eligibility(spec, data_dir=data, out_dir=tmp_path / "out", project_root=ROOT)
    t = pd.read_csv(Path(got["csv"]).with_name(sc.ELIGIBILITY_COUNTS_NAME), dtype={"STAID": str}).set_index("water_year")
    # each year loses the first ``lead`` target hours (their issue time lies in the year before)
    assert {y: int(t.loc[y, "n_admitted"]) for y in (2022, 2023, 2024, 2025)} == {
        2022: 8760 - lead, 2023: 8760 - lead, 2024: 8784 - lead, 2025: 8760 - lead}
    assert ls.check_table_lead(got["csv"], spec) == got["csv_sha256"]
    again = ls.build_lead_eligibility(spec, data_dir=data, out_dir=tmp_path / "out", project_root=ROOT)
    assert again["csv_sha256"] == got["csv_sha256"]  # rebuilding (a restarted job) gives the same table


def test_a_table_of_another_lead_is_refused(tmp_path):
    three = ls.lead_spec(write_contract(tmp_path / "3.json", 3), cycle=1)
    one = ls.lead_spec(write_contract(tmp_path / "1.json", 1), cycle=1)
    six = ls.lead_spec(write_contract(tmp_path / "6.json", 6), cycle=1)
    csv = table(tmp_path / "t3", three)
    ls.check_table_lead(csv, three)
    with pytest.raises(ls.LeadScoringError, match="not this lead's"):
        ls.check_table_lead(csv, one)
    bare = table(tmp_path / "t6", six, stamp=False)
    ls.check_table_lead(bare, six, baseline_sha256=sc.sha256_file(bare))
    for spec, sha in ((six, None), (six, "0" * 64), (three, sc.sha256_file(bare))):
        with pytest.raises(ls.LeadScoringError, match="no lead.json"):
            ls.check_table_lead(bare, spec, baseline_sha256=sha)


# --------------------------------------------------------------------------- the whole chain per lead

@pytest.mark.parametrize("lead", LEADS)
def test_the_epoch_choice_follows_the_6h_rules(chain, lead):
    rec = ls.base_picks(cycle=1, picks_dir=chain.out / "cycle1" / f"lead{lead:02d}" / "picks", budget_epochs=BUDGET)
    for rule in ls.RULES:
        assert rec["picks"][rule]["epoch"] == F.expected_pick([0.0], rule)[0]
    assert rec["picks"]["flood"]["epoch"] != rec["picks"]["nse"]["epoch"]


@pytest.mark.parametrize("lead", LEADS)
def test_the_test_year_is_scored_for_the_picked_epochs_at_the_runs_own_lead(chain, lead):
    d = chain.out / "cycle1" / f"lead{lead:02d}" / "test_year"
    s = json.loads((d / ls.SCORES_NAME).read_text())
    assert (s["lead_hours"], s["target"], s["water_year"]) == (lead, lead_target(lead), 2021)
    for rule in ls.RULES:
        epoch = F.expected_pick([0.0], rule)[0]
        role = s["roles"][rule]
        got = ls.read_series(d / role["series"]["file"], expected_sha256=role["series"]["sha256"])
        assert role["epoch"] == got["meta"]["epoch"] == epoch and got["meta"]["lead_hours"] == lead
        assert sorted(got["basins"]) == F.SCORED
        want = []
        for b in F.SCORED:
            area, dates, obs, sim = got["basins"][b]
            o, p = F._obs(b), A.TEST_SCALE * F._sim(b, 0.0, epoch)
            keep = np.isfinite(o)
            np.testing.assert_allclose(obs, o[keep] * area / 3.6, rtol=1e-9)
            np.testing.assert_allclose(sim, p[keep] * area / 3.6, rtol=1e-9)
            assert dates.size == keep.sum()
            want.append(F._nse(o[keep], p[keep]))
        assert role["statistics"]["metrics"]["nse"]["median"] == pytest.approx(np.median(want), rel=1e-9)


def test_only_the_picked_epochs_were_predicted_on_the_test_year(chain):
    for lead in LEADS:
        d = A._nh_run_dir(chain.row(lead)["config_dir"])
        assert set(wa._existing_test_epochs(d)) == {F.expected_pick([0.0], r)[0] for r in ls.RULES}


def test_a_run_is_scored_once_and_picking_again_changes_nothing(chain, monkeypatch):
    _patch(monkeypatch, chain)
    picks = chain.out / "cycle1" / "lead03" / "picks"
    before = {p: p.read_bytes() for p in picks.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit, match="scored once"):
        chain.main("score", "--cycle", 1, "--lead", 3)
    assert chain.main("pick", "--cycle", 1, "--lead", 3) == 0
    assert {p: p.read_bytes() for p in picks.rglob("*") if p.is_file()} == before


def test_a_run_or_table_of_another_lead_is_refused(chain, tmp_path):
    kw = dict(population=F.POP, budget_epochs=BUDGET)
    t3 = chain.out / "eligibility" / "lead03" / sc.ELIGIBILITY_TABLE_NAME
    with pytest.raises(ls.LeadScoringError, match="run contract"):
        ls.pick_epochs(chain.spec(3), config_dir=chain.row(1)["config_dir"], out_dir=tmp_path / "p",
                       eligibility_csv=t3, **kw)
    with pytest.raises(ls.LeadScoringError, match="not this lead's"):
        ls.pick_epochs(chain.spec(1), config_dir=chain.row(1)["config_dir"], out_dir=tmp_path / "p",
                       eligibility_csv=t3, **kw)
    with pytest.raises(sc.WyRotationScoringError):  # picks of the 1 h run
        ls.check_test_year_locks(chain.spec(3), config_dir=chain.row(3)["config_dir"],
                                 picks_dir=chain.out / "cycle1" / "lead01" / "picks", **kw)
    assert not (tmp_path / "p").exists()


def test_a_6h_target_in_a_pilot_run_is_refused(chain, tmp_path):
    src = A._nh_run_dir(chain.row(3)["config_dir"])
    d = shutil.copytree(src.parents[1], tmp_path / "run")
    nh = d / "runs" / src.name
    A._write_config(nh, dict(A._config(nh), target_variables=[sc.TARGET]))
    receipt = d / "config" / sc.RECEIPT_NAME
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), nh_run_dir=str(nh))))
    with pytest.raises(sc.WyRotationScoringError):
        ls.pick_epochs(chain.spec(3), config_dir=d / "config", out_dir=tmp_path / "p", population=F.POP,
                       eligibility_csv=chain.out / "eligibility" / "lead03" / sc.ELIGIBILITY_TABLE_NAME,
                       budget_epochs=BUDGET)


def test_the_test_year_stays_closed_before_the_epochs_are_chosen(chain, tmp_path, monkeypatch):
    _patch(monkeypatch, chain)
    for step in ("evaluate", "score", "pick"):
        with pytest.raises(SystemExit, match="technical check"):
            CLI.main([step, "--manifest", str(chain.manifest), "--out-root", str(tmp_path / "new"),
                      "--budget-epochs", str(BUDGET), "--cycle", "1", "--lead", "3"])
    out = tmp_path / "half"
    (out / "cycle1" / "lead03").mkdir(parents=True)
    shutil.copy(chain.out / "cycle1" / "lead03" / "run_check.json", out / "cycle1" / "lead03")
    shutil.copytree(chain.out / "eligibility", out / "eligibility")
    A.FakeTester.calls = []
    for extra in ([], ["--preflight"]):
        with pytest.raises((SystemExit, sc.WyRotationScoringError)):
            CLI.main(["evaluate", "--manifest", str(chain.manifest), "--out-root", str(out),
                      "--budget-epochs", str(BUDGET), "--cycle", "1", "--lead", "3", *extra])
    assert A.FakeTester.calls == []


# --------------------------------------------------------------------------- technical check of a finished run

def _check(world, d, lead=3, **kw):
    m = json.loads(world.manifest.read_text())
    m["runs"][LEADS.index(lead)]["config_dir"] = str(d)
    path = Path(d).parent / "manifest.json"
    path.write_text(json.dumps(m))
    return ls.check_finished_run(manifest_path=path, lead=lead, cycle=1, population=F.POP, budget_epochs=BUDGET,
                                 verify_row=kw.get("verify", world.verify), picked_epochs=kw.get("picked", ()))


@pytest.fixture
def copied(chain, tmp_path):
    src = A._nh_run_dir(chain.row(3)["config_dir"])
    d = shutil.copytree(src.parents[1], tmp_path / "run")
    nh = d / "runs" / src.name
    receipt = d / "config" / sc.RECEIPT_NAME
    receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), nh_run_dir=str(nh))))
    shutil.rmtree(nh / "test", ignore_errors=True)  # the state before the epoch choice
    return d / "config", nh


def test_a_good_run_passes_every_technical_check(chain, copied):
    rec = _check(chain, copied[0])
    assert rec["passed"] and len(rec["checks"]) >= 8, rec


def _edit_log(nh, old, new):
    p = nh / "output.log"
    p.write_text(p.read_text().replace(old, new))


@pytest.mark.parametrize("name, breakage", [
    ("saved model", lambda c, nh: (nh / "model_epoch002.pt").unlink()),
    ("finite training loss", lambda c, nh: _edit_log(nh, "avg_loss: 3.80000", "avg_loss: nan")),
    ("finite training loss", lambda c, nh: _edit_log(nh, "Epoch 3 average", "Epoch 9 average")),
    ("checkpoint-year predictions", lambda c, nh: next(nh.rglob("validation_results.p")).write_bytes(b"x")),
    ("score-blind", lambda c, nh: (c / sc.EVIDENCE_NAME).write_text(json.dumps({"passed": False}))),
    ("score-blind", lambda c, nh: (c / sc.RECEIPT_NAME).write_text(
        (c / sc.RECEIPT_NAME).read_text().replace('"COMPLETE"', '"FAILED"'))),
    ("run contract", lambda c, nh: A._write_config(nh, dict(A._config(nh), target_variables=[sc.TARGET]))),
])
def test_the_technical_check_names_what_is_wrong(chain, copied, name, breakage):
    breakage(*copied)
    rec = _check(chain, copied[0])
    assert not rec["passed"]
    assert any(name in c["check"] and not c["ok"] for c in rec["checks"]), rec["checks"]


def test_test_year_results_of_an_unpicked_epoch_fail_the_technical_check(chain, copied):
    assert _check(chain, copied[0])["passed"]
    (copied[1] / "test" / "model_epoch002").mkdir(parents=True)
    for picked, ok in (((), False), ((1,), False), ((2,), True), ((1, 2), True)):
        rec = _check(chain, copied[0], picked=picked)
        assert rec["passed"] is ok
        assert [c["check"] for c in rec["checks"] if not c["ok"]] == \
            ([] if ok else ["no test-year results of an epoch that was not picked"])


def test_changed_settings_fail_the_technical_check(chain, copied):
    rec = _check(chain, copied[0], verify=lambda m, i: {"config": dict(A._config(copied[1]), seq_length=240)})
    assert [c["check"] for c in rec["checks"] if not c["ok"]] == ["run used the launched settings"]


def test_a_failed_check_is_recorded_and_stops_the_script(chain, copied, tmp_path, monkeypatch):
    (copied[1] / "model_epoch001.pt").unlink()
    m = json.loads(chain.manifest.read_text())
    m["runs"][1]["config_dir"] = str(copied[0])
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(m))
    _patch(monkeypatch, chain)
    argv = ["--manifest", str(manifest), "--out-root", str(tmp_path / "o"), "--budget-epochs", str(BUDGET),
            "--cycle", "1", "--lead", "3"]
    with pytest.raises(SystemExit, match="must not be scored"):
        CLI.main(["check-run", *argv])
    with pytest.raises(SystemExit, match="technical check"):
        CLI.main(["pick", *argv])


# --------------------------------------------------------------------------- closed scopes, script and job files

@pytest.mark.parametrize("lead", LEADS)
def test_the_one_time_openings_refuse_a_lead_contract(tmp_path, lead):
    """WY2026 and the held-out basins open only with the 6 h contract; the new code adds no way around that."""
    from src.baseline import spatial_holdout_opening as sho
    from src.baseline import wy2026_opening

    path = write_contract(tmp_path / "c.json", lead)
    contract = lcon.build_lead_contract(lead)
    refusals = (wy2026_opening.Wy2026OpeningError, sho.SpatialHoldoutOpeningError, wy.WyRotationSplitError)
    with pytest.raises(wy.WyRotationSplitError):
        wy.load_split_contract(path)
    with pytest.raises(refusals):
        wy2026_opening.build_opening_contract(contract)
    with pytest.raises(refusals):
        sho.verify_holdout_membership(ROOT, contract)
    for slot in nre.OPENING_SLOTS:
        with pytest.raises(nre.RawSpaceEvaluationError, match="opening contract refused"):
            nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(path), nre.ROTATION_CYCLE_CONFIG_KEY: 3,
                                        nre.SEALED_OPENING_CONFIG_KEY: slot})


NEW_CODE = [ROOT / "src/baseline" / f"wy_rotation_lead_{n}.py" for n in ("scoring", "comparison", "figures")] + \
           sorted((ROOT / "scripts").glob("wy_rotation_lead_*"))


def test_the_new_code_never_names_a_closed_scope_opening():
    assert len(NEW_CODE) == 7
    for p in NEW_CODE:
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"wy2026_opening|spatial_holdout_opening|sealed_scope_opening|SEALED_OPENING", text), p


def test_job_files_use_unix_line_ends_and_parse():
    bash = shutil.which("bash")
    for p in NEW_CODE[3:]:
        assert b"\r" not in p.read_bytes(), p
        if bash and p.suffix in (".sh", ".sbatch"):
            r = subprocess.run([bash, "-n"], input=p.read_bytes(), capture_output=True)
            assert r.returncode == 0, r.stderr


def test_the_submit_script_pins_the_pilot_and_does_not_move_the_checkout():
    text = (ROOT / "scripts" / "wy_rotation_lead_scoring_submit.sh").read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "3bf8fe93c49648fb42a782a4070d2ccb0cfce122f996853e3a8c66d43b44de1b" in code
    assert not re.search(r"git (pull|checkout|reset|merge |switch|stash)", code)
    assert "afterok" in code and "^flashnh-(lead|wyrot)" in code
    for mode in ("eligibility", "pick", "score", "compare"):
        assert mode in code


def test_the_script_turns_a_refusal_into_a_message(chain, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(CLI, "population", lambda path: list(F.POP))
    m = json.loads(chain.manifest.read_text())
    m["runs"][0]["split_contract"], m["runs"][1]["split_contract"] = (m["runs"][1]["split_contract"],
                                                                     m["runs"][0]["split_contract"])
    path = tmp_path / "m.json"
    path.write_text(json.dumps(m))
    code = None
    try:
        code = CLI.main(["check-run", "--manifest", str(path), "--out-root", str(tmp_path), "--cycle", "1",
                         "--lead", "3"])
    except SystemExit as exc:
        code = exc.code
    assert code not in (0, None)
    assert "REFUSE" in str(code) + "".join(capsys.readouterr())
