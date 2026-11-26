"""Stage C of the water-year rotation (``src/baseline/wy_rotation_assessment.py``).

Synthetic fixtures only. The cycle-1 run family (baseline + three arm-2 runs,
five-basin population, three epochs) is built with the checkpoint scorer's
own test fixture builders (``tests/test_wy_rotation_scoring.py``, loaded as a
helper module), scored on its checkpoint year and picked with the committed
code. Its assessment year (NH ``test`` period, WY2021 for cycle 1) is
written by a fake NH tester: the same observations as the checkpoint
fixture and predictions scaled by 1.1, so an assessment score that silently
read the checkpoint-year pickle would differ from the expectation. The
C1-C4 comparison is tested on hand-made score files with known paired
differences. No real run, prediction, pickle or score is opened; no sealed
scope is read.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import wy_rotation_assessment as wa
from src.baseline import wy_rotation_scoring as sc
from src.baseline import wy_rotation_split as wy
from src.baseline.nh_seed_evaluation import period_results_path

_spec = importlib.util.spec_from_file_location("_wyrot_scoring_fixtures",
                                               Path(__file__).with_name("test_wy_rotation_scoring.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

BUDGET = len(F.EPOCHS)
TEST_SCALE = 1.1  # assessment-year predictions = 1.1 x the checkpoint fixture's
BASIN_FILE = "config/development_train.txt"


@pytest.fixture(scope="module", autouse=True)
def _no_ruamel():
    mp = pytest.MonkeyPatch()
    mp.setattr(nre, "_read_run_config", F._safe_read_run_config)
    yield
    mp.undo()


# --------------------------------------------------------------------------- fixture builders

def _nh_run_dir(config_dir) -> Path:
    return Path(json.loads((Path(config_dir) / sc.RECEIPT_NAME).read_text(encoding="utf-8"))["nh_run_dir"])


def _run_id(config_dir) -> str:
    return json.loads((Path(config_dir) / sc.RECEIPT_NAME).read_text(encoding="utf-8"))["run_id"]


def _config(nh_run_dir) -> dict:
    return yaml.safe_load((Path(nh_run_dir) / "config.yml").read_text(encoding="utf-8"))


def _write_config(nh_run_dir, config) -> None:
    (Path(nh_run_dir) / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")


def make_run(root, contract_path, *, name, lam=0.0):
    """The checkpoint fixture's run, plus what a campaign config carries for
    the test period: the contract's test dates and one basin file for all
    periods."""
    config_dir = F.make_run(root, contract_path, name=name, lam=lam)
    d = _nh_run_dir(config_dir)
    config = _config(d)
    config.update({k: v for k, v in wy.cycle_nh_dates(wy._cycle(wy.ROTATION_TABLE_V001, 1)).items()
                   if k.startswith("test_")})
    config.update({"train_basin_file": BASIN_FILE, "validation_basin_file": BASIN_FILE,
                   "test_basin_file": BASIN_FILE})
    _write_config(d, config)
    return config_dir


class FakeTester:
    """Writes what NH's tester writes for the test period: the results pickle
    (every population basin but the explained-missing one) and the sealed
    loader's test receipt."""

    calls: list = []

    def __init__(self, nh_run_dir, basins=None, scale=TEST_SCALE):
        self.d = Path(nh_run_dir)
        self.lam = float(_config(self.d).get("flashnh_magnitude_weight_lambda") or 0.0)
        self.basins = basins if basins is not None else [b for b in F.POP if b != F.MISSING]
        self.scale = scale

    def evaluate(self, *, epoch, save_results, metrics):
        assert save_results is True and metrics == []
        FakeTester.calls.append((self.d, epoch))
        sealing = nre.read_run_rotation_sealing(self.d)
        start = pd.to_datetime(sealing.nh_dates["test_start_date"], format="%d/%m/%Y")
        dates = pd.date_range(start, periods=F.N_HOURS, freq="h")
        results = {b: {"1h": {"xr": F._dataset(dates, F._obs(b), self.scale * F._sim(b, self.lam, epoch))}}
                   for b in self.basins}
        path = period_results_path(self.d, "test", epoch)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(results, fh)
        receipt = nre.split_sealing_receipt_path(self.d, "test")
        receipt.write_text(json.dumps(dict(sealing.receipt(), period="test"), indent=1, sort_keys=True),
                           encoding="utf-8")


def no_missing_targets(nh_run_dir, basins, **_):
    return {b: 0 for b in basins}


def assessment_table(folder, flood=F.STD_FLOOD, water_year=2021) -> str:
    rows = [{"STAID": b, "water_year": water_year, "eligible": b != F.MISSING, "flood_eligible": b in flood,
             "reasons": [] if b in flood else [sc.NOT_SCORED_MISSING if b == F.MISSING else sc.INELIGIBLE_TOO_FEW]}
            for b in F.POP]
    return sc.write_eligibility_table(F._elig_rows(rows), Path(folder), provenance={"note": "synthetic"})["csv"]


@pytest.fixture(scope="module")
def stage_ab(tmp_path_factory):
    """Cycle 1 scored on its checkpoint year and picked (committed code)."""
    root = tmp_path_factory.mktemp("stage_c")
    contract = wy.write_split_contract(root / "split_contract_v001.json", wy.build_split_contract())
    out = root / "scores_v002" / "cycle1"
    dirs = {0.0: make_run(root, contract, name="base")}
    for lam in F.LAMBDAS:
        dirs[lam] = make_run(root, contract, name=f"magw-l{lam:g}", lam=lam)
    scores = {lam: F.score(d, out) for lam, d in dirs.items()}
    F.picks(1, [scores[0.0]], out)
    F.picks(1, [scores[lam] for lam in F.LAMBDAS], out)
    return {"root": root, "out": out, "dirs": dirs, "contract": contract,
            "run_dirs": {_run_id(d): d for d in dirs.values()},
            "checkpoint_table": out.parent / f"elig_{out.name}" / sc.ELIGIBILITY_TABLE_NAME}


def _copy_tree(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def evaluate_picked(picked, run_dirs, tester_factory=FakeTester):
    for run_id, epochs in picked["evaluations"].items():
        d = _nh_run_dir(run_dirs[run_id])
        sealing = nre.read_run_rotation_sealing(d)
        wa.evaluate_assessment_epochs(d, epochs, picked_epochs=epochs, sealing=sealing, cycle=1,
                                      tester_factory=tester_factory)


@pytest.fixture(scope="module")
def stage_c(stage_ab):
    """Stage C of cycle 1: inputs assembled, picked epochs evaluated, scored."""
    root = stage_ab["root"]
    inputs = root / "stage_c" / "cycle1" / "inputs"
    wa.assemble_stage_c_inputs(cycle=1, base_dir=stage_ab["out"], magw_dir=stage_ab["out"], out_dir=inputs)
    picked = wa.picked_checkpoints(cycle=1, inputs_dir=inputs, budget_epochs=BUDGET)
    FakeTester.calls = []
    evaluate_picked(picked, stage_ab["run_dirs"])
    calls = list(FakeTester.calls)
    table = assessment_table(root / "elig_assessment")
    plist = root / "presentation_list.md"
    plist.write_text("C1 headline only\n", encoding="utf-8")
    pres = {"presentation_list": plist, "presentation_sha256": sc.sha256_file(plist)}
    summary = wa.score_cycle_assessment(cycle=1, inputs_dir=inputs, run_config_dirs=stage_ab["run_dirs"],
                                        population=F.POP, output_dir=root / "stage_c" / "cycle1" / "scores",
                                        eligibility_csv=table, budget_epochs=BUDGET,
                                        missing_counter=no_missing_targets, **pres)
    return {"inputs": inputs, "picked": picked, "calls": calls, "table": table, "summary": summary,
            "scores_dir": root / "stage_c" / "cycle1" / "scores", "pres": pres}


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


# --------------------------------------------------------------------------- cycle identity and sealing

def test_assessment_years_follow_the_rotation_table():
    assert [wa.assessment_wy(k) for k in range(1, 6)] == [2021, 2022, 2023, 2024, 2025]
    assert {k: wa.checkpoint_source_cycle(k) for k in range(1, 6)} == {1: 5, 2: 1, 3: 2, 4: 3, 5: 4}
    with pytest.raises(Exception):  # no cycle 6 in the rotation table
        wa.assessment_wy(6)


def test_every_cycle_test_sealing_matches_the_contract(stage_ab):
    for k in range(1, 6):
        s = nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(stage_ab["contract"]),
                                        nre.ROTATION_CYCLE_CONFIG_KEY: k})
        info = wa.check_assessment_sealing(s, cycle=k)
        assert info["assessment_wy"] == wa.assessment_wy(k) != wy.TEST_WATER_YEAR


def test_a_sealed_period_is_refused(stage_ab):
    s = nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(stage_ab["contract"]),
                                    nre.ROTATION_CYCLE_CONFIG_KEY: 1})
    wy2026 = dataclasses.replace(s, nh_dates=dict(s.nh_dates, test_start_date="01/10/2025",
                                                  test_end_date="30/09/2026"))
    with pytest.raises(wa.WyRotationAssessmentError, match="not the contract's"):
        wa.check_assessment_sealing(wy2026, cycle=1)
    with pytest.raises(wa.WyRotationAssessmentError, match="cycle 1, not 2"):
        wa.check_assessment_sealing(s, cycle=2)
    with pytest.raises(wa.WyRotationAssessmentError, match="sealed runs only"):
        wa.check_assessment_sealing(None, cycle=1)


# --------------------------------------------------------------------------- inputs and picks

def test_picked_checkpoints_are_the_recorded_picks(stage_ab, stage_c):
    picked = stage_c["picked"]
    base_id = _run_id(stage_ab["dirs"][0.0])
    for rule in sc.PICK_RULES:
        epoch, lam = F.expected_pick([0.0], rule)
        assert picked["roles"][f"base_{rule}"] == {"family": "base", "rule": rule, "run_id": base_id,
                                                   "epoch": epoch, "lambda": 0.0}
        epoch, lam = F.expected_pick(list(F.LAMBDAS), rule)
        assert (picked["roles"][f"magw_{rule}"]["epoch"], picked["roles"][f"magw_{rule}"]["lambda"]) == (epoch, lam)
        for lam in F.LAMBDAS:
            epoch, _ = F.expected_pick([lam], rule)
            role = picked["roles"][wa.lambda_role(lam, rule)]
            assert (role["run_id"], role["epoch"]) == (_run_id(stage_ab["dirs"][lam]), epoch)
    assert set(picked["roles"]) == {*wa.BASE_ROLES, *(wa.lambda_role(lam, r) for lam in F.LAMBDAS
                                                      for r in sc.PICK_RULES)}
    want = {}
    for r in picked["roles"].values():
        want.setdefault(r["run_id"], set()).add(r["epoch"])
    assert {k: set(v) for k, v in picked["evaluations"].items()} == want


def test_only_picked_epochs_are_evaluated(stage_ab, stage_c):
    picked = stage_c["picked"]
    done = {(str(d), e) for d, e in stage_c["calls"]}
    want = {(str(_nh_run_dir(stage_ab["run_dirs"][r])), e) for r, es in picked["evaluations"].items() for e in es}
    assert done == want
    for run_id, config_dir in stage_ab["run_dirs"].items():
        test_dir = _nh_run_dir(config_dir) / "test"
        on_disk = sorted(int(p.name[len("model_epoch"):]) for p in test_dir.iterdir()) if test_dir.is_dir() else []
        assert on_disk == picked["evaluations"].get(run_id, [])


def test_assemble_copies_the_evidence_and_never_writes_into_a_score_folder(stage_ab, stage_c, tmp_path):
    manifest = json.loads((stage_c["inputs"] / wa.INPUTS_MANIFEST_NAME).read_text(encoding="utf-8"))
    for name, entry in manifest["files"].items():
        assert sc.sha256_file(stage_c["inputs"] / name) == entry["sha256"] == sc.sha256_file(stage_ab["out"] / name)
    # an identical rerun is a no-op
    wa.assemble_stage_c_inputs(cycle=1, base_dir=stage_ab["out"], magw_dir=stage_ab["out"],
                               out_dir=stage_c["inputs"])
    with pytest.raises(wa.WyRotationAssessmentError, match="never writes into"):
        wa.assemble_stage_c_inputs(cycle=1, base_dir=stage_ab["out"], magw_dir=stage_ab["out"],
                                   out_dir=stage_ab["out"].parent / "stage_c")
    # separate base and arm-2 folders (the real layout); differing facts are refused
    base = _copy_tree(stage_ab["out"], tmp_path / "v002" / "cycle1")
    magw = _copy_tree(stage_ab["out"], tmp_path / "v002_magw" / "cycle1")
    (base / sc.PICKS_TEMPLATE.format(family="magw")).unlink()
    (magw / sc.PICKS_TEMPLATE.format(family="base")).unlink()
    wa.assemble_stage_c_inputs(cycle=1, base_dir=base, magw_dir=magw, out_dir=tmp_path / "in_ok")
    facts = magw / sc.FACTS_NAME
    facts.write_bytes(facts.read_bytes() + b" ")
    with pytest.raises(wa.WyRotationAssessmentError, match="differs between"):
        wa.assemble_stage_c_inputs(cycle=1, base_dir=base, magw_dir=magw, out_dir=tmp_path / "in_bad")


def test_stage_c_locked_without_recorded_picks(stage_c, tmp_path):
    inputs = _copy_tree(stage_c["inputs"], tmp_path / "scores" / "inputs")
    (inputs / sc.PICKS_TEMPLATE.format(family="magw")).unlink()
    with pytest.raises(sc.WyRotationScoringError, match="stage C locked"):
        wa.picked_checkpoints(cycle=1, inputs_dir=inputs, budget_epochs=BUDGET)
    with pytest.raises(wa.WyRotationAssessmentError, match="stage C locked"):
        wa.assemble_stage_c_inputs(cycle=1, base_dir=inputs, magw_dir=inputs, out_dir=tmp_path / "x")


def test_a_tampered_score_file_locks_stage_c(stage_ab, stage_c, tmp_path):
    inputs = _copy_tree(stage_c["inputs"], tmp_path / "inputs")
    scores = inputs / _run_id(stage_ab["dirs"][0.0]) / sc.RUN_SCORES_NAME
    scores.write_bytes(scores.read_bytes().replace(b'"cycle": 1', b'"cycle":  1'))
    with pytest.raises(sc.WyRotationScoringError, match="stage C locked"):
        wa.picked_checkpoints(cycle=1, inputs_dir=inputs, budget_epochs=BUDGET)


@pytest.mark.parametrize("family,rule,per_lambda", [("base", "nse", None), ("magw", "flood", None),
                                                    ("magw", "nse", "2")])
def test_a_stale_pick_record_is_refused(stage_c, tmp_path, family, rule, per_lambda):
    inputs = _copy_tree(stage_c["inputs"], tmp_path / "inputs")
    path = inputs / sc.PICKS_TEMPLATE.format(family=family)
    rec = json.loads(path.read_text(encoding="utf-8"))
    p = rec["per_lambda_picks"][per_lambda][rule] if per_lambda else rec["picks"][rule]
    p["epoch"] = next(e for e in F.EPOCHS if e != p["epoch"])
    path.write_bytes(sc._dump(rec))
    with pytest.raises(wa.WyRotationAssessmentError, match="stale pick record"):
        wa.picked_checkpoints(cycle=1, inputs_dir=inputs, budget_epochs=BUDGET)


# --------------------------------------------------------------------------- NH evaluation refusals

def test_an_unpicked_epoch_is_refused(stage_ab, stage_c):
    picked = stage_c["picked"]
    run_id, epochs = next(iter(picked["evaluations"].items()))
    unpicked = next(e for e in F.EPOCHS if e not in epochs)
    d = _nh_run_dir(stage_ab["run_dirs"][run_id])
    FakeTester.calls = []
    with pytest.raises(wa.WyRotationAssessmentError, match="not picked"):
        wa.evaluate_assessment_epochs(d, [unpicked], picked_epochs=epochs, sealing=nre.read_run_rotation_sealing(d),
                                      cycle=1, tester_factory=FakeTester)
    assert FakeTester.calls == [] and not period_results_path(d, "test", unpicked).exists()


def _fresh_run(stage_ab, tmp_path, name="fresh"):
    config_dir = make_run(tmp_path, stage_ab["contract"], name=name)
    return config_dir, _nh_run_dir(config_dir)


def test_evaluation_refuses_a_sealed_or_forbidden_config(stage_ab, tmp_path):
    config_dir, d = _fresh_run(stage_ab, tmp_path)
    sealing = nre.read_run_rotation_sealing(d)
    config = _config(d)
    FakeTester.calls = []
    _write_config(d, dict(config, test_start_date="01/10/2025", test_end_date="30/09/2026"))
    with pytest.raises(wa.WyRotationAssessmentError, match="test_start_date"):
        wa.evaluate_assessment_epochs(d, [1], picked_epochs=[1], sealing=sealing, cycle=1, tester_factory=FakeTester)
    _write_config(d, dict(config, per_basin_test_periods_file="x.p"))
    with pytest.raises(Exception, match="forbidden"):
        wa.evaluate_assessment_epochs(d, [1], picked_epochs=[1], sealing=sealing, cycle=1, tester_factory=FakeTester)
    _write_config(d, dict(config, test_basin_file="config/holdout.txt"))
    with pytest.raises(wa.WyRotationAssessmentError, match="test_basin_file"):
        wa.evaluate_assessment_epochs(d, [1], picked_epochs=[1], sealing=sealing, cycle=1, tester_factory=FakeTester)
    assert FakeTester.calls == []


def test_evaluation_skips_a_loadable_pickle_and_refuses_a_stray_epoch(stage_ab, tmp_path):
    _, d = _fresh_run(stage_ab, tmp_path)
    sealing = nre.read_run_rotation_sealing(d)
    first = wa.evaluate_assessment_epochs(d, [2], picked_epochs=[2], sealing=sealing, cycle=1,
                                          tester_factory=FakeTester, clock=lambda: 0.0)
    again = wa.evaluate_assessment_epochs(d, [2], picked_epochs=[2], sealing=sealing, cycle=1,
                                          tester_factory=FakeTester)
    assert first[0]["skipped_existing"] is False and again == [{"epoch": 2, "skipped_existing": True}]
    with pytest.raises(wa.WyRotationAssessmentError, match="un-picked"):
        wa.evaluate_assessment_epochs(d, [3], picked_epochs=[3], sealing=sealing, cycle=1, tester_factory=FakeTester)


def test_evaluation_requires_the_test_receipt(stage_ab, tmp_path):
    _, d = _fresh_run(stage_ab, tmp_path)

    class NoReceipt(FakeTester):
        def evaluate(self, **kw):
            super().evaluate(**kw)
            nre.split_sealing_receipt_path(self.d, "test").unlink()

    with pytest.raises(nre.RawSpaceEvaluationError, match="no split-sealing receipt for the test"):
        wa.evaluate_assessment_epochs(d, [1], picked_epochs=[1], sealing=nre.read_run_rotation_sealing(d), cycle=1,
                                      tester_factory=NoReceipt)


# --------------------------------------------------------------------------- scoring

def _expected_assessment(basin, lam, epoch):
    obs = F._obs(basin)
    sim = TEST_SCALE * F._sim(basin, lam, epoch)
    keep = np.isfinite(obs)
    return F._nse(obs[keep], sim[keep])


def test_assessment_scores_are_the_picked_checkpoints_on_the_assessment_year(stage_c):
    s = stage_c["summary"]
    assert (s["cycle"], s["period"], s["water_year"], s["s_year"]) == (1, "test", 2021, True)
    assert s["gates"]["G1_missing_explained"] == [F.MISSING] and s["gates"]["G3_area_excluded"] == [F.NO_NC]
    assert s["flood_n_eligible"] == len(F.STD_FLOOD)
    for role, info in s["roles"].items():
        rows = json.loads((stage_c["scores_dir"] / info["per_basin"]["file"]).read_text(encoding="utf-8"))["rows"]
        assert sorted(r["basin_id"] for r in rows) == F.SCORED
        for r in rows:
            assert r["nse"] == pytest.approx(_expected_assessment(r["basin_id"], info["lambda"], info["epoch"]),
                                             rel=1e-12, abs=1e-12)
            assert (r["water_year"], r["cycle"]) == (2021, 1) and r["obs_var_mm_h"] > 0
        st = info["statistics"]
        assert st["metrics"]["nse"]["median"] == pytest.approx(float(np.median([r["nse"] for r in rows])))
        assert st["n_scored"] == 3 and st["n_flood_eligible"] == 2
        assert st["metrics"]["q98_nrmse"]["n"] == 2
        assert st["metrics"]["nse"]["percentile_table"]  # the committed percentile helper's table
    facts = json.loads((stage_c["scores_dir"] / wa.ASSESS_FACTS_NAME).read_text(encoding="utf-8"))
    assert (facts["period"], facts["water_year"], facts["source_run_id"]) == (
        "test", 2021, s["roles"]["base_nse"]["run_id"])
    recon = json.loads((stage_c["scores_dir"] / wa.ASSESS_RECON_NAME).read_text(encoding="utf-8"))
    assert recon["water_year"] == 2021 and recon["water_year_role"] == "assessment"
    assert recon["published_round_e"]["basins_agree"] is True
    assert "verdict" not in set(_keys(s))


def test_a_cycle_is_scored_once_and_never_into_a_score_folder(stage_ab, stage_c):
    kw = dict(cycle=1, inputs_dir=stage_c["inputs"], run_config_dirs=stage_ab["run_dirs"], population=F.POP,
              eligibility_csv=stage_c["table"], budget_epochs=BUDGET, missing_counter=no_missing_targets,
              **stage_c["pres"])
    with pytest.raises(wa.WyRotationAssessmentError, match="scored once"):
        wa.score_cycle_assessment(output_dir=stage_c["scores_dir"], **kw)
    with pytest.raises(wa.WyRotationAssessmentError, match="checkpoint-year score evidence"):
        wa.score_cycle_assessment(output_dir=stage_ab["out"], **kw)
    with pytest.raises(wa.WyRotationAssessmentError, match="checkpoint-year score evidence"):
        wa.score_cycle_assessment(output_dir=stage_c["inputs"], **kw)


def test_the_presentation_list_is_always_required(stage_ab, stage_c, tmp_path):
    """Decision Q1 (c): no list, an empty pin, a missing file or another sha256 is refused before anything is
    written; the agreed list is recorded with its sha256."""
    kw = dict(cycle=1, inputs_dir=stage_c["inputs"], run_config_dirs=stage_ab["run_dirs"], population=F.POP,
              eligibility_csv=stage_c["table"], budget_epochs=BUDGET, missing_counter=no_missing_targets)
    plist = tmp_path / "presentation_list.md"
    plist.write_text("C1 headline only\n", encoding="utf-8")
    sha = sc.sha256_file(plist)
    with pytest.raises(TypeError):  # no default: the caller must name the list and its pin
        wa.score_cycle_assessment(output_dir=tmp_path / "a", **kw)
    with pytest.raises(wa.WyRotationAssessmentError, match="no presentation list"):
        wa.score_cycle_assessment(output_dir=tmp_path / "a", presentation_list=None, presentation_sha256=sha, **kw)
    with pytest.raises(wa.WyRotationAssessmentError, match="no presentation list"):
        wa.score_cycle_assessment(output_dir=tmp_path / "a", presentation_list=plist, presentation_sha256="", **kw)
    with pytest.raises(wa.WyRotationAssessmentError, match="not found"):
        wa.score_cycle_assessment(output_dir=tmp_path / "a", presentation_list=tmp_path / "none.md",
                                  presentation_sha256=sha, **kw)
    with pytest.raises(wa.WyRotationAssessmentError, match="is not the pinned"):
        wa.score_cycle_assessment(output_dir=tmp_path / "a", presentation_list=plist, presentation_sha256="0" * 64,
                                  **kw)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["presentation_list.md"]  # nothing written
    s = wa.score_cycle_assessment(output_dir=tmp_path / "c", presentation_list=plist, presentation_sha256=sha, **kw)
    assert s["presentation_list"] == {"path": str(plist), "sha256": sha}
    for role, info in s["roles"].items():
        assert info["statistics"] == stage_c["summary"]["roles"][role]["statistics"]


def test_the_tracked_presentation_list_has_the_pinned_sha256():
    """The job's default list is the tracked byte copy of the agreed control file (decision B1, Q1 (c))."""
    path = Path(__file__).resolve().parents[1] / wa.PRESENTATION_LIST_V001
    assert sc.sha256_file(path) == wa.PRESENTATION_LIST_V001_SHA256
    assert b"\r" not in path.read_bytes()  # LF only: the git blob and a Linux checkout carry the same bytes


def test_the_population_is_recorded_with_its_sha256(stage_c):
    s = stage_c["summary"]
    assert s["population_basin_ids"] == sorted(F.POP)
    want = __import__("hashlib").sha256("".join(f"{b}\n" for b in sorted(F.POP)).encode()).hexdigest()
    assert s["population_sha256"] == want == wa.population_sha256(list(reversed(F.POP)))


def test_a_disagreeing_assessment_table_leaves_a_clean_rerun(stage_ab, stage_c, tmp_path):
    """A round-E refusal writes no ``scores`` folder: the attempt is moved aside (never deleted) and a
    rerun with the right table scores the cycle (review S3)."""
    table = assessment_table(tmp_path / "elig", flood=("01010101",))
    out = tmp_path / "scores"
    kw = dict(cycle=1, inputs_dir=stage_c["inputs"], run_config_dirs=stage_ab["run_dirs"], population=F.POP,
              budget_epochs=BUDGET, missing_counter=no_missing_targets, **stage_c["pres"])
    with pytest.raises(wa.WyRotationAssessmentError, match="round E"):
        wa.score_cycle_assessment(output_dir=out, eligibility_csv=table, **kw)
    aside = tmp_path / "scores.failed_attempt01"
    assert not out.exists() and not (tmp_path / "scores.staging").exists()
    assert (aside / wa.ASSESS_FACTS_NAME).is_file() and not (aside / wa.ASSESS_SCORES_NAME).exists()
    s = wa.score_cycle_assessment(output_dir=out, eligibility_csv=stage_c["table"], **kw)
    assert (out / wa.ASSESS_SCORES_NAME).is_file() and not (tmp_path / "scores.staging").exists()
    assert aside.is_dir()  # the refused attempt is kept
    assert (out / wa.ASSESS_SCORES_NAME).read_bytes() == (stage_c["scores_dir"] / wa.ASSESS_SCORES_NAME).read_bytes()
    assert s["roles"] == stage_c["summary"]["roles"]
    with pytest.raises(sc.WyRotationScoringError):  # a table row for another year is not this year's
        wa.score_cycle_assessment(output_dir=tmp_path / "s2",
                                  eligibility_csv=assessment_table(tmp_path / "elig22", water_year=2022), **kw)
    assert not (tmp_path / "s2").exists() and (tmp_path / "s2.failed_attempt01").is_dir()


def test_a_leftover_staging_folder_is_set_aside(stage_ab, stage_c, tmp_path):
    """A killed job leaves ``scores.staging``; the next attempt moves it to the next free
    ``failed_attemptNN`` and scores cleanly."""
    (tmp_path / "scores.failed_attempt01").mkdir()
    left = tmp_path / "scores.staging"
    left.mkdir()
    (left / "partial.json").write_text("{}", encoding="utf-8")
    wa.score_cycle_assessment(cycle=1, inputs_dir=stage_c["inputs"], run_config_dirs=stage_ab["run_dirs"],
                              population=F.POP, output_dir=tmp_path / "scores", eligibility_csv=stage_c["table"],
                              budget_epochs=BUDGET, missing_counter=no_missing_targets, **stage_c["pres"])
    assert (tmp_path / "scores.failed_attempt02" / "partial.json").is_file()
    assert (tmp_path / "scores" / wa.ASSESS_SCORES_NAME).is_file() and not left.exists()
    assert not (tmp_path / "scores" / "partial.json").exists()


def test_an_unexplained_missing_basin_is_refused(stage_ab, stage_c, tmp_path):
    with pytest.raises(wa.WyRotationAssessmentError, match="G1"):
        wa.score_cycle_assessment(cycle=1, inputs_dir=stage_c["inputs"], run_config_dirs=stage_ab["run_dirs"],
                                  population=F.POP, output_dir=tmp_path / "s", eligibility_csv=stage_c["table"],
                                  budget_epochs=BUDGET, missing_counter=lambda d, basins, **_: {b: 7 for b in basins},
                                  **stage_c["pres"])
    assert not (tmp_path / "s").exists() and not (tmp_path / "s.staging").exists()


def test_scoring_refuses_a_stray_unpicked_test_epoch(stage_ab, stage_c, tmp_path):
    picked = stage_c["picked"]
    run_id, epochs = next(iter(picked["evaluations"].items()))
    d = _nh_run_dir(stage_ab["run_dirs"][run_id])
    stray = d / "test" / f"model_epoch{next(e for e in F.EPOCHS if e not in epochs):03d}"
    stray.mkdir()
    try:
        with pytest.raises(wa.WyRotationAssessmentError, match="un-picked"):
            wa.score_cycle_assessment(cycle=1, inputs_dir=stage_c["inputs"], run_config_dirs=stage_ab["run_dirs"],
                                      population=F.POP, output_dir=tmp_path / "s", eligibility_csv=stage_c["table"],
                                      budget_epochs=BUDGET, missing_counter=no_missing_targets, **stage_c["pres"])
    finally:
        stray.rmdir()


def test_the_explained_missing_count_reads_only_the_assessment_year(stage_ab, tmp_path):
    """The default G1 counter: issue times t of the test period with t + lead
    inside it and a finite target, through the committed sealed reader."""
    _, d = _fresh_run(stage_ab, tmp_path)
    data_dir = Path(_config(d)["data_dir"])
    sealing = nre.read_run_rotation_sealing(d)
    ts = tmp_path / "pkg" / "time_series"
    ts.mkdir(parents=True)
    dates = pd.date_range("2020-09-20 00:00", "2020-10-20 23:00", freq="h")  # straddles the test start
    finite = np.ones(len(dates))
    for basin, values in (("01010101", finite), ("02020202", np.full(len(dates), np.nan))):
        xr.Dataset({F.TARGET: (("date",), values)}, coords={"date": dates}).to_netcdf(ts / f"{basin}.nc")
    config = _config(d)
    _write_config(d, dict(config, data_dir=(tmp_path / "pkg").as_posix()))
    counts = wa.count_admissible_assessment_targets(d, ["02020202", "01010101"], sealing=sealing, target=F.TARGET)
    want = len(pd.date_range("2020-10-14 00:00", "2020-10-20 23:00", freq="h"))  # nothing before 14 Oct 2020
    assert counts == {"01010101": want, "02020202": 0}
    with pytest.raises(wa.WyRotationAssessmentError, match="no NetCDF"):
        wa.count_admissible_assessment_targets(d, ["03030303"], sealing=sealing, target=F.TARGET)
    _write_config(d, dict(config, data_dir=data_dir.as_posix()))


def test_default_reconciliation_is_unchanged(stage_ab, tmp_path):
    out = tmp_path / "cycle1"
    out.mkdir()
    shutil.copy2(stage_ab["out"] / sc.FACTS_NAME, out / sc.FACTS_NAME)
    rec = sc.reconcile_eligibility(cycle_output_dir=out, eligibility_csv=stage_ab["checkpoint_table"])
    assert "water_year_role" not in rec and "facts_file" not in rec
    assert (out / sc.RECONCILIATION_NAME).read_bytes() == (stage_ab["out"] / sc.RECONCILIATION_NAME).read_bytes()
    with pytest.raises(sc.WyRotationScoringError, match="not the assessment period"):
        sc.reconcile_eligibility(cycle_output_dir=out, eligibility_csv=stage_ab["checkpoint_table"],
                                 output_name="x.json", water_year_role="assessment")
    with pytest.raises(sc.WyRotationScoringError, match="unknown water_year_role"):
        sc.reconcile_eligibility(cycle_output_dir=out, eligibility_csv=stage_ab["checkpoint_table"],
                                 output_name="y.json", water_year_role="test")


# --------------------------------------------------------------------------- the Moriah driver script

def _driver():
    path = Path(__file__).resolve().parents[1] / "scripts" / "wy_rotation_assessment_cycle.py"
    spec = importlib.util.spec_from_file_location("_wyrot_assessment_driver", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_driver_preflight_and_full_run(stage_ab, stage_c, tmp_path, monkeypatch, capsys):
    drv = _driver()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": [{"cycle": 1, "config_dir": str(d)} for d in stage_ab["dirs"].values()]
                                    + [{"cycle": 2, "config_dir": str(tmp_path / "elsewhere")}]}), encoding="utf-8")
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"runs": []}), encoding="utf-8")
    assert drv.run_config_dirs([manifest, empty], 1, tmp_path) == stage_ab["run_dirs"]
    with pytest.raises(SystemExit, match="twice"):
        drv.run_config_dirs([manifest, manifest], 1, tmp_path)
    monkeypatch.setattr(drv, "verify_basin_population", lambda contract, root: list(F.POP))
    monkeypatch.setattr(wa, "_default_assessment_tester_factory", FakeTester)
    out_root = tmp_path / "out"
    argv = ["--cycle", "1", "--contract", str(stage_ab["contract"]), "--base-manifest", str(manifest),
            "--magw-manifest", str(empty), "--base-scores", str(stage_ab["out"].parent),
            "--magw-scores", str(stage_ab["out"].parent), "--eligibility-csv", str(stage_c["table"]),
            "--out-root", str(out_root), "--budget-epochs", str(BUDGET)]
    # the default counter reads the explained-missing basin's package file: give it one with no WY2021 data
    pkg = Path(_config(_nh_run_dir(stage_ab["dirs"][0.0]))["data_dir"]) / "time_series" / f"{F.MISSING}.nc"
    assert not pkg.exists()
    xr.Dataset({F.TARGET: (("date",), np.ones(48))},
               coords={"date": pd.date_range("2022-12-01", periods=48, freq="h")}).to_netcdf(pkg)
    request_cleanup = pkg
    try:
        _driver_runs(drv, argv, out_root, stage_c, capsys, tmp_path)
    finally:
        request_cleanup.unlink()


def _driver_runs(drv, argv, out_root, stage_c, capsys, tmp_path):
    FakeTester.calls = []
    assert drv.main(argv + ["--preflight"]) == 0
    assert "PREFLIGHT_OK" in capsys.readouterr().out and not (out_root / "cycle1" / "scores").exists()
    assert drv.main(argv) == 0
    log = capsys.readouterr().out
    assert FakeTester.calls == []  # the picked pickles exist: every evaluation is skipped, none redone
    s = json.loads((out_root / "cycle1" / "scores" / wa.ASSESS_SCORES_NAME).read_text(encoding="utf-8"))
    for role, info in s["roles"].items():  # the default (package) missing counter agrees with the fixture's
        assert info["statistics"] == stage_c["summary"]["roles"][role]["statistics"]
    assert "SCORED cycle=1" in log and "nse=" not in log and "median" not in log
    assert f"sha256={wa.PRESENTATION_LIST_V001_SHA256}" in log  # the tracked list is the default
    assert s["presentation_list"]["sha256"] == wa.PRESENTATION_LIST_V001_SHA256
    with pytest.raises(SystemExit, match="scored once"):
        drv.main(argv)
    base = argv[:-4] + ["--budget-epochs", str(BUDGET)]
    with pytest.raises(SystemExit, match="is not the pinned"):
        drv.main(base + ["--out-root", str(tmp_path / "o2"), "--presentation-sha256", "0" * 64])
    with pytest.raises(SystemExit, match="not found"):
        drv.main(base + ["--out-root", str(tmp_path / "o2"), "--presentation-list", str(tmp_path / "none.md")])
    assert not (tmp_path / "o2").exists()  # refused before the inputs are assembled


def test_driver_derives_the_picked_epochs_from_the_pick_roles(stage_ab, stage_c, tmp_path, monkeypatch):
    """Review N1: an evaluation list that is not the roles' (run, epoch) set is refused before NH runs."""
    drv = _driver()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"runs": [{"cycle": 1, "config_dir": str(d)} for d in stage_ab["dirs"].values()]}),
                        encoding="utf-8")
    real = wa.picked_checkpoints

    def widened(**kw):
        picked = real(**kw)
        run_id, epochs = next(iter(picked["evaluations"].items()))
        extra = next(e for e in F.EPOCHS if e not in epochs)
        picked["evaluations"][run_id] = sorted([*epochs, extra])
        return picked

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"runs": []}), encoding="utf-8")
    monkeypatch.setattr(wa, "picked_checkpoints", widened)
    monkeypatch.setattr(drv, "verify_basin_population", lambda contract, root: list(F.POP))
    monkeypatch.setattr(wa, "_default_assessment_tester_factory", FakeTester)
    FakeTester.calls = []
    argv = ["--cycle", "1", "--contract", str(stage_ab["contract"]), "--base-manifest", str(manifest),
            "--magw-manifest", str(empty), "--base-scores", str(stage_ab["out"].parent),
            "--magw-scores", str(stage_ab["out"].parent), "--eligibility-csv", str(stage_c["table"]),
            "--out-root", str(tmp_path / "out"), "--budget-epochs", str(BUDGET)]
    with pytest.raises(SystemExit, match="not the picked epochs"):
        drv.main(argv)
    assert FakeTester.calls == [] and not (tmp_path / "out" / "cycle1" / "scores").exists()


# --------------------------------------------------------------------------- comparison on hand-made scores

N_BASINS = 24
BASINS = [f"{i:08d}" for i in range(1, N_BASINS + 1)]
# the campaign population is larger than the scored basins: the bootstrap resamples all of it (spec §4c)
POPULATION = sorted(BASINS + [f"9{i:07d}" for i in range(1, 7)])


def _rows(cycle, rng, shift=None):
    awy = wa.assessment_wy(cycle)
    rows = []
    for i, b in enumerate(BASINS):
        r = {"basin_id": b, "water_year": awy, "cycle": cycle, "flood_eligible": i % 6 != 0,
             "obs_var_mm_h": float(rng.uniform(0.01, 1.0))}
        for m in wa.METRICS:
            r[m] = float(rng.normal())
        rows.append(r)
    return rows


def _arm(base_rows, d_by_basin, metric="q98_nrmse"):
    out = []
    for r in base_rows:
        a = dict(r)
        a[metric] = r[metric] + d_by_basin[r["basin_id"]]
        out.append(a)
    return out


def fake_cycle(folder: Path, cycle, roles_rows, presentation=None, population=None) -> Path:
    population = POPULATION if population is None else population
    roles = {}
    for role, rows in roles_rows.items():
        name = f"rows/{role}.json"
        sha = sc._write_new(folder / name, {"rows": rows})
        roles[role] = {"run_id": f"run-{role}", "epoch": 1, "lambda": 0.0,
                       "per_basin": {"file": name, "sha256": sha}, "statistics": wa.role_statistics(rows)}
    awy = wa.assessment_wy(cycle)
    s = {"schema": "flashnh_wy_rotation_assessment_scores", "spec_sha256": sc.SPEC_SHA256, "period": "test",
         "cycle": cycle, "water_year": awy, "s_year": awy in wa.S_YEARS, "presentation_list": presentation,
         "n_population": len(population), "population_sha256": wa.population_sha256(population),
         "population_basin_ids": sorted(population), "gates": {"G1_missing_explained": [], "G3_area_excluded": []},
         "flood_n_eligible": 20, "flood_eligible_fraction": 20 / N_BASINS, "flood_low_eligibility_flag": False,
         "ineligible_reason_counts": {}, "roles": roles}
    sc._write_new(folder / wa.ASSESS_SCORES_NAME, s)
    return folder / wa.ASSESS_SCORES_NAME


@pytest.fixture(scope="module")
def five_cycles(tmp_path_factory):
    root = tmp_path_factory.mktemp("compare")
    rng = np.random.default_rng(7)
    paths, c1_d = [], {}
    for cycle in range(1, 6):
        base = _rows(cycle, rng)
        d = {b: float(rng.normal(-0.05 * cycle, 0.1)) for b in BASINS}
        c1_d[cycle] = d
        rr = {"base_nse": base, "base_flood": base, "magw_nse": base, "magw_flood": _arm(base, d)}
        for lam in sc.LAMBDA_GRID:
            for rule in sc.PICK_RULES:
                rr[wa.lambda_role(lam, rule)] = base
        # one undefined arm value: dropped before resampling
        rr["magw_flood"][1] = dict(rr["magw_flood"][1], q98_nrmse=None)
        paths.append(fake_cycle(root / f"cycle{cycle}", cycle, rr))
    return {"root": root, "paths": paths, "c1_d": c1_d}


def _independent_bootstrap(basins, d, population):
    """Spec §4c, written from its text: "resample the 2,307 basins with replacement, keeping all 5 years of
    each basin together; 2,000 resamples, numpy default_rng(20261115); percentile interval (2.5th, 97.5th)
    of the resampled pooled median paired difference; [undefined/ineligible basin-years] are dropped in pairs,
    before resampling; a resampled basin with no remaining basin-years contributes nothing" (erratum
    2026-11-17: still all 2,307 basins). The basins are drawn by index into the sorted population."""
    pop = sorted(population)
    years = {b: [] for b in pop}
    for b, x in zip(basins, d):
        years[b].append(x)
    rng = np.random.default_rng(20261115)
    medians = []
    for _ in range(2000):
        resampled = []
        for i in rng.integers(0, len(pop), len(pop)):
            resampled.extend(years[pop[i]])  # nothing for a basin without basin-years
        if resampled:
            medians.append(np.median(resampled))
    return [float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))], 2000 - len(medians)


def test_c1_headline_matches_an_independent_computation(five_cycles, tmp_path):
    rec = wa.compare_assessment(five_cycles["paths"], tmp_path / "cmp")
    pairs = [(b, c, d) for c, dd in five_cycles["c1_d"].items() for i, (b, d) in enumerate(dd.items())
             if i % 6 != 0 and i != 1]
    d = np.array([p[2] for p in pairs])
    h = rec["headline_C1"]["q98_nrmse"]
    assert h["n_pairs"] == len(pairs)
    assert h["pooled_median"] == pytest.approx(float(np.median(d)), abs=1e-15)
    per = {c: float(np.median([p[2] for p in pairs if p[1] == c])) for c in range(1, 6)}
    assert {int(c): v["median"] for c, v in h["per_cycle"].items()} == pytest.approx(per, abs=1e-15)
    assert h["per_cycle_median_min"] == pytest.approx(min(per.values()))
    assert h["per_cycle_median_max"] == pytest.approx(max(per.values()))
    pooled = float(np.median(d))
    assert h["k5_sign_agrees_with_pooled_median"] == sum(np.sign(v) == np.sign(pooled) for v in per.values())
    assert h["n_cycles_median_on_better_side"] == sum(v < 0 for v in per.values())
    assert h["n_cycles"] == 5
    assert h["fraction_improved"] == pytest.approx(float((d < 0).mean()))
    interval, n_empty = _independent_bootstrap([p[0] for p in pairs], d, POPULATION)
    assert h["bootstrap_ci"] == pytest.approx(interval, abs=1e-15)
    boot = rec["comparisons"]["C1"]["metrics"]["q98_nrmse"]["variants"]["all"]["bootstrap"]
    assert boot == {"interval": h["bootstrap_ci"], "n_resamples": 2000, "n_empty": n_empty,
                    "n_population_basins": len(POPULATION)}
    # resampling only the paired basins (the first build) gives a different interval: the population matters
    paired_only, _ = _independent_bootstrap([p[0] for p in pairs], d, sorted({p[0] for p in pairs}))
    assert h["bootstrap_ci"] != pytest.approx(paired_only, abs=1e-12)
    assert rec["population"] == {"n_basins": len(POPULATION), "sha256": wa.population_sha256(POPULATION)}
    # review S2: the headline also carries the below-Q98 bias guard with its interval
    assert set(rec["headline_C1"]) == {"q98_nrmse", "nse", "pbias_below_q98"}
    g = rec["headline_C1"]["pbias_below_q98"]
    assert g["n_pairs"] > 0 and len(g["bootstrap_ci"]) == 2
    c1 = rec["comparisons"]["C1"]["metrics"]["q98_nrmse"]
    assert c1["dropped_pairs"] == {"not_in_both": 0, "flood_ineligible": 5 * 4, "undefined": 5}
    assert c1["variants"]["s_years"]["n_pairs"] == sum(1 for p in pairs if p[1] <= 3)
    # the other metrics of C1 are unchanged rows: d = 0 everywhere
    assert rec["comparisons"]["C1"]["metrics"]["nse"]["variants"]["all"]["pooled_median"] == 0.0


def test_k5_and_the_better_side_count_are_different_counts():
    """Spec §4c k/5 counts cycles whose median has the pooled median's sign; the second count is cycles on
    the better side of 0. For a higher-is-better metric with mostly negative medians they differ."""
    direction = wa.METRICS["nse"][0]
    meds = {1: -0.1, 2: -0.2, 3: -0.1, 4: -0.3, 5: 0.4}
    pairs = [(f"{c}{i:07d}", 2020 + c, c, m + off, 1.0) for c, m in meds.items() for i, off in
             enumerate((-0.01, 0.0, 0.01))]
    population = sorted({p[0] for p in pairs})
    s = wa._summarise(pairs, direction, [1, 2, 3, 4, 5], population)
    assert s["pooled_median"] < 0
    assert s["k5_sign_agrees_with_pooled_median"] == 4
    assert s["n_cycles_median_on_better_side"] == 1
    empty = wa._summarise([], direction, [1, 2, 3, 4, 5], population)
    assert empty["k5_sign_agrees_with_pooled_median"] is None and empty["bootstrap"] is None


def test_bootstrap_counts_resamples_without_basin_years_and_refuses_outsiders():
    population = [f"{i:08d}" for i in range(1000)]
    b = wa.bootstrap_median_ci(["00000007", "00000007"], np.array([1.0, 3.0]), population=population, n_boot=300)
    # P(a draw of 1,000 basins misses basin 7) = (1 - 1/1000)^1000, about 0.37
    assert 60 < b["n_empty"] < 180 and b["n_resamples"] == 300 and b["n_population_basins"] == 1000
    assert b["interval"] == [pytest.approx(1.0), pytest.approx(3.0)] or 1.0 <= b["interval"][0] <= b["interval"][1] <= 3.0
    with pytest.raises(wa.WyRotationAssessmentError, match="outside the population"):
        wa.bootstrap_median_ci(["x"], np.array([1.0]), population=["y"])
    assert wa.bootstrap_median_ci([], np.array([]), population=["y"]) is None


def test_s_variance_variant_drops_the_lowest_decile_per_year(five_cycles, tmp_path):
    rec = wa.compare_assessment(five_cycles["paths"], tmp_path / "cmp")
    n = 0
    for p in five_cycles["paths"]:
        rows = json.loads((p.parent / "rows" / "base_nse.json").read_text(encoding="utf-8"))["rows"]
        t = np.percentile([r["obs_var_mm_h"] for r in rows], 10)
        assert rec["s_variance_thresholds_mm2_per_h2"][str(rows[0]["water_year"])] == pytest.approx(t)
        n += sum(1 for r in rows if r["obs_var_mm_h"] >= t)
    assert rec["comparisons"]["C2"]["metrics"]["nse"]["variants"]["s_variance"]["n_pairs"] == n


def test_comparison_is_deterministic_and_carries_no_verdict(five_cycles, tmp_path):
    wa.compare_assessment(five_cycles["paths"], tmp_path / "a")
    wa.compare_assessment(five_cycles["paths"], tmp_path / "b")
    a = json.loads((tmp_path / "a" / wa.COMPARISON_JSON).read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "b" / wa.COMPARISON_JSON).read_text(encoding="utf-8"))
    assert a["comparisons"] == b["comparisons"] and a["hydrograph_selection"] == b["hydrograph_selection"]
    assert not any("verdict" in str(k).lower() for k in _keys(a))
    assert set(a["comparisons"]) == {"C1", "C2", "C3", *(f"C4_l{lam:g}_{r}" for lam in sc.LAMBDA_GRID
                                                         for r in sc.PICK_RULES)}
    assert [h["percentile"] for h in a["hydrograph_selection"]["basins"]] == [10, 50, 90]
    assert a["hydrograph_selection"]["plotting_built"] is False
    assert a["reference_scales"]["delta_nse"] == -0.02
    md = (tmp_path / "a" / wa.COMPARISON_MD).read_text(encoding="utf-8")
    assert "Headline: C1" in md and "λ trade-off" in md
    with pytest.raises(sc.WyRotationScoringError, match="different content"):
        wa.compare_assessment(five_cycles["paths"][::-1], tmp_path / "a")


def test_compare_cli_matches_the_module_and_refuses_partial(five_cycles, tmp_path, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts" / "wy_rotation_assessment_compare.py"
    spec = importlib.util.spec_from_file_location("_wyrot_assessment_compare", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    paths = [str(p) for p in five_cycles["paths"]]
    assert cli.main(["--scores", *paths, "--out", str(tmp_path / "cli")]) == 0
    wa.compare_assessment(five_cycles["paths"], tmp_path / "mod")
    a = json.loads((tmp_path / "cli" / wa.COMPARISON_JSON).read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "mod" / wa.COMPARISON_JSON).read_text(encoding="utf-8"))
    assert a["comparisons"] == b["comparisons"]
    assert "median" not in capsys.readouterr().out
    with pytest.raises(wa.WyRotationAssessmentError, match="needs all"):
        cli.main(["--scores", *paths[:4], "--out", str(tmp_path / "part")])
    with pytest.raises(SystemExit, match="missing"):
        cli.main(["--scores", *paths[:4], str(tmp_path / "nope.json"), "--out", str(tmp_path / "x")])


def test_abs_metrics_compare_absolute_values(tmp_path):
    rng = np.random.default_rng(3)
    paths = []
    for cycle in range(1, 6):
        base = _rows(cycle, rng)
        arm = [dict(r, pbias=-r["pbias"] + 1.0 if r["pbias"] < 0 else -r["pbias"]) for r in base]
        rr = {"base_nse": base, "base_flood": base, "magw_nse": arm, "magw_flood": base}
        rr.update({wa.lambda_role(lam, rule): base for lam in sc.LAMBDA_GRID for rule in sc.PICK_RULES})
        paths.append(fake_cycle(tmp_path / f"c{cycle}", cycle, rr))
    rec = wa.compare_assessment(paths, tmp_path / "cmp")
    v = rec["comparisons"]["C2"]["metrics"]["pbias"]
    assert v["difference"] == "|arm| - |base|"
    # |arm| - |base| is +1 for negative base pbias and 0 otherwise
    assert v["variants"]["all"]["fraction_improved"] == 0.0
    n_neg = sum(1 for p in paths for r in json.loads((p.parent / "rows" / "base_nse.json").read_text(
        encoding="utf-8"))["rows"] if r["pbias"] < 0)
    want = np.median([1.0] * n_neg + [0.0] * (5 * N_BASINS - n_neg))
    assert v["variants"]["all"]["pooled_median"] == pytest.approx(float(want))


def test_comparison_refusals(five_cycles, tmp_path):
    with pytest.raises(wa.WyRotationAssessmentError, match="needs all 5 cycles"):
        wa.compare_assessment(five_cycles["paths"][:4], tmp_path / "a")
    part = wa.compare_assessment(five_cycles["paths"][:2], tmp_path / "b", require_all_cycles=False)
    assert part["cycles"] == [1, 2]
    with pytest.raises(wa.WyRotationAssessmentError, match="two score files"):
        wa.compare_assessment([five_cycles["paths"][0]] * 2, tmp_path / "c", require_all_cycles=False)
    bad = _copy_tree(five_cycles["paths"][0].parent, tmp_path / "bad")
    rows = bad / "rows" / "magw_flood.json"
    rows.write_bytes(rows.read_bytes().replace(b"\n", b"\r\n", 1))
    with pytest.raises(wa.WyRotationAssessmentError, match="sha256 differs"):
        wa.compare_assessment([bad / wa.ASSESS_SCORES_NAME], tmp_path / "d", require_all_cycles=False)
    other = tmp_path / "other"
    rng = np.random.default_rng(1)
    base = _rows(2, rng)
    rr = {r: base for r in [*wa.BASE_ROLES, *(wa.lambda_role(lam, rule) for lam in sc.LAMBDA_GRID
                                              for rule in sc.PICK_RULES)]}
    p2 = fake_cycle(other, 2, rr, presentation={"path": "x", "sha256": "0" * 64})
    with pytest.raises(wa.WyRotationAssessmentError, match="different presentation lists"):
        wa.compare_assessment([five_cycles["paths"][0], p2], tmp_path / "e", require_all_cycles=False)
    p3 = fake_cycle(tmp_path / "other3", 2, rr, population=BASINS)
    with pytest.raises(wa.WyRotationAssessmentError, match="different basin populations"):
        wa.compare_assessment([five_cycles["paths"][0], p3], tmp_path / "f", require_all_cycles=False)
    p4 = fake_cycle(tmp_path / "other4", 2, rr)
    s4 = json.loads(p4.read_text(encoding="utf-8"))
    s4["population_basin_ids"] = s4["population_basin_ids"][:-1] + ["99999999"]
    p4.write_text(json.dumps(s4), encoding="utf-8")
    with pytest.raises(wa.WyRotationAssessmentError, match="does not match its sha256"):
        wa.compare_assessment([p4], tmp_path / "g", require_all_cycles=False)
