"""Step-runner of one sealed-scope opening (W5): claim, cycle, finalise, the
event-score seam, the CLI and the listing-only readiness check (W7).

Synthetic data only. The claim runs end to end in a tiny temporary git project
(the ``Opening`` harness of ``test_wy2026_opening``: real scope contracts, a
synthetic checkpoint manifest whose run folders are synthetic stand-ins). NH
evaluation is a fake tester; no WY2026 or held-out value exists or is read.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import sealed_opening_hour_scores as hs
from src.baseline import sealed_opening_runner as runner
from src.baseline import sealed_scope_opening as sealed
from src.baseline import wy2026_opening as w
from src.baseline import wy_rotation_assessment as wa
from src.baseline.nh_seed_evaluation import period_results_path

TESTS = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS.parent
for p in (TESTS, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from test_wy2026_opening import Opening, _make_source_run, make_inputs  # noqa: E402

import sealed_opening_readiness as readiness  # noqa: E402
import sealed_opening_run as cli  # noqa: E402

COMMITTED_MANIFEST = PROJECT_ROOT / "config" / "wy2026_opening_v001" / "checkpoint_manifest.json"
WY, HO = w.SCOPE_ID, w.HOLDOUT_SCOPE_ID
STAGE = "stage1"


# ----------------------------------------------------------------------------- harness

class Claimed(Opening):
    """The ``Opening`` project with a manifest whose 20 runs have synthetic
    source folders under the test's temporary folder (short names)."""

    def __init__(self, tmp_path, tmp_path_factory, monkeypatch):
        super().__init__(tmp_path, tmp_path_factory, monkeypatch)
        inputs_root, recheck_root = make_inputs(tmp_path / "inp")
        for i, p in enumerate(sorted(recheck_root.glob("cycle*.json"))):
            rec = json.loads(p.read_text())
            for j, (rid, r) in enumerate(sorted(rec["runs"].items())):
                r["nh_run_dir"] = (tmp_path / "s" / f"{i}{j}").as_posix()
            p.write_text(json.dumps(rec))
        self.manifest = w.build_checkpoint_manifest(inputs_root, recheck_root)
        self.runs = w.runs_from_manifest(self.manifest)
        for run in self.runs:
            _make_source_run(run, self.contract, basins=self.dev_list, weights=run["family"] == "magw")
        self.population = w._basin_list(PROJECT_ROOT / self.contract["basin_population"]["path"])
        self.threshold_table = tmp_path / "thresholds.csv"
        self.threshold_table.write_text("STAID,q\n" + "".join(f"{b},1\n" for b in self.population[:3]))
        # A synthetic WY2026 package: one tiny stand-in file per development
        # basin (bytes only, never read as data) and its package manifest.
        ts = self.v003 / "time_series"
        ts.mkdir()
        entries = []
        for b in self.population:
            data = f"synthetic {b}".encode()
            (ts / f"{b}.nc").write_bytes(data)
            entries.append({"basin_id": b, "relative_path": f"time_series/{b}.nc",
                            "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)})
        mpath = self.v003 / runner.PACKAGE_MANIFEST_REL
        mpath.parent.mkdir()
        mpath.write_text(json.dumps({"per_basin_time_series": entries}), encoding="utf-8")
        self.packages = {"wy2026_package": hashlib.sha256(mpath.read_bytes()).hexdigest()}
        self.package_dirs = {"wy2026_package": str(self.v003)}

    def approval(self, sid, **override):
        override.setdefault("manifest_sha256", self.manifest["checksum_sha256"])
        return super().approval(sid, **override)

    def step_claim(self, **kw):
        args = dict(stage_id=STAGE, scope_id=WY, approval_path=self.approval(WY), manifest=self.manifest,
                    scoring_procedure=self.procedure,
                    packages={n: {"dir": self.package_dirs[n], "sha256": s} for n, s in self.packages.items()},
                    slot_packages={"dev_wy2026": "wy2026_package"}, threshold_table=self.threshold_table,
                    job_id="1", project_root=PROJECT_ROOT)
        args.update(kw)
        return runner.step_claim(**args)

    def run_dir(self, run, slot="dev_wy2026"):
        return sealed.scope_staging_dir(STAGE, WY) / w.SLOT_DIRS[slot] / "runs" / w.run_folder_name(run)


@pytest.fixture
def C(tmp_path, tmp_path_factory, monkeypatch):
    return Claimed(tmp_path, tmp_path_factory, monkeypatch)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A bare project folder (no claim) for the scope-state refusals."""
    monkeypatch.setattr(sealed, "_PROJECT_ROOT", tmp_path)
    return tmp_path


# ----------------------------------------------------------------------------- scope facts

def test_scope_slots_and_threshold_source():
    assert runner.scope_slots(WY) == ["dev_wy2026"]
    assert runner.scope_slots(HO) == ["holdout_rotation_year", "holdout_wy2026"]
    with pytest.raises(runner.SealedOpeningRunnerError, match="no evaluation slot"):
        runner.scope_slots("california")
    assert runner.threshold_source(WY) == "frozen_table"
    with pytest.raises(runner.SealedOpeningRunnerError, match="not built"):
        runner.threshold_source(HO)


@pytest.mark.parametrize("marker,match", [(sealed.FINAL_NAME, "finalised"), (sealed.RESCORE_NAME, "re-score")])
def test_point_a_refuses_finalised_or_rescore_pending(proj, marker, match):
    root = sealed.scope_root(STAGE, WY)
    root.mkdir(parents=True)
    runner.check_no_rescore_path_needed(STAGE, WY)
    target = root / marker
    target.mkdir() if marker == sealed.FINAL_NAME else target.write_text("{}")
    with pytest.raises(runner.SealedOpeningRunnerError, match=match):
        runner.check_no_rescore_path_needed(STAGE, WY)


def test_event_score_seam_refuses_in_every_state(proj):
    root = sealed.scope_root(STAGE, WY)
    root.mkdir(parents=True)
    with pytest.raises(runner.SealedOpeningRunnerError, match="not finalised"):
        runner.run_event_scores_step(stage_id=STAGE, scope_id=WY)
    (root / sealed.FINAL_NAME).mkdir()
    with pytest.raises(runner.SealedOpeningRunnerError, match="not built"):
        runner.run_event_scores_step(stage_id=STAGE, scope_id=WY)
    (root / sealed.RESCORE_NAME).write_text("{}")
    with pytest.raises(runner.SealedOpeningRunnerError, match="re-score marker"):
        runner.run_event_scores_step(stage_id=STAGE, scope_id=WY)


def test_cli_event_scores_refuses_with_exit_2(proj, capsys):
    assert cli.main(["event-scores", "--stage-id", STAGE, "--scope", WY]) == 2
    assert capsys.readouterr().out.startswith("REFUSE:")


# ----------------------------------------------------------------------------- manifest facts

def test_cycle_roles_and_order_on_the_committed_manifest():
    m = runner.load_manifest(COMMITTED_MANIFEST)
    for cycle in runner.CYCLES:
        roles = hs.cycle_roles(m, cycle)
        assert len(roles) == 10
        order = hs.evaluation_order(roles)
        assert order[0] == (roles["base_nse"]["run_id"], roles["base_nse"]["epoch"])
        assert len(order) == len(set(order)) == sum(1 for e in m["evaluations"] if e["cycle"] == cycle)
        runs = [r for r in w.runs_from_manifest(m) if r["cycle"] == cycle]
        for r in runs:  # the check step_cycle makes: each run's listed epochs are its roles' epochs
            assert sorted({v["epoch"] for v in roles.values() if v["run_id"] == r["run_id"]}) == r["epochs"]


def test_cycle_roles_refuses_a_missing_role():
    m = json.loads(COMMITTED_MANIFEST.read_text(encoding="utf-8"))
    m["evaluations"] = [e for e in m["evaluations"] if not (e["cycle"] == 1 and "base_nse" in e["roles"])]
    with pytest.raises(hs.SealedOpeningHourScoresError, match="not the comparison's"):
        hs.cycle_roles(m, 1)


def test_slot_water_year():
    assert hs.slot_water_year("dev_wy2026", 3) == 2026
    assert hs.slot_water_year("holdout_wy2026", 1) == 2026
    assert [hs.slot_water_year("holdout_rotation_year", k) for k in runner.CYCLES] == [2021, 2022, 2023, 2024, 2025]
    with pytest.raises(hs.SealedOpeningHourScoresError):
        hs.slot_water_year("nope", 1)


# ----------------------------------------------------------------------------- step 1: claim

def test_claim_end_to_end_materialises_every_run(C):
    out = C.step_claim()
    assert out["receipt"]["scope_id"] == WY and out["ledger_line"]
    assert (sealed.scope_root(STAGE, WY) / sealed.THRESHOLDS_NAME).is_file()
    assert len(out["run_folders"]) == len(C.runs) == 20
    for run, rec in zip(C.runs, out["run_folders"]):
        assert rec["slot"] == "dev_wy2026" and rec["run_id"] == run["run_id"]
        d = C.run_dir(run)
        assert Path(rec["folder"]) == d
        cfg = yaml.safe_load((d / "config.yml").read_text())
        assert cfg["run_dir"] == d.as_posix() and cfg["flashnh_sealed_opening"] == "dev_wy2026"
    # every package file a slot reads, with its sha256 hashed before the claim (D16, choice 1)
    rec = json.loads((sealed.scope_root(STAGE, WY) / sealed.RECEIPT_NAME).read_text())
    assert rec["slot_packages"] == {"dev_wy2026": "wy2026_package"}
    pf = rec["package_files"]["wy2026_package"]
    assert pf["manifest_sha256"] == C.packages["wy2026_package"] and sorted(pf["files"]) == sorted(C.population)
    b = C.population[0]
    assert pf["files"][b] == {"relative_path": f"time_series/{b}.nc",
                              "sha256": hashlib.sha256((C.v003 / "time_series" / f"{b}.nc").read_bytes()).hexdigest()}
    with pytest.raises(sealed.SealedScopeOpeningError):  # claimed once
        C.step_claim(approval_path=C.approval(WY))


def test_claim_refuses_before_claiming(C):
    with pytest.raises(runner.SealedOpeningRunnerError, match="threshold table is required"):
        C.step_claim(threshold_table=None)
    with pytest.raises(runner.SealedOpeningRunnerError, match="slot packages"):
        C.step_claim(slot_packages={"dev_wy2026": "unknown"})
    with pytest.raises(runner.SealedOpeningRunnerError, match="slot packages"):
        C.step_claim(slot_packages={"holdout_wy2026": "wy2026_package"})
    with pytest.raises(runner.SealedOpeningRunnerError, match="not built"):
        C.step_claim(scope_id=HO)
    assert not sealed.scope_root(STAGE, WY).exists()


def _alter(C, b, data=b"edited"):
    (C.v003 / "time_series" / f"{b}.nc").write_bytes(data)


@pytest.mark.parametrize("case,match", [
    ("identity", "approval names"), ("unread", "no slot reads them"), ("edited", "sha256 differs"),
    ("missing", "no NetCDF"), ("unlisted", "not in the package manifest"), ("no_manifest", "no package manifest")])
def test_claim_refuses_package_files_before_claiming(C, case, match):
    b = C.population[5]
    kw = {}
    pk = {n: {"dir": C.package_dirs[n], "sha256": s} for n, s in C.packages.items()}
    if case == "identity":
        pk["wy2026_package"]["sha256"] = "d" * 64
    elif case == "unread":
        pk["v002"] = {"dir": C.package_dirs["wy2026_package"], "sha256": C.packages["wy2026_package"]}
    elif case == "edited":
        _alter(C, b)
    elif case == "missing":
        (C.v003 / "time_series" / f"{b}.nc").unlink()
    elif case == "unlisted":
        mpath = C.v003 / runner.PACKAGE_MANIFEST_REL
        m = json.loads(mpath.read_text())
        m["per_basin_time_series"] = [e for e in m["per_basin_time_series"] if e["basin_id"] != b]
        mpath.write_text(json.dumps(m))
        pk["wy2026_package"]["sha256"] = hashlib.sha256(mpath.read_bytes()).hexdigest()
    elif case == "no_manifest":
        (C.v003 / runner.PACKAGE_MANIFEST_REL).unlink()
    kw["packages"] = pk
    with pytest.raises(runner.SealedOpeningRunnerError, match=match):
        C.step_claim(**kw)
    assert not sealed.scope_root(STAGE, WY).exists()


def test_receipt_refuses_inconsistent_package_files(C):
    base = dict(stage_id=STAGE, scope_id=WY, approval_path=C.approval(WY), scope_contract=C.contract,
                manifest=C.manifest, scoring_procedure=C.procedure, packages=C.packages,
                package_dirs=C.package_dirs, job_id="1")
    sha = C.packages["wy2026_package"]
    good = {"relative_path": "time_series/x.nc", "sha256": "e" * 64}
    for files, slots, match in [
            ({"other": {"manifest_sha256": sha, "files": {"x": good}}}, None, "package files are given for"),
            ({"wy2026_package": {"manifest_sha256": "f" * 64, "files": {"x": good}}}, None, "file identities"),
            ({"wy2026_package": {"manifest_sha256": sha, "files": {"x": {"relative_path": "a"}}}}, None, "sha256"),
            (None, {"dev_wy2026": "other"}, "name a package not given")]:
        with pytest.raises(sealed.SealedScopeOpeningError, match=match):
            sealed.claim_scope_opening(**base, package_files=files, slot_packages=slots)
    assert not (sealed.scope_root(STAGE, WY) / sealed.RECEIPT_NAME).exists()


def test_event_score_inputs_name_the_package_files_in_the_receipt():
    m = json.loads(COMMITTED_MANIFEST.read_text())
    spec = w.event_score_inputs(m, stage_id=STAGE, slot="dev_wy2026")
    assert spec["package_files"]["receipt"] == spec["receipt"]
    assert "slot_packages" in spec["package_files"]["package"] and "dev_wy2026" in spec["package_files"]["package"]
    assert any("package_files" in item and "hour by hour" in item for item in spec["must_verify"])


# ----------------------------------------------------------------------------- step 2: the run-folder check

def _checked(C, run, **kw):
    contract = w.verify_opening_contract(w.build_opening_contract())
    args = dict(slot="dev_wy2026", stage_id=STAGE, run=run, contract=contract, project_root=PROJECT_ROOT)
    args.update(kw)
    return runner.check_run_folder_for_evaluation(C.run_dir(run), **args)


def _edit_config(d: Path, **changes) -> None:
    cfg = yaml.safe_load((d / "config.yml").read_text())
    cfg.update(changes)
    (d / "config.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def test_point_b_refuses_a_config_naming_another_run_dir(C):
    C.step_claim()
    run = C.runs[0]
    _edit_config(C.run_dir(run), run_dir=(C.tmp / "elsewhere").as_posix())
    with pytest.raises(runner.SealedOpeningRunnerError, match="not this folder"):
        _checked(C, run)


def test_run_folder_check_refusals(C):
    C.step_claim()
    run, other = C.runs[0], C.runs[1]
    (C.run_dir(other) / "config.yml").unlink()
    with pytest.raises(runner.SealedOpeningRunnerError, match="no config.yml"):
        _checked(C, other)
    with pytest.raises(runner.SealedOpeningRunnerError, match="folder manifest is for"):
        _checked(C, dict(run, run_id="someone_else"))
    with pytest.raises(runner.SealedOpeningRunnerError, match="folder manifest is for"):
        _checked(C, run, slot="holdout_wy2026")
    _edit_config(C.run_dir(run), test_end_date="29/09/2026")
    with pytest.raises(runner.SealedOpeningRunnerError, match="not the config the claim wrote"):
        _checked(C, run)


def test_run_folder_check_refuses_unlisted_epochs(C, monkeypatch):
    C.step_claim()
    run = C.runs[0]
    # past the config checks, the loader's own checks are stood in for (the copied receipt is synthetic)
    monkeypatch.setattr(nre, "check_opening_run_folder", lambda cfg, d: None)
    dates = w.slot_test_dates("dev_wy2026", run["cycle"], C.contract)
    fake = type("S", (), {"opening": {"x": 1}, "cycle": run["cycle"], "nh_dates": dates})()
    monkeypatch.setattr(nre, "read_run_rotation_sealing", lambda d, project_root=None: fake)
    cfg, sealing = _checked(C, run)
    assert sealing is fake and cfg["flashnh_sealed_opening_stage"] == STAGE
    (C.run_dir(run) / "test" / "model_epoch099").mkdir(parents=True)
    with pytest.raises(runner.SealedOpeningRunnerError, match=r"unlisted epoch\(s\) \[99\]"):
        _checked(C, run)
    wrong = type("S", (), {"opening": {"x": 1}, "cycle": run["cycle"] % 5 + 1, "nh_dates": dates})()
    monkeypatch.setattr(nre, "read_run_rotation_sealing", lambda d, project_root=None: wrong)
    with pytest.raises(runner.SealedOpeningRunnerError, match="not an opening-mode run folder"):
        _checked(C, run)


# ----------------------------------------------------------------------------- step 2: evaluation loop

class FakeTester:
    def __init__(self, run_dir, write=True):
        self.run_dir, self.write, self.calls = Path(run_dir), write, []

    def evaluate(self, *, epoch, save_results, metrics):
        assert save_results is True and metrics == []
        self.calls.append(epoch)
        if self.write:
            p = period_results_path(self.run_dir, runner.PERIOD, epoch)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(pickle.dumps({"b": {}}))


def test_evaluate_run_epochs_skips_redoes_and_checks_receipts(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(nre, "verify_run_sealing_receipts", lambda d, s, periods: seen.append(tuple(periods)))
    good = period_results_path(tmp_path, runner.PERIOD, 3)
    good.parent.mkdir(parents=True)
    good.write_bytes(pickle.dumps({"b": {}}))
    torn = period_results_path(tmp_path, runner.PERIOD, 5)
    torn.parent.mkdir(parents=True)
    torn.write_bytes(b"\x80\x04truncated")
    testers = []

    def factory(d):
        testers.append(FakeTester(d))
        return testers[-1]

    recs = runner.evaluate_run_epochs(tmp_path, [5, 3, 7], sealing=object(), tester_factory=factory)
    assert [r["epoch"] for r in recs] == [3, 5, 7]
    assert recs[0] == {"epoch": 3, "skipped_existing": True}
    assert "redone_existing" in recs[1] and "redone_existing" not in recs[2]
    assert len(testers) == 1 and testers[0].calls == [5, 7]
    assert seen == [("train", "test")]


def test_evaluate_run_epochs_refuses_when_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(nre, "verify_run_sealing_receipts", lambda *a: None)
    with pytest.raises(runner.SealedOpeningRunnerError, match="wrote no"):
        runner.evaluate_run_epochs(tmp_path, [1], sealing=object(), tester_factory=lambda d: FakeTester(d, False))


# ----------------------------------------------------------------------------- steps 2 and 3: launch refusals

def test_cycle_and_finalise_refuse_out_of_order(C):
    with pytest.raises(runner.SealedOpeningRunnerError, match="outside"):
        runner.step_cycle(stage_id=STAGE, scope_id=WY, cycle=6, manifest=C.manifest, scoring_procedure=C.procedure)
    with pytest.raises(sealed.SealedScopeOpeningError):  # not claimed
        runner.step_cycle(stage_id=STAGE, scope_id=WY, cycle=1, manifest=C.manifest, scoring_procedure=C.procedure)
    C.step_claim()
    other = dict(C.manifest, checksum_sha256="f" * 64)
    with pytest.raises(runner.SealedOpeningRunnerError, match="not the one the receipt names"):
        runner.step_cycle(stage_id=STAGE, scope_id=WY, cycle=1, manifest=other, scoring_procedure=C.procedure)
    with pytest.raises(runner.SealedOpeningRunnerError, match="cycle score files missing"):
        runner.step_finalise(stage_id=STAGE, scope_id=WY, manifest=C.manifest, scoring_procedure=C.procedure)
    scores = C.run_dir(C.runs[0]).parents[1] / hs.SCORES_DIR
    for k in runner.CYCLES:
        f = scores / f"c{k}" / hs.SUMMARY_TEMPLATE.format(cycle=k)
        f.parent.mkdir(parents=True)
        f.write_text("{}")
    (scores / f"c1{wa.STAGING_SUFFIX}").mkdir()
    with pytest.raises(runner.SealedOpeningRunnerError, match="unfinished score folders"):
        runner.step_finalise(stage_id=STAGE, scope_id=WY, manifest=C.manifest, scoring_procedure=C.procedure)


# ----------------------------------------------------------------------------- hour scores: small pieces

def _facts(basins, *, eligible, missing=(), area=()):
    rows = {b: {"n_admitted": 10, "n_flood": 2} for b in basins}
    n = len(set(eligible) - set(missing) - set(area))
    return {"basins": rows, "missing_explained": list(missing), "area_excluded": list(area),
            "eligible_basins": list(eligible), "n_eligible": n, "eligible_fraction": n / len(basins)}


def _row(b, eligible=True, flood=True):
    return {"STAID": b, "eligible": eligible, "flood_eligible": flood, "n_admitted": 10, "n_flood": 2}


def test_reconcile_agrees_and_tolerates_area_exclusions():
    basins = ["a", "b", "c"]
    rec = hs.reconcile_opening_eligibility([_row("a"), _row("b"), _row("c", flood=False)],
                                           _facts(basins, eligible=["a", "b"]))
    assert rec["published"]["basins_agree"] and rec["published"]["n_eligible"] == 2
    rec = hs.reconcile_opening_eligibility([_row("a"), _row("b"), _row("c")],
                                           _facts(basins, eligible=["a", "b"], area=["c"]))
    assert rec["published"]["basins_agree"] and rec["flood_eligible_table_only_area_excluded"] == ["c"]


def test_reconcile_flags_disagreement():
    basins = ["a", "b", "c"]
    rec = hs.reconcile_opening_eligibility([_row("a"), _row("b"), _row("c")], _facts(basins, eligible=["a", "b"]))
    assert not rec["published"]["basins_agree"] and rec["flood_eligible_table_only"] == ["c"]
    rows = [_row("a"), _row("b"), dict(_row("c", flood=False), n_flood=3)]
    rec = hs.reconcile_opening_eligibility(rows, _facts(basins, eligible=["a", "b"]))
    assert not rec["published"]["basins_agree"] and rec["count_mismatches"][0]["STAID"] == "c"
    with pytest.raises(hs.SealedOpeningHourScoresError, match="duplicate"):
        hs.reconcile_opening_eligibility([_row("a"), _row("a")], _facts(["a"], eligible=["a"]))


def test_variance_sidecar_keeps_each_cycle(monkeypatch):
    thr = {1: 0.1, 2: 0.1, 3: 0.2}
    monkeypatch.setattr(wa, "_load_assessment", lambda p: ({"cycle": int(p.name), "water_year": 2026},
                                                           {"base_nse": [int(p.name)]}))
    monkeypatch.setattr(wa, "_variance_thresholds", lambda d: {2026: thr[next(iter(d))]})
    rec = hs.variance_thresholds_by_cycle(["1", "2"])
    assert rec["identical_across_cycles_of_each_year"] and set(rec["per_cycle"]) == {"1", "2"}
    rec = hs.variance_thresholds_by_cycle(["1", "2", "3"])
    assert not rec["identical_across_cycles_of_each_year"]
    assert rec["per_cycle"]["3"] == {"water_year": 2026, "threshold_mm2_per_h2": 0.2}


# ----------------------------------------------------------------------------- readiness (W7)

def _nc(path: Path, start: str, n: int, *, dim="time", step="h"):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.array(np.arange(np.datetime64(start), np.datetime64(start) + n * np.timedelta64(1, step),
                           np.timedelta64(1, step)), dtype="datetime64[ns]")
    xr.Dataset({"x": ((dim,), np.zeros(n))}, coords={dim: t}).to_netcdf(path)


def test_training_span_is_every_cycles_training_windows():
    # WY2021 (from the package's first hour) through WY2025 under the frozen bound
    assert readiness.training_span() == (datetime(2020, 10, 14, 0), datetime(2025, 9, 30, 23))


def test_time_listing_reads_the_coordinate(tmp_path):
    p = tmp_path / "a.nc"
    _nc(p, "2025-09-30T00:00", 30)
    t = readiness.time_listing(p)
    assert t == {"dim": "time", "n": 30, "first": datetime(2025, 9, 30, 0), "last": datetime(2025, 10, 1, 5)}
    q = tmp_path / "b.nc"
    _nc(q, "2025-09-30T00:00", 3, dim="date")
    assert readiness.time_listing(q)["dim"] == "date"


def test_package_listing_finds_each_problem(tmp_path):
    first, last = datetime(2025, 10, 1, 0), datetime(2025, 10, 1, 5)
    ts = tmp_path / "time_series"
    _nc(ts / "00000001.nc", "2025-09-30T23:00", 8)        # covers
    _nc(ts / "00000002.nc", "2025-10-01T01:00", 8)        # starts late
    listings = {"00000003.nc": {"dim": "time", "n": 5, "first": first, "last": last}}  # 6 h span, 5 rows
    real = readiness.time_listing
    lister = lambda p: listings.get(p.name) or real(p)  # noqa: E731
    (ts / "00000003.nc").write_bytes(b"")
    problems = readiness.check_package_listing(tmp_path, ["00000001", "00000002", "00000003", "00000004"],
                                               first_needed=first, last_needed=last, lister=lister)
    text = "\n".join(problems)
    assert len(problems) == 3 and "00000001" not in text
    assert "00000002: 2025-10-01 01:00:00" in text and "does not cover" in text
    assert "00000003: 5 rows but 6 hours" in text and "00000004: no NetCDF" in text
