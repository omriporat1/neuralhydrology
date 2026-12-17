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
import os
import pickle
import re
import shutil
import subprocess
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
from test_wy2026_opening import Opening, _git, _make_source_run, make_inputs  # noqa: E402

import sealed_opening_readiness as readiness  # noqa: E402
import sealed_opening_run as cli  # noqa: E402

COMMITTED_MANIFEST = PROJECT_ROOT / "config" / "wy2026_opening_v001" / "checkpoint_manifest.json"
WY, HO = w.SCOPE_ID, w.HOLDOUT_SCOPE_ID
STAGE = "stage1"


# ----------------------------------------------------------------------------- harness

def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fake_dev_freeze(d: Path, threshold_table: Path, *, flashiness=None, policy_text: str = "policy: 1\n",
                     floor_mm_h: float = 0.5) -> tuple[Path, str]:
    """A synthetic WY2021-25 development event freeze (manifest and one output; inputs by absolute path).
    ``policy_text``: the selection policy's text (the held-out claim reads its macro-region map)."""
    d.mkdir(parents=True)
    out = d / "event_thresholds.json"
    out.write_text("{}", encoding="utf-8")
    files = {}
    for name, text in (("policy.yaml", policy_text), ("basin_meta.csv", "STAID,DRAIN_SQKM,HUC02,frac_snow\n"),
                       ("slope.csv", "STAID,SLOPE_PCT\n")):
        (d.parent / name).write_text(text, encoding="utf-8")
        files[name] = {"path": (d.parent / name).as_posix(), "sha256": _sha(d.parent / name)}
    m = {"schema": "flashnh_wy_rotation_event_freeze_manifest",
         "inputs": {"thresholds": {"path": Path(threshold_table).as_posix(), "sha256": _sha(threshold_table)},
                    "basin_meta": files["basin_meta.csv"], "selection_policy": files["policy.yaml"],
                    "slope": {**files["slope.csv"], "column": "SLOPE_PCT"}, "flashiness": flashiness},
         "constants": {"floor_mm_h": floor_mm_h, "year_start_hours_are_gap": True,
                       "attribute_bin_edges": {"area": [1.0, 10.0], "slope": [1.0, 2.0], "flashiness": None}},
         "lift_check": {"accepted_share": 0.0}, "outputs": {out.name: _sha(out)}}
    mp = d / "freeze_manifest.json"
    mp.write_text(json.dumps(m), encoding="utf-8")
    return d, _sha(mp)


def _repin(proc: dict, pin) -> dict:
    """The procedure with its development-freeze pin set to ``pin`` (None: no pin)."""
    rule = {k: v for k, v in proc["event_rule"].items() if k != sealed.DEV_FREEZE_PIN_KEY}
    if pin is not None:
        rule[sealed.DEV_FREEZE_PIN_KEY] = pin
    return sealed.build_scoring_procedure(
        stage_id=proc["stage_id"], scoring_commit=proc["scoring_commit"], scoring_files=list(proc["scoring_files"]),
        threshold_method=proc["threshold_method"], metric_spec=proc["metric_spec"], event_rule=rule,
        comparisons=proc["comparisons"], presentation=proc["presentation"])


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
        # round 2 item 1: the claim checks the development freeze the procedure pins, so the procedure pins a
        # synthetic one whose threshold table is this table (absolute paths: nothing is written in the repo)
        self.dev_freeze_dir, pin = _fake_dev_freeze(tmp_path / "devfreeze", self.threshold_table)
        self.procedure = _repin(self.procedure, pin)
        self.procedure_path.write_text(json.dumps(self.procedure), encoding="utf-8")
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
        gap = self.v003 / "masks" / "gap_timestamps.json"  # the package's gap-hour file (review O2)
        gap.parent.mkdir()
        gap.write_text(json.dumps({"synthetic": []}), encoding="utf-8")
        mpath = self.v003 / runner.PACKAGE_MANIFEST_REL
        mpath.parent.mkdir()
        mpath.write_text(json.dumps({"per_basin_time_series": entries, "gap_timestamp_artifact": {
            "relative_path": "masks/gap_timestamps.json", "sha256": hashlib.sha256(gap.read_bytes()).hexdigest(),
            "count": 0}}), encoding="utf-8")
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
                    dev_freeze_dir=self.dev_freeze_dir, job_id="1", project_root=PROJECT_ROOT)
        args.update(kw)
        return runner.step_claim(**args)

    def commit_ledger(self, line=None):
        """The ledger commit after the claim: append this receipt's line (or
        ``line``) to the tracked ledger and commit it, alone."""
        if line is None:
            sealed.append_ledger_entry(sealed.scope_root(STAGE, WY) / sealed.RECEIPT_NAME)
        else:
            with open(self.repo / sealed.LEDGER_REL, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
        _git(self.repo, "add", sealed.LEDGER_REL)
        _git(self.repo, "commit", "-q", "-m", "ledger")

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
    assert runner.threshold_source(HO) == "built_table"  # Omri 2026-12-14: built before the claim, then frozen
    with pytest.raises(runner.SealedOpeningRunnerError, match="unknown scope"):
        runner.threshold_source("california")


@pytest.mark.parametrize("marker,match", [(sealed.FINAL_NAME, "finalised"), (sealed.RESCORE_NAME, "re-score")])
def test_point_a_refuses_finalised_or_rescore_pending(proj, marker, match):
    root = sealed.scope_root(STAGE, WY)
    root.mkdir(parents=True)
    runner.check_no_rescore_path_needed(STAGE, WY)
    target = root / marker
    target.mkdir() if marker == sealed.FINAL_NAME else target.write_text("{}")
    with pytest.raises(runner.SealedOpeningRunnerError, match=match):
        runner.check_no_rescore_path_needed(STAGE, WY)


def _seam_kwargs(tmp_path, **extra):
    """The seam's arguments: a fake manifest and procedure (nothing past the
    seam's own checks is reached in these tests) and a development freeze pin."""
    kw = {"stage_id": STAGE, "manifest": {}, "scoring_procedure": {}, "dev_freeze_dir": tmp_path / "devfreeze",
          "dev_freeze_sha256": "0" * 64}
    kw.update(extra)
    return kw


def test_event_score_seam_refuses_in_every_state(proj, tmp_path, monkeypatch):
    from src.baseline import sealed_event_scores as se
    root = sealed.scope_root(STAGE, WY)
    root.mkdir(parents=True)
    step = lambda sub, **x: runner.run_event_scores_step(  # noqa: E731
        **_seam_kwargs(tmp_path, scope_id=WY, slot="dev_wy2026", substep=sub, **x))
    with pytest.raises(runner.SealedOpeningRunnerError, match="unknown event-score sub-step"):
        step("both")
    with pytest.raises(runner.SealedOpeningRunnerError, match="not finalised"):
        step("freeze")
    (root / sealed.FINAL_NAME).mkdir()
    # the entry's own scope check runs first and refuses an unclaimed scope (open point C, the bins question
    # that used to refuse here, is decided: Omri 2026-12-13)
    with pytest.raises(sealed.SealedScopeOpeningError, match="no claimed opening"):
        step("freeze")
    with pytest.raises(runner.SealedOpeningRunnerError, match="takes no acknowledgement"):
        step("freeze", ack_counts_sha256="1" * 64)
    # interface point A is settled (option (i), Omri 2026-12-13): with no reader given the score sub-step uses
    # the reviewed one and goes on to the entry's own scope check
    with pytest.raises(sealed.SealedScopeOpeningError, match="no claimed opening"):
        step("score", ack_counts_sha256="1" * 64)
    (root / sealed.RESCORE_NAME).write_text("{}")
    with pytest.raises(runner.SealedOpeningRunnerError, match="re-score marker"):
        step("freeze")


def test_event_score_seam_calls_the_sealed_entry(proj, tmp_path, monkeypatch):
    """Interface point B: ``freeze`` calls ``freeze_slot`` and ``score`` calls
    ``score_slot`` with the acknowledgement and the reader."""
    from src.baseline import sealed_event_scores as se
    (sealed.scope_root(STAGE, WY) / sealed.FINAL_NAME).mkdir(parents=True)
    calls = []
    monkeypatch.setattr(se, "freeze_slot", lambda **k: calls.append(("freeze", k)) or {"ok": "freeze"})
    monkeypatch.setattr(se, "score_slot", lambda **k: calls.append(("score", k)) or {"ok": "score"})
    reader = object()
    kw = _seam_kwargs(tmp_path, scope_id=WY, slot="dev_wy2026")
    assert runner.run_event_scores_step(**kw, substep="freeze", workers=3) == {"ok": "freeze"}
    assert runner.run_event_scores_step(**kw, substep="score", ack_counts_sha256="1" * 64,
                                        series_reader=reader) == {"ok": "score"}
    common = {k: kw[k] for k in ("stage_id", "slot", "manifest", "scoring_procedure", "dev_freeze_dir",
                                  "dev_freeze_sha256")}
    assert calls == [("freeze", {**common, "workers": 3, "lift_share_acceptance_path": None,
                                 "lift_share_acceptance_sha256": None, "holdout_table_path": None,
                                 "holdout_table_sha256": None}),
                     ("score", {**common, "ack_counts_sha256": "1" * 64, "series_reader": reader})]


def test_event_score_seam_gives_the_lift_share_acceptance_to_the_freeze_only(proj, tmp_path, monkeypatch):
    """Rule A4 (Omri 2026-12-13): the acceptance record goes to the freeze sub-step; the score sub-step reads it
    from the freeze and refuses it as an argument."""
    from src.baseline import sealed_event_scores as se
    (sealed.scope_root(STAGE, WY) / sealed.FINAL_NAME).mkdir(parents=True)
    calls = []
    monkeypatch.setattr(se, "freeze_slot", lambda **k: calls.append(("freeze", k)) or {})
    monkeypatch.setattr(se, "score_slot", lambda **k: calls.append(("score", k)) or {})
    kw = _seam_kwargs(tmp_path, scope_id=WY, slot="dev_wy2026")
    runner.run_event_scores_step(**kw, substep="freeze", lift_share_acceptance_path="a.json",
                                 lift_share_acceptance_sha256="2" * 64)
    assert calls[0][1]["lift_share_acceptance_path"] == "a.json"
    assert calls[0][1]["lift_share_acceptance_sha256"] == "2" * 64
    for extra in ({"lift_share_acceptance_path": "a.json"}, {"lift_share_acceptance_sha256": "2" * 64}):
        with pytest.raises(runner.SealedOpeningRunnerError, match="freeze sub-step only"):
            runner.run_event_scores_step(**kw, substep="score", ack_counts_sha256="1" * 64, **extra)
    assert len(calls) == 1


def test_event_score_seam_gives_the_holdout_table_to_the_freeze_only(proj, tmp_path, monkeypatch):
    """Omri 2026-12-13 ("Separate held-out table"): the pinned held-out table goes to the freeze sub-step."""
    from src.baseline import sealed_event_scores as se
    (sealed.scope_root(STAGE, HO) / sealed.FINAL_NAME).mkdir(parents=True)
    calls = []
    monkeypatch.setattr(se, "freeze_slot", lambda **k: calls.append(("freeze", k)) or {})
    monkeypatch.setattr(se, "score_slot", lambda **k: calls.append(("score", k)) or {})
    kw = _seam_kwargs(tmp_path, scope_id=HO, slot="holdout_wy2026")
    runner.run_event_scores_step(**kw, substep="freeze", holdout_table_path="t.csv", holdout_table_sha256="3" * 64)
    assert calls[0][1]["holdout_table_path"] == "t.csv" and calls[0][1]["holdout_table_sha256"] == "3" * 64
    for extra in ({"holdout_table_path": "t.csv"}, {"holdout_table_sha256": "3" * 64}):
        with pytest.raises(runner.SealedOpeningRunnerError, match="freeze sub-step only"):
            runner.run_event_scores_step(**kw, substep="score", ack_counts_sha256="1" * 64, **extra)
    assert len(calls) == 1


def test_event_score_seam_is_one_folder_per_slot(proj, tmp_path, monkeypatch):
    """Choice 3 (Omri 2026-12-08): each slot has its own event-score folder and
    is refused only when its own final folder exists."""
    from src.baseline import sealed_event_scores as se
    calls = []
    monkeypatch.setattr(se, "freeze_slot", lambda **k: calls.append(k["slot"]) or {})
    ho = w.HOLDOUT_SCOPE_ID
    root = sealed.scope_root(STAGE, ho)
    (root / sealed.FINAL_NAME).mkdir(parents=True)
    step = lambda slot: runner.run_event_scores_step(  # noqa: E731
        **_seam_kwargs(tmp_path, scope_id=ho, slot=slot, substep="freeze"))
    with pytest.raises(runner.SealedOpeningRunnerError, match="does not belong to scope"):
        step("dev_wy2026")
    dirs = {s: w.event_scores_slot_dir(STAGE, s) for s in runner.scope_slots(ho)}
    assert len(dirs) == 2 and len(set(dirs.values())) == 2
    assert all(d.parent == root / w.EVENT_SCORES_DIR for d in dirs.values())
    done, other = sorted(dirs)
    dirs[done].mkdir(parents=True)  # this slot's event scores are written; the other's are not
    with pytest.raises(runner.SealedOpeningRunnerError, match="already written"):
        step(done)
    (dirs[done].parent / f"{dirs[other].name}{w.EVENT_SCORES_TEMP_SUFFIX}").mkdir()  # a failed attempt's leftover
    step(other)  # the other slot still goes ahead
    assert calls == [other]
    m = runner.load_manifest(COMMITTED_MANIFEST)
    specs = {s: w.event_score_inputs(m, stage_id=STAGE, slot=s) for s in dirs}
    assert {s: sp["event_scores_dir"] for s, sp in specs.items()} == {s: d.as_posix() for s, d in dirs.items()}
    assert len({sp["event_scores_record"] for sp in specs.values()}) == 2
    assert all("choice 3" in sp["rerun_rule"] for sp in specs.values())


def test_cli_event_scores_refuses_with_exit_2(proj, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_manifest", lambda p: {})
    monkeypatch.setattr(runner, "load_scoring_procedure", lambda p: {})
    base = ["--stage-id", STAGE, "--scope", WY, "--manifest", str(tmp_path / "m.json"),
            "--scoring-procedure", str(tmp_path / "p.json"), "--dev-freeze-dir", str(tmp_path / "devfreeze"),
            "--dev-freeze-sha256", "0" * 64]
    assert cli.main(["event-scores", "freeze", *base, "--slot", "dev_wy2026"]) == 2  # not finalised
    assert capsys.readouterr().out.startswith("REFUSE:")
    (sealed.scope_root(STAGE, WY) / sealed.FINAL_NAME).mkdir(parents=True)
    # no reader is passed by the CLI: the default reader is used and the scope check refuses (not claimed)
    assert cli.main(["event-scores", "score", *base, "--slot", "dev_wy2026", "--ack", "1" * 64]) == 2
    out = capsys.readouterr().out
    assert out.startswith("REFUSE:") and "no claimed opening" in out and "interface point A" not in out
    with pytest.raises(SystemExit):  # the slot is required: one job per slot
        cli.main(["event-scores", "freeze", *base])
    with pytest.raises(SystemExit):  # the sub-step is required
        cli.main(["event-scores", *base, "--slot", "dev_wy2026"])


def test_cli_prints_the_holdout_lift_share_plainly():
    """Omri 2026-12-17, held-out question 3: the share is printed on its own line at the claim."""
    below = {"share": 0.025, "n_q2_lifted": 5, "n_with_threshold": 200, "limit": 0.03, "above_limit": False,
             "accepted_share": None}
    assert cli.lift_share_line(below) == ("HELD-OUT 2-YEAR FLOOR LIFT SHARE: 2.50% (5 of 200 basins with a "
                                          "threshold), limit 3%: below the limit")
    above = {**below, "share": 0.04, "n_q2_lifted": 10, "n_with_threshold": 250, "above_limit": True,
             "accepted_share": 0.04}
    assert cli.lift_share_line(above).endswith("4.00% (10 of 250 basins with a threshold), limit 3%: ABOVE the "
                                               "limit, accepted by Omri (share 0.0400)")


def test_cli_passes_the_holdout_inputs_and_the_lift_share_acceptance(proj, tmp_path, monkeypatch, capsys):
    """Round 2 item 3 (Omri 2026-12-13): flags for the development freeze and held-out inputs of the claim, and
    for the held-out table and lift-share acceptance of the event-score freeze, passed on unchanged."""
    monkeypatch.setattr(runner, "load_manifest", lambda p: {})
    monkeypatch.setattr(runner, "load_scoring_procedure", lambda p: {})
    got = {}

    def claim(**kw):
        got["claim"] = kw
        raise runner.SealedOpeningRunnerError("recorded")

    def event_scores(**kw):
        got["event"] = kw
        raise runner.SealedOpeningRunnerError("recorded")

    monkeypatch.setattr(runner, "step_claim", claim)
    monkeypatch.setattr(runner, "run_event_scores_step", event_scores)
    common = ["--stage-id", STAGE, "--scope", HO, "--manifest", str(tmp_path / "m.json"),
              "--scoring-procedure", str(tmp_path / "p.json")]
    t, g, o = tmp_path / "ho.csv", tmp_path / "gap.json", tmp_path / "draft.json"
    assert cli.main(["claim", *common, "--approval", str(tmp_path / "a.json"), "--package", "v002", "d", "1" * 64,
                     "--slot-package", "holdout_wy2026", "v002", "--holdout-basin-file", "ho.txt",
                     "--dev-freeze-dir", str(tmp_path / "dev"), "--holdout-table", str(t),
                     "--holdout-table-sha256", "2" * 64, "--holdout-gap-list", str(g),
                     "--holdout-gap-list-sha256", "3" * 64, "--holdout-gap-list-out", str(o),
                     "--holdout-threshold-table", str(tmp_path / "final.csv"),
                     "--holdout-threshold-table-sha256", "6" * 64, "--holdout-accept-lift-share", "0.0412"]) == 2
    kw = got["claim"]
    assert kw["holdout_accept_lift_share"] == 0.0412
    assert (kw["holdout_threshold_table"], kw["holdout_threshold_table_sha256"]) == (tmp_path / "final.csv",
                                                                                       "6" * 64)
    assert kw["dev_freeze_dir"] == tmp_path / "dev" and kw["holdout_basin_file"] == "ho.txt"
    assert (kw["holdout_table"], kw["holdout_table_sha256"]) == (t, "2" * 64)
    assert (kw["holdout_gap_list"], kw["holdout_gap_list_sha256"], kw["holdout_gap_list_out"]) == (g, "3" * 64, o)
    acc = tmp_path / "acc.json"
    assert cli.main(["event-scores", "freeze", *common, "--slot", "holdout_wy2026",
                     "--dev-freeze-dir", str(tmp_path / "dev"), "--dev-freeze-sha256", "4" * 64,
                     "--holdout-table", str(t), "--holdout-table-sha256", "2" * 64,
                     "--lift-share-acceptance", str(acc), "--lift-share-acceptance-sha256", "5" * 64]) == 2
    kw = got["event"]
    assert (kw["holdout_table_path"], kw["holdout_table_sha256"]) == (t, "2" * 64)
    assert (kw["lift_share_acceptance_path"], kw["lift_share_acceptance_sha256"]) == (acc, "5" * 64)
    assert kw["dev_freeze_dir"] == tmp_path / "dev" and kw["dev_freeze_sha256"] == "4" * 64
    assert capsys.readouterr().out.count("REFUSE: recorded") == 2
    # the claim needs the development freeze folder
    with pytest.raises(SystemExit):
        cli.main(["claim", *common, "--approval", "a.json", "--package", "v002", "d", "1" * 64,
                  "--slot-package", "holdout_wy2026", "v002"])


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
    # review O2: the gap-hour file the event scores read is in the receipt too
    assert pf["package_level_files"] == {
        "masks/gap_timestamps.json": hashlib.sha256((C.v003 / "masks" / "gap_timestamps.json").read_bytes()).hexdigest()}
    with pytest.raises(sealed.SealedScopeOpeningError):  # claimed once
        C.step_claim(approval_path=C.approval(WY))


def test_claim_refuses_before_claiming(C):
    with pytest.raises(runner.SealedOpeningRunnerError, match="threshold table is required"):
        C.step_claim(threshold_table=None)
    with pytest.raises(runner.SealedOpeningRunnerError, match="slot packages"):
        C.step_claim(slot_packages={"dev_wy2026": "unknown"})
    with pytest.raises(runner.SealedOpeningRunnerError, match="slot packages"):
        C.step_claim(slot_packages={"holdout_wy2026": "wy2026_package"})
    with pytest.raises(runner.SealedOpeningRunnerError, match="held-out basin file and the pinned held-out"):
        C.step_claim(scope_id=HO)
    with pytest.raises(runner.SealedOpeningRunnerError, match="apply to .* only"):
        C.step_claim(holdout_table=C.threshold_table)
    with pytest.raises(runner.SealedOpeningRunnerError, match="apply to .* only"):
        C.step_claim(holdout_gap_list_sha256="0" * 64)
    assert not sealed.scope_root(STAGE, WY).exists()


def test_claim_needs_the_development_freeze_pin_in_the_scoring_procedure(C):
    """Item 6 (Omri 2026-12-13): the procedure the claim records pins the development freeze; without the pin
    nothing is claimed."""
    assert sealed.procedure_dev_freeze_pin(C.procedure) == _sha(C.dev_freeze_dir / "freeze_manifest.json")
    with pytest.raises(sealed.SealedScopeOpeningError, match="must pin the WY2021-25 development freeze"):
        C.step_claim(scoring_procedure=_repin(C.procedure, None))
    assert not sealed.scope_root(STAGE, WY).exists()


def test_claim_checks_the_development_freeze_pin_fully(C, tmp_path):
    """Round 2 item 1 (Omri 2026-12-13): the claim checks the pinned development freeze itself, not only the
    pin's form, so a wrong pin or a broken freeze stops the claim and nothing is claimed."""
    from src.baseline import sealed_event_scores as se
    from src.baseline import wy_rotation_event_scores as ev
    refusals = (se.SealedEventScoresError, ev.WyRotationEventScoreError)
    with pytest.raises(refusals, match="sha256"):  # a well-formed pin of another freeze
        C.step_claim(scoring_procedure=_repin(C.procedure, "0" * 64))
    with pytest.raises(se.SealedEventScoresError, match="development freeze folder"):
        C.step_claim(dev_freeze_dir=None)
    other = tmp_path / "other_table.csv"
    other.write_text("STAID,q\n1,2\n", encoding="utf-8")
    with pytest.raises(se.SealedEventScoresError, match="not the development freeze's table"):
        C.step_claim(threshold_table=other)
    flashy, pin = _fake_dev_freeze(tmp_path / "flashy" / "f", C.threshold_table,
                                   flashiness={"path": "f.csv", "sha256": "f" * 64})
    with pytest.raises(se.SealedEventScoresError, match="flashiness"):
        C.step_claim(scoring_procedure=_repin(C.procedure, pin), dev_freeze_dir=flashy)
    (C.dev_freeze_dir / "event_thresholds.json").write_text('{"edited": 1}', encoding="utf-8")
    with pytest.raises(refusals, match="sha256"):
        C.step_claim()
    assert not sealed.scope_root(STAGE, WY).exists()


def test_claim_result_names_the_checked_development_freeze(C):
    out = C.step_claim()
    assert out["dev_freeze"] == {"dir": C.dev_freeze_dir.as_posix(),
                                 "manifest_sha256": _sha(C.dev_freeze_dir / "freeze_manifest.json"),
                                 "thresholds_sha256": _sha(C.threshold_table)}


# ----------------------------------------------------------------------------- held-out attribute coverage
# Omri 2026-12-13: every held-out basin needs an area and a slope value before a held-out slot is claimed.
# Made-up ids and files only; no held-out list is read.

FAKE_HO = ["09000001", "09000002", "09000003"]


def _csv(path: Path, text: str) -> tuple[Path, str]:
    path.write_text(text, encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _attrs(tmp_path, *, area_rows=None, slope_rows=None, **extra):
    area_rows = area_rows if area_rows is not None else {b: "12.5" for b in FAKE_HO}
    slope_rows = slope_rows if slope_rows is not None else {b: "1.5" for b in FAKE_HO}
    area, area_sha = _csv(tmp_path / "area.csv", "STAID,DRAIN_SQKM,HUC02\n" + "".join(
        f"{b},{v},01\n" for b, v in area_rows.items()))
    slope, slope_sha = _csv(tmp_path / "slope.csv", "gauge_id,SLOPE_PCT\n" + "".join(
        f"{b},{v}\n" for b, v in slope_rows.items()))
    return {"area_file": area, "area_sha256": area_sha, "area_column": "DRAIN_SQKM", "slope_file": slope,
            "slope_sha256": slope_sha, "slope_column": "SLOPE_PCT", **extra}


def _gap_list(tmp_path, ids, **override):
    body = {"format": runner.GAP_LIST_FORMAT, "basin_ids": ids, "omri_words": "approved: no slope for these",
            "date": "2026-12-20", **override}
    p, sha = _csv(tmp_path / "gaps.json", json.dumps(body))
    return {"gap_list": p, "gap_list_sha256": sha}


def test_holdout_coverage_passes_when_every_basin_has_both_values(tmp_path):
    rec = runner.check_holdout_attribute_coverage(FAKE_HO, **_attrs(tmp_path))
    assert rec["n_basins"] == 3 and rec["missing"] == {"area": [], "slope": []} and rec["gap_list_sha256"] is None
    # rows of other basins (the development basins) in the same files do not matter
    extra = {**{b: "3.0" for b in FAKE_HO}, "01000001": "7.0"}
    assert runner.check_holdout_attribute_coverage(FAKE_HO, **_attrs(tmp_path, area_rows=extra))["n_basins"] == 3


@pytest.mark.parametrize("area_rows, slope_rows, named", [
    ({"09000001": "1.0", "09000002": "2.0"}, None, "no area value: ['09000003']"),
    (None, {"09000001": "1.0", "09000002": "nan", "09000003": ""}, "no slope value: ['09000002', '09000003']"),
    ({"09000001": "x", "09000002": "2.0", "09000003": "inf"}, None, "no area value: ['09000001', '09000003']"),
])
def test_holdout_coverage_refuses_and_names_the_basins_without_a_value(tmp_path, area_rows, slope_rows, named):
    with pytest.raises(runner.SealedOpeningRunnerError, match=re.escape(named)):
        runner.check_holdout_attribute_coverage(FAKE_HO, **_attrs(tmp_path, area_rows=area_rows,
                                                                  slope_rows=slope_rows))


def test_holdout_coverage_accepts_only_a_pinned_approved_gap_list_naming_every_gap(tmp_path):
    slope_rows = {"09000001": "1.0", "09000002": "nan"}
    attrs = _attrs(tmp_path, slope_rows=slope_rows)
    rec = runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, **_gap_list(tmp_path, ["09000002", "09000003"]))
    assert rec["missing"]["slope"] == ["09000002", "09000003"] and rec["gap_list_sha256"]
    with pytest.raises(runner.SealedOpeningRunnerError, match=re.escape("no slope value: ['09000003']")):
        runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, **_gap_list(tmp_path, ["09000002"]))
    with pytest.raises(runner.SealedOpeningRunnerError, match="outside the held-out list"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, **_gap_list(
            tmp_path, ["09000002", "09000003", "01000001"]))
    for bad in ({"omri_words": ""}, {"date": None}, {"format": "other"}):
        with pytest.raises(runner.SealedOpeningRunnerError, match="omri_words and date"):
            runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, **_gap_list(
                tmp_path, ["09000002", "09000003"], **bad))
    gaps = _gap_list(tmp_path, ["09000002", "09000003"])
    with pytest.raises(runner.SealedOpeningRunnerError, match="sha256 differs"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, **{**gaps, "gap_list_sha256": "0" * 64})
    with pytest.raises(runner.SealedOpeningRunnerError, match="go together"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, gap_list=gaps["gap_list"])


def test_a_refused_coverage_check_writes_a_gap_list_draft_omri_can_fill_in_and_pin(tmp_path):
    attrs = _attrs(tmp_path, area_rows={"09000001": "1.0", "09000002": "2.0"},
                   slope_rows={"09000001": "1.0", "09000002": "nan"})
    out = tmp_path / "drafts" / "gaps_draft.json"
    with pytest.raises(runner.SealedOpeningRunnerError, match="gap list draft written to .*gaps_draft.json"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, gap_list_out=out)
    draft = json.loads(out.read_text(encoding="utf-8"))
    assert draft["format"] == runner.GAP_LIST_FORMAT and draft["basin_ids"] == ["09000002", "09000003"]
    assert draft["missing"] == {"area": ["09000003"], "slope": ["09000002", "09000003"]}
    assert draft["omri_words"] == "" and draft["date"] == ""
    assert draft["area"]["sha256"] == attrs["area_sha256"] and draft["slope"]["sha256"] == attrs["slope_sha256"]
    # unsigned, the draft is not an approved gap list
    with pytest.raises(runner.SealedOpeningRunnerError, match="omri_words and date"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, gap_list=out,
                                                gap_list_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    # filled in and pinned, it is
    out.write_text(json.dumps({**draft, "omri_words": "accepted", "date": "2026-12-20"}), encoding="utf-8")
    rec = runner.check_holdout_attribute_coverage(FAKE_HO, **attrs, gap_list=out,
                                                  gap_list_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    assert rec["gap_list_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    # without gap_list_out nothing is written; a passing check writes nothing either
    other = tmp_path / "other.json"
    with pytest.raises(runner.SealedOpeningRunnerError):
        runner.check_holdout_attribute_coverage(FAKE_HO, **attrs)
    runner.check_holdout_attribute_coverage(FAKE_HO, **_attrs(tmp_path), gap_list_out=other)
    assert not other.exists()


def test_holdout_coverage_refuses_unpinned_or_malformed_attribute_files(tmp_path):
    attrs = _attrs(tmp_path)
    with pytest.raises(runner.SealedOpeningRunnerError, match="area file .* sha256 differs"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **{**attrs, "area_sha256": "0" * 64})
    with pytest.raises(runner.SealedOpeningRunnerError, match="column 'NOPE'"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **{**attrs, "slope_column": "NOPE"})
    dup, dup_sha = _csv(tmp_path / "dup.csv", "STAID,DRAIN_SQKM\n09000001,1\n09000001,2\n")
    with pytest.raises(runner.SealedOpeningRunnerError, match="duplicate row for 09000001"):
        runner.check_holdout_attribute_coverage(FAKE_HO, **{**attrs, "area_file": dup, "area_sha256": dup_sha})


def _ho_table(tmp_path, *, slope=None, rows=None, header="STAID,DRAIN_SQKM,HUC02,frac_snow,SLOPE_PCT"):
    """A fake pinned held-out basin information table (Omri 2026-12-13, "Separate held-out table")."""
    slope = slope if slope is not None else {b: "1.5" for b in FAKE_HO}
    rows = rows if rows is not None else [f"{b},12.5,09,0.1,{slope.get(b, '')}" for b in FAKE_HO]
    return _csv(tmp_path / "holdout_basin_info.csv", header + "\n" + "".join(f"{r}\n" for r in rows))


@pytest.fixture
def fake_ho_population(monkeypatch):
    """Review 2026-12-16 NIT 1 checks the basin file against the held-out scope contract before any attribute
    check; the coverage tests below use a three-basin fake file, so the scope's population is that file here."""
    monkeypatch.setattr(runner, "_holdout_scope_population", lambda f, root: (None, None, list(FAKE_HO)))


def test_holdout_claim_runs_the_coverage_check_on_the_one_pinned_table_before_anything_else(C, tmp_path,
                                                                                            fake_ho_population):
    ho_file = tmp_path / "fake_holdout.txt"
    ho_file.write_text("".join(f"{b}\n" for b in FAKE_HO), encoding="utf-8")
    table, sha = _ho_table(tmp_path, slope={"09000001": "1.0"})
    draft = runner.holdout_gap_list_draft_path(STAGE, HO)
    assert draft.parent == sealed.scope_root(STAGE, HO).parent and not draft.exists()
    with pytest.raises(runner.SealedOpeningRunnerError, match=re.escape("no slope value: ['09000002', '09000003']")):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table, holdout_table_sha256=sha)
    d = json.loads(draft.read_text(encoding="utf-8"))
    assert d["basin_ids"] == ["09000002", "09000003"] and d["area"]["sha256"] == d["slope"]["sha256"] == sha
    elsewhere = tmp_path / "my_draft.json"
    with pytest.raises(runner.SealedOpeningRunnerError, match="my_draft.json"):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table, holdout_table_sha256=sha,
                     holdout_gap_list_out=elsewhere)
    assert elsewhere.is_file()
    with pytest.raises(runner.SealedOpeningRunnerError, match="pinned held-out basin information table"):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table)
    # an Omri-approved gap list naming the two basins lets the coverage check pass
    gap = tmp_path / "gap.json"
    gap.write_text(json.dumps({"format": runner.GAP_LIST_FORMAT, "basin_ids": ["09000002", "09000003"],
                               "omri_words": "synthetic", "date": "2026-12-13"}), encoding="utf-8")
    with pytest.raises(runner.SealedOpeningRunnerError, match="development scope's frozen table"):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table, holdout_table_sha256=sha,
                     holdout_gap_list=gap, holdout_gap_list_sha256=_sha(gap))
    # covered: the next refusals are about the threshold tables (the development one is not the held-out one;
    # the held-out one, built before the claim, is required with its sha256)
    table, sha = _ho_table(tmp_path)
    with pytest.raises(runner.SealedOpeningRunnerError, match="development scope's frozen table"):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table, holdout_table_sha256=sha)
    with pytest.raises(runner.SealedOpeningRunnerError, match="held-out threshold table .* required"):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table, holdout_table_sha256=sha,
                     threshold_table=None)
    assert not sealed.scope_root(STAGE, HO).exists() and not sealed.scope_root(STAGE, WY).exists()


@pytest.mark.parametrize("case,match", [
    ("sha", "sha256 differs"), ("column", r"lacks the column\(s\) \['frac_snow'\]"),
    ("extra_row", r"not held-out \['09999999'\]"), ("missing_row", r"missing \['09000003'\]"),
    ("repeated_row", r"repeated \['09000001'\]")])
def test_holdout_claim_refuses_a_table_without_every_column_and_exactly_the_holdout_rows(C, tmp_path, case,
                                                                                         match, fake_ho_population):
    ho_file = tmp_path / "fake_holdout.txt"
    ho_file.write_text("".join(f"{b}\n" for b in FAKE_HO), encoding="utf-8")
    good = [f"{b},12.5,09,0.1,1.5" for b in FAKE_HO]
    kw = {"sha": {}, "column": {"header": "STAID,DRAIN_SQKM,HUC02,SLOPE_PCT",
                                "rows": [f"{b},12.5,09,1.5" for b in FAKE_HO]},
          "extra_row": {"rows": good + ["09999999,1,09,0.1,1"]}, "missing_row": {"rows": good[:2]},
          "repeated_row": {"rows": good + [good[0]]}}[case]
    table, sha = _ho_table(tmp_path, **kw)
    with pytest.raises(runner.SealedOpeningRunnerError, match=match):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table,
                     holdout_table_sha256="0" * 64 if case == "sha" else sha)
    assert not runner.holdout_gap_list_draft_path(STAGE, HO).exists()
    assert not sealed.scope_root(STAGE, HO).exists()


@pytest.mark.parametrize("case,rows,gap", [
    ("no_snow", ["09000001,12.5,09,,1.5", "09000002,12.5,09,0.1,1.5", "09000003,12.5,09,0.1,1.5"], None),
    ("zero_area", ["09000001,12.5,09,0.1,1.5", "09000002,0,09,0.1,1.5", "09000003,12.5,09,0.1,1.5"], None),
    ("gap_listed_area", ["09000001,12.5,09,0.1,1.5", "09000002,12.5,09,0.1,1.5", "09000003,,09,0.1,1.5"],
     ["09000003"])])
def test_holdout_claim_refuses_a_table_the_holdout_freeze_could_not_use(C, tmp_path, case, rows, gap,
                                                                        fake_ho_population):
    """Review round 2, S2: a positive area and a finite snow fraction for every basin, which no gap list can
    excuse, or the pinned table would stop every held-out freeze after the opening."""
    assert [r.split(",")[0] for r in rows] == list(FAKE_HO)
    ho_file = tmp_path / "fake_holdout.txt"
    ho_file.write_text("".join(f"{b}\n" for b in FAKE_HO), encoding="utf-8")
    table, sha = _ho_table(tmp_path, rows=rows)
    kw = {}
    if gap:
        g = tmp_path / "gap.json"
        g.write_text(json.dumps({"format": runner.GAP_LIST_FORMAT, "basin_ids": gap, "omri_words": "synthetic",
                                 "date": "2026-12-13"}), encoding="utf-8")
        kw = {"holdout_gap_list": g, "holdout_gap_list_sha256": _sha(g)}
    bad = {"no_snow": r"no finite frac_snow: \['09000001'\]", "zero_area": r"no positive DRAIN_SQKM: \['09000002'\]",
           "gap_listed_area": r"no positive DRAIN_SQKM: \['09000003'\]"}[case]
    with pytest.raises(runner.SealedOpeningRunnerError, match=bad):
        C.step_claim(scope_id=HO, holdout_basin_file=ho_file, holdout_table=table, holdout_table_sha256=sha, **kw)
    assert not sealed.scope_root(STAGE, HO).exists()


# ----------------------------------------------------------------------------- held-out claim end to end
# Omri 2026-12-14 ("Yes, start the fix"): the held-out claim builds the held-out scope contract, takes its 250
# held-out ids, checks the held-out threshold table (built before the claim) as the held-out event freeze will
# read it, and freezes it. The ids are the tracked held-out list (ids only, never printed); every value here
# (areas, thresholds, package files) is synthetic. No held-out flow, threshold or prediction exists or is read.

POLICY = PROJECT_ROOT / "config" / "stage1_compact_package_selection_v001.yaml"
HO_AREA = 12.5


def _final_threshold_table(path: Path, ids, *, area=HO_AREA, huc02="09", floor=0.5, n_lifted=0, drop=(),
                           extra=(), tier=None, header=None, n_without=0):
    """A synthetic final floored tiered table (``flood_thresholds_final.csv`` form): every basin standard, at
    site, raw q2 10 and q5 20 m3/s; the first ``n_lifted`` basins have a raw q2 below the floor, lifted; the
    last ``n_without`` basins have no threshold (q_source none, no values)."""
    from src.baseline.units import runoff_mm_per_h_to_discharge_m3s
    from src.baseline import wy_rotation_event_scores as ev
    floor_m3s = float(runoff_mm_per_h_to_discharge_m3s(floor, area))
    cols = header or ev.FINAL_THRESHOLD_COLUMNS
    lines = [",".join(cols)]
    rows = [b for b in ids if b not in drop] + list(extra)
    for i, b in enumerate(rows):
        lifted = i < n_lifted
        q2_raw = floor_m3s / 2 if lifted else 10.0
        row = {"STAID": b, "tier": tier or ev.TIER_STANDARD, "has_threshold": "True",
               "q_source": ev.Q_SOURCE_AT_SITE, "n_usable": "20", "DRAIN_SQKM": repr(area), "HUC02": huc02,
               "floor_mmh": repr(floor), "q2_m3s_raw": repr(q2_raw), "q5_m3s_raw": "20.0",
               "q2_lifted": str(lifted), "q5_lifted": "False", "q2_m3s": repr(floor_m3s if lifted else 10.0),
               "q5_m3s": "20.0", "flag_record_below_q2": "False"}
        if i >= len(rows) - n_without:
            row.update({"has_threshold": "False", "q_source": ev.Q_SOURCE_NONE, "q2_m3s_raw": "",
                        "q5_m3s_raw": "", "q2_m3s": "", "q5_m3s": "", "q2_lifted": "False"})
        lines.append(",".join(row[c] for c in cols))
    return _csv(path, "\n".join(lines) + "\n")


class HoldoutClaim:
    """The ``Claimed`` project set up for a held-out claim: a development freeze whose selection policy is the
    real one (its macro-region map), a synthetic package with a stand-in file per held-out basin read by both
    held-out slots, a pinned held-out basin information table and a final threshold table for the 250 ids."""

    def __init__(self, C, tmp_path):
        self.C = C
        self.ids = w._basin_list(C.holdout_list)
        assert len(self.ids) == 250 and sealed._membership_sha256(self.ids) == sealed.HELD_OUT_MEMBERSHIP_SHA256
        C.dev_freeze_dir, pin = _fake_dev_freeze(tmp_path / "hodev" / "f", C.threshold_table,
                                                 policy_text=POLICY.read_text(encoding="utf-8"))
        C.procedure = _repin(C.procedure, pin)
        C.procedure_path.write_text(json.dumps(C.procedure), encoding="utf-8")
        pkg = tmp_path / "pkgs" / "ho"
        (pkg / "time_series").mkdir(parents=True)
        entries = []
        for b in self.ids:
            data = f"synthetic {b}".encode()
            (pkg / "time_series" / f"{b}.nc").write_bytes(data)
            entries.append({"basin_id": b, "relative_path": f"time_series/{b}.nc",
                            "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)})
        gap = pkg / "masks" / "gap_timestamps.json"
        gap.parent.mkdir()
        gap.write_text(json.dumps({"synthetic": []}), encoding="utf-8")
        mpath = pkg / runner.PACKAGE_MANIFEST_REL
        mpath.parent.mkdir()
        mpath.write_text(json.dumps({"per_basin_time_series": entries, "gap_timestamp_artifact": {
            "relative_path": "masks/gap_timestamps.json", "sha256": _sha(gap), "count": 0}}), encoding="utf-8")
        C.packages = {"ho_package": _sha(mpath)}  # what the approval names
        C.package_dirs = {"ho_package": str(pkg)}
        self.packages = {"ho_package": {"dir": str(pkg), "sha256": _sha(mpath)}}
        self.table, self.table_sha = self.basin_table(tmp_path)
        self.thr, self.thr_sha = _final_threshold_table(tmp_path / "flood_thresholds_final.csv", self.ids)

    def basin_table(self, tmp_path, *, area=HO_AREA, huc02="09", name="holdout_basin_info.csv", ids=None):
        return _csv(tmp_path / name, "STAID,DRAIN_SQKM,HUC02,frac_snow,SLOPE_PCT\n" + "".join(
            f"{b},{area!r},{huc02},0.1,1.5\n" for b in (self.ids if ids is None else ids)))

    def kwargs(self, **kw):
        args = dict(scope_id=HO, approval_path=self.C.approval(HO), packages=self.packages,
                    slot_packages={"holdout_rotation_year": "ho_package", "holdout_wy2026": "ho_package"},
                    threshold_table=None, holdout_basin_file=self.C.holdout_list, holdout_table=self.table,
                    holdout_table_sha256=self.table_sha, holdout_threshold_table=self.thr,
                    holdout_threshold_table_sha256=self.thr_sha)
        args.update(kw)
        return args

    def claim(self, **kw):
        return self.C.step_claim(**self.kwargs(**kw))


@pytest.fixture
def H(C, tmp_path):
    return HoldoutClaim(C, tmp_path)


def test_holdout_claim_end_to_end_freezes_the_holdout_table_for_the_250_holdout_basins(C, H):
    out = H.claim()
    root = sealed.scope_root(STAGE, HO)
    rec = json.loads((root / sealed.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert rec["scope_id"] == HO and out["receipt"]["scope_id"] == HO
    # the held-out contract is the one claimed; its run folders use the WY2026 dates contract
    assert rec["scope_contract_sha256"] == C.contracts[HO]["checksum_sha256"]
    assert rec["dates_contract_sha256"] == w.build_opening_contract()["checksum_sha256"]
    # the held-out threshold table is frozen for exactly the 250 held-out basins
    trec = json.loads((root / sealed.THRESHOLDS_NAME).read_text(encoding="utf-8"))
    assert trec["population_membership_sha256"] == sealed.HELD_OUT_MEMBERSHIP_SHA256
    assert trec["table_sha256"] == H.thr_sha and trec["population_basins_without_row"] == 0
    assert out["thresholds"] == trec
    chk = out["holdout_threshold_check"]
    assert (chk["sha256"], chk["n_rows"], chk["n_population"], chk["floor_mm_h"]) == (H.thr_sha, 250, 250, 0.5)
    assert chk["holdout_table_sha256"] == H.table_sha
    assert chk["selection_policy_sha256"] == _sha(C.dev_freeze_dir.parent / "policy.yaml")
    assert chk["q2_lift_share"]["share"] == 0.0 and not chk["q2_lift_share"]["above_limit"]
    assert not any(b in json.dumps(chk) for b in H.ids)  # counts and sha256 only
    # both held-out slots materialised, every run, reading the 250-basin list
    assert len(out["run_folders"]) == 2 * len(C.runs) == 40
    assert {r["slot"] for r in out["run_folders"]} == {"holdout_rotation_year", "holdout_wy2026"}
    staging = sealed.scope_staging_dir(STAGE, HO)
    for r in out["run_folders"]:
        cfg = yaml.safe_load((Path(r["folder"]) / "config.yml").read_text())
        assert Path(r["folder"]).is_relative_to(staging / w.SLOT_DIRS[r["slot"]])
        assert cfg["flashnh_sealed_opening"] == r["slot"]
    assert sorted(rec["package_files"]["ho_package"]["files"]) == sorted(H.ids)
    runner.check_claim_complete(STAGE, HO, C.manifest)
    assert not sealed.scope_root(STAGE, WY).exists()  # the development scope is untouched


def test_holdout_claim_refuses_a_lift_share_above_the_limit_without_omris_acceptance(C, H, tmp_path):
    """Omri 2026-12-17, held-out question 3: above 3 % lifted (rule A4) the claim stops, before anything is
    claimed, unless his written acceptance of that share is given; then it goes on and records the acceptance."""
    thr, sha = _final_threshold_table(tmp_path / "lifted.csv", H.ids, n_lifted=10)  # 10 of 250 = 4 %
    with pytest.raises(runner.SealedOpeningRunnerError,
                       match=r"10 of 250 held-out basins .*4\.00%.*above the 3% limit \(rule A4\).*"
                             r"--holdout-accept-lift-share 0\.0400"):
        H.claim(holdout_threshold_table=thr, holdout_threshold_table_sha256=sha)
    assert not sealed.scope_root(STAGE, HO).exists()
    out = H.claim(holdout_threshold_table=thr, holdout_threshold_table_sha256=sha, holdout_accept_lift_share=0.04)
    lift = out["holdout_threshold_check"]["q2_lift_share"]
    assert (lift["n_q2_lifted"], lift["n_with_threshold"], lift["above_limit"]) == (10, 250, True)
    assert lift["share"] == pytest.approx(0.04) and lift["accepted"] and lift["accepted_share"] == 0.04
    assert lift["limit"] == 0.03 and lift["judged_by"].startswith("the claim")


@pytest.mark.parametrize("n_lifted,accept,match", [
    (10, 0.05, "would refuse it: .*accepted lift share 0.05 is not the table's q2-lifted share 0.0400"),
    (10, 0.0401, "would refuse it: .*accepted lift share 0.0401 is not"),
    (5, 0.02, r"accepted lift share \(0.02\) was given, but .* not above the 3% limit"),
    (0, 0.0, r"accepted lift share \(0.0\) was given, but .* not above the 3% limit"),
    (10, "0.04", "must be a number"),
    (10, True, "must be a number")])
def test_holdout_claim_refuses_an_acceptance_that_is_not_the_tables_share(C, H, tmp_path, n_lifted, accept,
                                                                          match):
    """A wrong share, or an acceptance where the share needs none (perhaps another table than the one
    accepted), is refused; nothing is claimed."""
    thr, sha = _final_threshold_table(tmp_path / "lifted.csv", H.ids, n_lifted=n_lifted)
    with pytest.raises(runner.SealedOpeningRunnerError, match=match):
        H.claim(holdout_threshold_table=thr, holdout_threshold_table_sha256=sha, holdout_accept_lift_share=accept)
    assert not sealed.scope_root(STAGE, HO).exists()


def test_holdout_claim_share_at_the_limit_needs_no_acceptance(C, H, tmp_path):
    """Rule A4 refuses above 3 % only: 6 of 200 with a threshold (3.0 %) passes without an acceptance."""
    thr, sha = _final_threshold_table(tmp_path / "at_limit.csv", H.ids, n_lifted=6, n_without=50)
    lift = H.claim(holdout_threshold_table=thr, holdout_threshold_table_sha256=sha)["holdout_threshold_check"][
        "q2_lift_share"]
    assert (lift["n_q2_lifted"], lift["n_with_threshold"], lift["above_limit"]) == (6, 200, False)
    assert not lift["accepted"]


def test_holdout_claim_lift_share_counts_only_basins_with_a_threshold(C, H, tmp_path):
    thr, sha = _final_threshold_table(tmp_path / "some_without.csv", H.ids, n_lifted=5, n_without=50)
    lift = H.claim(holdout_threshold_table=thr, holdout_threshold_table_sha256=sha)["holdout_threshold_check"][
        "q2_lift_share"]
    assert (lift["n_q2_lifted"], lift["n_with_threshold"]) == (5, 200) and lift["share"] == pytest.approx(0.025)
    assert not lift["above_limit"]


def test_holdout_claim_refuses_an_empty_threshold_table(C, H, tmp_path):
    p, s = _csv(tmp_path / "empty.csv", "")
    with pytest.raises(runner.SealedOpeningRunnerError, match="the held-out event freeze would refuse it"):
        H.claim(holdout_threshold_table=p, holdout_threshold_table_sha256=s)
    assert not sealed.scope_root(STAGE, HO).exists()


def test_holdout_claim_refuses_when_the_frozen_copy_is_not_the_checked_table(C, H, monkeypatch):
    """Review 2026-12-14, SHOULD-FIX 2: the table is rewritten after the check (e.g. a re-run build writing the
    same path); the freeze copies other bytes, and the claim says so instead of going on silently."""
    real = sealed.freeze_scope_thresholds

    def rewrite_then_freeze(*a, **kw):
        _final_threshold_table(H.thr, H.ids, n_lifted=1)
        return real(*a, **kw)

    monkeypatch.setattr(sealed, "freeze_scope_thresholds", rewrite_then_freeze)
    with pytest.raises(runner.SealedOpeningRunnerError, match="is not the checked"):
        H.claim()


@pytest.mark.parametrize("case,match", [
    ("no_table", r"held-out threshold table .* required"),
    ("no_sha", r"held-out threshold table .* required"),
    ("dev_table", "development scope's frozen table"),
    ("sha", "sha256 differs from the pinned"),
    ("by_site", "is in the 'by_site_standard_only' form"),
    ("unfloored", "it is not flood_thresholds_final.csv"),
    ("missing_row", "has no row for 1"),
    ("extra_row", "has 1 STAID row"),
    ("area", "DRAIN_SQKM .* differs from basin_meta's"),
    ("huc02", "HUC02 '10' differs from basin_meta's '09'"),
    ("floor", "floored at 0.25 mm/h, but floor_mm_h is 0.5"),
    ("tier", "tier does not follow from n_usable"),
    ("unmapped_huc02", "HUC02 '99' is not covered by policy"),
    ("basin_file_other", "does not hold exactly the 250 held-out basins"),
    ("basin_file_short", "does not hold exactly the 250 held-out basins"),
    ("basin_file_repeated", "does not hold exactly the 250 held-out basins"),
    ("policy_edited", "selection_policy file .* differs from its recorded sha256"),
])
def test_holdout_claim_refuses_a_threshold_table_the_holdout_freeze_would_refuse(C, H, tmp_path, case, match):
    from src.baseline import wy_rotation_event_scores as ev
    kw = {}
    t = tmp_path / f"thr_{case}.csv"
    if case == "no_table":
        kw = {"holdout_threshold_table": None}
    elif case == "no_sha":
        kw = {"holdout_threshold_table_sha256": None}
    elif case == "dev_table":
        kw = {"threshold_table": C.threshold_table}
    elif case == "sha":
        kw = {"holdout_threshold_table_sha256": "0" * 64}
    elif case == "by_site":
        p, s = _csv(t, "STAID,n_usable,q2_m3s,q5_m3s\n" + "".join(f"{b},20,10,20\n" for b in H.ids))
        kw = {"holdout_threshold_table": p, "holdout_threshold_table_sha256": s}
    elif case == "unfloored":
        cols = [c for c in ev.FINAL_THRESHOLD_COLUMNS if c != "floor_mmh"]
        p, s = _final_threshold_table(t, H.ids, header=cols)
        kw = {"holdout_threshold_table": p, "holdout_threshold_table_sha256": s}
    else:
        table_kw = {"missing_row": {"drop": H.ids[:1]}, "extra_row": {"extra": ["09999999"]},
                    "area": {"area": 13.0}, "huc02": {"huc02": "10"}, "floor": {"floor": 0.25},
                    "tier": {"tier": ev.TIER_LOWER}}.get(case)
        if table_kw is not None:
            p, s = _final_threshold_table(t, H.ids, **table_kw)
            kw = {"holdout_threshold_table": p, "holdout_threshold_table_sha256": s}
        elif case == "unmapped_huc02":  # a HUC02 with no macro region in the selection policy
            bt, bs = H.basin_table(tmp_path, huc02="99", name="ho_info_99.csv")
            p, s = _final_threshold_table(t, H.ids, huc02="99")
            kw = {"holdout_table": bt, "holdout_table_sha256": bs, "holdout_threshold_table": p,
                  "holdout_threshold_table_sha256": s}
        elif case.startswith("basin_file"):
            ids = {"basin_file_other": FAKE_HO, "basin_file_short": H.ids[:-1],
                   "basin_file_repeated": H.ids + H.ids[:1]}[case]
            f = tmp_path / f"{case}.txt"
            f.write_text("".join(f"{b}\n" for b in ids), encoding="utf-8")
            kw = {"holdout_basin_file": f}
            # its own complete basin table, so the earlier checks pass and this check is the one refusing
            if case == "basin_file_other":
                kw.update(dict(zip(("holdout_table", "holdout_table_sha256"), _ho_table(tmp_path))))
            elif case == "basin_file_short":
                kw.update(dict(zip(("holdout_table", "holdout_table_sha256"),
                                   H.basin_table(tmp_path, name="ho_info_249.csv", ids=H.ids[:-1]))))
        elif case == "policy_edited":
            (C.dev_freeze_dir.parent / "policy.yaml").write_text("edited: 1\n", encoding="utf-8")
    from src.baseline import sealed_event_scores as se
    with pytest.raises((runner.SealedOpeningRunnerError, se.SealedEventScoresError), match=match):
        H.claim(**kw)
    assert not sealed.scope_root(STAGE, HO).exists() and not sealed.scope_root(STAGE, WY).exists()


def test_holdout_claim_checks_the_basin_file_before_the_attribute_checks(C, H, tmp_path):
    """Review 2026-12-16 NIT 1: a wrong basin file with the right basin information table is refused as a wrong
    basin file, before the attribute checks, and no gap-list draft is written for its basins."""
    f = tmp_path / "other.txt"
    f.write_text("".join(f"{b}\n" for b in FAKE_HO), encoding="utf-8")
    with pytest.raises(runner.SealedOpeningRunnerError, match="does not hold exactly the 250 held-out basins"):
        H.claim(holdout_basin_file=f)
    assert not runner.holdout_gap_list_draft_path(STAGE, HO).exists()
    assert not sealed.scope_root(STAGE, HO).exists()


@pytest.mark.parametrize("case,match", [
    ("missing", "held-out basin file .* cannot be read"),
    ("binary", "held-out basin file .* cannot be read"),
    ("threshold_binary", "would refuse it: UnicodeDecodeError"),
    ("threshold_bad_column", "would refuse it"),
])
def test_holdout_claim_refuses_malformed_inputs_plainly(C, H, tmp_path, case, match):
    """Review 2026-12-16 NIT 2: an unreadable or malformed input is refused with the runner's error, not a raw
    traceback."""
    kw = {}
    if case == "missing":
        kw = {"holdout_basin_file": tmp_path / "nope.txt"}
    elif case == "binary":
        f = tmp_path / "binary.txt"
        f.write_bytes(b"\xff\xfe\x00\x81not text")
        kw = {"holdout_basin_file": f}
    elif case == "threshold_binary":
        t = tmp_path / "binary.csv"
        t.write_bytes(b"\xff\xfe\x00\x81not text\n")
        kw = {"holdout_threshold_table": t, "holdout_threshold_table_sha256": _sha(t)}
    else:  # has_threshold is not a boolean column
        t, sha = _final_threshold_table(tmp_path / "badcol.csv", H.ids)
        t.write_text(t.read_text(encoding="utf-8").replace(",True,", ",maybe,", 1), encoding="utf-8")
        kw = {"holdout_threshold_table": t, "holdout_threshold_table_sha256": _sha(t)}
    with pytest.raises(runner.SealedOpeningRunnerError, match=match):
        H.claim(**kw)
    assert not sealed.scope_root(STAGE, HO).exists()


@pytest.mark.parametrize("manifest", [{}, {"constants": {}}, {"constants": {"floor_mm_h": "x"}},
                                      {"constants": {"floor_mm_h": 0.5}, "inputs": {}},
                                      {"constants": {"floor_mm_h": 0.5}, "inputs": {"selection_policy": {}}}])
def test_holdout_threshold_check_refuses_a_freeze_manifest_without_its_keys(H, tmp_path, manifest):
    from src.baseline import wy_rotation_event_scores as ev
    d = tmp_path / "devf"
    d.mkdir()
    (d / ev.FROZEN_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(runner.SealedOpeningRunnerError, match="no usable floor_mm_h or selection_policy"):
        runner.check_holdout_threshold_table(H.thr, H.thr_sha, H.ids, holdout_table=H.table,
                                             holdout_table_sha256=H.table_sha, dev_freeze_dir=d,
                                             dev_freeze_manifest_sha256=_sha(d / ev.FROZEN_MANIFEST))


def test_development_claim_refuses_the_holdout_threshold_arguments(C, H):
    with pytest.raises(runner.SealedOpeningRunnerError, match="apply to .* only"):
        C.step_claim(holdout_threshold_table=H.thr)
    with pytest.raises(runner.SealedOpeningRunnerError, match="apply to .* only"):
        C.step_claim(holdout_threshold_table_sha256=H.thr_sha)
    with pytest.raises(runner.SealedOpeningRunnerError, match="accepted lift share apply to .* only"):
        C.step_claim(holdout_accept_lift_share=0.04)
    assert not sealed.scope_root(STAGE, WY).exists()


def test_development_claim_unchanged_by_the_holdout_fix(C):
    """The WY2026 development path: the same contract, population and frozen table as before the fix."""
    out = C.step_claim()
    rec = json.loads((sealed.scope_root(STAGE, WY) / sealed.RECEIPT_NAME).read_text(encoding="utf-8"))
    assert rec["scope_contract_sha256"] == rec["dates_contract_sha256"] == C.contract["checksum_sha256"]
    trec = out["thresholds"]
    assert trec["table_sha256"] == _sha(C.threshold_table)
    assert trec["population_membership_sha256"] == sealed._membership_sha256(C.population)
    assert "holdout_threshold_check" not in out and "holdout_attribute_coverage" not in out
    assert {r["slot"] for r in out["run_folders"]} == {"dev_wy2026"}


# ----------------------------------------------------------------------------- held-out finalise under fix C1
# Decision log 2026-12-15 (C1) says the held-out opening reuses the finalise fix. These tests show how: the
# held-out claim commit already holds the fix, so finalise runs with the strict HEAD check (claim plus ledger,
# no amendment record); the rotation-year slot (each cycle its own year) keeps the frozen cut-off pair and the
# WY2026 slot (all cycles one year) takes the tolerant one. Synthetic score files only.

def _ho_cycle_slot(p):
    parts = Path(p).parts
    cyc = next(int(m.group(1)) for part in reversed(parts) if (m := re.fullmatch(r"c(\d)", part)))
    slot = next(s for s, d in w.SLOT_DIRS.items() if d in parts)
    return cyc, slot


def _ho_finalise_inputs(C, H, monkeypatch, *, ho26_lacks=None, base_values=None, ho26_unscored=None):
    """Claim the held-out scope, commit its ledger line alone, and write fake score files for both slots:
    rotation-year cycle k is water year 2020+k, the WY2026 slot is 2026 for every cycle with float noise.
    ``ho26_lacks``: cycle -> basins its scorer left out for area (G3) in the WY2026 slot; ``ho26_unscored``:
    cycle -> basins it left out that are not on its G3 list; ``base_values``: the observed variances."""
    receipt = H.claim()["receipt"]
    sealed.append_ledger_entry(sealed.scope_root(STAGE, HO) / sealed.RECEIPT_NAME)
    _git(C.repo, "add", sealed.LEDGER_REL)
    _git(C.repo, "commit", "-q", "-m", "ledger")
    rng = np.random.default_rng(7)
    base = base_values or {b: float(v) for b, v in zip(H.ids, rng.gamma(2.0, 0.3, size=len(H.ids)))}
    ho26_lacks = ho26_lacks or {}
    ho26_unscored = ho26_unscored or {}
    for slot in runner.scope_slots(HO):
        for k in runner.CYCLES:
            f = sealed.scope_staging_dir(STAGE, HO) / w.SLOT_DIRS[slot] / hs.SCORES_DIR / f"c{k}" / \
                hs.SUMMARY_TEMPLATE.format(cycle=k)
            f.parent.mkdir(parents=True)
            f.write_text("{}")

    def load(p):
        k, slot = _ho_cycle_slot(p)
        if slot == "holdout_wy2026":
            wy_, g3 = 2026, sorted(ho26_lacks.get(k, []))
            vals = {b: v * (1.0 + (0.0 if k == 1 else 2.5e-5 * np.sin(k + i))) for i, (b, v) in
                    enumerate(base.items()) if b not in g3 and b not in ho26_unscored.get(k, [])}
        else:
            wy_, g3, vals = 2020 + k, [], base
        rows = [{"basin_id": b, "water_year": wy_, "obs_var_mm_h": v, "cycle": k} for b, v in vals.items()]
        return {"cycle": k, "water_year": wy_, "gates": {"G3_area_excluded": g3}}, {"base_nse": rows}
    monkeypatch.setattr(wa, "_load_assessment", load)

    def compare(paths, work, *, require_all_cycles):
        got = {}
        for p in paths:  # frozen behaviour: one cut-off per cycle, keyed by water year, the last one kept
            k, _ = _ho_cycle_slot(p)
            got.update(wa._variance_thresholds({k: wa._load_assessment(p)[1]["base_nse"]}))
        out = {"s_variance_thresholds_mm2_per_h2": {str(y): v for y, v in got.items()}}
        Path(work).mkdir(parents=True)
        (Path(work) / "comparison.json").write_text(json.dumps(out))
        return out
    monkeypatch.setattr(wa, "compare_assessment", compare)
    monkeypatch.setattr(sealed, "verify_scope_for_scoring", lambda *a, **k: {"synthetic_scoring_record": 1})
    return receipt


def test_holdout_finalise_needs_no_amendment_and_takes_the_right_cut_off_check_per_slot(C, H, monkeypatch):
    from src.baseline import sealed_opening_finalise_amendment as fa
    _ho_finalise_inputs(C, H, monkeypatch, ho26_lacks={2: H.ids[:1]})
    out = runner.step_finalise(stage_id=STAGE, scope_id=HO, manifest=C.manifest, scoring_procedure=C.procedure)
    final = Path(out["final"])
    assert out["amendment_sha256"] is None and not (final / fa.AMENDMENT_NAME).exists()
    side = {slot: json.loads((final / w.SLOT_DIRS[slot] / hs.COMPARISON_DIR / hs.VARIANCE_SIDECAR_NAME).read_text())
            for slot in runner.scope_slots(HO)}
    assert side["holdout_wy2026"]["schema"] == fa.CUTOFF_SCHEMA  # tolerant, area-aware (A1, B1)
    assert side["holdout_wy2026"]["amendment"] is None
    assert side["holdout_wy2026"]["per_cycle"]["2"]["lacks_basins"] == H.ids[:1]
    assert side["holdout_rotation_year"].get("schema") != fa.CUTOFF_SCHEMA  # the frozen pair, as before
    assert sorted(side["holdout_rotation_year"]["by_water_year"]) == [str(2020 + k) for k in runner.CYCLES]


def _ho_sidecar(out, slot="holdout_wy2026"):
    return json.loads((Path(out["final"]) / w.SLOT_DIRS[slot] / hs.COMPARISON_DIR / hs.VARIANCE_SIDECAR_NAME)
                      .read_text())


def _tied_low_values(H):
    """The lowest 100 held-out basins share one observed variance, so leaving out a high basin barely moves
    the 10th percentile (only by each cycle's float noise)."""
    return {b: (0.5 if i < 100 else 1.0 + 0.01 * i) for i, b in enumerate(H.ids)}


def test_holdout_finalise_passes_with_no_side_changes_when_cycle_5_left_area_basins_out(C, H, monkeypatch):
    """Omri 2026-12-17, held-out question 2, record, do not stop (control 2026-12-17): cycle 5's scorer left
    basins out for area (on its own G3 list); its own cut-off stays the applied one, the cut-off over every basin
    (the missing ones filled from the other cycles) and the gap are recorded, and no scored basin falls on a
    different side of the two. The sealed sidecar names the basins; the return value counts only."""
    from src.baseline import sealed_opening_finalise_amendment as fa
    drop = H.ids[-2:]
    _ho_finalise_inputs(C, H, monkeypatch, ho26_lacks={5: drop}, base_values=_tied_low_values(H))
    out = runner.step_finalise(stage_id=STAGE, scope_id=HO, manifest=C.manifest, scoring_procedure=C.procedure)
    side = _ho_sidecar(out)
    fill = side[fa.LAST_CYCLE_FILL_KEY]
    assert fill["missing_basin_ids"] == sorted(drop) and fill["n_basins_missing"] == 2 and fill["cycle"] == 5
    assert 0 < fill["rel_gap"] <= fa.RTOL
    assert side["applied_from_cycle"] == 5 and side["per_cycle"]["5"]["lacks_basins"] == sorted(drop)
    assert side["applied_cutoff_mm2_per_h2"] == side["per_cycle"]["5"]["own_cutoff_mm2_per_h2"]  # cycle 5's own
    assert fill["applied_cutoff_mm2_per_h2"] == side["applied_cutoff_mm2_per_h2"]
    assert side["comparison_cutoff_mm2_per_h2"] == side["applied_cutoff_mm2_per_h2"]
    assert side["by_water_year"]["2026"]["n_basins"] == 250
    assert side["by_water_year"]["2026"]["n_basins_finite_variance"] == 250
    assert fill["n_basins_in_applied_cutoff"] == 248
    assert fill["cutoff_over_every_basin_filled_mm2_per_h2"] != fill["applied_cutoff_mm2_per_h2"]
    assert fill["n_basins_changing_side_between_the_two_cutoffs"] == 0
    assert fill["basins_changing_side_between_the_two_cutoffs"] == []
    assert out["last_cycle_area_excluded_fill"] == {
        "holdout_wy2026": {"n_basins_missing": 2, "rel_gap": fill["rel_gap"], "n_basins_changing_side": 0}}
    assert not any(b in json.dumps(out["last_cycle_area_excluded_fill"]) for b in H.ids)  # counts only
    assert fa.LAST_CYCLE_FILL_KEY not in _ho_sidecar(out, "holdout_rotation_year")  # the frozen pair, as before


def test_holdout_finalise_records_an_empty_fill_when_cycle_5_scored_every_basin(C, H, monkeypatch):
    from src.baseline import sealed_opening_finalise_amendment as fa
    _ho_finalise_inputs(C, H, monkeypatch, ho26_lacks={2: H.ids[:1]})
    out = runner.step_finalise(stage_id=STAGE, scope_id=HO, manifest=C.manifest, scoring_procedure=C.procedure)
    fill = _ho_sidecar(out)[fa.LAST_CYCLE_FILL_KEY]
    assert fill["n_basins_missing"] == 0 and fill["missing_basin_ids"] == [] and fill["rel_gap"] is None
    assert fill["n_basins_changing_side_between_the_two_cutoffs"] == 0
    assert out["last_cycle_area_excluded_fill"] == {
        "holdout_wy2026": {"n_basins_missing": 0, "rel_gap": None, "n_basins_changing_side": 0}}


def test_holdout_finalise_records_side_changes_and_does_not_refuse_when_the_two_cut_offs_differ(C, H, monkeypatch):
    """Question 2, record, do not stop: cycle 5 left out its lowest basin for area, which moves the 10th
    percentile by a whole step (about 3 %, far beyond 1e-4). Finalise no longer refuses: it applies cycle 5's own
    cut-off, records both cut-offs, the gap and the one basin on a different side of the two (in every cycle),
    and returns counts only. The full cycles are checked against the cut-off over every basin."""
    from src.baseline import sealed_opening_finalise_amendment as fa
    spaced = {b: 0.1 * (i + 1) for i, b in enumerate(H.ids)}
    _ho_finalise_inputs(C, H, monkeypatch, ho26_lacks={5: H.ids[:1]}, base_values=spaced)
    out = runner.step_finalise(stage_id=STAGE, scope_id=HO, manifest=C.manifest, scoring_procedure=C.procedure)
    assert (sealed.scope_root(STAGE, HO) / sealed.FINAL_NAME).exists()
    side = _ho_sidecar(out)
    fill = side[fa.LAST_CYCLE_FILL_KEY]
    assert fill["missing_basin_ids"] == [H.ids[0]] and fill["n_basins_missing"] == 1
    assert side["applied_cutoff_mm2_per_h2"] == side["per_cycle"]["5"]["own_cutoff_mm2_per_h2"]  # cycle 5's own
    assert fill["applied_cutoff_mm2_per_h2"] == pytest.approx(2.68, rel=1e-4)  # 10th pct of 0.2 .. 25.0
    assert fill["cutoff_over_every_basin_filled_mm2_per_h2"] == pytest.approx(2.59, rel=1e-4)  # of 0.1 .. 25.0
    assert fill["rel_gap"] > 100 * fa.RTOL
    assert fill["basins_changing_side_between_the_two_cutoffs"] == [H.ids[25]]  # obs variance 2.6
    assert fill["n_basins_changing_side_between_the_two_cutoffs"] == 1
    assert fill["basins_changing_side_between_the_two_cutoffs_by_cycle"] == {str(k): 1 for k in runner.CYCLES}
    for k in (1, 2, 3, 4):
        assert side["per_cycle"][str(k)]["rel_gap_to_cutoff_over_every_basin"] <= fa.RTOL
    assert out["last_cycle_area_excluded_fill"] == {
        "holdout_wy2026": {"n_basins_missing": 1, "rel_gap": fill["rel_gap"], "n_basins_changing_side": 1}}
    assert not any(b in json.dumps(out["last_cycle_area_excluded_fill"]) for b in H.ids)  # counts only


def test_holdout_finalise_refuses_when_cycle_5_missed_a_basin_not_on_its_area_list(C, H, monkeypatch):
    """Question 2 fires only when every basin cycle 5 lacks is on its own area-excluded list: one more missing
    basin (here with the tied values under which the area basin alone would pass) refuses as before."""
    from src.baseline import sealed_opening_finalise_amendment as fa
    _ho_finalise_inputs(C, H, monkeypatch, ho26_lacks={5: H.ids[-1:]}, ho26_unscored={5: H.ids[-2:-1]},
                        base_values=_tied_low_values(H))
    with pytest.raises(fa.SealedOpeningAmendmentError,
                       match=rf"cycle 5 did not score 1 basin.*not on its own area-excluded list.*{H.ids[-2]}"):
        runner.step_finalise(stage_id=STAGE, scope_id=HO, manifest=C.manifest, scoring_procedure=C.procedure)
    assert not (sealed.scope_root(STAGE, HO) / sealed.FINAL_NAME).exists()


def test_development_finalise_still_refuses_when_cycle_5_left_an_area_basin_out(C, monkeypatch):
    """The flag is the held-out scope's only: the development finalise refuses a cycle 5 that lacks its
    area-excluded basins exactly as before (decision B1), even where the held-out rule would pass."""
    from src.baseline import sealed_opening_finalise_amendment as fa
    from test_sealed_opening_finalise_amendment import (AREA, _amendment, _claimed_with_fix, _finalise_inputs,
                                                        _noisy)
    receipt, fix = _claimed_with_fix(C)
    _amendment(C, receipt, fix)
    values = {f"b{i:02d}": (0.5 if i < 40 else 1.0 + 0.01 * i) for i in range(58)}
    values.update({b: 2.0 for b in AREA})  # high: leaving them out barely moves the cut-off
    per = {c: _noisy(values, c) for c in range(1, 6)}
    for b in AREA:
        del per[5][b]
    _finalise_inputs(C, monkeypatch, per, {5: list(AREA)})
    calls = []
    real = fa.one_year_s_variance_cutoff
    monkeypatch.setattr(fa, "one_year_s_variance_cutoff", lambda *a, **k: calls.append(k) or real(*a, **k))
    with pytest.raises(fa.SealedOpeningAmendmentError, match="decision B1 needs it computed over every basin"):
        runner.step_finalise(stage_id=STAGE, scope_id=WY, manifest=C.manifest, scoring_procedure=C.procedure)
    assert calls == [{"fill_last_area_excluded": False}]
    assert real(["c1", "c2", "c3", "c4", "c5"], fill_last_area_excluded=True)[fa.LAST_CYCLE_FILL_KEY][
        "n_basins_missing"] == 2  # the same files would pass under the held-out rule


def _fa_at(commit: str):
    """The amendment module as committed at ``commit`` (before the held-out flag), loaded beside the live one."""
    import types
    try:
        src = subprocess.run(["git", "show", f"{commit}:./src/baseline/sealed_opening_finalise_amendment.py"],
                             cwd=TESTS.parent, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git cannot show the module at {commit}: {exc}")
    mod = types.ModuleType("src.baseline._fa_before_holdout_flag")
    mod.__package__ = "src.baseline"
    exec(compile(src, f"fa@{commit[:7]}", "exec"), mod.__dict__)
    return mod


FA_BEFORE_HOLDOUT_FLAG = "33aa02ac88379f37ac4b642734154e6bc9140df2"  # last commit of the module before the flag


def test_the_amendment_cut_off_with_the_flag_off_is_unchanged_from_its_committed_version(monkeypatch):
    """Condition 1 of the held-out question 2 change: with the flag off (the default, the development path) the
    record and every refusal equal those of the committed module before the flag, on the same fake files."""
    from src.baseline import sealed_opening_finalise_amendment as fa
    from test_sealed_opening_finalise_amendment import AREA, _fake, _noisy, _values, _wy2026_like
    old = _fa_at(FA_BEFORE_HOLDOUT_FLAG)
    paths = ["c1", "c2", "c3", "c4", "c5"]
    full = {c: _noisy(_values(), c) for c in range(1, 6)}
    cases = [(full, {}, paths), (*_wy2026_like(), paths), (*_wy2026_like(), ["c1", "c2", "c3", "c5", "c4"])]
    per, g3 = _wy2026_like()
    del per[2]["b10"]
    cases.append((per, g3, paths))
    per, g3 = _wy2026_like()
    per[3]["b20"] *= 1.01
    cases.append((per, g3, paths))
    outcomes = []
    for per, g3, order in cases:
        _fake(monkeypatch, per, g3=g3)
        got = []
        for fn in (old.one_year_s_variance_cutoff, fa.one_year_s_variance_cutoff,
                   lambda p: fa.one_year_s_variance_cutoff(p, fill_last_area_excluded=False)):
            try:
                got.append(("ok", json.dumps(fn(order), sort_keys=True)))
            except Exception as exc:  # noqa: BLE001 - the refusal text is compared
                got.append(("refused", str(exc)))
        assert got[0] == got[1] == got[2]
        outcomes.append(got[0][0])
    assert outcomes == ["ok", "ok", "refused", "refused", "refused"]
    assert AREA  # cycle 4 lacks the area basins in cases 2-5


def test_cli_prints_the_cycle_5_fill_as_counts_only():
    assert cli.fill_line("holdout_wy2026", {"n_basins_missing": 2, "rel_gap": 0.034,
                                            "n_basins_changing_side": 3}) == (
        "slot holdout_wy2026: cycle 5 lacked 2 area-excluded basin(s); its own S-variance cut-off applied; "
        "relative gap to the cut-off over every basin 0.034; scored basins on a different side of the two "
        "cut-offs (any model): 3; recorded, not a stop")
    assert "scored every held-out basin" in cli.fill_line(
        "holdout_wy2026", {"n_basins_missing": 0, "rel_gap": None, "n_basins_changing_side": 0})
    line = cli.fill_line("holdout_wy2026", {"n_basins_missing": 1, "rel_gap": None, "n_basins_changing_side": None})
    assert "every basin n/a;" in line and "(any model): n/a;" in line


def test_cli_lift_share_line_survives_a_table_with_no_threshold():
    none = {"share": None, "n_q2_lifted": 0, "n_with_threshold": 0, "limit": 0.03, "above_limit": False,
            "accepted_share": None}
    assert cli.lift_share_line(none).startswith("HELD-OUT 2-YEAR FLOOR LIFT SHARE: n/a (0 of 0 basins")


def test_cli_turns_a_finalise_cut_off_refusal_into_refuse(tmp_path, monkeypatch, capsys):
    """Review 2026-12-17 should-fix 1: the amendment module's refusals (the held-out question 2 one among
    them) end as REFUSE and exit code 2, not a traceback."""
    from src.baseline import sealed_opening_finalise_amendment as fa
    monkeypatch.setattr(runner, "load_manifest", lambda p: {})
    monkeypatch.setattr(runner, "load_scoring_procedure", lambda p: {})

    def finalise(**kw):
        raise fa.SealedOpeningAmendmentError("cut-offs differ beyond 0.0001")
    monkeypatch.setattr(runner, "step_finalise", finalise)
    assert cli.main(["finalise", "--stage-id", STAGE, "--scope", HO, "--manifest", str(tmp_path / "m.json"),
                     "--scoring-procedure", str(tmp_path / "p.json")]) == 2
    assert "REFUSE: cut-offs differ beyond 0.0001" in capsys.readouterr().out


def _alter(C, b, data=b"edited"):
    (C.v003 / "time_series" / f"{b}.nc").write_bytes(data)


@pytest.mark.parametrize("case,match", [
    ("identity", "approval names"), ("unread", "no slot reads them"), ("edited", "sha256 differs"),
    ("missing", "no NetCDF"), ("unlisted", "not in the package manifest"), ("no_manifest", "no package manifest"),
    ("gap_edited", "gap_timestamps.json sha256 differs"), ("gap_missing", "no gap-hour file at"),
    ("gap_unnamed", "names no gap-hour file")])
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
    elif case == "gap_edited":
        (C.v003 / "masks" / "gap_timestamps.json").write_text("{}")
    elif case == "gap_missing":
        (C.v003 / "masks" / "gap_timestamps.json").unlink()
    elif case == "gap_unnamed":
        mpath = C.v003 / runner.PACKAGE_MANIFEST_REL
        m = json.loads(mpath.read_text())
        del m["gap_timestamp_artifact"]
        mpath.write_text(json.dumps(m))
        pk["wy2026_package"]["sha256"] = hashlib.sha256(mpath.read_bytes()).hexdigest()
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
            (None, {"dev_wy2026": "other"}, "name a package not given"),
            ({"wy2026_package": {"manifest_sha256": sha, "files": {"x": good},
                                 "package_level_files": {"masks/gap_timestamps.json": "nope"}}}, None,
             "package_level_files")]:
        with pytest.raises(sealed.SealedScopeOpeningError, match=match):
            sealed.claim_scope_opening(**base, package_files=files, slot_packages=slots)
    assert not (sealed.scope_root(STAGE, WY) / sealed.RECEIPT_NAME).exists()


def test_event_score_inputs_name_the_package_files_in_the_receipt():
    m = json.loads(COMMITTED_MANIFEST.read_text())
    spec = w.event_score_inputs(m, stage_id=STAGE, slot="dev_wy2026")
    assert spec["package_files"]["receipt"] == spec["receipt"]
    assert "slot_packages" in spec["package_files"]["package"] and "dev_wy2026" in spec["package_files"]["package"]
    assert any("package_files" in item and "hour by hour" in item for item in spec["must_verify"])
    # review O2: the gap-hour file; choice 2 (Omri 2026-12-08): a temporary folder moved into place at the end
    assert "package_level_files" in spec["package_files"]
    assert any("gap_timestamps.json" in item and "package_level_files" in item for item in spec["must_verify"])
    assert "moved into place" in spec["rerun_rule"] and "exists" in spec["rerun_rule"]
    assert any("does not exist before writing" in item for item in spec["must_verify"])
    assert not any("holds no output file" in item for item in spec["must_verify"])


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
    C.commit_ledger()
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


# ----------------------------------------------------------------------------- review 2026-12-08: M1, M2, O3, O4

def _finalise(C):
    return runner.step_finalise(stage_id=STAGE, scope_id=WY, manifest=C.manifest, scoring_procedure=C.procedure)


def _cycle(C, factory, cycle=1):
    return runner.step_cycle(stage_id=STAGE, scope_id=WY, cycle=cycle, manifest=C.manifest,
                             scoring_procedure=C.procedure, tester_factory=factory, project_root=PROJECT_ROOT)


def test_m1_head_must_be_the_claim_commit_plus_the_ledger_commit(C):
    out = C.step_claim()
    receipt = out["receipt"]
    # no ledger commit yet: HEAD is the claim commit, but the ledger does not hold the line
    for step in (_finalise, lambda c: _cycle(c, None)):
        with pytest.raises(runner.SealedOpeningRunnerError, match="does not hold this receipt's line"):
            step(C)
    # a ledger commit holding another line refuses too
    C.commit_ledger(out["ledger_line"].replace(receipt["claimed_at_utc"], "2000-01-01T00:00:00Z"))
    with pytest.raises(runner.SealedOpeningRunnerError, match="does not hold this receipt's line"):
        runner.check_head_is_claim_plus_ledger(receipt)
    _git(C.repo, "reset", "-q", "--hard", receipt["expected_commit"])  # the temporary repository only
    C.commit_ledger()
    got = runner.check_head_is_claim_plus_ledger(receipt)
    assert got["changed"] == [sealed.LEDGER_REL] and got["claim_commit"] == C.head
    with pytest.raises(runner.SealedOpeningRunnerError, match="cycle score files missing"):  # past the check
        _finalise(C)
    # any other committed change after the claim refuses, even a document
    (C.repo / "docs" / "note.md").write_text("a note\n")
    _git(C.repo, "add", "docs/note.md")
    _git(C.repo, "commit", "-q", "-m", "a note")
    for step in (_finalise, lambda c: _cycle(c, None)):
        with pytest.raises(runner.SealedOpeningRunnerError, match=r"1 file\(s\) other than the ledger.*docs/note.md"):
            step(C)


def test_m2_cycle_refuses_an_unfinished_claim_before_any_evaluation(C, monkeypatch):
    freeze = sealed.freeze_scope_thresholds
    monkeypatch.setattr(sealed, "freeze_scope_thresholds", lambda *a, **k: {})  # a claim that stopped early
    C.step_claim()
    monkeypatch.setattr(sealed, "freeze_scope_thresholds", freeze)
    C.commit_ledger()
    calls = []

    def factory(d):
        calls.append(d)
        return FakeTester(d)

    root = sealed.scope_root(STAGE, WY)
    with pytest.raises(runner.SealedOpeningRunnerError, match="thresholds were never frozen"):
        _cycle(C, factory)
    freeze(STAGE, WY, table_path=C.threshold_table, basin_ids=C.population)
    other = next(r for r in C.runs if r["cycle"] == 2)
    (C.run_dir(other) / "config.yml").unlink()  # a run folder of another cycle the claim did not finish
    with pytest.raises(runner.SealedOpeningRunnerError, match="claim step did not finish.*no config.yml"):
        _cycle(C, factory)
    assert calls == [] and not list(root.rglob("*_results.p")) and sealed.scoring_records(STAGE, WY) == []


def test_m2_cycle_checks_every_run_folder_before_evaluating(C, monkeypatch):
    C.step_claim()
    C.commit_ledger()
    runs = [r for r in C.runs if r["cycle"] == 1]
    checked, calls = [], []

    def check(run_dir, *, run, **kw):
        checked.append(run["run_id"])
        if run["run_id"] == runs[-1]["run_id"]:
            raise runner.SealedOpeningRunnerError("synthetic refusal of the last run folder")
        return {}, object()

    monkeypatch.setattr(runner, "check_run_folder_for_evaluation", check)
    with pytest.raises(runner.SealedOpeningRunnerError, match="synthetic refusal"):
        _cycle(C, lambda d: calls.append(d) or FakeTester(d))
    assert checked == [r["run_id"] for r in runs] and calls == []  # nothing evaluated before every check passed
    assert sealed.scoring_records(STAGE, WY) == []


def test_o3_scoring_record_names_are_unique_and_order_is_by_time(proj, monkeypatch):
    rec = {"verified_at_utc": "2026-12-14T09:00:00Z", "host": "moriah gpu/01", "pid": 7,
           "slurm_job_id": "4711", "slurm_array_task_id": "3"}
    a, b = sealed.scoring_record_name(rec), sealed.scoring_record_name(rec)
    assert a != b and a.startswith("2026-12-14T090000Z_moriah-gpu-01_4711_3_7_") and a.endswith(".json")
    assert sealed.scoring_record_name(dict(rec, slurm_job_id=None, slurm_array_task_id="")).startswith(
        "2026-12-14T090000Z_moriah-gpu-01_-_-_7_")
    rec_dir = sealed.scope_root(STAGE, WY) / sealed.SCORING_RECORDS_DIR
    rec_dir.mkdir(parents=True)
    # file-name order is the reverse of time order: the records come back by time
    (rec_dir / "a.json").write_text(json.dumps({"verified_at_utc": "2026-12-14T09:00:05Z", "n": 2}))
    (rec_dir / "b.json").write_text(json.dumps({"verified_at_utc": "2026-12-14T09:00:01Z", "n": 1}))
    assert [r["n"] for r in sealed.scoring_records(STAGE, WY)] == [1, 2]


def _git_bash():
    """Git for Windows' bash (or bash on a POSIX host); None if there is none.
    The Windows System32 bash is WSL, which cannot see this environment."""
    if os.name != "nt":
        return shutil.which("bash")
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        return found
    git = shutil.which("git")
    if git is None:
        return None
    for top in Path(git).resolve().parents[:3]:  # git.exe in <Git>/cmd, <Git>/bin or <Git>/mingw64/bin
        for cand in (top / "bin" / "bash.exe", top / "usr" / "bin" / "bash.exe"):
            if cand.is_file():
                return str(cand)
    return None


@pytest.mark.parametrize("name,value", [("MANIFEST", "a,b.json"), ("PROCEDURE", "p*.json"),
                                        ("CLAIM_ARGS", "--approval a?.json")])
def test_o4_submit_refuses_commas_and_glob_characters(name, value):
    bash = _git_bash()
    if bash is None:
        pytest.skip("no Git bash on this host")
    env = dict(os.environ, PHASE="claim", STAGE_ID="stage1", SCOPE="wy2026_development", MANIFEST="m.json",
               PROCEDURE="p.json", EXPECTED_COMMIT="a" * 40, CLAIM_ARGS="--approval a.json")
    env[name] = value
    out = subprocess.run([bash, "scripts/sealed_opening_submit.sh"], cwd=PROJECT_ROOT, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 2 and f"REFUSE: {name} holds a comma, * or ?" in out.stdout


def test_o5_submit_labels_its_sha_lines_as_a_log_only():
    text = (PROJECT_ROOT / "scripts" / "sealed_opening_submit.sh").read_text(encoding="utf-8")
    label = text.index("log line only; each step checks the procedure's files itself")
    assert label < text.index("sha256sum scripts/sealed_opening.sbatch")
    sbatch = (PROJECT_ROOT / "scripts" / "sealed_opening.sbatch").read_text(encoding="utf-8")
    assert sbatch.index("set -f") < sbatch.index("RUN+=(${CLAIM_ARGS}") < sbatch.index("set +f")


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


def _cutoff_files(monkeypatch, per_cycle, water_year=None):
    """Fake score files: cycle -> {basin: obs variance}; the real
    _variance_thresholds is used."""
    def load(p):
        c = int(p.name)
        wy_ = water_year(c) if water_year else 2026
        rows = [{"basin_id": b, "water_year": wy_, "obs_var_mm_h": v} for b, v in per_cycle[c].items()]
        return {"cycle": c, "water_year": wy_}, {"base_nse": rows}
    monkeypatch.setattr(wa, "_load_assessment", load)


def test_o1_one_s_variance_cutoff_for_all_five_cycles_whatever_the_order(monkeypatch):
    rng = np.random.default_rng(7)
    values = {f"b{i:02d}": float(v) for i, v in enumerate(rng.gamma(2.0, 0.3, size=40))}
    values["b00"] = float("nan")  # a non-finite variance is left out of the percentile
    _cutoff_files(monkeypatch, {c: dict(values) for c in range(1, 6)})
    want = float(np.percentile([v for v in values.values() if np.isfinite(v)], wa.S_VARIANCE_PERCENTILE))
    recs = [hs.s_variance_cutoff([str(c) for c in order])
            for order in ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [3, 1, 5, 2, 4])]
    assert recs[0] == recs[1] == recs[2]
    y = recs[0]["by_water_year"]["2026"]
    assert y["cycles"] == [1, 2, 3, 4, 5] and y["cutoff_mm2_per_h2"] == want
    assert y["n_basins"] == 40 and y["n_basins_finite_variance"] == 39
    assert "Yes, one cut-off" in recs[0]["method"] and "computed once" in recs[0]["method"]
    # every cycle on its own gives the same value, so the frozen comparison (last cycle wins) uses it
    for c in range(1, 6):
        rows = [{"basin_id": b, "water_year": 2026, "obs_var_mm_h": v} for b, v in values.items()]
        assert wa._variance_thresholds({c: rows}) == {2026: want}
    # the S-years variant is empty on a WY2026 slot, and the record says so
    sv = recs[0]["s_years_variant"]
    assert sv["applicable"] is False and sv["slot_water_years"] == [2026] and "not applicable" in sv["note"]
    # the comparison must carry exactly that cut-off (under the key the frozen comparison writes)
    import inspect
    assert '"s_variance_thresholds_mm2_per_h2": {str(k): v' in inspect.getsource(wa.compare_assessment)
    hs.check_comparison_cutoff({"s_variance_thresholds_mm2_per_h2": {"2026": want}}, recs[0])
    with pytest.raises(hs.SealedOpeningHourScoresError, match="single cut-off"):
        hs.check_comparison_cutoff({"s_variance_thresholds_mm2_per_h2": {"2026": want * 2}}, recs[0])


def test_o1_cutoff_refuses_cycles_that_disagree(monkeypatch):
    base = {"a": 0.1, "b": 0.2, "c": 0.3}
    _cutoff_files(monkeypatch, {1: dict(base), 2: dict(base, c=0.31)})
    with pytest.raises(hs.SealedOpeningHourScoresError, match="another observed variance"):
        hs.s_variance_cutoff(["1", "2"])
    with pytest.raises(hs.SealedOpeningHourScoresError, match="another observed variance"):
        hs.s_variance_cutoff(["2", "1"])
    _cutoff_files(monkeypatch, {1: dict(base), 2: {"a": 0.1, "b": 0.2}})
    with pytest.raises(hs.SealedOpeningHourScoresError, match="other basins"):
        hs.s_variance_cutoff(["1", "2"])


def test_o1_cutoff_on_the_rotation_year_slot_is_one_per_year(monkeypatch):
    # held-out rotation-year slot: each cycle its own year, so one cut-off per year from one cycle each
    _cutoff_files(monkeypatch, {c: {"a": 0.1 * c, "b": 0.2 * c, "c": 0.3 * c} for c in range(1, 6)},
                  water_year=lambda c: 2020 + c)
    rec = hs.s_variance_cutoff([str(c) for c in range(1, 6)])
    assert sorted(rec["by_water_year"]) == ["2021", "2022", "2023", "2024", "2025"]
    assert all(len(v["cycles"]) == 1 for v in rec["by_water_year"].values())
    assert rec["s_years_variant"]["applicable"] is True


# ----------------------------------------------------------------------------- readiness (W7)

def _nc(path: Path, start: str, n: int, *, dim="time", step="h"):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.array(np.arange(np.datetime64(start), np.datetime64(start) + n * np.timedelta64(1, step),
                           np.timedelta64(1, step)), dtype="datetime64[ns]")
    xr.Dataset({"x": ((dim,), np.zeros(n))}, coords={dim: t}).to_netcdf(path)


def _obs_nc(path: Path, start: str, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(values)
    t = np.arange(np.datetime64(start), np.datetime64(start) + n * np.timedelta64(1, "h"), np.timedelta64(1, "h"))
    xr.Dataset({"qobs_m3s": (("date",), np.asarray(values, dtype=np.float64))},
               coords={"date": t.astype("datetime64[ns]")}).to_netcdf(path)


def test_o6_training_windows_stop_before_wy2026():
    wins = readiness.training_windows()
    assert wins[0][0] == datetime(2020, 10, 14, 0) and wins[-1][1] == datetime(2025, 9, 30, 23)
    assert all(a <= b for a, b in wins) and all(b < datetime(2025, 10, 1) for _, b in wins)


def test_o6_training_window_flows_equal_changed_value_changed_nan(tmp_path):
    # 48 h: 24 training hours (WY2025's last day) then 24 WY2026 hours; only the first 24 are compared
    wins = [(datetime(2025, 9, 30, 0), datetime(2025, 9, 30, 23))]
    base = np.arange(48, dtype=np.float64) + 0.5
    base[[3, 30]] = np.nan
    old, new = tmp_path / "train", tmp_path / "wy2026"
    for b in ("00000001", "00000002", "00000003", "00000004"):
        _obs_nc(old / "time_series" / f"{b}.nc", "2025-09-30T00:00", base)
    _obs_nc(new / "time_series" / "00000001.nc", "2025-09-30T00:00", base)          # equal
    wy26 = base.copy()
    wy26[[25, 30]] = [99.0, 1.0]                                                      # WY2026 hours differ only
    _obs_nc(new / "time_series" / "00000002.nc", "2025-09-30T00:00", wy26)
    one = base.copy()
    one[5] += 0.25                                                                    # one changed value
    _obs_nc(new / "time_series" / "00000003.nc", "2025-09-30T00:00", one)
    gap = base.copy()
    gap[3], gap[7] = 3.5, np.nan                                                      # NaN moved
    _obs_nc(new / "time_series" / "00000004.nc", "2025-09-30T00:00", gap)
    cmp = lambda bs: readiness.compare_training_observations(new, old, bs, windows=wins)  # noqa: E731
    assert cmp(["00000001"]) == [] and cmp(["00000002"]) == []
    p = cmp(["00000003"])
    assert len(p) == 1 and "00000003: 1 differing hour(s)" in p[0] and "(0 where only one is NaN)" in p[0]
    assert "largest difference 0.25" in p[0]
    p = cmp(["00000004"])
    assert len(p) == 1 and "00000004: 2 differing hour(s)" in p[0] and "(2 where only one is NaN)" in p[0]
    assert "largest difference nan" in p[0]
    # a window the file does not hold, or a missing file, refuses
    late = [(datetime(2025, 9, 29, 0), datetime(2025, 9, 30, 23))]
    assert "not all in the file" in readiness.compare_training_observations(new, old, ["00000001"], windows=late)[0]
    assert "no NetCDF in the WY2026 package" in cmp(["00000009"])[0]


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


# ----------------------------------------------------------------------------- S1: held-out flags through Slurm
# The scripts hard-code Moriah paths, so these tests run only the command-building part of each script, cut out
# by its own text, in Git bash with the node-side pieces replaced (no fake executable files are needed).

_SHA = "a" * 64
_SHA2 = "b" * 64


def _bash_run(script: str, env: dict):
    bash = _git_bash()
    if bash is None:
        pytest.skip("no Git bash on this host")
    return subprocess.run([bash, "-c", script], env=dict(os.environ, **env), capture_output=True, text=True,
                          timeout=60, cwd=PROJECT_ROOT)


def _sbatch_command(step: str, extra: dict):
    text = (PROJECT_ROOT / "scripts" / "sealed_opening.sbatch").read_text(encoding="utf-8")
    start = text.index('case "${STEP}" in\n    event-scores-freeze) SUB=')
    end = text.index("T0=$(date +%s)")
    script = "set -euo pipefail\nSLURM_JOB_ID=1\n" + text[start:end] + 'printf "%s\\n" "${RUN[@]}"\n'
    env = {"STEP": step, "STAGE_ID": "stage1", "SCOPE": "wy2026_development", "MANIFEST": "m.json",
           "PROCEDURE": "p.json", "SLOT": "dev_wy2026", "DEV_FREEZE_DIR": "dfz", "DEV_FREEZE_SHA256": _SHA,
           "SLURM_CPUS_PER_TASK": "8"}
    for k in ("ACK", "HOLDOUT_TABLE", "HOLDOUT_TABLE_SHA256", "LIFT_SHARE_ACCEPTANCE",
              "LIFT_SHARE_ACCEPTANCE_SHA256"):
        env.setdefault(k, "")  # the shell sees "unset or empty" the same way for these
    env.update(extra)
    return _bash_run(script, env)


_DEV_FREEZE_CMD = ["scripts/sealed_opening_run.py", "event-scores", "freeze", "--stage-id", "stage1", "--scope",
                   "wy2026_development", "--manifest", "m.json", "--scoring-procedure", "p.json", "--slot",
                   "dev_wy2026", "--dev-freeze-dir", "dfz", "--dev-freeze-sha256", _SHA, "--workers", "8"]


def test_s1_sbatch_development_freeze_command_is_unchanged():
    out = _sbatch_command("event-scores-freeze", {})
    assert out.returncode == 0, out.stderr
    assert out.stdout.split("\n")[:-1] == _DEV_FREEZE_CMD


def test_s1_sbatch_development_score_command_is_unchanged():
    out = _sbatch_command("event-scores-score", {"ACK": _SHA2})
    assert out.returncode == 0, out.stderr
    assert out.stdout.split("\n")[:-1] == [
        *_DEV_FREEZE_CMD[:2], "score", *_DEV_FREEZE_CMD[3:-2], "--ack", _SHA2]


def test_s1_sbatch_forwards_holdout_and_acceptance_flags_on_the_freeze():
    out = _sbatch_command("event-scores-freeze", {
        "HOLDOUT_TABLE": "ho/table.csv", "HOLDOUT_TABLE_SHA256": _SHA2,
        "LIFT_SHARE_ACCEPTANCE": "acc.json", "LIFT_SHARE_ACCEPTANCE_SHA256": _SHA})
    assert out.returncode == 0, out.stderr
    assert out.stdout.split("\n")[:-1] == _DEV_FREEZE_CMD + [
        "--holdout-table", "ho/table.csv", "--holdout-table-sha256", _SHA2,
        "--lift-share-acceptance", "acc.json", "--lift-share-acceptance-sha256", _SHA]
    only_table = _sbatch_command("event-scores-freeze", {"HOLDOUT_TABLE": "t.csv", "HOLDOUT_TABLE_SHA256": _SHA2})
    assert "--lift-share-acceptance" not in only_table.stdout and "--holdout-table" in only_table.stdout


@pytest.mark.parametrize("extra", [{"HOLDOUT_TABLE": "t.csv"}, {"HOLDOUT_TABLE_SHA256": _SHA},
                                   {"LIFT_SHARE_ACCEPTANCE": "a.json"}, {"LIFT_SHARE_ACCEPTANCE_SHA256": _SHA},
                                   {"HOLDOUT_TABLE": "t.csv", "HOLDOUT_TABLE_SHA256": "xyz"}])
def test_s1_sbatch_refuses_half_a_pair_or_a_bad_sha(extra):
    out = _sbatch_command("event-scores-freeze", extra)
    assert out.returncode != 0 and out.stderr.strip()


def test_s1_sbatch_score_refuses_holdout_variables():
    out = _sbatch_command("event-scores-score", {"ACK": _SHA2, "HOLDOUT_TABLE": "t.csv"})
    assert out.returncode == 1 and "belong to the freeze only" in out.stderr


def _submit_export(phase: str, extra: dict):
    text = (PROJECT_ROOT / "scripts" / "sealed_opening_submit.sh").read_text(encoding="utf-8")
    start = text.index("    events-freeze|events-score)\n        EV=")
    end = text.index('    *) echo "REFUSE: PHASE')
    script = ('set -euo pipefail\nsbatch() { printf "%s\\n" "$@"; }\n'
              'EXPORT="ALL,EXPECTED_COMMIT=c"\ncase "${PHASE}" in\n' + text[start:end] + "esac\n")
    env = {"PHASE": phase, "SLOT": "dev_wy2026", "DEV_FREEZE_DIR": "dfz", "DEV_FREEZE_SHA256": _SHA, "ACK": _SHA2}
    if phase == "events-freeze":
        env["ACK"] = ""
    env.update(extra)
    return _bash_run(script, env)


def test_s1_submit_development_export_is_unchanged_and_forwards_optional_variables():
    base = f"ALL,EXPECTED_COMMIT=c,SLOT=dev_wy2026,DEV_FREEZE_DIR=dfz,DEV_FREEZE_SHA256={_SHA}"
    out = _submit_export("events-freeze", {})
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == [f"--export={base},STEP=event-scores-freeze", "scripts/sealed_opening.sbatch"]
    out = _submit_export("events-score", {})
    assert out.stdout.splitlines() == [f"--export={base},ACK={_SHA2},STEP=event-scores-score",
                                       "scripts/sealed_opening.sbatch"]
    out = _submit_export("events-freeze", {"HOLDOUT_TABLE": "t.csv", "HOLDOUT_TABLE_SHA256": _SHA2,
                                           "LIFT_SHARE_ACCEPTANCE": "a.json", "LIFT_SHARE_ACCEPTANCE_SHA256": _SHA})
    assert out.stdout.splitlines()[0] == (
        f"--export={base},HOLDOUT_TABLE=t.csv,HOLDOUT_TABLE_SHA256={_SHA2},LIFT_SHARE_ACCEPTANCE=a.json,"
        f"LIFT_SHARE_ACCEPTANCE_SHA256={_SHA},STEP=event-scores-freeze")


def test_s1_submit_refuses_holdout_variables_for_the_score_phase_and_commas():
    out = _submit_export("events-score", {"HOLDOUT_TABLE": "t.csv"})
    assert out.returncode == 2 and "belongs to PHASE=events-freeze only" in out.stdout
    bash = _git_bash()
    env = dict(os.environ, PHASE="events-freeze", STAGE_ID="stage1", SCOPE="spatial_holdout_nonca",
               MANIFEST="m.json", PROCEDURE="p.json", EXPECTED_COMMIT="a" * 40, HOLDOUT_TABLE="a,b.csv")
    r = subprocess.run([bash, "scripts/sealed_opening_submit.sh"], cwd=PROJECT_ROOT, env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "REFUSE: HOLDOUT_TABLE holds a comma" in r.stdout


def test_s1_claim_help_names_the_required_dev_freeze_dir():
    for name in ("sealed_opening.sbatch", "sealed_opening_submit.sh"):
        text = (PROJECT_ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "--slot-package/--dev-freeze-dir" in text
