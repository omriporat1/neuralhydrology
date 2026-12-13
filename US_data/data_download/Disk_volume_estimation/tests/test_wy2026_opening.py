"""Tests for the score-blind WY2026 opening preparation and the per-scope
openings of WY2026 and the held-out basins under one frozen scoring procedure (synthetic data only; no WY2026 or
held-out value exists or is read anywhere in this file)."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.baseline import sealed_scope_opening as sealed
from src.baseline import spatial_holdout_opening as holdout
from src.baseline import wy2026_opening as w
from src.baseline import wy_rotation_split as split
from src.baseline.atomic_shard_store import sha256_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_MANIFEST = PROJECT_ROOT / "config" / "wy2026_opening_v001" / "checkpoint_manifest.json"
EVIDENCE = PROJECT_ROOT / ".scratch_local" / "wy_rotation_assessment_v001" / "evidence_job46935449"
COMMIT = "a" * 40
PACKAGE_SHA = "b" * 64

# Per cycle: base (nse, flood) epochs; per lambda (nse, flood) epochs -- the frozen stage-C picks.
FROZEN_EPOCHS = {
    1: {"base": (10, 4), "0.5": (12, 4), "2": (12, 7), "8": (11, 4)},
    2: {"base": (2, 7), "0.5": (8, 6), "2": (10, 11), "8": (10, 11)},
    3: {"base": (1, 8), "0.5": (7, 11), "2": (7, 11), "8": (7, 11)},
    4: {"base": (11, 6), "0.5": (8, 6), "2": (8, 8), "8": (11, 6)},
    5: {"base": (11, 5), "0.5": (11, 5), "2": (3, 9), "8": (6, 5)},
}
FROZEN_OVERALL = {1: ("0.5", "8"), 2: ("0.5", "8"), 3: ("0.5", "8"), 4: ("0.5", "2"), 5: ("0.5", "8")}


def _lam_tag(lam_key: str) -> str:
    return lam_key.replace(".", "p")


def _run_id(cycle: int, family: str, lam_key: str = "0") -> str:
    if family == "base":
        return f"flashnh_wy_rotation_baseline_v001__cycle{cycle}__L120__seedA967139__mf12x50000__attempt001"
    return (f"flashnh_wy_rotation_arm2_v001__cycle{cycle}__lam{_lam_tag(lam_key)}__L120__seedA967139"
            f"__mf12x50000__attempt001")


def _write(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    return sha256_path(path)


def _pick(rule, epoch, lam, run_id=None):
    p = {"rule": rule, "epoch": epoch, "lambda": lam, "value": 0.5, "n_candidates": 12, "n_tied": 1,
         "budget_edge": False, "strength_edge": False}
    if run_id is not None:
        p["run_id"] = run_id
    return p


def make_inputs(root: Path, epochs=FROZEN_EPOCHS, overall=FROZEN_OVERALL) -> tuple[Path, Path]:
    """Synthetic stage-C inputs and score-blind rechecks shaped like the real ones."""
    inputs_root, recheck_root = root / "out", root / "recheck"
    for cycle, e in epochs.items():
        inp = inputs_root / f"cycle{cycle}" / "inputs"
        base_id = _run_id(cycle, "base")
        base = {"cycle": cycle, "family": "base", "period": "validation", "budget_epochs": 12,
                "per_lambda_picks": {}, "runs": [{"lambda": 0.0, "run_id": base_id}],
                "picks": {"nse": _pick("nse", e["base"][0], 0.0, base_id),
                          "flood": _pick("flood", e["base"][1], 0.0, base_id)}}
        lams = ("0.5", "2", "8")
        per_lambda = {lk: {"nse": _pick("nse", e[lk][0], float(lk)), "flood": _pick("flood", e[lk][1], float(lk))}
                      for lk in lams}
        nse_l, flood_l = overall[cycle]
        magw = {"cycle": cycle, "family": "magw", "period": "validation", "budget_epochs": 12,
                "per_lambda_picks": per_lambda,
                "runs": [{"lambda": float(lk), "run_id": _run_id(cycle, "magw", lk)} for lk in lams],
                "picks": {"nse": _pick("nse", e[nse_l][0], float(nse_l), _run_id(cycle, "magw", nse_l)),
                          "flood": _pick("flood", e[flood_l][1], float(flood_l), _run_id(cycle, "magw", flood_l))}}
        files = {"checkpoint_picks_base.json": {"sha256": _write(inp / "checkpoint_picks_base.json", base)},
                 "checkpoint_picks_magw.json": {"sha256": _write(inp / "checkpoint_picks_magw.json", magw)}}
        _write(inp / "stage_c_inputs_manifest.json", {"cycle": cycle, "files": files})
        runs = {base_id: {"nh_run_dir": f"/moriah/{base_id}/runs/{base_id}_x",
                          "evaluated_epochs_stage_c": sorted(set(e["base"]))}}
        for lk in lams:
            rid = _run_id(cycle, "magw", lk)
            runs[rid] = {"nh_run_dir": f"/moriah/{rid}/runs/{rid}_x", "evaluated_epochs_stage_c": sorted(set(e[lk]))}
        _write(recheck_root / f"cycle{cycle}.json", {"cycle": cycle, "all_as_expected": True, "runs": runs})
    return inputs_root, recheck_root


# --------------------------------------------------------------------------- opening contract

def test_opening_contract_derives_from_frozen_split():
    c = w.build_opening_contract()
    assert w.verify_opening_contract(c) is c
    assert c["contract_id"] == "flashnh_wy2026_opening_v001"
    assert c["scope_id"] == w.SCOPE_ID == "wy2026_development" and w.SCOPE_ID in sealed.SEALED_SCOPES
    assert c["frozen_split_contract"]["checksum_sha256"] == w.FROZEN_SPLIT_CHECKSUM
    assert c["frozen_observation_upper_bound_utc"] == "2025-09-30T23:00:00Z"
    tp = c["test_period"]
    assert tp["nh_period"] == "test" and tp["observation_upper_bound_utc"] == "2026-09-30T23:00:00Z"
    assert tp["readable_observation_windows"] == [
        {"first_utc": "2025-10-01T00:00:00Z", "last_utc": "2026-09-30T23:00:00Z", "n_hours": 8760}]
    assert tp["admitted_target_windows"] == [
        {"first_utc": "2025-10-01T06:00:00Z", "last_utc": "2026-09-30T23:00:00Z", "n_hours": 8754}]
    frozen = split.build_split_contract()
    for oc, fc in zip(c["cycles"], frozen["cycles"]):
        assert oc["train_readable_observation_windows"] == fc["periods"]["train"]["readable_observation_windows"]
        assert oc["validation_readable_observation_windows"] == \
            fc["periods"]["validation"]["readable_observation_windows"]
        assert oc["frozen_nh_dates"] == fc["nh_dates"]
        assert oc["opening_nh_dates"]["test_start_date"] == "01/10/2025"
        assert oc["opening_nh_dates"]["test_end_date"] == "30/09/2026"
        assert oc["opening_nh_dates"]["train_start_date"] == fc["nh_dates"]["train_start_date"]
    # building it leaves the frozen contract unchanged
    assert split.build_split_contract() == frozen
    assert w.build_opening_contract() == c


def test_opening_contract_refuses_tampering():
    c = w.build_opening_contract()
    bad = copy.deepcopy(c)
    bad["test_period"]["observation_upper_bound_utc"] = "2027-09-30T23:00:00Z"
    with pytest.raises(w.Wy2026OpeningError, match="checksum"):
        w.verify_opening_contract(bad)
    resealed = w._with_checksum({k: v for k, v in bad.items() if k != "checksum_sha256"})
    with pytest.raises(w.Wy2026OpeningError, match="differs"):
        w.verify_opening_contract(resealed)


def test_opening_contract_refuses_a_non_frozen_split_contract():
    frozen = split.build_split_contract()
    bad = copy.deepcopy(frozen)
    bad["observation_upper_bound_utc"] = "2026-09-30T23:00:00Z"
    with pytest.raises(Exception):
        w.build_opening_contract(bad)


def test_training_exposure_no_cycle_reads_wy2026():
    rows = w.training_exposure_table()
    assert [r["cycle"] for r in rows] == [1, 2, 3, 4, 5]
    assert not any(r["wy2026_readable"] for r in rows)
    assert all(r["last_readable_observation_utc"] <= "2025-09-30T23:00:00Z" for r in rows)
    assert [r["wy2025_in_training"] for r in rows] == [True, True, True, False, False]
    assert [r["assessment_wy"] for r in rows] == [2021, 2022, 2023, 2024, 2025]


# --------------------------------------------------------------------------- checkpoint manifest

def test_manifest_from_synthetic_inputs(tmp_path):
    m = w.build_checkpoint_manifest(*make_inputs(tmp_path))
    assert (m["n_picks"], m["n_evaluations"], m["n_runs"]) == (50, 39, 20)
    w.verify_checkpoint_manifest(m)
    w.verify_checkpoint_manifest(m, inputs_root=tmp_path / "out", recheck_root=tmp_path / "recheck")
    c4_lam2 = [r for r in m["evaluations"] if r["cycle"] == 4 and "__lam2__" in r["run_id"]]
    assert len(c4_lam2) == 1 and c4_lam2[0]["epoch"] == 8
    assert c4_lam2[0]["roles"] == ["magw_flood", "magw_l2_flood", "magw_l2_nse"]
    assert all("value" not in r for r in m["evaluations"])
    roles = sorted(role for r in m["evaluations"] if r["cycle"] == 1 for role in r["roles"])
    assert roles == sorted(["base_nse", "base_flood", "magw_nse", "magw_flood",
                            *[f"magw_l{lk}_{rule}" for lk in ("0.5", "2", "8") for rule in ("nse", "flood")]])
    runs = w.runs_from_manifest(m)
    assert len(runs) == 20 and sum(len(r["epochs"]) for r in runs) == 39


def test_manifest_detects_tampering(tmp_path):
    m = w.build_checkpoint_manifest(*make_inputs(tmp_path))
    bad = copy.deepcopy(m)
    bad["evaluations"][0]["epoch"] = 3
    with pytest.raises(w.Wy2026OpeningError, match="checksum"):
        w.verify_checkpoint_manifest(bad)
    resealed = w._with_checksum({k: v for k, v in bad.items() if k != "checksum_sha256"})
    with pytest.raises(w.Wy2026OpeningError, match="rebuild"):
        w.verify_checkpoint_manifest(resealed, inputs_root=tmp_path / "out", recheck_root=tmp_path / "recheck")


def test_manifest_refuses_pick_record_not_pinned_by_stage_c(tmp_path):
    inputs_root, recheck_root = make_inputs(tmp_path)
    p = inputs_root / "cycle2" / "inputs" / "checkpoint_picks_magw.json"
    rec = json.loads(p.read_text())
    rec["picks"]["nse"]["value"] = 0.9
    p.write_text(json.dumps(rec))
    with pytest.raises(w.Wy2026OpeningError, match="not the stage-C input"):
        w.build_checkpoint_manifest(inputs_root, recheck_root)


def _rewrite_pinned(inputs_root: Path, cycle: int, family: str, mutate) -> None:
    inp = inputs_root / f"cycle{cycle}" / "inputs"
    p = inp / f"checkpoint_picks_{family}.json"
    rec = json.loads(p.read_text())
    mutate(rec)
    sha = _write(p, rec)
    man = json.loads((inp / "stage_c_inputs_manifest.json").read_text())
    man["files"][p.name]["sha256"] = sha
    _write(inp / "stage_c_inputs_manifest.json", man)


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(period="test"), "not from the checkpoint year"),
    (lambda r: r["picks"]["nse"].update(epoch=13), "outside 1..12"),
    (lambda r: r["picks"]["flood"].update(epoch=2), "not that lambda's own pick"),
    (lambda r: r["per_lambda_picks"].pop("2"), "not lambda"),
    (lambda r: r["picks"]["nse"].update(run_id=r["picks"]["nse"]["run_id"].replace("cycle3", "cycle4")),
     "not a cycle-3 run"),
])
def test_manifest_refuses_inconsistent_pick_records(tmp_path, mutate, match):
    inputs_root, recheck_root = make_inputs(tmp_path)
    _rewrite_pinned(inputs_root, 3, "magw", mutate)
    with pytest.raises(w.Wy2026OpeningError, match=match):
        w.build_checkpoint_manifest(inputs_root, recheck_root)


def test_manifest_refuses_picks_that_differ_from_stage_c_evaluations(tmp_path):
    inputs_root, recheck_root = make_inputs(tmp_path)
    p = recheck_root / "cycle5.json"
    rec = json.loads(p.read_text())
    rec["runs"][_run_id(5, "base")]["evaluated_epochs_stage_c"] = [5, 12]
    p.write_text(json.dumps(rec))
    with pytest.raises(w.Wy2026OpeningError, match="differ from the epochs stage C evaluated"):
        w.build_checkpoint_manifest(inputs_root, recheck_root)


def test_committed_manifest_is_the_frozen_scored_set():
    m = json.loads(COMMITTED_MANIFEST.read_text(encoding="utf-8"))
    w.verify_checkpoint_manifest(m)
    assert (m["n_picks"], m["n_evaluations"], m["n_runs"]) == (50, 39, 20)
    got = {}
    for r in w.runs_from_manifest(m):
        key = "base" if r["family"] == "base" else f"{r['lambda']:g}"
        got[(r["cycle"], key)] = tuple(r["epochs"])
    want = {(c, k): tuple(sorted(set(v))) for c, e in FROZEN_EPOCHS.items() for k, v in e.items()}
    assert got == want
    assert all(r["nh_run_dir"].startswith("/sci/labs/efratmorin/omripo/Flash-NH/") for r in m["evaluations"])


@pytest.mark.skipif(not (EVIDENCE / "out" / "cycle1" / "inputs").is_dir(),
                    reason="stage-C evidence is a gitignored local copy")
def test_committed_manifest_rebuilds_from_stage_c_evidence():
    m = json.loads(COMMITTED_MANIFEST.read_text(encoding="utf-8"))
    w.verify_checkpoint_manifest(m, inputs_root=EVIDENCE / "out",
                                 recheck_root=EVIDENCE / "scoreblind_recheck_job46965202")


# --------------------------------------------------------------------------- score-blind eligibility part

def test_history_valid_wy2026_from_gap_timestamps_only():
    gap = pd.Timestamp("2026-09-23 19:00")
    outside = pd.Timestamp("2027-03-01 00:00")
    h = w.wy2026_history_valid([gap.isoformat(), outside])
    assert h.info["first_issue_utc"] == "2025-10-01T00:00:00"
    assert h.info["last_issue_utc"] == "2026-09-30T17:00:00"
    assert h.info["n_issue_hours"] == 8754
    assert h.info["n_gap_hours_in_timeline"] == 1
    assert h.info["n_history_invalid_issue_hours"] == 120
    assert h.info["timeline_first_utc"] == "2025-09-26T01:00:00"  # 119 h warm-up before the first issue
    clean = w.wy2026_history_valid([])
    assert clean.info["n_history_invalid_issue_hours"] == 0


def test_history_valid_on_a_rotation_year_for_the_held_out_basins():
    contract = w.build_opening_contract()
    dates = w.slot_test_dates("holdout_rotation_year", 1, contract)
    assert dates == {k: contract["cycles"][0]["frozen_nh_dates"][k] for k in ("test_start_date", "test_end_date")}
    h = w.history_valid([], nh_dates=dates)
    # cycle 1 is frozen to start 14 Oct 2020; the warm-up is clipped at the package start, as in stage C
    assert h.info["first_issue_utc"] == "2020-10-14T00:00:00" and h.info["n_issue_hours"] == 8442
    assert h.info["warm_up_clipped_at_package_start"] and h.info["n_history_invalid_issue_hours"] == 119
    later = w.history_valid([], nh_dates=w.slot_test_dates("holdout_rotation_year", 2, contract))
    assert later.info["first_issue_utc"] == "2021-10-01T00:00:00" and later.info["n_history_invalid_issue_hours"] == 0
    with pytest.raises(w.Wy2026OpeningError, match="exactly the test dates"):
        w.history_valid([], nh_dates={"train_start_date": "01/10/2020", **dates})


# --------------------------------------------------------------------------- per-run, per-slot folders

DEV_LIST = PROJECT_ROOT / "config" / "stage1_baseline_splits_v001" / "development_train.txt"
NOW = datetime(2026, 12, 15, 10, tzinfo=timezone.utc)
WY, HO = w.SCOPE_ID, holdout.SCOPE_ID


def _git(repo, *args) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


class Opening:
    """A tiny temporary git project (the guard's project folder is patched to
    it) with synthetic scoring files, package folders, copies of the two frozen
    basin lists (ids only), the real scope contracts and a synthetic manifest."""

    def __init__(self, tmp_path, tmp_path_factory, monkeypatch):
        self.tmp = tmp_path
        self.repo = tmp_path_factory.mktemp("g") / "p"  # short: the fixed folders nest deep
        for rel, text in {"src/scores.py": "def score(): return 1\n", "src/events.py": "def ev(): return 2\n",
                          **{rel: f"# synthetic stand-in for {rel}\n" for rel in sealed.MIN_SCORING_FILES},
                          sealed.LEDGER_REL: "\t".join(sealed.LEDGER_COLUMNS) + "\n"}.items():
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_bytes(text.encode("utf-8"))
        _git(self.repo, "init", "-q")
        for key, value in (("user.name", "synthetic"), ("user.email", "synthetic@example.invalid"),
                           ("core.autocrlf", "false"), ("commit.gpgsign", "false")):
            _git(self.repo, "config", key, value)
        _git(self.repo, "add", "src", sealed.LEDGER_REL)
        _git(self.repo, "commit", "-q", "-m", "synthetic")
        monkeypatch.setattr(sealed, "_PROJECT_ROOT", self.repo)
        self.head = _git(self.repo, "rev-parse", "HEAD")
        lists = tmp_path / "lists"
        lists.mkdir()
        self.dev_list = lists / DEV_LIST.name
        shutil.copyfile(DEV_LIST, self.dev_list)
        self.holdout_list = lists / w.HOLDOUT_LIST_NAME
        shutil.copyfile(PROJECT_ROOT / holdout.HOLDOUT_LIST_PATH, self.holdout_list)
        self.v003, self.v002 = tmp_path / "pkgs" / "v003", tmp_path / "pkgs" / "v002"
        self.v003.mkdir(parents=True)
        self.v002.mkdir(parents=True)
        self.packages = {"wy2026_package": PACKAGE_SHA, "stage1_scientific_package_v002": "c" * 64}
        self.package_dirs = {"wy2026_package": str(self.v003), "stage1_scientific_package_v002": str(self.v002)}
        self.contract = w.build_opening_contract()
        self.contracts = {WY: self.contract, HO: holdout.build_holdout_scope_contract(PROJECT_ROOT)}
        self.manifest = w.build_checkpoint_manifest(*make_inputs(tmp_path / "inputs"))
        self.procedure = sealed.build_scoring_procedure(
            stage_id="stage1", scoring_commit=COMMIT, scoring_files=["src/scores.py", "src/events.py"],
            threshold_method={"synthetic": "test only"}, metric_spec={"id": "synthetic"},
            event_rule={"id": "synthetic", sealed.DEV_FREEZE_PIN_KEY: "f" * 64}, comparisons=["synthetic"],
            presentation={"reports": "per scope"})
        self.procedure_path = tmp_path / "procedure.json"
        _write(self.procedure_path, self.procedure)
        self.manifest_path = tmp_path / "manifest.json"
        _write(self.manifest_path, self.manifest)

    def approval(self, sid, **override):
        path = self.tmp / f"approval_{sid}.json"
        _write(path, {"stage_id": "stage1", "scope_id": sid,
                      "scope_contract_sha256": self.contracts[sid]["checksum_sha256"],
                      "manifest_sha256": self.manifest["checksum_sha256"],
                      "scoring_procedure_sha256": self.procedure["checksum_sha256"],
                      "expected_commit": self.head, "packages": self.packages,
                      "project_root": sealed._project_id(), "approved_by": "Omri (synthetic test)",
                      "approved_at_utc": "2026-12-14T09:00:00Z", **override})
        return path

    def claim(self, sid):
        approval = self.approval(sid)
        return sealed.claim_scope_opening(
            stage_id="stage1", scope_id=sid, approval_path=approval, scope_contract=self.contracts[sid],
            manifest=self.manifest, scoring_procedure=self.procedure, packages=self.packages,
            package_dirs=self.package_dirs, job_id="1", now=NOW)

    def source(self, run, **kw):
        kw.setdefault("basins", self.dev_list)
        return _make_source_run(run, self.contract, **kw)

    def plan(self, run, slot, **kw):
        kw.setdefault("package_dir", str(self.v002 if slot == "holdout_rotation_year" else self.v003))
        if w.EVALUATION_SLOTS.get(slot, {}).get("scope_id") == HO:
            kw.setdefault("test_basin_file", str(self.holdout_list))
        return w.opening_run_folder_plan(run, slot=slot, stage_id="stage1", opening_contract=self.contract, **kw)


@pytest.fixture
def O(tmp_path, tmp_path_factory, monkeypatch):
    return Opening(tmp_path, tmp_path_factory, monkeypatch)


def _make_source_run(run: dict, contract: dict, *, basins, weights=True) -> Path:
    src = Path(run["nh_run_dir"])
    cyc = next(c for c in contract["cycles"] if c["cycle"] == run["cycle"])
    cfg = {"experiment_name": run["run_id"], "flashnh_rotation_cycle": run["cycle"],
           "data_dir": "/data/stage1_scientific_package_v002", "run_dir": src.as_posix(),
           "train_dir": (src / "train_data").as_posix(), "img_log_dir": (src / "img_log").as_posix(),
           "test_basin_file": Path(basins).as_posix(), "seq_length": 120, **cyc["frozen_nh_dates"]}
    (src / "train_data").mkdir(parents=True)
    (src / "config.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for e in range(1, 13):
        (src / f"model_epoch{e:03d}.pt").write_bytes(f"weights {run['run_id']} {e}".encode())
    (src / w.SCALER_FILE).write_text("scaler: 1\n")
    (src / w.TRAIN_SEALING_RECEIPT).write_text("{}\n")
    if weights:
        (src / w.MAGNITUDE_WEIGHTS).write_text("{}\n")
    (src / "test" / "model_epoch004").mkdir(parents=True)
    (src / "test" / "model_epoch004" / "test_results.p").write_bytes(b"stage C result")
    return src


def _tree_hashes(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _magw_run(tmp_path):
    # short synthetic id and folder: the real long ids exceed the Windows path limit under the test temp dir
    return {"cycle": 2, "run_id": "arm2__cycle2__lam2", "family": "magw", "lambda": 2.0,
            "nh_run_dir": (tmp_path / "m" / "c2l2").as_posix(), "epochs": [10, 11]}


def _edited_list(src: Path, dst: Path) -> Path:
    """The same number of ids with the last one replaced (a wrong list)."""
    ids = [x.strip() for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    dst.write_text("\n".join([*ids[:-1], "99999999"]) + "\n", encoding="utf-8")
    return dst


def test_run_folder_copies_verified_and_source_untouched(O):
    O.claim(WY)
    run = _magw_run(O.tmp)
    src = O.source(run)
    before = _tree_hashes(src)
    plan = O.plan(run, "dev_wy2026", extra_config={"flashnh_wy2026_opening": "x.json"})
    rec = w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)
    dst = Path(plan["opening_dir"])
    assert dst == sealed.scope_staging_dir("stage1", WY) / "dev26" / "runs" / "c2_l2"
    assert dst.is_relative_to(O.repo / ".scratch_local" / "sealed_openings" / "stage1")
    assert rec["slot"] == "dev_wy2026" and rec["scope_id"] == WY and rec["stage_id"] == "stage1"
    assert _tree_hashes(src) == before
    assert sorted(rec["copied_sha256"]) == sorted(["model_epoch010.pt", "model_epoch011.pt", w.SCALER_FILE,
                                                   w.TRAIN_SEALING_RECEIPT, w.MAGNITUDE_WEIGHTS])
    for rel, sha in rec["copied_sha256"].items():
        assert sha256_path(dst / rel) == sha == sha256_path(src / rel)
    assert not (dst / "test").exists() and not (dst / "model_epoch004.pt").exists()
    cfg = yaml.safe_load((dst / "config.yml").read_text())
    assert cfg["test_start_date"] == "01/10/2025" and cfg["test_end_date"] == "30/09/2026"
    assert cfg["run_dir"] == dst.as_posix() and cfg["train_dir"] == (dst / "train_data").as_posix()
    assert cfg["img_log_dir"] == (dst / "img_log").as_posix() and cfg["data_dir"] == O.v003.resolve().as_posix()
    assert cfg["flashnh_wy2026_opening"] == "x.json"
    assert cfg["flashnh_sealed_opening"] == "dev_wy2026" and cfg["flashnh_sealed_opening_stage"] == "stage1"
    orig =yaml.safe_load((src / "config.yml").read_text())
    for key in ("train_start_date", "train_end_date", "validation_start_date", "validation_end_date",
                "seq_length", "experiment_name", "flashnh_rotation_cycle", "test_basin_file"):
        assert cfg[key] == orig[key]
    with pytest.raises(w.Wy2026OpeningError, match="made once"):
        w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)


@pytest.mark.parametrize("slot,start,end,folder", [
    ("holdout_rotation_year", None, None, "horot"),
    ("holdout_wy2026", "01/10/2025", "30/09/2026", "ho26"),
])
def test_held_out_slots_rewrite_basins_and_dates_only(O, slot, start, end, folder):
    O.claim(HO)
    run = _magw_run(O.tmp)
    src = O.source(run)
    plan = O.plan(run, slot)
    rec = w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)
    dst = Path(plan["opening_dir"])
    assert dst == sealed.scope_staging_dir("stage1", HO) / folder / "runs" / "c2_l2" and rec["scope_id"] == HO
    cfg = yaml.safe_load((dst / "config.yml").read_text())
    orig = yaml.safe_load((src / "config.yml").read_text())
    frozen = next(c for c in O.contract["cycles"] if c["cycle"] == 2)["frozen_nh_dates"]
    package = O.v002 if slot == "holdout_rotation_year" else O.v003
    assert cfg["test_basin_file"] == str(O.holdout_list) and cfg["data_dir"] == package.resolve().as_posix()
    assert cfg["test_start_date"] == (start or frozen["test_start_date"])
    assert cfg["test_end_date"] == (end or frozen["test_end_date"])
    changed = sorted(k for k in set(cfg) | set(orig) if cfg.get(k) != orig.get(k))
    assert set(changed) <= {"test_basin_file", "data_dir", "run_dir", "train_dir", "img_log_dir",
                            "test_start_date", "test_end_date", "flashnh_sealed_opening",
                            "flashnh_sealed_opening_stage"}
    assert cfg["flashnh_sealed_opening"] == slot and cfg["flashnh_sealed_opening_stage"] == "stage1"


def test_the_opening_key_is_rewritten_and_protected(O):
    O.claim(WY)
    run = _magw_run(O.tmp)
    O.source(run)
    assert {"flashnh_sealed_opening", "flashnh_sealed_opening_stage"} <= w.PROTECTED_CONFIG_KEYS
    with pytest.raises(w.Wy2026OpeningError, match="protected"):
        O.plan(run, "dev_wy2026", extra_config={"flashnh_sealed_opening": "holdout_wy2026"})
    with pytest.raises(w.Wy2026OpeningError, match="protected"):
        O.plan(run, "dev_wy2026", extra_config={"flashnh_sealed_opening_stage": "stage2"})
    assert O.plan(run, "dev_wy2026")["config_overrides"]["flashnh_sealed_opening"] == "dev_wy2026"


def test_a_plan_needs_the_claim_of_its_scope(O):
    run = _magw_run(O.tmp)
    with pytest.raises(sealed.SealedScopeOpeningError, match="no claimed opening"):
        O.plan(run, "dev_wy2026")
    O.claim(HO)
    with pytest.raises(sealed.SealedScopeOpeningError, match="no claimed opening"):
        O.plan(run, "dev_wy2026")
    O.plan(run, "holdout_wy2026")


def test_slot_plan_refuses_wrong_basins_or_slot(O):
    O.claim(WY)
    O.claim(HO)
    run = _magw_run(O.tmp)
    with pytest.raises(w.Wy2026OpeningError, match="needs test_basin_file"):
        O.plan(run, "holdout_wy2026", test_basin_file=None)
    with pytest.raises(w.Wy2026OpeningError, match="expected 250 unique basins"):
        O.plan(run, "holdout_wy2026", test_basin_file=str(O.dev_list))
    wrong = _edited_list(O.holdout_list, O.tmp / "lists" / "edited_holdout.txt")
    with pytest.raises(w.Wy2026OpeningError, match="membership sha256"):
        O.plan(run, "holdout_rotation_year", test_basin_file=str(wrong))
    with pytest.raises(w.Wy2026OpeningError, match="keeps the run's own"):
        O.plan(run, "dev_wy2026", test_basin_file=str(O.holdout_list))
    with pytest.raises(w.Wy2026OpeningError, match="unknown evaluation slot"):
        O.plan(run, "california")


def test_plan_refuses_a_package_folder_or_opening_contract_the_receipt_does_not_name(O):
    O.claim(WY)
    run = _magw_run(O.tmp)
    other = O.tmp / "pkgs" / "v004"
    other.mkdir()
    with pytest.raises(w.Wy2026OpeningError, match="is not one the"):
        O.plan(run, "dev_wy2026", package_dir=str(other))
    body = {k: v for k, v in O.contract.items() if k != "checksum_sha256"}
    another = w._with_checksum({**body, "contract_id": "flashnh_wy2026_opening_v002"})
    with pytest.raises(w.Wy2026OpeningError, match="is not the one the"):
        w.opening_run_folder_plan(run, slot="dev_wy2026", stage_id="stage1", package_dir=str(O.v003),
                                  opening_contract=another)


def test_development_slot_checks_the_runs_own_basin_list(O):
    O.claim(WY)
    for i, (basins, match) in enumerate([
            (O.holdout_list, "expected 2307 unique basins"),
            (_edited_list(O.dev_list, O.tmp / "lists" / "edited_dev.txt"), "membership sha256")]):
        run = dict(_magw_run(O.tmp), nh_run_dir=(O.tmp / "m" / f"d{i}").as_posix())
        O.source(run, basins=basins)
        plan = O.plan(run, "dev_wy2026")
        with pytest.raises(w.Wy2026OpeningError, match=match):
            w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)
        assert not Path(plan["opening_dir"]).exists()


def test_run_folder_refuses_missing_weights_and_wrong_config(O):
    O.claim(WY)
    run = _magw_run(O.tmp)
    src = O.source(run, weights=False)
    plan = O.plan(run, "dev_wy2026")
    with pytest.raises(w.Wy2026OpeningError, match="missing"):
        w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)
    (src / w.MAGNITUDE_WEIGHTS).write_text("{}\n")
    cfg = yaml.safe_load((src / "config.yml").read_text())
    cfg["validation_start_date"] = "01/10/2024"
    (src / "config.yml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(w.Wy2026OpeningError, match="validation_start_date"):
        w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)
    assert not Path(plan["opening_dir"]).exists()


@pytest.mark.parametrize("key", ["train_start_date", "run_dir", "flashnh_split_contract", "test_end_date",
                                 "test_basin_file"])
def test_run_folder_plan_refuses_protected_extra_keys(O, key):
    O.claim(WY)
    with pytest.raises(w.Wy2026OpeningError, match="protected"):
        O.plan(_magw_run(O.tmp), "dev_wy2026", extra_config={key: "x"})


def test_run_folders_only_inside_the_claimed_staging_folder(O):
    O.claim(WY)
    run = _magw_run(O.tmp)
    O.source(run)
    plan = O.plan(run, "dev_wy2026")
    for elsewhere in (O.tmp / "elsewhere" / "c2_l2", sealed.scope_staging_dir("stage1", WY)):
        with pytest.raises(w.Wy2026OpeningError, match="not inside the claimed staging folder"):
            w.materialise_opening_run_folder(dict(plan, opening_dir=elsewhere.as_posix()),
                                             opening_contract=O.contract, run=run)
    preview = w.preview_run_folder_plan(run, slot="dev_wy2026", stage_id="stage1", package_dir=str(O.v003),
                                        opening_contract=O.contract)
    assert preview["opening_dir"] == plan["opening_dir"] and preview["preview"]
    with pytest.raises(w.Wy2026OpeningError, match="preview plan"):
        w.materialise_opening_run_folder(preview, opening_contract=O.contract, run=run)
    assert not Path(plan["opening_dir"]).exists()


def test_run_folder_refuses_overlap_with_source(O):
    O.claim(WY)
    staging = sealed.scope_staging_dir("stage1", WY)
    run = dict(_magw_run(O.tmp), nh_run_dir=(staging / "dev26").as_posix())
    O.source(run)
    plan = O.plan(run, "dev_wy2026")
    with pytest.raises(w.Wy2026OpeningError, match="overlap"):
        w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)


def test_base_run_needs_no_magnitude_weights(O):
    O.claim(WY)
    run = {"cycle": 1, "run_id": "base__cycle1__lam0", "family": "base", "lambda": 0.0,
           "nh_run_dir": (O.tmp / "m" / "b1").as_posix(), "epochs": [4, 10]}
    O.source(run, weights=False)
    plan = O.plan(run, "dev_wy2026")
    assert w.MAGNITUDE_WEIGHTS not in plan["required_files"]
    assert plan["opening_dir"].endswith("/dev26/runs/c1_base")
    w.materialise_opening_run_folder(plan, opening_contract=O.contract, run=run)


# --------------------------------------------------------------------------- event-score plug-in

@pytest.mark.parametrize("slot", sorted(w.EVALUATION_SLOTS))
def test_event_score_inputs_list_every_evaluation_per_slot(tmp_path, slot):
    m = w.build_checkpoint_manifest(*make_inputs(tmp_path))
    spec = w.event_score_inputs(m, stage_id="stage1", slot=slot)
    scope = w.EVALUATION_SLOTS[slot]["scope_id"]
    root = sealed.scope_root("stage1", scope).as_posix()
    assert spec["manifest_sha256"] == m["checksum_sha256"] and spec["scope_id"] == scope
    assert spec["first_call"] == "sealed_scope_opening.verify_scope_for_scoring"
    assert spec["receipt"] == f"{root}/{sealed.RECEIPT_NAME}"
    assert spec["thresholds_record"] == f"{root}/{sealed.THRESHOLDS_NAME}"
    # question (f) = (b): after finalise, outputs once, beside (never inside) the opening folder
    assert spec["runs_after"].startswith("finalise_scope_opening")
    # choice 3 (Omri 2026-12-08): one folder per slot, its own record and temporary folder
    assert spec["event_scores_set_dir"] == f"{root}/{w.EVENT_SCORES_DIR}"
    assert spec["event_scores_dir"] == f"{root}/{w.EVENT_SCORES_DIR}/{w.SLOT_DIRS[slot]}"
    assert spec["event_scores_temp_dir"] == spec["event_scores_dir"] + w.EVENT_SCORES_TEMP_SUFFIX
    assert spec["event_scores_record"].startswith(spec["event_scores_dir"] + "/")
    assert not spec["event_scores_dir"].startswith(f"{root}/{sealed.FINAL_NAME}/")
    assert set(spec["event_scores_record_fields"]) == {"head", "procedure_sha256", "outputs_sha256"}
    assert len(spec["predictions"]) == 39 and len({p["path"] for p in spec["predictions"]}) == 39
    assert all(p["path"].startswith(f"{root}/{sealed.FINAL_NAME}/{w.SLOT_DIRS[slot]}/runs/c")
               and p["path"].endswith(sealed.PREDICTION_FILE_NAME) for p in spec["predictions"])
    with pytest.raises(w.Wy2026OpeningError, match="unknown evaluation slot"):
        w.event_score_inputs(m, stage_id="stage1", slot="pooled")


# --------------------------------------------------------------------------- per-scope openings, end to end

def _open_one_scope(O, slot):
    sid = w.EVALUATION_SLOTS[slot]["scope_id"]
    receipt = O.claim(sid)
    population = w._basin_list(O.holdout_list if sid == HO else O.dev_list)  # basin ids only
    table = O.tmp / f"thresholds_{sid}.csv"
    table.write_text("STAID,n_usable,q2_m3s,q5_m3s\n" + "".join(f"{b},20,1.0,2.0\n" for b in population[:5]),
                     encoding="utf-8")
    sealed.freeze_scope_thresholds("stage1", sid, table_path=table, basin_ids=population)
    run = _magw_run(O.tmp)
    if not Path(run["nh_run_dir"]).exists():
        O.source(run)
    w.materialise_opening_run_folder(O.plan(run, slot), opening_contract=O.contract, run=run)
    staging = sealed.scope_staging_dir("stage1", sid)
    # a crash here could be retried: what the opening wrote so far is all on the retry allow-list
    assert sealed._outputs_in_scope_folder(sealed.scope_root("stage1", sid)) == []
    outputs = {p.relative_to(staging).as_posix(): sha256_path(p) for p in staging.rglob("*") if p.is_file()}
    sealed.finalise_scope_opening("stage1", sid, outputs=outputs)
    sealed.verify_scope_for_scoring("stage1", sid, scoring_procedure=O.procedure, entry_point="tests.synthetic")
    return receipt


def test_wy2026_opens_first_and_the_held_out_scope_later_scored_identically(O):
    r1 = _open_one_scope(O, "dev_wy2026")
    assert r1["scope_id"] == WY and r1["n_evaluations"] == 39 and r1["earlier_openings_same_stage"] == {}
    assert not sealed.opening_state("stage1", HO)["receipt"]
    r2 = _open_one_scope(O, "holdout_wy2026")
    assert set(r2["earlier_openings_same_stage"]) == {WY}
    assert r2["scoring_procedure_sha256"] == r1["scoring_procedure_sha256"]
    reports = {sid: sealed.scope_report("stage1", sid) for sid in sealed.SEALED_SCOPES}
    assert reports[WY]["folder"] != reports[HO]["folder"]
    for r in reports.values():
        assert all((Path(r["folder"]) / f).is_file() for f in r["files"])
    for sid in sealed.SEALED_SCOPES:
        with pytest.raises(sealed.SealedScopeOpeningError, match="already opened"):
            O.claim(sid)


# --------------------------------------------------------------------------- preflight script

def _preflight():
    import importlib.util
    spec = importlib.util.spec_from_file_location("wy2026_preflight",
                                                  PROJECT_ROOT / "scripts" / "wy2026_opening_preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preflight_per_scope_state_and_scoring_procedure(O, capsys):
    mod = _preflight()
    proc = str(O.procedure_path)
    assert mod.main(["--open-scope", WY, "--scoring-procedure", proc]) == 0
    out = capsys.readouterr().out
    assert "evaluations 39" in out and "scope spatial_holdout_nonca" in out and "basins 250" in out
    assert "scoring files equal at this checkout" in out
    assert sealed.stage_root("stage1").as_posix() in out
    assert mod.main(["--open-scope", WY, "--scoring-procedure", proc, "--stage-id", "stage2"]) == 2
    assert "procedure is for stage1" in capsys.readouterr().out
    O.claim(WY)
    assert mod.main(["--open-scope", WY]) == 2
    assert "REFUSE" in capsys.readouterr().out
    # the held-out scope may open later, but only with the same frozen scoring procedure
    assert mod.main(["--open-scope", HO]) == 2
    assert "DIFFERENT or unchecked" in capsys.readouterr().out
    # the committed manifest differs from this synthetic one: refused as a different scored set
    assert mod.main(["--open-scope", HO, "--scoring-procedure", proc]) == 2
    capsys.readouterr()
    assert mod.main(["--open-scope", HO, "--scoring-procedure", proc, "--manifest", str(O.manifest_path)]) == 0
    assert "-> identical" in capsys.readouterr().out


def test_preflight_checks_the_approval_file_as_the_claim_will(O, capsys):
    """Review 2026-12-07: a clean preflight with ``--approval`` means the
    claim's approval check passes too (packages aside, checked at the claim)."""
    mod = _preflight()
    base = ["--open-scope", WY, "--scoring-procedure", str(O.procedure_path), "--manifest", str(O.manifest_path)]
    assert mod.main(base) == 0
    assert "approval file: not given" in capsys.readouterr().out
    assert mod.main([*base, "--approval", str(O.approval(WY))]) == 0
    assert "matches this launch, HEAD and project folder" in capsys.readouterr().out
    for field, value in [("project_root", "/another/clone"), ("expected_commit", "9" * 40),
                         ("scope_id", HO), ("scope_contract_sha256", "d" * 64)]:
        assert mod.main([*base, "--approval", str(O.approval(WY, **{field: value}))]) == 2
        assert "approval REFUSE: approval file" in (out := capsys.readouterr().out) and f"{field} is" in out
    # the same approval file the preflight passed is the one the claim accepts
    path = O.approval(HO)
    assert mod.main(["--open-scope", HO, "--scoring-procedure", str(O.procedure_path), "--manifest",
                     str(O.manifest_path), "--approval", str(path)]) == 0
    assert O.claim(HO)["scope_id"] == HO
    with pytest.raises(SystemExit):
        mod.main(["--open-scope", WY, "--approval", str(path)])


def test_preflight_dry_run_plans_every_slot(O, capsys):
    mod = _preflight()
    args = ["--wy2026-package", str(O.v003), "--rotation-package", str(O.v002),
            "--holdout-basin-file", str(O.holdout_list)]
    assert mod.main(args) == 0
    out = capsys.readouterr().out
    for slot, folder in w.SLOT_DIRS.items():
        assert out.count(f"  {slot} ") == 20 and out.count(f" {folder}/runs/c") == 20
    assert not sealed.stage_root("stage1").exists()
    assert mod.main(["--holdout-periods", "wy2026", *args]) == 0
    assert "holdout_rotation_year" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mod.main(args[:2])
