"""Tests for the score-blind WY2026 opening preparation and the per-scope
openings of WY2026 and the held-out basins under one frozen scoring procedure (synthetic data only; no WY2026 or
held-out value exists or is read anywhere in this file)."""
from __future__ import annotations

import copy
import hashlib
import json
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

HOLDOUT_LIST = "/sci/x/config/stage1_baseline_splits_v001/spatial_holdout_nonca.txt"


def _make_source_run(root: Path, run: dict, contract: dict, *, weights=True) -> Path:
    src = Path(run["nh_run_dir"])
    cyc = next(c for c in contract["cycles"] if c["cycle"] == run["cycle"])
    cfg = {"experiment_name": run["run_id"], "flashnh_rotation_cycle": run["cycle"],
           "data_dir": "/data/stage1_scientific_package_v002", "run_dir": src.as_posix(),
           "train_dir": (src / "train_data").as_posix(), "img_log_dir": (src / "img_log").as_posix(),
           "test_basin_file": "/sci/x/development_train.txt", "seq_length": 120, **cyc["frozen_nh_dates"]}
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


def _magw_run(tmp_path, contract):
    # short synthetic id: the real long ids exceed the Windows path limit under the test temp dir
    return {"cycle": 2, "run_id": "arm2__cycle2__lam2", "family": "magw", "lambda": 2.0,
            "nh_run_dir": (tmp_path / "m" / "c2l2").as_posix(), "epochs": [10, 11]}


def _dev_root(tmp_path):
    return tmp_path / "o" / w.SCOPE_ID


def _ho_root(tmp_path):
    return tmp_path / "o" / w.HOLDOUT_SCOPE_ID


def test_run_folder_copies_verified_and_source_untouched(tmp_path):
    contract = w.build_opening_contract()
    run = _magw_run(tmp_path, contract)
    src = _make_source_run(tmp_path, run, contract)
    before = _tree_hashes(src)
    plan = w.opening_run_folder_plan(run, slot="dev_wy2026", scope_root=_dev_root(tmp_path),
                                     package_dir="/data/v003", opening_contract=contract,
                                     extra_config={"flashnh_wy2026_opening": "x.json"})
    rec = w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)
    dst = Path(plan["opening_dir"])
    assert dst == _dev_root(tmp_path) / "dev_wy2026" / "runs" / run["run_id"]
    assert rec["slot"] == "dev_wy2026" and rec["scope_id"] == w.SCOPE_ID
    assert _tree_hashes(src) == before
    assert sorted(rec["copied_sha256"]) == sorted(["model_epoch010.pt", "model_epoch011.pt", w.SCALER_FILE,
                                                   w.TRAIN_SEALING_RECEIPT, w.MAGNITUDE_WEIGHTS])
    for rel, sha in rec["copied_sha256"].items():
        assert sha256_path(dst / rel) == sha == sha256_path(src / rel)
    assert not (dst / "test").exists() and not (dst / "model_epoch004.pt").exists()
    cfg = yaml.safe_load((dst / "config.yml").read_text())
    assert cfg["test_start_date"] == "01/10/2025" and cfg["test_end_date"] == "30/09/2026"
    assert cfg["run_dir"] == dst.as_posix() and cfg["train_dir"] == (dst / "train_data").as_posix()
    assert cfg["img_log_dir"] == (dst / "img_log").as_posix() and cfg["data_dir"] == "/data/v003"
    assert cfg["flashnh_wy2026_opening"] == "x.json"
    orig = yaml.safe_load((src / "config.yml").read_text())
    for key in ("train_start_date", "train_end_date", "validation_start_date", "validation_end_date",
                "seq_length", "experiment_name", "flashnh_rotation_cycle", "test_basin_file"):
        assert cfg[key] == orig[key]
    with pytest.raises(w.Wy2026OpeningError, match="made once"):
        w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)


@pytest.mark.parametrize("slot,start,end,package", [
    ("holdout_rotation_year", None, None, "/data/stage1_scientific_package_v002"),
    ("holdout_wy2026", "01/10/2025", "30/09/2026", "/data/v003"),
])
def test_held_out_slots_rewrite_basins_and_dates_only(tmp_path, slot, start, end, package):
    contract = w.build_opening_contract()
    run = _magw_run(tmp_path, contract)
    src = _make_source_run(tmp_path, run, contract)
    plan = w.opening_run_folder_plan(run, slot=slot, scope_root=_ho_root(tmp_path), package_dir=package,
                                     opening_contract=contract, test_basin_file=HOLDOUT_LIST)
    rec = w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)
    dst = Path(plan["opening_dir"])
    assert dst == _ho_root(tmp_path) / slot / "runs" / run["run_id"] and rec["scope_id"] == w.HOLDOUT_SCOPE_ID
    cfg = yaml.safe_load((dst / "config.yml").read_text())
    orig = yaml.safe_load((src / "config.yml").read_text())
    frozen = next(c for c in contract["cycles"] if c["cycle"] == 2)["frozen_nh_dates"]
    assert cfg["test_basin_file"] == HOLDOUT_LIST and cfg["data_dir"] == package
    assert cfg["test_start_date"] == (start or frozen["test_start_date"])
    assert cfg["test_end_date"] == (end or frozen["test_end_date"])
    changed = sorted(k for k in set(cfg) | set(orig) if cfg.get(k) != orig.get(k))
    assert set(changed) <= {"test_basin_file", "data_dir", "run_dir", "train_dir", "img_log_dir",
                            "test_start_date", "test_end_date"}


def test_slot_plan_refuses_wrong_basins_scope_or_slot(tmp_path):
    contract = w.build_opening_contract()
    run = _magw_run(tmp_path, contract)
    kw = dict(package_dir="/v", opening_contract=contract)
    with pytest.raises(w.Wy2026OpeningError, match="needs test_basin_file"):
        w.opening_run_folder_plan(run, slot="holdout_wy2026", scope_root=_ho_root(tmp_path), **kw)
    with pytest.raises(w.Wy2026OpeningError, match="needs test_basin_file"):
        w.opening_run_folder_plan(run, slot="holdout_wy2026", scope_root=_ho_root(tmp_path),
                                  test_basin_file="/x/development_train.txt", **kw)
    with pytest.raises(w.Wy2026OpeningError, match="keeps the run's own"):
        w.opening_run_folder_plan(run, slot="dev_wy2026", scope_root=_dev_root(tmp_path),
                                  test_basin_file=HOLDOUT_LIST, **kw)
    with pytest.raises(w.Wy2026OpeningError, match="belongs to scope"):
        w.opening_run_folder_plan(run, slot="holdout_wy2026", scope_root=_dev_root(tmp_path),
                                  test_basin_file=HOLDOUT_LIST, **kw)
    with pytest.raises(w.Wy2026OpeningError, match="unknown evaluation slot"):
        w.opening_run_folder_plan(run, slot="california", scope_root=_dev_root(tmp_path), **kw)


def test_run_folder_refuses_missing_weights_and_wrong_config(tmp_path):
    contract = w.build_opening_contract()
    run = _magw_run(tmp_path, contract)
    src = _make_source_run(tmp_path, run, contract, weights=False)
    plan = w.opening_run_folder_plan(run, slot="dev_wy2026", scope_root=_dev_root(tmp_path), package_dir="/v003",
                                     opening_contract=contract)
    with pytest.raises(w.Wy2026OpeningError, match="missing"):
        w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)
    (src / w.MAGNITUDE_WEIGHTS).write_text("{}\n")
    cfg = yaml.safe_load((src / "config.yml").read_text())
    cfg["validation_start_date"] = "01/10/2024"
    (src / "config.yml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(w.Wy2026OpeningError, match="validation_start_date"):
        w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)
    assert not Path(plan["opening_dir"]).exists()


@pytest.mark.parametrize("key", ["train_start_date", "run_dir", "flashnh_split_contract", "test_end_date",
                                 "test_basin_file"])
def test_run_folder_plan_refuses_protected_extra_keys(tmp_path, key):
    contract = w.build_opening_contract()
    with pytest.raises(w.Wy2026OpeningError, match="protected"):
        w.opening_run_folder_plan(_magw_run(tmp_path, contract), slot="dev_wy2026", scope_root=_dev_root(tmp_path),
                                  package_dir="/v003", opening_contract=contract, extra_config={key: "x"})


def test_run_folder_refuses_overlap_with_source(tmp_path):
    contract = w.build_opening_contract()
    run = _magw_run(tmp_path, contract)
    _make_source_run(tmp_path, run, contract)
    plan = w.opening_run_folder_plan(run, slot="dev_wy2026", scope_root=Path(run["nh_run_dir"]) / w.SCOPE_ID,
                                     package_dir="/v003", opening_contract=contract)
    with pytest.raises(w.Wy2026OpeningError, match="overlap"):
        w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)


def test_base_run_needs_no_magnitude_weights(tmp_path):
    contract = w.build_opening_contract()
    run = {"cycle": 1, "run_id": "base__cycle1__lam0", "family": "base", "lambda": 0.0,
           "nh_run_dir": (tmp_path / "m" / "b1").as_posix(), "epochs": [4, 10]}
    _make_source_run(tmp_path, run, contract, weights=False)
    plan = w.opening_run_folder_plan(run, slot="dev_wy2026", scope_root=_dev_root(tmp_path), package_dir="/v003",
                                     opening_contract=contract)
    assert w.MAGNITUDE_WEIGHTS not in plan["required_files"]
    w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)


# --------------------------------------------------------------------------- event-score plug-in

@pytest.mark.parametrize("slot", sorted(w.EVALUATION_SLOTS))
def test_event_score_inputs_list_every_evaluation_per_slot(tmp_path, slot):
    m = w.build_checkpoint_manifest(*make_inputs(tmp_path))
    spec = w.event_score_inputs(m, out_root=tmp_path / "open", slot=slot)
    scope = w.EVALUATION_SLOTS[slot]["scope_id"]
    assert spec["manifest_sha256"] == m["checksum_sha256"] and spec["scope_id"] == scope
    assert spec["receipt"].endswith(sealed.RECEIPT_NAME)
    assert len(spec["predictions"]) == 39 and len({p["path"] for p in spec["predictions"]}) == 39
    assert spec["thresholds_record"].endswith(f"/{scope}/{sealed.THRESHOLDS_NAME}")
    assert all(f"/{scope}/{sealed.FINAL_NAME}/{slot}/runs/" in p["path"] and p["path"].endswith("test_results.p")
               for p in spec["predictions"])
    with pytest.raises(w.Wy2026OpeningError, match="unknown evaluation slot"):
        w.event_score_inputs(m, out_root=tmp_path, slot="pooled")


# --------------------------------------------------------------------------- per-scope openings, end to end

@pytest.fixture
def scopes(tmp_path):
    contracts = {w.SCOPE_ID: w.build_opening_contract(),
                 holdout.SCOPE_ID: holdout.build_holdout_scope_contract(PROJECT_ROOT)}
    manifest = w.build_checkpoint_manifest(*make_inputs(tmp_path / "inputs"))
    packages = {"wy2026_package": PACKAGE_SHA, "stage1_scientific_package_v002": "c" * 64}
    procedure = sealed.build_scoring_procedure(
        PROJECT_ROOT, stage_id="stage1", scoring_commit=COMMIT,
        scoring_files=["src/baseline/sealed_scope_opening.py", "src/baseline/wy2026_opening.py"],
        threshold_method={"synthetic": "test only"}, metric_spec={"id": "synthetic"},
        event_rule={"id": "synthetic"}, comparisons=["synthetic"], presentation={"reports": "per scope"})
    _write(tmp_path / "procedure.json", procedure)
    _write(tmp_path / "manifest.json", manifest)
    approvals = {}
    for sid, c in contracts.items():
        approvals[sid] = tmp_path / f"approval_{sid}.json"
        _write(approvals[sid], {"stage_id": "stage1", "scope_id": sid, "scope_contract_sha256": c["checksum_sha256"],
                                "manifest_sha256": manifest["checksum_sha256"],
                                "scoring_procedure_sha256": procedure["checksum_sha256"], "expected_commit": COMMIT,
                                "packages": packages, "approved_by": "Omri (synthetic test)",
                                "approved_at_utc": "2026-12-14T09:00:00Z"})

    def claim(sid):
        return sealed.claim_scope_opening(
            tmp_path / "stage1", scope_id=sid, stage_id="stage1", approval_path=approvals[sid],
            scope_contract=contracts[sid], manifest=manifest, scoring_procedure=procedure, repo_root=PROJECT_ROOT,
            expected_commit=COMMIT, packages=packages, job_id="1")

    return {"root": tmp_path / "stage1", "tmp": tmp_path, "contracts": contracts, "claim": claim}


def _open_one_scope(scopes, slot):
    sid = w.EVALUATION_SLOTS[slot]["scope_id"]
    receipt = scopes["claim"](sid)
    table = scopes["tmp"] / f"thresholds_{sid}.csv"
    table.write_text("basin,q2,q5\nsynthetic,1,2\n", encoding="utf-8")
    sealed.freeze_scope_thresholds(scopes["root"], sid, table_path=table)
    contract = scopes["contracts"][w.SCOPE_ID]
    run = _magw_run(scopes["tmp"], contract)
    if not Path(run["nh_run_dir"]).exists():
        _make_source_run(scopes["tmp"], run, contract)
    staging = sealed.scope_staging_dir(scopes["root"], sid)
    plan = w.opening_run_folder_plan(run, slot=slot, scope_root=staging, package_dir="/v003",
                                     opening_contract=contract,
                                     test_basin_file=HOLDOUT_LIST if sid == holdout.SCOPE_ID else None)
    w.materialise_opening_run_folder(plan, opening_contract=contract, run=run)
    rel = (Path(plan["opening_dir"]).relative_to(staging) / "config.yml").as_posix()
    sealed.finalise_scope_opening(scopes["root"], sid, outputs={rel: sha256_path(staging / rel)})
    return receipt


def test_wy2026_opens_first_and_the_held_out_scope_later_scored_identically(scopes):
    r1 = _open_one_scope(scopes, "dev_wy2026")
    assert r1["scope_id"] == w.SCOPE_ID and r1["n_evaluations"] == 39 and r1["earlier_openings_same_stage"] == {}
    assert not sealed.opening_state(scopes["root"], holdout.SCOPE_ID)["receipt"]
    r2 = _open_one_scope(scopes, "holdout_wy2026")
    assert set(r2["earlier_openings_same_stage"]) == {w.SCOPE_ID}
    assert r2["scoring_procedure_sha256"] == r1["scoring_procedure_sha256"]
    reports = {sid: sealed.scope_report(scopes["root"], sid) for sid in sealed.SEALED_SCOPES}
    assert reports[w.SCOPE_ID]["folder"] != reports[holdout.SCOPE_ID]["folder"]
    for r in reports.values():
        assert all((Path(r["folder"]) / f).is_file() for f in r["files"])
    for sid in sealed.SEALED_SCOPES:
        with pytest.raises(sealed.SealedScopeOpeningError, match="already opened"):
            scopes["claim"](sid)


# --------------------------------------------------------------------------- preflight script

def _preflight():
    import importlib.util
    spec = importlib.util.spec_from_file_location("wy2026_preflight",
                                                  PROJECT_ROOT / "scripts" / "wy2026_opening_preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_preflight_per_scope_state_and_scoring_procedure(scopes, capsys):
    mod = _preflight()
    root, tmp = str(scopes["root"]), str(scopes["tmp"])
    proc = str(scopes["tmp"] / "procedure.json")
    assert mod.main(["--out-root", root, "--open-scope", w.SCOPE_ID, "--scan-root", tmp,
                     "--scoring-procedure", proc]) == 0
    out = capsys.readouterr().out
    assert "evaluations 39" in out and "scope spatial_holdout_nonca" in out and "basins 250" in out
    assert "scoring files equal at this checkout" in out
    scopes["claim"](w.SCOPE_ID)
    assert mod.main(["--out-root", root, "--open-scope", w.SCOPE_ID]) == 2
    assert "REFUSE" in capsys.readouterr().out
    # the held-out scope may open later, but only with the same frozen scoring procedure
    assert mod.main(["--out-root", root, "--open-scope", holdout.SCOPE_ID]) == 2
    assert "DIFFERENT or unchecked" in capsys.readouterr().out
    # the committed manifest differs from this synthetic one: refused as a different scored set
    assert mod.main(["--out-root", root, "--open-scope", holdout.SCOPE_ID, "--scoring-procedure", proc]) == 2
    capsys.readouterr()
    assert mod.main(["--out-root", root, "--open-scope", holdout.SCOPE_ID, "--scan-root", tmp,
                     "--scoring-procedure", proc, "--manifest", str(scopes["tmp"] / "manifest.json")]) == 0
    assert "-> identical" in capsys.readouterr().out


def test_preflight_dry_run_plans_every_slot(tmp_path, capsys):
    mod = _preflight()
    assert mod.main(["--plan-root", str(tmp_path / "p"), "--wy2026-package", "/v003",
                     "--rotation-package", "/v002", "--holdout-basin-file", HOLDOUT_LIST]) == 0
    out = capsys.readouterr().out
    for slot in w.EVALUATION_SLOTS:
        assert out.count(f"  {slot} ") == 20
    assert not (tmp_path / "p").exists()
    assert mod.main(["--holdout-periods", "wy2026", "--plan-root", str(tmp_path / "p"), "--wy2026-package", "/v",
                     "--rotation-package", "/v", "--holdout-basin-file", HOLDOUT_LIST]) == 0
    assert "holdout_rotation_year" not in capsys.readouterr().out
