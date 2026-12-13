"""The sealed event-score entry (src/baseline/sealed_event_scores.py) on a fake finalised opening.

Build plan BUILD_PLAN_sealed_entry.md, section 7, items 2, 3, 6 (edges), 7, 8 and 10. Everything here is
made up in tmp_path: the receipt, the threshold record and table, the opening's outputs, the package, the
run folders and the development freeze. No real package, result file or sealed folder is read. The event
code itself (freeze, score_cycle, compare) is replaced by recording fakes; its slot mode is tested in
tests/test_wy_rotation_event_scores.py on the fixture world.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import sealed_event_scores as se
from src.baseline import sealed_opening_hour_scores as hs
from src.baseline import sealed_scope_opening as sealed
from src.baseline import sealed_slot_layout as w
from src.baseline import wy_rotation_event_scores as ev
from src.baseline import wy_rotation_scoring as sc
from src.baseline.atomic_shard_store import sha256_path

STAGE = "stage1"
POP = ["01000001", "01000002", "01000003"]
PROC_SHA = "p" * 64
DEV_FLOOR = 0.02
AREA_EDGES = [10.0, 100.0, 1000.0]
PKG = "pkg_test"


@pytest.fixture
def tmp_path(tmp_path_factory):
    """A short per-test folder: the fake opening's paths (``.scratch_local/sealed_openings/<stage>/<scope>/
    opening/<slot>/runs/<run>/test/model_epochNNN/test_results.p``) would pass the Windows path limit under
    pytest's per-test folder named after the test."""
    return tmp_path_factory.mktemp("r")


def _dump(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=1), encoding="utf-8")
    return path


def _bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _fake_sealing(run_dir, *, project_root=None):
    cfg = yaml.safe_load((Path(run_dir) / "config.yml").read_text(encoding="utf-8"))
    return SimpleNamespace(**cfg["fake_sealing"])


def _manifest():
    evals = [{"cycle": k, "run_id": f"run_c{k}", "family": "base", "lambda": None, "nh_run_dir": f"/nh/c{k}",
              "epoch": 3, "evaluation_id": f"run_c{k}@3", "roles": ["base"]} for k in se.CYCLES]
    return {"checksum_sha256": "m" * 64, "evaluations": evals}


def _dev_freeze(root: Path, *, table_sha: str, slot=None, edges=None, flashiness=None) -> tuple[Path, str]:
    d = root / "devfreeze"
    _bytes(d / ev.FROZEN_THRESHOLDS_JSON, b"{}")
    policy = _bytes(root / "policy.yaml", b"policy: 1\n")
    meta = _bytes(root / "basin_meta.csv", b"STAID,DRAIN_SQKM,HUC02,frac_snow\n")
    slope = _bytes(root / "slope.csv", b"STAID,SLOPE_PCT\n")
    m = {"schema": "flashnh_wy_rotation_event_freeze_manifest",
         "inputs": {"thresholds": {"path": "dev_thresholds.csv", "sha256": table_sha},
                    "basin_meta": {"path": "basin_meta.csv", "sha256": sha256_path(meta)},
                    "selection_policy": {"path": "policy.yaml", "sha256": sha256_path(policy)},
                    "slope": {"path": "slope.csv", "sha256": sha256_path(slope), "column": "SLOPE_PCT"},
                    "flashiness": flashiness},
         "constants": {"floor_mm_h": DEV_FLOOR, "year_start_hours_are_gap": True,
                       "attribute_bin_edges": edges or {"area": AREA_EDGES, "slope": [1.0, 2.0, 3.0],
                                                        "flashiness": None}},
         "lift_check": {"accepted_share": 0.07},
         "outputs": {ev.FROZEN_THRESHOLDS_JSON: sha256_path(d / ev.FROZEN_THRESHOLDS_JSON)}}
    if slot is not None:
        m["slot"] = slot
    p = _dump(d / ev.FROZEN_MANIFEST, m)
    return d, sha256_path(p)


def _build(tmp_path: Path, monkeypatch, slot: str = "dev_wy2026", *, dev_table_same: bool = True):
    """A claimed, thresholds-frozen and finalised fake opening of the slot's scope, its package and a
    development freeze. Returns the arguments of the two jobs and the folders."""
    monkeypatch.setattr(sealed, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(nre, "read_run_rotation_sealing", _fake_sealing)
    scope = w.EVALUATION_SLOTS[slot]["scope_id"]
    root = sealed.scope_root(STAGE, scope)
    pkg = tmp_path / "package"
    files = {b: {"relative_path": f"time_series/{b}.nc", "sha256": sha256_path(_bytes(pkg / f"time_series/{b}.nc",
                                                                                     b.encode()))} for b in POP}
    gap = _bytes(pkg / "masks/gap_timestamps.json", b"[]")
    members = sealed._membership_sha256(POP)
    receipt = {"receipt_format": sealed.RECEIPT_FORMAT, "stage_id": STAGE, "scope_id": scope,
               "project_root": tmp_path.resolve().as_posix(), "manifest_sha256": "m" * 64,
               "scoring_procedure_sha256": PROC_SHA, "basin_population": {"count": len(POP), "membership_sha256": members},
               "package_dirs": {PKG: pkg.resolve().as_posix()},
               "package_files": {PKG: {"manifest_sha256": "k" * 64, "files": files,
                                       "package_level_files": {"masks/gap_timestamps.json": sha256_path(gap)}}},
               "slot_packages": {s: PKG for s, v in w.EVALUATION_SLOTS.items() if v["scope_id"] == scope}}
    ho_table = None
    if scope == w.HOLDOUT_SCOPE_ID:  # the pinned held-out basin information table and the claim's coverage record
        ho_table = _holdout_table(tmp_path / "holdout_basin_info.csv")
        sha = sha256_path(ho_table)
        receipt["holdout_attribute_coverage"] = {
            "area": {"path": ho_table.as_posix(), "sha256": sha, "column": se.HOLDOUT_AREA_COLUMN},
            "slope": {"path": ho_table.as_posix(), "sha256": sha, "column": se.HOLDOUT_SLOPE_COLUMN},
            "n_basins": len(POP), "missing": {"area": [], "slope": []}, "gap_list_sha256": None}
    receipt_path = _dump(root / sealed.RECEIPT_NAME, receipt)
    table = _bytes(root / sealed.THRESHOLDS_TABLE_NAME, b"STAID,q2\n01000001,1.0\n")
    trec = _dump(root / sealed.THRESHOLDS_NAME, {
        "receipt_sha256": sha256_path(receipt_path), "table_file": sealed.THRESHOLDS_TABLE_NAME,
        "table_sha256": sha256_path(table), "population_membership_sha256": members, "population_count": len(POP)})
    manifest = _manifest()
    final = root / sealed.FINAL_NAME
    sd = w.SLOT_DIRS[slot]
    for r in w.runs_from_manifest(manifest):
        k = int(r["cycle"])
        run = final / sd / "runs" / w.run_folder_name(r)
        sealing = {"contract_path": str(tmp_path / "contract.json"), "contract_id": "fake_contract",
                   "contract_checksum_sha256": "c" * 64, "cycle": k, "lead_hours": 1,
                   "nh_dates": {"test_start_date": "01/10/2025", "test_end_date": "30/09/2026"},
                   "opening": {"slot": slot, "test_basin_population": {"count": len(POP), "membership_sha256": members}}}
        _bytes(run / "config.yml", yaml.safe_dump({"data_dir": str(pkg), "seq_length": 120, "predict_last_n": 1,
                                                   "fake_sealing": sealing}).encode())
        _bytes(run / "test" / "model_epoch003" / sealed.PREDICTION_FILE_NAME, f"pickle c{k}".encode())
        sdir = final / sd / hs.SCORES_DIR / f"c{k}"
        elig = _bytes(sdir / hs.ELIGIBILITY_NAME, b"[]")
        _bytes(sdir / "c_base" / "per_basin_epoch003.json", b"{}")
        _dump(sdir / hs.SUMMARY_TEMPLATE.format(cycle=k), {
            "slot": slot, "cycle": k, "water_year": hs.slot_water_year(slot, k), "eligibility_sha256": sha256_path(elig),
            "population_basin_ids": list(POP), "sealing": hs.sealing_identity(SimpleNamespace(**sealing))})
    outputs = {p.relative_to(final).as_posix(): sha256_path(p) for p in sorted(final.rglob("*")) if p.is_file()}
    _dump(final / sealed.OUTPUTS_MANIFEST_NAME, {"scope_id": scope, "receipt_sha256": sha256_path(receipt_path),
                                                 "thresholds_sha256": sha256_path(trec), "outputs_sha256": outputs})
    dev_dir, dev_sha = _dev_freeze(tmp_path, table_sha=sha256_path(table) if dev_table_same else "d" * 64)
    calls: list[tuple] = []

    def verify(stage_id, scope_id, *, scoring_procedure, entry_point, now=None):
        calls.append(("verify", entry_point))
        return {"stage_id": stage_id, "scope_id": scope_id, "entry_point": entry_point, "procedure_sha256": PROC_SHA,
                "receipt_sha256": sha256_path(receipt_path), "thresholds_sha256": sha256_path(trec),
                "rescore": False, "head": "h" * 40}

    monkeypatch.setattr(sealed, "verify_scope_for_scoring", verify)
    args = {"stage_id": STAGE, "slot": slot, "manifest": manifest,
            "scoring_procedure": {"fake": True, "event_rule": {sealed.DEV_FREEZE_PIN_KEY: dev_sha}},
            "dev_freeze_dir": dev_dir, "dev_freeze_sha256": dev_sha}
    fargs = args if ho_table is None else {**args, "holdout_table_path": ho_table,
                                           "holdout_table_sha256": sha256_path(ho_table)}
    return SimpleNamespace(root=root, final=final, receipt=receipt_path, table=table, trec=trec, pkg=pkg,
                           args=args, fargs=fargs, ho_table=ho_table, calls=calls, paths=se.slot_paths(STAGE, slot),
                           sd=sd)


def _holdout_table(path: Path, rows=None) -> Path:
    """A fake held-out basin information table: the freeze's basin columns plus the slope, one row per basin."""
    rows = rows if rows is not None else [f"{b},{10.0 + i},02,0.1,{1.5 + i}" for i, b in enumerate(POP)]
    return _bytes(path, ("STAID,DRAIN_SQKM,HUC02,frac_snow,SLOPE_PCT\n" + "\n".join(rows) + "\n").encode())


def _fake_event_code(monkeypatch, *, fail_freeze=False, fail_score_cycle=None):
    """Recording fakes of ev.freeze / score_cycle / compare that write files like the real ones."""
    got = {"freeze": [], "score_cycle": [], "compare": []}

    def freeze(**kw):
        got["freeze"].append(kw)
        out = Path(kw["out_dir"])
        counts = _bytes(out / ev.FROZEN_COUNTS_CSV, b"line,group,cycle,n_events\n")
        if fail_freeze:
            raise RuntimeError("simulated crash in the freeze")
        th = _bytes(out / ev.FROZEN_THRESHOLDS_JSON, b"{}")
        m = {"schema": "flashnh_wy_rotation_event_freeze_manifest",
             "constants": {"floor_mm_h": kw["floor_mm_h"]}, "small_cells": [], "n_small_cells": 0, "n_cells": 1,
             "outputs": {ev.FROZEN_COUNTS_CSV: sha256_path(counts), ev.FROZEN_THRESHOLDS_JSON: sha256_path(th)},
             "slot": {**kw["slot"]["record"],
                      "water_years": {str(k): c["water_year"] for k, c in kw["slot"]["cycles"].items()}}}
        p = _dump(out / ev.FROZEN_MANIFEST, m)
        return {"manifest": m, "manifest_sha256": sha256_path(p)}

    def score_cycle(**kw):
        got["score_cycle"].append(kw)
        if fail_score_cycle is not None and kw["cycle"] == fail_score_cycle:
            raise RuntimeError("simulated crash in score_cycle")
        p = _dump(Path(kw["out_dir"]) / ev.SCORE_TEMPLATE.format(cycle=kw["cycle"]),
                  {"cycle": kw["cycle"], "slot": dict(kw["slot"]["record"])})
        return {"path": p, "sha256": sha256_path(p), "record": {}}

    def compare(**kw):
        got["compare"].append(kw)
        p = _dump(Path(kw["out_dir"]) / ev.COMPARISON_JSON, {"slot": dict(kw["slot"]["record"])})
        return {"record": {}, "sha256": sha256_path(p)}

    monkeypatch.setattr(ev, "freeze", freeze)
    monkeypatch.setattr(ev, "score_cycle", score_cycle)
    monkeypatch.setattr(ev, "compare", compare)
    return got


def _reader(**_kw):
    raise AssertionError("the fake event code never calls the reader")


def _forbid_reads(monkeypatch):
    for mod, name in ((sealed, "claimed_receipt"), (sealed, "_read_json"), (w, "event_score_inputs"),
                      (nre, "read_run_rotation_sealing"), (ev, "load_frozen"), (ev, "freeze"),
                      (ev, "score_cycle"), (ev, "compare"), (hs, "read_run_config")):
        monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail("something was read before the refusal"))


def _freeze(o, monkeypatch, **kw):
    return se.freeze_slot(**o.fargs, **kw)


def _score(o, ack, **kw):
    return se.score_slot(**o.args, ack_counts_sha256=ack, series_reader=kw.pop("series_reader", _reader), **kw)


# ----------------------------------------------------------------------------- refusals before any read

def test_unknown_slot_refuses_before_anything(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _forbid_reads(monkeypatch)
    monkeypatch.setattr(sealed, "verify_scope_for_scoring", lambda *a, **k: pytest.fail("verify was called"))
    for job in (lambda: se.freeze_slot(**{**o.args, "slot": "california"}),
                lambda: se.score_slot(**{**o.args, "slot": "california"}, ack_counts_sha256="a" * 64,
                                      series_reader=_reader)):
        with pytest.raises(se.SealedEventScoresError, match="unknown evaluation slot"):
            job()


def test_verify_is_the_first_call_and_its_refusal_stops_everything(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _forbid_reads(monkeypatch)

    def refuse(*a, **k):
        raise sealed.SealedScopeOpeningError("scoring files differ from the receipt's")

    monkeypatch.setattr(sealed, "verify_scope_for_scoring", refuse)
    with pytest.raises(sealed.SealedScopeOpeningError, match="scoring files differ"):
        se.freeze_slot(**o.fargs)
    with pytest.raises(sealed.SealedScopeOpeningError, match="scoring files differ"):
        _score(o, "a" * 64)
    assert not o.paths["temp"].exists() and not o.paths["final"].exists()


def test_the_real_verify_refuses_an_unclaimed_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(sealed, "_PROJECT_ROOT", tmp_path)
    _forbid_reads(monkeypatch)
    monkeypatch.setattr(sealed, "_read_json", lambda *a, **k: pytest.fail("read"))
    args = {"stage_id": STAGE, "slot": "holdout_wy2026", "manifest": _manifest(), "scoring_procedure": {},
            "dev_freeze_dir": tmp_path, "dev_freeze_sha256": "0" * 64}
    with pytest.raises(sealed.SealedScopeOpeningError, match="no claimed opening"):
        se.freeze_slot(**args)
    assert not (tmp_path / sealed.SCAN_DIR).exists()


def test_entry_points_are_named_in_the_scoring_record(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch)
    r = se.freeze_slot(**o.fargs)
    _score(o, r["counts_sha256"])
    assert o.calls == [("verify", se.ENTRY_FREEZE), ("verify", se.ENTRY_SCORE)]


def test_point_a_the_default_reader_runs_inside_the_finalised_opening_read_mode(tmp_path, monkeypatch):
    # Omri 2026-12-13 (interface point A, option (i)): the reviewed reader, inside the read mode that
    # check_opening_run_folder grants only for this job's scoring record; off again after the job
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    assert nre._FINALISED_READ_GRANT.get() is None  # the freeze reads no prediction
    seen = []
    fake_score_cycle = ev.score_cycle

    def score_cycle(**kw):
        seen.append(dict(nre._FINALISED_READ_GRANT.get() or {}))
        return fake_score_cycle(**kw)

    monkeypatch.setattr(ev, "score_cycle", score_cycle)
    se.score_slot(**o.args, ack_counts_sha256=ack)
    assert [kw["slot"]["series_reader"] for kw in got["score_cycle"]] == [sc.sealed_period_series] * len(se.CYCLES)
    scope = w.EVALUATION_SLOTS["dev_wy2026"]["scope_id"]
    assert [(g["stage_id"], g["scope_id"], g["scoring_record"]["entry_point"]) for g in seen] == \
        [(STAGE, scope, se.ENTRY_SCORE)] * len(se.CYCLES)
    assert nre._FINALISED_READ_GRANT.get() is None


def test_point_a_the_read_mode_ends_when_a_cycle_crashes(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch, fail_score_cycle=se.CYCLES[0])
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    with pytest.raises(RuntimeError, match="simulated crash in score_cycle"):
        se.score_slot(**o.args, ack_counts_sha256=ack)
    assert nre._FINALISED_READ_GRANT.get() is None


SLOPE_EDGES = [1.0, 2.0, 3.0]


@pytest.mark.parametrize("dev_change, match", [
    (dict(edges={"area": AREA_EDGES, "slope": None, "flashiness": None}), "no slope-bin edges"),
    (dict(edges={"area": None, "slope": SLOPE_EDGES, "flashiness": None}), "no area-bin edges"),
    (dict(flashiness={"path": "flash.csv", "sha256": "f" * 64, "column": "FLASH"}), "flashiness is off"),
    (dict(edges={"area": AREA_EDGES, "slope": SLOPE_EDGES, "flashiness": [0.1, 0.2]}), "flashiness is off"),
])
def test_point_c_a_development_freeze_without_the_edges_refuses_before_anything_is_written(
        tmp_path, monkeypatch, dev_change, match):
    # Omri 2026-12-13 (open point C): slope edges from the development freeze like area; flashiness off
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    o.paths["temp"].mkdir(parents=True)  # a crashed earlier freeze: not set aside by a refused job
    before = sorted(x.name for x in o.paths["temp"].parent.iterdir())
    d, sha = _dev_freeze(tmp_path / "x", table_sha=sha256_path(o.table), **dev_change)
    proc = {"fake": True, "event_rule": {sealed.DEV_FREEZE_PIN_KEY: sha}}
    with pytest.raises(se.SealedEventScoresError, match=match):
        se.freeze_slot(**{**o.args, "dev_freeze_dir": d, "dev_freeze_sha256": sha, "scoring_procedure": proc})
    assert got["freeze"] == [] and not (o.paths["temp"] / se.FROZEN_DIR).exists()
    assert sorted(x.name for x in o.paths["temp"].parent.iterdir()) == before


def test_score_without_acknowledgement_refuses_before_verify(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    monkeypatch.setattr(sealed, "verify_scope_for_scoring", lambda *a, **k: pytest.fail("verify was called"))
    for ack in (None, ""):
        with pytest.raises(se.SealedEventScoresError, match="acknowledgement"):
            _score(o, ack)


@pytest.mark.parametrize("state, match", [
    ("not_finalised", "is not finalised"), ("staging", "still has a staging folder"),
    ("rescore_marker", "re-score marker"), ("record_rescore", "re-score marker"),
    ("final_exists", "already written"), ("other_manifest", "names manifest"),
])
def test_opening_state_refusals_come_before_any_read_of_the_opening(tmp_path, monkeypatch, state, match):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    if state == "not_finalised":
        sealed._rename_folder(o.final, o.root / sealed.STAGING_NAME)
    elif state == "staging":
        (o.root / sealed.STAGING_NAME).mkdir()
    elif state == "rescore_marker":
        _dump(o.root / sealed.RESCORE_NAME, {})
    elif state == "record_rescore":
        orig = sealed.verify_scope_for_scoring
        monkeypatch.setattr(sealed, "verify_scope_for_scoring", lambda *a, **k: {**orig(*a, **k), "rescore": True})
    elif state == "final_exists":
        o.paths["final"].mkdir(parents=True)
    elif state == "other_manifest":
        o.args["manifest"] = {**o.args["manifest"], "checksum_sha256": "n" * 64}
    monkeypatch.setattr(hs, "read_run_config", lambda *a, **k: pytest.fail("a run config was read"))
    monkeypatch.setattr(nre, "read_run_rotation_sealing", lambda *a, **k: pytest.fail("a sealing was read"))
    monkeypatch.setattr(ev, "load_frozen", lambda *a, **k: pytest.fail("a freeze was read"))
    with pytest.raises(se.SealedEventScoresError, match=match):
        se.freeze_slot(**o.fargs)
    with pytest.raises(se.SealedEventScoresError, match=match):
        _score(o, "a" * 64)
    assert got["freeze"] == [] and got["score_cycle"] == []


@pytest.mark.parametrize("target", ["prediction", "summary", "eligibility", "per_basin", "config"])
def test_an_opening_file_that_differs_from_the_outputs_manifest_refuses_before_it_is_read(tmp_path, monkeypatch,
                                                                                         target):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    rel = {"prediction": f"{o.sd}/runs/c2_base/test/model_epoch003/{sealed.PREDICTION_FILE_NAME}",
           "summary": f"{o.sd}/scores/c2/{hs.SUMMARY_TEMPLATE.format(cycle=2)}",
           "eligibility": f"{o.sd}/scores/c2/{hs.ELIGIBILITY_NAME}",
           "per_basin": f"{o.sd}/scores/c2/c_base/per_basin_epoch003.json",
           "config": f"{o.sd}/runs/c2_base/config.yml"}[target]
    with open(o.final / rel, "ab") as fh:
        fh.write(b" ")
    monkeypatch.setattr(hs, "read_run_config", lambda *a, **k: pytest.fail("a run config was read"))
    monkeypatch.setattr(nre, "read_run_rotation_sealing", lambda *a, **k: pytest.fail("a sealing was read"))
    with pytest.raises(se.SealedEventScoresError, match="differs from the outputs manifest"):
        se.freeze_slot(**o.fargs)
    assert got["freeze"] == [] and not o.paths["temp"].exists()


def test_an_outputs_manifest_for_another_receipt_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    om = json.loads((o.final / sealed.OUTPUTS_MANIFEST_NAME).read_text(encoding="utf-8"))
    _dump(o.final / sealed.OUTPUTS_MANIFEST_NAME, {**om, "receipt_sha256": "0" * 64})
    with pytest.raises(se.SealedEventScoresError, match="outputs manifest does not name"):
        se.freeze_slot(**o.fargs)


# ----------------------------------------------------------------------------- population, sealing, package

def _rewrite_summaries(o, change):
    om_path = o.final / sealed.OUTPUTS_MANIFEST_NAME
    om = json.loads(om_path.read_text(encoding="utf-8"))
    for k in se.CYCLES:
        rel = f"{o.sd}/scores/c{k}/{hs.SUMMARY_TEMPLATE.format(cycle=k)}"
        s = json.loads((o.final / rel).read_text(encoding="utf-8"))
        change(k, s)
        _dump(o.final / rel, s)
        om["outputs_sha256"][rel] = sha256_path(o.final / rel)
    _dump(om_path, om)


def test_a_population_other_than_the_receipts_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    _rewrite_summaries(o, lambda k, s: s.update(population_basin_ids=POP[:2]))
    with pytest.raises(se.SealedEventScoresError, match="not the receipt's"):
        se.freeze_slot(**o.fargs)
    assert got["freeze"] == []


def test_populations_that_differ_across_cycles_refuse(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _rewrite_summaries(o, lambda k, s: s.update(population_basin_ids=POP[:2]) if k == 4 else None)
    with pytest.raises(se.SealedEventScoresError, match="different populations"):
        se.freeze_slot(**o.fargs)


def test_a_sealing_of_another_slot_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    real = _fake_sealing

    def other(run_dir, *, project_root=None):
        s = real(run_dir)
        s.opening = {**s.opening, "slot": "holdout_wy2026"}
        return s

    monkeypatch.setattr(nre, "read_run_rotation_sealing", other)
    with pytest.raises(se.SealedEventScoresError, match="not an opening-mode run of slot"):
        se.freeze_slot(**o.fargs)


def test_a_sealing_other_than_the_hour_scores_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _rewrite_summaries(o, lambda k, s: s["sealing"].update(lead_hours=2) if k == 3 else None)
    with pytest.raises(se.SealedEventScoresError, match="sealings differ"):
        se.freeze_slot(**o.fargs)


def test_a_run_data_dir_other_than_the_receipt_package_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch)
    monkeypatch.setattr(hs, "read_run_config", lambda d: {"data_dir": str(tmp_path / "elsewhere")})
    with pytest.raises(se.SealedEventScoresError, match="is not the receipt's package"):
        se.freeze_slot(**o.fargs)


# ----------------------------------------------------------------------------- development freeze, thresholds

def test_the_development_freeze_must_not_be_a_slot_freeze(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    d, sha = _dev_freeze(tmp_path / "x", table_sha=sha256_path(o.table), slot={"slot": "dev_wy2026"})
    proc = {"fake": True, "event_rule": {sealed.DEV_FREEZE_PIN_KEY: sha}}
    with pytest.raises(se.SealedEventScoresError, match="not the development freeze"):
        se.freeze_slot(**{**o.args, "dev_freeze_dir": d, "dev_freeze_sha256": sha, "scoring_procedure": proc})


def test_a_freeze_manifest_other_than_its_pin_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    proc = {"fake": True, "event_rule": {sealed.DEV_FREEZE_PIN_KEY: "0" * 64}}
    with pytest.raises(ev.WyRotationEventScoreError):
        se.freeze_slot(**{**o.args, "dev_freeze_sha256": "0" * 64, "scoring_procedure": proc})


@pytest.mark.parametrize("entry", ["freeze", "score"])
def test_a_development_freeze_other_than_the_claimed_procedures_pin_refuses(tmp_path, monkeypatch, entry):
    """Item 6 (Omri 2026-12-13): the claim records the development freeze pin in the scoring procedure; every
    event-score job refuses another development freeze, before reading it or the opening."""
    o = _build(tmp_path, monkeypatch)
    other, other_sha = _dev_freeze(tmp_path / "other", table_sha="d" * 64)
    assert other_sha != o.args["dev_freeze_sha256"]
    monkeypatch.setattr(ev, "load_frozen", lambda *a, **k: pytest.fail("the development freeze was read"))
    monkeypatch.setattr(se, "_check_opening", lambda *a, **k: pytest.fail("the opening was read"))
    args = {**o.args, "dev_freeze_dir": other, "dev_freeze_sha256": other_sha}
    with pytest.raises(se.SealedEventScoresError, match="not the one the claimed scoring procedure pins"):
        if entry == "freeze":
            se.freeze_slot(**args)
        else:
            se.score_slot(**args, ack_counts_sha256="1" * 64, series_reader=_reader)
    assert o.calls == [("verify", se.ENTRY_FREEZE if entry == "freeze" else se.ENTRY_SCORE)]


@pytest.mark.parametrize("rule", [None, {}, {"id": "e"}, {sealed.DEV_FREEZE_PIN_KEY: "A" * 64},
                                  {sealed.DEV_FREEZE_PIN_KEY: "0" * 63}, "not a mapping"])
def test_a_scoring_procedure_without_a_development_freeze_pin_refuses(tmp_path, monkeypatch, rule):
    o = _build(tmp_path, monkeypatch)
    proc = {"fake": True} if rule is None else {"fake": True, "event_rule": rule}
    with pytest.raises(sealed.SealedScopeOpeningError, match="must pin the WY2021-25 development freeze"):
        se.freeze_slot(**{**o.args, "scoring_procedure": proc})


def test_dev_wy2026_table_other_than_the_development_freeze_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch, dev_table_same=False)
    got = _fake_event_code(monkeypatch)
    with pytest.raises(se.SealedEventScoresError, match="is not the WY2021-25 freeze's"):
        se.freeze_slot(**o.fargs)
    assert got["freeze"] == []


def test_holdout_table_may_differ_and_then_gets_no_lift_share_acceptance(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch, slot="holdout_rotation_year", dev_table_same=False)
    got = _fake_event_code(monkeypatch)
    se.freeze_slot(**o.fargs)
    kw = got["freeze"][0]
    assert kw["thresholds_sha256"] == sha256_path(o.table) and kw["accept_lift_share"] is None


def _acceptance(o, slot="holdout_rotation_year", **change):
    rec = {"format": se.LIFT_SHARE_ACCEPTANCE_FORMAT, "scope_id": w.EVALUATION_SLOTS[slot]["scope_id"],
           "thresholds_table_sha256": sha256_path(o.table), "observed_share": 0.041,
           "omri_words": "fake: I accept 4.1 %", "date": "2026-12-20", **change}
    p = _dump(o.root.parent / "lift_share_acceptance.json", {k: v for k, v in rec.items() if v is not None})
    return p, sha256_path(p)


def test_a_lift_share_acceptance_record_lets_a_holdout_table_go_on_and_is_recorded(tmp_path, monkeypatch):
    """Rule A4 (Omri 2026-12-13): the record's share is passed as the accepted share, and the record is kept
    in the freeze manifest's slot entry and in the closing record."""
    o = _build(tmp_path, monkeypatch, slot="holdout_rotation_year", dev_table_same=False)
    got = _fake_event_code(monkeypatch)
    path, sha = _acceptance(o)
    ack = se.freeze_slot(**o.fargs, lift_share_acceptance_path=path, lift_share_acceptance_sha256=sha)["counts_sha256"]
    kw = got["freeze"][0]
    want = {"sha256": sha, "observed_share": 0.041, "omri_words": "fake: I accept 4.1 %", "date": "2026-12-20"}
    assert kw["accept_lift_share"] == 0.041
    assert kw["slot"]["record"][se.LIFT_SHARE_ACCEPTANCE_KEY] == want
    m = json.loads((o.paths["frozen"] / ev.FROZEN_MANIFEST).read_text(encoding="utf-8"))
    assert m["slot"][se.LIFT_SHARE_ACCEPTANCE_KEY] == want
    r = _score(o, ack)
    rec = json.loads((r["final"] / w.EVENT_SCORES_RECORD_NAME).read_text(encoding="utf-8"))
    assert rec[se.LIFT_SHARE_ACCEPTANCE_KEY] == want
    # the score job does not take the record again: it reads it from the freeze
    assert all(se.LIFT_SHARE_ACCEPTANCE_KEY not in c["slot"]["record"] for c in got["score_cycle"])


def test_without_an_acceptance_record_the_slot_records_none(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch, slot="holdout_rotation_year", dev_table_same=False)
    got = _fake_event_code(monkeypatch)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    assert got["freeze"][0]["slot"]["record"][se.LIFT_SHARE_ACCEPTANCE_KEY] is None
    rec = json.loads((_score(o, ack)["final"] / w.EVENT_SCORES_RECORD_NAME).read_text(encoding="utf-8"))
    assert rec[se.LIFT_SHARE_ACCEPTANCE_KEY] is None


@pytest.mark.parametrize("change, match", [
    ({"sha": "0" * 64}, "sha256 differs"),
    ({"sha": None}, "go together"),
    ({"path": None}, "go together"),
    ({"format": "other"}, "needs format"),
    ({"observed_share": 0.0}, "needs format"),
    ({"observed_share": 1.5}, "needs format"),
    ({"observed_share": True}, "needs format"),
    ({"observed_share": "0.04"}, "needs format"),
    ({"omri_words": " "}, "needs format"),
    ({"omri_words": None}, "needs format"),
    ({"date": None}, "needs format"),
    ({"scope_id": "other_scope"}, "not this slot's"),
    ({"thresholds_table_sha256": "0" * 64}, "not this slot's"),
])
def test_a_bad_lift_share_acceptance_record_refuses_before_anything_is_frozen(tmp_path, monkeypatch, change, match):
    o = _build(tmp_path, monkeypatch, slot="holdout_rotation_year", dev_table_same=False)
    got = _fake_event_code(monkeypatch)
    change = dict(change)
    over = {k: change.pop(k) for k in ("sha", "path") if k in change}
    path, sha = _acceptance(o, **change)
    path, sha = over.get("path", path), over.get("sha", sha)
    with pytest.raises(se.SealedEventScoresError, match=match):
        se.freeze_slot(**o.fargs, lift_share_acceptance_path=path, lift_share_acceptance_sha256=sha)
    assert got["freeze"] == [] and not o.paths["temp"].exists()


def test_the_development_table_takes_no_lift_share_acceptance_record(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    path, sha = _acceptance(o, slot="dev_wy2026")
    with pytest.raises(se.SealedEventScoresError, match="table other than the development freeze's"):
        se.freeze_slot(**o.fargs, lift_share_acceptance_path=path, lift_share_acceptance_sha256=sha)
    assert got["freeze"] == []


def test_a_threshold_record_for_another_population_refuses(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    t = json.loads(o.trec.read_text(encoding="utf-8"))
    _dump(o.trec, {**t, "population_membership_sha256": "0" * 64})
    orig = sealed.verify_scope_for_scoring
    monkeypatch.setattr(sealed, "verify_scope_for_scoring",
                        lambda *a, **k: {**orig(*a, **k), "thresholds_sha256": sha256_path(o.trec)})
    om = json.loads((o.final / sealed.OUTPUTS_MANIFEST_NAME).read_text(encoding="utf-8"))
    _dump(o.final / sealed.OUTPUTS_MANIFEST_NAME, {**om, "thresholds_sha256": sha256_path(o.trec)})
    with pytest.raises(se.SealedEventScoresError, match="threshold record's population"):
        se.freeze_slot(**o.fargs)


# ----------------------------------------------------------------------------- job 1: the freeze

def test_freeze_passes_the_slot_inputs_and_writes_only_the_temporary_folder(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    r = se.freeze_slot(**o.fargs)
    kw = got["freeze"][0]
    assert Path(kw["out_dir"]) == o.paths["frozen"] and not o.paths["final"].exists()
    assert kw["floor_mm_h"] == DEV_FLOOR
    assert kw["thresholds_path"] == o.table and kw["thresholds_sha256"] == sha256_path(o.table)
    assert kw["accept_lift_share"] == 0.07   # the same table as development
    assert kw["data_dir"] == o.pkg.resolve() and kw["year_start_hours_are_gap"] is True
    assert kw["basin_meta"] == tmp_path / "basin_meta.csv"
    assert kw["basin_meta_sha256"] == sha256_path(tmp_path / "basin_meta.csv")
    assert kw["flashiness_path"] is None
    s = kw["slot"]
    assert s["population"] == POP and s["scoring_record"]["entry_point"] == se.ENTRY_FREEZE
    # open point C (Omri 2026-12-13): area and slope edges of the pinned development freeze, flashiness off
    assert s["attribute_bin_edges"] == {"area": AREA_EDGES, "slope": SLOPE_EDGES, "flashiness": None}
    assert sorted(s["cycles"]) == list(se.CYCLES)
    assert {c["water_year"] for c in s["cycles"].values()} == {int(w.WY2026)}
    pf = s["package_files"]
    assert isinstance(pf, ev.PackageFiles) and pf.package_dir == o.pkg.resolve()
    assert set(pf.files) == {f"time_series/{b}.nc" for b in POP} | {"masks/gap_timestamps.json"}
    rec = s["record"]
    assert rec["slot"] == "dev_wy2026" and rec["one_year"] is True
    assert rec["receipt_sha256"] == sha256_path(o.receipt) and rec["procedure_sha256"] == PROC_SHA
    assert rec["thresholds_table_sha256"] == sha256_path(o.table)
    assert r["counts_sha256"] == sha256_path(o.paths["frozen"] / ev.FROZEN_COUNTS_CSV)


@pytest.mark.parametrize("slot", ["holdout_rotation_year", "holdout_wy2026"])
def test_a_holdout_freeze_reads_the_pinned_holdout_table_for_basins_and_slope(tmp_path, monkeypatch, slot):
    """Omri 2026-12-13 ("Separate held-out table", must-fix 2): the held-out freeze reads the one pinned
    held-out table, the file whose sha256 the claim's coverage check recorded in the receipt."""
    o = _build(tmp_path, monkeypatch, slot=slot)
    got = _fake_event_code(monkeypatch)
    se.freeze_slot(**o.fargs)
    kw = got["freeze"][0]
    sha = sha256_path(o.ho_table)
    assert kw["basin_meta"] == o.ho_table and kw["basin_meta_sha256"] == sha
    assert kw["slope_path"] == o.ho_table and kw["slope_sha256"] == sha and kw["slope_column"] == "SLOPE_PCT"
    assert kw["flashiness_path"] is None


def test_the_development_slot_keeps_the_development_basin_files(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    se.freeze_slot(**o.fargs)
    kw = got["freeze"][0]
    assert kw["basin_meta"].name == "basin_meta.csv"
    assert kw["basin_meta_sha256"] == sha256_path(tmp_path / "basin_meta.csv")
    assert kw["slope_path"].name == "slope.csv" and kw["slope_sha256"] == sha256_path(tmp_path / "slope.csv")


def test_the_holdout_table_columns_are_the_freeze_basin_columns_and_the_slope():
    assert se.HOLDOUT_TABLE_COLUMNS == tuple(ev.BASIN_META_COLUMNS) + (ev.DEFAULT_SLOPE_COLUMN,)
    assert se.HOLDOUT_AREA_COLUMN == "DRAIN_SQKM" and se.HOLDOUT_SLOPE_COLUMN == ev.DEFAULT_SLOPE_COLUMN == "SLOPE_PCT"


@pytest.mark.parametrize("case, match", [
    ("no table", "needs the pinned held-out basin information table"),
    ("no sha", "needs the pinned held-out basin information table"),
    ("other file", "not the one the claim's coverage check recorded"),
    ("file changed", "sha256 differs from the pinned"),
])
def test_a_holdout_freeze_refuses_a_table_other_than_the_checked_one(tmp_path, monkeypatch, case, match):
    o = _build(tmp_path, monkeypatch, slot="holdout_rotation_year")
    got = _fake_event_code(monkeypatch)
    args = dict(o.fargs)
    if case == "no table":
        args["holdout_table_path"] = None
    elif case == "no sha":
        args["holdout_table_sha256"] = None
    elif case == "other file":
        other = _holdout_table(tmp_path / "other_table.csv", rows=[f"{b},5.0,02,0.1,2.0" for b in POP])
        args.update(holdout_table_path=other, holdout_table_sha256=sha256_path(other))
    elif case == "file changed":
        o.ho_table.write_bytes(o.ho_table.read_bytes() + b"\n")
    with pytest.raises(se.SealedEventScoresError, match=match):
        se.freeze_slot(**args)
    assert got["freeze"] == [] and not o.paths["temp"].exists() and not o.paths["lock"].exists()


@pytest.mark.parametrize("change, match", [
    (lambda c: None, None),
    (lambda c: c.clear(), "not the one the claim's coverage check recorded"),
    (lambda c: c["slope"].update(sha256="9" * 64), "not the one the claim's coverage check recorded"),
    (lambda c: c["area"].update(sha256="9" * 64), "not the one the claim's coverage check recorded"),
    (lambda c: c["area"].update(column="AREA"), "not the one the claim's coverage check recorded"),
    (lambda c: c["slope"].update(column="SLOPE"), "not the one the claim's coverage check recorded"),
    (lambda c: c.update(slope="x"), "not the one the claim's coverage check recorded"),
])
def test_the_holdout_table_must_be_the_one_the_receipt_records(tmp_path, change, match):
    table = _holdout_table(tmp_path / "t.csv")
    sha = sha256_path(table)
    cov = {"area": {"sha256": sha, "column": "DRAIN_SQKM"}, "slope": {"sha256": sha, "column": "SLOPE_PCT"}}
    change(cov)
    if match is None:
        assert se.holdout_table("holdout_wy2026", {"holdout_attribute_coverage": cov}, table, sha.upper()) == \
            {"path": table, "sha256": sha}
    else:
        with pytest.raises(se.SealedEventScoresError, match=match):
            se.holdout_table("holdout_wy2026", {"holdout_attribute_coverage": cov}, table, sha)
    for receipt in ({}, {"holdout_attribute_coverage": None}, {"holdout_attribute_coverage": "x"}):
        with pytest.raises(se.SealedEventScoresError, match="no held-out attribute coverage record"):
            se.holdout_table("holdout_rotation_year", receipt, table, sha)


def test_the_development_slot_takes_no_holdout_table(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    table = _holdout_table(tmp_path / "holdout_basin_info.csv")
    with pytest.raises(se.SealedEventScoresError, match="applies to the held-out slots only"):
        se.freeze_slot(**o.fargs, holdout_table_path=table, holdout_table_sha256=sha256_path(table))
    assert got["freeze"] == [] and not o.paths["temp"].exists()


def test_a_second_freeze_refuses_once_frozen(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    se.freeze_slot(**o.fargs)
    with pytest.raises(se.SealedEventScoresError, match="already frozen"):
        se.freeze_slot(**o.fargs)
    assert len(got["freeze"]) == 1


def test_a_crashed_freeze_is_set_aside_with_a_failure_record_and_frozen_again(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch, fail_freeze=True)
    with pytest.raises(RuntimeError, match="simulated crash"):
        se.freeze_slot(**o.fargs)
    assert o.paths["temp"].exists() and not (o.paths["frozen"] / ev.FROZEN_MANIFEST).exists()
    assert not o.paths["lock"].exists()  # the crash left no lock: the honest retry is not blocked
    _fake_event_code(monkeypatch)
    r = se.freeze_slot(**o.fargs)
    assert not o.paths["lock"].exists()
    aside = Path(r["set_aside"])
    assert aside.name == f"{o.paths['temp'].name}{se.FAILED_SUFFIX}01"
    rec = json.loads((aside / se.FAILED_RECORD_NAME).read_text(encoding="utf-8"))
    assert rec["job"] == "freeze" and rec["set_aside_from"] == o.paths["temp"].name
    assert (o.paths["frozen"] / ev.FROZEN_MANIFEST).is_file()


def test_freeze_refuses_when_scores_were_started(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    (o.paths["scores"]).mkdir(parents=True)
    with pytest.raises(se.SealedEventScoresError, match="holds scores"):
        se.freeze_slot(**o.fargs)
    assert not o.paths["lock"].exists()  # a refusal under the lock clears it too


def test_the_slot_lock_sits_beside_the_slot_folders():
    p = se.slot_paths(STAGE, "dev_wy2026")
    assert p["lock"].parent == p["final"].parent == p["temp"].parent
    assert p["lock"].name == p["final"].name + se.SLOT_LOCK_SUFFIX == p["final"].name + ".lock"
    assert se.LOCK_JOBS == ("freeze", "score")


def test_a_second_freeze_job_refuses_while_the_first_runs(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    first_freeze = ev.freeze
    refusals = []

    def freeze_with_a_second_job_starting(**kw):
        # the second job starts while the first is writing its frozen folder
        with pytest.raises(se.SealedEventScoresError, match="another event-score job .* holds the lock") as e:
            se.freeze_slot(**o.fargs)
        refusals.append(str(e.value))
        assert Path(kw["out_dir"]).is_dir()  # the running job's folder was not set aside
        return first_freeze(**kw)

    monkeypatch.setattr(ev, "freeze", freeze_with_a_second_job_starting)
    r = se.freeze_slot(**o.fargs)
    assert len(got["freeze"]) == 1 and len(refusals) == 1
    assert r["set_aside"] is None and (o.paths["frozen"] / ev.FROZEN_MANIFEST).is_file()
    assert not any(q.name.startswith(o.paths["temp"].name + se.FAILED_SUFFIX) for q in o.paths["temp"].parent.iterdir())
    held = json.loads(refusals[0].split(f"{o.paths['lock']} (", 1)[1].split(")", 1)[0])
    assert held["pid"] == os.getpid() and held["job"] == "freeze"
    assert set(held) == {"job", "host", "pid", "slurm_job_id", "taken_at_utc"}
    assert "this freeze job did not start" in refusals[0]
    assert not o.paths["lock"].exists()


def test_a_lock_left_by_a_killed_job_refuses_and_says_how_to_clear_it(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    o.paths["frozen"].mkdir(parents=True)  # the killed job's half-made folder
    lock = o.paths["lock"]
    lock.write_text('{"job": "freeze", "host": "node7", "pid": 4242, "slurm_job_id": "123"}\n', encoding="utf-8")
    with pytest.raises(se.SealedEventScoresError) as e:
        se.freeze_slot(**o.fargs)
    msg = str(e.value)
    assert "node7" in msg and "4242" in msg and "squeue" in msg and f"delete {lock}" in msg
    assert "run the freeze again" in msg
    assert got["freeze"] == [] and lock.is_file() and o.paths["temp"].is_dir()
    assert not any(q.name.startswith(o.paths["temp"].name + se.FAILED_SUFFIX) for q in o.paths["temp"].parent.iterdir())
    lock.unlink()  # the documented clearing, after confirming no freeze job runs
    r = se.freeze_slot(**o.fargs)
    assert Path(r["set_aside"]).name == f"{o.paths['temp'].name}{se.FAILED_SUFFIX}01"
    assert (o.paths["frozen"] / ev.FROZEN_MANIFEST).is_file() and not lock.exists()


def test_a_job_does_not_remove_a_lock_that_is_no_longer_its_own(tmp_path):
    lock = tmp_path / "slot.lock"
    holder = se._take_slot_lock(lock, "dev_wy2026", "score")
    lock.unlink()
    lock.write_text('{"pid": 1}\n', encoding="utf-8")  # cleared by hand and taken by another job
    se._release_slot_lock(lock, holder)
    assert lock.read_text(encoding="utf-8") == '{"pid": 1}\n'
    lock.unlink()
    holder = se._take_slot_lock(lock, "dev_wy2026", "freeze")
    se._release_slot_lock(lock, holder)
    assert not lock.exists()
    with pytest.raises(ValueError, match="lock job"):
        se._take_slot_lock(lock, "dev_wy2026", "compare")
    assert not lock.exists()


# ----------------------------------------------------------------------------- job 2: score, compare, move

def test_score_refuses_without_a_freeze(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    with pytest.raises(se.SealedEventScoresError, match="nothing frozen"):
        _score(o, "a" * 64)
    assert got["score_cycle"] == []


def test_score_refuses_a_wrong_acknowledgement(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    se.freeze_slot(**o.fargs)
    with pytest.raises(se.SealedEventScoresError, match="is not the frozen counts' sha256"):
        _score(o, "a" * 64)
    assert got["score_cycle"] == [] and not o.paths["scores"].exists()


def test_score_refuses_a_frozen_floor_other_than_development(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch)
    r = se.freeze_slot(**o.fargs)
    fm = o.paths["frozen"] / ev.FROZEN_MANIFEST
    m = json.loads(fm.read_text(encoding="utf-8"))
    m["constants"]["floor_mm_h"] = 0.05
    fm.chmod(0o644)
    _dump(fm, m)
    with pytest.raises(se.SealedEventScoresError, match="is not the development floor"):
        _score(o, r["counts_sha256"])


def test_score_refuses_a_freeze_made_for_other_inputs(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch)
    r = se.freeze_slot(**o.fargs)
    fm = o.paths["frozen"] / ev.FROZEN_MANIFEST
    m = json.loads(fm.read_text(encoding="utf-8"))
    m["slot"]["dev_freeze_manifest_sha256"] = "0" * 64
    fm.chmod(0o644)
    _dump(fm, m)
    with pytest.raises(se.SealedEventScoresError, match="made for other inputs"):
        _score(o, r["counts_sha256"])


@pytest.mark.parametrize("slot", ["dev_wy2026", "holdout_rotation_year"])
def test_score_writes_the_slot_folder_once_with_its_closing_record(tmp_path, monkeypatch, slot):
    o = _build(tmp_path, monkeypatch, slot=slot)
    got = _fake_event_code(monkeypatch)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    r = _score(o, ack)
    assert [kw["cycle"] for kw in got["score_cycle"]] == list(se.CYCLES)
    for kw in got["score_cycle"]:
        k = kw["cycle"]
        assert kw["small_cells_ack"] == ack and kw["expected_floor_mm_h"] == DEV_FLOOR
        assert kw["slot"]["water_year"] == hs.slot_water_year(slot, k)
        assert kw["slot"]["run_dirs"] == {f"run_c{k}": o.final / o.sd / "runs" / f"c{k}_base"}
        assert kw["slot"]["series_reader"] is _reader and kw["slot"]["sealing_identity"] is hs.sealing_identity
        assert Path(kw["assessment_scores"]).name == hs.SUMMARY_TEMPLATE.format(cycle=k)
    c = got["compare"][0]
    assert c["slot"]["one_year"] is se.one_year(slot) and c["expected_floor_mm_h"] == DEV_FLOOR
    assert c["slot"]["water_years"] == {k: hs.slot_water_year(slot, k) for k in se.CYCLES}
    final = o.paths["final"]
    assert r["final"] == final and final.is_dir() and not o.paths["temp"].exists()
    rec = json.loads((final / w.EVENT_SCORES_RECORD_NAME).read_text(encoding="utf-8"))
    assert rec["head"] == "h" * 40 and rec["procedure_sha256"] == PROC_SHA and rec["slot"] == slot
    assert rec["acknowledged_counts_sha256"] == ack and rec["set_aside"] == []
    on_disk = {p.relative_to(final).as_posix() for p in final.rglob("*") if p.is_file()}
    assert set(rec["outputs_sha256"]) == on_disk - {w.EVENT_SCORES_RECORD_NAME}
    assert all(sha256_path(final / k) == v for k, v in rec["outputs_sha256"].items())
    # only this slot's folder exists under event_scores/
    assert sorted(p.name for p in final.parent.iterdir()) == [o.sd]
    with pytest.raises(se.SealedEventScoresError, match="already written"):
        _score(o, ack)
    with pytest.raises(se.SealedEventScoresError, match="already written"):
        se.freeze_slot(**o.fargs)


def test_a_crashed_score_job_is_set_aside_and_scored_again(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch, fail_score_cycle=3)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    with pytest.raises(RuntimeError, match="simulated crash"):
        _score(o, ack)
    assert o.paths["scores"].is_dir() and not o.paths["final"].exists()
    _fake_event_code(monkeypatch)
    r = _score(o, ack)
    name = f"{se.SCORES_DIR}{se.FAILED_SUFFIX}01"
    assert r["set_aside"] == [name]
    final = o.paths["final"]
    assert json.loads((final / name / se.FAILED_RECORD_NAME).read_text(encoding="utf-8"))["job"] == "score"
    rec = json.loads((final / w.EVENT_SCORES_RECORD_NAME).read_text(encoding="utf-8"))
    assert rec["set_aside"] == [name] and not any(k.startswith(name) for k in rec["outputs_sha256"])
    assert not o.paths["lock"].exists()  # neither the crash nor the retry left the lock


def test_a_crashed_score_job_clears_the_lock_so_the_retry_is_not_blocked(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    _fake_event_code(monkeypatch, fail_score_cycle=1)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    with pytest.raises(RuntimeError, match="simulated crash"):
        _score(o, ack)
    assert not o.paths["lock"].exists()


@pytest.mark.parametrize("second", ["score", "freeze"])
def test_a_second_job_refuses_while_a_score_job_runs(tmp_path, monkeypatch, second):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    first_score_cycle = ev.score_cycle
    refusals = []

    def score_cycle_with_a_second_job_starting(**kw):
        if kw["cycle"] == 2:  # the second job starts while the first is scoring
            with pytest.raises(se.SealedEventScoresError, match="another event-score job .* holds the lock") as e:
                _score(o, ack) if second == "score" else se.freeze_slot(**o.fargs)
            refusals.append(str(e.value))
        return first_score_cycle(**kw)

    monkeypatch.setattr(ev, "score_cycle", score_cycle_with_a_second_job_starting)
    r = _score(o, ack)
    assert len(refusals) == 1 and f"this {second} job did not start" in refusals[0]
    held = json.loads(refusals[0].split(f"{o.paths['lock']} (", 1)[1].split(")", 1)[0])
    assert held["job"] == "score" and held["pid"] == os.getpid()
    assert [kw["cycle"] for kw in got["score_cycle"]] == list(se.CYCLES) and len(got["freeze"]) == 1
    assert r["set_aside"] == [] and o.paths["final"].is_dir() and not o.paths["lock"].exists()


def test_a_score_lock_left_by_a_killed_job_refuses_and_says_how_to_clear_it(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch)
    got = _fake_event_code(monkeypatch)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    o.paths["scores"].mkdir()  # the killed score job's half-made scores folder
    lock = o.paths["lock"]
    lock.write_text('{"job": "score", "host": "node9", "pid": 777, "slurm_job_id": "456"}\n', encoding="utf-8")
    with pytest.raises(se.SealedEventScoresError) as e:
        _score(o, ack)
    msg = str(e.value)
    assert "node9" in msg and "777" in msg and "squeue" in msg and f"delete {lock}" in msg
    assert "run the score again" in msg
    assert got["score_cycle"] == [] and lock.is_file() and o.paths["scores"].is_dir()
    assert not any(q.name.startswith(se.SCORES_DIR + se.FAILED_SUFFIX) for q in o.paths["temp"].iterdir())
    lock.unlink()  # the documented clearing, after confirming no event-score job runs
    r = _score(o, ack)
    assert r["set_aside"] == [f"{se.SCORES_DIR}{se.FAILED_SUFFIX}01"] and not lock.exists()


def test_one_slot_job_leaves_the_other_slot_of_the_scope_untouched(tmp_path, monkeypatch):
    o = _build(tmp_path, monkeypatch, slot="holdout_rotation_year")
    other = se.slot_paths(STAGE, "holdout_wy2026")
    _bytes(other["temp"] / "frozen" / "marker.txt", b"other slot")
    _fake_event_code(monkeypatch)
    ack = se.freeze_slot(**o.fargs)["counts_sha256"]
    _score(o, ack)
    assert (other["temp"] / "frozen" / "marker.txt").read_bytes() == b"other slot"
    assert not other["final"].exists()


# --- the claim's full check of the development-freeze pin (Omri 2026-12-13, round 2 item 1) ---

def _claim_dev(tmp_path, monkeypatch, **dev_change):
    monkeypatch.setattr(sealed, "_PROJECT_ROOT", tmp_path)
    table = _bytes(tmp_path / "dev_thresholds.csv", b"basin_id,q2\n")
    d, sha = _dev_freeze(tmp_path, table_sha=sha256_path(table), **dev_change)
    return d, sha, table, {"event_rule": {sealed.DEV_FREEZE_PIN_KEY: sha}}


def test_the_claim_check_accepts_the_pinned_development_freeze(tmp_path, monkeypatch):
    d, sha, table, proc = _claim_dev(tmp_path, monkeypatch)
    r = se.check_dev_freeze_for_claim(proc, d, scope_id=w.SCOPE_ID, threshold_table=table)
    assert r == {"dir": d.as_posix(), "manifest_sha256": sha, "thresholds_sha256": sha256_path(table)}
    # the held-out scope freezes with its own table and the held-out basin table: no development table needed
    assert se.check_dev_freeze_for_claim(proc, d, scope_id=w.HOLDOUT_SCOPE_ID)["manifest_sha256"] == sha


@pytest.mark.parametrize("case", ["no_dir", "bad_pin_form", "wrong_pin", "output_changed", "slot_freeze",
                                  "no_slope_edges", "flashiness", "bad_floor", "policy_changed", "meta_changed",
                                  "slope_changed", "other_table", "no_table"])
def test_the_claim_check_refuses_a_wrong_or_broken_development_freeze(tmp_path, monkeypatch, case):
    change = {"slot_freeze": {"slot": {"slot": "dev_wy2026"}},
              "no_slope_edges": {"edges": {"area": AREA_EDGES, "slope": None, "flashiness": None}},
              "flashiness": {"flashiness": {"path": "f.csv", "sha256": "f" * 64}}}.get(case, {})
    d, sha, table, proc = _claim_dev(tmp_path, monkeypatch, **change)
    kw = {"scope_id": w.SCOPE_ID, "threshold_table": table}
    if case == "no_dir":
        d = None
    elif case == "bad_pin_form":
        proc = {"event_rule": {sealed.DEV_FREEZE_PIN_KEY: "abc"}}
    elif case == "wrong_pin":
        proc = {"event_rule": {sealed.DEV_FREEZE_PIN_KEY: "0" * 64}}
    elif case == "output_changed":
        _bytes(d / ev.FROZEN_THRESHOLDS_JSON, b"{\"changed\": 1}")
    elif case == "bad_floor":
        mp = d / ev.FROZEN_MANIFEST
        m = json.loads(mp.read_text())
        m["constants"]["floor_mm_h"] = 0.0
        _dump(mp, m)
        proc = {"event_rule": {sealed.DEV_FREEZE_PIN_KEY: sha256_path(mp)}}
    elif case == "policy_changed":
        _bytes(tmp_path / "policy.yaml", b"policy: 2\n")
    elif case == "meta_changed":
        _bytes(tmp_path / "basin_meta.csv", b"other\n")
    elif case == "slope_changed":
        _bytes(tmp_path / "slope.csv", b"other\n")
    elif case == "other_table":
        kw["threshold_table"] = _bytes(tmp_path / "other.csv", b"basin_id,q2\n1,2\n")
    elif case == "no_table":
        kw["threshold_table"] = None
    with pytest.raises((se.SealedEventScoresError, sealed.SealedScopeOpeningError, ev.WyRotationEventScoreError)):
        se.check_dev_freeze_for_claim(proc, d, **kw)


def test_the_holdout_claim_check_needs_the_slope_edges_from_the_holdout_tables_slope_column(tmp_path,
                                                                                            monkeypatch):
    d, _, _, _ = _claim_dev(tmp_path, monkeypatch)
    mp = d / "freeze_manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["inputs"]["slope"]["column"] = "SLOPE_DEG"
    mp.write_text(json.dumps(m), encoding="utf-8")
    proc = {"event_rule": {sealed.DEV_FREEZE_PIN_KEY: sha256_path(mp)}}
    with pytest.raises(se.SealedEventScoresError, match="slope edges come from column 'SLOPE_DEG'"):
        se.check_dev_freeze_for_claim(proc, d, scope_id=w.HOLDOUT_SCOPE_ID)


def test_the_claim_check_skips_the_development_basin_files_for_the_holdout_scope(tmp_path, monkeypatch):
    d, sha, table, proc = _claim_dev(tmp_path, monkeypatch)
    _bytes(tmp_path / "slope.csv", b"other\n")   # the held-out slots read the held-out table instead
    se.check_dev_freeze_for_claim(proc, d, scope_id=w.HOLDOUT_SCOPE_ID)
    with pytest.raises(se.SealedEventScoresError, match="slope"):
        se.check_dev_freeze_for_claim(proc, d, scope_id=w.SCOPE_ID, threshold_table=table)
