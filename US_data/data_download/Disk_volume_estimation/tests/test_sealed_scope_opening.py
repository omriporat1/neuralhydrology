"""Tests for the stage-agnostic one-time opening guard: one scope at a time,
every scope of a stage scored by one frozen scoring procedure.

Synthetic, checksummed contracts, manifest, scoring files and tables only: no
sealed value exists or is read here.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from src.baseline import sealed_scope_opening as sealed
from src.baseline.atomic_shard_store import canonical_json_sha256, sha256_path

COMMIT = "a" * 40
PKG = {"pkg_v003": "b" * 64, "pkg_v002": "c" * 64}
WY, HO = sealed.SEALED_SCOPES


def _checksum(body: dict) -> dict:
    out = dict(body)
    out["checksum_sha256"] = canonical_json_sha256(body)
    return out


def _contract(sid: str) -> dict:
    return _checksum({"scope_id": sid, "what": f"synthetic contract of {sid}"})


def _manifest(n: int = 3) -> dict:
    return _checksum({"manifest_id": "synthetic", "n_evaluations": n})


def _repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "scores.py").write_text("def score(): return 1\n", encoding="utf-8")
    (repo / "src" / "events.py").write_text("def events(): return 2\n", encoding="utf-8")
    return repo


def _procedure(repo, *, stage_id="stage1", floor=1.0, commit=COMMIT):
    return sealed.build_scoring_procedure(
        repo, stage_id=stage_id, scoring_commit=commit, scoring_files=["src/scores.py", "src/events.py"],
        threshold_method={"return_periods_years": [2, 5], "national_floor": floor},
        metric_spec={"id": "synthetic_metric_spec", "sha256": "d" * 64},
        event_rule={"id": "synthetic_event_rule"}, comparisons=["C1", "C2"],
        presentation={"reports": "one per scope, never pooled"})


def _approval(folder, *, scope_id, contract, manifest, procedure, **override):
    body = {"stage_id": "stage1", "scope_id": scope_id, "scope_contract_sha256": contract["checksum_sha256"],
            "manifest_sha256": manifest["checksum_sha256"],
            "scoring_procedure_sha256": procedure["checksum_sha256"], "expected_commit": COMMIT,
            "packages": dict(sorted(PKG.items())), "approved_by": "Omri Porat",
            "approved_at_utc": "2026-12-15T09:00:00Z"}
    body.update(override)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"approval_{scope_id}_{body['stage_id']}.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


class Launch:
    """One stage root, a repo with scoring files, and a ready-to-claim launch per scope."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.stage_root = tmp_path / "stage1_root"
        self.repo = _repo(tmp_path)
        self.manifest = _manifest()
        self.procedure = _procedure(self.repo)

    def claim(self, scope_id, *, approval_override=None, **kw):
        contract = kw.pop("scope_contract", _contract(scope_id))
        manifest = kw.pop("manifest", self.manifest)
        procedure = kw.pop("scoring_procedure", self.procedure)
        fields = {"scope_id": scope_id, **(approval_override or {})}
        approval = kw.pop("approval_path", None) or _approval(
            self.tmp / "approvals", contract=contract, manifest=manifest, procedure=procedure, **fields)
        args = dict(scope_id=scope_id, stage_id="stage1", approval_path=approval, scope_contract=contract,
                    manifest=manifest, scoring_procedure=procedure, repo_root=self.repo,
                    expected_commit=COMMIT, packages=PKG, job_id="123",
                    now=datetime(2026, 12, 15, 10, tzinfo=timezone.utc))
        args.update(kw)
        return sealed.claim_scope_opening(self.stage_root, **args)

    def table(self, scope_id):
        t = self.tmp / f"thresholds_{scope_id}.csv"
        t.write_text("basin,q2,q5\nsynthetic,1,2\n", encoding="utf-8")
        return t

    def run_through(self, scope_id):
        self.claim(scope_id)
        sealed.freeze_scope_thresholds(self.stage_root, scope_id, table_path=self.table(scope_id))
        f = sealed.scope_staging_dir(self.stage_root, scope_id) / "report.json"
        f.write_text(json.dumps({"scope": scope_id}), encoding="utf-8")
        return sealed.finalise_scope_opening(self.stage_root, scope_id, outputs={"report.json": sha256_path(f)})


@pytest.fixture
def L(tmp_path):
    return Launch(tmp_path)


def test_scopes_are_the_two_and_california_is_not_one(L):
    assert sealed.SEALED_SCOPES == ("wy2026_development", "spatial_holdout_nonca")
    assert not set(sealed.NEVER_OPENED_HERE) & set(sealed.SEALED_SCOPES)
    with pytest.raises(sealed.SealedScopeOpeningError, match="unknown scope"):
        L.claim("california", scope_contract=_contract("california"))


@pytest.mark.parametrize("scope_id", sealed.SEALED_SCOPES)
def test_either_scope_opens_alone_once(L, scope_id):
    receipt = L.claim(scope_id)
    assert receipt["scope_id"] == scope_id and receipt["stage_id"] == "stage1" and receipt["job_id"] == "123"
    assert receipt["scoring_procedure_sha256"] == L.procedure["checksum_sha256"]
    assert receipt["scoring_commit"] == COMMIT
    assert receipt["threshold_method_sha256"] == L.procedure["threshold_method_sha256"]
    assert receipt["earlier_openings_same_stage"] == {} and receipt["override"] is None
    root = sealed.scope_root(L.stage_root, scope_id)
    assert json.loads((root / sealed.RECEIPT_NAME).read_text(encoding="utf-8")) == receipt
    assert sealed.scope_staging_dir(L.stage_root, scope_id).is_dir()
    other = HO if scope_id == WY else WY
    assert not sealed.opening_state(L.stage_root, other)["receipt"]
    assert sealed.find_existing_openings(L.tmp, stage_id="stage1", scope_id=scope_id) == \
        [(root / sealed.RECEIPT_NAME).as_posix()]
    assert sealed.find_existing_openings(L.tmp, stage_id="stage1", scope_id=other) == []
    with pytest.raises(sealed.SealedScopeOpeningError, match="already opened"):
        L.claim(scope_id)


def test_second_scope_with_the_same_procedure_opens_later(L):
    L.run_through(WY)
    receipt = L.claim(HO)
    assert set(receipt["earlier_openings_same_stage"]) == {WY}
    assert receipt["earlier_openings_same_stage"][WY]["scoring_procedure_sha256"] == L.procedure["checksum_sha256"]
    assert receipt["override"] is None


@pytest.mark.parametrize("change", ["floor", "commit", "manifest"])
def test_second_scope_scored_differently_refuses(L, change):
    L.claim(WY)
    kw = {}
    if change == "floor":
        kw["scoring_procedure"] = _procedure(L.repo, floor=2.0)
    elif change == "commit":
        kw["scoring_procedure"] = _procedure(L.repo, commit="e" * 40)
    else:
        kw["manifest"] = _manifest(4)
    with pytest.raises(sealed.SealedScopeOpeningError, match="scored differently"):
        L.claim(HO, **kw)
    assert not sealed.opening_state(L.stage_root, HO)["receipt"]


def _override(tmp_path, diffs, **kw):
    body = {"decision_ref": "docs/decision_log.md 2027-01-10 (synthetic)", "stage_id": "stage1", "scope_id": HO,
            "allows": diffs, "applies_to": "both_reports", "approved_by": "Omri Porat",
            "approved_at_utc": "2027-01-10T09:00:00Z"}
    body.update(kw)
    p = tmp_path / "override.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


def test_a_logged_decision_allows_exactly_the_difference(L):
    L.claim(WY)
    new = _procedure(L.repo, floor=2.0)
    diffs = [{"earlier_scope": WY, "key": key, "earlier": L.procedure[src], "now": new[src]}
             for key, src in (("scoring_procedure_sha256", "checksum_sha256"),
                              ("threshold_method_sha256", "threshold_method_sha256"))]
    with pytest.raises(sealed.SealedScopeOpeningError, match="does not allow exactly"):
        L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs[:1]))
    with pytest.raises(sealed.SealedScopeOpeningError, match="both reports"):
        L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs, applies_to="this_scope"))
    with pytest.raises(sealed.SealedScopeOpeningError, match="is for"):
        L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs, scope_id=WY))
    receipt = L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs))
    assert receipt["override"]["decision_ref"].startswith("docs/decision_log.md")
    assert receipt["override"]["applies_to"] == "both_reports"


def test_an_override_without_a_difference_refuses(L):
    L.claim(WY)
    with pytest.raises(sealed.SealedScopeOpeningError, match="nothing differs"):
        L.claim(HO, override_decision_path=_override(L.tmp, []))


def test_scoring_code_changed_since_the_freeze_refuses(L):
    (L.repo / "src" / "events.py").write_text("def events(): return 3\n", encoding="utf-8")
    with pytest.raises(sealed.SealedScopeOpeningError, match="scoring must be identical"):
        L.claim(WY)
    (L.repo / "src" / "events.py").unlink()
    with pytest.raises(sealed.SealedScopeOpeningError, match="checkout missing"):
        L.claim(WY)
    assert not L.stage_root.exists()


def test_scoring_procedure_record_checks(L):
    proc = dict(L.procedure)
    proc["comparisons"] = ["C1"]
    with pytest.raises(sealed.SealedScopeOpeningError, match="checksum does not match"):
        sealed.verify_scoring_procedure(proc)
    bad = {k: v for k, v in L.procedure.items() if k not in ("checksum_sha256", "event_rule")}
    bad["checksum_sha256"] = canonical_json_sha256(bad)
    with pytest.raises(sealed.SealedScopeOpeningError, match="lacks"):
        sealed.verify_scoring_procedure(bad)
    with pytest.raises(sealed.SealedScopeOpeningError, match="40-hex"):
        _procedure(L.repo, commit="abc")
    with pytest.raises(sealed.SealedScopeOpeningError, match="not found"):
        sealed.build_scoring_procedure(L.repo, stage_id="stage1", scoring_commit=COMMIT,
                                       scoring_files=["src/nope.py"], threshold_method={"x": 1},
                                       metric_spec={"id": "m"}, event_rule={"id": "e"}, comparisons=["C1"],
                                       presentation={"p": 1})
    with pytest.raises(sealed.SealedScopeOpeningError, match="procedure is for stage2"):
        L.claim(WY, scoring_procedure=_procedure(L.repo, stage_id="stage2"))


def test_contract_for_another_scope_refuses(L):
    with pytest.raises(sealed.SealedScopeOpeningError, match="contract is for"):
        L.claim(HO, scope_contract=_contract(WY))


@pytest.mark.parametrize("what", ["contract", "manifest"])
def test_tampered_contract_or_manifest_refuses(L, what):
    contract, manifest = _contract(WY), _manifest()
    if what == "contract":
        contract["what"] = "edited"
    else:
        manifest["n_evaluations"] = 4
    with pytest.raises(sealed.SealedScopeOpeningError, match="checksum does not match"):
        L.claim(WY, scope_contract=contract, manifest=manifest)
    assert not L.stage_root.exists()


@pytest.mark.parametrize("field,value", [
    ("stage_id", "stage2"), ("scope_id", HO), ("scope_contract_sha256", "d" * 64),
    ("manifest_sha256", "f" * 64), ("scoring_procedure_sha256", "e" * 64), ("expected_commit", "9" * 40),
    ("packages", {"pkg_v003": "b" * 64}),
])
def test_approval_for_another_launch_refuses(L, field, value):
    with pytest.raises(sealed.SealedScopeOpeningError, match=f"{field} is"):
        L.claim(WY, approval_override={field: value})
    assert not L.stage_root.exists()


def test_missing_or_incomplete_approval_refuses(L):
    with pytest.raises(sealed.SealedScopeOpeningError, match="cannot read approval file"):
        L.claim(WY, approval_path=L.tmp / "nope.json")
    with pytest.raises(sealed.SealedScopeOpeningError, match="lacks"):
        L.claim(WY, approval_override={"approved_by": ""})


def test_bad_commit_stage_or_packages_refuse(L):
    with pytest.raises(sealed.SealedScopeOpeningError, match="40-hex"):
        L.claim(WY, expected_commit="abc", approval_override={"expected_commit": "abc"})
    with pytest.raises(sealed.SealedScopeOpeningError, match="is not a stage identifier"):
        L.claim(WY, stage_id="wy2026")
    with pytest.raises(sealed.SealedScopeOpeningError, match="no data package named"):
        L.claim(WY, packages={})
    bad = {"pkg": "not-a-sha"}
    with pytest.raises(sealed.SealedScopeOpeningError, match="is not a sha256"):
        L.claim(WY, packages=bad, approval_override={"packages": bad})


@pytest.mark.parametrize("trace", [sealed.STAGING_NAME, sealed.FINAL_NAME, sealed.THRESHOLDS_NAME,
                                   sealed.FAILED_PREFIX + "_1"])
def test_any_trace_of_an_earlier_attempt_refuses(L, trace):
    (sealed.scope_root(L.stage_root, WY) / trace).mkdir(parents=True)
    with pytest.raises(sealed.SealedScopeOpeningError, match="already opened"):
        L.claim(WY)
    assert not (sealed.scope_root(L.stage_root, WY) / sealed.RECEIPT_NAME).exists()


def test_a_lost_race_refuses(L, monkeypatch):
    root = sealed.scope_root(L.stage_root, WY)
    root.mkdir(parents=True)
    monkeypatch.setattr(sealed, "check_not_opened", lambda stage_root, scope_id: None)
    real = sealed.stage_receipts

    def racing(stage_root, *, stage_id):
        out = real(stage_root, stage_id=stage_id)
        (root / sealed.RECEIPT_NAME).write_text("{}", encoding="utf-8")
        return out

    monkeypatch.setattr(sealed, "stage_receipts", racing)
    with pytest.raises(sealed.SealedScopeOpeningError, match="another process won"):
        L.claim(WY)
    assert not (root / sealed.STAGING_NAME).exists()


def test_thresholds_are_frozen_once_before_any_prediction(L):
    with pytest.raises(sealed.SealedScopeOpeningError, match="no claimed opening"):
        sealed.freeze_scope_thresholds(L.stage_root, WY, table_path=L.table(WY))
    L.claim(WY)
    staging = sealed.scope_staging_dir(L.stage_root, WY)
    pred = staging / "dev_wy2026" / "runs" / "r" / "test" / "model_epoch001" / sealed.PREDICTION_FILE_NAME
    pred.parent.mkdir(parents=True)
    pred.write_bytes(b"synthetic")
    with pytest.raises(sealed.SealedScopeOpeningError, match="before the thresholds were frozen"):
        sealed.freeze_scope_thresholds(L.stage_root, WY, table_path=L.table(WY))
    pred.unlink()
    rec = sealed.freeze_scope_thresholds(L.stage_root, WY, table_path=L.table(WY))
    assert rec["table_sha256"] == sha256_path(L.table(WY))
    assert rec["threshold_method_sha256"] == L.procedure["threshold_method_sha256"]
    with pytest.raises(sealed.SealedScopeOpeningError, match="frozen once"):
        sealed.freeze_scope_thresholds(L.stage_root, WY, table_path=L.table(WY))


def test_finalise_needs_thresholds_and_the_recorded_hashes(L):
    L.claim(WY)
    f = sealed.scope_staging_dir(L.stage_root, WY) / "report.json"
    f.write_text("{}", encoding="utf-8")
    good = {"report.json": sha256_path(f)}
    with pytest.raises(sealed.SealedScopeOpeningError, match="never frozen"):
        sealed.finalise_scope_opening(L.stage_root, WY, outputs=good)
    table = L.table(WY)
    sealed.freeze_scope_thresholds(L.stage_root, WY, table_path=table)
    with pytest.raises(sealed.SealedScopeOpeningError, match="no outputs"):
        sealed.finalise_scope_opening(L.stage_root, WY, outputs={})
    with pytest.raises(sealed.SealedScopeOpeningError, match="recorded"):
        sealed.finalise_scope_opening(L.stage_root, WY, outputs={"report.json": "0" * 64})
    table.write_text("basin,q2,q5\nsynthetic,9,9\n", encoding="utf-8")
    with pytest.raises(sealed.SealedScopeOpeningError, match="changed or vanished"):
        sealed.finalise_scope_opening(L.stage_root, WY, outputs=good)
    table.write_text("basin,q2,q5\nsynthetic,1,2\n", encoding="utf-8")
    final = sealed.finalise_scope_opening(L.stage_root, WY, outputs=good)
    root = sealed.scope_root(L.stage_root, WY)
    assert final == root / sealed.FINAL_NAME and not (root / sealed.STAGING_NAME).exists()
    rec = json.loads((final / sealed.OUTPUTS_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert rec["receipt_sha256"] == sha256_path(root / sealed.RECEIPT_NAME)
    assert rec["thresholds_sha256"] == sha256_path(root / sealed.THRESHOLDS_NAME)
    assert sealed.scope_report(L.stage_root, WY)["files"] == ["report.json"]
    with pytest.raises(sealed.SealedScopeOpeningError, match="no claimed opening"):
        sealed.finalise_scope_opening(L.stage_root, WY, outputs=good)
    with pytest.raises(sealed.SealedScopeOpeningError, match="already opened"):
        L.claim(WY)


def test_both_scopes_finalise_into_separate_reports(L):
    L.run_through(WY)
    L.run_through(HO)
    reports = {sid: sealed.scope_report(L.stage_root, sid) for sid in sealed.SEALED_SCOPES}
    assert reports[WY]["folder"] != reports[HO]["folder"]
    assert all(r["files"] == ["report.json"] for r in reports.values())


def test_an_earlier_stage_does_not_block_a_later_stage(L):
    L.claim(WY)
    receipt = (sealed.scope_root(L.stage_root, WY) / sealed.RECEIPT_NAME).as_posix()
    assert sealed.find_existing_openings(L.tmp, stage_id="stage1") == [receipt]
    assert sealed.find_existing_openings(L.tmp, stage_id="stage2") == []
    unreadable = L.tmp / "odd" / sealed.RECEIPT_NAME
    unreadable.parent.mkdir()
    unreadable.write_text("not json", encoding="utf-8")
    assert sealed.find_existing_openings(L.tmp, stage_id="stage2") == [unreadable.as_posix()]
    proc2 = _procedure(L.repo, stage_id="stage2")
    contract = _contract(WY)
    approval = _approval(L.tmp / "a2", scope_id=WY, contract=contract, manifest=L.manifest, procedure=proc2,
                         stage_id="stage2")
    receipt2 = sealed.claim_scope_opening(
        L.tmp / "stage2_root", scope_id=WY, stage_id="stage2", approval_path=approval, scope_contract=contract,
        manifest=L.manifest, scoring_procedure=proc2, repo_root=L.repo, expected_commit=COMMIT, packages=PKG)
    assert receipt2["stage_id"] == "stage2" and receipt2["earlier_openings_same_stage"] == {}


def test_a_stage_root_holds_one_stage(L):
    L.claim(WY)
    with pytest.raises(sealed.SealedScopeOpeningError, match="one stage root holds one stage"):
        sealed.stage_receipts(L.stage_root, stage_id="stage2")
