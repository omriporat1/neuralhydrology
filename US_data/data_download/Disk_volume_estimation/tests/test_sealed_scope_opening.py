"""Tests for the stage-agnostic one-time opening guard: one scope at a time,
every scope of a stage scored by one frozen scoring procedure, one fixed folder
per stage.

Synthetic, checksummed contracts, manifest, scoring files and tables only: no
sealed value exists or is read here. Each test runs in a tiny temporary git
project (the module's project folder is patched to it), so the fixed folders,
the receipt scan and the checkout check all act on that project only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone

import pytest

from src.baseline import sealed_scope_opening as sealed
from src.baseline.atomic_shard_store import canonical_json_sha256, sha256_path

FROZEN_COMMIT = "a" * 40
PKG = {"pkg_v003": "b" * 64, "pkg_v002": "c" * 64}
WY, HO = sealed.SEALED_SCOPES
# A synthetic basin population (every synthetic scope contract names it).
POP = ["01000001", "01000002", "01000003"]
TABLE = "STAID,n_usable,q2_m3s,q5_m3s\n01000001,20,1.0,2.0\n01000002,20,3.0,4.0\n"
NOW = datetime(2026, 12, 15, 10, tzinfo=timezone.utc)
E = sealed.SealedScopeOpeningError
# stand-ins for the scoring files every procedure must freeze (synthetic text)
MIN_FILES = {rel: f"# synthetic stand-in for {rel}\n" for rel in sealed.MIN_SCORING_FILES}


def _git(repo, *args) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def make_git_project(tmp_path, files):
    """A tiny git project with ``files`` ({relative path: text}) committed."""
    repo = tmp_path / "p"
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(text.encode("utf-8"))
    _git(repo, "init", "-q")
    for key, value in (("user.name", "synthetic"), ("user.email", "synthetic@example.invalid"),
                       ("core.autocrlf", "false"), ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)
    _git(repo, "add", *files)
    _git(repo, "commit", "-q", "-m", "synthetic")
    return repo


def _checksum(body: dict) -> dict:
    out = dict(body)
    out["checksum_sha256"] = canonical_json_sha256(body)
    return out


def _contract(sid: str) -> dict:
    return _checksum({"scope_id": sid, "what": f"synthetic contract of {sid}",
                      "basin_population": {"count": len(POP),
                                           "membership_sha256": sealed._membership_sha256(POP)}})


def _manifest(n: int = 3) -> dict:
    return _checksum({"manifest_id": "synthetic", "n_evaluations": n})


def _procedure(*, stage_id="stage1", floor=1.0, commit=FROZEN_COMMIT):
    return sealed.build_scoring_procedure(
        stage_id=stage_id, scoring_commit=commit, scoring_files=["src/scores.py", "src/events.py"],
        threshold_method={"return_periods_years": [2, 5], "national_floor": floor},
        metric_spec={"id": "synthetic_metric_spec", "sha256": "d" * 64},
        event_rule={"id": "synthetic_event_rule"}, comparisons=["C1", "C2"],
        presentation={"reports": "one per scope, never pooled"})


def _approval(folder, *, scope_id, contract, manifest, procedure, commit, **override):
    body = {"stage_id": "stage1", "scope_id": scope_id, "scope_contract_sha256": contract["checksum_sha256"],
            "manifest_sha256": manifest["checksum_sha256"],
            "scoring_procedure_sha256": procedure["checksum_sha256"], "expected_commit": commit,
            "packages": dict(sorted(PKG.items())), "project_root": sealed._project_id(),
            "approved_by": "Omri Porat", "approved_at_utc": "2026-12-15T09:00:00Z"}
    body.update(override)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"approval_{scope_id}_{body['stage_id']}.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


class Launch:
    """A temporary git project with scoring files, package folders, and a
    ready-to-claim launch per scope and stage."""

    def __init__(self, tmp_path, tmp_path_factory, monkeypatch):
        self.tmp = tmp_path
        # short: a moved-aside attempt nests deep (Windows path limit)
        self.repo = make_git_project(tmp_path_factory.mktemp("g"), {"src/scores.py": "def score(): return 1\n",
                                                "src/events.py": "def events(): return 2\n",
                                                "README.md": "synthetic\n", **MIN_FILES,
                                                sealed.LEDGER_REL: "# synthetic ledger\n"
                                                + "\t".join(sealed.LEDGER_COLUMNS) + "\n"})
        monkeypatch.setattr(sealed, "_PROJECT_ROOT", self.repo)
        self.head = _git(self.repo, "rev-parse", "HEAD")
        self.pkg_dirs = {}
        for name in PKG:
            d = tmp_path / "pkgs" / name
            d.mkdir(parents=True)
            self.pkg_dirs[name] = str(d)
        self.manifest = _manifest()
        self.procedure = _procedure()

    def claim(self, scope_id, *, stage_id="stage1", approval_override=None, **kw):
        contract = kw.pop("scope_contract", _contract(scope_id))
        manifest = kw.pop("manifest", self.manifest)
        procedure = kw.pop("scoring_procedure", self.procedure)
        fields = {"scope_id": scope_id, "stage_id": stage_id, **(approval_override or {})}
        approval = kw.pop("approval_path", None) or _approval(
            self.tmp / "approvals", contract=contract, manifest=manifest, procedure=procedure, commit=self.head,
            **fields)
        args = dict(scope_id=scope_id, stage_id=stage_id, approval_path=approval, scope_contract=contract,
                    manifest=manifest, scoring_procedure=procedure, packages=PKG, package_dirs=self.pkg_dirs,
                    job_id="123", now=NOW)
        args.update(kw)
        return sealed.claim_scope_opening(**args)

    def record(self, scope_id, *, stage_id="stage1", receipt_path=None):
        """Append the receipt's ledger line and commit it (as after a launch)."""
        line = sealed.append_ledger_entry(receipt_path or sealed.scope_root(stage_id, scope_id) / sealed.RECEIPT_NAME)
        _git(self.repo, "commit", "-q", "-am", "ledger")
        self.head = _git(self.repo, "rev-parse", "HEAD")
        return line

    def table(self, scope_id):
        t = self.tmp / f"thresholds_{scope_id}.csv"
        t.write_text(TABLE, encoding="utf-8")
        return t

    def verify(self, scope_id, *, procedure=None, stage_id="stage1"):
        return sealed.verify_scope_for_scoring(stage_id, scope_id, scoring_procedure=procedure or self.procedure,
                                               entry_point="tests.synthetic_scorer")

    def run_through(self, scope_id, *, stage_id="stage1", **kw):
        self.claim(scope_id, stage_id=stage_id, **kw)
        sealed.freeze_scope_thresholds(stage_id, scope_id, table_path=self.table(scope_id), basin_ids=POP)
        f = sealed.scope_staging_dir(stage_id, scope_id) / "report.json"
        f.write_text(json.dumps({"scope": scope_id}), encoding="utf-8")
        return sealed.finalise_scope_opening(stage_id, scope_id, outputs={"report.json": sha256_path(f)})


@pytest.fixture
def L(tmp_path, tmp_path_factory, monkeypatch):
    return Launch(tmp_path, tmp_path_factory, monkeypatch)


# --------------------------------------------------------------------------- scopes, stages, places

def test_scopes_are_the_two_and_california_is_not_one(L):
    assert sealed.SEALED_SCOPES == ("wy2026_development", "spatial_holdout_nonca")
    assert not set(sealed.NEVER_OPENED_HERE) & set(sealed.SEALED_SCOPES)
    with pytest.raises(E, match="unknown scope"):
        L.claim("california", scope_contract=_contract("california"))


def test_stages_and_their_folders_are_fixed_in_code(L):
    assert sealed.STAGE_IDS == ("stage1", "stage2", "stage3")
    assert sealed.stage_root("stage2") == L.repo / ".scratch_local" / "sealed_openings" / "stage2"
    for bad in ("stage1_retry", "wy2026", ""):
        with pytest.raises(E, match="fixed stages"):
            sealed.stage_root(bad)
    with pytest.raises(E, match="fixed stages"):
        L.claim(WY, stage_id="stage1_retry")
    assert not (L.repo / ".scratch_local").exists()


@pytest.mark.parametrize("scope_id", sealed.SEALED_SCOPES)
def test_either_scope_opens_alone_once(L, scope_id):
    receipt = L.claim(scope_id)
    assert receipt["scope_id"] == scope_id and receipt["stage_id"] == "stage1" and receipt["job_id"] == "123"
    assert receipt["receipt_format"] == sealed.RECEIPT_FORMAT
    assert receipt["project_root"] == L.repo.resolve().as_posix()
    assert receipt["expected_commit"] == L.head
    assert receipt["scoring_procedure_sha256"] == L.procedure["checksum_sha256"]
    assert receipt["scoring_commit"] == FROZEN_COMMIT
    assert receipt["scoring_files"] == L.procedure["scoring_files"]
    assert receipt["threshold_method_sha256"] == L.procedure["threshold_method_sha256"]
    assert receipt["package_dirs"] == {k: os.path.realpath(v).replace("\\", "/") for k, v in L.pkg_dirs.items()}
    assert receipt["earlier_openings_same_stage"] == {} and receipt["override"] is None
    root = L.repo / ".scratch_local" / "sealed_openings" / "stage1" / scope_id
    assert sealed.scope_root("stage1", scope_id) == root
    assert json.loads((root / sealed.RECEIPT_NAME).read_text(encoding="utf-8")) == receipt
    assert sealed.scope_staging_dir("stage1", scope_id) == root / sealed.STAGING_NAME
    assert sealed.claimed_receipt("stage1", scope_id) == receipt
    other = HO if scope_id == WY else WY
    assert not sealed.opening_state("stage1", other)["receipt"]
    assert sealed.find_existing_openings(stage_id="stage1", scope_id=scope_id) == \
        [(root / sealed.RECEIPT_NAME).as_posix()]
    assert sealed.find_existing_openings(stage_id="stage1", scope_id=other) == []
    assert sealed.find_existing_openings(stage_id="stage2") == []
    with pytest.raises(E, match="already opened"):
        L.claim(scope_id)


@pytest.mark.parametrize("move", ["second_root", "renamed_scope_folder"])
def test_a_moved_or_renamed_receipt_still_blocks(L, move):
    """A relaunch after the earlier opening was moved aside (another root, a
    renamed folder) still finds the receipt under .scratch_local and refuses."""
    L.claim(WY)
    root = sealed.scope_root("stage1", WY)
    if move == "second_root":
        dst = L.repo / ".scratch_local" / "old_openings" / "stage1"
        dst.parent.mkdir(parents=True)
        os.replace(sealed.stage_root("stage1"), dst)
    else:
        os.replace(root, root.with_name(WY + ".old"))
    sealed.check_not_opened("stage1", WY)  # the fixed folder alone looks unopened
    with pytest.raises(E, match="already opened for stage1 or with this checkpoint manifest"):
        L.claim(WY)
    assert not (root / sealed.RECEIPT_NAME).exists()


def test_the_same_manifest_under_another_stage_refuses(L):
    L.claim(WY)
    with pytest.raises(E, match="with this checkpoint manifest"):
        L.claim(WY, stage_id="stage2", scoring_procedure=_procedure(stage_id="stage2"))
    receipt2 = L.claim(WY, stage_id="stage2", scoring_procedure=_procedure(stage_id="stage2"),
                       manifest=_manifest(5))
    assert receipt2["stage_id"] == "stage2" and receipt2["earlier_openings_same_stage"] == {}
    assert len(sealed.find_existing_openings(scope_id=WY)) == 2


def test_receipts_of_other_projects_and_of_the_old_format_are_skipped(L):
    scan = L.repo / ".scratch_local"
    other = {"receipt_format": sealed.RECEIPT_FORMAT, "project_root": "/elsewhere/project", "stage_id": "stage1",
             "scope_id": WY, "manifest_sha256": L.manifest["checksum_sha256"]}
    old = {"stage_id": "stage1", "scope_id": WY, "manifest_sha256": L.manifest["checksum_sha256"]}
    for folder, body in (("other_project", other), ("old_format", old)):
        (scan / folder).mkdir(parents=True)
        (scan / folder / sealed.RECEIPT_NAME).write_text(json.dumps(body), encoding="utf-8")
    assert sealed.project_receipts() == []
    receipt = L.claim(WY)
    assert [p for p, _ in sealed.project_receipts()] == \
        [(sealed.scope_root("stage1", WY) / sealed.RECEIPT_NAME).as_posix()]
    assert receipt["earlier_openings_same_stage"] == {}


@pytest.mark.parametrize("where,content,match", [
    ("sealed_openings/stage2/odd", "not json", "cannot read opening receipt"),
    ("sealed_openings/old", "", "cannot read opening receipt"),
    ("odd", json.dumps({"receipt_format": 9}), "unknown receipt format")])
def test_a_broken_receipt_in_the_fixed_folder_or_of_unknown_format_refuses(L, where, content, match):
    bad = L.repo / ".scratch_local" / where / sealed.RECEIPT_NAME
    bad.parent.mkdir(parents=True)
    bad.write_text(content, encoding="utf-8")
    try:
        with pytest.raises(E, match=match):
            L.claim(WY)
        assert not sealed.opening_state("stage1", WY)["receipt"]
    finally:
        bad.unlink()  # never leave a broken receipt under a .scratch_local


def test_an_unreadable_file_outside_the_fixed_folder_is_skipped_and_recorded(L):
    # Old test runs left empty receipt files in work folders; they cannot be a
    # receipt of any scope (a real one is written in the fixed folder and stays
    # readable when moved), so they are listed, not refused.
    bad = L.repo / ".scratch_local" / "t3" / "odd" / sealed.RECEIPT_NAME
    bad.parent.mkdir(parents=True)
    bad.write_text("", encoding="utf-8")
    try:
        skipped = []
        assert sealed.project_receipts(skipped) == [] and skipped == [bad.as_posix()]
        receipt = L.claim(WY)
        assert receipt["unreadable_files_skipped"] == [bad.as_posix()]
    finally:
        bad.unlink()


# --------------------------------------------------------------------------- one scoring procedure per stage

def test_second_scope_with_the_same_procedure_opens_later(L):
    L.run_through(WY)
    receipt = L.claim(HO)
    assert set(receipt["earlier_openings_same_stage"]) == {WY}
    assert receipt["earlier_openings_same_stage"][WY]["scoring_procedure_sha256"] == L.procedure["checksum_sha256"]
    assert receipt["override"] is None


def test_the_held_out_receipt_keeps_the_attribute_coverage_record(L):
    rec = {"area": {"path": "a.csv", "sha256": "a" * 64, "column": "DRAIN_SQKM"},
           "slope": {"path": "s.csv", "sha256": "b" * 64, "column": "SLOPE_PCT"},
           "n_basins": 3, "missing": {"area": [], "slope": ["09000002"]}, "gap_list_sha256": "c" * 64}
    with pytest.raises(sealed.SealedScopeOpeningError, match="held-out scope"):
        L.claim(WY, holdout_attribute_coverage=rec)
    with pytest.raises(sealed.SealedScopeOpeningError, match="as a mapping"):
        L.claim(HO, holdout_attribute_coverage=[rec])
    assert not sealed.opening_state("stage1", WY)["receipt"]
    assert not sealed.opening_state("stage1", HO)["receipt"]
    receipt = L.claim(HO, holdout_attribute_coverage=rec)
    assert receipt["holdout_attribute_coverage"] == rec
    on_disk = sealed.scope_root("stage1", HO) / sealed.RECEIPT_NAME
    assert json.loads(on_disk.read_text(encoding="utf-8"))["holdout_attribute_coverage"] == rec
    assert "holdout_attribute_coverage" not in L.claim(WY)


@pytest.mark.parametrize("change", ["floor", "commit", "manifest"])
def test_second_scope_scored_differently_refuses(L, change):
    L.claim(WY)
    kw = {}
    if change == "floor":
        kw["scoring_procedure"] = _procedure(floor=2.0)
    elif change == "commit":
        kw["scoring_procedure"] = _procedure(commit="e" * 40)
    else:
        kw["manifest"] = _manifest(4)
    with pytest.raises(E, match="scored differently"):
        L.claim(HO, **kw)
    assert not sealed.opening_state("stage1", HO)["receipt"]


def _override(tmp_path, diffs, **kw):
    body = {"decision_ref": "docs/decision_log.md 2027-01-10 (synthetic)", "stage_id": "stage1", "scope_id": HO,
            "allows": diffs, "applies_to": "both_reports", "approved_by": "Omri Porat",
            "approved_at_utc": "2027-01-10T09:00:00Z"}
    body.update(kw)
    p = tmp_path / "override.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


def _floor_diffs(old, new):
    return [{"earlier_scope": WY, "key": key, "earlier": old[src], "now": new[src]}
            for key, src in (("scoring_procedure_sha256", "checksum_sha256"),
                             ("threshold_method_sha256", "threshold_method_sha256"))]


def test_a_logged_decision_allows_exactly_the_difference_and_forces_a_rescore(L):
    L.run_through(WY)
    assert sealed.scope_report("stage1", WY)["rescored"] is False
    new = _procedure(floor=2.0)
    diffs = _floor_diffs(L.procedure, new)
    with pytest.raises(E, match="does not allow exactly"):
        L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs[:1]))
    with pytest.raises(E, match="both reports"):
        L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs, applies_to="this_scope"))
    with pytest.raises(E, match="is for"):
        L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs, scope_id=WY))
    receipt = L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, diffs))
    assert receipt["override"]["decision_ref"].startswith("docs/decision_log.md")
    assert receipt["override"]["applies_to"] == "both_reports"
    marker = json.loads((sealed.scope_root("stage1", WY) / sealed.RESCORE_NAME).read_text(encoding="utf-8"))
    assert marker["required_procedure_sha256"] == new["checksum_sha256"] and marker["caused_by_scope"] == HO
    # The earlier scope's report refuses until it is re-scored with the new procedure.
    with pytest.raises(E, match="must be re-scored"):
        sealed.scope_report("stage1", WY)
    with pytest.raises(E, match="is not the one this scope is scored with"):
        L.verify(WY)
    rec = L.verify(WY, procedure=new)
    assert rec["rescore"] is True and rec["procedure_sha256"] == new["checksum_sha256"]
    report = sealed.scope_report("stage1", WY)
    assert report["rescored"] is True and report["files"] == ["report.json"]


def test_a_pending_rescore_refuses_another_override(L):
    L.claim(WY)
    (sealed.scope_root("stage1", WY) / sealed.RESCORE_NAME).write_text("{}", encoding="utf-8")
    new = _procedure(floor=2.0)
    with pytest.raises(E, match="re-score is already pending"):
        L.claim(HO, scoring_procedure=new, override_decision_path=_override(L.tmp, _floor_diffs(L.procedure, new)))
    assert not sealed.opening_state("stage1", HO)["receipt"]


def test_an_override_without_a_difference_refuses(L):
    L.claim(WY)
    with pytest.raises(E, match="nothing differs"):
        L.claim(HO, override_decision_path=_override(L.tmp, []))


def test_scoring_code_changed_since_the_freeze_refuses(L):
    (L.repo / "src" / "events.py").write_text("def events(): return 3\n", encoding="utf-8")
    with pytest.raises(E, match="scoring must be identical"):
        L.claim(WY)
    (L.repo / "src" / "events.py").unlink()
    with pytest.raises(E, match="checkout missing"):
        L.claim(WY)
    assert not sealed.stage_root("stage1").exists()


def test_the_minimum_scoring_files_are_always_frozen(L):
    # Omri, 2026-12-06 (B-Q5, review finding 11): listed or not, they are frozen
    assert set(sealed.MIN_SCORING_FILES) <= set(L.procedure["scoring_files"])
    assert {"src/scores.py", "src/events.py"} <= set(L.procedure["scoring_files"])
    # a record that leaves one out refuses, even with a correct checksum
    for rel in sealed.MIN_SCORING_FILES:
        bad = {k: v for k, v in L.procedure.items() if k != "checksum_sha256"}
        bad["scoring_files"] = {f: s for f, s in bad["scoring_files"].items() if f != rel}
        bad["checksum_sha256"] = canonical_json_sha256(bad)
        with pytest.raises(E, match="leaves out required scoring files"):
            sealed.verify_scoring_procedure(bad)
    # one missing from the checkout refuses the freeze
    (L.repo / sealed.MIN_SCORING_FILES[-1]).unlink()
    with pytest.raises(E, match="not found"):
        _procedure()


def test_the_minimum_scoring_files_cover_every_project_module_the_sealed_event_score_entry_imports():
    # review 2026-12-13, finding 8: the entry ran through two modules the frozen list left out
    import ast
    from pathlib import Path
    project = Path(__file__).resolve().parents[1]
    tree = ast.parse((project / "src/baseline/sealed_event_scores.py").read_text(encoding="utf-8"))
    imported = {f"src/baseline/{a.name}.py" for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.level == 1 and not node.module for a in node.names}
    imported |= {f"src/baseline/{node.module}.py" for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module}
    assert {"src/baseline/sealed_opening_hour_scores.py", "src/baseline/sealed_slot_layout.py"} <= imported
    # review 2026-12-13, F1: the entry no longer imports the opening runner module
    assert "src/baseline/wy2026_opening.py" not in imported
    # the receipt/hash helpers (atomic_shard_store) and the scope rules (sealed_scope_opening) are the
    # freeze machinery itself, not scoring code
    assert imported - {"src/baseline/atomic_shard_store.py", "src/baseline/sealed_scope_opening.py"} \
        <= set(sealed.MIN_SCORING_FILES)


def test_the_minimum_scoring_files_cover_the_event_score_shared_files_and_not_the_opening_runner():
    # review 2026-12-13, F2: every file the event-score freeze fingerprints is frozen in the procedure;
    # F1: the opening runner module is not, only the small slot layout module
    from src.baseline import wy_rotation_event_scores as ev
    assert set(ev.SHARED_FILES) <= set(sealed.MIN_SCORING_FILES)
    assert "src/baseline/wy2026_opening.py" not in sealed.MIN_SCORING_FILES
    assert "src/baseline/sealed_slot_layout.py" in sealed.MIN_SCORING_FILES


def test_a_minimum_scoring_file_edited_since_the_freeze_refuses(L):
    path = L.repo / "src/baseline/nh_raw_space_evaluation.py"
    path.write_text("# a change to the inverse conversion\n", encoding="utf-8")
    _git(L.repo, "commit", "-q", "-am", "edit the inverse conversion")
    L.head = _git(L.repo, "rev-parse", "HEAD")
    with pytest.raises(E, match="nh_raw_space_evaluation.py differs from the frozen scoring procedure"):
        L.claim(WY)
    assert not sealed.stage_root("stage1").exists()


@pytest.mark.parametrize("rel", ["../outside.py", "/abs/scores.py", "C:/scores.py", "src\\scores.py",
                                 "./src/scores.py", "src//scores.py", ""])
def test_a_scoring_file_must_be_a_plain_project_path(L, rel):
    with pytest.raises(E, match="plain project-relative path"):
        sealed.build_scoring_procedure(stage_id="stage1", scoring_commit=FROZEN_COMMIT, scoring_files=[rel],
                                       threshold_method={"x": 1}, metric_spec={"id": "m"},
                                       event_rule={"id": "e"}, comparisons=["C1"], presentation={"p": 1})
    bad = {k: v for k, v in L.procedure.items() if k != "checksum_sha256"}
    bad["scoring_files"] = {**bad["scoring_files"], rel: "e" * 64}
    bad["checksum_sha256"] = canonical_json_sha256(bad)
    with pytest.raises(E, match="plain project-relative path"):
        sealed.verify_scoring_procedure(bad)


def test_scoring_procedure_record_checks(L):
    proc = dict(L.procedure)
    proc["comparisons"] = ["C1"]
    with pytest.raises(E, match="checksum does not match"):
        sealed.verify_scoring_procedure(proc)
    bad = {k: v for k, v in L.procedure.items() if k not in ("checksum_sha256", "event_rule")}
    bad["checksum_sha256"] = canonical_json_sha256(bad)
    with pytest.raises(E, match="lacks"):
        sealed.verify_scoring_procedure(bad)
    with pytest.raises(E, match="40-hex"):
        _procedure(commit="abc")
    with pytest.raises(E, match="fixed stages"):
        _procedure(stage_id="stage9")
    with pytest.raises(E, match="not found"):
        sealed.build_scoring_procedure(stage_id="stage1", scoring_commit=FROZEN_COMMIT,
                                       scoring_files=["src/nope.py"], threshold_method={"x": 1},
                                       metric_spec={"id": "m"}, event_rule={"id": "e"}, comparisons=["C1"],
                                       presentation={"p": 1})
    with pytest.raises(E, match="procedure is for stage2"):
        L.claim(WY, scoring_procedure=_procedure(stage_id="stage2"))


# --------------------------------------------------------------------------- launch identity

def test_contract_for_another_scope_refuses(L):
    with pytest.raises(E, match="contract is for"):
        L.claim(HO, scope_contract=_contract(WY))


@pytest.mark.parametrize("what", ["contract", "manifest"])
def test_tampered_contract_or_manifest_refuses(L, what):
    contract, manifest = _contract(WY), _manifest()
    if what == "contract":
        contract["what"] = "edited"
    else:
        manifest["n_evaluations"] = 4
    with pytest.raises(E, match="checksum does not match"):
        L.claim(WY, scope_contract=contract, manifest=manifest)
    assert not sealed.stage_root("stage1").exists()


@pytest.mark.parametrize("field,value", [
    ("stage_id", "stage2"), ("scope_id", HO), ("scope_contract_sha256", "d" * 64),
    ("manifest_sha256", "f" * 64), ("scoring_procedure_sha256", "e" * 64), ("expected_commit", "9" * 40),
    ("packages", {"pkg_v003": "b" * 64}), ("project_root", "/another/clone/of/the/project"),
])
def test_approval_for_another_launch_refuses(L, field, value):
    with pytest.raises(E, match=f"{field} is"):
        L.claim(WY, approval_override={field: value})
    assert not sealed.stage_root("stage1").exists()


def test_missing_or_incomplete_approval_refuses(L):
    with pytest.raises(E, match="cannot read approval file"):
        L.claim(WY, approval_path=L.tmp / "nope.json")
    with pytest.raises(E, match="lacks"):
        L.claim(WY, approval_override={"approved_by": ""})


def test_the_checkout_must_be_clean_at_the_approved_commit(L):
    readme = L.repo / "README.md"
    readme.write_text("edited\n", encoding="utf-8")
    with pytest.raises(E, match="modified tracked files"):
        L.claim(WY)
    _git(L.repo, "commit", "-q", "-am", "a later commit")  # HEAD moves past the approved commit
    with pytest.raises(E, match="expected_commit is"):
        L.claim(WY)
    L.head = _git(L.repo, "rev-parse", "HEAD")
    (L.repo / "untracked_evidence.txt").write_text("generated\n", encoding="utf-8")
    assert L.claim(WY)["expected_commit"] == L.head  # untracked files do not block


def test_packages_and_their_folders(L, tmp_path):
    with pytest.raises(E, match="no data package named"):
        L.claim(WY, packages={})
    with pytest.raises(E, match="do not match the packages"):
        L.claim(WY, package_dirs={"pkg_v003": L.pkg_dirs["pkg_v003"]})
    with pytest.raises(E, match="not found"):
        L.claim(WY, package_dirs={**L.pkg_dirs, "pkg_v002": str(tmp_path / "missing")})
    bad = {"pkg": "not-a-sha"}
    with pytest.raises(E, match="is not a sha256"):
        L.claim(WY, packages=bad, package_dirs={"pkg": L.pkg_dirs["pkg_v003"]}, approval_override={"packages": bad})
    assert not sealed.stage_root("stage1").exists()


@pytest.mark.parametrize("trace", [sealed.STAGING_NAME, sealed.FINAL_NAME, sealed.THRESHOLDS_NAME,
                                   sealed.FAILED_PREFIX + "_1"])
def test_any_trace_of_an_earlier_attempt_refuses(L, trace):
    (sealed.scope_root("stage1", WY) / trace).mkdir(parents=True)
    with pytest.raises(E, match="already opened"):
        L.claim(WY)
    assert not (sealed.scope_root("stage1", WY) / sealed.RECEIPT_NAME).exists()


def test_a_lost_race_refuses(L, monkeypatch):
    root = sealed.scope_root("stage1", WY)
    root.mkdir(parents=True)
    monkeypatch.setattr(sealed, "check_not_opened", lambda stage_id, scope_id: None)
    real = sealed._check_earlier

    def racing(*args, **kw):
        out = real(*args, **kw)
        (root / sealed.RECEIPT_NAME).write_text("{}", encoding="utf-8")
        return out

    monkeypatch.setattr(sealed, "_check_earlier", racing)
    with pytest.raises(E, match="another process won"):
        L.claim(WY)
    assert not (root / sealed.STAGING_NAME).exists()


# --------------------------------------------------------------------------- thresholds, scoring, finalise

def test_thresholds_are_frozen_once_before_any_prediction(L):
    with pytest.raises(E, match="no claimed opening"):
        sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    L.claim(WY)
    root = sealed.scope_root("stage1", WY)
    staging = sealed.scope_staging_dir("stage1", WY)
    inside = staging / "dev26" / "r" / sealed.PREDICTION_FILE_NAME  # short: test paths are deep
    stray = root / "stray_run" / sealed.PREDICTION_FILE_NAME  # outside staging, inside the scope folder
    for pred in (inside, stray):
        pred.parent.mkdir(parents=True)
        pred.write_bytes(b"synthetic")
        with pytest.raises(E, match="before the thresholds were frozen"):
            sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
        pred.unlink()
    rec = sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    copy = root / sealed.THRESHOLDS_TABLE_NAME
    assert rec["table_sha256"] == sha256_path(L.table(WY)) == sha256_path(copy)
    assert rec["table_file"] == sealed.THRESHOLDS_TABLE_NAME and rec["id_column"] == "STAID"
    assert (rec["n_rows"], rec["population_count"], rec["population_basins_without_row"]) == (2, 3, 1)
    assert rec["threshold_method_sha256"] == L.procedure["threshold_method_sha256"]
    with pytest.raises(E, match="frozen once"):
        sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)


def test_verify_before_scoring_writes_a_record(L):
    with pytest.raises(E, match="no claimed opening"):
        L.verify(WY)
    L.claim(WY)
    with pytest.raises(E, match="never frozen"):
        L.verify(WY)
    table = L.table(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=table, basin_ids=POP)
    with pytest.raises(E, match="entry_point"):
        sealed.verify_scope_for_scoring("stage1", WY, scoring_procedure=L.procedure, entry_point="")
    rec = L.verify(WY)
    assert rec["entry_point"] == "tests.synthetic_scorer" and rec["rescore"] is False
    assert rec["head"] == L.head and rec["dirty_tracked_files"] == []
    assert rec["procedure_sha256"] == L.procedure["checksum_sha256"]
    assert sealed.scoring_records("stage1", WY) == [rec]
    with pytest.raises(E, match="is not the one this scope is scored with"):
        L.verify(WY, procedure=_procedure(floor=2.0))
    table.unlink()  # review 2026-12-07, item 5: scoring checks the copy in the scope folder
    assert L.verify(WY)["rescore"] is False
    copy = sealed.scope_root("stage1", WY) / sealed.THRESHOLDS_TABLE_NAME
    os.chmod(copy, 0o644)
    copy.write_text(TABLE.replace("3.0", "9.0"), encoding="utf-8")
    with pytest.raises(E, match="changed or vanished"):
        L.verify(WY)
    copy.write_text(TABLE, encoding="utf-8")
    assert len(sealed.scoring_records("stage1", WY)) == 2


def test_a_scoring_file_edited_after_the_claim_refuses_scoring(L):
    L.claim(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    L.verify(WY)
    events = L.repo / "src" / "events.py"
    original = events.read_bytes()
    events.write_text("def events(): return 99  # edited after seeing numbers\n", encoding="utf-8")
    with pytest.raises(E, match="scoring must be identical"):
        L.verify(WY)
    assert len(sealed.scoring_records("stage1", WY)) == 1
    events.write_bytes(original)
    L.verify(WY)
    assert len(sealed.scoring_records("stage1", WY)) == 2


def test_an_edited_tracked_file_under_src_refuses_scoring(L):
    """Review 2026-12-07, item 3: an edited tracked file under src/ (one not
    on the frozen list) refuses scoring; one elsewhere is only recorded."""
    helper = L.repo / "src" / "helper.py"
    helper.write_text("def helper(): return 1\n", encoding="utf-8")
    _git(L.repo, "add", "src/helper.py")
    _git(L.repo, "commit", "-q", "-m", "a helper the scorer imports")
    L.head = _git(L.repo, "rev-parse", "HEAD")
    L.claim(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    helper.write_text("def helper(): return 2  # tweaked after seeing numbers\n", encoding="utf-8")
    with pytest.raises(E, match=r"modified tracked file\(s\) under src/ \['src/helper.py'\]"):
        L.verify(WY)
    assert sealed.scoring_records("stage1", WY) == []
    helper.write_text("def helper(): return 1\n", encoding="utf-8")
    readme = L.repo / "README.md"
    readme.write_text("synthetic, edited\n", encoding="utf-8")
    rec = L.verify(WY)
    assert [ln[3:] for ln in rec["dirty_tracked_files"]] == ["README.md"]


def test_modified_src_files_reads_porcelain_lines_under_the_project_prefix():
    prefix = "US_data/x/"
    lines = [" M US_data/x/src/a.py", "M  US_data/x/scripts/b.py", " M src/outside_project.py",
             "R  US_data/x/src/old.py -> US_data/x/docs/new.md", "R  US_data/x/docs/c.md -> US_data/x/src/c.py",
             ' M "US_data/x/src/with space.py"']
    assert sealed.modified_src_files(lines, prefix) == ["US_data/x/src/a.py", "US_data/x/src/c.py",
                                                       "US_data/x/src/old.py", "US_data/x/src/with space.py"]
    assert sealed.modified_src_files([" M src/a.py", " M README.md"], "") == ["src/a.py"]
    assert sealed.modified_src_files([], prefix) == []


def test_finalise_needs_thresholds_the_exact_file_list_and_the_recorded_hashes(L):
    L.claim(WY)
    staging = sealed.scope_staging_dir("stage1", WY)
    f = staging / "report.json"
    f.write_text("{}", encoding="utf-8")
    good = {"report.json": sha256_path(f)}
    with pytest.raises(E, match="never frozen"):
        sealed.finalise_scope_opening("stage1", WY, outputs=good)
    table = L.table(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=table, basin_ids=POP)
    with pytest.raises(E, match="no outputs"):
        sealed.finalise_scope_opening("stage1", WY, outputs={})
    with pytest.raises(E, match="recorded"):
        sealed.finalise_scope_opening("stage1", WY, outputs={"report.json": "0" * 64})
    with pytest.raises(E, match=r"missing \['forgotten.json'\]"):
        sealed.finalise_scope_opening("stage1", WY, outputs={**good, "forgotten.json": "0" * 64})
    extra = staging / "sub" / "unlisted.csv"
    extra.parent.mkdir()
    extra.write_text("x\n", encoding="utf-8")
    with pytest.raises(E, match=r"unlisted \['sub/unlisted.csv'\]"):
        sealed.finalise_scope_opening("stage1", WY, outputs=good)
    shutil.rmtree(extra.parent)
    copy = sealed.scope_root("stage1", WY) / sealed.THRESHOLDS_TABLE_NAME
    os.chmod(copy, 0o644)
    copy.unlink()
    with pytest.raises(E, match="changed or vanished"):
        sealed.finalise_scope_opening("stage1", WY, outputs=good)
    copy.write_text(TABLE, encoding="utf-8")
    final = sealed.finalise_scope_opening("stage1", WY, outputs=good)
    root = sealed.scope_root("stage1", WY)
    assert final == root / sealed.FINAL_NAME and not (root / sealed.STAGING_NAME).exists()
    rec = json.loads((final / sealed.OUTPUTS_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert rec["receipt_sha256"] == sha256_path(root / sealed.RECEIPT_NAME)
    assert rec["thresholds_sha256"] == sha256_path(root / sealed.THRESHOLDS_NAME)
    assert sealed.scope_report("stage1", WY)["files"] == ["report.json"]
    L.verify(WY)  # scoring reads the finalised folder; the guard still works there
    with pytest.raises(E, match="no open staging folder"):
        sealed.finalise_scope_opening("stage1", WY, outputs=good)
    with pytest.raises(E, match="already opened"):
        L.claim(WY)


def test_both_scopes_finalise_into_separate_reports(L):
    L.run_through(WY)
    L.run_through(HO)
    reports = {sid: sealed.scope_report("stage1", sid) for sid in sealed.SEALED_SCOPES}
    assert reports[WY]["folder"] != reports[HO]["folder"]
    assert all(r["files"] == ["report.json"] for r in reports.values())


# --------------------------------------------------------------------------- tracked ledger (Q4 = both)

def _away(L):
    """Move every fixed folder outside .scratch_local (the receipts are gone
    from the scan; only the tracked ledger still remembers the opening)."""
    os.replace(sealed.stage_root("stage1").parent, L.tmp / "away")


def test_the_ledger_must_exist_be_tracked_and_well_formed(L):
    assert sealed.read_ledger() == []
    led = sealed.ledger_path()
    original = led.read_bytes()
    led.unlink()
    with pytest.raises(E, match="is missing"):
        sealed.read_ledger()
    led.write_bytes(original + b"wy2026_development\tstage1\tnot-a-sha\n")
    with pytest.raises(E, match="entry 1"):
        sealed.read_ledger()
    led.write_bytes(b"scope\tstage\n")
    with pytest.raises(E, match="no header"):
        sealed.read_ledger()
    led.write_bytes(original)
    _git(L.repo, "rm", "-q", "--cached", sealed.LEDGER_REL)
    _git(L.repo, "commit", "-q", "-m", "untrack the ledger")
    L.head = _git(L.repo, "rev-parse", "HEAD")
    with pytest.raises(E, match="not tracked"):
        L.claim(WY)
    assert not sealed.opening_state("stage1", WY)["receipt"]


def test_a_ledger_line_blocks_even_when_no_receipt_is_left(L):
    receipt = L.claim(WY)
    line = L.record(WY)
    cells = line.split("\t")
    assert cells == [WY, "stage1", L.manifest["checksum_sha256"], receipt["claimed_at_utc"],
                     sha256_path(sealed.scope_root("stage1", WY) / sealed.RECEIPT_NAME), "opening", "-"]
    assert sealed.read_ledger() == [dict(zip(sealed.LEDGER_COLUMNS, cells))]
    _away(L)
    assert sealed.find_existing_openings() == []
    with pytest.raises(E, match="opening ledger .* shows wy2026_development already opened"):
        L.claim(WY)
    with pytest.raises(E, match="opening ledger"):  # same manifest under another stage
        L.claim(WY, stage_id="stage2", scoring_procedure=_procedure(stage_id="stage2"))
    assert not sealed.stage_root("stage1").exists() and not sealed.stage_root("stage2").exists()
    L.claim(HO)  # the other scope is not blocked
    L.claim(WY, stage_id="stage2", scoring_procedure=_procedure(stage_id="stage2"), manifest=_manifest(5))


def test_append_refuses_a_loose_copy_a_duplicate_or_a_second_opening(L, tmp_path):
    L.claim(WY)
    rpath = sealed.scope_root("stage1", WY) / sealed.RECEIPT_NAME
    rec = json.loads(rpath.read_text(encoding="utf-8"))
    loose = tmp_path / "loose.json"
    loose.write_text(json.dumps(rec), encoding="utf-8")  # same content, not the claim's bytes
    with pytest.raises(E, match="not the bytes the claim wrote"):
        sealed.append_ledger_entry(loose)
    copy = tmp_path / "copy.json"
    shutil.copyfile(rpath, copy)  # as fetched from Moriah
    L.record(WY, receipt_path=copy)
    before = sealed.ledger_path().read_bytes()
    with pytest.raises(E, match="already in the ledger"):
        sealed.append_ledger_entry(copy)
    second = tmp_path / "second.json"
    second.write_bytes(sealed._dump({**rec, "claimed_at_utc": "2026-12-16T10:00:00Z"}))
    with pytest.raises(E, match="already shows"):
        sealed.append_ledger_entry(second)
    other_stage = tmp_path / "other_stage.json"
    other_stage.write_bytes(sealed._dump({**rec, "stage_id": "stage2"}))  # same manifest
    with pytest.raises(E, match="already shows"):
        sealed.append_ledger_entry(other_stage)
    assert sealed.ledger_path().read_bytes() == before


def test_the_membership_hash_is_the_contracts_hash():
    from src.baseline.devpop_common120_audit_contract import canonical_membership_sha256

    ids = ["09000002", "01000001", "05000003"]
    assert sealed._membership_sha256(ids) == canonical_membership_sha256(ids)


def test_a_claim_needs_the_scope_population(L):
    bad = _checksum({"scope_id": WY, "what": "no population"})
    with pytest.raises(E, match="names no basin population"):
        L.claim(WY, scope_contract=bad)
    assert L.claim(WY)["basin_population"] == {"count": 3, "membership_sha256": sealed._membership_sha256(POP)}


@pytest.mark.parametrize("case, match", [
    ("population_short", "not the population its receipt names"),
    ("population_other", "not the population its receipt names"),
    ("population_repeated", "not the population its receipt names"),
    ("row_outside", "outside the .* population"),
    ("row_repeated", "repeats STAID"),
    ("row_empty_id", "a row with no STAID"),
    ("no_id_column", "has no 'STAID' column"),
])
def test_the_threshold_table_must_fit_the_scope_population(L, case, match):
    """Review 2026-12-07, item 5: the table's basins lie in the scope's
    population (a basin may lack a row), the population is the receipt's."""
    L.claim(WY)
    ids, table = list(POP), TABLE
    if case == "population_short":
        ids = POP[:2]
    elif case == "population_other":
        ids = [*POP[:2], "01000009"]
    elif case == "population_repeated":
        ids = [*POP, POP[0]]
    elif case == "row_outside":
        table += "01000009,20,5.0,6.0\n"
    elif case == "row_repeated":
        table += "01000001,20,5.0,6.0\n"
    elif case == "row_empty_id":
        table += ",20,5.0,6.0\n"
    elif case == "no_id_column":
        table = table.replace("STAID", "basin")
    path = L.tmp / "thresholds_case.csv"
    path.write_text(table, encoding="utf-8")
    with pytest.raises(E, match=match):
        sealed.freeze_scope_thresholds("stage1", WY, table_path=path, basin_ids=ids)
    root = sealed.scope_root("stage1", WY)
    assert not (root / sealed.THRESHOLDS_NAME).exists() and not (root / sealed.THRESHOLDS_TABLE_NAME).exists()
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=list(reversed(POP)))


# --------------------------------------------------------------------------- checked technical retry (Q5)

def _crash(L):
    """A claim that crashed before any prediction: thresholds frozen, a run
    folder ``<slot>/runs/<run>/`` with what the opening copies into it (config,
    folder manifest, a checkpoint, train_data). Returns the receipt's sha256."""
    L.claim(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    run = sealed.scope_staging_dir("stage1", WY) / "d" / "runs" / "r"
    for rel in ("config.yml", sealed.RUN_FOLDER_MANIFEST_NAME, "model_epoch007.pt",
                "train_data/train_data_scaler.yml", "train_data/flashnh_split_sealing_test.json"):
        (run / rel).parent.mkdir(parents=True, exist_ok=True)
        (run / rel).write_text("synthetic: true\n", encoding="utf-8")
    return sha256_path(sealed.scope_root("stage1", WY) / sealed.RECEIPT_NAME)


def test_a_checked_retry_moves_the_crashed_attempt_aside_and_is_recorded(L):
    old_sha = _crash(L)
    L.record(WY)
    root = sealed.scope_root("stage1", WY)
    with pytest.raises(E, match="already opened"):  # a plain relaunch still refuses
        L.claim(WY)
    receipt = L.claim(WY, approval_override={"supersedes_receipt_sha256": old_sha})
    failed = root / (sealed.FAILED_PREFIX + "01")
    assert receipt["technical_retry"] == {
        "supersedes_receipt_sha256": old_sha, "failed_attempt_folder": failed.name, "attempt": 1,
        "moved": [sealed.STAGING_NAME, sealed.THRESHOLDS_TABLE_NAME, sealed.THRESHOLDS_NAME, sealed.RECEIPT_NAME],
        "checked_no_prediction_or_score_files": True}
    assert sha256_path(failed / sealed.RECEIPT_NAME) == old_sha
    assert (failed / sealed.STAGING_NAME / "d" / "runs" / "r" / "config.yml").is_file()
    rec = json.loads((failed / sealed.FAILED_RECORD_NAME).read_text(encoding="utf-8"))
    assert rec["receipt_sha256"] == old_sha and rec["attempt"] == 1 and rec["stage_id"] == "stage1"
    assert sealed.opening_state("stage1", WY) == {"receipt": True, "thresholds": False, "staging": True,
                                                  "final": False, "failed_attempts": [failed.name]}
    assert sealed.find_existing_openings(scope_id=WY) == [(root / sealed.RECEIPT_NAME).as_posix()]
    line = L.record(WY)
    assert line.split("\t")[5:] == ["technical_retry", old_sha]
    rows = sealed.read_ledger()
    assert [r["kind"] for r in rows] == ["opening", "technical_retry"]
    blocking = sealed._ledger_blocking(rows, stage_id="stage1", scope_id=WY,
                                       manifest_sha=L.manifest["checksum_sha256"])
    assert [r["kind"] for r in blocking] == ["technical_retry"]
    with pytest.raises(E, match="already opened"):
        L.claim(WY)
    assert L.claim(HO)["earlier_openings_same_stage"][WY]["claimed_at_utc"] == receipt["claimed_at_utc"]
    # the retry crashes too: a second checked retry is attempt 02
    sha2 = sha256_path(root / sealed.RECEIPT_NAME)
    third = L.claim(WY, approval_override={"supersedes_receipt_sha256": sha2})
    assert third["technical_retry"]["attempt"] == 2 and (root / (sealed.FAILED_PREFIX + "02")).is_dir()
    L.record(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)


def test_a_retry_freezes_the_same_threshold_table_as_the_crashed_attempt(L):
    """Review 2026-12-07, item 5: a retry compares its table with the one
    the moved attempt froze."""
    old_sha = _crash(L)
    L.record(WY)
    L.claim(WY, approval_override={"supersedes_receipt_sha256": old_sha})
    other = L.tmp / "thresholds_other.csv"
    other.write_text(TABLE.replace("3.0", "9.0"), encoding="utf-8")
    with pytest.raises(E, match="not the table the crashed attempt froze"):
        sealed.freeze_scope_thresholds("stage1", WY, table_path=other, basin_ids=POP)
    rec = sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    moved = sealed.scope_root("stage1", WY) / (sealed.FAILED_PREFIX + "01")
    assert sha256_path(moved / sealed.THRESHOLDS_TABLE_NAME) == rec["table_sha256"]


@pytest.mark.parametrize("case", ["prediction_file", "file_under_test", "score_file", "scoring_record",
                                  "neutral_name", "run_log", "beside_the_runs", "prediction_in_train_data",
                                  "finalised", "wrong_sha", "other_manifest", "no_receipt"])
def test_a_retry_refuses_unless_the_crash_left_nothing_and_moves_nothing(L, case):
    if case == "no_receipt":
        with pytest.raises(E, match="none found"):
            L.claim(WY, approval_override={"supersedes_receipt_sha256": "0" * 64})
        assert not sealed.scope_root("stage1", WY).exists()
        return
    sha = _crash(L)
    root = sealed.scope_root("stage1", WY)
    staging = root / sealed.STAGING_NAME
    kw, match = {}, "second opening, which needs its own logged decision"
    run = staging / "d" / "runs" / "r"
    # review 2026-12-07, item 6: an allow-list -- neutral names and folders block too
    stray = {"neutral_name": run / "events.parquet", "run_log": run / "output.log",
             "beside_the_runs": staging / "d" / "table.nc",
             "prediction_in_train_data": run / "train_data" / sealed.PREDICTION_FILE_NAME}
    if case in stray:
        stray[case].write_bytes(b"synthetic")
    elif case == "prediction_file":
        (run / sealed.PREDICTION_FILE_NAME).write_bytes(b"synthetic")
    elif case == "file_under_test":
        f = run / "test" / "e1" / "x.p"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"synthetic")
    elif case == "score_file":
        f = root / "stray" / "WY_Scores.csv"
        f.parent.mkdir()
        f.write_bytes(b"synthetic")
    elif case == "scoring_record":
        L.verify(WY)
    elif case == "finalised":
        f = staging / "report.json"
        f.write_text("{}", encoding="utf-8")
        shutil.rmtree(staging / "d")  # finalising needs every staged file listed
        sealed.finalise_scope_opening("stage1", WY, outputs={"report.json": sha256_path(f)})
        match = "finalised"
    elif case == "wrong_sha":
        sha, match = "0" * 64, "has sha256"
    elif case == "other_manifest":
        kw, match = {"manifest": _manifest(5)}, "manifest_sha256 differs"
    state = sealed.opening_state("stage1", WY)
    with pytest.raises(E, match=match):
        L.claim(WY, approval_override={"supersedes_receipt_sha256": sha}, **kw)
    assert sealed.opening_state("stage1", WY) == state and state["failed_attempts"] == []
    assert not list(root.glob(sealed.FAILED_PREFIX + "*"))


def test_a_retry_approval_must_name_a_sha256(L):
    L.claim(WY)
    with pytest.raises(E, match="supersedes_receipt_sha256 is not a sha256"):
        L.claim(WY, approval_override={"supersedes_receipt_sha256": "abc"})


# --------------------------------------------------------------------------- finalised-opening read mode
# Interface point A, option (i) (Omri 2026-12-13): the event-score job reads a
# finalised opening's run folders only after verify_scope_for_scoring wrote its
# scoring record, and only files the outputs manifest lists with the same hash.

RUN_REL = "slot_a/runs/c1_base"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        os.chmod(path, 0o644)
    path.write_text(text, encoding="utf-8")
    return path


def _finalised_with_run(L):
    L.claim(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    staging = sealed.scope_staging_dir("stage1", WY)
    for rel, text in ((f"{RUN_REL}/config.yml", "seq_length: 1\n"),
                      (f"{RUN_REL}/test/model_epoch003/test_results.p", "synthetic pickle\n"),
                      ("slot_a/other.json", "{}")):
        _write(staging / rel, text)
    outs = {p.relative_to(staging).as_posix(): sha256_path(p) for p in staging.rglob("*") if p.is_file()}
    final = sealed.finalise_scope_opening("stage1", WY, outputs=outs)
    return final, final / RUN_REL


def _read(run, rec, **kw):
    return sealed.check_finalised_run_folder("stage1", WY, run, scoring_record=rec, **kw)


def test_the_read_mode_refuses_an_opening_that_is_not_finalised(L):
    L.claim(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    run = _write(sealed.scope_staging_dir("stage1", WY) / RUN_REL / "config.yml", "x\n").parent
    rec = L.verify(WY)
    with pytest.raises(E, match="not finalised"):
        _read(run, rec)
    with pytest.raises(E, match="no claimed opening"):
        sealed.check_finalised_run_folder("stage1", HO, run, scoring_record={**rec, "scope_id": HO})


def test_the_read_mode_needs_this_jobs_scoring_record_on_disk(L):
    final, run = _finalised_with_run(L)
    with pytest.raises(E, match="no open staging folder"):  # the old path still refuses a finalised opening
        sealed.check_open_run_folder("stage1", WY, run)
    with pytest.raises(E, match="needs a scoring record"):
        _read(run, {})
    rec = L.verify(WY)
    assert rec["pid"] == os.getpid()
    assert _read(run, rec) == final
    for bad, match in (({**rec, "scope_id": HO}, "needs a scoring record"),
                       ({**rec, "stage_id": "stage2"}, "needs a scoring record"),
                       ({**rec, "rescore": True}, "needs a scoring record"),
                       ({**rec, "pid": rec["pid"] + 1}, "another process or host"),
                       ({**rec, "host": "another-host"}, "another process or host"),
                       ({**rec, "verified_at_utc": "1999-01-01T00:00:00Z"}, "is not in")):
        with pytest.raises(E, match=match):
            _read(run, bad)
    for where in (final, final.parent, L.tmp, final / "slot_a" / "missing"):
        with pytest.raises(E, match="not a folder inside the finalised opening"):
            _read(where, rec)
    with pytest.raises(E, match="must name its run folder"):
        _read(None, rec)


def test_the_read_mode_reads_only_files_the_outputs_manifest_lists_unchanged(L):
    final, run = _finalised_with_run(L)
    rec = L.verify(WY)
    pickle = run / "test" / "model_epoch003" / "test_results.p"
    _write(pickle, "edited pickle\n")
    with pytest.raises(E, match="differs from the outputs manifest"):
        _read(run, rec)
    _write(pickle, "synthetic pickle\n")
    cache = {}
    assert _read(run, rec, cache=cache) == final and len(cache) == 1
    assert _read(run, rec, cache=cache) == final  # unchanged: the cached check
    _write(pickle, "edited again, a longer pickle\n")  # a changed size is seen even with the cache
    with pytest.raises(E, match="differs from the outputs manifest"):
        _read(run, rec, cache=cache)
    _write(pickle, "synthetic pickle\n")
    extra = _write(run / "test" / "model_epoch003" / "extra.p", "unlisted\n")
    with pytest.raises(E, match="is not in the outputs manifest"):
        _read(run, rec, cache=cache)
    extra.unlink()
    assert _read(run, rec, cache=cache) == final


def test_the_read_mode_refuses_staging_a_rescore_marker_or_a_changed_receipt(L):
    final, run = _finalised_with_run(L)
    rec = L.verify(WY)
    root = sealed.scope_root("stage1", WY)
    (root / sealed.STAGING_NAME).mkdir()
    with pytest.raises(E, match="staging folder"):
        _read(run, rec)
    (root / sealed.STAGING_NAME).rmdir()
    marker = _write(root / sealed.RESCORE_NAME, "{}")
    with pytest.raises(E, match="re-score marker"):
        _read(run, rec)
    marker.unlink()
    receipt = root / sealed.RECEIPT_NAME
    _write(receipt, receipt.read_text(encoding="utf-8") + "\n")
    with pytest.raises(E, match="receipt of .* changed after verify_scope_for_scoring"):
        _read(run, rec)


def _opening_config():
    from src.baseline import nh_raw_space_evaluation as nre
    from src.baseline import sealed_slot_layout as lay

    slot = next(s for s, v in lay.EVALUATION_SLOTS.items() if v["scope_id"] == WY)
    return nre, {nre.SEALED_OPENING_CONFIG_KEY: slot, nre.SEALED_OPENING_STAGE_CONFIG_KEY: "stage1"}


def test_the_loader_check_uses_the_read_mode_only_inside_its_block(L):
    nre, cfg = _opening_config()
    final, run = _finalised_with_run(L)
    rec = L.verify(WY)
    with pytest.raises(nre.RawSpaceEvaluationError, match="no open staging folder"):
        nre.check_opening_run_folder(cfg, run)
    with nre.finalised_opening_reads(stage_id="stage1", scope_id=HO, scoring_record=rec):
        with pytest.raises(nre.RawSpaceEvaluationError, match="no open staging folder"):  # a block for another scope
            nre.check_opening_run_folder(cfg, run)
    with nre.finalised_opening_reads(stage_id="stage1", scope_id=WY, scoring_record=rec):
        assert nre._FINALISED_READ_GRANT.get()["scope_id"] == WY
        nre.check_opening_run_folder(cfg, run)
        with pytest.raises(nre.RawSpaceEvaluationError, match="already on"):
            with nre.finalised_opening_reads(stage_id="stage1", scope_id=WY, scoring_record=rec):
                pass
        with pytest.raises(nre.RawSpaceEvaluationError, match="not a folder inside the finalised opening"):
            nre.check_opening_run_folder(cfg, final)
    assert nre._FINALISED_READ_GRANT.get() is None
    with pytest.raises(nre.RawSpaceEvaluationError, match="no open staging folder"):
        nre.check_opening_run_folder(cfg, run)


def test_a_claimed_not_finalised_opening_reads_as_before_inside_the_block(L):
    nre, cfg = _opening_config()
    L.claim(WY)
    sealed.freeze_scope_thresholds("stage1", WY, table_path=L.table(WY), basin_ids=POP)
    staging = sealed.scope_staging_dir("stage1", WY)
    run = _write(staging / RUN_REL / "config.yml", "x\n").parent
    rec = L.verify(WY)
    with nre.finalised_opening_reads(stage_id="stage1", scope_id=WY, scoring_record=rec):
        nre.check_opening_run_folder(cfg, run)
        with pytest.raises(nre.RawSpaceEvaluationError, match="not inside the claimed staging folder"):
            nre.check_opening_run_folder(cfg, L.tmp)


# ----------------------------------------------------------------------------- the development freeze pin

@pytest.mark.parametrize("rule, ok", [
    ({"id": "e", sealed.DEV_FREEZE_PIN_KEY: "a" * 64}, True),
    ({"id": "e"}, False),
    ({sealed.DEV_FREEZE_PIN_KEY: "A" * 64}, False),
    ({sealed.DEV_FREEZE_PIN_KEY: "a" * 65}, False),
    ({sealed.DEV_FREEZE_PIN_KEY: 7}, False),
    ("not a mapping", False),
])
def test_the_procedure_pins_the_development_freeze_in_its_event_rule(rule, ok):
    """Item 6 (Omri 2026-12-13): ``event_rule[DEV_FREEZE_PIN_KEY]`` is the WY2021-25 development freeze
    manifest sha256 the claim records with the procedure."""
    if ok:
        assert sealed.procedure_dev_freeze_pin({"event_rule": rule}) == "a" * 64
    else:
        with pytest.raises(sealed.SealedScopeOpeningError, match="must pin the WY2021-25 development freeze"):
            sealed.procedure_dev_freeze_pin({"event_rule": rule})
    with pytest.raises(sealed.SealedScopeOpeningError, match="must pin"):
        sealed.procedure_dev_freeze_pin({})
