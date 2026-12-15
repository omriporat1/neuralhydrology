"""Finalise fix of decision log 2026-12-15 (WY2026 development finalise
refusal; Omri's choices A1 tolerance 1e-4, B1 one cut-off over the full basin
set, C1 non-frozen fix plus an approved amendment record).

Synthetic data only: fake score files (observed variances drawn here), and
the tiny temporary git project of ``test_sealed_opening_runner`` for the
HEAD check and the finalise step. No WY2026 or held-out value is read.

On Windows run with a short ``--basetemp`` (e.g. ``.scratch_local/wf``): the
claim fixture's staging paths are deep, and a long base path passes the
260-character limit (``FileNotFoundError [WinError 3]`` in ``copyfile``).
"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from src.baseline import sealed_opening_finalise_amendment as fa
from src.baseline import sealed_opening_hour_scores as hs
from src.baseline import sealed_opening_runner as runner
from src.baseline import sealed_scope_opening as sealed
from src.baseline import wy2026_opening as w
from src.baseline import wy_rotation_assessment as wa

TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from test_sealed_opening_runner import STAGE, WY, Claimed, _git  # noqa: E402

AREA = ["b98", "b99"]  # the two basins cycle 4's scorer leaves out for area (as 10246846 and 14198500 in WY2026)


# ----------------------------------------------------------------------------- fake score files

def _values(n=60, seed=3):
    rng = np.random.default_rng(seed)
    v = {f"b{i:02d}": float(x) for i, x in enumerate(rng.gamma(2.0, 0.3, size=n - 2))}
    v.update({b: float(x) for b, x in zip(AREA, rng.gamma(2.0, 0.3, size=2))})
    return v


def _noisy(values, cycle, rel=2.5e-5):
    """Each cycle's own float noise (relative, at most ``rel``); cycle 1 exact."""
    rng = np.random.default_rng(100 + cycle)
    return {b: v * (1.0 + (0.0 if cycle == 1 else rel * rng.uniform(-1, 1))) for b, v in values.items()}


def _cycle_of(p) -> int:
    for part in reversed(Path(p).parts):
        m = re.fullmatch(r"c(\d)", part)
        if m:
            return int(m.group(1))
    raise AssertionError(p)


def _fake(monkeypatch, per_cycle, *, g3=None, water_year=lambda c: 2026):
    """Fake score files: cycle -> {basin: observed variance}; ``g3``: cycle ->
    its scorer's area-excluded list."""
    g3 = g3 or {}

    def load(p):
        c = _cycle_of(p)
        wy_ = water_year(c)
        rows = [{"basin_id": b, "water_year": wy_, "obs_var_mm_h": v, "cycle": c} for b, v in per_cycle[c].items()]
        return {"cycle": c, "water_year": wy_, "gates": {"G3_area_excluded": g3.get(c)}}, {"base_nse": rows}
    monkeypatch.setattr(wa, "_load_assessment", load)


def _paths():
    return [f"c{k}" for k in range(1, 6)]


def _wy2026_like(values=None):
    """Five cycles of one year with float noise; cycle 4 lacks its two area-excluded basins."""
    values = values or _values()
    per = {c: _noisy(values, c) for c in range(1, 6)}
    for b in AREA:
        del per[4][b]
    return per, {4: list(AREA)}


# ----------------------------------------------------------------------------- 1. the one-year cut-off

def test_noise_within_tolerance_passes_and_the_record_carries_the_spread(monkeypatch):
    per = {c: _noisy(_values(), c) for c in range(1, 6)}
    _fake(monkeypatch, per)
    rec = fa.one_year_s_variance_cutoff(_paths())
    # the frozen check refuses the same files (bit-identical demand): the failure this fix answers
    with pytest.raises(hs.SealedOpeningHourScoresError, match="another observed variance"):
        hs.s_variance_cutoff(_paths())
    applied = wa._variance_thresholds({5: [{"water_year": 2026, "obs_var_mm_h": v} for v in per[5].values()]})[2026]
    assert rec["applied_cutoff_mm2_per_h2"] == applied and rec["applied_from_cycle"] == 5
    assert rec["by_water_year"]["2026"]["cutoff_mm2_per_h2"] == applied
    gap = rec["obs_variance_rel_gap"]
    assert 0 < gap["max"] <= 5e-5 and gap["median"] <= gap["p99"] <= gap["max"] and gap["n_basins"] == 60
    assert sorted(rec["per_cycle"]) == ["1", "2", "3", "4", "5"]
    assert all(v["role"] in ("applied", "checked") for v in rec["per_cycle"].values())
    assert rec["rtol"] == fa.RTOL == 1e-4 and "2026-12-15" in rec["decision_log_entry"]
    assert rec["s_years_variant"]["applicable"] is False
    json.dumps(rec)  # the sidecar is plain JSON


def test_a_real_mismatch_refuses(monkeypatch):
    per = {c: _noisy(_values(), c) for c in range(1, 6)}
    per[3]["b07"] *= 1.002  # a real difference (gauge, period, unit) moves a variance by percent, not 1e-5
    _fake(monkeypatch, per)
    with pytest.raises(fa.SealedOpeningAmendmentError, match=r"more than the relative tolerance 0.0001.*b07"):
        fa.one_year_s_variance_cutoff(_paths())
    per[3]["b07"] = _values()["b07"] * (1 + 9e-5)  # just inside the tolerance passes
    _fake(monkeypatch, per)
    fa.one_year_s_variance_cutoff(_paths())


def test_nan_meeting_a_finite_value_refuses_and_nan_with_nan_is_equal(monkeypatch):
    per = {c: _noisy(_values(), c) for c in range(1, 6)}
    for c in per:
        per[c]["b05"] = float("nan")
    _fake(monkeypatch, per)
    rec = fa.one_year_s_variance_cutoff(_paths())
    assert rec["by_water_year"]["2026"]["n_basins_finite_variance"] == 59
    per[2]["b05"] = 0.4
    _fake(monkeypatch, per)
    with pytest.raises(fa.SealedOpeningAmendmentError, match="non-finite.*b05"):
        fa.one_year_s_variance_cutoff(_paths())


@pytest.mark.parametrize("values,want", [
    ([float("inf"), 0.4], None),                 # review F4: inf next to finite gave a NaN gap and passed
    ([0.4, 0.4, float("inf")], None),
    ([float("inf"), float("-inf")], None),
    ([float("nan"), float("inf")], None),
    ([float("nan"), 0.4], None),
    ([None, 0.4], None),
    ([float("inf"), float("inf")], 0.0),          # the same non-finite value in every cycle is equal
    ([float("-inf"), float("-inf")], 0.0),
    ([float("nan"), float("nan")], 0.0),
    ([0.4, 0.4], 0.0),
    ([0.0, 0.0], 0.0),
])
def test_rel_gap_non_finite_rules(values, want):
    assert fa.rel_gap(values) == want


@pytest.mark.parametrize("vals", [
    {2: float("inf")},                            # inf in one cycle, finite in the others
    {1: float("inf"), 2: float("-inf"), 3: float("inf"), 4: float("inf"), 5: float("inf")},
    {1: float("nan"), 2: float("inf"), 3: float("nan"), 4: float("nan"), 5: float("nan")},
])
def test_any_non_finite_mismatch_refuses(monkeypatch, vals):
    per = {c: _noisy(_values(), c) for c in range(1, 6)}
    for c, v in vals.items():
        per[c]["b05"] = v
    _fake(monkeypatch, per)
    with pytest.raises(fa.SealedOpeningAmendmentError, match="non-finite.*b05"):
        fa.one_year_s_variance_cutoff(_paths())


def test_inf_in_every_cycle_is_equal_and_left_out_of_the_cut_off(monkeypatch):
    per = {c: _noisy(_values(), c) for c in range(1, 6)}
    for c in per:
        per[c]["b05"] = float("inf")
    _fake(monkeypatch, per)
    rec = fa.one_year_s_variance_cutoff(_paths())
    assert rec["by_water_year"]["2026"]["n_basins_finite_variance"] == 59


def test_area_excluded_gap_passes_and_is_information_only(monkeypatch):
    per, g3 = _wy2026_like()
    _fake(monkeypatch, per, g3=g3)
    rec = fa.one_year_s_variance_cutoff(_paths())
    c4 = rec["per_cycle"]["4"]
    assert c4["lacks_basins"] == AREA and c4["area_excluded_G3"] == AREA and c4["n_basins"] == 58
    assert c4["role"].startswith("information only")
    assert rec["by_water_year"]["2026"]["n_basins"] == 60  # B1: the cut-off is over every basin scored that year
    assert rec["applied_from_cycle"] == 5 and rec["per_cycle"]["5"]["role"] == "applied"
    assert rec["per_cycle"]["4"]["own_cutoff_mm2_per_h2"] != rec["applied_cutoff_mm2_per_h2"]


def test_any_other_missing_basin_refuses(monkeypatch):
    per, g3 = _wy2026_like()
    del per[2]["b10"]  # not on cycle 2's area-excluded list (it has none)
    _fake(monkeypatch, per, g3=g3)
    with pytest.raises(fa.SealedOpeningAmendmentError, match=r"cycle 2 did not score 1 basin.*b10"):
        fa.one_year_s_variance_cutoff(_paths())
    per, g3 = _wy2026_like()
    del per[4]["b11"]  # cycle 4 lacks one more basin than its own area list
    _fake(monkeypatch, per, g3=g3)
    with pytest.raises(fa.SealedOpeningAmendmentError, match=r"cycle 4 did not score 1 basin.*b11"):
        fa.one_year_s_variance_cutoff(_paths())
    per, g3 = _wy2026_like()  # an area-excluded basin missing from another cycle, not on that cycle's list
    del per[1][AREA[0]]
    _fake(monkeypatch, per, g3=g3)
    with pytest.raises(fa.SealedOpeningAmendmentError, match="cycle 1 did not score"):
        fa.one_year_s_variance_cutoff(_paths())


def test_the_applying_cycle_must_have_scored_every_basin(monkeypatch):
    # if the last score file were the one lacking basins, the cut-off the frozen comparison applies
    # would not be over the full set (B1): refuse rather than report another value
    per, g3 = _wy2026_like()
    _fake(monkeypatch, per, g3=g3)
    with pytest.raises(fa.SealedOpeningAmendmentError, match="comes from cycle 4.*lacks 2"):
        fa.one_year_s_variance_cutoff(["c1", "c2", "c3", "c5", "c4"])


def test_sides_of_the_cutoff_and_near_basins_are_recorded(monkeypatch):
    # 11 basins: the 10th percentile is exactly the second-smallest value (bx), so bx sits on the cut-off
    base = {f"b{i:02d}": 0.1 * (i + 1) for i in range(11)}
    del base["b01"]
    shift = {1: -4e-5, 2: 2e-5, 3: 0.0, 4: 0.0, 5: -2e-5}
    per = {c: dict(base, bx=0.15 * (1 + shift[c])) for c in range(1, 6)}
    _fake(monkeypatch, per)
    rec = fa.one_year_s_variance_cutoff(_paths())
    assert rec["applied_cutoff_mm2_per_h2"] == per[5]["bx"]
    assert rec["basins_within_rtol_of_applied_cutoff"] == ["bx"]
    # recorded, not refused (the WY2026 flip check found none): bx is below in cycle 1 only
    assert rec["basins_changing_side_between_cycles"] == [{"basin_id": "bx", "below_in_cycles": [1]}]
    assert rec["basins_below_applied_cutoff_by_cycle"] == {"1": 2, "2": 1, "3": 1, "4": 1, "5": 1}


def test_comparison_cutoff_must_match_within_tolerance(monkeypatch):
    per, g3 = _wy2026_like()
    _fake(monkeypatch, per, g3=g3)
    rec = fa.one_year_s_variance_cutoff(_paths())
    want = rec["applied_cutoff_mm2_per_h2"]
    out = fa.check_one_year_comparison_cutoff({"s_variance_thresholds_mm2_per_h2": {"2026": want * (1 + 5e-5)}}, rec)
    assert out["comparison_cutoff_mm2_per_h2"] == want * (1 + 5e-5)
    for bad in ({"2026": want * 1.01}, {"2026": want, "2025": want}, {}):
        with pytest.raises(fa.SealedOpeningAmendmentError, match="not the slot's single cut-off"):
            fa.check_one_year_comparison_cutoff({"s_variance_thresholds_mm2_per_h2": bad}, rec)
    # the frozen comparison still keys its cut-off this way (the last cycle per year wins)
    assert '"s_variance_thresholds_mm2_per_h2": {str(k): v' in inspect.getsource(wa.compare_assessment)


def test_water_year_mode(monkeypatch):
    per = {c: _values() for c in range(1, 6)}
    _fake(monkeypatch, per)
    assert fa.slot_water_year_mode(_paths()) == "one_year"
    _fake(monkeypatch, per, water_year=lambda c: 2020 + c)
    assert fa.slot_water_year_mode(_paths()) == "per_year"  # the rotation-year slot keeps the frozen pair
    _fake(monkeypatch, per, water_year=lambda c: 2026 if c < 3 else 2020 + c)
    with pytest.raises(fa.SealedOpeningAmendmentError, match="some water years but not all"):
        fa.slot_water_year_mode(_paths())


# ----------------------------------------------------------------------------- 2. the amendment record

@pytest.fixture
def C(tmp_path, tmp_path_factory, monkeypatch):
    return Claimed(tmp_path, tmp_path_factory, monkeypatch)


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _commit(C, files: dict, msg="fix"):
    for rel, text in files.items():
        (C.repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (C.repo / rel).write_text(text, encoding="utf-8")
    _git(C.repo, "add", *files)
    _git(C.repo, "commit", "-q", "-m", msg)
    return _git(C.repo, "rev-parse", "HEAD")


FIX = {"src/finalise_fix.py": "def fix(): return 3\n", "docs/note.md": "a note\n"}


def _claimed_with_fix(C):
    """Claim, the ledger commit, then a fix commit changing two files."""
    receipt = C.step_claim()["receipt"]
    C.commit_ledger()
    return receipt, _commit(C, FIX)


def _amendment(C, receipt, fix, listed=None, **over) -> dict:
    rec = {"schema": fa.AMENDMENT_SCHEMA, "schema_version": 1, "stage_id": STAGE, "scope_id": WY,
           "steps": ["finalise"], "receipt_sha256": _sha(sealed.scope_root(STAGE, WY) / sealed.RECEIPT_NAME),
           "claim_commit": receipt["expected_commit"], "fix_commit": fix,
           "scoring_procedure_sha256": C.procedure["checksum_sha256"],
           "files": sorted(FIX if listed is None else listed), "decision_log_entry": fa.DECISION_LOG_ENTRY,
           "reason": "synthetic", "approved_by": "Omri Porat", "approved_at_utc": "2026-12-15T12:00:00Z",
           "approver_words": "synthetic approval words", **over}
    p = fa.amendment_path(STAGE, WY)
    if p.exists():
        p.unlink()
    p.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def _verified(C, receipt):
    return fa.load_verified_amendment(STAGE, WY, step="finalise", receipt=receipt, scoring_procedure=C.procedure)


def test_amendment_accepts_exactly_the_listed_files(C):
    receipt, fix = _claimed_with_fix(C)
    with pytest.raises(runner.SealedOpeningRunnerError, match=r"2 file\(s\) other than the ledger"):
        runner.check_head_is_claim_plus_ledger(receipt)  # without the record: strict, as before
    assert _verified(C, receipt) is None
    _amendment(C, receipt, fix)
    rec, sha = _verified(C, receipt)
    assert sha == _sha(fa.amendment_path(STAGE, WY))
    got = runner.check_head_is_claim_plus_ledger(receipt, amendment=rec)
    assert got["amended_files"] == sorted(FIX) and got["head"] == fix
    assert set(got["changed"]) == set(FIX) | {sealed.LEDGER_REL}


def test_an_unlisted_changed_file_refuses(C):
    receipt, fix = _claimed_with_fix(C)
    rec = _amendment(C, receipt, fix, listed=["src/finalise_fix.py"])
    with pytest.raises(runner.SealedOpeningRunnerError, match=r"unlisted \['docs/note.md'\]"):
        runner.check_head_is_claim_plus_ledger(receipt, amendment=_verified(C, receipt)[0])
    rec = _amendment(C, receipt, fix, listed=sorted(FIX) + ["src/other.py"])  # listed but never changed
    with pytest.raises(runner.SealedOpeningRunnerError, match=r"listed but unchanged \['src/other.py'\]"):
        runner.check_head_is_claim_plus_ledger(receipt, amendment=rec)
    # a later commit after the fix commit refuses, even one touching only a listed file
    _amendment(C, receipt, fix)
    _commit(C, {"docs/note.md": "a changed note\n"}, "later")
    with pytest.raises(runner.SealedOpeningRunnerError, match="differs from the amendment's fix commit"):
        runner.check_head_is_claim_plus_ledger(receipt, amendment=_verified(C, receipt)[0])


def test_a_listed_frozen_file_refuses(C):
    receipt, fix = _claimed_with_fix(C)
    for frozen in ("src/scores.py", sealed.LEDGER_REL):
        _amendment(C, receipt, fix, listed=sorted(FIX) + [frozen])
        with pytest.raises(fa.SealedOpeningAmendmentError, match="can never be amended"):
            _verified(C, receipt)
    # and a committed change to a frozen scoring file is refused by the frozen hash check in any case
    _commit(C, {"src/scores.py": "def score(): return 2\n"}, "edit frozen")
    with pytest.raises(sealed.SealedScopeOpeningError, match="differs from the frozen scoring procedure"):
        sealed.verify_scoring_procedure(C.procedure, check_files=True)


@pytest.mark.parametrize("over,match", [
    ({"approved_by": "", "approver_words": ""}, "not approved"),
    ({"approver_words": ""}, "not approved"),
    ({"approved_at_utc": ""}, "approved_at_utc"),
    ({"receipt_sha256": "0" * 64}, "not this scope's receipt"),
    ({"claim_commit": "1" * 40}, "not the receipt's"),
    ({"scoring_procedure_sha256": "2" * 64}, "another scoring procedure"),
    ({"steps": ["finalise", "cycle"]}, "may cover only"),
    ({"scope_id": "wy2026_holdout"}, "not stage1/"),
    ({"files": ["src/finalise_fix.py", "docs/note.md"]}, "sorted list"),
    ({"schema": "other"}, "not an amendment record"),
])
def test_record_fields_refuse(C, over, match):
    receipt, fix = _claimed_with_fix(C)
    _amendment(C, receipt, fix, **over)
    with pytest.raises(fa.SealedOpeningAmendmentError, match=match):
        _verified(C, receipt)


def test_the_unapproved_draft_stops_finalise(C):
    receipt, fix = _claimed_with_fix(C)
    _amendment(C, receipt, fix, approved_by="", approved_at_utc="", approver_words="")
    with pytest.raises(runner.SealedOpeningRunnerError, match="amendment record: .*not approved"):
        runner.step_finalise(stage_id=STAGE, scope_id=WY, manifest=C.manifest, scoring_procedure=C.procedure)


def test_claim_and_cycle_paths_are_unchanged(C):
    # the cycle step never takes the amendment: on the fix commit it refuses exactly as before
    receipt, fix = _claimed_with_fix(C)
    _amendment(C, receipt, fix)
    with pytest.raises(runner.SealedOpeningRunnerError, match=r"2 file\(s\) other than the ledger"):
        runner.step_cycle(stage_id=STAGE, scope_id=WY, cycle=1, manifest=C.manifest, scoring_procedure=C.procedure,
                          tester_factory=None)
    # the claim steps (development and held-out) and the cycle step do not read the amendment at all;
    # the held-out table check is another session's uncommitted work, so it is checked only where present
    fns = [runner.step_claim, runner.step_cycle, getattr(runner, "check_holdout_threshold_table", None)]
    for fn in (f for f in fns if f is not None):
        src = inspect.getsource(fn)
        assert "fa." not in src and "amendment" not in src


# ----------------------------------------------------------------------------- 3. finalise end to end

def _finalise_inputs(C, monkeypatch, per, g3):
    """Five synthetic score files in the slot's score folder; the frozen
    loader, comparison and scoring record stood in for (fake values only)."""
    scores = sealed.scope_staging_dir(STAGE, WY) / w.SLOT_DIRS["dev_wy2026"] / hs.SCORES_DIR
    for k in runner.CYCLES:
        f = scores / f"c{k}" / hs.SUMMARY_TEMPLATE.format(cycle=k)
        f.parent.mkdir(parents=True)
        f.write_text("{}")
    _fake(monkeypatch, per, g3=g3)

    def compare(paths, work, *, require_all_cycles):
        base = {_cycle_of(p): wa._load_assessment(p)[1]["base_nse"] for p in paths}
        Path(work).mkdir(parents=True)
        out = {"s_variance_thresholds_mm2_per_h2": {str(k): v for k, v in wa._variance_thresholds(base).items()}}
        (Path(work) / "comparison.json").write_text(json.dumps(out))
        return out
    monkeypatch.setattr(wa, "compare_assessment", compare)
    monkeypatch.setattr(sealed, "verify_scope_for_scoring", lambda *a, **k: {"synthetic_scoring_record": 1})


def test_finalise_on_the_fix_commit_with_the_amendment(C, monkeypatch):
    receipt, fix = _claimed_with_fix(C)
    _amendment(C, receipt, fix)
    sha = _sha(fa.amendment_path(STAGE, WY))
    per, g3 = _wy2026_like()
    _finalise_inputs(C, monkeypatch, per, g3)
    out = runner.step_finalise(stage_id=STAGE, scope_id=WY, manifest=C.manifest, scoring_procedure=C.procedure)
    final = Path(out["final"])
    assert out["amendment_sha256"] == sha and _sha(final / fa.AMENDMENT_NAME) == sha
    manifest = json.loads((final / sealed.OUTPUTS_MANIFEST_NAME).read_text())
    assert manifest["outputs_sha256"][fa.AMENDMENT_NAME] == sha
    side = json.loads((final / w.SLOT_DIRS["dev_wy2026"] / hs.COMPARISON_DIR / hs.VARIANCE_SIDECAR_NAME).read_text())
    assert side["schema"] == fa.CUTOFF_SCHEMA and side["amendment"]["sha256"] == sha
    assert side["amendment"]["fix_commit"] == fix
    assert side["finalise_scoring_record"]["record"] == {"synthetic_scoring_record": 1}
    assert side["comparison_cutoff_mm2_per_h2"] == side["applied_cutoff_mm2_per_h2"]
    assert side["per_cycle"]["4"]["lacks_basins"] == AREA


def test_finalise_refuses_a_real_mismatch_and_writes_no_amendment_copy(C, monkeypatch):
    receipt, fix = _claimed_with_fix(C)
    _amendment(C, receipt, fix)
    per, g3 = _wy2026_like()
    per[2]["b20"] *= 1.01
    _finalise_inputs(C, monkeypatch, per, g3)
    with pytest.raises(fa.SealedOpeningAmendmentError, match="relative tolerance"):
        runner.step_finalise(stage_id=STAGE, scope_id=WY, manifest=C.manifest, scoring_procedure=C.procedure)
    staging = sealed.scope_staging_dir(STAGE, WY)
    assert not (staging / fa.AMENDMENT_NAME).exists()
    assert not (sealed.scope_root(STAGE, WY) / sealed.FINAL_NAME).exists()


def _head_check(receipt):
    return lambda rec: runner.check_head_is_claim_plus_ledger(receipt, amendment=rec)


def test_write_checked_amendment_writes_only_after_every_check(C):
    """Review F5: the builder checks the record in memory and writes nothing when a check fails."""
    receipt, fix = _claimed_with_fix(C)
    good = _amendment(C, receipt, fix)
    out = fa.amendment_path(STAGE, WY)
    out.unlink()
    leftovers = lambda: sorted(p.name for p in out.parent.iterdir() if "AMENDMENT" in p.name)  # noqa: E731
    kw = dict(stage_id=STAGE, scope_id=WY, receipt=receipt, scoring_procedure=C.procedure,
              head_check=_head_check(receipt))
    with pytest.raises(fa.SealedOpeningAmendmentError, match="not approved"):
        fa.write_checked_amendment({**good, "approver_words": ""}, **kw)  # record check fails
    assert leftovers() == []
    with pytest.raises(runner.SealedOpeningRunnerError, match="unlisted"):
        fa.write_checked_amendment({**good, "files": ["src/finalise_fix.py"]}, **kw)  # HEAD check fails
    assert leftovers() == []
    path, sha = fa.write_checked_amendment(good, **kw)
    assert path == out and leftovers() == [fa.AMENDMENT_NAME] and sha == _sha(out)
    assert _verified(C, receipt) == (good, sha)
    with pytest.raises(fa.SealedOpeningAmendmentError, match="exists already"):
        fa.write_checked_amendment(good, **kw)  # never overwrites
    assert _sha(out) == sha
