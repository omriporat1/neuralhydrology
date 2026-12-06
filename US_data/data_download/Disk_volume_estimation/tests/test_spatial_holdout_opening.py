"""Tests for the spatial-holdout scope contract of the joint opening.

Reads basin ids from the tracked split lists only; no flow, forcing or
prediction value of any basin.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.baseline import spatial_holdout_opening as holdout
from src.baseline import wy2026_opening as wy
from src.baseline.devpop_common120_audit_contract import canonical_membership_sha256

ROOT = Path(__file__).resolve().parents[1]


def _ids() -> list[str]:
    return [s.strip() for s in (ROOT / holdout.HOLDOUT_LIST_PATH).read_text(encoding="utf-8").splitlines()
            if s.strip()]


def test_membership_is_the_promoted_list():
    ids = holdout.verify_holdout_membership(ROOT)
    assert len(ids) == holdout.HOLDOUT_COUNT == len(set(ids))
    assert canonical_membership_sha256(ids) == holdout.HOLDOUT_MEMBERSHIP_SHA256


def _patch_list(monkeypatch, tmp_path, ids, *, fix_sha=False):
    path = tmp_path / "holdout.txt"
    path.write_text("\n".join(ids) + "\n", encoding="utf-8")
    monkeypatch.setattr(holdout, "HOLDOUT_LIST_PATH", str(path))
    if fix_sha:
        monkeypatch.setattr(holdout, "HOLDOUT_MEMBERSHIP_SHA256", canonical_membership_sha256(ids))


def test_wrong_count_or_duplicate_refuses(monkeypatch, tmp_path):
    ids = _ids()
    _patch_list(monkeypatch, tmp_path, ids[:-1])
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="expected 250 unique ids"):
        holdout.verify_holdout_membership(ROOT)
    _patch_list(monkeypatch, tmp_path, ids[:-1] + ids[:1])
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="expected 250 unique ids"):
        holdout.verify_holdout_membership(ROOT)


def test_another_list_of_the_same_size_refuses(monkeypatch, tmp_path):
    ids = _ids()
    _patch_list(monkeypatch, tmp_path, ids[:-1] + ["99999999"])
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="not the promoted list"):
        holdout.verify_holdout_membership(ROOT)


def test_overlap_with_development_refuses(monkeypatch, tmp_path):
    dev = [s.strip() for s in (ROOT / "config/stage1_baseline_splits_v001/development_train.txt")
           .read_text(encoding="utf-8").splitlines() if s.strip()]
    _patch_list(monkeypatch, tmp_path, _ids()[:-1] + dev[:1], fix_sha=True)
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="are development basins"):
        holdout.verify_holdout_membership(ROOT)


def test_overlap_with_a_california_list_refuses(monkeypatch, tmp_path):
    # a synthetic stand-in for a California list (no California id is read here)
    fake_ca = tmp_path / "ca.txt"
    fake_ca.write_text(_ids()[0] + "\n", encoding="utf-8")
    monkeypatch.setattr(holdout, "CALIFORNIA_LISTS", (str(fake_ca),))
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="are in"):
        holdout.verify_holdout_membership(ROOT)


def test_contract_builds_verifies_and_is_stable():
    c = holdout.verify_holdout_scope_contract(holdout.build_holdout_scope_contract(ROOT), ROOT)
    assert c["scope_id"] == holdout.SCOPE_ID and c["scored_periods"] == list(holdout.PERIOD_CHOICES)
    assert c["wy2026_opening_contract_sha256"] == wy.build_opening_contract()["checksum_sha256"]
    assert [x["cycle"] for x in c["cycles"]] == [1, 2, 3, 4, 5]
    for x in c["cycles"]:
        rot = x["evaluations"][holdout.ROTATION_YEARS]
        assert rot["water_year"] == x["assessment_wy"] and rot["package"] == holdout.PACKAGE_WITH_HOLDOUT
        assert rot["nh_dates"]["test_start_date"] == x["frozen_nh_dates"]["test_start_date"]
        assert x["evaluations"][holdout.WY2026_PERIOD]["water_year"] == wy.WY2026
    assert all(v.startswith("never") for k, v in c["roles"].items() if k != "test")
    assert holdout.build_holdout_scope_contract(ROOT)["checksum_sha256"] == c["checksum_sha256"]


@pytest.mark.parametrize("periods", [(holdout.ROTATION_YEARS,), (holdout.WY2026_PERIOD,),
                                     (holdout.WY2026_PERIOD, holdout.ROTATION_YEARS)])
def test_subsets_of_periods(periods):
    c = holdout.verify_holdout_scope_contract(holdout.build_holdout_scope_contract(ROOT, scored_periods=periods),
                                              ROOT)
    assert c["scored_periods"] == [p for p in holdout.PERIOD_CHOICES if p in periods]
    assert all(sorted(x["evaluations"]) == sorted(c["scored_periods"]) for x in c["cycles"])


@pytest.mark.parametrize("periods", [(), ("wy2027",), (holdout.WY2026_PERIOD, holdout.WY2026_PERIOD)])
def test_invalid_periods_refuse(periods):
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="scored_periods"):
        holdout.build_holdout_scope_contract(ROOT, scored_periods=periods)


def test_tampered_contract_refuses():
    c = holdout.build_holdout_scope_contract(ROOT)
    edited = dict(c, lead_hours=12)
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="checksum does not match"):
        holdout.verify_holdout_scope_contract(edited, ROOT)
    from src.baseline.atomic_shard_store import canonical_json_sha256
    body = {k: v for k, v in edited.items() if k != "checksum_sha256"}
    resealed = dict(body, checksum_sha256=canonical_json_sha256(body))
    with pytest.raises(holdout.SpatialHoldoutOpeningError, match="differs from the derivation"):
        holdout.verify_holdout_scope_contract(resealed, ROOT)
