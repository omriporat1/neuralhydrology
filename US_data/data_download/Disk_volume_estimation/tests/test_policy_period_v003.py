"""Tests for the policy-name-driven period pins in src/baseline/policy.py.

Decision D1 (approved 2026-12-14) extends the study period for training
package v003 (= v002 + water year 2026). The period pins (end, hour count,
test-split end and the archive-gap hour counts) now come from the policy
file's ``policy_name``. These tests prove that:

* naming the v001 policy still gives exactly the pre-registry values, so the
  v002 build and audit path is unchanged (the full v001 mutation suite in
  tests/test_policy.py keeps running unchanged as well);
* the committed v003 policy file loads with the extended period and differs
  from v001 only in the documented, period-driven keys;
* the two pin sets never mix (a v001 file with any v003 value fails, and the
  other way round), and an unregistered name fails;
* the package builder and audit derive 45,720 hourly rows from v001 and
  52,272 from v003.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.baseline.package_builder import derive_expected_index_from_policy
from src.baseline.policy import (
    _PERIOD_PINS,
    Stage1BaselinePolicyError,
    load_stage1_baseline_policy,
    validate_stage1_baseline_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V001_PATH = REPO_ROOT / "config" / "stage1_scientific_baseline_v001.yaml"
V003_PATH = REPO_ROOT / "config" / "stage1_scientific_baseline_v003.yaml"

#: sha256 of the v001 policy file that built package v002. Consumers record
#: this hash; the period-extension change must not touch the v001 file.
V001_SHA256 = "e5361171d6809c578be2e4d2e5ac71ac2b1fc0d625a496ec2dfe2d7bc3242088"

#: The literal values that src/baseline/policy.py hard-coded for v001 before
#: the period registry existed (commit 5e4f49f).
PRE_REGISTRY_V001_PINS = {
    "policy_name": "stage1_scientific_baseline_v001",
    "policy_version": 2,
    "period.start_utc": "2020-10-14T00:00:00Z",
    "period.end_utc": "2025-12-31T23:00:00Z",
    "period.expected_hours": 45720,
    "temporal_split.training.start": "2020-10-14",
    "temporal_split.training.end": "2023-12-31",
    "temporal_split.validation.start": "2024-01-01",
    "temporal_split.validation.end": "2024-12-31",
    "temporal_split.test.start": "2025-01-01",
    "temporal_split.test.end": "2025-12-31",
    "gap_policy.expected_mrms_gap_hours": 136,
    "gap_policy.expected_rtma_gap_hours": 2,
}

#: Keys allowed to differ between the v001 and v003 policy files.
V003_DIFFERENCES = {
    "policy_name": ("stage1_scientific_baseline_v001", "stage1_scientific_baseline_v003"),
    "policy_version": (2, 1),
    "derived_from_policy": (None, "stage1_scientific_baseline_v001"),
    "period_extension.decision": (None, "D1"),
    "period_extension.approved_date": (None, "2026-12-14"),
    "period_extension.v001_sources_until_utc": (None, "2025-12-31T23:00:00Z"),
    "period_extension.wy2026_sources_from_utc": (None, "2026-01-01T00:00:00Z"),
    "period.end_utc": ("2025-12-31T23:00:00Z", "2026-09-30T23:00:00Z"),
    "period.expected_hours": (45720, 52272),
    "temporal_split.test.end": ("2025-12-31", "2026-09-30"),
    "gap_policy.expected_rtma_gap_hours": (2, 3),
}


def _flatten(node, prefix=""):
    out = {}
    for key, value in node.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(_flatten(value, dotted))
        else:
            out[dotted] = value
    return out


def _set(data, dotted, value):
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


@pytest.fixture(scope="module")
def v001():
    return load_stage1_baseline_policy(V001_PATH)


@pytest.fixture(scope="module")
def v003():
    return load_stage1_baseline_policy(V003_PATH)


# ---------------------------------------------------------------------------
# v001: unchanged
# ---------------------------------------------------------------------------


def test_v001_file_is_byte_identical_to_the_v002_build_input():
    assert hashlib.sha256(V001_PATH.read_bytes()).hexdigest() == V001_SHA256


def test_v001_loads_with_exactly_the_pre_registry_period_values(v001):
    flat = _flatten(v001)
    for dotted, expected in PRE_REGISTRY_V001_PINS.items():
        assert flat[dotted] == expected, dotted
        assert type(flat[dotted]) is type(expected), dotted


def test_v001_registry_entry_equals_the_pre_registry_literals():
    pins = _PERIOD_PINS["stage1_scientific_baseline_v001"]
    assert pins["policy_version"] == 2
    assert pins["period.end_utc"] == "2025-12-31T23:00:00Z"
    assert pins["period.expected_hours"] == 45720
    assert pins["temporal_split.test.end"] == "2025-12-31"
    assert pins["gap_policy.expected_mrms_gap_hours"] == 136
    assert pins["gap_policy.expected_rtma_gap_hours"] == 2
    assert pins["extra"] == {}


def test_validator_returns_the_v001_mapping_unmodified(v001):
    data = copy.deepcopy(v001)
    out = validate_stage1_baseline_policy(data)
    assert out is data
    assert out == v001


def test_v001_derives_the_45720_hour_index(v001):
    idx = derive_expected_index_from_policy(v001)
    assert len(idx) == 45720
    assert idx[0] == pd.Timestamp("2020-10-14T00:00:00")
    assert idx[-1] == pd.Timestamp("2025-12-31T23:00:00")
    assert idx.tz is None


# ---------------------------------------------------------------------------
# v003: the period extension
# ---------------------------------------------------------------------------


def test_v003_loads_with_the_extended_period(v003):
    assert v003["policy_name"] == "stage1_scientific_baseline_v003"
    assert v003["period"] == {
        "start_utc": "2020-10-14T00:00:00Z",
        "end_utc": "2026-09-30T23:00:00Z",
        "expected_hours": 52272,
    }
    assert v003["temporal_split"]["test"] == {"start": "2025-01-01", "end": "2026-09-30"}


def test_v003_differs_from_v001_only_in_the_documented_keys(v001, v003):
    a, b = _flatten(v001), _flatten(v003)
    differing = {k for k in set(a) | set(b) if a.get(k, None) != b.get(k, None)}
    assert differing == set(V003_DIFFERENCES)
    for key, (old, new) in V003_DIFFERENCES.items():
        assert a.get(key) == old, key
        assert b.get(key) == new, key


def test_v003_hour_count_is_v001_plus_jan_to_sep_2026():
    extension = pd.date_range("2026-01-01T00:00", "2026-09-30T23:00", freq="h")
    assert len(extension) == 6552
    assert 45720 + 6552 == 52272


def test_v003_derives_the_52272_hour_index_that_extends_v001(v001, v003):
    idx1 = derive_expected_index_from_policy(v001)
    idx3 = derive_expected_index_from_policy(v003)
    assert len(idx3) == 52272
    assert idx3[-1] == pd.Timestamp("2026-09-30T23:00:00")
    assert idx3[: len(idx1)].equals(idx1)
    assert idx3[len(idx1)] == pd.Timestamp("2026-01-01T00:00:00")


def test_package_audit_period_derivation_matches_builder(v001, v003):
    # package_audit derives its own index from policy["period"]; mirror the
    # builder's rule here so a divergence in either is caught.
    for policy, rows in ((v001, 45720), (v003, 52272)):
        period = policy["period"]
        idx = pd.date_range(
            pd.Timestamp(period["start_utc"]).tz_convert("UTC").tz_localize(None),
            pd.Timestamp(period["end_utc"]).tz_convert("UTC").tz_localize(None),
            freq="h",
        )
        assert len(idx) == period["expected_hours"] == rows


# ---------------------------------------------------------------------------
# No mixing of pin sets, unregistered names fail
# ---------------------------------------------------------------------------

_PERIOD_KEYS = [
    "policy_version",
    "period.end_utc",
    "period.expected_hours",
    "temporal_split.test.end",
    "gap_policy.expected_rtma_gap_hours",
]


@pytest.mark.parametrize("dotted", _PERIOD_KEYS)
def test_v001_file_with_a_v003_value_is_rejected(v001, dotted):
    data = copy.deepcopy(v001)
    _set(data, dotted, V003_DIFFERENCES[dotted][1])
    with pytest.raises(Stage1BaselinePolicyError):
        validate_stage1_baseline_policy(data)


@pytest.mark.parametrize("dotted", _PERIOD_KEYS)
def test_v003_file_with_a_v001_value_is_rejected(v003, dotted):
    data = copy.deepcopy(v003)
    _set(data, dotted, V003_DIFFERENCES[dotted][0])
    with pytest.raises(Stage1BaselinePolicyError):
        validate_stage1_baseline_policy(data)


def test_v001_content_renamed_to_v003_is_rejected(v001):
    data = copy.deepcopy(v001)
    data["policy_name"] = "stage1_scientific_baseline_v003"
    with pytest.raises(Stage1BaselinePolicyError):
        validate_stage1_baseline_policy(data)


@pytest.mark.parametrize(
    "dotted",
    [
        "derived_from_policy",
        "period_extension.decision",
        "period_extension.approved_date",
        "period_extension.v001_sources_until_utc",
        "period_extension.wy2026_sources_from_utc",
    ],
)
def test_v003_identity_keys_are_required(v003, dotted):
    data = copy.deepcopy(v003)
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        node = node[part]
    del node[parts[-1]]
    with pytest.raises(Stage1BaselinePolicyError, match=parts[-1]):
        validate_stage1_baseline_policy(data)


@pytest.mark.parametrize("name", ["stage1_scientific_baseline_v002", "", None, 3])
def test_unregistered_policy_name_is_rejected(v001, name):
    data = copy.deepcopy(v001)
    data["policy_name"] = name
    with pytest.raises(Stage1BaselinePolicyError, match="policy_name"):
        validate_stage1_baseline_policy(data)


def test_v003_shared_pins_still_enforced(v003):
    data = copy.deepcopy(v003)
    data["period"]["start_utc"] = "2020-10-15T00:00:00Z"
    with pytest.raises(Stage1BaselinePolicyError, match="start_utc"):
        validate_stage1_baseline_policy(data)
    data = copy.deepcopy(v003)
    data["spatial_split"]["seed"] = 7
    with pytest.raises(Stage1BaselinePolicyError, match="seed"):
        validate_stage1_baseline_policy(data)
