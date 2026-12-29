"""Split contracts of the lead-time pilot (1, 3 and 12 h), beside the frozen 6 h one.

``flashnh_wy_rotation_split_v001`` (``wy_rotation_split.py``) is the 6 h
contract and is not changed here: its table, dates, readable windows,
observation upper bound and basin population do not depend on the lead. What
does depend on it is which target hours are admitted: a sample is used only if
its issue hour t and its target hour t + lead lie in one slice, so the first
``lead`` target hours of every slice are not admitted. That module says that
another lead "is a different contract and needs a new CONTRACT_ID", so each
pilot lead gets its own contract here, derived by the same code
(``wy_rotation_split._contract_body``) from the same rotation table.

Only 1, 3 and 12 h exist (decision log 2026-12-28, pilot). Lead 0 or any other
lead needs a new decision and a new entry in :data:`LEAD_CONTRACT_IDS`.

``wy_rotation_split.verify_split_contract`` still accepts only v001. The
one-time openings (WY2026, held-out basins) and the scorers go through it, so
they refuse these contracts. Loading a run goes through
:func:`load_rotation_contract` and :func:`verify_rotation_population`, which
accept v001 (by delegating to the frozen functions) or one of these.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import wy_rotation_split
from .atomic_shard_store import canonical_json_sha256
from .wy_rotation_split import (
    LEAD_HOURS,
    PACKAGE_FIRST_HOUR,
    ROTATION_TABLE_V001,
    WyRotationSplitError,
    _contract_body,
    build_split_contract,
    load_split_contract,
)

__all__ = ["LEAD_CONTRACT_IDS", "DECISION_REF", "build_lead_contract", "verify_lead_contract",
           "lead_contract_text", "load_rotation_contract", "verify_rotation_population"]

LEAD_CONTRACT_IDS = {
    1: "flashnh_wy_rotation_split_lead01_v001",
    3: "flashnh_wy_rotation_split_lead03_v001",
    12: "flashnh_wy_rotation_split_lead12_v001",
}
DECISION_REF = "docs/decision_log.md 2026-12-28 (lead-time experiment, pilot at 1, 3 and 12 h in one cycle)"


def build_lead_contract(lead_hours: int) -> dict:
    """The pilot contract of one lead: the v001 derivation with this lead, its
    own id and its own decision reference."""
    if type(lead_hours) is not int or lead_hours not in LEAD_CONTRACT_IDS:
        raise WyRotationSplitError(
            f"no pilot split contract for lead {lead_hours!r}; pilot leads are {sorted(LEAD_CONTRACT_IDS)} "
            f"(the {LEAD_HOURS} h contract is wy_rotation_split.build_split_contract)")
    body = _contract_body(ROTATION_TABLE_V001, lead_hours=lead_hours, data_first_hour=PACKAGE_FIRST_HOUR)
    body["contract_id"] = LEAD_CONTRACT_IDS[lead_hours]
    body["decision_ref"] = DECISION_REF
    body["checksum_sha256"] = canonical_json_sha256(body)
    return body


def verify_lead_contract(contract: dict) -> dict:
    """Fail closed unless the contract is exactly the pilot contract its id
    names, rebuilt here from the frozen table (so an edited and re-checksummed
    file is refused, as for v001)."""
    if not isinstance(contract, dict):
        raise WyRotationSplitError("contract must be a mapping")
    leads = [lead for lead, cid in LEAD_CONTRACT_IDS.items() if cid == contract.get("contract_id")]
    if not leads:
        raise WyRotationSplitError(f"{contract.get('contract_id')!r} is not a lead-time pilot contract")
    expected = build_lead_contract(leads[0])
    # Compared as canonical JSON, so a value of another type (6.0 for 6, true for 1) is a difference too.
    if canonical_json_sha256(contract) != canonical_json_sha256(expected):
        diff = sorted(k for k in set(expected) | set(contract) if expected.get(k) != contract.get(k))
        raise WyRotationSplitError(
            f"contract content differs from the {leads[0]} h pilot derivation: {diff}")
    return contract


def lead_contract_text(lead_hours: int) -> str:
    """File bytes of a pilot contract, in the layout of ``write_split_contract``."""
    return json.dumps(build_lead_contract(lead_hours), indent=1, sort_keys=True) + "\n"


def load_rotation_contract(path) -> dict:
    """Load and verify a rotation split contract: a pilot contract by its id,
    anything else by the frozen v001 loader (which refuses whatever is not v001)."""
    try:
        contract = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return load_split_contract(path)  # reports the read error as it always did
    if isinstance(contract, dict) and contract.get("contract_id") in LEAD_CONTRACT_IDS.values():
        return verify_lead_contract(contract)
    return load_split_contract(path)


def verify_rotation_population(contract: dict, project_root) -> list:
    """``wy_rotation_split.verify_basin_population`` for v001 or a pilot
    contract. A verified pilot contract pins the v001 development population."""
    if isinstance(contract, dict) and contract.get("contract_id") in LEAD_CONTRACT_IDS.values():
        verify_lead_contract(contract)
        frozen = build_split_contract()
        if contract["basin_population"] != frozen["basin_population"]:
            raise WyRotationSplitError("pilot contract basin population differs from the v001 population")
        return wy_rotation_split.verify_basin_population(frozen, project_root)
    return wy_rotation_split.verify_basin_population(contract, project_root)
