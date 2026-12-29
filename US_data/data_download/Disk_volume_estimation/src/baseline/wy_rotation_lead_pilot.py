"""The lead-time pilot campaign: 1, 3 and 12 h models in one rotation cycle.

Three runs beside the 6 h baseline run of the same cycle (decision log
2026-12-28). Each config is derived from the VERIFIED baseline config of that
cycle by changing only :data:`LEAD_PILOT_CHANGED_KEYS`: the target variable,
the split contract of that lead (``wy_rotation_lead_contracts``) and the run's
own name and folder. Inputs, sequence length, dates, basins, seed, budget and
loss are the baseline's. Runs are score-blind, like the baseline runs, and are
launched by ``scripts/run_wy_rotation_cycle.py``.

Unlike the other campaigns there is one split contract per run, so it is
recorded in the manifest row and the manifest has no campaign-wide one.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from .nh_raw_space_evaluation import (
    FROZEN_SPLIT_CONTRACT_CHECKSUMS,
    ROTATION_CYCLE_CONFIG_KEY,
    SPLIT_CONTRACT_CONFIG_KEY,
)
from .wy_rotation_lead_contracts import (
    LEAD_CONTRACT_IDS,
    build_lead_contract,
    lead_contract_text,
    load_rotation_contract,
)
from .wy_rotation_runs import (
    CAMPAIGN_ID,
    CAMPAIGN_MANIFEST_SCHEMA_NAME,
    CAMPAIGN_MANIFEST_SCHEMA_VERSION,
    FIDELITY_TAG,
    LEAD_PILOT_CAMPAIGN_ID,
    SEED_A,
    WyRotationRunsError,
    _check_forbidden,
    _sha256_text,
    _write_exact,
    config_differences,
    run_identity,
    sha256_file,
    verify_campaign_row,
)
from .wy_rotation_split import ROTATION_TABLE_V001

__all__ = ["LEAD_PILOT_CAMPAIGN_ID", "PILOT_LEADS", "BASELINE_TARGET", "LEAD_PILOT_CHANGED_KEYS", "lead_target",
           "lead_pilot_run_identity", "lead_pilot_rows", "derive_lead_config", "prepare_lead_pilot",
           "verify_lead_pilot_row"]

PILOT_LEADS = tuple(sorted(LEAD_CONTRACT_IDS))  # (1, 3, 12)
BASELINE_TARGET = "qobs_mm_per_h_lead06"
LEAD_PILOT_CHANGED_KEYS = frozenset({"target_variables", SPLIT_CONTRACT_CONFIG_KEY, "experiment_name", "run_dir"})


def lead_target(lead_hours: int) -> str:
    if type(lead_hours) is not int or lead_hours not in PILOT_LEADS:
        raise WyRotationRunsError(f"lead {lead_hours!r} is not one of the pilot leads {PILOT_LEADS}")
    return f"qobs_mm_per_h_lead{lead_hours:02d}"


def lead_pilot_run_identity(cycle: int, lead_hours: int) -> str:
    lead_target(lead_hours)
    return (f"{LEAD_PILOT_CAMPAIGN_ID}__cycle{cycle}__lead{lead_hours:02d}__L120__seedA{SEED_A}__"
            f"{FIDELITY_TAG}__attempt001")


def lead_pilot_rows(cycle: int) -> list[dict[str, Any]]:
    """The three rows (index 0, 1, 2 = lead 1, 3, 12 h) of one cycle."""
    table = {c.cycle: (i, c) for i, c in enumerate(ROTATION_TABLE_V001)}
    if type(cycle) is not int or cycle not in table:
        raise WyRotationRunsError(f"cycle {cycle!r} is not in the rotation table {sorted(table)}")
    baseline_index, c = table[cycle]
    return [{"index": i, "cycle": cycle, "lead_hours": lead, "target_variable": lead_target(lead),
             "run_id": lead_pilot_run_identity(cycle, lead), "baseline_index": baseline_index,
             "baseline_run_id": run_identity(cycle), "train_wys": sorted(c.train_wys),
             "checkpoint_wy": c.checkpoint_wy, "assessment_wy": c.assessment_wy}
            for i, lead in enumerate(PILOT_LEADS)]


def derive_lead_config(baseline_config: Mapping[str, Any], *, lead_hours: int, contract_path: str,
                       experiment_name: str, run_dir: str) -> dict[str, Any]:
    """The baseline cycle config with another lead; nothing else changes."""
    if baseline_config.get("loss") != "NSE" or baseline_config.get("target_variables") != [BASELINE_TARGET]:
        raise WyRotationRunsError("the lead pilot derives only from a 6 h baseline config with the NSE loss")
    if baseline_config.get(SPLIT_CONTRACT_CONFIG_KEY) is None or baseline_config.get(ROTATION_CYCLE_CONFIG_KEY) is None:
        raise WyRotationRunsError("the lead pilot derives only from a split-contract (rotation cycle) config")
    _check_forbidden(baseline_config, "baseline config")
    derived = copy.deepcopy(dict(baseline_config))
    derived.update({"target_variables": [lead_target(lead_hours)], SPLIT_CONTRACT_CONFIG_KEY: str(contract_path),
                    "experiment_name": experiment_name, "run_dir": str(run_dir)})
    changed = set(config_differences(baseline_config, derived))
    if changed != LEAD_PILOT_CHANGED_KEYS:
        raise WyRotationRunsError(f"lead config changes {sorted(changed)}, expected {sorted(LEAD_PILOT_CHANGED_KEYS)}")
    return derived


def _load_baseline(path: Path) -> dict[str, Any]:
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if baseline.get("campaign_id") != CAMPAIGN_ID:
        raise WyRotationRunsError(f"{path} is not the baseline campaign manifest ({CAMPAIGN_ID})")
    return baseline


def _contract_name(lead_hours: int) -> str:
    return f"split_contract_lead{lead_hours:02d}_v001.json"


def prepare_lead_pilot(*, baseline_manifest_path, output_root, cycle: int, write: bool = True) -> dict[str, Any]:
    """Derive the three configs from the baseline run of ``cycle``, whose row
    is re-verified first. Writes the three contract copies,
    ``<output_root>/<run_id>/config.yaml`` and
    ``<output_root>/campaign_manifest.json``; refuses different existing bytes."""
    baseline_manifest_path = Path(baseline_manifest_path).resolve()
    baseline = _load_baseline(baseline_manifest_path)
    output_root = Path(output_root).resolve()
    if output_root == baseline_manifest_path.parent:
        raise WyRotationRunsError("the pilot needs its own output folder, not the baseline campaign folder")
    rows = lead_pilot_rows(cycle)
    base = verify_campaign_row(baseline, rows[0]["baseline_index"])
    if base["row"]["cycle"] != cycle or base["row"]["run_id"] != rows[0]["baseline_run_id"]:
        raise WyRotationRunsError(f"baseline row {rows[0]['baseline_index']} is not cycle {cycle}")
    runs = []
    for row in rows:
        lead = row["lead_hours"]
        contract = build_lead_contract(lead)
        if contract["checksum_sha256"] != FROZEN_SPLIT_CONTRACT_CHECKSUMS[contract["contract_id"]]:
            raise WyRotationRunsError(f"the {lead} h split contract is not the pinned one")
        contract_path = output_root / _contract_name(lead)
        contract_text = lead_contract_text(lead)
        config_dir = output_root / row["run_id"]
        derived = derive_lead_config(base["config"], lead_hours=lead, contract_path=contract_path.as_posix(),
                                     experiment_name=row["run_id"], run_dir=(config_dir / "runs").as_posix())
        text = yaml.safe_dump(derived, sort_keys=False, default_flow_style=False)
        if write:
            _write_exact(contract_path, contract_text, "split contract copy")
            _write_exact(config_dir / "config.yaml", text, "lead-pilot config")
        runs.append({**row, "config_dir": config_dir.as_posix(), "config_sha256": _sha256_text(text),
                     "split_contract": {"path": contract_path.as_posix(), "file_sha256": _sha256_text(contract_text),
                                        "contract_id": contract["contract_id"],
                                        "checksum_sha256": contract["checksum_sha256"]},
                     "baseline_config_path": base["config_path"].as_posix(),
                     "baseline_config_sha256": base["row"]["config_sha256"], "nh_dates": base["row"]["nh_dates"],
                     "config_differences_vs_baseline": config_differences(base["config"], derived)})
    result = {
        "schema_name": CAMPAIGN_MANIFEST_SCHEMA_NAME, "schema_version": CAMPAIGN_MANIFEST_SCHEMA_VERSION,
        "campaign_id": LEAD_PILOT_CAMPAIGN_ID, "cycle": cycle, "leads": list(PILOT_LEADS), "loss": "NSE",
        "decision_ref": "docs/decision_log.md 2026-12-28 (lead-time experiment, pilot)",
        "seed": SEED_A, "fidelity_tag": FIDELITY_TAG,
        "allowed_changed_keys_vs_baseline": sorted(LEAD_PILOT_CHANGED_KEYS),
        "baseline_campaign_manifest": {"path": baseline_manifest_path.as_posix(),
                                       "sha256": sha256_file(baseline_manifest_path), "campaign_id": CAMPAIGN_ID},
        "basin_population": baseline["basin_population"],
        "runtime_project_root": baseline["runtime_project_root"], "runs": runs,
    }
    if write:
        _write_exact(output_root / "campaign_manifest.json", json.dumps(result, indent=2, sort_keys=True) + "\n",
                     "lead-pilot campaign manifest")
    return result


def verify_lead_pilot_row(manifest: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Launch-time check of one pilot run: the baseline manifest and its row of
    this cycle are unchanged, the contract copy and the config are the
    manifest's bytes, the contract is the pinned one of this lead, and the
    config differs from the 6 h config in exactly
    :data:`LEAD_PILOT_CHANGED_KEYS`, with this row's values. Returns the shape
    of ``verify_campaign_row``."""
    if (manifest.get("schema_name") != CAMPAIGN_MANIFEST_SCHEMA_NAME
            or manifest.get("campaign_id") != LEAD_PILOT_CAMPAIGN_ID
            or manifest.get("schema_version") != CAMPAIGN_MANIFEST_SCHEMA_VERSION):
        raise WyRotationRunsError("not a lead-pilot campaign manifest (v1)")
    expected_rows = lead_pilot_rows(manifest["cycle"])
    runs = manifest["runs"]
    if len(runs) != len(expected_rows) or not 0 <= index < len(runs):
        raise WyRotationRunsError(f"index {index} out of range for {len(runs)} lead-pilot runs")
    row = dict(runs[index])
    if {k: row.get(k) for k in expected_rows[index]} != expected_rows[index]:
        raise WyRotationRunsError("lead-pilot manifest row identity is inconsistent")
    base_ref = manifest["baseline_campaign_manifest"]
    base_path = Path(base_ref["path"])
    if not base_path.is_file() or sha256_file(base_path) != base_ref["sha256"]:
        raise WyRotationRunsError(f"baseline campaign manifest {base_path} changed or missing")
    baseline = _load_baseline(base_path)
    if manifest["basin_population"] != baseline["basin_population"]:
        raise WyRotationRunsError("lead-pilot basin population differs from the baseline's")
    base = verify_campaign_row(baseline, row["baseline_index"])
    if base["row"]["config_sha256"] != row["baseline_config_sha256"]:
        raise WyRotationRunsError("baseline config sha256 differs from the one this config was derived from")
    config_dir = Path(row["config_dir"])
    if config_dir.name != row["run_id"]:
        raise WyRotationRunsError(f"config_dir {config_dir} is not named after its run id {row['run_id']}")
    config_path = config_dir / "config.yaml"
    contract_ref = row["split_contract"]
    contract_path = Path(contract_ref["path"])
    checks = {"config": (config_path, row["config_sha256"]),
              "split contract": (contract_path, contract_ref["file_sha256"])}
    bad = [name for name, (path, sha) in checks.items() if not path.is_file() or sha256_file(path) != sha]
    if bad:
        raise WyRotationRunsError(f"frozen launch inputs changed or missing: {bad}")
    contract = load_rotation_contract(contract_path)
    wanted_id = LEAD_CONTRACT_IDS[row["lead_hours"]]
    if (contract["contract_id"] != wanted_id or contract_ref["contract_id"] != wanted_id
            or not contract["checksum_sha256"] == contract_ref["checksum_sha256"]
            == FROZEN_SPLIT_CONTRACT_CHECKSUMS[wanted_id]):
        raise WyRotationRunsError(f"split contract {contract_path} is not the pinned {row['lead_hours']} h contract")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    changed = set(config_differences(base["config"], config))
    expected = {"target_variables": [row["target_variable"]], SPLIT_CONTRACT_CONFIG_KEY: contract_ref["path"],
                "experiment_name": row["run_id"], "run_dir": (config_dir / "runs").as_posix()}
    wrong = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
    if wrong or changed != LEAD_PILOT_CHANGED_KEYS:
        raise WyRotationRunsError(f"config {config_path} does not match its row: {wrong}; changed keys {sorted(changed)}")
    return {"row": row, "config": config, "config_path": config_path}
