"""The 6 h rotation models without the attributes that rest on river gauges.

Five runs, one per rotation cycle, beside the five published 6 h runs (plan
approved by Omri on 2026-12-30). Each config is derived from the VERIFIED
baseline config of the same cycle by changing only :data:`CHANGED_KEYS`: the
nine names of :data:`GAUGE_BASED_ATTRIBUTES` are taken out of
``static_attributes`` (473 -> 464, the order of the others is kept) and the run
gets its own name and folder. Inputs, target, lead, split contract, dates,
basins, seed, budget and loss are the baseline's.

The first layer has fewer inputs, so the same seed gives another random start.
Runs are score-blind, like the baseline runs, and are launched by
``scripts/run_wy_rotation_cycle.py``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from .nh_raw_space_evaluation import ROTATION_CYCLE_CONFIG_KEY, SPLIT_CONTRACT_CONFIG_KEY
from .wy_rotation_runs import (
    CAMPAIGN_ID,
    CAMPAIGN_MANIFEST_SCHEMA_NAME,
    CAMPAIGN_MANIFEST_SCHEMA_VERSION,
    FIDELITY_TAG,
    NO_GAUGE_CAMPAIGN_ID,
    SEED_A,
    WyRotationRunsError,
    _check_forbidden,
    _sha256_text,
    _write_exact,
    campaign_rows,
    config_differences,
    sha256_file,
    verify_campaign_row,
)

__all__ = ["NO_GAUGE_CAMPAIGN_ID", "GAUGE_BASED_ATTRIBUTES", "CHANGED_KEYS", "BASELINE_ATTRIBUTE_COUNT",
           "remaining_attributes", "no_gauge_run_identity", "no_gauge_rows", "derive_no_gauge_config",
           "prepare_no_gauge_campaign", "verify_no_gauge_row"]

GAUGE_BASED_ATTRIBUTES = (
    "BFI_AVE",      # base-flow index, mapped from streamgage values
    "RUNAVE7100",   # mean yearly runoff, probably from streamgages
    "dis_m3_pyr", "dis_m3_pmn", "dis_m3_pmx",  # river flow of WaterGAP, a global model tuned to measured flow
    "run_mm_syr",   # runoff of the same model
    "ria_ha_usu", "riv_tc_usu", "dor_pc_pva",  # river area, river volume, reservoir storage: calculated from its flow
)
BASELINE_ATTRIBUTE_COUNT = 473
BASELINE_TARGET = "qobs_mm_per_h_lead06"
CHANGED_KEYS = frozenset({"static_attributes", "experiment_name", "run_dir"})


def remaining_attributes(attributes) -> list[str]:
    """The baseline's attributes without the nine, in the baseline's order.
    Refuses a list that is not the baseline's 473 distinct names with all nine in it."""
    if not isinstance(attributes, list) or len(attributes) != BASELINE_ATTRIBUTE_COUNT:
        n = len(attributes) if isinstance(attributes, list) else attributes
        raise WyRotationRunsError(f"the baseline config has {n!r} static attributes, expected {BASELINE_ATTRIBUTE_COUNT}")
    if len(set(attributes)) != len(attributes):
        raise WyRotationRunsError("the baseline config names a static attribute twice")
    missing = [a for a in GAUGE_BASED_ATTRIBUTES if a not in attributes]
    if missing:
        raise WyRotationRunsError(f"attributes to remove are not in the baseline config: {missing}")
    return [a for a in attributes if a not in GAUGE_BASED_ATTRIBUTES]


def no_gauge_run_identity(cycle: int) -> str:
    return f"{NO_GAUGE_CAMPAIGN_ID}__cycle{cycle}__L120__seedA{SEED_A}__{FIDELITY_TAG}__attempt001"


def no_gauge_rows() -> list[dict[str, Any]]:
    """The five rows (index 0..4 = cycle 1..5, the baseline's own order)."""
    return [{"index": r["index"], "cycle": r["cycle"], "run_id": no_gauge_run_identity(r["cycle"]),
             "baseline_index": r["index"], "baseline_run_id": r["run_id"], "train_wys": r["train_wys"],
             "checkpoint_wy": r["checkpoint_wy"], "assessment_wy": r["assessment_wy"]} for r in campaign_rows()]


def derive_no_gauge_config(baseline_config: Mapping[str, Any], *, experiment_name: str, run_dir: str) -> dict[str, Any]:
    """The baseline cycle config without the nine attributes; nothing else changes."""
    if baseline_config.get("loss") != "NSE" or baseline_config.get("target_variables") != [BASELINE_TARGET]:
        raise WyRotationRunsError("these runs derive only from a 6 h baseline config with the NSE loss")
    if baseline_config.get(SPLIT_CONTRACT_CONFIG_KEY) is None or baseline_config.get(ROTATION_CYCLE_CONFIG_KEY) is None:
        raise WyRotationRunsError("these runs derive only from a split-contract (rotation cycle) config")
    _check_forbidden(baseline_config, "baseline config")
    derived = copy.deepcopy(dict(baseline_config))
    derived.update({"static_attributes": remaining_attributes(baseline_config.get("static_attributes")),
                    "experiment_name": experiment_name, "run_dir": str(run_dir)})
    changed = set(config_differences(baseline_config, derived))
    if changed != CHANGED_KEYS:
        raise WyRotationRunsError(f"derived config changes {sorted(changed)}, expected {sorted(CHANGED_KEYS)}")
    return derived


def _differences(baseline_config, derived) -> dict[str, Any]:
    """``config_differences`` with the two long attribute lists replaced by what was removed."""
    out = config_differences(baseline_config, derived)
    before, after = baseline_config["static_attributes"], derived["static_attributes"]
    out["static_attributes"] = {"removed": [a for a in before if a not in after],
                                "added": [a for a in after if a not in before],
                                "n_baseline": len(before), "n_this_run": len(after)}
    return out


def _load_baseline(path: Path) -> dict[str, Any]:
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if baseline.get("campaign_id") != CAMPAIGN_ID:
        raise WyRotationRunsError(f"{path} is not the baseline campaign manifest ({CAMPAIGN_ID})")
    return baseline


def _verified_baseline_row(baseline: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    base = verify_campaign_row(baseline, row["baseline_index"])
    if base["row"]["cycle"] != row["cycle"] or base["row"]["run_id"] != row["baseline_run_id"]:
        raise WyRotationRunsError(f"baseline row {row['baseline_index']} is not cycle {row['cycle']}")
    return base


def prepare_no_gauge_campaign(*, baseline_manifest_path, output_root, write: bool = True) -> dict[str, Any]:
    """Derive the five configs from the five baseline runs, each re-verified
    first. Writes ``<output_root>/<run_id>/config.yaml`` and
    ``<output_root>/campaign_manifest.json``; refuses different existing bytes.
    The split contract and the basin file stay the baseline's own files."""
    baseline_manifest_path = Path(baseline_manifest_path).resolve()
    baseline = _load_baseline(baseline_manifest_path)
    output_root = Path(output_root).resolve()
    if output_root == baseline_manifest_path.parent:
        raise WyRotationRunsError("these runs need their own output folder, not the baseline campaign folder")
    rows = no_gauge_rows()
    bases = [_verified_baseline_row(baseline, row) for row in rows]  # all five before the first write
    if len({tuple(b["config"].get("static_attributes") or ()) for b in bases}) != 1:
        raise WyRotationRunsError("the five baseline configs do not share one attribute list")
    prepared = []
    for row, base in zip(rows, bases):
        config_dir = output_root / row["run_id"]
        derived = derive_no_gauge_config(base["config"], experiment_name=row["run_id"],
                                         run_dir=(config_dir / "runs").as_posix())
        prepared.append((row, base, config_dir, derived, yaml.safe_dump(derived, sort_keys=False,
                                                                        default_flow_style=False)))
    runs = []
    for row, base, config_dir, derived, text in prepared:
        if write:
            _write_exact(config_dir / "config.yaml", text, "config without gauge-based attributes")
        runs.append({**row, "config_dir": config_dir.as_posix(), "config_sha256": _sha256_text(text),
                     "baseline_config_path": base["config_path"].as_posix(),
                     "baseline_config_sha256": base["row"]["config_sha256"], "nh_dates": base["row"]["nh_dates"],
                     "config_differences_vs_baseline": _differences(base["config"], derived)})
    result = {
        "schema_name": CAMPAIGN_MANIFEST_SCHEMA_NAME, "schema_version": CAMPAIGN_MANIFEST_SCHEMA_VERSION,
        "campaign_id": NO_GAUGE_CAMPAIGN_ID, "loss": "NSE",
        "decision_ref": "Omri 2026-12-30: test without the attributes that rest on river gauges",
        "removed_static_attributes": list(GAUGE_BASED_ATTRIBUTES), "seed": SEED_A, "fidelity_tag": FIDELITY_TAG,
        "allowed_changed_keys_vs_baseline": sorted(CHANGED_KEYS),
        "baseline_campaign_manifest": {"path": baseline_manifest_path.as_posix(),
                                       "sha256": sha256_file(baseline_manifest_path), "campaign_id": CAMPAIGN_ID},
        "split_contract": baseline["split_contract"], "basin_population": baseline["basin_population"],
        "runtime_project_root": baseline["runtime_project_root"], "runs": runs,
    }
    if write:
        _write_exact(output_root / "campaign_manifest.json", json.dumps(result, indent=2, sort_keys=True) + "\n",
                     "campaign manifest without gauge-based attributes")
    return result


def verify_no_gauge_row(manifest: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Launch-time check of one run: the baseline manifest and its row of this
    cycle are unchanged, the config is the manifest's bytes, and it is exactly
    what :func:`derive_no_gauge_config` makes from the baseline config, key by
    key. Returns the shape of ``verify_campaign_row``."""
    if (manifest.get("schema_name") != CAMPAIGN_MANIFEST_SCHEMA_NAME
            or manifest.get("campaign_id") != NO_GAUGE_CAMPAIGN_ID
            or manifest.get("schema_version") != CAMPAIGN_MANIFEST_SCHEMA_VERSION):
        raise WyRotationRunsError("not a campaign manifest without gauge-based attributes (v1)")
    if manifest.get("removed_static_attributes") != list(GAUGE_BASED_ATTRIBUTES):
        raise WyRotationRunsError("the manifest removes other attributes than the nine approved ones")
    expected_rows, runs = no_gauge_rows(), manifest["runs"]
    if len(runs) != len(expected_rows) or not 0 <= index < len(runs):
        raise WyRotationRunsError(f"index {index} out of range for {len(runs)} runs")
    row = dict(runs[index])
    if {k: row.get(k) for k in expected_rows[index]} != expected_rows[index]:
        raise WyRotationRunsError("manifest row identity is inconsistent")
    base_ref = manifest["baseline_campaign_manifest"]
    base_path = Path(base_ref["path"])
    if not base_path.is_file() or sha256_file(base_path) != base_ref["sha256"]:
        raise WyRotationRunsError(f"baseline campaign manifest {base_path} changed or missing")
    baseline = _load_baseline(base_path)
    for key in ("split_contract", "basin_population"):
        if manifest[key] != baseline[key]:
            raise WyRotationRunsError(f"{key} differs from the baseline's")
    base = _verified_baseline_row(baseline, row)
    if base["row"]["config_sha256"] != row["baseline_config_sha256"]:
        raise WyRotationRunsError("baseline config sha256 differs from the one this config was derived from")
    config_dir = Path(row["config_dir"])
    if config_dir.name != row["run_id"]:
        raise WyRotationRunsError(f"config_dir {config_dir} is not named after its run id {row['run_id']}")
    config_path = config_dir / "config.yaml"
    if not config_path.is_file() or sha256_file(config_path) != row["config_sha256"]:
        raise WyRotationRunsError("frozen launch inputs changed or missing: ['config']")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    wanted = derive_no_gauge_config(base["config"], experiment_name=row["run_id"],
                                    run_dir=(config_dir / "runs").as_posix())
    if config != wanted:
        wrong = sorted(k for k in set(config) | set(wanted) if config.get(k) != wanted.get(k))
        raise WyRotationRunsError(f"config {config_path} is not the baseline without the nine attributes: {wrong}")
    return {"row": row, "config": config, "config_path": config_path}
