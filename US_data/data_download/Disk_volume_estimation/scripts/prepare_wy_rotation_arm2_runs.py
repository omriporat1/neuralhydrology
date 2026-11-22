#!/usr/bin/env python
"""Prepare water-year rotation arm 2 (magnitude-weighted NSE loss) runs and
check G4 (CPU only; no training, no score).

Spec: ``docs/wy_rotation_metric_spec_v001.md`` §3a-3d, §6.

Subcommands:
  configs -- derive the 15 arm-2 configs (5 cycles x lambda 0.5 / 2 / 8) +
             campaign_manifest.json from the VERIFIED baseline campaign
             manifest (``wy_rotation_runs.prepare_arm2_campaign``). Only the
             loss name, lambda and the run identity differ from the baseline
             cycle config.
  canary  -- derive one arm-2 canary config (budget/identity changes only) from
             a verified arm-2 row (``wy_rotation_runs.prepare_canary`` with
             ``strength``).
  g4      -- score-blind G4 check for one arm-2 row: its checkpoint-year
             ``validation_results.p`` and the baseline run's of the same cycle
             must hold the same basins, dates and bit-identical observations
             at every epoch (``wy_rotation_runs.compare_admitted_observations``).
             Uses only the date and ``*_obs`` arrays; no simulation is used.

The launcher is the unchanged ``scripts/run_wy_rotation_cycle.py``: it
dispatches an arm-2 manifest through ``verify_campaign_row`` /
``verify_canary_manifest``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baseline import wy_rotation_runs as rot  # noqa: E402


def _inside_root(path: Path) -> Path:
    resolved = path.resolve()
    if ROOT.resolve() not in (resolved, *resolved.parents):
        raise SystemExit(f"refusing to write outside the project root: {resolved}")
    return resolved


def _g4(arm2_manifest_path: Path, index: int) -> dict:
    from src.baseline import pilot_orchestration as po

    arm2 = json.loads(arm2_manifest_path.read_text(encoding="utf-8"))
    checked = rot.verify_arm2_campaign_row(arm2, index)
    row = checked["row"]
    baseline = json.loads(Path(arm2["baseline_campaign_manifest"]["path"]).read_text(encoding="utf-8"))
    base_row = baseline["runs"][row["baseline_index"]]
    base_dir = po.discover_nh_run_dir(Path(base_row["config_dir"]), base_row["run_id"])
    arm_dir = po.discover_nh_run_dir(Path(row["config_dir"]), row["run_id"])
    epochs = range(1, int(checked["config"]["epochs"]) + 1)
    result = rot.compare_admitted_observations(base_dir, arm_dir, epochs,
                                               target=checked["config"]["target_variables"][0])
    result.update(arm2_index=index, arm2_run_id=row["run_id"], baseline_run_id=base_row["run_id"],
                  cycle=row["cycle"], strength=row["strength"], score_blind=True)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--baseline-manifest", type=Path, required=True, help="baseline campaign_manifest.json")
    c.add_argument("--output-root", type=Path, required=True)
    k = sub.add_parser("canary")
    k.add_argument("--campaign-manifest", type=Path, required=True, help="arm-2 campaign_manifest.json")
    k.add_argument("--cycle", type=int, required=True)
    k.add_argument("--strength", type=float, required=True, help="lambda: 0.5, 2 or 8")
    k.add_argument("--epochs", type=int, required=True)
    k.add_argument("--max-updates-per-epoch", type=int, required=True)
    k.add_argument("--output-root", type=Path, required=True)
    g = sub.add_parser("g4")
    g.add_argument("--campaign-manifest", type=Path, required=True, help="arm-2 campaign_manifest.json")
    g.add_argument("--index", type=int, required=True, help="arm-2 row (0-14)")
    g.add_argument("--out", type=Path, required=True, help="JSON evidence file")
    d = sub.add_parser("g4-dirs", help="G4 between two given NH run dirs (e.g. the baseline and arm-2 canaries)")
    d.add_argument("--baseline-nh-run-dir", type=Path, required=True)
    d.add_argument("--arm-nh-run-dir", type=Path, required=True)
    d.add_argument("--epochs", type=int, required=True, help="compare epochs 1..N")
    d.add_argument("--target", default="qobs_mm_per_h_lead06")
    d.add_argument("--out", type=Path, required=True, help="JSON evidence file")
    args = p.parse_args(argv)
    if args.cmd == "g4-dirs":
        out = _inside_root(args.out)
        result = rot.compare_admitted_observations(args.baseline_nh_run_dir, args.arm_nh_run_dir,
                                                   range(1, args.epochs + 1), target=args.target)
        result["score_blind"] = True
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({k: result[k] for k in ("passed", "problems")}, indent=1))
        return 0 if result["passed"] else 1
    if args.cmd == "configs":
        result = rot.prepare_arm2_campaign(baseline_manifest_path=args.baseline_manifest,
                                           output_root=_inside_root(args.output_root))
        print(json.dumps([{k: r[k] for k in ("index", "cycle", "strength", "run_id", "config_sha256")}
                          for r in result["runs"]], indent=1))
    elif args.cmd == "canary":
        result = rot.prepare_canary(campaign_manifest_path=args.campaign_manifest, cycle=args.cycle,
                                    epochs=args.epochs, max_updates_per_epoch=args.max_updates_per_epoch,
                                    output_root=_inside_root(args.output_root), strength=args.strength)
        print(json.dumps({k: result[k] for k in ("run_id", "config_dir", "config_sha256", "strength",
                                                 "config_differences_vs_campaign_row")}, indent=1))
    else:
        out = _inside_root(args.out)
        result = _g4(args.campaign_manifest, args.index)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({k: result[k] for k in ("arm2_run_id", "passed", "problems")}, indent=1))
        return 0 if result["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
