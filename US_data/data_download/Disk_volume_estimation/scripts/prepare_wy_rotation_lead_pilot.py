#!/usr/bin/env python
"""Prepare the lead-time pilot: the 1, 3 and 12 h configs of ONE rotation cycle
(CPU only; no training, no score).

Derives three configs, their split contracts and ``campaign_manifest.json``
from the VERIFIED baseline campaign manifest
(``wy_rotation_lead_pilot.prepare_lead_pilot``). Only the target variable, the
split contract and the run's own name and folder differ from the 6 h config of
that cycle; the differences are printed. The launcher is
``scripts/run_wy_rotation_cycle.py`` (index 0, 1, 2 = lead 1, 3, 12 h).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baseline.wy_rotation_lead_pilot import prepare_lead_pilot  # noqa: E402
from src.baseline.wy_rotation_runs import sha256_file  # noqa: E402


def _inside_root(path: Path) -> Path:
    resolved = path.resolve()
    if ROOT.resolve() not in (resolved, *resolved.parents):
        raise SystemExit(f"refusing to write outside the project root: {resolved}")
    return resolved


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--baseline-manifest", type=Path, required=True, help="baseline campaign_manifest.json")
    p.add_argument("--cycle", type=int, required=True, help="rotation cycle 1..5")
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args(argv)
    out = _inside_root(args.output_root)
    result = prepare_lead_pilot(baseline_manifest_path=args.baseline_manifest, output_root=out, cycle=args.cycle)
    keys = ("index", "cycle", "lead_hours", "run_id", "config_sha256", "config_differences_vs_baseline")
    print(json.dumps([{k: r[k] for k in keys} for r in result["runs"]], indent=1))
    print("campaign_manifest_sha256", sha256_file(out / "campaign_manifest.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
