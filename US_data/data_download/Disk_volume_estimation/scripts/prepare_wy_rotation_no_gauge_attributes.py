#!/usr/bin/env python
"""Prepare the five 6 h runs without the nine attributes that rest on river gauges
(CPU only; no training, no score).

Derives one config per rotation cycle and ``campaign_manifest.json`` from the
VERIFIED baseline campaign manifest
(``wy_rotation_no_gauge_attributes.prepare_no_gauge_campaign``). Only the list
of static attributes (473 -> 464) and the run's own name and folder differ from
the 6 h config of the same cycle; the differences are printed. The launcher is
``scripts/run_wy_rotation_cycle.py`` (index 0..4 = cycle 1..5).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baseline.wy_rotation_no_gauge_attributes import prepare_no_gauge_campaign  # noqa: E402
from src.baseline.wy_rotation_runs import sha256_file  # noqa: E402


def _inside_root(path: Path) -> Path:
    resolved = path.resolve()
    if ROOT.resolve() not in (resolved, *resolved.parents):
        raise SystemExit(f"refusing to write outside the project root: {resolved}")
    return resolved


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--baseline-manifest", type=Path, required=True, help="baseline campaign_manifest.json")
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args(argv)
    out = _inside_root(args.output_root)
    result = prepare_no_gauge_campaign(baseline_manifest_path=args.baseline_manifest, output_root=out)
    keys = ("index", "cycle", "run_id", "config_sha256", "config_differences_vs_baseline")
    print(json.dumps([{k: r[k] for k in keys} for r in result["runs"]], indent=1))
    print("campaign_manifest_sha256", sha256_file(out / "campaign_manifest.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
