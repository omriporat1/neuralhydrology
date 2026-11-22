#!/usr/bin/env python
"""Freeze the water-year-rotation hydrograph reference panel (v001).

Applies the rule in src/baseline/wy_rotation_reference_panel.py and writes
``configs/wy_rotation_reference_panel_v001.json`` plus its ``.sha256`` sidecar.
The freeze must happen before any rotation score is opened.

Inputs are attributes, the WY2024 observed-flow RBI table and the scorer's
score-blind eligibility table: one row per development basin and water year
(WY2021-WY2025, observations only) with exactly the columns
``STAID, water_year, eligible, flood_eligible, reason``. Which flags a basin
must pass in all five years (C5) is ``PANEL_RULE["eligibility"]["reading"]``
(decided 2026-11-22: ``eligible_only``; each panel basin's flood-ineligible
years are recorded as an annotation). No model output, results pickle or W&B
score is read.

A FROZEN write needs committed, clean code (git HEAD and the sha256 of every
deciding module and this script are recorded in the file).

C5 population report (score-blind, writes nothing):
    python scripts/freeze_wy_rotation_reference_panel.py --eligibility <table.csv> --reading-report

Usage (freeze; eligibility must cover all 2,307 basins in all five years):
    python scripts/freeze_wy_rotation_reference_panel.py \\
        --eligibility <per_basin_per_wy_eligibility.csv> \\
        --classification ../../attributes/attributes_gageii_Bas_Classif.csv

Provisional preview (incomplete eligibility allowed; written only under
.scratch_local/, status PROVISIONAL, never to configs/):
    python scripts/freeze_wy_rotation_reference_panel.py --provisional \\
        --eligibility-reading eligible_and_flood_eligible \\
        --eligibility <partial.csv> --out .scratch_local/wy_rotation_reference_panel_v001/provisional_panel.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline.wy_rotation_reference_panel import (  # noqa: E402
    ELIGIBILITY_READINGS,
    PANEL_RULE,
    SelectionError,
    build_reference_panel,
    code_identity,
    eligibility_reading_effects,
    load_eligibility_table,
    load_panel_inputs,
    panel_document,
    write_frozen_panel,
)

DEFAULT_OUT = REPO_ROOT / "configs" / "wy_rotation_reference_panel_v001.json"
DEFAULT_CLASSIFICATION = REPO_ROOT.parents[1] / "attributes" / "attributes_gageii_Bas_Classif.csv"
SCRATCH = REPO_ROOT / ".scratch_local"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eligibility", required=True,
                   help="scorer's score-blind eligibility CSV: STAID,water_year,eligible,flood_eligible,reason")
    p.add_argument("--classification", default=str(DEFAULT_CLASSIFICATION),
                   help="GAGES-II Bas_Classif CSV (CLASS, HYDRO_DISTURB_INDX); read only")
    p.add_argument("--out", default=None, help="output JSON (default configs/wy_rotation_reference_panel_v001.json)")
    p.add_argument("--provisional", action="store_true",
                   help="allow incomplete eligibility; output must be under .scratch_local/")
    p.add_argument("--force", action="store_true", help="overwrite an existing output (re-freeze)")
    p.add_argument("--eligibility-reading", choices=ELIGIBILITY_READINGS, default=None,
                   help="C5 reading for a --provisional preview only; a FROZEN panel uses PANEL_RULE's")
    p.add_argument("--reading-report", action="store_true",
                   help="print the score-blind per-cell / per-HUC02 removal counts of each C5 reading; write nothing")
    return p.parse_args(argv)


def _reading_report(args) -> int:
    frame, _ = load_panel_inputs(REPO_ROOT, classification_csv=args.classification)
    eff = eligibility_reading_effects(frame, load_eligibility_table(args.eligibility))
    print(json.dumps({
        "coverage": eff["coverage"], "totals": eff["totals"],
        "by_cell": eff["by_cell"].reset_index().to_dict(orient="records"),
        "by_huc02": eff["by_huc02"].reset_index().to_dict(orient="records"),
    }, indent=2))
    return 0


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.reading_report:
        try:
            return _reading_report(args)
        except SelectionError as exc:
            print(f"FATAL: {exc}", file=sys.stderr)
            return 1
    if args.eligibility_reading and not args.provisional:
        print("FATAL: --eligibility-reading is for --provisional previews; a FROZEN panel uses "
              "PANEL_RULE['eligibility']['reading']", file=sys.stderr)
        return 1
    if args.out is None:
        if args.provisional:
            print("FATAL: --provisional needs an explicit --out under .scratch_local/", file=sys.stderr)
            return 1
        out = DEFAULT_OUT
    else:
        out = Path(args.out)
    if not _inside(out, REPO_ROOT):
        print(f"FATAL: output {out} is outside the project root", file=sys.stderr)
        return 1
    if args.provisional and not _inside(out, SCRATCH):
        print("FATAL: a provisional panel may only be written under .scratch_local/", file=sys.stderr)
        return 1
    code = code_identity(REPO_ROOT, extra_files=[Path(__file__)])
    if not args.provisional and code["dirty"]:
        unclean = {k: v["git_status"] for k, v in code["files"].items() if v["git_status"] != ""}
        print(f"FATAL: a FROZEN panel needs committed, clean code; git HEAD={code['git_head']}, "
              f"not clean: {unclean}", file=sys.stderr)
        return 1
    rule = copy.deepcopy(PANEL_RULE)
    if args.eligibility_reading:
        rule["eligibility"]["reading"] = args.eligibility_reading
    try:
        frame, paths = load_panel_inputs(REPO_ROOT, classification_csv=args.classification)
        eligibility = load_eligibility_table(args.eligibility)
        paths = dict(paths, eligibility=Path(args.eligibility))
        panel, details = build_reference_panel(
            frame, eligibility, rule=rule, require_complete_eligibility=not args.provisional
        )
        doc = panel_document(panel, details, paths, project_root=REPO_ROOT, code=code,
                             status="PROVISIONAL" if args.provisional else "FROZEN")
        path, digest = write_frozen_panel(doc, out, force=args.force)
    except SelectionError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "out": str(path), "sha256": digest, "status": doc["status"],
        "git_head": code["git_head"], "code_dirty": code["dirty"],
        "eligibility_reading": rule["eligibility"]["reading"],
        "fallback_order": rule["regulation"]["fallback_order"],
        "basin_ids": doc["basin_ids"],
        "n_fallback": details["n_fallback"], "n_region_repeat": details["n_region_repeat"],
        "n_excluded_ineligible": details["n_excluded_ineligible"],
        "panel_flood_ineligible_years": details["panel_flood_ineligible_years"],
        "eligibility_coverage": details["eligibility_coverage"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
