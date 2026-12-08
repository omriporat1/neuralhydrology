"""Run one step of a sealed-scope opening (W5): claim, cycle, finalise, event-scores.

PREPARED FOR REVIEW ONLY -- the steps open a sealed scope; run them only after
Omri's approval file exists for this stage, scope, manifest and procedure, on a
reviewed, pushed commit, through scripts/sealed_opening_submit.sh.

    python scripts/sealed_opening_run.py claim --stage-id stage1 --scope wy2026_development
        --approval <approval .json> --manifest <checkpoint manifest .json>
        --scoring-procedure <frozen record .json>
        --package wy2026 <dir> <sha256> [--package ...]
        --slot-package dev_wy2026 wy2026 --threshold-table <frozen through-WY2025 table>
    python scripts/sealed_opening_run.py cycle --stage-id stage1 --scope wy2026_development --cycle K
        --manifest <...> --scoring-procedure <...>
    python scripts/sealed_opening_run.py finalise --stage-id stage1 --scope wy2026_development
        --manifest <...> --scoring-procedure <...>
    python scripts/sealed_opening_run.py event-scores --stage-id stage1 --scope wy2026_development
        --slot dev_wy2026
    (one command line each; shown split here)

Prints identities, paths, counts and timings only -- never a metric value.
Exit code 0 on success, 2 on a refusal ("REFUSE: ...").
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import nh_raw_space_evaluation as nre  # noqa: E402
from src.baseline import sealed_opening_hour_scores as hs  # noqa: E402
from src.baseline import sealed_opening_runner as runner  # noqa: E402
from src.baseline import sealed_scope_opening as sealed  # noqa: E402
from src.baseline import wy2026_opening as w  # noqa: E402
from src.baseline import wy_rotation_runs as rot  # noqa: E402
from src.baseline import wy_rotation_scoring as sc  # noqa: E402

REFUSALS = (runner.SealedOpeningRunnerError, sealed.SealedScopeOpeningError, w.Wy2026OpeningError,
            hs.SealedOpeningHourScoresError, sc.WyRotationScoringError, nre.RawSpaceEvaluationError,
            rot.WyRotationRunsError)


def _common(p: argparse.ArgumentParser, *, launch: bool = True) -> None:
    p.add_argument("--stage-id", required=True, choices=list(sealed.STAGE_IDS))
    p.add_argument("--scope", required=True, choices=list(sealed.SEALED_SCOPES))
    if launch:
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--scoring-procedure", type=Path, required=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("claim", help="claim, freeze thresholds, materialise run folders (CPU)")
    _common(c)
    c.add_argument("--approval", type=Path, required=True)
    c.add_argument("--package", nargs=3, action="append", required=True, metavar=("NAME", "DIR", "SHA256"),
                   help="a data package read by the opening (repeat per package)")
    c.add_argument("--slot-package", nargs=2, action="append", required=True, metavar=("SLOT", "NAME"),
                   help="which package each evaluation slot of the scope reads (repeat per slot)")
    c.add_argument("--threshold-table", type=Path, help="the frozen through-WY2025 threshold table (development)")
    c.add_argument("--holdout-basin-file", help="the 250 held-out ids (held-out slots only)")
    c.add_argument("--job-id")
    k = sub.add_parser("cycle", help="evaluate and score one cycle in every slot of the scope (GPU)")
    _common(k)
    k.add_argument("--cycle", type=int, required=True, choices=list(runner.CYCLES))
    f = sub.add_parser("finalise", help="comparison per slot, then staging -> opening/ (CPU)")
    _common(f)
    e = sub.add_parser("event-scores", help="seam only, one slot per job: refuses (not built)")
    _common(e, launch=False)
    e.add_argument("--slot", required=True, choices=sorted(w.EVALUATION_SLOTS),
                   help="the evaluation slot whose event scores to write (one folder per slot)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.step == "event-scores":
            runner.run_event_scores_step(stage_id=a.stage_id, scope_id=a.scope, slot=a.slot)
            return 0  # unreachable while the seam refuses
        manifest = runner.load_manifest(a.manifest)
        proc = runner.load_scoring_procedure(a.scoring_procedure)
        if a.step == "claim":
            names = [p[0] for p in a.package]
            if len(set(names)) != len(names):
                raise runner.SealedOpeningRunnerError(f"package names repeat: {names}")
            slots = [s[0] for s in a.slot_package]
            if len(set(slots)) != len(slots):
                raise runner.SealedOpeningRunnerError(f"slots repeat: {slots}")
            out = runner.step_claim(
                stage_id=a.stage_id, scope_id=a.scope, approval_path=a.approval, manifest=manifest,
                scoring_procedure=proc, packages={n: {"dir": d, "sha256": s} for n, d, s in a.package},
                slot_packages=dict(a.slot_package), threshold_table=a.threshold_table,
                holdout_basin_file=a.holdout_basin_file, job_id=a.job_id)
            print(f"claimed {a.scope} for {a.stage_id}: receipt "
                  f"{(sealed.scope_root(a.stage_id, a.scope) / sealed.RECEIPT_NAME).as_posix()}")
            print(f"thresholds frozen: {json.dumps(out['thresholds'], sort_keys=True)}")
            for f in out["run_folders"]:
                print(f"  {f['slot']:<22} {f['run_id']}  {f['folder']}")
            print("ledger line (add it locally with scripts/record_sealed_opening.py on a copy of the receipt):")
            print(f"  {out['ledger_line']}")
        elif a.step == "cycle":
            out = runner.step_cycle(stage_id=a.stage_id, scope_id=a.scope, cycle=a.cycle, manifest=manifest,
                                    scoring_procedure=proc)
            rec = out["scoring_record"]
            print(f"cycle {a.cycle}: scoring record {rec['entry_point']} head {rec['head']} at "
                  f"{rec['verified_at_utc']}")
            for slot, path in out["summaries"].items():
                print(f"  {slot}: summary {path}")
                for run_id, recs in out["evaluations"][slot].items():
                    print(f"    {run_id}: {json.dumps(recs, sort_keys=True)}")
        else:
            out = runner.step_finalise(stage_id=a.stage_id, scope_id=a.scope, manifest=manifest,
                                       scoring_procedure=proc)
            print(f"finalised {a.scope} for {a.stage_id}: {out['final']} ({out['n_outputs']} files hashed)")
    except REFUSALS as exc:
        print(f"REFUSE: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
