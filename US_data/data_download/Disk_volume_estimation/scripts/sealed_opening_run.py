"""Run one step of a sealed-scope opening (W5): claim, cycle, finalise, event-scores.

PREPARED FOR REVIEW ONLY -- the steps open a sealed scope; run them only after
Omri's approval file exists for this stage, scope, manifest and procedure, on a
reviewed, pushed commit, through scripts/sealed_opening_submit.sh.

    python scripts/sealed_opening_run.py claim --stage-id stage1 --scope wy2026_development
        --approval <approval .json> --manifest <checkpoint manifest .json>
        --scoring-procedure <frozen record .json>
        --package wy2026 <dir> <sha256> [--package ...]
        --slot-package dev_wy2026 wy2026 --threshold-table <frozen through-WY2025 table>
        --dev-freeze-dir <WY2021-25 event freeze; the procedure pins its manifest sha256>
      held-out scope, instead of --threshold-table:
        --holdout-basin-file <250 ids> --holdout-table <pinned held-out basin information table>
        --holdout-table-sha256 <its sha256>
        --holdout-threshold-table <held-out flood_thresholds_final.csv, built before the claim>
        --holdout-threshold-table-sha256 <its sha256> [--holdout-gap-list <approved gap list .json>
        --holdout-gap-list-sha256 <its sha256>] [--holdout-gap-list-out <where a refusal writes the draft>]
        [--holdout-accept-lift-share <share to 4 decimals, only with Omri's written acceptance (rule A4)>]
    python scripts/sealed_opening_run.py cycle --stage-id stage1 --scope wy2026_development --cycle K
        --manifest <...> --scoring-procedure <...>
    python scripts/sealed_opening_run.py finalise --stage-id stage1 --scope wy2026_development
        --manifest <...> --scoring-procedure <...>
    python scripts/sealed_opening_run.py event-scores freeze --stage-id stage1 --scope wy2026_development
        --slot dev_wy2026 --manifest <...> --scoring-procedure <...>
        --dev-freeze-dir <WY2021-25 event freeze> --dev-freeze-sha256 <its freeze_manifest.json sha256>
        [--lift-share-acceptance <Omri's acceptance .json> --lift-share-acceptance-sha256 <its sha256>]
      held-out slots also: --holdout-table <the table the claim checked> --holdout-table-sha256 <its sha256>
    python scripts/sealed_opening_run.py event-scores score --stage-id stage1 --scope wy2026_development
        --slot dev_wy2026 --manifest <...> --scoring-procedure <...>
        --dev-freeze-dir <...> --dev-freeze-sha256 <...> --ack <observed_counts.csv sha256 Omri saw>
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
from src.baseline import sealed_opening_finalise_amendment as fa  # noqa: E402
from src.baseline import sealed_opening_hour_scores as hs  # noqa: E402
from src.baseline import sealed_opening_runner as runner  # noqa: E402
from src.baseline import sealed_event_scores as se  # noqa: E402
from src.baseline import sealed_scope_opening as sealed  # noqa: E402
from src.baseline import wy2026_opening as w  # noqa: E402
from src.baseline import wy_rotation_event_scores as ev  # noqa: E402
from src.baseline import wy_rotation_runs as rot  # noqa: E402
from src.baseline import wy_rotation_scoring as sc  # noqa: E402

REFUSALS = (runner.SealedOpeningRunnerError, sealed.SealedScopeOpeningError, w.Wy2026OpeningError,
            hs.SealedOpeningHourScoresError, sc.WyRotationScoringError, nre.RawSpaceEvaluationError,
            rot.WyRotationRunsError, se.SealedEventScoresError, ev.WyRotationEventScoreError,
            fa.SealedOpeningAmendmentError)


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
    c.add_argument("--dev-freeze-dir", type=Path, required=True,
                   help="the WY2021-25 development event freeze the scoring procedure pins (checked before the "
                        "claim)")
    _holdout_table_args(c, "the claim's coverage check reads it (held-out scope only)")
    c.add_argument("--holdout-gap-list", type=Path, help="Omri's approved gap list .json (held-out scope only)")
    c.add_argument("--holdout-gap-list-sha256", help="sha256 of that gap list")
    c.add_argument("--holdout-gap-list-out", type=Path,
                   help="where a refused coverage check writes the gap list draft (default: beside the scope)")
    c.add_argument("--holdout-threshold-table", type=Path,
                   help="the held-out flood_thresholds_final.csv built before the claim (held-out scope only)")
    c.add_argument("--holdout-threshold-table-sha256", help="sha256 of that held-out threshold table")
    c.add_argument("--holdout-accept-lift-share", type=float,
                   help="held-out scope only, and only with Omri's written acceptance (rule A4): the share of "
                        "held-out basins whose 2-year threshold is lifted to the floor, to 4 decimals, when it is "
                        "above 3 %%; without it such a claim refuses")
    c.add_argument("--job-id")
    k = sub.add_parser("cycle", help="evaluate and score one cycle in every slot of the scope (GPU)")
    _common(k)
    k.add_argument("--cycle", type=int, required=True, choices=list(runner.CYCLES))
    f = sub.add_parser("finalise", help="comparison per slot, then staging -> opening/ (CPU)")
    _common(f)
    e = sub.add_parser("event-scores", help="event scores of one slot after finalise, two sub-steps (CPU)")
    e.add_argument("substep", choices=list(runner.EVENT_SCORE_SUBSTEPS),
                   help="freeze (frozen floods and observed counts; then the pause) or score (after Omri's "
                        "acknowledgement)")
    _common(e)
    e.add_argument("--slot", required=True, choices=sorted(w.EVALUATION_SLOTS),
                   help="the evaluation slot whose event scores to write (one folder per slot)")
    e.add_argument("--dev-freeze-dir", type=Path, required=True,
                   help="the WY2021-25 development event freeze (area-bin edges, floor, inputs)")
    e.add_argument("--dev-freeze-sha256", required=True, help="sha256 of that freeze's freeze_manifest.json")
    e.add_argument("--ack", help="score only: the observed_counts.csv sha256 Omri acknowledged (choice 6)")
    e.add_argument("--workers", type=int, default=1, help="freeze only: worker processes")
    e.add_argument("--lift-share-acceptance", type=Path,
                   help="freeze only: Omri's acceptance record of the slot table's q2-lifted share above 3 %%")
    e.add_argument("--lift-share-acceptance-sha256", help="freeze only: sha256 of that acceptance record")
    _holdout_table_args(e, "freeze of a held-out slot only: the table the claim's coverage check recorded")
    return ap


def _holdout_table_args(p: argparse.ArgumentParser, what: str) -> None:
    p.add_argument("--holdout-table", type=Path, help=f"the pinned held-out basin information table; {what}")
    p.add_argument("--holdout-table-sha256", help="sha256 of the held-out basin information table")


def fill_line(slot: str, fill: dict) -> str:
    """Counts only (held-out question 2); the basin ids stay in the sealed sidecar."""
    if not fill["n_basins_missing"]:
        return f"slot {slot}: cycle 5 scored every held-out basin; its own S-variance cut-off applied"
    gap = "n/a" if fill.get("rel_gap") is None else f"{fill['rel_gap']:.2g}"
    side = "n/a" if fill.get("n_basins_changing_side") is None else str(fill["n_basins_changing_side"])
    return (f"slot {slot}: cycle 5 lacked {fill['n_basins_missing']} area-excluded basin(s); its own S-variance "
            f"cut-off applied; relative gap to the cut-off over every basin {gap}; scored basins on a different "
            f"side of the two cut-offs (any model): {side}; recorded, not a stop")


def lift_share_line(lift: dict) -> str:
    """One plain line for the held-out claim (Omri 2026-12-17, held-out question 3): the share of held-out basins
    whose 2-year threshold is lifted to the floor, against the 3 % limit of rule A4."""
    verdict = ("below the limit" if not lift["above_limit"]
               else f"ABOVE the limit, accepted by Omri (share {lift['accepted_share']:.4f})")
    share = "n/a" if lift.get("share") is None else f"{lift['share']:.2%}"
    return (f"HELD-OUT 2-YEAR FLOOR LIFT SHARE: {share} ({lift['n_q2_lifted']} of "
            f"{lift['n_with_threshold']} basins with a threshold), limit {lift['limit']:.0%}: {verdict}")


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        manifest = runner.load_manifest(a.manifest)
        proc = runner.load_scoring_procedure(a.scoring_procedure)
        if a.step == "event-scores":
            out = runner.run_event_scores_step(
                stage_id=a.stage_id, scope_id=a.scope, slot=a.slot, substep=a.substep, manifest=manifest,
                scoring_procedure=proc, dev_freeze_dir=a.dev_freeze_dir, dev_freeze_sha256=a.dev_freeze_sha256,
                ack_counts_sha256=a.ack, workers=a.workers, lift_share_acceptance_path=a.lift_share_acceptance,
                lift_share_acceptance_sha256=a.lift_share_acceptance_sha256, holdout_table_path=a.holdout_table,
                holdout_table_sha256=a.holdout_table_sha256)
            rec = out["scoring_record"]
            print(f"event scores {a.substep} {a.slot}: scoring record {rec['entry_point']} head {rec['head']} at "
                  f"{rec['verified_at_utc']}")
            if a.substep == "freeze":
                print(f"  frozen: {Path(out['frozen_dir']).as_posix()} manifest {out['manifest_sha256']}")
                print(f"  observed counts sha256 (give it as --ack after reading the counts): {out['counts_sha256']}")
                print(f"  cells {out['n_cells']}, under the minimum {out['n_small_cells']}; set aside: "
                      f"{out['set_aside']}")
            else:
                print(f"  written: {Path(out['final']).as_posix()} ({out['n_outputs']} files hashed); comparison "
                      f"{out['comparison_sha256']}; set aside: {out['set_aside']}")
        elif a.step == "claim":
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
                dev_freeze_dir=a.dev_freeze_dir, holdout_basin_file=a.holdout_basin_file,
                holdout_table=a.holdout_table, holdout_table_sha256=a.holdout_table_sha256,
                holdout_gap_list=a.holdout_gap_list, holdout_gap_list_sha256=a.holdout_gap_list_sha256,
                holdout_gap_list_out=a.holdout_gap_list_out, holdout_threshold_table=a.holdout_threshold_table,
                holdout_threshold_table_sha256=a.holdout_threshold_table_sha256,
                holdout_accept_lift_share=a.holdout_accept_lift_share, job_id=a.job_id)
            print(f"claimed {a.scope} for {a.stage_id}: receipt "
                  f"{(sealed.scope_root(a.stage_id, a.scope) / sealed.RECEIPT_NAME).as_posix()}")
            print(f"thresholds frozen: {json.dumps(out['thresholds'], sort_keys=True)}")
            if "holdout_threshold_check" in out:  # counts and sha256 only
                print(lift_share_line(out["holdout_threshold_check"]["q2_lift_share"]))
                print(f"held-out threshold table checked: "
                      f"{json.dumps(out['holdout_threshold_check'], sort_keys=True)}")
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
            for slot, fill in sorted((out.get("last_cycle_area_excluded_fill") or {}).items()):
                print(fill_line(slot, fill))
    except REFUSALS as exc:
        print(f"REFUSE: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
