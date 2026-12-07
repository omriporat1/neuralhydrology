"""Score-blind preflight for opening a sealed scope once (WY2026 or the held-out basins).

Reads no flow, no forcing value, no prediction and nothing of WY2026 or of the
held-out basins beyond their ids; writes nothing. It:

1. builds and verifies both scope contracts -- WY2026 on the development
   basins, and the 250 spatial-holdout basins outside California (ids
   only) -- against the frozen split contract (which it leaves unchanged);
2. verifies the committed checkpoint manifest (checksum; with
   ``--inputs-root``/``--recheck-root`` also a rebuild from the stage-C pick
   records and the score-blind rechecks);
3. prints the scored set (picks, evaluations, runs) and the training-exposure
   table;
4. with ``--scoring-procedure``, verifies the frozen scoring-procedure record
   (checksum, and that every scoring file at this checkout has its recorded
   sha256);
5. with ``--open-scope``, prints each scope's opening state in the stage's
   fixed folder, scans this project's ``.scratch_local`` for an earlier
   receipt of that scope (same stage, or same checkpoint manifest under any
   stage), reads the tracked opening ledger, refuses if either shows the
   scope opened, and compares the scoring procedure with any
   earlier opening of the same stage (scoring must be identical unless a
   logged decision allows it); with ``--approval`` also runs the claim's
   approval check (stage, scope, contract, manifest, scoring procedure,
   this checkout's HEAD, this project folder, clean checkout; the package
   identities are checked at the claim);
6. with the package/list paths, prints the planned per-slot, per-run folders
   in the stage's fixed staging folder (dry run: nothing is created).

    python scripts/wy2026_opening_preflight.py
        [--stage-id stage1]
        [--holdout-periods rotation_years wy2026]
        [--inputs-root .../out --recheck-root .../scoreblind_recheck_job46965202]
        [--scoring-procedure <frozen record .json>]
        [--open-scope wy2026_development [--approval <approval .json>]]
        [--wy2026-package <dir> --rotation-package <v002 dir>
         --holdout-basin-file <.../spatial_holdout_nonca.txt>]
    (one command line; shown split here)

Exit code 0 only if every check passes (and the scope to open is unopened when given).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import sealed_scope_opening as sealed  # noqa: E402
from src.baseline import spatial_holdout_opening as holdout  # noqa: E402
from src.baseline import wy2026_opening as w  # noqa: E402

DEFAULT_MANIFEST = PROJECT_ROOT / "config" / "wy2026_opening_v001" / "checkpoint_manifest.json"
PERIOD_TO_SLOT = {holdout.ROTATION_YEARS: "holdout_rotation_year", holdout.WY2026_PERIOD: "holdout_wy2026"}
PLAN_ARGS = ("wy2026_package", "rotation_package", "holdout_basin_file")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--holdout-periods", nargs="+", default=list(holdout.PERIOD_CHOICES),
                    choices=list(holdout.PERIOD_CHOICES))
    ap.add_argument("--inputs-root", type=Path)
    ap.add_argument("--recheck-root", type=Path)
    ap.add_argument("--scoring-procedure", type=Path)
    ap.add_argument("--open-scope", choices=list(sealed.SEALED_SCOPES), help="the scope about to be opened")
    ap.add_argument("--approval", type=Path, help="Omri's approval file for --open-scope (checked as the claim will)")
    ap.add_argument("--stage-id", default="stage1", choices=list(sealed.STAGE_IDS),
                    help="model stage of this opening (one opening per scope and stage)")
    ap.add_argument("--wy2026-package")
    ap.add_argument("--rotation-package")
    ap.add_argument("--holdout-basin-file")
    a = ap.parse_args(argv)
    if (a.inputs_root is None) != (a.recheck_root is None):
        ap.error("--inputs-root and --recheck-root go together")
    if a.approval is not None and (a.open_scope is None or a.scoring_procedure is None):
        ap.error("--approval needs --open-scope and --scoring-procedure")
    if len({getattr(a, k) is None for k in PLAN_ARGS}) != 1:
        ap.error("--wy2026-package, --rotation-package and --holdout-basin-file go together")

    contract = w.verify_opening_contract(w.build_opening_contract())
    print(f"scope {contract['scope_id']}: contract {contract['contract_id']} sha256 {contract['checksum_sha256']}")
    print(f"  frozen split contract sha256 {contract['frozen_split_contract']['checksum_sha256']}")
    tp = contract["test_period"]
    print(f"  WY2026 window {tp['readable_observation_windows'][0]['first_utc']} .. "
          f"{tp['readable_observation_windows'][0]['last_utc']}; admitted target hours "
          f"{tp['admitted_target_windows'][0]['n_hours']}")
    hc = holdout.verify_holdout_scope_contract(
        holdout.build_holdout_scope_contract(PROJECT_ROOT, scored_periods=a.holdout_periods), PROJECT_ROOT)
    print(f"scope {hc['scope_id']}: contract {hc['contract_id']} sha256 {hc['checksum_sha256']}")
    print(f"  basins {hc['basin_population']['count']} (membership sha256 "
          f"{hc['basin_population']['membership_sha256']}), disjoint from development and California")
    print(f"  scored periods {hc['scored_periods']}")
    print(f"  each of {list(sealed.SEALED_SCOPES)} opens once per stage, when ready, scored by one frozen "
          f"procedure; never opened here: {list(sealed.NEVER_OPENED_HERE)}")

    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    w.verify_checkpoint_manifest(manifest, inputs_root=a.inputs_root, recheck_root=a.recheck_root)
    how = "checksum + rebuild from stage-C evidence" if a.inputs_root else "checksum only"
    print(f"checkpoint manifest {manifest['manifest_id']} sha256 {manifest['checksum_sha256']} ({how})")
    print(f"  picks {manifest['n_picks']}, evaluations {manifest['n_evaluations']}, runs {manifest['n_runs']}")
    for r in w.runs_from_manifest(manifest):
        lam = "baseline" if r["family"] == "base" else f"lambda {r['lambda']:g}"
        print(f"    cycle {r['cycle']} {lam:<10} epochs {r['epochs']}")

    print("training exposure (no cycle can read WY2026; held-out basins are in no cycle's training):")
    for row in w.training_exposure_table():
        print(f"  cycle {row['cycle']}: train {row['train_wys']}, checkpoint {row['checkpoint_wy']}, "
              f"assess {row['assessment_wy']}, WY2025 in training {row['wy2025_in_training']}, "
              f"last readable {row['last_readable_observation_utc']}")
        if row["wy2026_readable"]:
            print("REFUSE: a cycle can read WY2026")
            return 2

    ok = True
    proc = None
    if a.scoring_procedure is not None:
        try:
            proc = sealed.verify_scoring_procedure(json.loads(a.scoring_procedure.read_text(encoding="utf-8")),
                                                   check_files=True)
            print(f"scoring procedure sha256 {proc['checksum_sha256']} (stage {proc['stage_id']}, frozen commit "
                  f"{proc['scoring_commit']}, {len(proc['scoring_files'])} scoring files equal at this checkout, "
                  f"threshold method sha256 {proc['threshold_method_sha256']})")
            if proc["stage_id"] != a.stage_id:
                print(f"  REFUSE: procedure is for {proc['stage_id']}, preflight is for {a.stage_id}")
                ok = False
        except (OSError, ValueError, sealed.SealedScopeOpeningError) as exc:
            print(f"scoring procedure REFUSE: {exc}")
            ok = False
    if a.open_scope is not None:
        print(f"stage folder {sealed.stage_root(a.stage_id).as_posix()} ({a.stage_id}):")
        for sid in sealed.SEALED_SCOPES:
            print(f"  {sid}: {sealed.opening_state(a.stage_id, sid)}")
        unreadable: list = []
        try:
            sealed.check_not_opened(a.stage_id, a.open_scope)
            receipts = sealed.project_receipts(unreadable)
        except sealed.SealedScopeOpeningError as exc:
            print(f"  REFUSE: {exc}")
            ok, receipts = False, []
        for p in unreadable:
            print(f"  note: unreadable file outside the fixed folder skipped (not a receipt of any scope): {p}")
        blocking = [p for p, rec in receipts if rec.get("scope_id") == a.open_scope
                    and (rec.get("stage_id") == a.stage_id or rec.get("manifest_sha256") == manifest["checksum_sha256"])]
        print(f"  receipts of {a.open_scope} for {a.stage_id} or this manifest under .scratch_local: "
              f"{blocking or 'none'}")
        ok = ok and not blocking
        try:
            rows = sealed.read_ledger()
            in_ledger = sealed._ledger_blocking(rows, stage_id=a.stage_id, scope_id=a.open_scope,
                                                manifest_sha=manifest["checksum_sha256"],
                                                superseded=set(sealed._superseded_receipts().values()))
            print(f"  opening ledger {sealed.LEDGER_REL}: {len(rows)} line(s); lines of {a.open_scope} for "
                  f"{a.stage_id} or this manifest: {in_ledger or 'none'}")
            for r in rows:
                print(f"    {r['scope_id']} {r['stage_id']} {r['kind']} {r['claimed_at_utc']} "
                      f"receipt {r['receipt_sha256'][:12]}")
            ok = ok and not in_ledger
        except sealed.SealedScopeOpeningError as exc:
            print(f"  opening ledger REFUSE: {exc}")
            ok = False
        for p, rec in receipts:
            if rec.get("stage_id") != a.stage_id or rec.get("scope_id") == a.open_scope:
                continue
            same = (proc is not None and rec.get("scoring_procedure_sha256") == proc["checksum_sha256"]
                    and rec.get("manifest_sha256") == manifest["checksum_sha256"])
            print(f"  earlier opening {rec.get('scope_id')} ({rec.get('claimed_at_utc')}, {p}): scoring procedure "
                  f"{rec.get('scoring_procedure_sha256')}, manifest {rec.get('manifest_sha256')} -> "
                  f"{'identical' if same else 'DIFFERENT or unchecked: needs the same record or a logged decision'}")
            ok = ok and same
        if a.approval is None:
            print("  approval file: not given (the claim checks it; pass --approval to check it now)")
        elif proc is not None:
            scope_sha = (contract if a.open_scope == contract["scope_id"] else hc)["checksum_sha256"]
            try:
                approval = sealed.check_approval_ahead(
                    a.approval, stage_id=a.stage_id, scope_id=a.open_scope, scope_contract_sha256=scope_sha,
                    manifest_sha256=manifest["checksum_sha256"], scoring_procedure_sha256=proc["checksum_sha256"])
                print(f"  approval file {a.approval}: matches this launch, HEAD and project folder (approved by "
                      f"{approval['approved_by']} at {approval['approved_at_utc']}); packages named "
                      f"{sorted(approval['packages'])} are checked at the claim")
            except sealed.SealedScopeOpeningError as exc:
                print(f"  approval REFUSE: {exc}")
                ok = False
        else:
            print("  approval file: not checked, the scoring procedure was refused")

    if a.wy2026_package is not None:
        slots = ["dev_wy2026", *[PERIOD_TO_SLOT[p] for p in hc["scored_periods"]]]
        print(f"planned run folders in {sealed.stage_root(a.stage_id).as_posix()} (dry run), slots {slots}:")
        for slot in slots:
            spec = w.EVALUATION_SLOTS[slot]
            package = a.rotation_package if spec["period"] == "rotation_years" else a.wy2026_package
            basins = a.holdout_basin_file if spec["scope_id"] == holdout.SCOPE_ID else None
            for r in w.runs_from_manifest(manifest):
                plan = w.preview_run_folder_plan(r, slot=slot, stage_id=a.stage_id, package_dir=package,
                                                 opening_contract=contract, test_basin_file=basins)
                o = plan["config_overrides"]
                print(f"  {slot:<22} {w.SLOT_DIRS[slot]}/runs/{w.run_folder_name(r):<8} {plan['run_id']}  "
                      f"test {o['test_start_date']}..{o['test_end_date']}  files {len(plan['required_files'])}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
