"""Stage C of the water-year rotation for ONE cycle: score the picked
checkpoints on the cycle's assessment year (NH period ``test``).

Steps, all through ``src.baseline.wy_rotation_assessment``:

1. ``assemble_stage_c_inputs``: copy (sha-checked) the checkpoint-year facts,
   round-E record, both pick records and every cited score file from the
   baseline score folder and the arm-2 score folder into
   ``<out-root>/cycle<k>/inputs``. The score folders are only read.
2. ``picked_checkpoints``: the stage-C lock (``unlock_stage_c`` + reverify)
   and the stale-pick re-derivation; the list of (run, epoch) to evaluate.
3. ``evaluate_assessment_epochs`` per picked run: NH test-period results for
   the picked epochs only (one tester per run; GPU per the run config).
4. ``score_cycle_assessment``: gates G1-G4, the assessment-year round-E check
   against the eligibility table, per-basin rows and the cycle summary in
   ``<out-root>/cycle<k>/scores`` (write-once).

``--preflight`` stops after step 2 plus the per-run sealing/config checks: it
opens no test-period data and writes only the inputs copy.

The agreed presentation list is always required (decision Q1 (c)): by default
``docs/wy_rotation_presentation_list_v001.md`` with its pinned sha256; it is
checked before anything else and recorded in every output.

The log carries pick epochs, lambdas, counts, gates and timings only, never a
metric value. No verdict is computed. Never touches WY2026, the spatial
holdout or California: the test dates are checked against the split contract
for this cycle before any NH call.

Usage (Moriah, from the project root, canonical interpreter):
    python scripts/wy_rotation_assessment_cycle.py --cycle K --budget-epochs 12 [--preflight]
        [--presentation-list PATH --presentation-sha256 HEX]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import nh_raw_space_evaluation as nre  # noqa: E402
from src.baseline import wy_rotation_assessment as wa  # noqa: E402
from src.baseline import wy_rotation_scoring as sc  # noqa: E402
from src.baseline.wy_rotation_split import load_split_contract, verify_basin_population  # noqa: E402

SL = PROJECT_ROOT / ".scratch_local"
DEFAULTS = {
    "contract": SL / "wy_rotation_runs_v001/campaign/split_contract_v001.json",
    "base_manifest": SL / "wy_rotation_runs_v001/campaign/campaign_manifest.json",
    "magw_manifest": SL / "wy_rotation_arm2_v001/campaign/campaign_manifest.json",
    "base_scores": SL / "wy_rotation_scores_v002",
    "magw_scores": SL / "wy_rotation_scores_v002_magw",
    "eligibility_csv": SL / "wy_rotation_eligibility_v002/out/wy_rotation_eligibility_v002.csv",
    "out_root": SL / "wy_rotation_assessment_v001/out",
}


def _say(msg: str) -> None:
    print(msg, flush=True)


def run_config_dirs(manifests, cycle: int, project_root: Path) -> dict[str, Path]:
    """run_id -> config folder for the cycle's runs of both campaigns, the
    run_id read from each run's receipt (what the score files cite)."""
    out: dict[str, Path] = {}
    for manifest in manifests:
        rows = json.loads(Path(manifest).read_text(encoding="utf-8"))["runs"]
        for row in rows:
            if int(row["cycle"]) != int(cycle):
                continue
            config_dir = Path(row["config_dir"])
            if not config_dir.is_absolute():
                config_dir = project_root / config_dir
            receipt = json.loads((config_dir / sc.RECEIPT_NAME).read_text(encoding="utf-8"))
            run_id = receipt["run_id"]
            if run_id in out:
                raise SystemExit(f"REFUSE: run {run_id} appears twice in the manifests")
            out[run_id] = config_dir
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cycle", type=int, required=True, choices=range(1, 6))
    for key, value in DEFAULTS.items():
        p.add_argument("--" + key.replace("_", "-"), type=Path, default=value)
    p.add_argument("--budget-epochs", type=int, default=sc.DEFAULT_BUDGET_EPOCHS)
    p.add_argument("--presentation-list", type=Path, default=PROJECT_ROOT / wa.PRESENTATION_LIST_V001,
                   help="the agreed presentation list (always required); recorded with its sha256 in every output")
    p.add_argument("--presentation-sha256", default=wa.PRESENTATION_LIST_V001_SHA256,
                   help="the pinned sha256 of the presentation list")
    p.add_argument("--preflight", action="store_true",
                   help="locks, picks and sealing/config checks only; no test-period data is opened")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    k = args.cycle
    root = PROJECT_ROOT
    cycle_root = args.out_root / f"cycle{k}"
    inputs, scores = cycle_root / "inputs", cycle_root / "scores"
    if scores.exists():
        raise SystemExit(f"REFUSE: {scores} exists; a cycle is scored once")
    try:
        presentation = wa.check_presentation_list(args.presentation_list, args.presentation_sha256)
    except wa.WyRotationAssessmentError as exc:
        raise SystemExit(f"REFUSE: {exc}")
    _say(f"presentation_list={presentation['path']} sha256={presentation['sha256']}")
    _say(f"cycle={k} assessment_wy={wa.assessment_wy(k)} checkpoint_source_cycle={wa.checkpoint_source_cycle(k)} "
         f"out={cycle_root} preflight={args.preflight}")

    assembled = wa.assemble_stage_c_inputs(cycle=k, base_dir=args.base_scores / f"cycle{k}",
                                           magw_dir=args.magw_scores / f"cycle{k}", out_dir=inputs)
    _say(f"inputs files={len(assembled['files'])} manifest={inputs / wa.INPUTS_MANIFEST_NAME}")
    picked = wa.picked_checkpoints(cycle=k, inputs_dir=inputs, project_root=root, budget_epochs=args.budget_epochs)
    for role, r in picked["roles"].items():
        _say(f"ROLE {role} run_id={r['run_id']} epoch={r['epoch']} lambda={r['lambda']}")
    _say(f"EVALUATIONS {json.dumps(picked['evaluations'], sort_keys=True)}")

    dirs = run_config_dirs([args.base_manifest, args.magw_manifest], k, root)
    missing = sorted(set(picked["evaluations"]) - set(dirs))
    if missing:
        raise SystemExit(f"REFUSE: picked run(s) {missing} are in neither manifest")
    sealings = {}
    for run_id in picked["evaluations"]:
        receipt = json.loads((dirs[run_id] / sc.RECEIPT_NAME).read_text(encoding="utf-8"))
        d = Path(receipt["nh_run_dir"])
        sealing = nre.read_run_rotation_sealing(d, project_root=root)
        info = wa.check_assessment_sealing(sealing, cycle=k, project_root=root)
        sealings[run_id] = (d, sealing)
        _say(f"SEALING {run_id} test={sealing.nh_dates['test_start_date']}..{sealing.nh_dates['test_end_date']} "
             f"assessment_wy={info['assessment_wy']}")
    if args.preflight:
        _say("PREFLIGHT_OK (no test-period data opened)")
        return 0

    log = []
    for run_id, epochs in picked["evaluations"].items():
        d, sealing = sealings[run_id]
        # the picked set is derived from the pick roles, not from the list being evaluated (review N1)
        picked_epochs = sorted({int(r["epoch"]) for r in picked["roles"].values() if r["run_id"] == run_id})
        if sorted(int(e) for e in epochs) != picked_epochs:
            raise SystemExit(f"REFUSE: run {run_id}: epochs to evaluate {epochs} are not the picked "
                             f"epochs {picked_epochs}")
        t0 = time.monotonic()
        records = wa.evaluate_assessment_epochs(d, epochs, picked_epochs=picked_epochs, sealing=sealing, cycle=k,
                                                project_root=root)
        log.append({"run_id": run_id, "epochs": epochs, "records": records,
                    "wall_s": round(time.monotonic() - t0, 1)})
        _say(f"EVALUATED {run_id} {json.dumps(records, sort_keys=True)}")
    job = os.environ.get("SLURM_JOB_ID", "local")
    sc._write_new(cycle_root / f"evaluation_log.job{job}.json", {"cycle": k, "evaluations": log})

    population = verify_basin_population(load_split_contract(args.contract), root)
    t0 = time.monotonic()
    s = wa.score_cycle_assessment(cycle=k, inputs_dir=inputs, run_config_dirs=dirs, population=population,
                                  output_dir=scores, eligibility_csv=args.eligibility_csv, project_root=root,
                                  budget_epochs=args.budget_epochs, presentation_list=args.presentation_list,
                                  presentation_sha256=args.presentation_sha256)
    g = s["gates"]
    _say(f"SCORED cycle={k} water_year={s['water_year']} population={s['n_population']} "
         f"G1_missing={len(g['G1_missing_explained'])} G3_area_excluded={len(g['G3_area_excluded'])} "
         f"flood_n_eligible={s['flood_n_eligible']} flood_low_eligibility_flag={s['flood_low_eligibility_flag']} "
         f"roles={len(s['roles'])} n_scored={sorted({r['statistics']['n_scored'] for r in s['roles'].values()})} "
         f"wall_s={round(time.monotonic() - t0, 1)}")
    _say(f"scores_file={scores / wa.ASSESS_SCORES_NAME} sha256={sc.sha256_file(scores / wa.ASSESS_SCORES_NAME)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
