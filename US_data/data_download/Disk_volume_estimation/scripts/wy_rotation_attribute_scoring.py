#!/usr/bin/env python
"""Score the 6 h runs without the nine gauge-based attributes beside the existing 6 h runs.

Steps, in order (every step refuses if the one before it is missing):

  check-run  --cycle C             technical check of the finished new run; opens no score
  pick       --cycle C             flood pick and NSE pick on the checkpoint year, same rules as the baseline
  evaluate   --cycle C             predictions of the test year for the picked epochs (GPU)
  score      --cycle C --version V test-year scores; ``baseline`` is the existing run, read-only
  compare    --cycle C             the baseline must first reproduce its saved numbers, then both on one flood list
  summary    --cycles C [C ...]    report; the approved rule is applied only when all five are given

Everything that computes or gates a score is the lead-time scoring code, unchanged. The existing
runs, picks and scores are only read. The log shows picks, counts and gates, never a score.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import wy_rotation_assessment as wa  # noqa: E402
from src.baseline import wy_rotation_attribute_comparison as ac  # noqa: E402
from src.baseline import wy_rotation_event_scores as es  # noqa: E402
from src.baseline import wy_rotation_lead_comparison as lc  # noqa: E402
from src.baseline import wy_rotation_lead_scoring as ls  # noqa: E402
from src.baseline import wy_rotation_scoring as sc  # noqa: E402
from src.baseline.nh_raw_space_evaluation import RawSpaceEvaluationError  # noqa: E402
from src.baseline.wy_rotation_runs import NO_GAUGE_CAMPAIGN_ID, WyRotationRunsError  # noqa: E402
from src.baseline.wy_rotation_split import WyRotationSplitError  # noqa: E402


def _load_lead_cli():
    """The lead-time scoring script: published file identities and small helpers live there once."""
    spec = importlib.util.spec_from_file_location("_wy_rotation_lead_scoring_cli",
                                                  PROJECT_ROOT / "scripts" / "wy_rotation_lead_scoring.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lead_cli = _load_lead_cli()
_say, _absolute = lead_cli._say, lead_cli._absolute
SL = PROJECT_ROOT / ".scratch_local"
DEFAULTS = {**{k: lead_cli.DEFAULTS[k] for k in (
    "baseline_manifest", "baseline_contract", "baseline_picks_root", "baseline_table", "baseline_scores_root",
    "event_root")},
    "manifest": SL / "wy_rotation_no_gauge_attributes_v001/campaign/campaign_manifest.json",
    "out_root": SL / "wy_rotation_attribute_scoring_v001/out"}
BASELINE_TABLE_SHA = lead_cli.BASELINE_TABLE_SHA


class Run:
    """Where one version's run, picks and outputs are."""

    def __init__(self, args, version: str):
        self.version, self.cycle, self.is_baseline = version, int(args.cycle), version == ac.BASELINE
        self.manifest_path = args.baseline_manifest if self.is_baseline else args.manifest
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not self.is_baseline and manifest.get("campaign_id") != NO_GAUGE_CAMPAIGN_ID:
            raise SystemExit(f"REFUSE: {self.manifest_path} is campaign {manifest.get('campaign_id')!r}, "
                             f"not {NO_GAUGE_CAMPAIGN_ID}")
        index = ls.manifest_index(manifest, lead=ac.LEAD, cycle=self.cycle)
        self.run_id = manifest["runs"][index]["run_id"]
        self.config_dir = _absolute(manifest["runs"][index]["config_dir"])
        # one contract for both versions; a run trained on another one is refused when it is opened
        self.spec = ls.lead_spec(args.baseline_contract, cycle=self.cycle, project_root=PROJECT_ROOT,
                                 expect_lead=ac.LEAD)
        self.population = lead_cli.population(self.spec.contract_path)
        self.out = args.out_root / f"cycle{self.cycle}" / version
        self.picks = args.baseline_picks_root / f"cycle{self.cycle}" if self.is_baseline else self.out / "picks"
        self.scores = self.out / "test_year"
        self.budget = args.budget_epochs

    def opened_with(self) -> dict:
        return dict(config_dir=self.config_dir, population=self.population, project_root=PROJECT_ROOT,
                    budget_epochs=self.budget)


# ---------------------------------------------------------------------------- steps

def step_check_run(args) -> None:
    run = Run(args, ac.WITHOUT)
    picked = ()
    if (run.picks / sc.PICKS_TEMPLATE.format(family="base")).is_file():
        picked = ls.base_picks(cycle=run.cycle, picks_dir=run.picks, project_root=PROJECT_ROOT,
                               budget_epochs=run.budget)["epochs"]
    rec = ls.check_finished_run(manifest_path=run.manifest_path, lead=ac.LEAD, cycle=run.cycle,
                                population=run.population, project_root=PROJECT_ROOT, budget_epochs=run.budget,
                                picked_epochs=picked)
    for c in rec["checks"]:
        _say(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}")
    run.out.mkdir(parents=True, exist_ok=True)
    (run.out / "run_check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")  # latest check, not a score
    if not rec["passed"]:
        raise SystemExit(f"REFUSE: {run.run_id} failed the technical check; it must not be scored")
    _say(f"run check passed: {run.run_id}")


def pick_epochs(run: Run, table: Path) -> dict:
    """``ls.pick_epochs`` for a 6 h run: the same calls, with the published 6 h table accepted by its sha256."""
    ls.check_table_lead(table, run.spec, baseline_sha256=BASELINE_TABLE_SHA)
    inp = sc._load_run_inputs(run.config_dir, run.population, run.budget)
    ls._check_run_matches(run.spec, inp, PROJECT_ROOT)
    scores = run.picks / inp["receipt"]["run_id"] / sc.RUN_SCORES_NAME
    if not scores.is_file():
        sc.score_run_checkpoint_year(**run.opened_with(), cycle_output_dir=run.picks, target_variable=run.spec.target,
                                     lead_hours=run.spec.lead_hours, eligibility_csv=table)
    if not (run.picks / sc.PICKS_TEMPLATE.format(family="base")).is_file():
        sc.make_arm_picks(cycle=run.cycle, run_scores_paths=[scores], cycle_output_dir=run.picks,
                          project_root=PROJECT_ROOT, budget_epochs=run.budget)
    return ls.base_picks(cycle=run.cycle, picks_dir=run.picks, project_root=PROJECT_ROOT, budget_epochs=run.budget)


def step_pick(args) -> None:
    run = Run(args, ac.WITHOUT)
    lead_cli._need_run_check(run)
    picked = pick_epochs(run, args.baseline_table)
    _say(f"picks cycle {run.cycle}: " + ", ".join(f"{r} epoch {picked['picks'][r]['epoch']}" for r in ls.RULES))


def step_evaluate(args) -> None:
    run = Run(args, ac.WITHOUT)
    lead_cli._need_run_check(run)
    if args.preflight:
        picked = ls.check_test_year_locks(run.spec, picks_dir=run.picks, **run.opened_with())
        _say(f"preflight passed: {run.run_id}, epochs {picked['epochs']}; no test-year data opened")
        return
    done = ls.evaluate_test_year(run.spec, picks_dir=run.picks, **run.opened_with())
    _say(f"test-year predictions ready: {run.run_id}, {len(done)} epoch(s)")


def _staging(out: Path) -> Path:
    staging = out.with_name(out.name + wa.STAGING_SUFFIX)
    if staging.exists():
        _say(f"unfinished attempt moved aside to {wa.set_aside_staging(staging)}")
    return staging


def step_score(args) -> None:
    run = Run(args, args.version)
    if run.scores.exists():
        raise SystemExit(f"REFUSE: {run.scores} exists; a run is scored once")
    if not run.is_baseline:
        lead_cli._need_run_check(run)
    staging = _staging(run.scores)
    ls.score_test_year(run.spec, picks_dir=run.picks, out_dir=staging, eligibility_csv=args.baseline_table,
                       baseline_table_sha256=BASELINE_TABLE_SHA, **run.opened_with())
    os.rename(staging, run.scores)
    _say(f"scored {run.run_id} -> {run.scores}")


def step_compare(args) -> None:
    k, out = args.cycle, args.out_root / f"cycle{args.cycle}" / "comparison"
    if out.exists():
        raise SystemExit(f"REFUSE: {out} exists; a cycle is compared once")
    frozen = es.load_frozen(args.event_root / "frozen", args.frozen_manifest_sha256)
    events = es._frozen_cycle(frozen, k)
    saved_events = lead_cli._pinned_json(args.event_root / f"cycle{k}" / f"cycle{k}_event_scores.json",
                                         args.saved_event_sha256 or lead_cli.SAVED_EVENT_SHA[k],
                                         "saved 6 h event scores")
    saved_hours = lead_cli._pinned_json(args.baseline_scores_root / f"cycle{k}" / "scores" / "assessment_scores.json",
                                        args.saved_assessment_sha256 or lead_cli.SAVED_ASSESSMENT_SHA[k],
                                        "saved 6 h hour scores")
    series, sources, summaries, runs = {}, {}, {}, {}
    for v in ac.VERSIONS:
        run = runs[v] = Run(args, v)
        s = summaries[v] = json.loads((run.scores / ls.SCORES_NAME).read_text(encoding="utf-8"))
        want = {"cycle": k, "lead_hours": ac.LEAD, "contract_checksum_sha256": run.spec.contract_checksum,
                "run_id": run.run_id}
        bad = {x: s.get(x) for x, w in want.items() if s.get(x) != w}
        if bad:
            raise SystemExit(f"REFUSE: {run.scores} is not the {v} run of cycle {k}: {bad}")
        for rule in ls.RULES:
            r = s["roles"][rule]
            got = ls.read_series(run.scores / r["series"]["file"], expected_sha256=r["series"]["sha256"])
            if (got["meta"]["lead_hours"], got["meta"]["rule"], got["meta"]["epoch"]) != (ac.LEAD, rule, r["epoch"]):
                raise SystemExit(f"REFUSE: {run.scores / r['series']['file']} is another run's series")
            series[(v, rule)] = got["basins"]
        sources[v] = {"run_id": s["run_id"], "epochs": {r: s["roles"][r]["epoch"] for r in ls.RULES},
                      "scores_sha256": sc.sha256_file(run.scores / ls.SCORES_NAME),
                      "frozen_manifest_sha256": frozen["manifest_sha256"]}
    base = summaries[ac.BASELINE]
    if base["package_root"] != summaries[ac.WITHOUT]["package_root"]:
        raise SystemExit("REFUSE: the runs were trained on different data packages")
    ref = lc.reference_from_package(frozen_events=events, package_root=base["package_root"],
                                    baseline_spec=runs[ac.BASELINE].spec, population=runs[ac.BASELINE].population,
                                    project_root=PROJECT_ROOT)
    _say(f"observations read from the package: {len(ref.basins)} basins")
    published, regression = {}, {}
    for rule in ls.RULES:
        role, saved = base["roles"][rule], saved_hours["roles"][f"base_{rule}"]
        if (saved["run_id"], saved["epoch"]) != (base["run_id"], role["epoch"]):
            raise SystemExit(f"REFUSE: the saved {rule} pick is {saved['run_id']} epoch {saved['epoch']}")
        if not lead_cli.same_statistics(role["statistics"], saved["statistics"]):
            raise SystemExit(f"REFUSE: baseline {rule} pick: the hour-based scores differ from the saved ones")
        evaluation = lead_cli.saved_evaluation(saved_events, run_id=saved["run_id"], epoch=saved["epoch"])
        regression[rule] = lc.check_baseline(series[(ac.BASELINE, rule)], ref, evaluation,
                                             saved["statistics"]["metrics"]["nse"]["median"])
        published[rule] = ac.saved_counts(evaluation)
        _say(f"baseline check, {rule} pick: every saved number reproduced ({regression[rule]['n_basins']} basins)")
    sources[ac.BASELINE]["six_hour_check"] = regression
    staging = _staging(out)
    ac.write_comparison(ac.compare_versions(series, ref), staging, sources=sources, published=published)
    os.rename(staging, out)
    _say(f"cycle {k} compared -> {out}")


def step_summary(args) -> None:
    cycles = sorted(set(args.cycles))
    out = args.out_root / ("summary_cycle" + "".join(str(c) for c in cycles))
    if out.exists():
        raise SystemExit(f"REFUSE: {out} exists; it is written once")
    summary = ac.summarise([ac.read_comparison(args.out_root / f"cycle{c}" / "comparison") for c in cycles])
    staging = _staging(out)
    staging.mkdir(parents=True)
    sc._write_new(staging / "attribute_comparison.json", summary)
    (staging / "TABLE.md").write_text(ac.table_markdown(summary), encoding="utf-8")
    os.rename(staging, out)
    _say(f"summary of cycle(s) {cycles}: {out}")


STEPS = {"check-run": step_check_run, "pick": step_pick, "evaluate": step_evaluate, "score": step_score,
         "compare": step_compare, "summary": step_summary}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    for name in STEPS:
        q = sub.add_parser(name)
        for key, value in DEFAULTS.items():
            q.add_argument("--" + key.replace("_", "-"), type=Path, default=value)
        q.add_argument("--budget-epochs", type=int, default=sc.DEFAULT_BUDGET_EPOCHS)
        if name == "summary":
            q.add_argument("--cycles", type=int, nargs="+", required=True, choices=range(1, 6))
        else:
            q.add_argument("--cycle", type=int, required=True, choices=range(1, 6))
        if name == "score":
            q.add_argument("--version", required=True, choices=ac.VERSIONS)
        if name == "evaluate":
            q.add_argument("--preflight", action="store_true", help="locks only; no test-year data is opened")
        if name == "compare":
            q.add_argument("--frozen-manifest-sha256", default=lead_cli.FROZEN_MANIFEST_SHA)
            q.add_argument("--saved-event-sha256", help="only for tests; default: the published file of the cycle")
            q.add_argument("--saved-assessment-sha256", help="only for tests; default: the published file")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    for key in DEFAULTS:
        setattr(args, key, _absolute(getattr(args, key)))
    t0 = time.time()
    try:
        STEPS[args.step](args)
    except (sc.WyRotationScoringError, WyRotationRunsError, WyRotationSplitError, RawSpaceEvaluationError) as exc:
        raise SystemExit(f"REFUSE: {exc}") from exc
    _say(f"{args.step} done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
