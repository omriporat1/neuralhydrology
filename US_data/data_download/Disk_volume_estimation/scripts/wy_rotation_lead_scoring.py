#!/usr/bin/env python
"""Score the lead-time runs of one rotation cycle beside the existing 6 h run.

Steps, in order (decision log 2026-12-28 and 2026-12-29; every step refuses if
the one before it is missing):

  eligibility --lead L             admitted hours of this lead, observations only (once per lead, all cycles)
  check-run   --cycle C --lead L   technical check of the finished run; opens no score
  pick        --cycle C --lead L   flood pick and NSE pick on the checkpoint year, same rules as at 6 h
  evaluate    --cycle C --lead L   predictions of the test year for the picked epochs (GPU)
  score       --cycle C --lead L   test-year scores at this lead's own hours; for 6 h the existing run, read-only
  compare     --cycle C            6 h numbers must first reproduce the saved ones, then all leads on shared hours
  summary     --cycles C [C ...]   table and figures, pooled over the given cycles

The lead always comes from the run's pinned contract; ``--lead`` is what you
expect it to be and a mismatch is refused. The 6 h run, its picks and its
scores are only read. Other rotations need no new code: pass their cycle and
their campaign manifest. The log shows picks, counts and gates, never a score;
the results are in the output files.

One test year gives no conclusion about lead time.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import wy_rotation_assessment as wa  # noqa: E402
from src.baseline import wy_rotation_event_scores as es  # noqa: E402
from src.baseline import wy_rotation_lead_comparison as lc  # noqa: E402
from src.baseline import wy_rotation_lead_scoring as ls  # noqa: E402
from src.baseline import wy_rotation_scoring as sc  # noqa: E402
from src.baseline.nh_raw_space_evaluation import RawSpaceEvaluationError  # noqa: E402
from src.baseline.wy_rotation_lead_contracts import load_rotation_contract, verify_rotation_population  # noqa: E402
from src.baseline.wy_rotation_runs import WyRotationRunsError  # noqa: E402
from src.baseline.wy_rotation_split import WyRotationSplitError  # noqa: E402

SL = PROJECT_ROOT / ".scratch_local"
DEFAULTS = {
    "manifest": SL / "wy_rotation_lead_pilot_v001/campaign/campaign_manifest.json",
    "baseline_manifest": SL / "wy_rotation_runs_v001/campaign/campaign_manifest.json",
    "baseline_contract": SL / "wy_rotation_runs_v001/campaign/split_contract_v001.json",
    "baseline_picks_root": SL / "wy_rotation_scores_v002",
    "baseline_table": SL / "wy_rotation_eligibility_v002/out/wy_rotation_eligibility_v002.csv",
    "baseline_scores_root": SL / "wy_rotation_assessment_v001/out",
    "event_root": SL / "wy_rotation_event_scores_v001/floor_0.02/out",
    "out_root": SL / "wy_rotation_lead_scoring_v001/out",
}
# The published 6 h results this work is checked against (cycle -> sha256).
BASELINE_TABLE_SHA = "ab068fc53044d1030aa28d38ba6b0d3344caae8a109f5f9c945cfd790e2dde01"
FROZEN_MANIFEST_SHA = "5f162a0ab71334121e1da3d556da269b0670bd3ab78858ca1fbdb6ec319f6df5"
SAVED_EVENT_SHA = {
    1: "e0375c16ac3192fea6232df80624ba1a3dcff8f8c9167b042cc9b72326820329",
    2: "fad662b3d9e939077c04339d4e8a244d65f1752b0baf9557f77dfa50bc5d96c2",
    3: "cb3bc528ba51e675415b75ba95f8404eec26ba7f5103f404a367ecfdeca3c1e5",
    4: "5a1459491cdca60ae55a511d12e5e205efb3d991161b9d75fe23199037bae97e",
    5: "8d263df8cf0ab52a8beddfe2774e7c7bd0049107163dc56aff1f35688bc043a0"}
SAVED_ASSESSMENT_SHA = {
    1: "8def7805412df5e4eb0ad7cd63f1782838694255b8d85612a60a70abe0d927d7",
    2: "e7368368df9e198bc8990e55c597f2cf6dde8c67388e2188c08440559fd7291b",
    3: "bd13d453365848f21916109a6538aeaa13b5753b602d614181f17fe83c49cf66",
    4: "056da2cbc64f12f54793c4f266303f4effb1d0f33809327df2110c533e042188",
    5: "e8c2f8d9ead262e287779723121ec3f3eacd306ecd6cb24104f51f01ffd7381e"}
DEFAULT_LEADS = (1, 3, 6, 12)


def _say(msg: str) -> None:
    print(msg, flush=True)


def _absolute(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _pinned_json(path: Path, sha256: str, what: str) -> dict:
    got = sc.sha256_file(path)
    if got != sha256:
        raise SystemExit(f"REFUSE: {what} {path} has sha256 {got}, not the published {sha256}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Run:
    """Where one lead's run, contract, picks and outputs are."""

    def __init__(self, args, lead: int):
        self.lead, self.cycle, self.is_baseline = int(lead), int(args.cycle), int(lead) == ls.BASELINE_LEAD
        self.manifest_path = args.baseline_manifest if self.is_baseline else args.manifest
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        index = ls.manifest_index(manifest, lead=lead, cycle=self.cycle)
        self.run_id = manifest["runs"][index]["run_id"]
        self.config_dir = _absolute(manifest["runs"][index]["config_dir"])
        contract = args.baseline_contract if self.is_baseline else ls.manifest_contract(manifest, index)
        self.spec = ls.lead_spec(_absolute(contract), cycle=self.cycle, project_root=PROJECT_ROOT, expect_lead=lead)
        self.population = population(self.spec.contract_path)
        self.out = args.out_root / f"cycle{self.cycle}" / f"lead{self.lead:02d}"
        self.picks = args.baseline_picks_root / f"cycle{self.cycle}" if self.is_baseline else self.out / "picks"
        self.table = args.baseline_table if self.is_baseline else table_path(args.out_root, lead)
        self.scores = self.out / "test_year"
        self.budget = args.budget_epochs


def population(contract_path) -> list[str]:
    return list(verify_rotation_population(load_rotation_contract(contract_path), PROJECT_ROOT))


def table_path(out_root: Path, lead: int) -> Path:
    return out_root / "eligibility" / f"lead{int(lead):02d}" / sc.ELIGIBILITY_TABLE_NAME


# ---------------------------------------------------------------------------- steps

def step_eligibility(args) -> None:
    if args.lead == ls.BASELINE_LEAD:
        raise SystemExit("REFUSE: the 6 h table is published already and is used as it is")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = [i for i, r in enumerate(manifest["runs"]) if int(r["lead_hours"]) == args.lead]
    if not rows:
        raise SystemExit(f"REFUSE: {args.manifest} has no {args.lead} h run")
    contract = _absolute(ls.manifest_contract(manifest, rows[0]))
    spec = ls.lead_spec(contract, cycle=int(manifest["runs"][rows[0]]["cycle"]), project_root=PROJECT_ROOT,
                        expect_lead=args.lead)
    got = ls.build_lead_eligibility(spec, data_dir=args.package_root, project_root=PROJECT_ROOT,
                                    out_dir=table_path(args.out_root, args.lead).parent)
    _say(f"eligibility table {args.lead} h: {got['csv']} sha256={got['csv_sha256']}")


def step_check_run(args) -> None:
    run = Run(args, args.lead)
    picked = ()
    if (run.picks / sc.PICKS_TEMPLATE.format(family="base")).is_file():
        picked = ls.base_picks(cycle=run.cycle, picks_dir=run.picks, project_root=PROJECT_ROOT,
                               budget_epochs=run.budget)["epochs"]
    rec = ls.check_finished_run(manifest_path=run.manifest_path, lead=run.lead, cycle=run.cycle,
                                population=run.population, project_root=PROJECT_ROOT, budget_epochs=run.budget,
                                picked_epochs=picked)
    for c in rec["checks"]:
        _say(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}")
    run.out.mkdir(parents=True, exist_ok=True)
    (run.out / "run_check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")  # latest check, not a score
    if not rec["passed"]:
        raise SystemExit(f"REFUSE: {run.run_id} failed the technical check; it must not be scored")
    _say(f"run check passed: {run.run_id}")


def _need_run_check(run: Run) -> None:
    path = run.out / "run_check.json"
    rec = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if rec.get("passed") is not True or rec.get("run_id") != run.run_id:
        raise SystemExit(f"REFUSE: no passed technical check of {run.run_id} in {path}; run check-run first")


def step_pick(args) -> None:
    run = Run(args, args.lead)
    if run.is_baseline:
        raise SystemExit("REFUSE: the 6 h picks exist already and are used as they are")
    _need_run_check(run)
    picked = ls.pick_epochs(run.spec, config_dir=run.config_dir, population=run.population, out_dir=run.picks,
                            eligibility_csv=run.table, project_root=PROJECT_ROOT, budget_epochs=run.budget)
    _say(f"picks {run.lead} h cycle {run.cycle}: " + ", ".join(f"{r} epoch {picked['picks'][r]['epoch']}"
                                                               for r in ls.RULES))


def step_evaluate(args) -> None:
    run = Run(args, args.lead)
    if run.is_baseline:
        raise SystemExit("REFUSE: the 6 h test-year predictions exist already")
    _need_run_check(run)
    kw = dict(config_dir=run.config_dir, picks_dir=run.picks, population=run.population, project_root=PROJECT_ROOT,
              budget_epochs=run.budget)
    if args.preflight:
        picked = ls.check_test_year_locks(run.spec, **kw)
        _say(f"preflight passed: {run.run_id}, epochs {picked['epochs']}; no test-year data opened")
        return
    done = ls.evaluate_test_year(run.spec, **kw)
    _say(f"test-year predictions ready: {run.run_id}, {len(done)} epoch(s)")


def step_score(args) -> None:
    run = Run(args, args.lead)
    if run.scores.exists():
        raise SystemExit(f"REFUSE: {run.scores} exists; a run is scored once")
    if not run.is_baseline:
        _need_run_check(run)
    staging = run.scores.with_name(run.scores.name + wa.STAGING_SUFFIX)
    if staging.exists():
        _say(f"unfinished attempt moved aside to {wa.set_aside_staging(staging)}")
    ls.score_test_year(run.spec, config_dir=run.config_dir, picks_dir=run.picks, population=run.population,
                       out_dir=staging, eligibility_csv=run.table, project_root=PROJECT_ROOT, budget_epochs=run.budget,
                       baseline_table_sha256=BASELINE_TABLE_SHA if run.is_baseline else None)
    os.rename(staging, run.scores)
    _say(f"scored {run.run_id} ({run.lead} h) -> {run.scores}")


def saved_evaluation(saved: dict, *, run_id: str, epoch: int) -> dict:
    hits = [v for v in saved["evaluations"].values() if v["run_id"] == run_id and int(v["epoch"]) == int(epoch)]
    if len(hits) != 1:
        raise SystemExit(f"REFUSE: the saved 6 h event scores hold {len(hits)} evaluations of {run_id} epoch {epoch}")
    return hits[0]


def same_statistics(new, saved) -> bool:
    """The same numbers: counts, names and empty values exactly, decimals up to
    computer rounding (KGE changes in its last digits with the processor type)."""
    if isinstance(new, dict) and isinstance(saved, dict):
        return new.keys() == saved.keys() and all(same_statistics(new[k], saved[k]) for k in saved)
    if isinstance(new, list) and isinstance(saved, list):
        return len(new) == len(saved) and all(map(same_statistics, new, saved))
    if type(new) is float and type(saved) is float:
        return new == saved or math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-12)
    return type(new) is type(saved) and new == saved


def step_compare(args) -> None:
    k, out = args.cycle, args.out_root / f"cycle{args.cycle}" / "comparison"
    if out.exists():
        raise SystemExit(f"REFUSE: {out} exists; a cycle is compared once")
    leads = sorted(set(args.leads))
    if ls.BASELINE_LEAD not in leads:
        raise SystemExit("REFUSE: the 6 h model must be among the leads")
    frozen = es.load_frozen(args.event_root / "frozen", args.frozen_manifest_sha256)
    events = es._frozen_cycle(frozen, k)
    saved_events = _pinned_json(args.event_root / f"cycle{k}" / f"cycle{k}_event_scores.json", args.saved_event_sha256
                                or SAVED_EVENT_SHA[k], "saved 6 h event scores")
    saved_hours = _pinned_json(args.baseline_scores_root / f"cycle{k}" / "scores" / "assessment_scores.json",
                               args.saved_assessment_sha256 or SAVED_ASSESSMENT_SHA[k], "saved 6 h hour scores")
    series, sources, summaries = {}, {}, {}
    for lead in leads:
        run = Run(args, lead)
        s = json.loads((run.scores / ls.SCORES_NAME).read_text(encoding="utf-8"))
        want = {"cycle": k, "lead_hours": lead, "contract_checksum_sha256": run.spec.contract_checksum,
                "run_id": run.run_id}
        bad = {x: s.get(x) for x, v in want.items() if s.get(x) != v}
        if bad:
            raise SystemExit(f"REFUSE: {run.scores} is not the {lead} h run of cycle {k}: {bad}")
        summaries[lead] = s
        for rule in ls.RULES:
            r = s["roles"][rule]
            got = ls.read_series(run.scores / r["series"]["file"], expected_sha256=r["series"]["sha256"])
            if (got["meta"]["lead_hours"], got["meta"]["rule"], got["meta"]["epoch"]) != (lead, rule, r["epoch"]):
                raise SystemExit(f"REFUSE: {run.scores / r['series']['file']} is another run's series")
            series[(lead, rule)] = got["basins"]
        sources[str(lead)] = {"run_id": s["run_id"], "epochs": {r: s["roles"][r]["epoch"] for r in ls.RULES},
                              "scores_sha256": sc.sha256_file(run.scores / ls.SCORES_NAME)}
    if len({s["package_root"] for s in summaries.values()}) != 1:
        raise SystemExit("REFUSE: the runs were trained on different data packages")
    _say(f"loaded {len(series)} prediction sets, leads {leads}")
    six = Run(args, ls.BASELINE_LEAD)
    ref = lc.reference_from_package(frozen_events=events, package_root=summaries[6]["package_root"], baseline_spec=six.spec,
                                    population=six.population, project_root=PROJECT_ROOT)
    _say(f"observations read from the package: {len(ref.basins)} basins")
    regression = {}
    for rule in ls.RULES:
        role, saved = summaries[6]["roles"][rule], saved_hours["roles"][f"base_{rule}"]
        if (saved["run_id"], saved["epoch"]) != (summaries[6]["run_id"], role["epoch"]):
            raise SystemExit(f"REFUSE: the saved 6 h {rule} pick is {saved['run_id']} epoch {saved['epoch']}")
        if not same_statistics(role["statistics"], saved["statistics"]):
            raise SystemExit(f"REFUSE: 6 h {rule} pick: the hour-based scores differ from the saved ones")
        regression[rule] = lc.check_baseline(
            series[(6, rule)], ref, saved_evaluation(saved_events, run_id=saved["run_id"], epoch=saved["epoch"]),
            saved["statistics"]["metrics"]["nse"]["median"])
        _say(f"6 h check, {rule} pick: every saved number reproduced ({regression[rule]['n_basins']} basins)")
    tables = lc.compare_cycle(series, ref)
    staging = out.with_name(out.name + wa.STAGING_SUFFIX)
    if staging.exists():
        _say(f"unfinished attempt moved aside to {wa.set_aside_staging(staging)}")
    lc.write_cycle(tables, staging, sources={
        "leads": sources, "frozen_manifest_sha256": frozen["manifest_sha256"], "six_hour_check": regression})
    os.rename(staging, out)
    _say(f"cycle {k} compared -> {out}")


def step_summary(args) -> None:
    from src.baseline import wy_rotation_lead_figures as lf
    cycles = sorted(set(args.cycles))
    out = args.out_root / ("summary_cycle" + "".join(str(c) for c in cycles))
    if out.exists():
        raise SystemExit(f"REFUSE: {out} exists; it is written once")
    summary = lc.summarise([lc.read_cycle(args.out_root / f"cycle{c}" / "comparison") for c in cycles])
    staging = out.with_name(out.name + wa.STAGING_SUFFIX)
    if staging.exists():
        _say(f"unfinished attempt moved aside to {wa.set_aside_staging(staging)}")
    staging.mkdir(parents=True)
    sc._write_new(staging / "lead_comparison.json", summary)
    (staging / "TABLE.md").write_text(lc.table_markdown(summary), encoding="utf-8")
    figures = lf.draw_all(summary, staging / "figures")
    os.rename(staging, out)
    _say(f"summary of cycle(s) {cycles}: {out} ({len(figures)} figures)")
    _say(summary["note"])


STEPS = {"eligibility": step_eligibility, "check-run": step_check_run, "pick": step_pick, "evaluate": step_evaluate,
         "score": step_score, "compare": step_compare, "summary": step_summary}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    for name in STEPS:
        q = sub.add_parser(name)
        for key, value in DEFAULTS.items():
            q.add_argument("--" + key.replace("_", "-"), type=Path, default=value)
        q.add_argument("--budget-epochs", type=int, default=sc.DEFAULT_BUDGET_EPOCHS)
        if name not in ("eligibility", "summary"):
            q.add_argument("--cycle", type=int, required=True, choices=range(1, 6))
        if name not in ("compare", "summary"):
            q.add_argument("--lead", type=int, required=True)
        if name == "eligibility":
            q.add_argument("--package-root", type=Path, required=True)
        if name == "evaluate":
            q.add_argument("--preflight", action="store_true", help="locks only; no test-year data is opened")
        if name == "compare":
            q.add_argument("--leads", type=int, nargs="+", default=list(DEFAULT_LEADS))
            q.add_argument("--frozen-manifest-sha256", default=FROZEN_MANIFEST_SHA)
            q.add_argument("--saved-event-sha256", help="only for tests; default: the published file of the cycle")
            q.add_argument("--saved-assessment-sha256", help="only for tests; default: the published file")
        if name == "summary":
            q.add_argument("--cycles", type=int, nargs="+", required=True, choices=range(1, 6))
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
