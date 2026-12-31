"""Scoring of one lead time of the water-year rotation (lead-time pilot, decision
log 2026-12-28 and 2026-12-29): eligibility table, technical check of a finished
run, epoch choice, test-year predictions and test-year scores.

Target and lead always come from the run's pinned split contract
(:func:`lead_spec`), never from the 6 h defaults of the older scorers, which are
reused unchanged with both passed explicitly: they are pinned by the freeze of
the 6 h event scores and by the one-time openings, so this module calls them and
does not edit them. It works for the 6 h run too, read-only, which is how the
saved 6 h numbers are reproduced.

One model per lead: only the base run is scored (no magnitude-weighted arm), so
the pick record is re-derived here from the base family alone
(:func:`base_picks`), with the checks of ``wy_rotation_assessment.picked_checkpoints``.

Only development water years and the development population are read. WY2026 and
the held-out basins cannot be reached: the contracts refuse them.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from . import nh_raw_space_evaluation as nre
from . import wy_rotation_assessment as wa
from . import wy_rotation_runs as rot
from . import wy_rotation_scoring as sc
from .nh_seed_evaluation import load_period_results, period_results_path
from .wy_rotation_lead_contracts import load_rotation_contract, verify_rotation_population
from .wy_rotation_lead_pilot import BASELINE_TARGET, lead_target

PERIOD = wa.PERIOD
BASELINE_LEAD = 6
RULES = ("flood", "nse")  # the flood pick is the main result, the NSE pick stands beside it
SCORES_NAME = "lead_assessment_scores.json"
SERIES_TEMPLATE = "admitted_series_{rule}.npz"
SERIES_SCHEMA = "flashnh_wy_rotation_lead_series_v1"
_LOSS_LINE = re.compile(r": Epoch (\d+) average loss: (.*)$")


class LeadScoringError(sc.WyRotationScoringError):
    """A lead-time scoring gate failed. Nothing is scored past it."""


@dataclass(frozen=True)
class LeadSpec:
    """What one contract fixes for one cycle."""
    lead_hours: int
    target: str
    cycle: int
    contract_path: Path
    contract_id: str
    contract_checksum: str


def lead_spec(contract_path, *, cycle: int, project_root=None, expect_lead: Optional[int] = None) -> LeadSpec:
    """Target and lead of a pinned contract. ``expect_lead`` is what the caller
    believes the lead to be; a different contract is refused."""
    load_rotation_contract(contract_path)
    sealing = nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: str(contract_path),
                                          nre.ROTATION_CYCLE_CONFIG_KEY: int(cycle)}, project_root=project_root)
    lead = int(sealing.lead_hours)
    if expect_lead is not None and lead != int(expect_lead):
        raise LeadScoringError(f"{contract_path} is a {lead} h contract, not {expect_lead} h")
    target = BASELINE_TARGET if lead == BASELINE_LEAD else lead_target(lead)
    return LeadSpec(lead, target, int(cycle), Path(contract_path), sealing.contract_id,
                    sealing.contract_checksum_sha256)


def _check_run_matches(spec: LeadSpec, inp: Mapping[str, Any], project_root) -> nre.RotationSealing:
    """The run was trained on this contract, cycle and target; returns its sealing."""
    what = inp["nh_run_dir"]
    if inp["cycle"] != spec.cycle:
        raise LeadScoringError(f"{what}: cycle {inp['cycle']}, not {spec.cycle}")
    if inp["arm"] != "base":
        raise LeadScoringError(f"{what}: arm {inp['arm']!r}; the lead comparison scores the plain NSE-loss run only")
    sealing = nre.read_run_rotation_sealing(what, project_root=project_root)
    got = None if sealing is None else (sealing.contract_id, sealing.contract_checksum_sha256, sealing.lead_hours)
    if got != (spec.contract_id, spec.contract_checksum, spec.lead_hours):
        raise LeadScoringError(f"{what}: run contract {got} is not the {spec.lead_hours} h contract {spec.contract_id}")
    targets = inp["config"].get("target_variables")
    if targets != [spec.target]:
        raise LeadScoringError(f"{what}: run target {targets}, the contract's is {spec.target}")
    return sealing


# ---------------------------------------------------------------------------- 1. eligibility table

def build_lead_eligibility(spec: LeadSpec, *, data_dir, out_dir, project_root) -> dict[str, Any]:
    """The score-blind eligibility table of this lead (observations only; all
    five development years), written once. The 6 h table counts the hours
    admitted at 6 h and must not be used for another lead."""
    basins = verify_rotation_population(load_rotation_contract(spec.contract_path), project_root)
    table = sc.build_eligibility_table(split_contract=spec.contract_path, data_dir=data_dir, basins=basins,
                                       project_root=project_root, target=spec.target)
    if table["contract_checksum_sha256"] != spec.contract_checksum:
        raise LeadScoringError("the eligibility table was built with another contract")
    written = sc.write_eligibility_table(table, out_dir, provenance={
        "split_contract": str(spec.contract_path), "contract_id": spec.contract_id, "lead_hours": spec.lead_hours,
        "contract_checksum_sha256": spec.contract_checksum, "data_dir": str(data_dir), "target": spec.target,
        "n_basins": len(basins)})
    lead_file = {"lead_hours": spec.lead_hours, "target": spec.target, "contract_id": spec.contract_id,
                 "contract_checksum_sha256": spec.contract_checksum, "csv_sha256": sc.sha256_file(written["csv"])}
    sc._write_new(Path(out_dir) / "lead.json", lead_file)
    return {**written, **lead_file, "per_year": table["per_year"]}


def check_table_lead(eligibility_csv, spec: LeadSpec, *, baseline_sha256: Optional[str] = None) -> str:
    """Refuse a table of another lead. The published 6 h table predates the
    ``lead.json`` stamp and is accepted by its sha256 only."""
    csv, stamp = Path(eligibility_csv), Path(eligibility_csv).parent / "lead.json"
    sha = sc.sha256_file(csv)
    if stamp.is_file():
        rec = sc._read_json(stamp, "eligibility table lead stamp")
        want = {"lead_hours": spec.lead_hours, "target": spec.target,
                "contract_checksum_sha256": spec.contract_checksum, "csv_sha256": sha}
        bad = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
        if bad:
            raise LeadScoringError(f"{csv}: not this lead's eligibility table: {bad}")
    elif spec.lead_hours != BASELINE_LEAD or baseline_sha256 is None or sha != baseline_sha256:
        raise LeadScoringError(f"{csv}: no lead.json beside it, and it is not the published 6 h table")
    return sha


# ---------------------------------------------------------------------------- 2. technical check of a finished run

def training_losses(output_log) -> dict[int, dict[str, float]]:
    """Training losses per epoch from NH's ``output.log`` (training only; the
    log of a score-blind run holds no validation loss)."""
    out: dict[int, dict[str, float]] = {}
    for line in Path(output_log).read_text(encoding="utf-8", errors="replace").splitlines():
        m = _LOSS_LINE.search(line)
        if m:
            parts = (p.rsplit(":", 1) for p in m.group(2).split(", ") if ":" in p)
            out[int(m.group(1))] = {k.strip(): float(v) for k, v in parts}
    return out


def check_finished_run(*, manifest_path, lead: int, cycle: int, population: Sequence[str], project_root=None,
                       budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS,
                       verify_row: Callable = rot.verify_campaign_row,
                       picked_epochs: Sequence[int] = ()) -> dict[str, Any]:
    """Technical check of one run; opens no score and computes none. Every
    check is run and listed, so one report shows everything that is wrong.
    ``picked_epochs``: the epochs chosen already (none before the choice); only
    these may have test-year results."""
    checks: list[dict[str, Any]] = []

    def check(name: str, fn: Callable[[], Any]) -> Any:
        try:
            detail = fn()
            checks.append({"check": name, "ok": True, "detail": detail if isinstance(detail, (str, int)) else None})
            return detail
        except Exception as exc:  # noqa: BLE001  every problem is reported, none stops the list
            checks.append({"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"})
            return None

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    index = manifest_index(manifest, lead=lead, cycle=cycle)
    verified = check("launch files unchanged (config, contract, basin list)", lambda: verify_row(manifest, index))
    config_dir = Path(manifest["runs"][index]["config_dir"])
    contract_path = manifest_contract(manifest, index)
    spec = check("contract is the pinned one of this lead",
                 lambda: lead_spec(contract_path, cycle=cycle, project_root=project_root, expect_lead=lead))
    inp = check("run finished, not a trial, full epoch budget, score-blind check passed",
                lambda: sc._load_run_inputs(config_dir, population, budget_epochs))
    if inp is not None:
        run_dir, epochs = Path(inp["nh_run_dir"]), inp["epochs"]
        if spec is not None:
            check("run contract, cycle, lead and target", lambda: _check_run_matches(spec, inp, project_root) and spec.target)

        def settings():
            launched, ran = verified["config"], inp["config"]
            skip = {"run_dir", "train_dir", "img_log_dir"}  # NH rewrites these when a run starts
            wrong = {k: (ran.get(k), v) for k, v in launched.items() if k not in skip and _plain(ran.get(k)) != _plain(v)}
            if wrong:
                raise LeadScoringError(f"settings differ from the launched config: {wrong}")
            return f"{len(launched)} settings compared"

        def weights():
            absent = [e for e in epochs if not (run_dir / f"model_epoch{e:03d}.pt").is_file()]
            if absent:
                raise LeadScoringError(f"no saved model for epoch(s) {absent}")
            return len(epochs)

        def predictions():
            bad = {e: p for e in epochs if (p := rot.results_pickle_problem(rot.results_pickle_path(run_dir, e)))}
            if bad:
                raise LeadScoringError(f"checkpoint-year predictions unreadable: {bad}")
            return len(epochs)

        def losses():
            got = training_losses(run_dir / "output.log")
            bad = [e for e in epochs if not got.get(e) or not all(math.isfinite(v) for v in got[e].values())]
            if bad:
                raise LeadScoringError(f"no finite training loss for epoch(s) {bad}")
            return len(epochs)

        if verified is not None:
            check("run used the launched settings", settings)
        check("saved model for every epoch", weights)
        check("checkpoint-year predictions for every epoch", predictions)
        check("finite training loss in every epoch", losses)
        def test_year():
            there = sorted(wa._existing_test_epochs(run_dir))
            if not set(there) <= set(picked_epochs):
                raise LeadScoringError(f"test-year results of epoch(s) {there}; picked so far: {sorted(picked_epochs)}")
            return f"{len(there)} epoch(s) evaluated"

        check("no test-year results of an epoch that was not picked", test_year)
    return {"schema": "flashnh_wy_rotation_lead_run_check_v1", "cycle": int(cycle), "lead_hours": int(lead),
            "run_id": manifest["runs"][index]["run_id"], "passed": all(c["ok"] for c in checks), "checks": checks}


def _plain(v):
    """Config values as NH writes them back: paths as text, single items as lists."""
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, bool) or v is None:
        return v
    return float(v) if isinstance(v, (int, float)) else str(v)


def manifest_index(manifest: Mapping[str, Any], *, lead: int, cycle: int) -> int:
    """Row of this cycle and lead (the 6 h campaign manifest has no lead field)."""
    hits = [i for i, r in enumerate(manifest["runs"])
            if int(r["cycle"]) == int(cycle) and int(r.get("lead_hours", BASELINE_LEAD)) == int(lead)]
    if len(hits) != 1:
        raise LeadScoringError(f"campaign manifest has {len(hits)} run(s) for cycle {cycle}, lead {lead} h")
    return hits[0]


def manifest_contract(manifest: Mapping[str, Any], index: int) -> Path:
    ref = manifest["runs"][index].get("split_contract") or manifest.get("split_contract")
    return Path(ref["path"])


# ---------------------------------------------------------------------------- 3. epoch choice on the checkpoint year

def pick_epochs(spec: LeadSpec, *, config_dir, population, out_dir, eligibility_csv, project_root=None,
                budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS) -> dict[str, Any]:
    """Score every epoch on the checkpoint year and record the flood and NSE
    picks, with the unchanged rules of the 6 h baseline."""
    check_table_lead(eligibility_csv, spec)
    inp = sc._load_run_inputs(Path(config_dir), population, budget_epochs)
    _check_run_matches(spec, inp, project_root)
    scores = Path(out_dir) / inp["receipt"]["run_id"] / sc.RUN_SCORES_NAME
    if not scores.is_file():
        sc.score_run_checkpoint_year(config_dir=config_dir, population=population, cycle_output_dir=out_dir,
                                     project_root=project_root, target_variable=spec.target,
                                     lead_hours=spec.lead_hours, budget_epochs=budget_epochs,
                                     eligibility_csv=eligibility_csv)
    if not (Path(out_dir) / sc.PICKS_TEMPLATE.format(family="base")).is_file():
        sc.make_arm_picks(cycle=spec.cycle, run_scores_paths=[scores], cycle_output_dir=out_dir,
                          project_root=project_root, budget_epochs=budget_epochs)
    return base_picks(cycle=spec.cycle, picks_dir=out_dir, project_root=project_root, budget_epochs=budget_epochs)


def base_picks(*, cycle: int, picks_dir, project_root=None,
               budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS) -> dict[str, Any]:
    """The recorded base picks, re-derived from the cited score file and
    refused if stale: the base half of ``picked_checkpoints``, which needs both
    model families."""
    d = Path(picks_dir)
    path = d / sc.PICKS_TEMPLATE.format(family="base")
    rec = sc._read_json(path, "pick record")
    want = {"cycle": int(cycle), "family": "base", "spec_sha256": sc.verify_spec_sha256(project_root),
            "budget_epochs": budget_epochs, "facts_sha256": sc.sha256_file(d / sc.FACTS_NAME),
            "round_e_reconciliation_sha256": sc._cycle_reconciliation_sha(d, "lead scoring")}
    bad = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
    if bad:
        raise LeadScoringError(f"{path}: stale or foreign pick record: {bad}")
    if len(rec["runs"]) != 1:
        raise LeadScoringError(f"{path}: {len(rec['runs'])} base runs; one model per lead is expected")
    ref = rec["runs"][0]
    if sc.sha256_file(d / ref["scores_file"]) != ref["scores_sha256"]:
        raise LeadScoringError(f"{path}: the score file it cites has changed")
    scores = sc.load_run_scores(d / ref["scores_file"])
    sc._check_round_e(scores, want["round_e_reconciliation_sha256"], "lead scoring")
    if scores.get("facts_sha256") != want["facts_sha256"] or float(scores["lambda"]) != 0.0:
        raise LeadScoringError(f"{path}: the score file has other flood facts or is not the base run")
    picks = {}
    for rule in RULES:
        p = sc.pick_checkpoint(sc.pick_candidates(rule, [scores]), rule=rule, budget_epochs=budget_epochs)
        p["run_id"] = scores["run_id"]
        if wa._roundtrip(p) != rec["picks"][rule]:
            raise LeadScoringError(f"{path}: the re-derived {rule} pick (epoch {p['epoch']}) differs from the record")
        picks[rule] = wa._roundtrip(p)
    return {"cycle": int(cycle), "run_id": scores["run_id"], "picks": picks,
            "epochs": sorted({int(p["epoch"]) for p in picks.values()}), "pick_record_sha256": sc.sha256_file(path)}


# ---------------------------------------------------------------------------- 4-5. test year

def _test_year_gate(spec: LeadSpec, *, config_dir, picks_dir, population, project_root, budget_epochs):
    """Locks before the test year is predicted or read: the run is this lead's,
    its checkpoint scores are unlocked, its picks re-derive, and its test
    period is the contract's development year."""
    inp = sc._load_run_inputs(Path(config_dir), population, budget_epochs)
    sealing = _check_run_matches(spec, inp, project_root)
    picked = base_picks(cycle=spec.cycle, picks_dir=picks_dir, project_root=project_root, budget_epochs=budget_epochs)
    run_id = inp["receipt"]["run_id"]
    if picked["run_id"] != run_id:
        raise LeadScoringError(f"the picks belong to {picked['run_id']}, not {run_id}")
    unlock = sc.unlock_stage_b(config_dir=config_dir, run_scores_path=Path(picks_dir) / run_id / sc.RUN_SCORES_NAME,
                               project_root=project_root, budget_epochs=budget_epochs)
    sc.reverify_unlock(unlock)
    info = wa.check_assessment_sealing(sealing, cycle=spec.cycle, project_root=project_root)
    wa._check_run_config_for_test(inp["config"], sealing, f"{inp['nh_run_dir']} config")
    return inp, sealing, picked, info


def check_test_year_locks(spec: LeadSpec, *, config_dir, picks_dir, population, project_root=None,
                          budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS) -> dict[str, Any]:
    """Every lock before the test year is predicted, without opening any
    test-year data. Returns the picks."""
    return _test_year_gate(spec, config_dir=config_dir, picks_dir=picks_dir, population=population,
                           project_root=project_root, budget_epochs=budget_epochs)[2]


def evaluate_test_year(spec: LeadSpec, *, config_dir, picks_dir, population, project_root=None,
                       budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS, tester_factory=None) -> list[dict[str, Any]]:
    """NH predictions of the test year for the picked epochs only (needs a GPU
    in practice). Existing readable predictions are kept."""
    inp, sealing, picked, _ = _test_year_gate(spec, config_dir=config_dir, picks_dir=picks_dir, population=population,
                                              project_root=project_root, budget_epochs=budget_epochs)
    return wa.evaluate_assessment_epochs(inp["nh_run_dir"], picked["epochs"], picked_epochs=picked["epochs"],
                                         sealing=sealing, cycle=spec.cycle, project_root=project_root,
                                         tester_factory=tester_factory)


def score_test_year(spec: LeadSpec, *, config_dir, picks_dir, population, out_dir, eligibility_csv,
                    project_root=None, budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS, missing_counter=None,
                    baseline_table_sha256: Optional[str] = None) -> dict[str, Any]:
    """Hour-based scores of the two picks on the test year at this lead's own
    admitted hours, with every gate of the 6 h assessment (steps and refusals
    of ``wy_rotation_assessment._score_cycle_into``), and the admitted
    observations and predictions the comparison reads. Written once."""
    out = Path(out_dir)
    if (out / SCORES_NAME).exists():
        raise LeadScoringError(f"{out / SCORES_NAME} exists; a scored run is not scored again")
    table_sha = check_table_lead(eligibility_csv, spec, baseline_sha256=baseline_table_sha256)
    inp, sealing, picked, sealing_info = _test_year_gate(
        spec, config_dir=config_dir, picks_dir=picks_dir, population=population, project_root=project_root,
        budget_epochs=budget_epochs)
    cfg, run_dir, package_root = inp["config"], inp["nh_run_dir"], inp["package_root"]
    seq_length = cfg.get("seq_length")
    if package_root is None or isinstance(seq_length, bool) or not isinstance(seq_length, int):
        raise LeadScoringError(f"{run_dir}: config has no data_dir or no integer seq_length")
    if isinstance(cfg.get("predict_last_n"), bool) or cfg.get("predict_last_n") != 1:
        raise LeadScoringError(f"{run_dir}: predict_last_n is not 1")
    rule = sc.require_history_valid_table(eligibility_csv, seq_length=seq_length, what=str(run_dir))
    gaps = Path(package_root) / sc.GAP_TIMESTAMPS_RELATIVE
    if not gaps.is_file() or rule["gap_timestamps_sha256"] != sc.sha256_file(gaps):
        raise LeadScoringError(f"{gaps} is missing or differs from the eligibility table's gap file")
    stray = [e for e in wa._existing_test_epochs(run_dir) if e not in picked["epochs"]]
    if stray:
        raise LeadScoringError(f"{run_dir / PERIOD}: holds un-picked epoch(s) {stray}")

    ckpt_facts = sc._read_json(Path(picks_dir) / sc.FACTS_NAME, "checkpoint flood facts")
    epoch_order = list(dict.fromkeys(int(picked["picks"][r]["epoch"]) for r in ("nse", "flood")))
    # G1: basins without predictions must have no admissible target, or none with a possible forecast
    keys = set(load_period_results(run_dir, PERIOD, epoch_order[0]))
    if not keys <= set(population):
        raise LeadScoringError("G1: test-year results hold basins outside the development population")
    absent = sorted(set(population) - keys)
    counter = missing_counter or wa.count_admissible_assessment_targets
    counts = counter(run_dir, absent, sealing=sealing, target=spec.target, project_root=project_root) if absent else {}
    # Second count, from the inputs: at how many of those targets a forecast was possible (0 for a basin without targets).
    possible = rot.forecast_possible_counts(absent, counts, lambda basins: rot.count_forecast_possible_targets(
        run_dir, basins, sealing=sealing, target=spec.target, project_root=project_root, period=PERIOD))
    unexplained = sorted(b for b in absent if not rot.missing_basin_explained(counts.get(b), possible.get(b)))
    if unexplained:
        raise LeadScoringError(f"G1: basin(s) without predictions but with admissible targets: {unexplained[:10]}")
    expected = [b for b in population if b not in set(absent)]

    awy = wa.assessment_wy(spec.cycle)
    facts_record = facts_by_basin = None
    evaluated: dict[int, dict[str, Any]] = {}
    out.mkdir(parents=True, exist_ok=True)
    for epoch in epoch_order:
        pkl = period_results_path(run_dir, PERIOD, epoch)
        before = sc.sha256_file(pkl)
        got = sc.sealed_period_series(run_dir=run_dir, period=PERIOD, epoch=epoch, package_root=package_root,
                                      basin_ids=expected, target_variable=spec.target, lead_hours=spec.lead_hours)
        series = got["series"]
        if set(got["results_keys"]) != set(expected):
            raise LeadScoringError(f"G1 epoch {epoch}: result basins differ from the population minus the absent ones")
        area_excluded = sorted(e["basin_id"] for e in got["sealed"]["area_derivation_excluded"])
        if set(series) | set(area_excluded) != set(expected) or area_excluded != list(ckpt_facts["area_excluded"]):
            raise LeadScoringError(f"G3 epoch {epoch}: area exclusions {area_excluded} differ from the checkpoint year's")
        nonfinite = sorted(b for b, s in series.items() if s.n_sim_nonfinite_at_admitted)
        if nonfinite:
            raise LeadScoringError(f"G2 epoch {epoch}: non-finite predictions in {len(nonfinite)} basin(s)")
        if facts_record is None:
            not_scored = {b: sc.NOT_SCORED_MISSING for b in absent}
            not_scored.update({b: sc.NOT_SCORED_AREA for b in area_excluded})
            facts_by_basin, body = sc.build_flood_facts(series, population=population, not_scored=not_scored,
                                                        lead_hours=spec.lead_hours)
            facts_record = {"schema": "flashnh_wy_rotation_assessment_flood_facts", "schema_version": 1,
                            "scorer_version": sc.SCORER_VERSION, "spec_sha256": sc.verify_spec_sha256(project_root),
                            "cycle": spec.cycle, "period": PERIOD, "water_year": awy, "lead_hours": spec.lead_hours,
                            "source_run_id": picked["run_id"], "source_epoch": epoch, "source_results_sha256": before,
                            "missing_explained": absent, "missing_admissible_target_counts": counts,
                            "missing_forecast_possible_target_counts": possible,
                            "area_excluded": area_excluded, **body}
            sc._write_new(out / wa.ASSESS_FACTS_NAME, facts_record)
        sc.check_series_against_facts(series, facts_record, what=f"epoch {epoch} (test year, {spec.lead_hours} h)")
        rows = []
        for b in sorted(series):
            row = sc.score_basin(series[b], facts_by_basin.get(b), eligible=facts_record["basins"][b]["eligible"],
                                 trial_id=f"{picked['run_id']}/assessment/epoch{epoch:03d}")
            row.update(obs_var_mm_h=wa._obs_variance_mm_h(series[b]), water_year=awy, cycle=spec.cycle)
            rows.append(row)
        if sc.sha256_file(pkl) != before:
            raise LeadScoringError(f"{pkl} changed while it was scored")
        for r in RULES:
            if int(picked["picks"][r]["epoch"]) == epoch:
                write_series(out / SERIES_TEMPLATE.format(rule=r), series, spec=spec, epoch=epoch, rule=r)
        evaluated[epoch] = {"rows": rows, "results_sha256": before}

    rec = sc.reconcile_eligibility(cycle_output_dir=out, eligibility_csv=eligibility_csv, project_root=project_root,
                                   facts_name=wa.ASSESS_FACTS_NAME, output_name=wa.ASSESS_RECON_NAME,
                                   water_year_role="assessment")
    published = rec["published_round_e"]
    if not published["facts_agree"] or published.get("basins_agree") is not True:
        raise LeadScoringError(f"the {spec.lead_hours} h eligibility table and the test-year facts disagree; see "
                               f"{out / wa.ASSESS_RECON_NAME}. No score file is written")
    files = {}
    for epoch, ev in evaluated.items():
        name = f"per_basin_epoch{epoch:03d}.json"
        files[epoch] = {"file": name, "results_sha256": ev["results_sha256"],
                        "sha256": sc._write_new(out / name, {"run_id": picked["run_id"], "epoch": epoch,
                                                             "period": PERIOD, "water_year": awy, "rows": ev["rows"]})}
    summary = {
        "schema": "flashnh_wy_rotation_lead_assessment_v1", "cycle": spec.cycle, "water_year": awy,
        "lead_hours": spec.lead_hours, "target": spec.target, "contract_id": spec.contract_id,
        "contract_checksum_sha256": spec.contract_checksum, "sealing": sealing_info, "run_id": picked["run_id"],
        "nh_run_dir": str(run_dir), "picks": picked["picks"], "pick_record_sha256": picked["pick_record_sha256"],
        "receipt_sha256": inp["receipt_sha256"], "eligibility_csv_sha256": table_sha, "package_root": str(package_root),
        "population_sha256": wa.population_sha256(population), "missing_explained": absent,
        "facts_sha256": sc.sha256_file(out / wa.ASSESS_FACTS_NAME),
        "roles": {r: {"epoch": int(picked["picks"][r]["epoch"]),
                      "per_basin": files[int(picked["picks"][r]["epoch"])],
                      "series": {"file": SERIES_TEMPLATE.format(rule=r),
                                 "sha256": sc.sha256_file(out / SERIES_TEMPLATE.format(rule=r))},
                      "statistics": wa.role_statistics(evaluated[int(picked["picks"][r]["epoch"])]["rows"])}
                  for r in RULES}}
    sc._write_new(out / SCORES_NAME, summary)
    return summary


# ---------------------------------------------------------------------------- series files

def write_series(path, series: Mapping[str, sc.SealedBasinSeries], *, spec: LeadSpec, epoch: int, rule: str) -> None:
    """All admitted hours of all basins in one compressed file: concatenated
    issue times (hours since 1970), observations and predictions (m3/s, double)."""
    basins = sorted(series)
    sizes = np.array([series[b].dates.size for b in basins], dtype=np.int64)
    meta = {"schema": SERIES_SCHEMA, "lead_hours": spec.lead_hours, "target": spec.target, "cycle": spec.cycle,
            "contract_checksum_sha256": spec.contract_checksum, "epoch": int(epoch), "rule": rule}

    def cat(f, dtype):
        return np.concatenate([np.asarray(f(series[b]), dtype=dtype) for b in basins]) if basins else np.empty(0, dtype)

    with open(path, "xb") as fh:
        np.savez_compressed(
            fh, meta=np.array(json.dumps(meta, sort_keys=True)), basins=np.array(basins), sizes=sizes,
            area_km2=np.array([series[b].area_km2 for b in basins], dtype=np.float64),
            issue_h=cat(lambda s: s.dates.astype("datetime64[h]").astype(np.int64), np.int64),
            obs_m3s=cat(lambda s: s.obs_m3s, np.float64), sim_m3s=cat(lambda s: s.sim_m3s, np.float64))


def read_series(path, *, expected_sha256: Optional[str] = None) -> dict[str, Any]:
    """``{"meta", "basins": {basin: (area, issue dates, obs, sim)}}`` of a series file."""
    if expected_sha256 is not None and sc.sha256_file(path) != expected_sha256:
        raise LeadScoringError(f"{path} is not the file its score summary cites")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("schema") != SERIES_SCHEMA:
            raise LeadScoringError(f"{path}: not a lead series file")
        ends = np.cumsum(z["sizes"])
        dates, obs, sim, areas = z["issue_h"].astype("datetime64[h]"), z["obs_m3s"], z["sim_m3s"], z["area_km2"]
        out = {}
        for k, b in enumerate(z["basins"]):
            s = slice(int(ends[k] - z["sizes"][k]), int(ends[k]))
            out[str(b)] = (float(areas[k]), dates[s].astype("datetime64[ns]"), obs[s], sim[s])
    return {"meta": meta, "basins": out}
