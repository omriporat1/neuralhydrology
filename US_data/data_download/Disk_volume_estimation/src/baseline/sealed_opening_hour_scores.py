"""Hour-based scores of one evaluation slot of a sealed-scope opening, per cycle.

Step 2 of the opening (step-runner design, ``.scratch_local/step_runner_20261208``):
after NH has written the ``test``-period predictions of every listed epoch of
one cycle's runs inside the claimed staging folder, score them on the slot's
year with the stage-C hour-based procedure, and write the files
``wy_rotation_assessment.compare_assessment`` reads.

What this module adds to the frozen stage-C code, and what it reuses:

* reused unchanged: the sealed hour reader (``wy_rotation_scoring.sealed_period_series``,
  which refuses a run folder outside a claimed, not finalised opening), the
  flood facts (``build_flood_facts``, ``check_series_against_facts``,
  ``rebuild_facts``), the per-basin metrics (``score_basin``), the observed
  variance and the role statistics of ``wy_rotation_assessment``, its
  explained-missing count, and NH's history rule (``history_valid_mask``);
* new, as thin wrappers (decision draft D9): the obs-only eligibility row of
  one basin on the slot's year, and its reconciliation with the flood facts.
  The stage-C versions are fixed to the checkpoint year and to the CSV
  eligibility table, and both files are frozen by the event-score session, so
  they are not edited. The wrappers apply the same rules (finite target AND
  history-valid hour; D5(b) flood facts; ``basins_agree``) to the test period
  of the opening, whose observation bound is the opening's own.

Gates (as stage C): G1 every basin missing from the results has no admissible
finite target; G2 no non-finite prediction at an admitted hour; G3 the same
area-exclusion list for every evaluation of the cycle (here the first
evaluation's list: there is no checkpoint-year facts file of the opening); G4
every evaluation's admitted hours identical to the facts. The eligibility table
is reconciled with the facts and must agree basin by basin before any score
file is written.

Writes into ``<slot>/scores/c<cycle>.staging`` and renames it to
``<slot>/scores/c<cycle>`` only when complete; a final folder is never
replaced. Reads observations only through the sealed readers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import yaml

from . import nh_raw_space_evaluation as nre
from . import sealed_scope_opening as sealed
from . import sealed_slot_layout as w
from . import wy_rotation_assessment as wa
from . import wy_rotation_runs as rot
from . import wy_rotation_scoring as sc
from .nh_seed_evaluation import load_period_results, period_results_path

HOUR_SCORES_VERSION = "sealed_opening_hour_scores_v001"
PERIOD = w.OPENING_NH_PERIOD  # NH "test" = the slot's year
SCORES_DIR = "scores"
COMPARISON_DIR = "comparison"
ELIGIBILITY_NAME = "opening_eligibility.json"
FACTS_NAME = "opening_flood_facts.json"
RECON_NAME = "opening_eligibility_reconciliation.json"
SUMMARY_TEMPLATE = "opening_hour_scores_c{cycle}.json"
PER_BASIN_TEMPLATE = "{run_folder}/per_basin_epoch{epoch:03d}.json"
VARIANCE_SIDECAR_NAME = "s_variance_cutoff.json"


class SealedOpeningHourScoresError(RuntimeError):
    """A refused hour-based scoring step of a sealed opening."""


# ----------------------------------------------------------------------------- slot facts

def slot_water_year(slot: str, cycle: int) -> int:
    """The water year a slot scores for one cycle's models: WY2026 for the
    WY2026 slots, the cycle's assessment year for the held-out rotation-year slot."""
    if slot not in w.EVALUATION_SLOTS:
        raise SealedOpeningHourScoresError(f"unknown evaluation slot {slot!r}")
    if w.EVALUATION_SLOTS[slot]["period"] == "wy2026":
        return int(w.WY2026)
    return int(wa.assessment_wy(int(cycle)))


def cycle_roles(manifest: Mapping, cycle: int) -> dict[str, dict[str, Any]]:
    """{role: {run_id, epoch, lambda, family, evaluation_id}} of one cycle in
    the checkpoint manifest. Every role of the stage-C comparison must be there
    exactly once."""
    roles: dict[str, dict[str, Any]] = {}
    for ev in manifest["evaluations"]:
        if int(ev["cycle"]) != int(cycle):
            continue
        for role in ev["roles"]:
            if role in roles:
                raise SealedOpeningHourScoresError(f"cycle {cycle}: role {role} listed twice in the manifest")
            roles[role] = {"run_id": ev["run_id"], "epoch": int(ev["epoch"]), "lambda": float(ev["lambda"]),
                           "family": ev["family"], "evaluation_id": ev["evaluation_id"]}
    needed = set(wa.BASE_ROLES) | {wa.lambda_role(lam, rule) for lam in sc.LAMBDA_GRID for rule in sc.PICK_RULES}
    if set(roles) != needed:
        raise SealedOpeningHourScoresError(f"cycle {cycle}: manifest roles {sorted(roles)} are not the "
                                           f"comparison's {sorted(needed)}")
    return roles


def evaluation_order(roles: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, int]]:
    """Stage C's order: the base roles first (the first writes the facts), then the others sorted; one
    entry per (run_id, epoch)."""
    order: list[tuple[str, int]] = []
    for role in (*wa.BASE_ROLES, *sorted(r for r in roles if r not in wa.BASE_ROLES)):
        key = (roles[role]["run_id"], int(roles[role]["epoch"]))
        if key not in order:
            order.append(key)
    return order


def sealing_identity(sealing: nre.RotationSealing) -> dict[str, Any]:
    """What must be equal across the runs of one cycle and slot."""
    if sealing is None or sealing.opening is None:
        raise SealedOpeningHourScoresError("the run is not in the opening mode")
    return {"contract_id": sealing.contract_id, "contract_checksum_sha256": sealing.contract_checksum_sha256,
            "cycle": int(sealing.cycle), "lead_hours": int(sealing.lead_hours),
            "test_nh_dates": {k: sealing.nh_dates[k] for k in ("test_start_date", "test_end_date")},
            "opening": json.loads(json.dumps(sealing.opening, sort_keys=True, default=str))}


# ----------------------------------------------------------------------------- eligibility (D9)

def opening_eligibility_row(staid: str, package_path, *, sealing: nre.RotationSealing,
                            history: "sc.HistoryValidMask", target: str = sc.TARGET) -> dict[str, Any]:
    """One basin's eligibility on the slot's year, from observations and gap
    timestamps only: ``wy_rotation_scoring.basin_year_eligibility``'s rules on
    the opening's ``test`` period (its readable windows and its observation
    bound, ``sealing.upper_bound_for("test")``)."""
    import pandas as pd

    row: dict[str, Any] = {"STAID": staid, "n_admitted": 0, "q98_threshold": None, "n_flood": 0}
    if package_path is None:
        return {**row, "eligible": False, "flood_eligible": False, "reasons": [sc.NOT_SCORED_NO_SERIES]}
    dates, values = rot.read_admissible_period_targets(package_path, sealing=sealing, target=target, period=PERIOD)
    finite = np.isfinite(values)
    if not finite.any():
        return {**row, "eligible": False, "flood_eligible": False, "reasons": [sc.NOT_SCORED_MISSING]}
    admitted = finite & history.at(dates)
    if not admitted.any():
        return {**row, "eligible": False, "flood_eligible": False, "reasons": [sc.NOT_SCORED_NO_HISTORY_VALID]}
    obs_times = dates[admitted] + np.timedelta64(int(sealing.lead_hours), "h")
    inside = np.zeros(obs_times.shape, dtype=bool)
    for window in sealing.readable_windows(PERIOD):
        lo, hi = np.datetime64(pd.Timestamp(window.first), "ns"), np.datetime64(pd.Timestamp(window.last), "ns")
        inside |= (obs_times >= lo) & (obs_times <= hi)
    cap = np.datetime64(pd.Timestamp(sealing.upper_bound_for(PERIOD)), "ns")
    if not inside.all() or (obs_times > cap).any():
        raise SealedOpeningHourScoresError(f"basin {staid}: an admitted observation lies outside the slot's year")
    _, flood = sc.basin_flood_facts(staid, dates[admitted], values[admitted], lead_hours=int(sealing.lead_hours))
    return {**row, "n_admitted": int(admitted.sum()), "q98_threshold": flood["q98_threshold"],
            "n_flood": flood["n_flood"], "eligible": True, "flood_eligible": bool(flood["eligible"]),
            "reasons": list(flood["reasons"])}


def opening_eligibility_rows(*, basins: Sequence[str], data_dir, sealing: nre.RotationSealing, seq_length: int,
                             target: str = sc.TARGET) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Eligibility rows of every basin of the population and the rule record
    (gap file sha256, seq_length, the history mask's facts)."""
    gaps, gaps_sha = sc.load_package_gap_timestamps(data_dir)
    history = sc.history_valid_mask(sealing, gaps, seq_length=int(seq_length), period=PERIOD)
    rows = [opening_eligibility_row(b, rot.package_series_path(data_dir, b), sealing=sealing, history=history,
                                    target=target) for b in sorted(map(str, basins))]
    rule = {"admitted_hours": "finite target AND history-valid issue hour (NH's rule)",
            "seq_length": int(seq_length), "gap_timestamps_sha256": gaps_sha, "history_mask": history.info}
    return rows, rule


def reconcile_opening_eligibility(rows: Sequence[Mapping[str, Any]], facts: Mapping[str, Any]) -> dict[str, Any]:
    """``wy_rotation_scoring.reconcile_eligibility``'s ``published_round_e``
    and ``basins_agree`` on the opening's eligibility rows and flood facts
    (same definitions; the only allowed table-only flood basins are the facts'
    own area exclusions)."""
    table = {r["STAID"]: r for r in rows}
    if len(table) != len(rows):
        raise SealedOpeningHourScoresError("duplicate basins in the eligibility rows")
    population = set(facts["basins"])
    missing, area = set(facts["missing_explained"]), set(facts["area_excluded"])
    scored = population - missing - area
    flood = set(facts["eligible_basins"])
    t_eligible = {b for b, r in table.items() if r["eligible"]}
    t_flood = {b for b, r in table.items() if r["flood_eligible"]}
    eligible_not_scored = t_eligible - scored
    mismatches = []
    for b in sorted(scored):
        t = table.get(b, {})
        f = facts["basins"].get(b, {})
        if (t.get("n_admitted"), t.get("n_flood")) != (f.get("n_admitted"), f.get("n_flood")):
            mismatches.append({"STAID": b, "table_n_admitted": t.get("n_admitted"),
                               "facts_n_admitted": f.get("n_admitted"), "table_n_flood": t.get("n_flood"),
                               "facts_n_flood": f.get("n_flood")})
    record = {
        "basins_only_in_table": sorted(set(table) - population),
        "basins_only_in_facts": sorted(population - set(table)),
        "table_eligible_not_scored": {"area_excluded": sorted(eligible_not_scored & area),
                                      "other": sorted(eligible_not_scored - area)},
        "scored_not_table_eligible": sorted(scored - t_eligible),
        "flood_eligible_table_only": sorted(t_flood - flood),
        "flood_eligible_table_only_area_excluded": sorted((t_flood - flood) & area),
        "flood_eligible_facts_only": sorted(flood - t_flood),
        "counts": {"table_eligible": len(t_eligible), "scored": len(scored), "table_flood_eligible": len(t_flood),
                   "facts_flood_eligible": len(flood)},
        "count_mismatches": mismatches,
    }
    n_published = len(t_flood & scored)
    fraction = n_published / len(population) if population else float("nan")
    facts_agree = (set(table) == population and facts.get("n_eligible") == n_published
                   and facts.get("eligible_fraction") == fraction)
    record["published"] = {
        "n_eligible": n_published, "eligible_fraction": fraction,
        "low_eligibility_flag": bool(fraction < sc.MIN_ELIGIBLE_FRACTION),
        "facts_agree": bool(facts_agree),
        "basins_agree": bool(facts_agree and not record["basins_only_in_table"]
                             and not record["basins_only_in_facts"]
                             and not record["table_eligible_not_scored"]["other"]
                             and not record["scored_not_table_eligible"]
                             and not (t_flood - flood - area) and not (flood - t_flood) and not mismatches),
        "definition": "as wy_rotation_scoring.reconcile_eligibility (published_round_e, basins_agree)"}
    return record


# ----------------------------------------------------------------------------- one cycle of one slot

def read_run_config(run_dir) -> dict[str, Any]:
    return yaml.safe_load((Path(run_dir) / "config.yml").read_text(encoding="utf-8")) or {}


def score_slot_cycle(*, slot: str, cycle: int, stage_id: str, slot_dir, run_dirs: Mapping[str, Any],
                     roles: Mapping[str, Mapping[str, Any]], population: Sequence[str], project_root,
                     run_folders: Mapping[str, str], provenance: Optional[Mapping[str, Any]] = None,
                     target_variable: str = sc.TARGET, lead_hours: int = sc.LEAD_HOURS,
                     missing_counter: Optional[Callable] = None) -> Path:
    """Score one cycle of one slot (every role's (run, epoch) of ``roles``)
    into ``<slot_dir>/scores/c<cycle>``; returns the summary's path.

    ``run_dirs``: {run_id: materialised run folder in staging}; ``run_folders``:
    {run_id: its short folder name}; ``population``: the slot's basin list.
    ``provenance`` is copied into the summary (scoring record, receipt, manifest)."""
    scores_root = Path(slot_dir) / SCORES_DIR
    final = scores_root / f"c{int(cycle)}"
    staging = scores_root / f"c{int(cycle)}{wa.STAGING_SUFFIX}"
    if final.exists():
        raise SealedOpeningHourScoresError(f"{final} exists; the scores of a cycle are written once")
    if staging.exists():
        wa.set_aside_staging(staging)
    staging.mkdir(parents=True)
    _score_into(staging, slot=slot, cycle=int(cycle), stage_id=stage_id, run_dirs=run_dirs, roles=roles,
                population=[str(b) for b in population], project_root=project_root, run_folders=run_folders,
                provenance=dict(provenance or {}), target_variable=target_variable, lead_hours=int(lead_hours),
                missing_counter=missing_counter)
    sealed._rename_folder(staging, final)
    return final / SUMMARY_TEMPLATE.format(cycle=int(cycle))


def _score_into(out: Path, *, slot, cycle, stage_id, run_dirs, roles, population, project_root, run_folders,
                provenance, target_variable, lead_hours, missing_counter) -> None:
    water_year = slot_water_year(slot, cycle)
    scope_id = w.EVALUATION_SLOTS[slot]["scope_id"]
    order = evaluation_order(roles)
    presentation = wa.check_presentation_list(Path(project_root) / wa.PRESENTATION_LIST_V001,
                                              wa.PRESENTATION_LIST_V001_SHA256)

    runs: dict[str, dict[str, Any]] = {}
    ident = None
    for run_id in sorted({r for r, _ in order}):
        if run_id not in run_dirs:
            raise SealedOpeningHourScoresError(f"no run folder given for run {run_id}")
        run_dir = Path(run_dirs[run_id])
        cfg = read_run_config(run_dir)
        if cfg.get(nre.SEALED_OPENING_CONFIG_KEY) != slot or cfg.get(nre.SEALED_OPENING_STAGE_CONFIG_KEY) != stage_id:
            raise SealedOpeningHourScoresError(f"{run_dir}: config is not slot {slot} of {stage_id}")
        if not cfg.get("data_dir"):
            raise SealedOpeningHourScoresError(f"{run_dir}: config has no data_dir")
        seq_length = cfg.get("seq_length")
        if isinstance(seq_length, bool) or not isinstance(seq_length, int):
            raise SealedOpeningHourScoresError(f"{run_dir}: config has no integer seq_length")
        if isinstance(cfg.get("predict_last_n"), bool) or cfg.get("predict_last_n") != 1:
            raise SealedOpeningHourScoresError(f"{run_dir}: predict_last_n is not 1")
        sealing = nre.read_run_rotation_sealing(run_dir, project_root=project_root)
        info = sealing_identity(sealing)
        if info["cycle"] != int(cycle):
            raise SealedOpeningHourScoresError(f"{run_dir}: sealing is cycle {info['cycle']}, not {cycle}")
        if ident is not None and info != ident["info"]:
            raise SealedOpeningHourScoresError(f"cycle {cycle} slot {slot}: runs have different opening sealings")
        data_dir = Path(str(cfg["data_dir"]))
        if ident is not None and (data_dir != ident["data_dir"] or seq_length != ident["seq_length"]):
            raise SealedOpeningHourScoresError(f"cycle {cycle} slot {slot}: runs differ in data_dir or seq_length")
        ident = {"info": info, "data_dir": data_dir, "seq_length": seq_length, "sealing": sealing}
        runs[run_id] = {"run_dir": run_dir, "sealing": sealing}
    if ident is None:
        raise SealedOpeningHourScoresError(f"cycle {cycle}: nothing to score")
    pop_rec = ident["info"]["opening"].get("test_basin_population", {})
    if len(population) != int(pop_rec.get("count", -1)) or \
            sealed._membership_sha256(population) != pop_rec.get("membership_sha256"):
        raise SealedOpeningHourScoresError(f"slot {slot}: the population given is not the sealing's test population")

    # G1: the explained-missing set, counted independently, from the first evaluation's results
    first_run, first_epoch = order[0]
    keys = set(load_period_results(runs[first_run]["run_dir"], PERIOD, first_epoch))
    if not keys <= set(population):
        raise SealedOpeningHourScoresError("G1: results hold basins outside the population")
    absent = sorted(set(population) - keys)
    counter = missing_counter or wa.count_admissible_assessment_targets
    counts = counter(runs[first_run]["run_dir"], absent, sealing=runs[first_run]["sealing"],
                     target=target_variable, project_root=project_root) if absent else {}
    unexplained = sorted(b for b in absent if counts.get(b) != 0)
    if unexplained:
        raise SealedOpeningHourScoresError(f"G1: basin(s) missing from the results with admissible finite "
                                           f"targets: {unexplained[:10]}")
    missing = set(absent)
    expected = [b for b in population if b not in missing]

    area_ref = None
    facts_record = facts_by_basin = None
    evaluated: dict[tuple[str, int], dict[str, Any]] = {}
    for run_id, epoch in order:
        run_dir = runs[run_id]["run_dir"]
        pkl = period_results_path(run_dir, PERIOD, epoch)
        before = sc.sha256_file(pkl)
        got = sc.sealed_period_series(run_dir=run_dir, period=PERIOD, epoch=epoch, package_root=ident["data_dir"],
                                      basin_ids=expected, target_variable=target_variable, lead_hours=lead_hours)
        series = got["series"]
        if set(got["results_keys"]) != set(expected):
            raise SealedOpeningHourScoresError(f"G1 {run_id} epoch {epoch}: results keys differ from the "
                                               "population minus the explained-missing basins")
        area_excluded = sorted(e["basin_id"] for e in got["sealed"]["area_derivation_excluded"])
        if set(series) | set(area_excluded) != set(expected):
            raise SealedOpeningHourScoresError(f"G1 {run_id} epoch {epoch}: scored + area-excluded basins differ")
        if area_ref is None:
            area_ref = area_excluded
        elif area_excluded != area_ref:
            raise SealedOpeningHourScoresError(f"G3 {run_id} epoch {epoch}: area-exclusion list {area_excluded} "
                                               f"differs from the cycle's first evaluation {area_ref}")
        nonfinite = sorted(b for b, s in series.items() if s.n_sim_nonfinite_at_admitted)
        if nonfinite:
            raise SealedOpeningHourScoresError(f"G2 {run_id} epoch {epoch}: non-finite predictions in "
                                               f"{len(nonfinite)} basin(s), first {nonfinite[:5]}")
        if facts_record is None:
            not_scored = {b: sc.NOT_SCORED_MISSING for b in missing}
            not_scored.update({b: sc.NOT_SCORED_AREA for b in area_excluded})
            facts_by_basin, body = sc.build_flood_facts(series, population=population, not_scored=not_scored,
                                                        lead_hours=lead_hours)
            facts_record = {"schema": "flashnh_sealed_opening_hour_flood_facts", "schema_version": 1,
                            "scorer_version": sc.SCORER_VERSION, "hour_scores_version": HOUR_SCORES_VERSION,
                            "spec_sha256": sc.SPEC_SHA256, "cycle": int(cycle), "period": PERIOD, "slot": slot,
                            "scope_id": scope_id, "stage_id": stage_id, "water_year": water_year,
                            "source_run_id": run_id, "source_epoch": epoch, "source_results_sha256": before,
                            "missing_explained": sorted(missing), "missing_admissible_target_counts": counts,
                            "area_excluded": area_excluded, **body}
            sc._write_new(out / FACTS_NAME, facts_record)
        sc.check_series_against_facts(series, facts_record, what=f"{run_id} epoch {epoch} (opening {slot})")
        if facts_by_basin is None:
            facts_by_basin = sc.rebuild_facts(series, facts_record)
        eligible = facts_record["basins"]
        rows = []
        for b in sorted(series):
            row = sc.score_basin(series[b], facts_by_basin.get(b), eligible=eligible[b]["eligible"],
                                 trial_id=f"{run_id}/opening_{slot}/epoch{epoch:03d}")
            row.update(obs_var_mm_h=wa._obs_variance_mm_h(series[b]), water_year=water_year, cycle=int(cycle))
            rows.append(row)
        if sc.sha256_file(pkl) != before:
            raise SealedOpeningHourScoresError(f"{pkl} changed while it was scored")
        evaluated[(run_id, epoch)] = {"rows": rows, "results_sha256": before}

    # the obs-only eligibility table, reconciled with the facts before any score file
    elig_rows, rule = opening_eligibility_rows(basins=population, data_dir=ident["data_dir"],
                                               sealing=runs[first_run]["sealing"], seq_length=ident["seq_length"],
                                               target=target_variable)
    elig_sha = sc._write_new(out / ELIGIBILITY_NAME, {
        "schema": "flashnh_sealed_opening_eligibility", "schema_version": 1,
        "hour_scores_version": HOUR_SCORES_VERSION, "slot": slot, "cycle": int(cycle), "water_year": water_year,
        "period": PERIOD, "rule": rule, "rows": elig_rows})
    recon = reconcile_opening_eligibility(elig_rows, facts_record)
    recon_sha = sc._write_new(out / RECON_NAME, {
        "schema": "flashnh_sealed_opening_eligibility_reconciliation", "schema_version": 1,
        "hour_scores_version": HOUR_SCORES_VERSION, "slot": slot, "cycle": int(cycle), "water_year": water_year,
        "eligibility_sha256": elig_sha, "facts_sha256": sc.sha256_file(out / FACTS_NAME), **recon})
    if not recon["published"]["basins_agree"]:
        raise SealedOpeningHourScoresError(f"slot {slot} cycle {cycle}: the eligibility table and the flood facts "
                                           f"disagree; see {out / RECON_NAME}. No score file is written")

    files = {}
    for (run_id, epoch), ev in evaluated.items():
        name = PER_BASIN_TEMPLATE.format(run_folder=run_folders[run_id], epoch=epoch)
        files[(run_id, epoch)] = {"file": name, "results_sha256": ev["results_sha256"],
                                  "sha256": sc._write_new(out / name, {"run_id": run_id, "epoch": epoch, "slot": slot,
                                                                       "period": PERIOD, "water_year": water_year,
                                                                       "rows": ev["rows"]})}
    roles_out = {}
    for role, info in sorted(roles.items()):
        key = (info["run_id"], int(info["epoch"]))
        roles_out[role] = {**info, "per_basin": files[key], "statistics": wa.role_statistics(evaluated[key]["rows"])}
    summary = {
        "schema": "flashnh_wy_rotation_assessment_scores", "schema_version": 1,
        "scorer_version": sc.SCORER_VERSION, "assessment_version": wa.ASSESSMENT_VERSION,
        "hour_scores_version": HOUR_SCORES_VERSION, "spec_sha256": sc.SPEC_SHA256,
        "slot": slot, "scope_id": scope_id, "stage_id": stage_id,
        "cycle": int(cycle), "period": PERIOD, "water_year": water_year, "s_year": water_year in wa.S_YEARS,
        "sealing": ident["info"], "presentation_list": presentation, "provenance": provenance,
        "facts_sha256": sc.sha256_file(out / FACTS_NAME), "eligibility_sha256": elig_sha,
        "eligibility_reconciliation_sha256": recon_sha,
        "flood_n_eligible": facts_record["n_eligible"], "flood_eligible_fraction": facts_record["eligible_fraction"],
        "flood_low_eligibility_flag": bool(facts_record["low_eligibility_flag"]),
        "ineligible_reason_counts": facts_record.get("ineligible_reason_counts"),
        "n_population": len(population), "population_sha256": wa.population_sha256(population),
        "population_basin_ids": sorted(population),
        "gates": {"G1_missing_explained": sorted(missing), "G1_n_scored_or_area_excluded": len(expected),
                  "G2_nonfinite_predictions": 0, "G3_area_excluded": area_ref, "G4_identical_to_facts": True},
        "evaluations": [{"run_id": r, "epoch": e} for r, e in order],
        "roles": roles_out,
    }
    sc._write_new(out / SUMMARY_TEMPLATE.format(cycle=int(cycle)), summary)


# ----------------------------------------------------------------------------- comparison sidecar

S_VARIANCE_METHOD = (
    "one cut-off per water year of the slot, computed once (review O1; Omri 2026-12-08: \"Yes, one cut-off\"): "
    "each basin's observed variance of that year (mm/h, ddof 0, as scored in the base-NSE rows) is taken once, "
    "after checking that every cycle scored the same basins with the same value; the cut-off is the "
    f"{wa.S_VARIANCE_PERCENTILE:g}th percentile (numpy default) of the finite values over those basins, by "
    "wy_rotation_assessment._variance_thresholds; a basin-year strictly below it is out of the S-variance "
    "variant. In a WY2026 slot all five cycles share the year, so all five use this one value. Every cycle's "
    "own value is recomputed and must equal it, and the comparison record must carry it; otherwise the step "
    "refuses")


def _same_value(a, b) -> bool:
    fa = float("nan") if a is None else float(a)
    fb = float("nan") if b is None else float(b)
    return fa == fb or (np.isnan(fa) and np.isnan(fb))


def s_variance_cutoff(score_paths: Sequence) -> dict[str, Any]:
    """The S-variance cut-off of a slot: one value per water year, computed
    once from each basin's observed variance (review O1, decided 2026-12-08).

    ``compare_assessment`` (frozen) computes a cut-off per cycle and keys it
    by water year, so in a WY2026 slot, where the five cycles share the year,
    it keeps the last cycle's value. That value is the single cut-off only
    if every cycle scored the same basins with the same observed variance;
    this function checks exactly that (refusing otherwise), so the result
    does not depend on the order of the cycles. It reads the score files only
    and writes nothing."""
    by_year: dict[int, dict[str, Any]] = {}
    for p in score_paths:
        s, rows = wa._load_assessment(Path(p))
        cycle, wy_ = int(s["cycle"]), int(s["water_year"])
        base = rows["base_nse"]
        if any(int(r["water_year"]) != wy_ for r in base):
            raise SealedOpeningHourScoresError(f"cycle {cycle}: base-NSE rows of another water year than {wy_}")
        values = {}
        for r in base:
            if r["basin_id"] in values:
                raise SealedOpeningHourScoresError(f"cycle {cycle}: basin {r['basin_id']} scored twice")
            values[r["basin_id"]] = r.get("obs_var_mm_h")
        y = by_year.setdefault(wy_, {"cycles": {}, "values": None})
        if cycle in y["cycles"]:
            raise SealedOpeningHourScoresError(f"two score files for cycle {cycle}")
        own = wa._variance_thresholds({cycle: base}).get(wy_)
        y["cycles"][cycle] = own
        if y["values"] is None:
            y["values"] = values
            continue
        if set(values) != set(y["values"]):
            diff = sorted(set(values) ^ set(y["values"]))
            raise SealedOpeningHourScoresError(f"water year {wy_}: cycle {cycle} scored other basins than an "
                                               f"earlier cycle ({len(diff)} differ, first {diff[:5]}); one "
                                               "S-variance cut-off cannot be computed")
        off = sorted(b for b in values if not _same_value(values[b], y["values"][b]))
        if off:
            raise SealedOpeningHourScoresError(f"water year {wy_}: cycle {cycle} has another observed variance "
                                               f"than an earlier cycle for {len(off)} basin(s), first {off[:5]}")
    years = {}
    for wy_, y in sorted(by_year.items()):
        once = [{"basin_id": b, "water_year": wy_, "obs_var_mm_h": y["values"][b]} for b in sorted(y["values"])]
        cutoff = wa._variance_thresholds({0: once}).get(wy_)
        unequal = sorted(c for c, v in y["cycles"].items() if not _same_value(v, cutoff))
        if unequal:  # cannot happen when the basins and values agree; kept as a guard against a slip
            raise SealedOpeningHourScoresError(f"water year {wy_}: cycle(s) {unequal} give another cut-off")
        finite = [v for v in y["values"].values() if v is not None and np.isfinite(v)]
        years[str(wy_)] = {"cycles": sorted(y["cycles"]), "cutoff_mm2_per_h2": cutoff,
                           "n_basins": len(y["values"]), "n_basins_finite_variance": len(finite),
                           "basins_sha256": wa.population_sha256(sorted(y["values"])),
                           "every_cycle_same_basins_and_values": True}
    s_years_here = sorted(int(k) for k in years if int(k) in wa.S_YEARS)
    return {"schema": "flashnh_sealed_opening_s_variance_cutoff", "schema_version": 1,
            "hour_scores_version": HOUR_SCORES_VERSION, "method": S_VARIANCE_METHOD,
            "percentile": wa.S_VARIANCE_PERCENTILE, "by_water_year": years,
            "s_years_variant": {
                "applicable": bool(s_years_here), "s_years": list(wa.S_YEARS),
                "slot_water_years": sorted(int(k) for k in years),
                "note": ("the S-years variant keeps basin-years of WY2021-2023 only" +
                         ("" if s_years_here else "; none of this slot's water years is one, so the variant is "
                          "empty in the comparison (n_pairs 0) and is not applicable here, not a result"))}}


def check_comparison_cutoff(comparison: Mapping[str, Any], cutoff: Mapping[str, Any]) -> None:
    """The comparison record must carry, for every water year, the slot's one
    cut-off (so the S-variance variant used it in every cycle)."""
    used = comparison.get("s_variance_thresholds_mm2_per_h2") or {}
    want = {k: v["cutoff_mm2_per_h2"] for k, v in cutoff["by_water_year"].items()}
    if set(used) != set(want) or any(not _same_value(used[k], want[k]) for k in want):
        raise SealedOpeningHourScoresError(f"the comparison used S-variance cut-offs {used}, not the slot's "
                                           f"single cut-off(s) {want}")
