"""Stage C of the WY-rotation campaign: assessment-year scores of the picked
checkpoints only, and the C1-C4 arm comparison (spec
``docs/wy_rotation_metric_spec_v001.md`` §1b, §1c, §4 and the 2026-11-18
addendum).

Each rotation cycle keeps one development water year unseen during training
and checkpoint picking: its *assessment year* (NeuralHydrology's ``test``
period). Stages A/B (``wy_rotation_scoring``) scored every epoch on the
checkpoint year and recorded the picks. This module

1. assembles a cycle's pick evidence (baseline and arm-2 score folders) into
   one write-once inputs folder (:func:`assemble_stage_c_inputs`),
2. re-derives every pick from the cited score files and opens the stage-C
   lock for every picked run (:func:`picked_checkpoints`),
3. evaluates only the picked epochs on the assessment year with NH
   (:func:`evaluate_assessment_epochs`),
4. scores them with the committed raw-space path, facts, eligibility and
   gates of the checkpoint scorer (:func:`score_cycle_assessment`), and
5. compares the arms across cycles (:func:`compare_assessment`).

There is no verdict anywhere (addendum 2026-11-18): the comparison reports
numbers and reference scales only. Nothing here reads WY2026, the spatial
holdout or California: the assessment year must be a development year and
the run's test sealing must equal the contract's.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import yaml

from . import nh_raw_space_evaluation as nre
from . import wy_rotation_runs as rot
from . import wy_rotation_scoring as sc
from . import wy_rotation_split as wy
from .nh_seed_evaluation import load_period_results, period_results_path
from .percentile_diagnostics import compute_percentile_table
from .units import discharge_m3s_to_runoff_mm_per_h

ASSESSMENT_VERSION = "wy_rotation_assessment_v001"
PERIOD = sc.ASSESSMENT_PERIOD  # NH "test" = the cycle's assessment year
ASSESS_FACTS_NAME = "assessment_flood_facts.json"
ASSESS_RECON_NAME = "assessment_eligibility_reconciliation.json"
ASSESS_SCORES_NAME = "assessment_scores.json"
INPUTS_MANIFEST_NAME = "stage_c_inputs_manifest.json"
COMPARISON_JSON = "assessment_comparison.json"
STAGING_SUFFIX = ".staging"  # scores are written here and renamed into place only when complete
SET_ASIDE_SUFFIX = ".failed_attempt"  # an unfinished staging folder is moved aside to <scores>.failed_attemptNN

# The agreed presentation list (decision B1, 2026-11-26; Q1 option (c), always required): a byte copy of
# .scratch_local/control_20261124/presentation_choices/rotation_presentation_list_v001.md.
PRESENTATION_LIST_V001 = "docs/wy_rotation_presentation_list_v001.md"
PRESENTATION_LIST_V001_SHA256 = "75b50375340b8c8a98fc593a38dfaa0bc2650fd5f3527ae4a667cf2eb09f9205"
COMPARISON_MD = "assessment_comparison.md"

BOOTSTRAP_SEED = 20261115  # spec §4c
N_BOOT = 2000
BOOT_PERCENTILES = (2.5, 97.5)
S_YEARS = (2021, 2022, 2023)  # spec §1c
S_VARIANCE_PERCENTILE = 10.0  # lowest decile of observed variance (mm/h) of that year
HYDROGRAPH_PERCENTILES = (10, 50, 90)  # spec §4e
REFERENCE_SCALES = {"delta_nse": -0.02, "guard_abs_pbias_below_q98_pp": 5.0}

# metric -> (direction, flood-only). "higher": larger is better; "lower": smaller is better; "abs": closer to
# 0 is better, the paired difference is |arm| - |base| (spec §4d guard for pbias_below_q98).
METRICS = {
    "q98_nrmse": ("lower", True),  # primary flood metric
    "nse": ("higher", False),
    "kge": ("higher", False),
    "pbias": ("abs", False),
    "high_flow_nse": ("higher", True),
    "q98_rel_volume_bias": ("abs", True),
    "peak_rel_error": ("abs", True),
    "pbias_below_q98": ("abs", True),  # guard
}
_STAT_METRICS = tuple(METRICS)

BASE_ROLES = {"base_nse": ("base", "nse"), "base_flood": ("base", "flood"),
              "magw_nse": ("magw", "nse"), "magw_flood": ("magw", "flood")}


def lambda_role(lam: float, rule: str) -> str:
    return f"magw_l{float(lam):g}_{rule}"


def _comparisons() -> dict[str, dict[str, Any]]:
    out = {"C1": {"arm": "magw_flood", "base": "base_flood", "kind": "primary"},
           "C2": {"arm": "magw_nse", "base": "base_nse", "kind": "secondary"},
           "C3": {"arm": "base_flood", "base": "base_nse", "kind": "secondary"}}
    for lam in sc.LAMBDA_GRID:
        for rule in sc.PICK_RULES:
            # decision Q13 (as built): the counterpart of a lambda's own pick is the same-rule baseline pick
            out[f"C4_l{lam:g}_{rule}"] = {"arm": lambda_role(lam, rule), "base": f"base_{rule}",
                                          "kind": "descriptive"}
    return out


COMPARISONS = _comparisons()


class WyRotationAssessmentError(sc.WyRotationScoringError):
    """Stage C refused (fail closed)."""


# ---------------------------------------------------------------------------- cycle identity

def _row(cycle: int) -> wy.RotationCycle:
    return wy._cycle(wy.ROTATION_TABLE_V001, int(cycle))


def assessment_wy(cycle: int) -> int:
    """The cycle's assessment water year; refuses anything but a development year."""
    awy = int(_row(cycle).assessment_wy)
    if awy not in wy.DEVELOPMENT_WATER_YEARS or awy == wy.TEST_WATER_YEAR:
        raise WyRotationAssessmentError(f"cycle {cycle}: assessment year {awy} is not a development year "
                                        f"{wy.DEVELOPMENT_WATER_YEARS}; WY{wy.TEST_WATER_YEAR} is sealed")
    return awy


def checkpoint_source_cycle(cycle: int) -> int:
    """The cycle whose checkpoint year is this cycle's assessment year (the
    eligibility table's counts for that year came from its sealing)."""
    awy = assessment_wy(cycle)
    found = [c.cycle for c in wy.ROTATION_TABLE_V001 if c.checkpoint_wy == awy]
    if len(found) != 1:
        raise WyRotationAssessmentError(f"WY{awy} is the checkpoint year of cycles {found}, expected exactly one")
    return int(found[0])


def check_assessment_sealing(sealing: nre.RotationSealing, *, cycle: int, project_root=None) -> dict[str, Any]:
    """Refuse unless the run's ``test`` sealing is the contract's for this
    cycle (a development year, never WY2026), ends at or before the contract
    upper bound, and equals the ``validation`` sealing of the cycle whose
    checkpoint year it is (same contract, NH dates, readable windows): the
    condition under which eligibility table v002's row for that year applies."""
    if sealing is None:
        raise WyRotationAssessmentError("not a split-contract run; stage C scores sealed runs only")
    if int(sealing.cycle) != int(cycle):
        raise WyRotationAssessmentError(f"run sealing is cycle {sealing.cycle}, not {cycle}")
    awy = assessment_wy(cycle)
    row = _row(cycle)
    want_dates = wy.cycle_nh_dates(row)
    for key in ("test_start_date", "test_end_date"):
        if sealing.nh_dates.get(key) != want_dates[key]:
            raise WyRotationAssessmentError(f"sealing {key} {sealing.nh_dates.get(key)!r} is not the contract's "
                                            f"{want_dates[key]!r} for cycle {cycle}")
    windows = tuple(sealing.readable_windows(PERIOD))
    if windows != tuple(wy.readable_observation_windows(row, PERIOD)):
        raise WyRotationAssessmentError(f"sealing test windows {windows} are not the contract's for cycle {cycle}")
    target = wy.water_year_target_window(awy)
    if any(w.first < target.first or w.last > target.last for w in windows):
        raise WyRotationAssessmentError(f"sealing test windows {windows} leave WY{awy}")
    if any(w.last > sealing.upper_bound for w in windows):
        raise WyRotationAssessmentError("sealing test windows pass the contract's observation upper bound")
    j = checkpoint_source_cycle(cycle)
    other = nre.parse_rotation_sealing({nre.SPLIT_CONTRACT_CONFIG_KEY: sealing.contract_path,
                                        nre.ROTATION_CYCLE_CONFIG_KEY: j}, project_root=project_root)
    same = (other.contract_id == sealing.contract_id
            and other.contract_checksum_sha256 == sealing.contract_checksum_sha256
            and other.upper_bound == sealing.upper_bound and other.lead_hours == sealing.lead_hours
            and tuple(other.readable_windows("validation")) == windows
            and other.nh_dates["validation_start_date"] == sealing.nh_dates["test_start_date"]
            and other.nh_dates["validation_end_date"] == sealing.nh_dates["test_end_date"])
    if not same:
        raise WyRotationAssessmentError(
            f"cycle {cycle} test sealing differs from cycle {j}'s validation sealing of WY{awy}; eligibility "
            "table v002's row for that year does not apply (decision Q12)")
    return {"cycle": int(cycle), "assessment_wy": awy, "checkpoint_source_cycle": j,
            "test_start_date": sealing.nh_dates["test_start_date"], "test_end_date": sealing.nh_dates["test_end_date"],
            "contract_id": sealing.contract_id, "contract_checksum_sha256": sealing.contract_checksum_sha256}


# ---------------------------------------------------------------------------- inputs and picks

def _bytes(path: Path) -> bytes:
    return Path(path).read_bytes()


def assemble_stage_c_inputs(*, cycle: int, base_dir, magw_dir, out_dir) -> dict[str, Any]:
    """Copy one cycle's pick evidence into ``out_dir`` (write once, identical
    bytes on a rerun): the facts and round-E reconciliation (byte-identical in
    both folders), ``checkpoint_picks_base.json`` from ``base_dir``,
    ``checkpoint_picks_magw.json`` from ``magw_dir`` and every score file a
    pick record cites (identical in both folders where both hold it, and
    with the sha256 the record cites). The source folders are only read."""
    base_dir, magw_dir, out_dir = Path(base_dir), Path(magw_dir), Path(out_dir)
    out_r = out_dir.resolve()
    for src in (base_dir, magw_dir):
        root = src.resolve().parent
        if out_r == root or root in out_r.parents:
            raise WyRotationAssessmentError(f"{out_dir} lies inside the score folder {root}; stage C never writes "
                                            "into an existing score or pick folder")
    sources: dict[str, dict[str, str]] = {}

    def put(name: str, data: bytes, src: Path) -> str:
        digest = sc._write_bytes_once(out_dir / name, data)
        sources[name] = {"source": str(src), "sha256": digest}
        return digest

    for name in (sc.FACTS_NAME, sc.RECONCILIATION_NAME):
        a, b = _bytes(base_dir / name), _bytes(magw_dir / name)
        if a != b:
            raise WyRotationAssessmentError(f"{name} differs between {base_dir} and {magw_dir}")
        put(name, a, magw_dir / name)
    for family, folder in (("base", base_dir), ("magw", magw_dir)):
        name = sc.PICKS_TEMPLATE.format(family=family)
        if not (folder / name).is_file():
            raise WyRotationAssessmentError(f"stage C locked: no recorded {family} picks for cycle {cycle} "
                                            f"({folder / name})")
        data = _bytes(folder / name)
        other = (magw_dir if folder == base_dir else base_dir) / name
        if other.is_file() and _bytes(other) != data:
            raise WyRotationAssessmentError(f"{name} differs between the two score folders")
        put(name, data, folder / name)
        rec = json.loads(data.decode("utf-8"))
        if int(rec.get("cycle", -1)) != int(cycle):
            raise WyRotationAssessmentError(f"{folder / name} is not a cycle-{cycle} pick record")
        for r in rec.get("runs") or []:
            rel = str(r.get("scores_file"))
            src = folder / rel
            data_s = _bytes(src)
            alt = (magw_dir if folder == base_dir else base_dir) / rel
            if alt.is_file() and _bytes(alt) != data_s:
                raise WyRotationAssessmentError(f"{rel} differs between the two score folders")
            if put(rel, data_s, src) != r.get("scores_sha256"):
                raise WyRotationAssessmentError(f"{src}: sha256 differs from the one {name} cites")
    manifest = {"schema": "flashnh_wy_rotation_stage_c_inputs", "schema_version": 1,
                "assessment_version": ASSESSMENT_VERSION, "cycle": int(cycle), "files": sources}
    sc._write_new(out_dir / INPUTS_MANIFEST_NAME, manifest)
    return manifest


def _roundtrip(obj) -> Any:
    return json.loads(sc._dump(obj).decode("utf-8"))


def picked_checkpoints(*, cycle: int, inputs_dir, project_root=None,
                       budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS) -> dict[str, Any]:
    """The picked (run, epoch) of every stage-C role of one cycle, after the
    stage-C lock (:func:`wy_rotation_scoring.unlock_stage_c` +
    :func:`~wy_rotation_scoring.reverify_unlock`) opened for every picked run
    and every recorded pick was re-derived from the cited score files with
    the committed :func:`~wy_rotation_scoring.pick_checkpoint` (a mismatch is
    a stale pick record). Roles: ``base_nse``, ``base_flood``, ``magw_nse``,
    ``magw_flood`` and ``magw_l<lambda>_<rule>`` for each lambda's own picks."""
    budget_epochs = sc._check_budget(budget_epochs)
    inputs = Path(inputs_dir)
    records: dict[str, dict] = {}
    for family in sc.REQUIRED_ARM_FAMILIES:
        path = inputs / sc.PICKS_TEMPLATE.format(family=family)
        if not path.is_file():  # the committed lock gives the refusal
            sc.unlock_stage_c(cycle=cycle, cycle_output_dir=inputs, flashnh_run_id="", project_root=project_root,
                              budget_epochs=budget_epochs)
        records[family] = sc._read_json(path, "pick record")
    run_ids = [r["run_id"] for fam in sc.REQUIRED_ARM_FAMILIES for r in records[fam].get("runs") or []]
    unlocks = {}
    for run_id in run_ids:
        u = sc.unlock_stage_c(cycle=cycle, cycle_output_dir=inputs, flashnh_run_id=run_id,
                              project_root=project_root, budget_epochs=budget_epochs)
        sc.reverify_unlock(u)
        unlocks[run_id] = u
    facts_sha = sc.sha256_file(inputs / sc.FACTS_NAME)
    roles: dict[str, dict[str, Any]] = {}
    for family, rec in records.items():
        if rec.get("facts_sha256") != facts_sha:
            raise WyRotationAssessmentError(f"{family} pick record cites other Q98 facts than {inputs / sc.FACTS_NAME}")
        runs = [sc.load_run_scores(inputs / r["scores_file"]) for r in rec["runs"]]
        for s in runs:
            if s.get("facts_sha256") != facts_sha:
                raise WyRotationAssessmentError(f"{s['run_id']}: scored against other Q98 facts")
        lambdas = sorted(float(s["lambda"]) for s in runs)
        if lambdas != ([0.0] if family == "base" else sorted(sc.LAMBDA_GRID)):
            raise WyRotationAssessmentError(f"{family} pick record runs have lambdas {lambdas}")
        for rule in sc.PICK_RULES:
            p = sc.pick_checkpoint(sc.pick_candidates(rule, runs), rule=rule, budget_epochs=budget_epochs)
            p["run_id"] = next(s["run_id"] for s in runs if float(s["lambda"]) == p["lambda"])
            if _roundtrip(p) != rec["picks"][rule]:
                raise WyRotationAssessmentError(
                    f"stale pick record: the {family} {rule} pick of cycle {cycle} re-derived from the cited score "
                    f"files ({p['run_id']} epoch {p['epoch']}) differs from the recorded one")
            roles[f"{family}_{rule}"] = {"family": family, "rule": rule, "run_id": p["run_id"],
                                         "epoch": int(p["epoch"]), "lambda": float(p["lambda"])}
        if family == "magw":
            recorded = rec.get("per_lambda_picks") or {}
            if sorted(recorded) != sorted(f"{lam:g}" for lam in sc.LAMBDA_GRID):
                raise WyRotationAssessmentError(f"stale pick record: per-lambda picks {sorted(recorded)}")
            for s in runs:
                key = f"{float(s['lambda']):g}"
                for rule in sc.PICK_RULES:
                    p = sc.pick_checkpoint(sc.pick_candidates(rule, [s]), rule=rule, budget_epochs=budget_epochs)
                    if _roundtrip(p) != recorded[key].get(rule):
                        raise WyRotationAssessmentError(
                            f"stale pick record: lambda {key} {rule} pick of cycle {cycle} re-derived as epoch "
                            f"{p['epoch']} differs from the recorded one")
                    roles[lambda_role(float(s["lambda"]), rule)] = {
                        "family": "magw", "rule": rule, "run_id": s["run_id"], "epoch": int(p["epoch"]),
                        "lambda": float(s["lambda"])}
    evaluations: dict[str, list[int]] = {}
    for r in roles.values():
        evaluations.setdefault(r["run_id"], [])
        if r["epoch"] not in evaluations[r["run_id"]]:
            evaluations[r["run_id"]].append(r["epoch"])
    return {"cycle": int(cycle), "roles": roles,
            "evaluations": {k: sorted(v) for k, v in evaluations.items()},
            "unlocks": unlocks, "facts_sha256": facts_sha,
            "pick_records": {f: {"file": sc.PICKS_TEMPLATE.format(family=f),
                                 "sha256": sc.sha256_file(inputs / sc.PICKS_TEMPLATE.format(family=f))}
                             for f in records}}


# ---------------------------------------------------------------------------- NH assessment-year evaluation

def _default_assessment_tester_factory(nh_run_dir: Path):
    """One NH tester for the run's test (= assessment-year) period."""
    from .nh_register import register_flashnh_dataset

    register_flashnh_dataset()
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.utils.config import Config

    cfg = Config(nh_run_dir / "config.yml")
    return get_tester(cfg=cfg, run_dir=nh_run_dir, period=PERIOD, init_model=True)


def _existing_test_epochs(nh_run_dir: Path) -> list[int]:
    folder = Path(nh_run_dir) / PERIOD
    if not folder.is_dir():
        return []
    out = []
    for p in folder.iterdir():
        name = p.name
        if not (p.is_dir() and name.startswith("model_epoch") and name[len("model_epoch"):].isdigit()):
            raise WyRotationAssessmentError(f"{p}: unexpected entry in the run's {PERIOD} folder")
        out.append(int(name[len("model_epoch"):]))
    return sorted(out)


def _check_run_config_for_test(config: Mapping[str, Any], sealing: nre.RotationSealing, what: str) -> None:
    rot._check_forbidden(config, what)
    for key in ("test_start_date", "test_end_date"):
        if str(config.get(key)) != sealing.nh_dates[key]:
            raise WyRotationAssessmentError(f"{what}: {key} {config.get(key)!r} is not the sealing's "
                                            f"{sealing.nh_dates[key]!r}")
    if config.get("test_basin_file") != config.get("validation_basin_file"):
        raise WyRotationAssessmentError(f"{what}: test_basin_file differs from validation_basin_file (the "
                                        "population scored on the checkpoint year)")


def evaluate_assessment_epochs(nh_run_dir, epochs, *, picked_epochs, sealing, cycle: int, project_root=None,
                               tester_factory: Optional[Callable] = None,
                               clock: Callable[[], float] = time.monotonic) -> list[dict[str, Any]]:
    """NH ``test``-period results for the picked ``epochs`` of one run, one
    tester. Refuses an epoch that is not picked, a ``test/`` folder holding an
    un-picked epoch, a config whose test dates are not the contract's or that
    carries a forbidden key. A loadable existing pickle is skipped; one that
    does not load is deleted and redone (the committed runner's rule).
    ``metrics=[]``: NH computes no metric. Afterwards the train and test
    sealing receipts must match the contract."""
    nh_run_dir = Path(nh_run_dir)
    picked = sorted({int(e) for e in picked_epochs})
    asked = sorted({int(e) for e in epochs})
    unpicked = [e for e in asked if e not in picked]
    if unpicked:
        raise WyRotationAssessmentError(f"{nh_run_dir}: epoch(s) {unpicked} are not picked; only picked "
                                        f"checkpoints {picked} are evaluated on the assessment year")
    check_assessment_sealing(sealing, cycle=cycle, project_root=project_root)
    config = yaml.safe_load((nh_run_dir / "config.yml").read_text(encoding="utf-8")) or {}
    _check_run_config_for_test(config, sealing, f"run config {nh_run_dir / 'config.yml'}")
    stray = [e for e in _existing_test_epochs(nh_run_dir) if e not in picked]
    if stray:
        raise WyRotationAssessmentError(f"{nh_run_dir / PERIOD}: holds un-picked epoch(s) {stray}; refused")
    tester = None
    records = []
    for epoch in asked:
        path = period_results_path(nh_run_dir, PERIOD, epoch)
        redone = {}
        if path.is_file():
            problem = rot.results_pickle_problem(path)
            if problem is None:
                records.append({"epoch": epoch, "skipped_existing": True})
                continue
            path.unlink()
            redone = {"redone_existing": problem}
        t0 = clock()
        if tester is None:
            tester = (tester_factory or _default_assessment_tester_factory)(nh_run_dir)
        t1 = clock()
        tester.evaluate(epoch=epoch, save_results=True, metrics=[])
        t2 = clock()
        if not path.is_file():
            raise WyRotationAssessmentError(f"NH evaluation of epoch {epoch} wrote no {path}")
        records.append({"epoch": epoch, "skipped_existing": False, "tester_setup_s": round(t1 - t0, 3),
                        "evaluate_s": round(t2 - t1, 3), **redone})
    nre.verify_run_sealing_receipts(nh_run_dir, sealing, ("train", PERIOD))
    return records


def count_admissible_assessment_targets(nh_run_dir, basins, *, sealing, target: str,
                                        project_root=None) -> dict[str, int]:
    """Independent count, per basin, of assessment-year issue times with a
    finite target (the committed sealed reader, period ``test``): the
    explained-missing rule of the checkpoint scorer, for the assessment year."""
    nh_run_dir = Path(nh_run_dir)
    config = yaml.safe_load((nh_run_dir / "config.yml").read_text(encoding="utf-8")) or {}
    data_dir = Path(str(config.get("data_dir")))
    if not data_dir.is_absolute() and project_root is not None:
        data_dir = Path(project_root) / data_dir
    counts = {}
    for basin in sorted(map(str, basins)):
        path = rot.package_series_path(data_dir, basin)
        if path is None:
            raise WyRotationAssessmentError(f"basin {basin}: no NetCDF in {data_dir / 'time_series'}")
        _, values = rot.read_admissible_period_targets(path, sealing=sealing, target=target, period=PERIOD)
        counts[basin] = int(np.isfinite(values).sum())
    return counts


# ---------------------------------------------------------------------------- scoring

def _obs_variance_mm_h(s: sc.SealedBasinSeries) -> float:
    """Variance (ddof 0) of the admitted observed series in mm/h (spec §1c S-variance; decision Q4, as built)."""
    if s.obs_m3s.size == 0:
        return float("nan")
    return float(np.var(np.asarray(discharge_m3s_to_runoff_mm_per_h(s.obs_m3s, s.area_km2), dtype=np.float64)))


def _finite(values) -> np.ndarray:
    a = np.asarray([np.nan if v is None else v for v in values], dtype=np.float64)
    return a[np.isfinite(a)]


def role_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Spec §1b per cycle and role: median, q25, q75 and the full percentile
    grid of every metric; counts scored, undefined and flood-ineligible."""
    out: dict[str, Any] = {"n_scored": len(rows),
                           "n_flood_eligible": sum(1 for r in rows if r["flood_eligible"]),
                           "n_flood_ineligible": sum(1 for r in rows if not r["flood_eligible"]), "metrics": {}}
    for metric, (_, flood_only) in METRICS.items():
        pool = [r for r in rows if r["flood_eligible"]] if flood_only else list(rows)
        vals = _finite(r.get(metric) for r in pool)
        out["metrics"][metric] = {
            "population": "flood-eligible" if flood_only else "scored", "n": len(pool), "n_finite": int(vals.size),
            "n_undefined": len(pool) - int(vals.size),
            "median": float(np.median(vals)) if vals.size else None,
            "q25": float(np.percentile(vals, 25)) if vals.size else None,
            "q75": float(np.percentile(vals, 75)) if vals.size else None,
            "percentile_table": compute_percentile_table(vals, metric_name=metric).to_dict() if vals.size else None}
    return out


def _refuse_score_folder(out: Path) -> None:
    markers = [sc.FACTS_NAME, sc.RECONCILIATION_NAME, *(sc.PICKS_TEMPLATE.format(family=f)
                                                       for f in sc.REQUIRED_ARM_FAMILIES)]
    if any((out / m).exists() for m in markers):
        raise WyRotationAssessmentError(f"{out} holds checkpoint-year score evidence; stage C writes only into its "
                                        "own folder")


def score_cycle_assessment(*, cycle: int, inputs_dir, run_config_dirs: Mapping[str, Any], population: Sequence[str],
                           output_dir, eligibility_csv, project_root=None, target_variable: str = sc.TARGET,
                           lead_hours: int = sc.LEAD_HOURS, budget_epochs: int = sc.DEFAULT_BUDGET_EPOCHS,
                           presentation_list, presentation_sha256: str,
                           missing_counter: Optional[Callable] = None) -> dict[str, Any]:
    """Score the picked checkpoints of one cycle on its assessment year.

    Gates, in order, before anything is written: frozen spec; the stage-C
    lock and a stale-pick re-derivation (:func:`picked_checkpoints`); per
    picked run the stage-B unlock of its checkpoint score file, the run
    receipt and evidence, the history-valid eligibility table and gap file,
    forbidden config keys and the assessment sealing
    (:func:`check_assessment_sealing`). The explained-missing set of the
    assessment year is counted independently and must be identical for every
    picked evaluation (G1). The area-exclusion list must equal the
    checkpoint facts' (G3); predictions must be finite at admitted hours (G2);
    every evaluation must reproduce the assessment facts (G4). The
    assessment Q98 facts (that year's own threshold) come from the base NSE
    pick and are written first; the round-E reconciliation against table v002
    for the assessment year must agree basin by basin before any score file
    is written. Nothing is overwritten. No verdict is computed.

    Every file is written into ``<output_dir>.staging`` and the folder is
    renamed to ``output_dir`` only when the cycle is complete, so a refusal
    (round E included) never leaves a partial ``output_dir``. An unfinished
    staging folder is never deleted: it is moved aside to
    ``<output_dir>.failed_attemptNN`` (on a refusal, and at the start of a
    rerun if a killed job left one), which leaves a clean rerun.

    ``presentation_list`` / ``presentation_sha256``: the agreed presentation
    list (always required, decision Q1 (c)); its sha256 must equal the pinned
    one and is recorded in every output."""
    spec_sha = sc.verify_spec_sha256(project_root)
    budget_epochs = sc._check_budget(budget_epochs)
    if eligibility_csv is None:
        raise WyRotationAssessmentError("the published score-blind eligibility table (eligibility_csv) is required")
    presentation = check_presentation_list(presentation_list, presentation_sha256)
    inputs, final = Path(inputs_dir), Path(output_dir)
    _refuse_score_folder(final)
    if final.exists():
        raise WyRotationAssessmentError(f"{final} exists; a cycle is scored once")
    staging = final.with_name(final.name + STAGING_SUFFIX)
    if staging.exists():
        set_aside_staging(staging)
    try:
        summary = _score_cycle_into(staging, cycle=cycle, inputs=inputs, run_config_dirs=run_config_dirs,
                                    population=population, eligibility_csv=eligibility_csv,
                                    project_root=project_root, target_variable=target_variable,
                                    lead_hours=lead_hours, budget_epochs=budget_epochs, presentation=presentation,
                                    missing_counter=missing_counter, spec_sha=spec_sha)
    except BaseException:
        if staging.exists():
            set_aside_staging(staging)
        raise
    if final.exists():
        raise WyRotationAssessmentError(f"{final} appeared while cycle {cycle} was scored; {staging} kept")
    os.rename(staging, final)
    return summary


def check_presentation_list(path, expected_sha256: str) -> dict[str, str]:
    """The presentation list must exist and have the pinned sha256 (decision Q1 (c))."""
    if path is None or not expected_sha256:
        raise WyRotationAssessmentError("no presentation list: stage C is refused without the agreed list and its "
                                        "pinned sha256")
    p = Path(path)
    if not p.is_file():
        raise WyRotationAssessmentError(f"presentation list {p} not found")
    got = sc.sha256_file(p)
    if got != str(expected_sha256):
        raise WyRotationAssessmentError(f"presentation list {p}: sha256 {got} is not the pinned {expected_sha256}")
    return {"path": str(p), "sha256": got}


def set_aside_staging(staging) -> Path:
    """Move an unfinished staging folder to the next free
    ``<scores>.failed_attemptNN`` (never deleted; it holds the refused
    attempt's facts and round-E record)."""
    staging = Path(staging)
    base = staging.name[:-len(STAGING_SUFFIX)] if staging.name.endswith(STAGING_SUFFIX) else staging.name
    for n in range(1, 100):
        target = staging.with_name(f"{base}{SET_ASIDE_SUFFIX}{n:02d}")
        if not target.exists():
            os.rename(staging, target)
            return target
    raise WyRotationAssessmentError(f"{staging}: 99 failed attempts already set aside; refusing")


def _score_cycle_into(out: Path, *, cycle, inputs: Path, run_config_dirs, population, eligibility_csv, project_root,
                      target_variable, lead_hours, budget_epochs, presentation, missing_counter,
                      spec_sha) -> dict[str, Any]:
    """The body of :func:`score_cycle_assessment`, writing into the staging folder ``out``."""
    awy = assessment_wy(cycle)
    picked = picked_checkpoints(cycle=cycle, inputs_dir=inputs, project_root=project_root,
                                budget_epochs=budget_epochs)
    ckpt_facts = sc._read_json(inputs / sc.FACTS_NAME, "checkpoint Q98 facts")
    if int(ckpt_facts.get("cycle", -1)) != int(cycle):
        raise WyRotationAssessmentError(f"{inputs / sc.FACTS_NAME} belongs to cycle {ckpt_facts.get('cycle')}")

    runs: dict[str, dict[str, Any]] = {}
    sealing_info = None
    for run_id, epochs in picked["evaluations"].items():
        if run_id not in run_config_dirs:
            raise WyRotationAssessmentError(f"no config folder given for picked run {run_id}")
        config_dir = Path(run_config_dirs[run_id])
        inp = sc._load_run_inputs(config_dir, population, budget_epochs)
        if inp["receipt"]["run_id"] != run_id or inp["cycle"] != int(cycle):
            raise WyRotationAssessmentError(f"{config_dir} is not the cycle-{cycle} run {run_id}")
        unlock_b = sc.unlock_stage_b(config_dir=config_dir, run_scores_path=inputs / run_id / sc.RUN_SCORES_NAME,
                                     project_root=project_root, budget_epochs=budget_epochs)
        sc.reverify_unlock(unlock_b)
        cfg = inp["config"]
        if inp["package_root"] is None:
            raise WyRotationAssessmentError(f"{inp['nh_run_dir']}: config has no data_dir")
        seq_length = cfg.get("seq_length")
        if isinstance(seq_length, bool) or not isinstance(seq_length, int):
            raise WyRotationAssessmentError(f"{inp['nh_run_dir']}: config has no integer seq_length")
        if isinstance(cfg.get("predict_last_n"), bool) or cfg.get("predict_last_n") != 1:
            raise WyRotationAssessmentError(f"{inp['nh_run_dir']}: predict_last_n is not 1")
        rule = sc.require_history_valid_table(eligibility_csv, seq_length=seq_length, what=str(inp["nh_run_dir"]))
        gaps = Path(inp["package_root"]) / sc.GAP_TIMESTAMPS_RELATIVE
        if not gaps.is_file() or rule["gap_timestamps_sha256"] != sc.sha256_file(gaps):
            raise WyRotationAssessmentError(f"{gaps} is missing or differs from the eligibility table's gap file")
        sealing = nre.read_run_rotation_sealing(inp["nh_run_dir"], project_root=project_root)
        info = check_assessment_sealing(sealing, cycle=cycle, project_root=project_root)
        if sealing_info is not None and info != sealing_info:
            raise WyRotationAssessmentError("picked runs of one cycle have different assessment sealings")
        sealing_info = info
        _check_run_config_for_test(cfg, sealing, f"{inp['nh_run_dir']} config")
        stray = [e for e in _existing_test_epochs(inp["nh_run_dir"]) if e not in epochs]
        if stray:
            raise WyRotationAssessmentError(f"{inp['nh_run_dir'] / PERIOD}: holds un-picked epoch(s) {stray}")
        runs[run_id] = {"inp": inp, "sealing": sealing, "epochs": epochs, "unlock_b": unlock_b}

    # the evaluation order: base NSE pick first (it writes the facts), then the roles in a fixed order
    order: list[tuple[str, int]] = []
    for role in (*BASE_ROLES, *sorted(r for r in picked["roles"] if r not in BASE_ROLES)):
        key = (picked["roles"][role]["run_id"], picked["roles"][role]["epoch"])
        if key not in order:
            order.append(key)

    # G1: the assessment-year explained-missing set, counted independently
    first_run, first_epoch = order[0]
    first = runs[first_run]
    keys = set(load_period_results(first["inp"]["nh_run_dir"], PERIOD, first_epoch))
    if not keys <= set(population):
        raise WyRotationAssessmentError("G1: assessment results hold basins outside the population")
    absent = sorted(set(population) - keys)
    counter = missing_counter or count_admissible_assessment_targets
    counts = counter(first["inp"]["nh_run_dir"], absent, sealing=first["sealing"], target=target_variable,
                     project_root=project_root) if absent else {}
    unexplained = sorted(b for b in absent if counts.get(b) != 0)
    if unexplained:
        raise WyRotationAssessmentError(f"G1: basin(s) missing from the assessment results with admissible "
                                        f"finite targets: {unexplained[:10]}")
    missing = set(absent)
    expected = [b for b in population if b not in missing]
    area_ref = list(ckpt_facts["area_excluded"])

    facts_path = out / ASSESS_FACTS_NAME
    facts_record = None
    facts_by_basin = None
    evaluated: dict[tuple[str, int], dict[str, Any]] = {}
    for run_id, epoch in order:
        r = runs[run_id]
        nh_run_dir, package_root = r["inp"]["nh_run_dir"], r["inp"]["package_root"]
        pkl = period_results_path(nh_run_dir, PERIOD, epoch)
        before = sc.sha256_file(pkl)
        got = sc.sealed_period_series(run_dir=nh_run_dir, period=PERIOD, epoch=epoch, package_root=package_root,
                                      basin_ids=expected, target_variable=target_variable, lead_hours=lead_hours)
        series = got["series"]
        if set(got["results_keys"]) != set(expected):
            raise WyRotationAssessmentError(f"G1 {run_id} epoch {epoch}: results keys differ from population minus "
                                            "the explained-missing basins (one set per cycle)")
        area_excluded = sorted(e["basin_id"] for e in got["sealed"]["area_derivation_excluded"])
        if set(series) | set(area_excluded) != set(expected):
            raise WyRotationAssessmentError(f"G1 {run_id} epoch {epoch}: scored + area-excluded basins differ")
        if area_excluded != area_ref:
            raise WyRotationAssessmentError(f"G3 {run_id} epoch {epoch}: area-exclusion list {area_excluded} "
                                            f"differs from the checkpoint facts' {area_ref}")
        nonfinite = sorted(b for b, s in series.items() if s.n_sim_nonfinite_at_admitted)
        if nonfinite:
            raise WyRotationAssessmentError(f"G2 {run_id} epoch {epoch}: non-finite predictions in "
                                            f"{len(nonfinite)} basin(s), first {nonfinite[:5]}")
        if facts_record is None:
            not_scored = {b: sc.NOT_SCORED_MISSING for b in missing}
            not_scored.update({b: sc.NOT_SCORED_AREA for b in area_excluded})
            facts_by_basin, body = sc.build_flood_facts(series, population=population, not_scored=not_scored,
                                                        lead_hours=lead_hours)
            facts_record = {"schema": "flashnh_wy_rotation_assessment_flood_facts", "schema_version": 1,
                            "scorer_version": sc.SCORER_VERSION, "assessment_version": ASSESSMENT_VERSION,
                            "spec_sha256": spec_sha, "cycle": int(cycle), "period": PERIOD, "water_year": awy,
                            "source_run_id": run_id, "source_epoch": epoch, "source_results_sha256": before,
                            "missing_explained": sorted(missing), "missing_admissible_target_counts": counts,
                            "area_excluded": area_excluded, **body}
            sc._write_new(facts_path, facts_record)
        sc.check_series_against_facts(series, facts_record, what=f"{run_id} epoch {epoch} (assessment)")
        if facts_by_basin is None:
            facts_by_basin = sc.rebuild_facts(series, facts_record)
        eligible = facts_record["basins"]
        rows = []
        for b in sorted(series):
            row = sc.score_basin(series[b], facts_by_basin.get(b), eligible=eligible[b]["eligible"],
                                 trial_id=f"{run_id}/assessment/epoch{epoch:03d}")
            row.update(obs_var_mm_h=_obs_variance_mm_h(series[b]), water_year=awy, cycle=int(cycle))
            rows.append(row)
        if sc.sha256_file(pkl) != before:
            raise WyRotationAssessmentError(f"{pkl} changed while it was scored")
        evaluated[(run_id, epoch)] = {"rows": rows, "results_sha256": before}

    rec = sc.reconcile_eligibility(cycle_output_dir=out, eligibility_csv=eligibility_csv, project_root=project_root,
                                   facts_name=ASSESS_FACTS_NAME, output_name=ASSESS_RECON_NAME,
                                   water_year_role="assessment")
    published = rec["published_round_e"]
    if not published["facts_agree"] or published.get("basins_agree") is not True:
        raise WyRotationAssessmentError(f"round E (assessment WY{awy}): table v002 and the assessment facts "
                                        f"disagree; see {out / ASSESS_RECON_NAME}. No score file is written")

    files = {}
    for (run_id, epoch), ev in evaluated.items():
        name = f"{run_id}/assessment_per_basin_epoch{epoch:03d}.json"
        files[f"{run_id}:{epoch}"] = {"file": name, "results_sha256": ev["results_sha256"],
                                      "sha256": sc._write_new(out / name, {"run_id": run_id, "epoch": epoch,
                                                                           "period": PERIOD, "water_year": awy,
                                                                           "rows": ev["rows"]})}
    roles_out = {}
    for role, info in sorted(picked["roles"].items()):
        key = (info["run_id"], info["epoch"])
        roles_out[role] = {**info, "per_basin": files[f"{key[0]}:{key[1]}"],
                           "statistics": role_statistics(evaluated[key]["rows"])}
    summary = {
        "schema": "flashnh_wy_rotation_assessment_scores", "schema_version": 1,
        "scorer_version": sc.SCORER_VERSION, "assessment_version": ASSESSMENT_VERSION, "spec_sha256": spec_sha,
        "cycle": int(cycle), "period": PERIOD, "water_year": awy, "s_year": awy in S_YEARS,
        "sealing": sealing_info, "presentation_list": presentation,
        "inputs_manifest_sha256": (sc.sha256_file(inputs / INPUTS_MANIFEST_NAME)
                                   if (inputs / INPUTS_MANIFEST_NAME).is_file() else None),
        "checkpoint_facts_sha256": picked["facts_sha256"], "pick_records": picked["pick_records"],
        "stage_c_unlock_evidence": {k: [list(e) for e in u.evidence] for k, u in picked["unlocks"].items()},
        "stage_b_unlock_evidence": {k: [list(e) for e in r["unlock_b"].evidence] for k, r in runs.items()},
        "run_receipts": {k: {"receipt_sha256": r["inp"]["receipt_sha256"],
                             "evidence_sha256": r["inp"]["evidence_sha256"],
                             "nh_run_dir": str(r["inp"]["nh_run_dir"])} for k, r in runs.items()},
        "facts_sha256": sc.sha256_file(facts_path), "round_e_reconciliation_sha256": sc.sha256_file(
            out / ASSESS_RECON_NAME),
        "flood_n_eligible": facts_record["n_eligible"], "flood_eligible_fraction": facts_record["eligible_fraction"],
        "flood_low_eligibility_flag": bool(facts_record["low_eligibility_flag"]),
        "ineligible_reason_counts": facts_record.get("ineligible_reason_counts"),
        "n_population": len(population),
        "population_sha256": population_sha256(population),
        "population_basin_ids": sorted(map(str, population)),
        "gates": {"G1_missing_explained": sorted(missing), "G1_n_scored_or_area_excluded": len(expected),
                  "G2_nonfinite_predictions": 0, "G3_area_excluded": area_ref, "G4_identical_to_facts": True},
        "evaluations": [{"run_id": k[0], "epoch": k[1]} for k in order],
        "roles": roles_out,
    }
    sc._write_new(out / ASSESS_SCORES_NAME, summary)
    return summary


# ---------------------------------------------------------------------------- comparison (spec §4)

def _load_assessment(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    s = sc._read_json(path, "assessment scores")
    if s.get("schema") != "flashnh_wy_rotation_assessment_scores" or s.get("spec_sha256") != sc.SPEC_SHA256 \
            or s.get("period") != PERIOD:
        raise WyRotationAssessmentError(f"{path}: not an assessment score file of spec {sc.SPEC_SHA256[:12]}")
    rows = {}
    for role, info in s["roles"].items():
        f = Path(path).parent / info["per_basin"]["file"]
        if sc.sha256_file(f) != info["per_basin"]["sha256"]:
            raise WyRotationAssessmentError(f"{f}: sha256 differs from the one {path} cites")
        rows[role] = sc._read_json(f, "assessment per-basin rows")["rows"]
    return s, rows


def _improved(d: np.ndarray, direction: str) -> np.ndarray:
    return d > 0 if direction == "higher" else d < 0


def population_sha256(population: Sequence[str]) -> str:
    """sha256 of the sorted basin ids, one per line (LF), UTF-8."""
    import hashlib

    return hashlib.sha256("".join(f"{b}\n" for b in sorted(map(str, population))).encode("utf-8")).hexdigest()


def _paired(arm_rows, base_rows, metric: str) -> tuple[list[tuple], dict[str, int]]:
    direction, flood_only = METRICS[metric]
    base = {r["basin_id"]: r for r in base_rows}
    arm_basins = {a["basin_id"] for a in arm_rows}
    pairs, dropped = [], {"not_in_both": 0, "flood_ineligible": 0, "undefined": 0}
    for a in arm_rows:
        b = base.get(a["basin_id"])
        if b is None:
            dropped["not_in_both"] += 1
            continue
        if flood_only and not (a["flood_eligible"] and b["flood_eligible"]):
            dropped["flood_ineligible"] += 1
            continue
        va, vb = a.get(metric), b.get(metric)
        if va is None or vb is None or not (np.isfinite(va) and np.isfinite(vb)):
            dropped["undefined"] += 1
            continue
        d = abs(va) - abs(vb) if direction == "abs" else va - vb
        pairs.append((a["basin_id"], int(a["water_year"]), int(a["cycle"]), float(d), a.get("obs_var_mm_h")))
    dropped["not_in_both"] += sum(1 for b in base if b not in arm_basins)
    return pairs, dropped


def bootstrap_median_ci(basins: Sequence[str], d: np.ndarray, *, population: Sequence[str],
                        seed: int = BOOTSTRAP_SEED, n_boot: int = N_BOOT) -> Optional[dict[str, Any]]:
    """Basin bootstrap (spec §4c, erratum 2026-11-17): resample the whole
    population (all 2,307 basins in the campaign) with replacement, a drawn
    basin bringing all its remaining basin-years (undefined or ineligible
    ones were already dropped in pairs); a drawn basin with no remaining
    basin-years contributes nothing. Statistic = median over the resampled
    basin-years. Percentiles 2.5/97.5 of the resampled pooled medians. A
    fresh ``default_rng(seed)`` per call. A resample that draws only basins
    without basin-years has no median; it is counted in ``n_empty`` and left
    out of the percentiles."""
    if len(d) == 0:
        return None
    pop = sorted(set(map(str, population)))
    index = {b: i for i, b in enumerate(pop)}
    outside = sorted({b for b in basins if b not in index})
    if outside:
        raise WyRotationAssessmentError(f"bootstrap: paired basins outside the population: {outside[:5]}")
    bidx = np.array([index[b] for b in basins], dtype=np.int64)
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    nb = len(pop)
    stats = np.full(n_boot, np.nan, dtype=np.float64)
    for i in range(n_boot):
        weights = np.bincount(rng.integers(0, nb, nb), minlength=nb)[bidx]
        if weights.sum():
            stats[i] = np.median(np.repeat(d, weights))
    ok = stats[np.isfinite(stats)]
    return {"interval": [float(np.percentile(ok, p)) for p in BOOT_PERCENTILES] if ok.size else None,
            "n_resamples": int(n_boot), "n_empty": int(n_boot - ok.size), "n_population_basins": nb}


def _variance_thresholds(base_rows_by_cycle: Mapping[int, list[dict]]) -> dict[int, Optional[float]]:
    """Per water year, the 10th percentile of observed variance (mm/h) over the
    basins scored that year (decision Q4, as built: per-year, ddof 0, strictly below is out)."""
    out = {}
    for rows in base_rows_by_cycle.values():
        if not rows:
            continue
        wy_ = int(rows[0]["water_year"])
        v = _finite(r.get("obs_var_mm_h") for r in rows)
        out[wy_] = float(np.percentile(v, S_VARIANCE_PERCENTILE)) if v.size else None
    return out


def _summarise(pairs: list[tuple], direction: str, cycles: Sequence[int],
               population: Sequence[str]) -> dict[str, Any]:
    if not pairs:
        return {"n_pairs": 0, "pooled_median": None, "fraction_improved": None, "per_cycle": {},
                "per_cycle_median_min": None, "per_cycle_median_max": None,
                "k5_sign_agrees_with_pooled_median": None, "n_cycles_median_on_better_side": None,
                "n_cycles": 0, "bootstrap_ci": None, "bootstrap": None}
    d = np.array([p[3] for p in pairs], dtype=np.float64)
    per_cycle = {}
    for c in cycles:
        dc = np.array([p[3] for p in pairs if p[2] == c], dtype=np.float64)
        if dc.size:
            wy_ = next(p[1] for p in pairs if p[2] == c)
            per_cycle[str(c)] = {"water_year": wy_, "n_pairs": int(dc.size), "median": float(np.median(dc)),
                                 "fraction_improved": float(_improved(dc, direction).mean())}
    meds = np.array([v["median"] for v in per_cycle.values()], dtype=np.float64)
    pooled = float(np.median(d))
    boot = bootstrap_median_ci([p[0] for p in pairs], d, population=population)
    return {"n_pairs": int(d.size), "pooled_median": pooled,
            "fraction_improved": float(_improved(d, direction).mean()), "per_cycle": per_cycle,
            "per_cycle_median_min": float(meds.min()), "per_cycle_median_max": float(meds.max()),
            # spec §4c "k/5": cycles whose median has the sign of the pooled median (np.sign; 0 matches only 0)
            "k5_sign_agrees_with_pooled_median": int((np.sign(meds) == np.sign(pooled)).sum()),
            # a second, differently defined count (the draft Q6 definition; kept by decision Q6); not the spec's k/5
            "n_cycles_median_on_better_side": int(_improved(meds, direction).sum()),
            "n_cycles": int(meds.size), "bootstrap_ci": boot["interval"] if boot else None, "bootstrap": boot}


def compare_assessment(score_paths: Sequence, output_dir, *, require_all_cycles: bool = True) -> dict[str, Any]:
    """C1-C4 (spec §4b) for every metric of :data:`METRICS`, in three
    variants (all basin-years; S-years WY2021-2023; S-variance), with the
    addendum headline (pooled median + the per-cycle medians with their min
    and max), coverage, labels, λ trade-off view, hydrograph basin selection
    and reference scales. Numbers only: no verdict. Written once."""
    loaded = [_load_assessment(Path(p)) for p in score_paths]
    cycles = sorted(int(s["cycle"]) for s, _ in loaded)
    if len(set(cycles)) != len(cycles):
        raise WyRotationAssessmentError(f"two score files for one cycle: {cycles}")
    if require_all_cycles and cycles != list(range(1, sc.N_CYCLES + 1)):
        raise WyRotationAssessmentError(f"cycles {cycles}: the comparison needs all {sc.N_CYCLES} cycles "
                                        "(require_all_cycles)")
    presentation = {json.dumps(s.get("presentation_list"), sort_keys=True) for s, _ in loaded}
    if len(presentation) != 1:
        raise WyRotationAssessmentError("the cycles were scored under different presentation lists")
    pops = {s.get("population_sha256") for s, _ in loaded}
    if len(pops) != 1:
        raise WyRotationAssessmentError("the cycles were scored on different basin populations")
    population = list(loaded[0][0]["population_basin_ids"])
    if population_sha256(population) != pops.pop() or len(population) != int(loaded[0][0]["n_population"]):
        raise WyRotationAssessmentError("the recorded population list does not match its sha256 / size")
    roles_rows: dict[str, dict[int, list[dict]]] = {}
    for s, rows in loaded:
        for role, r in rows.items():
            roles_rows.setdefault(role, {})[int(s["cycle"])] = r
    thresholds = _variance_thresholds(roles_rows.get("base_nse", {}))

    def variant_filter(name: str, p: tuple) -> bool:
        if name == "all":
            return True
        if name == "s_years":
            return p[1] in S_YEARS
        t = thresholds.get(p[1])
        return t is not None and p[4] is not None and np.isfinite(p[4]) and p[4] >= t

    results: dict[str, Any] = {}
    c1_pairs = None
    for cname, cdef in COMPARISONS.items():
        results[cname] = {"arm": cdef["arm"], "base": cdef["base"], "kind": cdef["kind"], "metrics": {}}
        for metric, (direction, flood_only) in METRICS.items():
            pairs, dropped = [], {}
            for c in cycles:
                a = roles_rows.get(cdef["arm"], {}).get(c)
                b = roles_rows.get(cdef["base"], {}).get(c)
                if a is None or b is None:
                    raise WyRotationAssessmentError(f"cycle {c}: role {cdef['arm']} or {cdef['base']} not scored")
                p, dr = _paired(a, b, metric)
                pairs.extend(p)
                for k, v in dr.items():
                    dropped[k] = dropped.get(k, 0) + v
            entry = {"direction": direction, "flood_only": flood_only,
                     "difference": "|arm| - |base|" if direction == "abs" else "arm - base",
                     "dropped_pairs": dropped, "variants": {}}
            for vname in ("all", "s_years", "s_variance"):
                entry["variants"][vname] = _summarise([p for p in pairs if variant_filter(vname, p)], direction,
                                                      cycles, population)
            results[cname]["metrics"][metric] = entry
            if cname == "C1" and metric == "q98_nrmse":
                c1_pairs = pairs

    headline = {m: {k: results["C1"]["metrics"][m]["variants"]["all"][k]
                    for k in ("n_pairs", "pooled_median", "per_cycle", "per_cycle_median_min",
                              "per_cycle_median_max", "fraction_improved", "k5_sign_agrees_with_pooled_median",
                              "n_cycles_median_on_better_side", "n_cycles", "bootstrap_ci")}
                for m in ("q98_nrmse", "nse", "pbias_below_q98")}
    tradeoff = {f"{lam:g}": {rule: {m: results[f"C4_l{lam:g}_{rule}"]["metrics"][m]["variants"]["all"][
        "pooled_median"] for m in ("q98_nrmse", "nse", "pbias_below_q98")} for rule in sc.PICK_RULES}
                for lam in sc.LAMBDA_GRID}
    hydro = []
    if c1_pairs:
        d = np.array([p[3] for p in c1_pairs], dtype=np.float64)
        by_cycle = {int(s["cycle"]): s for s, _ in loaded}
        for q in HYDROGRAPH_PERCENTILES:
            target = float(np.percentile(d, q))
            p = min(c1_pairs, key=lambda x: (abs(x[3] - target), x[0], x[1]))
            roles = by_cycle[p[2]]["roles"]
            hydro.append({"percentile": q, "target_d": target, "basin_id": p[0], "water_year": p[1], "cycle": p[2],
                          "d_q98_nrmse": p[3],
                          "baseline": {k: roles["base_flood"][k] for k in ("run_id", "epoch")},
                          "arm2": {k: roles["magw_flood"][k] for k in ("run_id", "epoch", "lambda")}})
    coverage = {str(s["cycle"]): {
        "water_year": s["water_year"], "s_year": s["s_year"], "n_population": s["n_population"],
        "missing_explained": s["gates"]["G1_missing_explained"], "area_excluded": s["gates"]["G3_area_excluded"],
        "n_scored": s["roles"]["base_nse"]["statistics"]["n_scored"], "flood_n_eligible": s["flood_n_eligible"],
        "flood_eligible_fraction": s["flood_eligible_fraction"],
        "flood_low_eligibility_flag": s["flood_low_eligibility_flag"],
        "ineligible_reason_counts": s["ineligible_reason_counts"],
        "picks": {r: {k: v[k] for k in ("run_id", "epoch", "lambda")} for r, v in s["roles"].items()},
        "per_role_statistics": {r: v["statistics"] for r, v in s["roles"].items()}} for s, _ in loaded}
    record = {
        "schema": "flashnh_wy_rotation_assessment_comparison", "schema_version": 1,
        "assessment_version": ASSESSMENT_VERSION, "spec_sha256": sc.SPEC_SHA256, "cycles": cycles,
        "score_files": {str(s["cycle"]): {"path": str(Path(p)), "sha256": sc.sha256_file(p)}
                        for (s, _), p in zip(loaded, score_paths)},
        "presentation_list": loaded[0][0].get("presentation_list"),
        "population": {"n_basins": len(population), "sha256": population_sha256(population)},
        "definitions": {
            "paired_difference": "per basin-year, arm minus base (|arm| - |base| for signed-bias metrics)",
            "pooled_median": "median over basin-years of all cycles",
            "k5_sign_agrees_with_pooled_median": "spec §4c k/5: cycles whose per-cycle median difference has the "
                                                 "same sign as the pooled median (np.sign; 0 matches only 0)",
            "n_cycles_median_on_better_side": "cycles whose per-cycle median difference is on the better side of 0 "
                                              "(a second count, reported alongside; not the spec's k/5)",
            "bootstrap": f"{N_BOOT} resamples of all population basins with replacement (spec §4c, erratum "
                         f"2026-11-17), default_rng({BOOTSTRAP_SEED}) fresh per comparison/metric/variant, a drawn "
                         "basin brings all its remaining basin-years and one with none contributes nothing; "
                         "2.5/97.5 percentiles of the resampled pooled median",
            "s_years": list(S_YEARS),
            "s_variance": "basin-years at or above the 10th percentile of observed variance (mm/h, ddof 0) of "
                          "their water year (decision Q4)",
            "flood_metrics": "flood-eligible basin-years only; undefined or ineligible pairs dropped in pairs"},
        "s_variance_thresholds_mm2_per_h2": {str(k): v for k, v in sorted(thresholds.items())},
        "reference_scales": {**REFERENCE_SCALES,
                             "note": "reference scales only (addendum 2026-11-18); not a decision rule"},
        "headline_C1": headline, "lambda_tradeoff_pooled_median": tradeoff,
        "hydrograph_selection": {"metric": "C1 paired difference of q98_nrmse, all basin-years (decision Q14)",
                                 "plotting_built": False, "basins": hydro},
        "coverage": coverage, "comparisons": results,
    }
    out = Path(output_dir)
    sc._write_new(out / COMPARISON_JSON, record)
    sc._write_bytes_once(out / COMPARISON_MD, render_markdown(record).encode("utf-8"))
    return record


def _fmt(x, nd: int = 4) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_markdown(record: Mapping[str, Any]) -> str:
    """Numbers-only tables (spec §4e, addendum 2026-11-18)."""
    lines = ["# WY-rotation assessment-year comparison (stage C)", "",
             "Numbers only; no verdict (addendum 2026-11-18). Reference scales: "
             f"ΔNSE {record['reference_scales']['delta_nse']}, guard |PBIAS below Q98| "
             f"+{record['reference_scales']['guard_abs_pbias_below_q98_pp']} pp.", "",
             "## Headline: C1 (arm-2 flood pick vs baseline flood pick)", "",
             "k/5 = cycles whose median has the sign of the pooled median (spec §4c); "
             "'better side' = cycles whose median is on the better side of 0.", "",
             "| metric | pooled median d | 95% basin bootstrap | per-cycle medians | min | max | k/5 sign agrees | "
             "cycles on better side | fraction improved | n |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m, h in record["headline_C1"].items():
        per = ", ".join(f"C{c} (WY{v['water_year']}): {_fmt(v['median'])}" for c, v in h["per_cycle"].items())
        ci = h["bootstrap_ci"]
        lines.append(f"| {m} | {_fmt(h['pooled_median'])} | {'–' if ci is None else f'[{_fmt(ci[0])}, {_fmt(ci[1])}]'}"
                     f" | {per} | {_fmt(h['per_cycle_median_min'])} | {_fmt(h['per_cycle_median_max'])} | "
                     f"{h['k5_sign_agrees_with_pooled_median']}/{h['n_cycles']} | "
                     f"{h['n_cycles_median_on_better_side']}/{h['n_cycles']} | {_fmt(h['fraction_improved'], 3)} | "
                     f"{h['n_pairs']} |")
    for cname, c in record["comparisons"].items():
        lines += ["", f"## {cname}: {c['arm']} vs {c['base']} ({c['kind']})", "",
                  "| metric | variant | pooled median d | 95% CI | min/max per-cycle | k/5 sign agrees | "
                  "cycles on better side | fraction improved | n | dropped |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m, e in c["metrics"].items():
            for v, s in e["variants"].items():
                ci = s["bootstrap_ci"]
                lines.append(
                    f"| {m} | {v} | {_fmt(s['pooled_median'])} | "
                    f"{'–' if ci is None else f'[{_fmt(ci[0])}, {_fmt(ci[1])}]'} | "
                    f"{_fmt(s['per_cycle_median_min'])} / {_fmt(s['per_cycle_median_max'])} | "
                    f"{s['k5_sign_agrees_with_pooled_median']}/{s['n_cycles']} | "
                    f"{s['n_cycles_median_on_better_side']}/{s['n_cycles']} | {_fmt(s['fraction_improved'], 3)} | "
                    f"{s['n_pairs']} | "
                    f"{e['dropped_pairs'] if v == 'all' else ''} |")
    lines += ["", "## λ trade-off (C4 pooled median d, each λ's own picks vs the same-rule baseline pick)", "",
              "| λ | rule | q98_nrmse | nse | pbias_below_q98 |", "|---|---|---|---|---|"]
    for lam, rules in record["lambda_tradeoff_pooled_median"].items():
        for rule, v in rules.items():
            lines.append(f"| {lam} | {rule} | {_fmt(v['q98_nrmse'])} | {_fmt(v['nse'])} | "
                         f"{_fmt(v['pbias_below_q98'])} |")
    lines += ["", "## Coverage", "", "| cycle | WY | S-year | scored | missing | area-excluded | flood-eligible | "
              "low-eligibility flag |", "|---|---|---|---|---|---|---|---|"]
    for c, v in record["coverage"].items():
        lines.append(f"| {c} | {v['water_year']} | {v['s_year']} | {v['n_scored']} | {len(v['missing_explained'])} | "
                     f"{len(v['area_excluded'])} | {v['flood_n_eligible']} | {v['flood_low_eligibility_flag']} |")
    lines += ["", "## Hydrograph basins (selection only; plotting not built)", ""]
    for h in record["hydrograph_selection"]["basins"]:
        lines.append(f"- p{h['percentile']}: basin {h['basin_id']} WY{h['water_year']} (cycle {h['cycle']}), "
                     f"d = {_fmt(h['d_q98_nrmse'])}")
    return "\n".join(lines) + "\n"
