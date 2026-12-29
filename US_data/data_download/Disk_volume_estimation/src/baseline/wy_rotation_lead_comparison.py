"""Fair comparison of lead times on one test year (lead-time pilot; rules in the
decision log, 2026-12-28, "Lead-time experiment").

Everything is compared by target time, on the water-year grid of the 6 h event
scores, with that work's event functions and frozen flood levels:

* **Same hours.** An hour counts only if it is admitted at every lead compared.
  Every other hour is missing for observations and predictions alike, so the
  first hours of the year (up to the longest lead) fall out by themselves.
* **Same floods.** Observed floods are built once, from the package's 6 h target
  on the shared hours. Where a prediction paired with a flood touches missing
  hours, the 6 h rules drop the pair. Here a flood dropped at any one lead, pick
  or tolerance is dropped everywhere, with its predicted partner, so every lead
  is judged on one flood list.
* **Timing.** Start error = predicted minus observed first hour at the flood
  level; warning time = lead minus start error; both from the pairs of the 6 h
  tolerance. Missed floods stay in every distribution as their own group.
* **Persistence** (the last flow known at the issue time, held for the lead) is
  a reference only and does not influence the flood list.

One test year gives no conclusion about lead time; :data:`NO_CONCLUSION` goes
into every output. Cycles are scored one by one and pooled by
:func:`summarise`, so further rotations need no new code.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import nh_raw_space_evaluation as nre
from . import wy_rotation_assessment as wa
from . import wy_rotation_event_scores as es
from . import wy_rotation_lead_scoring as ls
from . import wy_rotation_runs as rot
from . import wy_rotation_scoring as sc
from .nh_raw_space_evaluation import raw_space_metrics
from .units import runoff_mm_per_h_to_discharge_m3s

SCHEMA = "flashnh_wy_rotation_lead_comparison_v1"
BASELINE_LEAD = ls.BASELINE_LEAD
TOLERANCES = (6, 3, 1)  # h; 6 is the matching tolerance of the 6 h event scores
MAIN_TAU = es.MATCH_TAU_H
LINES = es.LINES
PERSISTENCE = "persistence"
MODELS = (*ls.RULES, PERSISTENCE)
EARLY_LIMIT_H = 6  # an alarm "in time" is "too early" beyond this, at every lead; not the matching tolerance
SMALL_CELL = 30  # fewer floods than this in any cycle: counts only (frozen 6 h rule)
NO_CONCLUSION = ("Test of the procedure on {n} test year{s}. It gives no conclusion about lead time: "
                 "that needs all five rotations.")

TIME_BINS = ((-math.inf, -13, "more than 12 h early"), (-12, -7, "7-12 h early"), (-6, -4, "4-6 h early"),
             (-3, -1, "1-3 h early"), (0, 0, "same hour"), (1, 3, "1-3 h late"), (4, 6, "4-6 h late"),
             (7, 12, "7-12 h late"), (13, math.inf, "more than 12 h late"))
WARNING_BINS = ((-math.inf, -1, "alarm after the crossing"), (0, 0, "0 h"), (1, 2, "1-2 h"), (3, 5, "3-5 h"),
                (6, 12, "6-12 h"), (13, 30, "13-30 h"), (31, math.inf, "more than 30 h"))
SIZE_BINS = ((-math.inf, -0.5, "more than 50 % too low"), (-0.5, -0.25, "25-50 % too low"),
             (-0.25, 0.0, "0-25 % too low"), (0.0, 0.25, "0-25 % too high"), (0.25, 0.5, "25-50 % too high"),
             (0.5, math.inf, "more than 50 % too high"))
MISSED = "missed"

FLOOD_FIELDS = ("cycle", "line", "basin", "flood", "start_h", "end_h", "peak_h", "peak_m3s", "model", "lead",
                "hit_6h", "hit_3h", "hit_1h", "saved_pair_3h", "saved_pair_1h", "start_error_h", "warning_h",
                "peak_time_error_h", "peak_size_error")
ALARM_FIELDS = ("cycle", "line", "basin", "model", "lead", "start_h", "false_6h", "false_3h", "false_1h")
NSE_FIELDS = ("cycle", "basin", "model", "lead", "nse")


class LeadComparisonError(ls.LeadScoringError):
    """The leads cannot be compared fairly, or a saved 6 h number is not reproduced."""


# ---------------------------------------------------------------------------- matching

def match_basin(obs_events: Sequence[tuple], sim_events: Sequence[tuple], otouch: Sequence[bool],
                stouch: Sequence[bool], tau: int = MAIN_TAU, drop: frozenset = frozenset()) -> dict[str, Any]:
    """Pairs, misses and false alarms at tolerance ``tau`` under the 6 h rules
    (``es.match_events``; a pair touching a gap is dropped whole; unmatched
    events touching a gap are dropped). Floods in ``drop`` are taken out
    together with their predicted partner at this tolerance; ``compare_cycle``
    also takes that partner out at the tighter tolerances."""
    pairs = es.match_events(obs_events, sim_events, tau)
    kept = [(i, j) for i, j in pairs if not otouch[i] and not stouch[j] and i not in drop]
    po, ps = {i for i, _ in pairs}, {j for _, j in pairs}
    return {"pairs": kept, "all_pairs": pairs,
            "miss": [i for i in range(len(obs_events)) if not otouch[i] and i not in po and i not in drop],
            "false": [j for j in range(len(sim_events)) if not stouch[j] and j not in ps],
            "gap_dropped": sorted(i for i, j in pairs if stouch[j] and not otouch[i])}


def persistence_grid(known: np.ndarray, lead: int) -> np.ndarray:
    """For every target hour, the last observation at or before the issue time (target minus ``lead``)."""
    known = np.asarray(known, dtype=np.float64)
    last = np.maximum.accumulate(np.where(np.isfinite(known), np.arange(known.size), -1))
    filled = np.where(last >= 0, known[np.maximum(last, 0)], np.nan)
    out = np.full(known.size, np.nan)
    if lead < known.size:
        out[lead:] = filled[:known.size - lead]
    return out


# ---------------------------------------------------------------------------- reference observations

@dataclass
class Reference:
    """Observations every lead is compared with. ``basins[b]``: ``grid`` (the
    6 h admitted observations, m3/s), ``known`` (all observations of the year,
    for persistence), ``area_km2``, ``lines`` ({line: flood level or None})
    and ``frozen`` (the frozen 6 h record). ``population``: every basin of the
    frozen events, scored or not; the resampling draws from these, as in the 6 h scores."""
    cycle: int
    water_year: int
    grid_first: np.datetime64
    n_hours: int
    source: str
    population: tuple[str, ...]
    basins: dict[str, dict[str, Any]] = field(default_factory=dict)


def _new_reference(frozen_events: Mapping[str, Any], source: str) -> Reference:
    fe = frozen_events
    first, n = es.water_year_grid(int(fe["water_year"]))
    if int(fe["lead_hours"]) != BASELINE_LEAD or int(fe["n_grid_hours"]) != n:
        raise LeadComparisonError("the frozen observed events are not the 6 h ones of this water year")
    return Reference(int(fe["cycle"]), int(fe["water_year"]), first, n, source,
                     tuple(sorted(fe["basins"])))


def _reference_basin(f: Mapping[str, Any], grid, known) -> dict[str, Any]:
    return {"grid": grid, "known": known, "area_km2": float(f["area_km2"]), "frozen": f,
            "lines": {l: (None if f["lines"].get(l) is None else float(f["lines"][l]["T_m3s"])) for l in LINES}}


def reference_from_package(*, frozen_events: Mapping[str, Any], package_root, baseline_spec: ls.LeadSpec,
                           population: Sequence[str], project_root=None) -> Reference:
    """Reference observations read from the package exactly as the event freeze
    did; each basin must reproduce its frozen fingerprint, gaps and floods."""
    if baseline_spec.lead_hours != BASELINE_LEAD or baseline_spec.cycle != int(frozen_events["cycle"]):
        raise LeadComparisonError("the reference needs the 6 h contract of the frozen cycle")
    fe, root, allowed = frozen_events, Path(str(package_root)), set(population)
    sealing = nre.parse_rotation_sealing(
        {nre.SPLIT_CONTRACT_CONFIG_KEY: str(baseline_spec.contract_path),
         nre.ROTATION_CYCLE_CONFIG_KEY: baseline_spec.cycle}, project_root=project_root)
    info = wa.check_assessment_sealing(sealing, cycle=baseline_spec.cycle, project_root=project_root)
    if info != fe["sealing"]:
        raise LeadComparisonError("the 6 h sealing differs from the frozen one")
    gaps, _sha = sc.load_package_gap_timestamps(root)
    history = sc.history_valid_mask(sealing, gaps, seq_length=int(fe["seq_length"]), period=ls.PERIOD)
    if history.info != fe["history_mask"]:
        raise LeadComparisonError("the history mask rebuilt from the package differs from the frozen one")
    ref = _new_reference(fe, "package")
    for b, f in sorted(fe["basins"].items()):
        if f["status"] != es.STATUS_SCORED:
            continue
        if b not in allowed:
            raise LeadComparisonError(f"basin {b} is not in the development population; its record is not opened")
        grid, _gaps, _obs = es._frozen_package_obs(b, f, root, sealing, history, ref.grid_first, ref.n_hours,
                                                   BASELINE_LEAD, es.YEAR_START_HOURS_ARE_GAP)
        dates, values = rot.read_admissible_period_targets(rot.package_series_path(root, b), sealing=sealing,
                                                           target=baseline_spec.target, period=ls.PERIOD)
        ok = np.isfinite(values)
        idx = es.grid_index(dates[ok], grid_first=ref.grid_first, n_hours=ref.n_hours, lead_hours=BASELINE_LEAD)
        known = es.place_on_grid(idx, runoff_mm_per_h_to_discharge_m3s(values[ok], f["area_km2"]), ref.n_hours)
        ref.basins[b] = _reference_basin(f, grid, known)
    return ref


def reference_from_series(series: Mapping[str, tuple], *, frozen_events: Mapping[str, Any]) -> Reference:
    """Reference taken from a 6 h result file instead of the package, for dry runs
    where the package is not at hand. Its observations carry the result file's
    rounding, so no reported number may come from it (``source`` says so)."""
    ref = _new_reference(frozen_events, "6 h result file (dry run only)")
    for b, f in sorted(frozen_events["basins"].items()):
        if f["status"] != es.STATUS_SCORED or b not in series:
            continue
        _area, dates, obs, _sim = series[b]
        idx = es.grid_index(dates, grid_first=ref.grid_first, n_hours=ref.n_hours, lead_hours=BASELINE_LEAD)
        grid = es.place_on_grid(idx, obs, ref.n_hours)
        ref.basins[b] = _reference_basin(f, grid, grid)
    return ref


# ---------------------------------------------------------------------------- 6 h regression check

_OBS_DEPENDENT = ("fa_ratio", "hits")  # exact only against package observations


def check_baseline(series: Mapping[str, tuple], ref: Reference, saved_evaluation: Mapping[str, Any],
                   saved_median_nse: float) -> dict[str, Any]:
    """The 6 h model alone, on its own hours, must give the saved numbers: every
    basin's hits, misses, false alarms and timing at both flood levels, and the
    median NSE. Raises on the first kind of difference; nothing is compared after a failure."""
    exact = ref.source == "package"
    bad, totals = [], {l: [0, 0, 0] for l in LINES}
    saved = saved_evaluation["per_basin"]
    if set(series) != set(saved) or set(series) != set(ref.basins):
        raise LeadComparisonError("6 h check: the scored basins differ from the saved ones")
    for b, (area, dates, _obs, sim) in sorted(series.items()):
        r = ref.basins[b]
        f = r["frozen"]
        if area != r["area_km2"]:
            bad.append((b, "area"))
            continue
        idx = es.grid_index(dates, grid_first=ref.grid_first, n_hours=ref.n_hours, lead_hours=BASELINE_LEAD)
        if es._index_sha256(idx) != f["admitted_index_sha256"]:
            bad.append((b, "hours"))
            continue
        gaps = [tuple(g) for g in f["bad_runs"]]
        sim_grid = es.place_on_grid(idx, sim, ref.n_hours)
        for l in LINES:
            fl, sv = f["lines"].get(l), saved[b].get(l)
            if fl is None or sv is None:
                if (fl is None) != (sv is None):
                    bad.append((b, l))
                continue
            got = json.loads(json.dumps(es.score_basin_year(r["grid"], sim_grid, fl["T_m3s"], fl["events"],
                                                            fl["gap_touch"], gaps)))
            events = [tuple(e) for e in fl["events"]]
            sims = es.build_events(sim_grid, fl["T_m3s"])
            mine = match_basin(events, sims, fl["gap_touch"], es.touches_gap(sims, gaps))
            same = all(got[k] == sv[k] for k in sv if exact or k not in _OBS_DEPENDENT)
            same &= [h[:6] for h in got["hits"]] == [h[:6] for h in sv["hits"]]
            same &= [list(p) for p in mine["pairs"]] == [h[:2] for h in sv["hits"]]
            same &= mine["miss"] == sv["miss_obs"] and len(mine["false"]) == sv["F"]
            if not same:
                bad.append((b, l))
            for k, name in enumerate("HMF"):
                totals[l][k] += got[name]
    nse = [raw_space_metrics(s[2], s[3])["nse"] for _b, s in sorted(series.items())]
    med = float(np.median([v for v in nse if math.isfinite(v)]))
    if bad:
        raise LeadComparisonError(f"6 h check failed: {len(bad)} basin results differ from the saved ones: {bad[:5]}")
    if not (med == saved_median_nse if exact else math.isclose(med, saved_median_nse, rel_tol=1e-12)):
        raise LeadComparisonError(f"6 h check failed: median NSE {med!r}, saved {saved_median_nse!r}")
    return {"passed": True, "reference": ref.source, "n_basins": len(series), "hits_misses_false": totals,
            "median_nse": med, "saved_median_nse": float(saved_median_nse)}


# ---------------------------------------------------------------------------- one cycle

def compare_cycle(series: Mapping[tuple[int, str], Mapping[str, tuple]], ref: Reference) -> dict[str, Any]:
    """Score all leads of one cycle on shared hours and one flood list.

    ``series[(lead, pick)]`` = ``{basin: (area, issue dates, obs, sim)}``. Returns the
    tables ``floods``, ``alarms`` (false alarms) and ``nse`` and ``meta``."""
    leads = sorted({k[0] for k in series})
    if BASELINE_LEAD not in leads or set(series) != {(l, r) for l in leads for r in ls.RULES}:
        raise LeadComparisonError(f"every lead needs both picks, and 6 h must be among them; got {sorted(series)}")
    want = set(ref.basins)
    for key, s in series.items():
        if set(s) != want:
            raise LeadComparisonError(f"{key}: scored basins differ from the 6 h ones: {sorted(set(s) ^ want)[:5]}")
    cyc = ref.cycle
    floods, alarms, nse_rows, dropped = [], [], [], []
    max_area_diff = 0.0
    own_hours = {l: 0 for l in leads}
    shared_total = no_shared = persistence_missing = 0
    counts = {l: {"own_6h_hours": 0, "shared_hours": 0, "touching_missing_hours": 0, "dropped_everywhere": 0,
                  "compared": 0, "persistence_extra_drops": 0} for l in LINES}
    for b in sorted(want):
        r = ref.basins[b]
        atol = float(runoff_mm_per_h_to_discharge_m3s(es.OBS_GRID_ATOL_MM_H, r["area_km2"]))
        grids, shared, checks = {}, np.isfinite(r["grid"]), []
        for (lead, rule), s in series.items():
            area, dates, obs, sim = s[b]
            max_area_diff = max(max_area_diff, abs(area / r["area_km2"] - 1.0))
            idx = es.grid_index(dates, grid_first=ref.grid_first, n_hours=ref.n_hours, lead_hours=lead)
            have = np.zeros(ref.n_hours, dtype=bool)
            have[idx] = True
            shared &= have
            grids[(rule, lead)] = es.place_on_grid(idx, sim, ref.n_hours)
            checks.append((lead, rule, es.place_on_grid(idx, obs, ref.n_hours)))
            if rule == ls.RULES[0]:
                own_hours[lead] += int(idx.size)
        for lead, rule, g in checks:
            if not np.isclose(g[shared], r["grid"][shared], rtol=es.OBS_GRID_RTOL, atol=atol).all():
                raise LeadComparisonError(f"basin {b}: the {lead} h ({rule}) result file holds other observations "
                                          "at the same target hours")
        for lead in leads:
            grids[(PERSISTENCE, lead)] = persistence_grid(r["known"], lead)
            persistence_missing += int((shared & ~np.isfinite(grids[(PERSISTENCE, lead)])).sum())
        if any((shared & ~np.isfinite(grids[(rule, l)])).any() for l in leads for rule in ls.RULES):
            raise LeadComparisonError(f"basin {b}: a prediction is missing at a shared hour")
        shared_total += int(shared.sum())
        no_shared += int(not shared.any())
        obs_grid = np.where(shared, r["grid"], np.nan)
        for (model, lead), g in grids.items():
            grids[(model, lead)] = g = np.where(shared, g, np.nan)
            nse_rows.append({"cycle": cyc, "basin": b, "model": model, "lead": lead,
                             "nse": raw_space_metrics(obs_grid[shared], g[shared])["nse"]})
        gaps = es.grid_gap_runs(obs_grid, lead_hours=BASELINE_LEAD)
        for line in LINES:
            t, c = r["lines"][line], counts[line]
            if t is None:
                continue
            c["own_6h_hours"] += int(sum(not x for x in r["frozen"]["lines"][line]["gap_touch"]))
            obs_ev = es.build_events(obs_grid, t)
            otouch = es.touches_gap(obs_ev, gaps)
            c["touching_missing_hours"] += int(sum(otouch))
            c["shared_hours"] += len(obs_ev) - int(sum(otouch))
            sims = {k: es.build_events(g, t) for k, g in grids.items()}
            touch = {k: es.touches_gap(v, gaps) for k, v in sims.items()}
            first = {(k, tau): match_basin(obs_ev, sims[k], otouch, touch[k], tau)["gap_dropped"]
                     for k in sims for tau in TOLERANCES}
            drop = frozenset(i for (k, _t), d in first.items() if k[0] != PERSISTENCE for i in d)
            extra = {i for (k, _t), d in first.items() if k[0] == PERSISTENCE for i in d} - drop
            c["dropped_everywhere"] += len(drop)
            c["persistence_extra_drops"] += len(extra)
            dropped += [{"line": line, "basin": b, "start_h": obs_ev[i][0]} for i in sorted(drop)]
            listed = [i for i in range(len(obs_ev)) if not otouch[i] and i not in drop]
            c["compared"] += len(listed)
            for (model, lead), sim_ev in sims.items():
                out_of_list = set(range(len(obs_ev))) - set(listed) | (extra if model == PERSISTENCE else set())
                m, partners = {}, set()
                for tau in TOLERANCES:  # from wide to tight
                    m[tau] = match_basin(obs_ev, sim_ev, otouch, touch[(model, lead)], tau, drop)
                    # The alarm of a flood taken out of the list is taken out at the tighter tolerances too,
                    # where it may no longer pair and would look false.
                    partners |= {j for i, j in m[tau]["all_pairs"] if i in out_of_list}
                    m[tau]["false"] = [j for j in m[tau]["false"] if j not in partners]
                paired = {tau: dict(v["pairs"]) for tau, v in m.items()}
                for i in listed:
                    o = obs_ev[i]
                    if model == PERSISTENCE and i in extra:
                        continue
                    if model != PERSISTENCE and any((i in paired[tau]) == (i in m[tau]["miss"]) for tau in TOLERANCES):
                        raise LeadComparisonError(f"basin {b}: flood {i} is neither one hit nor one miss at {lead} h")
                    row = {"cycle": cyc, "line": line, "basin": b, "flood": i, "start_h": o[0], "end_h": o[1],
                           "peak_h": o[2], "peak_m3s": o[3], "model": model, "lead": lead, "start_error_h": None, "warning_h": None, "peak_time_error_h": None,
                           "peak_size_error": None, "saved_pair_3h": 0, "saved_pair_1h": 0}
                    for tau in TOLERANCES:
                        row[f"hit_{tau}h"] = int(i in paired[tau])
                    j = paired[MAIN_TAU].get(i)
                    if j is not None:
                        s = sim_ev[j]
                        slack = es.match_slack(o, s)
                        row.update(start_error_h=s[0] - o[0], warning_h=lead - (s[0] - o[0]),
                                   peak_time_error_h=s[2] - o[2], peak_size_error=(s[3] - o[3]) / o[3],
                                   saved_pair_3h=int(slack - 6 >= 1), saved_pair_1h=int(slack - 10 >= 1))
                    floods.append(row)
                for j in sorted(set().union(*(v["false"] for v in m.values()))):
                    h = sim_ev[j][0]
                    alarms.append({"cycle": cyc, "line": line, "basin": b, "model": model, "lead": lead, "start_h": h,
                                   **{f"false_{tau}h": int(j in m[tau]["false"]) for tau in TOLERANCES}})
    meta = {"cycle": cyc, "water_year": ref.water_year, "leads": leads, "reference": ref.source,
            "basins": sorted(want), "population": list(ref.population), "own_hours": own_hours, "shared_hours": shared_total,
            "basins_without_shared_hours": no_shared, "max_relative_area_difference": max_area_diff,
            "persistence_hours_without_value": persistence_missing, "flood_counts": counts,
            "floods_dropped_everywhere": dropped}
    return {"floods": floods, "alarms": alarms, "nse": nse_rows, "meta": meta}


# ---------------------------------------------------------------------------- tables on disk

_TABLES = (("floods", FLOOD_FIELDS), ("alarms", ALARM_FIELDS), ("nse", NSE_FIELDS))
_TEXT = {"line", "basin", "model"}
_FLOAT = {"peak_m3s", "peak_size_error", "nse"}


def write_cycle(tables: Mapping[str, Any], out_dir, *, sources: Mapping[str, Any]) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, fields in _TABLES:
        path = out / f"{name}.csv"
        with open(path, "x", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows({k: (repr(v) if isinstance(v, float) else v) for k, v in row.items()} for row in tables[name])
        files[path.name] = sc.sha256_file(path)
    rec = {"schema": SCHEMA, "part": "cycle", "note": NO_CONCLUSION.format(n="one", s=""), **tables["meta"],
           "sources": dict(sources), "files": files}
    sc._write_new(out / "cycle_comparison.json", rec)
    return rec


def read_cycle(out_dir) -> dict[str, Any]:
    out = Path(out_dir)
    meta = sc._read_json(out / "cycle_comparison.json", "cycle comparison")
    if meta.get("schema") != SCHEMA or meta.get("part") != "cycle":
        raise LeadComparisonError(f"{out}: not a lead comparison")
    tables: dict[str, Any] = {"meta": meta}
    for name, fields in _TABLES:
        path = out / f"{name}.csv"
        if sc.sha256_file(path) != meta["files"][path.name]:
            raise LeadComparisonError(f"{path} changed after it was written")
        with open(path, newline="", encoding="utf-8") as fh:
            tables[name] = [{k: (v if k in _TEXT else None if v == "" else float(v) if k in _FLOAT else int(v))
                             for k, v in row.items()} for row in csv.DictReader(fh)]
    return tables


# ---------------------------------------------------------------------------- summary

def _bins(values: Sequence[float], bins, n_missed: int, *, half_open: bool = False) -> list[dict[str, Any]]:
    """Counts per bin, missed floods first; the shares are of all floods. Hour bins are closed on both
    sides; size bins hold ``lo <= x < hi``."""
    n = len(values) + n_missed
    out = [{"bin": MISSED, "n": n_missed}]
    for lo, hi, name in bins:
        out.append({"bin": name, "n": sum(1 for v in values if lo <= v and (v < hi if half_open else v <= hi))})
    if sum(x["n"] for x in out) != n:
        raise LeadComparisonError("a value fell in no bin")
    for x in out:
        x["share"] = x["n"] / n if n else None
    return out


def _quantiles(values: Sequence[float]) -> Optional[dict[str, float]]:
    if not values:
        return None
    return {f"p{p}": float(np.percentile(values, p)) for p in (10, 25, 50, 75, 90)}


def _scores(h, m, f):
    """Recall, precision, F1 of (arrays of) counts; NaN where undefined."""
    h, m, f = (np.asarray(x, dtype=np.float64) for x in (h, m, f))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"recall": h / (h + m), "precision": np.where(h + f > 0, h / (h + f), np.nan),
                "f1": 2 * h / (2 * h + m + f)}


def _interval(x: np.ndarray) -> Optional[list[float]]:
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, wa.BOOT_PERCENTILES)] if x.size else None


def _counts_by_basin(floods, alarms, index: Mapping[str, int]) -> dict[str, np.ndarray]:
    """Per basin: hits, misses, false alarms per tolerance, floods warned in time, and those of
    them whose alarm starts more than ``EARLY_LIMIT_H`` before the observed crossing."""
    out = {f"{x}{tau}": np.zeros(len(index)) for x in "HMF" for tau in TOLERANCES}
    out["T"], out["E"] = np.zeros(len(index)), np.zeros(len(index))
    for r in floods:
        k = index[r["basin"]]
        for tau in TOLERANCES:
            out[f"{'H' if r[f'hit_{tau}h'] else 'M'}{tau}"][k] += 1
        in_time = r["warning_h"] is not None and r["warning_h"] >= 1
        out["T"][k] += int(in_time)
        out["E"][k] += int(in_time and r["start_error_h"] < -EARLY_LIMIT_H)
    for r in alarms:
        for tau in TOLERANCES:
            out[f"F{tau}"][index[r["basin"]]] += r[f"false_{tau}h"]
    return out


def _statistics(c: Mapping[str, Any]) -> dict[str, Any]:
    out = {f"{k}_{tau}h": v for tau in TOLERANCES
           for k, v in _scores(c[f"H{tau}"], c[f"M{tau}"], c[f"F{tau}"]).items()}
    n = np.asarray(c[f"H{MAIN_TAU}"], dtype=np.float64) + c[f"M{MAIN_TAU}"]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["warned_in_time"] = c["T"] / n
        out["in_time_too_early"] = c["E"] / n
        out["in_time_not_too_early"] = (c["T"] - c["E"]) / n
    return out


def summarise(cycles: Sequence[Mapping[str, Any]], *, n_boot: int = wa.N_BOOT,
              seed: int = wa.BOOTSTRAP_SEED) -> dict[str, Any]:
    """All reported numbers, pooled over the given cycles' tables. Intervals
    resample basins as the 6 h scores do: all basins of the population, with
    replacement, a drawn basin bringing all its floods and cycles; the draws are
    the same at every lead, so lead differences are paired."""
    metas = [c["meta"] for c in cycles]
    if len({m["cycle"] for m in metas}) != len(metas) or len({tuple(m["leads"]) for m in metas}) != 1:
        raise LeadComparisonError("cycles must be distinct and hold the same leads")
    leads = list(metas[0]["leads"])
    basins = sorted(set().union(*(m["basins"] for m in metas)))
    population = sorted(set().union(*(m["population"] for m in metas)))
    if not set(basins) <= set(population):
        raise LeadComparisonError("a compared basin is not in the population that is resampled")
    index = {b: i for i, b in enumerate(population)}
    draws = es.bootstrap_weights(len(population), seed=seed, n_boot=n_boot)
    group: dict[tuple, dict[str, list]] = {}
    for c in cycles:
        for name in ("floods", "alarms"):
            for r in c[name]:
                group.setdefault((r["line"], r["model"], r["lead"]), {"floods": [], "alarms": []})[name].append(r)
    lines: dict[str, Any] = {}
    for line in LINES:
        per_cycle = {m["cycle"]: m["flood_counts"][line]["compared"] for m in metas}
        small = min(per_cycle.values()) < SMALL_CELL
        res: dict[str, Any] = {}
        for model in MODELS:
            boots, points = {}, {}
            for lead in leads:
                g = group.get((line, model, lead), {"floods": [], "alarms": []})
                c = _counts_by_basin(g["floods"], g["alarms"], index)
                boots[lead] = _statistics({k: draws @ v for k, v in c.items()})
                total = {k: float(v.sum()) for k, v in c.items()}
                points[lead] = {k: float(v) for k, v in _statistics(total).items()}
                hit = [r for r in g["floods"] if r["hit_6h"]]
                few = es.timing_counts_only_reason(  # medians need 30 caught floods, in every cycle
                    len(hit), [sum(r["cycle"] == k for r in hit) for k in per_cycle], list(per_cycle), what="caught floods")
                n_miss = len(g["floods"]) - len(hit)
                h6, f6 = len(hit), int(total["F6"])
                saved = {}
                for tau in (3, 1):
                    k = sum(r[f"saved_pair_{tau}h"] for r in hit)
                    saved[f"{tau}h"] = {"hits": k, "missed": len(g["floods"]) - k, "false_alarms": f6 + h6 - k}
                res.setdefault(model, {})[str(lead)] = {
                    "n_floods": len(g["floods"]), "warned_in_time": int(total["T"]),
                    "in_time_too_early": int(total["E"]), "in_time_not_too_early": int(total["T"] - total["E"]),
                    "alarm_not_in_time": h6 - int(total["T"]), "missed": n_miss,
                    "counts": {f"{t}h": {"hits": int(total[f"H{t}"]), "missed": int(total[f"M{t}"]),
                                         "false_alarms": int(total[f"F{t}"])} for t in TOLERANCES},
                    "counts_with_saved_pairs": saved,
                    "distributions": {
                        "start_error_h": _bins([r["start_error_h"] for r in hit], TIME_BINS, n_miss),
                        "warning_h": _bins([r["warning_h"] for r in hit], WARNING_BINS, n_miss),
                        "peak_time_error_h": _bins([r["peak_time_error_h"] for r in hit], TIME_BINS, n_miss),
                        "peak_size_error": _bins([r["peak_size_error"] for r in hit], SIZE_BINS, n_miss,
                                                 half_open=True)},
                    "timing_counts_only": few,
                    "detected_floods_only": {k: None if few else _quantiles([r[k] for r in hit]) for k in
                                             ("start_error_h", "warning_h", "peak_time_error_h", "peak_size_error")}}
            for lead in leads:
                e = res[model][str(lead)]
                if small:
                    e["scores"] = None  # counts only
                    continue
                e["scores"] = {k: {"value": points[lead][k] if math.isfinite(points[lead][k]) else None,
                                   "interval": _interval(boots[lead][k])} for k in points[lead]}
                if lead != BASELINE_LEAD:
                    d = {k: points[lead][k] - points[BASELINE_LEAD][k] for k in points[lead]}
                    e["difference_from_6h"] = {
                        k: {"value": d[k] if math.isfinite(d[k]) else None,
                            "interval": _interval(boots[lead][k] - boots[BASELINE_LEAD][k])}
                        for k in d}
        lines[line] = {"floods_per_cycle": per_cycle, "counts_only": small, "models": res}
    return {"schema": SCHEMA, "part": "summary",
            "note": NO_CONCLUSION.format(n="one" if len(metas) == 1 else len(metas), s="" if len(metas) == 1 else "s"),
            "cycles": [m["cycle"] for m in metas], "water_years": [m["water_year"] for m in metas], "leads": leads,
            "early_limit_h": EARLY_LIMIT_H,
            "reference": sorted({m["reference"] for m in metas}), "n_basins": len(basins),
            "resampling": {"n": n_boot, "seed": seed, "percentiles": list(wa.BOOT_PERCENTILES),
                           "unit": "basins", "n_population": len(population)},
            "flood_levels": lines, "median_nse": _nse_summary(cycles, leads, index, draws)}


def _nse_summary(cycles, leads, index, draws) -> dict[str, Any]:
    """Median NSE over basin-years defined at every lead and model; basins resampled."""
    keys = [(m, l) for m in MODELS for l in leads]
    table: dict[tuple, dict[tuple, float]] = {}
    for c in cycles:
        for r in c["nse"]:
            table.setdefault((r["cycle"], r["basin"]), {})[(r["model"], r["lead"])] = r["nse"]
    use = [k for k, v in sorted(table.items()) if all(math.isfinite(v.get(x, math.nan)) for x in keys)]
    out: dict[str, Any] = {"n_basin_years": len(use), "n_undefined": len(table) - len(use), "models": {}}
    if not use:
        return out
    x = np.array([[table[u][k] for k in keys] for u in use])
    own = np.array([index[b] for _c, b in use])
    boots = np.full((len(draws), len(keys)), np.nan)
    for i, w in enumerate(draws):
        rep = np.repeat(np.arange(len(use)), w[own])
        if rep.size:
            boots[i] = np.median(x[rep], axis=0)
    med = np.median(x, axis=0)
    for n, (m, l) in enumerate(keys):
        base = keys.index((m, BASELINE_LEAD))
        e = {"value": float(med[n]), "interval": _interval(boots[:, n])}
        if l != BASELINE_LEAD:
            e["difference_from_6h"] = {"value": float(med[n] - med[base]),
                                       "interval": _interval(boots[:, n] - boots[:, base])}
        out["models"].setdefault(m, {})[str(l)] = e
    return out


# ---------------------------------------------------------------------------- short table

_NAMES = {"flood": "Flood pick (main result)", "nse": "NSE pick"}
REFERENCE_LABEL = "Copy of the last measured flow: needs a gauge, not available in ungauged basins"
REFERENCE_NOTE = ("This is a reference, not a competitor of the models. It repeats the flow measured at the gauge when the "
                  "forecast is issued (persistence). The only changing inputs of our models are hourly rain and "
                  "temperature, never measured flow; the rest are fixed basin descriptors. (A few of these, such as "
                  "base-flow index and mean yearly runoff, are long-term values that rest partly on gauge records.) "
                  "The number of floods can be slightly lower here, because the copy needs a measured value.")
_LEVELS = {"q2": "2-year floods", "q5": "5-year floods"}


def _pct(e) -> str:
    if e is None or e["value"] is None:
        return "-"
    iv = "" if e["interval"] is None else f" ({100 * e['interval'][0]:.0f}-{100 * e['interval'][1]:.0f})"
    return f"{100 * e['value']:.0f} %{iv}"


def _table(summary: Mapping[str, Any], d: Mapping[str, Any], model: str) -> list[str]:
    """One row per lead. The alarm in time is the main number (Omri, 2026-12-29), so it comes first."""
    out = [f"| Lead | Floods | Alarm in time | Of these, more than {EARLY_LIMIT_H} h early | "
           f"In time and not more than {EARLY_LIMIT_H} h early | Caught (recall), 6 / 3 / 1 h tolerance | "
           "Alarms that were right (precision), 6 / 3 / 1 h | Start error of caught floods, median (middle half) | "
           "Peak size error, median | Median NSE |", "|" + "---|" * 10]
    for lead in summary["leads"]:
        e = d["models"][model][str(lead)]
        s = e["scores"]
        q, z = e["detected_floods_only"]["start_error_h"], e["detected_floods_only"]["peak_size_error"]
        n = summary["median_nse"]["models"].get(model, {}).get(str(lead))

        def three(k):
            if s is not None:
                return " / ".join(_pct(s[f"{k}_{t}h"]) for t in TOLERANCES)
            c = [e["counts"][f"{t}h"] for t in TOLERANCES]
            return " / ".join(str(x["hits"]) if k == "recall" else f"{x['hits']} of {x['hits'] + x['false_alarms']}"
                              for x in c)
        few = f"only {e['counts'][f'{MAIN_TAU}h']['hits']} caught"
        out.append("| " + " | ".join([
            f"{lead} h", f"{e['n_floods']:,}",
            f"{e['warned_in_time']:,} floods" if s is None else _pct(s["warned_in_time"]),
            f"{e['in_time_too_early']:,} of {e['warned_in_time']:,}",
            f"{e['in_time_not_too_early']:,} floods" if s is None else _pct(s["in_time_not_too_early"]),
            three("recall"), three("precision"),
            few if q is None else f"{q['p50']:+.0f} h ({q['p25']:+.0f} to {q['p75']:+.0f})",
            few if z is None else f"{100 * z['p50']:+.0f} %", "-" if n is None else f"{n['value']:.2f}"]) + " |")
    return [*out, ""]


def table_markdown(summary: Mapping[str, Any]) -> str:
    """One short table per flood level and model; persistence stands apart, after all model tables."""
    wys = ", ".join(str(w) for w in summary["water_years"])
    out = ["# Lead times side by side", "", f"**{summary['note']}**", "",
           "The main number is the share of floods with an alarm in time.", "",
           f"Test water year {wys}; {summary['n_basins']:,} basins; the same hours and the same floods at every lead. "
           f"Observations: {', '.join(summary['reference'])}.",
           "In time: the alarm comes at least 1 h before the observed crossing. Early: the predicted crossing is "
           f"more than {EARLY_LIMIT_H} h before the observed one; the limit is the same at every lead.",
           "Caught: the flood is paired with an alarm. That alarm can also come after the crossing, so caught does not "
           "mean warned.",
           "Brackets: 95 % range from resampling basins. The ranges treat basins as independent; one weather event can "
           "flood many basins, so the real uncertainty is probably somewhat larger.",
           f"With fewer than {SMALL_CELL} floods only counts are given; with fewer than {SMALL_CELL} caught floods no "
           "medians of start error and peak size error.", ""]
    for line, d in summary["flood_levels"].items():
        for model in ls.RULES:
            out += [f"## {_LEVELS[line]} - {_NAMES[model]}", "", *_table(summary, d, model)]
    out += ["---", "", f"# {REFERENCE_LABEL}", "",
            REFERENCE_NOTE, ""]
    for line, d in summary["flood_levels"].items():
        out += [f"## {_LEVELS[line]} - copy of the last measured flow", "", *_table(summary, d, PERSISTENCE)]
    return "\n".join(out)
