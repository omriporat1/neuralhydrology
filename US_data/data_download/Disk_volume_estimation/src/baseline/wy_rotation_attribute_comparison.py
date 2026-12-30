"""The 6 h model with and without the nine attributes that rest on river gauges,
compared on the same basins, floods and hours (test years WY2021-WY2025).

Both versions have the same lead (6 h), the same admitted hours and the same
frozen flood levels, so every score comes from the lead-time comparison's own
functions; this module only puts the two versions beside each other:

* the scored hours of the two versions must be identical, else nothing is compared;
* a flood dropped for one version or epoch pick, because the alarm paired with it
  touches missing hours, is dropped for all;
* differences are always "without the nine" minus "with all 473";
* ranges come from resampling basins only, with the same draws for both versions.

The rule for reading the result was fixed before any run was trained (approved
plan of 2026-12-30): :func:`rule_outcome`. It needs all five test years.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import wy_rotation_assessment as wa
from . import wy_rotation_event_scores as es
from . import wy_rotation_lead_comparison as lc
from . import wy_rotation_lead_scoring as ls
from . import wy_rotation_scoring as sc
from .wy_rotation_no_gauge_attributes import GAUGE_BASED_ATTRIBUTES

SCHEMA = "flashnh_wy_rotation_attribute_comparison_v1"
LEAD = ls.BASELINE_LEAD
BASELINE, WITHOUT = "baseline", "without_gauge"
VERSIONS = (BASELINE, WITHOUT)
ALL_CYCLES = (1, 2, 3, 4, 5)
MAIN_LINE, MAIN_RULE = "q2", "flood"
# in the order of the plan; each is a share between 0 and 1
MEASURES = ("warned_in_time", "in_time_too_early", "recall_6h", "precision_6h")
RULE_MEASURES = ("warned_in_time", "precision_6h")
TOLERATED_FALL = 0.02
FALLS_IN_AT_LEAST = 4
NO_CLEAR_LOSS, CLEAR_COST, OPEN = "no clear loss", "clear cost", "open"
# 2-year floods, flood-based epoch pick, five test years, each year on its own full flood list
# (plan, section 4). The saved scores must still give these before anything is reported.
PUBLISHED_BASELINE = {"floods": 8124, "caught": 2292, "alarm_in_time": 1706, "more_than_6h_early": 281,
                      "false_alarms": 3333}


class AttributeComparisonError(sc.WyRotationScoringError):
    """The two versions cannot be compared as asked; nothing is reported."""


# ---------------------------------------------------------------------------- one cycle

def _flood_key(r: Mapping[str, Any]) -> tuple:
    return r["line"], r["basin"], r["start_h"]


def compare_versions(series: Mapping[tuple[str, str], Mapping[str, tuple]], ref: lc.Reference) -> dict[str, Any]:
    """``series[(version, pick)]`` = ``{basin: (area, issue dates, obs, sim)}``.

    Returns ``{version: tables}``, the tables of :func:`lc.compare_cycle`
    without the persistence rows, on one flood list for both versions and picks."""
    if set(series) != {(v, r) for v in VERSIONS for r in ls.RULES}:
        raise AttributeComparisonError(f"both versions need both epoch picks; got {sorted(series)}")
    first = series[(BASELINE, ls.RULES[0])]
    for key, s in series.items():
        if set(s) != set(first):
            raise AttributeComparisonError(f"{key}: other scored basins: {sorted(set(s) ^ set(first))[:5]}")
        for b, (area, dates, _obs, _sim) in s.items():
            if area != first[b][0] or not np.array_equal(dates, first[b][1]):
                raise AttributeComparisonError(f"{key}, basin {b}: other scored hours or another area")
    tables = {v: lc.compare_cycle({(LEAD, r): series[(v, r)] for r in ls.RULES}, ref) for v in VERSIONS}
    dropped = {_flood_key(d) for t in tables.values() for d in t["meta"]["floods_dropped_everywhere"]}
    out = {}
    for v, t in tables.items():
        floods = [r for r in t["floods"] if r["model"] != lc.PERSISTENCE and _flood_key(r) not in dropped]
        meta = dict(t["meta"], note="One version of the comparison with and without gauge-based attributes.",
                    version=v, floods_dropped_everywhere=[dict(zip(("line", "basin", "start_h"), k))
                                                          for k in sorted(dropped)])
        meta["flood_counts"] = {}
        for line, c in t["meta"]["flood_counts"].items():
            n = sum(k[0] == line for k in dropped)
            meta["flood_counts"][line] = {k: c[k] for k in ("own_6h_hours", "shared_hours", "touching_missing_hours")}
            meta["flood_counts"][line].update(dropped_everywhere=n, compared=c["shared_hours"] - n)
        out[v] = {"floods": floods, "meta": meta,
                  "alarms": [r for r in t["alarms"] if r["model"] != lc.PERSISTENCE and r["false_6h"]],
                  "nse": [r for r in t["nse"] if r["model"] != lc.PERSISTENCE]}
    _check_same_floods(out)
    return out


def _check_same_floods(tables: Mapping[str, Mapping[str, Any]]) -> None:
    """One flood list for both versions and picks, as long as the counts say."""
    keys = {(v, r): sorted(_flood_key(f) for f in tables[v]["floods"] if f["model"] == r)
            for v in VERSIONS for r in ls.RULES}
    want = keys[(BASELINE, ls.RULES[0])]
    if any(k != want for k in keys.values()):
        raise AttributeComparisonError("the two versions or picks were scored on different flood lists")
    for v in VERSIONS:
        for line, c in tables[v]["meta"]["flood_counts"].items():
            if c["compared"] != sum(k[0] == line for k in want):
                raise AttributeComparisonError(f"{v}, {line}: the flood list does not add up")


def saved_counts(evaluation: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """Counts of one saved 6 h event evaluation, per flood level. A caught flood is saved as
    ``[flood, alarm, peak size error, peak time error, start error, ...]``."""
    out = {}
    for line in lc.LINES:
        n = dict.fromkeys(PUBLISHED_BASELINE, 0)
        for basin in evaluation["per_basin"].values():
            e = basin.get(line)
            if e is None:
                continue
            start_error = [h[4] for h in e["hits"]]
            in_time = [x for x in start_error if LEAD - x >= 1]
            n["floods"] += e["H"] + e["M"]
            n["caught"] += e["H"]
            n["false_alarms"] += e["F"]
            n["alarm_in_time"] += len(in_time)
            n["more_than_6h_early"] += sum(x < -lc.EARLY_LIMIT_H for x in in_time)
        out[line] = n
    return out


def write_comparison(tables: Mapping[str, Any], out_dir, *, sources: Mapping[str, Any],
                     published: Mapping[str, Any]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for v in VERSIONS:
        lc.write_cycle(tables[v], out / v, sources=sources[v])
        files[v] = sc.sha256_file(out / v / "cycle_comparison.json")
    sc._write_new(out / "attribute_comparison.json", {
        "schema": SCHEMA, "part": "cycle", "cycle": tables[BASELINE]["meta"]["cycle"],
        "removed_attributes": list(GAUGE_BASED_ATTRIBUTES), "versions": files,
        "saved_baseline_counts": dict(published)})


def read_comparison(out_dir) -> dict[str, Any]:
    out = Path(out_dir)
    rec = sc._read_json(out / "attribute_comparison.json", "attribute comparison")
    if rec.get("schema") != SCHEMA or rec.get("part") != "cycle":
        raise AttributeComparisonError(f"{out}: not an attribute comparison")
    tables = {}
    for v in VERSIONS:
        if sc.sha256_file(out / v / "cycle_comparison.json") != rec["versions"][v]:
            raise AttributeComparisonError(f"{out / v} changed after it was written")
        tables[v] = lc.read_cycle(out / v)
        if (tables[v]["meta"].get("version"), tables[v]["meta"]["cycle"]) != (v, rec["cycle"]):
            raise AttributeComparisonError(f"{out / v} is not version {v} of cycle {rec['cycle']}")
    _check_same_floods(tables)
    return {"cycle": rec["cycle"], "tables": tables, "saved_baseline_counts": rec["saved_baseline_counts"]}


# ---------------------------------------------------------------------------- summary

def rule_outcome(pooled: Mapping[str, float], per_cycle: Mapping[int, Mapping[str, float]]) -> Optional[dict[str, Any]]:
    """The rule of the approved plan, on differences (without minus with) of the
    shares in :data:`RULE_MEASURES`. ``None`` unless all five test years are there."""
    if sorted(per_cycle) != list(ALL_CYCLES):
        return None
    detail, cost, fall = {}, False, False
    for m in RULE_MEASURES:
        years = {c: float(per_cycle[c][m]) for c in ALL_CYCLES}
        d = float(pooled[m])
        if not all(map(math.isfinite, (d, *years.values()))):
            raise AttributeComparisonError(f"{m}: a difference is undefined; the rule cannot be applied")
        beyond = d < -TOLERATED_FALL - 1e-12  # exactly 2 points is not "more than 2"
        n = sum(x < 0 for x in years.values())
        fall |= beyond
        cost |= beyond and n >= FALLS_IN_AT_LEAST
        detail[m] = {"difference": d, "falls_by_more_than_tolerated": beyond, "test_years_in_which_it_falls": n}
    return {"outcome": CLEAR_COST if cost else OPEN if fall else NO_CLEAR_LOSS, "tolerated_fall": TOLERATED_FALL,
            "falls_in_at_least": FALLS_IN_AT_LEAST, "measures": detail}


def _value(point: float, boot: Optional[np.ndarray] = None) -> dict[str, Any]:
    return {"value": float(point) if math.isfinite(point) else None,
            "interval": None if boot is None else lc._interval(boot)}


def _part(rows: Mapping[str, Mapping[str, list]], index, draws, *, small: bool) -> dict[str, Any]:
    """Counts, shares and paired differences of one flood level, pick and set of test years."""
    points, boots, out = {}, {}, {}
    for v in VERSIONS:
        c = lc._counts_by_basin(rows[v]["floods"], rows[v]["alarms"], index)
        total = {k: float(x.sum()) for k, x in c.items()}
        points[v] = {k: float(x) for k, x in lc._statistics(total).items()}
        boots[v] = lc._statistics({k: draws @ x for k, x in c.items()})
        hit = [r for r in rows[v]["floods"] if r["hit_6h"]]
        n_miss = len(rows[v]["floods"]) - len(hit)
        out[v] = {"floods": len(rows[v]["floods"]), "caught": len(hit), "alarm_in_time": int(total["T"]),
                  "more_than_6h_early": int(total["E"]), "false_alarms": int(total["F6"]),
                  "warning_h": lc._bins([r["warning_h"] for r in hit], lc.WARNING_BINS, n_miss),
                  "peak_time_error_h": lc._bins([r["peak_time_error_h"] for r in hit], lc.TIME_BINS, n_miss),
                  "shares": None if small else {m: _value(points[v][m], boots[v][m]) for m in MEASURES}}
    out["difference"] = None if small else {
        m: _value(points[WITHOUT][m] - points[BASELINE][m], boots[WITHOUT][m] - boots[BASELINE][m]) for m in MEASURES}
    return out


def _nse(cycles: Sequence[Mapping[str, Any]], rule: str, index, draws) -> dict[str, Any]:
    """Median NSE over the basin-years defined in both versions, and the change of the median."""
    table: dict[tuple, dict[str, float]] = {}
    for c in cycles:
        for v in VERSIONS:
            for r in c["tables"][v]["nse"]:
                if r["model"] == rule:
                    table.setdefault((c["cycle"], r["basin"]), {})[v] = r["nse"]
    use = [k for k, x in sorted(table.items()) if all(math.isfinite(x.get(v, math.nan)) for v in VERSIONS)]
    if not use:
        return {"n_basin_years": 0, "n_undefined": len(table)}
    x = np.array([[table[k][v] for v in VERSIONS] for k in use])
    own = np.array([index[b] for _c, b in use])
    boots = np.full((len(draws), 2), np.nan)
    for i, w in enumerate(draws):
        rep = np.repeat(np.arange(len(use)), w[own])
        if rep.size:
            boots[i] = np.median(x[rep], axis=0)
    med = np.median(x, axis=0)
    return {"n_basin_years": len(use), "n_undefined": len(table) - len(use),
            BASELINE: _value(med[0], boots[:, 0]), WITHOUT: _value(med[1], boots[:, 1]),
            "difference": _value(med[1] - med[0], boots[:, 1] - boots[:, 0])}


def summarise(cycles: Sequence[Mapping[str, Any]], *, n_boot: int = wa.N_BOOT, seed: int = wa.BOOTSTRAP_SEED,
              published: Mapping[str, int] = PUBLISHED_BASELINE) -> dict[str, Any]:
    """Everything reported, pooled and per test year. With all five test years the saved
    baseline counts must add up to ``published`` first, and the approved rule is applied."""
    ids = [c["cycle"] for c in cycles]
    if len(set(ids)) != len(ids) or not ids:
        raise AttributeComparisonError(f"every test year once, at least one; got cycles {ids}")
    cycles = sorted(cycles, key=lambda c: c["cycle"])
    complete = [c["cycle"] for c in cycles] == list(ALL_CYCLES)
    saved = {r: {l: {k: sum(c["saved_baseline_counts"][r][l][k] for c in cycles) for k in PUBLISHED_BASELINE}
                 for l in lc.LINES} for r in ls.RULES}
    if complete and saved[MAIN_RULE][MAIN_LINE] != dict(published):
        raise AttributeComparisonError(f"the saved baseline gives {saved[MAIN_RULE][MAIN_LINE]}, "
                                       f"not the published {dict(published)}")
    metas = [c["tables"][v]["meta"] for c in cycles for v in VERSIONS]
    population = sorted(set().union(*(m["population"] for m in metas)))
    index = {b: i for i, b in enumerate(population)}
    draws = es.bootstrap_weights(len(population), seed=seed, n_boot=n_boot)
    picks: dict[str, Any] = {}
    for rule in ls.RULES:
        levels = {}
        for line in lc.LINES:
            per = {c["cycle"]: {v: {t: [r for r in c["tables"][v][t] if r["model"] == rule and r["line"] == line]
                                    for t in ("floods", "alarms")} for v in VERSIONS} for c in cycles}
            pooled = {v: {t: [r for k in per for r in per[k][v][t]] for t in ("floods", "alarms")} for v in VERSIONS}
            small = min(len(per[k][BASELINE]["floods"]) for k in per) < lc.SMALL_CELL
            levels[line] = {"counts_only": small, "pooled": _part(pooled, index, draws, small=small),
                            "per_cycle": {str(k): _part(x, index, draws, small=small) for k, x in per.items()}}
        picks[rule] = {"flood_levels": levels, "median_nse": {
            "pooled": _nse(cycles, rule, index, draws),
            "per_cycle": {str(c["cycle"]): _nse([c], rule, index, draws) for c in cycles}}}
    main = picks[MAIN_RULE]["flood_levels"][MAIN_LINE]
    outcome = None
    if complete and not main["counts_only"]:
        def diff(p):
            return {m: math.nan if p["difference"][m]["value"] is None else p["difference"][m]["value"]
                    for m in RULE_MEASURES}
        outcome = rule_outcome(diff(main["pooled"]), {c: diff(main["per_cycle"][str(c)]) for c in ALL_CYCLES})
    return {"schema": SCHEMA, "part": "summary", "cycles": [c["cycle"] for c in cycles],
            "water_years": {str(c["cycle"]): c["tables"][BASELINE]["meta"]["water_year"] for c in cycles},
            "removed_attributes": list(GAUGE_BASED_ATTRIBUTES), "rule": outcome,
            "reference": sorted({m["reference"] for m in metas}), "early_limit_h": lc.EARLY_LIMIT_H,
            "floods_dropped": {l: sum(c["tables"][BASELINE]["meta"]["flood_counts"][l]["dropped_everywhere"]
                                      for c in cycles) for l in lc.LINES},
            "saved_baseline_counts": saved, "picks": picks,
            "resampling": {"n": n_boot, "seed": seed, "percentiles": list(wa.BOOT_PERCENTILES), "unit": "basins",
                           "n_population": len(population)}}


# ---------------------------------------------------------------------------- short report

_LABELS = {"warned_in_time": "Floods with an alarm in time (at least 1 h before)",
           "in_time_too_early": "Beside it: in time, but more than 6 h early",
           "recall_6h": "Floods caught (also by a late alarm)", "precision_6h": "Alarms that were real"}
_PICK = {"flood": "epoch chosen by flood scores (main result)", "nse": "epoch chosen by NSE"}
_LEVEL = {"q2": "2-year floods", "q5": "5-year floods"}


def _pct(e: Mapping[str, Any], *, signed: bool = False) -> str:
    if e["value"] is None:
        return "-"
    f = "{:+.1f}" if signed else "{:.1f}"
    unit = " points" if signed else " %"
    iv = "" if e["interval"] is None else f" ({f.format(100 * e['interval'][0])} to {f.format(100 * e['interval'][1])})"
    return f.format(100 * e["value"]) + unit + iv


def _nse_cells(n: Mapping[str, Any]) -> list[str]:
    if not n["n_basin_years"]:
        return ["-", "-", "-"]

    def cell(e, sign=""):
        return f"{e['value']:{sign}.3f} ({e['interval'][0]:{sign}.3f} to {e['interval'][1]:{sign}.3f})"
    return [cell(n[BASELINE]), cell(n[WITHOUT]), cell(n["difference"], "+")]


def table_markdown(s: Mapping[str, Any]) -> str:
    years = ", ".join(str(y) for y in s["water_years"].values())
    out = ["# The 6 h model with and without the nine gauge-based attributes", "",
           f"Test years {years}. Removed: {', '.join(s['removed_attributes'])}.", ""]
    if s["rule"] is None:
        out += ["**The rule of the plan needs all five test years; no outcome is given here.**", ""]
    else:
        r = s["rule"]
        out += [f"**Outcome under the rule fixed before training: {r['outcome']}.**", ""]
        for m, d in r["measures"].items():
            out.append(f"- {_LABELS[m]}: {100 * d['difference']:+.1f} points; lower in "
                       f"{d['test_years_in_which_it_falls']} of 5 test years.")
        out += ["", {NO_CLEAR_LOSS: "Neither measure fell by more than 2 points. This does not show that the two versions "
                     "are equal.",
                     CLEAR_COST: "A measure fell by more than 2 points, and fell in at least 4 of 5 test years. Omri "
                     "weighs this cost against the aim.",
                     OPEN: "A measure fell by more than 2 points, but not in enough test years. A second seed for both "
                     "versions needs a separate approval."}[r["outcome"]], ""]
    out += ["Both versions are scored on the same basins, hours and floods. Difference = without minus with. Brackets: "
            "95 % range from resampling basins; it leaves out training luck (one seed) and treats basins as independent, "
            "so the real uncertainty is larger.", "",
            "These basins were trained on, so the table says nothing about skill in ungauged basins.", ""]
    for rule in ls.RULES:
        p = s["picks"][rule]
        for line in lc.LINES:
            d = p["flood_levels"][line]
            pooled = d["pooled"]
            out += [f"## {_LEVEL[line]}, {_PICK[rule]}", ""]
            if d["counts_only"]:
                out += [f"Fewer than {lc.SMALL_CELL} floods in a test year, so counts only.", "",
                        "| Version | Floods | Alarm in time | More than 6 h early | Caught | False alarms |",
                        "|---|---|---|---|---|---|"]
                out += [f"| {name} | " + " | ".join(f"{pooled[v][k]:,}" for k in (
                    "floods", "alarm_in_time", "more_than_6h_early", "caught", "false_alarms")) + " |"
                    for v, name in ((BASELINE, "With all 473"), (WITHOUT, "Without the nine"))] + [""]
                continue
            out += [f"{pooled[BASELINE]['floods']:,} floods.", "",
                    "| Measure | With all 473 | Without the nine | Difference |", "|---|---|---|---|"]
            for m in MEASURES:
                out.append(f"| {_LABELS[m]} | {_pct(pooled[BASELINE]['shares'][m])} | "
                           f"{_pct(pooled[WITHOUT]['shares'][m])} | {_pct(pooled['difference'][m], signed=True)} |")
            out += ["| Median NSE (all hours) | " + " | ".join(_nse_cells(p["median_nse"]["pooled"])) + " |", "",
                    "Difference in each test year:", "",
                    "| Test year | Floods | " + " | ".join(_LABELS[m] for m in MEASURES) + " | Median NSE |",
                    "|" + "---|" * (len(MEASURES) + 3)]
            for c, e in d["per_cycle"].items():
                out.append(f"| {s['water_years'][c]} | {e[BASELINE]['floods']:,} | " + " | ".join(
                    _pct(e["difference"][m], signed=True) for m in MEASURES)
                    + f" | {_nse_cells(p['median_nse']['per_cycle'][c])[2]} |")
            out += ["", "Warning time of all floods, missed ones included:", "",
                    "| Warning time | With all 473 | Without the nine |", "|---|---|---|"]
            for a, b in zip(pooled[BASELINE]["warning_h"], pooled[WITHOUT]["warning_h"]):
                out.append(f"| {a['bin']} | {100 * a['share']:.1f} % | {100 * b['share']:.1f} % |")
            out += ["", "Peak time error of all floods (predicted minus observed), missed ones included:", "",
                    "| Peak time error | With all 473 | Without the nine |", "|---|---|---|"]
            for a, b in zip(pooled[BASELINE]["peak_time_error_h"], pooled[WITHOUT]["peak_time_error_h"]):
                out.append(f"| {a['bin']} | {100 * a['share']:.1f} % | {100 * b['share']:.1f} % |")
            out.append("")
    b = s["saved_baseline_counts"][MAIN_RULE][MAIN_LINE]
    out += ["## Check against the saved baseline", "",
            f"The saved baseline scores give {b['floods']:,} two-year floods, {b['caught']:,} caught, "
            f"{b['alarm_in_time']:,} with an alarm in time, {b['more_than_6h_early']:,} of these more than 6 h early, and "
            f"{b['false_alarms']:,} false alarms. The tables above can hold slightly fewer floods: a flood is left out "
            "for both versions and both epoch choices when the alarm paired with it touches missing hours in any of them "
            f"({s['floods_dropped']['q2']:,} two-year floods, {s['floods_dropped']['q5']:,} five-year floods).", ""]
    return "\n".join(out)
