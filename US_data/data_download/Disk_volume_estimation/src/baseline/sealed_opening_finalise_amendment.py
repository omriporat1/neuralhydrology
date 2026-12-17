"""Finalise of a sealed-scope opening whose cycles share one water year, and
the approved amendment record that lets a claimed opening finalise on a fix
commit (decision log 2026-12-15, WY2026 development finalise refusal;
Omri's choices A1, B1 and C1).

Not part of the frozen scoring procedure: this module checks the inputs of
the frozen comparison and records what it applied; it computes no score.

1. :func:`one_year_s_variance_cutoff` stands in for the frozen
   ``sealed_opening_hour_scores.s_variance_cutoff`` and
   ``check_comparison_cutoff`` in a slot whose five cycles all score one water
   year (WY2026). The frozen pair demands bit-identical observed variance per
   basin across cycles and the same basin set; across cycles of one year the
   variance differs by float noise (each cycle's own scaler and area, max
   relative gap ~2.5e-5) and a cycle leaves out the basins its own scorer
   excludes for area. Here (A1) each basin's observed variance must agree
   across cycles within relative :data:`RTOL`; (B1) a cycle may lack only
   basins on its own area-excluded (G3) list; the one cut-off is the value the
   frozen ``compare_assessment`` applies (``_variance_thresholds`` over the
   score files in the order given: the last cycle's, which must have scored
   every basin); every full-set cycle's own cut-off and the comparison's must
   equal it within :data:`RTOL`. The record carries the spread.
2. The amendment record (:data:`AMENDMENT_NAME` in the scope's folder),
   approved by Omri, names the receipt, the claim commit, the fix commit and
   the exact files changed since the claim. :func:`verify_amendment` checks it;
   the runner's HEAD check then accepts those files and nothing else. A frozen
   scoring file or the presentation list can never be listed (and the frozen
   hash check refuses any change to them in any case).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from . import sealed_scope_opening as sealed
from . import wy_rotation_assessment as wa

RTOL = 1e-4
DECISION_LOG_ENTRY = ("docs/decision_log.md, 2026-12-15: WY2026 development finalise: one cut-off check with a "
                      "float tolerance and the area-excluded basins; fix in the runner, frozen record v001 unchanged")
CUTOFF_SCHEMA = "flashnh_sealed_opening_s_variance_cutoff_one_year"
AMENDMENT_NAME = "SEALED_OPENING_AMENDMENT.json"
AMENDMENT_SCHEMA = "flashnh_sealed_opening_amendment"
AMENDMENT_STEPS = ("finalise",)
APPROVER = "Omri Porat"
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_UTC = "%Y-%m-%dT%H:%M:%SZ"

ONE_YEAR_METHOD = (
    "One water year scored by every cycle (WY2026 slot). Each basin's observed variance (mm/h, ddof 0, as scored "
    f"in the base-NSE rows) must agree across the cycles that scored it within a relative gap of {RTOL:g} "
    "((max - min) / max(|max|, |min|); a NaN or inf value only with the same value in every cycle). A cycle may lack only basins on its own scorer's "
    "area-excluded (G3) list; any other missing basin refuses. The cut-off is the one the frozen comparison "
    "applies: wy_rotation_assessment._variance_thresholds over the cycles in score-file order (the last cycle's "
    f"{wa.S_VARIANCE_PERCENTILE:g}th percentile of the finite values), and that cycle must have scored every "
    f"basin. Every cycle that scored every basin must give the same cut-off within {RTOL:g}, and so must the "
    "comparison record; a cycle that lacks area-excluded basins has its own cut-off recorded for information "
    "only. Decision log 2026-12-15 (A1 tolerance, B1 one cut-off over the full basin set).")


class SealedOpeningAmendmentError(RuntimeError):
    """A one-year cut-off check or an amendment record refuses."""


# ----------------------------------------------------------------------------- 1. one-year cut-off

def _num(v) -> float:
    return float("nan") if v is None else float(v)


def rel_gap(values: Sequence) -> Optional[float]:
    """Relative spread of one basin's values across cycles: (max - min) /
    max(|max|, |min|) when every value is finite; 0.0 when all are equal or
    all are the same non-finite kind (all NaN, all +inf or all -inf); None when
    a non-finite value meets anything else (NaN or inf next to a finite value,
    +inf next to -inf, NaN next to inf), as the frozen exact check refused."""
    x = np.array([_num(v) for v in values], dtype=np.float64)
    if x.size == 0:
        return 0.0
    fin = np.isfinite(x)
    if not fin.all():
        kinds = {"nan" if np.isnan(v) else ("+inf" if v > 0 else "-inf") if not np.isfinite(v) else "finite"
                 for v in x}
        return 0.0 if len(kinds) == 1 else None
    hi, lo = float(x.max()), float(x.min())
    scale = max(abs(hi), abs(lo))
    return 0.0 if scale == 0.0 else (hi - lo) / scale


def _close(a, b, rtol: float = RTOL) -> bool:
    g = rel_gap([a, b])
    return g is not None and g <= rtol


def slot_water_year_mode(score_paths: Sequence) -> str:
    """``"one_year"`` when every score file is of one water year, ``"per_year"``
    when every one is of its own year (the frozen check applies as before);
    a mix refuses (not built)."""
    years = [int(wa._load_assessment(Path(p))[0]["water_year"]) for p in score_paths]
    if not years:
        raise SealedOpeningAmendmentError("no score files")
    if len(set(years)) == 1:
        return "one_year"
    if len(set(years)) == len(years):
        return "per_year"
    raise SealedOpeningAmendmentError(f"cycles share some water years but not all ({years}); no S-variance "
                                      "cut-off check is built for that")


LAST_CYCLE_FILL_KEY = "last_cycle_area_excluded_fill"
LAST_CYCLE_FILL_RULE = (
    "Held-out opening only (Omri 2026-12-17, held-out question 2): when the last cycle (the one whose cut-off the "
    "frozen comparison applies) lacks basins and every one of them is on that cycle's own area-excluded (G3) list, "
    "its own cut-off stays the applied one; the cut-off is also computed over every basin scored that year, each "
    "missing basin filled with the median of the other cycles' observed variances for it. Record, do not stop "
    "(control 2026-12-17 under Omri's standing rule for area and tolerance technicalities, mirroring question 1): "
    "both cut-offs, their relative gap and the scored basins on a different side of the two cut-offs in any cycle "
    "are recorded here with the missing basin ids, and neither the gap nor the side changes refuse. The cycles that "
    "scored every basin are checked against the cut-off over every basin (within the relative tolerance "
    f"{RTOL:g}). A missing basin not on the last cycle's own area-excluded list still refuses.")


def one_year_s_variance_cutoff(score_paths: Sequence, *, rtol: float = RTOL,
                               fill_last_area_excluded: bool = False) -> dict[str, Any]:
    """The checks and record of a one-year slot (module docstring, point 1).
    Reads the score files only and writes nothing. The record has the frozen
    record's ``by_water_year`` and ``s_years_variant`` shape plus the spread;
    :func:`check_one_year_comparison_cutoff` adds the comparison's value.

    ``fill_last_area_excluded`` (off by default; the runner sets it for the
    held-out scope only): the last cycle may lack basins, all on its own
    area-excluded list (the B1 check above still refuses any other missing
    basin); its own cut-off stays the applied one, and the cut-off over every
    basin (the missing ones filled from the other cycles), the gap between the
    two and the scored basins on a different side of them are recorded, never
    refused (:data:`LAST_CYCLE_FILL_RULE`). The cycles that scored every basin
    are then checked against the cut-off over every basin. The record carries
    :data:`LAST_CYCLE_FILL_KEY`; with the flag off the record and every
    refusal are as before."""
    cycles: list[dict[str, Any]] = []
    wy_: Optional[int] = None
    base_in_order: dict[int, list[dict]] = {}
    for p in score_paths:
        s, rows = wa._load_assessment(Path(p))
        cycle, year = int(s["cycle"]), int(s["water_year"])
        if wy_ is None:
            wy_ = year
        elif year != wy_:
            raise SealedOpeningAmendmentError(f"cycle {cycle} is of water year {year}, not {wy_}")
        if cycle in base_in_order:
            raise SealedOpeningAmendmentError(f"two score files for cycle {cycle}")
        base = rows["base_nse"]
        if any(int(r["water_year"]) != year for r in base):
            raise SealedOpeningAmendmentError(f"cycle {cycle}: base-NSE rows of another water year than {year}")
        values: dict[str, Any] = {}
        for r in base:
            if r["basin_id"] in values:
                raise SealedOpeningAmendmentError(f"cycle {cycle}: basin {r['basin_id']} scored twice")
            values[r["basin_id"]] = r.get("obs_var_mm_h")
        g3 = sorted(map(str, (s.get("gates") or {}).get("G3_area_excluded") or []))
        base_in_order[cycle] = base
        cycles.append({"cycle": cycle, "values": values, "g3": g3,
                       "own": wa._variance_thresholds({cycle: base}).get(year)})
    if not cycles:
        raise SealedOpeningAmendmentError("no score files")
    union = sorted(set().union(*(c["values"] for c in cycles)))
    for c in cycles:
        lacks = sorted(set(union) - set(c["values"]))
        other = sorted(set(lacks) - set(c["g3"]))
        if other:
            raise SealedOpeningAmendmentError(
                f"water year {wy_}: cycle {c['cycle']} did not score {len(other)} basin(s) that another cycle "
                f"scored and that are not on its own area-excluded list, first {other[:5]}; one S-variance "
                "cut-off cannot be computed")
        c["lacks"] = lacks
    gaps: dict[str, float] = {}
    bad_nan, off = [], []
    for b in union:
        g = rel_gap([c["values"][b] for c in cycles if b in c["values"]])
        if g is None:
            bad_nan.append(b)
        elif not g <= rtol:  # also refuses a NaN gap, should one ever arise
            off.append((b, g))
        else:
            gaps[b] = g
    if bad_nan:
        raise SealedOpeningAmendmentError(f"water year {wy_}: {len(bad_nan)} basin(s) have a non-finite observed "
                                          f"variance (NaN or inf) in one cycle and another value in another, first {bad_nan[:5]}")
    if off:
        off.sort(key=lambda bg: -bg[1])
        raise SealedOpeningAmendmentError(
            f"water year {wy_}: {len(off)} basin(s) have observed variances that differ across cycles by more than "
            f"the relative tolerance {rtol:g}, largest {off[0][0]} ({off[0][1]:.3g}); first {[b for b, _ in off[:5]]}")
    applied = wa._variance_thresholds(base_in_order).get(wy_)  # what the frozen comparison applies
    last = cycles[-1]
    last_values = last["values"]
    fill_block: Optional[dict[str, Any]] = None
    full_check_cut = applied  # what a cycle that scored every basin is checked against
    checked_over_every_basin = False
    if fill_last_area_excluded:
        fill_block = {"rule": LAST_CYCLE_FILL_RULE, "cycle": last["cycle"], "n_basins_missing": len(last["lacks"]),
                      "missing_basin_ids": list(last["lacks"]), "applied_cutoff_mm2_per_h2": applied,
                      "n_basins_in_applied_cutoff": len(last["values"]),  # by_water_year counts the filled ones
                      "cutoff_over_every_basin_filled_mm2_per_h2": None, "rel_gap": None,
                      "n_basins_changing_side_between_the_two_cutoffs": 0,
                      "basins_changing_side_between_the_two_cutoffs": [],
                      "basins_changing_side_between_the_two_cutoffs_by_cycle": {}}
        if last["lacks"]:
            fill = {b: float(np.median([_num(c["values"][b]) for c in cycles if b in c["values"]]))
                    for b in last["lacks"]}  # B1 above: each is scored by another cycle and on last's G3
            filled_rows = list(base_in_order[last["cycle"]]) + [
                {"basin_id": b, "water_year": wy_, "obs_var_mm_h": v} for b, v in fill.items()]
            filled_cut = wa._variance_thresholds({last["cycle"]: filled_rows}).get(wy_)
            fgap = None if (filled_cut is None or applied is None) else rel_gap([filled_cut, applied])
            # Record, do not stop: neither the gap nor the side changes refuse (LAST_CYCLE_FILL_RULE).
            sides: Optional[list[str]] = None
            by_cycle: Optional[dict[str, int]] = None
            if filled_cut is not None and applied is not None and np.isfinite(_num(filled_cut)) \
                    and np.isfinite(_num(applied)):
                by_cycle = {str(c["cycle"]): 0 for c in cycles}
                changed = set()
                for c in cycles:  # scored values only, never the filled ones
                    for b, v in c["values"].items():
                        x = _num(v)
                        if np.isfinite(x) and (x < applied) != (x < filled_cut):
                            changed.add(b)
                            by_cycle[str(c["cycle"])] += 1
                sides = sorted(changed)
                full_check_cut, checked_over_every_basin = filled_cut, True
            fill_block.update({"cutoff_over_every_basin_filled_mm2_per_h2": filled_cut, "rel_gap": fgap,
                               "n_basins_changing_side_between_the_two_cutoffs": None if sides is None else len(sides),
                               "basins_changing_side_between_the_two_cutoffs": sides,
                               "basins_changing_side_between_the_two_cutoffs_by_cycle": by_cycle})
            last_values = {**last["values"], **fill}
    elif last["lacks"]:
        raise SealedOpeningAmendmentError(
            f"water year {wy_}: the cut-off the frozen comparison applies comes from cycle {last['cycle']} (the "
            f"last score file), which lacks {len(last['lacks'])} basin(s) {last['lacks'][:5]}; decision B1 needs "
            "it computed over every basin scored that year")
    per_cycle = {}
    for c in cycles:
        full = not c["lacks"]
        gap = None if (c["own"] is None or applied is None) else rel_gap([c["own"], applied])
        if not checked_over_every_basin:
            if full and not (_same(c["own"], applied) or (gap is not None and gap <= rtol)):
                raise SealedOpeningAmendmentError(f"water year {wy_}: cycle {c['cycle']} scored every basin but its "
                                                  f"own cut-off {c['own']} differs from the applied {applied} beyond "
                                                  f"{rtol:g}")
        else:  # the held-out rule fired: a full cycle is checked against the cut-off over every basin
            fgap_c = None if c["own"] is None else rel_gap([c["own"], full_check_cut])
            if full and not (_same(c["own"], full_check_cut) or (fgap_c is not None and fgap_c <= rtol)):
                raise SealedOpeningAmendmentError(
                    f"water year {wy_}: cycle {c['cycle']} scored every basin but its own cut-off {c['own']} differs "
                    f"from the cut-off over every basin {full_check_cut} beyond {rtol:g}")
        per_cycle[str(c["cycle"])] = {
            "own_cutoff_mm2_per_h2": c["own"], "n_basins": len(c["values"]), "area_excluded_G3": c["g3"],
            "lacks_basins": c["lacks"], "rel_gap_to_applied": gap,
            "role": ("applied" if c is last else "checked" if full else
                     "information only: lacks its own area-excluded basins")}
        if checked_over_every_basin:
            per_cycle[str(c["cycle"])]["rel_gap_to_cutoff_over_every_basin"] = (
                None if c["own"] is None else rel_gap([c["own"], full_check_cut]))
    vals = np.array(list(gaps.values()), dtype=np.float64)
    worst = max(gaps, key=gaps.get) if gaps else None
    near, flips = [], []
    if applied is not None:
        for b in union:
            present = [(c["cycle"], _num(c["values"][b])) for c in cycles if b in c["values"]]
            finite = [(k, v) for k, v in present if np.isfinite(v)]
            if any(_close(v, applied, rtol) for _, v in finite):
                near.append(b)
            if len({v < applied for _, v in finite}) > 1:
                flips.append({"basin_id": b, "below_in_cycles": sorted(k for k, v in finite if v < applied)})
    below = {str(c["cycle"]): int(sum(1 for v in c["values"].values() if np.isfinite(_num(v)) and applied is not None
                                      and _num(v) < applied)) for c in cycles}
    finite_union = [b for b in union if np.isfinite(_num(last_values[b]))]
    year = {"cycles": sorted(c["cycle"] for c in cycles), "cutoff_mm2_per_h2": applied, "n_basins": len(union),
            "n_basins_finite_variance": len(finite_union), "basins_sha256": wa.population_sha256(union),
            "every_cycle_same_basins_and_values": False,
            "every_cycle_same_basins_and_values_within_rtol_except_area_excluded": True}
    s_years_here = wy_ in wa.S_YEARS
    out = {
        "schema": CUTOFF_SCHEMA, "schema_version": 1, "method": ONE_YEAR_METHOD, "decision_log_entry":
        DECISION_LOG_ENTRY, "rtol": rtol, "percentile": wa.S_VARIANCE_PERCENTILE, "water_year": wy_,
        "applied_cutoff_mm2_per_h2": applied, "applied_from_cycle": last["cycle"],
        "comparison_cutoff_mm2_per_h2": None, "per_cycle": per_cycle,
        "obs_variance_rel_gap": {
            "definition": "per basin, (max - min) / max(|max|, |min|) over the cycles that scored it",
            "n_basins": int(vals.size), "max": float(vals.max()) if vals.size else None,
            "median": float(np.median(vals)) if vals.size else None,
            "p99": float(np.percentile(vals, 99)) if vals.size else None, "max_basin": worst},
        "basins_below_applied_cutoff_by_cycle": below,
        "basins_changing_side_between_cycles": flips,
        "basins_within_rtol_of_applied_cutoff": near,
        "by_water_year": {str(wy_): year},
        "s_years_variant": {
            "applicable": s_years_here, "s_years": list(wa.S_YEARS), "slot_water_years": [wy_],
            "note": ("the S-years variant keeps basin-years of WY2021-2023 only" +
                     ("" if s_years_here else "; none of this slot's water years is one, so the variant is "
                      "empty in the comparison (n_pairs 0) and is not applicable here, not a result"))},
        "amendment": None, "finalise_scoring_record": None}
    if fill_block is not None:
        out[LAST_CYCLE_FILL_KEY] = fill_block
    return out


def _same(a, b) -> bool:
    fa, fb = _num(a), _num(b)
    return fa == fb or (np.isnan(fa) and np.isnan(fb))


def check_one_year_comparison_cutoff(comparison: Mapping[str, Any], cutoff: Mapping[str, Any], *,
                                     rtol: float = RTOL) -> dict[str, Any]:
    """The comparison record must carry, for the slot's one year and no
    other, the applied cut-off within ``rtol``. Returns the cut-off record
    with the comparison's value added."""
    used = comparison.get("s_variance_thresholds_mm2_per_h2") or {}
    key = str(cutoff["water_year"])
    want = cutoff["applied_cutoff_mm2_per_h2"]
    if set(used) != {key} or not (_same(used[key], want) or _close(used[key], want, rtol)):
        raise SealedOpeningAmendmentError(f"the comparison used S-variance cut-offs {used}, not the slot's single "
                                          f"cut-off {{{key!r}: {want}}} (relative tolerance {rtol:g})")
    return {**cutoff, "comparison_cutoff_mm2_per_h2": used[key]}


# ----------------------------------------------------------------------------- 2. amendment record

def amendment_path(stage_id: str, scope_id: str) -> Path:
    return sealed.scope_root(stage_id, scope_id) / AMENDMENT_NAME


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protected_paths(receipt: Mapping, scoring_procedure: Mapping, project_prefix: str) -> list[str]:
    """Repository-relative paths an amendment may never list: the frozen
    scoring files (the receipt's and the procedure's), the presentation list
    and the ledger."""
    rels = set(receipt.get("scoring_files") or {}) | set(scoring_procedure.get("scoring_files") or {})
    pres = (scoring_procedure.get("presentation") or {}).get("presentation_list_file")
    if pres:
        rels.add(pres)
    rels.add(sealed.LEDGER_REL)
    return sorted(project_prefix + r for r in rels)


def load_amendment(stage_id: str, scope_id: str) -> Optional[tuple[dict, str]]:
    """The amendment record of a scope and its sha256, or None if there is none."""
    p = amendment_path(stage_id, scope_id)
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SealedOpeningAmendmentError(f"cannot read the amendment record {p}: {exc}") from exc
    if not isinstance(rec, dict):
        raise SealedOpeningAmendmentError(f"{p} is not a JSON object")
    return rec, _sha256(p)


def verify_amendment(amendment: Mapping, *, stage_id: str, scope_id: str, step: str, receipt: Mapping,
                     receipt_sha256: str, scoring_procedure: Mapping, project_prefix: str) -> dict:
    """The record's own checks (no git): this scope, this receipt and claim
    commit, this procedure, approved by Omri with his words, a step it covers,
    a non-empty exact file list naming no protected path. Returns it."""
    a = dict(amendment)
    if a.get("schema") != AMENDMENT_SCHEMA or a.get("schema_version") != 1:
        raise SealedOpeningAmendmentError(f"not an amendment record ({a.get('schema')!r} v{a.get('schema_version')})")
    if a.get("stage_id") != stage_id or a.get("scope_id") != scope_id:
        raise SealedOpeningAmendmentError(f"the amendment is for {a.get('stage_id')}/{a.get('scope_id')}, not "
                                          f"{stage_id}/{scope_id}")
    if step not in (a.get("steps") or []) or not set(a.get("steps") or []) <= set(AMENDMENT_STEPS):
        raise SealedOpeningAmendmentError(f"the amendment covers steps {a.get('steps')}, not {step!r} (it may "
                                          f"cover only {list(AMENDMENT_STEPS)})")
    if a.get("receipt_sha256") != receipt_sha256:
        raise SealedOpeningAmendmentError(f"the amendment names receipt {a.get('receipt_sha256')}, not this scope's "
                                          f"receipt {receipt_sha256}")
    if a.get("claim_commit") != receipt.get("expected_commit"):
        raise SealedOpeningAmendmentError(f"the amendment names claim commit {a.get('claim_commit')}, not the "
                                          f"receipt's {receipt.get('expected_commit')}")
    if a.get("scoring_procedure_sha256") != receipt.get("scoring_procedure_sha256") or \
            a.get("scoring_procedure_sha256") != scoring_procedure.get("checksum_sha256"):
        raise SealedOpeningAmendmentError("the amendment names another scoring procedure than the receipt's")
    if not _HEX40.match(str(a.get("fix_commit") or "")):
        raise SealedOpeningAmendmentError("the amendment's fix_commit is not a 40-hex commit")
    if a.get("fix_commit") == a.get("claim_commit"):
        raise SealedOpeningAmendmentError("the amendment's fix commit is the claim commit")
    if not str(a.get("decision_log_entry") or "").strip():
        raise SealedOpeningAmendmentError("the amendment names no decision-log entry")
    if a.get("approved_by") != APPROVER or not str(a.get("approver_words") or "").strip():
        raise SealedOpeningAmendmentError(f"the amendment is not approved (approved_by {a.get('approved_by')!r}, "
                                          f"approver's words {'given' if a.get('approver_words') else 'missing'})")
    try:
        datetime.strptime(str(a.get("approved_at_utc")), _UTC)
    except ValueError as exc:
        raise SealedOpeningAmendmentError(f"the amendment's approved_at_utc is not {_UTC}") from exc
    files = a.get("files")
    if not isinstance(files, list) or not files or not all(isinstance(f, str) and f for f in files) \
            or files != sorted(set(files)):
        raise SealedOpeningAmendmentError("the amendment's files must be a non-empty sorted list of unique paths")
    banned = sorted(set(files) & set(protected_paths(receipt, scoring_procedure, project_prefix)))
    if banned:
        raise SealedOpeningAmendmentError(f"the amendment lists frozen file(s) or the ledger {banned}; those can "
                                          "never be amended")
    return a


def check_amendment_commits(amendment: Mapping, *, claimed: str, head: str, changed: Sequence[str],
                            ledger: str) -> None:
    """The git side: claim commit -> fix commit -> HEAD in history; HEAD
    equals the fix commit apart from the ledger; and the files changed from
    the claim commit to HEAD, apart from the ledger, are exactly the listed
    ones."""
    fix = str(amendment["fix_commit"])
    for anc, desc, what in ((claimed, fix, "the claim commit is not an ancestor of the fix commit"),
                            (fix, head, "the fix commit is not an ancestor of HEAD")):
        try:
            sealed._git("merge-base", "--is-ancestor", anc, desc)
        except sealed.SealedScopeOpeningError as exc:
            raise SealedOpeningAmendmentError(f"{what} ({anc[:12]} -> {desc[:12]}): {exc}") from exc
    after = sorted({ln.strip() for ln in sealed._git("diff", "--name-only", "--no-renames", fix, head).splitlines()
                    if ln.strip()} - {ledger})
    if after:
        raise SealedOpeningAmendmentError(f"HEAD {head[:12]} differs from the amendment's fix commit {fix[:12]} in "
                                          f"{after[:5]}; finalise on the fix commit itself")
    other = sorted(set(changed) - {ledger})
    listed = sorted(amendment["files"])
    if other != listed:
        raise SealedOpeningAmendmentError(
            f"the files changed since the claim commit {claimed[:12]} are not exactly the amendment's list: "
            f"unlisted {sorted(set(other) - set(listed))[:5]}, listed but unchanged {sorted(set(listed) - set(other))[:5]}")


def place_amendment_copy(staging: Path, stage_id: str, scope_id: str, sha256: str) -> Path:
    """A byte copy of the amendment record in staging, so the final outputs
    manifest carries its sha256. An earlier attempt's identical copy stays;
    any other file there refuses."""
    src = amendment_path(stage_id, scope_id)
    if _sha256(src) != sha256:
        raise SealedOpeningAmendmentError(f"{src} changed during the step")
    dst = Path(staging) / AMENDMENT_NAME
    if dst.exists():
        if _sha256(dst) != sha256:
            raise SealedOpeningAmendmentError(f"{dst} exists and is not the approved amendment record")
        return dst
    with open(dst, "xb") as f:
        f.write(src.read_bytes())
    return dst


def record_sha256(obj: Mapping) -> str:
    """sha256 of a JSON object as sorted, compact UTF-8."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_verified_amendment(stage_id: str, scope_id: str, *, step: str, receipt: Mapping,
                            scoring_procedure: Mapping) -> Optional[tuple[dict, str]]:
    """The scope's amendment record checked by :func:`verify_amendment`, with
    its sha256; None when the scope has none (the HEAD check is then strict)."""
    got = load_amendment(stage_id, scope_id)
    if got is None:
        return None
    rec, sha = got
    receipt_path = sealed.scope_root(stage_id, scope_id) / sealed.RECEIPT_NAME
    prefix = sealed._git("rev-parse", "--show-prefix").strip()
    verify_amendment(rec, stage_id=stage_id, scope_id=scope_id, step=step, receipt=receipt,
                     receipt_sha256=_sha256(receipt_path), scoring_procedure=scoring_procedure,
                     project_prefix=prefix)
    return rec, sha


def write_checked_amendment(amendment: Mapping, *, stage_id: str, scope_id: str, receipt: Mapping,
                            scoring_procedure: Mapping, head_check) -> tuple[Path, str]:
    """Write an approved amendment record only after every check passes on the
    record in memory (review F5): :func:`verify_amendment` for finalise, then
    ``head_check(record)`` (the runner's HEAD check with this record). The file
    is written under a temporary name in the scope folder and linked to its
    final name without overwriting; a check that fails leaves no record. The
    written file is read back and checked once more; if that fails it is removed.
    Returns the path and its sha256."""
    receipt_path = sealed.scope_root(stage_id, scope_id) / sealed.RECEIPT_NAME
    prefix = sealed._git("rev-parse", "--show-prefix").strip()
    rec = verify_amendment(amendment, stage_id=stage_id, scope_id=scope_id, step="finalise", receipt=receipt,
                           receipt_sha256=_sha256(receipt_path), scoring_procedure=scoring_procedure,
                           project_prefix=prefix)
    head_check(rec)
    out = amendment_path(stage_id, scope_id)
    if out.exists():
        raise SealedOpeningAmendmentError(f"{out} exists already; set it aside before writing another record")
    tmp = out.with_name(f".{out.name}.writing")
    if tmp.exists():
        tmp.unlink()  # a temporary file of an earlier interrupted write, never the record itself
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True)
            fh.write("\n")
        try:
            os.link(tmp, out)  # fails if the record appeared meanwhile; never overwrites
        except FileExistsError as exc:
            raise SealedOpeningAmendmentError(f"{out} exists already") from exc
    finally:
        if tmp.exists():
            tmp.unlink()
    try:
        got = load_verified_amendment(stage_id, scope_id, step="finalise", receipt=receipt,
                                      scoring_procedure=scoring_procedure)
        if got is None or got[0] != rec:
            raise SealedOpeningAmendmentError(f"{out} does not read back as the record that was checked")
        head_check(got[0])
    except Exception:
        out.unlink()
        raise
    return out, got[1]
