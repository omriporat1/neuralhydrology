"""F1 event score, read from the saved hit / miss / false-alarm counts (decision log 2026-12-16, Decision 2b).

F1 = 2H / (2H + M + F), from the same counts as CSI = H / (H + M + F). It is undefined (None, or NaN in arrays)
exactly when CSI is: no hit, miss or false alarm at all (the empty-basin convention of the frozen ``rates``).
From one set of counts F1 = 2·CSI / (1 + CSI), an increasing function of CSI: pooled F1 ranks results as CSI does,
and a pooled F1 difference always has the sign of the pooled CSI difference. CSI stays the main score.

This module is a reading layer. The scoring procedure is frozen (``MIN_SCORING_FILES`` in
``sealed_scope_opening.py``) and is not changed: F1 is computed afterwards from what the frozen code saved.

* :func:`f1`, :func:`f1_from_csi`, :func:`f1_array` -- the score itself.
* :func:`comparison_f1` -- F1 for every cell of a saved ``event_score_comparison.json`` (absolute rates per role,
  arm / reference / difference per comparison, per cycle, and the k-of-5 sign count), following the frozen
  counts-only rule: where the frozen comparison reports no rates, F1 is None too.
* :func:`check_f1_matches_csi` -- every pooled F1 equals 2·CSI/(1+CSI) of the saved CSI.
* :func:`f1_bootstrap_difference` -- the 95 % basin-bootstrap interval of a pooled F1 difference. It re-runs the
  frozen resampling (``bootstrap_weights`` and ``bootstrap_rate_difference``, imported read-only) on the saved
  per-basin counts and refuses unless that reproduces the saved CSI interval exactly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

F1_FORMULA = "F1 = 2H / (2H + M + F) = 2*CSI / (1 + CSI); undefined when H + M + F = 0"


class EventScoreF1Error(RuntimeError):
    pass


# ============================================================================ the score

def f1(h: float, m: float, f: float) -> Optional[float]:
    """F1 from hit, miss and false-alarm counts; None when there are none (as the frozen CSI)."""
    den = 2.0 * float(h) + float(m) + float(f)
    return 2.0 * float(h) / den if float(h) + float(m) + float(f) > 0 else None


def f1_from_csi(csi: Optional[float]) -> Optional[float]:
    """F1 of the same counts as a given CSI (None stays None)."""
    return None if csi is None else 2.0 * float(csi) / (1.0 + float(csi))


def f1_array(hmf: np.ndarray) -> np.ndarray:
    """F1 over the last axis (H, M, F) of an array; NaN where H + M + F = 0 (as the frozen ``_rate_arrays``)."""
    a = np.asarray(hmf, dtype=np.float64)
    h, m, f = a[..., 0], a[..., 1], a[..., 2]
    ok = (h + m + f) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, 2.0 * h / np.where(ok, 2.0 * h + m + f, 1.0), np.nan)


def _f1_counts(hmf: Optional[Sequence[float]]) -> Optional[float]:
    return None if hmf is None else f1(*hmf)


def _sub(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else a - b


# ============================================================================ saved comparison

def comparison_f1(comparison: Mapping[str, Any]) -> dict[str, Any]:
    """F1 for every cell of a saved event-score comparison (the dict of ``event_score_comparison.json``).

    Returns ``{"formula", "absolute": {role: {line: {group: {"pooled", "per_cycle": {cycle: f1}}}}},
    "comparisons": {name: {line: {group: {"arm", "ref", "difference", "k5", "per_cycle": {cycle: {...}}}}}}}``.
    A value is None where the frozen comparison reports counts only (rates None) or where F1 is undefined.
    ``k5`` mirrors the frozen sign count: cycles whose F1 difference has the sign of the pooled one."""
    out: dict[str, Any] = {"formula": F1_FORMULA, "absolute": {}, "comparisons": {}}
    for role, lines in comparison["absolute_rates"].items():
        for line, groups in lines.items():
            for g, cell in groups.items():
                pooled = None if cell["pooled_rates"] is None else _f1_counts(cell["pooled_HMF"])
                per = {c: (None if v["rates"] is None else _f1_counts(v["HMF"])) for c, v in cell["per_cycle"].items()}
                out["absolute"].setdefault(role, {}).setdefault(line, {})[g] = {"pooled": pooled, "per_cycle": per}
    for name, entry in comparison["comparisons"].items():
        for line, groups in entry["lines"].items():
            for g, cell in groups.items():
                res = _cell_f1(cell["pooled"])
                per = {c: {"water_year": v.get("water_year"), **_cell_f1(v)} for c, v in cell["per_cycle"].items()}
                pd_ = res["difference"]
                ds = [v["difference"] for v in per.values() if v["difference"] is not None]
                res["k5"] = {"k_sign_agrees_with_pooled": None if pd_ is None else
                             int(sum(np.sign(d) == np.sign(pd_) for d in ds)),
                             "n_cycles_with_value": len(ds)}
                res["per_cycle"] = per
                out["comparisons"].setdefault(name, {}).setdefault(line, {})[g] = res
    return out


def _cell_f1(cell: Mapping[str, Any]) -> dict[str, Optional[float]]:
    if cell.get("counts_only") or cell.get("difference") is None:
        return {"arm": None, "ref": None, "difference": None}
    a, r = _f1_counts(cell["arm_HMF"]), _f1_counts(cell["ref_HMF"])
    return {"arm": a, "ref": r, "difference": _sub(a, r)}


def check_f1_matches_csi(comparison: Mapping[str, Any], f1s: Optional[Mapping[str, Any]] = None,
                         rtol: float = 1e-12) -> dict[str, Any]:
    """Every pooled and per-cycle F1 must equal 2·CSI/(1+CSI) of the CSI the frozen comparison saved, and be
    defined exactly where that CSI is. Returns the number of values checked and the largest relative gap;
    raises on the first disagreement."""
    f1s = comparison_f1(comparison) if f1s is None else f1s
    n, worst = 0, 0.0

    def one(f1v, csi, where):
        nonlocal n, worst
        if (f1v is None) != (csi is None):
            raise EventScoreF1Error(f"{where}: F1 is {f1v}, CSI is {csi} (defined in one only)")
        if csi is None:
            return
        want = f1_from_csi(csi)
        gap = abs(f1v - want) / max(abs(want), 1e-300) if want else abs(f1v)
        if gap > rtol:
            raise EventScoreF1Error(f"{where}: F1 {f1v!r} differs from 2*CSI/(1+CSI) = {want!r}")
        n += 1
        worst = max(worst, gap)

    for role, lines in comparison["absolute_rates"].items():
        for line, groups in lines.items():
            for g, cell in groups.items():
                pr = cell["pooled_rates"]
                one(f1s["absolute"][role][line][g]["pooled"], None if pr is None else pr["csi"], f"{role} {line} {g}")
                for c, v in cell["per_cycle"].items():
                    one(f1s["absolute"][role][line][g]["per_cycle"][c], None if v["rates"] is None else v["rates"]["csi"],
                        f"{role} {line} {g} cycle {c}")
    for name, entry in comparison["comparisons"].items():
        for line, groups in entry["lines"].items():
            for g, cell in groups.items():
                got = f1s["comparisons"][name][line][g]
                for side in ("arm", "ref"):
                    p = cell["pooled"]
                    one(got[side], None if p.get(side) is None else p[side]["csi"], f"{name} {line} {g} {side}")
                    for c, v in cell["per_cycle"].items():
                        one(got["per_cycle"][c][side], None if v.get(side) is None else v[side]["csi"],
                            f"{name} {line} {g} cycle {c} {side}")
    return {"n_checked": n, "max_relative_gap": worst}


# ============================================================================ bootstrap interval

def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def basin_counts(comparison: Mapping[str, Any], frozen_dir, score_paths: Mapping[int, Any]) -> dict[str, Any]:
    """Per-basin H, M, F summed over the cycles, per role and line, on the frozen population order (the arrays
    the frozen ``compare`` resamples). Every score file must have the sha256 the comparison recorded; the frozen
    folder is loaded with its manifest sha256 checked (``load_frozen``)."""
    from . import wy_rotation_event_scores as ev   # frozen module, used read-only

    frozen = ev.load_frozen(frozen_dir, comparison["frozen_manifest_sha256"])
    rows = frozen["thresholds"]["rows"]
    population = sorted(rows)
    if len(population) != int(comparison["population"]["n_basins"]):
        raise EventScoreF1Error("the frozen population size differs from the comparison's")
    pos = {b: i for i, b in enumerate(population)}
    recorded = {int(c): v["sha256"] for c, v in comparison["score_files"].items()}
    if sorted(recorded) != sorted(int(c) for c in score_paths):
        raise EventScoreF1Error(f"score files for cycles {sorted(score_paths)}, comparison has {sorted(recorded)}")
    counts: dict[str, dict[str, np.ndarray]] = {}
    for c, p in sorted((int(k), Path(v)) for k, v in score_paths.items()):
        if _sha256(p) != recorded[c]:
            raise EventScoreF1Error(f"{p}: sha256 is not the one the comparison recorded for cycle {c}")
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        if int(rec["cycle"]) != c:
            raise EventScoreF1Error(f"{p} is cycle {rec['cycle']}, not {c}")
        for role, rinfo in rec["roles"].items():
            per_basin = rec["evaluations"][rinfo["evaluation"]]["per_basin"]
            arr = counts.setdefault(role, {line: np.zeros((len(population), 3), dtype=np.int64) for line in ev.LINES})
            for b, lines in per_basin.items():
                for line in ev.LINES:
                    v = lines.get(line)
                    if v is not None:
                        arr[line][pos[b]] += (v["H"], v["M"], v["F"])
    groups = ev.group_members(rows, frozen["thresholds"]["regions"])
    masks = {g: np.array([b in mem for b in population], dtype=np.int64) for g, mem in groups.items()}
    return {"population": population, "counts": counts, "masks": masks}


def f1_bootstrap_difference(comparison: Mapping[str, Any], basin: Mapping[str, Any], name: str, line: str,
                            group: str) -> dict[str, Any]:
    """95 % basin-bootstrap interval of the pooled F1 difference of one comparison cell, from ``basin_counts``.

    Same resamples as the frozen comparison (``bootstrap_weights``: same seed, count and population order).
    Before F1 is computed, the frozen ``bootstrap_rate_difference`` is run on the same arrays and must give the
    saved CSI, recall and precision intervals exactly, and the summed counts must equal the saved pooled counts;
    otherwise it raises. Returns ``{"interval": [lo, hi], "n_undefined", "csi_interval_reproduced": True}``."""
    from . import wy_rotation_assessment as wa             # frozen modules, used read-only
    from . import wy_rotation_event_scores as ev

    entry = comparison["comparisons"][name]
    cell = entry["lines"][line][group]
    if cell["bootstrap"] is None:
        return {"interval": None, "n_undefined": None, "csi_interval_reproduced": None}
    arm = basin["counts"][entry["arm"]][line]
    ref = basin["counts"][entry["base"]][line]
    mask = basin["masks"][group]
    for side, a in (("arm_HMF", arm), ("ref_HMF", ref)):
        if (a * mask[:, None]).sum(axis=0).tolist() != list(cell["pooled"][side]):
            raise EventScoreF1Error(f"{name} {line} {group}: summed per-basin counts differ from the saved {side}")
    weights = ev.bootstrap_weights(len(basin["population"]))
    again = ev.bootstrap_rate_difference(arm, ref, weights, mask)
    for rate, saved in cell["bootstrap"].items():
        if again[rate] != saved:
            raise EventScoreF1Error(f"{name} {line} {group}: the resampling does not reproduce the saved {rate} "
                                    f"interval ({again[rate]} vs {saved})")
    d = f1_array(weights @ (arm * mask[:, None])) - f1_array(weights @ (ref * mask[:, None]))
    ok = d[np.isfinite(d)]
    return {"interval": [float(np.percentile(ok, p)) for p in wa.BOOT_PERCENTILES] if ok.size else None,
            "n_undefined": int(d.size - ok.size), "csi_interval_reproduced": True}
