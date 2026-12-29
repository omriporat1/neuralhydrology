"""Simple figures of the lead-time comparison, drawn only from the summary of
``wy_rotation_lead_comparison``. One set per pick; the flood pick is the main one. The alarm in time comes first.
Models only: persistence needs a gauge, so it stands apart, in the table.
``stamp`` prints a warning on every figure (used for synthetic data)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from .wy_rotation_lead_comparison import EARLY_LIMIT_H, MISSED, TOLERANCES

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, LIGHT_BLUE, ORANGE, GRAY = "#257de0", "#a9cdf6", "#f47230", "#c2c2c2"
TOL_COLOR = {6: "#1757ac", 3: "#338ced", 1: "#84b9f3"}
LEVEL = {"q2": "2-year floods", "q5": "5-year floods"}
PICK = {"flood": "Model state chosen on floods", "nse": "Model state chosen on NSE"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "figure.facecolor": "white"})
    return plt


def _finish(fig, path: Path, title: str, note: str, stamp: Optional[str]) -> Path:
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.08 / h, title, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.08 / h, note, ha="left", va="bottom", fontsize=8.5, color=INK2)
    if stamp:
        fig.text(0.5, 0.5, stamp, ha="center", va="center", fontsize=26, color="#dc3c3d", alpha=0.28, rotation=18,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.62 / h, 1, 1 - 0.42 / h))
    fig.savefig(path, dpi=160)
    _plt().close(fig)
    return path


def _err(points):
    return [[max(0.0, 100 * (p["value"] - p["interval"][0])) for p in points],
            [max(0.0, 100 * (p["interval"][1] - p["value"])) for p in points]]


def _pct_axis(ax, top):
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(lambda v, _p: f"{v:.0f} %")
    ax.grid(axis="y", color=GRID, lw=0.8)


def figure_caught(s: Mapping[str, Any], path, *, pick: str, line: str, stamp=None) -> Optional[Path]:
    """Recall and precision against lead time, one line per tolerance."""
    d, leads = s["flood_levels"][line], s["leads"]
    if d["counts_only"]:
        return None
    fig, axes = _plt().subplots(1, 2, figsize=(9.2, 4.6), sharex=True, sharey=True)
    for ax, key, name in ((axes[0], "recall", "Floods that were caught"),
                          (axes[1], "precision", "Alarms that were right")):
        for k, tau in enumerate(TOLERANCES):
            e = [d["models"][pick][str(x)]["scores"][f"{key}_{tau}h"] for x in leads]
            use = [(x, p) for x, p in zip(leads, e) if p["value"] is not None and p["interval"]]
            if use:
                ax.errorbar([x + (k - 1) * 0.16 for x, _ in use], [100 * p["value"] for _, p in use],
                            yerr=_err([p for _, p in use]), color=TOL_COLOR[tau], lw=2, marker="o", ms=6, mec="white",
                            mew=1, elinewidth=1.2, label=f"within {tau} h")
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_xticks(leads)
        ax.set_xlabel("Lead time (hours)")
        _pct_axis(ax, 100)
    axes[1].legend(title="Matching tolerance", frameon=False, fontsize=9, loc="best")
    return _finish(fig, Path(path), f"{LEVEL[line]}: caught floods and right alarms",
                   "Caught: paired with an alarm, which can also come after the crossing; caught does not mean warned.\n"
                   f"Bars: 95 % range from resampling basins. {PICK[pick]}.\n"
                   f"{s['note']}", stamp)


def figure_fate(s: Mapping[str, Any], path, *, pick: str, line: str, stamp=None) -> Path:
    """The main figure. What happened to every observed flood: alarm in time (split by how early), alarm too late,
    missed. The whole share in time is written under each bar."""
    d, leads = s["flood_levels"][line], s["leads"]
    fig, ax = _plt().subplots(figsize=(7.4, 4.8))
    parts = (("in_time_not_too_early", f"in time, at most {EARLY_LIMIT_H} h early", BLUE, "white"),
             ("in_time_too_early", f"in time, but more than {EARLY_LIMIT_H} h early", LIGHT_BLUE, INK),
             ("alarm_not_in_time", "alarm too late", ORANGE, "white"), ("missed", "missed", GRAY, INK))
    for i, lead in enumerate(leads):
        e, left, side = d["models"][pick][str(lead)], 0.0, -9.0
        for key, name, color, ink in parts:
            v = 100 * e[key] / max(1, e["n_floods"])
            ax.bar(i, v, bottom=left, color=color, width=0.62, edgecolor="white", lw=1.5, label=name if i == 0 else None)
            if v >= 6.5:
                ax.text(i, left + v / 2, f"{v:.0f} %", ha="center", va="center", color=ink, fontsize=10)
            elif v > 0:
                side = max(left + v / 2, side + 4.0)  # thin parts: labels beside the bar, kept apart
                ax.text(i + 0.34, side, f"{v:.1f} %", ha="left", va="center", color=INK2, fontsize=8.5)
            left += v
    shares = [d["models"][pick][str(x)] for x in leads]
    ax.set_xticks(range(len(leads)), [
        f"{x} h\nin time: " + (f"{e['warned_in_time']:,} floods" if d["counts_only"] else
                               f"{100 * e['warned_in_time'] / max(1, e['n_floods']):.0f} %") for x, e in zip(leads, shares)])
    ax.set_xlabel("Lead time")
    ax.set_ylabel("Share of all observed floods")
    _pct_axis(ax, 100)
    ax.legend(frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    n = d["models"][pick][str(leads[0])]["n_floods"]
    return _finish(fig, Path(path), f"{LEVEL[line]}: was there an alarm in time?",
                   f"The same {n:,} floods at every lead. {PICK[pick]}.\n"
                   "In time: the alarm comes at least 1 hour before the crossing. Early: the predicted crossing is before the "
                   f"observed one.\n{s['note']}", stamp)


def figure_timing(s: Mapping[str, Any], path, *, pick: str, line: str, stamp=None) -> Path:
    """Spread of start error, warning time and peak-time error, a row per lead, missed floods named in each row."""
    d, leads = s["flood_levels"][line], s["leads"]
    cols = (("start_error_h", "Start of the alarm against the crossing"), ("warning_h", "Warning time"),
            ("peak_time_error_h", "Predicted peak against the observed peak"))
    fig, axes = _plt().subplots(len(leads), 3, figsize=(12.5, 1.75 * len(leads) + 1.9), sharex="col", sharey=True,
                                squeeze=False)
    top = max(100 * x["share"] for lead in leads for c, _ in cols
              for x in d["models"][pick][str(lead)]["distributions"][c] if x["bin"] != MISSED and x["share"] is not None)
    for r, lead in enumerate(leads):
        e = d["models"][pick][str(lead)]
        for c, (key, name) in enumerate(cols):
            ax = axes[r][c]
            bins = [x for x in e["distributions"][key] if x["bin"] != MISSED]
            late = ["late" in x["bin"] or "after" in x["bin"] or x["bin"] == "0 h" for x in bins]
            ax.bar(range(len(bins)), [100 * (x["share"] or 0) for x in bins], width=0.8,
                   color=[ORANGE if w else BLUE for w in late])
            _pct_axis(ax, max(1.0, top * 1.28))
            if r == 0:
                ax.set_title(name, loc="left", fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{lead} h lead", color=INK, fontsize=11)
            if c == 1:
                ax.text(0.985, 0.93, f"missed: {e['missed']:,} of {e['n_floods']:,} "
                        f"({100 * e['missed'] / max(1, e['n_floods']):.0f} %)", transform=ax.transAxes, ha="right",
                        va="top", fontsize=9, color=INK)
            ax.set_xticks(range(len(bins)), [x["bin"].replace("more than", ">").replace("alarm after the crossing", "too late")
                                             for x in bins], rotation=40, ha="right", fontsize=8.5)
    return _finish(fig, Path(path), f"{LEVEL[line]}: how early or late, as a share of all observed floods",
                   "Orange: late, or no warning left. Blue: early, on time, or real warning. Missed floods have no bar; "
                   f"their number is given in each row. {PICK[pick]}.\n{s['note']}", stamp)


def figure_size_nse(s: Mapping[str, Any], path, *, pick: str, line: str, stamp=None) -> Path:
    """Error in peak size of caught floods, and the median NSE as a secondary number."""
    d, leads = s["flood_levels"][line], s["leads"]
    fig, axes = _plt().subplots(1, 2, figsize=(9.2, 4.4))
    ax = axes[0]
    ax.axhline(0, color=AXIS, lw=1)
    for lead in leads:
        q = d["models"][pick][str(lead)]["detected_floods_only"]["peak_size_error"]
        if q:
            ax.plot([lead] * 2, [100 * q["p10"], 100 * q["p90"]], color=BLUE, lw=1.5)
            ax.plot([lead] * 2, [100 * q["p25"], 100 * q["p75"]], color=BLUE, lw=6, solid_capstyle="round")
            ax.plot([lead], [100 * q["p50"]], "o", color="white", mec=BLUE, mew=2, ms=8)
        else:
            ax.annotate("too few\ncaught", (lead, 0), ha="center", va="center", fontsize=8, color="#666666")
    ax.yaxis.set_major_formatter(lambda v, _p: "0 %" if abs(v) < 0.5 else f"{v:+.0f} %")
    ax.set_title("Error in peak size, caught floods only", loc="left", fontsize=11)
    ax = axes[1]
    m = s["median_nse"]["models"].get(pick)
    if m:
        v = [m[str(x)] for x in leads]
        ax.errorbar(leads, [x["value"] for x in v],
                    yerr=[[max(0.0, x["value"] - x["interval"][0]) for x in v],
                          [max(0.0, x["interval"][1] - x["value"]) for x in v]],
                    color=BLUE, lw=2, marker="o", ms=6, mec="white")
    ax.set_ylim(min(0.0, ax.get_ylim()[0]), 1.02)
    ax.set_title("Median NSE (secondary)", loc="left", fontsize=11)
    for ax in axes:
        ax.set_xticks(leads)
        ax.set_xlabel("Lead time (hours)")
        ax.grid(axis="y", color=GRID, lw=0.8)
    return _finish(fig, Path(path), f"{LEVEL[line]}: peak size, and overall fit",
                   "Left: median, middle half (thick) and middle 80 % (thin); a missed flood has no peak error.\n"
                   "Right: bars are the 95 % range from resampling basins; they can be hidden by the points. "
                   f"{PICK[pick]}.\n{s['note']}", stamp)


FIGURES = {"alarm_in_time": figure_fate, "caught_floods_right_alarms": figure_caught, "timing_spread": figure_timing,
           "peak_size_and_nse": figure_size_nse}


def draw_all(summary: Mapping[str, Any], out_dir, *, line: str = "q2", stamp: Optional[str] = None) -> list[Path]:
    """The four figures for each pick (``flood`` = main set, ``nse`` beside it)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = [f(summary, out / f"{name}__{pick}_pick.png", pick=pick, line=line, stamp=stamp)
            for pick in PICK for name, f in FIGURES.items()]
    return [p for p in done if p is not None]
