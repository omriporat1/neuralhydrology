"""Lead times side by side on the same hours and floods
(``src/baseline/wy_rotation_lead_comparison.py`` and the compare and summary steps).

Synthetic data only: the package, frozen floods and real 6 h event scores of
``test_wy_rotation_event_scores`` (cycle 3), and made-up predictions for the
other leads. Expected counts come from plain loops written here.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline import wy_rotation_event_scores as es
from src.baseline import wy_rotation_lead_comparison as lc
from src.baseline import wy_rotation_lead_contracts as lcon
from src.baseline import wy_rotation_lead_scoring as ls
from src.baseline import wy_rotation_scoring as sc

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ES = _load("_lead_event_fixtures", Path(__file__).with_name("test_wy_rotation_event_scores.py"))
CLI = _load("_lead_compare_cli", ROOT / "scripts" / "wy_rotation_lead_scoring.py")
world, frozen, fake_nh, scored, _rc = ES.world, ES.frozen, ES.fake_nh, ES.scored, ES._matplotlib_rc_from_file
CYCLE, LEADS, NEW = 3, (1, 3, 6, 12), (1, 3, 12)
EPOCH = {"flood": 2, "nse": 1}
SHIFT = {(1, "flood"): 0, (1, "nse"): 1, (3, "flood"): 2, (3, "nse"): 1, (12, "flood"): 7, (12, "nse"): 9}


def admitted(basin, lead):
    """Target hours of WY2023 admitted at ``lead``: the 6 h rule of the event-score fixture, other lead."""
    grid = pd.date_range("2022-10-01", "2023-09-30 23:00", freq="h")
    issue = grid - pd.Timedelta(hours=lead)
    ok = np.asarray(issue >= pd.Timestamp("2022-10-01"))
    ok &= ~np.asarray((issue >= ES.GAP_HOUR) & (issue <= ES.GAP_HOUR + pd.Timedelta(hours=119)))
    return grid, issue, ok


def made_up(basin, lead, rule):
    """A prediction that comes SHIFT hours late, a bit too low, misses every seventh bump and raises false alarms."""
    grid, issue, ok = admitted(basin, lead)
    q = ES._flow(basin, grid)
    s = SHIFT[(lead, rule)]
    sim = 0.93 * ES._flow(basin, grid - pd.Timedelta(hours=s))
    n = np.arange(grid.size) + 13 * ES.POP.index(basin)
    sim[(n // ES.PERIOD_H) % 7 == lead % 7] = 1.0
    sim[(n % 611) == 40 + lead] = 20.0
    return sc.SealedBasinSeries(basin_id=basin, freq="1h", area_km2=ES.AREAS[basin],
                                dates=issue[ok].to_numpy().astype("datetime64[ns]"), obs_m3s=q[ok], sim_m3s=sim[ok],
                                n_total=int(ok.sum()), n_admitted=int(ok.sum()), n_sim_nonfinite_at_admitted=0,
                                sealed_metrics={})


def as_tuples(series):
    return {b: (s.area_km2, s.dates, s.obs_m3s, s.sim_m3s) for b, s in series.items()}


@pytest.fixture(scope="module")
def sealed(world, fake_nh):
    """Sealed series of every lead and pick; the 6 h ones are those the real 6 h scorer reads."""
    run = ES._stage_c(world, CYCLE).parent / "base" / "runs" / "exp"
    out = {(l, r): {b: made_up(b, l, r) for b in ES.POP} for l in NEW for r in ls.RULES}
    for r in ls.RULES:
        out[(6, r)] = fake_nh(run_dir=run, period="test", epoch=EPOCH[r], package_root=world["data_dir"],
                              basin_ids=ES.POP, target_variable=sc.TARGET, lead_hours=6)["series"]
    return out


@pytest.fixture(scope="module")
def series(sealed):
    return {k: as_tuples(v) for k, v in sealed.items()}


@pytest.fixture(scope="module")
def events(frozen):
    return es._frozen_cycle(es.load_frozen(frozen["dir"], frozen["manifest_sha256"]), CYCLE)


@pytest.fixture(scope="module")
def ref(world, frozen, events):
    return lc.reference_from_package(
        frozen_events=events, package_root=world["data_dir"], baseline_spec=ls.lead_spec(world["contract"], cycle=CYCLE),
        population=ES.POP, project_root=world["root"])


@pytest.fixture(scope="module")
def tables(series, ref):
    return lc.compare_cycle(series, ref)


def saved_scores(world):
    return json.loads((world["root"] / "out" / "scores" / es.SCORE_TEMPLATE.format(cycle=CYCLE)).read_text())


def saved_evaluation(world, rule):
    return next(e for e in saved_scores(world)["evaluations"].values()
                if (e["run_id"], e["epoch"]) == (f"wyrot-c{CYCLE}-base", EPOCH[rule]))


def median_nse(one):
    return float(np.median([1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum() for _a, _d, o, s in one.values()]))


# --------------------------------------------------------------------------- plain loops

def loop_match(obs, sim, tau):
    cand = sorted((abs(s[2] - o[2]), i, j) for i, o in enumerate(obs) for j, s in enumerate(sim)
                  if not (s[0] > o[1] + 2 * tau or o[0] > s[1] + 2 * tau))
    out = {}
    for _d, i, j in cand:
        if i not in out and j not in out.values():
            out[i] = j
    return out


def loop_tables(series, ref):
    """Floods and false alarms per (line, model, lead) from plain loops over the same rules."""
    floods, alarms, dropped = {}, {}, 0
    for b in ES.POP:
        grid = pd.date_range("2022-10-01", "2023-09-30 23:00", freq="h")
        pos = {t: n for n, t in enumerate(grid)}
        ok = np.ones(grid.size, dtype=bool)
        sims = {}
        for (lead, rule), one in series.items():
            _a, dates, _o, sim = one[b]
            g = np.full(grid.size, np.nan)
            for t, v in zip(pd.DatetimeIndex(dates) + pd.Timedelta(hours=lead), sim):
                g[pos[t]] = v
            sims[(rule, lead)] = g
            ok &= np.isfinite(g)
        for line in lc.LINES:
            t = ref.basins[b]["lines"][line]
            if t is None:
                continue
            obs = ES._loop_events(ES._flow(b, grid), ok, t, flagged=True)
            ev = {k: ES._loop_events(g, ok, t, flagged=True) for k, g in sims.items()}
            drop = {i for v in ev.values() for tau in lc.TOLERANCES for i, j in loop_match(obs, v, tau).items()
                    if v[j][3] and not obs[i][3]}
            dropped += len(drop)
            keep = [i for i, o in enumerate(obs) if not o[3] and i not in drop]
            for (rule, lead), v in ev.items():
                m = {tau: loop_match(obs, v, tau) for tau in lc.TOLERANCES}
                for i in keep:
                    j = m[6].get(i)
                    floods[(line, rule, lead, b, i)] = (
                        *(int(i in m[tau]) for tau in (6, 3, 1)),
                        *((None, None) if j is None else (v[j][0] - obs[i][0], v[j][2] - obs[i][2])))
                for tau in lc.TOLERANCES:
                    removed = {j for wide in lc.TOLERANCES if wide >= tau for i, j in m[wide].items() if i not in keep}
                    alarms[(line, rule, lead, b, tau)] = sum(
                        1 for j, x in enumerate(v) if not x[3] and j not in m[tau].values() and j not in removed)
    return floods, alarms, dropped


# --------------------------------------------------------------------------- reference and 6 h check

def test_the_reference_holds_the_package_observations(ref):
    assert ref.source == "package" and sorted(ref.basins) == sorted(ES.POP) and ref.n_hours == 8760
    for b in ES.POP:
        grid, _issue, ok = admitted(b, 6)
        q = ES._flow(b, grid)
        np.testing.assert_array_equal(np.isfinite(ref.basins[b]["grid"]), ok)
        np.testing.assert_allclose(ref.basins[b]["grid"][ok], q[ok], rtol=1e-9)
        known = np.isfinite(ref.basins[b]["known"])
        assert known.sum() > ok.sum()  # persistence also sees observations behind a forcing gap
        np.testing.assert_allclose(ref.basins[b]["known"][known], q[known], rtol=1e-9)


@pytest.mark.parametrize("rule", ls.RULES)
def test_the_saved_6h_scores_are_reproduced(world, scored, series, ref, rule):
    med = median_nse(series[(6, rule)])
    saved_med = float(np.median([lc.raw_space_metrics(s[2], s[3])["nse"] for s in series[(6, rule)].values()]))
    got = lc.check_baseline(series[(6, rule)], ref, saved_evaluation(world, rule), saved_med)
    assert got["passed"] and got["n_basins"] == 4 and got["median_nse"] == pytest.approx(med, rel=1e-9)
    assert min(got["hits_misses_false"]["q2"]) > 0


def test_the_6h_check_notices_one_changed_basin(world, scored, series, ref):
    saved = saved_evaluation(world, "flood")
    med = float(np.median([lc.raw_space_metrics(s[2], s[3])["nse"] for s in series[(6, "flood")].values()]))
    with pytest.raises(lc.LeadComparisonError, match="median NSE"):
        lc.check_baseline(series[(6, "flood")], ref, saved, med + 1e-9)
    a, d, o, s = series[(6, "flood")]["03030303"]
    edited = dict(series[(6, "flood")], **{"03030303": (a, d, o, np.where(s > 11, 0.5 * s, s))})
    with pytest.raises(lc.LeadComparisonError, match="03030303"):
        lc.check_baseline(edited, ref, saved, med)
    with pytest.raises(lc.LeadComparisonError, match="basins differ"):
        lc.check_baseline({k: v for k, v in edited.items() if k != "03030303"}, ref, saved, med)


def test_the_reference_refuses_another_contract_or_a_basin_outside_the_population(world, frozen, events, tmp_path):
    kw = dict(frozen_events=events, package_root=world["data_dir"], project_root=world["root"])
    with pytest.raises(lc.LeadComparisonError, match="not in the development population"):
        lc.reference_from_package(baseline_spec=ls.lead_spec(world["contract"], cycle=3), population=ES.POP[:2], **kw)
    path = tmp_path / "c.json"
    path.write_bytes(lcon.lead_contract_text(3).encode())
    for spec in (ls.lead_spec(path, cycle=3), ls.lead_spec(world["contract"], cycle=4)):
        with pytest.raises(lc.LeadComparisonError, match="6 h contract"):
            lc.reference_from_package(baseline_spec=spec, population=ES.POP, **kw)


# --------------------------------------------------------------------------- the comparison

def test_every_lead_has_the_same_floods_and_the_counts_match_a_plain_loop(tables, series, ref):
    floods, alarms, dropped = loop_tables(series, ref)
    got = {(r["line"], r["model"], r["lead"], r["basin"], r["flood"]):
           (r["hit_6h"], r["hit_3h"], r["hit_1h"], r["start_error_h"], r["peak_time_error_h"])
           for r in tables["floods"] if r["model"] != lc.PERSISTENCE}
    assert got == floods
    count = dict.fromkeys(alarms, 0)
    for r in tables["alarms"]:
        if r["model"] != lc.PERSISTENCE:
            for tau in lc.TOLERANCES:
                count[(r["line"], r["model"], r["lead"], r["basin"], tau)] += r[f"false_{tau}h"]
    assert count == alarms
    lists = {}
    for line, model, lead, b, i in floods:
        lists.setdefault(line, {}).setdefault((model, lead), set()).add((b, i))
    for line, by in lists.items():
        assert len(by) == 8 and len({frozenset(v) for v in by.values()}) == 1
        c = tables["meta"]["flood_counts"][line]
        assert c["compared"] == len(next(iter(by.values())))
        assert c["shared_hours"] - c["dropped_everywhere"] == c["compared"]
    assert dropped == sum(c["dropped_everywhere"] for c in tables["meta"]["flood_counts"].values())
    hits = [v for v in floods.values() if v[0]]
    assert hits and len(hits) < len(floods) and any(v[0] and not v[2] for v in floods.values())  # all outcomes occur


def test_warning_time_is_lead_minus_start_error_and_misses_stay_in_the_table(tables):
    for r in tables["floods"]:
        if r["hit_6h"]:
            assert r["warning_h"] == r["lead"] - r["start_error_h"]
        else:
            assert r["warning_h"] is r["start_error_h"] is r["peak_time_error_h"] is r["peak_size_error"] is None
    late = {(l, m): [r["start_error_h"] for r in tables["floods"] if (r["lead"], r["model"]) == (l, m) and r["hit_6h"]]
            for l in NEW for m in ls.RULES}
    assert {k: int(np.median(v)) for k, v in late.items()} == SHIFT


def test_hours_are_those_valid_at_every_lead(tables, series):
    want = 0
    for b in ES.POP:
        sets = [set(pd.DatetimeIndex(one[b][1]) + pd.Timedelta(hours=lead)) for (lead, _r), one in series.items()]
        want += len(set.intersection(*sets))
    assert tables["meta"]["shared_hours"] == want < tables["meta"]["own_hours"][6]
    nse = {(r["basin"], r["model"], r["lead"]): r["nse"] for r in tables["nse"]}
    b = "03030303"
    grid, _i, ok = admitted(b, 1)
    for lead in (3, 6, 12):
        ok &= admitted(b, lead)[2]
    o, s = ES._flow(b, grid)[ok], None
    one = series[(12, "flood")][b]
    s = pd.Series(one[3], index=pd.DatetimeIndex(one[1]) + pd.Timedelta(hours=12))[grid[ok]].to_numpy()
    assert nse[(b, "flood", 12)] == pytest.approx(1 - ((s - o) ** 2).sum() / ((o - o.mean()) ** 2).sum(), rel=1e-9)


def test_persistence_repeats_the_last_known_flow():
    known = np.array([1.0, np.nan, 3.0, 4.0, np.nan, np.nan, 7.0])
    np.testing.assert_array_equal(lc.persistence_grid(known, 2), [np.nan, np.nan, 1, 1, 3, 4, 4])
    assert np.isnan(lc.persistence_grid(known, 9)).all()


def test_persistence_never_gives_warning_time(tables):
    rows = [r for r in tables["floods"] if r["model"] == lc.PERSISTENCE and r["hit_6h"]]
    assert rows and all(r["warning_h"] <= 0 for r in rows)


def test_the_alarm_of_a_flood_taken_out_is_not_a_false_alarm_at_a_tighter_tolerance():
    """One flood at hours 1000-1010. The 1 h model's alarm runs into missing hours, so the flood is taken out for
    all. The 3 h model's alarm starts 9 h after the flood ended: a pair at 6 h, none at 3 h or 1 h."""
    n, issue0 = 8760, np.datetime64("2022-10-01T00", "ns")
    obs = np.ones(n)
    obs[1000:1011] = 20.0
    def one(lead, start, end, gap=None):
        sim = np.ones(n)
        sim[start:end] = 20.0
        sim[5000:5005] = 20.0  # a true false alarm in every model
        ok = np.arange(n) >= lead
        if gap:
            ok[gap[0]:gap[1]] = False
        h = np.flatnonzero(ok)
        return {"b": (1.0, issue0 + (h - lead) * np.timedelta64(3600 * 10**9, "ns"), obs[h], sim[h])}
    gap = (1015, 1018)
    sims = {(1, r): one(1, 1005, 1015, gap) for r in ls.RULES} | {(6, r): one(6, 1002, 1009) for r in ls.RULES} | \
           {(3, r): one(3, 1021, 1026) for r in ls.RULES}
    grid = obs.copy()
    grid[:6] = np.nan
    ref = lc.Reference(cycle=3, water_year=2023, grid_first=issue0, n_hours=n, source="made up", population=("b",),
                       basins={"b": {"area_km2": 1.0, "grid": grid, "known": obs.copy(),
                                     "lines": {"q2": 10.0, "q5": None},
                                     "frozen": {"lines": {"q2": {"gap_touch": [False]}}}}})
    got = lc.compare_cycle(sims, ref)
    assert got["meta"]["flood_counts"]["q2"]["dropped_everywhere"] == 1 and got["floods"] == []
    false = {(r["lead"], r["start_h"]): (r["false_6h"], r["false_3h"], r["false_1h"]) for r in got["alarms"]
             if r["model"] == "flood"}
    assert false == {(lead, 5000): (1, 1, 1) for lead in (1, 3, 6)}


def test_wrong_observations_missing_basins_and_missing_picks_are_refused(series, ref):
    a, d, o, s = series[(3, "nse")]["05050505"]
    bad = dict(series)
    bad[(3, "nse")] = dict(series[(3, "nse")], **{"05050505": (a, d, np.roll(o, 1), s)})
    with pytest.raises(lc.LeadComparisonError, match="other observations"):
        lc.compare_cycle(bad, ref)
    bad[(3, "nse")] = {b: v for b, v in series[(3, "nse")].items() if b != "05050505"}
    with pytest.raises(lc.LeadComparisonError, match="scored basins differ"):
        lc.compare_cycle(bad, ref)
    for gone in ((3, "nse"), (6, "flood")):
        with pytest.raises(lc.LeadComparisonError, match="both picks"):
            lc.compare_cycle({k: v for k, v in series.items() if k != gone}, ref)
    s2 = s.copy()
    s2[4000] = np.nan
    bad[(3, "nse")] = dict(series[(3, "nse")], **{"05050505": (a, d, o, s2)})
    with pytest.raises(lc.LeadComparisonError, match="prediction is missing"):
        lc.compare_cycle(bad, ref)


# --------------------------------------------------------------------------- tables and summary

def test_tables_round_trip_and_a_changed_file_is_refused(tables, tmp_path):
    lc.write_cycle(tables, tmp_path, sources={})
    back = lc.read_cycle(tmp_path)
    for name in ("floods", "alarms", "nse"):
        assert back[name] == tables[name]
    p = tmp_path / "floods.csv"
    p.write_bytes(p.read_bytes().replace(b",1,", b",0,", 1))
    with pytest.raises(lc.LeadComparisonError, match="changed after"):
        lc.read_cycle(tmp_path)


def test_the_summary_is_the_pooled_table(tables):
    got = lc.summarise([tables], n_boot=200)
    assert "no conclusion" in got["note"].lower()
    for line in lc.LINES:
        for model in lc.MODELS:
            for lead in LEADS:
                rows = [r for r in tables["floods"] if (r["line"], r["model"], r["lead"]) == (line, model, lead)]
                fa = [r for r in tables["alarms"] if (r["line"], r["model"], r["lead"]) == (line, model, lead)]
                e = got["flood_levels"][line]["models"][model][str(lead)]
                for tau in lc.TOLERANCES:
                    h, f = sum(r[f"hit_{tau}h"] for r in rows), sum(r[f"false_{tau}h"] for r in fa)
                    assert e["counts"][f"{tau}h"] == {"hits": h, "missed": len(rows) - h, "false_alarms": f}
                    assert e["scores"][f"recall_{tau}h"]["value"] == pytest.approx(h / len(rows))
                    assert e["scores"][f"precision_{tau}h"]["value"] == pytest.approx(h / (h + f))
                warned = sum(1 for r in rows if r["warning_h"] is not None and r["warning_h"] >= 1)
                assert e["scores"]["warned_in_time"]["value"] == pytest.approx(warned / len(rows))
                assert warned + e["alarm_not_in_time"] + e["missed"] == len(rows)
                for d in e["distributions"].values():
                    assert sum(x["n"] for x in d) == len(rows) and d[0]["bin"] == lc.MISSED


def _with_start_errors(tables, errors):
    """The first caught 2-year floods of the flood pick get these start errors, at every lead."""
    out = json.loads(json.dumps(tables))
    for lead in LEADS:
        hit = [r for r in out["floods"] if (r["line"], r["model"], r["lead"]) == ("q2", "flood", lead) and r["hit_6h"]]
        assert len(hit) > len(errors)
        for r in hit:
            r.update(start_error_h=lead, warning_h=0)  # no warning left
        for r, x in zip(hit, errors):
            r.update(start_error_h=x, warning_h=lead - x)
    return out


def test_too_early_means_more_than_6_h_before_the_crossing_at_every_lead(tables):
    """6 h early is not too early, 7 h is; the limit does not move with the lead or the tolerance."""
    got = lc.summarise([_with_start_errors(tables, [-6, -7, -30, 0, -1])], n_boot=20)
    assert lc.EARLY_LIMIT_H == 6
    for lead in LEADS:
        e = got["flood_levels"]["q2"]["models"]["flood"][str(lead)]
        assert (e["warned_in_time"], e["in_time_too_early"], e["in_time_not_too_early"]) == (5, 2, 3)
        assert e["scores"]["in_time_not_too_early"]["value"] == pytest.approx(3 / e["n_floods"])
        assert e["scores"]["in_time_too_early"]["value"] == pytest.approx(2 / e["n_floods"])
        assert e["warned_in_time"] + e["alarm_not_in_time"] + e["missed"] == e["n_floods"]
        row = [x for x in lc.table_markdown(got).splitlines() if x.startswith(f"| {lead} h")][0].split(" | ")
        assert row[2].startswith(f"{100 * 5 / e['n_floods']:.0f} %") and row[3] == "2 of 5" and row[4].startswith(f"{100 * 3 / e['n_floods']:.0f} %")


def test_the_table_has_a_cell_under_every_heading(tables):
    lines = [x for x in lc.table_markdown(lc.summarise([tables], n_boot=20)).splitlines() if x.startswith("|")]
    assert len({x.count("|") for x in lines}) == 1
    head = lines[0].split(" | ")
    assert head[2:5] == ["Alarm in time", "Of these, more than 6 h early", "In time and not more than 6 h early"]
    assert head[5].startswith("Caught") and head[6].startswith("Alarms that were right")


def test_persistence_stands_apart_from_the_models(tables, tmp_path, monkeypatch):
    """Its own part after all model tables, in plain words; the same numbers; no line in any figure."""
    from src.baseline import wy_rotation_lead_figures as lf
    got = lc.summarise([tables], n_boot=20)
    text = lc.table_markdown(got)
    models, reference = text.split("\n# Copy of the last measured flow: ")
    assert reference.startswith("needs a gauge, not available in ungauged basins")
    assert "copy of the last" not in models.lower() and "persistence" not in models.lower()
    assert "Flood pick" not in reference and "NSE pick" not in reference
    assert text.count("never measured flow") == 1
    rows = [x.split(" | ") for x in reference.splitlines() if x.startswith("| ") and x[2].isdigit()]
    assert len(rows) == len(lc.LINES) * len(LEADS)
    for i, row in enumerate(rows):
        e = got["flood_levels"][lc.LINES[i // len(LEADS)]]["models"][lc.PERSISTENCE][str(LEADS[i % len(LEADS)])]
        assert row[3] == f"{e['in_time_too_early']:,} of {e['warned_in_time']:,}" and row[1] == f"{e['n_floods']:,}"
    # figures: the same picture whatever persistence scores
    figs = []
    monkeypatch.setattr(lf, "_finish", lambda fig, *a: figs.append(fig) or fig)
    lf.figure_size_nse(got, "unused.png", pick="flood", line="q2")
    assert len(figs[0].axes[1].containers) == 1 and figs[0].axes[1].get_legend() is None
    lf._plt().close(figs[0])
    assert list(lf.FIGURES)[:2] == ["alarm_in_time", "caught_floods_right_alarms"]


def test_the_alarm_in_time_figure_splits_the_early_alarms(tables, monkeypatch):
    from src.baseline import wy_rotation_lead_figures as lf
    kept = {}
    monkeypatch.setattr(lf, "_finish", lambda fig, *a: kept.setdefault("fig", fig))
    got = lc.summarise([_with_start_errors(tables, [-6, -7, -30, 0, -1])], n_boot=20)
    lf.figure_fate(got, "unused.png", pick="flood", line="q2")
    under = [t.get_text() for t in kept["fig"].axes[0].get_xticklabels()]
    bars = kept["fig"].axes[0].containers
    n = got["flood_levels"]["q2"]["models"]["flood"]["1"]["n_floods"]
    assert [b.get_label() for b in bars if b.get_label()[0] != "_"] == [
        "in time, at most 6 h early", "in time, but more than 6 h early", "alarm too late", "missed"]
    assert under == [f"{x} h\nin time: {500 / n:.0f} %" for x in LEADS]
    heights = [c.patches[0].get_height() for c in bars]
    for i in range(len(LEADS)):
        assert heights[4 * i:4 * i + 2] == pytest.approx([300 / n, 200 / n]) and sum(heights[4 * i:4 * i + 4]) == pytest.approx(100)
    lf._plt().close(kept["fig"])


def test_intervals_are_repeatable_and_paired_across_leads(tables):
    """Identical predictions at two leads must differ by exactly 0 in every resample."""
    twin = {**tables, "floods": [r for r in tables["floods"] if r["lead"] != 1],
            "alarms": [r for r in tables["alarms"] if r["lead"] != 1],
            "nse": [r for r in tables["nse"] if r["lead"] != 1]}
    for name in ("floods", "alarms", "nse"):
        twin[name] = twin[name] + [dict(r, lead=1) for r in tables[name] if r["lead"] == 6]
    a, b = lc.summarise([twin], n_boot=300), lc.summarise([twin], n_boot=300)
    assert a == b
    e = a["flood_levels"]["q2"]["models"]["flood"]
    for k, d in e["1"]["difference_from_6h"].items():
        assert d["value"] == 0 and d["interval"] == [0.0, 0.0], k
    assert e["1"]["scores"] == e["6"]["scores"]
    lo, hi = e["12"]["scores"]["recall_1h"]["interval"]
    assert lo <= e["12"]["scores"]["recall_1h"]["value"] <= hi and lo < hi
    assert a["median_nse"]["models"]["flood"]["1"]["difference_from_6h"] == {"value": 0.0, "interval": [0.0, 0.0]}


def test_the_intervals_resample_all_basins_of_the_population_as_the_6h_scores_do(tables, ref, events):
    """Also a basin without a scored year takes part in the draw; the draws are the same at every lead."""
    assert list(ref.population) == sorted(events["basins"]) == tables["meta"]["population"]
    basins = sorted([*ES.POP, "00000001"])  # shifts every position
    more, n = {**tables, "meta": {**tables["meta"], "population": basins}}, 60
    got = lc.summarise([more], n_boot=n)
    assert (got["n_basins"], got["resampling"]["n_population"], got["resampling"]["unit"]) == (4, 5, "basins")
    rng, draws = np.random.default_rng(lc.wa.BOOTSTRAP_SEED), []
    for _ in range(n):
        draws.append([basins[i] for i in rng.integers(0, 5, 5)])

    def recall(lead):
        rows = [r for r in tables["floods"] if (r["line"], r["model"], r["lead"]) == ("q2", "flood", lead)]
        return np.array([sum(d.count(r["basin"]) * r["hit_3h"] for r in rows) /
                         sum(d.count(r["basin"]) for r in rows) for d in draws])
    e = got["flood_levels"]["q2"]["models"]["flood"]["12"]
    np.testing.assert_allclose(e["scores"]["recall_3h"]["interval"],
                               np.percentile(recall(12), lc.wa.BOOT_PERCENTILES))
    np.testing.assert_allclose(e["difference_from_6h"]["recall_3h"]["interval"],
                               np.percentile(recall(12) - recall(6), lc.wa.BOOT_PERCENTILES))
    assert set(e["scores"]["recall_3h"]) == set(e["difference_from_6h"]["recall_3h"]) == {"value", "interval"}
    with pytest.raises(lc.LeadComparisonError, match="not in the population"):
        lc.summarise([{**tables, "meta": {**tables["meta"], "population": ES.POP[:2]}}], n_boot=5)


def test_the_draws_are_those_of_the_6h_scores(tables, monkeypatch):
    """2,000 resamples with the seed of the earlier scoring, drawn once for all leads."""
    seen, real = [], es.bootstrap_weights
    monkeypatch.setattr(es, "bootstrap_weights", lambda n, **kw: seen.append(real(n, **kw)) or seen[-1])
    got = lc.summarise([tables])
    assert (got["resampling"]["seed"], got["resampling"]["n"]) == (20261115, 2000)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], real(len(ES.POP)))


def test_the_table_says_that_the_ranges_treat_basins_as_independent(tables):
    text = lc.table_markdown(lc.summarise([tables], n_boot=20))
    assert "from resampling basins. The ranges treat basins as independent; one weather event can flood many " \
           "basins, so the real uncertainty is probably somewhat larger." in text


def _cells_match_the_summary(got, text):
    """Every share or count stands under its own heading, in every table."""
    lines, seen = text.splitlines(), 0
    names = {"flood": "Flood pick (main result)", "nse": "NSE pick", lc.PERSISTENCE: "copy of the last measured flow"}
    for line, d in got["flood_levels"].items():
        for model, name in names.items():
            at = lines.index(f"## {'2' if line == 'q2' else '5'}-year floods - {name}")
            head = [x.strip() for x in lines[at + 2].strip("|").split("|")]
            for k, lead in enumerate(got["leads"]):
                row = dict(zip(head, (x.strip() for x in lines[at + 4 + k].strip("|").split("|"))))
                e = d["models"][model][str(lead)]
                c, s = [e["counts"][f"{t}h"] for t in (6, 3, 1)], e["scores"]
                pick = lambda start: next(v for h, v in row.items() if h.startswith(start))
                assert row["Lead"] == f"{lead} h" and row["Floods"] == f"{e['n_floods']:,}"
                assert pick("Of these") == f"{e['in_time_too_early']:,} of {e['warned_in_time']:,}"
                if s is None:
                    assert pick("Alarm in time") == f"{e['warned_in_time']:,} floods"
                    assert pick("In time and not") == f"{e['in_time_not_too_early']:,} floods"
                    assert pick("Caught") == " / ".join(str(x["hits"]) for x in c)
                    assert pick("Alarms that were right") == " / ".join(
                        f"{x['hits']} of {x['hits'] + x['false_alarms']}" for x in c)
                else:
                    assert pick("Alarm in time") == lc._pct(s["warned_in_time"])
                    assert pick("In time and not") == lc._pct(s["in_time_not_too_early"])
                    assert pick("Caught") == " / ".join(lc._pct(s[f"recall_{t}h"]) for t in (6, 3, 1))
                    assert pick("Alarms that were right") == " / ".join(lc._pct(s[f"precision_{t}h"]) for t in (6, 3, 1))
                seen += 1
    assert seen == 2 * 3 * len(got["leads"])


def test_every_value_stands_under_its_own_heading(tables):
    got = lc.summarise([tables], n_boot=20)
    _cells_match_the_summary(got, lc.table_markdown(got))


def test_few_floods_give_counts_only(tables):
    keep = {r["flood"] for r in tables["floods"] if r["line"] == "q5"}
    few = json.loads(json.dumps(tables))
    few["meta"]["flood_counts"]["q5"]["compared"] = lc.SMALL_CELL - 1
    got = lc.summarise([few], n_boot=50)
    d = got["flood_levels"]["q5"]
    assert keep and d["counts_only"] and all(e["scores"] is None for m in d["models"].values() for e in m.values())
    assert not got["flood_levels"]["q2"]["counts_only"]
    for m in d["models"].values():  # three different counts, so that a wrong column shows
        for e in m.values():
            e.update(warned_in_time=7, in_time_too_early=2, in_time_not_too_early=5)
    text = lc.table_markdown(got)
    assert "With fewer than 30 floods only counts are given; with fewer than 30 caught floods no medians" in text
    _cells_match_the_summary(got, text)


def test_few_caught_floods_give_counts_and_no_medians(tables, tmp_path):
    n = sum(r["hit_6h"] for r in tables["floods"] if (r["line"], r["model"], r["lead"]) == ("q2", "flood", 12))
    assert n >= 30
    few, left = json.loads(json.dumps(tables)), 29
    for r in few["floods"]:
        if (r["line"], r["model"], r["lead"]) == ("q2", "flood", 12) and r["hit_6h"]:
            if left:
                left -= 1
            else:
                r.update(hit_6h=0, hit_3h=0, hit_1h=0, start_error_h=None, warning_h=None, peak_time_error_h=None,
                         peak_size_error=None)
    got = lc.summarise([few], n_boot=50)
    e = got["flood_levels"]["q2"]["models"]["flood"]
    assert "30 caught floods" in e["12"]["timing_counts_only"] and e["12"]["scores"] is not None
    assert set(e["12"]["detected_floods_only"].values()) == {None}
    assert e["12"]["distributions"]["start_error_h"][0]["n"] == e["12"]["n_floods"] - 29
    assert e["6"]["timing_counts_only"] is None and e["6"]["detected_floods_only"]["start_error_h"]
    row = next(x for x in lc.table_markdown(got).splitlines() if x.startswith("| 12 h"))
    assert row.count("only 29 caught") == 2
    from src.baseline import wy_rotation_lead_figures as lf
    assert len(lf.draw_all(got, tmp_path)) == 8


def test_a_pooled_cell_needs_enough_caught_floods_in_every_cycle(tables):
    second = json.loads(json.dumps(tables))
    second["meta"]["cycle"] = 4
    for name in ("floods", "alarms", "nse"):
        for r in second[name]:
            r["cycle"] = 4
    for r in second["floods"]:
        if r["lead"] == 1 and r["model"] == "flood":
            r.update(hit_6h=0, hit_3h=0, hit_1h=0, start_error_h=None, warning_h=None, peak_time_error_h=None,
                     peak_size_error=None)
    e = lc.summarise([tables, second], n_boot=20)["flood_levels"]["q2"]["models"]["flood"]
    assert "cycle(s) [4]" in e["1"]["timing_counts_only"] and e["6"]["timing_counts_only"] is None


def test_the_summary_refuses_the_same_cycle_twice(tables):
    with pytest.raises(lc.LeadComparisonError, match="distinct"):
        lc.summarise([tables, tables], n_boot=10)


# --------------------------------------------------------------------------- compare and summary through the script

@pytest.fixture(scope="module")
def folders(world, frozen, scored, sealed, series, tmp_path_factory):
    """Score folders as the per-lead steps leave them."""
    root = tmp_path_factory.mktemp("cmp")
    runs = []
    for lead in NEW:
        p = root / f"contract{lead}.json"
        p.write_bytes(lcon.lead_contract_text(lead).encode())
        runs.append({"cycle": CYCLE, "lead_hours": lead, "run_id": f"run-lead{lead}", "config_dir": str(root),
                     "split_contract": {"path": str(p)}})
    (root / "new.json").write_text(json.dumps({"runs": runs}))
    base_id = f"wyrot-c{CYCLE}-base"
    (root / "base.json").write_text(json.dumps({"runs": [
        {"cycle": CYCLE, "arm": "base", "run_id": base_id, "config_dir": str(root)}]}))
    roles6 = {}
    for lead in LEADS:
        spec = ls.lead_spec(world["contract"] if lead == 6 else root / f"contract{lead}.json", cycle=CYCLE)
        d = root / "out" / f"cycle{CYCLE}" / f"lead{lead:02d}" / "test_year"
        d.mkdir(parents=True)
        roles = {}
        for rule in ls.RULES:
            f = d / ls.SERIES_TEMPLATE.format(rule=rule)
            ls.write_series(f, sealed[(lead, rule)], spec=spec, epoch=EPOCH[rule], rule=rule)
            med = float(np.median([lc.raw_space_metrics(s[2], s[3])["nse"] for s in series[(lead, rule)].values()]))
            roles[rule] = {"epoch": EPOCH[rule], "series": {"file": f.name, "sha256": sc.sha256_file(f)},
                           "statistics": {"metrics": {"nse": {"median": med}}}}
        (d / ls.SCORES_NAME).write_text(json.dumps({
            "cycle": CYCLE, "lead_hours": lead, "contract_checksum_sha256": spec.contract_checksum,
            "run_id": base_id if lead == 6 else f"run-lead{lead}", "package_root": str(world["data_dir"]),
            "roles": roles}))
        if lead == 6:
            roles6 = roles
    ev = root / "events"
    (ev / f"cycle{CYCLE}").mkdir(parents=True)
    import shutil
    shutil.copytree(frozen["dir"], ev / "frozen")
    name = es.SCORE_TEMPLATE.format(cycle=CYCLE)
    shutil.copy(world["root"] / "out" / "scores" / name, ev / f"cycle{CYCLE}" / name)
    h = root / "hours" / f"cycle{CYCLE}" / "scores"
    h.mkdir(parents=True)
    (h / "assessment_scores.json").write_text(json.dumps({"roles": {
        f"base_{r}": {"run_id": base_id, "epoch": EPOCH[r], "statistics": roles6[r]["statistics"]} for r in ls.RULES}}))
    return {"root": root, "frozen_sha": frozen["manifest_sha256"], "event_sha": sc.sha256_file(ev / f"cycle{CYCLE}" / name),
            "hour_sha": sc.sha256_file(h / "assessment_scores.json")}


def _argv(f, step, out="out", **over):
    r = f["root"]
    argv = [step, "--manifest", r / "new.json", "--baseline-manifest", r / "base.json", "--baseline-contract",
            f["contract"], "--event-root", r / "events", "--baseline-scores-root", r / "hours", "--out-root", r / out]
    if step == "compare":
        argv += ["--cycle", CYCLE, "--frozen-manifest-sha256", f["frozen_sha"],
                 "--saved-event-sha256", over.get("event_sha", f["event_sha"]),
                 "--saved-assessment-sha256", over.get("hour_sha", f["hour_sha"])]
    else:
        argv += ["--cycles", CYCLE]
    return [str(x) for x in argv]


@pytest.fixture
def cli(folders, world, monkeypatch):
    monkeypatch.setattr(CLI, "population", lambda path: list(ES.POP))
    monkeypatch.setattr(CLI, "PROJECT_ROOT", world["root"])
    folders["contract"] = world["contract"]
    return folders


def test_compare_refuses_changed_saved_results_or_a_changed_series(cli, tmp_path):
    with pytest.raises(SystemExit, match="not the published"):
        CLI.main(_argv(cli, "compare", event_sha="0" * 64))
    f = cli["root"] / "out" / "cycle3" / "lead12" / "test_year" / ls.SERIES_TEMPLATE.format(rule="nse")
    data = f.read_bytes()
    f.write_bytes(data + b" ")
    try:
        with pytest.raises(SystemExit, match="not the file its score summary cites"):
            CLI.main(_argv(cli, "compare"))
    finally:
        f.write_bytes(data)
    assert not (cli["root"] / "out" / "cycle3" / "comparison").exists()


def test_the_same_statistics_may_differ_only_by_computer_rounding():
    """KGE changes in its last digits with the processor type; nothing else may differ."""
    saved = {"nse": {"median": 0.306, "count": 2305, "none": None, "name": "flood"}, "list": [0.1, 2]}

    def changed(key, value):
        return {**saved, "nse": {**saved["nse"], key: value}}

    same = CLI.same_statistics
    assert same(saved, saved)
    assert same(changed("median", 0.306 * (1 + 1e-14)), saved)
    for other in (changed("median", 0.306 * (1 + 1e-6)), changed("median", None), changed("median", float("nan")),
                  changed("count", 2306), changed("count", 2305.0), changed("none", 0.0), changed("name", "nse"),
                  changed("extra", 1), {"nse": saved["nse"]}, {**saved, "list": [0.1, 2, 3]}, {**saved, "list": [0.1, 3]}):
        assert not same(other, saved) and not same(saved, other)


@pytest.mark.parametrize("change", ["value", "count"])
def test_compare_refuses_saved_hour_scores_that_differ_by_more_than_rounding(cli, change):
    f = cli["root"] / "hours" / "cycle3" / "scores" / "assessment_scores.json"
    data = f.read_bytes()
    saved = json.loads(data)
    nse = saved["roles"]["base_flood"]["statistics"]["metrics"]["nse"]
    if change == "value":
        nse["median"] *= 1 + 1e-6
    else:
        nse["count"] = 2
    f.write_text(json.dumps(saved))
    try:
        with pytest.raises(SystemExit, match="hour-based scores differ"):
            CLI.main(_argv(cli, "compare", hour_sha=sc.sha256_file(f)))
    finally:
        f.write_bytes(data)
    assert not (cli["root"] / "out" / "cycle3" / "comparison").exists()


def test_compare_and_summary_write_the_table_and_the_figures(cli, tables, monkeypatch):
    assert CLI.main(_argv(cli, "compare")) == 0
    out = cli["root"] / "out"
    back = lc.read_cycle(out / "cycle3" / "comparison")
    for name in ("floods", "alarms", "nse"):  # rows may come in another lead order
        key = lambda r: tuple(str(r[k]) for k in ("line", "model", "lead", "basin", "flood", "start_h") if k in r)
        assert sorted(back[name], key=key) == sorted(tables[name], key=key)
    check = back["meta"]["sources"]["six_hour_check"]
    assert all(check[r]["passed"] and check[r]["reference"] == "package" for r in ls.RULES)
    with pytest.raises(SystemExit, match="compared once"):
        CLI.main(_argv(cli, "compare"))
    # A figure that fails leaves the comparison as it is; the summary alone can be made afterwards.
    from src.baseline import wy_rotation_lead_figures as lf
    with monkeypatch.context() as mp:
        mp.setattr(lf, "draw_all", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            CLI.main(_argv(cli, "summary"))
    assert not (out / "summary_cycle3").exists()
    assert CLI.main(_argv(cli, "summary")) == 0
    s = out / "summary_cycle3"
    text = (s / "TABLE.md").read_text(encoding="utf-8")
    assert "no conclusion" in text.lower() and text.count("| 12 h |") == 6
    assert len(list((s / "figures").glob("*.png"))) == 8
    assert json.loads((s / "lead_comparison.json").read_text())["cycles"] == [3]
