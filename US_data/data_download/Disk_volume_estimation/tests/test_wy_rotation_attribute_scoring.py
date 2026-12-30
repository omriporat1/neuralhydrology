"""Scoring of the 6 h runs with and without the nine gauge-based attributes
(``src/baseline/wy_rotation_attribute_comparison.py``, its script and job files).

Synthetic data only, from the fixtures of the lead-time scoring and comparison
tests. No real run, prediction, package file or score is read; no closed scope
is opened. Expected counts come from plain loops.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import wy_rotation_assessment as wa
from src.baseline import wy_rotation_attribute_comparison as ac
from src.baseline import wy_rotation_event_scores as es
from src.baseline import wy_rotation_lead_comparison as lc
from src.baseline import wy_rotation_lead_scoring as ls
from src.baseline import wy_rotation_scoring as sc
from src.baseline.wy_rotation_runs import NO_GAUGE_CAMPAIGN_ID

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _load("_attr_lead_scoring_fixtures", Path(__file__).with_name("test_wy_rotation_lead_scoring.py"))
C = _load("_attr_lead_comparison_fixtures", Path(__file__).with_name("test_wy_rotation_lead_comparison.py"))
CLI = _load("_attr_scoring_cli", ROOT / "scripts" / "wy_rotation_attribute_scoring.py")
A, F, ES = L.A, L.F, C.ES
world, frozen, fake_nh, scored, _rc = ES.world, ES.frozen, ES.fake_nh, ES.scored, ES._matplotlib_rc_from_file
events, ref = C.events, C.ref
BUDGET, CYCLE = L.BUDGET, C.CYCLE


@pytest.fixture(scope="module", autouse=True)
def _no_ruamel():
    mp = pytest.MonkeyPatch()
    mp.setattr(nre, "_read_run_config", F._safe_read_run_config)
    yield
    mp.undo()


# =========================================================================== steps of one run

class World:
    """Cycle 1: the existing 6 h run with its picks, the new run, and the script's folders."""

    def __init__(self, root: Path):
        self.root, self.out = root, root / "out"
        L.write_package(root / "package")
        self.contract = L.write_contract(root / "contract.json", 6)
        self.table = L.table(root / "eligibility", None, stamp=False)
        for name, extra in (("base", {}), ("new", {"campaign_id": NO_GAUGE_CAMPAIGN_ID})):
            d = A.make_run(root, self.contract, name=name)
            nh = A._nh_run_dir(d)
            A._write_config(nh, dict(A._config(nh), target_variables=[sc.TARGET]))
            for e in F.EPOCHS:
                (nh / f"model_epoch{e:03d}.pt").write_bytes(b"weights")
            (nh / "output.log").write_text("".join(
                f"2026-12-29 16:33:48,933: Epoch {e} average loss: avg_loss: {4 - e / 10:.5f}, avg_total_loss: 1.0\n"
                for e in F.EPOCHS), encoding="utf-8")
            (root / f"{name}.json").write_text(json.dumps({**extra, "split_contract": {"path": str(self.contract)}, "runs": [
                {"cycle": 1, "run_id": A._run_id(d), "config_dir": str(d)}]}), encoding="utf-8")

    def row(self, name):
        return json.loads((self.root / f"{name}.json").read_text())["runs"][0]

    def argv(self, step, *extra, out=None, manifest="new.json"):
        return [step, "--cycle", "1", "--manifest", str(self.root / manifest), "--baseline-manifest",
                str(self.root / "base.json"), "--baseline-contract", str(self.contract), "--baseline-table",
                str(self.table), "--baseline-picks-root", str(self.root / "picks"), "--out-root", str(out or self.out),
                "--budget-epochs", str(BUDGET), *map(str, extra)]

    def main(self, step, *extra, **kw):
        return CLI.main(self.argv(step, *extra, **kw))


def _patch(mp, w):
    def verify(manifest, index):
        return {"config": dict(A._config(A._nh_run_dir(manifest["runs"][index]["config_dir"])), run_dir="elsewhere")}

    mp.setattr(CLI.lead_cli, "population", lambda path: list(F.POP))
    mp.setattr(CLI, "BASELINE_TABLE_SHA", sc.sha256_file(w.table))
    mp.setattr(ls, "check_finished_run", partial(ls.check_finished_run, verify_row=verify))
    mp.setattr(ls, "evaluate_test_year", partial(ls.evaluate_test_year, tester_factory=A.FakeTester))
    mp.setattr(ls, "score_test_year", partial(ls.score_test_year, missing_counter=A.no_missing_targets))


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    w = World(tmp_path_factory.mktemp("attr"))
    with pytest.MonkeyPatch.context() as mp:
        _patch(mp, w)
        args = CLI._parser().parse_args(w.argv("pick"))
        CLI.pick_epochs(CLI.Run(args, ac.BASELINE), w.table)  # the picks the published run has already
        ls.evaluate_test_year(ls.lead_spec(w.contract, cycle=1), picks_dir=w.root / "picks" / "cycle1",
                              config_dir=w.row("base")["config_dir"], population=F.POP, project_root=ROOT,
                              budget_epochs=BUDGET)
        before = _bytes(w.root / "picks")
        assert w.main("check-run") == 0
        assert w.main("pick") == 0
        assert w.main("check-run") == 0  # a restarted job checks again after the choice
        A.FakeTester.calls = []
        assert w.main("evaluate", "--preflight") == 0
        assert A.FakeTester.calls == []  # the preflight predicts nothing
        assert w.main("evaluate") == 0
        assert {d for d, _e in A.FakeTester.calls} == {A._nh_run_dir(w.row("new")["config_dir"])}
        for version in ac.VERSIONS:
            assert w.main("score", "--version", version) == 0
        assert _bytes(w.root / "picks") == before  # the published picks are only read
    return w


def _bytes(folder):
    return {p: p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


def test_both_versions_are_scored_for_their_own_picked_epochs(chain):
    for version, name in ((ac.BASELINE, "base"), (ac.WITHOUT, "new")):
        d = chain.out / "cycle1" / version / "test_year"
        s = json.loads((d / ls.SCORES_NAME).read_text())
        assert (s["run_id"], s["lead_hours"], s["water_year"]) == (chain.row(name)["run_id"], 6, 2021)
        for rule in ls.RULES:
            assert s["roles"][rule]["epoch"] == F.expected_pick([0.0], rule)[0]
    new = A._nh_run_dir(chain.row("new")["config_dir"])
    assert set(wa._existing_test_epochs(new)) == {F.expected_pick([0.0], r)[0] for r in ls.RULES}


def test_a_run_is_scored_once_and_nothing_starts_without_the_run_check(chain, tmp_path, monkeypatch):
    _patch(monkeypatch, chain)
    for version in ac.VERSIONS:
        with pytest.raises(SystemExit, match="scored once"):
            chain.main("score", "--version", version)
    A.FakeTester.calls = []
    for step, *extra in (("pick",), ("evaluate",), ("score", "--version", ac.WITHOUT)):
        with pytest.raises(SystemExit, match="technical check"):
            chain.main(step, *extra, out=tmp_path / "o")
    assert A.FakeTester.calls == [] and not list(tmp_path.rglob("*.npz"))


def test_the_baseline_manifest_or_another_table_is_refused(chain, tmp_path, monkeypatch):
    _patch(monkeypatch, chain)
    with pytest.raises(SystemExit, match=f"not {NO_GAUGE_CAMPAIGN_ID}"):
        chain.main("check-run", manifest="base.json")
    shutil.copytree(chain.out / "cycle1" / ac.WITHOUT, tmp_path / "o" / "cycle1" / ac.WITHOUT,
                    ignore=shutil.ignore_patterns("picks", "test_year"))
    monkeypatch.setattr(CLI, "BASELINE_TABLE_SHA", "0" * 64)
    with pytest.raises(SystemExit, match="REFUSE"):
        chain.main("pick", out=tmp_path / "o")
    assert not (tmp_path / "o" / "cycle1" / ac.WITHOUT / "picks").exists()


# =========================================================================== the comparison of one cycle

@pytest.fixture(scope="module")
def sealed(world, fake_nh):
    """The published 6 h series the real scorer reads, and a made-up new version: 1 h (flood pick) and
    3 h (NSE pick) late, a bit too low, with missed bumps and false alarms."""
    run = ES._stage_c(world, CYCLE).parent / "base" / "runs" / "exp"
    out = {(ac.BASELINE, r): fake_nh(run_dir=run, period="test", epoch=C.EPOCH[r], package_root=world["data_dir"],
                                     basin_ids=ES.POP, target_variable=sc.TARGET, lead_hours=6)["series"]
           for r in ls.RULES}
    for rule, late in (("flood", 1), ("nse", 3)):
        out[(ac.WITHOUT, rule)] = {b: _late(s, b, late) for b, s in out[(ac.BASELINE, rule)].items()}
    return out


def _late(s, basin, hours):
    """The same scored hours and observations with another prediction (as ``made_up`` of the lead tests)."""
    grid = pd.DatetimeIndex(s.dates) + pd.Timedelta(hours=6)
    sim = 0.93 * ES._flow(basin, grid - pd.Timedelta(hours=hours))
    n = ((grid - grid[0]) // pd.Timedelta(hours=1)).to_numpy() + 13 * ES.POP.index(basin)
    sim[(n // ES.PERIOD_H) % 7 == 6] = 1.0
    sim[(n % 611) == 46] = 20.0
    return dataclasses.replace(s, sim_m3s=sim, sealed_metrics={})


@pytest.fixture(scope="module")
def series(sealed):
    return {k: C.as_tuples(v) for k, v in sealed.items()}


@pytest.fixture(scope="module")
def tables(series, ref):
    return ac.compare_versions(series, ref)


def test_the_counts_match_a_plain_loop_on_one_flood_list(tables, series, ref):
    # the plain loop of the lead comparison, with the version in the place of the lead's name
    grids = {(6, f"{v}|{r}"): s for (v, r), s in series.items()}
    floods, alarms, dropped = C.loop_tables(grids, ref)
    got, count = {}, dict.fromkeys(alarms, 0)
    for v in ac.VERSIONS:
        for r in tables[v]["floods"]:
            assert r["model"] in ls.RULES and r["lead"] == 6
            got[(r["line"], f"{v}|{r['model']}", 6, r["basin"], r["flood"])] = (
                r["hit_6h"], r["hit_3h"], r["hit_1h"], r["start_error_h"], r["peak_time_error_h"])
        for r in tables[v]["alarms"]:
            count[(r["line"], f"{v}|{r['model']}", 6, r["basin"], 6)] += r["false_6h"]
        c = tables[v]["meta"]["flood_counts"]
        assert sum(x["dropped_everywhere"] for x in c.values()) == dropped
        assert c["q2"]["compared"] == len({k[3:] for k in floods if k[0] == "q2"}) > 0
    assert got == floods
    six = {k: n for k, n in alarms.items() if k[4] == 6}
    assert {k: count[k] for k in six} == six and sum(six.values()) > 0


def test_the_same_series_twice_gives_no_difference_at_all(series, ref):
    same = {(v, r): series[(ac.BASELINE, r)] for v in ac.VERSIONS for r in ls.RULES}
    t = ac.compare_versions(same, ref)
    s = ac.summarise([_cycle(t)], n_boot=50)
    for p in s["picks"].values():
        d = p["flood_levels"]["q2"]["pooled"]["difference"]
        assert d is not None and all(x["value"] == 0 and list(x["interval"]) == [0, 0] for x in d.values())
        assert p["median_nse"]["pooled"]["difference"]["value"] == 0


@pytest.mark.parametrize("change", ["hour", "area", "basin", "pick", "obs"])
def test_other_hours_basins_areas_or_observations_are_refused(series, ref, change):
    key, b = (ac.WITHOUT, "nse"), ES.POP[0]
    one = dict(series[key])
    area, dates, obs, sim = one[b]
    if change == "hour":
        one[b] = (area, dates[1:], obs[1:], sim[1:])
    elif change == "area":
        one[b] = (area * 1.001, dates, obs, sim)
    elif change == "obs":
        one[b] = (area, dates, obs * 1.01, sim)
    elif change == "basin":
        del one[b]
    edited = {**series, key: one}
    if change == "pick":
        del edited[key]
    with pytest.raises(sc.WyRotationScoringError):
        ac.compare_versions(edited, ref)


def _cycle(tables, published=None, cycle=CYCLE):
    zero = {r: {l: dict.fromkeys(ac.PUBLISHED_BASELINE, 0) for l in lc.LINES} for r in ls.RULES}
    return {"cycle": cycle, "tables": tables, "saved_baseline_counts": published or zero}


SOURCES = {v: {"run_id": v} for v in ac.VERSIONS}


def test_tables_round_trip_and_a_changed_file_is_refused(tables, tmp_path):
    zero = _cycle(tables)["saved_baseline_counts"]
    ac.write_comparison(tables, tmp_path / "c", sources=SOURCES, published=zero)
    back = ac.read_comparison(tmp_path / "c")
    assert back["cycle"] == CYCLE and back["saved_baseline_counts"] == zero
    assert ac.summarise([back], n_boot=20) == ac.summarise([_cycle(tables)], n_boot=20)
    with pytest.raises(FileExistsError):
        ac.write_comparison(tables, tmp_path / "c", sources=SOURCES, published=zero)
    for p in sorted(p for p in (tmp_path / "c").rglob("*") if p.is_file() and p.parent != tmp_path / "c"):
        data = p.read_bytes()
        p.write_bytes(data + b" ")
        with pytest.raises(sc.WyRotationScoringError):
            ac.read_comparison(tmp_path / "c")
        p.write_bytes(data)
    a, b = (tmp_path / "c" / v for v in ac.VERSIONS)  # the two versions exchanged
    a.rename(tmp_path / "x"), b.rename(a), (tmp_path / "x").rename(b)
    with pytest.raises(ac.AttributeComparisonError):
        ac.read_comparison(tmp_path / "c")


def test_the_saved_counts_are_those_of_the_saved_6h_scores(world, scored, series, ref):
    """Counted from the saved file and, apart from it, from the series themselves."""
    for rule in ls.RULES:
        got = ac.saved_counts(C.saved_evaluation(world, rule))["q2"]
        # the baseline alone: its own flood list, as saved
        t = lc.compare_cycle({(6, r): series[(ac.BASELINE, rule)] for r in ls.RULES}, ref)
        f = [r for r in t["floods"] if r["model"] == rule and r["line"] == "q2"]
        lead = [r for r in f if r["warning_h"] is not None and r["warning_h"] >= 1]
        assert got == {"floods": len(f), "caught": sum(r["hit_6h"] for r in f), "alarm_in_time": len(lead),
                       "more_than_6h_early": sum(r["start_error_h"] < -6 for r in lead),
                       "false_alarms": sum(r["false_6h"] for r in t["alarms"]
                                           if r["model"] == rule and r["line"] == "q2")}
        assert got["caught"] > 0


# =========================================================================== the approved rule

def _years(**kw):
    return {c: {m: kw[m][c - 1] for m in ac.RULE_MEASURES} for c in ac.ALL_CYCLES}


UP, DOWN5 = [0.01] * 5, [-0.03] * 5
DOWN4, DOWN3 = [-0.05] * 4 + [0.02], [-0.06] * 3 + [0.01] * 2


@pytest.mark.parametrize("warned, precision, years_w, years_p, want", [
    (0.01, 0.01, UP, UP, ac.NO_CLEAR_LOSS),
    (-0.02, -0.02, DOWN5, DOWN5, ac.NO_CLEAR_LOSS),  # exactly 2 points is not more than 2
    (0.30 - 0.32, 0.0, DOWN5, UP, ac.NO_CLEAR_LOSS),  # also with computer rounding
    (-0.0201, 0.05, DOWN5, UP, ac.CLEAR_COST),
    (-0.03, 0.05, DOWN4, UP, ac.CLEAR_COST),
    (-0.03, 0.05, DOWN3, UP, ac.OPEN),
    (0.05, -0.03, UP, DOWN4, ac.CLEAR_COST),  # the share of real alarms counts as much
    (0.05, -0.03, UP, DOWN3, ac.OPEN),
    (-0.03, -0.01, DOWN3, DOWN5, ac.OPEN),  # the years must belong to the measure that fell
    (-0.03, -0.03, DOWN3, DOWN4, ac.CLEAR_COST)])
def test_the_rule_of_the_plan(warned, precision, years_w, years_p, want):
    got = ac.rule_outcome({"warned_in_time": warned, "precision_6h": precision},
                          _years(warned_in_time=years_w, precision_6h=years_p))
    assert got["outcome"] == want


def test_the_rule_needs_all_five_years_and_defined_numbers():
    pooled = {"warned_in_time": 0.0, "precision_6h": 0.0}
    years = _years(warned_in_time=UP, precision_6h=UP)
    assert ac.rule_outcome(pooled, {c: years[c] for c in (1, 2, 3, 4)}) is None
    with pytest.raises(ac.AttributeComparisonError, match="undefined"):
        ac.rule_outcome({**pooled, "precision_6h": float("nan")}, years)
    years[2]["warned_in_time"] = float("nan")
    with pytest.raises(ac.AttributeComparisonError, match="undefined"):
        ac.rule_outcome(pooled, years)


# --------------------------------------------------------------------------- five made-up test years

BASINS = [f"{i:08d}" for i in range(1, 41)]


def _made_table(cycle, version, n_in_time, n_false):
    """40 floods, one per basin: ``n_in_time`` with an alarm 4 h ahead, the next five caught too late,
    the rest missed; ``n_false`` false alarms. Both picks alike."""
    floods, alarms, nse = [], [], []
    for rule in ls.RULES:
        for i, b in enumerate(BASINS):
            kind = 0 if i < n_in_time else 1 if i < n_in_time + 5 else 2
            start = (-(8 if i < 2 else -2) if kind == 0 else 6) if kind < 2 else None
            floods.append({"line": "q2", "model": rule, "lead": 6, "basin": b, "start_h": 100 * i, "flood": 0,
                           "cycle": cycle, "start_error_h": start, "warning_h": None if start is None else 6 - start,
                           "peak_time_error_h": None if start is None else 0,
                           **{f"hit_{t}h": int(kind < 2) for t in lc.TOLERANCES}})
        alarms += [{"line": "q2", "model": rule, "lead": 6, "basin": BASINS[i % 40], "start_h": i, "cycle": cycle,
                    **{f"false_{t}h": 1 for t in lc.TOLERANCES}} for i in range(n_false)]
        nse += [{"cycle": cycle, "model": rule, "lead": 6, "basin": b,
                 "nse": 0.4 + 0.01 * i - 0.05 * (version == ac.WITHOUT)} for i, b in enumerate(BASINS)]
    return {"floods": floods, "alarms": alarms, "nse": nse, "meta": {
        "cycle": cycle, "water_year": 2020 + cycle, "population": BASINS, "reference": "package", "version": version,
        "flood_counts": {"q2": {"dropped_everywhere": 0, "compared": 40}, "q5": {"dropped_everywhere": 0, "compared": 0}}}}


def _five(without=(10, 10, 10, 10, 10), n_false=20):
    counts = {"floods": 40, "caught": 17, "alarm_in_time": 12, "more_than_6h_early": 2, "false_alarms": 20}
    zero = dict.fromkeys(counts, 0)
    saved = {r: {"q2": counts, "q5": zero} for r in ls.RULES}
    return [_cycle({ac.BASELINE: _made_table(c, ac.BASELINE, 12, 20),
                    ac.WITHOUT: _made_table(c, ac.WITHOUT, without[c - 1], n_false)}, saved, c)
            for c in ac.ALL_CYCLES], {k: 5 * v for k, v in counts.items()}


def test_five_test_years_give_the_shares_the_differences_and_the_outcome():
    cycles, published = _five()
    s = ac.summarise(cycles[::-1], n_boot=200, published=published)  # the order given does not matter
    main = s["picks"]["flood"]["flood_levels"]["q2"]
    b, w, d = (main["pooled"][k] for k in (ac.BASELINE, ac.WITHOUT, "difference"))
    assert (b["floods"], b["caught"], b["alarm_in_time"], b["more_than_6h_early"], b["false_alarms"]) == \
        (200, 85, 60, 10, 100)
    assert b["shares"]["warned_in_time"]["value"] == pytest.approx(0.30)
    assert d["warned_in_time"]["value"] == pytest.approx(50 / 200 - 60 / 200)
    assert d["recall_6h"]["value"] == pytest.approx(75 / 200 - 85 / 200)
    assert d["precision_6h"]["value"] == pytest.approx(75 / 175 - 85 / 185)
    assert d["in_time_too_early"]["value"] == 0
    assert d["warned_in_time"]["interval"][0] < d["warned_in_time"]["value"] <= d["warned_in_time"]["interval"][1]
    assert s["rule"]["outcome"] == ac.CLEAR_COST
    assert s["rule"]["measures"]["warned_in_time"]["test_years_in_which_it_falls"] == 5
    assert s["picks"]["flood"]["median_nse"]["pooled"]["difference"]["value"] == pytest.approx(-0.05)
    assert sum(x["share"] for x in w["warning_h"]) == pytest.approx(1)  # missed floods included
    text = ac.table_markdown(s)
    assert "Outcome under the rule fixed before training: clear cost" in text and "| 2021 | 40 |" in text
    head = [line for line in text.splitlines() if line.startswith("| Floods with an alarm in time")][0]
    assert "30.0 %" in head and "25.0 %" in head and "-5.0 points" in head
    assert "nothing about skill in ungauged basins" in text


def test_no_clear_loss_is_not_called_equal_and_two_bad_years_stay_open():
    cycles, published = _five(without=(12, 12, 12, 12, 12))
    text = ac.table_markdown(ac.summarise(cycles, n_boot=20, published=published))
    assert "no clear loss" in text and "does not show that the two versions are equal" in text
    cycles, published = _five(without=(7, 7, 12, 12, 13), n_false=10)
    s = ac.summarise(cycles, n_boot=20, published=published)
    assert s["rule"]["outcome"] == ac.OPEN and "separate approval" in ac.table_markdown(s)


def test_the_published_totals_must_come_out_first_and_a_part_gives_no_outcome():
    cycles, published = _five()
    with pytest.raises(ac.AttributeComparisonError, match="published"):
        ac.summarise(cycles, n_boot=20, published={**published, "caught": 84})
    with pytest.raises(ac.AttributeComparisonError, match="published"):
        ac.summarise(cycles, n_boot=20)  # the real published numbers are the default
    part = ac.summarise(cycles[:4], n_boot=20)
    assert part["rule"] is None and "no outcome is given" in ac.table_markdown(part)
    for bad in ([], [cycles[0], cycles[0]]):
        with pytest.raises(ac.AttributeComparisonError, match="every test year once"):
            ac.summarise(bad, n_boot=20)


def test_the_published_totals_are_those_of_the_plan():
    plan = ROOT / ".scratch_local" / "static_attr_test_20261230" / "PLAN.md"
    if not plan.is_file():
        pytest.skip("plan not present locally")
    text, n = plan.read_text(encoding="utf-8"), ac.PUBLISHED_BASELINE
    assert f"({n['alarm_in_time']:,} of {n['floods']:,})" in text
    assert f"{100 * n['more_than_6h_early'] / n['floods']:.1f} % ({n['more_than_6h_early']})" in text
    assert f"Floods caught | {100 * n['caught'] / n['floods']:.1f} %" in text
    assert f"Alarms that were real | {100 * n['caught'] / (n['caught'] + n['false_alarms']):.1f} %" in text


# =========================================================================== compare and summary through the script

@pytest.fixture
def folders(world, frozen, scored, sealed, tmp_path, monkeypatch):
    """Score folders as the per-run steps leave them, and the published result files."""
    root, spec = tmp_path, ls.lead_spec(world["contract"], cycle=CYCLE)
    base_id, roles = f"wyrot-c{CYCLE}-base", {}
    for v, run_id, extra in ((ac.BASELINE, base_id, {}), (ac.WITHOUT, "new", {"campaign_id": NO_GAUGE_CAMPAIGN_ID})):
        (root / f"{v}.json").write_text(json.dumps({**extra, "runs": [
            {"cycle": CYCLE, "run_id": run_id, "config_dir": str(root)}]}))
        d = root / "out" / f"cycle{CYCLE}" / v / "test_year"
        d.mkdir(parents=True)
        roles[v] = {}
        for rule in ls.RULES:
            f = d / ls.SERIES_TEMPLATE.format(rule=rule)
            ls.write_series(f, sealed[(v, rule)], spec=spec, epoch=C.EPOCH[rule], rule=rule)
            med = float(np.median([lc.raw_space_metrics(s.obs_m3s, s.sim_m3s)["nse"]
                                   for s in sealed[(v, rule)].values()]))
            roles[v][rule] = {"epoch": C.EPOCH[rule], "series": {"file": f.name, "sha256": sc.sha256_file(f)},
                              "statistics": {"metrics": {"nse": {"median": med}}}}
        (d / ls.SCORES_NAME).write_text(json.dumps({
            "cycle": CYCLE, "lead_hours": 6, "contract_checksum_sha256": spec.contract_checksum, "run_id": run_id,
            "package_root": str(world["data_dir"]), "roles": roles[v]}))
    ev, name = root / "events", es.SCORE_TEMPLATE.format(cycle=CYCLE)
    (ev / f"cycle{CYCLE}").mkdir(parents=True)
    shutil.copytree(frozen["dir"], ev / "frozen")
    shutil.copy(world["root"] / "out" / "scores" / name, ev / f"cycle{CYCLE}" / name)
    h = root / "hours" / f"cycle{CYCLE}" / "scores" / "assessment_scores.json"
    h.parent.mkdir(parents=True)
    h.write_text(json.dumps({"roles": {f"base_{r}": {"run_id": base_id, "epoch": C.EPOCH[r],
                                                     "statistics": roles[ac.BASELINE][r]["statistics"]} for r in ls.RULES}}))
    monkeypatch.setattr(CLI.lead_cli, "population", lambda path: list(ES.POP))
    monkeypatch.setattr(CLI, "PROJECT_ROOT", world["root"])

    def main(step, *extra):
        argv = [step, "--manifest", root / f"{ac.WITHOUT}.json", "--baseline-manifest", root / f"{ac.BASELINE}.json",
                "--baseline-contract", world["contract"], "--event-root", ev, "--baseline-scores-root", root / "hours",
                "--out-root", root / "out", *extra]
        if step == "compare":
            argv += ["--cycle", CYCLE, "--frozen-manifest-sha256", frozen["manifest_sha256"], "--saved-event-sha256",
                     sc.sha256_file(ev / f"cycle{CYCLE}" / name), "--saved-assessment-sha256", sc.sha256_file(h)]
        return CLI.main([str(x) for x in argv])

    return SimpleNamespace(root=root, out=root / "out", hours=h, main=main, world=world)


def test_compare_and_summary_write_their_files_once(folders, tables):
    assert folders.main("compare") == 0
    out = folders.out / "cycle3" / "comparison"
    back = ac.read_comparison(out)
    for v in ac.VERSIONS:
        for name in ("floods", "alarms", "nse"):
            key = lambda r: tuple(str(r[k]) for k in ("line", "model", "basin", "flood", "start_h") if k in r)
            assert sorted(back["tables"][v][name], key=key) == sorted(tables[v][name], key=key)
    check = back["tables"][ac.BASELINE]["meta"]["sources"]["six_hour_check"]
    assert all(check[r]["passed"] for r in ls.RULES)
    assert back["saved_baseline_counts"]["flood"] == ac.saved_counts(C.saved_evaluation(folders.world, "flood"))
    with pytest.raises(SystemExit, match="compared once"):
        folders.main("compare")
    assert folders.main("summary", "--cycles", CYCLE) == 0
    s = folders.out / "summary_cycle3"
    assert json.loads((s / "attribute_comparison.json").read_text())["rule"] is None
    assert "no outcome is given" in (s / "TABLE.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="written once"):
        folders.main("summary", "--cycles", CYCLE)


@pytest.mark.parametrize("change", ["hour_scores", "series", "swapped_run", "other_package", "saved_epoch"])
def test_nothing_is_compared_when_the_baseline_or_a_file_does_not_fit(folders, change):
    d = folders.out / "cycle3"
    scores = {v: d / v / "test_year" / ls.SCORES_NAME for v in ac.VERSIONS}
    if change in ("hour_scores", "saved_epoch"):
        saved = json.loads(folders.hours.read_text())
        role = saved["roles"]["base_flood"]
        if change == "hour_scores":
            role["statistics"]["metrics"]["nse"]["median"] *= 1 + 1e-6
        else:
            role["epoch"] += 1
        folders.hours.write_text(json.dumps(saved))
        match = "hour-based scores differ" if change == "hour_scores" else "saved flood pick"
    elif change == "series":
        f = scores[ac.WITHOUT].with_name(ls.SERIES_TEMPLATE.format(rule="nse"))
        f.write_bytes(f.read_bytes() + b" ")
        match = "not the file"
    elif change == "swapped_run":
        shutil.copytree(scores[ac.BASELINE].parent, scores[ac.WITHOUT].parent, dirs_exist_ok=True)
        match = "is not the without_gauge run"
    else:
        s = json.loads(scores[ac.WITHOUT].read_text())
        scores[ac.WITHOUT].write_text(json.dumps({**s, "package_root": "/other"}))
        match = "different data packages"
    with pytest.raises(SystemExit, match=match):
        folders.main("compare")
    assert not (d / "comparison").exists()


# =========================================================================== script and job files

JOBS = sorted((ROOT / "scripts").glob("wy_rotation_attribute_*"))
NEW_CODE = [ROOT / "src/baseline/wy_rotation_attribute_comparison.py",
            ROOT / "src/baseline/wy_rotation_no_gauge_attributes.py",
            ROOT / "scripts/prepare_wy_rotation_no_gauge_attributes.py",
            ROOT / "scripts/run_wy_rotation_no_gauge_attributes.sbatch", *JOBS]


def _code(path):
    return "\n".join(x for x in path.read_text(encoding="utf-8").splitlines() if not x.lstrip().startswith("#"))


def test_the_new_code_never_names_a_closed_scope_opening_and_the_shell_files_parse():
    assert len(JOBS) == 4
    bash = shutil.which("bash")
    for p in NEW_CODE:
        assert not re.search(r"wy2026_opening|spatial_holdout_opening|sealed_scope_opening|SEALED_OPENING",
                             p.read_text(encoding="utf-8")), p
        assert b"\r" not in p.read_bytes(), p
        if p.suffix in (".sh", ".sbatch"):
            assert not re.search(r"git (pull|checkout|reset|merge |switch|stash)", _code(p)), p
            if bash:
                r = subprocess.run([bash, "-n"], input=p.read_bytes(), capture_output=True)
                assert r.returncode == 0, r.stderr


def test_the_submit_script_chains_the_steps_and_waits_for_running_jobs():
    code = _code(ROOT / "scripts" / "wy_rotation_attribute_scoring_submit.sh")
    assert "^flashnh-(lead|wyrot|nogauge)" in code and "--dependency=\"afterok:${PREV}\"" in code
    assert "STEPS=(pick evaluate score compare summary)" in code and "sha256sum -c" in code
    train = (ROOT / "scripts" / "run_wy_rotation_no_gauge_attributes.sbatch").read_text(encoding="utf-8")
    assert re.search(r"^#SBATCH --job-name=flashnh-wyrot-nogauge$", train, re.M)  # seen by that guard
    # the scoring looks for the manifest where the training job reads it
    folder = "wy_rotation_no_gauge_attributes_v001"
    assert folder in code and folder in train and folder in CLI.DEFAULTS["manifest"].as_posix()


def _submit(tmp_path, queued="other-job", **env):
    """Run the real submit script with git and Slurm replaced by shell functions of the same names."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    text = (ROOT / "scripts" / "wy_rotation_attribute_scoring_submit.sh").read_text(encoding="utf-8")
    text, n = re.subn(r"^ROOT=.*$", f"ROOT='{tmp_path.as_posix()}'", text, flags=re.M)
    assert n == 1
    folder = tmp_path / ".scratch_local" / "wy_rotation_no_gauge_attributes_v001" / "campaign"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "campaign_manifest.json").write_bytes(b"{}")
    for rel in ("scripts", "src/baseline"):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
        for p in (ROOT / rel).glob("wy_rotation_*"):
            if re.search(r"attribute|lead_", p.name):
                shutil.copy(p, tmp_path / rel)
    values = {"USER": "u", "EXPECTED_COMMIT": "a" * 40, "MANIFEST_SHA": hashlib.sha256(b"{}").hexdigest(), **env}
    fakes = "".join(f"export {k}='{v}'\n" for k, v in values.items()) + f"""
git() {{ [ "$1" != rev-parse ] || echo {"a" * 40}; }}
squeue() {{ echo '{queued}'; }}
sbatch() {{ echo "$*" >> calls; echo "$((100 + $(wc -l < calls)))"; }}
"""
    r = subprocess.run([bash], input=(fakes + text).encode(), capture_output=True, cwd=tmp_path)
    calls = tmp_path / "calls"
    lines = calls.read_text().splitlines() if calls.is_file() else []
    calls.unlink(missing_ok=True)
    return r.returncode, r.stdout.decode() + r.stderr.decode(), lines


def test_the_submit_script_run_with_a_stand_in_slurm(tmp_path):
    code, out, calls = _submit(tmp_path)
    assert code == 0, out
    assert [re.search(r"--job-name=flashnh-nogauge-(\w+)", c).group(1) for c in calls] == \
        ["pick", "evaluate", "score", "compare", "summary"]
    assert [re.search(r"afterok:(\d+)", c).group(1) if "afterok" in c else None for c in calls] == \
        [None, "101", "102", "103", "104"]
    assert all(("--array=1,2,3,4,5" in c) == ("summary" not in c) for c in calls)
    code, out, calls = _submit(tmp_path, FROM="score", CYCLES="1 3")
    assert code == 0 and len(calls) == 3 and "afterok" not in calls[0] and "--array=1,3 " in calls[0]


@pytest.mark.parametrize("env, why", [
    ({"CYCLES": "1 1"}, "increasing order"), ({"CYCLES": "2 1"}, "increasing order"), ({"CYCLES": "6"}, "numbers 1-5"),
    ({"FROM": "train"}, "is not one of"), ({"EXPECTED_COMMIT": "b" * 40}, "checkout is"),
    ({"MANIFEST_SHA": "0" * 64}, "not the pinned campaign manifest"),
    ({"queued": "flashnh-leadfull-c5"}, "still queued or running"),
    ({"queued": "flashnh-wyrot-nogauge"}, "still queued or running")])
def test_the_submit_script_refuses_and_then_submits_nothing(tmp_path, env, why):
    code, out, calls = _submit(tmp_path, **env)
    assert code == 2 and "REFUSE" in out and why in out and not calls
