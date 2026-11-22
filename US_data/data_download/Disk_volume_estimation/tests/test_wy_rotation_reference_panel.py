"""Tests for src/baseline/wy_rotation_reference_panel.py and its freeze script.

Synthetic fixtures for the rule itself; one smoke test runs the real local
inputs (skipped when the out-of-root GAGES-II classification mirror is absent).
No model output is read anywhere.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline import wy_rotation_reference_panel as rp
from src.baseline.splits import sha256_of

REPO_ROOT = Path(__file__).resolve().parents[1]
HUCS = ["01", "02", "03", "04", "05", "06", "07", "08", "10L", "10U", "11", "12", "13", "14", "15", "16", "17"]
CELLS = [f"{a}|{r}" for a in rp.AREA_CLASSES for r in rp.RBI_CLASSES]


def _rule(reading: str = "eligible_and_flood_eligible", fallback_order: str | None = None,
          seed: int | None = None) -> dict:
    """PANEL_RULE with the C5 reading overridden (tests only; PANEL_RULE's is eligible_only)."""
    rule = copy.deepcopy(rp.PANEL_RULE)
    rule["eligibility"]["reading"] = reading
    if fallback_order is not None:
        rule["regulation"]["fallback_order"] = fallback_order
    if seed is not None:
        rule["seed"] = seed
    return rule


def _build(frame, eligibility, *, rule=None, **kw):
    return rp.build_reference_panel(frame, eligibility, rule=rule if rule is not None else _rule(), **kw)


def _frame(n_per_cell: int = 6, *, ref=True, huc_offset: int = 0, per_huc: int = 1) -> pd.DataFrame:
    rows = []
    i = 0
    for a in rp.AREA_CLASSES:
        for g in range(4):
            for k in range(n_per_cell):
                huc = HUCS[(i // per_huc + huc_offset) % len(HUCS)]
                rows.append({
                    "STAID": f"{10000000 + i:08d}",
                    "STATE": "XX",
                    "HUC02": huc,
                    "macro_region": f"m{huc}",
                    "area_class": a,
                    "DRAIN_SQKM": 10.0 + i,
                    "rbi": g + (k + 1) / (n_per_cell + 1),
                    "gagesii_class": "Ref" if ref else "Non-ref",
                    "hydro_disturb_indx": float(k + 1),
                    "rule_D": False,
                })
                i += 1
    return pd.DataFrame(rows).set_index("STAID")


def _row(staid, wy, eligible=True, flood_eligible=True, reason=""):
    return {"STAID": staid, "water_year": wy, "eligible": eligible,
            "flood_eligible": flood_eligible, "reason": reason}


def _complete_eligibility(frame: pd.DataFrame, ineligible: dict | None = None,
                          flood_ineligible: dict | None = None) -> pd.DataFrame:
    ineligible = ineligible or {}
    flood_ineligible = flood_ineligible or {}
    rows = []
    for s in frame.index:
        for wy in rp.DEVELOPMENT_WATER_YEARS:
            bad = wy in ineligible.get(s, ())
            no_flood = bad or wy in flood_ineligible.get(s, ())
            reason = "test ineligible" if bad else ("test flood" if no_flood else "")
            rows.append(_row(s, wy, not bad, not no_flood, reason))
    return pd.DataFrame(rows, columns=list(rp.ELIGIBILITY_COLUMNS))


def test_one_basin_per_cell_unique_regions_all_reference():
    f = _frame()
    panel, det = _build(f, _complete_eligibility(f))
    assert sorted(panel["cell"]) == sorted(CELLS)
    assert panel["STAID"].is_unique and len(panel) == 12
    assert panel["HUC02"].is_unique
    assert (panel["regulation_tier"] == rp.TIER_REFERENCE).all()
    assert det["n_fallback"] == 0 and det["n_region_repeat"] == 0


def test_deterministic_and_seed_sensitive():
    f = _frame()
    e = _complete_eligibility(f)
    a, _ = _build(f, e)
    b, _ = _build(f, e)
    assert a["STAID"].tolist() == b["STAID"].tolist()
    c, _ = _build(f, e, rule=_rule(seed=1))
    assert c["STAID"].tolist() != a["STAID"].tolist()


@pytest.mark.parametrize("seed", [20261118, 1, 7])
def test_draw_independent_of_input_row_order(seed):
    """R1: several basins share a HUC02 inside each cell, so a draw that
    followed row order inside a HUC02 group would change with the shuffle."""
    f = _frame(n_per_cell=6, per_huc=3)
    assert (f.groupby(["area_class", "HUC02"]).size() > 1).any()
    e = _complete_eligibility(f)
    rule = _rule(seed=seed)
    base, _ = _build(f, e, rule=rule)
    for rs in range(5):
        shuffled = f.sample(frac=1.0, random_state=rs)
        got, _ = _build(shuffled, e.sample(frac=1.0, random_state=rs), rule=rule)
        assert got["STAID"].tolist() == base["STAID"].tolist()


def test_undecided_or_unknown_rule_parameters_refused():
    f = _frame(n_per_cell=2)
    e = _complete_eligibility(f)
    assert rp.PANEL_RULE["eligibility"]["reading"] == "eligible_only"  # C5 decided 2026-11-22 (option C)
    undecided = copy.deepcopy(rp.PANEL_RULE)
    undecided["eligibility"]["reading"] = None
    with pytest.raises(rp.SelectionError, match="undecided"):
        rp.build_reference_panel(f, e, rule=undecided)
    with pytest.raises(rp.SelectionError, match="reading"):
        _build(f, e, rule=_rule(reading="flood_only"))
    with pytest.raises(rp.SelectionError, match="fallback_order"):
        _build(f, e, rule=_rule(fallback_order="random"))
    assert rp.PANEL_RULE["regulation"]["fallback_order"] == "least_disturbed_first"  # decided 2026-11-19


def test_ineligible_basin_in_any_year_is_never_selected():
    f = _frame(n_per_cell=2)
    first, _ = _build(f, _complete_eligibility(f))
    banned = {s: (2023,) for s in first["STAID"]}
    panel, det = _build(f, _complete_eligibility(f, banned))
    assert not set(panel["STAID"]) & set(banned)
    assert det["n_excluded_ineligible"] == 12
    assert all(v == ["WY2023: not eligible (test ineligible)"] for v in det["excluded_ineligible"].values())


def test_flood_ineligible_only_year_also_excludes():
    f = _frame(n_per_cell=2)
    first, _ = _build(f, _complete_eligibility(f))
    banned = {first["STAID"].iloc[0]: (2025,)}
    panel, det = _build(f, _complete_eligibility(f, flood_ineligible=banned))
    assert first["STAID"].iloc[0] not in set(panel["STAID"])
    assert det["excluded_ineligible"] == {first["STAID"].iloc[0]: ["WY2025: not flood_eligible (test flood)"]}


def test_scorer_schema_csv_fixture_end_to_end(tmp_path):
    """Synthetic CSV in exactly the scorer's score-blind table layout -> panel."""
    f = _frame(n_per_cell=2)
    first, _ = _build(f, _complete_eligibility(f))
    a, b = first["STAID"].iloc[0], first["STAID"].iloc[1]
    e = _complete_eligibility(f, ineligible={a: (2021,)}, flood_ineligible={b: (2024,)})
    p = tmp_path / "score_blind_eligibility.csv"
    # how pandas writes it: bools as True/False, empty reason as an empty field
    e.to_csv(p, index=False)
    header = p.read_text(encoding="utf-8").splitlines()[0]
    assert header == "STAID,water_year,eligible,flood_eligible,reason"
    loaded = rp.load_eligibility_table(p)
    assert list(loaded.columns) == list(rp.ELIGIBILITY_COLUMNS)
    assert loaded["STAID"].str.len().eq(8).all()  # leading zeros kept
    assert len(loaded) == len(f) * 5
    panel, det = _build(f, loaded)
    assert {a, b}.isdisjoint(panel["STAID"])
    assert det["n_excluded_ineligible"] == 2
    assert det["eligibility_coverage"]["complete"] is True
    assert len(panel) == 12


def test_scorer_schema_csv_lowercase_flags_and_leading_zero_ids(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("STAID,water_year,eligible,flood_eligible,reason\n"
                 "01466500,2021,true,false,q98_nonpositive\n"
                 "1466500,2022,TRUE,TRUE,\n", encoding="utf-8")
    loaded = rp.load_eligibility_table(p)
    assert loaded["STAID"].tolist() == ["01466500", "01466500"]
    assert loaded["eligible"].tolist() == [True, True]
    assert loaded["flood_eligible"].tolist() == [False, True]
    assert loaded["reason"].tolist() == ["q98_nonpositive", ""]


@pytest.mark.parametrize("drop,extra", [("flood_eligible", None), ("reason", None), (None, "score")])
def test_eligibility_table_requires_exact_columns(tmp_path, drop, extra):
    df = pd.DataFrame([_row("01466500", 2021)])
    if drop:
        df = df.drop(columns=[drop])
    if extra:
        df[extra] = 0.5
    p = tmp_path / "e.csv"
    df.to_csv(p, index=False)
    with pytest.raises(rp.SelectionError, match="exactly the columns"):
        rp.load_eligibility_table(p)


def test_eligibility_table_rejects_flood_eligible_without_eligible(tmp_path):
    p = tmp_path / "e.csv"
    pd.DataFrame([_row("01466500", 2021, eligible=False, flood_eligible=True)]).to_csv(p, index=False)
    with pytest.raises(rp.SelectionError, match="flood_eligible but not eligible"):
        rp.load_eligibility_table(p)


def test_eligible_only_reading_keeps_flood_only_failures():
    """C5 switch: a basin failing only flood_eligible is dropped by one reading, kept by the other."""
    f = _frame(n_per_cell=2)
    first, _ = _build(f, _complete_eligibility(f))
    s = first["STAID"].iloc[0]
    e = _complete_eligibility(f, flood_ineligible={s: (2025,)})
    both, det_both = _build(f, e, rule=_rule("eligible_and_flood_eligible"))
    only, det_only = _build(f, e, rule=_rule("eligible_only"))
    assert s not in set(both["STAID"]) and det_both["n_excluded_ineligible"] == 1
    assert only["STAID"].tolist() == first["STAID"].tolist() and det_only["n_excluded_ineligible"] == 0
    hard = _complete_eligibility(f, ineligible={s: (2022,)})
    only_hard, _ = _build(f, hard, rule=_rule("eligible_only"))
    assert s not in set(only_hard["STAID"])


def test_c5_default_rule_annotates_flood_ineligible_panel_years():
    """C5 option C: PANEL_RULE keeps a flood-only failure in the pool and records the
    panel basin's flood-ineligible years with their reasons; non-panel basins are not listed."""
    f = _frame(n_per_cell=3)
    first, _ = rp.build_reference_panel(f, _complete_eligibility(f))
    s = first["STAID"].iloc[0]
    other = next(x for x in f.index if x not in set(first["STAID"]))
    e = _complete_eligibility(f, flood_ineligible={s: (2025, 2022), other: (2023,)})
    panel, det = rp.build_reference_panel(f, e)
    assert panel["STAID"].tolist() == first["STAID"].tolist()
    assert det["n_excluded_ineligible"] == 0
    assert det["panel_flood_ineligible_years"] == {
        s: [{"water_year": 2022, "reason": "test flood"}, {"water_year": 2025, "reason": "test flood"}]
    }
    assert det["n_panel_flood_ineligible_basin_years"] == 2
    # under the flood reading no panel basin can carry such a year
    _, det_b = _build(f, e, rule=_rule("eligible_and_flood_eligible"))
    assert det_b["panel_flood_ineligible_years"] == {}


def test_region_rule_text_names_tier_scope_and_fallback_order():
    """D1: the recorded region rule must say the no-repeat draw is the reference tier's and
    that the fallback tier follows regulation.fallback_order (least disturbance can win)."""
    text = rp.PANEL_RULE["region"]["rule"]
    assert "tier_1 (GAGES-II reference)" in text
    assert "regulation.fallback_order" in text
    assert "least_disturbed_first" in rp.PANEL_RULE["region"]["note"]


def test_eligibility_reading_effects_counts_per_cell_and_huc02():
    f = _frame(n_per_cell=2)
    a, b = f.index[0], f.index[5]
    e = _complete_eligibility(f, ineligible={a: (2021,)}, flood_ineligible={b: (2024,)})
    eff = rp.eligibility_reading_effects(f, e)
    assert eff["totals"] == {"removed_eligible_only": 1, "removed_eligible_and_flood_eligible": 2}
    assert eff["coverage"]["complete"] is True
    cells = eff["by_cell"]
    assert list(cells.index) == CELLS and (cells["n_population"] == 2).all()
    assert (cells["n_ref_unregulated"] == 2).all()
    work, _ = rp._stratify(f)
    ca, cb = work.loc[a, "cell"], work.loc[b, "cell"]
    assert cells.loc[ca, "removed_eligible_only"] == 1
    assert cells.loc[cb, "removed_eligible_only"] == (1 if cb == ca else 0)
    assert cells.loc[cb, "removed_eligible_and_flood_eligible"] >= 1
    assert cells.loc[cb, "ref_unregulated_left_eligible_and_flood_eligible"] == 2 - (2 if cb == ca else 1)
    hucs = eff["by_huc02"]
    assert hucs["n_population"].sum() == len(f)
    assert hucs.loc[f.loc[a, "HUC02"], "removed_eligible_only"] == 1
    assert hucs["removed_eligible_and_flood_eligible"].sum() == 2
    # works on a partial table and says so
    partial = rp.eligibility_reading_effects(f, e[e["water_year"] == 2021])
    assert partial["coverage"]["complete"] is False
    assert partial["totals"]["removed_eligible_only"] == 1


def test_incomplete_eligibility_refused_unless_provisional():
    f = _frame()
    e = _complete_eligibility(f)
    partial = e[e["water_year"] != 2025]
    with pytest.raises(rp.SelectionError, match="does not cover"):
        _build(f, partial)
    _, det = _build(f, partial, require_complete_eligibility=False)
    assert det["eligibility_coverage"]["complete"] is False


def test_fallback_picks_least_disturbed_unregulated_nonref():
    f = _frame()
    cell = (f["area_class"] == "low") & (f["rbi"] < 1)
    f.loc[cell, "gagesii_class"] = "Non-ref"
    idx = f.index[cell]
    f.loc[idx[0], "hydro_disturb_indx"] = 0.0
    f.loc[idx[0], "rule_D"] = True  # least disturbed but regulated: must be skipped
    f.loc[idx[1], "hydro_disturb_indx"] = 0.5
    f.loc[idx[1], "HUC02"] = "18"  # a region no other cell can take first
    panel, det = _build(f, _complete_eligibility(f))
    row = panel.set_index("cell").loc["low|rbi_q1_least_flashy"]
    assert row["fallback"] and row["regulation_tier"] == rp.TIER_FALLBACK
    assert row["STAID"] == idx[1]
    assert det["n_fallback"] == 1


def _fallback_order_frame():
    """Cell low|q1 has only Non-ref candidates: A (HDI 2) in HUC02 01, which every
    reference cell already uses, and B (HDI 9) in an unused HUC02 18."""
    f = _frame()
    f["HUC02"] = "01"
    f["macro_region"] = "m01"
    cell = (f["area_class"] == "low") & (f["rbi"] < 1)
    idx = f.index[cell]
    f.loc[idx, "gagesii_class"] = "Non-ref"
    f.loc[idx, "rule_D"] = True
    a, b = idx[0], idx[1]
    f.loc[[a, b], "rule_D"] = False
    f.loc[a, "hydro_disturb_indx"] = 2.0
    f.loc[b, "hydro_disturb_indx"] = 9.0
    f.loc[b, "HUC02"] = "18"
    f.loc[b, "macro_region"] = "m18"
    return f, a, b


@pytest.mark.parametrize("order,expect_a,repeat", [("fresh_region_first", False, False),
                                                   ("least_disturbed_first", True, True)])
def test_fallback_order_parameter(order, expect_a, repeat):
    f, a, b = _fallback_order_frame()
    panel, det = _build(f, _complete_eligibility(f), rule=_rule(fallback_order=order))
    row = panel.set_index("cell").loc["low|rbi_q1_least_flashy"]
    assert row["fallback"] and row["STAID"] == (a if expect_a else b)
    assert bool(row["region_repeat"]) is repeat
    assert det["n_fallback"] == 1


def test_default_fallback_order_is_least_disturbed_first():
    """Decided 2026-11-19 (C3 fallback tier): least disturbance first, then a fresh region
    among the equally least-disturbed. The default rule picks A (HDI 2, repeated HUC02)."""
    f, a, b = _fallback_order_frame()
    panel, _ = _build(f, _complete_eligibility(f))  # PANEL_RULE + reading only
    row = panel.set_index("cell").loc["low|rbi_q1_least_flashy"]
    assert row["STAID"] == a and bool(row["region_repeat"])
    # a fresh region still wins among equally least-disturbed candidates
    f.loc[b, "hydro_disturb_indx"] = 2.0
    panel, _ = _build(f, _complete_eligibility(f))
    row = panel.set_index("cell").loc["low|rbi_q1_least_flashy"]
    assert row["STAID"] == b and not bool(row["region_repeat"])


def test_absent_regions_are_recorded():
    f = _frame()
    panel, det = _build(f, _complete_eligibility(f))
    assert det["absent_huc02"] == sorted(set(f["HUC02"]) - set(panel["HUC02"]))
    assert len(det["absent_huc02"]) == len(set(f["HUC02"])) - 12
    assert det["absent_macro_regions"] == sorted(set(f["macro_region"]) - set(panel["macro_region"]))
    # least_disturbed_first passes over B, the only basin in HUC02 18: 18 is recorded as absent
    g, _, _ = _fallback_order_frame()
    _, det_g = _build(g, _complete_eligibility(g))
    assert det_g["absent_huc02"] == ["18"] and det_g["absent_macro_regions"] == ["m18"]


def test_regulated_reference_basin_is_not_used():
    f = _frame()
    cell = (f["area_class"] == "high") & (f["rbi"] > 3)
    f.loc[f.index[cell], "rule_D"] = True
    f.loc[f.index[cell][0], "rule_D"] = False
    panel, _ = _build(f, _complete_eligibility(f))
    assert panel.set_index("cell").loc["high|rbi_q4_most_flashy", "STAID"] == f.index[cell][0]


def test_region_repeat_allowed_only_when_forced_and_recorded():
    f = _frame()
    f["HUC02"] = "01"
    f["macro_region"] = "m01"
    panel, det = _build(f, _complete_eligibility(f))
    assert det["n_region_repeat"] == 11  # the first cell visited is fresh, the rest repeat
    assert panel["region_repeat"].sum() == 11


def test_cell_without_admissible_candidate_fails():
    f = _frame()
    cell = (f["area_class"] == "middle") & (f["rbi"].between(1, 2))
    f.loc[cell, "rule_D"] = True
    with pytest.raises(rp.SelectionError, match="no admissible"):
        _build(f, _complete_eligibility(f))


def test_california_and_nonfinite_rbi_refused():
    f = _frame()
    f.iloc[0, f.columns.get_loc("STATE")] = "CA"
    with pytest.raises(rp.SelectionError, match="California"):
        _build(f, _complete_eligibility(f))
    g = _frame()
    g.iloc[0, g.columns.get_loc("rbi")] = np.nan
    with pytest.raises(rp.SelectionError, match="RBI"):
        _build(g, _complete_eligibility(g))


def test_eligibility_outside_population_refused():
    f = _frame()
    e = pd.concat([_complete_eligibility(f),
                   pd.DataFrame([_row("99999999", 2021)])])
    with pytest.raises(rp.SelectionError, match="outside the development population"):
        _build(f, e)


@pytest.mark.parametrize("wy", [2020, 2026])
def test_eligibility_table_rejects_sealed_or_foreign_years(tmp_path, wy):
    p = tmp_path / "e.csv"
    pd.DataFrame([_row("01466500", wy)]).to_csv(p, index=False)
    with pytest.raises(rp.SelectionError, match="outside WY2021-2025"):
        rp.load_eligibility_table(p)


def test_eligibility_table_rejects_duplicates_and_bad_flags(tmp_path):
    p = tmp_path / "e.csv"
    pd.DataFrame([_row("01466500", 2021)] * 2).to_csv(p, index=False)
    with pytest.raises(rp.SelectionError, match="duplicate"):
        rp.load_eligibility_table(p)
    for col in ("eligible", "flood_eligible"):
        bad = _row("01466500", 2021)
        bad[col] = "maybe"
        pd.DataFrame([bad]).to_csv(p, index=False)
        with pytest.raises(rp.SelectionError, match=f"'{col}' must be True/False"):
            rp.load_eligibility_table(p)
    blank = _row("01466500", 2021)
    blank["flood_eligible"] = ""
    pd.DataFrame([blank]).to_csv(p, index=False)
    with pytest.raises(rp.SelectionError, match="True/False"):
        rp.load_eligibility_table(p)


def test_write_frozen_panel_sidecar_and_no_silent_overwrite(tmp_path):
    out = tmp_path / "panel.json"
    path, digest = rp.write_frozen_panel({"a": 1}, out)
    assert digest == sha256_of(path)
    assert (tmp_path / "panel.json.sha256").read_text(encoding="utf-8") == f"{digest}  panel.json\n"
    with pytest.raises(rp.SelectionError, match="frozen"):
        rp.write_frozen_panel({"a": 2}, out)
    rp.write_frozen_panel({"a": 2}, out, force=True)
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 2}


def test_script_refuses_provisional_output_outside_scratch(tmp_path):
    from scripts import freeze_wy_rotation_reference_panel as script

    e = tmp_path / "e.csv"
    e.write_text("STAID,water_year,eligible,flood_eligible,reason\n", encoding="utf-8")
    assert script.main(["--provisional", "--eligibility", str(e),
                        "--out", str(REPO_ROOT / "configs" / "x.json")]) == 1
    assert script.main(["--provisional", "--eligibility", str(e)]) == 1
    assert not (REPO_ROOT / "configs" / "x.json").exists()


def test_script_refuses_frozen_write_from_dirty_code(tmp_path, monkeypatch, capsys):
    from scripts import freeze_wy_rotation_reference_panel as script

    e = tmp_path / "e.csv"
    e.write_text("STAID,water_year,eligible,flood_eligible,reason\n", encoding="utf-8")
    fake = {"git_head": "0" * 40, "dirty": True,
            "files": {"src/baseline/wy_rotation_reference_panel.py": {"sha256": "x", "git_status": " M"}}}
    monkeypatch.setattr(script, "code_identity", lambda *a, **k: fake)
    out = REPO_ROOT / "configs" / "wy_rotation_reference_panel_v001.json"
    existed = out.exists()
    assert script.main(["--eligibility", str(e)]) == 1
    assert "committed, clean code" in capsys.readouterr().err
    assert out.exists() == existed
    # the C5 override is for provisional previews only
    assert script.main(["--eligibility", str(e), "--eligibility-reading", "eligible_only"]) == 1
    assert "--provisional" in capsys.readouterr().err


def test_code_identity_hashes_deciding_files():
    from scripts import freeze_wy_rotation_reference_panel as script

    code = rp.code_identity(REPO_ROOT, extra_files=[Path(script.__file__)])
    assert code["git_head"] is None or re.fullmatch(r"[0-9a-f]{40}", code["git_head"])
    files = code["files"]
    mod = "src/baseline/wy_rotation_reference_panel.py"
    scr = "scripts/freeze_wy_rotation_reference_panel.py"
    for rel in (mod, scr, "src/baseline/compact_selection.py", "src/baseline/hydrograph_atlas_selection.py"):
        assert files[rel]["sha256"] == sha256_of(REPO_ROOT / rel)
    assert code["dirty"] == (code["git_head"] is None or any(v["git_status"] != "" for v in files.values()))


def test_panel_document_records_rule_used_and_code(tmp_path):
    f = _frame(n_per_cell=2)
    rule = _rule(seed=5, fallback_order="least_disturbed_first")
    panel, det = _build(f, _complete_eligibility(f), rule=rule)
    inp = tmp_path / "in.txt"
    inp.write_text("x", encoding="utf-8")
    code = {"git_head": "a" * 40, "dirty": False, "files": {}}
    doc = rp.panel_document(panel, det, {"x": inp}, project_root=tmp_path, status="PROVISIONAL", code=code)
    assert doc["rule"]["seed"] == 5
    assert doc["rule"]["regulation"]["fallback_order"] == "least_disturbed_first"
    assert doc["rule"]["eligibility"]["reading"] == "eligible_and_flood_eligible"
    assert "rule" not in doc["details"]
    assert doc["code_identity"] == code
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", doc["created_utc"])
    assert doc["inputs"]["x"] == {"path": "in.txt", "sha256": sha256_of(inp)}


_CLASSIF = REPO_ROOT.parents[1] / "attributes" / "attributes_gageii_Bas_Classif.csv"


@pytest.mark.skipif(not _CLASSIF.is_file(), reason="local GAGES-II classification mirror not present")
def test_real_inputs_smoke_provisional():
    frame, paths = rp.load_panel_inputs(REPO_ROOT, classification_csv=_CLASSIF)
    assert len(frame) == rp.BASIN_POPULATION_COUNT
    assert (frame["STATE"] != "CA").all()
    elig = pd.DataFrame([_row("01381800", 2022, eligible=False, flood_eligible=False, reason="x")])
    panel, det = _build(frame, elig, require_complete_eligibility=False)
    assert len(panel) == 12 and sorted(panel["cell"]) == sorted(CELLS)
    assert "01381800" not in set(panel["STAID"])
    again, _ = _build(frame, elig, require_complete_eligibility=False)
    assert panel["STAID"].tolist() == again["STAID"].tolist()
    with pytest.raises(rp.SelectionError, match="does not cover"):
        _build(frame, elig)
