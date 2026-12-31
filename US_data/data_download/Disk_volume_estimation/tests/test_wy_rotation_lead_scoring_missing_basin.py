"""Test-year scoring of a lead-time run whose predictions lack a basin that
has target values but at none of them a possible forecast
(``wy_rotation_lead_scoring.score_test_year``). Synthetic data only, on the
builders of ``test_wy_rotation_lead_scoring``."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.baseline import nh_raw_space_evaluation as nre
from src.baseline import wy_rotation_lead_scoring as ls
from src.baseline import wy_rotation_scoring as sc


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _load("_lead_missing_fixtures", "test_wy_rotation_lead_scoring.py")
A, F = L.A, L.F
LEAD = 1
# Every early hour of the test year WY2021 has a gap in its 120 h of input, as in the real package.
PKG_GAPS = [f"2020-10-14T{h:02d}:00:00Z" for h in range(21)]
FIRST_POSSIBLE = pd.Timestamp("2020-10-14 20:00") + pd.Timedelta(hours=120)


@pytest.fixture(autouse=True)
def _plain_yaml(monkeypatch):
    monkeypatch.setattr(nre, "_read_run_config", F._safe_read_run_config)


def _run_to_the_score_step(root, target_hours, mp, reason):
    """One 1 h run in rotation 1, picked and predicted; its missing basin has test-year targets at ``target_hours``."""
    mp.setattr(F, "PKG_GAPS_BYTES", json.dumps(PKG_GAPS).encode())
    mp.setattr(F, "PKG_GAPS_SHA", F.hashlib.sha256(F.PKG_GAPS_BYTES).hexdigest())
    mp.setattr(L, "LEADS", (LEAD,))
    # the shared builder predicts from the first hour of the year; the loader would not
    world = L.World(root)
    data = root / "package"
    dates = pd.date_range("2020-10-14 00:00", "2022-10-02 23:00", freq="h")
    q = np.full(len(dates), np.nan)
    q[dates.isin(pd.DatetimeIndex(target_hours))] = 0.4
    xr.Dataset({L.lead_target(LEAD): (("date",), q)}, coords={"date": dates}).to_netcdf(
        data / "time_series" / f"{F.MISSING}.nc")
    rows = [{"STAID": b, "water_year": y, "eligible": b != F.MISSING, "flood_eligible": b in F.STD_FLOOD,
             "reasons": [] if b in F.STD_FLOOD else [
                 (reason if y == 2021 else sc.NOT_SCORED_MISSING) if b == F.MISSING else sc.INELIGIBLE_TOO_FEW]}
            for b in F.POP for y in (2021, 2022)]
    spec = world.spec(LEAD)
    folder = world.out / "eligibility" / f"lead{LEAD:02d}"
    csv = Path(sc.write_eligibility_table(F._elig_rows(rows), folder, provenance={"note": "synthetic"})["csv"])
    sc._write_new(folder / "lead.json", {
        "lead_hours": spec.lead_hours, "target": spec.target, "contract_id": spec.contract_id,
        "contract_checksum_sha256": spec.contract_checksum, "csv_sha256": sc.sha256_file(csv)})
    L._patch(mp, world)
    mp.setattr(ls, "score_test_year", _REAL_SCORE)  # the real first count, not the fixture's zeros
    args = ("--cycle", 1, "--lead", LEAD)
    assert world.main("check-run", *args) == 0 and world.main("pick", *args) == 0
    mp.setattr(F, "TARGET", L.lead_target(LEAD))
    assert world.main("evaluate", *args) == 0
    mp.setattr(F, "TARGET", sc.TARGET)
    return world, args


_REAL_SCORE = ls.score_test_year
IMPOSSIBLE = [FIRST_POSSIBLE - pd.Timedelta(hours=h) for h in (1, 2, 50)]



def test_a_basin_without_a_possible_forecast_does_not_stop_the_test_year_score(tmp_path, monkeypatch):
    world, args = _run_to_the_score_step(tmp_path, IMPOSSIBLE, monkeypatch, "not_scored_no_history_valid_target")
    assert world.main("score", *args) == 0
    d = world.out / "cycle1" / f"lead{LEAD:02d}" / "test_year"
    scores = json.loads((d / ls.SCORES_NAME).read_text())
    for rule in ls.RULES:
        role = scores["roles"][rule]
        assert sorted(ls.read_series(d / role["series"]["file"])["basins"]) == F.SCORED  # nothing invented for it
    facts = json.loads((d / L.wa.ASSESS_FACTS_NAME).read_text())
    assert facts["missing_explained"] == [F.MISSING]
    assert facts["missing_admissible_target_counts"] == {F.MISSING: 3}
    assert facts["missing_forecast_possible_target_counts"] == {F.MISSING: 0}
    assert facts["basins"][F.MISSING]["eligible"] is False


def test_one_possible_hour_in_the_test_year_refuses_the_score(tmp_path, monkeypatch):
    world, args = _run_to_the_score_step(tmp_path, IMPOSSIBLE + [FIRST_POSSIBLE], monkeypatch,
                                         "not_scored_no_history_valid_target")
    with pytest.raises((ls.LeadScoringError, SystemExit), match="without predictions but with admissible targets"):
        world.main("score", *args)
    assert not (world.out / "cycle1" / f"lead{LEAD:02d}" / "test_year" / ls.SCORES_NAME).exists()


def test_a_gap_list_changed_after_the_table_refuses_the_score(tmp_path, monkeypatch):
    world, args = _run_to_the_score_step(tmp_path, IMPOSSIBLE, monkeypatch, "not_scored_no_history_valid_target")
    (tmp_path / "package" / sc.GAP_TIMESTAMPS_RELATIVE).unlink()
    with pytest.raises((ls.LeadScoringError, SystemExit)):
        world.main("score", *args)
