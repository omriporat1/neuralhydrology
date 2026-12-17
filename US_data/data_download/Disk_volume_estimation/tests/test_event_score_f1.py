"""Tests for the F1 reading layer (src/baseline/event_score_f1.py)."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.baseline import event_score_f1 as e
from src.baseline import wy_rotation_event_scores as ev

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / ".scratch_local/wy_rotation_event_scores_v001/results/floor_0.02"


# ---------------------------------------------------------------- the score

def test_f1_formula_and_empty_convention():
    assert e.f1(3, 2, 1) == pytest.approx(6 / 9)
    assert e.f1(0, 4, 5) == 0.0
    assert e.f1(0, 0, 0) is None                       # undefined exactly where CSI is
    assert ev.rates(0, 0, 0)["csi"] is None
    assert e.f1(5, 0, 0) == 1.0


@pytest.mark.parametrize("hmf", [(1, 0, 0), (3, 7, 11), (0, 1, 0), (2800, 5317, 9670), (17, 0, 4)])
def test_f1_equals_transform_of_frozen_csi(hmf):
    csi = ev.rates(*hmf)["csi"]
    assert e.f1(*hmf) == pytest.approx(e.f1_from_csi(csi), rel=1e-14)
    assert e.f1(*hmf) >= csi                             # F1 >= CSI, equal only at 0 and 1


def test_f1_array_matches_scalar_and_nan_where_empty():
    a = np.array([[3, 2, 1], [0, 0, 0], [0, 4, 5], [9, 1, 0]])
    got = e.f1_array(a)
    assert np.isnan(got[1])
    for row, g in zip(a, got):
        s = e.f1(*row)
        assert (s is None and np.isnan(g)) or g == pytest.approx(s, rel=1e-15)
    assert e.f1_from_csi(None) is None


# ---------------------------------------------------------------- a saved comparison (synthetic, frozen shape)

def _cell(a, r, counts_only=False):
    ra, rr = ev.rates(*a), ev.rates(*r)
    return {"arm_HMF": list(a), "ref_HMF": list(r), "counts_only": counts_only,
            "arm": None if counts_only else ra, "ref": None if counts_only else rr,
            "difference": None if counts_only else {k: ra[k] - rr[k] for k in ev.RATES}}


def _comparison():
    cycles = {"1": ((10, 20, 5), (8, 22, 3)), "2": ((6, 10, 9), (7, 9, 2)), "3": ((1, 2, 0), (2, 1, 0))}
    per = {c: {"water_year": 2020 + int(c), **_cell(a, r, counts_only=(c == "3"))} for c, (a, r) in cycles.items()}
    pa = tuple(sum(x) for x in zip(*(a for a, _ in cycles.values())))
    pr = tuple(sum(x) for x in zip(*(r for _, r in cycles.values())))
    abs_per = {c: {"HMF": list(a), "rates": None if c == "3" else ev.rates(*a)} for c, (a, _) in cycles.items()}
    return {
        "absolute_rates": {"arm_role": {"q2": {
            "national": {"pooled_HMF": list(pa), "pooled_rates": ev.rates(*pa), "per_cycle": abs_per},
            "small": {"pooled_HMF": [1, 1, 1], "pooled_rates": None, "per_cycle": {}}}}},
        "comparisons": {"C1": {"arm": "arm_role", "base": "ref_role", "lines": {"q2": {
            "national": {"pooled": _cell(pa, pr), "per_cycle": per},
            "small": {"pooled": _cell((1, 1, 1), (1, 1, 0), counts_only=True), "per_cycle": {}}}}}},
    }


def test_comparison_f1_values_counts_only_and_k5():
    cmp_ = _comparison()
    out = e.comparison_f1(cmp_)
    nat = out["comparisons"]["C1"]["q2"]["national"]
    assert nat["arm"] == pytest.approx(e.f1(17, 32, 14))
    assert nat["difference"] == pytest.approx(e.f1(17, 32, 14) - e.f1(17, 32, 5))
    assert nat["per_cycle"]["3"]["difference"] is None          # frozen reports counts only there
    signs = [np.sign(nat["per_cycle"][c]["difference"]) for c in ("1", "2")]
    assert nat["k5"] == {"k_sign_agrees_with_pooled": int(sum(s == np.sign(nat["difference"]) for s in signs)),
                         "n_cycles_with_value": 2}
    assert out["comparisons"]["C1"]["q2"]["small"]["difference"] is None
    assert out["absolute"]["arm_role"]["q2"]["small"]["pooled"] is None
    assert out["absolute"]["arm_role"]["q2"]["national"]["per_cycle"]["3"] is None
    # pooled F1 difference has the sign of the pooled CSI difference
    assert np.sign(nat["difference"]) == np.sign(cmp_["comparisons"]["C1"]["lines"]["q2"]["national"]
                                                 ["pooled"]["difference"]["csi"])


def test_check_f1_matches_csi_passes_and_catches_a_slip():
    cmp_ = _comparison()
    res = e.check_f1_matches_csi(cmp_)
    assert res["n_checked"] > 0 and res["max_relative_gap"] < 1e-14
    bad = e.comparison_f1(cmp_)
    bad["comparisons"]["C1"]["q2"]["national"]["arm"] += 1e-6
    with pytest.raises(e.EventScoreF1Error, match="differs"):
        e.check_f1_matches_csi(cmp_, bad)
    bad2 = e.comparison_f1(cmp_)
    bad2["absolute"]["arm_role"]["q2"]["small"]["pooled"] = 0.5       # defined where the frozen CSI is not
    with pytest.raises(e.EventScoreF1Error, match="defined in one only"):
        e.check_f1_matches_csi(cmp_, bad2)


# ---------------------------------------------------------------- bootstrap (synthetic, frozen resampling)

def _boot_fixture(seed=3, nb=40):
    rng = np.random.default_rng(seed)
    arm = rng.integers(0, 6, size=(nb, 3))
    ref = rng.integers(0, 6, size=(nb, 3))
    mask = np.ones(nb, dtype=np.int64)
    mask[::7] = 0
    weights = ev.bootstrap_weights(nb)
    saved = ev.bootstrap_rate_difference(arm, ref, weights, mask)
    sa, sr = (arm * mask[:, None]).sum(axis=0), (ref * mask[:, None]).sum(axis=0)
    cmp_ = {"comparisons": {"C1": {"arm": "a", "base": "r", "lines": {"q2": {"g": {
        "pooled": _cell(sa, sr), "bootstrap": saved}}}}}}
    basin = {"population": [f"b{i:02d}" for i in range(nb)], "counts": {"a": {"q2": arm}, "r": {"q2": ref}},
             "masks": {"g": mask}}
    return cmp_, basin, weights, arm, ref, mask


def test_bootstrap_f1_interval_reproduces_frozen_resampling():
    cmp_, basin, weights, arm, ref, mask = _boot_fixture()
    got = e.f1_bootstrap_difference(cmp_, basin, "C1", "q2", "g")
    assert got["csi_interval_reproduced"] is True
    d = e.f1_array(weights @ (arm * mask[:, None])) - e.f1_array(weights @ (ref * mask[:, None]))
    assert got["interval"] == [float(np.percentile(d[np.isfinite(d)], p)) for p in (2.5, 97.5)]
    # per resample the F1 difference has the sign of the CSI difference, so the two intervals agree on zero
    c = ev._rate_arrays(weights @ (arm * mask[:, None]), "csi") - ev._rate_arrays(weights @ (ref * mask[:, None]), "csi")
    ok = np.isfinite(c) & np.isfinite(d)
    assert np.array_equal(np.sign(c[ok]), np.sign(d[ok]))


def test_bootstrap_refuses_when_saved_interval_not_reproduced():
    cmp_, basin, *_ = _boot_fixture()
    bad = copy.deepcopy(cmp_)
    bad["comparisons"]["C1"]["lines"]["q2"]["g"]["bootstrap"]["csi"]["interval"][0] += 1e-9
    with pytest.raises(e.EventScoreF1Error, match="does not reproduce"):
        e.f1_bootstrap_difference(bad, basin, "C1", "q2", "g")
    bad2 = copy.deepcopy(cmp_)
    bad2["comparisons"]["C1"]["lines"]["q2"]["g"]["pooled"]["arm_HMF"][0] += 1
    with pytest.raises(e.EventScoreF1Error, match="summed per-basin counts"):
        e.f1_bootstrap_difference(bad2, basin, "C1", "q2", "g")


def test_bootstrap_counts_only_cell_has_no_interval():
    cmp_, basin, *_ = _boot_fixture()
    cmp_["comparisons"]["C1"]["lines"]["q2"]["g"]["bootstrap"] = None
    assert e.f1_bootstrap_difference(cmp_, basin, "C1", "q2", "g")["interval"] is None


# ---------------------------------------------------------------- the saved WY2021-25 development comparison

@pytest.mark.skipif(not (DEV / "comparison/event_score_comparison.json").is_file(),
                    reason="saved WY2021-25 development event scores not present in this checkout")
def test_saved_development_comparison():
    cmp_ = json.loads((DEV / "comparison/event_score_comparison.json").read_text(encoding="utf-8"))
    assert e.check_f1_matches_csi(cmp_)["n_checked"] > 1000
    basin = e.basin_counts(cmp_, DEV / "frozen", {c: DEV / f"scores/cycle{c}_event_scores.json" for c in range(1, 6)})
    got = e.f1_bootstrap_difference(cmp_, basin, "C1", "q2", "national")
    lo, hi = got["interval"]
    assert hi < 0                                         # CSI interval for C1 excludes 0 on the negative side
