"""Water-year rotation arm 2: the magnitude-weighted NSE loss and its registration.

Spec: ``docs/wy_rotation_metric_spec_v001.md`` §3a-3d (frozen). Code under test:
``src/baseline/nh_magnitude_weighted_loss.py`` and the loss/config parts of
``src/baseline/nh_register.py``. The dataset side (constants from the blanked
training targets, reuse by evaluation datasets, sealing) is tested in
``tests/test_nh_magnitude_weight_sealing.py``.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from neuralhydrology.training.loss import MaskedNSELoss
from neuralhydrology.utils.config import Config

from src.baseline import nh_magnitude_weighted_loss as mwl
from src.baseline import nh_register
from src.baseline.stage1_v2_12plus12_hydrological_consumer import HIGH_FLOW_QUANTILE

LAMBDAS = (0.5, 2.0, 8.0)
CONTRACT_KEYS = {"flashnh_split_contract": "split_contract_v001.json", "flashnh_rotation_cycle": 1}


@pytest.fixture(autouse=True, scope="module")
def _registered():
    nh_register.register_flashnh_dataset()


def _cfg(**extra) -> Config:
    base = {"predict_last_n": 4, "target_variables": ["qobs_mm_per_h_lead06"], "loss": "NSE"}
    base.update(extra)
    return Config(base)


def _arm2_cfg(strength=2.0, **extra) -> Config:
    return _cfg(dataset="flashnh", loss=mwl.LOSS_NAME, flashnh_magnitude_weight_lambda=strength, **CONTRACT_KEYS,
                **extra)


def _batch(rng, *, n=6, t=10, nan_fraction=0.2):
    """A loss batch in scaled target space. ``a``/``b`` per sample like the
    dataset sends them (one basin per sample)."""
    y = torch.tensor(rng.normal(0.0, 1.0, size=(n, t, 1)), dtype=torch.float32)
    y[torch.tensor(rng.random((n, t, 1)) < nan_fraction)] = float("nan")
    y_hat = torch.tensor(rng.normal(0.0, 1.0, size=(n, t, 1)), dtype=torch.float32)
    std = torch.tensor(rng.uniform(0.2, 3.0, size=(n, 1, 1)), dtype=torch.float32)
    return y, y_hat, std


def _run(loss_obj, y, y_hat, std, extra=None):
    data = {"y": y, "per_basin_target_stds": std, **(extra or {})}
    loss, _ = loss_obj({"y_hat": y_hat}, data)
    return loss


# --------------------------------------------------------------------------- per-basin constants

@pytest.mark.parametrize("strength", LAMBDAS)
def test_mean_weight_is_exactly_one_over_finite_training_targets(strength):
    rng = np.random.default_rng(7)
    q = rng.gamma(0.4, 0.3, size=5000)
    q[rng.random(q.size) < 0.1] = np.nan
    q[::997] *= 60.0  # a few extreme hours so the cap binds
    entry = mwl.basin_weight_constants(q, strength)
    finite = q[np.isfinite(q)]
    assert entry["status"] == "weighted"
    assert entry["q98"] == float(np.quantile(finite, HIGH_FLOW_QUANTILE, method="linear"))
    w = (1.0 + strength * np.minimum(finite / entry["q98"], mwl.WEIGHT_CAP)) / entry["mean_weight"]
    assert w.mean() == pytest.approx(1.0, abs=1e-12)
    assert (w >= 1.0 / entry["mean_weight"]).all()
    assert entry["n_finite"] == finite.size
    assert entry["n_capped"] == int((finite / entry["q98"] > mwl.WEIGHT_CAP).sum()) > 0
    assert entry["capped_fraction"] == entry["n_capped"] / finite.size


def test_weight_formula_and_cap():
    q98 = 2.0
    q = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 1000.0])
    w = mwl.unnormalised_weights(q, q98, 2.0)
    np.testing.assert_array_equal(w, 1.0 + 2.0 * np.array([0.0, 0.5, 1.0, 5.0, 5.0, 5.0]))
    assert mwl.WEIGHT_CAP == 5.0  # D10, frozen


@pytest.mark.parametrize("q", [np.zeros(500), np.r_[np.zeros(990), np.ones(10)]])
def test_dry_basin_gets_unit_weight(q):
    entry = mwl.basin_weight_constants(q, 8.0)
    assert entry["status"] == "dry" and entry["q98"] == 0.0 and entry["mean_weight"] == 1.0
    tensors = mwl.sample_tensors(entry, center=0.3, scale=1.7)
    assert [float(tensors[k]) for k in mwl.SAMPLE_KEYS] == [0.0, 0.0, 1.0]


def test_basin_without_finite_training_target():
    entry = mwl.basin_weight_constants(np.full(20, np.nan), 2.0)
    assert entry["status"] == "no_finite_target" and entry["q98"] is None and entry["mean_weight"] == 1.0
    assert [float(t) for t in mwl.sample_tensors(entry, center=0.0, scale=1.0).values()] == [0.0, 0.0, 1.0]


def test_negative_training_target_is_refused():
    with pytest.raises(mwl.MagnitudeWeightError, match="negative"):
        mwl.basin_weight_constants(np.array([0.1, -0.01, 0.4]), 2.0)


@pytest.mark.parametrize("value", [-0.5, float("nan"), float("inf"), True, "2", None])
def test_strength_must_be_a_finite_non_negative_number(value):
    with pytest.raises(mwl.MagnitudeWeightError):
        mwl.check_strength(value)


# --------------------------------------------------------------------------- the loss

def test_lambda_zero_is_bit_identical_to_masked_nse():
    rng = np.random.default_rng(11)
    y, y_hat, std = _batch(rng)
    raw = rng.gamma(0.5, 1.0, size=3000)
    entry = mwl.basin_weight_constants(raw, 0.0)
    assert entry["status"] == "weighted" and entry["mean_weight"] == 1.0  # M_b is exactly 1 at lambda = 0
    t = mwl.sample_tensors(entry, center=0.4, scale=1.3)
    extra = {k: v.expand(y.shape[0], 1, 1).clone() for k, v in t.items()}
    reference = _run(MaskedNSELoss(_cfg()), y, y_hat, std)
    candidate = _run(mwl.MagnitudeWeightedNSELoss(_cfg(), strength=0.0), y, y_hat, std, extra)
    assert torch.equal(candidate, reference)
    assert torch.isfinite(reference)


@pytest.mark.parametrize("strength", LAMBDAS)
def test_loss_equals_the_spec_formula(strength):
    rng = np.random.default_rng(int(strength * 10))
    y, y_hat, std = _batch(rng)
    y[:, -1, 0] = 6.0  # large scaled targets so q / Q98 > c in the loss window
    n = y.shape[0]
    a = torch.tensor(rng.uniform(0.2, 2.0, size=(n, 1, 1)), dtype=torch.float32)
    b = torch.tensor(rng.uniform(0.5, 1.5, size=(n, 1, 1)), dtype=torch.float32)
    inv_m = torch.tensor(rng.uniform(0.2, 1.0, size=(n, 1, 1)), dtype=torch.float32)
    extra = {mwl.RATIO_SCALE_KEY: a, mwl.RATIO_OFFSET_KEY: b, mwl.INV_MEAN_KEY: inv_m}
    loss = _run(mwl.MagnitudeWeightedNSELoss(_cfg(), strength=strength), y, y_hat, std, extra)

    yy = y[:, -4:].double().numpy()  # predict_last_n = 4
    yh = y_hat[:, -4:].double().numpy()
    ratio = a.double().numpy() * yy + b.double().numpy()  # q / Q98 from the scaled target
    w = (1 + strength * np.clip(ratio, 0.0, 5.0)) * inv_m.double().numpy()
    terms = w * (yh - yy) ** 2 / (std.double().numpy() + 0.1) ** 2
    expected = np.nanmean(terms)
    assert np.isfinite(expected) and (ratio[np.isfinite(ratio)] > 5.0).any()  # the cap is exercised
    assert float(loss) == pytest.approx(expected, rel=1e-5)


def test_float32_ratio_below_zero_is_clamped_so_no_weight_drops_below_inverse_mean():
    """A q_t = 0 hour can give a*y + b of about -1e-7 in float32; the ratio is
    clamped at 0, so w_t = 1/M_b exactly there (never 1/M_b - lambda*1e-7)."""
    n, t = 4, 10
    y = torch.zeros((n, t, 1), dtype=torch.float32)
    y_hat = torch.ones((n, t, 1), dtype=torch.float32)
    std = torch.full((n, 1, 1), 0.9, dtype=torch.float32)
    a = torch.full((n, 1, 1), 1.0, dtype=torch.float32)
    b = torch.full((n, 1, 1), -1e-7, dtype=torch.float32)  # ratio = -1e-7 at every hour
    inv_m = torch.full((n, 1, 1), 0.5, dtype=torch.float32)
    extra = {mwl.RATIO_SCALE_KEY: a, mwl.RATIO_OFFSET_KEY: b, mwl.INV_MEAN_KEY: inv_m}
    loss = _run(mwl.MagnitudeWeightedNSELoss(_cfg(), strength=8.0), y, y_hat, std, extra)
    reference = _run(MaskedNSELoss(_cfg()), y, y_hat, std)
    assert torch.equal(loss, reference * 0.5)  # every weight is exactly 1/M_b = 0.5


def test_sample_tensors_refuse_a_constant_that_overflows_float32():
    entry = {"status": "weighted", "q98": 1e-300, "mean_weight": 1.5}
    with pytest.raises(mwl.MagnitudeWeightError, match="not finite in float32"):
        mwl.sample_tensors(entry, center=0.0, scale=1.0)  # scale / q98 = 1e300: finite float64, inf float32


def test_loss_reads_lambda_from_the_config():
    loss_obj = mwl.MagnitudeWeightedNSELoss(_arm2_cfg(8.0))
    assert loss_obj.strength == 8.0 and loss_obj.cap == 5.0 and loss_obj.eps == 0.1
    assert loss_obj._additional_data == ["per_basin_target_stds", *mwl.SAMPLE_KEYS]


# --------------------------------------------------------------------------- registration

def test_trainer_and_tester_both_resolve_the_new_loss_name():
    import neuralhydrology.evaluation.tester as nh_tester
    import neuralhydrology.training as nh_training
    import neuralhydrology.training.basetrainer as nh_basetrainer

    for module in (nh_basetrainer, nh_tester):  # both build their loss through this module-level name
        assert "get_loss_obj(" in inspect.getsource(module)
    resolvers = {m.__name__: m.get_loss_obj for m in (nh_training, nh_basetrainer, nh_tester)}
    assert len({id(f) for f in resolvers.values()}) == 1, resolvers
    for name, resolve in resolvers.items():
        obj = resolve(_arm2_cfg(2.0))
        assert type(obj) is mwl.MagnitudeWeightedNSELoss and obj.strength == 2.0, name
        assert type(resolve(_cfg(loss="NSE"))) is MaskedNSELoss, name  # other names unchanged


def test_loss_installation_is_idempotent():
    import neuralhydrology.training as nh_training

    before = nh_training.get_loss_obj
    nh_register.install_magnitude_weighted_loss()
    nh_register.install_magnitude_weighted_loss()
    assert nh_training.get_loss_obj is before
    assert not getattr(before._flashnh_original, "_flashnh_magnitude_loss", False)


# --------------------------------------------------------------------------- config refusals

def test_arm2_config_is_accepted_under_a_flashnh_split_contract():
    cfg = _arm2_cfg(0.5)
    assert cfg.flashnh_magnitude_weight_lambda == 0.5 and cfg.loss == mwl.LOSS_NAME


@pytest.mark.parametrize("cfg", [
    dict(dataset="generic", loss=mwl.LOSS_NAME, flashnh_magnitude_weight_lambda=2.0),
    dict(dataset="flashnh", loss=mwl.LOSS_NAME, flashnh_magnitude_weight_lambda=2.0),
    dict(dataset="flashnh", loss=mwl.LOSS_NAME, flashnh_magnitude_weight_lambda=2.0,
         flashnh_split_contract="c.json"),
    dict(dataset="flashnh", loss=mwl.LOSS_NAME, flashnh_magnitude_weight_lambda=2.0,
         flashnh_rotation_cycle=1),
    dict(dataset="flashnh", loss="NSE", flashnh_magnitude_weight_lambda=2.0),
], ids=["other_dataset", "no_contract", "no_cycle", "no_contract_file", "key_without_loss_no_contract"])
def test_arm2_loss_or_key_is_refused_outside_a_split_contract(cfg):
    with pytest.raises(ValueError, match="split contract"):
        _cfg(**cfg)


def test_strength_key_is_refused_under_another_loss():
    with pytest.raises(ValueError, match="applies only"):
        _cfg(dataset="flashnh", loss="NSE", flashnh_magnitude_weight_lambda=2.0, **CONTRACT_KEYS)


@pytest.mark.parametrize("strength", [None, -1.0, float("nan")])
def test_arm2_loss_requires_a_valid_strength(strength):
    extra = {} if strength is None else {"flashnh_magnitude_weight_lambda": strength}
    with pytest.raises(ValueError):
        _cfg(dataset="flashnh", loss=mwl.LOSS_NAME, **CONTRACT_KEYS, **extra)


def test_merged_config_is_checked_after_update_config():
    cfg = _arm2_cfg(2.0)
    with pytest.raises(ValueError, match="split contract"):
        cfg.update_config({"flashnh_split_contract": None})
    cfg = _cfg(dataset="flashnh", **CONTRACT_KEYS)
    with pytest.raises(ValueError, match="requires"):
        cfg.update_config({"loss": mwl.LOSS_NAME})
