"""Water-year rotation arm 2: magnitude-weighted NSE loss for NeuralHydrology 1.13.

Frozen design: ``docs/wy_rotation_metric_spec_v001.md`` §3a-3d (D8-D11, D16).

Weight of hour t of basin b (W1, additive ratio, normalised per basin)::

    w_t = (1 + lambda * min(q_t / Q98_b, c)) / M_b

inside the unchanged NSE loss ``w_t * (y_hat - y)^2 / (sigma_b + 0.1)^2``.

* ``q_t`` is the observed target (area-normalised depth; the ratio is unit-free).
* ``Q98_b`` is basin b's 98th percentile (``numpy.quantile``, method "linear",
  the scorer's convention) of the finite **training** targets after the
  leak-fix blanking, i.e. exactly the values NH's per-basin std is computed on.
* ``c = 5`` (D10, frozen; a module constant, not a config key).
* ``M_b`` is the mean of the unnormalised weight over the same finite training
  targets, so each basin's mean weight is 1 over that series.
* Dry basin (``Q98_b == 0``, Omri's review answer A): ``w_t = 1`` and
  ``M_b = 1``. A basin with no finite training target also gets ``w_t = 1``
  and is listed separately (the spec does not define it; it has no training
  sample either).
* ``lambda`` comes from the config key ``flashnh_magnitude_weight_lambda``
  (the key the rotation tracking module already reads for the arm name).

Route (i) (D16): the **training** dataset computes ``Q98_b`` and ``M_b`` and
writes them to ``<train_dir>/flashnh_magnitude_weights.json``. Every evaluation
dataset (checkpoint/assessment year) loads that file and never computes a
weight constant from its own period. Because the target is scaled globally,
``q_t / Q98_b = a_b * y_scaled + b_b`` with ``a_b = scale / Q98_b`` and
``b_b = center / Q98_b``; the dataset sends ``a_b``, ``b_b`` and ``1 / M_b``
with every sample (shape ``(1, n_targets)``, like ``per_basin_target_stds``)
and the loss computes ``w_t`` from the target it already holds.

This module has no NH side effects on import; ``nh_register`` links the loss
name into NH's loss lookup.
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional

import numpy as np
import torch

from neuralhydrology.training.loss import MaskedNSELoss

from src.baseline.stage1_v2_12plus12_hydrological_consumer import HIGH_FLOW_QUANTILE

__all__ = [
    "LOSS_NAME", "STRENGTH_CONFIG_KEY", "WEIGHT_CAP", "QUANTILE_METHOD", "CONSTANTS_FILE_NAME",
    "CONSTANTS_SCHEMA", "CONSTANTS_SCHEMA_VERSION", "SAMPLE_KEYS", "MagnitudeWeightedNSELoss",
    "MagnitudeWeightError", "is_magnitude_weighted_loss", "basin_weight_constants", "unnormalised_weights",
]

LOSS_NAME = "flashnh_magnitude_weighted_nse"
STRENGTH_CONFIG_KEY = "flashnh_magnitude_weight_lambda"
WEIGHT_CAP = 5.0
QUANTILE_METHOD = "linear"
CONSTANTS_FILE_NAME = "flashnh_magnitude_weights.json"
CONSTANTS_SCHEMA = "flashnh_magnitude_weight_constants"
CONSTANTS_SCHEMA_VERSION = 2  # 2: bound to experiment_name + package manifest sha256
# Per-sample tensors, each (1, n_targets) like per_basin_target_stds, so
# MaskedNSELoss._subset_additional_data slices them per target unchanged.
RATIO_SCALE_KEY = "flashnh_mw_ratio_scale"     # a_b = scale / Q98_b   (0 for a dry / no-target basin)
RATIO_OFFSET_KEY = "flashnh_mw_ratio_offset"   # b_b = center / Q98_b  (0 for a dry / no-target basin)
INV_MEAN_KEY = "flashnh_mw_inv_mean"           # 1 / M_b               (1 for a dry / no-target basin)
SAMPLE_KEYS = (RATIO_SCALE_KEY, RATIO_OFFSET_KEY, INV_MEAN_KEY)


class MagnitudeWeightError(ValueError):
    """A magnitude-weight configuration or constant that must not be used."""


def is_magnitude_weighted_loss(loss_name) -> bool:
    return isinstance(loss_name, str) and loss_name.lower() == LOSS_NAME


def check_strength(value) -> float:
    """``lambda`` as a float, or raise unless it is a finite number >= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MagnitudeWeightError(f"{STRENGTH_CONFIG_KEY} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise MagnitudeWeightError(f"{STRENGTH_CONFIG_KEY} must be finite and >= 0, got {value!r}")
    return value


def unnormalised_weights(q: np.ndarray, q98: float, strength: float, cap: float = WEIGHT_CAP) -> np.ndarray:
    """``1 + lambda * min(q / Q98, c)`` (all ones when ``Q98 == 0``)."""
    q = np.asarray(q, dtype=np.float64)
    if q98 == 0:
        return np.ones_like(q)
    return 1.0 + strength * np.minimum(q / q98, cap)


def basin_weight_constants(values: np.ndarray, strength: float, cap: float = WEIGHT_CAP) -> dict:
    """Raw per-basin constants from one basin's (blanked) training targets.

    Non-finite values are ignored. Raises on a negative finite target (the
    spec's "every weight >= 1/M_b > 0" assumes q >= 0). Returns ``q98``,
    ``mean_weight`` (M_b), ``n_finite``, ``n_capped``, ``capped_fraction`` and
    ``status`` ("weighted", "dry" or "no_finite_target")."""
    values = np.asarray(values, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    n = int(finite.size)
    if n == 0:
        return {"status": "no_finite_target", "q98": None, "mean_weight": 1.0, "n_finite": 0,
                "n_capped": 0, "capped_fraction": None}
    n_negative = int((finite < 0).sum())
    if n_negative:
        raise MagnitudeWeightError(f"{n_negative} negative finite training target value(s) (min {finite.min()!r})")
    q98 = float(np.quantile(finite, HIGH_FLOW_QUANTILE, method=QUANTILE_METHOD))
    if q98 == 0:
        return {"status": "dry", "q98": 0.0, "mean_weight": 1.0, "n_finite": n, "n_capped": 0,
                "capped_fraction": 0.0}
    mean_weight = float(np.mean(unnormalised_weights(finite, q98, strength, cap)))
    n_capped = int((finite / q98 > cap).sum())
    return {"status": "weighted", "q98": q98, "mean_weight": mean_weight, "n_finite": n, "n_capped": n_capped,
            "capped_fraction": n_capped / n}


def sample_tensors(entry: Mapping, *, center: float, scale: float) -> Dict[str, torch.Tensor]:
    """The three per-sample tensors (each ``(1, 1)``) of one basin's saved
    constants entry under the run's target scaler."""
    if entry["status"] == "weighted":
        q98 = float(entry["q98"])
        a, b, inv_m = scale / q98, center / q98, 1.0 / float(entry["mean_weight"])
    else:
        a, b, inv_m = 0.0, 0.0, 1.0
    tensors = {}
    for key, name, value in ((RATIO_SCALE_KEY, "ratio scale", a), (RATIO_OFFSET_KEY, "ratio offset", b),
                             (INV_MEAN_KEY, "inverse mean weight", inv_m)):
        if not math.isfinite(value):
            raise MagnitudeWeightError(f"non-finite {name} {value!r}")
        tensor = torch.tensor([[value]], dtype=torch.float32)
        if not bool(torch.isfinite(tensor).all()):  # a finite float64 can overflow float32
            raise MagnitudeWeightError(f"{name} {value!r} is not finite in float32")
        tensors[key] = tensor
    return tensors


class MagnitudeWeightedNSELoss(MaskedNSELoss):
    """``MaskedNSELoss`` (same NaN mask, std term, eps = 0.1 and mean) with
    every squared error multiplied by the magnitude weight ``w_t``.

    With ``lambda = 0`` the weight is exactly 1.0 for every hour (``M_b`` is
    then the mean of ones, exactly 1), so the loss equals ``MaskedNSELoss``
    bit for bit."""

    def __init__(self, cfg, eps: float = 0.1, strength: Optional[float] = None):
        super().__init__(cfg, eps=eps)
        if strength is None:
            strength = cfg.as_dict().get(STRENGTH_CONFIG_KEY)
        self.strength = check_strength(strength)
        self.cap = WEIGHT_CAP
        self._additional_data = ["per_basin_target_stds", *SAMPLE_KEYS]

    def _get_loss(self, prediction: Dict[str, torch.Tensor], ground_truth: Dict[str, torch.Tensor], **kwargs):
        mask = ~torch.isnan(ground_truth['y'])
        y_hat = prediction['y_hat'][mask]
        y = ground_truth['y'][mask]

        def per_sample(key):
            return kwargs[key].expand_as(prediction['y_hat'])[mask]

        per_basin_target_stds = per_sample('per_basin_target_stds')
        ratio = per_sample(RATIO_SCALE_KEY) * y + per_sample(RATIO_OFFSET_KEY)
        # q_t >= 0, so q_t/Q98_b >= 0; float32 a*y + b can land a hair below 0
        # for q_t = 0 (e.g. -1e-7), so clamp to [0, cap] to keep w_t >= 1/M_b.
        magnitude = (1 + self.strength * torch.clamp(ratio, min=0.0, max=self.cap)) * per_sample(INV_MEAN_KEY)

        squared_error = (y_hat - y)**2
        weights = magnitude * (1 / (per_basin_target_stds + self.eps)**2)
        scaled_loss = weights * squared_error
        return torch.mean(scaled_loss)
