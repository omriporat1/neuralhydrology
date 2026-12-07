"""Idempotent NeuralHydrology registration for FlashNHDataset.

Deliberately not registered at import time: importing this module has no
side effects until ``register_flashnh_dataset()`` is called explicitly, so
ordinary test collection / unrelated imports of ``src.baseline`` cannot
accidentally mutate NeuralHydrology's global dataset registry.

Registration also adds the read-only NH ``Config`` properties
``flashnh_common_support_file``, ``flashnh_observation_cutoff``,
``flashnh_split_contract``, ``flashnh_rotation_cycle`` and
``flashnh_sealed_opening`` / ``flashnh_sealed_opening_stage`` (the one-time
opening mode and the stage of its claimed opening; ``None`` when unset) so that NH's unknown-key check accepts those FlashNHDataset keys; configs
without them are unaffected. It also chains a check onto that key check that
refuses the split-contract keys (and the opening key without them) under any
``dataset`` other than ``flashnh``
(:func:`check_split_contract_dataset`), so such a run stops at launch, and
re-runs that check on the merged config after ``Config.update_config``
(continue-training / finetune overlays).

It also links the water-year rotation arm-2 loss
``flashnh_magnitude_weighted_nse`` into NH's loss lookup for both the trainer
and the tester (:func:`install_magnitude_weighted_loss`), adds the Config
property ``flashnh_magnitude_weight_lambda``, and refuses that loss or key
outside a ``flashnh`` split-contract run (:func:`check_magnitude_weight_config`,
chained onto the same two checks).
"""
from __future__ import annotations

from src.baseline import nh_magnitude_weighted_loss as mwl
from src.baseline.nh_dataset import FlashNHDataset

__all__ = ["register_flashnh_dataset", "FLASHNH_DATASET_KEY", "install_magnitude_weighted_loss",
           "check_magnitude_weight_config"]

FLASHNH_DATASET_KEY = "flashnh"
COMMON_SUPPORT_CONFIG_KEY = "flashnh_common_support_file"
OBSERVATION_CUTOFF_CONFIG_KEY = "flashnh_observation_cutoff"
SPLIT_CONTRACT_CONFIG_KEY = "flashnh_split_contract"
ROTATION_CYCLE_CONFIG_KEY = "flashnh_rotation_cycle"
SEALED_OPENING_CONFIG_KEY = "flashnh_sealed_opening"
SEALED_OPENING_STAGE_CONFIG_KEY = "flashnh_sealed_opening_stage"
MAGNITUDE_STRENGTH_CONFIG_KEY = mwl.STRENGTH_CONFIG_KEY

_registered = False


def register_flashnh_dataset() -> None:
    """Register FlashNHDataset under the "flashnh" dataset key. Safe to call
    more than once (a repeat call is a no-op)."""
    global _registered
    if _registered:
        return
    from neuralhydrology.datasetzoo import register_dataset
    from neuralhydrology.utils.config import Config

    register_dataset(FLASHNH_DATASET_KEY, FlashNHDataset)
    for key in (COMMON_SUPPORT_CONFIG_KEY, OBSERVATION_CUTOFF_CONFIG_KEY, SPLIT_CONTRACT_CONFIG_KEY,
                ROTATION_CYCLE_CONFIG_KEY, SEALED_OPENING_CONFIG_KEY, SEALED_OPENING_STAGE_CONFIG_KEY):
        if not isinstance(getattr(Config, key, None), property):
            setattr(Config, key, property(lambda self, _key=key: self._cfg.get(_key, None)))
    if not isinstance(getattr(Config, MAGNITUDE_STRENGTH_CONFIG_KEY, None), property):
        setattr(Config, MAGNITUDE_STRENGTH_CONFIG_KEY,
                property(lambda self: self._cfg.get(MAGNITUDE_STRENGTH_CONFIG_KEY, None)))
    _install_split_contract_dataset_check(Config)
    _install_split_contract_merged_check(Config)
    install_magnitude_weighted_loss()
    _registered = True


def install_magnitude_weighted_loss() -> None:
    """Make NH resolve ``loss: flashnh_magnitude_weighted_nse`` (arm 2,
    ``docs/wy_rotation_metric_spec_v001.md`` §3d). NH 1.13 has no loss
    registry: ``get_loss_obj`` is a fixed if-chain imported by name into
    ``basetrainer`` (training) and ``tester`` (every evaluation, including the
    per-epoch checkpoint-year one), so all three module attributes are
    replaced by one wrapper that builds the Flash-NH loss for its name and
    delegates every other name to NH's original unchanged. Idempotent."""
    import neuralhydrology.evaluation.tester as nh_tester
    import neuralhydrology.training as nh_training
    import neuralhydrology.training.basetrainer as nh_basetrainer

    current = nh_training.get_loss_obj
    original = getattr(current, "_flashnh_original", current)

    if not getattr(current, "_flashnh_magnitude_loss", False):
        def get_loss_obj(cfg):
            if mwl.is_magnitude_weighted_loss(cfg.loss):
                return mwl.MagnitudeWeightedNSELoss(cfg)
            return original(cfg)

        get_loss_obj.__doc__ = original.__doc__
        get_loss_obj._flashnh_magnitude_loss = True
        get_loss_obj._flashnh_original = original
        current = get_loss_obj
    for module in (nh_training, nh_basetrainer, nh_tester):
        module.get_loss_obj = current


def check_magnitude_weight_config(cfg: dict, *, partial: bool = False) -> None:
    """Refuse the arm-2 loss or its strength key unless the run is a
    ``flashnh`` split-contract run (spec §3d: "refused unless dataset: flashnh
    with a split contract"); require the strength key under the loss and
    refuse it under any other loss; the strength must be finite and >= 0.

    ``partial=True`` (NH's per-``Config`` key check, which also sees partial
    ``update_config`` overlays) skips a dict without a ``dataset`` key, like
    :func:`check_split_contract_dataset`; the merged config is checked after
    the update instead."""
    if partial and "dataset" not in cfg:
        return
    uses_loss = mwl.is_magnitude_weighted_loss(cfg.get("loss"))
    strength = cfg.get(MAGNITUDE_STRENGTH_CONFIG_KEY)
    if not uses_loss and strength is None:
        return
    what = f"loss {cfg.get('loss')!r}" if uses_loss else MAGNITUDE_STRENGTH_CONFIG_KEY
    if cfg.get("dataset") != FLASHNH_DATASET_KEY or any(
            cfg.get(k) is None for k in (SPLIT_CONTRACT_CONFIG_KEY, ROTATION_CYCLE_CONFIG_KEY)):
        raise ValueError(f"{what} is allowed only under dataset {FLASHNH_DATASET_KEY!r} with a water-year rotation "
                         f"split contract ({SPLIT_CONTRACT_CONFIG_KEY} + {ROTATION_CYCLE_CONFIG_KEY})")
    if not uses_loss:
        raise ValueError(f"{MAGNITUDE_STRENGTH_CONFIG_KEY} is set under loss {cfg.get('loss')!r}; it applies only "
                         f"to loss {mwl.LOSS_NAME!r}")
    if strength is None:
        raise ValueError(f"loss {mwl.LOSS_NAME!r} requires {MAGNITUDE_STRENGTH_CONFIG_KEY}")
    mwl.check_strength(strength)


def _check_flashnh_config(cfg: dict, *, partial: bool) -> None:
    check_split_contract_dataset(cfg, partial=partial)
    check_magnitude_weight_config(cfg, partial=partial)


def check_split_contract_dataset(cfg: dict, *, partial: bool = False) -> None:
    """Refuse a config that sets a split-contract key under a ``dataset``
    other than ``flashnh``: only FlashNHDataset applies the sealing, so such
    a run would train unsealed (user decision 2026-11-15, question c: stop it
    when the config is loaded, i.e. at launch, rather than only at scoring).

    ``partial=True`` (NH's per-``Config`` key check, which also sees the
    partial overlays passed to ``update_config``) skips a dict without a
    ``dataset`` key; the merged config is checked after the update instead."""
    if partial and "dataset" not in cfg:
        return
    keys = [k for k in (SPLIT_CONTRACT_CONFIG_KEY, ROTATION_CYCLE_CONFIG_KEY, SEALED_OPENING_CONFIG_KEY,
                        SEALED_OPENING_STAGE_CONFIG_KEY)
            if cfg.get(k) is not None]
    if keys and cfg.get("dataset") != FLASHNH_DATASET_KEY:
        raise ValueError(f"{keys} set under dataset {cfg.get('dataset')!r}: a water-year rotation split contract "
                         f"is applied only by the {FLASHNH_DATASET_KEY!r} dataset, so this run would load unsealed")
    if cfg.get(SEALED_OPENING_CONFIG_KEY) is not None and any(
            cfg.get(k) is None for k in (SPLIT_CONTRACT_CONFIG_KEY, ROTATION_CYCLE_CONFIG_KEY)):
        raise ValueError(f"{SEALED_OPENING_CONFIG_KEY} is allowed only with a water-year rotation split contract "
                         f"({SPLIT_CONTRACT_CONFIG_KEY} + {ROTATION_CYCLE_CONFIG_KEY})")
    if (cfg.get(SEALED_OPENING_CONFIG_KEY) is None) != (cfg.get(SEALED_OPENING_STAGE_CONFIG_KEY) is None):
        raise ValueError(f"{SEALED_OPENING_CONFIG_KEY} and {SEALED_OPENING_STAGE_CONFIG_KEY} are set together "
                         f"(the opening slot and the stage of its claimed opening)")


def _install_split_contract_dataset_check(config_cls) -> None:
    """Chain :func:`check_split_contract_dataset` onto NH's
    ``Config._check_cfg_keys`` (run by every ``Config(...)`` outside
    dev_mode), once. The raw-space scorer refuses such runs independently."""
    original = config_cls.__dict__["_check_cfg_keys"].__func__
    if getattr(original, "_flashnh_split_contract_check", False):
        return

    def checked(cfg: dict):
        original(cfg)
        _check_flashnh_config(cfg, partial=True)

    checked._flashnh_split_contract_check = True
    config_cls._check_cfg_keys = staticmethod(checked)


def _install_split_contract_merged_check(config_cls) -> None:
    """Wrap NH's ``Config.update_config`` (used by continue-training and
    finetune to overlay a partial config on the base run's config), once, so
    the merged config is checked: NH checks only the partial overlay. Skipped
    under NH ``dev_mode``, like NH's own key check."""
    original = config_cls.__dict__["update_config"]
    if getattr(original, "_flashnh_split_contract_check", False):
        return

    def update_config(self, yml_path_or_dict, dev_mode: bool = False):
        original(self, yml_path_or_dict, dev_mode=dev_mode)
        if not (dev_mode or self._cfg.get("dev_mode", False)):
            _check_flashnh_config(self._cfg, partial=False)

    update_config.__doc__ = original.__doc__
    update_config._flashnh_split_contract_check = True
    config_cls.update_config = update_config
