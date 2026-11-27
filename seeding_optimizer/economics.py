"""Unit economics: from a tier's activation, retention and ARPU to value per unit."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config, Tier
from .retention import SBG, sbg_from_anchors


@dataclass
class TierEconomics:
    tier: Tier
    retention: SBG
    paying_months: float      # expected paid months per *activated* user
    value_first_unit: float   # 12-mo contribution of one unit at low volume (v0)
    cost_per_unit: float      # product cost + channel extra cost
    payback_month: int | None


def tier_economics(cfg: Config, tier: Tier, retention: SBG | None = None,
                   arpu=None, activation: float | None = None) -> TierEconomics:
    """``arpu`` may be a scalar or a path of length ``horizon_months`` (month 1..H),
    e.g. a sample path from a Chronos forecast."""
    ret = retention or sbg_from_anchors(tier.renewal_m1, tier.renewal_m12, cfg.horizon_months)
    a = tier.activation if activation is None else activation
    t = np.arange(1, cfg.horizon_months + 1)
    p = np.broadcast_to(np.asarray(tier.arpu if arpu is None else arpu, float), t.shape)
    months = ret.paying_months(cfg.horizon_months, cfg.monthly_discount_rate)
    paid = ret.survival(t) / (1 + cfg.monthly_discount_rate) ** t
    v0 = cfg.margin * (a * (paid * p).sum() + tier.upfront)
    cost = cfg.unit_cost + tier.extra_cost
    cum = cfg.margin * (tier.upfront + a * np.cumsum(paid * p))
    hit = np.nonzero(cum >= cost)[0]
    return TierEconomics(tier, ret, months, v0, cost, int(hit[0] + 1) if len(hit) else None)


def required_arpu(cfg: Config, activation: float, s1: float, s_h: float,
                  months: int | None = None, margin: float | None = None) -> float:
    """Monthly ARPU of a paying user needed to recover the unit cost within ``months``."""
    ret = sbg_from_anchors(s1, s_h, cfg.horizon_months)
    m = months or cfg.horizon_months
    t = np.arange(1, m + 1)
    paid = (ret.survival(t) / (1 + cfg.monthly_discount_rate) ** t).sum()
    return cfg.unit_cost / (activation * paid * (cfg.margin if margin is None else margin))


def arpu_grid(cfg: Config, curves, activations, months=None, margin=None) -> np.ndarray:
    return np.array([[required_arpu(cfg, a, s1, sh, months, margin) for a in activations]
                     for s1, sh in curves])
