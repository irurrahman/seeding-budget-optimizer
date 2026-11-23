"""Configuration objects for a seeding program.

A *seeding program* gives away a product (e.g. a free prepaid SIM with a starter
quota) and recovers the cost through later paid renewals. Every number that the
model uses lives here, so a whole scenario can be stored as one JSON file.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Tier:
    """One distribution channel (tier) for the free product.

    Attributes
    ----------
    name : display name.
    activation : share of handed-out units that activate (0-1).
    renewal_m1, renewal_m12 : share of activated users still paying in month 1 and
        month 12. Converted to a shifted Beta-Geometric (sBG) retention curve.
    arpu : monthly revenue of a paying user (currency units).
    upfront : revenue collected at the handout (e.g. a mandatory first purchase).
    extra_cost : channel-specific cost per unit on top of the product cost
        (promoter fee, event cost, logistics).
    half_saturation : units at which the channel's total value reaches half its
        maximum (Michaelis-Menten lambda). Smaller = saturates sooner.
    max_units : hard capacity of the channel (upper bound for the optimizer).
    saturation : "logistic" (default, as in PyMC-Marketing MMM) or "michaelis_menten".
    """

    name: str
    activation: float
    renewal_m1: float
    renewal_m12: float
    arpu: float
    upfront: float = 0.0
    extra_cost: float = 0.0
    half_saturation: float = 50_000
    max_units: float = 300_000
    saturation: str = "logistic"


@dataclass
class Config:
    market: str = "Indonesia"
    product: str = "SIM"
    currency: str = "IDR"
    cost_components: dict = field(default_factory=lambda: {"blank SIM": 10_000, "starter quota 3GB": 19_900})
    margin: float = 0.50                 # contribution margin on renewal revenue
    hurdle: float = 1.5                  # fund while marginal value >= hurdle x unit cost
    horizon_months: int = 12
    payback_target_months: int = 6
    monthly_discount_rate: float = 0.0   # e.g. 0.01 for 1 %/month
    renewal_ceiling_m1: float = 0.70     # user guard-rails used to clip simulated draws
    renewal_ceiling_m12: float = 0.30
    market_arpu: float = 45_000          # reference line on charts (refresh every run)
    max_total_units: float = 300_000     # upper end of the budget sweep
    n_draws: int = 400                   # Monte-Carlo draws for uncertainty
    risk_level: float = 0.90             # CVaR confidence level
    seed: int = 42
    tiers: list[Tier] = field(default_factory=list)

    @property
    def unit_cost(self) -> float:
        return float(sum(self.cost_components.values()))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))


def load_config(path: str | Path) -> Config:
    raw = json.loads(Path(path).read_text())
    tiers = [Tier(**t) for t in raw.pop("tiers", [])]
    return Config(**raw, tiers=tiers)
