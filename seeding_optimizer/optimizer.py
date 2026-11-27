"""Budget allocation across channels under uncertainty.

Inspired by PyMC-Marketing's ``BudgetOptimizer``: maximise a utility of the
response, subject to a total-budget constraint and per-channel bounds, using
SciPy's SLSQP solver. The utility runs over Monte-Carlo draws of every uncertain
input, so a plan can be chosen on its *expected* net value or on a risk-averse
CVaR (the average of the worst outcomes), mirroring
``pymc_marketing.mmm.utility.conditional_value_at_risk``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .config import Config
from .economics import tier_economics
from .retention import SBG, sample_sbg, sbg_from_anchors
from .saturation import marginal_value, total_value


@dataclass
class Draws:
    """Monte-Carlo draws: arrays of shape (n_draws, n_tiers)."""
    v0: np.ndarray
    lam: np.ndarray
    cost: np.ndarray          # (n_tiers,)
    kinds: list[str]
    names: list[str]
    max_units: np.ndarray     # (n_tiers,)
    sbg: list[list[SBG]]      # [tier][draw]


def build_draws(cfg: Config, fitted: dict[str, tuple[SBG, np.ndarray]] | None = None,
                arpu_paths: dict[str, np.ndarray] | None = None) -> Draws:
    """Sample uncertain inputs per tier.

    ``fitted`` maps tier name -> (SBG, cov) from :func:`retention.fit_sbg`; those
    tiers use the fitted posterior instead of the anchor guesses.
    ``arpu_paths`` maps tier name -> array (n_draws, horizon) of monthly ARPU
    sample paths (see :mod:`seeding_optimizer.forecasting`); those tiers use
    forecast paths instead of a flat ARPU with log-normal noise."""
    rng = np.random.default_rng(cfg.seed)
    n, k = cfg.n_draws, len(cfg.tiers)
    v0, lam, sbgs = np.zeros((n, k)), np.zeros((n, k)), []
    for j, t in enumerate(cfg.tiers):
        kappa = 80.0
        act = rng.beta(t.activation * kappa + 1e-3, (1 - t.activation) * kappa + 1e-3, n) if t.activation < 1 \
            else np.clip(rng.normal(0.97, 0.02, n), 0.9, 1.0)
        if arpu_paths and t.name in arpu_paths:
            arpu = list(np.maximum(arpu_paths[t.name][:n], 0.0))
        else:
            arpu = t.arpu * rng.lognormal(-0.5 * 0.18 ** 2, 0.18, n)
        lam[:, j] = t.half_saturation * rng.lognormal(-0.5 * 0.25 ** 2, 0.25, n)
        if fitted and t.name in fitted:
            ret_draws = sample_sbg(*fitted[t.name], n, rng)
        else:
            s1 = np.clip(rng.normal(t.renewal_m1, 0.05, n), 0.10, cfg.renewal_ceiling_m1)
            ratio = np.clip(rng.normal(t.renewal_m12 / t.renewal_m1, 0.06, n), 0.08, 0.95)
            s12 = np.minimum(s1 * ratio, cfg.renewal_ceiling_m12)
            ret_draws = [sbg_from_anchors(a, b, cfg.horizon_months) for a, b in zip(s1, s12)]
        sbgs.append(ret_draws)
        v0[:, j] = [tier_economics(cfg, t, r, p, a).value_first_unit
                    for r, p, a in zip(ret_draws, arpu, act)]
    cost = np.array([cfg.unit_cost + t.extra_cost for t in cfg.tiers])
    return Draws(v0, lam, cost, [t.saturation for t in cfg.tiers], [t.name for t in cfg.tiers],
                 np.array([t.max_units for t in cfg.tiers]), sbgs)


def net_by_draw(x: np.ndarray, d: Draws, cost_mult: float = 1.0) -> np.ndarray:
    """12-month net contribution of plan ``x`` (units per tier) for every draw."""
    val = sum(total_value(x[j], d.v0[:, j], d.lam[:, j], d.kinds[j]) for j in range(len(x)))
    return val - cost_mult * (d.cost * x).sum()


def cvar(values: np.ndarray, level: float) -> float:
    q = np.quantile(values, 1 - level)
    return float(values[values <= q].mean())


def allocate(d: Draws, budget_units: float | None = None, utility: str = "mean",
             level: float = 0.9, cost_mult: float = 1.0) -> np.ndarray:
    """Maximise utility(net) s.t. sum(x) <= budget_units and 0 <= x <= max_units.

    ``cost_mult`` > 1 charges each unit hurdle x cost, so the solution funds a
    channel only while its marginal value clears the hurdle.
    """
    k = len(d.names)
    scale = 1e4

    def obj(z):
        nets = net_by_draw(z * scale, d, cost_mult)
        u = nets.mean() if utility == "mean" else cvar(nets, level)
        return -u / 1e8

    def grad(z):
        if utility != "mean":
            return None
        x = z * scale
        g = np.array([marginal_value(x[j], d.v0[:, j], d.lam[:, j], d.kinds[j]).mean() for j in range(k)])
        return -(g - cost_mult * d.cost) * scale / 1e8

    bounds = [(0, m / scale) for m in d.max_units]
    cons = [] if budget_units is None else [{"type": "ineq", "fun": lambda z: budget_units / scale - z.sum(),
                                             "jac": lambda z: -np.ones(k)}]
    best = None
    for start in (np.full(k, 0.5), np.full(k, 2.0), np.minimum(d.max_units / scale, 5.0)):
        z0 = start if budget_units is None else start * min(1.0, budget_units / scale / max(start.sum(), 1e-9))
        res = minimize(obj, z0, jac=grad if utility == "mean" else None, bounds=bounds,
                       constraints=cons, method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    return np.clip(best.x * scale, 0, d.max_units)


def frontier(d: Draws, cfg: Config, budgets: np.ndarray, utility: str = "mean") -> dict:
    """Optimal plan, expected net and its 5-95 % band for each total-unit budget."""
    rows = []
    for b in budgets:
        x = allocate(d, float(b), utility, cfg.risk_level)
        nets = net_by_draw(x, d)
        rows.append(dict(budget=b, plan=x, units=x.sum(), mean=nets.mean(),
                         p05=np.quantile(nets, .05), p95=np.quantile(nets, .95),
                         cvar=cvar(nets, cfg.risk_level), p_loss=(nets < 0).mean()))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


@dataclass
class Plan:
    label: str
    plan: np.ndarray
    nets: np.ndarray

    @property
    def units(self): return float(self.plan.sum())


def key_plans(d: Draws, cfg: Config) -> dict[str, Plan]:
    """Profit-max ceiling, cost-conscious (hurdle) optimum, and its risk-averse twin."""
    out = {}
    for label, mult, util in [("ceiling", 1.0, "mean"), ("hurdle", cfg.hurdle, "mean"),
                              ("hurdle_cvar", cfg.hurdle, "cvar")]:
        x = allocate(d, None, util, cfg.risk_level, cost_mult=mult)
        out[label] = Plan(label, x, net_by_draw(x, d))
    return out
