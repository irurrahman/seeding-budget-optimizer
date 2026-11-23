import json
from pathlib import Path

import numpy as np
import pytest

from seeding_optimizer.config import load_config
from seeding_optimizer.economics import required_arpu
from seeding_optimizer.optimizer import allocate, build_draws, key_plans
from seeding_optimizer.retention import SBG, fit_sbg, sbg_from_anchors
from seeding_optimizer.saturation import marginal_value, total_value, units_at_marginal

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "indonesia_free_sim.json"


def test_sbg_closed_forms():
    m = SBG(1.2, 3.4)
    assert m.survival(1) == pytest.approx(3.4 / 4.6)
    t = np.arange(1, 10)
    # survival = 1 - cumulative churn
    assert np.allclose(m.survival(t), 1 - np.cumsum(m.churn_pmf(t)))
    # retention rate r(t) = S(t)/S(t-1)
    assert np.allclose(m.retention_rate(t[1:]), m.survival(t[1:]) / m.survival(t[:-1]))


def test_sbg_from_anchors_hits_both_points():
    m = sbg_from_anchors(0.70, 0.30, 12)
    assert m.survival(1) == pytest.approx(0.70, abs=1e-9)
    assert m.survival(12) == pytest.approx(0.30, abs=1e-6)


def test_fit_sbg_recovers_parameters():
    true = SBG(0.6, 1.4)
    n0 = 200_000
    counts = [n0, *(n0 * true.survival(np.arange(1, 9)))]
    fit, cov = fit_sbg(counts)
    assert fit.alpha == pytest.approx(true.alpha, rel=0.02)
    assert fit.beta == pytest.approx(true.beta, rel=0.02)
    assert cov.shape == (2, 2)


@pytest.mark.parametrize("kind", ["michaelis_menten", "logistic"])
def test_saturation_derivative_and_inverse(kind):
    v0, lam = 90_000.0, 20_000.0
    x, h = 15_000.0, 1e-2
    num = (total_value(x + h, v0, lam, kind) - total_value(x - h, v0, lam, kind)) / (2 * h)
    assert marginal_value(x, v0, lam, kind) == pytest.approx(num, rel=1e-5)
    target = 40_000.0
    xs = units_at_marginal(target, v0, lam, kind)
    assert marginal_value(xs, v0, lam, kind) == pytest.approx(target, rel=1e-6)


def test_required_arpu_is_cost_over_paid_months():
    cfg = load_config(CFG)
    m = sbg_from_anchors(0.7, 0.3, 12)
    expected = cfg.unit_cost / (m.paying_months(12) * cfg.margin)
    assert required_arpu(cfg, 1.0, 0.7, 0.3) == pytest.approx(expected)


def test_allocation_respects_budget_and_bounds():
    cfg = load_config(CFG)
    cfg.n_draws = 80
    d = build_draws(cfg)
    x = allocate(d, budget_units=50_000)
    assert x.sum() <= 50_000 * 1.001
    assert (x >= -1e-6).all() and (x <= d.max_units + 1e-6).all()


def test_key_plans_order_and_unprofitable_channel():
    cfg = load_config(CFG)
    cfg.n_draws = 120
    d = build_draws(cfg)
    p = key_plans(d, cfg)
    assert p["hurdle"].units < p["ceiling"].units
    ungated = [i for i, t in enumerate(cfg.tiers) if "ungated" in t.name.lower()][0]
    assert p["ceiling"].plan[ungated] < 1.0  # value per unit is below cost


def test_config_roundtrip(tmp_path):
    cfg = load_config(CFG)
    out = tmp_path / "c.json"
    cfg.to_json(out)
    assert json.loads(out.read_text())["tiers"][0]["name"] == cfg.tiers[0].name
