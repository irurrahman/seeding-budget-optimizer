"""Backtests: is a forecaster better than the simpler alternative here?

Uses the two metrics from the Chronos benchmarks:

* **WQL** (weighted quantile loss) scores the whole predictive distribution;
* **MASE** (mean absolute scaled error) scores the median, scaled by the in-sample
  naive error.

Following Chronos, each score is reported *relative to a reference* (< 1 means
the candidate is better). Every new forecasting method has to earn its place in
the model by beating the reference on the user's own data.
"""
from __future__ import annotations

import numpy as np

from .forecasting import DEFAULT_LEVELS, QuantileForecast
from .retention import fit_sbg, sample_sbg


def wql(y: np.ndarray, q: np.ndarray, levels: np.ndarray) -> float:
    """y: (H,), q: (H, n_levels) quantile predictions."""
    y = np.asarray(y, float)[:, None]
    lv = np.asarray(levels)[None, :]
    pinball = np.maximum(lv * (y - q), (lv - 1) * (y - q))
    return float(2 * pinball.sum() / (np.abs(y).sum() * len(levels)))


def mase(y: np.ndarray, median: np.ndarray, history: np.ndarray) -> float:
    scale = np.mean(np.abs(np.diff(history))) if len(history) > 1 else np.mean(np.abs(history))
    return float(np.mean(np.abs(np.asarray(y) - median)) / max(scale, 1e-12))


def _naive_quantiles(history: np.ndarray, horizon: int, levels) -> np.ndarray:
    """Reference forecast: last value, intervals widened by in-sample step changes."""
    from scipy.stats import norm
    steps = np.diff(history)
    sd = steps.std() if len(steps) > 1 else abs(history[-1]) * 0.05
    h = np.arange(1, horizon + 1)[:, None]
    return history[-1] + sd * np.sqrt(h) * norm.ppf(np.asarray(levels))[None, :]


def backtest_series(series: dict[str, np.ndarray], forecaster, holdout: int = 3,
                    levels=DEFAULT_LEVELS) -> list[dict]:
    """Hold out the last ``holdout`` points of each series; forecaster vs naive."""
    levels = np.asarray(levels, float)
    train = {k: np.asarray(v, float)[:-holdout] for k, v in series.items() if len(v) > holdout + 2}
    if not train:
        return []
    qf: QuantileForecast = forecaster.forecast(train, holdout, levels)
    rows = []
    for k, hist in train.items():
        y = np.asarray(series[k], float)[-holdout:]
        q = np.sort(qf.values[k], axis=1)
        lv = qf.levels
        nq = _naive_quantiles(hist, holdout, lv)
        w_m, w_n = wql(y, q, lv), wql(y, nq, lv)
        m_m = mase(y, qf.median(k), hist)
        m_n = mase(y, np.full(holdout, hist[-1]), hist)
        rows.append(dict(series=k, model=qf.source, wql=w_m, wql_ref=w_n, rel_wql=w_m / max(w_n, 1e-12),
                         mase=m_m, mase_ref=m_n, rel_mase=m_m / max(m_n, 1e-12)))
    return rows


def backtest_retention(cohorts: dict[str, np.ndarray], forecaster, holdout: int = 2,
                       levels=DEFAULT_LEVELS, n_draws: int = 400, seed: int = 0) -> list[dict]:
    """Project survival beyond the training months: structural sBG vs a forecaster.

    sBG is fitted on months 0..T-holdout and its Laplace draws give quantiles; the
    forecaster sees the observed survival shares S(1..T-holdout). The *reference*
    here is sBG, so rel < 1 means the forecaster beat the structural model.
    """
    rng = np.random.default_rng(seed)
    levels = np.asarray(levels, float)
    rows = []
    for k, counts in cohorts.items():
        counts = np.asarray(counts, float)
        T = len(counts) - 1
        if T - holdout < 3:
            continue
        surv = counts / counts[0]
        train = counts[: T - holdout + 1]
        sbg, cov = fit_sbg(train)
        t_out = np.arange(T - holdout + 1, T + 1)
        draws = np.array([m.survival(t_out) for m in sample_sbg(sbg, cov, n_draws, rng)])
        q_sbg = np.quantile(draws, levels, axis=0).T
        y = surv[t_out]
        qf = forecaster.forecast({k: surv[1: T - holdout + 1]}, holdout, levels)
        q_fc = np.sort(qf.values[k], axis=1)
        hist = surv[1: T - holdout + 1]
        w_s, w_f = wql(y, q_sbg, levels), wql(y, q_fc, qf.levels)
        rows.append(dict(series=k, model=qf.source, wql_sbg=w_s, wql_forecaster=w_f,
                         rel_wql=w_f / max(w_s, 1e-12),
                         mase_sbg=mase(y, np.quantile(draws, .5, axis=0), hist),
                         mase_forecaster=mase(y, qf.median(k), hist),
                         winner="forecaster" if w_f < w_s else "sBG"))
    return rows
