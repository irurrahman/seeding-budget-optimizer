"""Shifted Beta-Geometric (sBG) retention model.

Follows Fader & Hardie (2007), "How to project customer retention", the same
model that PyMC-Marketing ships as ``pymc_marketing.clv.ShiftedBetaGeoModel``.

Each customer churns every period with probability ``theta``, and ``theta`` varies
across customers as Beta(alpha, beta). This heterogeneity explains why cohort
retention *rates* rise over time while the *survival* share keeps falling.

    P(churn in period t) = B(alpha + 1, beta + t - 1) / B(alpha, beta)
    S(t)                 = B(alpha, beta + t) / B(alpha, beta)
    retention rate r(t)  = (beta + t - 1) / (alpha + beta + t - 1)

Here S(t) is the share of activated users still renewing in month t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import betaln


@dataclass(frozen=True)
class SBG:
    alpha: float
    beta: float

    def survival(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(betaln(self.alpha, self.beta + t) - betaln(self.alpha, self.beta))

    def churn_pmf(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(betaln(self.alpha + 1, self.beta + t - 1) - betaln(self.alpha, self.beta))

    def retention_rate(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return (self.beta + t - 1) / (self.alpha + self.beta + t - 1)

    def paying_months(self, horizon: int = 12, discount: float = 0.0) -> float:
        """Expected number of paid months in months 1..horizon (optionally discounted)."""
        t = np.arange(1, horizon + 1)
        return float((self.survival(t) / (1 + discount) ** t).sum())


def sbg_from_anchors(s1: float, s_h: float, horizon: int = 12) -> SBG:
    """Find the sBG curve that passes through S(1)=s1 and S(horizon)=s_h.

    S(1) = beta / (alpha + beta), so beta = alpha * s1 / (1 - s1); a 1-D root search
    on alpha then matches S(horizon). If the two anchors imply *less* heterogeneity
    than a constant churn rate allows, the geometric limit (large alpha) is used.
    """
    if not (0 < s_h < s1 < 1):
        raise ValueError("need 0 < S(horizon) < S(1) < 1")
    k = s1 / (1 - s1)

    def gap(log_a):
        a = np.exp(log_a)
        return SBG(a, a * k).survival(horizon) - s_h

    lo, hi = np.log(1e-4), np.log(1e4)
    if gap(lo) * gap(hi) > 0:  # anchors outside the sBG family: closest feasible edge
        a = np.exp(hi) if abs(gap(hi)) < abs(gap(lo)) else np.exp(lo)
    else:
        a = np.exp(brentq(gap, lo, hi))
    return SBG(a, a * k)


def fit_sbg(alive_counts) -> tuple[SBG, np.ndarray]:
    """Maximum-likelihood sBG fit from cohort counts.

    Parameters
    ----------
    alive_counts : sequence ``[n_0, n_1, ..., n_T]``: activated users at month 0
        and still paying in each later month (non-increasing).

    Returns
    -------
    (SBG, covariance of (log alpha, log beta)) from the inverse Hessian, used for
    parameter-uncertainty draws.
    """
    n = np.asarray(alive_counts, dtype=float)
    T = len(n) - 1
    lost = n[:-1] - n[1:]
    t = np.arange(1, T + 1)

    def nll(theta):
        m = SBG(*np.exp(theta))
        ll = (lost * np.log(np.clip(m.churn_pmf(t), 1e-300, None))).sum()
        ll += n[-1] * np.log(np.clip(m.survival(T), 1e-300, None))
        return -ll

    res = minimize(nll, x0=np.log([1.0, 2.0]), method="BFGS")
    cov = np.asarray(res.hess_inv) if hasattr(res, "hess_inv") else np.eye(2) * 0.01
    return SBG(*np.exp(res.x)), cov


def sample_sbg(model: SBG, cov: np.ndarray, n: int, rng: np.random.Generator) -> list[SBG]:
    """Draw sBG parameters from a log-normal approximation of the MLE (Laplace)."""
    draws = rng.multivariate_normal(np.log([model.alpha, model.beta]), cov, size=n)
    return [SBG(*np.exp(d)) for d in draws]
