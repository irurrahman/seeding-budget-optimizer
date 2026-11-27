"""Diminishing-returns (saturation) curves for each channel.

Same functional forms as PyMC-Marketing's MMM saturation components
(``MichaelisMentenSaturation``, ``LogisticSaturation``), re-parameterised so that
``v0`` is the value of the *first* unit and ``lam`` is the half-saturation volume.

Total value of placing ``x`` units in a channel:

    michaelis_menten:  V(x) = v0 * lam * x / (lam + x)
    logistic:          V(x) = v0 * (2 / k) * (1 - e^{-k x}) / (1 + e^{-k x}),  k = ln(3) / lam

Both give V'(0) = v0, and returns fall as volume grows (later units reach
lower-intent people, saturated areas and weaker promoters).
"""
from __future__ import annotations

import numpy as np


def total_value(x, v0: float, lam: float, kind: str = "michaelis_menten"):
    x = np.asarray(x, dtype=float)
    if kind == "michaelis_menten":
        return v0 * lam * x / (lam + x)
    if kind == "logistic":
        k = np.log(3.0) / lam  # value reaches half its maximum at x = lam
        return v0 * (2.0 / k) * (1 - np.exp(-k * x)) / (1 + np.exp(-k * x))
    raise ValueError(f"unknown saturation kind: {kind}")


def marginal_value(x, v0: float, lam: float, kind: str = "michaelis_menten"):
    x = np.asarray(x, dtype=float)
    if kind == "michaelis_menten":
        return v0 * lam ** 2 / (lam + x) ** 2
    if kind == "logistic":
        k = np.log(3.0) / lam
        e = np.exp(-k * x)
        return v0 * 4 * e / (1 + e) ** 2
    raise ValueError(f"unknown saturation kind: {kind}")


def units_at_marginal(target: float, v0: float, lam: float, kind: str = "michaelis_menten") -> float:
    """Volume where the next unit is worth exactly ``target`` (0 if never above it)."""
    if v0 <= target:
        return 0.0
    if kind == "michaelis_menten":
        return lam * (np.sqrt(v0 / target) - 1)
    k = np.log(3.0) / lam  # solve 4e/(1+e)^2 = target/v0 for e in (0,1)
    q = target / v0
    e = ((2 - q) - 2 * np.sqrt(1 - q)) / q
    return -np.log(e) / k


def fit_saturation(units, value, kind: str = "logistic") -> tuple[float, float]:
    """Least-squares fit of (v0, lam) to observed or forecast (units, total value) pairs.

    Typical sources: weekly units vs incremental paying users x value from history,
    or Chronos-2 forecasts of the same target under several planned-volume
    scenarios (:meth:`ChronosForecaster.forecast_with_covariates`). Returns the
    first-unit value ``v0`` and half-saturation volume ``lam`` for a :class:`Tier`.
    """
    from scipy.optimize import least_squares
    x = np.asarray(units, float); y = np.asarray(value, float)
    slope0 = max(np.polyfit(x, y, 1)[0], 1e-6) if len(x) > 1 else y.max() / max(x.max(), 1)
    x0 = np.log([slope0 * 1.5, max(np.median(x), 1.0)])

    def resid(th):
        v0, lam = np.exp(th)
        return (total_value(x, v0, lam, kind) - y) / max(np.abs(y).max(), 1e-9)

    res = least_squares(resid, x0)
    v0, lam = np.exp(res.x)
    return float(v0), float(lam)
