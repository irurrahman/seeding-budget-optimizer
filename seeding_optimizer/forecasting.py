"""Probabilistic forecasting of the model's time-varying inputs.

The seeding model needs three inputs that move over time:

* the **ARPU path** of paying users per channel (month 1..H after activation),
* the **market ARPU** used as the realism line,
* optionally, the **retention-rate series** of a cohort beyond its observed months.

Chronos (Amazon Science) is a family of pretrained time-series foundation
models that forecast these zero-shot from short histories, with quantiles.
Chronos-2 also learns across related series (``cross_learning``) and accepts
known future covariates. This module wraps it behind a small interface and
ships a dependency-free baseline, so the package runs, and is tested, without
PyTorch.

    fc = get_forecaster("auto")                  # Chronos if installed, else baseline
    qf = fc.forecast({"A": arpu_hist_a, "B": arpu_hist_b}, horizon=12)
    paths = qf.sample("A", n=400, rng=rng)       # (400, 12) coherent sample paths
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

DEFAULT_LEVELS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


@dataclass
class QuantileForecast:
    """Quantile forecasts for several series: ``values[id]`` has shape (horizon, n_levels)."""
    levels: np.ndarray
    values: dict[str, np.ndarray]
    source: str

    def median(self, key: str) -> np.ndarray:
        return self.quantile(key, 0.5)

    def quantile(self, key: str, q: float) -> np.ndarray:
        v = self.values[key]
        return np.array([np.interp(q, self.levels, row) for row in v])

    def sample(self, key: str, n: int, rng: np.random.Generator, coherence: float = 0.8) -> np.ndarray:
        """Draw ``n`` sample paths by inverse-CDF interpolation of the quantiles.

        One latent normal per path drives every step (``coherence`` = correlation
        between steps), so a path that starts high tends to stay high. This
        matters when summing revenue over months. Tails beyond the outer
        quantiles are extended linearly.
        """
        v = np.sort(self.values[key], axis=1)
        H = v.shape[0]
        z_common = rng.standard_normal((n, 1))
        z = coherence * z_common + np.sqrt(1 - coherence ** 2) * rng.standard_normal((n, H))
        u = norm.cdf(z)
        lv = self.levels
        out = np.empty((n, H))
        for h in range(H):
            # extend the outer quantiles linearly in level-space for the tails
            lo_slope = (v[h, 1] - v[h, 0]) / (lv[1] - lv[0])
            hi_slope = (v[h, -1] - v[h, -2]) / (lv[-1] - lv[-2])
            uh = u[:, h]
            vals = np.interp(uh, lv, v[h])
            vals = np.where(uh < lv[0], v[h, 0] - (lv[0] - uh) * lo_slope, vals)
            vals = np.where(uh > lv[-1], v[h, -1] + (uh - lv[-1]) * hi_slope, vals)
            out[:, h] = vals
        return out


class BaselineForecaster:
    """Damped log-trend with residual-scaled, horizon-widening intervals.

    It is deliberately simple. It is the reference that Chronos must beat in
    :mod:`seeding_optimizer.backtest`, the same role a seasonal-naive model plays
    in the Chronos benchmarks.
    """
    name = "baseline"

    def __init__(self, damping: float = 0.85, window: int = 12, min_sigma: float = 0.03):
        self.damping, self.window, self.min_sigma = damping, window, min_sigma

    def forecast(self, series: dict[str, np.ndarray], horizon: int,
                 levels=DEFAULT_LEVELS) -> QuantileForecast:
        levels = np.asarray(levels, float)
        out = {}
        for key, y in series.items():
            y = np.asarray(y, float)
            y = y[np.isfinite(y)]
            positive = (y > 0).all()
            s = np.log(y) if positive else y
            s = s[-self.window:]
            n = len(s)
            if n >= 3:
                t = np.arange(n)
                slope, intercept = np.polyfit(t, s, 1)
                resid = s - (intercept + slope * t)
                sigma = max(resid.std(ddof=2) if n > 3 else abs(resid).mean(), self.min_sigma)
                level = intercept + slope * (n - 1)
            else:
                slope, sigma, level = 0.0, 0.10, s[-1]
            h = np.arange(1, horizon + 1)
            damp = np.cumsum(self.damping ** h)
            mu = level + slope * damp
            sd = sigma * np.sqrt(h)
            q = mu[:, None] + sd[:, None] * norm.ppf(levels)[None, :]
            out[key] = np.exp(q) if positive else q
        return QuantileForecast(levels, out, self.name)


class NaiveForecaster:
    """Last value carried forward, intervals from in-sample step changes (the reference)."""
    name = "naive"

    def forecast(self, series: dict[str, np.ndarray], horizon: int, levels=DEFAULT_LEVELS) -> QuantileForecast:
        levels = np.asarray(levels, float)
        out = {}
        for key, y in series.items():
            y = np.asarray(y, float)
            sd = np.diff(y).std() if len(y) > 2 else abs(y[-1]) * 0.05
            h = np.arange(1, horizon + 1)[:, None]
            out[key] = y[-1] + max(sd, 1e-9) * np.sqrt(h) * norm.ppf(levels)[None, :]
        return QuantileForecast(levels, out, self.name)


class ChronosForecaster:
    """Zero-shot probabilistic forecasts from a pretrained Chronos model.

    Requires ``pip install chronos-forecasting`` (PyTorch). ``model_id`` can be
    any Chronos checkpoint: ``amazon/chronos-2`` (default, supports
    cross-learning and covariates), ``autogluon/chronos-2-small``, or
    ``amazon/chronos-bolt-small`` for CPU-friendly speed.
    """

    def __init__(self, model_id: str = "amazon/chronos-2", device: str = "cpu",
                 cross_learning: bool = True, freq: str = "MS"):
        from chronos import BaseChronosPipeline  # lazy: optional dependency
        self.pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
        self.name = f"chronos:{model_id}"
        self.cross_learning, self.freq = cross_learning, freq

    def _long_df(self, series: dict[str, np.ndarray]):
        import pandas as pd
        frames = []
        for key, y in series.items():
            y = np.asarray(y, float)
            ts = pd.date_range("2000-01-01", periods=len(y), freq=self.freq)
            frames.append(pd.DataFrame({"item_id": key, "timestamp": ts, "target": y}))
        return pd.concat(frames, ignore_index=True)

    def forecast(self, series: dict[str, np.ndarray], horizon: int, levels=DEFAULT_LEVELS,
                 future_covariates=None) -> QuantileForecast:
        levels = [float(q) for q in levels]
        if "Chronos2" not in type(self.pipeline).__name__:
            # Chronos-Bolt was trained on 0.1..0.9; outer tails are extended in QuantileForecast.sample
            levels = [q for q in levels if 0.1 <= q <= 0.9]
        kwargs = dict(prediction_length=horizon, quantile_levels=levels, id_column="item_id",
                      timestamp_column="timestamp", target="target")
        if "Chronos2" in type(self.pipeline).__name__:
            kwargs["cross_learning"] = self.cross_learning and len(series) > 1
            if future_covariates is not None:
                kwargs["future_df"] = future_covariates
        pred = self.pipeline.predict_df(self._long_df(series), **kwargs)
        out = {}
        for key, g in pred.groupby("item_id", sort=False):
            out[str(key)] = g[[str(q) for q in levels]].to_numpy(float)
        return QuantileForecast(np.asarray(levels), out, self.name)

    def forecast_with_covariates(self, history, scenarios: dict[str, "pd.DataFrame"], horizon: int,
                                 levels=DEFAULT_LEVELS) -> dict[str, QuantileForecast]:
        """Chronos-2 only: forecast a target under alternative *known future* covariate paths.

        ``history``: long DataFrame (item_id, timestamp, target, covariate columns).
        ``scenarios``: name -> future_df with (item_id, timestamp, covariates) for ``horizon`` steps,
        e.g. different weekly free-SIM volumes per channel. Comparing scenarios gives an empirical
        response curve; fit it with :func:`seeding_optimizer.saturation.fit_saturation`.
        """
        out = {}
        for name, fut in scenarios.items():
            pred = self.pipeline.predict_df(history, future_df=fut, prediction_length=horizon,
                                            quantile_levels=list(levels), id_column="item_id",
                                            timestamp_column="timestamp", target="target")
            out[name] = QuantileForecast(np.asarray(levels), {
                str(k): g[[str(q) for q in levels]].to_numpy(float) for k, g in pred.groupby("item_id", sort=False)
            }, self.name)
        return out


def get_forecaster(name: str = "auto", model_id: str = "amazon/chronos-2", device: str = "cpu"):
    """``auto`` uses Chronos when it is installed, otherwise the baseline."""
    if name == "baseline":
        return BaselineForecaster()
    try:
        return ChronosForecaster(model_id=model_id, device=device)
    except ImportError:
        if name == "chronos":
            raise ImportError("pip install chronos-forecasting to use --forecaster chronos")
        return BaselineForecaster()


# ---------------------------------------------------------------------------
# Helpers that turn forecasts into model inputs
# ---------------------------------------------------------------------------

def arpu_paths_from_history(history: dict[str, np.ndarray], forecaster, horizon: int, n: int,
                            rng: np.random.Generator, cohort_noise: float = 0.08):
    """Monthly ARPU sample paths (n, horizon) per channel.

    ``history[channel]`` is paying ARPU by *month since activation* for the most
    recent comparable cohort (months 1..k). Observed months are reused, with a
    per-draw level shift (``cohort_noise``) because the next cohort will differ.
    Months k+1..H come from the forecaster's sample paths. If k >= horizon, the
    observed tenure curve is used as is.
    """
    need = {c: horizon - len(h) for c, h in history.items()}
    to_fc = {c: np.asarray(h, float) for c, h in history.items() if need[c] > 0}
    steps = max(need.values()) if to_fc else 0
    qf = forecaster.forecast(to_fc, steps) if to_fc else None
    paths = {}
    for c, h in history.items():
        h = np.asarray(h, float)[:horizon]
        shift = rng.lognormal(-0.5 * cohort_noise ** 2, cohort_noise, (n, 1))
        obs = np.repeat(h[None, :], n, axis=0) * shift
        if need[c] > 0:
            fut = qf.sample(c, n, rng)[:, : need[c]] * shift
            obs = np.concatenate([obs, fut], axis=1)
        paths[c] = np.maximum(obs, 0.0)
    return paths, qf


def market_arpu_forecast(history: np.ndarray, forecaster, steps: int = 4) -> dict:
    """Forecast the market ARPU line (e.g. quarterly operator ARPU) ``steps`` ahead."""
    qf = forecaster.forecast({"market": np.asarray(history, float)}, steps)
    med = qf.median("market")
    return dict(median=float(med.mean()), p10=float(qf.quantile("market", .1).mean()),
                p90=float(qf.quantile("market", .9).mean()), path=med, forecast=qf)
