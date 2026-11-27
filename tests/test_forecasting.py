import numpy as np
import pytest

from seeding_optimizer.backtest import backtest_retention, backtest_series, wql
from seeding_optimizer.economics import tier_economics
from seeding_optimizer.config import load_config
from seeding_optimizer.forecasting import (BaselineForecaster, NaiveForecaster, QuantileForecast,
                                           arpu_paths_from_history, get_forecaster)
from seeding_optimizer.retention import sbg_from_anchors
from seeding_optimizer.saturation import fit_saturation, total_value
from pathlib import Path

CFG = Path(__file__).resolve().parents[1] / "configs" / "indonesia_free_sim.json"


def test_wql_perfect_and_symmetric():
    lv = np.array([.1, .5, .9])
    y = np.array([10., 12.])
    assert wql(y, np.repeat(y[:, None], 3, axis=1), lv) == 0
    assert wql(y, np.repeat(y[:, None], 3, axis=1) + 1, lv) > 0


def test_quantile_sampling_matches_quantiles():
    lv = np.array([.1, .5, .9])
    qf = QuantileForecast(lv, {"s": np.array([[90., 100., 110.]] * 3)}, "t")
    x = qf.sample("s", 20_000, np.random.default_rng(0))
    assert np.quantile(x[:, 0], .5) == pytest.approx(100, abs=1)
    assert np.quantile(x[:, 0], .9) == pytest.approx(110, abs=1.5)
    # coherent paths: steps are strongly correlated
    assert np.corrcoef(x[:, 0], x[:, 2])[0, 1] > 0.5


def test_baseline_follows_trend_and_widens():
    y = 100 * 1.02 ** np.arange(12)
    qf = BaselineForecaster().forecast({"s": y}, 6)
    med = qf.median("s")
    assert med[0] > y[-1] and np.all(np.diff(med) > 0)
    width = qf.quantile("s", .9) - qf.quantile("s", .1)
    assert width[-1] > width[0]


def test_get_forecaster_falls_back_without_chronos():
    try:
        import chronos  # noqa: F401
        pytest.skip("chronos installed")
    except ImportError:
        assert get_forecaster("auto").name == "baseline"
        with pytest.raises(ImportError):
            get_forecaster("chronos")


def test_arpu_paths_shape_and_observed_prefix():
    rng = np.random.default_rng(1)
    hist = {"A": np.array([38e3, 39e3, 40e3, 41e3, 41.5e3])}
    paths, _ = arpu_paths_from_history(hist, BaselineForecaster(), 12, 300, rng, cohort_noise=1e-6)
    assert paths["A"].shape == (300, 12)
    assert np.allclose(paths["A"][:, :5].mean(0), hist["A"], rtol=1e-3)


def test_economics_accepts_arpu_path():
    cfg = load_config(CFG)
    t = cfg.tiers[0]
    flat = tier_economics(cfg, t, arpu=t.arpu).value_first_unit
    path = tier_economics(cfg, t, arpu=np.full(cfg.horizon_months, t.arpu)).value_first_unit
    assert flat == pytest.approx(path)
    rising = tier_economics(cfg, t, arpu=np.linspace(t.arpu, 1.3 * t.arpu, cfg.horizon_months)).value_first_unit
    assert rising > flat


def test_backtests_run_and_trend_beats_naive():
    y = 100 * 1.03 ** np.arange(14)
    rows = backtest_series({"s": y}, BaselineForecaster(), holdout=3)
    assert rows and rows[0]["rel_wql"] < 1
    m = sbg_from_anchors(.6, .25)
    counts = 10_000 * np.r_[1, m.survival(np.arange(1, 9))]
    r = backtest_retention({"c": counts}, NaiveForecaster(), holdout=2)
    assert r and r[0]["winner"] == "sBG"


@pytest.mark.parametrize("kind", ["logistic", "michaelis_menten"])
def test_fit_saturation_recovers(kind):
    x = np.linspace(1_000, 120_000, 25)
    y = total_value(x, 80_000, 30_000, kind)
    v0, lam = fit_saturation(x, y, kind)
    assert v0 == pytest.approx(80_000, rel=0.02) and lam == pytest.approx(30_000, rel=0.02)


def test_chronos_adapter_with_fake_pipeline():
    """Exercise ChronosForecaster's DataFrame plumbing without torch, using a stub
    that mimics Chronos2Pipeline.predict_df's output contract."""
    import pandas as pd
    from seeding_optimizer.forecasting import ChronosForecaster

    class Chronos2Pipeline:  # same class name the adapter checks for
        def predict_df(self, df, prediction_length, quantile_levels, id_column, timestamp_column,
                       target, cross_learning=False, future_df=None):
            self.kwargs = dict(cross_learning=cross_learning)
            rows = []
            for k, g in df.groupby(id_column, sort=False):
                last = g[target].iloc[-1]
                ts = pd.date_range(g[timestamp_column].iloc[-1], periods=prediction_length + 1, freq="MS")[1:]
                for h, t in enumerate(ts, 1):
                    r = {id_column: k, timestamp_column: t, "target_name": target, "predictions": last}
                    r.update({str(q): last * (1 + (q - .5) * .1 * h) for q in quantile_levels})
                    rows.append(r)
            return pd.DataFrame(rows)

    fc = object.__new__(ChronosForecaster)
    fc.pipeline, fc.name, fc.cross_learning, fc.freq = Chronos2Pipeline(), "chronos:stub", True, "MS"
    qf = fc.forecast({"A": np.array([1., 2., 3.]), "B": np.array([5., 5., 5.])}, 4)
    assert set(qf.values) == {"A", "B"} and qf.values["A"].shape == (4, len(qf.levels))
    assert qf.median("B") == pytest.approx(np.full(4, 5.0))
    assert fc.pipeline.kwargs["cross_learning"] is True
