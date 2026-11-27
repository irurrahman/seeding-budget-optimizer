"""Command line: ``python -m seeding_optimizer --config configs/indonesia_free_sim.json --out out``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import backtest_retention, backtest_series
from .cohorts import load_cohorts
from .forecasting import NaiveForecaster, arpu_paths_from_history, get_forecaster, market_arpu_forecast
from .config import load_config
from .optimizer import build_draws, key_plans
from .report import build_report
from .retention import fit_sbg


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Seeding budget optimizer")
    p.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "indonesia_free_sim.json"))
    p.add_argument("--out", default="out")
    p.add_argument("--cohorts", help="CSV of cohort data to fit sBG retention per channel")
    p.add_argument("--arpu-history", help="CSV channel,month,arpu: paying ARPU by month since activation")
    p.add_argument("--market-history", help="CSV period,arpu: market ARPU history (e.g. quarterly)")
    p.add_argument("--forecaster", default="auto", choices=["auto", "chronos", "baseline"],
                   help="auto = Chronos if installed, else the NumPy baseline")
    p.add_argument("--chronos-model", default="amazon/chronos-2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override top-level config values, e.g. margin=0.45 hurdle=1.3")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    for kv in a.set:
        k, v = kv.split("=", 1)
        setattr(cfg, k, type(getattr(cfg, k))(v))

    cohorts = fitted = None
    if a.cohorts:
        cohorts = load_cohorts(a.cohorts)
        names = {t.name for t in cfg.tiers}
        unknown = set(cohorts) - names
        if unknown:
            raise SystemExit(f"cohort channels not in config tiers: {sorted(unknown)}")
        fitted = {ch: fit_sbg(c) for ch, c in cohorts.items()}

    fc_info, arpu_paths = None, None
    if a.arpu_history or a.market_history or cohorts:
        fc = get_forecaster(a.forecaster, a.chronos_model, a.device) if (a.arpu_history or a.market_history) \
            else get_forecaster("baseline")
        fc_info = dict(forecaster=getattr(fc, "name", "baseline"), backtests=[])
        if a.arpu_history:
            df = pd.read_csv(a.arpu_history)
            hist = {ch: g.sort_values("month")["arpu"].to_numpy(float) for ch, g in df.groupby("channel")}
            unknown = set(hist) - {t.name for t in cfg.tiers}
            if unknown:
                raise SystemExit(f"ARPU channels not in config tiers: {sorted(unknown)}")
            bt = [dict(r, task="ARPU (vs naive)") for r in backtest_series(hist, fc, holdout=2)]
            fc_info["backtests"] += bt
            # a forecaster is used only for channels where it beats the naive reference
            losers = {r["series"] for r in bt if r["rel_wql"] >= 1}
            rng = np.random.default_rng(cfg.seed + 1)
            arpu_paths, _ = arpu_paths_from_history({c: h for c, h in hist.items() if c not in losers},
                                                    fc, cfg.horizon_months, cfg.n_draws, rng) if len(losers) < len(hist) else ({}, None)
            if losers:
                naive_paths, _ = arpu_paths_from_history({c: hist[c] for c in losers}, NaiveForecaster(),
                                                         cfg.horizon_months, cfg.n_draws, rng)
                arpu_paths.update(naive_paths)
            fc_info.update(arpu_history=hist, arpu_paths=arpu_paths, arpu_naive=sorted(losers))
        if a.market_history:
            m = pd.read_csv(a.market_history)["arpu"].to_numpy(float)
            bt = [dict(r, task="Market ARPU (vs naive)") for r in backtest_series({"market": m}, fc, holdout=3)]
            fc_info["backtests"] += bt
            use = fc if (bt and bt[0]["rel_wql"] < 1) else NaiveForecaster()
            mk = market_arpu_forecast(m, use, steps=4)
            fc_info["market"] = dict(history=m, source=use.name, **{k: v for k, v in mk.items() if k != "forecast"})
            cfg.market_arpu = mk["median"]
        if cohorts:
            fc_info["backtests"] += [dict(r, task="Retention (vs sBG)") for r in backtest_retention(cohorts, fc, holdout=2)]

    draws = build_draws(cfg, fitted, arpu_paths)
    plans = key_plans(draws, cfg)
    headline = build_report(cfg, draws, plans, a.out, cohorts, fitted, fc_info)
    if fc_info:
        headline["forecaster"] = fc_info["forecaster"]
        headline["market_arpu_used"] = cfg.market_arpu
        headline["backtests"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                                 for r in fc_info["backtests"]]
    Path(a.out, "summary.json").write_text(json.dumps(headline, indent=2, default=float))
    print(json.dumps(headline, indent=2, default=float))
    return headline


if __name__ == "__main__":
    main()
