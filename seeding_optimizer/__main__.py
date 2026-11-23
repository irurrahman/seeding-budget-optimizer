"""Command line: ``python -m seeding_optimizer --config configs/indonesia_free_sim.json --out out``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cohorts import load_cohorts
from .config import load_config
from .optimizer import build_draws, key_plans
from .report import build_report
from .retention import fit_sbg


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Seeding budget optimizer")
    p.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "indonesia_free_sim.json"))
    p.add_argument("--out", default="out")
    p.add_argument("--cohorts", help="CSV of cohort data to fit sBG retention per channel")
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

    draws = build_draws(cfg, fitted)
    plans = key_plans(draws, cfg)
    headline = build_report(cfg, draws, plans, a.out, cohorts, fitted)
    Path(a.out, "summary.json").write_text(json.dumps(headline, indent=2, default=float))
    print(json.dumps(headline, indent=2, default=float))
    return headline


if __name__ == "__main__":
    main()
