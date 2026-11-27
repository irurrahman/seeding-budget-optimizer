---
name: seeding-budget-optimizer
description: Model free-product seeding (e.g., free SIM cards) economics: break-even ARPU, optimal giveaway volume and channel mix, conversion playbook, and a matplotlib report. Use when sizing a seeding/burning budget.
---

# Seeding Budget Optimizer

Answers three questions for any free-product seeding program (default: prepaid free SIM in Indonesia):
1. What ARPU / renewal must the seeded cohort generate to close the cost gap?
2. How many free units to give away, through which channel mix, for the best return at a cost-conscious hurdle, and how risky is that plan?
3. How to turn freebie users into ideal customers (active + consistently paying)?

Deliverables: the 5-page PDF report + `summary.json` from the `seeding_optimizer` package in this repo, plus an analysis doc (model + conversion playbook).

The methods are adapted from PyMC-Marketing (PyMC Labs): shifted Beta-Geometric retention, logistic / Michaelis-Menten saturation, and SLSQP budget allocation with expected-value or CVaR utility. They are re-implemented with NumPy/SciPy. Time-varying inputs are forecast with Chronos (Amazon Science), and each forecaster is backtested against a reference before use.

## Step 0 — Parameters
All inputs live in a JSON config (`configs/indonesia_free_sim.json`). Copy it for a new scenario and edit:
- `cost_components` (sum = unit cost), `margin`, `hurdle`, `horizon_months`, `payback_target_months`, `monthly_discount_rate`
- `renewal_ceiling_m1` / `renewal_ceiling_m12` (the user's guard-rails, e.g. ≤70% → ≤30%), `market_arpu`
- `tiers[]`: one entry per channel, with `activation`, `renewal_m1`, `renewal_m12`, `arpu`, `upfront`, `extra_cost`, `half_saturation`, `max_units`, `saturation` (`logistic` | `michaelis_menten`)
- `n_draws`, `risk_level` (CVaR), `seed`

Apply anything the user changes ("cost is now 35k", "renewal 60→25", "add an e-commerce channel", "Thailand instead"). Ask only if the market or unit cost is unknown; otherwise state the assumptions and continue. One-off top-level overrides can use `--set key=value`.

## Step 1 — Refresh market context (web search, every run)
- Current blended/prepaid ARPU of the market's main operators (Indonesia: Telkomsel, Indosat, XLSMART; quarterly results). Set `market_arpu`.
- Operator EBITDA margin, as a sanity check on `margin`.
- SIM registration rules (Indonesia: biometric face registration for new prepaid SIMs from 1 Jul 2026, and starter packs sold inactive). These decide whether activation at the handout is possible and required.

Cite sources in the doc.

## Step 2 — Fit retention from data, if available
If the user has cohort data, use `--cohorts file.csv`:
- `channel,month,alive` (aggregated), or
- `customer_id,recency,T,cohort` (PyMC-Marketing sBG format; cohort = tier name).

Each channel gets an MLE sBG fit with Laplace uncertainty, which replaces its anchor guesses. For full Bayesian posteriors (needs `pip install pymc-marketing`), use `seeding_optimizer.pymc_adapter.fit_with_pymc_marketing` and pass its output as `fitted` to `build_draws`.

## Step 2b — Forecast the time-varying inputs (optional, recommended)
If the user has these histories, forecast them instead of assuming flat values:
- **Paying ARPU by month since activation** per channel (`--arpu-history`, CSV `channel,month,arpu`). The forecast replaces the flat ARPU with ±18% noise.
- **Market ARPU** (`--market-history`, CSV `period,arpu`). The forecast median becomes `market_arpu`.

`--forecaster auto` uses Chronos (`pip install chronos-forecasting`, default model `amazon/chronos-2`; `amazon/chronos-bolt-small` for CPU) when it is installed, otherwise a NumPy baseline. Each forecaster is backtested (WQL/MASE on held-out months, relative to naive) and used only for series where it wins. Retention stays sBG unless the backtest shows otherwise; report the retention backtest either way.

To estimate a channel's response curve from data, run Chronos-2 with planned units as a known future covariate (`ChronosForecaster.forecast_with_covariates`) or use historical (units, value) pairs. Then call `saturation.fit_saturation` and put the fitted `half_saturation` into the config.

## Step 3 — Run
```bash
pip install -e .
python -m seeding_optimizer --config <config.json> --out out [--cohorts data.csv] [--arpu-history arpu.csv] [--market-history market.csv] [--forecaster auto|chronos|baseline] [--set margin=0.45 hurdle=1.3]
```
Outputs: `out/seeding_report.pdf`, `out/page1..N.png` (6 pages with forecasting), `out/summary.json` (including backtests). The summary contains: break-even ARPU, payback ARPU, hurdle plan units/spend/ROI/P(loss)/split, ceiling units/E[net], CVaR plan units.

View every page PNG and check for overlapping labels before delivering. If labels collide, adjust offsets in `seeding_optimizer/report.py`. Send the PDF to the user.

Report pages:
1. Abstract with KPI tiles
2. sBG survival per channel with 90% bands, plus observed vs fitted cohorts
3. Response curve per channel with funding points, and the quantity vs net frontier (optimized vs even split vs mass-only, with hurdle, ceiling and CVaR plans marked)
4. Outcome distribution per plan with CVaR, and a heatmap of required ARPU by activation × M1 renewal
5. Further analysis (data → method → enhanced output) and the acknowledgement

## Step 4 — Analysis doc
Create (or update, if one exists from a previous run) "<Market> Free <Product> Seeding Model" with these sections:
- Inputs & assumptions
- Break-even ARPU tables
- Optimal mix: tier table, hurdle / ceiling / CVaR plans, mix rules
- Turning freebie users into ideal customers. Define the ideal customer as ≥1 GB/30 days and a paid renewal in ≥3 of the first 4 months. Cover Day 0, Day 1–30, Month 2–3, Month 4–12, incentives & governance, and the KPI dashboard.
- Pilot to validate
- Sources and caveat

Playbook defaults:
- Activate at the handout (biometric where required).
- Split the starter quota 1+1+1, with the last part unlocked by the first paid renewal.
- Send the first-renewal offer before the starter quota expires.
- 3-month streak bonus, e-wallet auto-renew, upsell ladder.
- Churn-save offers; aim to be the primary SIM.
- Member-get-member paid on the 2nd renewal.
- Promoter commission paid at M1/M3 renewal, never per card handed out.
- Per-ID limits.

The doc's numbers must come from `summary.json`.

## Step 5 — Close
Reply briefly with:
- break-even and payback ARPU
- hurdle-plan units, split and ROI vs the ceiling and the CVaR plan
- the probability of loss
- which assumptions to replace with real data

Point to the deliverables. Don't recap the steps.

## Adjusting later
When the user changes a parameter, edit the config (or use `--set`), rerun, and report what moved, as old → new, using the previous `summary.json`.
