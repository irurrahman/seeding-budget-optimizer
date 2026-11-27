# Seeding Budget Optimizer

**How much free product should you give away, through which channels, and what must those users earn afterwards to pay it back?**

This repository is a small Python package and an agent skill (Claude `SKILL.md`) for sizing the "burning budget" of a **product-seeding program**: free prepaid SIM cards, free samples, free trials. The default scenario is free prepaid SIMs in Indonesia (IDR 29,900 per SIM: 10,000 blank SIM + 19,900 starter quota of 3GB).

It answers three questions:

1. **Break-even ARPU:** what a paying user must spend per month to recover the cost of each free unit, given activation and a realistic retention curve.
2. **Optimal volume and channel mix:** how many units to place in each channel, under diminishing returns and a cost-conscious hurdle (default: fund only while the next unit returns ≥ 1.5× its cost).
3. **Confidence:** how likely each plan is to lose money, and what a risk-averse plan looks like.

It also forecasts the inputs that move over time (paying ARPU by tenure, and market ARPU) with Chronos, and backtests every forecaster before using it.

![Where the optimum is](examples/page4.png)

## How it works

| Step | Model | Module |
|---|---|---|
| Retention | **Shifted Beta-Geometric (sBG)**: each user churns with probability θ per month, and θ varies across users as Beta(α, β) (Fader & Hardie, 2007). Calibrate from two anchor points (e.g. ≤70% paying in M1, ≤30% in M12) or fit by maximum likelihood to cohort data. | `retention.py` |
| Unit economics | Value of the first unit = margin × (activation × ARPU × Σ S(t) + upfront purchase). Break-even and payback ARPU grids. | `economics.py` |
| Diminishing returns | **Logistic** or **Michaelis-Menten saturation** per channel. Later units reach lower-intent users, saturated areas and weaker promoters. | `saturation.py` |
| Allocation | **SLSQP** maximises expected net value or **CVaR** (the average of the worst outcomes) across Monte-Carlo draws of every uncertain input, with a total-units budget and per-channel caps. | `optimizer.py` |
| Forecasting | **Chronos** pretrained time-series models (Amazon Science) forecast paying-ARPU paths by month since activation, and the market-ARPU line, as quantiles. The quantiles are turned into coherent Monte-Carlo sample paths. A dependency-free baseline runs when Chronos is not installed. | `forecasting.py` |
| Validation | Chronos-style backtests: **WQL** and **MASE** on held-out months, relative to a reference (naive for ARPU, sBG for retention). A forecaster is used only where it beats the reference on your data. | `backtest.py` |
| Response fitting | `fit_saturation` turns (units, value) pairs, from history or from Chronos-2 covariate scenarios, into a channel's saturation curve. | `saturation.py` |
| Report | A matplotlib PDF (5 pages, or 6 when forecasting is on): abstract, retention, forecast inputs & backtests, optimum, risk & sensitivity, further analysis. Also `summary.json`. | `report.py` |
| Bayesian option | Adapter that fits PyMC-Marketing's `ShiftedBetaGeoModel` on customer-level data and feeds its posterior into the optimizer. | `pymc_adapter.py` |

## Quick start

```bash
pip install -e .                       # numpy, scipy, pandas, matplotlib
python -m seeding_optimizer --out out  # default Indonesia free-SIM config
```

Fit retention to your own cohorts and override settings from the command line:

```bash
python -m seeding_optimizer --cohorts data/sample_cohorts.csv --out out
python -m seeding_optimizer --set margin=0.45 hurdle=1.3 n_draws=800 --out out
```

`--cohorts` accepts either layout:

- `channel,month,alive` (aggregated counts, month 0 = activated users), or
- `customer_id,recency,T,cohort` (PyMC-Marketing's sBG format, with cohort = channel name).

Channel names must match the `tiers` in the config.

Every assumption lives in `configs/indonesia_free_sim.json`: unit cost components, margin, hurdle, horizon, renewal ceilings, market ARPU, and per channel the activation, M1/M12 renewal, ARPU, upfront purchase, extra cost, half-saturation volume, capacity and saturation shape. Copy the file to model a new market or product.

### Forecast the time-varying inputs (Chronos)

```bash
pip install -e ".[forecast]"     # adds chronos-forecasting (PyTorch)
python -m seeding_optimizer \
  --cohorts data/sample_cohorts.csv \
  --arpu-history data/sample_arpu.csv \
  --market-history data/sample_market_arpu.csv \
  --forecaster chronos --chronos-model amazon/chronos-2 --out out
```

- `--arpu-history` is a CSV with `channel,month,arpu`: paying ARPU by month since activation for the latest comparable cohort. The observed months are reused, with a cohort-level shift per draw, and the rest of the horizon is forecast. This replaces the flat ARPU with ±18% noise.
- `--market-history` is a CSV with `period,arpu` (e.g. quarterly operator ARPU). Its forecast median becomes the market-ARPU line.
- `--forecaster auto` (the default) uses Chronos when it is installed and the NumPy baseline otherwise. Use `amazon/chronos-bolt-small` for fast CPU runs.
- With Chronos-2 and several channels, `cross_learning` is on, so short channel histories borrow strength from each other.
- `ChronosForecaster.forecast_with_covariates` runs Chronos-2 with planned units as a known future covariate. Feed the scenario results to `fit_saturation` to estimate a channel's response curve from data, not assumption.

The Chronos path was not run in this repository's CI, which has no PyTorch. A stub test covers its DataFrame plumbing against the `predict_df` contract.

For full Bayesian retention:

```bash
pip install "seeding-optimizer[bayes]"   # adds pymc-marketing
```

```python
from seeding_optimizer.pymc_adapter import fit_with_pymc_marketing
fitted = fit_with_pymc_marketing(customers_df, method="map")   # or "mcmc"
```

The adapter is experimental: it is written against PyMC-Marketing's documented API but not covered by this repo's tests.

## Example output

These results come from the example run in `examples/`. It uses the *synthetic* sample cohorts, ARPU histories and market ARPU in `data/`, with the baseline forecaster:

| Metric | Value |
|---|---|
| Break-even paying ARPU (12 months, 100% activation, 70%→30% sBG) | IDR 11.9k / month |
| ARPU for a 6-month payback | IDR 19.6k / month |
| Cost-conscious optimum (1.5× hurdle) | ~63k SIMs (A 27k · C-gated 36k), ROI ≈ +94% |
| Profit-max ceiling | ~178k SIMs, E[net] ≈ IDR 2.6B |
| Risk-averse (CVaR 90%) plan | ~23k SIMs, mostly assisted & referral |
| Market-ARPU line (forecast) | IDR 43.6k |

The ARPU backtests beat the naive reference (relative WQL 0.34–0.89). For retention, the structural sBG beats a generic forecaster by a wide margin, so the optimizer keeps sBG.

Without cohort data, the hurdle plan is ~88k SIMs: A 28k · B 24k · C-gated 36k. Ungated mass handouts are never funded, because each unit is worth less than it costs.

All tier values are planning assumptions. Replace them with your own pilot and cohort data before you commit a budget.

## Repository layout

```
seeding_optimizer/   package (config, retention, saturation, economics, optimizer, report, CLI)
configs/             scenario files (JSON)
data/                synthetic samples: cohorts, ARPU by tenure, market ARPU
examples/            report produced by the sample run (PDF, PNG pages, summary.json)
tests/               pytest suite (formulas, fitting, saturation inverse, optimizer constraints)
SKILL.md             agent skill: how an AI assistant runs and adjusts this analysis end to end
```

Run the tests with `pip install -e ".[test]" && pytest`.

## Use as an agent skill

`SKILL.md` describes the full workflow for an AI assistant: confirm parameters, refresh market context (operator ARPU, SIM-registration rules), run the model, review the report pages, write the analysis doc and the conversion playbook. Copy the repository into your skills directory (for example `~/.claude/skills/seeding-budget-optimizer/`), then ask, for example, *"run the seeding optimizer with cost 35k and renewal 60→25"*.

## Tribute

This project stands on the shoulders of **[PyMC-Marketing](https://github.com/pymc-labs/pymc-marketing)** by **[PyMC Labs](https://www.pymc-labs.com/)** and its community of contributors. PyMC-Marketing is an open-source Bayesian marketing toolbox (Apache-2.0) for media mix modeling, customer lifetime value, customer choice and more.

Its design shaped this repository's three core ideas:

- the **shifted Beta-Geometric retention model** (`pymc_marketing.clv.ShiftedBetaGeoModel`), which turns a renewal curve into a principled, heterogeneity-aware forecast;
- the **saturation functions** of its MMM components (`LogisticSaturation`, `MichaelisMentenSaturation`), used here as channel response curves;
- its **budget optimizer** and **risk-aware utilities** (SLSQP under a budget constraint; expected value, VaR, CVaR), used here to choose how many free units each channel gets.

Thank you to the PyMC Labs team for making rigorous marketing science open, well documented and free to build on. If this project helps you, please star and cite PyMC-Marketing (JOSS, DOI [10.21105/joss.10805](https://doi.org/10.21105/joss.10805)) and consider contributing upstream.

This repository re-implements those ideas with NumPy/SciPy so they run without PyMC. It does not copy PyMC-Marketing code, and it is not affiliated with or endorsed by PyMC Labs.

### Chronos

The forecasting layer is built around **[Chronos](https://github.com/amazon-science/chronos-forecasting)** by **Amazon Science** (Apache-2.0): pretrained time-series foundation models that turn a few months of history into calibrated probabilistic forecasts, zero-shot.

Three ideas from that project shaped this one:

- **Quantile forecasts as the interface:** forecasts flow into the Monte-Carlo draws as distributions, not point estimates.
- **Chronos-2's cross-learning and covariates:** sales channels with short histories learn from each other, and planned seeding volume can be passed as a known future covariate.
- **Its evaluation discipline:** WQL and MASE, reported relative to a simple baseline, decide whether a forecaster earns its place.

Thank you to the Chronos authors (Ansari et al.) for releasing the models, code and benchmarks openly. Please cite their papers if the forecasting layer helps you.

Chronos is an optional dependency, called through its public `predict_df` API. No Chronos code is included here, and this project is not affiliated with or endorsed by Amazon.

### References

- Fader, P. S., & Hardie, B. G. S. (2007). *How to project customer retention.* Journal of Interactive Marketing, 21(1), 76–90.
- Fader, P. S., & Hardie, B. G. S. (2010). *Customer-base valuation in a contractual setting: the perils of ignoring heterogeneity.* Marketing Science, 29(1), 85–93.
- PyMC-Marketing documentation: <https://www.pymc-marketing.io>
- Ansari, A. F., et al. (2024). *Chronos: Learning the Language of Time Series.* Transactions on Machine Learning Research.
- Ansari, A. F., et al. (2025). *Chronos-2: From Univariate to Universal Forecasting.* arXiv:2510.15821.
