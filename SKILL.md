---
name: seeding-budget-optimizer
description: Model free-product seeding (e.g., free SIM cards) economics: break-even ARPU, optimal giveaway volume and channel mix, conversion playbook, and a matplotlib report. Use when sizing a seeding/burning budget.
---

# Seeding Budget Optimizer

Answers three questions for any free-product seeding program (default: prepaid free SIM in Indonesia):
1. What ARPU / renewal must the seeded cohort generate to close the cost gap?
2. How many free units to give away, and through which channel mix, for the best return at a cost-conscious hurdle?
3. How to turn freebie users into ideal customers (active + consistently paying)?

Deliverables: an analysis doc (model + playbook) and a 4-page matplotlib PDF (abstract, optimum scatters, sensitivity, further analysis) plus the generating script (`scripts/seeding_report.py`).

## Step 0 — Collect / confirm parameters
Start from the defaults below. Apply anything the user changes ("cost is now 35k", "renewal 60→25", "add an e-commerce channel", "Thailand instead"). Ask only if the market or the cost per unit is unknown; otherwise state the assumptions you used and continue.

```python
PARAMS = dict(
    market="Indonesia", currency="IDR",
    cost_per_unit=29_900,                # e.g. 10,000 blank SIM + 19,900 starter quota 3GB
    cost_components={"blank SIM": 10_000, "starter quota 3GB": 19_900},
    renewal_m1=0.70, renewal_m12=0.30,   # ceiling curve, geometric decay M1->M12
    margin=0.50,                         # contribution margin on renewal revenue
    hurdle=1.5,                          # fund while 12-mo contribution/unit >= hurdle x cost
    payback_target_months=6,
    horizon_months=12,
    budget_units=100_000,
    tiers={  # a=activation, r1/r12=renewal, arpu=paying ARPU, cap=efficient capacity,
             # decay=quality loss vs volume, up=upfront purchase at handout
      "A Assisted & referral":  dict(a=.95, r1=.70, r12=.30, arpu=40_000, cap=25_000, decay=.50, up=0),
      "B Community / event":    dict(a=.80, r1=.55, r12=.22, arpu=33_000, cap=40_000, decay=.45, up=0),
      "C Mass street, gated":   dict(a=1.0, r1=.50, r12=.18, arpu=27_000, cap=60_000, decay=.40, up=10_000),
      "C Mass street, ungated": dict(a=.45, r1=.40, r12=.12, arpu=27_000, cap=60_000, decay=.40, up=0),
    },
)
```
These values map to the constants at the top of `scripts/seeding_report.py` (`C`, `MARGIN`, `HURDLE`, `TIERS`). Edit them there to rerun.

If the user supplies real cohort data (CSV/XLSX of activations and purchases), fit the tier values from it rather than using the defaults: activation, the M1..M12 renewal curve (empirical survival), and paying ARPU per channel.

## Step 1 — Refresh market context (web search, every run)
- Current blended/prepaid ARPU of the market's main operators (Indonesia: Telkomsel, Indosat, XLSMART; quarterly results on bisnis.com, kontan, the companies' IR pages). This sets the realism line on the charts.
- Operator EBITDA margin, as a sanity check on `margin`.
- SIM registration rules (Indonesia: Permenkomdigi 7/2026 requires biometric face registration for new prepaid SIMs from 1 Jul 2026, and starter packs must be sold inactive). These rules decide whether activation at the handout is possible and required.
- Optional: cross-industry seeding benchmarks (giffgaff paid-per-activation affiliates, Public Mobile ≥65% of free SIMs never activated, prepaid churn 3–6.5%/month, SaaS opt-in vs opt-out trials).

Cite sources in the doc.

## Step 2 — Core model (run in Python)
```python
import numpy as np
M = np.arange(1, 13)
def curve(r1, r12): return r1 * (r12 / r1) ** ((M - 1) / 11)
def req_arpu(a, r1, r12, months=12, margin=.5, cost=29_900):
    return cost / (a * curve(r1, r12)[:months].sum() * margin)
def contrib_per_unit(t, q=None, margin=.5):
    d = t["decay"]
    f = 1 if q is None else max(.15, 1.15 - d * q / t["cap"])   # renewal quality falls with volume
    g = 1 if q is None else max(.60, 1.05 - .15 * q / t["cap"])  # ARPU softens
    a = min(1, t["a"] * (1 if q is None else max(.4, 1.05 - .15 * q / t["cap"])))
    return (a * curve(t["r1"] * f, t["r12"] * f).sum() * t["arpu"] * g + t["up"]) * margin
```
Compute and keep:
- **Table A:** 12-month break-even ARPU, shown as revenue-only and at the margin, on a grid of renewal curves {70→30, 60→25, 50→20, 40→12} × activation {100, 80, 60, 45}%.
- **Table B:** ARPU needed for payback within `payback_target_months` on the same grid.
- **Tier table:** for each tier, 12-month contribution per unit, ROI, payback month and cost per paying user at M3.
- **Greedy volume optimizer:** add units in 2.5k tranches to whichever tier has the highest marginal `contrib_per_unit(t, q)`. Record the cumulative net (contribution − cost). The **cost-conscious optimum** is the volume where the marginal contribution drops below hurdle × cost. The **profit-max ceiling** is the peak of cumulative net. Report the tier split at both points.
- **Comparators:** an even split across A/B/C-ungated, and all-mass-ungated.
- **Monte Carlo:** about 220 scenarios per tier, with activation sd 0.08, r1 sd 0.07 (clipped to the user's ceilings) and ARPU sd 18%. Report the share of scenarios per tier that clear the hurdle.

## Step 3 — Matplotlib report
Use `scripts/seeding_report.py` as the base (load a data-viz skill first if one is available). A4 landscape PdfPages, Inter font, surface #fcfcfb. Scatter charts carry at most 3 categorical hues (#2a78d6, #eb6834, #1baf7a); the gated/ungated distinction is shown by marker shape (o vs X). Label points directly rather than relying on color alone. No dual axes. Also export each page as a PNG, then view every page and fix any overlapping labels before delivering.
1. **Abstract:** 4 KPI tiles (break-even ARPU, payback ARPU, optimum volume with spend and ROI, ceiling volume with net). Then sections: "What we asked", "What we found", "What to do", "Conversion levers".
2. **Optimum:** (left) scatter of effective paying months per unit handed out (activation × Σ renewal) vs paying ARPU, with the break-even hyperbola, the hurdle hyperbola, a market-ARPU line and per-tier hurdle-clear % labels. (right) scatter of units distributed vs 12-month net contribution for the optimized, even-split and mass-only strategies, with the optimum and the ceiling circled.
3. **Sensitivity:** (left) heatmap of the ARPU needed for payback, activation × M1 renewal, using a sequential blue ramp, with contours at the target ARPU and the market ARPU. (right) marginal contribution of the next unit vs units already placed, per tier, with lines at cost and at the hurdle.
4. **Further analysis:** a table of dataset → fields → method → enhanced output:
   - cohort renewal log → survival analysis
   - payload/usage → segmentation + propensity
   - geo/network → geo-ROI
   - holdout areas → diff-in-diff incrementality
   - offer/price tests → uplift modelling
   - promoter/fraud → anomaly detection
   - cost ledger → real margin

   End with the end-state response-curve budget optimizer.

Save the script next to the PDF so the user can rerun it with new parameters, and send both files to the user.

## Step 4 — Analysis doc
Create (or update, if one exists from a previous run) a doc titled "<Market> Free <Product> Seeding Model" with these sections:
- Inputs & assumptions
- Break-even ARPU (Tables A/B + how to read them)
- Optimal mix (tier table, allocation-plan comparison, mix rules incl. the hurdle)
- Turning freebie users into ideal customers. Define the ideal customer as ≥1 GB/30 days and a paid renewal in ≥3 of the first 4 months. Cover Day 0, Day 1–30, Month 2–3, Month 4–12, incentives & governance, and the KPI dashboard.
- Pilot to validate
- Sources and caveat

Playbook defaults to adapt per market:
- Activate at the handout (biometric where required).
- Split the starter quota 1+1+1, with the last part unlocked by the first paid renewal.
- Send the first-renewal offer before the starter quota expires.
- 3-month streak bonus, e-wallet auto-renew, upsell ladder.
- Churn-save offers; aim to be the primary SIM.
- Member-get-member paid on the 2nd renewal.
- Promoter commission paid at M1/M3 renewal, never per card handed out.
- Per-ID limits.

Make sure the doc's numbers match the PDF model. If they diverge, say which model each table comes from.

## Step 5 — Close
Reply briefly with the headline numbers: break-even and payback ARPU, optimum volume and split, ROI vs the comparators. Point to the deliverables. List the assumptions the user should replace with real data. Don't recap the steps.

## Adjusting later
When the user changes a parameter, rerun only what it affects (the model, the PDF and the doc numbers) and report what moved, as old → new.
