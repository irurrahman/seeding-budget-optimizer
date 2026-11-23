# Seeding Budget Optimizer

An agent skill (for Claude, in `SKILL.md` format) for sizing the "burning budget" of a free-product seeding program. The default case is free prepaid SIM cards in Indonesia.

It answers three questions:

1. **Break-even ARPU:** what a seeded cohort must spend per month to recover the cost of each free unit, given activation and a decaying renewal curve.
2. **Optimal mix:** how many free units to give away, and through which channels, using a ranked volume optimizer with diminishing returns and a cost-conscious hurdle (default: 1.5× unit cost).
3. **Conversion playbook:** how to turn freebie users into active, consistently paying customers.

![Optimum charts](examples/page2.png)

## Repository layout

| Path | What it is |
|---|---|
| `SKILL.md` | The skill: parameters, research steps, model, report spec, playbook |
| `scripts/seeding_report.py` | Standalone matplotlib report generator (4-page PDF + PNGs) |
| `examples/` | Sample output for the default Indonesia free-SIM case |

## Run the report yourself

```bash
pip install numpy matplotlib
python scripts/seeding_report.py      # writes seeding_report.pdf and page1-4.png next to the script
```

To change the assumptions, edit the constants at the top of the script: `C` (cost per unit), `MARGIN`, `HURDLE`, and `TIERS` (activation, renewal M1→M12, paying ARPU, capacity, decay, upfront purchase). The charts use the Inter font if it is installed; otherwise matplotlib falls back to its default font.

## Default assumptions (replace with your data)

- Cost per free SIM: IDR 29,900 (blank SIM 10,000 + starter quota 3GB 19,900)
- Renewal: ≤70% in month 1, decaying geometrically to ≤30% by month 12
- Contribution margin on renewal revenue: 50%
- Channel tiers: A assisted & referral, B community/event, C mass street (gated vs ungated)

Default-case results: a paying user needs about IDR 10.5k/month to break even in 12 months, and about IDR 17.1k to pay back in 6 months. The cost-conscious optimum is about 98k SIMs (ROI about +121%), and the ceiling is about 155k SIMs.

The tier values are planning assumptions, not measured data. Validate them with a pilot (see `SKILL.md`, Step 4).

## Use as a Claude skill

Copy this folder into your skills directory (for example `~/.claude/skills/seeding-budget-optimizer/`), or upload it as a skill in Claude. Then ask, for example, "run the seeding optimizer with cost 35k and renewal 60→25".
