"""Five-page matplotlib report (A4 landscape PDF + one PNG per page)."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .config import Config
from .economics import arpu_grid, required_arpu, tier_economics
from .optimizer import Draws, Plan, allocate, cvar, frontier, net_by_draw
from .retention import SBG
from .saturation import total_value

SURF, INK, INK2, MUTED, GRID, TILE = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#f3f2ef"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # validated categorical slots (all-pairs CVD)
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
W, H = 11.69, 8.27

kfmt = FuncFormatter(lambda v, _: f"{v/1000:,.0f}k")
bfmt = FuncFormatter(lambda v, _: f"{v/1e9:,.1f}B")


def _style():
    mpl.rcParams.update({
        "font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "text.color": INK,
        "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 11,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def _tier_style(name: str):
    """Tier identity: hue by channel family, line/marker style for ungated variants."""
    fam = name.strip()[0].upper()
    col = {"A": BLUE, "B": ORANGE}.get(fam, AQUA)
    ungated = "ungated" in name.lower()
    return col, ("--" if ungated else "-"), ("X" if ungated else "o")


def _short(name: str) -> str:
    n = name.lower()
    tag = "-ungated" if "ungated" in n else ("-gated" if "gated" in n else "")
    return name.strip()[0].upper() + tag


def _dodge(ys, gap):
    """Spread label y-positions so neighbours are at least ``gap`` apart (keeps order)."""
    order = np.argsort(ys); out = np.array(ys, float)
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def _header(fig, title, sub, n, total, cfg):
    fig.text(.05, .94, title, fontsize=17, weight="bold")
    fig.text(.05, .905, sub, fontsize=9.5, color=INK2)
    fig.text(.95, .03, f"Seeding Optimizer · {cfg.market} free {cfg.product} · page {n}/{total}",
             ha="right", fontsize=7.5, color=MUTED)
    fig.text(.05, .03, "Model inputs are planning assumptions unless fitted from cohort data.",
             fontsize=7.5, color=MUTED)


def build_report(cfg: Config, d: Draws, plans: dict[str, Plan], out_dir: str | Path,
                 cohorts: dict[str, np.ndarray] | None = None,
                 fitted: dict[str, tuple[SBG, np.ndarray]] | None = None,
                 forecast_info: dict | None = None) -> dict:
    """Render the report; returns the headline numbers used in it."""
    _style()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    C, cur = cfg.unit_cost, cfg.currency
    names = [t.name for t in cfg.tiers]
    econ = [tier_economics(cfg, t) for t in cfg.tiers]
    be12 = required_arpu(cfg, 1.0, cfg.renewal_ceiling_m1, cfg.renewal_ceiling_m12)
    be6 = required_arpu(cfg, 1.0, cfg.renewal_ceiling_m1, cfg.renewal_ceiling_m12, cfg.payback_target_months)
    hp, cp, rp = plans["hurdle"], plans["ceiling"], plans["hurdle_cvar"]
    spend_h = (d.cost * hp.plan).sum()
    roi_h = hp.nets.mean() / spend_h if spend_h else 0
    budgets = np.linspace(0, cfg.max_total_units, 16)
    F = frontier(d, cfg, budgets)

    # naive comparators on the same draws
    def fixed(weights):
        return np.array([net_by_draw(b * weights, d).mean() for b in budgets])
    k = len(names)
    even_w = np.array([1 / k] * k)
    ung = [i for i, n in enumerate(names) if "ungated" in n.lower()]
    mass_w = np.zeros(k); mass_w[ung[0] if ung else -1] = 1
    even_n, mass_n = fixed(even_w), fixed(mass_w)

    split = " · ".join(f"{_short(n)} {x/1000:,.0f}k" for n, x in zip(names, hp.plan))
    headline = dict(break_even_arpu=be12, payback_arpu=be6, hurdle_units=hp.units, hurdle_spend=spend_h,
                    hurdle_roi=roi_h, hurdle_p_loss=float((hp.nets < 0).mean()),
                    ceiling_units=cp.units, ceiling_net=float(cp.nets.mean()),
                    cvar_units=rp.units, split=dict(zip(names, hp.plan.round().tolist())))
    pages = []
    total = 6 if forecast_info else 5
    pn = iter(range(1, total + 1))

    # ---------------- page 1 abstract
    fig = plt.figure(figsize=(W, H)); pages.append(fig)
    _header(fig, f"Free-{cfg.product} seeding: how much to give away, and what it must earn",
            f"Abstract · cost per unit {cur} {C:,.0f} (" + " + ".join(f"{k} {v:,.0f}" for k, v in cfg.cost_components.items())
            + f") · renewal ≤{cfg.renewal_ceiling_m1:.0%} in M1 → ≤{cfg.renewal_ceiling_m12:.0%} by M{cfg.horizon_months} (sBG)",
            next(pn), total, cfg)
    tiles = [
        (f"{cur} {be12/1000:,.1f}k", f"Break-even paying ARPU / month\n{cfg.horizon_months} mo · 100% activation · ceiling curve"),
        (f"{cur} {be6/1000:,.1f}k", f"Paying ARPU for {cfg.payback_target_months}-month payback\nsame curve · cost-conscious target"),
        (f"{hp.units/1000:,.0f}k units", f"Cost-conscious optimum ({cfg.hurdle:g}× hurdle)\nspend {cur} {spend_h/1e9:,.2f}B · ROI {roi_h:+.0%}"),
        (f"{cp.units/1000:,.0f}k units", f"Profit-max ceiling\nE[net] {cur} {cp.nets.mean()/1e9:,.2f}B · stop beyond this"),
    ]
    for i, (big, small) in enumerate(tiles):
        ax = fig.add_axes([.05 + i * .228, .64, .205, .2]); ax.axis("off")
        ax.add_patch(mpl.patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06",
                                                transform=ax.transAxes, fc=TILE, ec="none"))
        ax.text(.07, .62, big, fontsize=19, weight="bold", transform=ax.transAxes)
        ax.text(.07, .16, small, fontsize=8, color=INK2, transform=ax.transAxes, linespacing=1.45)
    jw = int(np.argmin(d.v0.mean(axis=0)))
    worst_name, worst_v0, worst_cost = names[jw], float(d.v0[:, jw].mean()), float(d.cost[jw])
    text = [
        ("Question", f"What must a free-{cfg.product} cohort earn to recover {cur} {C:,.0f} per unit, how many units to give "
                     "away through which channels, and how confident can we be?"),
        ("Method", "Retention per channel follows a shifted Beta-Geometric (sBG) curve (Fader & Hardie, the model behind "
                   "PyMC-Marketing's ShiftedBetaGeoModel). Each channel's diminishing returns follow a logistic saturation "
                   f"curve. An SLSQP optimizer allocates units across channels over {cfg.n_draws} Monte-Carlo draws of every "
                   "uncertain input. Plans are scored on expected net and on CVaR (the average of the worst outcomes)."
                   + (f" Monthly ARPU paths and the market-ARPU line come from probabilistic forecasts ({forecast_info['forecaster']}), "
                      "and each forecaster is backtested against a simpler reference before use." if forecast_info else "")),
        ("Finding", f"At the renewal ceiling a paying user needs only ~{cur} {be12/1000:,.1f}k/month to break even. The weakest "
                    f"channel ({worst_name}) is worth just {cur} {worst_v0/1000:,.0f}k per unit, below "
                    f"its {cur} {worst_cost/1000:,.1f}k cost, so it is never funded. The {cfg.hurdle:g}× hurdle plan is "
                    f"{hp.units/1000:,.0f}k units ({split}) with a {headline['hurdle_p_loss']:.0%} chance of losing money. A "
                    f"risk-averse (CVaR) plan shrinks to {rp.units/1000:,.0f}k units, mostly the best channel."),
        ("Action", "Fund channels in rank order up to the hurdle plan, and pilot before scaling to the ceiling. Fit the sBG "
                   "curves to real cohorts (see `--cohorts`). Rerun monthly and cut any channel whose marginal value drops "
                   "below the hurdle."),
    ]
    y = .55
    for head, body in text:
        fig.text(.05, y, head, fontsize=10.5, weight="semibold", va="top")
        wrapped = textwrap.fill(body, 128)
        fig.text(.17, y, wrapped, fontsize=9.1, color=INK2, va="top", linespacing=1.5)
        y -= .028 + .025 * wrapped.count("\n") + .035

    # ---------------- page 2 retention
    fig = plt.figure(figsize=(W, H)); pages.append(fig)
    _header(fig, "Retention: who keeps paying (shifted Beta-Geometric)",
            "Left: share of activated users still paying each month, median and 90% band across draws.  "
            "Right: " + ("observed cohort vs fitted sBG." if cohorts else "per-period retention rate rises as heterogeneous churners leave."),
            next(pn), total, cfg)
    ax1 = fig.add_axes([.06, .13, .42, .68]); ax2 = fig.add_axes([.555, .13, .42, .68])
    t = np.arange(0, cfg.horizon_months + 1)
    ends = []
    for j, e in enumerate(econ):
        col, ls, mk = _tier_style(e.tier.name)
        S = np.array([[1.0, *m.survival(t[1:])] for m in d.sbg[j]])
        lo, med, hi = np.quantile(S, [.05, .5, .95], axis=0)
        ax1.fill_between(t, lo, hi, color=col, alpha=.12, lw=0)
        ax1.plot(t, med, color=col, lw=2, ls=ls)
        ends.append(med[-1])
    for j, (e, yy) in enumerate(zip(econ, _dodge(ends, .035))):
        pm = np.median([m.paying_months(cfg.horizon_months, cfg.monthly_discount_rate) for m in d.sbg[j]])
        ax1.text(t[-1] + .2, yy, f"{_short(e.tier.name)}  {pm:.1f} paid mo", fontsize=8, va="center")
    ax1.scatter([1, cfg.horizon_months], [cfg.renewal_ceiling_m1, cfg.renewal_ceiling_m12], s=70, facecolors="none",
                edgecolors=INK, lw=1.8, zorder=5)
    ax1.text(1.3, cfg.renewal_ceiling_m1 + .03, "ceiling anchors", fontsize=8)
    ax1.set_xlim(0, cfg.horizon_months + 3.2); ax1.set_ylim(0, 1.02)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax1.set_xlabel("Month since activation"); ax1.set_ylabel("Share of activated users still paying")
    ax1.set_title("Survival curve per channel")
    if cohorts:
        for name, counts in cohorts.items():
            col, ls, mk = _tier_style(name)
            obs = np.asarray(counts, float) / counts[0]
            tt = np.arange(len(obs))
            ax2.scatter(tt, obs, s=36, color=col, marker=mk, edgecolors=SURF, lw=.6, zorder=4)
            m = fitted[name][0]
            tf = np.arange(0, cfg.horizon_months + 1)
            ax2.plot(tf, [1, *m.survival(tf[1:])], color=col, lw=2, ls=ls)
            ax2.axvspan(len(obs) - 1, cfg.horizon_months, color=TILE, lw=0, zorder=0)
            ax2.text(tf[-1] + .2, m.survival(tf[-1]), f"{_short(name)}  α={m.alpha:.2f} β={m.beta:.2f}", fontsize=8, va="center")
        ax2.text(len(obs) - .8, .95, "projection →", fontsize=8, color=INK2)
        ax2.set_ylim(0, 1.02); ax2.set_xlim(0, cfg.horizon_months + 3.6)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax2.set_ylabel("Share still paying"); ax2.set_title("Cohort data: observed (dots) vs sBG fit (lines)")
    else:
        for e in econ:
            col, ls, _ = _tier_style(e.tier.name)
            tt = np.arange(1, cfg.horizon_months + 1)
            ax2.plot(tt, e.retention.retention_rate(tt), color=col, lw=2, ls=ls)
            ax2.text(tt[-1] + .2, e.retention.retention_rate(tt[-1]), _short(e.tier.name), fontsize=8, va="center")
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax2.set_ylabel("Retention rate r(t) = S(t) / S(t−1)"); ax2.set_title("Retention rate by month")
    ax2.set_xlabel("Month since activation")

    # ---------------- optional page: forecast inputs & validation
    if forecast_info:
        fig = plt.figure(figsize=(W, H)); pages.append(fig)
        _header(fig, "Forecast inputs and validation",
                f"Forecaster: {forecast_info['forecaster']} · left: paying ARPU by month since activation, observed (dots) and "
                "forecast paths (median, 10–90%) · right: backtests (< 1 = beats the reference).",
                next(pn), total, cfg)
        ax1 = fig.add_axes([.06, .13, .42, .68])
        hist, paths = forecast_info.get("arpu_history"), forecast_info.get("arpu_paths")
        if hist:
            ends = []
            for name in names:
                if name not in paths:
                    continue
                col, ls, mk = _tier_style(name)
                P = paths[name]; tt = np.arange(1, P.shape[1] + 1)
                lo, med, hi = np.quantile(P, [.1, .5, .9], axis=0)
                k_obs = len(hist[name])
                ax1.fill_between(tt[k_obs - 1:], lo[k_obs - 1:], hi[k_obs - 1:], color=col, alpha=.12, lw=0)
                ax1.plot(tt, med, color=col, lw=2, ls=ls)
                ax1.scatter(np.arange(1, k_obs + 1), hist[name], s=30, color=col, marker=mk, edgecolors=SURF, lw=.6, zorder=4)
                ends.append((name, med[-1]))
            for (name, _), yy in zip(ends, _dodge([e[1] for e in ends], 1300)):
                ax1.text(cfg.horizon_months + .25, yy, _short(name), fontsize=8, va="center")
            ax1.axvspan(max(len(v) for v in hist.values()), cfg.horizon_months, color=TILE, lw=0, zorder=0)
            ax1.set_xlim(.5, cfg.horizon_months + 2.2)
        if forecast_info.get("market"):
            mk_ = forecast_info["market"]
            ax1.axhline(mk_["median"], color=MUTED, lw=1, ls=":")
            ax1.text(.7, mk_["median"] + 500, f"Market ARPU forecast {mk_['median']/1000:,.1f}k "
                     f"(80% {mk_['p10']/1000:,.1f}–{mk_['p90']/1000:,.1f}k)", fontsize=7.8, color=MUTED)
        ax1.yaxis.set_major_formatter(kfmt)
        ax1.set_xlabel("Month since activation"); ax1.set_ylabel(f"Paying ARPU ({cur}/month)")
        ax1.set_title("ARPU paths used in the Monte-Carlo draws")
        # backtest table
        bt = forecast_info.get("backtests", [])
        x0, ytop = .55, .8
        fig.text(x0, ytop + .02, "Backtests (hold-out of the last months)", fontsize=11, weight="semibold")
        heads = ["Task", "Series", "rel. WQL", "rel. MASE", "Use"]
        cx = [x0, x0 + .11, x0 + .21, x0 + .28, x0 + .355]
        for x, h in zip(cx, heads):
            fig.text(x, ytop - .03, h, fontsize=8.5, weight="semibold", color=INK2)
        fig.add_artist(Line2D([x0, .95], [ytop - .04] * 2, color=INK2, lw=1))
        y = ytop - .075
        for r in bt:
            rel_m = r.get("rel_mase", r.get("mase_forecaster", np.nan) / max(r.get("mase_sbg", np.nan), 1e-12))
            better = r["rel_wql"] < 1
            ref = "sBG" if "sBG" in r["task"] else "naive"
            verdict = "forecaster" if better else ref
            for x, v in zip(cx, [r["task"].split(" (")[0], _short(r["series"]) if r["series"] != "market" else "market",
                                 f"{r['rel_wql']:.2f}", f"{rel_m:.2f}", verdict]):
                last = x == cx[-1]
                fig.text(x, y, v, fontsize=8.5, color=INK if last else INK2, weight="semibold" if last else "normal")
            y -= .035
        fig.text(x0, y - .02, textwrap.fill(
            "WQL scores the full forecast distribution and MASE the median, as in the Chronos benchmarks. Each is shown "
            "relative to a reference: last-value naive for ARPU, the structural sBG for retention. The model uses a forecaster "
            "only where it wins on your own data; elsewhere it keeps the reference. Retention always stays sBG in the optimizer. With short synthetic samples these numbers are "
            "illustrative; rerun with real cohorts.", 70), fontsize=8, color=INK2, va="top", linespacing=1.5)

    # ---------------- page 3 response curves & frontier
    fig = plt.figure(figsize=(W, H)); pages.append(fig)
    _header(fig, "Where the optimum is",
            "Left: 12-month net value per channel as volume grows (logistic saturation), with the funding point at the hurdle.  "
            "Right: optimal plans by total units, mean and 5–95% band.", next(pn), total, cfg)
    ax1 = fig.add_axes([.06, .13, .42, .68]); ax2 = fig.add_axes([.555, .13, .42, .68])
    for j, n in enumerate(names):
        col, ls, mk = _tier_style(n)
        xs = np.linspace(0, d.max_units[j], 120)
        net = np.array([(total_value(x, d.v0[:, j], d.lam[:, j], d.kinds[j]) - d.cost[j] * x).mean() for x in xs])
        ax1.plot(xs, net, color=col, lw=2, ls=ls)
        xh = hp.plan[j]
        if xh > 0:
            yh = (total_value(xh, d.v0[:, j], d.lam[:, j], d.kinds[j]) - d.cost[j] * xh).mean()
            ax1.scatter([xh], [yh], s=90, facecolors="none", edgecolors=INK, lw=1.8, zorder=5)
            ax1.annotate(f"{_short(n)}: fund {xh/1000:,.0f}k", (xh, yh), (10, 6 if j == 0 else -16),
                         textcoords="offset points", fontsize=8)
        ax1.text(xs[-1], net[-1], f" {_short(n)}", fontsize=8, va="center")
    ax1.axhline(0, color=INK2, lw=1)
    ax1.xaxis.set_major_formatter(kfmt); ax1.yaxis.set_major_formatter(bfmt)
    ax1.set_xlabel("Units placed in the channel"); ax1.set_ylabel(f"Expected 12-mo net contribution ({cur})")
    ax1.set_title("Response curve per channel")
    ax1.set_xlim(0, d.max_units.max() * 1.12)

    ax2.fill_between(F["units"], F["p05"], F["p95"], color=BLUE, alpha=.12, lw=0)
    ax2.scatter(F["units"], F["mean"], s=34, color=BLUE, edgecolors=SURF, lw=.6, zorder=4, label="Optimised (SLSQP, expected net)")
    ax2.scatter(budgets, even_n, s=30, color=ORANGE, edgecolors=SURF, lw=.6, zorder=3, label="Even split across channels")
    ax2.scatter(budgets, mass_n, s=30, color=AQUA, marker="X", lw=0, zorder=3, label="Mass street, ungated only")
    for p, lab, off in [(hp, f"{cfg.hurdle:g}× hurdle optimum\n{hp.units/1000:,.0f}k · E[net] {hp.nets.mean()/1e9:,.2f}B", (40, -60)),
                        (cp, f"Profit-max ceiling\n{cp.units/1000:,.0f}k · E[net] {cp.nets.mean()/1e9:,.2f}B", (14, 14)),
                        (rp, f"Risk-averse (CVaR {cfg.risk_level:.0%})\n{rp.units/1000:,.0f}k", (-10, 34))]:
        ax2.scatter([p.units], [p.nets.mean()], s=150, facecolors="none", edgecolors=INK, lw=2, zorder=5)
        ax2.annotate(lab, (p.units, p.nets.mean()), off, textcoords="offset points", fontsize=8, linespacing=1.4,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=.8))
    ax2.axhline(0, color=INK2, lw=1)
    ax2.xaxis.set_major_formatter(kfmt); ax2.yaxis.set_major_formatter(bfmt)
    ax2.set_xlabel("Total free units distributed"); ax2.set_ylabel(f"12-month net contribution ({cur})")
    ax2.set_title("Total quantity vs net value"); ax2.legend(loc="lower left", fontsize=8)

    # ---------------- page 4 risk & sensitivity
    fig = plt.figure(figsize=(W, H)); pages.append(fig)
    _header(fig, "Risk and sensitivity",
            "Left: distribution of 12-month net across draws for each plan.  "
            f"Right: paying ARPU needed for a {cfg.payback_target_months}-month payback by activation and M1 renewal (sBG).",
            next(pn), total, cfg)
    ax1 = fig.add_axes([.06, .13, .40, .68])
    ax3 = fig.add_axes([.555, .13, .38, .68]); cax = fig.add_axes([.945, .13, .012, .68])
    allv = np.concatenate([p.nets for p in (hp, cp, rp)])
    bins = np.linspace(allv.min(), allv.max(), 40)
    for p, col, lab in [(rp, AQUA, "Risk-averse (CVaR)"), (hp, BLUE, f"{cfg.hurdle:g}× hurdle"), (cp, ORANGE, "Ceiling")]:
        ax1.hist(p.nets, bins=bins, histtype="step", lw=2, color=col, label=f"{lab} · {p.units/1000:,.0f}k units")
        cv = cvar(p.nets, cfg.risk_level)
        ax1.axvline(cv, color=col, lw=1.2, ls=":")
    ax1.axvline(0, color=INK2, lw=1)
    ax1.xaxis.set_major_formatter(bfmt)
    ax1.set_xlabel(f"12-month net contribution ({cur}); dotted = CVaR {cfg.risk_level:.0%}")
    ax1.set_ylabel("Draws"); ax1.set_title("Outcome uncertainty by plan"); ax1.legend(loc="upper right", fontsize=8)
    acts = np.arange(.40, 1.001, .05); r1s = np.arange(.30, cfg.renewal_ceiling_m1 + .001, .05)
    ratio = cfg.renewal_ceiling_m12 / cfg.renewal_ceiling_m1
    Z = arpu_grid(cfg, [(r, r * ratio) for r in r1s], acts, cfg.payback_target_months)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    vmax = max(80_000, cfg.market_arpu * 1.6)
    im = ax3.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=Z.min() * .9, vmax=vmax,
                    extent=[acts[0] - .025, acts[-1] + .025, r1s[0] - .025, r1s[-1] + .025])
    for i, r in enumerate(r1s):
        for jj, a in enumerate(acts):
            if jj % 2 == 0:
                v = Z[i, jj]
                ax3.text(a, r, f"{min(v, 999_000)/1000:,.0f}", ha="center", va="center", fontsize=7,
                         color="white" if v > (Z.min() * .9 + vmax) / 2 else INK)
    ax3.contour(acts, r1s, Z, levels=[cfg.market_arpu], colors=INK, linewidths=2)
    ax3.text(acts[0] - .02, r1s[0] - .07, f"——  {cfg.market_arpu/1000:,.0f}k ≈ market ARPU: cells left/below are not viable",
             fontsize=8)
    ax3.set_ylim(r1s[0] - .09, r1s[-1] + .025)
    ax3.set_xticks(acts[::2]); ax3.set_xticklabels([f"{a:.0%}" for a in acts[::2]])
    ax3.set_yticks(r1s); ax3.set_yticklabels([f"{r:.0%}" for r in r1s]); ax3.grid(False)
    ax3.set_xlabel("Activation rate"); ax3.set_ylabel(f"M1 renewal (M{cfg.horizon_months} = ×{ratio:.2f})")
    ax3.set_title(f"Required paying ARPU ({cur} k)")
    cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.ax.yaxis.set_major_formatter(kfmt)
    cb.ax.tick_params(labelsize=7)

    # ---------------- page 5 further analysis
    fig = plt.figure(figsize=(W, H)); pages.append(fig)
    _header(fig, "Further analysis once real data arrives",
            "Each row: data to collect → method → the sharper output it unlocks.", next(pn), total, cfg)
    rows = [
        ("Customer-level renewals", "customer_id, channel (cohort), recency, T", "Bayesian sBG via PyMC-Marketing ShiftedBetaGeoModel (MAP or MCMC)", "Posterior retention per channel; replaces assumed anchors (`--cohorts` does an MLE version)"),
        ("Usage / payload", "Daily MB, active days, device & dual-SIM slot", "Segmentation + propensity (gradient boosting)", "Day-7 churn warning · next-best-offer · primary-SIM probability"),
        ("Spend by channel × week", "Units, promoter cost, gross adds, revenue", "PyMC-Marketing MMM, or Chronos-2 with planned units as a known future covariate", "Fitted response curves replace assumed half-saturation λ (fit_saturation)"),
        ("Holdout areas", "Matched test vs control kecamatan", "Diff-in-diff / lift tests to calibrate the MMM", "True incremental CAC, net of organic joiners"),
        ("Offer & price tests", "Entry-pack price, starter split, bonus size", "A/B + uplift modelling", "Optimal first-renewal price per segment"),
        ("Promoter & fraud", "Promoter ID, biometric match, NIK reuse", "Anomaly detection, promoter scorecards", "Commission tied to quality; SIM-farm blocking"),
        ("Cost ledger", "Logistics, commissions, network cost/GB, tax", "Unit-economics ledger", "Real margin per channel (replaces flat margin)"),
    ]
    cols, widths = [.05, .19, .41, .66], [22, 38, 42, 52]
    ytop = .84
    for x, h in zip(cols, ["Dataset", "Fields", "Method", "Enhanced output"]):
        fig.text(x, ytop, h, fontsize=9.5, weight="semibold", color=INK2)
    fig.add_artist(Line2D([.05, .95], [ytop - .012] * 2, color=INK2, lw=1))
    y = ytop - .05
    for r in rows:
        cells = [textwrap.fill(c, w) for c, w in zip(r, widths)]
        nl = max(c.count("\n") + 1 for c in cells)
        for i, (x, c) in enumerate(zip(cols, cells)):
            fig.text(x, y, c, fontsize=8.5, va="top", linespacing=1.4, color=INK if i in (0, 3) else INK2,
                     weight="semibold" if i == 0 else "normal")
        y -= .023 * nl + .024
        fig.add_artist(Line2D([.05, .95], [y + .012] * 2, color=GRID, lw=.8))
    fig.text(.05, y - .01, "Acknowledgement", fontsize=10.5, weight="semibold")
    fig.text(.05, y - .04, textwrap.fill(
        "The retention model, saturation curves, SLSQP budget allocation and risk-aware utilities are adapted from ideas in "
        "PyMC-Marketing by PyMC Labs (Apache-2.0, github.com/pymc-labs/pymc-marketing), and from Fader & Hardie (2007), "
        "\"How to project customer retention\". Forecasting of ARPU paths and market ARPU can use Chronos pretrained models by Amazon "
        "Science (Apache-2.0, github.com/amazon-science/chronos-forecasting). This project re-implements ideas and calls "
        "these libraries as optional dependencies; it does not include their code.", 170),
        fontsize=8.8, color=INK2, va="top", linespacing=1.5)

    with PdfPages(out / "seeding_report.pdf") as pdf:
        for i, f in enumerate(pages, 1):
            pdf.savefig(f); f.savefig(out / f"page{i}.png", dpi=150); plt.close(f)
    return headline
