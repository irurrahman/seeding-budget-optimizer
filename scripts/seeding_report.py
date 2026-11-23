"""
Indonesia Free-SIM Seeding Optimizer - visual report (matplotlib).

Outputs (same folder):
  seeding_report.pdf        4-page landscape report
  page1..page4 .png         each page as an image

Model recap (all IDR):
  cost per free SIM C        = 29,900 (10,000 blank SIM + 19,900 starter 3GB)
  renewal curve              = geometric decay r1 -> r12 over months 1..12
  12-mo contribution / SIM   = activation x sum(renewal) x paying ARPU x margin (+ upfront for gated)
  diminishing returns        = within a channel, quality falls as volume rises
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).parent
rng = np.random.default_rng(42)

# ---------------------------------------------------------------- design tokens
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"        # validated all-pairs (3 slots)
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
mpl.rcParams.update({
    "font.family": "Inter", "font.size": 9, "text.color": INK,
    "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 11,
    "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42,
})
idr_k = FuncFormatter(lambda v, _: f"{v/1000:,.0f}k")
idr_b = FuncFormatter(lambda v, _: f"{v/1e9:,.1f}B")

# ---------------------------------------------------------------- model
C, MARGIN, HURDLE = 29_900, 0.50, 1.5
MONTHS = np.arange(1, 13)

def curve(r1, r12):
    return r1 * (r12 / r1) ** ((MONTHS - 1) / 11)

TIERS = {  # a=activation, r1/r12 renewal, arpu=paying ARPU, cap=efficient capacity, up=upfront purchase
    "A  Assisted & referral":  dict(a=.95, r1=.70, r12=.30, arpu=40_000, cap=25_000, decay=.50, up=0,      col=BLUE,   mk="o"),
    "B  Community / event":    dict(a=.80, r1=.55, r12=.22, arpu=33_000, cap=40_000, decay=.45, up=0,      col=ORANGE, mk="o"),
    "C  Mass street, gated":   dict(a=1.0, r1=.50, r12=.18, arpu=27_000, cap=60_000, decay=.40, up=10_000, col=AQUA,   mk="o"),
    "C  Mass street, ungated": dict(a=.45, r1=.40, r12=.12, arpu=27_000, cap=60_000, decay=.40, up=0,      col=AQUA,   mk="X"),
}

def contrib_per_sim(t, q=None):
    """12-month contribution of one SIM; q = cumulative SIMs already placed in that channel."""
    d = t["decay"]
    f = 1.0 if q is None else max(0.15, 1.15 - d * q / t["cap"])          # renewal quality decays with volume
    g = 1.0 if q is None else max(0.60, 1.05 - 0.15 * q / t["cap"])       # ARPU softens a little
    a = min(1.0, t["a"] * (1.0 if q is None else max(0.4, 1.05 - 0.15 * q / t["cap"])))
    rev = a * curve(t["r1"] * f, t["r12"] * f).sum() * t["arpu"] * g + t["up"]
    return rev * MARGIN

def req_arpu(a, r1, r12, months=12, margin=MARGIN):
    return C / (a * curve(r1, r12)[:months].sum() * margin)

# ---------------------------------------------------------------- volume optimisation (greedy, 2.5k tranches)
STEP, QMAX = 2_500, 250_000
def greedy_path(names):
    placed = {n: 0 for n in names}
    vols, nets, margs = [0], [0.0], []
    total = 0.0
    while sum(placed.values()) < QMAX:
        best = max(names, key=lambda n: contrib_per_sim(TIERS[n], placed[n] + STEP / 2))
        m = contrib_per_sim(TIERS[best], placed[best] + STEP / 2)
        placed[best] += STEP
        total += STEP * (m - C)
        vols.append(sum(placed.values())); nets.append(total); margs.append(m)
    return np.array(vols), np.array(nets), np.array(margs)

def fixed_path(weights):
    vols = np.arange(0, QMAX + 1, 10_000); nets = []
    for V in vols:
        tot = 0.0
        for n, w in weights.items():
            n_sims = V * w
            qs = np.arange(0, n_sims, STEP) + STEP / 2
            tot += sum(min(STEP, n_sims - (q - STEP / 2)) * (contrib_per_sim(TIERS[n], q) - C) for q in qs)
        nets.append(tot)
    return vols, np.array(nets)

opt_v, opt_n, opt_m = greedy_path(list(TIERS))
i_peak = int(np.argmax(opt_n)); peak_v, peak_n = opt_v[i_peak], opt_n[i_peak]
i_h = int(np.argmax(opt_m < HURDLE * C)) if (opt_m < HURDLE * C).any() else len(opt_m)
hurdle_v, hurdle_n = opt_v[i_h], opt_n[i_h]
even_v, even_n = fixed_path({"A  Assisted & referral": 1/3, "B  Community / event": 1/3, "C  Mass street, ungated": 1/3})
mass_v, mass_n = fixed_path({"C  Mass street, ungated": 1.0})

# channel split at the cost-conscious optimum
def split_at(target):
    placed = {n: 0 for n in TIERS}
    while sum(placed.values()) < target:
        best = max(TIERS, key=lambda n: contrib_per_sim(TIERS[n], placed[n] + STEP / 2))
        placed[best] += STEP
    return placed
split_h, split_p = split_at(hurdle_v), split_at(peak_v)
spend_h = hurdle_v * C; roi_h = hurdle_n / spend_h

# ---------------------------------------------------------------- Monte-Carlo scenarios (uncertainty)
def scenarios(t, n=220):
    a = np.clip(rng.normal(t["a"], 0.08, n), 0.2, 1.0)
    r1 = np.clip(rng.normal(t["r1"], 0.07, n), 0.15, 0.70)              # user cap: <= 70 %
    r12 = np.clip(r1 * rng.normal(t["r12"] / t["r1"], 0.06, n), 0.04, 0.30)  # <= 30 % by M12
    arpu = np.clip(rng.normal(t["arpu"], t["arpu"] * 0.18, n), 8_000, 70_000)
    months = np.array([ai * curve(x, y).sum() for ai, x, y in zip(a, r1, r12)]) + t["up"] / arpu
    contrib = months * arpu * MARGIN
    return months, arpu, contrib
SC = {k: scenarios(t) for k, t in TIERS.items()}
clear = {k: (v[2] >= HURDLE * C).mean() for k, v in SC.items()}

# ================================================================ PAGES
W, H = 11.69, 8.27   # A4 landscape
def page_header(fig, title, sub, n):
    fig.text(0.05, 0.94, title, fontsize=17, weight="bold")
    fig.text(0.05, 0.905, sub, fontsize=9.5, color=INK2)
    fig.text(0.95, 0.03, f"Seeding Optimizer  ·  Indonesia free SIM  ·  page {n}/4", ha="right", fontsize=7.5, color=MUTED)
    fig.text(0.05, 0.03, "Planning assumptions, not measured data — replace with pilot results.", fontsize=7.5, color=MUTED)

pages = []

# ---------------- PAGE 1: abstract
fig = plt.figure(figsize=(W, H)); pages.append(fig)
page_header(fig, "Free-SIM seeding: how much to give away, and what it must earn",
            "Abstract  ·  cost per SIM IDR 29,900 (blank SIM 10,000 + starter 3GB 19,900)  ·  renewal ≤70% in M1 decaying to ≤30% by M12", 1)
tiles = [
    (f"IDR {req_arpu(1,.7,.3)/1000:,.1f}k", "Break-even paying ARPU / month\n12 mo · 100% activation · 70→30%"),
    (f"IDR {req_arpu(1,.7,.3,6)/1000:,.1f}k", "Paying ARPU for 6-month payback\nsame curve · cost-conscious target"),
    (f"{hurdle_v/1000:,.0f}k SIMs", f"Cost-conscious optimum volume\nspend IDR {spend_h/1e9:,.2f}B · ROI {roi_h:+.0%}"),
    (f"{peak_v/1000:,.0f}k SIMs", f"Profit-maximising ceiling\nnet IDR {peak_n/1e9:,.2f}B · stop beyond this"),
]
for i, (big, small) in enumerate(tiles):
    x = 0.05 + i * 0.228
    ax = fig.add_axes([x, 0.64, 0.205, 0.2]); ax.axis("off")
    ax.add_patch(mpl.patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06",
                 transform=ax.transAxes, fc="#f3f2ef", ec="none"))
    ax.text(0.07, 0.62, big, fontsize=20, weight="bold", transform=ax.transAxes)
    ax.text(0.07, 0.16, small, fontsize=8.3, color=INK2, transform=ax.transAxes, linespacing=1.45)

abstract = [
    ("What we asked", "How much ARPU a free-SIM cohort must generate to recover IDR 29,900 per SIM, how many free SIMs to distribute "
     "and through which channels, and how to turn freebie users into active, consistently paying customers."),
    ("What we found", f"With activation at the point of handout and your renewal ceiling (70%→30%), a paying user needs only "
     f"~IDR {req_arpu(1,.7,.3)/1000:,.1f}k/month to break even within 12 months — far below the market's ~IDR 45k prepaid ARPU. "
     "The economics break when activation and renewal fall, not when ARPU is low: ungated mass handouts need "
     f"~IDR {req_arpu(.45,.4,.12)/1000:,.0f}k ARPU, above the market average, so they lose money in almost every simulated scenario."),
    ("What to do", f"Fund channels in rank order — assisted/referral first, then community, then mass street only when "
     f"activation and a small first purchase happen at the handout. Stop adding SIMs once the next tranche returns less than "
     f"1.5× its cost: about {hurdle_v/1000:,.0f}k SIMs "
     f"(A {split_h['A  Assisted & referral']/1000:,.0f}k · B {split_h['B  Community / event']/1000:,.0f}k · "
     f"C-gated {split_h['C  Mass street, gated']/1000:,.0f}k · C-ungated {split_h['C  Mass street, ungated']/1000:,.0f}k). "
     f"Beyond ~{peak_v/1000:,.0f}k SIMs, each extra SIM costs more than it earns."),
    ("Conversion levers", "Biometric activation at the handout (mandatory since 1 Jul 2026) · split the starter 3GB as 1+1+1 GB, "
     "with the last GB unlocked by the first paid renewal · first-renewal offer at day 20–25 · 3-month streak bonus and e-wallet auto-renew · "
     "promoter commission paid on M1/M3 renewals, not per card."),
]
y = 0.555
import textwrap
for head, body in abstract:
    fig.text(0.05, y, head, fontsize=10.5, weight="semibold", va="top")
    wrapped = textwrap.fill(body, 128)
    fig.text(0.19, y, wrapped, fontsize=9.2, color=INK2, va="top", linespacing=1.55)
    y -= 0.03 + 0.026 * wrapped.count("\n") + 0.04

# ---------------- PAGE 2: detail scatter charts
fig = plt.figure(figsize=(W, H)); pages.append(fig)
page_header(fig, "Where the optimum is",
            "Left: 880 simulated cohorts — renewal strength vs paying ARPU.  Right: free-SIM quantity vs 12-month net contribution by allocation strategy.", 2)
ax1 = fig.add_axes([0.06, 0.13, 0.42, 0.68]); ax2 = fig.add_axes([0.555, 0.13, 0.42, 0.68])

xs = np.linspace(0.6, 7.2, 200)
for k, t in TIERS.items():
    m, arpu, _ = SC[k]
    if t["mk"] == "X":
        ax1.scatter(m, arpu, s=26, marker="X", c=t["col"], alpha=.55, lw=0, zorder=2)
    else:
        ax1.scatter(m, arpu, s=24, marker="o", c=t["col"], alpha=.55, edgecolors=SURF, linewidths=.6, zorder=3)
ax1.plot(xs, C / (xs * MARGIN), color=INK, lw=2, zorder=4)
ax1.plot(xs, HURDLE * C / (xs * MARGIN), color=INK, lw=2, ls=(0, (4, 3)), zorder=4)
ax1.text(0.93, 71_500, "12-mo break-even", fontsize=8, color=INK)
ax1.text(1.36, 67_500, "1.5× hurdle — fund cohorts above/right of this", fontsize=8, color=INK)
ax1.axhline(45_000, color=MUTED, lw=1, ls=":"); ax1.text(0.7, 46_200, "Market prepaid ARPU ≈ 45k", fontsize=7.8, color=MUTED)
for k, (lx, ly) in zip(TIERS, [(5.75, 60_000), (2.35, 53_000), (5.15, 7_500), (0.75, 8_500)]):
    m, arpu, _ = SC[k]; cx, cy = np.median(m), np.median(arpu)
    ax1.annotate(f"{k.split('  ')[0]}{'-gated' if 'gated' in k and 'un' not in k else ''}{'-ungated' if 'ungated' in k else ''}"
                 f"  ·  {clear[k]:.0%} clear hurdle", (cx, cy), (lx, ly), fontsize=8, color=INK,
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
ax1.set_xlim(0.6, 7.2); ax1.set_ylim(5_000, 75_000); ax1.yaxis.set_major_formatter(idr_k)
ax1.set_xlabel("Effective paying months per SIM handed out  (activation × Σ renewal M1–M12)")
ax1.set_ylabel("Paying ARPU per month (IDR)")
ax1.set_title("Renewal × ARPU: which cohorts pay back")
h = [Line2D([], [], marker="o", ls="", color=c, ms=7, label=l) for c, l in
     [(BLUE, "A  Assisted & referral"), (ORANGE, "B  Community / event"), (AQUA, "C  Mass street, gated")]]
h.append(Line2D([], [], marker="X", ls="", color=AQUA, ms=7, label="C  Mass street, ungated"))
ax1.legend(handles=h, loc="upper right", fontsize=8, handletextpad=.3)

ax2.axhline(0, color=INK2, lw=1)
ax2.scatter(mass_v, mass_n, s=30, marker="X", c=AQUA, lw=0, label="All mass street, ungated", zorder=3)
ax2.scatter(even_v, even_n, s=30, c=ORANGE, edgecolors=SURF, linewidths=.6, label="Even split A / B / C-ungated", zorder=3)
sel = opt_v % 10_000 == 0
ax2.scatter(opt_v[sel], opt_n[sel], s=30, c=BLUE, edgecolors=SURF, linewidths=.6, label="Optimised (ranked by marginal return)", zorder=4)
for v, n, lab, off in [(hurdle_v, hurdle_n, f"Cost-conscious optimum\n{hurdle_v/1000:,.0f}k SIMs · net IDR {hurdle_n/1e9:,.2f}B\nROI {roi_h:+.0%}", (12_000, -0.85e9)),
                       (peak_v, peak_n, f"Profit-max ceiling\n{peak_v/1000:,.0f}k SIMs · net IDR {peak_n/1e9:,.2f}B", (12_000, 0.45e9))]:
    ax2.scatter([v], [n], s=150, facecolors="none", edgecolors=INK, linewidths=2, zorder=5)
    ax2.annotate(lab, (v, n), (v + off[0], n + off[1]), fontsize=8, color=INK, linespacing=1.4,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=.8))
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
ax2.yaxis.set_major_formatter(idr_b)
ax2.set_xlabel("Free SIMs distributed (quantity)"); ax2.set_ylabel("12-month net contribution after SIM cost (IDR)")
ax2.set_title("Sales quantity × net value: how many to give away")
ax2.legend(loc="lower left", fontsize=8)
ax2.set_xlim(0, QMAX + 5_000); ax2.set_ylim(-6.5e9, 5e9)

# ---------------- PAGE 3: sensitivity
fig = plt.figure(figsize=(W, H)); pages.append(fig)
page_header(fig, "Sensitivity: activation and renewal move the answer more than ARPU",
            "Left: paying ARPU needed for a 6-month payback.  Right: marginal 12-month return per extra SIM as volume grows.", 3)
ax3 = fig.add_axes([0.06, 0.13, 0.40, 0.68]); cax = fig.add_axes([0.47, 0.13, 0.012, 0.68])
ax4 = fig.add_axes([0.575, 0.13, 0.40, 0.68])
acts = np.arange(0.40, 1.001, 0.05); r1s = np.arange(0.30, 0.701, 0.05)
Z = np.array([[req_arpu(a, r, r * 0.3 / 0.7, 6) for a in acts] for r in r1s])
cmap = mpl.colors.LinearSegmentedColormap.from_list("seq", SEQ)
im = ax3.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=10_000, vmax=80_000,
                extent=[acts[0] - .025, acts[-1] + .025, r1s[0] - .025, r1s[-1] + .025])
ax3.set_ylim(0.235, 0.725)
for i, r in enumerate(r1s):
    for j, a in enumerate(acts):
        if j % 2 == 0:
            v = Z[i, j]; ax3.text(a, r, f"{v/1000:,.0f}", ha="center", va="center", fontsize=7,
                                  color="white" if v > 45_000 else INK)
cs = ax3.contour(acts, r1s, Z, levels=[25_000, 45_000], colors=INK, linewidths=[1.5, 2], linestyles=["--", "-"])
ax3.text(0.71, 0.715, "- - 25k ARPU target", fontsize=8, color=INK, transform=ax3.transData)
ax3.text(0.385, 0.252, "——  45k ≈ market ARPU: cells left/below are not viable", fontsize=8, color=INK)
ax3.set_xticks(acts[::2]); ax3.set_xticklabels([f"{a:.0%}" for a in acts[::2]])
ax3.set_yticks(r1s); ax3.set_yticklabels([f"{r:.0%}" for r in r1s]); ax3.grid(False)
ax3.set_xlabel("Activation rate of SIMs handed out"); ax3.set_ylabel("Month-1 renewal (decays to ×0.43 by M12)")
ax3.set_title("Required paying ARPU for 6-month payback (IDR k)")
cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.ax.yaxis.set_major_formatter(idr_k); cb.ax.tick_params(labelsize=7)

for k, t in TIERS.items():
    q = np.arange(0, 2 * t["cap"], 1_000)
    mval = [contrib_per_sim(t, x) for x in q]
    ax4.plot(q, mval, color=t["col"], lw=2, ls="--" if t["mk"] == "X" else "-")
    ax4.text(q[-1] + 1_500, mval[-1], k.split("  ")[0] + ("-gated" if k.endswith("gated") and "un" not in k else "") +
             ("-ungated" if "ungated" in k else ""), fontsize=8, va="center")
ax4.axhline(C, color=INK, lw=1.5); ax4.text(1_000, C + 2_500, "Cost per SIM 29.9k", fontsize=8)
ax4.axhline(HURDLE * C, color=INK, lw=1.5, ls=(0, (4, 3))); ax4.text(1_000, HURDLE * C + 2_500, "1.5× hurdle 44.9k", fontsize=8)
ax4.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:,.0f}k")); ax4.yaxis.set_major_formatter(idr_k)
ax4.set_xlim(0, 135_000)
ax4.set_xlabel("SIMs already placed in the channel"); ax4.set_ylabel("12-mo contribution of the next SIM (IDR)")
ax4.set_title("Diminishing returns by channel")

# ---------------- PAGE 4: further analysis
fig = plt.figure(figsize=(W, H)); pages.append(fig)
page_header(fig, "Further analysis once real data arrives",
            "Each row: the data to collect → the method → the sharper output it unlocks for the optimizer.", 4)
rows = [
    ("Cohort renewal log", "MSISDN, activation date, every paid purchase (date, pack, IDR), channel, promoter ID",
     "Survival analysis (Kaplan–Meier, Cox)", "Measured renewal curve per channel/area — replaces the assumed 70%→30%"),
    ("Usage / payload", "Daily MB, app usage mix, active days, device & dual-SIM slot",
     "Segmentation (k-means) + propensity model (gradient boosting)", "Early-warning score at day 7 · next-best-offer · ‘primary SIM’ probability"),
    ("Geo & network", "Kecamatan of handout & usage, BTS coverage/speed, competitor share",
     "Geo-ROI mapping, spatial regression", "Where to seed: ROI heat map by kecamatan; areas to avoid"),
    ("Holdout areas", "Matched test vs control areas, gross adds & revenue before/after",
     "Difference-in-differences / synthetic control", "True incremental CAC — removes users who would have joined anyway"),
    ("Offer & price tests", "Randomised entry-pack price, starter split (3GB vs 1+1+1), bonus level",
     "A/B tests + uplift modelling", "Optimal first-renewal pack price & starter design per segment"),
    ("Promoter & fraud", "Promoter ID, biometric match, NIK reuse, activation timestamps",
     "Anomaly detection, promoter scorecards", "Commission tied to quality · blocks SIM farms and recycled numbers"),
    ("Cost & margin detail", "Logistics, commissions, network cost per GB, tax",
     "Unit-economics ledger", "Real contribution margin (replaces 50%) and full CAC per channel"),
]
cols = [0.05, 0.19, 0.46, 0.66]; heads = ["Dataset", "Fields to collect", "Method", "Enhanced output"]
ytop = 0.84
for x, hd in zip(cols, heads):
    fig.text(x, ytop, hd, fontsize=9.5, weight="semibold", color=INK2)
fig.add_artist(Line2D([0.05, 0.95], [ytop - 0.012] * 2, color=INK2, lw=1))
y = ytop - 0.05
widths = [22, 48, 34, 52]
for r in rows:
    cells = [textwrap.fill(c, w) for c, w in zip(r, widths)]
    nlines = max(c.count("\n") + 1 for c in cells)
    for i, (x, c) in enumerate(zip(cols, cells)):
        fig.text(x, y, c, fontsize=8.6, va="top", linespacing=1.45,
                 color=INK if i in (0, 3) else INK2, weight="semibold" if i == 0 else "normal")
    y -= 0.024 * nlines + 0.024
    fig.add_artist(Line2D([0.05, 0.95], [y + 0.012] * 2, color=GRID, lw=.8))
fig.text(0.05, y - 0.01, "End state", fontsize=10.5, weight="semibold")
fig.text(0.05, y - 0.045, textwrap.fill(
    "A response-curve budget optimizer: for every channel × area cell, a fitted curve of marginal return vs volume. The budget is allocated "
    "until marginal returns are equal across cells and at the hurdle, then re-run monthly as new cohort data lands. Output: a SIM quota per "
    "promoter/area, a target ARPU and renewal per cell, and an automatic stop-loss when a cell drops below 1.5× cost.", 170),
    fontsize=9, color=INK2, va="top", linespacing=1.55)

# ---------------------------------------------------------------- save
with PdfPages(OUT / "seeding_report.pdf") as pdf:
    for i, f in enumerate(pages, 1):
        pdf.savefig(f); f.savefig(OUT / f"page{i}.png", dpi=150)

print(f"hurdle optimum {hurdle_v:,} SIMs net {hurdle_n/1e9:.2f}B ROI {roi_h:+.0%} split {split_h}")
print(f"peak {peak_v:,} SIMs net {peak_n/1e9:.2f}B split {split_p}")
print("clear-hurdle share", {k: round(v, 2) for k, v in clear.items()})
print("even max", even_n.max()/1e9, "mass min", mass_n.min()/1e9)
