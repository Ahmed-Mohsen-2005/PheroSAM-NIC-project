"""Make the paper's figures from the saved result files.

Run from the repository root:   python new_paper/paper/make_figures.py
Writes PDF figures to new_paper/paper/figures/.

Test-set figures read the raw fx10 result files (64 test scans).
Development figures (ablation, learned vs true fitness, noise study) use the
numbers logged in fixes/FIXES_LOG.md (F16, F20), copied below with their source.
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("new_paper/paper/figures")
OUT.mkdir(parents=True, exist_ok=True)
A = "new_paper/outputs/fx10a_outputs"

# Colours: the reference categorical palette, in fixed order; grey for context.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, DARK = "#9c9c9c", "#191919"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
ONE_COL = 3.45   # inches, one IEEE column


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


# ---------- load the raw test files ----------
runs = pd.concat([pd.read_csv(f) for f in glob.glob(f"{A}/*/*/fx10_nic/methods_per_run_s*.csv")])
refs = pd.concat([pd.read_csv(f) for f in glob.glob(f"{A}/*/*/fx10_nic/references_per_scan_s*.csv")])
refs = refs.drop_duplicates(["site", "case", "label"], keep="last")
ref = refs.pivot_table(index=["site", "case"], columns="label", values="dice")
ACO, ACS, NUDGE = "ACO: MMAS + ACO_R (ours)", "ACS (+ ACO_R)", "ACO with nudging (fx8 version)"
NAME = {ACO: "ACO (MMAS)", ACS: "ACS", NUDGE: "ACO + refinement"}

# ---------- Fig: per-scan DV vs MedSAM2 ----------
dv, m2 = ref["DV (exact)"], ref["MedSAM2 fair (B3)"]
never = ref.index.get_level_values("site").isin(["I2CVB", "UCL"])
fig, ax = plt.subplots(figsize=(ONE_COL, ONE_COL * 0.9))
ax.plot([0.2, 1], [0.2, 1], color=GREY, lw=0.8, ls="--")
ax.scatter(m2[~never], dv[~never], s=14, color=BLUE, edgecolor="white", lw=0.5,
           label="BMC, BIDMC, HK (36 scans)")
ax.scatter(m2[never], dv[never], s=14, color=ORANGE, edgecolor="white", lw=0.5, marker="D",
           label="I2CVB, UCL, not used in development (28)")
ax.set(xlim=(0.2, 1), ylim=(0.2, 1), xlabel="MedSAM2, fair prompt (Dice)",
       ylabel="DV with surrogate Dice, ours (Dice)")
ax.text(0.24, 0.95, f"ours better on {(dv > m2).sum()} of {len(dv)} scans", fontsize=7, va="top")
ax.legend(loc="lower right", frameon=False)
save(fig, "scatter_dv_medsam2")

# ---------- Fig: per-hospital Dice ----------
H = pd.read_csv("new_paper/outputs/fx10_report_output/results/fx10_report/fx10a_methods.csv").set_index("label")
sites = ["BIDMC", "BMC", "HK", "I2CVB", "UCL"]
n = {"BIDMC": 6, "BMC": 24, "HK": 6, "I2CVB": 17, "UCL": 11}
series = [("MedSAM + DA5 box", "MedSAM + DA5 box", GREY), ("nnU-Net DA5 alone", "nnU-Net DA5", YELLOW),
          ("MedSAM2 fair (B3)", "MedSAM2 fair", ORANGE), ("DV (exact)", "DV (ours)", BLUE)]
fig, ax = plt.subplots(figsize=(ONE_COL * 2, 2.1))
x = np.arange(len(sites)); w = 0.2
for i, (lab, nm, c) in enumerate(series):
    ax.bar(x + (i - 1.5) * w, H.loc[lab, sites], w * 0.92, color=c, label=nm)
ax.scatter(x + 1.5 * w, H.loc["DV, true score (labels)", sites], marker="_", s=120, color=DARK, lw=1.5,
           label="DV, true score (label-based)", zorder=3)
ax.set_xticks(x, [f"{s}\n({n[s]} scans)" for s in sites])
ax.set(ylim=(0.4, 1), ylabel="Mean 3D Dice")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.2), frameon=False)
save(fig, "per_hospital")

# ---------- Fig: anytime curves (all budgets logged per run) ----------
budgets = [25, 50, 100, 200, 300, 400, 600, 800, 1000]
cur = runs.groupby("method")[[f"dice@{b}" for b in budgets]].mean()
fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
ax.axhline(ref["DV (exact)"].mean(), color=DARK, ls="--", lw=1)
ax.text(1000, ref["DV (exact)"].mean() + 0.003, "DV (exact) 0.835", ha="right", va="bottom", fontsize=7)
show = [("SA", "SA", BLUE), (ACS, "ACS", AQUA), (ACO, "ACO (MMAS)", ORANGE), ("GA", "GA", VIOLET)]
for m in ["PSO", "DE", "CMA-ES", "random search"]:
    ax.plot(budgets, cur.loc[m], color=GREY, lw=1, label=None)
ax.plot([], [], color=GREY, lw=1, label="PSO, DE, CMA-ES, random")
for m, nm, c in show:
    ax.plot(budgets, cur.loc[m], color=c, marker="o", ms=3, label=nm)
ax.set(xlabel="Fitness evaluations", ylabel="Mean test Dice", ylim=(0.6, 0.85), xlim=(0, 1020))
ax.legend(loc="lower right", frameon=False)
save(fig, "anytime")

# ---------- Fig: fitness gap to DV, per optimiser ----------
runs["gap"] = runs["fitness"] - runs["F_dv"]
order = ["SA", ACS, ACO, "GA", "PSO", "DE", "CMA-ES", "random search"]
fig, ax = plt.subplots(figsize=(ONE_COL, 2.3))
data = [runs.loc[runs.method == m, "gap"].values for m in order]
bp = ax.boxplot(data, vert=False, widths=0.55, showfliers=False, patch_artist=True,
                medianprops=dict(color=DARK, lw=1))
for b in bp["boxes"]:
    b.set(facecolor=BLUE, alpha=0.35, edgecolor=BLUE)
ax.axvline(0, color=DARK, ls="--", lw=1)
ax.set_yticks(range(1, len(order) + 1), [NAME.get(m, m) for m in order])
ax.invert_yaxis()
ax.set(xlabel=r"Fitness of optimiser $-$ fitness of DV, per run")
save(fig, "fitness_gap")

# ---------- Fig: box refinement lowers both F and Dice (test) ----------
per = runs[runs.method.isin([ACO, NUDGE])].groupby(["site", "case", "method"])[["fitness", "dice"]].mean().unstack()
dF = per[("fitness", NUDGE)] - per[("fitness", ACO)]
dD = per[("dice", NUDGE)] - per[("dice", ACO)]
fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
ax.axhline(0, color=GREY, lw=0.8); ax.axvline(0, color=GREY, lw=0.8)
ax.scatter(dF, dD, s=12, color=BLUE, edgecolor="white", lw=0.5)
ax.set(xlabel=r"$\Delta F$ (with $-$ without refinement)", ylabel=r"$\Delta$Dice (with $-$ without)")
ax.text(0.03, 0.95, f"both lower on {((dF < 0) & (dD < 0)).sum()} of {len(dF)} scans",
        transform=ax.transAxes, fontsize=7, va="top")
save(fig, "refinement")

# ---------- Development figures: numbers from FIXES_LOG ----------
# F20, E2: true precision + fixed noise (12 dev scans, 1000 evaluations, 3 seeds)
sig = [0, 0.05, 0.1, 0.2, 0.3]
noise = {"DV": ([0.930, 0.916, 0.904, 0.857, 0.780], DARK),
         "SA": ([0.918, 0.908, 0.893, 0.839, 0.769], BLUE),
         "ACS": ([0.908, 0.854, 0.839, 0.790, 0.756], AQUA),
         "ACO": ([0.900, 0.858, 0.833, 0.799, 0.731], ORANGE),
         "GA": ([0.878, 0.873, 0.858, 0.799, 0.729], VIOLET),
         "Random": ([0.740, 0.741, 0.729, 0.700, 0.662], GREY)}
fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
for k, (v, c) in noise.items():
    ax.plot(sig, v, color=c, marker="o", ms=3, label=k, ls="--" if k == "DV" else "-")
ax.set(xlabel=r"Noise added to the true precision ($\sigma$)", ylabel="Mean development Dice")
ax.legend(ncol=3, frameon=False, loc="lower left")
save(fig, "noise")

# F16, N3: learned vs true fitness (12 dev scans, 600 evaluations, 3 seeds)
opt = ["SA", "ACO", "ACS", "GA", "CMA-ES", "PSO", "DE", "Random"]
learned = [0.784, 0.778, 0.777, 0.754, 0.719, 0.718, 0.700, 0.640]
true = [0.896, 0.881, 0.895, 0.831, 0.768, 0.787, 0.763, 0.686]
fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
y = np.arange(len(opt))
ax.hlines(y, learned, true, color=GREY, lw=1.5)
ax.scatter(learned, y, color=ORANGE, s=22, zorder=3, label="learned fitness")
ax.scatter(true, y, color=BLUE, s=22, zorder=3, label="true fitness (labels)")
ax.set_yticks(y, opt); ax.invert_yaxis()
ax.set(xlabel="Mean development Dice", xlim=(0.6, 0.92))
ax.legend(frameon=False, loc="upper left")
save(fig, "learned_vs_true")

# F16, N2: ablation of the colony (12 dev scans, 1000 evaluations, 5 seeds)
abl = [("full (MMAS + ACO$_R$)", 0.772), ("no pheromone", 0.769), ("no heuristic", 0.730),
       ("Ant System update", 0.769), ("no ACO$_R$ refinement", 0.792)]
fig, ax = plt.subplots(figsize=(ONE_COL, 1.9))
for i, (k, v) in enumerate(abl):
    c = BLUE if "refinement" in k else (ORANGE if "heuristic" in k else GREY)
    ax.barh(i, v, color=c, height=0.6)
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7)
ax.set_yticks(range(len(abl)), [k for k, _ in abl]); ax.invert_yaxis()
ax.set(xlim=(0.7, 0.81), xlabel="Mean development Dice")
save(fig, "ablation")

# ---------- Fig: Friedman mean ranks at 200 and 1000 evaluations (test) ----------
# Per scan: mean Dice over seeds for each optimiser at that budget; DV's Dice does not depend on budget.
CD = 1.50   # Nemenyi critical difference for 9 methods, 64 scans, alpha 0.05 (fx10 report)
fig, axes = plt.subplots(2, 1, figsize=(ONE_COL * 2, 2.3), sharex=True)
for ax, b in zip(axes, [200, 1000]):
    tab = runs.groupby(["site", "case", "method"])[f"dice@{b}"].mean().unstack()
    tab = tab.drop(columns=[NUDGE]).assign(**{"DV (exact)": ref["DV (exact)"]})
    rank = tab.rank(axis=1, ascending=False).mean().sort_values()
    print(f"ranks at {b}:", rank.round(2).to_dict())
    ax.hlines(0, 1, 9, color="#666666", lw=0.8)
    for i, (m, r) in enumerate(rank.items()):
        c = DARK if m == "DV (exact)" else (ORANGE if m == ACO else BLUE)
        ax.plot(r, 0, "o", color=c, ms=5)
        h = 0.35 + 0.42 * (i % 4)
        ax.vlines(r, 0, h, color=GREY, lw=0.6)
        ax.text(r, h + 0.05, NAME.get(m, m), ha="center", va="bottom", fontsize=6.5)
    best = rank.iloc[0]
    ax.hlines(-0.45, best, best + CD, color=DARK, lw=2)
    ax.text(best + CD + 0.1, -0.45, f"CD = {CD}", va="center", fontsize=6.5)
    ax.set(ylim=(-0.8, 2.0), yticks=[], title=f"{b} evaluations")
    ax.grid(False); ax.spines["left"].set_visible(False)
axes[1].set(xlim=(1, 9.3), xlabel="Mean rank over the 64 test scans (1 = best)")
fig.tight_layout()
save(fig, "cd_ranks")
