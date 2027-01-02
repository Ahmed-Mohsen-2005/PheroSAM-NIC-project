"""Draws the four charts in paper/figures. Run from the repository root: python paper/make_figures.py
The System 1 files are read directly from branch `fixes`. qualitative_middle.png comes from notebook fx10c (branch `fixes`)."""
import io, subprocess
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

BLUE, ORANGE, AQUA, VIOLET, GREY, DARK = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9c9c9c", "#191919"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": .5, "axes.axisbelow": True})
W = 4.3   # inches, about 0.7 of the text width

def git(*a): return subprocess.run(["git", *a], capture_output=True, check=True).stdout.decode("utf8")
def read(part):
    """all fx10a result files with this word in the name, one table"""
    names = [f for f in git("-c", "core.quotepath=off", "ls-tree", "-r", "--name-only", "origin/fixes", "new_paper/outputs/fx10a_outputs").splitlines() if part in f and f.endswith(".csv")]
    return pd.concat([pd.read_csv(io.StringIO(git("show", "origin/fixes:" + f))) for f in names])
def save(fig, name): fig.savefig(f"paper/figures/{name}.pdf", bbox_inches="tight", pad_inches=.02); plt.close(fig)

runs = read("methods_per_run_s")
ref = read("references_per_scan_s").drop_duplicates(["site", "case", "label"], keep="last").pivot_table(index=["site", "case"], columns="label", values="dice")
dv, m2 = ref["DV (exact)"], ref["MedSAM2 fair (B3)"]
print("scans", len(ref), "| DV %.4f, MedSAM2 %.4f, DV better on %d" % (dv.mean(), m2.mean(), (dv > m2).sum()))

# 1. every test scan: DV against MedSAM2
new = ref.index.get_level_values("site").isin(["I2CVB", "UCL"])
fig, ax = plt.subplots(figsize=(W, W * .8)); ax.plot([.2, 1], [.2, 1], color=GREY, lw=.8, ls="--")
ax.scatter(m2[~new], dv[~new], s=18, color=BLUE, edgecolor="white", lw=.5, label=f"BMC, BIDMC, HK ({(~new).sum()} scans)")
ax.scatter(m2[new], dv[new], s=18, color=ORANGE, edgecolor="white", lw=.5, marker="D", label=f"I2CVB, UCL: not used in development ({new.sum()} scans)")
ax.set(xlim=(.2, 1), ylim=(.2, 1), xlabel="Dice, MedSAM2 from the proposed box", ylabel="Dice, DV (ours)"); ax.legend(loc="lower right", frameon=False, fontsize=7)
save(fig, "scatter_dv_medsam2")

# 2. Dice against the number of evaluations
B = [25, 50, 100, 200, 300, 400, 600, 800, 1000]; cur = runs.groupby("method")[[f"dice@{b}" for b in B]].mean()
fig, ax = plt.subplots(figsize=(W, 2.7)); ax.axhline(dv.mean(), color=DARK, ls="--", lw=1); ax.text(1000, dv.mean() + .003, f"DV {dv.mean():.3f}", ha="right", va="bottom", fontsize=7)
for m in ["PSO", "DE", "CMA-ES", "random search"]: ax.plot(B, cur.loc[m], color=GREY, lw=1)
for m, n, c in [("SA", "Annealing", BLUE), ("ACS (+ ACO_R)", "ACS", AQUA), ("ACO: MMAS + ACO_R (ours)", "ACO (MAX–MIN)", ORANGE), ("GA", "GA", VIOLET)]:
    ax.plot(B, cur.loc[m], color=c, marker="o", ms=3, label=n)
ax.plot([], [], color=GREY, lw=1, label="PSO, DE, CMA-ES, random search")
ax.set(xlabel="Score evaluations", ylabel="Mean test Dice", ylim=(.6, .85), xlim=(0, 1020)); ax.legend(loc="lower right", frameon=False, fontsize=7); save(fig, "anytime")

# 3. learned against true score (FIXES_LOG F16: 12 development scans, 600 evaluations, 3 seeds)
opt = ["Annealing", "ACO", "ACS", "GA", "CMA-ES", "PSO", "DE", "Random search"]; y = np.arange(8)
learned, true = [.784, .778, .777, .754, .719, .718, .700, .640], [.896, .881, .895, .831, .768, .787, .763, .686]
fig, ax = plt.subplots(figsize=(W, 2.5)); ax.hlines(y, learned, true, color=GREY, lw=1.5)
ax.scatter(learned, y, color=ORANGE, marker="s", s=22, zorder=3, label="label-free score"); ax.scatter(true, y, color=BLUE, s=24, zorder=3, label="true score (uses labels)")
ax.set_yticks(y, opt); ax.invert_yaxis(); ax.set(xlabel="Mean development Dice", xlim=(.6, .92)); ax.legend(frameon=False, loc="upper left", fontsize=7); save(fig, "learned_vs_true")

# 4. System 2 against nnU-Net, P2 per hospital (journal/output/j7-runned.ipynb, table_systems)
SITES = ["RUNMC", "BMC", "I2CVB", "UCL", "BIDMC", "HK"]; y = np.arange(6)
OURS, NNU = [.917, .869, .814, .896, .859, .880], [.894, .860, .666, .867, .825, .878]
fig, ax = plt.subplots(figsize=(W, 2.3)); ax.hlines(y, NNU, OURS, color=GREY, lw=1.5)
ax.scatter(NNU, y, color=ORANGE, marker="s", s=24, zorder=3, label="nnU-Net"); ax.scatter(OURS, y, color=BLUE, s=28, zorder=3, label="System 2 (ours)")
for i, (a, b) in enumerate(zip(OURS, NNU)): ax.text(a + .008, i, f"+{a - b:.3f}", va="center", fontsize=7)
ax.set_yticks(y, SITES); ax.invert_yaxis(); ax.set(xlim=(.64, .97), xlabel="Dice on all slices (P2) at the hidden hospital"); ax.legend(frameon=False, loc="upper left", fontsize=7); save(fig, "systems")
