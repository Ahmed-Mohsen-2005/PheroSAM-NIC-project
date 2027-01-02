"""Draws figures/systems.pdf. Run from the repository root: python paper/make_figures.py
The other figures were made from the fx10 files on branch `fixes` (new_paper/paper/make_figures.py)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
# P2 per hospital, printed by journal/output/j7-runned.ipynb (table_systems)
SITES = ["RUNMC", "BMC", "I2CVB", "UCL", "BIDMC", "HK"]
OURS, NNU = [.917, .869, .814, .896, .859, .880], [.894, .860, .666, .867, .825, .878]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.45, 2.2)); y = np.arange(6)
ax.hlines(y, NNU, OURS, color="#9c9c9c", lw=1.5)
ax.scatter(NNU, y, color="#eb6834", marker="s", s=24, zorder=3, label="nnU-Net"); ax.scatter(OURS, y, color="#2a78d6", s=28, zorder=3, label="ours")
for i, (a, b) in enumerate(zip(OURS, NNU)): ax.text(a + .008, i, f"+{a - b:.3f}", va="center", fontsize=7)
ax.set_yticks(y, SITES); ax.invert_yaxis(); ax.set(xlim=(.64, .97), xlabel="Dice on all slices (P2), hidden hospital"); ax.grid(axis="x", color="#e6e6e6", lw=.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", fontsize=7); fig.savefig("paper/figures/systems.pdf", bbox_inches="tight", pad_inches=.02)
