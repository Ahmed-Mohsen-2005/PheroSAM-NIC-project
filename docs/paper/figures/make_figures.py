import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = "/home/omar-hazem/projects/NIC/docs/paper/figures/"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
fam = {"DP": GRAY, "Best box": GRAY, "Ours": BLUE, "MMAS w/o nudging": BLUE, "Ant System": BLUE, "GA": ORANGE, "SA": ORANGE}
# (judge score, Dice) from v11_e1_analysis_results.ipynb section 5b
data = {
 "Held-out (74 scans)": {"SA": (2.236, .703), "GA": (2.235, .692), "Ant System": (2.223, .706), "Best box": (2.220, .694),
                          "Ours": (2.218, .713), "MMAS w/o nudging": (2.208, .700), "DP": (2.193, .700)},
 "Prostate158 (158 exams)": {"SA": (2.251, .727), "GA": (2.242, .740), "Ant System": (2.239, .753), "Ours": (2.234, .759),
                              "MMAS w/o nudging": (2.225, .774), "Best box": (2.218, .775), "DP": (2.218, .784)}}
starts = {"Ours": "DP", "MMAS w/o nudging": "DP", "Ant System": "DP", "GA": "Best box", "SA": "Best box"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
for ax, (title, d) in zip(axes, data.items()):
    for m, s in starts.items():
        x0, y0 = d[s]; x1, y1 = d[m]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#bbbbbb", lw=0.8, shrinkA=4, shrinkB=4))
    for m, (x, y) in d.items():
        ax.scatter(x, y, s=28, color=fam[m], edgecolor="white", linewidth=1, zorder=3)
    xs = [v[0] for v in d.values()]; ys = [v[1] for v in d.values()]
    ax.set_xlim(min(xs) - 0.008, max(xs) + 0.02); ax.set_ylim(min(ys) - 0.008, max(ys) + 0.008)
    for m, (x, y) in d.items():
        off = (4, -9) if (title.startswith("Prostate") and m == "MMAS w/o nudging") else (4, 2)
        ax.annotate(m, (x, y), xytext=off, textcoords="offset points", fontsize=7, color="#191919")
    ax.set_title(title, fontsize=8.5, color="#191919")
    ax.set_xlabel("Mean label-free fitness (higher = preferred by the judge)")
    ax.grid(color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Mean 3D Dice (higher = more accurate)")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in [(GRAY, "Deterministic start (DP, best box)"), (BLUE, "Ant colony variants"), (ORANGE, "GA, SA")]]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out + "fig_fitness_vs_dice.pdf", bbox_inches="tight"); fig.savefig(out + "fig_fitness_vs_dice.png", dpi=200, bbox_inches="tight")

# main results dot plot
methods = [("Perfect choice (oracle)", .903, .912), ("DP", .700, .784), ("Best box", .694, .775), ("MMAS w/o nudging", .700, .774),
           ("Ours (MMAS+DP seed+ACO$_R$)", .713, .759), ("Ant System", .706, .753), ("GA", .692, .740), ("SA", .703, .727),
           ("MedSAM2 (fair box)", .719, .725), ("PSO", .642, .662), ("Random search", .636, .661), ("nnU-Net alone", .618, .607),
           ("MedSAM + nnU-Net box", .555, .548)]
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for i, (m, a, b) in enumerate(methods):
    y = len(methods) - 1 - i
    ax.plot([a, b], [y, y], color="#dddddd", lw=1.5, zorder=1)
    ax.scatter(a, y, s=24, color=BLUE, edgecolor="white", lw=0.8, zorder=3, marker="o")
    ax.scatter(b, y, s=26, color=ORANGE, edgecolor="white", lw=0.8, zorder=3, marker="s")
ax.set_yticks(range(len(methods))); ax.set_yticklabels([m for m, _, _ in methods][::-1], fontsize=7)
for lab in ax.get_yticklabels():
    if lab.get_text().startswith("Ours"): lab.set_fontweight("bold")
ax.set_xlabel("Mean 3D Dice"); ax.set_xlim(0.5, 0.95); ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
h = [Line2D([], [], marker="o", ls="", color=BLUE, label="Held-out (74)"), Line2D([], [], marker="s", ls="", color=ORANGE, label="Prostate158 (158)")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, frameon=False, fontsize=7)
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
fig.tight_layout(); fig.savefig(out + "fig_main_results.pdf", bbox_inches="tight"); fig.savefig(out + "fig_main_results.png", dpi=200, bbox_inches="tight")
print("ok")
