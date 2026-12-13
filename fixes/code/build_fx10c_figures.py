"""
Builds fx10c, a picture notebook for the paper (visualisation only; no rule, nothing is chosen or changed):

  fixes/notebooks/fx10c_test_figures.ipynb   redoes the frozen fx10 method on 5 chosen test scans and draws the outlines

It reuses the frozen fx10a cells (setup, test set, DA5 proposer with the fallback window, Part A, score with DV, V1) through
build_fx10_notebooks / build_nic_notebooks / build_fx12_notebook, so the masks are made exactly as in the one-shot test.
The recomputed Dice of every drawn mask is checked against the fx10 test files.
Run from the repository root:   python fixes/code/build_fx10c_figures.py
"""
import io
import sys
import contextlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):                 # importing rebuilds the fx10 notebooks (byte-identical)
    from build_fx10_notebooks import TEST_CODE, TEST_DA5, MODEL_T, V1_T
    from build_nic_notebooks import md, code, save, setup_cells, SETTINGS_FX4, NIC_SET11, MEDSAM2_RUNS, PART_A, SCORE_DV
    from build_fx12_notebook import V1_HELPERS

TITLE = r"""
# PheroSAM-3D fixes, notebook 10c: pictures of the final test (5 test scans)

**What this is:** a **visualisation only**. The one-shot test (fx10, rules F18 amendment 2) is finished and its numbers are final. This notebook changes nothing and chooses nothing. It redoes the **frozen** fx10 method on 5 test scans and draws the prostate outlines:
- the true outline (green);
- nnU-Net (yellow);
- MedSAM with nnU-Net's box (orange);
- MedSAM2 with one prompt (blue);
- **ours: surrogate Dice + DV (red)**.

The fx10 test saved only scores, not masks, so the masks are recomputed here with the same code. **Check:** the notebook compares the Dice of every drawn mask with the fx10 test files and prints the difference (it should be 0).

**The 5 scans** (picked from the fx10 per-scan results):

| Scan | Why | Ours | MedSAM2 | nnU-Net |
|---|---|---|---|---|
| I2CVB Case17 | our biggest win | 0.684 | 0.247 | 0.377 |
| BMC Case07 | a typical case | 0.892 | 0.850 | 0.868 |
| HK Case40 | typical, nnU-Net struggles | 0.864 | 0.826 | 0.567 |
| BIDMC Case04 | a failure for us: MedSAM2 is better; nnU-Net finds nothing (fallback window) | 0.737 | 0.801 | 0.000 |
| BIDMC Case03 | our lowest Dice (nnU-Net is better here) | 0.590 | 0.462 | 0.854 |

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs:
  - `v1-1-taskb1`;
  - `nic-ph2-step1`;
  - **the finished fx10_0 notebook** (as fx10a).
- Save & Run All. About 15–20 min (Part A on the 60 RUNMC scans takes most of it).
- **Output:** `fx10c_figures/figures/*.png` (the paper figure and one detail figure per scan), plus `masks.npz` and `dice_check.csv`.
- **If the images look rotated or flipped,** change `ROT` / `FLIP` in the first code cell and run only the last cell again.
"""

FIG_SET = r"""
# ---- fx10c settings (visualisation only) ----
FIG_SCANS = [("I2CVB", "Case17"), ("BMC", "Case07"), ("HK", "Case40"), ("BIDMC", "Case04"), ("BIDMC", "Case03")]
ROT, FLIP = 0, False          # display only: np.rot90 by ROT x 90 degrees, then flip left-right if FLIP
"""

TEST_FIG = TEST_CODE + r"""
assert all(k in TEST_FINAL for k in FIG_SCANS), "a figure scan is not in the 64-scan test set"
dev_list = list(FIG_SCANS)     # the "dev" role = the 5 figure scans (they never train anything)
print("Figure scans:", dev_list)
""" + TEST_DA5[TEST_DA5.index("def find_da5():"):]

FIG_RUN = V1_HELPERS + r"""
# ---- recompute the masks with the frozen method, and check them against the fx10 test ----
EXPECTED = {('I2CVB', 'Case17', 'ours (surrogate Dice + DV)'): 0.6836, ('I2CVB', 'Case17', 'MedSAM2 (one prompt)'): 0.2469,
            ('I2CVB', 'Case17', 'nnU-Net (DA5)'): 0.3769, ('I2CVB', 'Case17', 'MedSAM + nnU-Net box'): 0.3673,
            ('BMC', 'Case07', 'ours (surrogate Dice + DV)'): 0.8918, ('BMC', 'Case07', 'MedSAM2 (one prompt)'): 0.8499,
            ('BMC', 'Case07', 'nnU-Net (DA5)'): 0.8677, ('BMC', 'Case07', 'MedSAM + nnU-Net box'): 0.8357,
            ('HK', 'Case40', 'ours (surrogate Dice + DV)'): 0.8643, ('HK', 'Case40', 'MedSAM2 (one prompt)'): 0.8259,
            ('HK', 'Case40', 'nnU-Net (DA5)'): 0.5666, ('HK', 'Case40', 'MedSAM + nnU-Net box'): 0.5264,
            ('BIDMC', 'Case04', 'ours (surrogate Dice + DV)'): 0.737, ('BIDMC', 'Case04', 'MedSAM2 (one prompt)'): 0.8011,
            ('BIDMC', 'Case04', 'nnU-Net (DA5)'): 0.0, ('BIDMC', 'Case04', 'MedSAM + nnU-Net box'): 0.0,
            ('BIDMC', 'Case03', 'ours (surrogate Dice + DV)'): 0.5898, ('BIDMC', 'Case03', 'MedSAM2 (one prompt)'): 0.4625,
            ('BIDMC', 'Case03', 'nnU-Net (DA5)'): 0.8543, ('BIDMC', 'Case03', 'MedSAM + nnU-Net box'): 0.7882}   # fx10a references_per_scan
OURS = "ours (surrogate Dice + DV)"
SHOW = ["nnU-Net (DA5)", "MedSAM + nnU-Net box", "MedSAM2 (one prompt)", OURS]
COLORS = {"ground truth": "#00c000", "nnU-Net (DA5)": "#ffd000", "MedSAM + nnU-Net box": "#ff8a00", "MedSAM2 (one prompt)": "#2a78d6", OURS: "#e8132b"}
FIG_DIR = OUT / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA, CHECK = {}, []
for k in FIG_SCANS:
    P, M = DEV_P[k], DEV_M[k]; v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"])
    v1_score(0.0).attach(P); m_dv, _ = dv_mask(P)
    zero = np.zeros(P.gt.shape, bool)
    masks = {"ground truth": P.gt.astype(bool), "nnU-Net (DA5)": v["da5"] > 0.5,
             "MedSAM + nnU-Net box": np.asarray(medsam_nnunet_box(dict(v, prob=v["da5"])), bool),
             "MedSAM2 (one prompt)": M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else zero, OURS: m_dv.astype(bool)}
    DATA[k] = dict(img=v["img255"].copy(), masks=masks, lead=v["lead"], spacing=v["spacing"])
    for lab in SHOW:
        d = dice3d(masks[lab], P.gt); e = EXPECTED[(k[0], k[1], lab)]
        CHECK.append(dict(site=k[0], case=k[1], method=lab, dice_now=round(d, 4), dice_in_fx10=e, difference=round(d - e, 4)))
    v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
CHECK = pd.DataFrame(CHECK); CHECK.to_csv(OUT / "dice_check.csv", index=False)
pd.set_option("display.width", 200); print(CHECK.to_string(index=False))
mx = CHECK.difference.abs().max()
print(f"Largest difference to the fx10 test: {mx:.4f} -> " + ("OK: the pictures show exactly the tested masks" if mx < 0.002
      else "WARNING: a recomputed mask differs from the test; report this before using the figure"))
np.savez_compressed(OUT / "masks.npz", **{f"{s}_{c}__{lab.split(' ')[0]}": m for (s, c), d in DATA.items() for lab, m in d["masks"].items()})
"""

FIG_DRAW = r"""
def show(a):
    a = np.rot90(a, ROT)
    return a[:, ::-1] if FLIP else a

def crop_box(masks, z, pad=25):
    on = np.zeros_like(masks["ground truth"][z])
    for m in masks.values(): on |= m[z]
    if not on.any(): return slice(None), slice(None)
    ys, xs = np.where(show(on)); H, W = show(on).shape
    return slice(max(ys.min() - pad, 0), min(ys.max() + pad, H)), slice(max(xs.min() - pad, 0), min(xs.max() + pad, W))

def draw(ax, img, m_gt, m, color, z, box, title):
    ax.imshow(show(img[z])[box], cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
    ax.contour(show(m_gt[z].astype(float))[box], [0.5], colors=[COLORS["ground truth"]], linewidths=1.6)
    if m is not None and m[z].any(): ax.contour(show(m[z].astype(float))[box], [0.5], colors=[color], linewidths=1.6)
    ax.set_title(title, fontsize=8)

dice_of = {(r.site, r.case, r.method): r.dice_now for r in CHECK.itertuples()}
# ---- Figure A (paper): one row per scan, the middle gland slice; green = truth, colour = method ----
fig, axes = plt.subplots(len(FIG_SCANS), 1 + len(SHOW), figsize=(2.4 * (1 + len(SHOW)), 2.5 * len(FIG_SCANS)))
for i, k in enumerate(FIG_SCANS):
    d = DATA[k]; gt = d["masks"]["ground truth"]; zs = np.where(gt.any((1, 2)))[0]; z = int(zs[len(zs) // 2]); box = crop_box(d["masks"], z)
    draw(axes[i, 0], d["img"], gt, None, None, z, box, f"{k[0]} {k[1]}\nMRI + true outline")
    for j, lab in enumerate(SHOW):
        draw(axes[i, j + 1], d["img"], gt, d["masks"][lab], COLORS[lab], z, box, f"{lab}\nDice {dice_of[(k[0], k[1], lab)]:.3f} (3D)")
fig.suptitle("Final test: true outline (green) vs each method (colour), middle slice of the gland", fontsize=10)
fig.tight_layout(); fig.savefig(FIG_DIR / "test_examples_paper.png", dpi=200, bbox_inches="tight"); plt.show()

# ---- Figure B (one per scan): three slices (apex side, middle, base side) with every outline overlaid ----
from matplotlib.lines import Line2D
for k in FIG_SCANS:
    d = DATA[k]; gt = d["masks"]["ground truth"]; zs = np.where(gt.any((1, 2)))[0]
    picks = [int(zs[int(f * (len(zs) - 1))]) for f in (0.15, 0.5, 0.85)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    for ax, z, name in zip(axes, picks, ["first third", "middle", "last third"]):
        box = crop_box(d["masks"], z); ax.imshow(show(d["img"][z])[box], cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
        for lab in ["ground truth"] + SHOW:
            m = d["masks"][lab]
            if m[z].any(): ax.contour(show(m[z].astype(float))[box], [0.5], colors=[COLORS[lab]], linewidths=2.2 if lab in ("ground truth", OURS) else 1.2)
        ax.set_title(f"slice {z} ({name})", fontsize=9)
    handles = [Line2D([0], [0], color=COLORS[l], lw=2) for l in ["ground truth"] + SHOW]
    labels = ["ground truth"] + [f"{l} ({dice_of[(k[0], k[1], l)]:.3f})" for l in SHOW]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{k[0]} {k[1]}  (lead map: {d['lead']}; 3D Dice in brackets)", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG_DIR / f"test_{k[0]}_{k[1]}.png", dpi=170, bbox_inches="tight"); plt.show()
print("Saved:", sorted(p.name for p in FIG_DIR.glob("*.png")))
"""

cells = [md(TITLE), code(FIG_SET)] + setup_cells("fx10c_figures") + [
    md("## 9 · Settings: fx4's (unchanged) and the NIC ones (DV allowed, as fx10a)"), code(SETTINGS_FX4), code(NIC_SET11),
    md("## 10 · The test set, the 5 figure scans, and the DA5 proposer with the fallback window (fx10a, unchanged)"), code(TEST_FIG),
    md("## 11 · MedSAM2 from 3 key slices (fx4, unchanged)"), code(MEDSAM2_RUNS),
    md("## 12 · Part A: problems, features, the bank (as fx10a)"), code(PART_A),
    md("## 13 · Part B: the score F with DV, and the precision models V0 / V1 (as fx10a)"), code(SCORE_DV), code(MODEL_T), code(V1_T),
    md("## 14 · Recompute the masks with the frozen method, and check their Dice against the fx10 test"), code(FIG_RUN),
    md("## 15 · Draw the figures"), code(FIG_DRAW)]
save(cells, "fx10c_test_figures.ipynb")
