"""
Builds prostate/v1.1/notebooks/v11_formula_check_dev.ipynb

The "formula check" of Ahmed's surrogate 3D Dice, repeated in the FINAL (v1.1) pipeline:
nnU-Net proposer, C2+ candidates, the same search code as C6 / E1, 12 development scans only.
Every outline's precision is the TRUE one (labels), so this is an upper-limit experiment, not a method.

Run from the repository root:   python prostate/v1.1/Ahmed_notebooks/code/build_v11_formula_check_notebook.py

How it is built (simple on purpose):
  * cells 1-19 of the C6 notebook (setup, inputs, MedSAM, candidates, MedSAM2, search methods) are copied UNCHANGED,
    except the output folder name;
  * new cells add the true-precision fitness (TrueDice), Dinkelbach, the run over the 12 scans and the results.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]          # repository root
C6 = ROOT / "prostate/v1.1/notebooks/v11_c6_dev_comparison.ipynb"
OUT_NB = ROOT / "prostate/v1.1/notebooks/v11_formula_check_dev.ipynb"


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n"))


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip("\n"))


c6 = json.loads(C6.read_text(encoding="utf-8"))

# ------------------------------------------------------------------------------------------------
# Title
# ------------------------------------------------------------------------------------------------
TITLE = r"""
# PheroSAM-3D v1.1: formula check of the surrogate 3D Dice in the final pipeline (12 development scans)

**What this notebook does, in plain words**

Ahmed's surrogate 3D Dice (v1.2 / v1.3) scores a path with

F = 2 · Σ_t p_t · |M_t| / ( Σ_t |M_t| + G )

where p_t is the precision of the outline chosen on slice t and G the true prostate volume. In v1.3 the formula was fed with the **true** precision (labels) and the ant colony beat the exact method (Dinkelbach): **0.851 vs 0.834**, perfect per-slice choice 0.831. That check used the **Phase 2** pipeline (one U-Net proposer, 28 scans).

This notebook repeats the check in the **final v1.1 pipeline**, the one the paper reports:
- nnU-Net (5 folds) proposer, **C2+ candidates** (nnU-Net maps, old U-Net, MedSAM2, neighbour boxes), the same search code as C6 and E1;
- **12 development scans only** (BMC 12/14/21/28, BIDMC 05/06/09/12, HK 42/43/46/49). No held-out scan and no Prostate158 exam is touched;
- the formula gets the **true precision of every outline**, including the outlines the colony creates by nudging boxes. With G = all true prostate voxels of the scan, F is then **exactly the real 3D Dice** of the path (checked on every scan).

**This is an upper-limit experiment, not a method:** it uses the labels. It answers one question: *when the score is right, does the colony beat the exact method in our final pipeline?*

**Methods compared under the true score** (same candidates, same budget of 600 evaluations, 3 seeds for stochastic methods):
Dinkelbach (exact over the candidate boxes), ours (MMAS + Dinkelbach seed + nudging), MMAS without nudging, GA, simulated annealing, random search (all with nudging), and the perfect per-slice choice.
**References under the old score** (must reproduce C6): DP and ours. Also nnU-Net alone, MedSAM + nnU-Net box per slice, MedSAM2 alone.

**How to run on Kaggle**
- Settings → Accelerator: **GPU T4**. Internet: **on** (MedSAM2 code and checkpoint, prostate data).
- Inputs (Add Input → Notebooks): the finished **B1** output (`v1-1-taskb1`, "B1 complete") and **`nic-ph2-step1`**. The C1 v2 output is **not** needed.
- **Save Version → Save & Run All.** Expected: about 45–60 minutes.
- Send back the saved notebook (with outputs) and the output folder `v11_formula_check/`.
"""

cells = [md(TITLE)]

# ------------------------------------------------------------------------------------------------
# C6 cells 1-19, unchanged except the output folder
# ------------------------------------------------------------------------------------------------
for i in range(1, 20):
    c = c6["cells"][i]
    s = "".join(c["source"])
    if i == 3:
        for old in ('"/kaggle/working/v11_c6"', '"./v11_c6"', '"/tmp/v11_c6_tmp"'):
            assert old in s, f"C6 cell 3 changed: {old} not found"
        s = (s.replace('"/kaggle/working/v11_c6"', '"/kaggle/working/v11_formula_check"')
              .replace('"./v11_c6"', '"./v11_formula_check"')
              .replace('"/tmp/v11_c6_tmp"', '"/tmp/v11_formula_check_tmp"'))
    if i == 1:
        s = s + "\n\nCells 1–19 are copied **unchanged** from the C6 notebook (`v11_c6_dev_comparison.ipynb`), except the output folder name."
    cells.append(md(s) if c["cell_type"] == "markdown" else code(s))

# ------------------------------------------------------------------------------------------------
# New cells
# ------------------------------------------------------------------------------------------------
cells.append(md(r"""
## 9 · The surrogate 3D Dice fed with the true precision (Ahmed's `TrueDice`, adapted to the C6 problem)

- `true_precision`: share of an outline's pixels that are prostate (|M ∩ G| / |M|), from the labels.
- `TrueDice.attach(P)` makes every optimiser maximise F instead of the old score. Outlines created later by nudging get their true precision the first time they are seen.
- **Difference from v1.3:** G is the number of true prostate voxels in the **whole scan** (v1.3 used only the window slices). Then F equals the real 3D Dice exactly. The per-slice true area is still used for the colony's "no organ" heuristic, as in v1.3.
- `dinkelbach_idx`: exact maximiser of F over the candidate boxes (Dinkelbach + a separate choice on every slice; Ahmed's code). While `TrueDice` is attached, the colony's DP seed is this Dinkelbach path (as in v1.3).
- `use_old_judge(P)` switches back to the old score.
"""))

cells.append(code(r"""
NONE_FLOOR = 0.02                                     # smallest colony heuristic for "no organ" (as v1.3)

def true_precision(P, rid, t):
    '''Labels: share of the outline's pixels that are prostate (development scans only).'''
    r = P.recs[rid]
    if r.area == 0: return 0.0
    g = P.gt[P.d_of[t]].astype(bool); h, w = r.arr.shape
    return float((r.arr & g[r.y0:r.y0 + h, r.x0:r.x0 + w]).sum()) / r.area

class TrueDice:
    '''Ahmed's surrogate 3D Dice with the TRUE precision. With G = all true voxels, F is the real 3D Dice of the path.'''
    def attach(self, P):
        self.P = P
        self.g_hat = np.array([float(P.gt[d].sum()) for d in P.d_of])   # true area per window slice (colony heuristic only)
        self.G = float(P.gt.sum())                                       # all true prostate voxels of the scan
        self.p_hat = {0: 0.0}
        self.predict([(t, r) for t in range(P.L) for r in P.cand_ids[t] if r])
        P.scorer, P.fitness = self, self.fitness                         # every optimiser now maximises F
        C = np.full(P.C.shape, -np.inf)                                  # colony heuristic: precision; "no organ" from the true area
        for t in range(P.L):
            amax = max([P.recs[r].area for r in P.cand_ids[t] if r] or [1])
            for j, r in enumerate(P.cand_ids[t]):
                if not P.allowed(t, j): continue
                C[t, j] = max(NONE_FLOOR, 1 - self.g_hat[t] / max(amax, 1)) if r == 0 else max(self.p_hat[r], 1e-3)
        P.C = C
        return self

    def predict(self, pairs):
        for t, r in pairs:
            if r not in self.p_hat: self.p_hat[r] = true_precision(self.P, r, t)

    def parts(self, ids):
        P = self.P; ids = np.atleast_2d(ids)
        self.predict([(t, r) for row in ids for t, r in enumerate(row) if r])
        area = np.array([[P.recs[r].area if r else 0 for r in row] for row in ids], float)
        prec = np.array([[self.p_hat[r] for r in row] for row in ids])
        dice = 2 * (prec * area).sum(1) / np.maximum(area.sum(1) + self.G, 1e-6)
        return dict(dice=dice, F=dice)

    def fitness(self, ids): return self.parts(ids)["F"]

def dinkelbach_idx(P, iters=30):
    '''Exact maximiser of F over the candidate boxes: max N/D by repeatedly maximising N - lam*D,
    which is a separate choice on every slice (Ahmed's v1.3 code).'''
    s = P.scorer; lam, idx = 0.0, None
    for _ in range(iters):
        idx = np.array([int(np.argmax([(-np.inf if not P.allowed(t, j) else
                                        0.0 if r == 0 else (2 * s.p_hat[r] - lam) * P.recs[r].area)
                                       for j, r in enumerate(P.cand_ids[t])])) for t in range(P.L)])
        new = float(s.parts(np.array([P.cand_ids[t][j] for t, j in enumerate(idx)]))["dice"][0])
        if abs(new - lam) < 1e-9: break
        lam = new
    return idx

# While TrueDice is attached, the "DP seed" of the colony is the Dinkelbach path (as in v1.3).
_viterbi_idx = globals().get("_viterbi_idx", dp_viterbi_idx)     # safe if this cell is run twice
def dp_viterbi_idx(P):
    return dinkelbach_idx(P) if getattr(P, "scorer", None) is not None else _viterbi_idx(P)

def dinkelbach_run(P, rng=None, budget=BUDGET):
    tr = Tracker(P, budget); tr.eval(dinkelbach_idx(P)[None]); return tr.result()

def use_old_judge(P):
    '''Back to the old (E1) score: conf + smooth + agree, C2+ candidates.'''
    P.__dict__.pop("fitness", None); P.scorer = None; P.set_c6("old", "C2+")

def emb_decoder(v, emb):                                  # C6, unchanged
    H, W_ = v["gt"].shape[1:]
    return lambda d, boxes: medsam_decode(emb[d], boxes, H, W_)

print("TrueDice, Dinkelbach and the old-score switch are ready.")
"""))

cells.append(md(r"""
## 10 · Rules written before running, then the run over the 12 development scans

**Reproducibility check (old score):** DP and ours with the old score must give C6's numbers on the same 12 scans (DP 0.729, ours 0.741, both C2+). A difference above 0.005 is printed as a warning (GPU arithmetic can differ slightly).

**Exactness check:** on every scan, F of the Dinkelbach path must equal its real 3D Dice (difference < 1e-6). If not, the notebook stops (a bug).

**How the result is reported (written before running, 8 December 2026):** the primary comparison is ours − Dinkelbach under the true score (mean over the 12 scans, each scan averaged over 3 seeds; paired bootstrap 95% CI, 10,000 resamples).
- **CI above 0:** the paper may write "with a correct score, the colony beats the exact method in our final pipeline".
- **Mean above 0, CI includes 0:** "the colony is at least as good as the exact method; the gain is not certain on 12 scans".
- **Mean 0 or below:** the Phase 2 result (0.851 vs 0.834) does **not** reproduce in the v1.1 pipeline, and Section 6.2 of the paper must say so.
- Secondary (reported, no rule): ours vs the perfect per-slice choice; ours vs MMAS without nudging (what nudging adds); ours vs GA / SA / random search (is it the colony or just any search with nudging?).

Results are saved after every scan.
"""))

cells.append(code(r"""
TRUE_METHODS = {"Dinkelbach (exact, no nudging)": lambda P, rng: dinkelbach_run(P),
                "ours (MMAS + Dinkelbach seed + nudging)": lambda P, rng: colony(P, rng),
                "MMAS without nudging": lambda P, rng: colony(P, rng, refine=False),
                "GA (+ nudging)": lambda P, rng: genetic_algorithm(P, rng),
                "simulated annealing (+ nudging)": lambda P, rng: simulated_annealing(P, rng),
                "random search (+ nudging)": lambda P, rng: random_search(P, rng)}
OLD_METHODS = {"DP": lambda P, rng: dp_viterbi(P),
               "ours (MMAS + DP seed + nudging)": lambda P, rng: colony(P, rng)}
DETERMINISTIC = {"Dinkelbach (exact, no nudging)", "DP"}
OURS_TRUE, DK = "ours (MMAS + Dinkelbach seed + nudging)", "Dinkelbach (exact, no nudging)"

def run_methods(P, methods, judge, k, rows):
    for name, fn in methods.items():
        for sd in ([0] if name in DETERMINISTIC else SEEDS):
            tm = time.time(); r = fn(P, np.random.default_rng(sd)); fs, ms = false_missed(P, r["ids"])
            rows.append(dict(site=k[0], case=k[1], judge=judge, method=name, seed=sd, dice=dice3d(P.ids_to_mask(r["ids"]), P.gt),
                             fitness=r["f"], false_slices=fs, missed_slices=ms, calls=r["calls"], evals=r["evals"],
                             seconds=time.time() - tm))

t0 = time.time(); ROWS, REF = [], []
for k in dev_list:
    ts = time.time()
    v = get_vol(*k); m2 = medsam2_for(v)
    P = VolumeProblemC6(v, emb_decoder(v, v["emb"]), m2); P.set_c6("old", "C2+")
    gt_on = v["gt"].any((1, 2))
    ref = dict(site=k[0], case=k[1], nnunet_alone=dice3d(v["prob"] > 0.5, v["gt"]),
               medsam_nnunet_box=dice3d(medsam_nnunet_box(v), v["gt"]),
               medsam2_alone=dice3d(m2["segs"], v["gt"]) if m2 is not None else 0.0,
               perfect_choice=dice3d(P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]), P.gt),
               window_slices=P.L, gland_slices=int(gt_on.sum()),
               window_covers_gland=float(gt_on[P.d_of].sum() / max(gt_on.sum(), 1)), mean_cands=float(np.mean(P.n - 1)))
    run_methods(P, OLD_METHODS, "old", k, ROWS)                       # 1) the old (E1) score: reproduces C6
    TrueDice().attach(P)                                              # 2) the true-precision formula
    ids = P.resolve(dinkelbach_idx(P)[None])[0]
    gap = abs(float(P.fitness(ids[None])[0]) - dice3d(P.ids_to_mask(ids), P.gt))
    assert gap < 1e-6, f"{k}: F of the Dinkelbach path differs from its real 3D Dice by {gap:.2e} (bug)"
    ref["exactness_gap"] = gap
    run_methods(P, TRUE_METHODS, "true", k, ROWS)
    REF.append(ref)
    v.pop("emb", None); P.decode_fn = None; del P, v, m2
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(ROWS).to_csv(OUT / "formula_check_per_run.csv", index=False)
    pd.DataFrame(REF).to_csv(OUT / "formula_check_reference_per_scan.csv", index=False)
    R = pd.DataFrame([r for r in ROWS if (r["site"], r["case"]) == k])
    m = lambda j, n: R[(R.judge == j) & (R.method == n)].dice.mean()
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s | old: DP {m('old', 'DP'):.3f}, ours {m('old', 'ours (MMAS + DP seed + nudging)'):.3f} | "
          f"true: Dinkelbach {m('true', DK):.3f}, ours {m('true', OURS_TRUE):.3f} | perfect choice {ref['perfect_choice']:.3f}")
RUNS, REF = pd.DataFrame(ROWS), pd.DataFrame(REF)
print(f"All {len(REF)} scans done in {(time.time() - t0) / 60:.1f} min")
"""))

cells.append(md(r"""
## 11 · Results

Per method: mean 3D Dice over the 12 scans (each scan averaged over its seeds), false and missed slices, evaluations, seconds per run. Then ours (true score) against every other method: mean difference, paired bootstrap 95% CI, Wilcoxon p (Holm-corrected), scans better / worse. 12 scans give little statistical power; these are development numbers, reported as an upper-limit check.
"""))

cells.append(code(r"""
def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

RUNS["label"] = RUNS.method + " [" + RUNS.judge + " score]"
scan = RUNS.groupby(["label", "site", "case"]).agg(dice=("dice", "mean"), fitness=("fitness", "mean"), false_slices=("false_slices", "mean"),
                                                   missed_slices=("missed_slices", "mean")).reset_index()
for col, label in [("perfect_choice", "perfect per-slice choice (C2+)"), ("medsam2_alone", "MedSAM2 alone (fair)"),
                   ("nnunet_alone", "nnU-Net alone"), ("medsam_nnunet_box", "MedSAM + nnU-Net box per slice")]:
    scan = pd.concat([scan, REF[["site", "case", col]].rename(columns={col: "dice"}).assign(label=label)], ignore_index=True)
TAB = scan.groupby("label").agg(dice=("dice", "mean"), dice_sd=("dice", "std"), false_slices=("false_slices", "mean"),
                                missed_slices=("missed_slices", "mean")).join(
      RUNS.groupby("label").agg(evals=("evals", "mean"), seconds=("seconds", "mean"))).sort_values("dice", ascending=False)
pd.set_option("display.width", 220)
print(TAB.round(3).to_string())

wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice")
OURS_L, DK_L = f"{OURS_TRUE} [true score]", f"{DK} [true score]"
others = [c for c in wide.columns if c != OURS_L]
CMP = []
for m in others:
    d = (wide[OURS_L] - wide[m]).values
    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    lo, hi = boot_ci(d)
    CMP.append(dict(other=m, ours_minus_it=d.mean(), ci_low=lo, ci_high=hi, p=p, better_on=int((d > 0).sum()), worse_on=int((d < 0).sum())))
CMP = pd.DataFrame(CMP).sort_values("p").reset_index(drop=True)
run = 0.0; holm = []
for i, p in enumerate(CMP.p):
    run = max(run, min(1.0, p * (len(CMP) - i))); holm.append(run)
CMP["p_holm"] = holm
print("\nOurs (true score) minus each method:")
print(CMP.round(4).to_string(index=False))
print("\nPer hospital (mean 3D Dice):")
print(scan.pivot_table(index="label", columns="site", values="dice").round(3).loc[TAB.index].to_string())

# ---- the rules written before running ----
old_dp = TAB.loc["DP [old score]", "dice"]; old_ours = TAB.loc["ours (MMAS + DP seed + nudging) [old score]", "dice"]
for name, got, want in [("DP, old score", old_dp, 0.729), ("ours, old score", old_ours, 0.741)]:
    flag = "OK" if abs(got - want) <= 0.005 else "WARNING: differs from C6 by more than 0.005"
    print(f"Reproducibility: {name} {got:.3f} vs C6 {want:.3f} -> {flag}")
print(f"Exactness: largest |F - real 3D Dice| of the Dinkelbach path over the scans = {REF.exactness_gap.max():.1e}")
row = CMP[CMP.other == DK_L].iloc[0]
if row.ci_low > 0:
    VERDICT = "CI above 0: with a correct score, the colony beats the exact method in the final pipeline."
elif row.ours_minus_it > 0:
    VERDICT = "Mean above 0 but the CI includes 0: the colony is at least as good as the exact method; the gain is not certain on 12 scans."
else:
    VERDICT = "Mean 0 or below: the Phase 2 result does NOT reproduce in the v1.1 pipeline (Section 6.2 must say so)."
print(f"\nPRIMARY: ours {TAB.loc[OURS_L, 'dice']:.3f} vs Dinkelbach {TAB.loc[DK_L, 'dice']:.3f} | "
      f"difference {row.ours_minus_it:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}], better on {row.better_on}/{len(wide)} -> {VERDICT}")
print(f"Context: perfect per-slice choice {TAB.loc['perfect per-slice choice (C2+)', 'dice']:.3f} | "
      f"Phase 2 check (28 scans): colony 0.851, Dinkelbach 0.834, perfect choice 0.831")
"""))

cells.append(md(r"""
## 12 · Figure and saved files

| File | What it is |
| --- | --- |
| `formula_check_per_run.csv` | every run: scan, score (old / true), method, seed, Dice, fitness, false / missed slices, evaluations, time |
| `formula_check_reference_per_scan.csv` | nnU-Net alone, MedSAM + nnU-Net box, MedSAM2, perfect choice, window coverage, exactness check |
| `formula_check_methods.csv`, `formula_check_comparisons.csv` | the two results tables |
| `formula_check_info.json`, `summary.md` | settings, verdict, main numbers |
"""))

cells.append(code(r"""
TAB.to_csv(OUT / "formula_check_methods.csv"); CMP.to_csv(OUT / "formula_check_comparisons.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 6))
ms = TAB.index.tolist()
cols = ["#2a78d6" if m == OURS_L else "#1baf7a" if m.startswith("perfect") else "#eb6834" if "[true score]" in m else "#8f8e88" for m in ms]
ax.barh(range(len(ms)), TAB.dice, xerr=TAB.dice_sd / np.sqrt(len(wide)), color=cols)
ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0.3, 1.0)
ax.set_xlabel("mean 3D Dice, 12 development scans (bars: ±1 standard error)")
ax.set_title("Formula check in the v1.1 pipeline: true-precision score (orange/blue) vs old score (grey)")
fig.tight_layout(); fig.savefig(OUT / "figures" / "formula_check_methods.png", dpi=110, bbox_inches="tight"); plt.show()

info = dict(task="formula check (true precision), v1.1 pipeline, development scans", b1_output=str(B1), step1_output=str(S1),
            device=str(DEVICE), medsam_ckpt=str(ckpt), medsam2_sha256=MEDSAM2_SHA, medsam2_code=MEDSAM2_COMMIT,
            candidates="C2+", seeds=SEEDS, budget=BUDGET, scans=[list(k) for k in dev_list],
            G="all true prostate voxels of the scan (F = real 3D Dice)", none_floor=NONE_FLOOR,
            methods=TAB.reset_index().to_dict("records"), comparisons=CMP.to_dict("records"), verdict=VERDICT,
            reproducibility=dict(dp_old=float(old_dp), ours_old=float(old_ours), c6_dp=0.729, c6_ours=0.741),
            minutes=round((time.time() - T_START) / 60, 1))
(OUT / "formula_check_info.json").write_text(json.dumps(info, indent=1, default=float))
lines = ["# Formula check (true precision) in the v1.1 pipeline: 12 development scans", "",
         f"- Ours (MMAS + Dinkelbach seed + nudging), true score: {TAB.loc[OURS_L, 'dice']:.3f}",
         f"- Dinkelbach (exact), true score: {TAB.loc[DK_L, 'dice']:.3f}",
         f"- Perfect per-slice choice: {TAB.loc['perfect per-slice choice (C2+)', 'dice']:.3f}",
         f"- Old score: DP {old_dp:.3f}, ours {old_ours:.3f} (C6: 0.729, 0.741)",
         f"- Ours − Dinkelbach: {row.ours_minus_it:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}], better on {row.better_on}/{len(wide)}",
         f"- Verdict (rule written before running): {VERDICT}", "", "## All methods", "", TAB.round(3).to_string(), "",
         "## Ours (true score) minus each method", "", CMP.round(4).to_string(index=False)]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {info['minutes']} min on {DEVICE}")
"""))

nb = dict(cells=cells, metadata=c6.get("metadata", {}), nbformat=4, nbformat_minor=5)
OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {OUT_NB.relative_to(ROOT)} ({len(cells)} cells)")
