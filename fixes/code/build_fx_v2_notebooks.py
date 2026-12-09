"""
Builds the second round of `fixes` notebooks (rules: fixes/FIXES_LOG.md, entry F3, written before running):

  fx4_main_v2.ipynb        GPU  fx1 + every improvement from the review of fx2/fx3 (C3 candidates, candidate-set limit,
                                fair starts, beam search, equal tuning, HD95 / gland thirds / failures, effect-size gate)
  fx5_prompt_search.ipynb  GPU  the colony's real job: choosing MedSAM2's prompts (key slices + boxes), an expensive
                                black box no exact method can solve; needs the finished fx1 (or fx4) output as an input
  fx2b_domain_gap.ipynb    CPU  nnU-Net at RUNMC (real 3D Dice, out-of-fold) vs at the new hospitals (development scans)
  fx6_nnunet_strong.ipynb  GPU  a stronger proposer baseline: nnU-Net with heavy augmentation (DA5) or 3d_fullres

fx1 (already running on Kaggle) is NOT changed: fx4 and fx5 are built from the fx1 notebook file by checked text
replacements (every replacement must match exactly once, or the script stops).
Run from the repository root:   python fixes/code/build_fx_v2_notebooks.py
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "fixes" / "notebooks"


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n"))


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip("\n"))


def src(cell):
    return "".join(cell["source"])


def patch(s, old, new):
    assert s.count(old) == 1, f"expected exactly 1 match for: {old[:90]!r}"
    return s.replace(old, new)


def save(cells, meta, name):
    nb = dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=5)
    (NB_DIR / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote fixes/notebooks/{name} ({len(cells)} cells)")


FX1 = json.loads((NB_DIR / "fx1_main_dev.ipynb").read_text(encoding="utf-8"))
META = FX1["metadata"]
B1 = json.loads(subprocess.run(["git", "-C", str(ROOT), "show", "phase-2:prostate/v1.1/notebooks/v11_step1_nnunet_prostate.ipynb"],
                               capture_output=True, text=True, encoding="utf-8", check=True).stdout)


def fx1_cell(marker):
    hits = [c for c in FX1["cells"] if marker in src(c)]
    assert len(hits) == 1, f"{len(hits)} fx1 cells contain {marker!r}"
    return src(hits[0])


def setup_cells(out_name):
    """fx1 cells 1-19 (the C6 setup: data, MedSAM, MedSAM2, candidates, Phase 2 search code) with a new output folder."""
    cells = []
    for c in FX1["cells"][1:20]:
        s = src(c)
        if '"/kaggle/working/fx1_main"' in s:
            s = patch(s, '"/kaggle/working/fx1_main"', f'"/kaggle/working/{out_name}"')
            s = patch(s, '"./fx1_main"', f'"./{out_name}"')
            s = patch(s, '"/tmp/fx1_tmp"', f'"/tmp/{out_name}_tmp"')
        cells.append(md(s) if c["cell_type"] == "markdown" else code(s))
    return cells


# Shared additions (fx4 and fx5): more measures and a helper to change settings for a while.
MEASURES = r"""
# ---- added in fx4 / fx5 (written before running, entry F3) ----
NEW_SRC = {"medsam2run", "medsam2runbox", "location"}   # C3 sources; switched off for the old judge (= E1's C2+)
MIN_GAIN, MIN_BETTER = 0.01, 8                          # final gates: >= +0.01 mean Dice and better on >= 8 of 12 scans
BEAM_W = 600                                            # beam search width
TUNE_SCANS = 10                                         # weakened RUNMC scans for the equal tuning (2 per fold)

def hd95(a, b, sp):
    '''95th percentile of the surface distances in mm (both directions). NaN if one mask is empty.'''
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any(): return np.nan
    ix = np.where(a | b); lo = [max(int(i.min()) - 3, 0) for i in ix]; hi = [int(i.max()) + 4 for i in ix]
    a, b = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]   # crop: faster
    sa, sb = a ^ ndimage.binary_erosion(a), b ^ ndimage.binary_erosion(b)                       # surfaces
    da = ndimage.distance_transform_edt(~sb, sampling=sp)[sa]; db = ndimage.distance_transform_edt(~sa, sampling=sp)[sb]
    return float(np.percentile(np.r_[da, db], 95))

def measures(mask, gt, sp):
    '''3D Dice, HD95 (mm), Dice in each third of the gland (first / middle / last third of its slices), false and missed slices.'''
    m, g = np.asarray(mask, bool), np.asarray(gt, bool)
    out = dict(dice=dice3d(m, g), hd95=hd95(m, g, sp), third1=np.nan, third2=np.nan, third3=np.nan)
    on = np.where(g.any((1, 2)))[0]
    if len(on) >= 3:
        for i, part in enumerate(np.array_split(on, 3)):
            out[f"third{i + 1}"] = dice3d(m[part[0]:part[-1] + 1], g[part[0]:part[-1] + 1])
    out["false_slices"] = int((m.any((1, 2)) & ~g.any((1, 2))).sum()); out["missed_slices"] = int((~m.any((1, 2)) & g.any((1, 2))).sum())
    return out

class use_globals:
    '''Temporarily change search settings (used by the equal tuning).'''
    def __init__(self, cfg): self.cfg, self.old = cfg, {}
    def __enter__(self):
        for k, v in self.cfg.items(): self.old[k] = globals()[k]; globals()[k] = v
    def __exit__(self, *a):
        for k, v in self.old.items(): globals()[k] = v

def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def compare(wide, ours):
    '''Ours minus every other column: mean, paired bootstrap 95 % CI, Wilcoxon + Holm, scans better / worse.'''
    rows = []
    for m in [c for c in wide.columns if c != ours]:
        d = (wide[ours] - wide[m]).dropna().values
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        lo, hi = boot_ci(d)
        rows.append(dict(other=m, ours_minus_it=d.mean(), ci_low=lo, ci_high=hi, p=p, better_on=int((d > 0).sum()), worse_on=int((d < 0).sum())))
    out = pd.DataFrame(rows).sort_values("p").reset_index(drop=True); run, holm = 0.0, []
    for i, p in enumerate(out.p):
        run = max(run, min(1.0, p * (len(out) - i))); holm.append(run)
    out["p_holm"] = holm
    return out

def gate(cmp, other, n_scans, need_better=True):
    r = cmp[cmp.other == other].iloc[0]
    ok = bool(r.ours_minus_it >= MIN_GAIN and r.ci_low > 0 and (r.better_on >= MIN_BETTER or not need_better))
    print(f"GATE vs {other}: {r.ours_minus_it:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], better on {r.better_on}/{n_scans} -> {'PASS' if ok else 'FAIL'}")
    return ok

MEAS = ["dice", "hd95", "third1", "third2", "third3", "false_slices", "missed_slices"]
def method_table(scan):
    '''One row per method: mean Dice, HD95, Dice per gland third, scans below 0.5, false / missed slices, Dice per hospital.'''
    tab = scan.groupby("label").agg(dice=("dice", "mean"), dice_sd=("dice", "std"), hd95_median=("hd95", "median"),
                                    hd95_mean=("hd95", "mean"), third1=("third1", "mean"), third2=("third2", "mean"),
                                    third3=("third3", "mean"), below_05=("dice", lambda x: int((x < 0.5).sum())),
                                    false_slices=("false_slices", "mean"), missed_slices=("missed_slices", "mean"))
    return tab.join(scan.pivot_table(index="label", columns="site", values="dice"))
"""

# =================================================================================================
# fx4: the improved main experiment
# =================================================================================================
FX4_TITLE = r"""
# PheroSAM-3D fixes, notebook 4: the improved main experiment (12 development scans)

**fx1 with every improvement from the review of fx2 and fx3** (rules: `fixes/FIXES_LOG.md`, entry F3, written before running). Same three parts as fx1 (bank → new score → methods). What changes, and why:

1. **Candidates C3** (fx3: the candidates, not the search, limit scans such as BIDMC Case12): C2+ plus the outlines and boxes of the **other two MedSAM2 runs** (25 % and 75 % key slices) and the **RUNMC location boxes** on every slice. The old-judge references still use exactly E1's C2+.
2. **Candidate-set limit** (fx3: the true-precision Dinkelbach path, 0.891, is the best 3D path among the candidates; the per-slice perfect choice is lower): reported for C2+ and C3.
3. **Fair starts** (fx3: GA / SA / random search started far away and drew 7–9 false slices): GA, SA and PSO start from the DV path, like the hybrid and the per-slice colony.
4. **Beam search** (width 600) added as a deterministic baseline.
5. **Equal tuning:** every stochastic optimiser gets the same 6 configurations, tried on 10 weakened RUNMC scans; the one with the highest mean score F is used.
6. **More measures:** HD95 (mm), Dice per gland third, scans below 0.5 Dice, MedSAM calls, time.
7. **Effect-size gates** (fx3's rule "CI > 0" passed with only +0.001): every gate needs **≥ +0.01** mean Dice, the CI above 0 and better on **≥ 8 of 12** scans.
8. **After fx1 (entry F5):** the score settings are chosen leave-one-hospital-out on the development scans (fx1's RUNMC choice gave no signal); a diagnostic swaps in the true precision / true volume to show which guess is wrong; the **primary claim** is the new score (exhaustive-extent DV) against MedSAM2 fair, MedSAM2 vote and old DP, and the hybrid colony against exhaustive-extent DV is **secondary** (fx1 and fx3: a tie).

**How to run on Kaggle:** GPU T4, Internet on; inputs `v1-1-taskb1` and `nic-ph2-step1` (as fx1); Save & Run All. Time not measured; estimate 5–8 hours (C3 has more candidates than C2+, plus the tuning). If Kaggle's 12-hour limit is a risk, set `SEEDS_FX = [0, 1, 2]` in section 9 before running and log it. Send back the saved notebook and the folder `fx4_main/`.
"""

cells4 = [md(FX4_TITLE)] + setup_cells("fx4_main")
for c in FX1["cells"][20:]:
    s = src(c)
    if c["cell_type"] == "markdown":
        if "## 16 · Part C: run" in s or "## 17 · Results" in s or "## 18 · Saved files" in s:
            continue                                         # replaced by fx4's own sections below
        cells4.append(md(s)); continue
    if "def run_all(" in s or "def boot_ci(" in s or 'TAB.to_csv(OUT / "fx1_methods.csv")' in s:
        continue                                             # replaced by fx4's own cells below
    if "SEEDS_FX = [0, 1, 2, 3, 4]" in s:
        s += "\n" + MEASURES
    if "def build_problem(v, M):" in s:
        s = patch(s, "def build_problem(v, M):", r"""def add_c3(P, M):
    '''C3 = C2+ plus, on every window slice: the other two MedSAM2 runs' outlines (as they are) and their boxes
    (decoded by MedSAM), and the RUNMC location boxes. Same duplicate rule as C6 (box IoU > 0.9 = same box).'''
    pri = prior_boxes(P.H, P.W, P.spacing)
    for t, d in enumerate(P.d_of):
        have = [b for b in P.cand_boxes[t][1:] if b is not None]; boxes, srcs, own = [], [], []
        for i, r in enumerate(M["runs"] if M is not None else []):
            if i == FAIR_I or not r["segs"][d].any(): continue
            seg = r["segs"][d].astype(bool); own.append((i, seg, float(r["stab"][d])))
            b = bbox(seg, 0, (P.H, P.W))
            if all(box_iou(b, o) <= 0.9 for o in have + boxes): boxes.append(b); srcs.append("medsam2runbox")
        for b in pri:
            if all(box_iou(b, o) <= 0.9 for o in have + boxes): boxes.append(b); srcs.append("location")
        if boxes:
            P.cand_ids[t] += P.lookup(t, boxes); P.cand_boxes[t] += boxes; P.cand_src[t] += srcs
        for i, seg, st in own:
            rid = len(P.recs); P.recs.append(MaskRec(seg, st, st, P.prob[d])); P.keys[t][("medsam2", i)] = rid
            P.cand_ids[t].append(rid); P.cand_boxes[t].append(bbox(seg, 0, (P.H, P.W))); P.cand_src[t].append("medsam2run")
    P.n = np.array([len(c) for c in P.cand_ids]); P.nmax = int(P.n.max()); P.cand_calls = P.decoder_calls

def build_problem(v, M):""")
        s = patch(s, '    P.set_c6("old", "C2+"); P.scorer = None\n',
                  '    add_c3(P, M)                                            # fx4: C3 candidates\n'
                  '    P.set_c6("old", "C2+"); P.scorer = None\n')
    if "class NewScore:" in s:
        s = patch(s, "self.P = P; P.scorer = self; P.inner_cache = {}",
                  "self.P = P; P.scorer = self; P.inner_cache = {}; P.blocked = set()     # new score: all of C3")
        s = patch(s, """    P.__dict__.pop("fitness", None); P.scorer = None; P.inner_cache = {}; P.set_c6("old", "C2+")""",
                  """    P.__dict__.pop("fitness", None); P.scorer = None; P.inner_cache = {}; P.set_c6("old", "C2+")
    P.blocked = set(NEW_SRC); P.rebuild()                    # fx4: the old judge sees exactly E1's C2+ candidates""")
    if "t0 = time.time(); TUNE = []" in s:
        s = patch(s, "t0 = time.time(); TUNE = []", "t0 = time.time(); TUNE, FOLD_MODELS = [], {}")
        s = patch(s, """    model_f, gs_f = BagModel(tr_rows), g_scale_from(SCANA[(SCANA.role != "dev") & (SCANA.fold != f)])""",
                  """    model_f, gs_f = BagModel(tr_rows), g_scale_from(SCANA[(SCANA.role != "dev") & (SCANA.fold != f)])
    FOLD_MODELS[f] = (model_f, gs_f)                          # fx4: kept for the equal tuning""")
    if "def cmaes(P, rng, budget=BUDGET):" in s:
        s = patch(s, "def cmaes(P, rng, budget=BUDGET):", "def cmaes(P, rng, budget=BUDGET, refine=True):")
        s = patch(s, "o = np.zeros((L, 4)); o[path != 0] = np.asarray(x[2:]) * OFF_LIMIT",
                  "o = np.zeros((L, 4))\n            if refine: o[path != 0] = np.asarray(x[2:]) * OFF_LIMIT")
        s = patch(s, "f = tr.eval(np.stack(idx), np.stack(off))", "f = tr.eval(np.stack(idx), np.stack(off) if refine else None)")
    cells4.append(code(s))
    if "SCORE_GATE = bool(" in s:                             # right after the score gate: fx4's settings choice + diagnostic
        cells4.append(md(r"""
## 14b · fx4: score settings chosen leave-one-hospital-out, and a diagnostic of the score's error (rules: entry F5)

fx1's choice on weakened RUNMC gave no signal (all 27 settings within 0.003 Dice), so all extras were switched off. Here κ, w_shape and λ_tr are chosen on the **development scans, leave one hospital out**: for each hospital, the setting with the best mean Dice (exhaustive-extent DV, C3) on the **other two** hospitals is used on its scans, with fx1's tie rule (within 0.005 → simplest). The precision model is still trained on RUNMC only. fx1's RUNMC choice is kept as a reference row ("DV, new score, RUNMC settings").

**Diagnostic** (labels, reference only): DV is re-solved with (true precision, Ĝ), (p̂, true volume) and (true precision, true volume). Whichever swap helps most shows which part of the score is wrong. Ĝ / true volume is reported per scan.
"""))
        cells4.append(code(r"""
def pick_setting(df):
    '''fx1's rule: best mean Dice; among settings within TIE_FX of the best, the simplest.'''
    tt = df.groupby(["kappa", "w_shape", "l_tr"]).dice.mean().reset_index()
    near = tt[tt.dice >= tt.dice.max() - TIE_FX].copy()
    near["terms"] = (near.kappa > 0).astype(int) + (near.w_shape > 0) + (near.l_tr > 0)
    near["size"] = near.kappa / max(KAPPA_GRID_FX) + near.w_shape / max(WSHAPE_GRID) + near.l_tr / max(LTR_GRID)
    c = near.sort_values(["terms", "size"]).iloc[0]
    return dict(kappa=float(c.kappa), w_shape=float(c.w_shape), l_tr=float(c.l_tr))

def score_diag(P):
    '''Dice of DV when the score's precision and / or volume guess is replaced by the truth (labels; diagnostic only).'''
    s = P.scorer; keep = (s.p_hat, s.G); G_true = float(P.gt.sum())
    true_p = {0: 0.0, **{r: true_precision(P, r, t) for t in range(P.L) for r in P.cand_ids[t][1:]}}
    out = dict(G_hat_over_true=keep[1] / max(G_true, 1.0))
    for name, (ph, G) in {"p_hat + G_hat": keep, "true p + G_hat": (true_p, keep[1]),
                          "p_hat + true G": (keep[0], G_true), "true p + true G": (true_p, G_true)}.items():
        s.p_hat, s.G = dict(ph), G; P.inner_cache = {}; build_dv(P)
        out[name] = dice3d(P.ids_to_mask(P.resolve(dv_or_zero(P)[None])[0]), P.gt)
    s.p_hat, s.G = keep; P.inner_cache = {}; build_dv(P)
    return out

t0 = time.time(); LOHO = []
for k, P in DEV_P.items():
    if not P.feasible: continue
    for kap in KAPPA_GRID_FX:
        sc = NewScore(FINAL_MODEL, G_SCALE, kap, 0.0, 0.0).attach(P)
        ids = P.resolve(np.stack([dv_idx(P, e) for e in ee_extents(P)])); pt = sc.parts(ids); dice_of = {}
        for ws in WSHAPE_GRID:
            for lt in LTR_GRID:
                Fv = pt["dhat"] + W_SMOOTH_FX * pt["smooth"] - ws * pt["shape"] - lt * pt["tr"]; b = int(np.argmax(Fv))
                if b not in dice_of: dice_of[b] = dice3d(P.ids_to_mask(ids[b]), P.gt)
                LOHO.append(dict(site=k[0], case=k[1], kappa=kap, w_shape=ws, l_tr=lt, dice=dice_of[b]))
LOHO = pd.DataFrame(LOHO); LOHO.to_csv(OUT / "settings_loho_dev.csv", index=False)
CHOSEN_LOHO = {h: pick_setting(LOHO[LOHO.site != h]) for h in sorted(LOHO.site.unique())}
for h, c in CHOSEN_LOHO.items():
    g = LOHO[LOHO.site == h]; on = lambda c: g[(g.kappa == c["kappa"]) & (g.w_shape == c["w_shape"]) & (g.l_tr == c["l_tr"])].dice.mean()
    print(f"{h}: chosen on the other hospitals {c} -> Dice on {h} {on(c):.3f} (RUNMC choice {CHOSEN}: {on(CHOSEN):.3f})")
print(f"Leave-one-hospital-out choice: {(time.time() - t0) / 60:.1f} min")
"""))
    if "OLD_METHODS = {" not in s:
        continue
    # ---- right after fx1's methods cell: fx4's methods, tuning, run and results ----
    cells4.append(md(r"""
## 15b · fx4: fair starts, beam search, candidate-set limit, equal tuning (rules in entry F3)

- **Fair starts:** GA and SA take the DV path as their first solution (through the colony heuristic `P.C`, which only their start uses; it is restored after); PSO puts one particle on the DV path.
- **Beam search:** slice by slice, keep the 600 best partial paths under DV's linearised score (λ from the DV path), then rate the 600 final paths with the full score F (600 evaluations).
- **Candidate-set limit:** the best 3D Dice any selection of the (un-nudged) candidates can reach: true precision + Dinkelbach, per slice. Uses labels; a reference only.
- **Equal tuning:** 6 configurations per stochastic optimiser (the first is the frozen Phase 2 setting), each run once (seed 0, no box nudging, so no decoder is needed) on 10 weakened RUNMC scans (2 per fold) with the out-of-fold score model of the scan's fold. **Rule:** the configuration with the highest mean F is used in Part C; if none beats the default by more than 0.0001, the default stays. Optimisers are tuned on what they optimise (F), never on Dice. DV, exhaustive-extent DV and beam search have no settings to tune.
"""))
    cells4.append(code(r"""
def with_dv_start(fn):
    '''GA / SA start from argmax(P.C); raising the DV path's entries makes that start the DV path (P.C is restored after).'''
    def run(P, rng, **kw):
        C0 = P.C; dv = dv_or_zero(P); C = C0.copy(); C[np.arange(P.L), dv] = np.max(C0[np.isfinite(C0)]) + 1.0; P.C = C
        try: return fn(P, rng, **kw)
        finally: P.C = C0
    return run

def pso_dv(P, rng, budget=BUDGET, refine=True):
    '''Phase 2 PSO (particle_swarm) with particle 0 placed on the DV path, without nudges.'''
    tr = Tracker(P, budget); A, L = N_ANTS, P.L; al = allowed_lists(P); nal = np.array([len(a) for a in al])
    D = 5 if refine else 1
    lo = np.zeros((L, D)); hi = np.zeros((L, D)); hi[:, 0] = nal - 1e-6
    if refine: lo[:, 1:], hi[:, 1:] = -OFF_LIMIT, OFF_LIMIT
    x = rng.uniform(lo, hi, (A, L, D)); vel = rng.normal(0, 0.1, (A, L, D)) * (hi - lo)
    dv = dv_or_zero(P); x[0, :, 0] = [al[t].index(int(dv[t])) + 0.5 for t in range(L)]
    if refine: x[0, :, 1:] = 0.0
    def decode(x):
        pos = np.minimum(np.floor(x[..., 0]).astype(int), nal - 1)
        idx = np.array([[al[t][pos[a, t]] for t in range(L)] for a in range(len(x))])
        return idx, (zero_fixed(P, x[..., 1:].copy()) if refine else None)
    f = tr.eval(*decode(x)); pbest, pf = x.copy(), f.copy()
    while tr.left > 0:
        g = pbest[int(np.argmax(pf))]
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        vel = PSO_W * vel + PSO_C1 * r1 * (pbest - x) + PSO_C2 * r2 * (g[None] - x)
        x = np.clip(x + vel, lo, hi)
        f = tr.eval(*decode(x)); better = f > pf
        pbest[better], pf[better] = x[better], f[better]
    return tr.result()

def beam_search(P, rng=None, budget=BUDGET, width=BEAM_W):
    '''Beam search over DV's states (before / outline j / after), linearised score; the final beams are rated with F.'''
    tr = Tracker(P, budget); dv, L, nmax = P.dv, P.L, P.nmax; E = nmax; tt = np.arange(L)
    base = dv_or_zero(P); a, p = dv["area"][tt, base], dv["prec"][tt, base]
    Dk = a.sum() + P.scorer.G; lam = 2 * (p * a).sum() / Dk
    U = np.zeros((L, nmax + 1)); U[:, 1:nmax] = np.where(dv["ok"], (2 * dv["prec"] - lam) * dv["area"] / Dk, -np.inf)[:, 1:]
    beams = [(0.0, 0, ())]                                   # (partial score, current state, states so far); start: "before"
    for t in range(L):
        cand = []
        for sc, st, hist in beams:
            v = dv["T"][t][st] + U[t]
            for s2 in np.where(np.isfinite(v))[0]: cand.append((sc + v[s2], int(s2), hist + (int(s2),)))
        cand.sort(key=lambda x: -x[0]); beams = cand[:width]
    fin = sorted(((sc + dv["T"][L][st, E], h) for sc, st, h in beams), key=lambda x: -x[0])
    paths = [[0 if x in (0, E) else x for x in h] for sc, h in fin if np.isfinite(sc)][:budget]
    if not paths: paths = [base]
    paths = np.array(paths)
    for i in range(0, len(paths), N_ANTS): tr.eval(paths[i:i + N_ANTS])
    return tr.result()

def best_path_true(P):
    '''Candidate-set limit: best 3D Dice reachable with the allowed candidates (true precision + Dinkelbach). Labels.'''
    G = float(P.gt.sum()); lam = 0.0; ids = [0] * P.L
    prec = {r: true_precision(P, r, t) for t in range(P.L) for r in P.cand_ids[t] if r}
    for _ in range(30):
        ids = []
        for t in range(P.L):
            best, val = 0, 0.0
            for j in range(1, P.n[t]):
                r = P.cand_ids[t][j]
                if P.allowed(t, j) and (2 * prec[r] - lam) * P.recs[r].area > val: best, val = r, (2 * prec[r] - lam) * P.recs[r].area
            ids.append(best)
        a = np.array([P.recs[r].area if r else 0 for r in ids], float); p = np.array([prec[r] if r else 0.0 for r in ids])
        new = 2 * (p * a).sum() / max(a.sum() + G, 1.0)
        if abs(new - lam) < 1e-9: break
        lam = new
    return P.ids_to_mask(ids)

NEW_METHODS = {OURS: lambda P, rng: hybrid(P, rng),
               "hybrid, no nudging": lambda P, rng: hybrid(P, rng, refine=False),
               "DV": dv_run, "exhaustive-extent DV": ee_dv, "beam search (width 600)": beam_search,
               "per-slice MMAS (+ nudging)": lambda P, rng: colony(P, rng),
               "GA (+ nudging, DV start)": with_dv_start(genetic_algorithm),
               "simulated annealing (+ nudging, DV start)": with_dv_start(simulated_annealing),
               "PSO (+ nudging, DV start)": pso_dv,
               "random search (+ nudging)": lambda P, rng: random_search(P, rng)}
if HAVE_CMA: NEW_METHODS["CMA-ES (extent + shared nudge)"] = cmaes
DETERMINISTIC = {"DV", "exhaustive-extent DV", "DP", "beam search (width 600)"}

# ---- equal tuning on weakened RUNMC (no development scan is used) ----
_ACO = [(0.1, 2.0), (0.05, 2.0), (0.2, 2.0), (0.1, 1.0), (0.1, 3.0), (0.2, 1.0)]          # (RHO, BETA); first = default
TUNE_SPACE = {OURS: [dict(RHO=r, BETA=b) for r, b in _ACO],
              "per-slice MMAS (+ nudging)": [dict(RHO=r, BETA=b) for r, b in _ACO],
              "GA (+ nudging, DV start)": [dict(GA_POP=p, GA_PMUT=m) for p, m in [(GA_POP, GA_PMUT), (10, 0.1), (40, 0.1), (20, 0.05), (20, 0.2), (10, 0.2)]],
              "simulated annealing (+ nudging, DV start)": [dict(SA_T0=a, SA_T1=b) for a, b in [(SA_T0, SA_T1), (0.02, 0.001), (0.1, 0.001), (0.05, 0.0001), (0.2, 0.01), (0.01, 0.0001)]],
              "PSO (+ nudging, DV start)": [dict(PSO_W=w, PSO_C1=c1, PSO_C2=c2) for w, c1, c2 in [(PSO_W, PSO_C1, PSO_C2), (0.5, 1.5, 1.5), (0.9, 1.5, 1.5), (0.7, 1.0, 1.0), (0.7, 2.0, 2.0), (0.4, 1.0, 1.0)]],
              "random search (+ nudging)": [{}]}
TUNE_SPACE[OURS][0] = TUNE_SPACE["per-slice MMAS (+ nudging)"][0] = dict(RHO=RHO, BETA=BETA)   # the default really is Phase 2's
if HAVE_CMA: TUNE_SPACE["CMA-ES (extent + shared nudge)"] = [dict(CMA_SIGMA0=s, CMA_POP=p) for s, p in [(CMA_SIGMA0, CMA_POP), (0.05, 12), (0.3, 12), (0.15, 6), (0.15, 24), (0.3, 24)]]
TUNE_RUN = {OURS: lambda P, rng: hybrid(P, rng, refine=False),
            "per-slice MMAS (+ nudging)": lambda P, rng: colony(P, rng, refine=False),
            "GA (+ nudging, DV start)": lambda P, rng: with_dv_start(genetic_algorithm)(P, rng, refine=False),
            "simulated annealing (+ nudging, DV start)": lambda P, rng: with_dv_start(simulated_annealing)(P, rng, refine=False),
            "PSO (+ nudging, DV start)": lambda P, rng: pso_dv(P, rng, refine=False),
            "random search (+ nudging)": lambda P, rng: random_search(P, rng, refine=False),
            "CMA-ES (extent + shared nudge)": lambda P, rng: cmaes(P, rng, refine=False)}

t0 = time.time(); tune_cases = []
for f in range(len(SPLITS)):
    tune_cases += [c for c in sorted(WEAK_P) if FOLD_OF.get(c) == f and WEAK_P[c].feasible][:max(TUNE_SCANS // len(SPLITS), 1)]
TROWS = []
for case in tune_cases:
    P = WEAK_P[case]; m_f, g_f = FOLD_MODELS[FOLD_OF[case]]
    NewScore(m_f, g_f, **CHOSEN).attach(P)
    for name, cfgs in TUNE_SPACE.items():
        for ci, cfg in enumerate(cfgs):
            with use_globals(cfg): r = TUNE_RUN[name](P, np.random.default_rng(0))
            TROWS.append(dict(case=case, method=name, config=ci, F=r["f"]))
TROWS = pd.DataFrame(TROWS); TROWS.to_csv(OUT / "equal_tuning.csv", index=False)
TUNED = {}
for name, cfgs in TUNE_SPACE.items():
    mean_f = TROWS[TROWS.method == name].groupby("config").F.mean()
    best = int(mean_f.idxmax()); best = best if mean_f[best] > mean_f[0] + 1e-4 else 0
    TUNED[name] = cfgs[best]
    print(f"{name}: config {best} {cfgs[best]} | mean F {mean_f[best]:.4f} (default {mean_f[0]:.4f})")
TUNED["hybrid, no nudging"] = TUNED[OURS]
print(f"Equal tuning on {len(tune_cases)} weakened RUNMC scans: {(time.time() - t0) / 60:.1f} min")
"""))
    cells4.append(md(r"""
## 16 · Part C (fx4): run over the 12 development scans

Per scan: references with every measure (nnU-Net, MedSAM + nnU-Net box, MedSAM2 fair / 3-key-slice vote / cut to the consensus, perfect per-slice choice and candidate-set limit for C2+ and C3), then the old judge on E1's C2+ (DP, old colony), then every method on the new score with C3 and its tuned settings. Saved after every scan.
"""))
    cells4.append(code(r"""
def run_all(P, methods, judge, k, rows, trajs):
    for name, fn in methods.items():
        cfg = TUNED.get(name, {}) if judge == "new" else {}
        for sd in ([0] if name in DETERMINISTIC else SEEDS_FX):
            tm = time.time()
            with use_globals(cfg): r = fn(P, np.random.default_rng(sd))
            rows.append(dict(site=k[0], case=k[1], judge=judge, method=name, seed=sd, **measures(P.ids_to_mask(r["ids"]), P.gt, P.spacing),
                             fitness=r["f"], evals=r["evals"], calls=r["calls"], seconds=time.time() - tm, extents_tried=len(P.inner_cache)))
            trajs.append(dict(site=k[0], case=k[1], judge=judge, method=name, seed=sd, traj=[list(map(float, x)) for x in r["traj"]]))

t0 = time.time(); RUNS_C, REF_C, TRAJ, DIAG = [], [], [], []
for k in dev_list:
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]
    v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"]); sp = P.spacing
    use_old(P)                                                # E1's C2+
    fair = M["fair"]["segs"] if (M is not None and M["b3"]) else np.zeros_like(v["gt"])
    multi = (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else np.zeros(v["gt"].shape, bool)
    cut = fair.copy(); cut[:P.d_of[P.c0]] = 0; cut[P.d_of[P.c1] + 1:] = 0
    refs = {"nnU-Net alone": v["prob"] > 0.5, "MedSAM + nnU-Net box": medsam_nnunet_box(v), "MedSAM2 fair (B3)": fair,
            "MedSAM2, 3 key slices (vote)": multi, "MedSAM2 cut to consensus": cut,
            "perfect per-slice choice (C2+)": P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]),
            "candidate-set limit (C2+)": best_path_true(P)}
    run_all(P, OLD_METHODS, "old", k, RUNS_C, TRAJ)
    final_score().attach(P)                                   # C3, new score, fx1's RUNMC settings (reference)
    refs["DV, new score, RUNMC settings"] = P.ids_to_mask(P.resolve(dv_or_zero(P)[None])[0])
    NewScore(FINAL_MODEL, G_SCALE, **CHOSEN_LOHO.get(k[0], CHOSEN)).attach(P)   # settings chosen on the other two hospitals
    DIAG.append(dict(site=k[0], case=k[1], **score_diag(P)))
    refs["perfect per-slice choice (C3)"] = P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0])
    refs["candidate-set limit (C3)"] = best_path_true(P)
    for lab, m in refs.items(): REF_C.append(dict(site=k[0], case=k[1], label=lab, **measures(m, v["gt"], sp)))
    run_all(P, NEW_METHODS, "new", k, RUNS_C, TRAJ)
    v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(RUNS_C).to_csv(OUT / "methods_per_run.csv", index=False)
    pd.DataFrame(REF_C).to_csv(OUT / "references_per_scan.csv", index=False)
    pd.DataFrame(DIAG).to_csv(OUT / "score_diagnostic.csv", index=False)
    (OUT / "goodhart_trajectories.json").write_text(json.dumps(TRAJ))
    R = pd.DataFrame([x for x in RUNS_C if (x["site"], x["case"]) == k]); m_ = lambda n: R[R.method == n].dice.mean()
    rd = {x["label"]: x["dice"] for x in REF_C if (x["site"], x["case"]) == k}
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s | ours {m_(OURS):.3f} | EE-DV {m_('exhaustive-extent DV'):.3f} | DP old {m_('DP'):.3f} | "
          f"MedSAM2 fair {rd['MedSAM2 fair (B3)']:.3f} | limit C2+ {rd['candidate-set limit (C2+)']:.3f} -> C3 {rd['candidate-set limit (C3)']:.3f}")
RUNS_C, REF_C, DIAG = pd.DataFrame(RUNS_C), pd.DataFrame(REF_C), pd.DataFrame(DIAG)
print(f"Part C done in {(time.time() - t0) / 60:.1f} min")
"""))
    cells4.append(md(r"""
## 17 · Results (fx4): all measures, statistics, the effect-size gate, Goodhart curves

- Per method: mean Dice, HD95 (mm, median and mean), Dice per gland third, scans below 0.5 Dice, false / missed slices, evaluations, MedSAM calls, seconds, Dice per hospital.
- Every comparison: mean, paired bootstrap 95 % CI, Wilcoxon + Holm, scans better / worse.
- **Primary gate (entry F5, after fx1):** the new score's selection method (exhaustive-extent DV, C3, leave-one-hospital-out settings) against MedSAM2 fair, MedSAM2 3-key-slice vote and old-judge DP: each needs mean ≥ +0.01, CI above 0 and better on ≥ 8 of 12 scans.
- **Secondary gate:** the hybrid colony against exhaustive-extent DV, same thresholds (expected to fail; fx1: −0.003).
- **Score diagnostic:** mean Dice of DV with the true precision and / or the true volume.
"""))
    cells4.append(code(r"""
RUNS_C["label"] = RUNS_C.method + " [" + RUNS_C.judge + "]"
scan = pd.concat([RUNS_C.groupby(["label", "site", "case"])[MEAS].mean().reset_index(), REF_C[["label", "site", "case"] + MEAS]],
                 ignore_index=True)
TAB = method_table(scan).join(RUNS_C.groupby("label").agg(evals=("evals", "mean"), medsam_calls=("calls", "mean"), seconds=("seconds", "mean")))
TAB = TAB.sort_values("dice", ascending=False)
pd.set_option("display.width", 260); print(TAB.round(3).to_string())

wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice")
PRIMARY = "exhaustive-extent DV [new]"; CMP_P = compare(wide, PRIMARY)
print("\nPRIMARY: new score (exhaustive-extent DV) minus each method:"); print(CMP_P.round(4).to_string(index=False))
GATE_ROWS = {o: gate(CMP_P, o, len(wide)) for o in ["MedSAM2 fair (B3)", "MedSAM2, 3 key slices (vote)", "DP [old]"]}
FINAL_GATE = all(GATE_ROWS.values())
print("PRIMARY GATE:", "PASSED" if FINAL_GATE else "NOT PASSED", "" if SCORE_GATE else "(score gate not passed: exploratory)")
OURS_L = f"{OURS} [new]"; CMP = compare(wide, OURS_L)
print("\nSECONDARY: hybrid colony minus each method:"); print(CMP.round(4).to_string(index=False))
SECONDARY_GATE = gate(CMP, PRIMARY, len(wide))
print("\nScore diagnostic, mean Dice of DV (which guess is wrong?):")
print(DIAG.drop(columns=["site", "case"]).mean().round(3).to_string())
print(DIAG.round(3).to_string(index=False))
print(f"Candidate-set limit: C2+ {TAB.loc['candidate-set limit (C2+)', 'dice']:.3f} -> C3 {TAB.loc['candidate-set limit (C3)', 'dice']:.3f} "
      f"(fx3, C2+, true precision: 0.891)")

G_ROWS = []
for tj in TRAJ:
    pts = np.array(tj["traj"]) if tj["traj"] else np.zeros((0, 3))
    for c in GOODHART_AT:
        sel = pts[pts[:, 0] <= c] if len(pts) else pts
        if len(sel): G_ROWS.append(dict(label=f"{tj['method']} [{tj['judge']}]", n_evals=c, F=sel[-1, 1], dice=sel[-1, 2]))
GH = pd.DataFrame(G_ROWS).groupby(["label", "n_evals"]).agg(F=("F", "mean"), dice=("dice", "mean")).reset_index()
GH.to_csv(OUT / "goodhart_curves.csv", index=False)
OVER = pd.DataFrame([dict(label=f"{tj['method']} [{tj['judge']}]", drop=float(np.max(np.array(tj["traj"])[:, 2]) - tj["traj"][-1][2]))
                     for tj in TRAJ if tj["traj"]]).groupby("label").drop.mean().sort_values()
print("\nOver-optimisation (best Dice seen on the way - final Dice):"); print(OVER.round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for lab, g in GH.groupby("label"):
    if g["n_evals"].max() <= 1: continue
    style = dict(lw=2.5, color="#2a78d6") if lab == OURS_L else dict(lw=1, ls="--" if "[old]" in lab else "-")
    if "[old]" not in lab: ax[0].plot(g["n_evals"], g.F, label=lab, **style)
    ax[1].plot(g["n_evals"], g.dice, label=lab, **style)
ax[0].set_title("new score F of the best-so-far path"); ax[1].set_title("true 3D Dice of the best-so-far path")
for a in ax: a.set_xlabel("evaluations"); a.set_xscale("symlog", linthresh=25)
ax[1].legend(fontsize=7, loc="lower right"); fig.tight_layout()
fig.savefig(OUT / "figures" / "goodhart_curves.png", dpi=110, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(16, 8)); ms = TAB.index.tolist()
cols = ["#2a78d6" if m == OURS_L else "#1baf7a" if ("limit" in m or "perfect" in m) else "#eb6834" if "[new]" in m else "#8f8e88" for m in ms]
ax[0].barh(range(len(ms)), TAB.dice, xerr=TAB.dice_sd / np.sqrt(len(wide)), color=cols); ax[0].set_xlim(0.3, 1.0)
ax[0].set_xlabel("mean 3D Dice (bars: ±1 standard error)")
ax[1].barh(range(len(ms)), TAB.hd95_median, color=cols); ax[1].set_xlabel("median HD95 in mm (lower is better)")
for a in ax: a.set_yticks(range(len(ms))); a.set_yticklabels(ms, fontsize=7); a.invert_yaxis()
fig.tight_layout(); fig.savefig(OUT / "figures" / "methods.png", dpi=110, bbox_inches="tight"); plt.show()

TAB.to_csv(OUT / "fx4_methods.csv"); CMP.to_csv(OUT / "fx4_comparisons_hybrid.csv", index=False); CMP_P.to_csv(OUT / "fx4_comparisons_primary.csv", index=False)
info = dict(task="fixes fx4: improved main experiment, development scans", b1_output=str(B1), step1_output=str(S1), device=str(DEVICE),
            medsam2_sha256=MEDSAM2_SHA, medsam2_code=MEDSAM2_COMMIT, seeds=SEEDS_FX, budget=BUDGET,
            candidates="C3 (new score), C2+ (old judge)", chosen=CHOSEN, tuned=TUNED, g_scale=G_SCALE, score_gate=SCORE_GATE,
            final_gate=FINAL_GATE, gate_rows=GATE_ROWS, secondary_gate=SECONDARY_GATE, chosen_loho=CHOSEN_LOHO,
            diagnostic=DIAG.drop(columns=["site", "case"]).mean().to_dict(), methods=TAB.reset_index().to_dict("records"),
            comparisons_primary=CMP_P.to_dict("records"), comparisons_hybrid=CMP.to_dict("records"),
            minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx4_info.json").write_text(json.dumps(info, indent=1, default=str))
lines = ["# Fixes fx4: improved main experiment, 12 development scans", "", f"- Score settings (weakened RUNMC): {CHOSEN}",
         f"- Equal tuning: {TUNED}", f"- Score gate: {'PASSED' if SCORE_GATE else 'NOT PASSED'}",
         f"- Settings chosen leave-one-hospital-out: {CHOSEN_LOHO}",
         f"- Primary gate (new score vs MedSAM2 fair / vote / old DP): {'PASSED' if FINAL_GATE else 'NOT PASSED'} {GATE_ROWS}",
         f"- Secondary gate (hybrid vs exhaustive-extent DV): {'PASSED' if SECONDARY_GATE else 'NOT PASSED'}", "", "## All methods", "",
         TAB.round(3).to_string(), "", "## Primary: new score minus each method", "", CMP_P.round(4).to_string(index=False),
         "", "## Secondary: hybrid minus each method", "", CMP.round(4).to_string(index=False),
         "", "## Score diagnostic (mean Dice of DV)", "", DIAG.drop(columns=["site", "case"]).mean().round(3).to_string()]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {info['minutes']} min on {DEVICE}")
"""))

save(cells4, META, "fx4_main_v2.ipynb")

# =================================================================================================
# fx5: MedSAM2 prompt search (the colony's real job)
# =================================================================================================
FX5_TITLE = r"""
# PheroSAM-3D fixes, notebook 5: choosing MedSAM2's prompts with an ant colony (12 development scans)

**Why this notebook** (fx3 and the review; rules in `fixes/FIXES_LOG.md`, entry F3): when the per-slice choice can be solved exactly (DP / Dinkelbach), an exact method already finds the best path, so a colony cannot win there (fx3: +0.001). A colony is useful where no exact method exists. Here that place is **choosing MedSAM2's prompts**: which key slices to prompt and with which box. MedSAM2 propagates through the whole scan, so prompts interact in ways no formula predicts (the result of prompts {A, B} is not "result of A" + "result of B"), and every try is a full MedSAM2 run (seconds). Only about **20 tries per scan** are affordable: an expensive black box.

**Search space** (per scan, fixed before running): 5 key slices (15 / 30 / 50 / 70 / 85 % of nnU-Net's prostate) × 2 boxes (nnU-Net's outline box; the box of MedSAM's most stable candidate outline on that slice) = up to 10 prompts. A solution is a set of 1–3 prompts on different slices.

**Judge:** the label-free score F of fx1 (or fx4), loaded from that notebook's output and never retrained here, applied to MedSAM2's outlines inside the search window. The answer is MedSAM2's mask for the chosen set, inside the window.

**Methods, each with 20 MedSAM2 runs per scan** (a set already run for another method is reused from a cache, but every method is charged for each set it asks for):
- **prompt colony (ours):** pheromone on every prompt and on the set size; 4 ants × 5 rounds; the first try is the fair B3 prompt; MMAS-style update (iteration-best, then best-so-far) with limits;
- random search; greedy forward selection; a (1+1) evolutionary algorithm (add / remove / swap one prompt);
- references: MedSAM2 fair (B3), MedSAM2 fair cut to the window, the 3-key-slice vote, MedSAM2 with 3 prompts at once (30/50/70 %), nnU-Net; the best tried set by **true** Dice (labels, a limit only).

**Rules (entry F3):** Rule 1: colony − MedSAM2 fair ≥ +0.01 mean Dice, CI above 0, better on ≥ 8 of 12 scans. Rule 2 (the colony claim): colony − random search ≥ +0.01 with the CI above 0 (same 20-run budget). Greedy and the (1+1)-EA are reported.

**How to run on Kaggle:** GPU T4, Internet on. Inputs: `v1-1-taskb1`, `nic-ph2-step1` and the **finished fx1 output** (or fx4's; fx4's model is preferred when both are attached). Save & Run All. Time not measured; estimate 2–4 hours (about 60 MedSAM2 runs per scan). Send back the saved notebook and `fx5_prompts/`.
"""

partA = fx1_cell("def build_problem(v, M):")
score = fx1_cell("class NewScore:")
a, b = score.index("SHAPE_X = np.array(PROFILES)"), score.index("def shape_term(")
cells5 = [md(FX5_TITLE)] + setup_cells("fx5_prompts")
cells5 += [
    md("## 9 · fx1's settings, MedSAM2 runs, problem builder and features (copied from fx1 unchanged), plus the fx4 measures"),
    code(fx1_cell("SEEDS_FX = [0, 1, 2, 3, 4]") + "\n" + MEASURES),
    code(fx1_cell("def medsam2_runs(v):")),
    code(partA[:partA.index("FOLD_OF = {")]),
    md("## 10 · The score model from fx1 / fx4 (loaded, not retrained)"),
    code(r"""
import joblib
def find_score_model():
    '''fx4's score model if attached, else fx1's.'''
    hits = sorted(p for r in INPUT_ROOTS for p in r.rglob("fx_score_model.joblib"))
    assert hits, "fx_score_model.joblib not found: add the finished fx1 (or fx4) output as an input."
    return next((p for p in hits if "fx4" in str(p)), hits[0])

SCORE_PATH = find_score_model(); BUNDLE = joblib.load(SCORE_PATH)
assert list(BUNDLE["feats"]) == FX_FEATS, "the score model was trained on other features"
print("Score model:", SCORE_PATH, "| settings", BUNDLE["chosen"], "| G scale", round(BUNDLE["g_scale"], 3))
""" + "\n" + score[:a] + r"""
SHAPE_MU, SHAPE_V, SHAPE_E0 = BUNDLE["shape_mu"], BUNDLE["shape_v"], BUNDLE["shape_e0"]     # from fx1/fx4 (RUNMC ground truth)
def shape_err(x):
    d = x - SHAPE_MU; return float(((d - SHAPE_V.T @ (SHAPE_V @ d)) ** 2).sum())
FINAL_MODEL = BagModel.__new__(BagModel); FINAL_MODEL.models = BUNDLE["models"]
G_SCALE, CHOSEN = BUNDLE["g_scale"], BUNDLE["chosen"]
def final_score(): return NewScore(FINAL_MODEL, G_SCALE, **CHOSEN)

""" + score[b:]),
    md(r"""
## 11 · MedSAM2 with several prompts at once

All prompts go into the same MedSAM2 state (several conditioning slices), then MedSAM2 propagates forward and backward, exactly like the one-prompt B3 run. Same orientation handling as B3 (in-slice axes swapped in, swapped back out), largest 3D blob kept. `prompt_runner` is its own cell so it can be replaced in tests.
"""),
    code(r"""
def run_medsam2_multi(frames, H, W, prompts):
    '''Mask and per-slice stability (as B3 / fx1: share of logits > 1 among logits > -1, max over both directions).'''
    segs = np.zeros((frames.shape[0], H, W), dtype=np.uint8); stab = np.zeros(frames.shape[0], np.float32)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if USE_BF16 else torch.autocast("cuda", enabled=False)
    with torch.inference_mode(), ctx:
        state = predictor.init_state(frames, H, W)
        for reverse in (False, True):
            for z, box in prompts: predictor.add_new_points_or_box(inference_state=state, frame_idx=int(z), obj_id=1, box=box)
            for fi, _, logits in predictor.propagate_in_video(state, reverse=reverse):
                lg = logits[0, 0].float()
                segs[fi, (logits[0] > 0.0).cpu().numpy()[0]] = 1
                stab[fi] = max(stab[fi], float((lg > 1).sum() / (lg > -1).sum().clamp(min=1)))
            predictor.reset_state(state)
    return segs, stab

def prompt_runner(v):
    '''Returns run(prompts) -> (MedSAM2 mask in our orientation, per-slice stability); prompts are (slice, box [x0, y0, x1, y1]).'''
    frames = frames_of(v["img255"].transpose(0, 2, 1)); H_t, W_t = v["gt"].shape[2], v["gt"].shape[1]
    def run(prompts):
        tp = [(z, np.array([b[1], b[0], b[3], b[2]], np.float32)) for z, b in prompts]      # x <-> y for the transposed scan
        s, st = run_medsam2_multi(frames, H_t, W_t, tp)
        if s.any(): s = getLargestCC(s).astype(np.uint8) * s
        return s.transpose(0, 2, 1).astype(bool), st
    return run
"""),
    md("## 12 · Prompts, the cached evaluator and the search methods"),
    code(r"""
POS_FRACS = [0.15, 0.3, 0.5, 0.7, 0.85]          # key slices, share of nnU-Net's prostate slices
MAX_SET, PROMPT_BUDGET = 3, 20                   # at most 3 prompts per set; 20 MedSAM2 runs per method and scan
PC_ANTS, PC_ROUNDS, PC_RHO, PC_TMIN, PC_TMAX = 4, 5, 0.2, 0.1, 5.0
SEEDS_P = [0, 1, 2, 3, 4]

def make_prompts(v, P):
    '''Up to 10 prompts: 5 key slices x (nnU-Net box, box of MedSAM's most stable candidate outline on that slice).'''
    nn = v["prob"] > 0.5
    if not nn.any() and v["prob"].max() >= P_FLOOR: nn = v["prob"] > 0.5 * v["prob"].max()
    if not nn.any(): return [], None
    nn = largest_cc(nn); zs = np.where(nn.any((1, 2)))[0]; out = []
    for f in POS_FRACS:
        z = int(zs[min(int(f * len(zs)), len(zs) - 1)])
        lab = ndimage.label(nn[z])[0]; big = lab == (np.argmax(np.bincount(lab.flat)[1:]) + 1)
        out.append(dict(z=z, src="nnU-Net", frac=f, box=bbox(big, 0, nn.shape[1:])))
        if z in P.d_of:
            t = P.d_of.index(z); c = [(P.recs[r].stab, r) for r in P.cand_ids[t][1:] if P.recs[r].area > 0]
            if c:
                r = P.recs[max(c)[1]]
                out.append(dict(z=z, src="MedSAM", frac=f, box=np.array([r.x0, r.y0, r.x0 + r.arr.shape[1] - 1, r.y0 + r.arr.shape[0] - 1], np.float32)))
    fair = next(i for i, p in enumerate(out) if p["frac"] == 0.5 and p["src"] == "nnU-Net")
    return out, fair

class PromptProblem:
    '''Cached evaluation of prompt sets: one MedSAM2 run per new set; F = the label-free score of its outlines in the window.'''
    def __init__(self, P, prompts, runner): self.P, self.prompts, self.runner, self.cache = P, prompts, runner, {}
    def valid(self, s): return 1 <= len(s) <= MAX_SET and len({self.prompts[i]["z"] for i in s}) == len(s)
    def eval(self, s):
        key = tuple(sorted(s))
        if key not in self.cache:
            P = self.P; mask, st = self.runner([(self.prompts[i]["z"], self.prompts[i]["box"]) for i in key]); ids = np.zeros(P.L, int)
            for t, d in enumerate(P.d_of):
                if mask[d].any():                 # MedSAM2's stability as both confidence features, exactly as fx1 stores MedSAM2 outlines
                    ids[t] = len(P.recs); P.recs.append(MaskRec(mask[d], st[d], st[d], P.prob[d]))
            self.cache[key] = dict(F=float(P.fitness(ids[None])[0]), ids=ids, dice=dice3d(P.ids_to_mask(ids), P.gt))
        return self.cache[key]

class Budget:
    '''Charges one MedSAM2 run per asked set (cached or not); keeps the best set by F and its trajectory.'''
    def __init__(self, PP, n=PROMPT_BUDGET): self.PP, self.left, self.best, self.traj = PP, n, None, []
    def eval(self, s):
        if self.left <= 0: return -np.inf
        self.left -= 1; r = self.PP.eval(s)
        if self.best is None or r["F"] > self.PP.eval(self.best)["F"]:
            self.best = tuple(sorted(s)); self.traj.append((PROMPT_BUDGET - self.left, r["F"], r["dice"]))
        return r["F"]

def random_set(PP, rng):
    while True:
        s = tuple(sorted(rng.choice(len(PP.prompts), int(rng.integers(1, MAX_SET + 1)), replace=False).tolist()))
        if PP.valid(s): return s

def prompt_colony(PP, rng, fair):
    B = Budget(PP); n = len(PP.prompts); tau, tau_k = np.ones(n), np.ones(MAX_SET)
    B.eval((fair,))
    for r in range(PC_ROUNDS):
        sets = []
        for _ in range(PC_ANTS):
            k = int(rng.choice(MAX_SET, p=tau_k / tau_k.sum())) + 1; s = []
            for _ in range(k):
                ok = [i for i in range(n) if i not in s and PP.prompts[i]["z"] not in {PP.prompts[j]["z"] for j in s}]
                if not ok: break
                w = tau[ok]; s.append(int(rng.choice(ok, p=w / w.sum())))
            sets.append(tuple(sorted(s)))
        f = [B.eval(s) for s in sets]
        dep = sets[int(np.argmax(f))] if r < 2 else B.best                # iteration-best first, then best-so-far
        fb = PP.eval(dep)["F"]
        tau *= 1 - PC_RHO; tau_k *= 1 - PC_RHO
        tau[list(dep)] += max(fb, 0.0); tau_k[len(dep) - 1] += max(fb, 0.0)
        np.clip(tau, PC_TMIN, PC_TMAX, out=tau); np.clip(tau_k, PC_TMIN, PC_TMAX, out=tau_k)
        if B.left <= 0: break
    return B

def random_prompts(PP, rng, fair):
    B = Budget(PP); B.eval((fair,))
    while B.left > 0: B.eval(random_set(PP, rng))
    return B

def greedy_prompts(PP, rng, fair):
    B = Budget(PP); cur = ()
    for _ in range(MAX_SET):
        opts = [tuple(sorted(cur + (i,))) for i in range(len(PP.prompts)) if i not in cur and PP.valid(tuple(sorted(cur + (i,))))]
        opts = opts[:B.left]
        if not opts: break
        best = max(opts, key=lambda s: B.eval(s))
        if cur and PP.eval(best)["F"] <= PP.eval(cur)["F"]: break
        cur = best
    return B

def ea_prompts(PP, rng, fair):
    B = Budget(PP); cur = (fair,); fc = B.eval(cur); n = len(PP.prompts); tries = 0
    while B.left > 0 and tries < 10000:
        tries += 1; s = list(cur); move = rng.integers(3)
        if move == 0 and len(s) < MAX_SET: s.append(int(rng.integers(n)))
        elif move == 1 and len(s) > 1: s.pop(int(rng.integers(len(s))))
        else: s[int(rng.integers(len(s)))] = int(rng.integers(n))
        s = tuple(sorted(set(s)))
        if not PP.valid(s) or s == cur: continue
        f = B.eval(s)
        if f >= fc: cur, fc = s, f
    return B

PROMPT_METHODS = {"prompt colony (ours)": prompt_colony, "random search": random_prompts, "(1+1)-EA": ea_prompts,
                  "greedy forward selection": greedy_prompts}
P_DETERMINISTIC = {"greedy forward selection"}
P_OURS = "prompt colony (ours)"
"""),
    md("## 13 · Run over the 12 development scans"),
    code(r"""
t0 = time.time(); ROWS5, REF5, TRAJ5 = [], [], []
for k in dev_list:
    ts = time.time()
    v = get_vol(*k); M = medsam2_runs(v); P = build_problem(v, M); final_score().attach(P); sp = P.spacing
    prompts, fair = make_prompts(v, P)
    fairmask = M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else np.zeros(v["gt"].shape, bool)
    inwin = np.zeros(len(fairmask), bool); inwin[P.d_of] = True
    refs = {"nnU-Net alone": v["prob"] > 0.5, "MedSAM2 fair (B3)": fairmask, "MedSAM2 fair, cut to window": fairmask & inwin[:, None, None],
            "MedSAM2, 3 key slices (vote)": (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else np.zeros(v["gt"].shape, bool)}
    n_runs = 0
    if prompts:
        PP = PromptProblem(P, prompts, prompt_runner(v))
        joint = tuple(i for i, p in enumerate(prompts) if p["src"] == "nnU-Net" and p["frac"] in (0.3, 0.5, 0.7))
        if PP.valid(joint): refs["MedSAM2, 3 prompts at once (30/50/70 %)"] = P.ids_to_mask(PP.eval(joint)["ids"])
        for name, fn in PROMPT_METHODS.items():
            for sd in ([0] if name in P_DETERMINISTIC else SEEDS_P):
                tm = time.time(); B = fn(PP, np.random.default_rng(sd), fair); best = PP.eval(B.best)
                ROWS5.append(dict(site=k[0], case=k[1], method=name, seed=sd, **measures(P.ids_to_mask(best["ids"]), P.gt, sp),
                                  F=best["F"], set=str([(prompts[i]["frac"], prompts[i]["src"]) for i in B.best]), size=len(B.best),
                                  runs_used=PROMPT_BUDGET - B.left, seconds=time.time() - tm))
                TRAJ5.append(dict(site=k[0], case=k[1], method=name, seed=sd, traj=[list(map(float, x)) for x in B.traj]))
        refs["best tried set by true Dice (limit)"] = P.ids_to_mask(max(PP.cache.values(), key=lambda r: r["dice"])["ids"])
        n_runs = len(PP.cache); del PP
    for lab, m in refs.items(): REF5.append(dict(site=k[0], case=k[1], label=lab, **measures(m, v["gt"], sp)))
    v.pop("emb", None); del v, P
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(ROWS5).to_csv(OUT / "prompt_methods_per_run.csv", index=False)
    pd.DataFrame(REF5).to_csv(OUT / "prompt_references_per_scan.csv", index=False)
    (OUT / "prompt_trajectories.json").write_text(json.dumps(TRAJ5))
    R = pd.DataFrame([x for x in ROWS5 if (x["site"], x["case"]) == k]); rd = {x["label"]: x["dice"] for x in REF5 if (x["site"], x["case"]) == k}
    mean_of = lambda n: R[R.method == n].dice.mean() if len(R) else float("nan")
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s, {n_runs} MedSAM2 runs | colony {mean_of(P_OURS):.3f} | random {mean_of('random search'):.3f} | "
          f"MedSAM2 fair {rd['MedSAM2 fair (B3)']:.3f}")
ROWS5, REF5 = pd.DataFrame(ROWS5), pd.DataFrame(REF5)
print(f"Done in {(time.time() - t0) / 60:.1f} min")
"""),
    md("## 14 · Results, rules and saved files"),
    code(r"""
scan = pd.concat([ROWS5.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                  REF5[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB = method_table(scan).join(ROWS5.groupby("method").agg(set_size=("size", "mean"), runs=("runs_used", "mean"), seconds=("seconds", "mean")))
TAB = TAB.sort_values("dice", ascending=False)
pd.set_option("display.width", 240); print(TAB.round(3).to_string())

wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice").dropna(subset=[P_OURS])
CMP = compare(wide, P_OURS)
print("\nPrompt colony minus each method:"); print(CMP.round(4).to_string(index=False))
G_M2 = gate(CMP, "MedSAM2 fair (B3)", len(wide)); G_RS = gate(CMP, "random search", len(wide), need_better=False)
print("RULE 1 (beats MedSAM2 fair):", "PASSED" if G_M2 else "NOT PASSED", "| RULE 2 (colony beats random search):", "PASSED" if G_RS else "NOT PASSED")
print("\nChosen prompt sets (colony, seed 0):"); print(ROWS5[(ROWS5.method == P_OURS) & (ROWS5.seed == 0)][["site", "case", "set", "dice"]].to_string(index=False))

TAB.to_csv(OUT / "fx5_methods.csv"); CMP.to_csv(OUT / "fx5_comparisons.csv", index=False)
info = dict(task="fixes fx5: MedSAM2 prompt search, development scans", score_model=str(SCORE_PATH), chosen=CHOSEN, budget_runs=PROMPT_BUDGET,
            seeds=SEEDS_P, positions=POS_FRACS, rule_medsam2=G_M2, rule_random=G_RS, methods=TAB.reset_index().to_dict("records"),
            comparisons=CMP.to_dict("records"), medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx5_info.json").write_text(json.dumps(info, indent=1, default=str))
(OUT / "summary.md").write_text("# Fixes fx5: MedSAM2 prompt search, 12 development scans\n\n"
                                f"- Rule 1 (vs MedSAM2 fair): {'PASSED' if G_M2 else 'NOT PASSED'}\n- Rule 2 (vs random search): {'PASSED' if G_RS else 'NOT PASSED'}\n\n"
                                + TAB.round(3).to_string() + "\n\n" + CMP.round(4).to_string(index=False), encoding="utf-8")
print(f"Done in {info['minutes']} min")
"""),
]
save(cells5, META, "fx5_prompt_search.ipynb")

# =================================================================================================
# fx2b: nnU-Net domain gap (CPU, reads B1's saved tables)
# =================================================================================================
FX2B = r"""
import os, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

IN = Path("/kaggle/input") if os.path.exists("/kaggle/working") else Path("./data")
OUT = Path("/kaggle/working/fx2b_domain_gap" if os.path.exists("/kaggle/working") else "./fx2b_domain_gap"); OUT.mkdir(parents=True, exist_ok=True)
oof_p, dev_p = next(IN.rglob("oof_dice.csv"), None), next(IN.rglob("dev_proposer.csv"), None)
assert oof_p is not None and dev_p is not None, "B1's oof_dice.csv / dev_proposer.csv not found: add the B1 output (v1-1-taskb1)."
oof, dev = pd.read_csv(oof_p), pd.read_csv(dev_p)
dev["single_fold_mean"] = dev[[c for c in dev.columns if c.startswith("fold") and c[4:].isdigit()]].mean(1)

def row(where, d):
    return dict(where=where, scans=len(d), dice_mean=d.mean(), dice_median=d.median(), dice_min=d.min(), below_05=int((d < 0.5).sum()))
rows = [row("RUNMC (training hospital), out-of-fold, single fold model", oof.oof_dice)]
rows += [row(f"{s} (new hospital), 5-fold ensemble", g.nnunet_ens) for s, g in dev.groupby("site")]
rows += [row("12 development scans, 5-fold ensemble", dev.nnunet_ens), row("12 development scans, single fold model (mean of 5)", dev.single_fold_mean)]
GAP = pd.DataFrame(rows); GAP.to_csv(OUT / "domain_gap.csv", index=False)
pd.set_option("display.width", 200); print(GAP.round(3).to_string(index=False))
gap = oof.oof_dice.mean() - dev.single_fold_mean.mean()
print(f"\nDomain gap (same kind of model): RUNMC out-of-fold {oof.oof_dice.mean():.3f} -> development scans {dev.single_fold_mean.mean():.3f} (drop {gap:.3f}).")
print("Training plateau (fx2): pseudo Dice 0.92-0.93 on RUNMC, gain over the last 20 epochs <= 0.0013 in every fold.")
print("Reading: if the drop is large, the proposer is well trained where it was trained and fails at new hospitals because of domain shift.")
cols = [c for c in ["site", "case", "nnunet_ens", "single_fold_mean", "false_slices", "missed_slices", "window_cover", "fold_std"] if c in dev]
print("\nDevelopment scans:"); print(dev[cols].round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 4))
groups = [("RUNMC\n(out-of-fold)", oof.oof_dice)] + [(s, g.nnunet_ens) for s, g in dev.groupby("site")]
ax.boxplot([g for _, g in groups]); ax.set_xticks(range(1, len(groups) + 1)); ax.set_xticklabels([n for n, _ in groups])
ax.set_ylabel("nnU-Net 3D Dice"); ax.set_title("nnU-Net: training hospital vs new hospitals"); fig.tight_layout()
fig.savefig(OUT / "domain_gap.png", dpi=110); plt.show()
(OUT / "fx2b_info.json").write_text(json.dumps(dict(runmc_oof=float(oof.oof_dice.mean()), dev_single_fold=float(dev.single_fold_mean.mean()),
                                                    dev_ensemble=float(dev.nnunet_ens.mean()), gap=float(gap), table=GAP.to_dict("records")), indent=1, default=float))
"""
save([md(r"""
# PheroSAM-3D fixes, notebook 2b: nnU-Net at its training hospital vs at new hospitals (CPU)

fx2 showed nnU-Net stopped improving by epoch 100 (pseudo Dice 0.92–0.93). Pseudo Dice is computed on training patches, so it is optimistic. This notebook reads B1's **real 3D Dice** on whole scans: out-of-fold on the 30 RUNMC scans (`oof_dice.csv`) and on the 12 development scans (`dev_proposer.csv`; no held-out scan). The difference is the **domain gap**, which the paper must name as the cause of the proposer's failures. Nothing is trained or predicted here.

**How to run on Kaggle:** Accelerator None; input `v1-1-taskb1`; Save & Run All (under a minute). Send back the notebook and `fx2b_domain_gap/`.
"""), code(FX2B)], META, "fx2b_domain_gap.ipynb")

# =================================================================================================
# fx6: stronger nnU-Net baseline (DA5 or 3d_fullres), trained on all RUNMC, tested on the 12 development scans
# =================================================================================================
b1 = {i: src(B1["cells"][i]) for i in (2, 7, 9)}
b1_9 = patch(b1[9], 'for s, c in test_list:\n    r = cases[(cases.site == s) & (cases.case == c)].iloc[0]\n    AX[f"{s}_{c}"] = write_case(r.img, r.seg, f"{s}_{c}", RAW / "imagesTs")',
             'for s, c in dev_list:                                   # fx6: development scans only (no held-out scan is written)\n    r = cases[(cases.site == s) & (cases.case == c)].iloc[0]\n    AX[f"{s}_{c}"] = write_case(r.img, r.seg, f"{s}_{c}", RAW / "imagesTs")')
b1_9 = patch(b1_9, 'print("Converted", len(runmc_ids), "training and", len(test_list), "test scans; validation scans per fold:",',
             'print("Converted", len(runmc_ids), "training and", len(dev_list), "development scans; validation scans per fold:",')
FX6_SET = r"""
import os, sys, time, json, shutil, subprocess, random, zipfile, warnings
from pathlib import Path
from importlib.metadata import version as pkg_version
import numpy as np
import pandas as pd

# ---- choose ONE variant per Kaggle session (written before running, entry F3) ----
VARIANT = "2d_DA5"            # "2d_DA5" (heavy augmentation, run first) | "3d_fullres" | "3d_fullres_DA5"
CONFIG, TRAINER = {"2d_DA5": ("2d", "nnUNetTrainerDA5_100epochs"), "3d_fullres": ("3d_fullres", "nnUNetTrainer_100epochs"),
                   "3d_fullres_DA5": ("3d_fullres", "nnUNetTrainerDA5_100epochs")}[VARIANT]
STRONGER_BY = 0.05            # rule: "stronger proposer" if its development Dice >= B1's single-fold mean + 0.05

T_START = time.time()
IN_KAGGLE = os.path.exists("/kaggle/working")
OUT = Path(f"/kaggle/working/fx6_{VARIANT}" if IN_KAGGLE else f"./fx6_{VARIANT}")
TMP = Path("/tmp/fx6_tmp")
INPUT_ROOTS = [Path("/kaggle/input")] if IN_KAGGLE else [Path("./data")]
PROSTATE_GDRIVE_ID = "1TtrjnlnJ1yqr5m4LUGMelKTQXtvZaru-"
SOURCE_SITE = "RUNMC"
TEST_SITES = ["BMC", "BIDMC", "HK", "I2CVB", "UCL"]
DEV_EXPECTED = [("BMC", "Case12"), ("BMC", "Case14"), ("BMC", "Case21"), ("BMC", "Case28"),
                ("BIDMC", "Case05"), ("BIDMC", "Case06"), ("BIDMC", "Case09"), ("BIDMC", "Case12"),
                ("HK", "Case42"), ("HK", "Case43"), ("HK", "Case46"), ("HK", "Case49")]
DATASET_ID, DATASET_NAME, PLANS, SPLIT_SEED = 501, "Dataset501_ProstateRUNMC", "nnUNetPlans", 12345
os.environ.update(nnUNet_raw=str(TMP / "raw"), nnUNet_preprocessed=str(TMP / "preprocessed"),
                  nnUNet_results=str(OUT / "nnunet_results"), nnUNet_compile="f")
RAW = TMP / "raw" / DATASET_NAME
for p in (OUT / "logs", OUT / "dev_prob", RAW / "imagesTr", RAW / "labelsTr", RAW / "imagesTs"): p.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore", category=UserWarning); random.seed(0); np.random.seed(0)
def hours(): return (time.time() - T_START) / 3600
print("nnunetv2", pkg_version("nnunetv2"), "| variant", VARIANT, "->", CONFIG, TRAINER, "| output", OUT)
"""
FX6_TRAIN = r"""
import nnunetv2
def run(cmd, log_name):
    with open(OUT / "logs" / log_name, "a") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy())
    if p.returncode != 0:
        print(open(OUT / "logs" / log_name).read()[-4000:]); raise RuntimeError(f"Command failed: {' '.join(cmd)}")

# A 100-epoch version of nnU-Net's heavy-augmentation trainer (nnUNetTrainerDA5 trains 1000 epochs by default).
# nnU-Net finds trainers by name inside its own package folder, so the small class is written there.
# The __init__ must list nnU-Net's argument names: nnU-Net saves them by name (a *args/**kwargs version fails
# with KeyError: 'args'). Same form as nnU-Net 2.8.1's own nnUNetTrainerDA5_10epochs.
if "DA5" in TRAINER:
    from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import nnUNetTrainerDA5   # stops here if missing
    (Path(nnunetv2.__file__).parent / "training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerDA5_100epochs.py").write_text(
        "import torch\n"
        "from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import nnUNetTrainerDA5\n\n"
        "class nnUNetTrainerDA5_100epochs(nnUNetTrainerDA5):\n"
        "    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,\n"
        "                 device: torch.device = torch.device('cuda')):\n"
        "        super().__init__(plans, configuration, fold, dataset_json, device)\n"
        "        self.num_epochs = 100\n")

t0 = time.time()
run(["nnUNetv2_plan_and_preprocess", "-d", str(DATASET_ID), "-c", CONFIG, "--verify_dataset_integrity", "-np", "4"], "plan.log")
print(f"Preprocessing {(time.time() - t0) / 60:.1f} min")
t0 = time.time()
run(["nnUNetv2_train", str(DATASET_ID), CONFIG, "all", "-tr", TRAINER], "train_all.log")    # one model on all 30 RUNMC scans
TRAIN_H = (time.time() - t0) / 3600
print(f"Training (100 epochs, all 30 RUNMC scans) took {TRAIN_H:.2f} h")
pdir = TMP / "pred"; shutil.rmtree(pdir, ignore_errors=True)
run(["nnUNetv2_predict", "-i", str(RAW / "imagesTs"), "-o", str(pdir), "-d", str(DATASET_ID), "-c", CONFIG, "-tr", TRAINER,
     "-f", "all", "--save_probabilities", "-chk", "checkpoint_final.pth", "-npp", "2", "-nps", "2"], "predict.log")
"""
FX6_REPORT = r"""
def dice3d(a, b):
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool); s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s

b1_dev = next((p for r in INPUT_ROOTS for p in r.rglob("dev_proposer.csv")), None)
B1DEV = pd.read_csv(b1_dev).set_index(["site", "case"]) if b1_dev is not None else None
rows = []
for s, c in dev_list:
    ident = f"{s}_{c}"; gt = get_vol(s, c)["gt"]
    prob = to_ours(np.load(pdir / f"{ident}.npz")["probabilities"][1], AX[ident]).astype(np.float32)
    assert prob.shape == gt.shape, f"{ident}: {prob.shape} vs {gt.shape}"
    np.save(OUT / "dev_prob" / f"{ident}.npy", prob.astype(np.float16))
    on_p, on_g = (prob > 0.5).any((1, 2)), gt.any((1, 2))
    row = dict(site=s, case=c, dice=dice3d(prob > 0.5, gt), false_slices=int((on_p & ~on_g).sum()), missed_slices=int((~on_p & on_g).sum()))
    if B1DEV is not None:
        b = B1DEV.loc[(s, c)]; row.update(b1_ensemble=b.nnunet_ens, b1_single_fold=float(np.mean([b[f"fold{f}"] for f in range(5)])))
    rows.append(row)
DEV = pd.DataFrame(rows); DEV.to_csv(OUT / "fx6_dev_dice.csv", index=False)
pd.set_option("display.width", 200); print(DEV.round(3).to_string(index=False))
print("\nMean per hospital:"); print(DEV.groupby("site").mean(numeric_only=True).round(3).to_string())
m = DEV.dice.mean(); STRONGER = None
if "b1_single_fold" in DEV:
    ref = DEV.b1_single_fold.mean(); STRONGER = bool(m >= ref + STRONGER_BY)
    print(f"\n{VARIANT}: {m:.3f} | B1 single fold {ref:.3f} | B1 5-fold ensemble {DEV.b1_ensemble.mean():.3f} -> "
          f"{'STRONGER proposer (a later pipeline run may use it; log that decision first)' if STRONGER else 'not clearly stronger: B1 stays the proposer'}")
else:
    print("B1 dev_proposer.csv not attached: add v1-1-taskb1 to compare.")
(OUT / "fx6_info.json").write_text(json.dumps(dict(variant=VARIANT, config=CONFIG, trainer=TRAINER, train_hours=TRAIN_H, dev_dice=float(m),
     stronger=STRONGER, rule=f">= B1 single-fold mean + {STRONGER_BY}", nnunetv2=pkg_version("nnunetv2"),
     minutes=round((time.time() - T_START) / 60, 1)), indent=1, default=float))
"""
save([md(r"""
# PheroSAM-3D fixes, notebook 6: a stronger nnU-Net proposer (heavy augmentation or 3D), 12 development scans

A reviewer will ask whether a stronger nnU-Net closes the gap without any search. fx2 showed B1's 2D nnU-Net had stopped improving by epoch 100, and fx2b measures how much it drops at new hospitals. nnU-Net's own answers to domain shift are **heavier data augmentation** (`nnUNetTrainerDA5`) and the **3D configuration** (`3d_fullres`).

This notebook trains **one** model on all 30 RUNMC scans (fold "all", 100 epochs) in the chosen variant and tests it on the **12 development scans only** (no held-out scan is even converted). It is compared with B1's single-fold models (the same kind of model: one network) and B1's 5-fold ensemble.

**Rule (entry F3):** the variant is a "stronger proposer" if its mean development Dice ≥ B1's single-fold mean + 0.05. If so, a later pipeline run may use it as the proposer (a new decision, logged first).

**How to run on Kaggle:** GPU T4, Internet on; input `v1-1-taskb1` (only for the comparison table). Set `VARIANT` in the second code cell (one variant per session; `2d_DA5` first). Save & Run All. Time not measured; B1's 2D folds took about 4.8 h each (fx2), so expect 5–9 h (DA5 augmentation is CPU-heavy). **Not tested here** (nnU-Net is not installed locally): if it stops, send the error.
"""), code(b1[2]), code(FX6_SET), code(b1[7]), code(b1_9), code(FX6_TRAIN), code(FX6_REPORT)], META, "fx6_nnunet_strong.ipynb")
