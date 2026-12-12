"""
Builds the NIC-only GPU notebooks (rules: fixes/FIXES_LOG.md, entries F13 and F14, written before any run):

  fixes/notebooks/fx8_nic_comparison.ipynb      N1 (8 nature-inspired optimisers, no DP/DV) + N4 (DA5 proposer + fallback window)
  fixes/notebooks/fx8b_nic_ablation.ipynb       N2 (ant-colony ablation) + N3 (learned vs true fitness) + V0 vs V1 precision model
  fixes/notebooks/fx9_prompt_search_large.ipynb N6 (larger MedSAM2 prompt search)
  fixes/notebooks/fx11_reference_dv_nic.ipynb   F19: exact DV vs NIC without nudging, score-error study, consensus, cautious score

Every notebook reuses fx4's cells (setup, MedSAM2 runs, problem builder, bank, new score) with small patches, and
removes every DP / DV path: the DV code is cut out and `dp_viterbi_idx` raises an error if anything calls it.
Run from the repository root:   python fixes/code/build_nic_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "fixes" / "notebooks"
FX4 = json.loads((NB_DIR / "fx4_main_v2.ipynb").read_text(encoding="utf-8"))
FX5 = json.loads((NB_DIR / "fx5_prompt_search.ipynb").read_text(encoding="utf-8"))
META = FX4["metadata"]


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n"))


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip("\n"))


def src(cell):
    return "".join(cell["source"])


def patch(s, old, new):
    assert s.count(old) == 1, f"expected exactly 1 match for: {old[:90]!r}"
    return s.replace(old, new)


def cell_with(nb, marker):
    hits = [src(c) for c in nb["cells"] if marker in src(c)]
    assert len(hits) == 1, f"{len(hits)} cells contain {marker!r}"
    return hits[0]


def save(cells, name):
    nb = dict(cells=cells, metadata=META, nbformat=4, nbformat_minor=5)
    (NB_DIR / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote fixes/notebooks/{name} ({len(cells)} cells)")


def setup_cells(out_name):
    """fx4's cells 1-19 (data, MedSAM, MedSAM2, C6 candidates, Phase 2 search code), with a new output folder."""
    cells = []
    for c in FX4["cells"][1:20]:
        s = src(c)
        if '"/kaggle/working/fx4_main"' in s:
            s = patch(s, '"/kaggle/working/fx4_main"', f'"/kaggle/working/{out_name}"')
            s = patch(s, '"./fx4_main"', f'"./{out_name}"')
            s = patch(s, '"/tmp/fx4_main_tmp"', f'"/tmp/{out_name}_tmp"')
        cells.append(md(s) if c["cell_type"] == "markdown" else code(s))
    return cells


# ---- fx4 cells reused (settings + measures, MedSAM2 runs, Part A, Part B without DV) ----
SETTINGS_FX4 = cell_with(FX4, "SEEDS_FX = [0, 1, 2, 3, 4]")
MEDSAM2_RUNS = cell_with(FX4, "def medsam2_runs(v):")
PART_A = cell_with(FX4, "def add_c3(P, M):")
PART_A = patch(PART_A, "prec=true_precision(P, rid, t), dice=P.slice_dice(rid, t),",
               "prec=true_precision(P, rid, t), dice=P.slice_dice(rid, t), area=P.recs[rid].area,")   # F12: areas in pixels
PART_A = patch(PART_A, "medsam2=M is not None,",
               'medsam2=M is not None, fallback=bool(v.get("fallback", False)), lead=v.get("lead", "B1"),')
SCORE = cell_with(FX4, "class NewScore:")
SCORE = patch(SCORE, "        P.C = C\n        build_dv(P)\n", "        P.C = C\n")
SCORE = SCORE[:SCORE.index("def build_dv(P):")] + 'print("New score and shape prior ready (no DV: the exact inner solver is removed).")\n'
RUN_MEDSAM2_MULTI = cell_with(FX5, "def run_medsam2_multi")

# =================================================================================================
# Shared new cells
# =================================================================================================
NIC_SET = r"""
# ---- NIC-only settings (written before running, FIXES_LOG F13 / F14) ----
def dp_viterbi_idx(P):
    raise RuntimeError("NIC-only notebook: DP / DV must not be used")       # any hidden DP use stops the run
def dp_viterbi(P, rng=None, budget=None):
    raise RuntimeError("NIC-only notebook: DP / DV must not be used")

SETTINGS_F = dict(kappa=0.0, w_shape=0.0, l_tr=0.0)   # fx1 / fx4 RUNMC choice of the score settings (all extras off)
FALLBACK_FRAC = 0.25                                  # N4: DA5 prostate < 0.25 x smallest RUNMC gland -> location window
BUDGET_N1 = 1000                                      # main budget (fitness evaluations)
CHECKPOINTS = [25, 50, 100, 200, 300, 400, 600, 800, 1000]   # anytime readouts (best-so-far path)
READ_AT = [200, 600, 1000]                            # the three budgets of N1 (anytime view)
SEEDS_N1 = [0, 1, 2, 3, 4]                            # 5 seeds for every algorithm
TUNE_BUDGET = BUDGET_N1                               # equal tuning: same budget, no nudging, seed 0
ACS_Q0, ACS_XI, ACS_RHO = 0.9, 0.1, 0.1               # ACS: greedy-choice share, local and global evaporation
DE_POP, DE_F, DE_CR = 20, 0.5, 0.9                    # DE/rand/1/bin
MAX_HOURS = 11.0                                      # no new block after 11 h (Kaggle stops at 12 h)
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
def interleave(keys):
    '''BMC, BIDMC, HK, BMC, ... so that a run stopped early still has every hospital.'''
    by = {}
    for k in keys: by.setdefault(k[0], []).append(k)
    return [g[i] for i in range(max(map(len, by.values()))) for g in by.values() if i < len(g)]

def trim(P, n):
    '''Forget the outlines made after the first n (nudged boxes of finished runs), so memory stays flat.
    fx8's first Kaggle run kept them all and slowed to a crawl after 6 scans (FIXES_LOG F13, amendment of 11 Dec).
    Results do not change: the same box gives the same outline again if a later run asks for it.'''
    if len(P.recs) <= n: return
    del P.recs[n:]
    for t in range(P.L): P.keys[t] = {k: r for k, r in P.keys[t].items() if r < n}
    P.iou_cache = {k: v for k, v in P.iou_cache.items() if k[1] < n}          # keys are (small id, large id)
    sc = getattr(P, "scorer", None)
    if sc is not None and hasattr(sc, "p_hat"): sc.p_hat = {r: v for r, v in sc.p_hat.items() if r < n}
    gc.collect()

def ram_gb():
    try:
        import psutil; return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")

def time_left():
    '''False after MAX_HOURS: checked before every single run, so the notebook always ends before Kaggle's 12 h limit.'''
    return (time.time() - T_START) / 3600 < MAX_HOURS

import gc
print("NIC-only settings ready | budget", BUDGET_N1, "| seeds", SEEDS_N1)
"""

DA5_CELL = r"""
def find_da5():
    '''fx6's DA5 nnU-Net maps for the development scans (our orientation, float16).'''
    for r in INPUT_ROOTS:
        for info in sorted(Path(r).rglob("fx6_info.json")):
            j = json.loads(info.read_text())
            if "DA5" in str(j.get("variant", "")) and (info.parent / "dev_prob").exists(): return info.parent / "dev_prob", j
    return None, None

DA5_DIR, DA5_INFO = find_da5()
assert DA5_DIR is not None, "fx6's DA5 output not found: add the finished fx6 notebook (variant 2d_DA5) as an input"
print("DA5 maps:", DA5_DIR, "| fx6 development Dice", round(DA5_INFO.get("dev_dice", float("nan")), 3))

# RUNMC labels only: gland volume, its relative centre along the slices and its length (for the fallback window)
rows = []
for c in runmc_cases:
    r = cases[(cases.site == SOURCE_SITE) & (cases.case == c)].iloc[0]
    _, gt, sp = load_case(r.img, r.seg); on = np.where(gt.any((1, 2)))[0]
    rows.append(dict(case=c, vol_ml=float(gt.sum() * np.prod(sp) / 1000), centre=(on.min() + on.max()) / 2 / max(len(gt) - 1, 1),
                     len_mm=float((on.max() - on.min() + 1) * sp[0])))
RUNMC_Z = pd.DataFrame(rows)
FALLBACK_ML = FALLBACK_FRAC * RUNMC_Z.vol_ml.min()
LOC_CENTRE, LOC_LEN_MM = float(RUNMC_Z.centre.median()), float(RUNMC_Z.len_mm.median())
print(f"Fallback if DA5's prostate < {FALLBACK_ML:.1f} mL | location window: centre at {LOC_CENTRE:.2f} of the slices, {LOC_LEN_MM:.0f} mm long")

def location_map(shape, sp):
    '''RUNMC location window: the typical RUNMC box on the typical RUNMC slices (value 0.6 = "prostate" for every rule).'''
    D, H, W_ = shape; m = np.zeros(shape, np.float32)
    c, half = LOC_CENTRE * (D - 1), LOC_LEN_MM / sp[0] / 2
    lo, hi = max(int(round(c - half)), 0), min(int(round(c + half)), D - 1)
    x0, y0, x1, y1 = [int(round(x)) for x in prior_boxes(H, W_, sp)[0]]
    m[lo:hi + 1, y0:y1 + 1, x0:x1 + 1] = 0.6
    return m

_get_vol_b1 = globals().get("_get_vol_b1", get_vol)
def get_vol(site, case, with_emb=True, weak_seed=None):
    '''Development scans: DA5 leads (or the location map if DA5 finds almost nothing); B1's maps stay as extra candidate maps.
    RUNMC scans are unchanged (B1's out-of-fold maps: the training data of the score).'''
    v = _get_vol_b1(site, case, with_emb, weak_seed)
    if site == SOURCE_SITE: return v
    da5 = np.load(DA5_DIR / f"{site}_{case}.npy").astype(np.float32)
    assert da5.shape == v["gt"].shape, f"{site} {case}: DA5 {da5.shape} vs mask {v['gt'].shape}"
    v["da5"], v["b1_ens"] = da5, v["maps"][0]
    v["da5_ml"] = float((da5 > 0.5).sum() * np.prod(v["spacing"]) / 1000)
    v["fallback"] = v["da5_ml"] < FALLBACK_ML
    lead = location_map(da5.shape, v["spacing"]) if v["fallback"] else da5
    v["maps"] = [lead] + ([da5] if v["fallback"] else []) + v["maps"]
    v["prob"], v["lead"] = v["maps"][0], ("location" if v["fallback"] else "DA5")
    return v

for s, c in dev_list:
    v = get_vol(s, c, with_emb=False)
    print(f"{s} {c}: DA5 prostate {v['da5_ml']:.1f} mL -> lead map: {v['lead']}")
del v
"""

MODEL_CELL = r"""
FINAL_MODEL = BagModel(BANK[BANK.role != "dev"]); G_SCALE = g_scale_from(SCANA[SCANA.role != "dev"])
FOLD_MODELS = {f: (BagModel(BANK[(BANK.role != "dev") & (BANK.fold != f)]), g_scale_from(SCANA[(SCANA.role != "dev") & (SCANA.fold != f)]))
               for f in range(len(SPLITS))}                       # out-of-fold models, for tuning on weakened RUNMC
def final_score(): return NewScore(FINAL_MODEL, G_SCALE, **SETTINGS_F)
dev_rows = BANK[BANK.role == "dev"]; mu, _ = FINAL_MODEL.predict(dev_rows)
print(f"Precision model V0: {BANK[BANK.role != 'dev'].scan.nunique()} RUNMC scans (incl. weakened) | G scale {G_SCALE:.3f} | "
      f"development outline AUC (precision > 0.5) {roc_auc_score(dev_rows.prec > 0.5, mu):.3f} (fx4: 0.857)")
"""

METHODS = r"""
# ---- shared pieces ----
def greedy_idx(P):
    '''Same start for every algorithm: on each slice the option with the highest heuristic (p_hat; "no organ": 1 - presence).'''
    return np.argmax(P.C, 1)

def sample_offsets(P, idx, arch_off, arch_f, rng, refining, wr):
    '''ACO_R box nudges (as the Phase 2 colony): reuse each box's best offset; about N_REFINE slices per ant explore.'''
    A, L = idx.shape
    n_obj = max(1, int((idx != 0).sum(1).mean())); p_new = min(1.0, N_REFINE / n_obj) if refining else 0.0
    off = np.zeros((A, L, 4))
    for t in range(L):
        if t in P.fixed: continue
        for j in np.unique(idx[:, t]):
            if j == 0: continue
            ants = np.where(idx[:, t] == j)[0]
            ao = arch_off[t, j][np.argsort(-arch_f[t, j])]
            explore = rng.random(len(ants)) < p_new
            off[ants, t] = ao[0]
            if explore.any():
                rsel = rng.choice(ARCHIVE_K, size=int(explore.sum()), p=wr)
                sig = XI * np.abs(ao[None] - ao[rsel][:, None]).sum(1) / (ARCHIVE_K - 1)
                off[ants[explore], t] = clip_off(rng.normal(ao[rsel], np.maximum(sig, 1e-4)))
    return off

def update_archive(P, idx, off, f, arch_off, arch_f):
    for t in range(P.L):
        for j in np.unique(idx[:, t]):
            if j == 0: continue
            sel = idx[:, t] == j
            ao = np.concatenate([arch_off[t, j], off[sel, t]]); af = np.concatenate([arch_f[t, j], f[sel]])
            _, first = np.unique(np.round(ao, 3), axis=0, return_index=True)
            first = first[np.argsort(-af[first])][:ARCHIVE_K]
            arch_off[t, j, :len(first)], arch_f[t, j, :len(first)] = ao[first], af[first]

def enc_bounds(P, refine):
    '''Continuous encoding (PSO, DE, CMA-ES): per slice, a position in the list of allowed options (+ 4 box offsets).'''
    al = allowed_lists(P); nal = np.array([len(a) for a in al]); D = 5 if refine else 1
    lo, hi = np.zeros((P.L, D)), np.zeros((P.L, D)); hi[:, 0] = nal - 1e-6
    if refine: lo[:, 1:], hi[:, 1:] = -OFF_LIMIT, OFF_LIMIT
    return al, nal, lo, hi

def decode_x(P, x, al, nal, refine):
    pos = np.minimum(np.floor(x[..., 0]).astype(int), nal - 1)
    idx = np.array([[al[t][pos[a, t]] for t in range(P.L)] for a in range(len(x))])
    return idx, (zero_fixed(P, x[..., 1:].copy()) if refine else None)

def greedy_x(P, al, D):
    g = greedy_idx(P); x = np.zeros((P.L, D)); x[:, 0] = [al[t].index(int(g[t])) + 0.5 for t in range(P.L)]
    return x

# ---- 1. ACO (ours): MMAS + ACO_R, slice-by-slice construction, no DP seed (Phase 2's colony with dp_seed=False) ----
def aco(P, rng, budget, refine=True, variant="MMAS"):
    return colony(P, rng, budget=budget, variant=variant, dp_seed=False, refine=refine, n_rounds=int(np.ceil(budget / N_ANTS)))

# ---- 2. ACS: pseudo-random proportional rule, local and global pheromone update, same ACO_R nudging ----
def acs(P, rng, budget, refine=True):
    tr = Tracker(P, budget); L, nmax = P.L, P.nmax
    eta = np.where(np.isfinite(P.C), np.maximum(P.C, 1e-3), 0.0) ** BETA
    kap = (P.K + KAPPA_EPS) ** GAMMA
    f0 = tr.eval(greedy_idx(P)[None], np.zeros((1, L, 4)) if refine else None)[0]
    tau0 = max(f0, 1e-3); tau = np.full((L + 1, nmax, nmax), tau0)
    arch_off = np.concatenate([np.zeros((L, nmax, 1, 4)), clip_off(rng.normal(0, SIGMA0, (L, nmax, ARCHIVE_K - 1, 4)))], 2)
    arch_f = np.full((L, nmax, ARCHIVE_K), -np.inf); arch_f[:, :, 0] = f0
    wr = aco_r_weights(ARCHIVE_K); r = 0
    while tr.left > 0:
        A = min(N_ANTS, tr.left); idx = np.zeros((A, L), int); cur = np.zeros(A, int)
        for t in range(L):
            Pm = (tau[t] * kap[t] * eta[t][None])[cur]
            best = Pm.argmax(1); Pn = Pm / Pm.sum(1, keepdims=True)
            roll = (rng.random((A, 1)) < Pn.cumsum(1)).argmax(1)
            nxt = np.where(rng.random(A) < ACS_Q0, best, roll)
            tau[t, cur, nxt] = (1 - ACS_XI) * tau[t, cur, nxt] + ACS_XI * tau0      # local update
            cur = nxt; idx[:, t] = cur
        tau[L, cur, 0] = (1 - ACS_XI) * tau[L, cur, 0] + ACS_XI * tau0
        off = sample_offsets(P, idx, arch_off, arch_f, rng, r >= REFINE_START, wr) if refine else None
        f = tr.eval(idx, off)
        if refine: update_archive(P, idx, off, f, arch_off, arch_f)
        ext = np.r_[0, tr.best_idx, 0]; e = (np.arange(L + 1), ext[:-1], ext[1:])
        tau[e] = (1 - ACS_RHO) * tau[e] + ACS_RHO * tr.best_f                      # global update: best-so-far path
        r += 1
    return tr.result(rounds=r)

# ---- 3. GA and 6. SA: Phase 2's code (both start from the greedy path) ----
# ---- 4. DE/rand/1/bin on the continuous encoding (one individual starts on the greedy path) ----
def de_search(P, rng, budget, refine=True):
    tr = Tracker(P, budget); al, nal, lo, hi = enc_bounds(P, refine); NP, L, D = DE_POP, P.L, lo.shape[1]
    x = rng.uniform(lo, hi, (NP, L, D)); x[0] = greedy_x(P, al, D)
    f = tr.eval(*decode_x(P, x, al, nal, refine))
    while tr.left > 0:
        trial = x.copy()
        for i in range(NP):
            a, b, c = rng.choice([j for j in range(NP) if j != i], 3, replace=False)
            v = np.clip(x[a] + DE_F * (x[b] - x[c]), lo, hi)
            cross = rng.random((L, D)) < DE_CR; cross[rng.integers(L), rng.integers(D)] = True
            trial[i] = np.where(cross, v, x[i])
        ft = tr.eval(*decode_x(P, trial, al, nal, refine))
        better = ft >= f; x[better], f[better] = trial[better], ft[better]
    return tr.result()

# ---- 5. PSO on the continuous encoding (particle 0 starts on the greedy path) ----
def pso_g(P, rng, budget, refine=True):
    tr = Tracker(P, budget); al, nal, lo, hi = enc_bounds(P, refine); A, L, D = N_ANTS, P.L, lo.shape[1]
    x = rng.uniform(lo, hi, (A, L, D)); x[0] = greedy_x(P, al, D); vel = rng.normal(0, 0.1, (A, L, D)) * (hi - lo)
    f = tr.eval(*decode_x(P, x, al, nal, refine)); pbest, pf = x.copy(), f.copy()
    while tr.left > 0:
        g = pbest[int(np.argmax(pf))]
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        vel = PSO_W * vel + PSO_C1 * r1 * (pbest - x) + PSO_C2 * r2 * (g[None] - x)
        x = np.clip(x + vel, lo, hi)
        f = tr.eval(*decode_x(P, x, al, nal, refine)); better = f > pf
        pbest[better], pf[better] = x[better], f[better]
    return tr.result()

# ---- 7. CMA-ES on the same continuous encoding, scaled to [0, 1] (the greedy start is injected) ----
def cmaes_full(P, rng, budget, refine=True):
    tr = Tracker(P, budget); al, nal, lo, hi = enc_bounds(P, refine); L, D = P.L, lo.shape[1]; span = hi - lo
    x0 = ((greedy_x(P, al, D) - lo) / span).ravel()
    es = cma.CMAEvolutionStrategy(x0, CMA_SIGMA0, {"popsize": CMA_POP, "seed": int(rng.integers(1, 2 ** 31 - 1)),
                                                   "verbose": -9, "bounds": [0, 1]})
    es.inject([x0], force=True)
    while tr.left > 0 and not es.stop():
        X = es.ask()
        xs = lo + np.clip(np.array(X).reshape(-1, L, D), 0, 1 - 1e-9) * span
        f = tr.eval(*decode_x(P, xs, al, nal, refine))
        es.tell(X, [-v if np.isfinite(v) else 1e9 for v in f])
    return tr.result()

# ---- 8. random search (the greedy path first, then uniform random paths and offsets) ----
def random_search_g(P, rng, budget, refine=True):
    tr = Tracker(P, budget); tr.eval(greedy_idx(P)[None], np.zeros((1, P.L, 4)) if refine else None)
    while tr.left > 0:
        A = min(N_ANTS, tr.left); idx = random_idx(P, rng, A)
        off = zero_fixed(P, rng.uniform(-OFF_LIMIT, OFF_LIMIT, (A, P.L, 4))) if refine else None
        tr.eval(idx, off)
    return tr.result()

ACO = "ACO: MMAS + ACO_R (ours)"
NIC = {ACO: aco, "ACS (+ ACO_R)": acs,
       "GA": lambda P, rng, b, refine=True: genetic_algorithm(P, rng, budget=b, refine=refine),
       "DE": de_search, "PSO": pso_g,
       "SA": lambda P, rng, b, refine=True: simulated_annealing(P, rng, budget=b, refine=refine),
       "CMA-ES": cmaes_full, "random search": random_search_g}
if not HAVE_CMA:
    NIC.pop("CMA-ES"); print("WARNING: the cma package is missing, CMA-ES is skipped")

def run_one(P, name, sd, budget, refine=True, cfg=None, fn=None):
    '''One run: final measures, F, evaluations, MedSAM calls, time, best Dice seen on the way, and anytime readouts.'''
    tm = time.time(); fn = fn or NIC[name]; n0 = len(P.recs)
    with use_globals(TUNED.get(name, {}) if cfg is None else cfg): r = fn(P, np.random.default_rng(sd), budget, refine=refine)
    traj = r["traj"]
    row = dict(**measures(P.ids_to_mask(r["ids"]), P.gt, P.spacing), fitness=r["f"], evals=r["evals"], calls=r["calls"],
               seconds=time.time() - tm, dice_max_seen=max([x[2] for x in traj]) if traj else np.nan)
    for c in CHECKPOINTS:
        sel = [x for x in traj if x[0] <= c] if c <= budget else []
        row[f"F@{c}"], row[f"dice@{c}"] = (sel[-1][1], sel[-1][2]) if sel else (np.nan, np.nan)
    trim(P, n0)                                                   # memory back to the C3 outlines
    return row

def previous_rows(fname):
    '''Resume: rows of an earlier run of this notebook attached as an input (same output folder name).'''
    hits = sorted(p for r in INPUT_ROOTS for p in Path(r).rglob(f"{OUT.name}/{fname}"))
    if not hits: return []
    print("Resuming from", hits[0]); return pd.read_csv(hits[0]).to_dict("records")

print(len(NIC), "nature-inspired algorithms:", list(NIC))
"""

TUNING = r"""
_ACO = [(RHO, BETA), (0.05, 2.0), (0.2, 2.0), (0.1, 1.0), (0.1, 3.0), (0.2, 1.0)]             # first = default
TUNE_SPACE = {ACO: [dict(RHO=r, BETA=b) for r, b in _ACO],
              "ACS (+ ACO_R)": [dict(ACS_Q0=q, ACS_RHO=r) for q, r in [(ACS_Q0, ACS_RHO), (0.5, 0.1), (0.95, 0.1), (0.9, 0.05), (0.9, 0.2), (0.7, 0.2)]],
              "GA": [dict(GA_POP=p, GA_PMUT=m) for p, m in [(GA_POP, GA_PMUT), (10, 0.1), (40, 0.1), (20, 0.05), (20, 0.2), (10, 0.2)]],
              "DE": [dict(DE_F=a, DE_CR=c) for a, c in [(DE_F, DE_CR), (0.5, 0.3), (0.8, 0.9), (0.3, 0.9), (0.8, 0.3), (0.5, 0.1)]],
              "PSO": [dict(PSO_W=w, PSO_C1=c1, PSO_C2=c2) for w, c1, c2 in [(PSO_W, PSO_C1, PSO_C2), (0.5, 1.5, 1.5), (0.9, 1.5, 1.5), (0.7, 1.0, 1.0), (0.7, 2.0, 2.0), (0.4, 1.0, 1.0)]],
              "SA": [dict(SA_T0=a, SA_T1=b) for a, b in [(SA_T0, SA_T1), (0.02, 0.001), (0.1, 0.001), (0.05, 0.0001), (0.2, 0.01), (0.01, 0.0001)]],
              "CMA-ES": [dict(CMA_SIGMA0=s, CMA_POP=p) for s, p in [(CMA_SIGMA0, CMA_POP), (0.05, 12), (0.3, 12), (0.15, 6), (0.15, 24), (0.3, 24)]],
              "random search": [{}]}
TUNE_SPACE = {k: v for k, v in TUNE_SPACE.items() if k in NIC}

t0 = time.time(); tune_cases = []
for f in range(len(SPLITS)):
    tune_cases += [c for c in sorted(WEAK_P) if FOLD_OF.get(c) == f and WEAK_P[c].feasible][:max(TUNE_SCANS // len(SPLITS), 1)]
TROWS = []
for case in tune_cases:
    P = WEAK_P[case]; m_f, g_f = FOLD_MODELS[FOLD_OF[case]]
    NewScore(m_f, g_f, **SETTINGS_F).attach(P)                     # the fold's out-of-fold model: P was not in its training data
    for name, cfgs in TUNE_SPACE.items():
        for ci, cfg in enumerate(cfgs):
            with use_globals(cfg): r = NIC[name](P, np.random.default_rng(0), TUNE_BUDGET, refine=False)
            TROWS.append(dict(case=case, method=name, config=ci, F=r["f"]))
TROWS = pd.DataFrame(TROWS); TROWS.to_csv(OUT / "equal_tuning.csv", index=False)
TUNED = {}
for name, cfgs in TUNE_SPACE.items():
    mean_f = TROWS[TROWS.method == name].groupby("config").F.mean()
    best = int(mean_f.idxmax()); best = best if mean_f[best] > mean_f[0] + 1e-4 else 0
    TUNED[name] = cfgs[best]
    print(f"{name}: config {best} {cfgs[best]} | mean F {mean_f[best]:.4f} (default {mean_f[0]:.4f})")
print(f"Equal tuning on {len(tune_cases)} weakened RUNMC scans (no DV start, no nudging): {(time.time() - t0) / 60:.1f} min")
"""

STATS = r"""
def friedman(wide, cols):
    '''Friedman test (scans = blocks), mean ranks (1 = best Dice) and the Nemenyi critical difference (alpha 0.05).'''
    w = wide[cols].dropna(); k, n = len(cols), len(w)
    p = stats.friedmanchisquare(*[w[c] for c in cols]).pvalue if k >= 3 and n >= 2 else np.nan
    ranks = w.rank(axis=1, ascending=False).mean().sort_values()
    cd = NEMENYI_Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * max(n, 1)))
    return p, ranks, cd

def cd_plot(ranks, cd, path, title):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.scatter(ranks.values, np.zeros(len(ranks)), color="#2a78d6", zorder=3)
    for i, (m, x) in enumerate(ranks.items()):
        ax.annotate(m, (x, 0), xytext=(x, 0.35 + 0.28 * (i % 4)), fontsize=7, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.plot([ranks.min(), ranks.min() + cd], [-0.35, -0.35], lw=3, color="k"); ax.text(ranks.min(), -0.65, f"critical difference {cd:.2f}", fontsize=8)
    ax.set_xlabel("mean rank over the development scans (1 = best)"); ax.set_yticks([]); ax.set_ylim(-0.9, 1.5); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110, bbox_inches="tight"); plt.show()

def anytime_plot(R, group, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for lab, g in R.groupby(group):
        xs = [c for c in CHECKPOINTS if g[f"dice@{c}"].notna().any()]
        style = dict(lw=2.5, color="#2a78d6") if ACO in str(lab) else dict(lw=1)
        ax[0].plot(xs, [g[f"F@{c}"].mean() for c in xs], label=lab, **style)
        ax[1].plot(xs, [g[f"dice@{c}"].mean() for c in xs], label=lab, **style)
    ax[0].set_title("fitness F of the best-so-far solution"); ax[1].set_title("true 3D Dice of the best-so-far solution")
    for a in ax: a.set_xlabel("fitness evaluations"); a.set_xscale("log")
    ax[1].legend(fontsize=7, loc="lower right"); fig.suptitle(title, fontsize=9); fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.show()
"""

# =================================================================================================
# fx8: N1 + N4
# =================================================================================================
FX8_TITLE = r"""
# PheroSAM-3D fixes, notebook 8: nature-inspired optimisers compared fairly, no DP or DV (12 development scans)

**Rules:** `fixes/FIXES_LOG.md`, entry F13, written before running. This notebook runs **N1** (the comparison) and **N4** (a better proposer with a fallback window). fx8b runs N2 and N3 on the same setup.

**What changes from fx4:**
1. **No DP, no DV.** The exact inner solver is removed, and `dp_viterbi_idx` raises an error if anything calls it. Every algorithm builds complete solutions by itself: one outline or none per slice, plus continuous box nudges (MedSAM re-run on the moved box).
2. **Eight algorithms, all from scratch, with the same start** (the greedy path, highest p̂ per slice):
   - **ACO (ours): MMAS + ACO_R**;
   - ACS;
   - GA;
   - DE;
   - PSO;
   - SA;
   - CMA-ES;
   - random search.
3. **Equal tuning:** 6 configurations each, on weakened RUNMC scans, by fitness F (never by Dice).
4. **Budget 1000** fitness evaluations, 5 seeds. Results at 200 / 600 are read from the same runs (anytime view).
5. **N4 proposer:** fx6's DA5 nnU-Net leads on the development scans. If it finds almost nothing, a **RUNMC location window** takes over. B1's maps stay as extra candidate boxes.
6. **The bank stores outline areas** (the lesson of fx7 / F12).

**Fitness:** fx4's new score F (surrogate 3D Dice + 0.1 smoothness, all other terms off). The precision model is retrained here exactly as in fx4, on RUNMC + weakened RUNMC only.

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs:
  - `v1-1-taskb1` and `nic-ph2-step1` (as fx4);
  - **the finished fx6 notebook** (output folder `fx6_2d_DA5`).
- Save & Run All.
- **Time:** not measured. My estimate is 7–9 h (Part A took 8 min in fx4; the 8 × 5 × 12 runs dominate).
- **Time guard:** the notebook starts nothing new after 11 h. If it stops early, run it again with this notebook's output attached as an input, and it continues where it stopped.
- Send back the saved notebook and the folder `fx8_nic/`.
"""

RUN_N1 = r"""
RUNS = previous_rows("methods_per_run.csv"); REFS = []
DONE = {(x["site"], x["case"], x["method"], int(x["seed"])) for x in RUNS}
t0 = time.time(); STOPPED = False
for k in interleave(dev_list):
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]
    v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"]); final_score().attach(P)
    fair = M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else np.zeros(v["gt"].shape, bool)
    vote = (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else np.zeros(v["gt"].shape, bool)
    refs = {"nnU-Net DA5 alone": v["da5"] > 0.5, "nnU-Net B1 ensemble alone": v["b1_ens"] > 0.5,
            "MedSAM + DA5 box": medsam_nnunet_box(dict(v, prob=v["da5"])), "MedSAM2 fair (B3)": fair,
            "MedSAM2, 3 key slices (vote)": vote, "greedy path (no search)": P.ids_to_mask(P.resolve(greedy_idx(P)[None])[0]),
            "perfect per-slice choice (C3, labels)": P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0])}
    for lab, m in refs.items(): REFS.append(dict(site=k[0], case=k[1], label=lab, lead=v["lead"], **measures(m, v["gt"], P.spacing)))
    for name in NIC:
        ta, new = time.time(), []
        for sd in SEEDS_N1:
            if (k[0], k[1], name, sd) in DONE: continue
            if not time_left(): STOPPED = True; break
            new.append(dict(site=k[0], case=k[1], method=name, seed=sd, budget=BUDGET_N1, **run_one(P, name, sd, BUDGET_N1)))
        RUNS += new; pd.DataFrame(RUNS).to_csv(OUT / "methods_per_run.csv", index=False)
        if new: print(f"   {k[0]} {k[1]} | {name}: {len(new)} runs, mean Dice {np.mean([x['dice'] for x in new]):.3f}, "
                      f"{time.time() - ta:.0f} s | RAM {ram_gb():.1f} GB | {(time.time() - T_START) / 3600:.2f} h", flush=True)
        if STOPPED: break
    pd.DataFrame(REFS).to_csv(OUT / "references_per_scan.csv", index=False)
    v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    R = pd.DataFrame([x for x in RUNS if (x["site"], x["case"]) == k])
    mean_of = lambda n: R[R.method == n].dice.mean() if len(R) else float("nan")
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s | " + " | ".join(f"{n.split(':')[0]} {mean_of(n):.3f}" for n in NIC) +
          f" | perfect choice {[x for x in REFS if (x['site'], x['case']) == k][-1]['dice']:.3f}")
    if STOPPED: print(f"STOPPED by the {MAX_HOURS} h guard: run again with this output attached to finish"); break
RUNS, REFS = pd.DataFrame(RUNS), pd.DataFrame(REFS)
print(f"Runs done in {(time.time() - t0) / 60:.1f} min")
"""

RESULTS_N1 = STATS + r"""
ALGOS = list(NIC); n_expected = len(ALGOS) * len(SEEDS_N1) * len(dev_list)
COMPLETE = len(RUNS) == n_expected
if not COMPLETE: print(f"WARNING: {len(RUNS)} of {n_expected} runs: the rules below are not final")
scan = pd.concat([RUNS.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                  REFS[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB = method_table(scan).join(RUNS.groupby("method").agg(evals=("evals", "mean"), medsam_calls=("calls", "mean"), seconds=("seconds", "mean"),
                                                         over_opt=("dice_max_seen", "mean")))
TAB["over_opt"] = TAB.over_opt - TAB.dice                     # best Dice seen on the way - final Dice (algorithms only)
TAB = TAB.sort_values("dice", ascending=False)
pd.set_option("display.width", 260); print(TAB.round(3).to_string())

wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice")
CMP = compare(wide[ALGOS], ACO)
print("\nN1: ACO minus each other algorithm (budget 1000, mean over 5 seeds per scan):"); print(CMP.round(4).to_string(index=False))
GATE_N1 = {o: gate(CMP, o, len(wide)) for o in ALGOS if o != ACO}
N1_PASSED = all(GATE_N1.values()) and COMPLETE
print("N1:", "PASSED" if N1_PASSED else "NOT PASSED")
CMP_REF = compare(wide, ACO); print("\nACO minus the references (reported):")
print(CMP_REF[~CMP_REF.other.isin(ALGOS)].round(4).to_string(index=False))

READ = pd.DataFrame({b: RUNS.groupby(["method", "site", "case"])[f"dice@{b}"].mean().groupby("method").mean() for b in READ_AT})
READ.columns = [f"Dice at {b}" for b in READ_AT]; print("\nAnytime view (mean Dice of the best-so-far solution):"); print(READ.round(3).to_string())
FR = {}
for b in READ_AT:
    wb = RUNS.groupby(["method", "site", "case"])[f"dice@{b}"].mean().unstack(0)
    FR[b] = friedman(wb, ALGOS); print(f"Friedman at {b}: p = {FR[b][0]:.4g} | CD {FR[b][2]:.2f} | mean ranks: " +
                                       ", ".join(f"{m} {r:.2f}" for m, r in FR[b][1].items()))
cd_plot(FR[BUDGET_N1][1], FR[BUDGET_N1][2], OUT / "figures" / "cd_diagram.png", f"N1, {BUDGET_N1} evaluations, Nemenyi alpha 0.05")
anytime_plot(RUNS, "method", OUT / "figures" / "anytime.png", "N1: learned fitness, 5 seeds x 12 scans")

# N4: candidates and window on BIDMC (perfect per-slice choice, labels) against fx4
bid = scan[scan.site == "BIDMC"].groupby("label").dice.mean()
N4_VALUE = float(bid.get("perfect per-slice choice (C3, labels)", np.nan)); N4_PASSED = bool(N4_VALUE >= 0.818 + 0.05)
print(f"\nN4: BIDMC perfect per-slice choice {N4_VALUE:.3f} (fx4 0.818; rule >= 0.868) -> {'PASSED' if N4_PASSED else 'NOT PASSED'}"
      f" | ACO on BIDMC {bid.get(ACO, np.nan):.3f} | lead maps: " + str(SCANA[SCANA.role == 'dev'][['site', 'case', 'lead']].values.tolist()))

TAB.to_csv(OUT / "fx8_methods.csv"); CMP.to_csv(OUT / "fx8_comparisons.csv", index=False); READ.to_csv(OUT / "fx8_anytime.csv")
info = dict(task="fixes fx8: N1 + N4, development scans, no DP/DV", budget=BUDGET_N1, seeds=SEEDS_N1, tuned=TUNED, complete=COMPLETE,
            n1_passed=N1_PASSED, gate_n1=GATE_N1, n4_value=N4_VALUE, n4_passed=N4_PASSED, settings=SETTINGS_F, g_scale=G_SCALE,
            friedman={b: dict(p=FR[b][0], cd=FR[b][2], ranks=FR[b][1].to_dict()) for b in READ_AT},
            fallback_ml=FALLBACK_ML, da5=str(DA5_DIR), methods=TAB.reset_index().to_dict("records"), comparisons=CMP.to_dict("records"),
            medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx8_info.json").write_text(json.dumps(info, indent=1, default=str))
lines = ["# Fixes fx8: N1 + N4, 12 development scans, no DP / DV (rules: FIXES_LOG F13)", "",
         f"- Runs complete: {COMPLETE} ({len(RUNS)} of {n_expected})", f"- Equal tuning: {TUNED}",
         f"- **N1: {'PASSED' if N1_PASSED else 'NOT PASSED'}** {GATE_N1}",
         f"- **N4: {'PASSED' if N4_PASSED else 'NOT PASSED'}** (BIDMC perfect choice {N4_VALUE:.3f}, rule >= 0.868)", "",
         "## All methods and references (budget 1000)", "", TAB.round(3).to_string(), "",
         "## ACO minus each algorithm", "", CMP.round(4).to_string(index=False), "",
         "## Anytime view", "", READ.round(3).to_string(), "",
         "## Friedman mean ranks", ""] + [f"- {b}: p = {FR[b][0]:.4g}, CD {FR[b][2]:.2f}, " + ", ".join(f"{m} {r:.2f}" for m, r in FR[b][1].items()) for b in READ_AT]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {info['minutes']} min on {DEVICE}")
"""

# =================================================================================================
# fx8b: N2 + N3 + V0 vs V1
# =================================================================================================
FX8B_TITLE = r"""
# PheroSAM-3D fixes, notebook 8b: ant-colony ablation, robustness to the fitness, and the precision model (12 development scans)

**Rules:** `fixes/FIXES_LOG.md`, entry F13, written before running. The setup is the same as fx8: DA5 proposer with the fallback window, C3, fitness F, no DP or DV anywhere, and the same equal tuning.

- **N2, ablation of the ant colony** (budget 1000, 5 seeds):
  - full;
  - no pheromone (α = 0);
  - no heuristic (every allowed option gets the same p̂ value, γ = 0);
  - Ant System update instead of MMAS;
  - no ACO_R nudging.
  - A part is kept only if removing it costs ≥ 0.005 mean Dice or ≥ 1.0 mean rank.
- **N3, robustness** (budget 600, 3 seeds, all 8 algorithms):
  - with the **learned** fitness;
  - with the **true-Dice** fitness (true precision + true volume, so the surrogate equals the real 3D Dice; labels, an upper limit).
  - It shows which optimiser over-optimises least. Reported, no rule.
- **V0 vs V1** (from fx7 / F12): the full ACO with fx7's V1 precision model (within-scan rank features) against V0, same seeds. V1 is adopted only if it gains ≥ +0.01, CI above 0, better on ≥ 8 of 12.

**How to run on Kaggle:** as fx8 (inputs `v1-1-taskb1`, `nic-ph2-step1`, the finished fx6 notebook), Save & Run All. Time not measured; my estimate is 6–8 h. It has the same 11 h guard and resume. Send back the saved notebook and the folder `fx8b_nic/`.
"""

V1_CELL = r"""
# ---- V1 precision model (fx7): fx4's 14 features + 6 within-scan rank features (ranks against the scan's C3 outlines) ----
V1_RANK = ["stab", "iou_pred", "m2_iou_fair", "m2_iou_mean", "nb_iou", "area_ref"]
V1_FEATS = FX_FEATS + [f"r_{f}" for f in V1_RANK]

class BagV1:
    '''Same as fx4's BagModel (5 bagged regressors, bootstrap over scans), on the V1 features.'''
    def __init__(self, df, seed=0):
        rng = np.random.default_rng(seed); scans = df.scan.unique(); groups = {s: g for s, g in df.groupby("scan")}
        self.models = []
        for b in range(N_BAG):
            part = pd.concat([groups[s] for s in rng.choice(scans, len(scans), replace=True)])
            self.models.append(HistGradientBoostingRegressor(**HGB_FX, random_state=b).fit(part[V1_FEATS], part.prec))
    def predict(self, X):
        Y = np.stack([m.predict(X[V1_FEATS]) for m in self.models]); return Y.mean(0), Y.std(0)

BANK_V1 = BANK.copy()
for f in V1_RANK: BANK_V1[f"r_{f}"] = BANK_V1.groupby("scan")[f].rank(method="max", pct=True)    # share of the scan's outlines <= value
MODEL_V1 = BagV1(BANK_V1[BANK_V1.role != "dev"])

class NewScoreV1(NewScore):
    '''The new score with p_hat from V1. New outlines (nudged boxes) are ranked against the scan's C3 outlines.'''
    def attach(self, P):
        self.P = P; base = pd.DataFrame([fx_features(P, t, r) for t in range(P.L) for r in P.cand_ids[t][1:]])
        self.base_sorted = {f: np.sort(base[f].values) if len(base) else np.zeros(0) for f in V1_RANK}
        return super().attach(P)
    def predict(self, pairs):
        todo = list(dict.fromkeys((t, int(r)) for t, r in pairs if r not in self.p_hat))
        if todo:
            X = pd.DataFrame([fx_features(self.P, t, r) for t, r in todo])
            for f in V1_RANK:
                s = self.base_sorted[f]; X[f"r_{f}"] = np.searchsorted(s, X[f].values, side="right") / max(len(s), 1)
            mu, sd = self.model.predict(X)
            self.p_hat.update(zip([r for _, r in todo], np.clip(mu - self.kappa * sd, 0.0, 1.0)))

class TrueScore(NewScore):
    '''Upper-limit fitness (labels): true precision of every outline and the true volume, so D_hat = the true 3D Dice.'''
    def __init__(self): super().__init__(None, 1.0, **SETTINGS_F)
    def attach(self, P):
        super().attach(P); self.G = max(float(P.gt.sum()), 1.0); return self
    def predict(self, pairs):
        for t, r in pairs:
            if int(r) not in self.p_hat: self.p_hat[int(r)] = true_precision(self.P, int(r), t)

dv1 = BANK_V1[BANK_V1.role == "dev"]
print(f"V1 model ready | development outline AUC {roc_auc_score(dv1.prec > 0.5, MODEL_V1.predict(dv1)[0]):.3f} (fx7: 0.864)")
SCORES = {"learned (V0)": final_score, "true Dice (labels)": lambda: TrueScore(), "learned (V1)": lambda: NewScoreV1(MODEL_V1, G_SCALE, **SETTINGS_F)}
"""

RUN_B = r"""
N2_VARIANTS = {"ACO full": ({}, {}), "no pheromone (alpha 0)": ({"ALPHA": 0.0}, {}),
               "no heuristic (flat p_hat, gamma 0)": ({"GAMMA": 0.0}, {"flat": True}),
               "Ant System update (no MMAS limits)": ({}, {"variant": "AS"}), "no ACO_R nudging": ({}, {"refine": False})}

def aco_variant(P, rng, b, refine=True, variant="MMAS", flat=False):
    '''The ACO with one part switched off; it always starts from the greedy path. flat: every allowed option gets the same
    heuristic value (beta = 0 cannot be used: 0 ** 0 = 1 would make forbidden options possible).'''
    g, C0 = greedy_idx(P), P.C
    if flat: P.C = np.where(np.isfinite(C0), 1.0, -np.inf)
    try: return colony(P, rng, budget=b, variant=variant, dp_seed=False, refine=refine, n_rounds=int(np.ceil(b / N_ANTS)), start_idx=g)
    finally: P.C = C0
BUDGET_N3, SEEDS_N3 = 600, [0, 1, 2]
ROWS_B = previous_rows("runs_fx8b.csv"); REFS = []
DONE = {(x["part"], x["score"], x["site"], x["case"], x["method"], int(x["seed"])) for x in ROWS_B}

def add(part, fit, k, name, sd, budget, **kw):
    if (part, fit, k[0], k[1], name, sd) in DONE: return
    ROWS_B.append(dict(part=part, score=fit, site=k[0], case=k[1], method=name, seed=sd, budget=budget, **run_one(P, name, sd, budget, **kw)))

t0 = time.time(); STOPPED = False
for k in interleave(dev_list):
    ts = time.time(); P = DEV_P[k]; v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"])
    REFS.append(dict(site=k[0], case=k[1], label="perfect per-slice choice (C3, labels)",
                     **measures(P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]), v["gt"], P.spacing)))
    blocks = [("N2", "learned (V0)", n) for n in N2_VARIANTS] + [("V1", "learned (V1)", "ACO full")] + \
             [("N3", fit, n) for fit in ("learned (V0)", "true Dice (labels)") for n in NIC]
    for part, fit, name in blocks:
        ta, n_before = time.time(), len(ROWS_B)
        SCORES[fit]().attach(P)
        for sd in (SEEDS_N1 if part in ("N2", "V1") else SEEDS_N3):
            if not time_left(): STOPPED = True; break
            if part in ("N2", "V1"):
                cfg, kw = N2_VARIANTS[name]
                add(part, fit, k, name, sd, BUDGET_N1, cfg={**TUNED[ACO], **cfg}, fn=lambda P, rng, b, refine=True, kw=kw: aco_variant(P, rng, b, **{"refine": refine, **kw}))
            else:
                add(part, fit, k, name, sd, BUDGET_N3)
        pd.DataFrame(ROWS_B).to_csv(OUT / "runs_fx8b.csv", index=False)
        new = ROWS_B[n_before:]
        if new: print(f"   {k[0]} {k[1]} | {part} / {fit} / {name}: {len(new)} runs, mean Dice {np.mean([x['dice'] for x in new]):.3f}, "
                      f"{time.time() - ta:.0f} s | RAM {ram_gb():.1f} GB | {(time.time() - T_START) / 3600:.2f} h", flush=True)
        if STOPPED: break
    pd.DataFrame(REFS).to_csv(OUT / "references_per_scan.csv", index=False)
    v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    R = pd.DataFrame([x for x in ROWS_B if (x["site"], x["case"]) == k])
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s | " + (" | ".join(f"{p}/{f.split(' ')[0]}/{m.split(':')[0]} {g.dice.mean():.3f}"
          for (p, f, m), g in R.groupby(["part", "score", "method"])) if len(R) else ""))
    if STOPPED: print(f"STOPPED by the {MAX_HOURS} h guard: run again with this output attached to finish"); break
ROWS_B, REFS = pd.DataFrame(ROWS_B), pd.DataFrame(REFS)
print(f"Runs done in {(time.time() - t0) / 60:.1f} min")
"""

RESULTS_B = STATS + r"""
pd.set_option("display.width", 260)
seedmean = lambda df: df.groupby(["method", "site", "case"]).dice.mean().unstack(0)
# ---- N2: ablation ----
w2 = seedmean(ROWS_B[ROWS_B.part == "N2"]); names2 = [n for n in N2_VARIANTS if n in w2]
p2, ranks2, cd2 = friedman(w2, names2)
N2 = pd.DataFrame([dict(variant=n, dice=w2[n].mean(), mean_rank=ranks2.get(n, np.nan),
                        dice_cost=w2["ACO full"].mean() - w2[n].mean() if n != "ACO full" else np.nan,
                        rank_cost=ranks2.get(n, np.nan) - ranks2.get("ACO full", np.nan) if n != "ACO full" else np.nan) for n in names2])
N2["part_kept"] = (N2.dice_cost >= 0.005) | (N2.rank_cost >= 1.0)
N2.loc[N2.variant == "ACO full", "part_kept"] = np.nan
print(f"N2 ablation (budget {BUDGET_N1}, 5 seeds; Friedman p = {p2:.4g}, CD {cd2:.2f}). 'part_kept' = removing the part costs >= 0.005 Dice or >= 1 rank:")
print(N2.round(4).to_string(index=False))
cd_plot(ranks2, cd2, OUT / "figures" / "cd_ablation.png", "N2: ant-colony ablation")

# ---- N3: learned vs true fitness ----
R3 = ROWS_B[ROWS_B.part == "N3"]
N3 = R3.groupby(["method", "score", "site", "case"]).dice.mean().groupby(["method", "score"]).mean().unstack(1)
N3["gap (true - learned)"] = N3["true Dice (labels)"] - N3["learned (V0)"]
oo = R3.assign(oo=R3.dice_max_seen - R3.dice).groupby(["method", "score"]).oo.mean().unstack(1)
N3["over-opt (learned)"], N3["over-opt (true)"] = oo["learned (V0)"], oo["true Dice (labels)"]
print(f"\nN3 robustness (budget {BUDGET_N3}, 3 seeds): mean Dice with each fitness; over-opt = best Dice seen - final Dice")
print(N3.sort_values("learned (V0)", ascending=False).round(4).to_string())
for fit in ("learned (V0)", "true Dice (labels)"):
    p3, r3, c3 = friedman(seedmean(R3[R3.score == fit]), list(NIC))
    print(f"Friedman, {fit}: p = {p3:.4g}, CD {c3:.2f} | " + ", ".join(f"{m} {r:.2f}" for m, r in r3.items()))
for fit in ("learned (V0)", "true Dice (labels)"):
    anytime_plot(R3[R3.score == fit], "method", OUT / "figures" / f"anytime_{fit.split(' ')[0]}.png", f"N3, {fit} fitness")

# ---- V0 vs V1 (the full ACO, same seeds and budget) ----
wv = pd.concat([w2[["ACO full"]].rename(columns={"ACO full": "ACO, V0"}),
                seedmean(ROWS_B[ROWS_B.part == "V1"]).rename(columns={"ACO full": "ACO, V1"})], axis=1)
CMP_V = compare(wv, "ACO, V1"); print("\nV1 minus V0 (full ACO):"); print(CMP_V.round(4).to_string(index=False))
V1_ADOPTED = gate(CMP_V, "ACO, V0", len(wv))
print("V1:", "ADOPTED for the final test" if V1_ADOPTED else "NOT adopted (p_hat stays V0)")

N2.to_csv(OUT / "fx8b_ablation.csv", index=False); N3.to_csv(OUT / "fx8b_robustness.csv"); CMP_V.to_csv(OUT / "fx8b_v0_v1.csv", index=False)
info = dict(task="fixes fx8b: N2 + N3 + V0 vs V1, development scans, no DP/DV", tuned=TUNED, n_runs=len(ROWS_B),
            ablation=N2.to_dict("records"), robustness=N3.reset_index().to_dict("records"), v1_adopted=V1_ADOPTED,
            v0_v1=CMP_V.to_dict("records"), minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx8b_info.json").write_text(json.dumps(info, indent=1, default=str))
lines = ["# Fixes fx8b: N2 + N3 + V0 vs V1, 12 development scans, no DP / DV (rules: FIXES_LOG F13)", "", f"- Equal tuning: {TUNED}",
         f"- **V1: {'ADOPTED' if V1_ADOPTED else 'NOT adopted'}**", "", "## N2 ablation", "", N2.round(4).to_string(index=False), "",
         "## N3 robustness", "", N3.round(4).to_string(), "", "## V1 minus V0", "", CMP_V.round(4).to_string(index=False)]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {info['minutes']} min on {DEVICE}")
"""

# =================================================================================================
# fx9: N6, larger MedSAM2 prompt search
# =================================================================================================
FX9_TITLE = r"""
# PheroSAM-3D fixes, notebook 9: a larger MedSAM2 prompt search with nature-inspired optimisers (12 development scans)

**Rules:** `fixes/FIXES_LOG.md`, entry F14, written before running. This is N6 of the NIC-only plan.

**Why:** choosing MedSAM2's prompts is a real black box. Every try is a full MedSAM2 run, and prompts interact (the result of {A, B} is not "A" + "B"). No exact method exists, so this is natural ground for nature-inspired search. fx5 found a tie with only 10 prompts and sets of up to 3. Here the space is larger.

**Search space per scan:**
- 7 key slices (10 / 20 / 35 / 50 / 65 / 80 / 90 % of the lead map's prostate slices);
- × 3 boxes: the proposer's box, the proposer's box grown by 15 %, and the box of MedSAM's most stable candidate outline;
- that is up to 21 prompts. A solution is a set of **1–5 prompts on different slices**.

**Fitness:** F (fx4's new score, retrained here on RUNMC exactly as in fx4) of MedSAM2's outline inside the search window.

**Setup:** as fx8 (DA5 proposer with the fallback window, development scans only).

**Methods:** 30 MedSAM2 runs per method and scan, 5 seeds. Every method tries the fair B3 prompt first.
- **prompt colony (ours)**, MMAS on prompts and set size;
- GA on sets;
- (1+1)-EA;
- simulated annealing;
- random search.

**Rule:** colony − random search ≥ +0.01 mean Dice, CI above 0. The others are reported (Holm-Wilcoxon, Friedman ranks).

**How to run on Kaggle:** inputs as fx8 (`v1-1-taskb1`, `nic-ph2-step1`, the finished fx6 notebook); Save & Run All. Time not measured; my estimate is 3–5 h (fx5: about 1.7 s per MedSAM2 run). Send back the saved notebook and `fx9_prompts/`.
"""

PROMPTS9 = r"""
POS_FRACS9 = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9]   # key slices, share of the lead map's prostate slices
GROW9, MAX_SET9, BUDGET9, SEEDS9 = 0.15, 5, 30, [0, 1, 2, 3, 4]
PC_ANTS9, PC_RHO9, PC_TMIN9, PC_TMAX9 = 5, 0.2, 0.1, 5.0
GA_POP9, GA_MUT9, SA_T0_9, SA_T1_9 = 6, 0.3, 0.02, 0.001

def make_prompts9(v, P):
    '''Up to 21 prompts: 7 key slices x (proposer box, proposer box + 15 %, box of MedSAM's most stable candidate outline).'''
    nn = v["prob"] > 0.5
    if not nn.any() and v["prob"].max() >= P_FLOOR: nn = v["prob"] > 0.5 * v["prob"].max()
    if not nn.any(): return [], None
    nn = largest_cc(nn); zs = np.where(nn.any((1, 2)))[0]; out = []; H, W_ = nn.shape[1:]
    for f in POS_FRACS9:
        z = int(zs[min(int(f * len(zs)), len(zs) - 1)])
        lab = ndimage.label(nn[z])[0]; big = lab == (np.argmax(np.bincount(lab.flat)[1:]) + 1); b = bbox(big, 0, (H, W_))
        w, h = b[2] - b[0], b[3] - b[1]
        g = np.array([max(b[0] - GROW9 * w, 0), max(b[1] - GROW9 * h, 0), min(b[2] + GROW9 * w, W_ - 1), min(b[3] + GROW9 * h, H - 1)], np.float32)
        out += [dict(z=z, frac=f, src="proposer", box=b), dict(z=z, frac=f, src="proposer +15 %", box=g)]
        if z in P.d_of:
            t = P.d_of.index(z); c = [(P.recs[r].stab, r) for r in P.cand_ids[t][1:] if P.recs[r].area > 0]
            if c:
                r = P.recs[max(c)[1]]
                out.append(dict(z=z, frac=f, src="MedSAM", box=np.array([r.x0, r.y0, r.x0 + r.arr.shape[1] - 1, r.y0 + r.arr.shape[0] - 1], np.float32)))
    fair = next(i for i, p in enumerate(out) if p["frac"] == 0.5 and p["src"] == "proposer")
    return out, fair

class PromptProblem:
    '''Cached evaluation of prompt sets: one MedSAM2 run per new set; F = the label-free score of its outlines in the window.'''
    def __init__(self, P, prompts, runner): self.P, self.prompts, self.runner, self.cache = P, prompts, runner, {}
    def valid(self, s): return 1 <= len(s) <= MAX_SET9 and len({self.prompts[i]["z"] for i in s}) == len(s)
    def eval(self, s):
        key = tuple(sorted(s))
        if key not in self.cache:
            P = self.P; mask, st = self.runner([(self.prompts[i]["z"], self.prompts[i]["box"]) for i in key]); ids = np.zeros(P.L, int)
            for t, d in enumerate(P.d_of):
                if mask[d].any():
                    ids[t] = len(P.recs); P.recs.append(MaskRec(mask[d], st[d], st[d], P.prob[d]))
            self.cache[key] = dict(F=float(P.fitness(ids[None])[0]), ids=ids, dice=dice3d(P.ids_to_mask(ids), P.gt))
        return self.cache[key]

class Budget:
    '''Charges one MedSAM2 run per asked set (cached or not); keeps the best set by F and its trajectory.'''
    def __init__(self, PP, n=BUDGET9): self.PP, self.left, self.n, self.best, self.traj = PP, n, n, None, []
    def eval(self, s):
        if self.left <= 0: return -np.inf
        self.left -= 1; r = self.PP.eval(s)
        if self.best is None or r["F"] > self.PP.eval(self.best)["F"]:
            self.best = tuple(sorted(s)); self.traj.append((self.n - self.left, r["F"], r["dice"]))
        return r["F"]

def random_set(PP, rng):
    while True:
        s = tuple(sorted(rng.choice(len(PP.prompts), int(rng.integers(1, MAX_SET9 + 1)), replace=False).tolist()))
        if PP.valid(s): return s

def move(PP, cur, rng):
    '''One small change: add, remove or swap one prompt (used by the EA, SA and the GA's mutation).'''
    n = len(PP.prompts)
    for _ in range(1000):
        s = list(cur); m = rng.integers(3)
        if m == 0 and len(s) < MAX_SET9: s.append(int(rng.integers(n)))
        elif m == 1 and len(s) > 1: s.pop(int(rng.integers(len(s))))
        else: s[int(rng.integers(len(s)))] = int(rng.integers(n))
        s = tuple(sorted(set(s)))
        if PP.valid(s) and s != tuple(sorted(cur)): return s
    return random_set(PP, rng)

def prompt_colony(PP, rng, fair):
    '''MMAS on prompts and on the set size: iteration-best deposit first, then best-so-far; pheromone limits.'''
    B = Budget(PP); n = len(PP.prompts); tau, tau_k = np.ones(n), np.ones(MAX_SET9); r = 0
    B.eval((fair,))
    while B.left > 0:
        sets = []
        for _ in range(PC_ANTS9):
            k = int(rng.choice(MAX_SET9, p=tau_k / tau_k.sum())) + 1; s = []
            for _ in range(k):
                ok = [i for i in range(n) if i not in s and PP.prompts[i]["z"] not in {PP.prompts[j]["z"] for j in s}]
                if not ok: break
                w = tau[ok]; s.append(int(rng.choice(ok, p=w / w.sum())))
            sets.append(tuple(sorted(s)))
        f = [B.eval(s) for s in sets]
        dep = sets[int(np.argmax(f))] if r < 2 else B.best
        fb = PP.eval(dep)["F"]
        tau *= 1 - PC_RHO9; tau_k *= 1 - PC_RHO9
        tau[list(dep)] += max(fb, 0.0); tau_k[len(dep) - 1] += max(fb, 0.0)
        np.clip(tau, PC_TMIN9, PC_TMAX9, out=tau); np.clip(tau_k, PC_TMIN9, PC_TMAX9, out=tau_k); r += 1
    return B

def ga_prompts(PP, rng, fair):
    '''Generational GA on sets: binary tournament, child = random subset of the parents' union, mutation = one move, elitism.'''
    B = Budget(PP); pop = [(fair,)] + [random_set(PP, rng) for _ in range(GA_POP9 - 1)]; fit = [B.eval(s) for s in pop]
    while B.left > 0:
        elite = pop[int(np.argmax(fit))]; new, nf = [elite], [max(fit)]
        while len(new) < GA_POP9 and B.left > 0:
            p1, p2 = [pop[max(rng.choice(GA_POP9, 2, replace=False), key=lambda i: fit[i])] for _ in range(2)]
            union = sorted(set(p1) | set(p2)); child = tuple(sorted(rng.choice(union, int(rng.integers(1, min(MAX_SET9, len(union)) + 1)), replace=False).tolist()))
            if not PP.valid(child) or rng.random() < GA_MUT9: child = move(PP, child if PP.valid(child) else p1, rng)
            new.append(child); nf.append(B.eval(child))
        pop, fit = new, nf
        if len(pop) < GA_POP9: break
    return B

def ea_prompts(PP, rng, fair):
    B = Budget(PP); cur = (fair,); fc = B.eval(cur)
    while B.left > 0:
        s = move(PP, cur, rng); f = B.eval(s)
        if f >= fc: cur, fc = s, f
    return B

def sa_prompts(PP, rng, fair):
    B = Budget(PP); cur = (fair,); fc = B.eval(cur); k = 0
    while B.left > 0:
        T = SA_T0_9 * (SA_T1_9 / SA_T0_9) ** (k / max(BUDGET9 - 2, 1)); k += 1
        s = move(PP, cur, rng); f = B.eval(s)
        if f >= fc or rng.random() < np.exp((f - fc) / T): cur, fc = s, f
    return B

def random_prompts(PP, rng, fair):
    B = Budget(PP); B.eval((fair,))
    while B.left > 0: B.eval(random_set(PP, rng))
    return B

P_OURS = "prompt colony (ours)"
PROMPT_METHODS = {P_OURS: prompt_colony, "GA": ga_prompts, "(1+1)-EA": ea_prompts, "simulated annealing": sa_prompts, "random search": random_prompts}
print(len(PROMPT_METHODS), "prompt-search methods, budget", BUDGET9, "MedSAM2 runs, sets of 1 -", MAX_SET9)
"""

RUN9 = r"""
t0 = time.time(); ROWS9, REF9 = [], []; STOPPED9 = False
for k in interleave(dev_list):
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]
    v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"]); final_score().attach(P); sp = P.spacing
    prompts, fair = make_prompts9(v, P)
    fm = M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else np.zeros(v["gt"].shape, bool)
    refs = {"nnU-Net DA5 alone": v["da5"] > 0.5, "MedSAM2 fair (B3)": fm,
            "MedSAM2, 3 key slices (vote)": (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else np.zeros(v["gt"].shape, bool)}
    n_runs, n0 = 0, len(P.recs)
    if prompts:
        PP = PromptProblem(P, prompts, prompt_runner(v))
        for name, fn in PROMPT_METHODS.items():
            ta = time.time()
            for sd in SEEDS9:
                if not time_left(): STOPPED9 = True; break
                tm = time.time(); B = fn(PP, np.random.default_rng(sd), fair); best = PP.eval(B.best)
                ROWS9.append(dict(site=k[0], case=k[1], method=name, seed=sd, **measures(P.ids_to_mask(best["ids"]), P.gt, sp), F=best["F"],
                                  set=str([(prompts[i]["frac"], prompts[i]["src"]) for i in B.best]), size=len(B.best),
                                  dice_max_seen=max(x[2] for x in B.traj), runs_used=BUDGET9 - B.left, seconds=time.time() - tm))
            print(f"   {k[0]} {k[1]} | {name}: {time.time() - ta:.0f} s, {len(PP.cache)} MedSAM2 runs so far | RAM {ram_gb():.1f} GB", flush=True)
            if STOPPED9: break
        refs["best tried set by true Dice (limit)"] = P.ids_to_mask(max(PP.cache.values(), key=lambda r: r["dice"])["ids"])
        n_runs = len(PP.cache); del PP
    trim(P, n0)
    for lab, m in refs.items(): REF9.append(dict(site=k[0], case=k[1], label=lab, **measures(m, v["gt"], sp)))
    v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(ROWS9).to_csv(OUT / "prompt_methods_per_run.csv", index=False); pd.DataFrame(REF9).to_csv(OUT / "prompt_references_per_scan.csv", index=False)
    R = pd.DataFrame([x for x in ROWS9 if (x["site"], x["case"]) == k]); rd = {x["label"]: x["dice"] for x in REF9 if (x["site"], x["case"]) == k}
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s, {n_runs} MedSAM2 runs | " +
          (" | ".join(f"{m} {g.dice.mean():.3f}" for m, g in R.groupby("method")) if len(R) else "no prompts") + f" | MedSAM2 fair {rd['MedSAM2 fair (B3)']:.3f}")
    if STOPPED9: print(f"STOPPED by the {MAX_HOURS} h guard"); break
ROWS9, REF9 = pd.DataFrame(ROWS9), pd.DataFrame(REF9)
print(f"Done in {(time.time() - t0) / 60:.1f} min")
"""

RESULTS9 = r"""
scan = pd.concat([ROWS9.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                  REF9[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB = method_table(scan).join(ROWS9.groupby("method").agg(set_size=("size", "mean"), runs=("runs_used", "mean"), seconds=("seconds", "mean"),
                                                          over_opt=("dice_max_seen", "mean")))
TAB["over_opt"] = TAB.over_opt - TAB.dice
TAB = TAB.sort_values("dice", ascending=False); pd.set_option("display.width", 240); print(TAB.round(3).to_string())
wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice").dropna(subset=[P_OURS])
CMP = compare(wide, P_OURS); print("\nPrompt colony minus each method:"); print(CMP.round(4).to_string(index=False))
RULE_N6 = gate(CMP, "random search", len(wide), need_better=False)
print("N6 (colony beats random search):", "PASSED" if RULE_N6 else "NOT PASSED")
algos = list(PROMPT_METHODS); w = wide[algos].dropna(); ranks = w.rank(axis=1, ascending=False).mean().sort_values()
fp = stats.friedmanchisquare(*[w[c] for c in algos]).pvalue if len(w) >= 2 else np.nan
print(f"Friedman p = {fp:.4g} | mean ranks: " + ", ".join(f"{m} {r:.2f}" for m, r in ranks.items()))
TAB.to_csv(OUT / "fx9_methods.csv"); CMP.to_csv(OUT / "fx9_comparisons.csv", index=False)
info = dict(task="fixes fx9: N6, larger MedSAM2 prompt search, development scans", budget_runs=BUDGET9, seeds=SEEDS9, max_set=MAX_SET9,
            positions=POS_FRACS9, rule_n6=RULE_N6, friedman_p=fp, ranks=ranks.to_dict(), methods=TAB.reset_index().to_dict("records"),
            comparisons=CMP.to_dict("records"), medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx9_info.json").write_text(json.dumps(info, indent=1, default=str))
(OUT / "summary.md").write_text("# Fixes fx9: N6, larger MedSAM2 prompt search, 12 development scans (rules: FIXES_LOG F14)\n\n"
                                f"- **N6 (colony vs random search): {'PASSED' if RULE_N6 else 'NOT PASSED'}**\n- Friedman p = {fp:.4g}, ranks {ranks.round(2).to_dict()}\n\n"
                                + TAB.round(3).to_string() + "\n\n" + CMP.round(4).to_string(index=False), encoding="utf-8")
print(f"Done in {info['minutes']} min")
"""


def shared_setup(title, out_name, nic_set=None, score=None, score_title=None):
    """Setup, fx4 settings, DA5 + fallback, MedSAM2 runs, Part A (bank with areas), Part B (score without DV, model).
    fx11 passes the DV-enabled versions of the settings and score cells."""
    nic_set, score = nic_set or NIC_SET, score or SCORE
    return [md(title)] + setup_cells(out_name) + [
        md("## 9 · Settings: fx4's (unchanged) and the NIC-only ones (FIXES_LOG F13 / F14, written before running)"),
        code(SETTINGS_FX4), code(nic_set),
        md(r"""
## 10 · N4: the DA5 proposer and the fallback window

The development scans use fx6's DA5 nnU-Net map as the lead map: it sets the search window and MedSAM2's key slices. If DA5's prostate is smaller than 0.25 × the smallest RUNMC gland, a **RUNMC location map** leads instead: the typical RUNMC box on the typical RUNMC slices, both learned from RUNMC labels only. B1's maps stay as extra candidate maps. RUNMC scans keep B1's out-of-fold maps, so the training data of the score is unchanged.
"""),
        code(DA5_CELL),
        md("## 11 · MedSAM2 from 3 key slices (fx4, unchanged)"), code(MEDSAM2_RUNS),
        md("## 12 · Part A: problems, label-free features, the bank (fx4; the bank now stores outline areas)"), code(PART_A),
        md(score_title or "## 13 · Part B: the new score F and the shape prior (fx4, with the DV solver removed), and the precision model V0"),
        code(score), code(MODEL_CELL)]


nic_cells = [md(r"""
## 14 · The eight nature-inspired algorithms (no DP, no DV)

All of them search the same space: on each slice, one candidate outline or "no organ", plus 4 box offsets (MedSAM re-run on the moved box). Each one evaluates the **greedy path** first.

- **ACO (ours):** Phase 2's MMAS colony. Ants build a path slice by slice from pheromone on transitions × heuristic (p̂; IoU with the previous outline). ACO_R archives nudge the boxes. **No DP seed.**
- **ACS:** pseudo-random proportional choice (greedy with probability q0), local update while building, global update on the best-so-far path; the same ACO_R nudging.
- **GA** and **SA:** Phase 2's code.
- **DE**, **PSO**, **CMA-ES:** a continuous encoding (per slice: a position in the list of options + 4 offsets).
- **Random search:** uniform random paths and offsets.
"""), code(METHODS),
    md("## 15 · Equal tuning on weakened RUNMC (6 configurations each, by F, no DV start)"), code(TUNING)]

if __name__ == "__main__":                    # fx10's builder imports the pieces above without rewriting fx8 / fx8b / fx9
    save(shared_setup(FX8_TITLE, "fx8_nic") + nic_cells + [
        md("## 16 · N1: 8 algorithms × 5 seeds × 12 development scans, budget 1000, with references"), code(RUN_N1),
        md("## 17 · Results: N1 rule, Friedman ranks and critical-difference diagram, anytime view, N4 rule"), code(RESULTS_N1)],
        "fx8_nic_comparison.ipynb")

    save(shared_setup(FX8B_TITLE, "fx8b_nic") + nic_cells + [
        md("## 16 · The V1 precision model and the true-Dice fitness"), code(V1_CELL),
        md("## 17 · Runs: N2 ablation, V0 vs V1, N3 learned vs true fitness"), code(RUN_B),
        md("## 18 · Results: N2 rule, N3 table and curves, V1 rule"), code(RESULTS_B)],
        "fx8b_nic_ablation.ipynb")

    save(shared_setup(FX9_TITLE, "fx9_prompts") + [
        md("## 14 · MedSAM2 with several prompts at once (fx5, unchanged)"), code(RUN_MEDSAM2_MULTI),
        md("## 15 · Prompts, the cached evaluator and the five methods"), code(PROMPTS9),
        md("## 16 · Run over the 12 development scans"), code(RUN9),
        md("## 17 · Results and the N6 rule"), code(RESULTS9)],
        "fx9_prompt_search_large.ipynb")



# =================================================================================================
# fx11: reference setup (exact DV vs NIC without nudging, score-error study, consensus, cautious score), rules F19
# =================================================================================================
NIC_SET11 = patch(NIC_SET, 'def dp_viterbi_idx(P):\n    raise RuntimeError("NIC-only notebook: DP / DV must not be used")       # any hidden DP use stops the run\n'
                           'def dp_viterbi(P, rng=None, budget=None):\n    raise RuntimeError("NIC-only notebook: DP / DV must not be used")\n', "")
SCORE_DV = cell_with(FX4, "class NewScore:")              # fx4's score cell, with DV (Dinkelbach + Viterbi) kept
TUNING11 = patch(TUNING, "NewScore(m_f, g_f, **SETTINGS_F).attach(P)", "v1_score(0.0, *FOLD_V1[FOLD_OF[case]]).attach(P)")

FX11_TITLE = r"""
# PheroSAM-3D fixes, notebook 11: the exact method (DV) against nature-inspired search, without box nudging (12 development scans)

**Rules:** `fixes/FIXES_LOG.md`, entry F19, written before running.

**Why:** on the per-slice choice (one outline or none per slice, from a fixed list), DV is an exact solver, so a search can only beat it by luck. This notebook measures that directly, in the setup the paper will use (DA5 proposer with the fallback window, C3 candidates, precision model **V1**, **no box nudging**, which fx8b showed hurts). It also tests two cheap ideas against over-optimisation.

- **E1:** DV vs ACO, ACS, GA, SA and random search (budget 1000, 5 seeds), and how often a search finds a higher score than DV.
- **E2:** a controlled score-error study: the true score plus fixed noise of size σ (0 to 0.3). How fast does each method's Dice fall?
- **E3:** consensus output: exact forward–backward marginals on DV's chain (DV-FB), and each algorithm's vote over its 50 best solutions.
- **E4:** a cautious score (p̂ minus κ × the spread of the 5 bagged models).

Every choice (τ, κ, tuning) is made on the 30 weakened RUNMC scans with out-of-fold models. The development scans are only used for reporting and the F19 rules.

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs: `v1-1-taskb1`, `nic-ph2-step1` and the finished **fx6** notebook (as fx8).
- Save & Run All.
- **Time:** not measured. Only Part A needs the GPU (about 8 min in fx8b); everything after it is fast CPU work. My estimate is under 1.5 h.
- Send back the saved notebook and the folder `fx11_ref/`.
"""

FX11_SET = r"""
# ---- fx11 settings (FIXES_LOG F19, written before running) ----
ALGOS11 = [ACO, "ACS (+ ACO_R)", "GA", "SA", "random search"]       # PSO, DE, CMA-ES left out (F19)
NIC = {k: v for k, v in NIC.items() if k in ALGOS11}
SIGMAS, NOISE_SEEDS = [0.0, 0.05, 0.1, 0.2, 0.3], [0, 1, 2]           # E2: noise sizes and seeds
TAUS, KAPPAS = [0.002, 0.005, 0.01, 0.02, 0.05], [0.0, 0.25, 0.5, 1.0] # E3 temperatures, E4 caution levels
ELITE_K, TIE11 = 50, 0.002                                            # elite set size; ties go to the smallest value
from scipy.special import logsumexp

# V1 models trained without each RUNMC fold (for choices on the weakened RUNMC scans)
FOLD_V1 = {f: (BagV1(BANK_V1[(BANK_V1.role != "dev") & (BANK_V1.fold != f)]), FOLD_MODELS[f][1]) for f in FOLD_MODELS}
def v1_score(kappa=0.0, model=None, g=None):
    '''The fitness used in fx11: the new score with V1's p_hat (kappa > 0: cautious, mean - kappa x spread).'''
    return NewScoreV1(MODEL_V1 if model is None else model, G_SCALE if g is None else g, **dict(SETTINGS_F, kappa=kappa))

class NoisyTrue(TrueScore):
    '''E2: true precision + sigma x eps, eps ~ N(0, 1) fixed per outline (seeded by outline id), clipped to [0, 1]; true volume.'''
    def __init__(self, sigma, seed):
        super().__init__(); self.sigma, self.seed = sigma, seed
    def predict(self, pairs):
        for t, r in pairs:
            r = int(r)
            if r not in self.p_hat:
                e = np.random.default_rng([self.seed, r]).normal() if self.sigma > 0 else 0.0
                self.p_hat[r] = float(np.clip(true_precision(self.P, r, t) + self.sigma * e, 0.0, 1.0))

def dv_mask(P):
    '''DV's answer under the attached score: (mask, F).'''
    path = dv_idx(P); path = np.zeros(P.L, int) if path is None else path
    ids = P.resolve(path[None])[0]
    return P.ids_to_mask(ids), float(P.fitness(ids[None])[0])

def dv_linear(P):
    '''DV path and its final linearised slice scores U (same formula as dv_idx, at the converged Dinkelbach values).'''
    dv, L, nmax = P.dv, P.L, P.nmax; E = nmax; tt = np.arange(L)
    path = dv_idx(P); path = np.zeros(L, int) if path is None else path
    a, p = dv["area"][tt, path], dv["prec"][tt, path]
    Dk = a.sum() + P.scorer.G; lam = 2 * (p * a).sum() / Dk
    U = np.full((L, nmax + 1), -np.inf); U[:, 0] = 0.0; U[:, E] = 0.0
    U[:, 1:nmax] = np.where(dv["ok"], (2 * dv["prec"] - lam) * dv["area"] / Dk, -np.inf)[:, 1:]
    return path, U

def fb_marginals(P, U, tau):
    '''Forward-backward on DV's chain at temperature tau: probability of every state (before / outline j / after) per slice.'''
    T = P.dv["T"]; L, S = U.shape; E = S - 1
    with np.errstate(all="ignore"):
        a = np.full(S, -np.inf); a[0] = 0.0; alphas = []
        for t in range(L):
            a = logsumexp(a[:, None] + T[t] / tau, axis=0) + U[t] / tau; alphas.append(a)
        logZ = logsumexp(a + T[L][:, E] / tau)
        b = T[L][:, E] / tau; marg = np.zeros((L, S))
        for t in range(L - 1, -1, -1):
            marg[t] = np.exp(alphas[t] + b - logZ)
            if t > 0: b = logsumexp(T[t] / tau + (U[t] / tau + b)[None, :], axis=1)
    return np.nan_to_num(marg)

def soft_mask(P, weights):
    '''weights[t] = {outline id: weight}; keeps the voxels whose total weight is >= 0.5.'''
    vol = np.zeros(P.gt.shape, np.float32)
    for t, w in enumerate(weights):
        d = P.d_of[t]
        for r, x in w.items():
            if r and x > 1e-6:
                rec = P.recs[r]; h, w_ = rec.arr.shape
                vol[d, rec.y0:rec.y0 + h, rec.x0:rec.x0 + w_] += x * rec.arr
    return vol >= 0.5

def dv_fb_mask(P, tau):
    _, U = dv_linear(P); marg = fb_marginals(P, U, tau)
    return soft_mask(P, [{P.cand_ids[t][j]: marg[t, j] for j in range(1, min(P.n[t], P.nmax))} for t in range(P.L)])

def elite_mask(P, elite, tau):
    '''Vote of the best distinct solutions, weighted by exp((F - F_max) / tau).'''
    if not elite: return np.zeros(P.gt.shape, bool)
    f = np.array([x for _, x in elite]); w = np.exp((f - f.max()) / tau); w /= w.sum()
    weights = [dict() for _ in range(P.L)]
    for (ids, _), x in zip(elite, w):
        for t, r in enumerate(ids):
            if r: weights[t][r] = weights[t].get(r, 0.0) + x
    return soft_mask(P, weights)

def run_rec(P, name, sd, budget):
    '''run_one without nudging, also keeping the ELITE_K best distinct solutions the algorithm evaluated.'''
    seen, fit = {}, P.fitness
    def rec(ids):
        f = fit(ids)
        for row, x in zip(np.atleast_2d(ids), f):
            k = tuple(int(v) for v in row)
            if x > seen.get(k, -np.inf): seen[k] = float(x)
        return f
    P.fitness = rec
    try: row = run_one(P, name, sd, budget, refine=False)
    finally: P.fitness = fit
    return row, sorted(seen.items(), key=lambda kv: -kv[1])[:ELITE_K]

def pick(sel, what):
    '''Best value by mean true Dice on the weakened RUNMC scans; ties within TIE11 go to the smallest value.'''
    m = sel[sel.what == what].groupby("value").dice.mean()
    return float(min(v for v, x in m.items() if x >= m.max() - TIE11)), m
print("fx11 ready |", len(NIC), "algorithms:", list(NIC), "| sigmas", SIGMAS, "| taus", TAUS, "| kappas", KAPPAS)
"""

RUN11_SELECT = r"""
t0 = time.time(); SEL = []
sel_cases = [c for c in sorted(WEAK_P) if WEAK_P[c].feasible]
for case in sel_cases:
    P = WEAK_P[case]; m_f, g_f = FOLD_V1[FOLD_OF[case]]
    for kap in KAPPAS:                                                  # E4: kappa, by DV's true Dice
        v1_score(kap, m_f, g_f).attach(P)
        SEL.append(dict(case=case, what="kappa", value=kap, dice=dice3d(dv_mask(P)[0], P.gt)))
    v1_score(0.0, m_f, g_f).attach(P)
    for tau in TAUS:                                                    # E3: tau for DV-FB
        SEL.append(dict(case=case, what="tau DV-FB", value=tau, dice=dice3d(dv_fb_mask(P, tau), P.gt)))
    for name in NIC:                                                    # E3: tau for each algorithm's elite vote (seed 0)
        _, el = run_rec(P, name, 0, BUDGET_N1)
        for tau in TAUS: SEL.append(dict(case=case, what=f"tau {name}", value=tau, dice=dice3d(elite_mask(P, el, tau), P.gt)))
SEL = pd.DataFrame(SEL); SEL.to_csv(OUT / "selection_weak_runmc.csv", index=False)
KAPPA_STAR, mk = pick(SEL, "kappa"); TAU_DV, mt = pick(SEL, "tau DV-FB"); TAU_EL = {n: pick(SEL, f"tau {n}")[0] for n in NIC}
print(f"Choices on {len(sel_cases)} weakened RUNMC scans ({(time.time() - t0) / 60:.1f} min):")
print("  kappa (DV Dice):", mk.round(4).to_dict(), "-> kappa* =", KAPPA_STAR)
print("  tau for DV-FB:", mt.round(4).to_dict(), "-> tau =", TAU_DV)
for n in NIC: print(f"  tau for {n}'s elite vote:", pick(SEL, f"tau {n}")[1].round(4).to_dict(), "->", TAU_EL[n])
"""

RUN11_DEV = r"""
t0 = time.time(); ROWS11, REFS11 = [], []; STOPPED = False
DVFB = f"DV-FB consensus (tau {TAU_DV})"; DVK = f"DV, cautious score (kappa {KAPPA_STAR})"
for k in interleave(dev_list):
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]; v = get_vol(*k, with_emb=False); sp = P.spacing
    def add_ref(lab, m, F=np.nan): REFS11.append(dict(site=k[0], case=k[1], label=lab, F=F, **measures(m, P.gt, sp)))
    TrueScore().attach(P); add_ref("DV, true score (labels)", *dv_mask(P))
    add_ref("perfect per-slice choice (C3, labels)", P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]))
    if KAPPA_STAR > 0: v1_score(KAPPA_STAR).attach(P); add_ref(DVK, *dv_mask(P))
    v1_score(0.0).attach(P)
    m_dv, F_DV = dv_mask(P); add_ref("DV (exact)", m_dv, F_DV)
    add_ref(DVFB, dv_fb_mask(P, TAU_DV))
    add_ref("greedy path (no search)", P.ids_to_mask(P.resolve(greedy_idx(P)[None])[0]))
    zero = np.zeros(P.gt.shape, bool)
    add_ref("MedSAM2 fair (B3)", M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else zero)
    add_ref("MedSAM2, 3 key slices (vote)", (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else zero)
    add_ref("nnU-Net DA5 alone", v["da5"] > 0.5)
    for name in NIC:
        ta, new = time.time(), []
        for sd in SEEDS_N1:
            if not time_left(): STOPPED = True; break
            row, el = run_rec(P, name, sd, BUDGET_N1)
            cons = measures(elite_mask(P, el, TAU_EL[name]), P.gt, sp)
            new.append(dict(site=k[0], case=k[1], method=name, seed=sd, F_dv=F_DV, beats_dv_F=bool(row["fitness"] > F_DV + 1e-6),
                            **row, **{f"cons_{c}": x for c, x in cons.items()}))
        ROWS11 += new
        if new: print(f"   {k[0]} {k[1]} | {name}: Dice {np.mean([x['dice'] for x in new]):.3f}, consensus {np.mean([x['cons_dice'] for x in new]):.3f}, "
                      f"F {np.mean([x['fitness'] for x in new]):.4f} (DV {F_DV:.4f}), {time.time() - ta:.0f} s", flush=True)
        if STOPPED: break
    pd.DataFrame(ROWS11).to_csv(OUT / "methods_per_run.csv", index=False); pd.DataFrame(REFS11).to_csv(OUT / "references_per_scan.csv", index=False)
    rd = {x["label"]: x["dice"] for x in REFS11 if (x["site"], x["case"]) == k}
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s | DV {rd['DV (exact)']:.3f} | DV-FB {rd[DVFB]:.3f} | DV true score {rd['DV, true score (labels)']:.3f} "
          f"| perfect choice {rd['perfect per-slice choice (C3, labels)']:.3f} | RAM {ram_gb():.1f} GB")
    del v
    if STOPPED: print(f"STOPPED by the {MAX_HOURS} h guard"); break
ROWS11, REFS11 = pd.DataFrame(ROWS11), pd.DataFrame(REFS11)
print(f"E1 / E3 / E4 runs done in {(time.time() - t0) / 60:.1f} min")
"""

RUN11_NOISE = r"""
t0 = time.time(); ROWS_E2 = []
for k in interleave(dev_list):
    ts = time.time(); P = DEV_P[k]
    for sig in SIGMAS:
        for ns in NOISE_SEEDS:
            if not time_left(): break
            NoisyTrue(sig, ns).attach(P); base = dict(site=k[0], case=k[1], sigma=sig, noise_seed=ns)
            d = dice3d(dv_mask(P)[0], P.gt)
            ROWS_E2.append(dict(base, method="DV (exact)", dice=d, **{f"dice@{c}": d for c in CHECKPOINTS}))
            for name in NIC:
                r = run_one(P, name, ns, BUDGET_N1, refine=False)
                ROWS_E2.append(dict(base, method=name, dice=r["dice"], **{f"dice@{c}": r[f"dice@{c}"] for c in CHECKPOINTS}))
    pd.DataFrame(ROWS_E2).to_csv(OUT / "noise_study_per_run.csv", index=False)
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s", flush=True)
ROWS_E2 = pd.DataFrame(ROWS_E2)
dv1 = BANK_V1[BANK_V1.role == "dev"]; mu1 = MODEL_V1.predict(dv1)[0]
V1_SIGMA, V1_CORR = float(np.std(mu1 - dv1.prec)), float(np.corrcoef(mu1, dv1.prec)[0, 1])
print(f"E2 done in {(time.time() - t0) / 60:.1f} min | V1's real error on the development outlines: std {V1_SIGMA:.3f}, correlation with the truth {V1_CORR:.3f}")
"""

RESULTS11 = STATS + r"""
pd.set_option("display.width", 260)
ALG = list(NIC); n_exp = len(ALG) * len(SEEDS_N1) * len(dev_list); COMPLETE = len(ROWS11) == n_exp
if not COMPLETE: print(f"WARNING: {len(ROWS11)} of {n_exp} runs: the rules below are not final")
seed_mean = ROWS11.groupby(["method", "site", "case"])[MEAS].mean().reset_index().rename(columns={"method": "label"})
cons = ROWS11.groupby(["method", "site", "case"])[[f"cons_{c}" for c in MEAS]].mean().reset_index()
cons = cons.rename(columns={f"cons_{c}": c for c in MEAS}).assign(label=lambda d: d.method + " consensus").drop(columns="method")
scan = pd.concat([seed_mean, cons, REFS11[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB = method_table(scan).sort_values("dice", ascending=False); print(TAB.round(3).to_string())
wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice")

# ---- E1: DV vs NIC ----
CMP_E1 = compare(wide[["DV (exact)"] + ALG], "DV (exact)")
print("\nE1: DV minus each algorithm (positive = DV better):"); print(CMP_E1.round(4).to_string(index=False))
FCHK = ROWS11.assign(gap=ROWS11.fitness - ROWS11.F_dv).groupby("method").agg(share_runs_F_above_DV=("beats_dv_F", "mean"),
                                                                              mean_F_minus_DV=("gap", "mean"))
print("\nDV optimality check (share of runs with a higher F than DV, and mean F - F_DV):"); print(FCHK.round(5).to_string())
p1, r1, cd1 = friedman(wide, ["DV (exact)"] + ALG)
print(f"Friedman (DV + algorithms): p = {p1:.4g}, CD {cd1:.2f} | " + ", ".join(f"{m} {r:.2f}" for m, r in r1.items()))

# ---- E3: consensus ----
CMP_E3 = compare(wide[[DVFB, "DV (exact)"]], DVFB); print("\nE3: DV-FB consensus minus DV:"); print(CMP_E3.round(4).to_string(index=False))
E3_PASSED = gate(CMP_E3, "DV (exact)", len(wide)); print("E3 (DV-FB adopted for fx12):", "PASSED" if E3_PASSED else "NOT PASSED")
CONS = pd.concat([compare(wide[[f"{n} consensus", n]], f"{n} consensus").assign(method=n) for n in ALG])
print("\nEach algorithm's consensus minus its own best solution:"); print(CONS.round(4).to_string(index=False))
best_col = max([f"{n} consensus" for n in (ACO, "ACS (+ ACO_R)")], key=lambda c: wide[c].mean())
CMP_COL = compare(wide[[best_col, DVFB, "DV (exact)"]], best_col)
print(f"\nBest colony consensus ({best_col}) minus DV-FB and DV:"); print(CMP_COL.round(4).to_string(index=False))

# ---- E4: cautious score ----
E4_PASSED = False
if KAPPA_STAR > 0:
    CMP_E4 = compare(wide[[DVK, "DV (exact)"]], DVK); print("\nE4: cautious DV minus DV:"); print(CMP_E4.round(4).to_string(index=False))
    E4_PASSED = gate(CMP_E4, "DV (exact)", len(wide))
print("E4:", f"kappa* = {KAPPA_STAR} ->", "ADOPTED" if E4_PASSED else "not adopted")

# ---- E2: score-error study ----
E2 = ROWS_E2.groupby(["sigma", "method", "site", "case"])[[f"dice@{b}" for b in READ_AT]].mean().groupby(["sigma", "method"]).mean()
E2_TAB = E2[f"dice@{BUDGET_N1}"].unstack("method"); print(f"\nE2: mean Dice at {BUDGET_N1} evaluations by noise size sigma:"); print(E2_TAB.round(3).to_string())
E2_200 = E2[f"dice@{READ_AT[0]}"].unstack("method"); print(f"\nE2 at {READ_AT[0]} evaluations:"); print(E2_200.round(3).to_string())
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for j, tab in enumerate([E2_200, E2_TAB]):
    for m in tab.columns:
        ax[j].plot(tab.index, tab[m], marker="o", label=m, **(dict(lw=2.5, color="k") if m == "DV (exact)" else dict(lw=1.2)))
    ax[j].axvline(V1_SIGMA, ls="--", color="grey"); ax[j].text(V1_SIGMA, ax[j].get_ylim()[0], " V1's error", fontsize=8)
    ax[j].set_xlabel("noise sigma on each outline's precision"); ax[j].set_ylabel("true 3D Dice")
    ax[j].set_title(f"{[READ_AT[0], BUDGET_N1][j]} evaluations (DV: exact, no budget)")
ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(OUT / "figures" / "score_error_study.png", dpi=110, bbox_inches="tight"); plt.show()

TAB.to_csv(OUT / "fx11_methods.csv"); CMP_E1.to_csv(OUT / "fx11_e1_dv_vs_nic.csv", index=False); E2.to_csv(OUT / "fx11_e2_noise.csv")
info = dict(task="fixes fx11: DV vs NIC without nudging, score-error study, consensus, cautious score (rules F19)", complete=COMPLETE,
            tuned=TUNED, kappa_star=KAPPA_STAR, tau_dv=TAU_DV, tau_elite=TAU_EL, e3_passed=E3_PASSED, e4_passed=E4_PASSED,
            v1_sigma=V1_SIGMA, v1_corr=V1_CORR, dv_check=FCHK.reset_index().to_dict("records"), e1=CMP_E1.to_dict("records"),
            friedman=dict(p=p1, cd=cd1, ranks=r1.to_dict()), methods=TAB.reset_index().to_dict("records"),
            e2=E2.reset_index().to_dict("records"), minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx11_info.json").write_text(json.dumps(info, indent=1, default=str))
lines = ["# Fixes fx11: DV vs NIC without nudging (rules: FIXES_LOG F19)", "", f"- Runs complete: {COMPLETE}",
         f"- Choices on weakened RUNMC: kappa* {KAPPA_STAR}, tau DV-FB {TAU_DV}, tau elite {TAU_EL}",
         f"- **E3 (DV-FB): {'PASSED' if E3_PASSED else 'NOT PASSED'}** | **E4 (cautious score): {'ADOPTED' if E4_PASSED else 'not adopted'}**",
         f"- V1's error on development outlines: std {V1_SIGMA:.3f}, correlation {V1_CORR:.3f}", "",
         "## Methods", "", TAB.round(3).to_string(), "", "## E1: DV minus each algorithm", "", CMP_E1.round(4).to_string(index=False), "",
         "## DV optimality check", "", FCHK.round(5).to_string(), "", "## E2: Dice by noise size", "", E2_TAB.round(3).to_string()]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {info['minutes']} min on {DEVICE}")
"""

if __name__ == "__main__":                    # only when this builder is run directly (fx10's builder imports it)
    fx11_setup = shared_setup(FX11_TITLE, "fx11_ref", nic_set=NIC_SET11, score=SCORE_DV,
                              score_title="## 13 · Part B: the new score F, the shape prior and **DV** (fx4, unchanged), and the precision model V0")
    save(fx11_setup + [
        md("## 14 · The V1 precision model (adopted in F16) and the true-Dice score"), code(V1_CELL),
        md("## 15 · The search algorithms (no nudging is used in fx11)"), code(METHODS),
        md("## 16 · fx11 settings: V1 fold models, noisy true score, DV consensus (forward–backward), elite vote"), code(FX11_SET),
        md("## 17 · Equal tuning on weakened RUNMC (6 configurations each, by F with out-of-fold V1 models, no nudging)"), code(TUNING11),
        md("## 18 · Choices on the weakened RUNMC scans: κ (E4) and the consensus temperatures τ (E3)"), code(RUN11_SELECT),
        md("## 19 · E1, E3, E4 on the 12 development scans"), code(RUN11_DEV),
        md("## 20 · E2: the score-error study"), code(RUN11_NOISE),
        md("## 21 · Results and the F19 rules"), code(RESULTS11)],
        "fx11_reference_dv_nic.ipynb")
