"""
Builds the notebooks of the `fixes` branch (the redesign in docs/SPRINGER_REDESIGN_REVIEW.md):

  fixes/notebooks/fx1_main_dev.ipynb        GPU   new score + ACO-DP hybrid + all baselines, 12 development scans
  fixes/notebooks/fx2_nnunet_plateau.ipynb  CPU   did nnU-Net (B1) stop improving before 100 epochs?

Run from the repository root:   python fixes/code/build_fx_notebooks.py [path/to/v11_c6_dev_comparison.ipynb]

The C6 notebook (branch phase-2) is the base: its cells 1-19 (setup, data, MedSAM, candidates, MedSAM2, search
methods) are copied unchanged, except the output folder and one extra pip package (cma). Without an argument the
script reads C6 from the phase-2 branch with `git show`.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "fixes" / "notebooks"
C6_GIT = "phase-2:prostate/v1.1/notebooks/v11_c6_dev_comparison.ipynb"


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n"))


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip("\n"))


def load_c6():
    if len(sys.argv) > 1:
        return json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    txt = subprocess.run(["git", "-C", str(ROOT), "show", C6_GIT], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(txt)


def save(cells, meta, name):
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=5)
    (NB_DIR / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote fixes/notebooks/{name} ({len(cells)} cells)")


c6 = load_c6()
META = c6.get("metadata", {})

# =================================================================================================
# fx1: main notebook
# =================================================================================================
TITLE = r"""
# PheroSAM-3D fixes, notebook 1: new score + ACO-DP hybrid + all baselines (12 development scans)

**What this notebook does, in plain words** (the plan is `docs/SPRINGER_REDESIGN_REVIEW.md`; the rules are in `fixes/FIXES_LOG.md`)

The old judge (Conf + Smooth + Agree) is a poor target: the better an optimiser maximises it, the worse the Dice. DP is exact for it, so no colony can beat DP there. This notebook makes the fixes from the review, in three parts:

**Part A, the bank.** For 30 RUNMC scans (out-of-fold nnU-Net map), 30 weakened RUNMC copies and the 12 development scans:
the C2+ candidates of C6/E1; MedSAM2 run from **3 key slices** (25 / 50 / 75 % of nnU-Net's prostate; 50 % is the fair B3 run) with its per-slice **presence score** (`object_score_logits`); **proposer-independent** features of every outline (MedSAM, MedSAM2 agreement, neighbours, ranks inside the scan, position against the MedSAM2 consensus; **no nnU-Net probability**); the true precision of every outline (labels, for training and checks only).

**Part B, the new score.** F = D̂ + 0.1·Smooth − w_shape·Shape − λ_tr·TrustRegion, where
- D̂ = 2 Σ p̂·|M| / (Σ|M| + Ĝ) is the surrogate 3D Dice; p̂ = mean − κ·sd of 5 bagged models (pessimism); Ĝ from MedSAM2 presence × outline areas;
- Shape = PCA shape prior on the slice-area profile (RUNMC ground truth) + a gland-length prior;
- TrustRegion = how far the gland's first/last slice is from the MedSAM2 consensus.
κ, w_shape, λ_tr are chosen on the **weakened RUNMC copies with out-of-fold models** (rule written before running). Then the **score gate** on the development scans.

**Part C, the methods** (same candidates, same score, budget 600 evaluations, 5 seeds):
- **ours: ACO-DP hybrid**: ants choose the gland's first and last slice (pheromone), an exact inner solver (Dinkelbach-linearised Viterbi, "DV") picks the outline on every slice in between, ACO_R nudges boxes; seeded with the DV and MedSAM2 extents;
- hybrid without nudging; **DV** (one pass); **exhaustive-extent DV** (DV for every extent, best by F: the strongest deterministic baseline); per-slice MMAS (old colony) on the new score; GA, SA, PSO, random search, **CMA-ES** (extent + one shared box nudge);
- references: old-judge DP and old-judge colony (E1 setup), MedSAM2 (fair, multi-key-slice, cut by the consensus extent), nnU-Net, MedSAM with nnU-Net's box, perfect per-slice choice;
- Goodhart curves (Dice of the best-so-far path against evaluations), bootstrap CI, Wilcoxon + Holm, and the final gate.

**Data rules.** Only RUNMC and the 12 development scans (BMC 12/14/21/28, BIDMC 05/06/09/12, HK 42/43/46/49). No held-out scan, no Prostate158 exam. These are development numbers; the paper needs a fresh test set afterwards.

**How to run on Kaggle**
- Settings → Accelerator **GPU T4**, Internet **on**.
- Inputs (Add Input → Notebooks): the finished **B1** output (`v1-1-taskb1`) and **`nic-ph2-step1`**.
- **Save Version → Save & Run All.** Time not measured yet; estimate 3–5 hours. Results are saved after every part and every scan.
- Send back the saved notebook (with outputs) and the output folder `fx1_main/`.
"""

cells = [md(TITLE)]
for i in range(1, 20):
    c = c6["cells"][i]
    s = "".join(c["source"])
    if i == 2:
        assert "%pip install -q nibabel" in s, "C6 cell 2 changed"
        s = s.replace("%pip install -q nibabel", "%pip install -q cma nibabel")
    if i == 3:
        for old, new in [('"/kaggle/working/v11_c6"', '"/kaggle/working/fx1_main"'), ('"./v11_c6"', '"./fx1_main"'),
                         ('"/tmp/v11_c6_tmp"', '"/tmp/fx1_tmp"')]:
            assert old in s, f"C6 cell 3 changed: {old} not found"
            s = s.replace(old, new)
    if i == 1:
        s += "\n\nCells 1–19 are copied **unchanged** from the C6 notebook (`v11_c6_dev_comparison.ipynb`, branch phase-2), except the output folder and the extra package `cma`."
    cells.append(md(s) if c["cell_type"] == "markdown" else code(s))

# ---------------------------------------------------------------------------------------------
cells.append(md(r"""
## 9 · Fixes: settings written before running (8 December 2026)

Everything below is fixed before any result is seen. The rules that use these numbers are in `fixes/FIXES_LOG.md`.
"""))

cells.append(code(r"""
SEEDS_FX = [0, 1, 2, 3, 4]                       # 5 seeds for every stochastic method
KEY_FRACS = [0.25, 0.5, 0.75]                    # MedSAM2 key slices: 25 / 50 / 75 % of nnU-Net's prostate (50 % = fair B3 run)
FAIR_I = KEY_FRACS.index(0.5)
N_BAG = 5                                        # bagged precision models (bootstrap over scans): mean and spread
HGB_FX = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)
KAPPA_GRID_FX = [0.0, 0.5, 1.0]                  # pessimism: p_hat = mean - kappa * sd
WSHAPE_GRID = [0.0, 0.05, 0.1]                   # weight of the shape prior
LTR_GRID = [0.0, 0.05, 0.1]                      # weight of the trust region
W_SMOOTH_FX = 0.1                                # weight of smoothness (fixed, not tuned)
MIN_LEN, TR_TOL, DV_ITERS = 2, 1, 20             # gland >= 2 slices; trust region free within 1 slice; Dinkelbach steps
PCA_POINTS, PCA_COMP = 20, 3                     # shape prior: area profile resampled to 20 points, 3 components
NONE_FLOOR = 0.02                                # smallest colony heuristic for "no organ"
WEAK_SEED0 = 1000                                # weakened RUNMC copy of scan i uses seed 1000 + i
TIE_FX = 0.005                                   # settings within 0.005 Dice of the best -> the simplest one
GATE_S_SHARE, N_PERTURB_FX = 0.6, 200            # score gate
CMA_POP, CMA_SIGMA0 = 12, 0.15                   # CMA-ES population and first step size
GOODHART_AT = [1, 25, 50, 100, 200, 300, 400, 500, 600]

# The Tracker now also records the true Dice of every new best path (labels; only to draw Goodhart curves).
_BaseTracker = globals().get("_BaseTracker", Tracker)
class Tracker(_BaseTracker):
    def __init__(self, P, budget):
        super().__init__(P, budget); self.traj = []
    def eval(self, idx, off=None):
        before = self.best_f
        f = super().eval(idx, off)
        if self.best_f > before:
            self.traj.append((self.n, self.best_f, dice3d(self.P.ids_to_mask(self.best_ids), self.P.gt)))
        return f
    def result(self, **extra):
        return super().result(traj=self.traj, **extra)

def emb_decoder(v, emb):
    H, W_ = v["gt"].shape[1:]
    return lambda d, boxes: medsam_decode(emb[d], boxes, H, W_)

def true_precision(P, rid, t):
    '''Labels: share of the outline's pixels that are prostate (training targets and checks only).'''
    r = P.recs[rid]
    if r.area == 0: return 0.0
    g = P.gt[P.d_of[t]].astype(bool); h, w = r.arr.shape
    return float((r.arr & g[r.y0:r.y0 + h, r.x0:r.x0 + w]).sum()) / r.area

try:
    import cma
    HAVE_CMA = True
except ImportError:
    HAVE_CMA = False
print("Fix settings ready | CMA-ES available:", HAVE_CMA)
"""))

cells.append(md(r"""
## 10 · MedSAM2 from 3 key slices, with its presence score

Same code as the fair B3 run (cell 15), from 3 key slices instead of 1. For every slice it also keeps MedSAM2's **presence score**: the sigmoid of `object_score_logits`, MedSAM2's own "is the object on this slice?" output. Key slice boxes come from nnU-Net (> 0.5, largest 3D blob), as in B3. If nnU-Net has no voxel > 0.5 (B3 would give nothing), half of the scan's strongest nnU-Net value is used instead; such scans are flagged (`b3_rule = False`) and the "MedSAM2 fair" baseline stays empty for them, as in B3.
"""))

cells.append(code(r"""
def run_medsam2_p(frames, H, W, z, box):
    '''B3's run_medsam2 plus the per-slice presence score (sigmoid of object_score_logits, max over both directions).'''
    segs = np.zeros((frames.shape[0], H, W), dtype=np.uint8); stab = np.zeros(frames.shape[0], np.float32)
    pres = np.zeros(frames.shape[0], np.float32); got = False
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if USE_BF16 else torch.autocast("cuda", enabled=False)
    with torch.inference_mode(), ctx:
        state = predictor.init_state(frames, H, W)
        for reverse in (False, True):
            predictor.add_new_points_or_box(inference_state=state, frame_idx=z, obj_id=1, box=box)
            for fi, _, logits in predictor.propagate_in_video(state, reverse=reverse):
                lg = logits[0, 0].float()
                segs[fi, (logits[0] > 0.0).cpu().numpy()[0]] = 1
                stab[fi] = max(stab[fi], float((lg > 1).sum() / (lg > -1).sum().clamp(min=1)))
                od = state["output_dict"]
                out = od["cond_frame_outputs"].get(fi) or od["non_cond_frame_outputs"].get(fi)
                if out is not None and out.get("object_score_logits") is not None:
                    pres[fi] = max(pres[fi], float(torch.sigmoid(out["object_score_logits"].float()).max())); got = True
            predictor.reset_state(state)
    return segs, stab, pres, got

def key_frames(mask_t):
    '''Key slices at 25 / 50 / 75 % of the blob's slices, each with the box of its largest outline (50 % = B3's choice).'''
    zs = np.where(mask_t.any((1, 2)))[0]; out = []
    for f in KEY_FRACS:
        z = int(zs[min(int(f * len(zs)), len(zs) - 1)])
        lab = measure.label(mask_t[z] > 0); big = lab == (np.argmax(np.bincount(lab.flat)[1:]) + 1)
        ys, xs = np.where(big); out.append((z, np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)))
    return out

def medsam2_runs(v):
    '''3 MedSAM2 runs per scan (our orientation in and out). None if nnU-Net marks nothing at all.'''
    nn = v["prob"] > 0.5; b3 = bool(nn.any())
    if not b3 and v["prob"].max() >= P_FLOOR: nn = v["prob"] > 0.5 * v["prob"].max()
    if not nn.any(): return None
    nn_t = getLargestCC(nn.astype(np.uint8).transpose(0, 2, 1)).astype(np.uint8)
    frames = frames_of(v["img255"].transpose(0, 2, 1)); H_t, W_t = nn_t.shape[1:]
    runs, got_all = [], True
    for z, box in key_frames(nn_t):
        segs_t, stab, pres, got = run_medsam2_p(frames, H_t, W_t, z, box)
        if segs_t.any(): segs_t = getLargestCC(segs_t).astype(np.uint8) * segs_t
        segs = segs_t.transpose(0, 2, 1).copy()
        if not got: pres = segs.any((1, 2)).astype(np.float32)          # presence head not found: drawn / not drawn
        got_all &= got
        runs.append(dict(segs=segs, stab=stab, pres=pres, key_slice=z))
    del frames
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return dict(runs=runs, fair=runs[FAIR_I], b3=b3, presence="object_score_logits" if got_all else "drawn/not drawn")
"""))

cells.append(md(r"""
## 11 · Part A: problems, proposer-independent features, the bank

`build_problem` builds C6's C2+ problem (same candidates as E1) and adds: the MedSAM2 outlines per slice, the mean presence per slice, the **consensus extent** (slices with mean presence > 0.5; nnU-Net's extent if MedSAM2 has nothing), and the list of possible gland extents (first, last slice; every slice in between must have a candidate).

**Features of an outline** (none uses an nnU-Net probability): MedSAM stability and predicted IoU, number of pieces, fill of its own box, area against the scan's typical MedSAM2 area and against MedSAM2's outline on the same slice, IoU with the fair MedSAM2 outline and mean IoU with the 3 runs, MedSAM2 presence and share of runs that draw on the slice, best IoU with a neighbouring slice's candidate, stability rank inside the slice, position against the consensus extent and distance outside it.

**Targets** (labels, training and checks only): the outline's true precision, its slice Dice.
"""))

cells.append(code(r"""
FX_FEATS = ["stab", "iou_pred", "pieces", "fill", "area_ref", "area_m2", "m2_iou_fair", "m2_iou_mean", "m2_pres", "m2_on",
            "nb_iou", "stab_rank", "pos_c", "out_c"]

def build_problem(v, M):
    P = VolumeProblemC6(v, emb_decoder(v, v["emb"]), None if M is None else M["fair"])
    P.set_c6("old", "C2+"); P.scorer = None
    D, L = P.gt.shape[0], P.L
    if M is not None:
        pres = np.mean([r["pres"] for r in M["runs"]], 0)
        P.m2recs = [[MaskRec(r["segs"][d].astype(bool), 0, 0, P.prob[d]) for r in M["runs"]] for d in P.d_of]
    else:                                                   # no MedSAM2: presence = nnU-Net's extent
        pres = np.zeros(D); lo, hi = P.ext; pres[lo:hi + 1] = 1.0
        P.m2recs = [[] for _ in P.d_of]
    on = np.where(pres > 0.5)[0]
    lo, hi = (int(on.min()), int(on.max())) if len(on) else P.ext
    P.pres = pres[P.d_of].astype(float)
    P.c0, P.c1 = [int(np.clip(x - P.d_of[0], 0, L - 1)) for x in (lo, hi)]
    fair_areas = [m[FAIR_I].area for m in P.m2recs if m and m[FAIR_I].area > 0]
    cand_max = [max([P.recs[r].area for r in P.cand_ids[t][1:]] or [0]) for t in range(L)]
    P.ref_area = float(np.median(fair_areas)) if fair_areas else float(max(np.median([a for a in cand_max if a > 0] or [1]), 1))
    P.base_stab = [np.array([P.recs[r].stab for r in P.cand_ids[t][1:]]) for t in range(L)]
    ok = P.n > 1                                            # slices with at least one candidate outline
    reach = np.full(L, -1)                                  # reach[t]: last slice of the candidate run starting at t
    for t in range(L - 1, -1, -1):
        if ok[t]: reach[t] = reach[t + 1] if t + 1 < L and ok[t + 1] else t
    P.reach = reach
    P.feasible = [(a, b) for a in range(L) if ok[a] for b in range(a + MIN_LEN - 1, reach[a] + 1)]
    P.inner_cache = {}
    return P

def fx_features(P, t, rid):
    r = P.recs[rid]; m2 = P.m2recs[t]; clen = max(P.c1 - P.c0, 1)
    fair = m2[FAIR_I] if m2 else None
    h, w = r.arr.shape
    nb = [P.iou(rid, o) for tt in (t - 1, t + 1) if 0 <= tt < P.L for o in P.cand_ids[tt][1:]]
    return dict(stab=r.stab, iou_pred=r.iou_pred, pieces=float(ndimage.label(r.arr)[1]) if r.area else 0.0,
                fill=r.area / max(h * w, 1), area_ref=r.area / P.ref_area,
                area_m2=min(r.area / fair.area, 5.0) if fair is not None and fair.area else 5.0,
                m2_iou_fair=rec_iou(r, fair) if fair is not None and r.area else 0.0,
                m2_iou_mean=float(np.mean([rec_iou(r, x) for x in m2])) if m2 and r.area else 0.0,
                m2_pres=float(P.pres[t]), m2_on=float(np.mean([x.area > 0 for x in m2])) if m2 else 0.0,
                nb_iou=max(nb) if nb else 0.0,
                stab_rank=float(np.mean(P.base_stab[t] <= r.stab)) if len(P.base_stab[t]) else 1.0,
                pos_c=float(np.clip((t - P.c0) / clen, -1, 2)), out_c=max(P.c0 - t, t - P.c1, 0) / clen)

def bank_rows(P, key, role, fold):
    rows = []; gt_on = P.gt.any((1, 2))
    for t, d in enumerate(P.d_of):
        for rid in P.cand_ids[t][1:]:
            rows.append(dict(scan=f"{role}:{key[0]}_{key[1]}", site=key[0], case=key[1], role=role, fold=fold, t=t, rid=rid,
                             prec=true_precision(P, rid, t), dice=P.slice_dice(rid, t), gt_on=bool(gt_on[d]), **fx_features(P, t, rid)))
    return rows

def g_raw(P):
    '''Unscaled volume guess: per slice, MedSAM2 presence x median area of the 3 most stable outlines.'''
    tot = 0.0
    for t in range(P.L):
        a = sorted(((P.recs[r].stab, P.recs[r].area) for r in P.cand_ids[t][1:]), reverse=True)[:3]
        if a: tot += P.pres[t] * float(np.median([x[1] for x in a]))
    return tot

def span_profile(a):
    '''Area profile between the first and last slice, resampled to PCA_POINTS and divided by its maximum.'''
    a = np.asarray(a, float)
    x = np.interp(np.linspace(0, 1, PCA_POINTS), np.linspace(0, 1, len(a)), a) if len(a) > 1 else np.full(PCA_POINTS, a[0] if len(a) else 0.0)
    return x / max(x.max(), 1e-6)

FOLD_OF = {i.split("_", 1)[1]: f for f, sp in enumerate(SPLITS) for i in sp["val"]}
JOBS = ([("runmc", SOURCE_SITE, c, None) for c in runmc_cases] +
        [("runmc_weak", SOURCE_SITE, c, WEAK_SEED0 + i) for i, c in enumerate(runmc_cases)] +
        [("dev", s, c, None) for s, c in dev_list])
ROWS_A, SCANS_A, PROFILES, WEAK_P, DEV_P, DEV_M = [], [], [], {}, {}, {}
t0 = time.time()
for n_done, (role, site, case, ws) in enumerate(JOBS, 1):
    ts = time.time()
    v = get_vol(site, case, weak_seed=ws); M = medsam2_runs(v); P = build_problem(v, M)
    fold = FOLD_OF.get(case, -1) if site == SOURCE_SITE else -1
    ROWS_A += bank_rows(P, (site, case), role, fold)
    gt_on = P.gt.any((1, 2))
    SCANS_A.append(dict(role=role, site=site, case=case, fold=fold, L=P.L, cands=float(np.mean(P.n - 1)),
                        G_true=float(P.gt.sum()), g_raw=g_raw(P), consensus=(P.d_of[P.c0], P.d_of[P.c1]),
                        gland=(int(np.where(gt_on)[0].min()), int(np.where(gt_on)[0].max())) if gt_on.any() else None,
                        medsam2=M is not None, b3_rule=bool(M and M["b3"]), presence=M["presence"] if M else "none",
                        extents=len(P.feasible), seconds=time.time() - ts))
    if role == "runmc" and gt_on.any():                     # shape prior: RUNMC ground truth only
        on = np.where(gt_on)[0]; PROFILES.append(span_profile(P.gt[on.min():on.max() + 1].sum((1, 2))))
    v.pop("emb", None); P.decode_fn = None; P.v = None; P.maps = None
    if role == "runmc_weak": WEAK_P[case] = P
    elif role == "dev": DEV_P[(site, case)] = P; DEV_M[(site, case)] = M
    del v, P
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if n_done % 10 == 0 or role == "dev":
        print(f"[{n_done}/{len(JOBS)}] {role} {site} {case}: {time.time() - ts:.0f} s | total {(time.time() - t0) / 60:.1f} min")
BANK, SCANA = pd.DataFrame(ROWS_A), pd.DataFrame(SCANS_A)
BANK.to_csv(OUT / "bank_outlines.csv", index=False); SCANA.to_csv(OUT / "bank_scans.csv", index=False)
print(f"Part A done in {(time.time() - t0) / 60:.1f} min: {len(BANK)} outlines from {len(SCANA)} scans")
print(SCANA.groupby("role").agg(scans=("case", "size"), with_medsam2=("medsam2", "sum"), b3_rule=("b3_rule", "sum"),
                                 window=("L", "mean"), cands=("cands", "mean")).round(1).to_string())
print("MedSAM2 presence source:", SCANA.presence.value_counts().to_dict())
"""))

# ---------------------------------------------------------------------------------------------
cells.append(md(r"""
## 12 · Part B: the new score, the inner solver (DV) and the shape prior

- **Precision model:** 5 gradient-boosting regressors, each trained on a bootstrap sample of scans; p̂ = clip(mean − κ·sd, 0, 1).
- **Ĝ** = s × Σ_t presence_t × (median area of the slice's 3 most stable outlines); s = median of true/guess over the training scans.
- **Shape** (0 to 1) = ½·min(PCA reconstruction error / (3 × typical RUNMC error), 1) + ½·min(max(0, |z_length| − 1)², 1). The PCA (3 components) is fitted on the RUNMC ground-truth area profiles; z_length uses Phase 2's RUNMC length prior.
- **TrustRegion** = (distance of the first object slice from the consensus start + same for the end, each minus 1 slice of free play) / consensus length.
- **DV (inner solver):** Dinkelbach-linearised Viterbi. With λ the current D̂ and D_k the current denominator, it maximises Σ (2p̂ − λ)|M|/D_k + Smooth + TrustRegion exactly over **contiguous** glands (states: before / outline j / after), then updates λ and D_k until the path repeats. It ignores the shape prior and is exact only for the linearised problem; with a fixed extent (first, last slice) it is the hybrid's inner solver. Its calls are not counted as evaluations (like the DP seed of the old colony); every complete path scored by F is.
"""))

cells.append(code(r"""
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

class BagModel:
    '''N_BAG regressors, each on a bootstrap sample of scans; predict -> (mean, sd).'''
    def __init__(self, df, seed=0):
        rng = np.random.default_rng(seed); scans = df.scan.unique(); groups = {s: g for s, g in df.groupby("scan")}
        self.models = []
        for b in range(N_BAG):
            part = pd.concat([groups[s] for s in rng.choice(scans, len(scans), replace=True)])
            self.models.append(HistGradientBoostingRegressor(**HGB_FX, random_state=b).fit(part[FX_FEATS], part.prec))
    def predict(self, X):
        Y = np.stack([m.predict(X[FX_FEATS]) for m in self.models]); return Y.mean(0), Y.std(0)

def g_scale_from(scans):
    s = scans[scans.g_raw > 0]
    return float(np.median(s.G_true / s.g_raw)) if len(s) else 1.0

SHAPE_X = np.array(PROFILES); SHAPE_MU = SHAPE_X.mean(0)
SHAPE_V = np.linalg.svd(SHAPE_X - SHAPE_MU, full_matrices=False)[2][:PCA_COMP]
def shape_err(x):
    d = x - SHAPE_MU; return float(((d - SHAPE_V.T @ (SHAPE_V @ d)) ** 2).sum())
SHAPE_E0 = max(float(np.median([shape_err(x) for x in SHAPE_X])), 1e-6)
print(f"Shape prior: {len(SHAPE_X)} RUNMC profiles, {PCA_COMP} components, typical error {SHAPE_E0:.4f}")

def shape_term(area, first, last, dz):
    z_len = (np.log((last - first + 1) * dz) - PRIORS["log_len_mean"]) / PRIORS["log_len_std"]
    e = shape_err(span_profile(area[first:last + 1]))
    return 0.5 * min(e / (3 * SHAPE_E0), 1.0) + 0.5 * min(max(0.0, abs(z_len) - 1.0) ** 2, 1.0)

class NewScore:
    '''F = D_hat + w_s*Smooth - w_shape*Shape - l_tr*TrustRegion. attach(P) makes every optimiser maximise F.'''
    def __init__(self, model, g_scale, kappa, w_shape, l_tr, w_s=W_SMOOTH_FX):
        self.model, self.g_scale, self.kappa, self.w_shape, self.l_tr, self.w_s = model, g_scale, kappa, w_shape, l_tr, w_s
    def attach(self, P):
        self.P = P; P.scorer = self; P.inner_cache = {}
        self.G = max(self.g_scale * g_raw(P), 1.0); self.p_hat = {0: 0.0}
        self.predict([(t, r) for t in range(P.L) for r in P.cand_ids[t][1:]])
        P.fitness = self.fitness
        C = np.full(P.C.shape, -np.inf)                       # colony heuristic: p_hat; "no organ": 1 - presence
        for t in range(P.L):
            for j, r in enumerate(P.cand_ids[t]):
                if P.allowed(t, j): C[t, j] = max(NONE_FLOOR, 1 - P.pres[t]) if r == 0 else max(self.p_hat[r], 1e-3)
        P.C = C
        build_dv(P)
        return self
    def predict(self, pairs):
        todo = list(dict.fromkeys((t, int(r)) for t, r in pairs if r not in self.p_hat))
        if todo:
            mu, sd = self.model.predict(pd.DataFrame([fx_features(self.P, t, r) for t, r in todo]))
            self.p_hat.update(zip([r for _, r in todo], np.clip(mu - self.kappa * sd, 0.0, 1.0)))
    def parts(self, ids):
        P = self.P; ids = np.atleast_2d(ids); clen = max(P.c1 - P.c0 + 1, 1)
        self.predict([(t, r) for row in ids for t, r in enumerate(row) if r])
        out = {k: np.zeros(len(ids)) for k in ("dhat", "smooth", "shape", "tr")}
        for a, row in enumerate(ids):
            row = [int(r) for r in row]
            area = np.array([P.recs[r].area if r else 0 for r in row], float)
            prec = np.array([self.p_hat[r] for r in row])
            out["dhat"][a] = 2 * (prec * area).sum() / (area.sum() + self.G)
            ext = [0] + row + [0]
            out["smooth"][a] = np.mean([KAPPA_EMPTY if (p == 0 or q == 0) else P.iou(p, q) for p, q in zip(ext[:-1], ext[1:])])
            on = [t for t, r in enumerate(row) if r]
            if not on: out["shape"][a] = out["tr"][a] = 1.0; continue
            out["tr"][a] = (max(0, abs(on[0] - P.c0) - TR_TOL) + max(0, abs(on[-1] - P.c1) - TR_TOL)) / clen
            out["shape"][a] = shape_term(area, on[0], on[-1], P.spacing[0])
        out["F"] = out["dhat"] + self.w_s * out["smooth"] - self.w_shape * out["shape"] - self.l_tr * out["tr"]
        return out
    def fitness(self, ids): return self.parts(ids)["F"]

def build_dv(P):
    '''Arrays for DV. States per slice: 0 = before the gland, j = outline j, E = nmax = after the gland.'''
    s = P.scorer; L, nmax = P.L, P.nmax; E = nmax; b = s.w_s / (L + 1); KE = KAPPA_EMPTY
    area, prec, ok = np.zeros((L, nmax)), np.zeros((L, nmax)), np.zeros((L, nmax), bool)
    for t in range(L):
        for j, r in enumerate(P.cand_ids[t]):
            if j and P.allowed(t, j): area[t, j], prec[t, j], ok[t, j] = P.recs[r].area, s.p_hat[r], True
    clen = max(P.c1 - P.c0 + 1, 1); tt = np.arange(L)
    entry = -s.l_tr * np.maximum(0, np.abs(tt - P.c0) - TR_TOL) / clen      # gland starts at t
    exit_ = -s.l_tr * np.maximum(0, np.abs(tt - P.c1) - TR_TOL) / clen      # gland ends at t
    T = np.full((L + 1, nmax + 1, nmax + 1), -np.inf)                        # T[t]: step into slice t (t = L: the end)
    for t in range(L + 1):
        K = P.K[t]
        T[t, 0, 0] = b * KE; T[t, E, E] = b * KE
        if t < L: T[t, 0, 1:nmax] = b * K[0, 1:] + entry[t]
        if t > 0:
            if t < L: T[t, 1:nmax, 1:nmax] = b * K[1:, 1:]
            T[t, 1:nmax, E] = b * K[1:, 0] + exit_[t - 1]
    P.dv = dict(area=area, prec=prec, ok=ok, T=T)

def dv_idx(P, ext=None):
    '''DV path (candidate index per slice; 0 = no organ). ext = (first, last) fixes the gland's extent. None if impossible.'''
    if ext is not None and ext in P.inner_cache: return P.inner_cache[ext]
    dv, L, nmax = P.dv, P.L, P.nmax; E = nmax; tt = np.arange(L)
    ph0, ph1, ph2 = (np.ones(L, bool),) * 3 if ext is None else (tt < ext[0], (tt >= ext[0]) & (tt <= ext[1]), tt > ext[1])
    lam, Dk, path, seen = 0.0, 2.0 * P.scorer.G, None, set()
    for _ in range(DV_ITERS):
        U = np.full((L, nmax + 1), -np.inf); U[ph0, 0] = 0.0; U[ph2, E] = 0.0
        U[:, 1:nmax] = np.where(dv["ok"] & ph1[:, None], (2 * dv["prec"] - lam) * dv["area"] / Dk, -np.inf)[:, 1:]
        score = np.full(nmax + 1, -np.inf); score[0] = 0.0; back = []
        for t in range(L):
            cand = score[:, None] + dv["T"][t] + U[t][None]
            back.append(np.argmax(cand, 0)); score = cand.max(0)
        endv = score + dv["T"][L][:, E]
        if not np.isfinite(endv.max()): path = None; break
        st = [int(np.argmax(endv))]
        for t in range(L - 1, 0, -1): st.append(int(back[t][st[-1]]))
        new = np.array([0 if x in (0, E) else x for x in st[::-1]])
        if tuple(new) in seen: break
        seen.add(tuple(new)); path = new
        a, p = dv["area"][tt, new], dv["prec"][tt, new]
        Dk = a.sum() + P.scorer.G; lam = 2 * (p * a).sum() / Dk
    if ext is not None: P.inner_cache[ext] = path
    return path

def dv_or_zero(P):
    p = dv_idx(P); return p if p is not None else np.zeros(P.L, int)

# While the new score is attached, the "DP seed" of the old colony is the DV path.
_viterbi_idx = globals().get("_viterbi_idx", dp_viterbi_idx)
def dp_viterbi_idx(P):
    return dv_or_zero(P) if getattr(P, "scorer", None) is not None else _viterbi_idx(P)

def use_old(P):
    '''Back to the old (E1) judge on C2+.'''
    P.__dict__.pop("fitness", None); P.scorer = None; P.inner_cache = {}; P.set_c6("old", "C2+")

def ee_extents(P):
    return sorted(P.feasible, key=lambda e: (abs(e[0] - P.c0) + abs(e[1] - P.c1), e))[:BUDGET]
print("New score, DV and shape prior ready.")
"""))

cells.append(md(r"""
## 13 · Part B: choosing κ, w_shape, λ_tr on weakened RUNMC copies (out-of-fold), then the final model

**Rule (written before running):** for each of B1's 5 RUNMC folds, the precision model and the Ĝ scale are trained on the other 4 folds (normal and weakened scans) and used on this fold's **weakened** copies. For every setting, the probe optimiser is the exhaustive-extent DV (DV for every possible extent, nearest to the consensus first, at most 600; best path by F). The chosen setting has the highest mean 3D Dice over the 30 weakened copies; among settings within 0.005 of the best, the simplest (fewest non-zero terms, then smallest values). Smoothness weight fixed at 0.1.

The final model is then trained on all 60 RUNMC scans.
"""))

cells.append(code(r"""
t0 = time.time(); TUNE = []
for f in range(len(SPLITS)):
    tr_rows = BANK[(BANK.role != "dev") & (BANK.fold != f)]
    model_f, gs_f = BagModel(tr_rows), g_scale_from(SCANA[(SCANA.role != "dev") & (SCANA.fold != f)])
    for case, P in WEAK_P.items():
        if FOLD_OF.get(case) != f or not P.feasible: continue
        for kap in KAPPA_GRID_FX:
            sc = NewScore(model_f, gs_f, kap, 0.0, 0.0).attach(P)
            exts = ee_extents(P)
            ids = P.resolve(np.stack([dv_idx(P, e) for e in exts])); pt = sc.parts(ids); dice_of = {}
            for ws in WSHAPE_GRID:
                for lt in LTR_GRID:
                    Fv = pt["dhat"] + W_SMOOTH_FX * pt["smooth"] - ws * pt["shape"] - lt * pt["tr"]
                    b = int(np.argmax(Fv))
                    if b not in dice_of: dice_of[b] = dice3d(P.ids_to_mask(ids[b]), P.gt)
                    TUNE.append(dict(case=case, fold=f, kappa=kap, w_shape=ws, l_tr=lt, dice=dice_of[b], F=float(Fv[b])))
TUNE = pd.DataFrame(TUNE); TUNE.to_csv(OUT / "tuning_weak_runmc.csv", index=False)
TT = TUNE.groupby(["kappa", "w_shape", "l_tr"]).dice.mean().reset_index()
near = TT[TT.dice >= TT.dice.max() - TIE_FX].copy()
near["terms"] = (near.kappa > 0).astype(int) + (near.w_shape > 0) + (near.l_tr > 0)
near["size"] = near.kappa / max(KAPPA_GRID_FX) + near.w_shape / max(WSHAPE_GRID) + near.l_tr / max(LTR_GRID)
CH = near.sort_values(["terms", "size"]).iloc[0]
CHOSEN = dict(kappa=float(CH.kappa), w_shape=float(CH.w_shape), l_tr=float(CH.l_tr))
print(TT.sort_values("dice", ascending=False).round(4).to_string(index=False))
print(f"\nChosen on weakened RUNMC ({TUNE.case.nunique()} scans, {(time.time() - t0) / 60:.1f} min): {CHOSEN} "
      f"| Dice {CH.dice:.4f} (all terms off: {TT[(TT.kappa == 0) & (TT.w_shape == 0) & (TT.l_tr == 0)].dice.iloc[0]:.4f})")

FINAL_MODEL = BagModel(BANK[BANK.role != "dev"]); G_SCALE = g_scale_from(SCANA[SCANA.role != "dev"])
def final_score(): return NewScore(FINAL_MODEL, G_SCALE, **CHOSEN)
joblib.dump(dict(models=FINAL_MODEL.models, g_scale=G_SCALE, chosen=CHOSEN, feats=FX_FEATS, shape_mu=SHAPE_MU, shape_v=SHAPE_V,
                 shape_e0=SHAPE_E0), OUT / "fx_score_model.joblib")
print(f"Final model trained on {BANK[BANK.role != 'dev'].scan.nunique()} RUNMC scans | G scale {G_SCALE:.3f}")
"""))

cells.append(md(r"""
## 14 · Score gate on the 12 development scans (rule written before running)

1. **Truth above DP:** F_new(perfect per-slice choice) > F_new(old-judge DP path) on **≥ 60 %** of the scans. (The old judge preferred DP's path.)
2. **Ranking at BIDMC** (where nnU-Net fails): Spearman correlation between F and true Dice over 200 perturbed paths around DP's and the perfect path, mean over the 4 BIDMC scans: new score > old judge.
3. **No loss:** mean Dice of DV with the new score ≥ mean Dice of old-judge DP.

All three → **gate passed**. If not, Part C still runs, and its results are labelled exploratory. Also reported: how well p̂ separates good outlines (precision > 0.5) from bad ones, against MedSAM's stability alone (AUC, per hospital).
"""))

cells.append(code(r"""
def perturb_paths(P, bases, rng, n=N_PERTURB_FX):
    al = allowed_lists(P); out = [b.copy() for b in bases]
    for i in range(n):
        x = bases[i % len(bases)].copy()
        for t in rng.choice(P.L, size=min(int(rng.integers(1, 6)), P.L), replace=False): x[t] = al[t][rng.integers(len(al[t]))]
        out.append(x)
    return np.stack(out)

def spear(a, b):
    r = stats.spearmanr(a, b).correlation
    return 0.0 if not np.isfinite(r) else float(r)

GS = []
for k, P in DEV_P.items():
    use_old(P)
    dp_old, orc = _viterbi_idx(P), oracle_idx(P)
    paths = perturb_paths(P, [dp_old, orc], np.random.default_rng(0)); ids = P.resolve(paths)
    f_old = P.fitness(ids); dice = np.array([dice3d(P.ids_to_mask(x), P.gt) for x in ids])
    final_score().attach(P); f_new = P.fitness(ids)
    dv = dv_or_zero(P)
    GS.append(dict(site=k[0], case=k[1], F_new_dp=f_new[0], F_new_perfect=f_new[1], truth_above_dp=bool(f_new[1] > f_new[0]),
                   spearman_new=spear(f_new, dice), spearman_old=spear(f_old, dice), dice_dp_old=dice[0], dice_perfect=dice[1],
                   dice_dv_new=dice3d(P.ids_to_mask(P.resolve(dv[None])[0]), P.gt)))
GS = pd.DataFrame(GS); GS.to_csv(OUT / "score_gate_per_scan.csv", index=False)
bid = GS[GS.site == "BIDMC"]
G1 = GS.truth_above_dp.mean() >= GATE_S_SHARE
G2 = bid.spearman_new.mean() > bid.spearman_old.mean()
G3 = GS.dice_dv_new.mean() >= GS.dice_dp_old.mean()
SCORE_GATE = bool(G1 and G2 and G3)
print(GS.round(3).to_string(index=False))
print(f"\n1. truth above DP on {GS.truth_above_dp.mean():.0%} of scans (need >= {GATE_S_SHARE:.0%}) -> {'PASS' if G1 else 'FAIL'}")
print(f"2. BIDMC Spearman: new {bid.spearman_new.mean():.3f} vs old {bid.spearman_old.mean():.3f} -> {'PASS' if G2 else 'FAIL'}")
print(f"3. Dice: DV new {GS.dice_dv_new.mean():.3f} vs DP old {GS.dice_dp_old.mean():.3f} -> {'PASS' if G3 else 'FAIL'}")
print("SCORE GATE:", "PASSED" if SCORE_GATE else "NOT PASSED (Part C results are exploratory)")

dev_rows = BANK[BANK.role == "dev"].copy()
mu, sd = FINAL_MODEL.predict(dev_rows); dev_rows["p_hat"] = np.clip(mu - CHOSEN["kappa"] * sd, 0, 1)
AUC = []
for site, g in [("all", dev_rows)] + list(dev_rows.groupby("site")):
    y = g.prec > 0.5
    if y.nunique() == 2:
        AUC.append(dict(site=site, outlines=len(g), auc_p_hat=roc_auc_score(y, g.p_hat), auc_stability=roc_auc_score(y, g.stab),
                        spearman_p_hat=spear(g.p_hat, g.prec), spearman_stability=spear(g.stab, g.prec)))
AUC = pd.DataFrame(AUC); AUC.to_csv(OUT / "precision_model_dev.csv", index=False)
print("\nPrecision model on the development outlines (good = precision > 0.5):"); print(AUC.round(3).to_string(index=False))
"""))

# ---------------------------------------------------------------------------------------------
cells.append(md(r"""
## 15 · Part C: the methods

- **`hybrid` (ours, ACO-DP matheuristic):** each ant picks the gland's first slice and then its last slice from two pheromone vectors (MMAS: evaporation 0.1, iteration-best then global-best deposit, limits), with a heuristic that prefers the MedSAM2 consensus ends. The inner DV gives the outline on every slice of that extent (cached). After round 10, about 2 slices per ant get an ACO_R box nudge (±15 %), exactly as the old colony. Seeds: the DV extent and the MedSAM2 extent. 20 ants × 30 rounds, at most 600 evaluations.
- **`hybrid, no nudging`**: the same without box nudges (what nudging adds).
- **`DV`**: one DV path. **`exhaustive-extent DV`**: DV for every possible extent (nearest to the consensus first, at most 600), best by F. This is the strongest deterministic competitor: it tries every extent the ants can choose.
- **`per-slice MMAS`**: the old colony (MMAS + DV seed + nudging) on the new score. **GA, SA, PSO, random search**: Phase 2 code, on the new score, with nudging. **CMA-ES**: extent + one box nudge shared by all slices (6 numbers), population 12.
"""))

cells.append(code(r"""
def extent_of(idx):
    on = np.where(np.asarray(idx) != 0)[0]; return (int(on[0]), int(on[-1])) if len(on) else None

def snap(P, e):
    '''Nearest possible extent.'''
    if e is None or not P.feasible: return None
    F_ = np.array(P.feasible); return tuple(int(x) for x in F_[np.argmin(np.abs(F_[:, 0] - e[0]) + np.abs(F_[:, 1] - e[1]))])

def m2_extent(P):
    on = [t for t, m in enumerate(P.m2recs) if m and m[FAIR_I].area > 0]
    return (on[0], on[-1]) if on else None

def sample_offsets(P, idx, arch_off, arch_f, rng, refining, wr):
    '''ACO_R box nudges, as in the old colony: reuse each box's best offset; about N_REFINE slices per ant explore.'''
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

def hybrid(P, rng, budget=BUDGET, refine=True):
    tr = Tracker(P, budget); L, nmax = P.L, P.nmax
    if not P.feasible:
        tr.eval(dv_or_zero(P)[None]); return tr.result(rounds=0)
    starts = np.array(sorted({a for a, _ in P.feasible}))
    scale = max(2.0, 0.15 * (P.c1 - P.c0 + 1))
    eta_s, eta_e = np.exp(-np.abs(np.arange(L) - P.c0) / scale), np.exp(-np.abs(np.arange(L) - P.c1) / scale)
    seeds = list(dict.fromkeys(e for e in (snap(P, extent_of(dv_or_zero(P))), snap(P, m2_extent(P))) if e is not None))
    tr.eval(np.stack([dv_idx(P, e) for e in seeds]), np.zeros((len(seeds), L, 4)) if refine else None)
    gb_f = tr.best_f
    pdec, avg = P_BEST ** 0.5, max(float(len(starts)), 1.0001)
    def limits(fb):
        tmax = max(fb, 1e-6) / RHO
        return tmax * min(0.99, (1 - pdec) / ((avg - 1) * pdec)), tmax
    tmin, tmax = limits(gb_f)
    tau_s, tau_e = np.full(L, TAU_SEED_FRAC * tmax), np.full(L, TAU_SEED_FRAC * tmax)
    for e in seeds: tau_s[e[0]] = tau_e[e[1]] = tmax
    arch_off = np.concatenate([np.zeros((L, nmax, 1, 4)), clip_off(rng.normal(0, SIGMA0, (L, nmax, ARCHIVE_K - 1, 4)))], 2)
    arch_f = np.full((L, nmax, ARCHIVE_K), -np.inf); arch_f[:, :, 0] = gb_f
    wr = aco_r_weights(ARCHIVE_K); r = 0
    while tr.left > 0 and r < N_ROUNDS:
        A = min(N_ANTS, tr.left); exts = []
        for _ in range(A):
            w0 = tau_s[starts] ** ALPHA * eta_s[starts] ** BETA; z0 = int(rng.choice(starts, p=w0 / w0.sum()))
            ends = np.arange(z0 + MIN_LEN - 1, P.reach[z0] + 1)
            w1 = tau_e[ends] ** ALPHA * eta_e[ends] ** BETA; exts.append((z0, int(rng.choice(ends, p=w1 / w1.sum()))))
        idx = np.stack([dv_idx(P, e) for e in exts])
        off = sample_offsets(P, idx, arch_off, arch_f, rng, r >= REFINE_START, wr) if refine else None
        f = tr.eval(idx, off)
        if refine: update_archive(P, idx, off, f, arch_off, arch_f)
        ib = int(np.argmax(f)); gb_f = max(gb_f, float(f[ib]))
        dep_e, dep_f = (exts[ib], float(f[ib])) if r < GB_SWITCH else (extent_of(tr.best_idx), gb_f)
        tau_s *= 1 - RHO; tau_e *= 1 - RHO
        if dep_e is not None: tau_s[dep_e[0]] += max(dep_f, 0.0); tau_e[dep_e[1]] += max(dep_f, 0.0)
        tmin, tmax = limits(gb_f); np.clip(tau_s, tmin, tmax, out=tau_s); np.clip(tau_e, tmin, tmax, out=tau_e)
        r += 1
    return tr.result(rounds=r)

def ee_dv(P, rng=None, budget=BUDGET):
    tr = Tracker(P, budget)
    if not P.feasible:
        tr.eval(dv_or_zero(P)[None]); return tr.result()
    exts = ee_extents(P)
    for i in range(0, len(exts), N_ANTS): tr.eval(np.stack([dv_idx(P, e) for e in exts[i:i + N_ANTS]]))
    return tr.result()

def dv_run(P, rng=None, budget=BUDGET):
    tr = Tracker(P, budget); tr.eval(dv_or_zero(P)[None]); return tr.result()

def cmaes(P, rng, budget=BUDGET):
    tr = Tracker(P, budget); L = P.L
    if not P.feasible:
        tr.eval(dv_or_zero(P)[None]); return tr.result()
    e0 = snap(P, extent_of(dv_or_zero(P))) or P.feasible[0]
    es = cma.CMAEvolutionStrategy([(e0[0] + 0.5) / L, (e0[1] + 0.5) / L, 0, 0, 0, 0], CMA_SIGMA0,
                                  {"popsize": CMA_POP, "seed": int(rng.integers(1, 2 ** 31 - 1)), "verbose": -9,
                                   "bounds": [[0, 0, -1, -1, -1, -1], [1, 1, 1, 1, 1, 1]]})
    while tr.left > 0 and not es.stop():
        X = es.ask(); idx, off = [], []
        for x in X:
            a, b = sorted((min(int(x[0] * L), L - 1), min(int(x[1] * L), L - 1)))
            path = dv_idx(P, snap(P, (a, b))); o = np.zeros((L, 4)); o[path != 0] = np.asarray(x[2:]) * OFF_LIMIT
            idx.append(path); off.append(o)
        f = tr.eval(np.stack(idx), np.stack(off))
        es.tell(X, [-v if np.isfinite(v) else 1e9 for v in f])
    return tr.result()

NEW_METHODS = {"hybrid ACO-DP (ours)": lambda P, rng: hybrid(P, rng),
               "hybrid, no nudging": lambda P, rng: hybrid(P, rng, refine=False),
               "DV": dv_run, "exhaustive-extent DV": ee_dv,
               "per-slice MMAS (+ nudging)": lambda P, rng: colony(P, rng),
               "GA (+ nudging)": lambda P, rng: genetic_algorithm(P, rng),
               "simulated annealing (+ nudging)": lambda P, rng: simulated_annealing(P, rng),
               "PSO (+ nudging)": lambda P, rng: particle_swarm(P, rng),
               "random search (+ nudging)": lambda P, rng: random_search(P, rng)}
if HAVE_CMA: NEW_METHODS["CMA-ES (extent + shared nudge)"] = cmaes
OLD_METHODS = {"DP": lambda P, rng: dp_viterbi(P), "old colony (E1 'ours')": lambda P, rng: colony(P, rng)}
DETERMINISTIC = {"DV", "exhaustive-extent DV", "DP"}
OURS = "hybrid ACO-DP (ours)"
print(len(NEW_METHODS), "methods on the new score,", len(OLD_METHODS), "on the old judge")
"""))

cells.append(md(r"""
## 16 · Part C: run over the 12 development scans

Per scan: references (nnU-Net, MedSAM + nnU-Net box, MedSAM2 fair / multi-key-slice / cut by the consensus extent, perfect per-slice choice), then the old judge (DP, old colony), then every method on the new score. Results and Goodhart trajectories are saved after every scan.
"""))

cells.append(code(r"""
def run_all(P, methods, judge, k, rows, trajs):
    for name, fn in methods.items():
        for sd in ([0] if name in DETERMINISTIC else SEEDS_FX):
            tm = time.time(); r = fn(P, np.random.default_rng(sd)); fs, ms = false_missed(P, r["ids"])
            rows.append(dict(site=k[0], case=k[1], judge=judge, method=name, seed=sd, dice=dice3d(P.ids_to_mask(r["ids"]), P.gt),
                             fitness=r["f"], false_slices=fs, missed_slices=ms, evals=r["evals"], calls=r["calls"],
                             seconds=time.time() - tm, extents_tried=len(P.inner_cache)))
            trajs.append(dict(site=k[0], case=k[1], judge=judge, method=name, seed=sd, traj=[list(map(float, x)) for x in r["traj"]]))

t0 = time.time(); RUNS_C, REF_C, TRAJ = [], [], []
for k in dev_list:
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]
    v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"])
    use_old(P)
    fair = M["fair"]["segs"] if (M is not None and M["b3"]) else np.zeros_like(v["gt"])
    multi = (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else np.zeros(v["gt"].shape, bool)
    cut = fair.copy(); cut[:P.d_of[P.c0]] = 0; cut[P.d_of[P.c1] + 1:] = 0
    REF_C.append(dict(site=k[0], case=k[1], nnunet_alone=dice3d(v["prob"] > 0.5, v["gt"]),
                      medsam_nnunet_box=dice3d(medsam_nnunet_box(v), v["gt"]),
                      medsam2_fair=dice3d(fair, v["gt"]), medsam2_multi=dice3d(multi, v["gt"]), medsam2_cut=dice3d(cut, v["gt"]),
                      perfect_choice=dice3d(P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]), P.gt),
                      b3_rule=bool(M and M["b3"]), window=P.L, extents=len(P.feasible)))
    run_all(P, OLD_METHODS, "old", k, RUNS_C, TRAJ)
    final_score().attach(P)
    run_all(P, NEW_METHODS, "new", k, RUNS_C, TRAJ)
    v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(RUNS_C).to_csv(OUT / "methods_per_run.csv", index=False)
    pd.DataFrame(REF_C).to_csv(OUT / "references_per_scan.csv", index=False)
    (OUT / "goodhart_trajectories.json").write_text(json.dumps(TRAJ))
    R = pd.DataFrame([x for x in RUNS_C if (x["site"], x["case"]) == k]); m = lambda n: R[R.method == n].dice.mean()
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s | ours {m(OURS):.3f} | EE-DV {m('exhaustive-extent DV'):.3f} | "
          f"DP old {m('DP'):.3f} | MedSAM2 fair {REF_C[-1]['medsam2_fair']:.3f} | perfect {REF_C[-1]['perfect_choice']:.3f}")
RUNS_C, REF_C = pd.DataFrame(RUNS_C), pd.DataFrame(REF_C)
print(f"Part C done in {(time.time() - t0) / 60:.1f} min")
"""))

cells.append(md(r"""
## 17 · Results, statistics, the final gate and the Goodhart curves

- Per method: mean 3D Dice over the 12 scans (each scan averaged over its seeds), per hospital, false / missed slices, evaluations, seconds.
- Ours minus every other method: mean difference, paired bootstrap 95 % CI (10,000 resamples), Wilcoxon p with Holm correction, scans better / worse.
- **Final gate (written before running):** ours − exhaustive-extent DV **and** ours − MedSAM2 (fair), both with the CI above 0 on the 12 development scans. Passing it allows the one-shot fresh test; it is **not** a paper result by itself (12 scans, development data).
- **Goodhart curves:** for every method, the mean F and the mean true Dice of the best-so-far path after 1, 25, …, 600 evaluations. A curve whose F keeps rising while its Dice falls is over-optimisation.
"""))

cells.append(code(r"""
def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

RUNS_C["label"] = RUNS_C.method + " [" + RUNS_C.judge + "]"
scan = RUNS_C.groupby(["label", "site", "case"]).agg(dice=("dice", "mean"), false_slices=("false_slices", "mean"),
                                                     missed_slices=("missed_slices", "mean")).reset_index()
REF_NAMES = {"medsam2_fair": "MedSAM2 fair (B3)", "medsam2_multi": "MedSAM2, 3 key slices (vote)", "medsam2_cut": "MedSAM2 cut to consensus",
             "nnunet_alone": "nnU-Net alone", "medsam_nnunet_box": "MedSAM + nnU-Net box", "perfect_choice": "perfect per-slice choice"}
for col, label in REF_NAMES.items():
    scan = pd.concat([scan, REF_C[["site", "case", col]].rename(columns={col: "dice"}).assign(label=label)], ignore_index=True)
TAB = scan.groupby("label").agg(dice=("dice", "mean"), dice_sd=("dice", "std"), false_slices=("false_slices", "mean"),
                                missed_slices=("missed_slices", "mean")).join(
      RUNS_C.groupby("label").agg(evals=("evals", "mean"), seconds=("seconds", "mean"))).sort_values("dice", ascending=False)
TAB = TAB.join(scan.pivot_table(index="label", columns="site", values="dice"))
pd.set_option("display.width", 250)
print(TAB.round(3).to_string())

wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice")
OURS_L = f"{OURS} [new]"; CMP = []
for m in [c for c in wide.columns if c != OURS_L]:
    d = (wide[OURS_L] - wide[m]).values
    p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    lo, hi = boot_ci(d)
    CMP.append(dict(other=m, ours_minus_it=d.mean(), ci_low=lo, ci_high=hi, p=p, better_on=int((d > 0).sum()), worse_on=int((d < 0).sum())))
CMP = pd.DataFrame(CMP).sort_values("p").reset_index(drop=True)
run = 0.0; holm = []
for i, p in enumerate(CMP.p):
    run = max(run, min(1.0, p * (len(CMP) - i))); holm.append(run)
CMP["p_holm"] = holm
print("\nOurs minus each method:"); print(CMP.round(4).to_string(index=False))

row_ee = CMP[CMP.other == "exhaustive-extent DV [new]"].iloc[0]; row_m2 = CMP[CMP.other == "MedSAM2 fair (B3)"].iloc[0]
FINAL_GATE = bool(row_ee.ci_low > 0 and row_m2.ci_low > 0)
print(f"\nFINAL GATE: ours - exhaustive-extent DV {row_ee.ours_minus_it:+.3f} [{row_ee.ci_low:+.3f}, {row_ee.ci_high:+.3f}] | "
      f"ours - MedSAM2 fair {row_m2.ours_minus_it:+.3f} [{row_m2.ci_low:+.3f}, {row_m2.ci_high:+.3f}] -> "
      f"{'PASSED' if FINAL_GATE else 'NOT PASSED'}" + ("" if SCORE_GATE else " (score gate not passed: exploratory)"))

# ---- Goodhart curves ----
G_ROWS = []
for tj in TRAJ:
    pts = np.array(tj["traj"]) if tj["traj"] else np.zeros((0, 3))
    for c in GOODHART_AT:
        sel = pts[pts[:, 0] <= c] if len(pts) else pts
        if len(sel): G_ROWS.append(dict(label=f"{tj['method']} [{tj['judge']}]", n_evals=c, F=sel[-1, 1], dice=sel[-1, 2]))
GH = pd.DataFrame(G_ROWS).groupby(["label", "n_evals"]).agg(F=("F", "mean"), dice=("dice", "mean")).reset_index()
GH.to_csv(OUT / "goodhart_curves.csv", index=False)
OVER = []
for tj in TRAJ:
    if tj["traj"]:
        d = np.array(tj["traj"])[:, 2]; OVER.append(dict(label=f"{tj['method']} [{tj['judge']}]", drop=float(d.max() - d[-1])))
OVER = pd.DataFrame(OVER).groupby("label").drop.mean().sort_values()
print("\nOver-optimisation: mean (best Dice seen on the way - final Dice), per method:"); print(OVER.round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for lab, g in GH.groupby("label"):
    if g["n_evals"].max() <= 1: continue
    style = dict(lw=2.5, color="#2a78d6") if lab == OURS_L else dict(lw=1, ls="--" if "[old]" in lab else "-")
    if "[old]" not in lab: ax[0].plot(g["n_evals"], g.F, label=lab, **style)     # old-judge scores are on another scale
    ax[1].plot(g["n_evals"], g.dice, label=lab, **style)
ax[0].set_title("new score F of the best-so-far path"); ax[1].set_title("true 3D Dice of the best-so-far path")
for a in ax: a.set_xlabel("evaluations"); a.set_xscale("symlog", linthresh=25)
ax[1].legend(fontsize=7, loc="lower right"); fig.tight_layout()
fig.savefig(OUT / "figures" / "goodhart_curves.png", dpi=110, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(10, 7)); ms = TAB.index.tolist()
cols = ["#2a78d6" if m == OURS_L else "#1baf7a" if m.startswith("perfect") else "#eb6834" if "[new]" in m else "#8f8e88" for m in ms]
ax.barh(range(len(ms)), TAB.dice, xerr=TAB.dice_sd / np.sqrt(len(wide)), color=cols)
ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0.3, 1.0)
ax.set_xlabel("mean 3D Dice, 12 development scans (bars: ±1 standard error)"); fig.tight_layout()
fig.savefig(OUT / "figures" / "methods.png", dpi=110, bbox_inches="tight"); plt.show()
"""))

cells.append(md(r"""
## 18 · Saved files

| File | What it is |
| --- | --- |
| `bank_outlines.csv`, `bank_scans.csv` | every outline's features and true precision; every scan's window, consensus, MedSAM2 status |
| `tuning_weak_runmc.csv`, `fx_score_model.joblib` | the setting search on weakened RUNMC; the final precision model and settings |
| `score_gate_per_scan.csv`, `precision_model_dev.csv` | score gate; how well p̂ separates good from bad outlines |
| `methods_per_run.csv`, `references_per_scan.csv`, `goodhart_trajectories.json`, `goodhart_curves.csv` | Part C |
| `fx1_methods.csv`, `fx1_comparisons.csv`, `fx1_info.json`, `summary.md`, `figures/` | results tables, gates, main numbers |
"""))

cells.append(code(r"""
TAB.to_csv(OUT / "fx1_methods.csv"); CMP.to_csv(OUT / "fx1_comparisons.csv", index=False)
info = dict(task="fixes fx1: new score + ACO-DP hybrid, development scans", b1_output=str(B1), step1_output=str(S1), device=str(DEVICE),
            medsam_ckpt=str(ckpt), medsam2_sha256=MEDSAM2_SHA, medsam2_code=MEDSAM2_COMMIT, seeds=SEEDS_FX, budget=BUDGET,
            scans=[list(k) for k in dev_list], chosen=CHOSEN, g_scale=G_SCALE, score_gate=SCORE_GATE,
            score_gate_parts=dict(truth_above_dp=float(GS.truth_above_dp.mean()), bidmc_spearman_new=float(bid.spearman_new.mean()),
                                  bidmc_spearman_old=float(bid.spearman_old.mean()), dice_dv_new=float(GS.dice_dv_new.mean()),
                                  dice_dp_old=float(GS.dice_dp_old.mean())),
            final_gate=FINAL_GATE, methods=TAB.reset_index().to_dict("records"), comparisons=CMP.to_dict("records"),
            presence_source=SCANA.presence.value_counts().to_dict(), minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx1_info.json").write_text(json.dumps(info, indent=1, default=str))
lines = ["# Fixes fx1: new score + ACO-DP hybrid, 12 development scans", "",
         f"- Settings chosen on weakened RUNMC: {CHOSEN}",
         f"- Score gate: {'PASSED' if SCORE_GATE else 'NOT PASSED'} (truth above DP {GS.truth_above_dp.mean():.0%}; "
         f"BIDMC Spearman new {bid.spearman_new.mean():.3f} vs old {bid.spearman_old.mean():.3f}; DV new {GS.dice_dv_new.mean():.3f} vs DP old {GS.dice_dp_old.mean():.3f})",
         f"- Ours: {TAB.loc[OURS_L, 'dice']:.3f} | exhaustive-extent DV {TAB.loc['exhaustive-extent DV [new]', 'dice']:.3f} | "
         f"MedSAM2 fair {TAB.loc['MedSAM2 fair (B3)', 'dice']:.3f} | DP old {TAB.loc['DP [old]', 'dice']:.3f}",
         f"- Final gate: {'PASSED' if FINAL_GATE else 'NOT PASSED'}", "", "## All methods", "", TAB.round(3).to_string(), "",
         "## Ours minus each method", "", CMP.round(4).to_string(index=False)]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {info['minutes']} min on {DEVICE}")
"""))

save(cells, META, "fx1_main_dev.ipynb")

# =================================================================================================
# fx2: nnU-Net plateau (CPU)
# =================================================================================================
P_TITLE = r"""
# PheroSAM-3D fixes, notebook 2: did nnU-Net stop improving before 100 epochs? (CPU only)

A reviewer can ask: "nnU-Net was trained for 100 epochs instead of the usual 1000; is the proposer just under-trained?" Retraining for 1000 epochs costs hundreds of GPU hours. This notebook answers the cheaper question from B1's own training logs: **was the validation curve still rising at epoch 100?**

It reads nnU-Net's `training_log_*.txt` (or B1's `train_fold*.log`) of the 5 RUNMC folds and, per fold: training and validation loss, pseudo Dice per epoch, its moving average (EMA, as nnU-Net computes it), the best epoch, and the gain over the last 20 epochs.

**Rule (written before running, 8 December 2026):** the 100-epoch model is "at a plateau" if, in **every** fold, the mean pseudo Dice of epochs 81–100 is less than **0.01** above that of epochs 61–80. Otherwise the paper must say the proposer may be under-trained.

Note: the pseudo Dice is measured on the RUNMC validation fold (the training hospital), not at new hospitals.

**How to run on Kaggle:** no GPU needed (Accelerator: None). Input: the finished **B1** output (`v1-1-taskb1`). Save & Run All (a few minutes). Send back the saved notebook and the folder `fx2_nnunet_plateau/`.
"""

P_CODE1 = r"""
import os, re, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_KAGGLE = os.path.exists("/kaggle/working")
IN = Path("/kaggle/input") if IN_KAGGLE else Path("./data")
OUT = Path("/kaggle/working/fx2_nnunet_plateau" if IN_KAGGLE else "./fx2_nnunet_plateau")
(OUT / "figures").mkdir(parents=True, exist_ok=True)
GAIN_LIMIT, WINDOW = 0.01, 20                          # the rule above

logs = sorted(IN.rglob("training_log_*.txt"))
if not logs: logs = sorted(IN.rglob("train_fold*.log"))
assert logs, "No nnU-Net training log found: add the B1 output (v1-1-taskb1) as an input."
def fold_of(p):
    m = re.search(r"fold_(\d)", str(p)) or re.search(r"train_fold(\d)", p.name)
    return int(m.group(1)) if m else None

PATTERNS = {"train_loss": r"train_loss (-?[\d.]+)", "val_loss": r"val_loss (-?[\d.]+)",
            "lr": r"Current learning rate: (-?[\d.e-]+)", "epoch_time": r"Epoch time: ([\d.]+) s"}
rows = {}
for p in logs:
    f, ep = fold_of(p), None
    if f is None: continue
    for line in p.read_text(errors="ignore").splitlines():
        m = re.search(r"Epoch (\d+)\s*$", line)
        if m: ep = int(m.group(1)); rows.setdefault((f, ep), dict(fold=f, epoch=ep)); continue
        if ep is None: continue
        for k, pat in PATTERNS.items():
            m = re.search(pat, line)
            if m: rows[(f, ep)][k] = float(m.group(1))
        m = re.search(r"Pseudo dice \[(.*)\]", line)
        if m:
            vals = [float(x) for x in re.findall(r"-?\d+\.\d+", m.group(1))]
            if vals: rows[(f, ep)]["pseudo_dice"] = float(np.mean(vals))
LOG = pd.DataFrame(rows.values()).sort_values(["fold", "epoch"]).reset_index(drop=True)
LOG["ema"] = np.nan
for f, g in LOG.groupby("fold"):                       # nnU-Net's EMA: 0.9 * previous + 0.1 * current
    e, out = None, []
    for v in g.pseudo_dice:
        e = v if e is None or not np.isfinite(e) else 0.9 * e + 0.1 * v; out.append(e)
    LOG.loc[g.index, "ema"] = out
LOG.to_csv(OUT / "nnunet_training_curves.csv", index=False)
print(f"{len(logs)} log files, folds {sorted(LOG.fold.unique())}, epochs per fold {LOG.groupby('fold').epoch.max().add(1).to_dict()}")
"""

P_CODE2 = r"""
SUM = []
for f, g in LOG.groupby("fold"):
    g = g.dropna(subset=["pseudo_dice"])
    last, prev = g.pseudo_dice.iloc[-WINDOW:], g.pseudo_dice.iloc[-2 * WINDOW:-WINDOW]
    slope = np.polyfit(np.arange(len(last)), last.values, 1)[0] * WINDOW if len(last) > 1 else np.nan
    SUM.append(dict(fold=f, epochs=int(g.epoch.max() + 1), final_ema=g.ema.iloc[-1], best_ema=g.ema.max(),
                    best_ema_epoch=int(g.epoch.loc[g.ema.idxmax()]), mean_last20=last.mean(), mean_prev20=prev.mean(),
                    gain_last20=last.mean() - prev.mean(), trend_last20=slope,
                    val_loss_change_last20=g.val_loss.iloc[-1] - g.val_loss.iloc[-WINDOW] if "val_loss" in g and len(g) > WINDOW else np.nan,
                    hours=g.epoch_time.sum() / 3600 if "epoch_time" in g else np.nan))
SUM = pd.DataFrame(SUM); SUM.to_csv(OUT / "nnunet_plateau_per_fold.csv", index=False)
print(SUM.round(4).to_string(index=False))
PLATEAU = bool((SUM.gain_last20 < GAIN_LIMIT).all()) and len(SUM) == 5
VERDICT = ("PLATEAU: in every fold the last 20 epochs added less than 0.01 pseudo Dice; 100 epochs is enough for the proposer on RUNMC."
           if PLATEAU else "NOT A PLATEAU (or fewer than 5 folds found): the paper must say the proposer may be under-trained.")
print("\n" + VERDICT)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for f, g in LOG.groupby("fold"):
    ax[0].plot(g.epoch, g.train_loss, label=f"fold {f}"); ax[1].plot(g.epoch, g.val_loss, label=f"fold {f}")
    ax[2].plot(g.epoch, g.ema, label=f"fold {f}")
for a, t in zip(ax, ["training loss", "validation loss", "pseudo Dice (EMA)"]): a.set_title(t); a.set_xlabel("epoch")
ax[2].axvspan(LOG.epoch.max() - WINDOW + 1, LOG.epoch.max(), color="grey", alpha=0.15); ax[2].legend()
fig.tight_layout(); fig.savefig(OUT / "figures" / "nnunet_curves.png", dpi=110, bbox_inches="tight"); plt.show()

ckpts = [dict(file=str(p.relative_to(IN)), MB=round(p.stat().st_size / 1e6, 1)) for p in sorted(IN.rglob("checkpoint_*.pth"))]
timing = next(IN.rglob("fold_timings.json"), None)
info = dict(task="fixes fx2: nnU-Net plateau check", logs=[str(p.relative_to(IN)) for p in logs], rule=f"gain_last{WINDOW} < {GAIN_LIMIT} in every fold",
            plateau=PLATEAU, verdict=VERDICT, folds=SUM.to_dict("records"), checkpoints=ckpts,
            fold_timings=json.loads(timing.read_text()) if timing else None)
(OUT / "fx2_info.json").write_text(json.dumps(info, indent=1, default=float))
(OUT / "summary.md").write_text("# nnU-Net plateau check (B1, RUNMC folds)\n\n" + VERDICT + "\n\n" + SUM.round(4).to_string(index=False), encoding="utf-8")
print(f"{len(ckpts)} checkpoints listed; saved to {OUT}")
"""

save([md(P_TITLE), code(P_CODE1), code(P_CODE2)], META, "fx2_nnunet_plateau.ipynb")
