"""Tests for ua_moaco_core (run: python fixes/code/test_ua_moaco_core.py from the repository root).
The integration test executes the real fx10a notebook cells (build_dv, dv_idx, NewScore) on a synthetic problem and checks
that the core's DV port and objective F give identical paths and values."""
import itertools, json, sys, time, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ua_moaco_core as U

FAILS = []
def check(name, cond, msg=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {msg}"))
    if not cond: FAILS.append(name)


def synth(seed=0, L=10, nmax=5, D=8, w_s=0.1, gaps=True, labels=True):
    rng = np.random.default_rng(seed); ke = 0.5
    ok = np.zeros((L, nmax), bool)
    for t in range(L):
        k = rng.integers(0 if (gaps and t in (0, L - 1)) else 1, nmax)
        ok[t, 1:1 + k] = True
    area = np.where(ok, rng.integers(50, 600, (L, nmax)), 0).astype(float)
    mid = L / 2; prof = np.exp(-0.5 * ((np.arange(L) - mid) / (L / 4)) ** 2)
    mu = np.where(ok, np.clip(prof[:, None] * rng.uniform(0.5, 1.0, (L, nmax)), 0, 1), 0)
    sc = np.where(ok, rng.uniform(0.02, 0.3, (L, nmax)), 0); sr = sc * 0.4
    K = np.zeros((L + 1, nmax, nmax)); K[0, 0, :] = ke; K[L, :, 0] = ke
    for t in range(1, L):
        K[t] = rng.uniform(0, 1, (nmax, nmax)); K[t, 0, :] = ke; K[t, :, 0] = ke
    T = U.build_T(K, w_s, ke, L, nmax)
    app = rng.normal(size=(L, nmax, D)); app /= np.linalg.norm(app, axis=2, keepdims=True); app = np.where(ok[..., None], app, 0)
    iv = area * rng.uniform(0, 1, (L, nmax)); prec = np.where(ok, np.clip(mu + rng.normal(0, 0.2, (L, nmax)), 0, 1), 0) if labels else None
    shape_fn = lambda a, f, l: min(1.0, abs((l - f + 1) - L / 2) / L)
    iou_tab = rng.uniform(0, 1, (L, nmax, nmax)); iou_tab = (iou_tab + iou_tab.transpose(0, 2, 1)) / 2
    return U.Instance(area, ok, mu, sc, sr, K, T, G_hat=float(area.max(1).sum() * 0.6), w_s=w_s, app=app, inter_vote=iv,
                      vote_total=float(area.max(1).sum() * 0.7), dz=3.0, shape_fn=shape_fn, u_s=1.3, kappa_empty=ke,
                      prec=prec, G_true=float(area.max(1).sum() * 0.6), iou_fn=lambda t, a, b: float(iou_tab[t, a, b]),
                      intensity=np.where(ok[..., None], rng.uniform(50, 200, (L, nmax, 3)), 0))


def all_runs(inst):
    L = inst.L
    for s in range(L):
        for e in range(s, L):
            if not inst.has_cand[s:e + 1].all(): break
            for combo in itertools.product(*[np.nonzero(inst.ok[t])[0] for t in range(s, e + 1)]):
                idx = np.zeros(L, int); idx[s:e + 1] = combo; yield idx


# ---------------------------------------------------------------------------------------------- 1. DV exactness (ratio)
for seed in range(6):
    inst = synth(seed, L=7, nmax=4, w_s=0.0)
    best = max(all_runs(inst), key=lambda i: U.evaluate(inst, i)[0])
    got = U.dv_solve(inst, inst.mu, inst.G_hat)
    check(f"DV ratio-only = brute force optimum (seed {seed})", abs(U.evaluate(inst, got)[0] - U.evaluate(inst, best)[0]) < 1e-12,
          f"{U.evaluate(inst, got)[0]} vs {U.evaluate(inst, best)[0]}")

# with smoothness: DV is a fixed-point scheme; measure (not assert) the gap
gaps = []
for seed in range(6):
    inst = synth(seed, L=7, nmax=4, w_s=0.1)
    best = max(all_runs(inst), key=lambda i: U.evaluate(inst, i)[0]); got = U.dv_solve(inst, inst.mu, inst.G_hat)
    gaps.append(U.evaluate(inst, best)[0] - U.evaluate(inst, got)[0])
check("DV with smoothness never above the brute-force optimum", min(gaps) >= -1e-12, str(gaps))
print("     DV-with-smoothness optimality gaps on 6 small instances:", np.round(gaps, 6).tolist())

# ---------------------------------------------------------------------------------------------- 2. extent constraints
inst = synth(3, L=12, nmax=5)
for s, e in [(2, 8), (None, 6), (4, None)]:
    s_ok = s is None or inst.has_cand[s]; e_ok = e is None or inst.has_cand[e]
    if not (s_ok and e_ok): continue
    p = U.dv_solve(inst, inst.mu, inst.G_hat, s, e); ex = U.extent_of(p)
    check(f"DV respects start={s} end={e}", p is not None and (s is None or ex[0] == s) and (e is None or ex[1] == e) and U.feasible(inst, p), str(ex))

# ---------------------------------------------------------------------------------------------- 3. integration with fx10a cells
def load_cell(nb, marker):
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and marker in s: return s
    raise KeyError(marker)

nbp = HERE.parent / "notebooks" / "fx10a_nic_test.ipynb"
if nbp.exists():
    nb = json.loads(nbp.read_text(encoding="utf-8"))
    cell = load_cell(nb, "class NewScore:")
    cell = cell[:cell.index("class NewScore:")] .replace("SHAPE_X = np.array(PROFILES)", "SHAPE_X = np.array(PROFILES)") + cell[cell.index("class NewScore:"):]
    g = dict(np=np, pd=None, PROFILES=[np.linspace(0, 1, 20) ** 0.5 for _ in range(5)] + [np.sin(np.linspace(0, 3, 20)) for _ in range(5)],
             PCA_POINTS=20, PCA_COMP=3, PRIORS=dict(log_len_mean=3.7, log_len_std=0.2), W_SMOOTH_FX=0.1, TR_TOL=1, DV_ITERS=20,
             NONE_FLOOR=0.02, KAPPA_EMPTY=0.5, BUDGET=600, dp_viterbi_idx=lambda P: None, print=lambda *a, **k: None)
    g["span_profile"] = lambda a: (lambda x: x / max(x.max(), 1e-6))(np.interp(np.linspace(0, 1, 20), np.linspace(0, 1, len(a)), np.asarray(a, float)) if len(a) > 1 else np.full(20, float(a[0]) if len(a) else 0.0))
    src = cell.replace("from sklearn.ensemble import HistGradientBoostingRegressor\nfrom sklearn.metrics import roc_auc_score\n", "")
    exec(compile(src, "fx10a_cell31", "exec"), g)
    for seed in range(5):
        inst = synth(seed, L=11, nmax=6, w_s=0.1)
        P = types.SimpleNamespace(L=inst.L, nmax=inst.nmax, c0=0, c1=inst.L - 1, inner_cache={}, K=inst.K)
        rid = np.zeros((inst.L, inst.nmax), int); nxt = 1; P.cand_ids = []
        for t in range(inst.L):
            ids = [0]
            for j in range(1, inst.nmax):
                if inst.ok[t, j]: rid[t, j] = nxt; ids.append(nxt); nxt += 1
            P.cand_ids.append(ids)
        # the fx code assumes candidate j is the j-th entry of cand_ids[t]: build a compact instance in that layout
        assert all(inst.ok[t, 1:len(P.cand_ids[t])].all() for t in range(inst.L))
        P.allowed = lambda t, j, P=P: j < len(P.cand_ids[t])
        P.recs = [types.SimpleNamespace(area=0)] + [None] * (nxt - 1)
        for t in range(inst.L):
            for j in range(1, len(P.cand_ids[t])): P.recs[rid[t, j]] = types.SimpleNamespace(area=int(inst.area[t, j]))
        iou = {}
        for t in range(1, inst.L):
            for i, a in enumerate(P.cand_ids[t - 1]):
                for j, b in enumerate(P.cand_ids[t]):
                    if a and b: iou[(a, b)] = iou[(b, a)] = inst.K[t, i, j]
        P.iou = lambda a, b, iou=iou: iou[(a, b)]
        P.spacing = (3.0, 0.5, 0.5)
        sc = object.__new__(g["NewScore"]); sc.P = P; sc.w_s, sc.l_tr, sc.w_shape, sc.kappa = 0.1, 0.0, 0.0, 0.0
        sc.G = inst.G_hat; sc.p_hat = {0: 0.0}
        for t in range(inst.L):
            for j in range(1, len(P.cand_ids[t])): sc.p_hat[rid[t, j]] = float(inst.mu[t, j])
        sc.predict = lambda pairs: None; P.scorer = sc
        g["build_dv"](P); p_fx = g["dv_idx"](P); p_core = U.dv_solve(inst, inst.mu, inst.G_hat)
        check(f"core dv_solve == fx10a dv_idx (seed {seed})", p_fx is not None and np.array_equal(p_fx, p_core), f"{p_fx} vs {p_core}")
        check(f"core build_T == fx10a build_dv T (seed {seed})", np.allclose(np.nan_to_num(P.dv["T"], neginf=-9), np.nan_to_num(inst.T, neginf=-9)))
        ids = np.array([[P.cand_ids[t][j] for t, j in enumerate(p_core)]])
        F_fx = sc.parts(ids)["F"][0]; F_core = U.evaluate(inst, p_core)[0]
        check(f"core F == fx10a NewScore.parts F (seed {seed})", abs(F_fx - F_core) < 1e-12, f"{F_fx} vs {F_core}")
else:
    print("SKIP integration (fx10a notebook not found)")

# ---------------------------------------------------------------------------------------------- 4. archive
rng = np.random.default_rng(0); A = U.Archive([0, 1, 2, 3], 10, rng)
pts = rng.uniform(size=(200, 4))
for i, p in enumerate(pts): A.add(np.array([0, i + 1, 0]), p)
Js = np.array([it["J"] for it in A.items])
nd = all(not U.dominates(Js[i], Js[j]) for i in range(len(Js)) for j in range(len(Js)) if i != j)
check("archive is mutually non-dominated and bounded", nd and len(A.items) <= 10, f"size {len(A.items)}")
check("archive rejects duplicates", not A.add(A.items[0]["idx"], A.items[0]["J"] + 1))

# ---------------------------------------------------------------------------------------------- 5. UA-MOACO runs
inst = synth(7, L=14, nmax=6)
ref = U.dv_solve(inst, inst.mu, inst.G_hat)
r1 = U.ua_moaco(inst, np.random.default_rng(1), ref, budget=120)
r2 = U.ua_moaco(inst, np.random.default_rng(1), ref, budget=120)
check("UA-MOACO respects the budget", r1["evals"] <= 120, str(r1["evals"]))
check("UA-MOACO is deterministic for a seed", [it["key"] for it in r1["archive"]] == [it["key"] for it in r2["archive"]])
check("UA-MOACO archive solutions are feasible", all(U.feasible(inst, it["idx"]) for it in r1["archive"]))
Js = np.array([it["J"] for it in r1["archive"]])
check("UA-MOACO archive non-dominated", all(not U.dominates(Js[i], Js[j]) for i in range(len(Js)) for j in range(len(Js)) if i != j))
check("UA-MOACO evaporation within bounds", all(U.DEFAULT["rho_min"] - 1e-12 <= x <= U.DEFAULT["rho_max"] + 1e-12 for x in r1["rho"]))
VARIANTS = dict(no_uncertainty=dict(uncertainty=False), raw_sigma=dict(calibrated=False), no_archive=dict(pareto=False),
                fixed_rho=dict(adaptive_rho=False), single_pher=dict(multi_pher=False), no_diversity=dict(diversity=False),
                fixed_ops=dict(aos=False), no_coherence=dict(coherence=False), no_anatomy=dict(anatomy=False),
                no_ls=dict(local_search=False), no_exact=dict(exact_decoder=False), neutral=dict(heuristic="neutral"),
                conservative=dict(heuristic="conservative"), explore=dict(heuristic="explore"))
for name, over in VARIANTS.items():
    r = U.ua_moaco(inst, np.random.default_rng(0), ref, budget=80, **over)
    check(f"variant {name} runs, feasible, budget", r["evals"] <= 80 and len(r["archive"]) >= 1 and all(U.feasible(inst, it["idx"]) for it in r["archive"]))
r = U.random_theta(inst, np.random.default_rng(0), ref, budget=60); check("random theta runs", r["evals"] == 60 and all(U.feasible(inst, it["idx"]) for it in r["archive"]))
r = U.grid_theta(inst, ref); check("coarse grid runs", r["evals"] == 1 + int(np.prod([len(v) for v in U.COARSE.values()])))
rf = U.full_grid(inst, ref); n_full = int(np.prod([len(v) for v in U.COMPONENTS.values()]))
check("full grid: every theta decoded (1 + 8100)", rf["evals"] == 1 + n_full and n_full == 8100, str(rf["evals"]))
check("full grid archive feasible and non-dominated", all(U.feasible(inst, it["idx"]) for it in rf["archive"]) and
      all(not U.dominates(a["J"], b["J"]) for a in rf["archive"] for b in rf["archive"] if a is not b))
_r = np.random.default_rng(3); ok_fg = True
for _ in range(40):
    th = {c: v[int(_r.integers(len(v)))] for c, v in U.COMPONENTS.items()}
    i1, _p = U.decode(inst, th, ref, U.DEFAULT); i2 = U.decode_with(inst, U.effective_precision(inst, th, ref, U.DEFAULT), th, ref)
    ok_fg &= np.array_equal(i1, i2)
check("full grid's cached decoding == decode() (40 random theta)", ok_fg)
r = U.dv_fixed_point(inst, ref); check("DV fixed point feasible", U.feasible(inst, r["idx"]))
r = U.sa_slices(inst, np.random.default_rng(0), ref, budget=200); check("slice SA feasible and >= start", U.feasible(inst, r["idx"]) and r["f"] >= U.j_scalar(U.evaluate(inst, ref)) - 1e-12)

# ---------------------------------------------------------------------------------------------- 6. small exact instances
for seed in range(4):
    big = synth(seed + 20, L=14, nmax=6); ref_b = U.dv_solve(big, big.mu, big.G_hat); ex = U.extent_of(ref_b)
    t0 = max(0, ex[1] - 3); t1 = min(big.L - 1, t0 + 5)
    small = U.crop_instance(big, t0, t1, top=3)
    bf = U.brute_force(small)
    ref_s = U.dv_solve(small, small.mu, small.G_hat)
    ua = U.ua_moaco(small, np.random.default_rng(0), ref_s, budget=150, pareto=False)
    best_ua = max(U.j_scalar(it["J"]) for it in ua["archive"])
    check(f"small instance {seed}: brute force >= every heuristic", bf is not None and bf["f"] >= best_ua - 1e-12 and bf["f"] >= U.j_scalar(U.evaluate(small, ref_s)) - 1e-12)

# ---------------------------------------------------------------------------------------------- 7. features, HV
f = U.sel_features(inst, r1["archive"][-1]["idx"], ref)
check("selector features complete", list(f) == U.SEL_FEATS, str(set(U.SEL_FEATS) ^ set(f)))
Uu = np.random.default_rng(0).uniform(size=(5000, 4)); lo, hi = np.zeros(4), np.ones(4)
check("MC hypervolume monotone", U.hv_mc([[0.5] * 4], lo, hi, Uu) <= U.hv_mc([[0.5] * 4, [0.9, 0.2, 0.2, 0.2]], lo, hi, Uu))
check("true Dice of a selection in [0, 1]", 0 <= U.true_dice(inst, ref) <= 1)

# ---------------------------------------------------------------------------------------------- 8. timing at realistic size
inst = synth(11, L=45, nmax=20, D=256)
ref = U.dv_solve(inst, inst.mu, inst.G_hat)
t = time.time(); U.dv_solve(inst, inst.mu, inst.G_hat); t_dv = time.time() - t
t = time.time(); r = U.ua_moaco(inst, np.random.default_rng(0), ref, budget=300); t_ua = time.time() - t
t = time.time(); U.grid_theta(inst, ref); t_grid = time.time() - t
t = time.time(); rf = U.full_grid(inst, ref); t_full = time.time() - t
print(f"     timing (L=45, 19 outlines/slice, 256-d appearance): DV {1000 * t_dv:.1f} ms | UA-MOACO budget 300 {t_ua:.1f} s "
      f"({r['distinct']} distinct, archive {len(r['archive'])}) | coarse grid (487 decodes) {t_grid:.1f} s | full grid (8101 decodes) {t_full:.1f} s")


# ---------------------------------------------------------------------------------------------- 9. picklable pieces
import pickle
if nbp.exists():
    a29 = load_cell(nb, "def span_profile(a):"); sp_src = a29[a29.index("def span_profile(a):"):]; sp_src = sp_src[:sp_src.index("\n\n")]
    g2 = dict(np=np, PCA_POINTS=20); exec(sp_src, g2)
    g["span_profile"] = g2["span_profile"]                       # the real fx10a span_profile, inside the cell-31 namespace
    rng = np.random.default_rng(5); ok_all = True
    for k in range(30):
        L = int(rng.integers(8, 30)); area = rng.uniform(0, 900, L); f = int(rng.integers(0, L - 2)); l = int(rng.integers(f + 1, L))
        sp = ShP = U.ShapePrior(g["SHAPE_MU"], g["SHAPE_V"], g["SHAPE_E0"], 20, 3.7, 0.2, 3.0)
        ok_all &= abs(ShP(area, f, l) - g["shape_term"](area, f, l, 3.0)) < 1e-12
    check("ShapePrior == fx10a shape_term (30 random profiles)", ok_all)

def synth_p(seed, **kw):
    inst = synth(seed, **kw); rng = np.random.default_rng(seed)
    X = rng.uniform(size=(10, 20)); mu = X.mean(0); V = np.linalg.svd(X - mu, full_matrices=False)[2][:3]
    inst.shape_fn = U.ShapePrior(mu, V, 0.05, 20, np.log(inst.L * 3.0 * 0.6), 0.3, inst.dz)
    S = rng.uniform(size=(inst.L, inst.nmax, inst.nmax)); inst.iou_fn = U.TableIoU((S + S.transpose(0, 2, 1)) / 2)
    return inst

inst = synth_p(31, L=16, nmax=6); ref = U.dv_solve(inst, inst.mu, inst.G_hat)
inst2 = pickle.loads(pickle.dumps(inst))
check("Instance with ShapePrior / TableIoU pickles and evaluates identically", np.allclose(U.evaluate(inst2, ref), U.evaluate(inst, ref)))

W = U.area_weights(384, 64); W2 = U.area_weights(250, 64)
check("area_weights: every input pixel fully assigned", np.allclose(W.sum(0), 1) and np.allclose(W2.sum(0), 1))
emb = np.zeros((4, 64, 64), np.float32); emb[0] = 1.0; emb[1, :32, :32] = 5.0
m = np.zeros((2, 128, 128), bool); m[0, :60, :60] = True; m[1, 80:, 80:] = True
A = U.appearance(emb, m, U.area_weights(128), U.area_weights(128))
check("appearance: unit vectors, the region with the distinct channel points to it", np.allclose(np.linalg.norm(A, axis=1), 1, atol=1e-5) and A[0, 1] > 0.9 and A[1, 1] < 0)
img = np.full((40, 40), 10.0); img[10:20, 10:20] = 100.0; mm = np.zeros((1, 40, 40), bool); mm[0, 10:20, 10:20] = True
I = U.intensity_stats(img, mm)
check("intensity_stats: inside / ring / contrast", np.allclose(I[0], [100, 10, 90]))

# ---------------------------------------------------------------------------------------------- 10. protocol, parallel, selector, stats
import pandas as pd
SP = dict(U.SPEC_DEV, budget=60, ua_seeds=3, rand_seeds=3, abl_seeds=1, sa_seeds=1, sa_budget=80, crop_budget=40, hv_samples=2000, crop_paths=5000)
t = time.time(); out = U.scan_protocol(inst, ref, SP, meta=dict(scan="x", group="A")); t_prot = time.time() - t
R = pd.DataFrame(out["runs"]); Cd = pd.DataFrame(out["cands"])
n_arms = 3 + 3 + 1 + 1 + 1 + len(U.ABLATIONS) + 1
check("protocol: one row per (arm, seed)", len(R) == n_arms and R.groupby(["arm", "seed"]).size().max() == 1, f"{len(R)} vs {n_arms}")
check("protocol: HV in [0, 1], DV's HV <= every arm's", R.hv.between(0, 1).all() and (R.hv >= R.hv_dv - 0.02).all())
check("protocol: oracle >= every pick, DV is a candidate in every (arm, seed)", (R.dice_oracle >= R.dice_Jsc - 1e-12).all()
      and Cd[Cd.is_dv].groupby(["arm", "seed"]).size().eq(1).all() and Cd.groupby(["arm", "seed"]).ngroups == 6)
check("protocol: crops give optimum >= every method", len(out["crops"]) > 0 and all(r["gap"] >= -1e-9 for r in out["crops"]), str(len(out["crops"])))
print(f"     protocol on L={inst.L}: {t_prot:.1f} s | crop gaps:", pd.DataFrame(out["crops"]).groupby("method").gap.mean().round(5).to_dict() if out["crops"] else {})

from joblib import Parallel, delayed
insts = [(synth_p(40 + i, L=14, nmax=5), f"s{i}", ["source", "H1", "H2", "H3"][i % 4]) for i in range(12)]
refs = [U.dv_solve(x, x.mu, x.G_hat) for x, _, _ in insts]
SP2 = dict(U.SPEC_SOURCE, budget=60, ua_seeds=4, rand_seeds=2, hv_samples=1000)
res = Parallel(n_jobs=2)(delayed(U.scan_protocol)(x, r, SP2, dict(scan=n, group=gr)) for (x, n, gr), r in zip(insts, refs))
res_seq = U.scan_protocol(insts[0][0], refs[0], SP2, dict(scan="s0", group="source"))
check("parallel (loky) result == sequential result", pd.DataFrame(res[0]["runs"]).drop(columns="seconds").equals(pd.DataFrame(res_seq["runs"]).drop(columns="seconds")))
C = pd.concat([pd.DataFrame(r["cands"]) for r in res], ignore_index=True)
U.SEL_HGB.update(min_samples_leaf=5)
ch, mg = U.nested_loho(C, ["H1", "H2", "H3"])
n_exp = C[C.group != "source"].groupby(["scan", "arm", "seed"]).ngroups
check("nested LOHO: one choice per held-out (scan, arm, seed); margins from the grid", len(ch) == n_exp and set(mg.values()) <= set(U.SEL_MARGINS), f"{len(ch)} vs {n_exp}")
check("selector: abstaining gives DV's Dice exactly", np.allclose(ch[~ch.switched].d_dice, 0))
U.SEL_HGB.update(min_samples_leaf=40)
check("holm", np.allclose(U.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]))
pr = U.paired([1, 2, 3, 4.5], [0, 2, 1, 4], groups=["a", "a", "b", "b"])
check("paired stats", pr["better"] == 3 and pr["worse"] == 0 and pr["ci_low"] <= pr["mean"] <= pr["ci_high"])
rk, p_f, cd = U.friedman_nemenyi(pd.DataFrame(np.random.default_rng(0).uniform(size=(20, 4)) + [0.3, 0, 0, 0], columns=list("abcd")))
check("friedman / nemenyi", rk.index[0] == "a" and 0 <= p_f <= 1 and cd > 0)

print("\nALL TESTS PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
