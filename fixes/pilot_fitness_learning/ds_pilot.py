"""Exploratory pilot (post hoc, development data only): learn the FITNESS with a NIC algorithm so that the
Dice AFTER exact decoding is high. Ratio-only DV (no smoothness, IoUs are not saved). Design fixed before running."""
import sys, glob, time, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor
R, OUT = sys.argv[1], sys.argv[2]; EVALS, SEEDS, NP = int(sys.argv[4]), int(sys.argv[5]), 30
HGB = json.loads(sys.argv[3])
f8 = glob.glob(f"{R}/fx8_rerun/**/bank_outlines.csv", recursive=True); f10 = sorted(glob.glob(f"{R}/fx10a_outputs/**/bank_outlines.csv", recursive=True))
def load(f): return pd.read_csv(f), pd.read_csv(f.replace("bank_outlines", "bank_scans"))
b8, s8 = load(f8[0]); b0, s0 = load(f10[0]); b1, s1 = load(f10[1])
B = pd.concat([b0[b0.role != "dev"], b8[b8.role == "dev"].assign(role="dev12"), b0[b0.role == "dev"].assign(role="t64"), b1[b1.role == "dev"].assign(role="t64")])
S = pd.concat([s0[s0.role != "dev"], s8[s8.role == "dev"].assign(role="dev12"), s0[s0.role == "dev"].assign(role="t64"), s1[s1.role == "dev"].assign(role="t64")])
for d in (B, S): d["key"] = d.role + "|" + d.site + "|" + d.case
B = B[B.area > 0].reset_index(drop=True); S = S.set_index("key")
FX = ["stab","iou_pred","pieces","fill","area_ref","area_m2","m2_iou_fair","m2_iou_mean","m2_pres","m2_on","nb_iou","stab_rank","pos_c","out_c"]
RK = ["stab","iou_pred","m2_iou_fair","m2_iou_mean","nb_iou","area_ref"]
for f in RK: B["r_"+f] = B.groupby("key")[f].rank(method="max", pct=True)
V1 = FX + ["r_"+f for f in RK]
def bag(df, seed=0, n=5):
    rng = np.random.default_rng(seed); g = {k: v for k, v in df.groupby("key")}; ks = list(g)
    return [HistGradientBoostingRegressor(**HGB, random_state=b).fit(*(lambda p: (p[V1], p.prec))(pd.concat([g[k] for k in rng.choice(ks, len(ks))]))) for b in range(n)]
def pred(ms, df): Y = np.stack([m.predict(df[V1]) for m in ms]); return Y.mean(0), Y.std(0)
EX = ["stab","iou_pred","m2_iou_fair","m2_iou_mean","m2_pres","nb_iou","area_ref","pos_c","out_c","r_stab","r_nb_iou","r_area_ref"]
logit = lambda p: np.log(np.clip(p, .01, .99) / (1 - np.clip(p, .01, .99)))
class Data:   # padded arrays: scans x slices x candidates
    def __init__(s, df, mu, sd, stats=None):
        X = np.column_stack([logit(mu), sd] + [df[c].fillna(0).clip(-50, 50) for c in EX]); 
        s.stats = stats or (X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9); X[:, 1:] = np.clip((X[:, 1:] - s.stats[0]) / s.stats[1], -4, 4)
        s.keys = list(df.key.unique()); ki = {k: i for i, k in enumerate(s.keys)}; i = df.key.map(ki).values; t = df.t.values.astype(int); j = df.groupby(["key","t"]).cumcount().values
        sh = (len(s.keys), t.max()+1, j.max()+1); s.X = np.zeros(sh+(X.shape[1],), np.float32); s.X[i,t,j] = X
        s.a = np.zeros(sh, np.float32); s.a[i,t,j] = df.area; s.p = np.zeros(sh, np.float32); s.p[i,t,j] = df.prec
        s.Gt = S.loc[s.keys].G_true.values.astype(float); s.Gr = np.maximum(S.loc[s.keys].g_raw.values.astype(float), 1); s.rows = (i,t,j)
        s.site = S.loc[s.keys].site.values; s.weak = np.array(["weak" in k for k in s.keys])
def decode(d, ph, G):    # exact ratio-only DV: Dinkelbach + best contiguous run; returns the true Dice per scan
    n, L, J = ph.shape; lam = np.zeros(n); ii = np.arange(n)
    for _ in range(12):
        v = np.where(d.a > 0, (2*ph - lam[:, None, None]) * d.a, -1e12); jb = v.argmax(2); vb = v.max(2)
        cur = vb[:, 0].copy(); st = np.zeros(n, int); best = cur.copy(); bs = st.copy(); be = st.copy()
        for t in range(1, L):
            new = cur < 0; cur = np.where(new, vb[:, t], cur + vb[:, t]); st = np.where(new, t, st)
            up = cur > best; best = np.where(up, cur, best); bs = np.where(up, st, bs); be = np.where(up, t, be)
        T = np.arange(L)[None]; on = (T >= bs[:, None]) & (T <= be[:, None])
        A = np.take_along_axis(d.a, jb[..., None], 2)[..., 0] * on; P = np.take_along_axis(ph, jb[..., None], 2)[..., 0]
        l2 = 2 * (P*A).sum(1) / (A.sum(1) + G)
        if np.abs(l2 - lam).max() < 1e-6: break
        lam = l2
    pt = np.take_along_axis(d.p, jb[..., None], 2)[..., 0]
    return 2 * (pt*A).sum(1) / (A.sum(1) + d.Gt)
import numba as nb
@nb.njit(fastmath=False, cache=False)
def dec_nb(ph, a, p, sid, tid, n, L, G, Gt):
    # rows are sorted by (scan, slice); sid = first row of each scan
    out = np.zeros(n)
    for i in range(n):
        lo, hi = sid[i], sid[i+1]; lam = 0.0; res = 0.0
        for it in range(12):
            vb = np.full(L, -1e12); jb = np.full(L, -1)
            for r in range(lo, hi):
                v = (2*ph[r]-lam)*a[r]
                if v > vb[tid[r]]: vb[tid[r]] = v; jb[tid[r]] = r
            cur = vb[0]; st = 0; best = cur; bs = 0; be = 0
            for t in range(1, L):
                if cur < 0: cur = vb[t]; st = t
                else: cur += vb[t]
                if cur > best: best = cur; bs = st; be = t
            A = 0.0; PA = 0.0; TA = 0.0
            for t in range(bs, be+1):
                r = jb[t]
                if r >= 0: A += a[r]; PA += ph[r]*a[r]; TA += p[r]*a[r]
            l2 = 2*PA/(A+G[i]); res = 2*TA/(A+Gt[i])
            if abs(l2-lam) < 1e-6: break
            lam = l2
        out[i] = res
    return out
D = 2 + 1 + 1 + len(EX)    # w0(logit mu), w_sd, extras, bias, log G scale
x0 = np.zeros(D); x0[0] = 1
def ph_of(d, x): return 1 / (1 + np.exp(-np.clip(d.X @ x[:-2].astype(np.float32) + x[-2], -30, 30)))
def flat(d):
    i, t, j = d.rows; o = np.lexsort((j, t, i)); d.fX = d.X[i, t, j][o]; d.fa = d.a[i, t, j][o].astype(float); d.fp = d.p[i, t, j][o].astype(float); d.ft = t[o]; d.fs = np.searchsorted(i[o], np.arange(len(d.keys)+1))
def dice_of(d, x, gs):
    if not hasattr(d, "fX"): flat(d)
    ph = 1/(1+np.exp(-np.clip(d.fX @ x[:-2].astype(np.float32) + x[-2], -30, 30))).astype(float)
    return dec_nb(ph, d.fa, d.fp, d.fs, d.ft, len(d.keys), d.X.shape[1], d.Gr*gs*np.exp(x[-1]), d.Gt)
def fit_of(d, gs, robust):
    grp = [np.where((d.site == h) & (d.weak == w))[0] for h in np.unique(d.site) for w in (False, True)]; grp = [g for g in grp if len(g)]
    def f(x):
        q = dice_of(d, x, gs); m = np.array([q[g].mean() for g in grp]); r = 1e-3 * ((x - x0)**2).sum()
        return (m.mean() + m.min()) / 2 - r if robust else m.mean() - r
    return f
LO, HI = x0 - 1.0, x0 + 1.0; LO[-1], HI[-1] = -.3, .3
def init(rng): X = rng.uniform(LO, HI, (NP, D)); X[0] = x0; return X
def gsk(f, rng, kf=.5, kr=.9, K=10, p=.1):
    X = init(rng); F = np.array([f(x) for x in X]); ev = NP
    while ev < EVALS:
        Dj = rng.random((NP, D)) < (1 - ev/EVALS)**K; o = np.argsort(-F); pos = np.argsort(o); q = max(1, round(p*NP)); Y = X.copy()
        for i in range(NP):
            r = pos[i]; bt = o[r-1] if 0 < r < NP-1 else (o[1] if r == 0 else o[NP-3]); ws = o[r+1] if 0 < r < NP-1 else (o[2] if r == 0 else o[NP-2])
            xr = rng.integers(NP); sg = 1 if F[xr] > F[i] else -1; ju = X[i] + kf*((X[bt]-X[ws]) + sg*(X[xr]-X[i]))
            b, w, m = o[rng.integers(q)], o[NP-1-rng.integers(q)], o[rng.integers(q, NP-q)]; sg = 1 if F[m] > F[i] else -1; se = X[i] + kf*((X[b]-X[w]) + sg*(X[m]-X[i]))
            mk = rng.random(D) < kr; Y[i] = np.where(mk, np.where(Dj[i], ju, se), X[i])
        Y = np.clip(Y, LO, HI); FY = np.array([f(y) for y in Y]); ev += NP; k = FY > F; X[k], F[k] = Y[k], FY[k]
    return X[F.argmax()], F.max()
def de(f, rng):
    X = init(rng); F = np.array([f(x) for x in X]); ev = NP
    while ev < EVALS:
        a, b, c = (rng.integers(NP, size=NP) for _ in range(3)); best = X[F.argmax()]
        Y = X + .5*(best - X) + .5*(X[a]-X[b]); Y = np.clip(np.where(rng.random((NP, D)) < .9, Y, X), LO, HI); FY = np.array([f(y) for y in Y]); ev += NP; k = FY > F; X[k], F[k] = Y[k], FY[k]
    return X[F.argmax()], F.max()
def groups_of(d):
    g = [np.where((d.site == h) & (d.weak == w))[0] for h in np.unique(d.site) for w in (False, True)]; return [x for x in g if len(x)]
def ds_gsk(d, gs, rng, kf=.5, kr=.9, K=10, p=.1, beta=20.):
    """Domain-sharing GSK: in the senior phase the 'best' and 'worst' teachers come from ONE hospital group h,
    drawn with prob ~ exp(beta * regret_h(i)): each individual learns from the specialist of the hospital it is weakest on."""
    grp = groups_of(d)
    def ev1(x): q = dice_of(d, x, gs); m = np.array([q[g].mean() for g in grp]); return m, (m.mean()+m.min())/2 - 1e-3*((x-x0)**2).sum()
    X = init(rng); r = [ev1(x) for x in X]; M = np.array([a for a, _ in r]); F = np.array([b for _, b in r]); ev = NP; q = max(1, round(p*NP))
    while ev < EVALS:
        Dj = rng.random((NP, D)) < (1 - ev/EVALS)**K; o = np.argsort(-F); pos = np.argsort(o); OH = np.argsort(-M, 0); reg = M.max(0) - M; Y = X.copy()
        for i in range(NP):
            r = pos[i]; bt = o[r-1] if 0 < r < NP-1 else (o[1] if r == 0 else o[NP-3]); ws = o[r+1] if 0 < r < NP-1 else (o[2] if r == 0 else o[NP-2])
            xr = rng.integers(NP); sg = 1 if F[xr] > F[i] else -1; ju = X[i] + kf*((X[bt]-X[ws]) + sg*(X[xr]-X[i]))
            w = np.exp(beta*(reg[i]-reg[i].max())); h = rng.choice(len(grp), p=w/w.sum())
            b, wo, m = OH[rng.integers(q), h], OH[NP-1-rng.integers(q), h], o[rng.integers(q, NP-q)]; sg = 1 if F[m] > F[i] else -1
            se = X[i] + kf*((X[b]-X[wo]) + sg*(X[m]-X[i])); mk = rng.random(D) < kr; Y[i] = np.where(mk, np.where(Dj[i], ju, se), X[i])
        Y = np.clip(Y, LO, HI); r = [ev1(y) for y in Y]; MY = np.array([a for a, _ in r]); FY = np.array([b for _, b in r]); ev += NP; k = FY > F; X[k], F[k], M[k] = Y[k], FY[k], MY[k]
    o = np.argsort(-F); return X[o[0]], F[o[0]], X[o[:q]].mean(0)
def rs(f, rng):
    bx, bf = x0, f(x0)
    for _ in range(EVALS-1):
        x = rng.uniform(LO, HI); v = f(x)
        if v > bf: bx, bf = x, v
    return bx, bf
def mse_fit(d, df):   # same parameters, trained to PREDICT precision (area-free MSE), the usual way
    X = d.X[d.rows].astype(float); y = df.prec.values; w = x0[:-1].copy(); w0 = w.copy()
    from scipy.optimize import minimize
    def L(w): z = X @ w[:-1] + w[-1]; p = 1/(1+np.exp(-z)); g = 2*(p-y)*p*(1-p); return ((p-y)**2).mean(), np.r_[X.T @ g, g.sum()]/len(y)
    return np.r_[minimize(L, w, jac=True, method="L-BFGS-B").x, 0.0]
gsc = lambda ks: float(np.median((S.loc[ks].G_true / S.loc[ks].g_raw.clip(lower=1)).values))
def run(tr, te, mu_tr, mu_te, name):
    dtr = Data(tr, *mu_tr); dte = Data(te, *mu_te, stats=dtr.stats); gs = gsc(dtr.keys); out = {}
    chk = np.abs(dice_of(dte, x0, gs) - decode(dte, ph_of(dte, x0), dte.Gr*gs)).max(); t = time.time(); [dice_of(dtr, x0, gs) for _ in range(20)]; print("decoder check, max diff", chk, "| ms per eval", round((time.time()-t)*50, 1), flush=True)
    out["V1+DV"] = dice_of(dte, x0, gs); out["MSE-linear+DV"] = dice_of(dte, mse_fit(dtr, tr), gs); tt = {"V1+DV": fit_of(dtr, gs, False)(x0)}
    r = [ds_gsk(dtr, gs, np.random.default_rng([s, 1])) for s in range(SEEDS)]; tt["DS-GSK"] = np.mean([v for _, v, _ in r])
    out["DS-GSK"] = np.mean([dice_of(dte, x, gs) for x, _, _ in r], 0); out["DS-GSK elite mean"] = np.mean([dice_of(dte, x, gs) for _, _, x in r], 0)
    ph = np.where(dte.a > 0, dte.p, 0); out["true p + true G"] = decode(dte, ph, dte.Gt); 
    print(name, "train fit:", {k: round(float(v), 4) for k, v in tt.items()}, flush=True)
    return pd.DataFrame(out, index=dte.keys)
t0 = time.time(); src = B[B.role.isin(["runmc", "runmc_weak"])].reset_index(drop=True); sh = B[B.role.isin(["dev12", "t64"])].reset_index(drop=True)
PART = sys.argv[6]
if PART == 'A':
  mu = np.zeros(len(src)); sd = np.zeros(len(src))
  for k in src.fold.unique(): m = src.fold == k; mu[m], sd[m] = pred(bag(src[~m]), src[m])
  A = run(src, sh, (mu, sd), pred(bag(src), sh), "A single-source"); A.to_csv(f"{OUT}/ds_A.csv"); print("A done", round(time.time()-t0), "s", flush=True)
else:
    al = pd.concat([src, sh]).reset_index(drop=True); h = PART
    tr = al[al.site != h].reset_index(drop=True); te = al[al.site == h].reset_index(drop=True); mu = np.zeros(len(tr)); sd = np.zeros(len(tr))
    for g in tr.site.unique():
        m = (tr.site == g).values; mu[m], sd[m] = pred(bag(tr[~m]), tr[m])
    run(tr, te, (mu, sd), pred(bag(tr), te), "B held-out " + h).to_csv(f"{OUT}/ds_B_{h}.csv"); print(h, "done", round(time.time()-t0), "s")
