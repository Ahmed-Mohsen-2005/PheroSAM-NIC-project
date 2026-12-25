"""Fusion tuning (rules: log entry F31): 8 numbers that mix U1, U2 and U3, tuned on the Dice AFTER the exact decoder by GSK, DE or random search."""
import numpy as np, torch, torch.nn.functional as F
from wnet import biggest

DEV = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["w1", "w2", "w3", "slope", "shift", "smooth", "volume", "end"]          # weights, slope and shift of the mixed score; smoothing along the scan; volume scale; smallest allowed slice
LO, HI = np.array([0, 0, 0, .5, -1.5, 0, -.3, 0]), np.array([1, 1, 1, 2, 1.5, .6, .3, .3]); START = np.array([0, .5, .5, 1, 0, 0, 0, 0.])

class Scans:
    """Probabilities of many scans in one tensor. L = logits (3, slices, H, W), Y = share of prostate per pixel, s = scan number of every slice."""
    def __init__(s, P, Y):
        s.n = len(P); s.L = torch.cat([torch.logit(torch.as_tensor(p).float().to(DEV).clamp(1 / 512, 1 - 1 / 512)) for p in P], 1); s.s = torch.cat([torch.full((p.shape[1],), i) for i, p in enumerate(P)]).to(DEV)
        s.Y = None if Y is None else torch.cat([torch.as_tensor(y).float().to(DEV) for y in Y]); i = torch.arange(len(s.s), device=DEV); a, b = (i - 1).clamp(min=0), (i + 1).clamp(max=len(i) - 1)
        s.a, s.b = torch.where(s.s[a] == s.s, a, i), torch.where(s.s[b] == s.s, b, i)                 # neighbour slices of the same scan
    def add(s, v): return torch.zeros(s.n, device=DEV).index_add_(0, s.s, v)                          # sum over the slices of each scan
    @torch.no_grad()
    def masks(s, x):
        w = torch.tensor(np.maximum(x[:3], 1e-3) / np.maximum(x[:3], 1e-3).sum(), dtype=torch.float32, device=DEV); q = torch.sigmoid(float(x[3]) * torch.einsum("k,kzhw->zhw", w, s.L) + float(x[4]))
        q = (1 - float(x[5])) * q + float(x[5]) * (q[s.a] + q[s.b]) / 2; G = s.add(q.sum((1, 2))) * float(np.exp(x[6])); lam = torch.ones(s.n, device=DEV)
        for _ in range(12): m = q > lam[s.s][:, None, None] / 2; lam = 2 * s.add((q * m).sum((1, 2))) / (s.add(m.sum((1, 2)).float()) + G).clamp(min=1e-6)      # exact decoder
        area = m.sum((1, 2)).float(); big = torch.zeros(s.n, device=DEV).scatter_reduce_(0, s.s, area, "amax"); return m & (area >= float(x[7]) * big[s.s])[:, None, None]
    def dice(s, x):
        """(P1 + P2) / 2 of every scan."""
        m = s.masks(x).float(); y = s.Y; on = (y.sum((1, 2)) > 0).float(); hit, a, b = (m * y).sum((1, 2)), m.sum((1, 2)), y.sum((1, 2))
        return ((s.add(hit) / (s.add(a) + s.add(b)).clamp(min=1e-6) + s.add(hit) / (s.add(a * on) + s.add(b)).clamp(min=1e-6))).cpu().numpy()

def small(P, y, side=64):
    """Cut the area where any network sees something and shrink it, so that one evaluation is fast."""
    on = (P > .02).any((0, 1)); r, c = np.where(on.any(1))[0], np.where(on.any(0))[0]
    if len(r) == 0: r, c = np.array([0, P.shape[2] - 1]), np.array([0, P.shape[3] - 1])
    f = lambda v: F.interpolate(torch.as_tensor(v[..., r[0]:r[-1] + 1, c[0]:c[-1] + 1].copy()).float(), (side, side), mode="area").numpy(); return f(P), f(y[None])[0]

def tune(f, how, evals, seed, NP=30):
    """f(x) -> one Dice per scan (each hospital is weighted equally by the caller). GSK and DE accept a change only if gain > its standard error."""
    rng = np.random.default_rng(seed); n = len(KEYS); X = rng.uniform(LO, HI, (NP, n)); X[0] = START; V = np.array([f(x) for x in X]); ev = NP
    sure = lambda new, old: (new - old).mean() > (new - old).std(ddof=1) / np.sqrt(len(new))
    while ev < evals:
        fit = V.mean(1)
        if how == "random": Y = rng.uniform(LO, HI, (NP, n))
        elif how == "de":
            a, b = rng.integers(NP, size=NP), rng.integers(NP, size=NP); Y = np.where(rng.random((NP, n)) < .9, X + .5 * (X[fit.argmax()] - X) + .5 * (X[a] - X[b]), X)
        else:                                                                   # GSK: early on learn from neighbours in rank (junior), later from the best and worst groups (senior)
            junior = rng.random((NP, n)) < (1 - ev / evals) ** 10; o = np.argsort(-fit); pos = np.argsort(o); q = max(1, round(.1 * NP)); Y = X.copy()
            for i in range(NP):
                r = pos[i]; bt, ws = (o[r - 1], o[r + 1]) if 0 < r < NP - 1 else ((o[1], o[2]) if r == 0 else (o[NP - 3], o[NP - 2])); k = rng.integers(NP); sg = 1 if fit[k] > fit[i] else -1
                ju = X[i] + .5 * ((X[bt] - X[ws]) + sg * (X[k] - X[i])); g, w, m = o[rng.integers(q)], o[NP - 1 - rng.integers(q)], o[rng.integers(q, NP - q)]; sg = 1 if fit[m] > fit[i] else -1
                se = X[i] + .5 * ((X[g] - X[w]) + sg * (X[m] - X[i])); Y[i] = np.where(rng.random(n) < .9, np.where(junior[i], ju, se), X[i])
        Y = np.clip(Y, LO, HI)
        for i, y in enumerate(Y):
            v = f(y); ev += 1; j = int(V.mean(1).argmin()) if how == "random" else i
            if (v.mean() > V[j].mean()) if how == "random" else sure(v, V[j]): X[j], V[j] = y, v
    i = V.mean(1).argmax(); return X[i], float(V[i].mean())

def final_mask(P, x):
    """The tuned mask of one scan at full size. P = (3, slices, H, W)."""
    return biggest(Scans([P], None).masks(np.asarray(x)).cpu().numpy())
