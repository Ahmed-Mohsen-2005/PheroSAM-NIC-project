"""M2 (rules: log entry F40): a very small network scores every candidate mask without labels; the exact decoder then picks the best 3D result.
The ways to train the network are compared here: GSK, DE, CMA-ES (nature-inspired) against random search, squared error, a smoothed decoder with gradients, and trees."""
import numpy as np, torch
from tune import DEV, START

NF, HID = 17, 8; NW = NF * HID + HID + HID * 2 + 2                              # signs per mask, hidden units, number of weights (162)
MIXES, SHIFTS = ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]), (-1.5, -.75, 0, .75, 1.5)      # the same 20 masks per slice as in M1
PLAIN = 17                                                                      # number of the plain mask: mix of U2 and U3, no shift
NIC, RIVALS = ("gsk", "de", "cma"), ("random", "mse", "smooth", "trees")

class Bank:
    """Everything the score needs. X = label-free signs (slices, 20, NF), A = area, base = mean probability inside, E = expected area of the slice.
    H and G use the label: pixels that hit the prostate, pixels of the prostate (training and testing only)."""
    @torch.no_grad()
    def __init__(b, S):
        q = torch.sigmoid(S.L); avg = torch.sigmoid(S.L[1:].mean(0)); own = (q > .5).float(); now = S.masks(START).float(); s = S.s
        i = torch.arange(len(s), device=DEV); first, last = (S.a == i).float(), (S.b == i).float(); E = avg.sum((1, 2))
        top = lambda v: torch.zeros(S.n, device=DEV).scatter_reduce_(0, s, v, "amax")[s].clamp(min=1)                  # largest value in the scan
        cut = lambda a, c: 2 * (a * c).sum((1, 2)) / (a.sum((1, 2)) + c.sum((1, 2))).clamp(min=1)                      # Dice of two masks
        mid = (S.add(i * E) / S.add(E).clamp(min=1e-6))[s]; wide = (S.add((i - mid) ** 2 * E) / S.add(E).clamp(min=1e-6)).sqrt()[s].clamp(min=1); pos = (i - mid) / wide      # position along the gland
        near = ((E[S.a] * (1 - first) + E[S.b] * (1 - last)) / (2 - first - last).clamp(min=1)).clamp(min=1)           # expected area of the neighbours
        of_slice = [*q.amax((2, 3)), E / top(E), pos.abs(), pos, (avg * (1 - avg)).sum((1, 2)) / E.clamp(min=1)]
        X, A, H, base = [], [], [], []
        for w in MIXES:
            for sh in SHIFTS:
                m = S.masks(np.array([*w, 1, sh, 0, 0, 0.])).float(); a = m.sum((1, 2)); inside = lambda p: (p * m).sum((1, 2)) / a.clamp(min=1)
                X.append(torch.stack([*[inside(p) for p in q], *[cut(m, o) for o in own], a / top(now.sum((1, 2))), cut(m, now[S.a]) * (1 - first), cut(m, now[S.b]) * (1 - last), (a / near).clamp(max=3), *of_slice], 1))
                A.append(a); H.append((m * S.Y).sum((1, 2))); base.append(torch.logit(inside(avg).clamp(.01, .99)))
        b.X, b.A, b.H, b.base = (torch.stack(v, 1) for v in (X, A, H, base)); b.E, b.G, b.s, b.n = E, S.Y.sum((1, 2)), s, S.n; assert b.X.shape[1:] == (20, NF)

    def part(b, ks):
        """The same bank with only the scans ks."""
        c = object.__new__(Bank); new = torch.full((b.n,), -1, device=DEV); new[torch.as_tensor(ks, device=DEV)] = torch.arange(len(ks), device=DEV); z = new[b.s] >= 0
        for k in ("X", "A", "H", "base", "E", "G"): setattr(c, k, getattr(b, k)[z])
        c.s, c.n = new[b.s[z]], len(ks); return c
    def add(b, v): return torch.zeros(v.shape[0], b.n, device=DEV).index_add_(1, b.s, v)     # (networks, slices) -> (networks, scans)

def norm_of(b):
    """Mean and spread of every sign, from the training scans only."""
    x = b.X[b.A > 0]; return x.mean(0), x.std(0).clamp(min=1e-3)

def predict(b, W, norm):
    """W = (networks, NW). -> predicted precision of every mask, expected prostate area of every slice. All weights 0 = trust the average of U2 and U3."""
    X = ((b.X - norm[0]) / norm[1]).clamp(-4, 4); n = len(W); w1, b1, w2, b2 = torch.split(W, [NF * HID, HID, HID * 2, 2], 1)
    h = torch.tanh(torch.einsum("zcf,pfh->pzch", X, w1.reshape(n, NF, HID)) + b1.reshape(n, 1, 1, HID)); o = torch.einsum("pzch,pho->pzco", h, w2.reshape(n, HID, 2)) + b2.reshape(n, 1, 1, 2)
    return torch.sigmoid(b.base + o[..., 0]), b.E * 2 * torch.sigmoid(o[..., 1].mean(2))

def pick(t, c, on):
    """Value of the chosen mask in every slice, 0 for an empty slice."""
    return t.expand(len(c), -1, -1).gather(2, c[..., None])[..., 0] * on

def decode(b, p, E, rounds=12):
    """Exact (Dinkelbach): one of 20 masks or empty per slice, with the highest estimated Dice 2 sum(p A) / (sum A + sum E). -> choice, not empty, lambda"""
    G = b.add(E); lam = torch.ones(len(p), b.n, device=DEV)
    for _ in range(rounds):
        v, c = ((2 * p - lam[:, b.s][..., None]) * b.A).max(2); on = (v > 0).float()
        lam = 2 * b.add(pick(p * b.A, c, on)) / (b.add(pick(b.A, c, on)) + G).clamp(min=1e-6)
    return c, on, lam

def dices(b, c, on):
    """True P1 and P2: (networks, scans)."""
    h, a, g = b.add(pick(b.H, c, on)), pick(b.A, c, on), b.add(b.G.expand(len(c), -1)); return 2 * h / (b.add(a * (b.G > 0)) + g).clamp(min=1e-6), 2 * h / (b.add(a) + g).clamp(min=1e-6)

# ---------------------------------------------------------------- nature-inspired search and random search: they only see the final Dice
def draw(rng, n): return rng.normal(size=(n, NW)) * np.exp(rng.uniform(np.log(.03), np.log(1.5), (n, 1)))      # networks with small and with large weights

def search(f, how, evals, rng, NP=60):
    """f(networks) -> fitness, higher is better. Every method gets the same number of evaluations and starts with the all-zero network."""
    if how == "cma": return cma(f, evals, rng, NP)
    X = draw(rng, NP); X[0] = 0; fit = f(X)
    for ev in range(NP, evals, NP):
        if how == "random":
            Y = draw(rng, NP); new = f(Y)
            if new.max() > fit.max(): X, fit = Y, new
            continue
        if how == "de":                                                         # DE/current-to-best/1
            a, b = rng.integers(NP, size=NP), rng.integers(NP, size=NP); Y = np.where(rng.random(X.shape) < .9, X + .5 * (X[fit.argmax()] - X) + .5 * (X[a] - X[b]), X)
        else:                                                                   # GSK: junior phase (neighbours in rank), then senior phase (best and worst groups)
            junior = rng.random(X.shape) < (1 - ev / evals) ** 10; o = np.argsort(-fit); r = np.argsort(o); q = max(1, round(.1 * NP)); k = rng.integers(NP, size=NP); m = o[rng.integers(q, NP - q, NP)]
            up, down = o[np.where(r == 0, 1, np.where(r == NP - 1, NP - 3, r - 1))], o[np.where(r == 0, 2, np.where(r == NP - 1, NP - 2, (r + 1) % NP))]; good, bad = o[rng.integers(q, size=NP)], o[NP - 1 - rng.integers(q, size=NP)]
            sign = lambda j: np.where(fit[j] > fit, 1, -1)[:, None]
            Y = np.where(junior, X + .5 * ((X[up] - X[down]) + sign(k) * (X[k] - X)), X + .5 * ((X[good] - X[bad]) + sign(m) * (X[m] - X))); Y = np.where(rng.random(X.shape) < .9, Y, X)
        Y = np.clip(Y, -5, 5); new = f(Y); better = new > fit; X[better], fit[better] = Y[better], new[better]
    return X[fit.argmax()]

def cma(f, evals, rng, NP, n=NW, sigma=.3):
    """Standard CMA-ES (Hansen's tutorial) with the full covariance."""
    mu = NP // 2; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); me = 1 / (w ** 2).sum(); cs = (me + 2) / (n + me + 5); ds = 1 + 2 * max(0, np.sqrt((me - 1) / (n + 1)) - 1) + cs
    cc = (4 + me / n) / (n + 4 + 2 * me / n); c1 = 2 / ((n + 1.3) ** 2 + me); cm = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me)); chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, C, ps, pc = np.zeros(n), np.eye(n), np.zeros(n), np.zeros(n); best, top = m, float(f(np.zeros((1, n)))[0])
    for g in range(1, evals // NP + 1):
        d, B = np.linalg.eigh(C); d = np.sqrt(np.maximum(d, 1e-12)); X = np.clip(m + sigma * (rng.normal(size=(NP, n)) * d) @ B.T, -5, 5); y = (X - m) / sigma; fit = f(X); o = np.argsort(-fit)[:mu]
        if fit[o[0]] > top: best, top = X[o[0]].copy(), float(fit[o[0]])
        yw = w @ y[o]; m = m + sigma * yw; ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * me) * (B @ ((B.T @ yw) / d)); hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * g)) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * me) * yw; C = (1 - c1 - cm) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C) + cm * (y[o].T * w) @ y[o]; C = (C + C.T) / 2
        sigma *= np.exp(min(1, cs / ds * (np.linalg.norm(ps) / chi - 1)))
    return best

# ---------------------------------------------------------------- one function for all: train on bank b, get back a scorer
def fit(b, w, how, reg, evals, steps, seed):
    """w = weight of every training scan (every hospital counts the same). reg = penalty on large weights (trees: 0, 1, 2 = size of the trees). -> function: bank -> (precision, expected area)"""
    w = torch.as_tensor(w, dtype=torch.float32, device=DEV); w = w / w.sum(); norm = norm_of(b); rng = np.random.default_rng(seed); g = b.add(b.G[None])[0].clamp(min=1)
    true = (b.H / b.A.clamp(min=1)).clamp(0, 1); pixel = (w / g)[b.s]                                      # true precision; weight of one pixel of each scan
    good = lambda W: (lambda c, on, _: (dices(b, c, on)[1] * w).sum(1) - reg * (W ** 2).mean(1))(*decode(b, *predict(b, W, norm)))      # THE FITNESS: mean P2 after the exact decoder, minus the penalty
    if how == "trees":
        from sklearn.ensemble import HistGradientBoostingRegressor
        npy = lambda t: t.cpu().numpy(); new = lambda: HistGradientBoostingRegressor(max_leaf_nodes=[4, 8, 16][int(reg)], learning_rate=.05, max_iter=min(200, steps), l2_regularization=1., random_state=seed)
        ok = npy(b.A > 0); wp = npy(pixel[:, None] * b.A)[ok]; t1 = new().fit(npy(b.X)[ok], npy(true)[ok], wp / wp.mean()); we = npy(pixel * b.E) + 1e-6; t2 = new().fit(npy(b.X[:, PLAIN]), npy((b.G / b.E.clamp(min=1)).clamp(max=3)), we / we.mean())
        back = lambda v: torch.tensor(v, dtype=torch.float32, device=DEV)
        return lambda c: (back(t1.predict(npy(c.X).reshape(-1, NF))).reshape(c.A.shape).clamp(0, 1)[None], (c.E * back(t2.predict(npy(c.X[:, PLAIN]))).clamp(min=0))[None])
    if how in ("mse", "smooth"):                                                # gradients (Adam) from 4 starts; the best start by the same fitness is kept
        W = torch.tensor(.1 * rng.normal(size=(4, NW)), dtype=torch.float32, device=DEV, requires_grad=True); opt = torch.optim.Adam([W], lr=.02)
        for t in range(steps):
            p, E = predict(b, W, norm)
            if how == "mse": loss = ((p - true) ** 2 * b.A * pixel[:, None]).sum((1, 2)) / 20 + .1 * ((E - b.G).abs() * pixel).sum(1)
            else:                                                               # a soft choice in place of the hard one; it gets sharper during training
                with torch.no_grad(): lam = decode(b, p, E)[2]
                size = (g / b.add((b.G > 0).float()[None])[0].clamp(min=1))[b.s]; v = (2 * p - lam[:, b.s][..., None]) * b.A / size[:, None]; c = torch.softmax(torch.cat([v, 0 * v[..., :1]], 2) / (.2 * .1 ** (t / steps)), 2)[..., :20]
                a, G = b.add((c * b.A).sum(2)), b.add(E); d = 2 * b.add((c * b.H).sum(2)) / (a + g); est = 2 * b.add((c * p * b.A).sum(2)) / (a + G).clamp(min=1)
                loss = ((-d + .1 * (est - d).abs() + .1 * (G / g - 1).abs()) * w).sum(1)      # soft Dice, plus two small terms that keep the estimated Dice and area honest
            opt.zero_grad(); (loss + reg * (W ** 2).mean(1)).sum().backward(); opt.step()
        with torch.no_grad(): W = W.detach(); W = W[good(W).argmax()][None]
    else:
        with torch.no_grad(): W = torch.tensor(search(lambda X: good(torch.tensor(X, dtype=torch.float32, device=DEV)).cpu().numpy().astype(float), how, evals, rng), dtype=torch.float32, device=DEV)[None]
    return lambda c: predict(c, W, norm)

@torch.no_grad()
def test(b, scorer):
    """P1 and P2 of every scan. The labels are used only to measure."""
    c, on, _ = decode(b, *scorer(b)); return [v[0].cpu().numpy() for v in dices(b, c, on)]
