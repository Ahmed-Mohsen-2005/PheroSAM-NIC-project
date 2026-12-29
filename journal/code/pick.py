"""N1: many overlapping candidate cells per image; choose a set without overlaps. Exact integer program against greedy, random, genetic and ants."""
import time
import cv2, numpy as np
from scipy import sparse
from cells import ap50, split, tidy
WAYS = ["greedy", "random", "genetic", "ants", "exact"]

def candidates(x, most=600):
    """Cells from 2 polarities x 2 blurs x 9 thresholds x 3 marker rules. -> list of (pixel numbers, box). Copies are removed."""
    out = {}
    for c in (0, 1):
        for b in (1, 2):
            v = cv2.GaussianBlur(x[c], (0, 0), b); o = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
            for f in np.linspace(.5, 1.5, 9):
                m = ((v > o * f) * 255).astype(np.uint8); d = cv2.distanceTransform(m, cv2.DIST_L2, 3); top = cv2.dilate(d, np.ones((21, 21), np.uint8))
                for t in (None, .6, .85):
                    l = split(m, m if t is None else ((d > t * top) & (d > 1)).astype(np.uint8) * 255); flat = l.ravel(); o_ = np.argsort(flat, kind="stable"); n = np.bincount(flat); e = np.cumsum(n)
                    for i in range(1, len(n)):
                        if 20 <= n[i] <= 12000: p = o_[e[i - 1]:e[i]]; ys, xs = p // 256, p % 256; out.setdefault((int(ys.mean() / 2), int(xs.mean() / 2), int(np.log(n[i]) * 12)), p)
    keys = sorted(out); keys = [keys[i] for i in np.random.default_rng(0).permutation(len(keys))[:most]]; return [out[k] for k in keys]

def signs(x, P):
    """13 simple measurements per candidate, all without labels."""
    g = x[0].astype(np.float32); e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)); s = x[2].astype(np.float32); F = []
    for p in P:
        ys, xs = p // 256, p % 256; y0, x0, y1, x1 = max(ys.min() - 4, 0), max(xs.min() - 4, 0), min(ys.max() + 5, 256), min(xs.max() + 5, 256); m = np.zeros((y1 - y0, x1 - x0), np.uint8); m[ys - y0, xs - x0] = 1
        G, Eb = g[y0:y1, x0:x1], e[y0:y1, x0:x1]; ring = (cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0) & (m == 0); rim = (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
        c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len); per = cv2.arcLength(c, True); hull = max(cv2.contourArea(cv2.convexHull(c)), 1.); a = len(p); inn, outn = G[m > 0], G[ring] if ring.any() else np.zeros(1); h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        F.append([a, per, 4 * np.pi * a / max(per * per, 1), a / hull, a / (h * w), max(h, w) / min(h, w), inn.mean(), inn.std(), outn.mean(), abs(inn.mean() - outn.mean()), Eb[rim].mean(), s[y0:y1, x0:x1][m > 0].mean(), g.mean()])
    return np.array(F, np.float32)

def quality(P, y):
    """Overlap (IoU) with the best true cell: the training target, never used at test time."""
    n = np.bincount(y.ravel()); q = []
    for p in P: h = np.bincount(y.ravel()[p], minlength=len(n)); u = h / (len(p) + n - h); u[0] = 0; q.append(u.max())
    return np.array(q)

def problem(P, w):
    """Only candidates with a positive value matter. -> their numbers, values, who overlaps whom, and one 'at most one of these' line per crowded pixel."""
    k = np.where(w > 0)[0]; M = sparse.csr_matrix((np.ones(sum(len(P[i]) for i in k), np.float32), (np.repeat(np.arange(len(k)), [len(P[i]) for i in k]), np.concatenate([P[i] for i in k]) if len(k) else np.zeros(0, int))), (len(k), 65536))
    C = (M @ M.T).toarray() > 0; np.fill_diagonal(C, False); S = M.T.tocsr(); S = S[np.diff(S.indptr) > 1]; lines = {tuple(sorted(S.indices[S.indptr[i]:S.indptr[i + 1]])) for i in range(S.shape[0])}; return k, w[k], C, sorted(lines)

def take(order, C):
    """Take candidates in this order; skip every one that overlaps an earlier one."""
    ok, got = np.ones(len(C), bool), []
    for i in order:
        if ok[i]: got.append(i); ok &= ~C[i]
    return got

def choose(how, w, C, lines, budget, rng, limit=60):
    """-> chosen candidates, True if proven best, seconds. The searches get `budget` tries."""
    t, n = time.time(), len(w); val = lambda s: w[s].sum(); proven = False
    if n == 0: return [], True, 0.
    best = take(np.argsort(-w), C)                                            # every search starts from the greedy answer
    if how == "exact":
        from scipy.optimize import Bounds, LinearConstraint, milp
        A = sparse.csr_matrix((np.ones(sum(map(len, lines))), (np.repeat(np.arange(len(lines)), [len(l) for l in lines]), [i for l in lines for i in l])), (len(lines), n)) if lines else None
        r = milp(-w, constraints=LinearConstraint(A, -np.inf, 1) if lines else None, integrality=np.ones(n), bounds=Bounds(0, 1), options=dict(time_limit=limit, mip_rel_gap=0)); proven = r.status == 0
        if r.x is not None and val(np.where(r.x > .5)[0]) > val(best): best = list(np.where(r.x > .5)[0])
    elif how == "random":
        for _ in range(budget): s = take(np.argsort(-w * rng.random(n)), C); best = s if val(s) > val(best) else best
    elif how == "genetic":                                                    # a solution is a list of keys: the order in which candidates are taken
        P = [w / w.max()] + [rng.random(n) * w / w.max() for _ in range(39)]; S = [take(np.argsort(-p), C) for p in P]; v = np.array([val(s) for s in S]); done = 40; best = S[int(v.argmax())]
        while done < budget:
            a, b = (P[max(rng.integers(len(P), size=3), key=lambda i: v[i])] for _ in range(2)); c = np.where(rng.random(n) < .5, a, b); m = rng.random(n) < 3 / n; c = np.where(m, rng.random(n), c); s = take(np.argsort(-c), C); done += 1; j = int(v.argmin())
            if val(s) > v[j]: P[j], v[j] = c, val(s); best = s if v[j] > val(best) else best
    elif how == "ants":                                                       # pheromone per candidate; Gumbel noise turns pheromone x value into a random order
        tau = np.ones(n)
        for _ in range(max(budget // 20, 1)):
            S = [take(np.argsort(-(np.log(tau * w ** 2) + rng.gumbel(size=n))), C) for _ in range(20)]; s = max(S, key=val); best = s if val(s) > val(best) else best; tau *= .9; tau[best] += .1 * 5; tau = np.clip(tau, .05, 5)
    return best, proven, time.time() - t

def draw(P, k, w, s):
    l = np.zeros(65536, np.int32)
    for j, i in enumerate(s): l[P[k[i]]] = j + 1
    return tidy(l.reshape(256, 256))

def one_type(a):
    """Hidden type t: train the judge on other types, then solve every check image with all five ways."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    t, train, check, X, Y, budget = a; F, Q = [], []
    for i in train: P = candidates(X[i]); F.append(signs(X[i], P)); Q.append(quality(P, Y[i]))
    J = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(np.vstack(F), np.concatenate(Q)); out = []
    for i in check:
        P = candidates(X[i])
        if not P: continue
        q = quality(P, Y[i]); w = J.predict(signs(X[i], P)) - .5; k, v, C, lines = problem(P, w); kp, vp, Cp, lp = problem(P, q - .5); perfect = ap50(draw(P, kp, vp, choose("exact", vp, Cp, lp, 0, None)[0]), Y[i])
        for m in WAYS:
            s, proven, sec = choose(m, v, C, lines, budget, np.random.default_rng([4, int(i), WAYS.index(m)])); out.append(dict(type=t, seed=0, image=int(i), method=m, value=float(v[s].sum()) if len(s) else 0., proven=proven, seconds=sec, candidates=len(v), ap50=ap50(draw(P, k, v, s), Y[i]), perfect=perfect))
    return out
