"""N2: small filter programs, and five ways to search for a good one. A program = 30 numbered steps; each step takes earlier pictures and makes a new one.
Two of the pictures are the output: the cell mask and the markers. Steps that the output does not need are skipped."""
import cv2, numpy as np
from cells import ap50, split
L, IN = 30, 3                                                                 # steps, input pictures
k_ = lambda p: 3 + 2 * (p % 5); K = {k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in range(3, 13, 2)}; u8 = cv2.convertScaleAbs
def morph(op): return lambda a, b, p, q: cv2.morphologyEx(a, op, K[k_(p)])
def fill(a, b, p, q):
    m = (a > 127).astype(np.uint8); f = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0); cv2.floodFill(f, None, (0, 0), 2); return ((f[1:-1, 1:-1] != 2) * 255).astype(np.uint8)
def big(a, b, p, q):
    n, l, s, _ = cv2.connectedComponentsWithStats((a > 127).astype(np.uint8)); ok = s[:, 4] >= p; ok[0] = False; return (ok[l] * 255).astype(np.uint8)
def dist(a, b, p, q): d = cv2.distanceTransform((a > 127).astype(np.uint8), cv2.DIST_L2, 3); return u8(d, alpha=255 / max(float(d.max()), 1e-6))
def edge(a, b, p, q): return u8(cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)), alpha=.25)
FN = dict(blur=lambda a, b, p, q: cv2.GaussianBlur(a, (0, 0), .5 + p / 64), median=lambda a, b, p, q: cv2.medianBlur(a, k_(p)), edges=edge,
    laplace=lambda a, b, p, q: u8(cv2.Laplacian(a, cv2.CV_16S, ksize=3)), dog=lambda a, b, p, q: cv2.subtract(cv2.GaussianBlur(a, (0, 0), .5 + p / 128), cv2.GaussianBlur(a, (0, 0), 3 + q / 16)),
    erode=morph(cv2.MORPH_ERODE), dilate=morph(cv2.MORPH_DILATE), open=morph(cv2.MORPH_OPEN), close=morph(cv2.MORPH_CLOSE), tophat=morph(cv2.MORPH_TOPHAT), blackhat=morph(cv2.MORPH_BLACKHAT), gradient=morph(cv2.MORPH_GRADIENT),
    threshold=lambda a, b, p, q: cv2.threshold(a, p, 255, cv2.THRESH_BINARY)[1], cut=lambda a, b, p, q: cv2.threshold(a, p, 255, cv2.THRESH_TOZERO)[1], otsu=lambda a, b, p, q: cv2.threshold(a, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1],
    local=lambda a, b, p, q: cv2.adaptiveThreshold(a, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11 + 2 * (p // 6), q / 8 - 16), invert=lambda a, b, p, q: 255 - a, gamma=lambda a, b, p, q: cv2.LUT(a, (255 * (np.arange(256) / 255) ** np.exp((p - 128) / 90)).astype(np.uint8)),
    fill=fill, big=big, distance=dist, add=lambda a, b, p, q: cv2.add(a, b), subtract=lambda a, b, p, q: cv2.subtract(a, b), differ=lambda a, b, p, q: cv2.absdiff(a, b), smaller=lambda a, b, p, q: cv2.min(a, b), larger=lambda a, b, p, q: cv2.max(a, b), mean=lambda a, b, p, q: cv2.addWeighted(a, .5, b, .5, 0))
NAMES = list(FN); OPS = list(FN.values()); TWO = {"add", "subtract", "differ", "smaller", "larger", "mean"}

# A program is an array (L + 1, 5): function, first input, second input, two numbers 0-255. The last row holds the two outputs.
def gene(i, j, rng): return rng.integers(len(OPS)) if j == 0 and i < L else rng.integers(IN + i) if j in (1, 2) else rng.integers(256) if i < L else 0
def fresh(rng): return np.array([[gene(i, j, rng) for j in range(5)] for i in range(L + 1)])
def active(g):
    """The steps that the two outputs really need, in order."""
    need, todo = set(), [int(g[L, 1]), int(g[L, 2])]
    while todo:
        i = todo.pop() - IN
        if i >= 0 and i not in need: need.add(i); todo.append(int(g[i, 1])); todo += [int(g[i, 2])] if NAMES[g[i, 0]] in TWO else []
    return sorted(need)
def run(g, x, steps=None):
    v = {i: x[i] for i in range(IN)}
    for i in active(g) if steps is None else steps: f, a, b, p, q = map(int, g[i]); v[IN + i] = OPS[f](v[a], v.get(b), p, q)
    return split(v[int(g[L, 1])], v[int(g[L, 2])])
def text(g):
    n = lambda i: ["grey", "inverse", "colour"][i] if i < IN else f"s{i - IN}"
    return "; ".join(f"s{i} = {NAMES[g[i, 0]]}({n(g[i, 1])}{', ' + n(g[i, 2]) if NAMES[g[i, 0]] in TWO else ''}, {g[i, 3]}, {g[i, 4]})" for i in active(g)) + f"; mask = {n(g[L, 1])}, markers = {n(g[L, 2])}"
def key(g): s = active(g); return g[s + [L]].tobytes() + bytes(s)
def fitness(g, X, Y):
    """What every search sees: 80 % AP50 + 20 % overlap of cell pixels (this part also guides programs that find no whole cell yet)."""
    s, t = active(g), 0.
    for x, y in zip(X, Y): p = run(g, x, s); a, b = p > 0, y > 0; t += .8 * ap50(p, y) + .2 * (a & b).sum() / max((a | b).sum(), 1)
    return t / len(X)

def mutate(g, rng):
    """Change random genes until one that matters has changed."""
    h, k = g.copy(), key(g)
    while True:
        i = rng.integers(L + 1); j = rng.integers(5) if i < L else rng.integers(1, 3); h[i, j] = gene(i, j, rng)
        if key(h) != k: return h
def cross(a, b, rng): return np.where(rng.random((L + 1, 1)) < .5, a, b)

def search(how, X, Y, budget, rng, sizes=None):
    """-> best program, its fitness, best-so-far curve, and the sizes of the accepted programs. Every way gets exactly `budget` fitness calls."""
    best, top, curve, n, seen = None, -1., [], 0, []
    def f(g):
        nonlocal best, top, n
        v = fitness(g, X, Y); n += 1
        if v > top: best, top = g.copy(), v
        if n % max(budget // 50, 1) == 0: curve.append(top)
        return v
    if how == "evolution":                                                    # 1 parent, 5 children; a child that is as good replaces the parent
        p = fresh(rng); fp = f(p)
        while n < budget:
            C = [mutate(p, rng) for _ in range(min(5, budget - n))]; v = [f(c) for c in C]; b = int(np.argmax(v))
            if v[b] >= fp: p, fp = C[b], v[b]; seen.append(len(active(p)))
    elif how == "genetic":                                                    # 50 programs, best of 3 as parents, 2 best survive
        P = [fresh(rng) for _ in range(min(50, budget))]; v = np.array([f(g) for g in P])
        while n < budget:
            pick = lambda: P[max(rng.integers(len(P), size=3), key=lambda i: v[i])]; e = np.argsort(-v)[:2]
            C = [mutate(cross(pick(), pick(), rng) if rng.random() < .5 else pick(), rng) for _ in range(min(48, budget - n))]; w = [f(c) for c in C]; P, v = [P[i] for i in e] + C, np.array([*v[e], *w])
    elif how == "annealing":                                                  # one program; worse steps are accepted less and less often
        p = fresh(rng); fp = f(p)
        while n < budget:
            c = mutate(p, rng); v = f(c); t = .05 * .01 ** (n / budget)
            if v >= fp or rng.random() < np.exp((v - fp) / t): p, fp = c, v
    elif how == "random":
        while n < budget: f(fresh(rng))
    elif how == "random, same sizes":                                         # random programs as long as the ones evolution kept
        while n < budget:
            want, tries, g = sizes[rng.integers(len(sizes))], 0, fresh(rng)
            while abs(len(active(g)) - want) > 1 and tries < 300: g = fresh(rng); tries += 1
            f(g)
    return best, top, curve, seen or [len(active(best))]
WAYS = ["evolution", "genetic", "random", "random, same sizes", "annealing"]; NIC = WAYS[:2]

def one_run(a):
    """All five searches and the simple method for one hidden image type and seed. a = (run, X, Y, budget). Runs on one CPU core."""
    import time
    from cells import OTSU, otsu
    r, X, Y, budget = a; sizes, rows, info = None, [], []; tr = r["train"]; Xt, Yt = X[tr], Y[tr]
    def note(method, seg, **more):
        rows.extend(dict(type=r["type"], seed=r["seed"], part=part, image=int(i), method=method, ap50=ap50(seg(X[i]), Y[i])) for part in ("train", "val", "check") for i in r[part]); info.append(dict(type=r["type"], seed=r["seed"], method=method, **more))
    s = max(OTSU, key=lambda h: np.mean([ap50(otsu(x, h), y) for x, y in zip(Xt, Yt)])); note("simple", lambda x: otsu(x, s), program=str(s))
    for w, how in enumerate(WAYS):
        t = time.time(); g, v, curve, seen = search(how, Xt, Yt, budget, np.random.default_rng([3, r["seed"], w, *map(ord, r["type"])]), sizes); sizes = seen if how == "evolution" else sizes
        note(how, lambda x: run(g, x), fitness=v, minutes=(time.time() - t) / 60, steps=len(active(g)), curve=curve, program=text(g))
    return rows, info
