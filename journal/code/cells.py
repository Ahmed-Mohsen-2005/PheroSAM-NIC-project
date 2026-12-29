"""Cell images for N1, N2 and N3: data (BBBC038 stage 1, CC0), the AP50 measure, and the last step that turns two pictures into separate cells."""
import hashlib, os, urllib.request, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd
cv2.setNumThreads(1)
URL = "https://data.broadinstitute.org/bbbc/BBBC038/stage1_train.zip"; SIDE = 256
IN = Path("/kaggle/input") if os.path.exists("/kaggle/input") else Path("./input")
WORK = Path("/kaggle/temp") if os.path.exists("/kaggle") else Path("./cells_cache")

def look_of(rgb):
    """Image type, from the picture only: colour (stained tissue), dark (fluorescence) or bright (brightfield)."""
    a = rgb.astype(int); return "colour" if np.abs(a - a.mean(2, keepdims=True)).mean() > 4 else "dark" if np.median(a) < 128 else "bright"

def stretch(v):
    lo, hi = np.percentile(v, [0.5, 99.5]); return (np.clip((v.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)

def three(rgb):
    """The 3 pictures every method sees: grey, inverted grey, and colour strength. Contrast is stretched per image."""
    g = stretch(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)); s = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    return np.stack([g, 255 - g, stretch(s) if s.max() > 0 else np.zeros_like(g)])

def crop(rgb, lab):
    """The middle 256 x 256 pixels (smaller images get a black border)."""
    h, w = lab.shape; y, x = max((h - SIDE) // 2, 0), max((w - SIDE) // 2, 0); rgb, lab = rgb[y:y + SIDE, x:x + SIDE], lab[y:y + SIDE, x:x + SIDE]
    p = (0, SIDE - lab.shape[0], 0, SIDE - lab.shape[1]); return cv2.copyMakeBorder(rgb, *p, cv2.BORDER_REFLECT), cv2.copyMakeBorder(lab, *p, cv2.BORDER_CONSTANT, value=0)

def tidy(lab, least=15):
    """Number the objects 1..n and drop pieces smaller than `least` pixels."""
    n = np.bincount(lab.ravel()); keep = n >= least; keep[0] = False; return (np.cumsum(keep) * keep)[lab].astype(np.int32)

def load():
    """-> X (images, 3, 256, 256), Y (cell numbers), T (table with the image type). Every image is read once."""
    WORK.mkdir(parents=True, exist_ok=True); f = WORK / "cells.npz"
    if not f.exists():
        z = next(iter(IN.rglob("stage1_train.zip")), None) if IN.exists() else None; root = next((p for p in IN.rglob("stage1_train") if p.is_dir()), None) if IN.exists() else None
        if root is None:
            root = WORK / "stage1_train"
            if z is None: z = WORK / "stage1_train.zip"; print("downloading", URL); urllib.request.urlretrieve(URL, z)
            with zipfile.ZipFile(z) as q: q.extractall(root)
        X, Y, rows, seen = [], [], [], set()
        for d in sorted(p.parent for p in root.rglob("images") if p.is_dir()):
            rgb = cv2.cvtColor(cv2.imread(str(next((d / "images").glob("*.png")))), cv2.COLOR_BGR2RGB); key = hashlib.md5(rgb.tobytes()).hexdigest()
            if key in seen: continue                                          # the same picture twice
            seen.add(key); lab = np.zeros(rgb.shape[:2], np.int32)
            for i, m in enumerate(sorted((d / "masks").glob("*.png"))): lab[cv2.imread(str(m), 0) > 127] = i + 1
            look, size = look_of(rgb), f"{lab.shape[0]}x{lab.shape[1]}"; rgb, lab = crop(rgb, lab); lab = tidy(lab)
            if lab.max() == 0: continue
            X.append(three(rgb)); Y.append(lab); rows.append(dict(name=d.name, look=look, size=size, type=f"{look} {size}", cells=int(lab.max())))
        T = pd.DataFrame(rows); T.to_csv(WORK / "cells.csv", index=False); np.savez_compressed(f, X=np.stack(X), Y=np.stack(Y))
    D = np.load(f); return D["X"], D["Y"], pd.read_csv(WORK / "cells.csv")

def plan(T, seeds, most=6, least=12, check=40):
    """One run = one hidden image type + one seed: 10 training images and 20 to choose between methods (other types), and up to 40 check images (hidden type)."""
    n = T.type.value_counts(); types = [t for t in n.index if n[t] >= least][:most]; runs = []
    for k, t in enumerate(types):
        chk = np.random.default_rng([1, k]).permutation(np.where(T.type == t)[0])[:check]                       # the same check images for every seed and method
        for s in range(seeds):
            rng = np.random.default_rng([2, k, s]); pools = [list(rng.permutation(np.where(T.type == o)[0])) for o in n.index if o != t]; pick = []
            while len(pick) < 30:                                             # one image of every other type in turn, so no type dominates
                for p in rng.permutation(len(pools)):
                    if pools[p] and len(pick) < 30: pick.append(pools[p].pop())
            pick = list(rng.permutation(pick)); runs.append(dict(type=t, seed=s, train=pick[:10], val=pick[10:], check=list(chk)))
    return types, runs

def ap50(p, g):
    """Correct cells / (correct + missed + false). A cell is correct if it overlaps a true cell by more than 50 % (IoU)."""
    n, m = int(p.max()), int(g.max())
    if n == 0 or m == 0: return float(n == m)
    J = np.bincount((g.astype(np.int64) * (n + 1) + p).ravel(), minlength=(m + 1) * (n + 1)).reshape(m + 1, n + 1); U = J.sum(1)[1:, None] + J.sum(0)[None, 1:] - J[1:, 1:]
    tp = int((J[1:, 1:] / np.maximum(U, 1) > .5).sum()); return tp / (n + m - tp)

def split(mask, mark):
    """The same last step for every method: grow the markers inside the mask (watershed) -> numbered cells."""
    m = mask > 127
    if not m.any() or m.mean() > .97: return np.zeros(m.shape, np.int32)
    n, k = cv2.connectedComponents((m & (mark > 127)).astype(np.uint8))
    if n == 1: n, k = cv2.connectedComponents(m.astype(np.uint8)); return tidy(k) if n < 1500 else np.zeros(m.shape, np.int32)
    if n > 1500: return np.zeros(m.shape, np.int32)                           # only noise
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3); hill = cv2.cvtColor((255 - 255 * d / d.max()).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    s = (k + 1).astype(np.int32); s[m & (k == 0)] = 0; cv2.watershed(hill, s); return tidy(np.maximum(s - 1, 0))

def otsu(x, how):
    """The simple method: blur, Otsu threshold, then markers where the distance to the border is large. how = (picture, blur, share)."""
    c, b, t = how; v = cv2.GaussianBlur(x[c], (0, 0), b) if b else x[c]; m = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]; d = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    top = cv2.dilate(d, np.ones((21, 21), np.uint8)); return split(m, ((d > t * top) & (d > 1)).astype(np.uint8) * 255)
OTSU = [(c, b, t) for c in (0, 1, 2) for b in (0, 1, 2, 3) for t in (.5, .7, .85)]                               # 36 settings, chosen on the 10 training images

def interval(D, level=97.5, n=4000):
    """D = {type: array (seeds, images)} of paired differences. Mean over types, with an interval that redraws both seeds and images."""
    rng = np.random.default_rng(0); draw = np.mean([[d[rng.integers(len(d), size=len(d))][:, rng.integers(d.shape[1], size=d.shape[1])].mean() for _ in range(n)] for d in D.values()], 0)
    e = (100 - level) / 2; return float(np.mean([d.mean() for d in D.values()])), *map(float, np.percentile(draw, [e, 100 - e]))

def diff(R, a, b, level=97.5):
    """R = table (type, seed, image, method, ap50). -> mean of a - b, its interval, and on how many types a is better."""
    D = {t: (g[g.method == a].pivot(index="seed", columns="image", values="ap50") - g[g.method == b].pivot(index="seed", columns="image", values="ap50")).values for t, g in R.groupby("type")}
    m, lo, hi = interval(D, level); return dict(diff=m, lo=lo, hi=hi, types=sum(d.mean() > 0 for d in D.values()), of=len(D))
def say(c): return f"{c['diff']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}], better on {c['types']} of {c['of']} image types"

def test_cells():
    g = np.zeros((40, 40), np.int32); g[5:15, 5:15] = 1; g[20:30, 20:30] = 2; p = g.copy(); assert ap50(p, g) == 1
    p[p == 2] = 0; assert ap50(p, g) == .5; p[30:38, 2:10] = 2; assert abs(ap50(p, g) - 1 / 3) < 1e-9
    m = np.zeros((60, 60), np.uint8); cv2.circle(m, (20, 30), 11, 255, -1); cv2.circle(m, (38, 30), 11, 255, -1); k = np.zeros_like(m); k[28:33, 18:23] = k[28:33, 36:41] = 255
    assert split(m, k).max() == 2 and split(m, m).max() == 1; print("Cell tests passed")
