"""The small U-Net for cells. N2 uses it as the learning rival (10 images); N3 shrinks it.
   python cellnet.py few RUN          train on the 10 images of one N2 run
   python cellnet.py shrink RUN       N3: one full network, every way of removing channels, short fine-tuning"""
import json, os, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from cells import ap50, load, plan, split
C = dict(out="./n_out", few=2000, full=4000, tune=600, tests=2000, seeds=3, smoke=False, share=.25); C.update(json.loads(os.environ.get("N_CFG", "{}")))
DEV = "cuda" if torch.cuda.is_available() else "cpu"; AMP = DEV == "cuda"; CH = [32, 64, 128, 256]

class Block(nn.Module):
    """Two convolutions. gate = one 0/1 number per channel (all 1 = the full network)."""
    def __init__(s, a, b):
        super().__init__(); s.c1, s.c2 = nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.Conv2d(b, b, 3, 1, 1, bias=False); s.n1, s.n2 = nn.InstanceNorm2d(b, affine=True), nn.InstanceNorm2d(b, affine=True)
    def forward(s, x, g): return F.relu(s.n2(s.c2(F.relu(s.n1(s.c1(x))) * g[0]))) * g[1]
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = nn.ModuleList([Block(3 if i == 0 else CH[i - 1], CH[i]) for i in range(4)]); s.dec = nn.ModuleList([Block(CH[i] + CH[i + 1], CH[i]) for i in (0, 1, 2)]); s.out = nn.Conv2d(CH[0], 2, 1)
    def forward(s, x, g):
        f = []
        for i, e in enumerate(s.enc): x = e(F.max_pool2d(x, 2) if i else x, g[2 * i:2 * i + 2]); f.append(x)
        for i in (2, 1, 0): x = s.dec[i](torch.cat([f[i], F.interpolate(x, scale_factor=2.0)], 1), g[8 + 2 * i:10 + 2 * i])
        return s.out(x)
WIDTH = [c for c in CH for _ in (0, 1)] + [CH[i] for i in (0, 1, 2) for _ in (0, 1)]; EDGE = np.cumsum([0, *WIDTH]); NBIT = int(EDGE[-1]); GROUP = np.repeat(np.arange(14), WIDTH)
def gates(b): b = torch.as_tensor(np.asarray(b, np.float32), device=DEV); return [b[EDGE[i]:EDGE[i + 1]][None, :, None, None] for i in range(14)]
def macs(b):
    """Multiplications of the network that is left, relative units."""
    k = np.bincount(GROUP, b, 14); t = 0.
    for i in range(4): t += .25 ** i * k[2 * i] * ((3 if i == 0 else k[2 * i - 1]) + k[2 * i + 1])
    for i in range(3): up = k[7] if i == 2 else k[8 + 2 * i + 3]; t += .25 ** i * k[8 + 2 * i] * (k[2 * i + 1] + up + k[9 + 2 * i])
    return float(t)
FULL = macs(np.ones(NBIT))

def target(y):
    """Two pictures to learn: cell pixels, and cell centres (the middle of every cell, which separates touching cells)."""
    c = np.zeros(y.shape, np.uint8)
    for i in range(1, y.max() + 1): m = (y == i).astype(np.uint8); d = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 3)[1:-1, 1:-1]; c |= (d > .4 * d.max()).astype(np.uint8)
    return np.stack([y > 0, c]).astype(np.float32)
def tens(X): return torch.from_numpy(X).float().to(DEV) / 127.5 - 1

def fit(net, X, Y, steps, seed, bits=None, lr=1e-3, log=""):
    """Train with random turns, mirrors, zoom, contrast and noise."""
    rng = np.random.default_rng(seed); torch.manual_seed(int(np.sum(seed))); g = gates(np.ones(NBIT) if bits is None else bits); x, y = tens(X), torch.from_numpy(np.stack([target(v) for v in Y])).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1); sc = torch.amp.GradScaler("cuda", enabled=AMP); net.train(); t0 = time.time()
    for it in range(steps):
        i = torch.as_tensor(rng.integers(len(x), size=8), device=DEV); a, b = x[i], y[i]; r = int(rng.integers(4)); a, b = torch.rot90(a, r, (2, 3)), torch.rot90(b, r, (2, 3))
        if rng.random() < .5: a, b = a.flip(3), b.flip(3)
        z = float(np.exp(rng.uniform(-.4, .4))); th = torch.tensor([[[z, 0, 0], [0, z, 0]]], device=DEV, dtype=torch.float32).repeat(8, 1, 1); grid = F.affine_grid(th, a.shape, align_corners=False); a, b = F.grid_sample(a, grid, padding_mode="reflection", align_corners=False), F.grid_sample(b, grid, mode="nearest", padding_mode="reflection", align_corners=False)
        p = torch.exp(torch.as_tensor(rng.uniform(-.5, .5, (8, 1, 1, 1)), device=DEV, dtype=torch.float32)); a = ((a + 1) / 2).clamp(0, 1) ** p * 2 - 1 + .1 * float(rng.random()) * torch.randn_like(a)
        with torch.autocast("cuda", torch.float16, enabled=AMP): q = net(a, g)
        q = q.float(); s = torch.sigmoid(q); L = F.binary_cross_entropy_with_logits(q, b) + 1 - ((2 * (s * b).sum((0, 2, 3)) + 1) / (s.sum((0, 2, 3)) + b.sum((0, 2, 3)) + 1)).mean()
        opt.zero_grad(set_to_none=True); sc.scale(L).backward(); sc.step(opt); sc.update(); sch.step()
    if log: print(f"{log}: loss {L.item():.3f}, {time.time() - t0:.0f} s", flush=True)
    return net.eval()
@torch.no_grad()
def maps(net, x, bits):
    with torch.autocast("cuda", torch.float16, enabled=AMP): return torch.cat([torch.sigmoid(net(v, gates(bits)).float()) for v in x.split(16)])
def cells_of(net, X, bits=None):
    q = (maps(net, tens(X), np.ones(NBIT) if bits is None else bits) * 255).byte().cpu().numpy(); return [split(a, b) for a, b in q]

# ---------------------------------------------------------------- N3: which channels go?
def repair(b, rng, share, order=None):
    """Remove channels until the network costs `share` of the full one (at least 2 stay per layer), and use the budget fully. order = remove in this order instead of by chance."""
    b, goal = b.copy().astype(bool), share * FULL
    if order is not None:
        lo, hi = 0, NBIT                                                      # smallest number of removals that fits
        def cut(n): c = np.ones(NBIT, bool); c[order[:n]] = False; [c.__setitem__(order[::-1][GROUP[order[::-1]] == g][:2], True) for g in range(14)]; return c
        while lo < hi: mid = (lo + hi) // 2; lo, hi = (lo, mid) if macs(cut(mid)) <= goal else (mid + 1, hi)
        return cut(lo)
    for _ in range(3000):
        m = macs(b)
        if m <= goal: break
        on = np.where(b & (np.bincount(GROUP, b, 14)[GROUP] > 2))[0]; b[rng.choice(on, min(len(on), 24 if m > 1.2 * goal else 2), replace=False)] = False
        [b.__setitem__(rng.choice(np.where((GROUP == g) & ~b)[0]), True) for g in range(14) for _ in range(max(2 - int(b[GROUP == g].sum()), 0))]
    for i in rng.permutation(np.where(~b)[0]):
        b[i] = True
        if macs(b) > goal: b[i] = False; break
    return b

def ways(net, X, Y, tests, share, rng):
    """Every way gives one set of channels. Only `value` looks at the labels (of training types); each search calls it `tests` times."""
    x, y = tens(X), torch.from_numpy(np.stack([target(v) for v in Y])).to(DEV); calls = [0]
    def value(b): calls[0] += 1; q = maps(net, x, b); return float(((2 * (q * y).sum((2, 3)) + 1) / (q.sum((2, 3)) + y.sum((2, 3)) + 1)).mean())
    size = np.concatenate([m.weight.detach().abs().mean((1, 2, 3)).cpu().numpy() for bl in [*net.enc, *net.dec] for m in (bl.c1, bl.c2)]); scale = np.array([size[GROUP == g].mean() for g in range(14)])[GROUP]; w = size / scale          # weight size, compared inside its layer
    g = [t.clone().requires_grad_(True) for t in gates(np.ones(NBIT))]; q = net(x[:16], g); s = torch.sigmoid(q); (F.binary_cross_entropy_with_logits(q, y[:16]) + 1 - (2 * (s * y[:16]).sum() + 1) / (s.sum() + y[:16].sum() + 1)).backward(); tay = np.concatenate([t.grad.abs().flatten().cpu().numpy() for t in g]); net.zero_grad()          # first-order effect of removing a channel
    tay = tay / np.maximum(np.array([np.linalg.norm(tay[GROUP == k]) for k in range(14)])[GROUP], 1e-12); one = np.ones(NBIT, bool); chance = lambda: repair(rng.random(NBIT) < rng.uniform(.3, .8, 14)[GROUP], rng, share)
    guided = lambda tau=1.: repair(one, rng, share, np.argsort(np.log(tau * w ** 2) + rng.gumbel(size=NBIT)))                       # random, but large weights are kept more often
    out = {"one random": chance(), "small weights go": repair(one, rng, share, np.argsort(w)), "small effect goes": repair(one, rng, share, np.argsort(tay))}
    def keep(make):
        b, v = None, -1.
        for _ in range(tests):
            c = make(); u = value(c); b, v = (c, u) if u > v else (b, v)
        return b
    out["random search"], out["random search, weights"] = keep(chance), keep(guided)
    start = lambda: guided() if rng.random() < .5 else chance()              # genetic and annealing may use the weights too, so all are equally informed
    P = [start() for _ in range(min(40, tests))]; v = np.array([value(b) for b in P])
    for _ in range(tests - len(P)):
        a, b = (P[max(rng.integers(len(P), size=3), key=lambda i: v[i])] for _ in range(2)); c = np.where(rng.random(NBIT) < .5, a, b); c = repair(c ^ (rng.random(NBIT) < 4 / NBIT), rng, share); u = value(c); j = int(v.argmin())
        if u > v[j]: P[j], v[j] = c, u
    out["genetic"] = P[int(v.argmax())]
    tau, best, top = np.ones(NBIT), None, -1.
    for _ in range(max(tests // 20, 1)):
        S = [guided(tau) for _ in range(20)]; u = [value(b) for b in S]; j = int(np.argmax(u)); best, top = (S[j], u[j]) if u[j] > top else (best, top); tau = np.clip(.9 * tau + .5 * best, .1, 5)
    out["ants"] = best
    p = start(); fp = value(p); best, top = p, fp
    for i in range(tests - 1):
        c = repair(p ^ (rng.random(NBIT) < 8 / NBIT), rng, share); u = value(c); t = .02 * .01 ** (i / tests)
        if u >= fp or rng.random() < np.exp((u - fp) / t): p, fp = c, u
        if u > top: best, top = c, u
    out["annealing"] = best; return out, value
NIC3 = ["genetic", "ants"]; RIVAL3 = ["one random", "small weights go", "small effect goes", "random search", "random search, weights", "annealing"]

if __name__ == "__main__":
    do, k = sys.argv[1], int(sys.argv[2]); out = Path(C["out"]); X, Y, T = load(); types, runs = plan(T, C["seeds"]); r = runs[k]; rows = []; f = out / f"{do}_{k}.csv"
    def note(method, net, bits=None, **more): rows.extend(dict(type=r["type"], seed=r["seed"], part=p, image=int(i), method=method, ap50=ap50(s, Y[i]), **more) for p in ("val", "check") for i, s in zip(r[p], cells_of(net, X[r[p]], bits)))
    torch.manual_seed(k); net = Net().to(DEV)
    if do == "few": note("small U-Net", fit(net, X[r["train"]], Y[r["train"]], C["few"], [5, k], log="10 images"))
    else:
        rest = np.where((T.type != r["type"]) & ~T.index.isin(r["val"]))[0]; rng = np.random.default_rng([6, k]); pick = rng.permutation(rest)[:16 if C["smoke"] else 400]; fit(net, X[pick], Y[pick], C["full"], [7, k], log=f"full network, {len(pick)} images"); note("full network", net, stage="full", cost=1.)
        look = pick[:24]; t = time.time(); W, value = ways(net, X[look], Y[look], C["tests"], C["share"], rng); print(f"searches: {(time.time() - t) / 60:.1f} min", flush=True); old = {a: v.clone() for a, v in net.state_dict().items()}
        for m, b in W.items():
            net.load_state_dict(old); net.eval(); note(m, net, b, stage="before", cost=macs(b) / FULL, value=value(b)); fit(net, X[pick], Y[pick], C["tune"], [8, k], b, 3e-4); note(m, net, b, stage="after", cost=macs(b) / FULL); print(m, "done", flush=True)
    pd.DataFrame(rows).to_csv(f, index=False)
