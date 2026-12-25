"""W-Net: U1 finds the prostate on the whole slice; U2 (2.5D) and U3 (3D) redraw it on an enlarged crop.
   python wnet.py train --stage u1|u2|u3 --fold 0|1|2        python wnet.py test --fold 0|1|2
   Instead of --fold: --hide RUNMC (train on the other five hospitals) or --hide none (train on all six).
   With the default settings this file behaves exactly as in J1. New options: mm (J1c), flip (J1d), chains (J4-J6)."""
import argparse, json, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from jdata import CACHE, FOLDS, SITES, load_case, resize, score

CFG = dict(ctx=5, size=256, size3=160, depth3=16, ch=[32, 64, 128, 256, 320, 320], ch3=[32, 64, 128, 256, 320], lr=1e-3,
           it=dict(u1=4000, u2=8000, u3=6000), bs=dict(u1=16, u2=16, u3=2), margin=1.5, out="./j1_out", smoke=False,
           mm=False, flip="x", chains=None)      # mm: read thin slices with a step (F29). flip: "x" = front-back mirror (J1, J1c), "y" = left-right mirror (J1d, F35). chains: file with the training chains of each run
CFG.update(json.loads(os.environ.get("J_CFG", "{}")))
def step_of(sz): return np.maximum(1, (3.5 / np.asarray(sz) + .5).astype(int)) if CFG["mm"] else np.ones_like(np.asarray(sz), dtype=int)   # slices to jump: about 3-4.4 mm
OUT = Path(CFG["out"]); DEV = "cuda" if torch.cuda.is_available() else "cpu"; AMP = DEV == "cuda"

# ---------------------------------------------------------------- network
class Block(nn.Module):
    """Residual block: two convolutions + a shortcut. dim = 2 or 3."""
    def __init__(s, a, b, dim, k, stride=1):
        super().__init__(); C, N = (nn.Conv2d, nn.InstanceNorm2d) if dim == 2 else (nn.Conv3d, nn.InstanceNorm3d)
        pad = tuple(x // 2 for x in k); s.c1, s.n1 = C(a, b, k, stride, pad, bias=False), N(b, affine=True)
        s.c2, s.n2, s.sk = C(b, b, k, 1, pad, bias=False), N(b, affine=True), C(a, b, 1, stride, bias=False)
    def forward(s, x): return F.leaky_relu(s.n2(s.c2(F.leaky_relu(s.n1(s.c1(x)), 0.01))) + s.sk(x), 0.01)

class UNet(nn.Module):
    def __init__(s, inp, ch, dim):
        super().__init__(); s.mode = "bilinear" if dim == 2 else "trilinear"; L = len(ch)
        # 3D: MRI slices are thick, so the first levels work (and shrink) inside the slice only
        k = [(3, 3)] * L if dim == 2 else [(1, 3, 3)] * 2 + [(3, 3, 3)] * (L - 2)
        st = [1] + [2] * (L - 1) if dim == 2 else [1, (1, 2, 2), (1, 2, 2)] + [2] * (L - 3)
        s.enc = nn.ModuleList([Block(inp if i == 0 else ch[i - 1], ch[i], dim, k[i], st[i]) for i in range(L)])
        s.dec = nn.ModuleList([Block(ch[i] + ch[i + 1], ch[i], dim, k[i]) for i in range(L - 1)])
        s.out = (nn.Conv2d if dim == 2 else nn.Conv3d)(ch[0], 1, 1)
    def forward(s, x):
        f = []
        for e in s.enc: x = e(x); f.append(x)
        for i in reversed(range(len(s.dec))): x = s.dec[i](torch.cat([f[i], F.interpolate(x, f[i].shape[2:], mode=s.mode, align_corners=False)], 1))
        return s.out(x)

def make(stage): return UNet(CFG["ctx"] + (stage == "u2"), CFG["ch"], 2) if stage != "u3" else UNet(2, CFG["ch3"], 3)

# ---------------------------------------------------------------- data on the GPU
def box_of(m):
    """(cx, cy, half size) of a mask in grid_sample units; the whole slice if the mask is empty."""
    ys, xs = np.where(m.any(0))
    if len(ys) == 0: return (0.0, 0.0, 1.0 / CFG["margin"])
    H, W = m.shape[1:]; y0, y1, x0, x1 = ys.min() / H, (ys.max() + 1) / H, xs.min() / W, (xs.max() + 1) / W
    return (float(x0 + x1 - 1), float(y0 + y1 - 1), float(max(y1 - y0, x1 - x0)))

class Bank:
    """Every slice of every scan, kept on the GPU (about 1.5-3 GB), so the 4 slow Kaggle CPUs are not needed."""
    def __init__(s, folder=CACHE):
        s.T = pd.read_csv(folder / "index.csv"); Y = np.load(folder / "Y.npy"); s.step = step_of(s.T.sz.values); s.on = Y.any((1, 2)); s.first, s.n = s.T["first"].values, s.T.n.values
        s.X, s.Y = torch.from_numpy(np.load(folder / "X.npy")).to(DEV), torch.from_numpy(Y).to(DEV)
        s.box = [box_of(Y[f:f + n]) for f, n in zip(s.first, s.n)]        # box around the TRUE prostate: used in training only

def theta(c, rng, aug):
    """Affine matrices for crops c = (B, 3), optionally with random zoom, turn, shift and mirror."""
    B = len(c); z = np.exp(rng.uniform(-.25, .25, B)) if aug else np.ones(B); a = rng.uniform(-.35, .35, B) * (rng.random(B) < .5) if aug else np.zeros(B)
    sh = rng.uniform(-.15, .15, (B, 2)) if aug else np.zeros((B, 2)); fl = np.where(rng.random(B) < .5, -1, 1) if aug else np.ones(B)
    fx, fy = (fl, 1) if CFG["flip"] == "x" else (1, fl)                  # the scans are stored sideways: picture up-down = body left-right
    h = c[:, 2] * z; t = np.zeros((B, 2, 3), np.float32)
    t[:, 0, 0], t[:, 0, 1], t[:, 0, 2] = h * np.cos(a) * fx, -h * np.sin(a) * fy, c[:, 0] + sh[:, 0] * h
    t[:, 1, 0], t[:, 1, 1], t[:, 1, 2] = h * np.sin(a) * fx, h * np.cos(a) * fy, c[:, 1] + sh[:, 1] * h
    return torch.from_numpy(t).to(DEV)

def warp(v, th, size, mode="bilinear", pad="border"):
    return F.grid_sample(v.float(), F.affine_grid(th, (len(v), v.shape[1], size, size), align_corners=False), mode=mode, padding_mode=pad, align_corners=False)

def looks(x, rng):
    """Random MRI appearance changes. x = (B, C, H, W); all slices of one sample get the same change."""
    B, D = len(x), x.device
    r = lambda lo, hi, p: torch.tensor(np.where(rng.random(B) < p, rng.uniform(lo, hi, B), 0), dtype=torch.float32, device=D)[:, None, None, None]
    lo, hi = x.amin((1, 2, 3), keepdim=True), x.amax((1, 2, 3), keepdim=True)
    x = ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1) ** torch.exp(r(-.5, .5, .5)) * (hi - lo) + lo                            # contrast curve
    x = x + r(0, .5, .4) * F.interpolate(torch.randn(B, 1, 4, 4, device=D), x.shape[2:], mode="bicubic", align_corners=False)  # bias field
    low = F.interpolate(F.avg_pool2d(x, int(rng.choice([2, 4]))), x.shape[2:], mode="bilinear", align_corners=False)
    w = r(.3, 1, .25); x = (1 - w) * x + w * low                                                                            # blur
    x = x * torch.exp(r(-.3, .3, .5)) + r(-.3, .3, .5)                                                                      # brightness
    return x + r(0, .2, .3) * torch.randn_like(x)                                                                           # noise

def damaged(bank, idx, first, n, th, size, rng):
    """A rough mask made from the TRUE one: taken up to 2 slices away, moved, resized, or removed (20 %)."""
    B = len(idx); near = np.clip(idx + rng.integers(-2, 3, B)[:, None], first[:, None], (first + n - 1)[:, None]); f32 = lambda v: torch.tensor(v, dtype=torch.float32, device=DEV)
    half = th[:, :, :2].abs().amax((1, 2)); t = th.clone(); t[:, :, :2] *= f32(np.exp(rng.uniform(-.25, .25, B)))[:, None, None]
    t[:, :, 2] += f32(rng.uniform(-.12, .12, (B, 2))) * half[:, None]
    return (warp(bank.Y[torch.as_tensor(near, device=DEV)], t, size, pad="zeros") > .5).float() * f32(rng.random(B) > .2)[:, None, None, None]

def change(raw, x, chains, rng):
    """Half of the samples get an MRI chain instead of the normal changes. chains = a list, or "random" = a new random chain every time."""
    from shifts import apply_chain, random_chain
    for b in np.where(rng.random(len(x)) < .5)[0]: x[b] = apply_chain(raw[b], random_chain(rng) if chains == "random" else chains[rng.integers(len(chains))])
    return x

def train_batch(bank, by_site, stage, rng, chains=None, rough=True, size=None):
    """Pick a hospital, then a scan, then a slice (half of the time one with prostate): every hospital counts the same."""
    B = CFG["bs"][stage]; k = np.array([rng.choice(by_site[rng.integers(len(by_site))]) for _ in range(B)]); first, n = bank.first[k], bank.n[k]
    c = np.array([bank.box[i] for i in k]); c[:, 2] *= CFG["margin"]
    if stage == "u1": c = np.tile([0., 0., 1.], (B, 1))
    t = []
    for f, m in zip(first, n):
        on = np.where(bank.on[f:f + m])[0]; t.append(f + (rng.choice(on) if len(on) and rng.random() < .5 else rng.integers(m)))
    W = CFG["depth3"] if stage == "u3" else CFG["ctx"]; mid = W // 2; off = np.arange(W) - mid
    if rng.random() < .5: off = -off                                      # sometimes read the scan upside down
    idx = np.clip(np.array(t)[:, None] + off * bank.step[k][:, None], first[:, None], (first + n - 1)[:, None]); size = size or (CFG["size3"] if stage == "u3" else CFG["size"])
    th = theta(c, rng, True); I = torch.as_tensor(idx, device=DEV); raw = warp(bank.X[I], th, size); x = looks(raw, rng)
    if chains: x = change(raw, x, chains, rng)
    hint = lambda i: damaged(bank, i, first, n, th, size, rng) if rough else torch.zeros(B, i.shape[1], size, size, device=DEV)
    if stage == "u3":
        return torch.stack([x, hint(idx)], 1), warp(bank.Y[I], th, size, "nearest", "zeros")[:, None]
    y = warp(bank.Y[I[:, mid]][:, None], th, size, "nearest", "zeros")
    return (torch.cat([x, hint(idx[:, mid:mid + 1])], 1) if stage == "u2" else x), y

def loss_fn(z, y):
    """Dice + cross-entropy that counts pixels near the prostate's edge three times (the boundary improvement)."""
    z = z.float(); d3 = z.dim() == 5; k, p, pool = ((1, 7, 7), (0, 3, 3), F.max_pool3d) if d3 else (7, 3, F.max_pool2d)
    edge = pool(y, k, 1, p) + pool(-y, k, 1, p); w = 1 + 2 * edge; bce = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * w).sum() / w.sum()
    q = torch.sigmoid(z); return bce + 1 - (2 * (q * y).sum() + 1) / (q.sum() + y.sum() + 1)

def train(stage, path, sites, seed, steps=None, lr=None, init=None, chains=None, rough=True, size=None):
    """Train one network on the scans of `sites` and save the averaged weights. init = weights to start from (fine-tuning)."""
    path = Path(path); name = path.stem
    if path.exists(): print(path.name, "already trained"); return
    seed = list(seed); rng = np.random.default_rng(seed); torch.manual_seed(10 * seed[0] + seed[1]); lr = lr or CFG["lr"]
    bank = Bank(); by_site = [np.where(bank.T.site == s)[0] for s in SITES if s in sites]                 # hidden hospitals never enter
    net, avg, N = make(stage).to(DEV), make(stage).to(DEV), steps or CFG["it"][stage]
    if init: net.load_state_dict(torch.load(init, map_location=DEV))
    avg.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=N, pct_start=.1)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP); parts = dict(net=net, avg=avg, opt=opt, sch=sch, scaler=scaler); run, log, start, every = 0.0, [], 0, max(1, min(500, N // 5))
    ck = path.with_suffix(".ckpt")                                   # half-finished run of an earlier session
    if ck.exists():
        s = torch.load(ck, map_location=DEV, weights_only=False); start = s["it"]; rng = np.random.default_rng([*seed, start])
        for a, o in parts.items(): o.load_state_dict(s[a])
    t0 = time.time()
    for it in range(start, N):
        x, y = train_batch(bank, by_site, stage, rng, chains, rough, size)
        with torch.autocast("cuda", torch.float16, enabled=AMP): z = net(x)
        L = loss_fn(z, y); opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step(); run += L.item()
        with torch.no_grad():                                            # running average of the weights: the model we keep
            for a, b in zip(avg.parameters(), net.parameters()): a.lerp_(b, 1 - min(.999, (it + 1) / (it + 10)))
        if (it + 1) % every == 0:
            sec = (time.time() - t0) / (it + 1 - start); log.append(dict(it=it + 1, loss=run / every, sec_per_it=sec)); run = 0.0
            print(f"{name} | {it + 1}/{N} | loss {log[-1]['loss']:.3f} | {sec:.3f} s/it | {sec * (N - it - 1) / 60:.0f} min left", flush=True)
        if (it + 1) % 2000 == 0 and it + 1 < N: torch.save({**{a: o.state_dict() for a, o in parts.items()}, "it": it + 1}, ck)
    torch.save(avg.state_dict(), path); pd.DataFrame(log).to_csv(path.with_name(f"log_{name}.csv"), index=False); ck.unlink(missing_ok=True)

# ---------------------------------------------------------------- prediction (no label is used)
def biggest(m):
    from scipy.ndimage import label
    l, k = label(m); return m if k < 2 else l == 1 + np.bincount(l.ravel())[1:].argmax()

def decode(q):
    """Exact best mask of 2*sum(q in M) / (|M| + sum q): keep pixels with q > lam/2, repeat until lam stops changing."""
    q = q.astype(np.float64); lam, G = 1.0, q.sum()
    for _ in range(50):
        m = q > lam / 2; new = 2 * q[m].sum() / max(m.sum() + G, 1e-6)
        if abs(new - lam) < 1e-6: break
        lam = new
    return biggest(m)

def flip_avg(net, x):
    f = lambda v: torch.sigmoid(net(v).float()); d = -1 if CFG["flip"] == "x" else -2
    with torch.autocast("cuda", torch.float16, enabled=AMP): return (f(x) + f(x.flip(d)).flip(d)) / 2

def back(p, th, size):
    """Put a crop back into the full slice (0 outside the crop)."""
    inv = torch.zeros_like(th); s = th[:, 0, 0]; inv[:, 0, 0] = inv[:, 1, 1] = 1 / s; inv[:, :, 2] = -th[:, :, 2] / s[:, None]
    return warp(p, inv, size, pad="zeros")

@torch.no_grad()
def predict(bank, nets, k):
    """-> probability volumes (slices, side, side) of U1, U2, U3 and W = the average of U2 and U3."""
    f, n, side = bank.first[k], bank.n[k], bank.X.shape[-1]; off = np.arange(CFG["ctx"]) - CFG["ctx"] // 2
    st = int(bank.step[k])
    x = bank.X[torch.as_tensor(np.clip(np.arange(f, f + n)[:, None] + off * st, f, f + n - 1), device=DEV)]
    run = lambda net, v: torch.cat([flip_avg(net, b) for b in v.split(16)])
    full = theta(np.tile([0., 0., 1.], (n, 1)), None, False); p1 = back(run(nets["u1"], warp(x, full, CFG["size"])), full, side)[:, 0]
    m = biggest(p1.cpu().numpy() > .5); c = np.tile(box_of(m), (n, 1)); c[:, 2] *= CFG["margin"]; th = theta(c, None, False)      # crop around U1's mask
    rough = lambda size: (warp(torch.from_numpy(m.astype(np.float32)).to(DEV)[:, None], th, size, pad="zeros") > .5).float()
    p2 = back(run(nets["u2"], torch.cat([warp(x, th, CFG["size"]), rough(CFG["size"])], 1)), th, side)[:, 0]
    S, D = CFG["size3"], CFG["depth3"]; v = torch.stack([warp(bank.X[f:f + n][:, None], th, S)[:, 0], rough(S)[:, 0]]); acc, cnt = torch.zeros(n, S, S, device=DEV), torch.zeros(n, 1, 1, device=DEV)
    for ph in range(st):                                                  # thin slices: st interleaved passes, so every slice is predicted
        z_all = np.arange(ph, n, st); m = len(z_all)
        for a in sorted({*range(0, max(m - D, 0) + 1, D // 2), max(m - D, 0)}):                       # overlapping windows along the scan
            z = z_all[np.clip(np.arange(a, a + D), 0, m - 1)] if m else []
            if not m: continue
            q = flip_avg(nets["u3"], v[:, z][None])[0, 0]
            for j, t in enumerate(z): acc[t] += q[j]; cnt[t] += 1
    p3 = back((acc / cnt)[:, None], th, side)[:, 0]
    return {a: b.cpu().numpy() for a, b in dict(U1=p1, U2=p2, U3=p3, W=(p2 + p3) / 2).items()}

def load_nets(paths):
    nets = {}
    for u, p in paths.items(): nets[u] = make(u).to(DEV).eval(); nets[u].load_state_dict(torch.load(p, map_location=DEV))
    return nets

def test(sites, nets, csv, tag, main_only=False, folder=CACHE):
    """Predict every scan of `sites`, score it at its own resolution, and save one row per scan and method."""
    bank = Bank(folder); rows = []; (OUT / "prob").mkdir(exist_ok=True); ks = np.where(bank.T.site.isin(sites))[0]
    for k in ks[:2] if CFG["smoke"] else ks:
        r = bank.T.iloc[k]; P = predict(bank, nets, k); _, gt, sp, _ = load_case(r); masks = {"W + decoder (main)": decode(P["W"])}
        if not main_only:
            np.savez_compressed(OUT / "prob" / f"{r.site}_{r.case}.npz", q=(np.stack([P["U1"], P["U2"], P["U3"]]) * 255).round().astype(np.uint8))
            masks.update({"W, threshold 0.5": biggest(P["W"] > .5), **{u + " + decoder": decode(P[u]) for u in ("U1", "U2", "U3")}})
        new = [dict(run=tag, site=r.site, case=r.case, method=a, **score(resize(m, gt.shape[1:], 1) > .5, gt, sp)) for a, m in masks.items()]; rows += new
        if r.site in SITES: print(f"{tag} {r.site} {r.case}: P1 {new[0]['P1']:.3f}  P2 {new[0]['P2']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(csv, index=False)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("do"); a.add_argument("--stage"); a.add_argument("--fold", type=int); a.add_argument("--hide"); a = a.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    hidden = list(FOLDS[a.fold]) if a.fold is not None else [s for s in SITES if s == a.hide]
    tag = f"f{a.fold}" if a.fold is not None else ("final" if a.hide == "none" else a.hide); assert hidden or tag == "final", a.hide
    if a.do == "train":
        ch = json.loads(Path(CFG["chains"]).read_text())[tag] if CFG["chains"] else None
        seed = a.fold if a.fold is not None else 10 + (SITES + ["none"]).index(a.hide)
        train(a.stage, OUT / f"{a.stage}_{tag}.pt", [s for s in SITES if s not in hidden], [seed, ["u1", "u2", "u3"].index(a.stage)], chains=ch)
    else: test(hidden, load_nets({u: OUT / f"{u}_{tag}.pt" for u in ("u1", "u2", "u3")}), OUT / f"scores_{tag}.csv", tag)
