"""Ten MRI changes, each at 3 strengths. A chain = 1 to 5 different changes applied in order. Step number = 3 * change + strength (0-29)."""
import numpy as np, torch, torch.nn.functional as F

NAMES = ["bias field", "contrast curve", "noise", "blur", "thicker slices", "low resolution", "ghosting", "frequency style", "bright coil", "cut field of view"]
STEPS, MAX_LEN = 30, 5
def text(chain): return " > ".join(f"{NAMES[s // 3]} {s % 3 + 1}" for s in chain)

def clean(steps):
    """Keep at most 5 steps and use every change only once."""
    out = []
    for s in steps:
        if 0 <= s < STEPS and s // 3 not in [o // 3 for o in out] and len(out) < MAX_LEN: out.append(int(s))
    return out

def random_chain(rng):
    kinds = rng.permutation(len(NAMES))[:rng.integers(1, MAX_LEN + 1)]; return [int(3 * k + rng.integers(3)) for k in kinds]

def apply_chain(x, chain, gen=None):
    """x = (slices, H, W) of one scan or crop. gen fixes the random parts, so different chains can be compared fairly."""
    x = x.float(); mean, std = x.mean(), x.std() + 1e-6; d, (C, H, W) = x.device, x.shape
    rand = lambda *s: torch.rand(*s, device=d, generator=gen); randn = lambda *s: torch.randn(*s, device=d, generator=gen)
    up = lambda v: F.interpolate(v, (H, W), mode="bicubic", align_corners=False)
    for s in chain:
        k, a = s // 3, s % 3; lo = x.amin(); rng_ = x.amax() - lo + 1e-6
        if k == 0: x = (x - lo) * torch.exp([.2, .4, .7][a] * up(randn(1, 1, 4, 4))[0]) + lo
        elif k == 1: x = ((x - lo) / rng_).clamp(0, 1) ** float(torch.exp((rand(1) < .5).float().mul(2).sub(1) * [.25, .5, .9][a])) * rng_ + lo
        elif k == 2: x = x + [.1, .25, .5][a] * randn(C, H, W)
        elif k == 3:
            t = torch.arange(-6, 7, device=d).float(); g = torch.exp(-t ** 2 / (2 * [.7, 1.3, 2.2][a] ** 2)); g = g / g.sum()
            x = F.conv2d(F.pad(x[:, None], (6, 6, 6, 6), mode="replicate"), g[None, None, None]); x = F.conv2d(x, g[None, None, :, None])[:, 0]
        elif k == 4 and C > 1: w = [.3, .6, 1.][a]; e = torch.cat([x[:1], x, x[-1:]]); x = (1 - w) * x + w * (e[:-2] + e[1:-1] + e[2:]) / 3
        elif k == 5: f = [1.5, 2, 3][a]; x = F.interpolate(F.interpolate(x[None], (int(H / f), int(W / f)), mode="area"), (H, W), mode="bilinear", align_corners=False)[0]
        elif k == 6: x = x + [.1, .2, .35][a] * (torch.roll(x, int(H * (.15 + .3 * float(rand(1)))), 1) - lo)
        elif k == 7:
            q = torch.fft.fft2(x); r = torch.sqrt(torch.fft.fftfreq(H, device=d)[:, None] ** 2 + torch.fft.fftfreq(W, device=d)[None] ** 2)
            ring = (r * 40).long().clamp(max=5); gain = torch.exp([.15, .3, .5][a] * randn(6)); gain[0] = 1; x = torch.fft.ifft2(q * gain[ring]).real
        elif k == 8:
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=d), torch.linspace(-1, 1, W, device=d), indexing="ij"); cx = .8 if float(rand(1)) < .5 else -.8
            x = (x - lo) * (1 + [1, 2.5, 5][a] * torch.exp(-((xx - cx) ** 2 + (yy - .3 * float(randn(1))) ** 2) / .25)) + lo
        elif k == 9:
            keep = [.95, .88, .8][a]; m = torch.zeros(H, W, device=d); y0, x0 = int(H * (1 - keep) / 2), int(W * (1 - keep) / 2); m[y0:H - y0, x0:W - x0] = 1; x = (x - lo) * m + lo
    return (x - x.mean()) / (x.std() + 1e-6) * std + mean                 # a scanner image is always normalised, so no chain can win by brightness alone
