"""Ablations of the W-Net: the same training as J1c with ONE part removed. Only U2 and U3 are trained again; U1 comes from J1c.
   python ablate.py train PART --stage u2|u3 --fold 0|1|2          python ablate.py test PART --fold 0|1|2"""
import argparse, torch
import numpy as np, torch.nn.functional as F
import wnet
from wnet import CFG, DEV, OUT
PARTS = dict(clean="U2 and U3 train with the exact mask instead of a damaged one", nohint="U2 and U3 never see U1's mask", nocrop="U2 and U3 see the whole slice, not the enlarged prostate", noedge="the loss counts all pixels the same")

def remove(part):
    """Change one function of wnet.py. The file itself stays as it is, so J4-J6 are not touched."""
    if part == "clean":
        def exact(bank, idx, first, n, th, size, rng): rng.random(3 * len(idx)); return (wnet.warp(bank.Y[torch.as_tensor(idx, device=DEV)], th, size, pad="zeros") > .5).float()
        wnet.damaged = exact
    if part == "nohint":
        wnet.damaged = lambda bank, idx, first, n, th, size, rng: torch.zeros(len(idx), idx.shape[1], size, size, device=DEV); one = wnet.flip_avg
        def blind(net, x):                                                   # at test time the mask channel is empty too
            if x.dim() == 5: x = x.clone(); x[:, 1] = 0
            elif x.shape[1] == CFG["ctx"] + 1: x = x.clone(); x[:, -1] = 0
            return one(net, x)
        wnet.flip_avg = blind
    if part == "nocrop": wnet.box_of = lambda m: (0.0, 0.0, 1.0 / CFG["margin"])
    if part == "noedge":
        def plain(z, y): z = z.float(); q = torch.sigmoid(z); return F.binary_cross_entropy_with_logits(z, y) + 1 - (2 * (q * y).sum() + 1) / (q.sum() + y.sum() + 1)
        wnet.loss_fn = plain

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("do"); a.add_argument("part", choices=PARTS); a.add_argument("--stage"); a.add_argument("--fold", type=int); a = a.parse_args(); remove(a.part); hidden = list(wnet.FOLDS[a.fold]); wnet.OUT = OUT / a.part; wnet.OUT.mkdir(parents=True, exist_ok=True)
    if a.do == "train": wnet.train(a.stage, wnet.OUT / f"{a.stage}_f{a.fold}.pt", [s for s in wnet.SITES if s not in hidden], [a.fold, ["u1", "u2", "u3"].index(a.stage)])
    else:
        from pathlib import Path
        wnet.test(hidden, wnet.load_nets({"u1": Path(CFG["base"]) / f"u1_f{a.fold}.pt", **{u: wnet.OUT / f"{u}_f{a.fold}.pt" for u in ("u2", "u3")}}), wnet.OUT / f"scores_f{a.fold}.csv", f"{a.part}_f{a.fold}")
