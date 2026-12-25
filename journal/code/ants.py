"""ShiftColony and its rivals: search for chains of MRI changes that are hard but still solvable (rules: log entry F30).
   python ants.py spec --pair 0|1|2 --model a|b|c          one specialist
   python ants.py arm --arm NAME --fold 0|1|2 --seed 0|1    search, fine-tune U2 and U3, test on the hidden hospitals"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import wnet
from jdata import FOLDS
from shifts import MAX_LEN, NAMES, STEPS, apply_chain, clean, random_chain, text

A = dict(size=160, planes=16, per_site=4, spec_steps=dict(a=2500, b=2500, c=2000), spec_ft=300, budget=[240, 120], keep=12, ants=24,
         ft=dict(u2=1500, u3=1200), ft_lr=3e-4, rho=.5, tmin=.01, local=.5, base="", spec="")
A.update(json.loads(os.environ.get("A_CFG", "{}")))
STAGE = dict(a="u2", b="u2", c="u3"); OUT, DEV = wnet.OUT, wnet.DEV

# ---------------------------------------------------------------- the judge: specialists that never trained on the scan's hospital
def spec_path(g, m): return Path(A["spec"] or OUT) / f"spec_g{g}_{m}.pt"

class Judge:
    """Scores a chain on 16 fixed training scans. Scans of pair g are judged by the specialists of the third pair."""
    def __init__(s, fold, spec=spec_path):
        bank = wnet.Bank(); rng = np.random.default_rng([77, fold]); s.fold, s.parts, s.cache = fold, [], {}
        for g in [g for g in range(3) if g != fold]:
            V, Y, ok = [], [], []
            for site in FOLDS[g]:
                ks = np.where(bank.T.site == site)[0]
                for k in rng.choice(ks, min(A["per_site"], len(ks)), replace=False):
                    f, n, st = bank.first[k], bank.n[k], int(bank.step[k]); on = np.where(bank.on[f:f + n])[0]; P = A["planes"]
                    z = int(on.mean()) + st * (np.arange(P) - P // 2); inside = (z >= 0) & (z < n); I = torch.as_tensor(f + np.clip(z, 0, n - 1), device=DEV)
                    c = np.tile(bank.box[k], (P, 1)); c[:, 2] *= wnet.CFG["margin"]; th = wnet.theta(c, None, False)
                    V.append(wnet.warp(bank.X[I][:, None], th, A["size"])[:, 0]); Y.append(wnet.warp(bank.Y[I][:, None], th, A["size"], "nearest", "zeros")[:, 0] > .5); ok.append(torch.as_tensor(inside, device=DEV))
            s.parts.append((3 - fold - g, V, torch.stack(Y), torch.stack(ok)))
        del bank; s.load(spec)

    def load(s, spec):
        """(Re)load the specialists; everything measured before is forgotten."""
        s.nets, s.cache = {}, {}
        for g, *_ in s.parts:
            for m, u in STAGE.items(): net = wnet.make(u).to(DEV).eval(); net.load_state_dict(torch.load(spec(g, m), map_location=DEV)); s.nets[g, m] = net

    @torch.no_grad()
    def __call__(s, chain):
        """-> D (scans, models) = Dice, E (scans, models, 3) = Dice lost to extra slices, missed slices and the boundary; D + E.sum(2) = 1."""
        key = tuple(chain)
        if key in s.cache: return s.cache[key]
        Ds, Es = [], []; P, S = A["planes"], A["size"]; pad = np.clip(np.arange(P)[:, None] + np.arange(5) - 2, 0, P - 1)
        for part, (g, V, Y, ok) in enumerate(s.parts):
            x = torch.stack([apply_chain(v, chain, torch.Generator(DEV).manual_seed(100 * part + i)) for i, v in enumerate(V)]); B = len(x); prob = []
            with torch.autocast("cuda", torch.float16, enabled=wnet.AMP):
                ctx = x[:, pad].reshape(B * P, 5, S, S); ctx = torch.cat([ctx, torch.zeros_like(ctx[:, :1])], 1)       # the rough-mask channel stays empty
                for m in "ab": prob.append(torch.cat([s.nets[g, m](b) for b in ctx.split(64)]).reshape(B, P, S, S))
                prob.append(torch.cat([s.nets[g, "c"](b) for b in torch.stack([x, torch.zeros_like(x)], 1).split(4)])[:, 0])
            p = (torch.stack(prob, 1) > 0) & ok[:, None, :, None, None]; y = (Y & ok[:, :, None, None])[:, None]
            ps, ys, wrong = p.sum((3, 4)).float(), y.sum((3, 4)).float(), (p ^ y).sum((3, 4)).float()                 # per slice
            extra, miss = (ys == 0), (ys > 0) & (ps == 0); total = ps.sum(2) + ys.sum(2)
            e = torch.stack([(wrong * extra).sum(2), (wrong * miss).sum(2), (wrong * ~(extra | miss)).sum(2)], 2) / total[..., None]
            Es.append(e); Ds.append(1 - e.sum(2))
        s.cache[key] = r = (torch.cat(Ds).cpu().numpy(), torch.cat(Es).cpu().numpy()); return r

def value(res, kind, caution=1.0):
    """Turn the judge's answer into one number per colony. All types of regret are a mean over scans minus caution * standard error."""
    D, E = res; low = lambda r: float(r.mean() - caution * r.std(ddof=1) / np.sqrt(len(r)))
    if kind == "damage": return [float((1 - D).mean())]
    best = D.argmax(1); n = np.arange(len(D))
    if kind == "total": return [low(D[n, best] - D.mean(1))]
    return [low(E[:, :, c].mean(1) - E[n, best, c]) for c in range(3)]          # the three parts add up to the total regret

# ---------------------------------------------------------------- the colony
STOP = STEPS; MILD = np.array([[1, .85, .7]] * len(NAMES)).ravel(); ETA = np.append(MILD, 8.0)       # eta: mild changes first; a chain stops with about 1/4 chance per step

def build(tau, c, rng, repel):
    """One ant of colony c. tau[c][i, j] = pheromone from step i to step j (row STOP = start, column STOP = stop)."""
    chain, i = [], STOP
    while len(chain) < MAX_LEN:
        others = tau.sum(0)[i] - tau[c][i]; w = tau[c][i] * ETA / (1 + repel * others)
        for s in chain: w[3 * (s // 3):3 * (s // 3) + 3] = 0
        if not chain: w[STOP] = 0
        j = int(rng.choice(STEPS + 1, p=w / w.sum()))
        if j == STOP: break
        chain.append(j); i = j
    return chain

def edges(chain): return list(zip([STOP] + chain, chain + ([STOP] if len(chain) < MAX_LEN else [])))

def edit(chain, rng):
    """Local search: one small change of a good chain (replace, insert, remove or swap a step)."""
    ch, i, how = list(chain), int(rng.integers(len(chain))), rng.integers(4)
    if how == 0: ch[i] = int(rng.integers(STEPS))
    elif how == 1: ch.insert(int(rng.integers(len(ch) + 1)), int(rng.integers(STEPS)))
    elif how == 2 and len(ch) > 1: ch.pop(i)
    elif len(ch) > 1: j = int(rng.integers(len(ch))); ch[i], ch[j] = ch[j], ch[i]
    return clean(ch) or random_chain(rng)

def colony_search(judge, n, rng, val, C, repel, tau, seen):
    """n chains in groups of A['ants']. Half of the ants build a chain from pheromone, half edit their colony's best chain.
    Every colony learns only from its own ants. seen = {chain: values} starts with the archive and is extended here."""
    own, done = [set(seen) for _ in range(C)], 0
    while done < n:
        new = [[] for _ in range(C)]
        for a in range(min(A["ants"], n - done)):
            c = a % C
            for _ in range(20):
                ch = edit(max(own[c], key=lambda k: seen[k][c]), rng) if own[c] and rng.random() < A["local"] else build(tau, c, rng, repel)
                if tuple(ch) not in seen: break
            k = tuple(ch); seen[k] = val(judge(ch)); new[c].append(k); own[c].add(k); done += 1
        for c in range(C):
            if not new[c]: continue
            best = sorted(set(new[c]), key=lambda k: -seen[k][c])[:3] + [max(own[c], key=lambda k: seen[k][c])]; w = np.array([max(seen[k][c], 0) for k in best]); dep = np.zeros_like(tau[c])
            if w.sum() > 0:
                for k, x in zip(best, w / w.sum()):
                    for i, j in edges(list(k)): dep[i, j] += x
            tau[c] = np.clip((1 - A["rho"]) * tau[c] + A["rho"] * dep, A["tmin"], 1)
    return tau

def ga_search(judge, n, rng, val, seen):
    size = min(24, n)
    def f(ch): seen[tuple(ch)] = val(judge(ch))
    pop = sorted(seen, key=lambda k: -seen[k][0])[:12]; done = 0
    while len(pop) < size: pop.append(tuple(random_chain(rng))); f(pop[-1]); done += 1
    while done < n:
        pick = lambda: max((pop[i] for i in rng.integers(len(pop), size=3)), key=lambda k: seen[k][0]); a, b = pick(), pick()
        child = list(a[:rng.integers(1, len(a) + 1)]) + list(b[rng.integers(len(b)):])                          # crossover
        child = [int(rng.integers(STEPS)) if rng.random() < .2 else s for s in child]; child = clean(child + ([int(rng.integers(STEPS))] if rng.random() < .2 else []))
        if tuple(child) in seen: child = random_chain(rng)
        f(child); done += 1; pop = sorted(set(pop) | {tuple(child)}, key=lambda k: -seen[k][0])[:size]

def tpe_search(judge, n, rng, val, seen):
    import optuna; optuna.logging.set_verbosity(optuna.logging.ERROR); cat = [str(i) for i in range(STEPS)] + ["stop"]
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(rng.integers(1e6)), n_startup_trials=min(24, n)))
    for k, v in seen.items():                                                   # what is already known
        st.add_trial(optuna.trial.create_trial(params={f"s{i}": str(k[i]) if i < len(k) else "stop" for i in range(MAX_LEN)}, distributions={f"s{i}": optuna.distributions.CategoricalDistribution(cat) for i in range(MAX_LEN)}, value=v[0]))
    def f(t):
        ch = []
        for i in range(MAX_LEN):
            s = t.suggest_categorical(f"s{i}", cat); ch.append(STEPS if s == "stop" else int(s))
        ch = clean(ch) or random_chain(rng); seen[tuple(ch)] = v = val(judge(ch)); return v[0]
    st.optimize(f, n_trials=n)

def top(seen, C, keep, skip=()):
    """The best chains; with three colonies each one gives its own third."""
    out = []
    for i in range(keep):
        left = [k for k in seen if k not in out and k not in skip]
        if left: out.append(max(left, key=lambda k: seen[k][i % C]))
    return out

# kind of reward, colonies, repulsion, reset, caution, rounds
FULL = dict(kind="types", C=3, repel=1, reset=True, caution=1.0, rounds=2)
ARMS = dict(shiftcolony=FULL, mmas=dict(FULL, kind="damage", C=1, repel=0, reset=False), tpe=dict(FULL, kind="total", C=1), ga=dict(FULL, kind="total", C=1),
            no_regret=dict(FULL, kind="damage", C=1, repel=0), one_colony=dict(FULL, kind="total", C=1, repel=0), no_repulsion=dict(FULL, repel=0), no_reset=dict(FULL, reset=False), no_caution=dict(FULL, caution=0.0), one_round=dict(FULL, rounds=1))

def search(arm, fold, seed, tmp):
    """-> archive (list of chains) and a table with every tested chain."""
    o, rng, judge = ARMS[arm], np.random.default_rng([5, fold, seed, sorted(ARMS).index(arm)]), Judge(fold); C = o["C"]; val = lambda r: value(r, o["kind"], o["caution"])
    tau, seen, archive, log, budget = np.ones((C, STEPS + 1, STEPS + 1)), {}, [], [], A["budget"] if o["rounds"] == 2 else [sum(A["budget"])]
    for rd, n in enumerate(budget):
        t = time.time()
        if rd:
            def tuned(g, m):                                                   # the specialists learn the archive: the target moves
                p = tmp / f"spec_g{g}_{m}.pt"; wnet.train(STAGE[m], p, FOLDS[g], [40 + 9 * seed + 3 * fold + g, "abc".index(m)], A["spec_ft"], A["ft_lr"], spec_path(g, m), [list(k) for k in archive], False, A["size"]); return p
            old = {k: seen[k] for k in archive}; judge.load(tuned); t = time.time(); seen = {k: val(judge(list(k))) for k in archive}; n -= len(archive)
            if o["reset"]:
                easy = [max(old[k][c] for c in range(C)) <= 0 or seen[k][int(np.argmax(old[k]))] < .5 * max(old[k]) for k in archive]; delta = float(np.mean(easy)); tau = (1 - delta) * tau + delta
                print(f"round 2: {sum(easy)} of {len(easy)} archive chains are no longer hard, reset share {delta:.2f}", flush=True)
        if arm == "ga": ga_search(judge, n, rng, val, seen)
        elif arm == "tpe": tpe_search(judge, n, rng, val, seen)
        else: tau = colony_search(judge, n, rng, val, C, o["repel"], tau, seen)
        for k, v in seen.items():
            D, _ = judge(list(k)); log.append(dict(arm=arm, fold=fold, seed=seed, round=rd + 1, chain=text(k), steps=" ".join(map(str, k)), regret=float((D.max(1) - D.mean(1)).mean()), mean_dice=float(D.mean()), best_dice=float(D.max(1).mean()), **{f"v{i}": x for i, x in enumerate(v)}))
        archive += top(seen, C, A["keep"] * (1 if len(budget) == 2 else 2), archive); print(f"{arm} fold {fold} seed {seed} round {rd + 1}: {len(seen)} chains, {(time.time() - t) / len(judge.cache):.2f} s per chain | best: {text(archive[-A['keep']])}", flush=True)
    return [list(k) for k in archive], pd.DataFrame(log)

def run_arm(arm, fold, seed):
    name = f"{arm}_f{fold}_s{seed}"; tmp = Path("/tmp" if os.path.exists("/kaggle/working") else OUT) / f"tmp_{name}"; tmp.mkdir(parents=True, exist_ok=True); arch = OUT / f"archive_{name}.json"
    if arm in ("none", "random"): chains = None if arm == "none" else "random"
    else:
        if not arch.exists(): chains, log = search(arm, fold, seed, tmp); log.to_csv(OUT / f"search_{name}.csv", index=False); arch.write_text(json.dumps(chains))
        chains = json.loads(arch.read_text()); torch.cuda.empty_cache()
    base, sites = Path(A["base"]), [s for g in range(3) if g != fold for s in FOLDS[g]]; paths = dict(u1=base / f"u1_f{fold}.pt")
    for i, u in enumerate(("u2", "u3")): paths[u] = tmp / f"{u}.pt"; wnet.train(u, paths[u], sites, [100 + 10 * seed + fold, i], A["ft"][u], A["ft_lr"], base / f"{u}_f{fold}.pt", chains)      # same seed for every arm
    wnet.test(FOLDS[fold], wnet.load_nets(paths), OUT / f"scores_{name}.csv", name, True)
    for p in tmp.glob("*.pt"): p.unlink()

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("do"); [a.add_argument("--" + k, type=int) for k in ("pair", "fold", "seed")]; a.add_argument("--model"); a.add_argument("--arm"); a = a.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if a.do == "spec": wnet.train(STAGE[a.model], spec_path(a.pair, a.model), FOLDS[a.pair], [30 + a.pair, "abc".index(a.model)], A["spec_steps"][a.model], rough=False, size=A["size"])
    else: run_arm(a.arm, a.fold, a.seed)
