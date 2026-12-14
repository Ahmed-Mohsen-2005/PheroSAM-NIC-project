"""UA-MOACO core: Uncertainty-Aware Multi-Objective Ant Colony Optimisation with an exact inner decoder.

Pure numpy. The notebooks inline this file as one code cell (build_ua_notebooks.py), so the code that is tested here
(test_ua_moaco_core.py) is byte-identical to the code that runs on Kaggle.

Problem (one scan). A selection S = idx[0..L-1], idx[t] = candidate index on slice t (0 = no organ), with one contiguous,
non-empty gland run (the feasible set of DV). Objectives, all label-free and maximised:
  J1  F    = D_hat + w_s * Smooth                     (the fx10 fitness; DV's objective)
  J2  LCB  = 2 sum (mu - sig)_+ a / (sum a + G_hat)   (risk-adjusted quality, calibrated per-outline error sig)
  J3  COH  = sum_t a_t cos(e_t, proto_{S \\ t}) / sum a  (appearance coherence of the whole 3D object; dense, non-decomposable)
  J4  ANAT = -shape_term(area profile, first, last)   (fx4's PCA profile + gland-length prior; non-decomposable)
Search space of the colony: theta = scalarisation / risk / prior / extent components; each theta is decoded EXACTLY by
Dinkelbach-Viterbi (dv_solve) for the linear-fractional surrogate it defines. The colony learns which theta regions give
Pareto-good solutions of the full (non-decomposable) objective vector. DV alone is exact only for J1.
"""
import numpy as np

MIN_LEN = 2
OBJ = ["F", "LCB", "COH", "ANAT"]
J_SC_W = np.array([1.0, 0.0, 0.1, 0.1])            # fixed scalarisation for the same-space benchmark (pre-registered)

COMPONENTS = {                                       # theta: component -> values (None = "free")
    "w_coh": [0.0, 0.05, 0.1, 0.2, 0.4],             # weight of the linearised coherence bonus
    "z_end": [0.0, 0.5, 1.0, 1.5, 2.0],              # risk aversion (multiples of sig) on the gland's end zones
    "z_mid": [0.0, 0.5, 1.0],                        # risk aversion in the gland's middle
    "s_G":   [0.85, 1.0, 1.15],                      # scale of the volume guess G_hat
    "lo":    [None, -2, -1, 0, 1, 2],                # first gland slice relative to the parent's first slice
    "hi":    [None, -2, -1, 0, 1, 2],                # last gland slice relative to the parent's last slice
}
DEFAULT = dict(budget=300, n_ants=10, alpha=1.0, beta=1.0, rho0=0.1, rho_min=0.02, rho_max=0.3, tau_min=0.1, tau_max=1.0,
               patience=3, archive_max=24, p_ls=0.5, p_min_op=0.05, aos_rate=0.3, explore=0.3, end_frac=0.2,
               heuristic="adaptive", z_star_gain=2.0, multi_pher=True, adaptive_rho=True, uncertainty=True, calibrated=True,
               coherence=True, anatomy=True, local_search=True, aos=True, diversity=True, pareto=True, exact_decoder=True,
               parent_ref_prob=0.3)
OPS = ["trim_first", "trim_last", "extend_first", "extend_last", "recohere_end", "drop_end_block"]


# ======================================================================================================================
# Instance
# ======================================================================================================================
class Instance:
    """Everything the colony needs for one scan, as dense arrays. Candidate index j < nmax; j = 0 is 'no organ'.
    ok[t, j]: outline j exists on slice t (ok[:, 0] is False). K: (L+1, nmax, nmax) neighbour smoothness (fx code's P.K).
    T: (L+1, nmax+1, nmax+1) DV transitions (fx code's P.dv['T']). app: (L, nmax, D) unit appearance vectors.
    prec / G_true: labels, used ONLY by true_dice (evaluation)."""
    def __init__(self, area, ok, mu, sig_cal, sig_raw, K, T, G_hat, w_s, app, inter_vote, vote_total, dz, shape_fn, u_s,
                 kappa_empty=0.5, members=None, prec=None, G_true=None, iou_fn=None, intensity=None, name=""):
        self.area = np.asarray(area, float); self.ok = np.asarray(ok, bool); self.L, self.nmax = self.area.shape
        self.mu = np.where(self.ok, np.asarray(mu, float), 0.0)
        self.sig_cal = np.where(self.ok, np.asarray(sig_cal, float), 0.0)
        self.sig_raw = np.where(self.ok, np.asarray(sig_raw, float), 0.0)
        self.K, self.T, self.G_hat, self.w_s = np.asarray(K, float), np.asarray(T, float), float(G_hat), float(w_s)
        self.app = np.asarray(app, np.float32); self.inter_vote = np.asarray(inter_vote, float); self.vote_total = float(vote_total)
        self.dz, self.shape_fn, self.u_s, self.kappa_empty = float(dz), shape_fn, float(u_s), float(kappa_empty)
        self.members = members; self.prec = None if prec is None else np.where(self.ok, np.asarray(prec, float), 0.0)
        self.G_true, self.iou_fn, self.intensity, self.name = G_true, iou_fn, intensity, name
        self.has_cand = self.ok.any(1)

    def sig(self, calibrated=True):
        return self.sig_cal if calibrated else self.sig_raw


def build_T(K, w_s, kappa_empty, L, nmax):
    """DV transition tensor (port of the fx code's build_dv with l_tr = 0). States: 0 before, 1..nmax-1 outline, E = nmax after."""
    E = nmax; b = w_s / (L + 1); T = np.full((L + 1, nmax + 1, nmax + 1), -np.inf)
    for t in range(L + 1):
        Kt = K[t]
        T[t, 0, 0] = b * kappa_empty; T[t, E, E] = b * kappa_empty
        if t < L: T[t, 0, 1:nmax] = b * Kt[0, 1:]
        if t > 0:
            if t < L: T[t, 1:nmax, 1:nmax] = b * Kt[1:, 1:]
            T[t, 1:nmax, E] = b * Kt[1:, 0]
    return T


# ======================================================================================================================
# Exact inner decoder: Dinkelbach + Viterbi (port of the fx code's dv_idx, generalised to any precision matrix and to
# one-sided extent constraints)
# ======================================================================================================================
def dv_solve(inst, peff, G, start=None, end=None, iters=20):
    """Maximise 2 sum peff*a / (sum a + G) + w_s * Smooth over contiguous non-empty runs (fixed-point Dinkelbach, as fx's
    dv_idx). start / end (optional) fix the first / last gland slice. Returns idx (L,) or None if infeasible.
    With peff = mu, G = G_hat and no start/end, the result is identical to the fx code's dv_idx(P)."""
    L, nmax = inst.L, inst.nmax; E = nmax; tt = np.arange(L)
    ph0 = np.ones(L, bool) if start is None else tt < start
    ph1 = np.ones(L, bool)
    if start is not None: ph1 &= tt >= start
    if end is not None: ph1 &= tt <= end
    ph2 = np.ones(L, bool) if end is None else tt > end
    peff = np.where(inst.ok, peff, 0.0); area, T = inst.area, inst.T
    lam, Dk, path, seen = 0.0, 2.0 * G, None, set()
    for _ in range(iters):
        U = np.full((L, nmax + 1), -np.inf); U[ph0, 0] = 0.0; U[ph2, E] = 0.0
        U[:, 1:nmax] = np.where(inst.ok & ph1[:, None], (2 * peff - lam) * area / Dk, -np.inf)[:, 1:]
        score = np.full(nmax + 1, -np.inf); score[0] = 0.0; back = []
        for t in range(L):
            cand = score[:, None] + T[t] + U[t][None]
            back.append(np.argmax(cand, 0)); score = cand.max(0)
        endv = score + T[L][:, E]
        if not np.isfinite(endv.max()): path = None; break
        st = [int(np.argmax(endv))]
        for t in range(L - 1, 0, -1): st.append(int(back[t][st[-1]]))
        new = np.array([0 if x in (0, E) else x for x in st[::-1]])
        if tuple(new) in seen: break
        seen.add(tuple(new)); path = new
        a, p = area[tt, new], peff[tt, new]
        Dk = a.sum() + G; lam = 2 * (p * a).sum() / Dk
    return path


def extent_of(idx):
    on = np.nonzero(idx)[0]
    return (int(on[0]), int(on[-1])) if len(on) else None


def feasible(inst, idx):
    """Contiguous, non-empty, every chosen outline exists, length >= 1 (DV's feasible set)."""
    idx = np.asarray(idx); on = np.nonzero(idx)[0]
    if len(on) == 0: return False
    if on[-1] - on[0] + 1 != len(on): return False
    return bool(inst.ok[on, idx[on]].all())


# ======================================================================================================================
# Objectives (label-free) and labels-only evaluation
# ======================================================================================================================
def evaluate(inst, idx, calibrated=True):
    """Objective vector J = (F, LCB, COH, ANAT), all to be maximised."""
    idx = np.asarray(idx, int); L = inst.L; on = np.nonzero(idx)[0]
    if len(on) == 0: return np.array([-1.0, -1.0, -1.0, -1.0])
    a = inst.area[on, idx[on]]; mu = inst.mu[on, idx[on]]; den = a.sum() + inst.G_hat
    ext = np.r_[0, idx, 0]
    smooth = inst.K[np.arange(L + 1), ext[:-1], ext[1:]].mean()
    F = 2 * (mu * a).sum() / den + inst.w_s * smooth
    lcb = 2 * (np.clip(mu - inst.sig(calibrated)[on, idx[on]], 0, 1) * a).sum() / den
    coh = coherence(inst, idx)
    full = np.zeros(L); full[on] = a
    anat = -float(inst.shape_fn(full, int(on[0]), int(on[-1])))
    return np.array([F, lcb, coh, anat])


def coherence(inst, idx):
    on = np.nonzero(idx)[0]
    if len(on) < 2: return 0.0
    a = inst.area[on, idx[on]]; V = inst.app[on, idx[on]].astype(float)
    S = (a[:, None] * V).sum(0); loo = S[None] - a[:, None] * V
    cos = (V * loo).sum(1) / np.maximum(np.linalg.norm(loo, axis=1) * np.maximum(np.linalg.norm(V, axis=1), 1e-9), 1e-9)
    return float((a * cos).sum() / max(a.sum(), 1e-9))


def j_scalar(J):
    return float(np.dot(J_SC_W, J))


def true_dice(inst, idx):
    """Exact 3D Dice from labels: one outline per slice, so |S & G| = sum prec * area (evaluation only)."""
    idx = np.asarray(idx, int); on = np.nonzero(idx)[0]
    if len(on) == 0 or inst.prec is None: return 0.0 if inst.prec is not None else np.nan
    a = inst.area[on, idx[on]]; return float(2 * (inst.prec[on, idx[on]] * a).sum() / (a.sum() + inst.G_true))


def dice_between(inst, idx, idx0):
    """Label-free 3D Dice between two selections (same slice, different outline: intersection from their IoU)."""
    idx, idx0 = np.asarray(idx, int), np.asarray(idx0, int); inter, tot = 0.0, 0.0
    for t in range(inst.L):
        a = inst.area[t, idx[t]] if idx[t] else 0.0; b = inst.area[t, idx0[t]] if idx0[t] else 0.0; tot += a + b
        if idx[t] and idx0[t]:
            if idx[t] == idx0[t]: inter += a
            else:
                iou = inst.iou_fn(t, idx[t], idx0[t]) if inst.iou_fn is not None else 0.0
                inter += iou * (a + b) / (1 + iou)
    return 2 * inter / tot if tot > 0 else 1.0


def dice_vote(inst, idx):
    idx = np.asarray(idx, int); on = np.nonzero(idx)[0]
    a = inst.area[on, idx[on]].sum(); i = inst.inter_vote[on, idx[on]].sum()
    return float(2 * i / (a + inst.vote_total)) if a + inst.vote_total > 0 else 0.0


# ======================================================================================================================
# Pareto archive with crowding-distance truncation
# ======================================================================================================================
def dominates(a, b):
    return bool(np.all(a >= b) and np.any(a > b))


def crowding(Js):
    n, q = Js.shape; d = np.zeros(n)
    if n <= 2: return np.full(n, np.inf)
    for k in range(q):
        o = np.argsort(Js[:, k]); rng_k = Js[o[-1], k] - Js[o[0], k]
        d[o[0]] = d[o[-1]] = np.inf
        if rng_k <= 0: continue
        d[o[1:-1]] += (Js[o[2:], k] - Js[o[:-2], k]) / rng_k
    return d


class Archive:
    """Non-dominated set on the active objectives; truncation by crowding (diversity=True) or at random."""
    def __init__(self, active, max_size, rng, diversity=True, pareto=True):
        self.active, self.max_size, self.rng, self.diversity, self.pareto = np.asarray(active), max_size, rng, diversity, pareto
        self.items = []                           # dicts: idx, J (4,), theta, key
        self.keys = set()

    def _v(self, J): return J[self.active] if self.pareto else np.array([j_scalar(J)])

    def add(self, idx, J, theta=None):
        key = tuple(int(x) for x in idx)
        if key in self.keys: return False
        v = self._v(J)
        if self.pareto:
            if any(dominates(self._v(it["J"]), v) or np.array_equal(self._v(it["J"]), v) for it in self.items): return False
            keep = [it for it in self.items if not dominates(v, self._v(it["J"]))]
        else:
            keep = list(self.items)
        self.items = keep + [dict(idx=np.asarray(idx, int).copy(), J=np.asarray(J, float).copy(), theta=theta, key=key)]
        if len(self.items) > self.max_size: self._truncate()
        self.keys = {it["key"] for it in self.items}
        return key in self.keys

    def _truncate(self):
        while len(self.items) > self.max_size:
            if not self.pareto:
                i = int(np.argmin([j_scalar(it["J"]) for it in self.items]))
            elif self.diversity:
                cd = crowding(np.array([self._v(it["J"]) for it in self.items]))
                cand = np.where(cd == cd.min())[0]; i = int(self.rng.choice(cand))
            else:
                i = int(self.rng.integers(len(self.items)))
            self.items.pop(i)

    def best_on(self, k):
        return max(self.items, key=lambda it: it["J"][k]) if self.items else None


def hv_mc(points, lo, hi, U):
    """Monte-Carlo hypervolume (share of the box [lo, hi] dominated by points), shared samples U in [0,1]^Q."""
    if len(points) == 0: return 0.0
    X = lo + U * (hi - lo); Pt = np.asarray(points)
    dom = np.zeros(len(X), bool)
    for p in Pt: dom |= np.all(X <= p, axis=1)
    return float(dom.mean())


# ======================================================================================================================
# Decoding a theta with the exact inner solver
# ======================================================================================================================
def prototype(inst, idx):
    on = np.nonzero(idx)[0]
    if len(on) == 0: return None, 0.0
    a = inst.area[on, idx[on]]; V = inst.app[on, idx[on]].astype(float)
    p = (a[:, None] * V).sum(0); nrm = np.linalg.norm(p)
    if nrm < 1e-9: return None, 0.0
    p = p / nrm; c = (V @ p) / np.maximum(np.linalg.norm(V, axis=1), 1e-9)
    return p, float((a * c).sum() / a.sum())


def end_zone(inst, parent_idx, frac):
    ex = extent_of(parent_idx); L = inst.L; z = np.zeros(L, bool)
    if ex is None: return np.ones(L, bool)
    e0, e1 = ex; k = max(1, int(round(frac * (e1 - e0 + 1))))
    tt = np.arange(L); return (tt < e0 + k) | (tt > e1 - k)


def effective_precision(inst, theta, parent_idx, cfg):
    """peff = mu - z(t) * sig + (w_coh / 2) * (cos(e, proto_parent) - c_ref): the linear surrogate DV solves exactly."""
    sig = inst.sig(cfg["calibrated"]) if cfg["uncertainty"] else np.zeros_like(inst.mu)
    zone = end_zone(inst, parent_idx, cfg["end_frac"])
    z = np.where(zone, theta["z_end"], theta["z_mid"]) if cfg["uncertainty"] else np.zeros(inst.L)
    peff = inst.mu - z[:, None] * sig
    if cfg["coherence"] and theta["w_coh"] > 0:
        proto, cref = prototype(inst, parent_idx)
        if proto is not None:
            cos = inst.app.astype(float) @ proto
            peff = peff + 0.5 * theta["w_coh"] * (cos - cref)
    return np.clip(np.where(inst.ok, peff, 0.0), -1.0, 2.0)


def extent_args(inst, theta, parent_idx):
    """First / last gland slice fixed by theta's offsets relative to the parent (None = free)."""
    ex = extent_of(parent_idx); L = inst.L
    start = None if (theta["lo"] is None or ex is None) else int(np.clip(ex[0] + theta["lo"], 0, L - 1))
    end = None if (theta["hi"] is None or ex is None) else int(np.clip(ex[1] + theta["hi"], 0, L - 1))
    if start is not None and end is not None and end - start + 1 < MIN_LEN: start = end = None
    if start is not None and not inst.has_cand[start]: start = None
    if end is not None and not inst.has_cand[end]: end = None
    return start, end


def decode_with(inst, peff, theta, parent_idx):
    G = theta["s_G"] * inst.G_hat; start, end = extent_args(inst, theta, parent_idx)
    idx = dv_solve(inst, peff, G, start, end)
    if idx is None: idx = dv_solve(inst, peff, G)
    return idx


def decode(inst, theta, parent_idx, cfg):
    peff = effective_precision(inst, theta, parent_idx, cfg)
    return decode_with(inst, peff, theta, parent_idx), peff


# ======================================================================================================================
# Local search operators (adaptive operator selection by probability matching)
# ======================================================================================================================
def apply_op(inst, op, idx, peff, rng):
    idx = np.asarray(idx, int).copy(); ex = extent_of(idx)
    if ex is None: return None
    e0, e1 = ex; L = inst.L; n = e1 - e0 + 1
    best_on = lambda t: (int(np.argmax(np.where(inst.ok[t], peff[t], -np.inf))) if inst.has_cand[t] else None)
    if op == "trim_first" and n > MIN_LEN: idx[e0] = 0
    elif op == "trim_last" and n > MIN_LEN: idx[e1] = 0
    elif op == "drop_end_block" and n > MIN_LEN + 1:
        a = peff[e0, idx[e0]] + peff[e0 + 1, idx[e0 + 1]]; b = peff[e1, idx[e1]] + peff[e1 - 1, idx[e1 - 1]]
        if a <= b: idx[e0] = idx[e0 + 1] = 0
        else: idx[e1] = idx[e1 - 1] = 0
    elif op == "extend_first" and e0 > 0 and best_on(e0 - 1) is not None: idx[e0 - 1] = best_on(e0 - 1)
    elif op == "extend_last" and e1 < L - 1 and best_on(e1 + 1) is not None: idx[e1 + 1] = best_on(e1 + 1)
    elif op == "recohere_end":
        proto, _ = prototype(inst, idx)
        if proto is None: return None
        t = e0 if rng.random() < 0.5 else e1
        sims = np.where(inst.ok[t], inst.app[t].astype(float) @ proto, -np.inf); idx[t] = int(np.argmax(sims))
    else:
        return None
    return idx if feasible(inst, idx) else None


# ======================================================================================================================
# Heuristic information for the theta components
# ======================================================================================================================
def z_star(inst, gain):
    """Target risk aversion from the scan's shift indicator u_s (1 = as uncertain as the source scans)."""
    return float(np.clip(gain * (inst.u_s - 1.0), 0.0, 2.0))


def heuristics(inst, cfg):
    eta = {}
    for c, vals in COMPONENTS.items():
        if c in ("z_end", "z_mid"):
            v = np.array(vals, float); mode = cfg["heuristic"]
            if mode == "neutral": h = np.exp(-0.5 * (v / 0.5) ** 2)
            elif mode == "conservative": h = np.exp(-0.5 * ((v - v.max()) / 0.5) ** 2)
            elif mode == "explore": h = np.ones(len(v))
            else: h = np.exp(-0.5 * ((v - z_star(inst, cfg["z_star_gain"])) / 0.75) ** 2)
        elif c == "s_G":
            h = np.exp(-0.5 * ((np.array(vals) - 1.0) / 0.15) ** 2)
        elif c in ("lo", "hi"):
            h = np.array([1.0 if x is None or x == 0 else (0.7 if abs(x) == 1 else 0.5) for x in vals])
        else:
            h = np.ones(len(vals))
        eta[c] = np.maximum(h / h.max(), 0.05)
    return eta


def restricted_components(cfg):
    comp = {k: list(v) for k, v in COMPONENTS.items()}
    if not cfg["uncertainty"]: comp["z_end"], comp["z_mid"] = [0.0], [0.0]
    if not cfg["coherence"]: comp["w_coh"] = [0.0]
    return comp


def active_objectives(cfg):
    act = [0]
    if cfg["uncertainty"]: act.append(1)
    if cfg["coherence"]: act.append(2)
    if cfg["anatomy"]: act.append(3)
    return act


# ======================================================================================================================
# UA-MOACO
# ======================================================================================================================
def ua_moaco(inst, rng, ref_idx, **over):
    """One run. ref_idx = DV's answer (seed and reference). Returns the archive, the evaluation count and traces."""
    cfg = dict(DEFAULT, **over)
    if not cfg["exact_decoder"]: return ua_moaco_slicewise(inst, rng, ref_idx, cfg)
    comp = restricted_components(cfg); act = active_objectives(cfg); Q = len(act) if cfg["multi_pher"] else 1
    eta_all = heuristics(inst, cfg)
    eta = {c: (eta_all[c][[COMPONENTS[c].index(v) for v in comp[c]]]) for c in comp}
    tau = [{c: np.full(len(comp[c]), cfg["tau_max"]) for c in comp} for _ in range(Q)]
    arch = Archive(act, cfg["archive_max"], rng, cfg["diversity"], cfg["pareto"])
    cache, n_eval = {}, 0
    def ev(idx):
        nonlocal n_eval
        n_eval += 1; k = tuple(int(x) for x in idx)
        if k not in cache: cache[k] = evaluate(inst, idx, cfg["calibrated"])
        return cache[k]
    J_ref = ev(ref_idx); arch.add(ref_idx, J_ref, None)
    q_op = np.ones(len(OPS)); stall, rho_trace, n_round = 0, [], 0
    usage = {c: np.zeros(len(comp[c])) for c in comp}
    while n_eval < cfg["budget"]:
        entered = []
        for _ in range(cfg["n_ants"]):
            if n_eval >= cfg["budget"]: break
            lam = rng.dirichlet(np.ones(Q))
            theta, choice = {}, {}
            for c in comp:
                agg = sum(lam[q] * tau[q][c] for q in range(Q))
                ex = 1.0 + (cfg["explore"] * inst.u_s / np.sqrt(1.0 + usage[c]) if cfg["diversity"] else 0.0)
                w = agg ** cfg["alpha"] * eta[c] ** cfg["beta"] * ex
                k = int(rng.choice(len(w), p=w / w.sum())); choice[c] = k; theta[c] = comp[c][k]
            parent = ref_idx if (rng.random() < cfg["parent_ref_prob"] or not arch.items) else arch.items[int(rng.integers(len(arch.items)))]["idx"]
            idx, peff = decode(inst, theta, parent, cfg)
            if idx is None: continue
            J = ev(idx)
            if arch.add(idx, J, choice): entered.append(choice)
            if cfg["local_search"] and rng.random() < cfg["p_ls"] and n_eval < cfg["budget"]:
                if cfg["aos"]:
                    p = cfg["p_min_op"] + (1 - len(OPS) * cfg["p_min_op"]) * q_op / q_op.sum()
                else:
                    p = np.ones(len(OPS)) / len(OPS)
                o = int(rng.choice(len(OPS), p=p / p.sum()))
                nidx = apply_op(inst, OPS[o], idx, peff, rng)
                r = 0.0
                if nidx is not None:
                    Jn = ev(nidx)
                    if arch.add(nidx, Jn, choice): entered.append(choice); r = 1.0
                q_op[o] = (1 - cfg["aos_rate"]) * q_op[o] + cfg["aos_rate"] * r
        n_round += 1
        for ch in entered:
            for c, k in ch.items(): usage[c][k] += 1
        stall = 0 if entered else stall + 1
        # ---- evaporation (adaptive or fixed) ----
        div = np.mean([_entropy(sum(tau[q][c] for q in range(Q))) for c in comp if len(comp[c]) > 1] or [0.0])
        if cfg["adaptive_rho"]:
            S = min(1.0, stall / cfg["patience"]); U = float(np.clip(inst.u_s - 1.0, 0.0, 1.0))
            rho = float(np.clip(cfg["rho0"] * (1.0 + div - S) * (1.0 - 0.5 * U), cfg["rho_min"], cfg["rho_max"]))
        else:
            rho = cfg["rho0"]
        rho_trace.append(rho)
        for q in range(Q):
            for c in comp: tau[q][c] *= (1 - rho)
        # ---- reinforcement: per-objective global best + new archive entries (Pareto contribution) ----
        for q in range(Q):
            k_obj = act[q] if cfg["multi_pher"] else None
            if cfg["pareto"]:
                best = arch.best_on(k_obj) if k_obj is not None else max(arch.items, key=lambda it: j_scalar(it["J"]))
            else:
                best = max(arch.items, key=lambda it: j_scalar(it["J"]))
            if best is not None and best["theta"] is not None:
                for c, k in best["theta"].items(): tau[q][c][k] += rho
            for ch in entered:
                for c, k in ch.items(): tau[q][c][k] += 0.5 * rho / max(len(entered), 1)
            for c in comp: np.clip(tau[q][c], cfg["tau_min"], cfg["tau_max"], out=tau[q][c])
        if cfg["adaptive_rho"] and stall >= cfg["patience"]:        # pheromone smoothing on stagnation (MMAS-PTS)
            for q in range(Q):
                for c in comp: tau[q][c] += 0.5 * (cfg["tau_max"] - tau[q][c])
            stall = 0
    return dict(archive=arch.items, evals=n_eval, distinct=len(cache), rounds=n_round, rho=rho_trace,
                op_quality=dict(zip(OPS, q_op.round(3).tolist())))


def _entropy(w):
    p = np.asarray(w, float); p = p / p.sum(); return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))


def ua_moaco_slicewise(inst, rng, ref_idx, cfg):
    """Ablation 'without exact decoder': ants build start, end and every slice's outline directly from pheromone
    (objective-specific matrices on start / end / (slice, outline)) and the same uncertainty-aware heuristic."""
    act = active_objectives(cfg); Q = len(act) if cfg["multi_pher"] else 1; L, nmax = inst.L, inst.nmax
    comp = restricted_components(cfg)
    ts = [np.full(L, cfg["tau_max"]) for _ in range(Q)]; te = [np.full(L, cfg["tau_max"]) for _ in range(Q)]
    tj = [np.full((L, nmax), cfg["tau_max"]) for _ in range(Q)]
    arch = Archive(act, cfg["archive_max"], rng, cfg["diversity"], cfg["pareto"]); cache, n_eval = {}, 0
    def ev(idx):
        nonlocal n_eval
        n_eval += 1; k = tuple(int(x) for x in idx)
        if k not in cache: cache[k] = evaluate(inst, idx, cfg["calibrated"])
        return cache[k]
    arch.add(ref_idx, ev(ref_idx), None)
    valid = inst.has_cand
    while n_eval < cfg["budget"]:
        sols = []
        for _ in range(cfg["n_ants"]):
            if n_eval >= cfg["budget"]: break
            lam = rng.dirichlet(np.ones(Q))
            theta = {c: comp[c][int(rng.integers(len(comp[c])))] for c in ("w_coh", "z_end", "z_mid")}
            theta.update(s_G=1.0, lo=None, hi=None)
            parent = ref_idx if not arch.items else arch.items[int(rng.integers(len(arch.items)))]["idx"]
            peff = effective_precision(inst, theta, parent, cfg)
            h = np.where(inst.ok, np.maximum(peff, 0) + 0.01, 0.0)
            hs = np.where(valid, h.max(1), 0.0)
            ws = sum(lam[q] * ts[q] for q in range(Q)) ** cfg["alpha"] * np.maximum(hs, 1e-9) ** cfg["beta"] * valid
            if ws.sum() <= 0: break
            s = int(rng.choice(L, p=ws / ws.sum()))
            reach = s
            while reach + 1 < L and valid[reach + 1]: reach += 1
            ends = np.arange(s, reach + 1)
            we = (sum(lam[q] * te[q] for q in range(Q))[ends]) ** cfg["alpha"] * np.maximum(hs[ends], 1e-9) ** cfg["beta"]
            e = int(ends[rng.choice(len(ends), p=we / we.sum())])
            idx = np.zeros(L, int)
            for t in range(s, e + 1):
                w = (sum(lam[q] * tj[q][t] for q in range(Q))) ** cfg["alpha"] * h[t] ** cfg["beta"]
                idx[t] = int(rng.choice(nmax, p=w / w.sum()))
            if not feasible(inst, idx): continue
            J = ev(idx); new = arch.add(idx, J, None); sols.append((idx, J, new))
        rho = cfg["rho0"]
        for q in range(Q):
            ts[q] *= 1 - rho; te[q] *= 1 - rho; tj[q] *= 1 - rho
            k_obj = act[q] if cfg["multi_pher"] else None
            best = arch.best_on(k_obj) if (cfg["pareto"] and k_obj is not None) else max(arch.items, key=lambda it: j_scalar(it["J"]))
            for it in [best] + [dict(idx=x) for x, _, nw in sols if nw]:
                ex = extent_of(it["idx"])
                if ex is None: continue
                ts[q][ex[0]] += rho; te[q][ex[1]] += rho
                on = np.nonzero(it["idx"])[0]; tj[q][on, it["idx"][on]] += rho
            for arr in (ts[q], te[q], tj[q]): np.clip(arr, cfg["tau_min"], cfg["tau_max"], out=arr)
    return dict(archive=arch.items, evals=n_eval, distinct=len(cache), rounds=0, rho=[], op_quality={})


# ======================================================================================================================
# Baselines in the same theta space (same decoder, same archive rules): random theta, coarse exhaustive grid;
# deterministic DV fixed point on the coherence-augmented surrogate
# ======================================================================================================================
COARSE = dict(w_coh=[0.0, 0.1, 0.4], z_end=[0.0, 1.0, 2.0], z_mid=[0.0, 0.5], s_G=[0.85, 1.0, 1.15], lo=[None, -1, 1], hi=[None, -1, 1])


def random_theta(inst, rng, ref_idx, budget=300, **over):
    cfg = dict(DEFAULT, **over); act = active_objectives(cfg); comp = restricted_components(cfg)
    arch = Archive(act, cfg["archive_max"], rng, True, True); n = 0
    arch.add(ref_idx, evaluate(inst, ref_idx, cfg["calibrated"]), None); n += 1
    while n < budget:
        theta = {c: comp[c][int(rng.integers(len(comp[c])))] for c in comp}
        idx, _ = decode(inst, theta, ref_idx, cfg)
        n += 1
        if idx is not None: arch.add(idx, evaluate(inst, idx, cfg["calibrated"]), None)
    return dict(archive=arch.items, evals=n)


def grid_theta(inst, ref_idx, rng=None, **over):
    import itertools
    cfg = dict(DEFAULT, **over); act = active_objectives(cfg)
    arch = Archive(act, cfg["archive_max"], rng or np.random.default_rng(0), True, True); n = 1
    arch.add(ref_idx, evaluate(inst, ref_idx, cfg["calibrated"]), None)
    keys = list(COARSE)
    for vals in itertools.product(*[COARSE[k] for k in keys]):
        idx, _ = decode(inst, dict(zip(keys, vals)), ref_idx, cfg); n += 1
        if idx is not None: arch.add(idx, evaluate(inst, idx, cfg["calibrated"]), None)
    return dict(archive=arch.items, evals=n)


def full_grid(inst, ref_idx, rng=None, **over):
    """Every theta of COMPONENTS (8100 combinations) decoded exactly around DV's answer: the exhaustive reference for
    the colony (F24 amendment 1). peff depends only on (w_coh, z_end, z_mid), so it is computed 75 times, not 8100."""
    import itertools
    cfg = dict(DEFAULT, **over); act = active_objectives(cfg); comp = restricted_components(cfg)
    arch = Archive(act, cfg["archive_max"], rng or np.random.default_rng(0), True, True); n = 1; cache = {}
    arch.add(ref_idx, evaluate(inst, ref_idx, cfg["calibrated"]), None)
    for w, ze, zm in itertools.product(comp["w_coh"], comp["z_end"], comp["z_mid"]):
        th = dict(w_coh=w, z_end=ze, z_mid=zm, s_G=1.0, lo=None, hi=None); peff = effective_precision(inst, th, ref_idx, cfg)
        for sg, lo, hi in itertools.product(comp["s_G"], comp["lo"], comp["hi"]):
            th.update(s_G=sg, lo=lo, hi=hi); idx = decode_with(inst, peff, th, ref_idx); n += 1
            if idx is None: continue
            k = tuple(int(x) for x in idx)
            if k not in cache: cache[k] = evaluate(inst, idx, cfg["calibrated"]); arch.add(idx, cache[k], None)
    return dict(archive=arch.items, evals=n, distinct=len(cache))


def dv_fixed_point(inst, ref_idx, w_coh=0.1, iters=10):
    """Deterministic alternation: prototype from the current solution -> exact DV on mu + coherence bonus -> repeat."""
    cfg = dict(DEFAULT, uncertainty=False); idx = np.asarray(ref_idx).copy(); n = 0
    theta = dict(w_coh=w_coh, z_end=0.0, z_mid=0.0, s_G=1.0, lo=None, hi=None)
    best, bJ = idx, j_scalar(evaluate(inst, idx))
    for _ in range(iters):
        new, _ = decode(inst, theta, idx, cfg); n += 1
        if new is None or np.array_equal(new, idx): break
        idx = new; v = j_scalar(evaluate(inst, idx))
        if v > bJ: best, bJ = idx, v
    return dict(idx=best, evals=n + 1)


# ======================================================================================================================
# Slice-level single-objective baselines on J_sc (for the same-space benchmark and the small exact instances)
# ======================================================================================================================
def sa_slices(inst, rng, ref_idx, budget=1000, T0=0.01, T1=0.0001):
    """Simulated annealing on J_sc over feasible contiguous selections (moves: change an outline, grow / shrink an end)."""
    idx = np.asarray(ref_idx).copy(); cur = j_scalar(evaluate(inst, idx)); best, bv = idx.copy(), cur
    for k in range(budget - 1):
        T = T0 * (T1 / T0) ** (k / max(budget - 2, 1)); new = idx.copy(); ex = extent_of(new); m = rng.integers(3)
        if m == 0:
            t = int(rng.integers(ex[0], ex[1] + 1)); al = np.nonzero(inst.ok[t])[0]; new[t] = int(rng.choice(al))
        else:
            op = OPS[int(rng.integers(4))]; nn = apply_op(inst, op, new, inst.mu, rng)
            if nn is None: continue
            new = nn
        v = j_scalar(evaluate(inst, new))
        if v >= cur or rng.random() < np.exp((v - cur) / T): idx, cur = new, v
        if cur > bv: best, bv = idx.copy(), cur
    return dict(idx=best, f=bv, evals=budget)


def brute_force(inst, max_paths=200000):
    """Exact maximiser of J_sc over all contiguous non-empty selections (small instances only)."""
    import itertools
    L = inst.L; best, bv, n = None, -np.inf, 0
    for s in range(L):
        for e in range(s, L):
            if not inst.has_cand[s:e + 1].all(): break
            opts = [np.nonzero(inst.ok[t])[0] for t in range(s, e + 1)]
            if np.prod([len(o) for o in opts], dtype=float) + n > max_paths: return None
            for combo in itertools.product(*opts):
                idx = np.zeros(L, int); idx[s:e + 1] = combo; v = j_scalar(evaluate(inst, idx)); n += 1
                if v > bv: best, bv = idx, v
    return dict(idx=best, f=bv, evals=n)


def crop_instance(inst, t0, t1, top=3):
    """Small sub-instance: slices t0..t1, the `top` outlines per slice by mu (for exact validation of the search)."""
    L = t1 - t0 + 1; keep = []
    for t in range(t0, t1 + 1):
        js = np.nonzero(inst.ok[t])[0]; keep.append([0] + sorted(js[np.argsort(-inst.mu[t, js])][:top].tolist()))
    nmax = max(len(k) for k in keep); sl = lambda X: np.stack([np.r_[X[t0 + i][keep[i]], np.zeros(nmax - len(keep[i]))] for i in range(L)])
    area, mu, sc, sr, pr = sl(inst.area), sl(inst.mu), sl(inst.sig_cal), sl(inst.sig_raw), (sl(inst.prec) if inst.prec is not None else None)
    ok = np.zeros((L, nmax), bool)
    for i in range(L): ok[i, 1:len(keep[i])] = True
    D = inst.app.shape[2]; app = np.zeros((L, nmax, D), np.float32); iv = np.zeros((L, nmax))
    for i in range(L):
        app[i, :len(keep[i])] = inst.app[t0 + i, keep[i]]; iv[i, :len(keep[i])] = inst.inter_vote[t0 + i, keep[i]]
    K = np.zeros((L + 1, nmax, nmax)); ke = inst.kappa_empty
    K[0, 0, :] = ke; K[L, :, 0] = ke
    for i in range(1, L):
        for a_, ja in enumerate(keep[i - 1]):
            for b_, jb in enumerate(keep[i]):
                K[i, a_, b_] = inst.K[t0 + i, ja, jb]
    frac = max(sum(inst.mu[t, keep[t - t0]].max() * inst.area[t, keep[t - t0]].max() for t in range(t0, t1 + 1)), 1.0) / \
        max(sum((inst.mu[t] * inst.area[t]).max() for t in range(inst.L)), 1.0)
    shp = inst.shape_fn
    return Instance(area, ok, mu, sc, sr, K, build_T(K, inst.w_s, ke, L, nmax), inst.G_hat * min(frac, 1.0), inst.w_s, app, iv,
                    inst.vote_total, inst.dz, lambda a, f, l: shp(a, f, l), inst.u_s, ke, prec=pr, G_true=inst.G_true,
                    name=inst.name + f"[{t0}:{t1}]")


# ======================================================================================================================
# The decision maker: label-free features of a solution relative to DV's answer (the learned selector uses them)
# ======================================================================================================================
SEL_FEATS = ["dF", "dLCB", "dCOH", "dANAT", "F", "LCB", "COH", "ANAT", "d_first", "d_last", "d_first_mm", "d_last_mm",
             "n_slices", "len_ratio", "vol_ratio", "dvol_ratio", "dice_to_dv", "dice_vote", "dice_vote_dv", "d_dice_vote",
             "end_mu", "end_sig", "end_coh", "end_int", "end_contrast", "u_s", "risk"]


def end_stats(inst, idx):
    """Mean mu, sig, coherence with the selection's prototype, and T2 intensity relative to the middle third
    (median ratio and inside-minus-ring contrast), over the first two and last two gland slices."""
    on = np.nonzero(idx)[0]
    if len(on) == 0: return 0.0, 0.0, 0.0, 1.0, 0.0
    ends = np.r_[on[:2], on[-2:]]; proto, _ = prototype(inst, idx)
    coh = float(np.mean(inst.app[ends, idx[ends]].astype(float) @ proto)) if proto is not None else 0.0
    ir, ic = 1.0, 0.0
    if inst.intensity is not None:
        mid = on[len(on) // 3: max(len(on) // 3 + 1, 2 * len(on) // 3)]
        ref = float(np.median(inst.intensity[mid, idx[mid], 0]))
        ir = float(np.mean(inst.intensity[ends, idx[ends], 0]) / max(ref, 1e-6))
        ic = float(np.mean(inst.intensity[ends, idx[ends], 2]) - np.median(inst.intensity[mid, idx[mid], 2]))
    return float(inst.mu[ends, idx[ends]].mean()), float(inst.sig_cal[ends, idx[ends]].mean()), coh, ir, ic


def sel_features(inst, idx, idx0, J=None, J0=None):
    J = evaluate(inst, idx) if J is None else J; J0 = evaluate(inst, idx0) if J0 is None else J0
    ex, ex0 = extent_of(idx), extent_of(idx0); on = np.nonzero(idx)[0]; on0 = np.nonzero(idx0)[0]
    vol, vol0 = inst.area[on, idx[on]].sum() / inst.G_hat, inst.area[on0, idx0[on0]].sum() / inst.G_hat
    em, es, ec, ei, eo = end_stats(inst, idx); dv_v = dice_vote(inst, idx0); v = dice_vote(inst, idx)
    return dict(dF=J[0] - J0[0], dLCB=J[1] - J0[1], dCOH=J[2] - J0[2], dANAT=J[3] - J0[3], F=J[0], LCB=J[1], COH=J[2], ANAT=J[3],
                d_first=ex[0] - ex0[0], d_last=ex[1] - ex0[1], d_first_mm=(ex[0] - ex0[0]) * inst.dz, d_last_mm=(ex[1] - ex0[1]) * inst.dz,
                n_slices=len(on), len_ratio=len(on) / max(len(on0), 1), vol_ratio=vol, dvol_ratio=vol - vol0,
                dice_to_dv=dice_between(inst, idx, idx0), dice_vote=v, dice_vote_dv=dv_v, d_dice_vote=v - dv_v,
                end_mu=em, end_sig=es, end_coh=ec, end_int=ei, end_contrast=eo, u_s=inst.u_s, risk=J[0] - J[1])


# ======================================================================================================================
# Picklable helpers: the notebooks run scans in parallel worker processes (joblib / loky), so an Instance must not hold
# closures over notebook objects
# ======================================================================================================================
ABLATIONS = dict(no_uncertainty=dict(uncertainty=False), raw_sigma=dict(calibrated=False), no_archive=dict(pareto=False),
                 fixed_rho=dict(adaptive_rho=False), single_pher=dict(multi_pher=False), no_diversity=dict(diversity=False),
                 fixed_ops=dict(aos=False), no_coherence=dict(coherence=False), no_anatomy=dict(anatomy=False),
                 no_ls=dict(local_search=False), no_exact=dict(exact_decoder=False), neutral=dict(heuristic="neutral"),
                 conservative=dict(heuristic="conservative"), explore=dict(heuristic="explore"))


class ShapePrior:
    """fx4's shape_term(area, first, last, dz) with the notebook's SHAPE_MU / SHAPE_V / SHAPE_E0 (identical formula)."""
    def __init__(self, mu, V, e0, pca_points, log_len_mean, log_len_std, dz):
        self.mu, self.V, self.e0 = np.asarray(mu, float), np.asarray(V, float), float(e0)
        self.n, self.m, self.s, self.dz = int(pca_points), float(log_len_mean), float(log_len_std), float(dz)

    def profile(self, a):
        a = np.asarray(a, float)
        x = np.interp(np.linspace(0, 1, self.n), np.linspace(0, 1, len(a)), a) if len(a) > 1 else np.full(self.n, a[0] if len(a) else 0.0)
        return x / max(x.max(), 1e-6)

    def __call__(self, area, first, last):
        z_len = (np.log((last - first + 1) * self.dz) - self.m) / self.s
        d = self.profile(np.asarray(area, float)[first:last + 1]) - self.mu
        e = float(((d - self.V.T @ (self.V @ d)) ** 2).sum())
        return 0.5 * min(e / (3 * self.e0), 1.0) + 0.5 * min(max(0.0, abs(z_len) - 1.0) ** 2, 1.0)


class TableIoU:
    """IoU of two outlines on the same slice, from a precomputed (L, nmax, nmax) table."""
    def __init__(self, S): self.S = np.asarray(S, np.float32)
    def __call__(self, t, a, b): return float(self.S[t, a, b])


# ======================================================================================================================
# Label-free outline descriptors (computed once per outline in Part A)
# ======================================================================================================================
def area_weights(n_in, n_out=64):
    """(n_out, n_in): share of input pixel i in output cell k when n_in pixels are resized to n_out cells (MedSAM resizes the
    whole slice to 1024 x 1024, so its 64 x 64 embedding grid covers the full H x W)."""
    edges = np.linspace(0, n_in, n_out + 1); W = np.zeros((n_out, n_in))
    for k in range(n_out):
        a, b = edges[k], edges[k + 1]
        for i in range(int(np.floor(a)), min(int(np.ceil(b)), n_in)):
            W[k, i] = max(0.0, min(b, i + 1) - max(a, i))
    return W


def appearance(emb, masks, Ry, Rx):
    """emb (C, 64, 64) MedSAM image embedding of one slice; masks (n, H, W) -> (n, C) unit vectors: mean embedding under the
    outline minus the slice's mean embedding (removes what every region of the slice shares)."""
    C = emb.shape[0]; E = np.asarray(emb, np.float32).reshape(C, -1)
    out = np.zeros((len(masks), C), np.float32)
    for i, m in enumerate(masks):
        w = (Ry @ np.asarray(m, np.float32) @ Rx.T).ravel(); s = w.sum()
        if s <= 0: continue
        v = E @ w / s - E.mean(1); n = np.linalg.norm(v)
        if n > 1e-9: out[i] = v / n
    return out


def intensity_stats(img2d, masks, ring=3):
    """(n, 3): median T2 intensity inside the outline, median in a ring of `ring` pixels around it, and inside - ring."""
    from scipy import ndimage
    out = np.zeros((len(masks), 3))
    for i, m in enumerate(masks):
        m = np.asarray(m, bool)
        if not m.any(): continue
        ys, xs = np.where(m); y0, y1 = max(ys.min() - ring - 1, 0), ys.max() + ring + 2; x0, x1 = max(xs.min() - ring - 1, 0), xs.max() + ring + 2
        mc, ic = m[y0:y1, x0:x1], img2d[y0:y1, x0:x1]
        rg = ndimage.binary_dilation(mc, iterations=ring) & ~mc
        inside = float(np.median(ic[mc])); outside = float(np.median(ic[rg])) if rg.any() else inside
        out[i] = inside, outside, inside - outside
    return out


# ======================================================================================================================
# The per-scan protocol (one call per scan in a worker process). Every arm starts from DV's answer and uses the same
# decoder, objective vector and archive rules; HV is computed on one box per scan with shared Monte-Carlo samples.
# ======================================================================================================================
SPEC_DEV = dict(budget=300, ua_seeds=10, rand_seeds=10, grid=True, full_grid=True, dvfp=True, ablations=True, abl_seeds=5, sa_seeds=5,
                sa_budget=1000, crops=True, crop_len=6, crop_top=3, crop_paths=20000, crop_budget=150, hv_samples=20000)
SPEC_SOURCE = dict(SPEC_DEV, grid=False, full_grid=False, dvfp=False, ablations=False, sa_seeds=0, crops=False)
SPEC_FINAL = dict(SPEC_DEV, ua_seeds=5, rand_seeds=5, full_grid=False, ablations=False, sa_seeds=0, crops=False)


def key_str(idx): return ",".join(str(int(x)) for x in idx)
def from_key(s): return np.array([int(x) for x in s.split(",")], int)


def _nd(points):
    P = np.asarray(points, float); keep = [i for i in range(len(P)) if not any(dominates(P[j], P[i]) for j in range(len(P)) if j != i)]
    return P[keep]


def scan_protocol(inst, ref_idx, spec, meta=None):
    """Runs every arm on one scan. Returns dict(runs=[...], cands=[...], crops=[...]) of plain-dict rows.
    runs: one row per (arm, seed): evaluations, time, HV, archive size, the archive's best F / J_sc and their true Dice, the
    archive's best true Dice (oracle), the fixed label-free pick (best J_sc).
    cands: UA and random-theta archive members with the selector's label-free features and their true Dice (labels are
    used only by the selector's training and by evaluation)."""
    import time
    meta = dict(meta or {}); ref_idx = np.asarray(ref_idx, int)
    J0 = evaluate(inst, ref_idx); d0 = true_dice(inst, ref_idx); k0 = key_str(ref_idx)
    arch = {}; runs = []; cands = []; crops = []
    def record(arm, seed, res, secs, evals):
        arch[(arm, seed)] = res
        Js = np.array([it["J"] for it in res]); sc = np.array([j_scalar(j) for j in Js]); dz = [true_dice(inst, it["idx"]) for it in res]
        iF, iS = int(np.argmax(Js[:, 0])), int(np.argmax(sc))
        runs.append(dict(meta, arm=arm, seed=seed, evals=evals, seconds=secs, n_archive=len(res), F_best=float(Js[iF, 0]),
                         Jsc_best=float(sc[iS]), dice_Fbest=dz[iF], dice_Jsc=dz[iS], dice_oracle=float(max(dz)), dice_dv=d0,
                         F_dv=float(J0[0]), Jsc_dv=j_scalar(J0), beats_dv_F=bool(Js[iF, 0] > J0[0] + 1e-9),
                         changed_Jsc=key_str(res[iS]["idx"]) != k0, key_Jsc=key_str(res[iS]["idx"])))
    def add_cands(arm, seed, res):
        seen = set()
        for it in res:
            k = key_str(it["idx"])
            if k in seen: continue
            seen.add(k); is_dv = k == k0
            f = sel_features(inst, it["idx"], ref_idx, it["J"], J0); d = true_dice(inst, it["idx"])
            cands.append(dict(meta, arm=arm, seed=seed, key=k, is_dv=is_dv, dice=d, dice_dv=d0, d_dice=d - d0, **f))
        if k0 not in seen:                      # DV is always a candidate (abstaining = keeping DV)
            f = sel_features(inst, ref_idx, ref_idx, J0, J0)
            cands.append(dict(meta, arm=arm, seed=seed, key=k0, is_dv=True, dice=d0, dice_dv=d0, d_dice=0.0, **f))
    B = spec["budget"]
    for s in range(spec["ua_seeds"]):
        t = time.time(); r = ua_moaco(inst, np.random.default_rng(s), ref_idx, budget=B)
        record("UA-MOACO", s, r["archive"], time.time() - t, r["evals"]); add_cands("UA-MOACO", s, r["archive"])
        runs[-1].update(rounds=r["rounds"], distinct=r["distinct"], rho_mean=float(np.mean(r["rho"])) if r["rho"] else np.nan)
    for s in range(spec["rand_seeds"]):
        t = time.time(); r = random_theta(inst, np.random.default_rng(100 + s), ref_idx, budget=B)
        record("random theta", s, r["archive"], time.time() - t, r["evals"]); add_cands("random theta", s, r["archive"])
    if spec["grid"]:
        t = time.time(); r = grid_theta(inst, ref_idx); record("coarse grid", 0, r["archive"], time.time() - t, r["evals"])
    if spec.get("full_grid", False):
        t = time.time(); r = full_grid(inst, ref_idx); record("full theta grid", 0, r["archive"], time.time() - t, r["evals"])
        runs[-1].update(distinct=r["distinct"])
    if spec["dvfp"]:
        t = time.time(); r = dv_fixed_point(inst, ref_idx); idx = r["idx"]
        record("DV fixed point (coherence)", 0, [dict(idx=idx, J=evaluate(inst, idx), key=tuple(idx.tolist()))], time.time() - t, r["evals"])
    if spec["ablations"]:
        for name, over in ABLATIONS.items():
            for s in range(spec["abl_seeds"]):
                t = time.time(); r = ua_moaco(inst, np.random.default_rng(s), ref_idx, budget=B, **over)
                record("abl: " + name, s, r["archive"], time.time() - t, r["evals"])
    for s in range(spec["sa_seeds"]):
        t = time.time(); r = sa_slices(inst, np.random.default_rng(200 + s), ref_idx, budget=spec["sa_budget"])
        record("slice SA (J_sc)", s, [dict(idx=r["idx"], J=evaluate(inst, r["idx"]), key=tuple(r["idx"].tolist()))], time.time() - t, r["evals"])
    # ---- hypervolume: one box per scan (all arms' points), shared samples -> paired comparisons between arms ----
    allP = np.array([it["J"] for res in arch.values() for it in res] + [J0])
    lo, hi = allP.min(0) - 1e-9, allP.max(0) + 1e-9
    Uu = np.random.default_rng(12345).uniform(size=(spec["hv_samples"], allP.shape[1]))
    hv0 = hv_mc([J0], lo, hi, Uu)
    for row in runs:
        row["hv"] = hv_mc(_nd([it["J"] for it in arch[(row["arm"], row["seed"])]]), lo, hi, Uu); row["hv_dv"] = hv0
    # ---- small exact instances (D5): windows around DV's first and last slice, top outlines per slice ----
    if spec["crops"]:
        ex = extent_of(ref_idx); n = spec["crop_len"]
        for end, (a, b) in (("first", (max(ex[0] - 1, 0), max(ex[0] - 1, 0) + n - 1)), ("last", (min(ex[1] + 1, inst.L - 1) - n + 1, min(ex[1] + 1, inst.L - 1)))):
            a, b = max(a, 0), min(b, inst.L - 1)
            if b - a + 1 < 3: continue
            sm = crop_instance(inst, a, b, top=spec["crop_top"]); bf = brute_force(sm, spec["crop_paths"])
            if bf is None or bf["idx"] is None: continue
            rs = dv_solve(sm, sm.mu, sm.G_hat)
            if rs is None: continue
            vals = dict(DV=j_scalar(evaluate(sm, rs)))
            for s in range(3):
                vals[f"UA-MOACO s{s}"] = max(j_scalar(it["J"]) for it in ua_moaco(sm, np.random.default_rng(s), rs, budget=spec["crop_budget"], pareto=False)["archive"])
                vals[f"random theta s{s}"] = max(j_scalar(evaluate(sm, it["idx"])) for it in random_theta(sm, np.random.default_rng(100 + s), rs, budget=spec["crop_budget"])["archive"])
                vals[f"slice SA s{s}"] = sa_slices(sm, np.random.default_rng(200 + s), rs, budget=spec["crop_budget"])["f"]
            for k, v in vals.items():
                crops.append(dict(meta, end=end, t0=a, t1=b, method=k.split(" s")[0], seed=k, opt=bf["f"], value=v, gap=bf["f"] - v, n_paths=bf["evals"]))
    return dict(runs=runs, cands=cands, crops=crops)


# ======================================================================================================================
# The learned risk-controlled selector (decision maker over the archive): predicts each candidate's Dice gain over DV
# from label-free features; switches only if the best predicted gain exceeds a margin chosen by nested
# leave-one-hospital-out; otherwise it keeps DV (abstains)
# ======================================================================================================================
SEL_MARGINS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.03]
SEL_HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)
SEL_TRAIN_ARM = "UA-MOACO"


def fit_selector(C, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    T = C[(C.arm == SEL_TRAIN_ARM) & (~C.is_dv)]
    return HistGradientBoostingRegressor(**SEL_HGB, random_state=seed).fit(T[SEL_FEATS].values, T["d_dice"].values)


def choose(C, model, margin):
    """One row per (scan, arm, seed): the switch decision and the resulting Dice (DV's when abstaining)."""
    import pandas as pd
    C = C.copy(); C["pred"] = model.predict(C[SEL_FEATS].values); C.loc[C.is_dv, "pred"] = -np.inf
    i = C.groupby(["scan", "arm", "seed"]).pred.idxmax(); b = C.loc[i].reset_index(drop=True)
    sw = (b.pred > margin).values
    out = b[["scan", "group", "arm", "seed", "dice_dv"]].copy()
    out["switched"] = sw; out["pred"] = np.where(np.isfinite(b.pred), b.pred, np.nan)
    out["dice"] = np.where(sw, b.dice, b.dice_dv); out["d_dice"] = out.dice - out.dice_dv
    dv_key = C[C.is_dv].groupby("scan").key.first()
    out["key"] = np.where(sw, b.key.values, b.scan.map(dv_key).values)
    return pd.DataFrame(out)


def _scan_mean(ch): return ch.groupby("scan").d_dice.mean().mean()


def pick_margin(C, groups, seed=0, margins=SEL_MARGINS):
    """Leave-one-group-out over `groups` (shifted hospitals in C): fit without the group, score each margin on it;
    margin with the best pooled mean gain (ties within 1e-4 -> the larger, more cautious margin)."""
    tot = {m: [] for m in margins}
    for g in groups:
        mdl = fit_selector(C[C.group != g], seed); Cg = C[(C.group == g) & (C.arm == SEL_TRAIN_ARM)]
        for m in margins:
            ch = choose(Cg, mdl, m); tot[m] += ch.groupby("scan").d_dice.mean().tolist()
    score = {m: float(np.mean(v)) for m, v in tot.items()}; best = max(score.values())
    return max(m for m in margins if score[m] >= best - 1e-4), score


def nested_loho(C, shifted, seed=0):
    """Outer leave-one-hospital-out over the shifted hospitals; the margin is chosen inside (inner LOHO over the remaining
    shifted hospitals). Source scans (group 'source') are always in the training data. Returns the held-out choices
    for every arm in C, and the margin chosen per outer fold."""
    import pandas as pd
    outs, margins = [], {}
    for h in shifted:
        tr = C[C.group != h]; m, _ = pick_margin(tr, [g for g in shifted if g != h], seed)
        mdl = fit_selector(tr, seed); ch = choose(C[C.group == h], mdl, m); ch["margin"] = m
        outs.append(ch); margins[h] = m
    return pd.concat(outs, ignore_index=True), margins


# ======================================================================================================================
# Statistics
# ======================================================================================================================
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def boot_ci(d, n=10000, seed=0):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0: return np.nan, np.nan
    m = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1); return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def cluster_boot_ci(d, groups, n=10000, seed=0):
    """Hospitals resampled with replacement (then all their scans): CI that respects clustering by hospital."""
    d, g = np.asarray(d, float), np.asarray(groups); u = np.unique(g); rng = np.random.default_rng(seed)
    idx = {k: np.where(g == k)[0] for k in u}; m = np.empty(n)
    for b in range(n):
        pick = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); m[b] = d[pick].mean()
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, k in enumerate(o): run = max(run, min(1.0, p[k] * (len(p) - i))); out[k] = run
    return out


def paired(a, b, groups=None, seed=0):
    """a - b per scan: mean, bootstrap CI, hospital-cluster CI, Wilcoxon and sign-test p, better / worse counts."""
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float); ok = np.isfinite(d); d = d[ok]
    lo, hi = boot_ci(d, seed=seed); out = dict(n=len(d), mean=float(d.mean()), ci_low=lo, ci_high=hi,
                                               better=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()))
    out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    nz = out["better"] + out["worse"]
    out["p_sign"] = float(stats.binomtest(out["better"], nz, 0.5, alternative="greater").pvalue) if nz else 1.0
    if groups is not None:
        out["cluster_ci_low"], out["cluster_ci_high"] = cluster_boot_ci(d, np.asarray(groups)[ok], seed=seed)
    return out


def friedman_nemenyi(wide):
    """wide: scans x methods (higher = better). Mean ranks (1 = best), Friedman p, Nemenyi critical difference."""
    from scipy import stats
    W = wide.dropna(); k, n = W.shape[1], W.shape[0]
    ranks = W.rank(axis=1, ascending=False).mean().sort_values()
    p = float(stats.friedmanchisquare(*[W[c].values for c in W.columns]).pvalue) if k >= 3 else np.nan
    cd = NEMENYI_Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * n)) if k in NEMENYI_Q05 else np.nan
    return ranks, p, cd
