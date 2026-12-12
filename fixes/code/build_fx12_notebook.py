"""
Builds fx12 (rules: fixes/FIXES_LOG.md, entry F21, written before any fx12 run):

  fixes/notebooks/fx12_prompt_dv_hybrid.ipynb   ants choose MedSAM2 prompts; their outlines join C3 and DV picks per slice

It reuses fx11's setup (DA5 proposer with the fallback window, C3, DV, V1 fitness, no nudging) and fx9's prompt space and
methods unchanged (via build_nic_notebooks). The only new code is the hybrid evaluator (HybridProblem) and the run/results cells.
Run from the repository root:   python fixes/code/build_fx12_notebook.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_nic_notebooks import (md, code, save, shared_setup, NIC_SET11, SCORE_DV, V1_CELL, FX11_SET,
                                 RUN_MEDSAM2_MULTI, PROMPTS9)

# fx11's V1 fitness and DV-answer helpers, verbatim
_a = FX11_SET.index("def v1_score(")
_b = FX11_SET.index("class NoisyTrue(")
_c = FX11_SET.index("def dv_mask(P):")
_d = FX11_SET.index("def dv_linear(P):")
V1_HELPERS = FX11_SET[_a:_b] + FX11_SET[_c:_d]
assert "def v1_score(" in V1_HELPERS and "def dv_mask(P):" in V1_HELPERS

FX12_TITLE = r"""
# PheroSAM-3D fixes, notebook 12: ants choose MedSAM2's prompts, the exact method (DV) picks the outlines (12 development scans)

**Rules:** `fixes/FIXES_LOG.md`, entry F21, written before running.

**Why:** fx11 showed that DV is effectively exact on the per-slice choice, so a nature-inspired method can only have a real job where no exact method exists: choosing **MedSAM2's prompts**. Here each part does what it is good at:
1. a search method (the ants, or a baseline) proposes a set of 1–5 prompts (fx9's 21-prompt space);
2. MedSAM2 runs with that set, and its outline on each window slice **joins the C3 candidates** (p̂ computed against C3, as fx9);
3. **DV** picks one outline or none per slice from the larger pool; **F of DV's answer** is the fitness of the set.

**Methods** (fx9's code, 30 MedSAM2 runs per method and scan, 5 seeds, every method tries the fair prompt first):
- prompt colony (ours);
- GA;
- (1+1)-EA;
- simulated annealing;
- random search.

Extra arm: the fx9-style prompt colony (fitness = MedSAM2's outline alone).

**References:**
- DV alone;
- DV + fair prompt (no search);
- MedSAM2 fair / vote;
- nnU-Net DA5;
- DV with the true score (labels);
- the perfect choice (labels);
- the best tried set (labels).

**Rules (F21):**
- **R1:** hybrid colony − DV alone (gate).
- **R2:** hybrid colony − DV + fair prompt (gate).
- **R3:** hybrid colony − hybrid random search (≥ +0.01, CI above 0).

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs: `v1-1-taskb1`, `nic-ph2-step1` and the finished **fx6** notebook (as fx11).
- Save & Run All.
- **Time:** not measured. My estimate is 3–4 h (fx9: 2.3 h for 5 methods × 5 seeds). The 11 h guard stops new work in time.
- Send back the saved notebook and the folder `fx12_hybrid/`.
"""

FX12_SET = V1_HELPERS + r"""
import zlib
class CachedRunner:
    '''One MedSAM2 run per distinct prompt set, shared by every method, seed and both evaluators (masks kept compressed).'''
    def __init__(self, run): self.run, self.cache, self.calls = run, {}, 0
    def __call__(self, prompts):
        key = tuple((int(z), tuple(int(round(x)) for x in b)) for z, b in sorted(prompts, key=lambda p: (int(p[0]), tuple(p[1]))))
        if key not in self.cache:
            m, st = self.run(prompts); self.calls += 1
            self.cache[key] = (zlib.compress(np.packbits(m).tobytes()), m.shape, st)
        z, shape, st = self.cache[key]
        return np.unpackbits(np.frombuffer(zlib.decompress(z), np.uint8))[:int(np.prod(shape))].reshape(shape).astype(bool), st

class HybridProblem:
    '''fx12 (F21): a prompt set's MedSAM2 outlines join the C3 candidates and DV picks one outline (or none) per slice.
    Same interface as fx9's PromptProblem (prompts, valid, eval -> dict(F, ids, dice)), so fx9's methods run unchanged.'''
    def __init__(self, P, prompts, runner):
        self.P, self.prompts, self.runner, self.cache = P, prompts, runner, {}
        self.base = ([list(c) for c in P.cand_ids], [list(c) for c in P.cand_boxes], [list(c) for c in P.cand_src], P.n.copy(), P.nmax)
    def valid(self, s): return 1 <= len(s) <= MAX_SET9 and len({self.prompts[i]["z"] for i in s}) == len(s)
    def _restore(self):
        P = self.P; ci, cb, cs, n, nmax = self.base
        P.cand_ids, P.cand_boxes, P.cand_src = [list(c) for c in ci], [list(c) for c in cb], [list(c) for c in cs]
        P.n, P.nmax = n.copy(), nmax; P.rebuild(); build_dv(P); P.inner_cache = {}
    def eval(self, s):
        key = tuple(sorted(s))
        if key not in self.cache:
            P = self.P; mask, st = self.runner([(self.prompts[i]["z"], self.prompts[i]["box"]) for i in key]); new = {}
            for t, d in enumerate(P.d_of):
                if mask[d].any():
                    new[t] = len(P.recs); P.recs.append(MaskRec(mask[d], st[d], st[d], P.prob[d]))
            P.scorer.predict(list(new.items()))            # p_hat against the C3 pool (neighbours and rank base), as fx9 / V1
            try:
                for t, r in new.items():
                    P.cand_ids[t].append(r); P.cand_boxes[t].append(bbox(mask[P.d_of[t]], 0, (P.H, P.W)))
                    P.cand_src[t].append("prompt")
                P.n = np.array([len(c) for c in P.cand_ids]); P.nmax = int(P.n.max())
                P.rebuild(); build_dv(P); P.inner_cache = {}
                path = dv_idx(P); path = np.zeros(P.L, int) if path is None else path
                ids = P.resolve(path[None])[0]; F = float(P.fitness(ids[None])[0])
            finally:
                self._restore()
            self.cache[key] = dict(F=F, ids=ids, dice=dice3d(P.ids_to_mask(ids), P.gt), n_new=len(new),
                                   n_used=int(sum(1 for t, r in enumerate(ids) if r and r == new.get(t))))
        return self.cache[key]

HYB = {f"hybrid: {k}": v for k, v in PROMPT_METHODS.items()}          # fx9's five methods with the hybrid fitness
H_OURS, H_RS, FX9_OURS = f"hybrid: {P_OURS}", "hybrid: random search", f"fx9-style: {P_OURS} (MedSAM2 outline alone)"
print("fx12 ready |", len(HYB), "hybrid methods + the fx9-style colony | budget", BUDGET9, "MedSAM2 runs per method, seeds", SEEDS9)
"""

RUN12 = r"""
t0 = time.time(); ROWS12, REFS12 = [], []; STOPPED = False
for k in interleave(dev_list):
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]
    v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"]); sp = P.spacing; n0 = len(P.recs)
    def add_ref(lab, m, F=np.nan): REFS12.append(dict(site=k[0], case=k[1], label=lab, F=F, **measures(m, P.gt, sp)))
    TrueScore().attach(P); add_ref("DV, true score (labels)", *dv_mask(P))
    add_ref("perfect per-slice choice (C3, labels)", P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]))
    v1_score(0.0).attach(P); add_ref("DV alone (C3, exact)", *dv_mask(P))
    zero = np.zeros(P.gt.shape, bool)
    add_ref("MedSAM2 fair (B3)", M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else zero)
    add_ref("MedSAM2, 3 key slices (vote)", (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else zero)
    add_ref("nnU-Net DA5 alone", v["da5"] > 0.5)
    prompts, fair = make_prompts9(v, P); runs_used = 0
    if prompts:
        RUN = CachedRunner(prompt_runner(v)); HP = HybridProblem(P, prompts, RUN); PP = PromptProblem(P, prompts, RUN)
        f0 = HP.eval((fair,)); add_ref("DV + fair prompt (no search)", P.ids_to_mask(f0["ids"]), f0["F"])
        arms = [(name, fn, HP) for name, fn in HYB.items()] + [(FX9_OURS, prompt_colony, PP)]
        for name, fn, prob in arms:
            ta = time.time()
            for sd in SEEDS9:
                if not time_left(): STOPPED = True; break
                tm = time.time(); B = fn(prob, np.random.default_rng(sd), fair); best = prob.eval(B.best)
                ROWS12.append(dict(site=k[0], case=k[1], method=name, seed=sd, **measures(P.ids_to_mask(best["ids"]), P.gt, sp), F=best["F"],
                                   set=str([(prompts[i]["frac"], prompts[i]["src"]) for i in B.best]), size=len(B.best),
                                   prompt_outlines_used=best.get("n_used", np.nan), dice_max_seen=max(x[2] for x in B.traj),
                                   runs_used=BUDGET9 - B.left, seconds=time.time() - tm))
            print(f"   {k[0]} {k[1]} | {name}: {time.time() - ta:.0f} s | {RUN.calls} MedSAM2 runs so far | RAM {ram_gb():.1f} GB", flush=True)
            if STOPPED: break
        add_ref("best tried set by true Dice (hybrid, limit)", P.ids_to_mask(max(HP.cache.values(), key=lambda r: r["dice"])["ids"]))
        runs_used = RUN.calls; del HP, PP, RUN
    else:
        print(f"   {k[0]} {k[1]}: no prompts (empty lead map)")
    trim(P, n0); v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(ROWS12).to_csv(OUT / "methods_per_run.csv", index=False); pd.DataFrame(REFS12).to_csv(OUT / "references_per_scan.csv", index=False)
    R = pd.DataFrame([x for x in ROWS12 if (x["site"], x["case"]) == k]); rd = {x["label"]: x["dice"] for x in REFS12 if (x["site"], x["case"]) == k}
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s, {runs_used} MedSAM2 runs | DV alone {rd['DV alone (C3, exact)']:.3f} | "
          + (" | ".join(f"{m.replace('hybrid: ', '')} {g.dice.mean():.3f}" for m, g in R.groupby("method")) if len(R) else "no prompt runs"), flush=True)
    if STOPPED: print(f"STOPPED by the {MAX_HOURS} h guard"); break
ROWS12, REFS12 = pd.DataFrame(ROWS12), pd.DataFrame(REFS12)
print(f"Runs done in {(time.time() - t0) / 60:.1f} min")
"""

RESULTS12 = r"""
pd.set_option("display.width", 260)
ALL = list(HYB) + [FX9_OURS]; n_exp = len(ALL) * len(SEEDS9) * len(dev_list); COMPLETE = len(ROWS12) == n_exp
if not COMPLETE: print(f"WARNING: {len(ROWS12)} of {n_exp} runs: the rules below are not final")
scan = pd.concat([ROWS12.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                  REFS12[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB = method_table(scan).join(ROWS12.groupby("method").agg(set_size=("size", "mean"), prompt_outlines_used=("prompt_outlines_used", "mean"),
                                                           seconds=("seconds", "mean"), over_opt=("dice_max_seen", "mean")))
TAB["over_opt"] = TAB.over_opt - TAB.dice
TAB = TAB.sort_values("dice", ascending=False); print(TAB.round(3).to_string())
wide = scan.pivot_table(index=["site", "case"], columns="label", values="dice").dropna(subset=[H_OURS])
CMP = compare(wide, H_OURS); print("\nHybrid colony minus each method / reference:"); print(CMP.round(4).to_string(index=False))
R1 = gate(CMP, "DV alone (C3, exact)", len(wide))
R2 = gate(CMP, "DV + fair prompt (no search)", len(wide))
R3 = gate(CMP, H_RS, len(wide), need_better=False)
print(f"R1 (hybrid colony beats DV alone): {'PASSED' if R1 else 'NOT PASSED'}")
print(f"R2 (searching prompts beats adding the fair prompt): {'PASSED' if R2 else 'NOT PASSED'}")
print(f"R3 (colony beats random search): {'PASSED' if R3 else 'NOT PASSED'}")
w = wide[list(HYB)].dropna(); ranks = w.rank(axis=1, ascending=False).mean().sort_values()
fp = stats.friedmanchisquare(*[w[c] for c in HYB]).pvalue if len(w) >= 2 else np.nan
print(f"Friedman (5 hybrid methods): p = {fp:.4g} | mean ranks: " + ", ".join(f"{m} {r:.2f}" for m, r in ranks.items()))

# F21: the final "ours" system for the F18 amendment
m_h, m_9, m_dv = wide[H_OURS].mean(), wide[FX9_OURS].mean(), wide["DV alone (C3, exact)"].mean()
FINAL = ("hybrid (fx12)" if (R1 and m_h >= m_9) else "prompt search alone (fx9 style)" if m_9 > m_dv else "DV")
print(f"\nMeans: hybrid colony {m_h:.3f} | fx9-style colony {m_9:.3f} | DV alone {m_dv:.3f} -> final system for fx10 (F21): {FINAL}")

TAB.to_csv(OUT / "fx12_methods.csv"); CMP.to_csv(OUT / "fx12_comparisons.csv", index=False)
info = dict(task="fixes fx12: prompts by search, DV inside (rules F21)", complete=COMPLETE, r1=R1, r2=R2, r3=R3, final_system=FINAL,
            means=dict(hybrid_colony=m_h, fx9_style_colony=m_9, dv_alone=m_dv), friedman_p=fp, ranks=ranks.to_dict(),
            budget_runs=BUDGET9, seeds=SEEDS9, methods=TAB.reset_index().to_dict("records"), comparisons=CMP.to_dict("records"),
            medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1))
(OUT / "fx12_info.json").write_text(json.dumps(info, indent=1, default=str))
(OUT / "summary.md").write_text("# Fixes fx12: prompts by search, DV inside, 12 development scans (rules: FIXES_LOG F21)\n\n"
    f"- R1 (hybrid colony vs DV alone): {'PASSED' if R1 else 'NOT PASSED'}\n- R2 (vs DV + fair prompt): {'PASSED' if R2 else 'NOT PASSED'}\n"
    f"- R3 (colony vs random search): {'PASSED' if R3 else 'NOT PASSED'}\n- Final system for fx10: **{FINAL}**\n"
    f"- Friedman p = {fp:.4g}, ranks {ranks.round(2).to_dict()}\n\n" + TAB.round(3).to_string() + "\n\n" + CMP.round(4).to_string(index=False),
    encoding="utf-8")
print(f"Done in {info['minutes']} min on {DEVICE}")
"""

if __name__ == "__main__":                    # fx10's builder imports the pieces above without rewriting fx12
    setup = shared_setup(FX12_TITLE, "fx12_hybrid", nic_set=NIC_SET11, score=SCORE_DV,
                         score_title="## 13 · Part B: the new score F, the shape prior and **DV** (fx4, unchanged), and the precision model V0")
    save(setup + [
        md("## 14 · The V1 precision model (adopted in F16) and the true-Dice score"), code(V1_CELL),
        md("## 15 · MedSAM2 with several prompts at once (fx5, unchanged)"), code(RUN_MEDSAM2_MULTI),
        md("## 16 · fx9's prompts, cached evaluator and five methods (unchanged)"), code(PROMPTS9),
        md("## 17 · fx12: V1 fitness and DV answer (fx11), the shared MedSAM2 cache and the hybrid evaluator"), code(FX12_SET),
        md("## 18 · Runs on the 12 development scans"), code(RUN12),
        md("## 19 · Results, the F21 rules and the final system for fx10"), code(RESULTS12)],
        "fx12_prompt_dv_hybrid.ipynb")
