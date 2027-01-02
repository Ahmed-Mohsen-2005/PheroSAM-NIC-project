"""Builds every notebook after J1 (j1c, j1d, m1, m2, j4a-e, j5a-g, j6a-e, j7, n1-n3, a1). Run from the repo root: python journal/code/build_notebooks.py
J0 and J1 already ran, so they are not rebuilt here (build_j_notebooks.py made them)."""
import json
from pathlib import Path
HERE = Path(__file__).parent; NB = HERE.parent / "notebooks"
def src(n): return ("code", "%%writefile " + n + "\n" + (HERE / n).read_text(encoding="utf-8"))

def save(name, cells):
    out = [dict(cell_type=k, metadata={}, source=t.strip("\n"), **({} if k == "markdown" else dict(execution_count=None, outputs=[]))) for k, t in cells]
    for i, c in enumerate(out): c["id"] = f"c{i}"
    NB.mkdir(exist_ok=True); (NB / name).write_text(json.dumps(dict(cells=out, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5), indent=1, ensure_ascii=False), encoding="utf-8")

GPU = ("code", "!nvidia-smi -L || echo 'No GPU: Settings > Accelerator > GPU T4 x2'\n%pip install -q nibabel gdown scikit-image optuna")
CPU = ("code", "%pip install -q nibabel gdown scikit-image")
def head(title, what, inputs, time, gpu="GPU T4 x2"):
    return ("markdown", f"# {title}\n\n{what}\n\n**Run on Kaggle:** Accelerator **{gpu}**, Internet **On**, then Save & Run All.\n\n**Inputs (Add Input > Notebooks):** {inputs}\n\n**Time (estimate):** {time}")
def setup(out, smoke=True, extra=""):
    s = "SMOKE = True            # True = quick check first (a few minutes), then set False\n" if smoke else "SMOKE = False\n"
    return ("code", s + f"""import json, os
from pathlib import Path
from jobs import *
OUT = Path("{out}" + ("_smoke" if SMOKE else "")); OUT.mkdir(exist_ok=True); resume(OUT); C = dict(out=str(OUT), smoke=SMOKE)
{extra}""")
DATA = ("code", 'from jdata import *\npd.set_option("display.width", 220); test_metrics(); T = build_cache(); print(T.groupby("site").size().to_dict(), f"| cache ready after {hours() * 60:.1f} min")')
NETS = [src("jobs.py"), src("jdata.py"), src("shifts.py"), src("wnet.py")]
MAIN = 'from jdata import *\nMAIN = "W + decoder (main)"\ndef verdict(ok): return "PASSED" if ok else "NOT PASSED"\ndef line(c): return f"{c[\'diff\']:+.4f} [{c[\'lo\']:+.4f}, {c[\'hi\']:+.4f}], better on {c[\'better\']} of {c[\'scans\']} scans and {c[\'hospitals_better\']} of {c[\'hospitals\']} hospitals"\n'

# ------------------------------------------------------------------ J1c
save("j1c_thickness.ipynb", [head("J1c: read thin slices with a step", "The networks count slices, not millimetres. In I2CVB and BIDMC the slices are thin, so U3 sees only part of the gland. Here thin slices are read with a step of 2 or 3, so every network sees 3-4.4 mm between neighbours. Nothing else changes.\n\n**Rule: log entry F29.** The last cell applies it and copies the winning models to `base/`, which J4 uses.",
    "the finished **J1 run 3** (the full W-Net run: `j1_out/`).", "smoke 10 min; full about 2.5 h."), GPU, *NETS,
  setup("j1c_out", extra='C.update(mm=True, **(dict(it=dict(u1=40, u2=40, u3=40)) if SMOKE else {})); os.environ["J_CFG"] = json.dumps(C)\nOLD = find("scores_f0.csv", "J1 run 3 (W-Net, SMOKE = False)"); print("J1 results:", OLD)'), DATA,
  ("code", """
folds = [2] if SMOKE else [0, 1, 2]; stages = ["u3", "u2", "u1"]          # fold 2 hides I2CVB, the thin-slice hospital
print("slices to jump:", T.assign(step=[3 if z < 1.4 else 2 if z < 2.34 else 1 for z in T.sz]).groupby("site").step.unique().to_dict())
ok = run_jobs("wnet.py", [["train", "--stage", s, "--fold", f] for s in stages for f in folds if not (OUT / f"{s}_f{f}.pt").exists()], OUT)
ok = ok and run_jobs("wnet.py", [["test", "--fold", f] for f in folds if not (OUT / f"scores_f{f}.csv").exists()], OUT)"""),
  ("code", MAIN + """
new = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("scores_f*.csv"))]); new = new[new.method == MAIN]; old = pd.concat([pd.read_csv(OLD / f"scores_f{f}.csv") for f in folds]); old = old[old.method == MAIN]
keys = ["P1", "P2", "false_slices", "missed_slices", "hd95"]; print("J1"); print(old.groupby("site")[keys].mean().round(3).to_string()); print("\\nJ1c"); print(new.groupby("site")[keys].mean().round(3).to_string())
print("\\nHospital mean  J1 ", hospital_mean(old).round(4).to_dict(), "\\nHospital mean  J1c", hospital_mean(new).round(4).to_dict())
if SMOKE: use_mm = True; print("SMOKE RUN: these numbers mean nothing. Set SMOKE = False.")
else:
    thin = ["I2CVB", "BIDMC"]; a = compare(new[new.site.isin(thin)], old[old.site.isin(thin)], "P1"); b = hospital_mean(new[~new.site.isin(thin)]).P2 - hospital_mean(old[~old.site.isin(thin)]).P2
    use_mm = bool(a["diff"] >= .01 and a["lo"] > 0 and b >= -.01); print("\\n(a) P1 on I2CVB + BIDMC:", line(a)); print(f"(b) P2 on the other four hospitals: {b:+.4f}"); print("Rule F29:", "ADOPT J1c" if use_mm else "KEEP J1")
if ok:
    B = OUT / "base"; B.mkdir(exist_ok=True); [shutil.copy(p, B / p.name) for p in (OUT if use_mm else OLD).glob("u?_f?.pt")]; (B / "base.json").write_text(json.dumps(dict(mm=use_mm))); (new if use_mm else old).to_csv(B / "base_scores.csv", index=False); print("base for J4:", sorted(p.name for p in B.iterdir()))""")])

# ------------------------------------------------------------------ J1d
save("j1d_mirror.ipynb", [head("J1d: the correct mirror", "The scans are stored sideways, so the random mirror swapped front and back of the body. Here it swaps left and right. Nothing else changes.\n\n**Rule: log entry F35.** The last cell applies it and copies the winning models to `base/`. **From now on, J4 uses J1d as Input instead of J1c, whichever wins.**",
    "the finished **J1c** (full run), and your scans dataset if Google Drive blocks the download.", "smoke 10 min; full about 2.5 h."), GPU, *NETS,
  setup("j1d_out", extra='OLD = find("base.json", "J1c (SMOKE = False)"); OLDSET = net_settings(json.loads((OLD / "base.json").read_text())); assert OLDSET["flip"] == "x", "Add J1c as Input, not J1d"\nC.update(OLDSET, flip="y", **(dict(it=dict(u1=40, u2=40, u3=40)) if SMOKE else {})); os.environ["J_CFG"] = json.dumps(C); print("J1c models:", OLD, OLDSET)'), DATA,
  ("code", """
folds = [2] if SMOKE else [0, 1, 2]; stages = ["u3", "u2", "u1"]
ok = run_jobs("wnet.py", [["train", "--stage", s, "--fold", f] for s in stages for f in folds if not (OUT / f"{s}_f{f}.pt").exists()], OUT)
ok = ok and run_jobs("wnet.py", [["test", "--fold", f] for f in folds if not (OUT / f"scores_f{f}.csv").exists()], OUT)"""),
  ("code", MAIN + """
assert ok, "Not finished: add this output as Input and run again"
new = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("scores_f*.csv"))]); new = new[new.method == MAIN]; old = pd.read_csv(OLD / "base_scores.csv"); old = old[old.method == MAIN]
keys = ["P1", "P2", "false_slices", "missed_slices", "hd95"]; print("J1c"); print(old.groupby("site")[keys].mean().round(3).to_string()); print("\\nJ1d"); print(new.groupby("site")[keys].mean().round(3).to_string())
print("\\nHospital mean  J1c", hospital_mean(old).round(4).to_dict(), "\\nHospital mean  J1d", hospital_mean(new).round(4).to_dict())
if SMOKE: use = True; print("SMOKE RUN: these numbers mean nothing. Set SMOKE = False.")
else:
    assert len(new) == len(old) == 116, "Every scan must be there"
    d = hospital_mean(new) - hospital_mean(old); c1, c2 = compare(new, old, "P1"), compare(new, old, "P2"); use = bool(d.P2 >= 0 and d.P1 >= -.005)
    print(f"\\n(a) P2, hospital mean: {d.P2:+.4f} (needs >= 0)\\n(b) P1, hospital mean: {d.P1:+.4f} (needs >= -0.005)"); print("P2 scan by scan:", line(c2)); print("P1 scan by scan:", line(c1))
    print("Rule F35:", "ADOPT J1d. Run J4a again, with J1d as Input" if use else "KEEP J1c. The old J4a stays valid"); print("May we write 'the correct mirror improves Dice'?", "yes" if c2["lo"] > 0 else "no")
B = OUT / "base"; B.mkdir(exist_ok=True); [shutil.copy(p, B / p.name) for p in (OUT if use else OLD).glob("u?_f?.pt")]; (B / "base.json").write_text(json.dumps(dict(OLDSET, flip="y" if use else "x"))); (new if use else old).to_csv(B / "base_scores.csv", index=False); print("base for J4:", sorted(p.name for p in B.iterdir()))""")])

# ------------------------------------------------------------------ M1: measure the room before building anything (F37)
save("m1_headroom.ipynb", [head("M1: how much room is there, and is the search hard?", "No training. It reads the probability maps of J1c and asks two questions before we build a new algorithm:\n\n1. **Room:** how much better could a perfect choice of the fusion be?\n2. **Search:** does random search already find the good settings?\n\n**Rule: log entry F37.** The last cell prints the decision.",
    "the finished **J1c** (full run), and your scans dataset if Google Drive blocks the download.", "smoke 6 min; full about 30 min."), GPU, *NETS, src("tune.py"),
  setup("m1_out", extra="EVALS, POOL, SEEDS = (60, 60, 1) if SMOKE else (600, 1000, 3)"), DATA,
  ("code", MAIN + """
from tune import *
prob = {tuple(p.stem.split("_", 1)): p for p in IN.rglob("j1c_out/prob/*.npz")}; assert prob, "Add Input > Notebooks > J1c (SMOKE = False)"
Y = np.load(CACHE / "Y.npy", mmap_mode="r"); rows = [r for r in T.itertuples() if (r.site, r.case) in prob]; print(len(rows), "scans with maps"); assert SMOKE or len(rows) == 116
if SMOKE: rows = [r for i, r in enumerate(rows) if sum(q.site == r.site for q in rows[:i]) < 3]                 # 3 scans per hospital
data = [small(np.load(prob[r.site, r.case])["q"].astype(np.float32) / 255, np.asarray(Y[r.first:r.first + r.n])) for r in rows]; site = np.array([r.site for r in rows]); sites = sorted(set(site)); print(f"maps ready after {hours() * 60:.0f} min")

def scans(ks): return Scans([data[i][0] for i in ks], [data[i][1] for i in ks])
def areas(S, m):
    \"\"\"Per slice: pixels that hit the prostate, pixels of the mask, pixels of the prostate.\"\"\"
    return [v.sum((1, 2)).cpu().numpy().astype(float) for v in (m * S.Y, m.float(), S.Y)]
def dices(S, m):
    \"\"\"P1 and P2 of every scan.\"\"\"
    h, a, y = areas(S, m); add = lambda v: np.bincount(S.s.cpu().numpy(), v, S.n); return 2 * add(h) / np.maximum(add(a * (y > 0)) + add(y), 1e-6), 2 * add(h) / np.maximum(add(a) + add(y), 1e-6)
ALL = scans(range(len(rows))); level = {"now": dices(ALL, ALL.masks(START))}
full = pd.concat([pd.read_csv(p) for p in {q.parent.parent for q in prob.values()}.pop().glob("scores_f*.csv")]); full = full[full.method == MAIN]
print("now, full size:", hospital_mean(full).round(4).to_dict(), "| now, small maps:", {k: round(np.mean([v[site == h].mean() for h in sites]), 4) for k, v in zip(("P1", "P2"), level["now"])}, "(they should be close)")"""),
  ("markdown", "## Ceilings: what a perfect choice would give (they use the labels)"),
  ("code", """
rng = np.random.default_rng(0); pool = np.vstack([START, rng.uniform(LO, HI, (POOL - 1, len(KEYS)))])
D = np.array([dices(ALL, ALL.masks(x)) for x in pool]); D1, D2 = D[:, 0], D[:, 1]      # settings x scans
level["now, false slices removed"] = level["now"][0], level["now"][0]                                         # P2 without false slices = P1

sid = ALL.s.cpu().numpy(); C = []
for w in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]):                                                       # 20 masks for every slice: 4 mixes x 5 thresholds
    for shift in (-1.5, -.75, 0, .75, 1.5): C.append(areas(ALL, ALL.masks(np.array([*w, 1, shift, 0, 0, 0.]))))
C = np.array(C); H, A, G = np.vstack([C[:, 0], 0 * sid]), np.vstack([C[:, 1], 0 * sid]), C[0, 2]; p1, p2 = np.zeros(len(rows)), np.zeros(len(rows))      # last row = empty slice
for k in range(len(rows)):
    z = np.where(sid == k)[0]; lam = 0.
    for _ in range(50):                                                                                       # exact: best sum of 2 * hit - lam * area, slice by slice
        c = (2 * H[:, z] - lam * A[:, z]).argmax(0); new = 2 * H[c, z].sum() / max(A[c, z].sum() + G[z].sum(), 1e-6)
        if abs(new - lam) < 1e-9: break
        lam = new
    p1[k], p2[k] = 2 * H[c, z].sum() / max((A[c, z] * (G[z] > 0)).sum() + G[z].sum(), 1e-6), lam
level["best candidate per slice"] = p1, p2; print(f"[{hours():.2f} h] ceilings done")"""),
  ("markdown", "## Without labels: a simple search, and picking by agreement"),
  ("code", """
for a in ("simple", "agreement"): level[a] = np.zeros(len(rows)), np.zeros(len(rows))
log, found, t0 = [], [], time.time()
for h in sites:
    ks, te = np.where(site != h)[0], np.where(site == h)[0]
    S, V = scans(ks), scans(te); w = np.array([1 / (site[ks] == site[j]).sum() for j in ks]); w = w / w.mean()
    for seed in range(SEEDS):
        res = {how: tune(lambda x: dices(S, S.masks(x))[1] * w, how, EVALS, [70 + SITES.index(h), seed]) for how in ("random", "gsk", "de")}; log += [dict(hidden=h, seed=seed, how=k, tuning_score=v[1]) for k, v in res.items()]; found += [v[0] for v in res.values()]
        if seed == 0:
            for q, v in zip(level["simple"], dices(V, V.masks(res["random"][0]))): q[te] = v
    top = pool[np.argsort(-(D2[:, ks] * w).mean(1))[:min(100, POOL // 3)]]; M = torch.stack([V.masks(x) for x in top]); d = np.array([dices(V, m) for m in M])      # good settings of the other hospitals
    for j, k in enumerate(te):
        m = M[:, V.s == j].flatten(1).float(); both, a = m @ m.T, m.sum(1); c = int((2 * both / (a[:, None] + a[None]).clamp(min=1)).mean(1).argmax())             # the mask that agrees most with the others
        level["agreement"][0][k], level["agreement"][1][k] = d[c, 0, j], d[c, 1, j]
    print(f"[{hours():.2f} h] hidden {h}:", {k: round(v[1], 4) for k, v in res.items()}, flush=True)
L = pd.DataFrame(log); L.to_csv(OUT / "search.csv", index=False)
F = np.array([dices(ALL, ALL.masks(x)) for x in found]); D1, D2 = np.vstack([D1, F[:, 0]]), np.vstack([D2, F[:, 1]]); b, i = D2.argmax(0), np.arange(len(rows)); level["best setting per scan"] = D1[b, i], D2[b, i]      # the ceiling also gets every setting that a search found
if SMOKE: print(f"EXPECTED full run: about {(time.time() - t0) / (6 * 3 * 60) * (6 * 3 * 3 * 600) * 116 / len(rows) / 60 + 10:.0f} min (at most)")"""),
  ("code", """
order = ["now", "simple", "agreement", "now, false slices removed", "best setting per scan", "best candidate per slice"]
R = pd.concat([pd.DataFrame(dict(level=a, site=site, case=[r.case for r in rows], P1=level[a][0], P2=level[a][1])) for a in order]); R.to_csv(OUT / "levels.csv", index=False)
H = R.groupby(["level", "site"])[["P1", "P2"]].mean(); m = H.groupby("level").mean().loc[order]; print("Hospital mean. The last three levels use the labels: they are ceilings, not methods."); print(m.round(4).to_string()); print("\\nP2 per hospital"); print(H.P2.unstack().loc[order].round(3).to_string())
one = lambda a: R[R.level == a]; print("\\nsimple - now (P2):", line(compare(one("simple"), one("now")))); print("agreement - simple (P2):", line(compare(one("agreement"), one("simple"))))
print("\\nSearch with the same number of evaluations (tuning score)"); s = L.pivot_table(index=["hidden", "seed"], columns="how", values="tuning_score"); print(s.groupby("hidden").mean().round(4).to_string())
room = m.P2["best setting per scan"] - m.P2["simple"]; hard = max(s.gsk.mean(), s.de.mean()) - s.random.mean(); a, b = room >= .02, hard >= .005
print(f"\\n(a) room: {room:+.4f} (needs >= 0.02)\\n(b) best of GSK and DE - random: {hard:+.4f} (needs >= 0.005)")
print("Rule F37:", "SMOKE RUN, no decision" if SMOKE else "LEAVE FUSION: there is too little to gain" if not a else "NO NEW SEARCH HERE: there is room, but random search is enough. The open problem is a better label-free score" if not b else "BUILD: there is room and the search is hard")""")])

# ------------------------------------------------------------------ M2: nature-inspired search trains the score (F40)
save("m2_score.ipynb", [head("M2: can a nature-inspired search train a better score?", "M1 showed that the missing piece is a score that knows, without labels, which mask is good. Here a very small network (162 weights) scores 20 candidate masks per slice, and the exact decoder picks the best 3D result. The question is **how to train that network**:\n\n- nature-inspired: GSK, DE, CMA-ES, which only see the final Dice;\n- rivals: random search, squared error, gradients through a smoothed decoder, and trees.\n\nEvery hospital is hidden once. All choices (method, penalty) are made on the other five hospitals.\n\n**Rule: log entry F40.** The last cell prints the decision.",
    "the finished **J1c** (full run), and your scans dataset if Google Drive blocks the download.", "smoke 10 min; full 1-2 h. The smoke run prints a better estimate."), GPU, *NETS, src("tune.py"), src("score.py"),
  setup("m2_out", extra="EVALS, STEPS, SEEDS, REGS = (300, 40, 1, 2) if SMOKE else (12000, 600, 3, 3)"), DATA,
  ("code", MAIN + """
from tune import *
from score import *
prob = {tuple(p.stem.split("_", 1)): p for p in IN.rglob("j1c_out/prob/*.npz")}; assert prob, "Add Input > Notebooks > J1c (SMOKE = False)"
Y = np.load(CACHE / "Y.npy", mmap_mode="r"); rows = [r for r in T.itertuples() if (r.site, r.case) in prob]; print(len(rows), "scans with maps"); assert SMOKE or len(rows) == 116
if SMOKE: rows = [r for i, r in enumerate(rows) if sum(q.site == r.site for q in rows[:i]) < 3]                 # 3 scans per hospital
data = [small(np.load(prob[r.site, r.case])["q"].astype(np.float32) / 255, np.asarray(Y[r.first:r.first + r.n])) for r in rows]; site = np.array([r.site for r in rows]); sites = sorted(set(site))
B = Bank(Scans([d[0] for d in data], [d[1] for d in data])); del data; print(f"bank ready after {hours() * 60:.0f} min: {len(B.s)} slices x 20 masks x {NF} signs, {NW} weights")
plain = torch.full((1, len(B.s)), PLAIN, device=DEV); now = [v[0].cpu().numpy() for v in dices(B, plain, (B.A[:, PLAIN] > 0).float()[None])]                  # the current system on the same small maps
zero = test(B, lambda c: predict(c, torch.zeros(1, NW, device=DEV), norm_of(B))); mean = lambda v: round(float(np.mean([v[site == h].mean() for h in sites])), 4)
print("now: P1", mean(now[0]), "P2", mean(now[1]), "(M1 printed 0.8894 and 0.8690) | untrained score: P1", mean(zero[0]), "P2", mean(zero[1]))"""),
  ("markdown", "## Step 1: choose the penalty and the method, without the hidden hospital\nEvery pair of hospitals is left out once. For a hidden hospital h, only the scores on the **other** hospital of each pair are used."),
  ("code", """
from itertools import combinations
def train(hide, how, reg, seed):
    ks = np.where(~np.isin(site, hide))[0]; w = [1 / (site == site[k]).sum() for k in ks]
    return fit(B.part(ks), w, how, (0, 1, 2)[reg] if how == "trees" else (0., .003, .03)[reg], EVALS, STEPS, seed)
def on(scorer, h): ks = np.where(site == h)[0]; return ks, test(B.part(ks), scorer)
cv, t0, spent = [], time.time(), {}
for how in NIC + RIVALS:
    t = time.time()
    for reg in range(REGS):
        for pair in combinations(sites, 2):
            f = train(pair, how, reg, 0); cv += [dict(how=how, reg=reg, hidden=pair[1 - i], checked=pair[i], P2=on(f, pair[i])[1][1].mean()) for i in (0, 1)]      # 'hidden' never saw this score
    spent[how] = time.time() - t; print(f"[{hours():.2f} h] {how}: {spent[how] / 60:.1f} min", flush=True)
cv = pd.DataFrame(cv); cv.to_csv(OUT / "cv.csv", index=False); inner = cv.groupby(["hidden", "how", "reg"]).P2.mean(); reg_of = {(h, how): int(inner[h, how].idxmax()) for h in sites for how in NIC + RIVALS}
best = lambda h, group: max(group, key=lambda a: inner[h, a].max()); chosen = {h: (best(h, NIC), best(h, RIVALS)) for h in sites}; print("Chosen without the hidden hospital (nature-inspired, rival):", chosen)
if SMOKE:
    size = 116 / len(rows); full = sum(v * (12000 / EVALS if a in NIC + ("random",) else 600 / STEPS if a != "trees" else 5) for a, v in spent.items()) * (45 + 18) / 30 * size
    print(f"EXPECTED full run: about {full / 60 + 10:.0f} min (at most; a GPU is less than {size:.0f} times slower on {size:.0f} times more scans)")"""),
  ("markdown", "## Step 2: train on five hospitals, test on the hidden one"),
  ("code", """
R = [dict(level=a, site=r.site, case=r.case, seed=0, P1=v[0][k], P2=v[1][k]) for a, v in (("now", now), ("untrained score", zero)) for k, r in enumerate(rows)]
for h in sites:
    for how in NIC + RIVALS:
        for seed in range(SEEDS):
            ks, (p1, p2) = on(train((h,), how, reg_of[h, how], seed + 1), h); new = [dict(site=h, case=rows[k].case, seed=seed, P1=p1[j], P2=p2[j]) for j, k in enumerate(ks)]
            R += [dict(level=how, **n) for n in new] + [dict(level=name, **n) for name, a in zip(("NIC (chosen)", "rival (chosen)"), chosen[h]) if a == how for n in new]
    print(f"[{hours():.2f} h] hidden {h} done", flush=True)
R = pd.DataFrame(R); R.to_csv(OUT / "scores.csv", index=False)"""),
  ("code", """
order = ["now", "untrained score", *RIVALS, *NIC, "rival (chosen)", "NIC (chosen)"]; H = R.groupby(["level", "site"])[["P1", "P2"]].mean(); m = H.groupby("level").mean().loc[order]
print("Hospital mean, every hospital hidden once"); print(m.round(4).to_string()); print("\\nP2 per hospital"); print(H.P2.unstack().loc[order].round(3).to_string())
print("\\nSpread over seeds (hospital mean P2)"); print(R[R.level.isin(NIC + RIVALS)].groupby(["level", "seed", "site"]).P2.mean().groupby(["level", "seed"]).mean().unstack().round(4).to_string())
one = lambda a: R[R.level == a]; nic, riv = "NIC (chosen)", "rival (chosen)"; A, V = compare(one(nic), one("now")), compare(one(nic), one(riv)); print("\\nP2, scan by scan"); print("NIC - now:  ", line(A)); print("NIC - rival:", line(V))
for a in RIVALS: print(f"NIC - {a}:", line(compare(one(nic), one(a))))
print("best trained - now, any method:", line(compare(one(m.P2[list(NIC + RIVALS)].idxmax()), one("now"))), "(looks at the result, no decision)")
da, dv = m.P2[nic] - m.P2["now"], m.P2[nic] - m.P2[riv]; a, b = da >= .01 and A["lo"] > 0, dv >= .005 and V["lo"] > 0 and all(m.P2[nic] > m.P2[r] for r in RIVALS); c = compare(one(riv), one("now")); useful = m.P2[riv] - m.P2["now"] >= .01 and c["lo"] > 0
print(f"\\n(a) NIC - now, hospital mean: {da:+.4f} (needs >= 0.01 and an interval above 0): {verdict(a)}\\n(b) NIC - rival, hospital mean: {dv:+.4f} (needs >= 0.005, an interval above 0, and NIC above every rival): {verdict(b)}\\nrival - now, hospital mean: {m.P2[riv] - m.P2['now']:+.4f}, scan by scan: {line(c)}")
print("Rule F40:", "SMOKE RUN, no decision" if SMOKE else "DESIGN A NIC ALGORITHM: the learned score helps, and nature-inspired training is the reason" if a and b else "KEEP THE SCORE, NOT THE NIC CLAIM: a learned score helps, but nature-inspired training is not the reason" if a or useful else "STOP: a learned score does not help enough here")""")])

# ------------------------------------------------------------------ J4
BASE = 'BASE = find("base.json", "J1d"); NET = net_settings(json.loads((BASE / "base.json").read_text())); C.update(NET); print("base models:", BASE, "| settings:", NET)\n'
MATCH = 'S = SPEC / "spec.json"; assert (json.loads(S.read_text())["flip"] if S.exists() else "x") == NET["flip"], "This J4a output was trained with the other mirror. Run J4a again with J1d as Input, and add only the new one."\nN = OUT / "net.json"; assert (json.loads(N.read_text()) == NET) if N.exists() else not list(OUT.glob("scores_*.csv")), "Remove the old output of this notebook from the Inputs: it used other settings"\nN.write_text(json.dumps(NET))\n'
save("j4a_specialists.ipynb", [head("J4a: train the specialists (the judges of the ants)", "Nine small networks: three per pair of hospitals. They judge the chains in J4b and J4c. **Rules: log entry F30.**", "**J1d**.", "smoke 5 min; full about 1 h."), GPU, *NETS, src("ants.py"),
  setup("j4a_out", extra=BASE + 'os.environ["J_CFG"] = json.dumps(C); os.environ["A_CFG"] = json.dumps(dict(spec_steps=dict(a=30, b=30, c=30)) if SMOKE else {})\nS = OUT / "spec.json"; assert S.exists() or not list(OUT.glob("*.pt")) or NET["flip"] == "x", "Remove the old J4a output from the Inputs: it used the other mirror"\nif S.exists(): assert json.loads(S.read_text())["flip"] == NET["flip"], "Remove the old J4a output from the Inputs: it used the other mirror"\nS.write_text(json.dumps(NET))'), DATA,
  ("code", 'run_jobs("ants.py", [["spec", "--pair", g, "--model", m] for m in "cab" for g in range(3) if not (OUT / f"spec_g{g}_{m}.pt").exists()], OUT)\nprint(sorted(p.name for p in OUT.glob("*.pt")))'),
  ("markdown", "## Do the specialists disagree?\nThe ants need networks that fail in different ways. This is a look, not a rule: with no change, Dice should be good; with a strong change it should fall, and the best network should stay clearly above the mean."),
  ("code", """
import ants, numpy as np
rng = np.random.default_rng(0); rows = []
for f in range(1 if SMOKE else 3):
    J = ants.Judge(f, lambda g, m: OUT / f"spec_g{g}_{m}.pt")
    for name, ch in [("no change", [])] + [(ants.text([3 * k + 2]), [3 * k + 2]) for k in range(10)] + [("random chain", ants.random_chain(rng)) for _ in range(10)]:
        D, E = J(ch); rows.append(dict(change=name, **{"net " + m: D[:, i].mean() for i, m in enumerate("abc")}, best=D.max(1).mean(), regret=(D.max(1) - D.mean(1)).mean(), extra=E[..., 0].mean(), missed=E[..., 1].mean(), boundary=E[..., 2].mean()))
print(pd.DataFrame(rows).groupby("change", sort=False).mean().round(3).to_string())""")])

def j4(name, seed): save(name, [head(f"J4 ShiftColony, seed {seed}", "Six arms on three folds: `shiftcolony`, `random`, `none`, `mmas`, `ga`, `tpe`. Every arm starts from the same base, gets the same training time, and is tested on the hidden hospitals. **Rules: log entry F30.**\n\nIf the session stops early, add this notebook's own output as Input and run again: finished jobs are skipped.",
    "**J1d** and **J4a** (for the smoke run, their smoke outputs also work).", "smoke 15 min (it prints the expected full time); full about 4-6 h."), GPU, *NETS, src("ants.py"),
  setup(f"j4_out_s{seed}", extra=BASE + 'SPEC = find("spec_g0_a.pt", "J4a")\n' + MATCH + 'A = dict(base=str(BASE), spec=str(SPEC))\nif SMOKE: A.update(budget=[24, 24], ft=dict(u2=30, u3=30), spec_ft=20)\nos.environ["J_CFG"], os.environ["A_CFG"] = json.dumps(C), json.dumps(A)'), DATA,
  ("code", f"""
SEED = {seed}; jobs = [(a, f) for a in ("shiftcolony", "random", "none", "mmas", "ga", "tpe") for f in range(3)]
if SMOKE: jobs = [("shiftcolony", 2), ("tpe", 2), ("ga", 2), ("random", 2)]
DONE = run_jobs("ants.py", [["arm", "--arm", a, "--fold", f, "--seed", SEED] for a, f in jobs if not (OUT / f"scores_{{a}}_f{{f}}_s{{SEED}}.csv").exists()], OUT)"""),
  ("code", """
import re
for p in sorted(OUT.glob("ants_arm_shiftcolony*.log")): print(p.name); print("\\n".join(l for l in p.read_text(encoding="utf-8").splitlines() if "round" in l))
if SMOKE:                                                # time of a full run, from the speeds just measured
    txt = "\\n".join(p.read_text(encoding="utf-8") for p in OUT.glob("*.log")); per = float(np.median([float(x) for x in re.findall(r"([\\d.]+) s per chain", txt)])); sec = lambda n: min([float(x) for x in re.findall(n + r" \\| .*?([\\d.]+) s/it", txt)] or [0]); sp = max(sec(f"spec_g{g}_{m}") for g in range(3) for m in "abc")
    ft = 1500 * sec("u2") + 1200 * sec("u3") + 300; search = 360 * per + 6 * 300 * sp; h = (12 * (ft + search) + 6 * ft) / 3600
    print(f"{per:.2f} s per chain | EXPECTED full run: {h:.1f} GPU-hours = about {h / 2:.1f} h of Kaggle time on T4 x2")
else:
    R = pd.concat([pd.read_csv(p).assign(arm=p.stem.split("_")[1]) for p in OUT.glob("scores_*.csv")]); print("Hospital mean of this seed (the rule is applied in J4d, on both seeds)"); print(R.groupby(["arm", "site"])[["P1", "P2", "false_slices", "missed_slices"]].mean().groupby("arm").mean().round(4).to_string())""")])
j4("j4b_ants_seed0.ipynb", 0); j4("j4c_ants_seed1.ipynb", 1)

save("j4d_decision.ipynb", [head("J4d: do the ants win? (the key decision)", "Reads both seeds, applies rule F30 and writes `j4_choice.json` with the chains that J5 and J6 will use.", "**J1d**, **J4b** and **J4c** (full runs).", "a few minutes.", "None"), CPU, src("jobs.py"), src("jdata.py"),
  setup("j4d_out", False, "NET = net_settings(json.loads((find(\"base.json\", \"J1d\") / \"base.json\").read_text()))"),
  ("code", MAIN + """
pd.set_option("display.width", 220)
files = {p.name: p for s in (0, 1) for p in IN.rglob(f"j4_out_s{s}/scores_*.csv")}; R = pd.concat([pd.read_csv(p).assign(arm=n.split("_")[1], seed=int(n[-5])) for n, p in files.items()]); R.to_csv(OUT / "j4_all_scores.csv", index=False)
arms = ["none", "random", "tpe", "ga", "mmas", "shiftcolony"]; n = R.groupby(["arm", "seed"]).size().unstack(); print("scans per arm and seed"); print(n.to_string()); assert set(arms) <= set(n.index) and (n.loc[arms] == 116).all().all(), "Some jobs are missing: finish J4b and J4c first"
H = R.groupby(["arm", "site"])[["P1", "P2", "false_slices", "missed_slices", "hd95"]].mean(); print("\\nHospital mean, both seeds"); print(H.groupby("arm").mean().loc[arms].round(4).to_string()); print("\\nP2 per hospital"); print(H.P2.unstack().loc[arms].round(3).to_string())
one = lambda a: R[R.arm == a]; print("\\nShiftColony against every other arm (P2)"); cs = {a: compare(one("shiftcolony"), one(a)) for a in arms[:-1]}
order = sorted(cs, key=lambda a: cs[a]["p"]); worst = 0
for i, a in enumerate(order): worst = max(worst, min(1, cs[a]["p"] * (len(order) - i))); cs[a]["p_holm"] = worst
for a, c in cs.items(): print(f"  - {a:7s} {line(c)} | Holm p {c['p_holm']:.4f} | hospital interval [{c['hosp_lo']:+.4f}, {c['hosp_hi']:+.4f}]")
c = cs["random"]; gate = bool(c["diff"] >= .01 and c["lo"] > 0 and c["hospitals_better"] >= 4); r = compare(one("random"), one("none")); print("\\nRule J4 (F30):", verdict(gate)); print("random - none:", line(r))
arm = "shiftcolony" if gate else "random" if r["lo"] > 0 else "none"
arch = {f"f{f}": [json.loads(next(IN.rglob(f"archive_shiftcolony_f{f}_s{s}.json")).read_text()) for s in (0, 1)] for f in range(3)}; arch = {k: a + b for k, (a, b) in arch.items()}
use = lambda k: arch[k] if arm == "shiftcolony" else "random" if arm == "random" else None
chains = {**{s: use(f"f{f}") for f, pair in enumerate(FOLDS) for s in pair}, "final": sum(arch.values(), []) if arm == "shiftcolony" else use("f0")}      # a hidden hospital gets the chains of its own fold
(OUT / "j4_choice.json").write_text(json.dumps(dict(arm=arm, passed=gate, **NET, chains=chains))); print("J5 will use:", arm)"""),
  ("markdown", "## What did the ants find?\nThe best chains, and how often each change is used by each arm."),
  ("code", """
import re
L = pd.concat([pd.read_csv(p) for s in (0, 1) for p in IN.rglob(f"j4_out_s{s}/search_*.csv")]); L.to_csv(OUT / "j4_all_chains.csv", index=False)
best = L.sort_values("regret", ascending=False).groupby("arm").head(5); print(best[["arm", "fold", "round", "regret", "mean_dice", "best_dice", "chain"]].sort_values("arm").round(3).to_string(index=False)); print("\\nMean of the tested chains"); print(L.groupby(["arm", "round"])[["regret", "mean_dice", "best_dice"]].mean().round(3).to_string())
from collections import Counter
use = {a: Counter(re.sub(r" \\d$", "", s) for c in g.sort_values("regret", ascending=False).head(72).chain for s in c.split(" > ")) for a, g in L.groupby("arm")}; print("\\nChanges in the 72 best chains of each arm"); print(pd.DataFrame(use).fillna(0).astype(int).to_string())""")])

save("j4e_ablations.ipynb", [head("J4e: ablations of ShiftColony (only if J4 passes)", "Removes one idea at a time: `no_regret`, `one_colony`, `no_repulsion`, `no_reset`, `no_caution`, `one_round`. Seed 0 only. It explains the result and changes no decision (F30).", "**J1d**, **J4a** and **J4b**.", "about 5-7 h."), GPU, *NETS, src("ants.py"),
  setup("j4e_out", extra=BASE + 'SPEC = find("spec_g0_a.pt", "J4a")\n' + MATCH + 'A = dict(base=str(BASE), spec=str(SPEC))\nif SMOKE: A.update(budget=[24, 24], ft=dict(u2=30, u3=30), spec_ft=20)\nos.environ["J_CFG"], os.environ["A_CFG"] = json.dumps(C), json.dumps(A)'), DATA,
  ("code", """
jobs = [(a, f) for a in ("no_regret", "one_colony", "no_repulsion", "no_reset", "no_caution", "one_round") for f in range(3)]; jobs = [j for j in jobs if j[1] == 2][::2] if SMOKE else jobs      # the smoke output of J1c has fold 2 only
run_jobs("ants.py", [["arm", "--arm", a, "--fold", f, "--seed", 0] for a, f in jobs if not (OUT / f"scores_{a}_f{f}_s0.csv").exists()], OUT)
files = list(OUT.glob("scores_*.csv")) + [p for a in ("shiftcolony", "random") for p in IN.rglob(f"scores_{a}_f?_s0.csv")]; R = pd.concat([pd.read_csv(p).assign(arm=p.stem[7:-6]) for p in files]); R.to_csv(OUT / "j4e_all_scores.csv", index=False)
print(R.groupby(["arm", "site"])[["P1", "P2"]].mean().groupby("arm").mean().round(4).to_string())""")])

# ------------------------------------------------------------------ J5
CHOICE = 'CH = find("j4_choice.json", "J4d"); Q = json.loads((CH / "j4_choice.json").read_text()); use = {k: v for k, v in Q["chains"].items()}; (OUT / "chains.json").write_text(json.dumps(use)); print("training chains:", Q["arm"], "| settings:", net_settings(Q))\nC.update(net_settings(Q), chains=str(OUT / "chains.json"), it=dict(u1=30, u2=30, u3=30) if SMOKE else dict(u1=4000, u2=10000, u3=8000)); os.environ["J_CFG"] = json.dumps(C)\n'
def j5(name, part, sites): save(name, [head(f"J5 final system, part {part}: hide {', '.join(sites)}", "Each run hides one hospital and trains U1, U2 and U3 on the other five, with the chains that J4d chose. **Rules: log entry F31.** The rule is applied in J5c.", "**J4d**.", "smoke 10 min; full about 3-4 h."), GPU, *NETS,
  setup(f"j5_out_{part}", extra=CHOICE), DATA,
  ("code", f"""
sites = {sites}[:1 if SMOKE else 3]
ok = run_jobs("wnet.py", [["train", "--stage", u, "--hide", s] for u in ("u2", "u3", "u1") for s in sites if not (OUT / f"{{u}}_{{s}}.pt").exists()], OUT)
if ok and run_jobs("wnet.py", [["test", "--hide", s] for s in sites if not (OUT / f"scores_{{s}}.csv").exists()], OUT):
    R = pd.concat([pd.read_csv(p) for p in OUT.glob("scores_*.csv")]); print(R.groupby(["method", "site"])[["P1", "P2", "false_slices", "missed_slices", "hd95"]].mean().round(3).to_string())""")])
j5("j5a_final_part1.ipynb", "A", ["RUNMC", "BMC", "I2CVB"]); j5("j5b_final_part2.ipynb", "B", ["UCL", "BIDMC", "HK"])

save("j5c_decision.ipynb", [head("J5c: do we reach 0.90? And fusion tuning (GSK, DE, random)", "Applies rule F31, then tunes the 8 fusion numbers. The tuned result is optimistic (see F31), so the **untuned main output is the official number**.", "**J4d**, **J5a** and **J5b** (full runs).", "about 1 h."), GPU, *NETS, src("tune.py"),
  setup("j5c_out", extra="EVALS = 60 if SMOKE else 900"), DATA,
  ("code", MAIN + """
R = pd.concat([pd.read_csv(p) for q in "AB" for p in IN.rglob(f"j5_out_{q}*/scores_*.csv")]); M = R[R.method == MAIN]; keys = ["P1", "P2", "false_slices", "missed_slices", "hd95"]
print(R.groupby(["method", "site"])[keys].mean().groupby("method").mean().round(4).to_string()); print("\\nMain output per hospital"); print(M.groupby("site")[keys].mean().round(3).to_string())
hm = hospital_mean(M); full = len(M) == 116; print(f"\\nHospital mean: P1 {hm.P1:.4f}, P2 {hm.P2:.4f} | {len(M)} of 116 scans"); print("Rule J5 (F31): P1 >= 0.90:", verdict(full and hm.P1 >= .90), "| P2 >= 0.88:", verdict(full and hm.P2 >= .88))"""),
  ("code", """
from tune import *
prob = {tuple(p.stem.split("_", 1)): p for q in "AB" for p in IN.rglob(f"j5_out_{q}*/prob/*.npz")}; Y = np.load(CACHE / "Y.npy", mmap_mode="r"); rows = [r for r in T.itertuples() if (r.site, r.case) in prob]
load = lambda r: np.load(prob[r.site, r.case])["q"].astype(np.float32) / 255
data = [small(load(r), np.asarray(Y[r.first:r.first + r.n])) for r in rows]; site = np.array([r.site for r in rows]); sites = sorted(set(site)); best, log = {}, []
for h in sites + ["none"]:                                # tune on the other hospitals; "none" = all six, for J6
    ks = [i for i, s in enumerate(site) if s != h]
    if not ks: ks = list(range(len(site)))               # smoke run with one hospital
    S = Scans([data[i][0] for i in ks], [data[i][1] for i in ks]); w = np.array([1 / (site[ks] == site[i]).sum() for i in ks]); w = w / w.mean(); res = {}
    for how in ("gsk", "de", "random"): res[how] = tune(lambda x: S.dice(x) * w, how, EVALS, [SITES.index(h) if h in SITES else 6, 0]); log.append(dict(hidden=h, how=how, tuning_score=res[how][1], **dict(zip(KEYS, res[how][0]))))
    best[h] = max(res, key=lambda k: res[k][1]), res; print(f"[{hours():.2f} h] hidden {h}: best = {best[h][0]}", {k: round(v[1], 4) for k, v in res.items()}, flush=True)
pd.DataFrame(log).to_csv(OUT / "tuning.csv", index=False); out = []
for r in rows:                                            # test at full size on the hidden hospital
    P = load(r); _, gt, sp, _ = load_case(r); how, res = best[r.site]
    for k in ("gsk", "de", "random"): out.append(dict(site=r.site, case=r.case, method=k, **score(resize(final_mask(P, res[k][0]), gt.shape[1:], 1) > .5, gt, sp)))
    out.append({**out[-3 + ("gsk", "de", "random").index(how)], "method": "tuned (best on the tuning hospitals)"})
U = pd.DataFrame(out); U.to_csv(OUT / "tuned_scores.csv", index=False); M.to_csv(OUT / "j5_main_scores.csv", index=False); R.to_csv(OUT / "j5_all_scores.csv", index=False); print(U.groupby(["method", "site"])[keys].mean().groupby("method").mean().round(4).to_string())
c = compare(U[U.method.str.startswith("tuned")], M); tuned = bool(c["lo"] > 0); print("tuned - main (P2):", line(c)); print("GSK - DE (P2):", line(compare(U[U.method == "gsk"], U[U.method == "de"])))
how, res = best["none"]; (OUT / "j5_choice.json").write_text(json.dumps(dict(use_tuning=tuned, how=how, x=list(map(float, res[how][0])), P1=float(hm.P1), P2=float(hm.P2)))); print("J6 uses the tuned fusion:", tuned)""")])

def j5seed(name, seed): save(name, [head(f"J5 again with seed {seed}: is the result stable?", "Repeats J5a and J5b (six runs, each hides one hospital) with another random seed. Nothing else changes. **Rule: log entry F51**: the paper reports the mean of the three seeds, whatever it is.", "**J4d** (the same input as J5a).", "smoke 10 min; full about 5.5 h (J5a 2.9 h + J5b 2.5 h, measured). If it stops early, add its output as Input and run again."), GPU, *NETS, src("seeds.py"),
  setup(f"j5_out_seed{seed}", extra=CHOICE), DATA,
  ("code", f"""
SEED = {seed}; sites = SITES[:1 if SMOKE else 6]
ok = run_jobs("seeds.py", [["train", "--stage", u, "--hide", s, "--seed", SEED] for u in ("u2", "u3", "u1") for s in sites if not (OUT / f"{{u}}_{{s}}.pt").exists()], OUT)
ok = ok and run_jobs("seeds.py", [["test", "--hide", s, "--seed", SEED] for s in sites if not (OUT / f"scores_{{s}}.csv").exists()], OUT)"""),
  ("code", MAIN + f"""
if ok:
    R = pd.concat([pd.read_csv(OUT / f"scores_{{s}}.csv") for s in sites]); R.to_csv(OUT / "j5_seed{seed}_scores.csv", index=False); M = R[R.method == MAIN]; keys = ["P1", "P2", "false_slices", "missed_slices", "hd95"]
    print(R.groupby(["method", "site"])[keys].mean().groupby("method").mean().round(4).to_string()); print("\\nMain output per hospital"); print(M.groupby("site")[keys].mean().round(3).to_string())
    h = hospital_mean(M); print(f"\\nSeed {{SEED}}, hospital mean: P1 {{h.P1:.4f}}, P2 {{h.P2:.4f}} | {{len(M)}} of 116 scans | J7 puts the three seeds together")""")])
j5seed("j5f_seed1.ipynb", 1); j5seed("j5g_seed2.ipynb", 2)

NNSET = lambda out: setup(out)
def nn(name, fold): save(name, [head(f"J5 nnU-Net baseline, fold {fold}", "The same nnU-Net recipe as J1 run 4, on another fold. With J1 run 4 (fold 0) this completes the three-fold baseline. It does not depend on J1c or J4, so it can run at any time, also on a teammate's account. A stopped run starts from zero.", "none.", "smoke 20 min; full about 5.5-6.5 h."), GPU, src("jobs.py"), src("jdata.py"), src("nnunet_run.py"),
  setup(f"nnunet_f{fold}"), DATA,
  ("code", f"""
from nnunet_run import NN
hidden = FOLDS[{fold}]; test = T[T.site.isin(hidden)]; test = test.groupby("site").head(1) if SMOKE else test
if not (OUT / "scores_nnunet_f{fold}.csv").exists():
    N = NN(OUT, {601 + fold}, 1 if SMOKE else 100); N.train(T[~T.site.isin(hidden)]); N.test(test, "nnunet_f{fold}").to_csv(OUT / "scores_nnunet_f{fold}.csv", index=False); shutil.rmtree(OUT / "nnunet", ignore_errors=True)
R = pd.read_csv(OUT / "scores_nnunet_f{fold}.csv"); print(R.groupby("site")[["P1", "P2", "false_slices", "missed_slices", "hd95"]].mean().round(3).to_string())""")])
nn("j5d_nnunet_fold1.ipynb", 1); nn("j5e_nnunet_fold2.ipynb", 2)

# ------------------------------------------------------------------ J6
save("j6a_train_final.ipynb", [head("J6a: train the final system on all six hospitals", "One U1, U2 and U3 on all 116 scans, with the frozen settings. No score is printed. **Rules: log entry F32.**", "**J4d**.", "smoke 5 min; full about 1.5 h."), GPU, *NETS, setup("j6a_out", extra=CHOICE), DATA,
  ("code", 'run_jobs("wnet.py", [["train", "--stage", u, "--hide", "none"] for u in ("u2", "u3", "u1") if not (OUT / f"{u}_final.pt").exists()], OUT); (OUT / "final.json").write_text(json.dumps(dict(net_settings(Q), arm=Q["arm"]))); print(sorted(p.name for p in OUT.glob("*.pt")))')])
save("j6b_nnunet_final.ipynb", [head("J6b: train nnU-Net on all six hospitals", "The opponent of the final test. It keeps the trained model for J6c. A stopped run starts from zero.", "none.", "smoke 20 min; full about 6-7 h."), GPU, src("jobs.py"), src("jdata.py"), src("nnunet_run.py"), setup("j6b_out"), DATA,
  ("code", 'from nnunet_run import NN\nif not (OUT / "done.json").exists():\n    N = NN(OUT, 610, 1 if SMOKE else 100); N.train(T); [p.unlink() for p in (OUT / "nnunet").rglob("checkpoint_best.pth")]; (OUT / "done.json").write_text(json.dumps(dict(scans=len(T))))\nprint([str(p) for p in OUT.rglob("checkpoint_final.pth")])')])
save("j6c_final_test.ipynb", [head("J6c: the final test on Prostate158 (run ONCE)", "158 exams. The system tested here was never trained or tuned on them; the older course-project pipeline (E1) was run on them once. **Rules: log entry F32.**\n\n- `SMOKE = True` uses six-hospital scans in place of Prostate158, to check the code. Its numbers mean nothing.\n- Before the real run: write in `journal/LOG.md` that everything is frozen, then set `SMOKE = False` and `FROZEN = True`.", "**J5c**, **J6a** and **J6b**.", "smoke 15 min; full about 1-1.5 h."), GPU, *NETS, src("tune.py"), src("nnunet_run.py"),
  setup("j6c_out", extra="""FROZEN = False           # set True only after the freeze is written in the log
assert SMOKE or FROZEN, "Freeze everything and log it first, then set FROZEN = True"
MOD, NND, TUN = find("final.json", "J6a"), find("done.json", "J6b"), json.loads((find("j5_choice.json", "J5c") / "j5_choice.json").read_text())
C.update(net_settings(json.loads((MOD / "final.json").read_text()))); os.environ["J_CFG"] = json.dumps(C)"""), DATA,
  ("code", MAIN + """
import wnet
from tune import final_mask
from nnunet_run import NN
if SMOKE: cases = T[T.site == "RUNMC"][["site", "case", "img", "seg"]].head(2).assign(site="P158")
else: cases = p158_cases()
folder = CACHE / ("cache_smoke" if SMOKE else "cache_p158"); T8 = build_cache(cases, folder); print(len(T8), "exams")
wnet.test(["P158"], wnet.load_nets({u: MOD / f"{u}_final.pt" for u in ("u1", "u2", "u3")}), OUT / "scores_ours.csv", "final", folder=folder); ours = pd.read_csv(OUT / "scores_ours.csv")
if TUN["use_tuning"]:                                     # secondary line: tuned fusion
    out = []
    for r in T8.itertuples():
        _, gt, sp, _ = load_case(r); P = np.load(OUT / "prob" / f"{r.site}_{r.case}.npz")["q"].astype(np.float32) / 255; out.append(dict(run="final", site=r.site, case=r.case, method="tuned fusion", **score(resize(final_mask(P, TUN["x"]), gt.shape[1:], 1) > .5, gt, sp)))
    ours = pd.concat([ours, pd.DataFrame(out)])
nnu = NN(OUT, 610, results=NND / "nnunet").test(T8, "final"); R = pd.concat([ours, nnu]); R.to_csv(OUT / "j6_scores.csv", index=False)
print(R.groupby("method")[["P1", "P2", "false_slices", "missed_slices", "hd95"]].mean().round(4).to_string())
if SMOKE: print("SMOKE RUN: these are not Prostate158 scans and the numbers mean nothing.")
else: c = compare(ours[ours.method == MAIN], nnu); print("ours - nnU-Net (P2):", line(c)); print("Rule J6 (F32):", verdict(c["lo"] > 0))""")])

save("j6d_look.ipynb", [head("J6d: where did we lose on Prostate158?", "Looks at the single exams of J6c. **Exploratory (log entry F52):** it explains the result, it does not change it, and nothing in the system may be changed because of it.", "**J6c** (the full run).", "about 10-20 min, mostly downloads.", "None"), CPU, src("jobs.py"), src("jdata.py"), setup("j6d_out", False),
  ("code", MAIN + """
pd.set_option("display.width", 220); J6 = find("j6_scores.csv", "J6c (full run)"); S = pd.read_csv(J6 / "j6_scores.csv"); keys = ["P1", "P2", "hd95", "false_slices", "missed_slices"]
part = lambda m: S[S.method == m].set_index("case")[keys]
D = part(MAIN).add_prefix("our_").join(part("nnU-Net 2D DA5").add_prefix("nn_")).join(part("U1 + decoder").P2.rename("U1")); D["d"] = D.our_P2 - D.nn_P2; D = D.sort_values("d"); assert len(D) == 158 and D.d.notna().all(), len(D)
lo, hi = boot(D.d); print(f"ours - nnU-Net (P2): mean {D.d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | median {D.d.median():+.4f} | better on {(D.d > 0).sum()} of 158"); print("This is the J6c result again. The rule stays NOT PASSED.")
print("\\nSpread of the difference"); print(D.d.quantile([0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1]).round(3).to_string())
loss, gain = -D.d[D.d < 0].sum(), D.d[D.d > 0].sum(); print(f"\\nSum of all losses {loss:.2f}, sum of all gains {gain:.2f}")
for k in (1, 3, 5, 10): print(f"the {k} worst exams carry {-D.d.iloc[:k].sum() / loss:.0%} of the losses | the {k} best exams carry {D.d.iloc[-k:].sum() / gain:.0%} of the gains")"""),
  ("markdown", "## What is different about these exams?\nVolume, slice thickness and volume error come from the images and labels."),
  ("code", """
cases = p158_cases().set_index("case"); prob = J6 / "prob"; more = []
def ours(case, shape):                                    # the saved average of U2 and U3, cut with the exact decoder, at full size
    q = np.load(prob / f"P158_{case}.npz")["q"].astype(np.float32) / 255; return resize(decode((q[1] + q[2]) / 2), shape, 1) > .5
def decode(q):                                            # the same function as in wnet.py
    from scipy.ndimage import label
    q = q.astype(np.float64); lam, G = 1.0, q.sum()
    for _ in range(50):
        m = q > lam / 2; new = 2 * q[m].sum() / max(m.sum() + G, 1e-6)
        if abs(new - lam) < 1e-6: break
        lam = new
    l, k = label(m); return m if k < 2 else l == 1 + np.bincount(l.ravel())[1:].argmax()
for c in D.index:
    _, gt, sp, _ = load_case(cases.loc[c]); m = ours(c, gt.shape[1:]); ml = np.prod(sp) / 1000
    more.append(dict(case=c, volume_ml=gt.sum() * ml, our_volume_ratio=m.sum() / max(gt.sum(), 1), slice_mm=sp[0], again=dice(m, gt > 0)))
D = D.join(pd.DataFrame(more).set_index("case")); print(f"check: our Dice from the saved maps differs from J6c by at most {(D.again - D.our_P2).abs().max():.4f} (the maps are rounded to 1/255)")
def why(r):                                               # one label per clear loss (F52): the first that fits
    if r.d >= -.05: return ""
    if r.U1 < .5: return "U1 failed"
    if r.our_missed_slices - r.nn_missed_slices >= 2: return "missed slices"
    if r.our_false_slices - r.nn_false_slices >= 2: return "false slices"
    return "outline"
D["why"] = D.apply(why, axis=1); D.to_csv(OUT / "j6d_exams.csv"); show = ["d", "our_P2", "nn_P2", "U1", "our_P1", "nn_P1", "our_missed_slices", "nn_missed_slices", "our_false_slices", "nn_false_slices", "volume_ml", "our_volume_ratio", "slice_mm", "why"]
print("\\nThe 10 worst exams"); print(D[show].head(10).round(3).to_string()); print("\\nThe 10 best exams"); print(D[show].tail(10).round(3).to_string())
L = D[D.why != ""]; print(f"\\n{len(L)} exams lose more than 0.05, {(D.d > .05).sum()} gain more than 0.05. Reasons:"); print(L.groupby("why").d.agg(["size", "mean"]).round(3).to_string() if len(L) else "none")
print("\\nLinks with the difference (Spearman; +1 or -1 = strong, 0 = none)"); print(D[["d", "volume_ml", "slice_mm", "U1", "our_volume_ratio", "nn_P2"]].corr("spearman").d.drop("d").round(2).to_string())"""),
  ("code", """
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3)); ax.bar(range(len(D)), D.d, width=1, color=np.where(D.d > 0, "#2a78d6", "#c8553d")); ax.axhline(0, color="#333", lw=.8); ax.set_xlabel("158 exams, sorted"); ax.set_ylabel("ours - nnU-Net (P2)"); ax.spines[["top", "right"]].set_visible(False); fig.savefig(OUT / "fig_difference.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / "fig_difference.pdf", bbox_inches="tight"); plt.show()
pick = [*D.index[:6], *D.index[len(D) // 2 - 1:len(D) // 2 + 1]]; fig, ax = plt.subplots(len(pick), 3, figsize=(9, 3.1 * len(pick)))
for i, c in enumerate(pick):                              # 6 worst + 2 typical exams: near the base, middle and apex of the label
    img, gt, sp, _ = load_case(cases.loc[c]); m = ours(c, gt.shape[1:]); z = np.where(gt.any((1, 2)))[0]
    for a, t in zip(ax[i], z[[len(z) // 6, len(z) // 2, -1 - len(z) // 6]]):
        a.imshow(img[t], cmap="gray", vmax=np.percentile(img[t], 99.5), aspect=sp[1] / sp[2]); a.axis("off"); a.set_title(f"{c}, slice {t}: ours {D.our_P2[c]:.2f}, nnU-Net {D.nn_P2[c]:.2f}", fontsize=8)
        for v, col in ((gt[t], "#35c46a"), (m[t], "#ffb000")):
            if v.any(): a.contour(v, [.5], colors=col, linewidths=1.2)
fig.suptitle("green = label, orange = ours | first 6 rows: worst exams, last 2: typical", y=1.0, fontsize=10); fig.tight_layout(); fig.savefig(OUT / "fig_exams.png", dpi=150, bbox_inches="tight"); plt.show()""")])

# ------------------------------------------------------------------ J7
save("j6e_once.ipynb", [head("J6e: count every Prostate158 exam once", "The public data hold some exams twice (log entry F53). This finds the copies by their identical probability maps and repeats the comparison with every exam counted once. **Post hoc (log entry F54): the J6c rule stays NOT PASSED, whatever comes out.** No network runs.", "**J6c** (the full run).", "a few minutes.", "None"), CPU, src("jobs.py"), src("jdata.py"), setup("j6e_out", False),
  ("code", MAIN + """
import hashlib
J6 = find("j6_scores.csv", "J6c (full run)"); S = pd.read_csv(J6 / "j6_scores.csv"); NNU = "nnU-Net 2D DA5"
code = {}                                                 # fingerprint of the saved maps -> exams that have exactly these maps
for c in sorted(S.case.unique()): code.setdefault(hashlib.md5(np.load(J6 / "prob" / f"P158_{c}.npz")["q"].tobytes()).hexdigest(), []).append(c)
copies = [g for g in code.values() if len(g) > 1]; keep = [g[0] for g in code.values()]; print("exams stored more than once:", copies)
def show(R, name):
    D = R[R.method == MAIN].set_index("case").P2 - R[R.method == NNU].set_index("case").P2; lo, hi = boot(D)
    print(f"\\n{name}: {len(D)} exams | ours - nnU-Net (P2): {D.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], better on {(D > 0).sum()}"); M = R.groupby("method")[["P1", "P2", "hd95", "false_slices", "missed_slices"]].mean().round(4); print(M.to_string()); return M
show(S, "Official, all exams"); show(S[S.case.isin(keep)], "Every exam once").to_csv(OUT / "j6e_once.csv")
print("\\nThe rule of J6c stays NOT PASSED (F50, F54). The second block is a check, not a new test.")""")])

save("j7_report.ipynb", [head("J7: tables and figures for the paper", "Collects every score file it finds and writes the tables (CSV and LaTeX) and two figures. It can run at any time and shows what is ready.", "**J1 run 3**, **J1 run 4**, **J1d**, **J4d**, **J4e**, **J5c**, **J5d**, **J5e**, **J5f**, **J5g**, **J6c**: whatever is finished.", "a few minutes.", "None"), CPU, src("jobs.py"), src("jdata.py"), setup("j7_out", False),
  ("code", MAIN + """
import matplotlib.pyplot as plt
pd.set_option("display.width", 220); KEYS = ["P1", "P2", "hd95", "false_slices", "missed_slices"]
def read(*names): fs = {p.name: p for n in names for p in (sorted(IN.rglob(n)) if IN.exists() else []) if "smoke" not in str(p)}; return pd.concat([pd.read_csv(p) for p in fs.values()]) if fs else None
def table(R, by, name):
    H = R.groupby([by, "site"])[KEYS].mean(); t = H.groupby(by).mean().join(H.P1.unstack().add_prefix("P1 ")).join(H.P2.unstack().add_prefix("P2 ")).round(3); t.to_csv(OUT / f"{name}.csv"); (OUT / f"{name}.tex").write_text(" & ".join([by, *map(str, t.columns)]).replace("_", " ") + " \\\\\\\\ \\\\hline\\n" + "\\n".join(" & ".join([str(i).replace("_", " "), *(f"{v:.3f}" for v in r)]) + " \\\\\\\\" for i, r in zip(t.index, t.values))); print("\\n" + name); print(t.to_string())
seeds = {0: read("j5_all_scores.csv"), 1: read("j5_seed1_scores.csv"), 2: read("j5_seed2_scores.csv")}; seeds = {k: t[t.method == MAIN].assign(seed=k) for k, t in seeds.items() if t is not None}      # the final system, up to three seeds (F51)
final = pd.concat(seeds.values()) if seeds else None; print("seeds of the final system:", list(seeds))
if final is not None:
    s = final.groupby(["seed", "site"])[KEYS].mean().groupby("seed").mean(); t = pd.concat([s, s.agg(["mean", "std"])]); t.to_csv(OUT / "table_seeds.csv"); print("\\ntable_seeds (hospital mean)"); print(t.round(4).to_string())
    if len(seeds) == 3: assert len(final) == 348, len(final); print("Rule F51, mean of three seeds: P1 >= 0.90:", verdict(s.P1.mean() >= .90), "| P2 >= 0.88:", verdict(s.P2.mean() >= .88))
three = [(read("base_scores.csv"), "W-Net (three folds)"), (read("scores_nnunet.csv", "scores_nnunet_f?.csv"), "nnU-Net (three folds)"), (final, "Final system (leave one hospital out)")]
three = [t.assign(method=n) for t, n in three if t is not None]
if three: table(pd.concat(three), "method", "table_systems")
if len(three) > 1 and {"W-Net (three folds)", "nnU-Net (three folds)"} <= {t.method.iloc[0] for t in three}: print("W-Net - nnU-Net, same folds (P2):", line(compare(three[0], three[1])))
A = read("j4_all_scores.csv"); E = read("j4e_all_scores.csv"); F6 = read("j6_scores.csv")
if A is not None: table(A, "arm", "table_arms")
if E is not None: table(E, "arm", "table_ablations")
if F6 is not None: table(F6, "method", "table_prostate158")"""),
  ("code", """
def bars(t, by, order, title, name):                      # every point = one hospital, the line = their mean
    H = t.groupby([by, "site"]).P2.mean().unstack().loc[order]; fig, ax = plt.subplots(figsize=(7, 3.6)); x = np.arange(len(H)); ax.hlines(H.mean(1), x - .3, x + .3, color=["#2a78d6" if o in ("shiftcolony", "Final system (leave one hospital out)") else "#8a97a5" for o in order], lw=3)
    mk = dict(zip(H.columns, "osD^vP")); [ax.plot(x, H[s], mk[s], color="#333", ms=5, mfc="white", label=s) for s in H.columns]; [ax.text(i + .32, v, f"{v:.3f}", va="center", fontsize=9) for i, v in enumerate(H.mean(1))]
    ax.set_xticks(x, order, fontsize=9); ax.set_xlim(-.6, len(H) - .2); ax.set_ylabel("P2 (whole-scan Dice)"); ax.set_title(title, fontsize=10); ax.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False); ax.spines[["top", "right"]].set_visible(False); fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.show()
if A is not None: bars(A, "arm", ["none", "random", "tpe", "ga", "mmas", "shiftcolony"], "How the training changes are chosen (mean of two seeds)", "fig_arms")
if three: t = pd.concat(three); bars(t, "method", list(t.method.unique()), "Systems on hidden hospitals", "fig_systems")
print("files:", sorted(p.name for p in OUT.iterdir()))""")])
# ------------------------------------------------------------------ N1-N3: when does nature-inspired search help? (F42)
CELLS = "the cell images download by themselves (83 MB, public domain). If the download fails, add any Kaggle dataset that contains `stage1_train.zip`."
def cellset(names): return [src("jobs.py"), src("cells.py"), *[src(n) for n in names]]
CELLDATA = ("code", """from cells import *
test_cells(); X, Y, T = load(); types, runs = plan(T, SEEDS); pd.set_option("display.width", 220); print(len(T), "different images |", T.type.value_counts().to_dict()); print("hidden types:", types, "| runs:", len(runs), f"| {hours() * 60:.0f} min")
assert SMOKE or len(types) >= 5, "Too few image types: stop and check the data (rule F42)"
""")
save("n1_choose_cells.ipynb", [head("N1: choosing cells that touch", "Many overlapping candidate cells per image; a judge gives each a value; choose the best set without overlaps. Exact solver against greedy, random search, a genetic algorithm and ants.\n\n**Our prediction, written before the run: exact wins or ties, so NIC is not needed.** Rule: log entry F42.", CELLS, "smoke 10 min; full about 1 h.", "None"), *cellset(["pick.py"]),
  setup("n1_out", extra="SEEDS, BUDGET, CHECK, TRAIN = (1, 200, 2, 6) if SMOKE else (1, 2000, 15, 60)"), CELLDATA,
  ("code", """
from multiprocessing import Pool
from pick import *
jobs = []
for k, t in enumerate(types[:2 if SMOKE else 6]):
    r = next(r for r in runs if r["type"] == t); rest = np.random.default_rng([9, k]).permutation(np.where(T.type != t)[0])[:TRAIN]; jobs.append((t, list(rest), r["check"][:CHECK], X, Y, BUDGET))
with Pool(os.cpu_count()) as p: R = pd.DataFrame([x for o in p.imap_unordered(one_type, jobs) for x in o])
R.to_csv(OUT / "n1.csv", index=False); print(f"[{hours():.2f} h] done")"""),
  ("code", """
best = R[R.method == "exact"].set_index(["type", "image"]).value; R["share"] = [v / b if b > 0 else 1. for v, b in zip(R.value, best.loc[list(zip(R.type, R.image))])]
print(R.groupby(["method", "type"])[["share", "ap50", "seconds", "candidates"]].mean().groupby("method").mean().round(4).to_string()); print("share = value reached / value of the exact solver")
ok = R[R.method == "exact"].proven.mean(); print(f"\\nproven best on {ok:.1%} of the images (needs >= 95 %)"); top = {m: diff(R, m, "exact") for m in ("greedy", "random", "genetic", "ants")}; [print(f"{m} - exact, AP50:", say(c)) for m, c in top.items()]
print("choice made with the labels (ceiling), AP50:", round(R[R.method == "exact"].groupby("type").perfect.mean().mean(), 4)); win = ok >= .95 and not any(top[m]["lo"] > 0 for m in ("genetic", "ants"))
print("Prediction N1 (exact wins or ties):", "SMOKE RUN, no decision" if SMOKE else "HOLDS" if win else "FAILS")""")])

save("n2a_evolve.ipynb", [head("N2a: evolving a small filter program (the search)", "Evolution builds a program of image filters that finds the cells. It learns from 10 images and is checked on an image type it never saw. Rivals with the same number of tries: random search (two versions) and annealing.\n\n**Our prediction, written before the run: evolution beats random search.** Rule: log entry F42. The decision is made in N2b.", CELLS, "smoke 10 min; full 3-7 h on the CPU (it uses no GPU hours). The smoke run prints a better estimate. A stopped run continues.", "None"), *cellset(["evolve.py"]),
  setup("n2a_out", extra="SEEDS, BUDGET = (1, 300) if SMOKE else (3, 10000)"), CELLDATA,
  ("code", """
from multiprocessing import Pool
from evolve import *
todo = [(k, r) for k, r in enumerate(runs) if not (OUT / f"run_{k}.csv").exists()][:os.cpu_count() if SMOKE else None]; todo = sorted(todo, key=lambda a: a[1]["seed"]); t0 = time.time()
with Pool(os.cpu_count()) as p:
    it = p.imap(one_run, [(r, X, Y, BUDGET) for _, r in todo])
    for k, r in todo:
        rows, info = next(it); pd.DataFrame(info).to_json(OUT / f"info_{k}.json"); pd.DataFrame(rows).to_csv(OUT / f"run_{k}.csv", index=False); print(f"[{hours():.2f} h] {r['type']}, seed {r['seed']}:", {i["method"]: round(i["fitness"], 3) for i in info if "fitness" in i}, flush=True)
        if not SMOKE and hours() > 10.5: print("TIME LIMIT: save this version, add its output as Input and run again."); p.terminate(); break
if SMOKE: print(f"EXPECTED full run: about {(time.time() - t0) / 3600 * (10000 / BUDGET) * np.ceil(len(types) * 3 / os.cpu_count()):.1f} h")"""),
  ("code", """
R = pd.concat([pd.read_csv(OUT / f"run_{k}.csv") for k in range(len(runs)) if (OUT / f"run_{k}.csv").exists()]); I = pd.concat([pd.read_json(OUT / f"info_{k}.json") for k in range(len(runs)) if (OUT / f"info_{k}.json").exists()])
print(f"{R.groupby(['type', 'seed']).ngroups} of {len(runs)} runs ready. AP50, mean over image types (check = the type nobody trained on)"); print(R.groupby(["method", "part", "type"]).ap50.mean().groupby(["method", "part"]).mean().unstack()[["train", "val", "check"]].round(4).to_string())
print("\\nsteps used and minutes per search"); print(I.dropna(subset=["fitness"]).groupby("method")[["steps", "minutes", "fitness"]].mean().round(3).to_string()); b = I[I.method == "evolution"].sort_values("fitness").iloc[-1]; print(f"\\nan evolved program ({b['type']}):", b.program)""")])

save("n2b_decision.ipynb", [head("N2b: the learning rival and the decision", "Trains a small U-Net on the same 10 images as every N2a run, then applies rule F42.", "the finished **N2a** (`SMOKE = False`). " + CELLS, "smoke 5 min; full about 40 min."), GPU, *cellset(["cellnet.py"]),
  setup("n2b_out", extra="SEEDS = 1 if SMOKE else 3; os.environ['N_CFG'] = json.dumps(dict(out=str(OUT), seeds=SEEDS, smoke=SMOKE, **(dict(few=30) if SMOKE else {}))); A = find('run_0.csv', 'N2a')"), CELLDATA,
  ("code", 'ids = [k for k in range(len(runs)) if (A / f"run_{k}.csv").exists()]; assert SMOKE or len(ids) == len(runs), "N2a is not finished"\nok = run_jobs("cellnet.py", [["few", k] for k in ids if not (OUT / f"few_{k}.csv").exists()], OUT)'),
  ("code", """
from scipy.stats import spearmanr
R = pd.concat([pd.read_csv(p / f"{n}_{k}.csv") for p, n in ((A, "run"), (OUT, "few")) for k in ids]); R.to_csv(OUT / "n2_all.csv", index=False); K, V = R[R.part == "check"], R[R.part == "val"]
mean = lambda d: d.groupby(["method", "type"]).ap50.mean().groupby("method").mean(); print("AP50 on the hidden image type"); print(K.groupby(["method", "type"]).ap50.mean().unstack().assign(MEAN=mean(K)).round(3).to_string())
NIC, RIV = ["evolution", "genetic"], ["random", "random, same sizes", "annealing"]; v = mean(V); n, r = v[NIC].idxmax(), v[RIV].idxmax(); print(f"\\nchosen on the 20 other images: NIC = {n}, search rival = {r}")
Fi = pd.concat([pd.read_json(A / f"info_{k}.json") for k in ids]).dropna(subset=["fitness"]); m = Fi.merge(K.groupby(["type", "seed", "method"], as_index=False).ap50.mean()); rho = m.groupby("type").apply(lambda d: spearmanr(d.fitness, d.ap50)[0]).mean()
a, b, c = diff(K, n, "simple"), diff(K, n, r), diff(K, n, "small U-Net"); m_ = mean(K); wide = lambda x: x["types"] >= 2 / 3 * x["of"]; q1, q2, q3, q4 = a["diff"] >= .05 and a["lo"] > 0 and wide(a), b["diff"] >= .02 and b["lo"] > 0 and wide(b) and m_[n] > m_[RIV].max(), rho >= .5, c["diff"] >= 0
yes = lambda x: "YES" if x else "NO"; print(f"1. room, {n} - simple:", say(a), yes(q1)); print(f"2. hard search, {n} - {r}:", say(b), yes(q2)); print(f"3. honest score, rank correlation {rho:.2f}:", yes(q3)); print(f"4. useful, {n} - small U-Net:", say(c), yes(q4)); [print(f"   for information, {x} - {y}:", say(diff(K, x, y))) for x in NIC for y in RIV]
print("\\nPrediction N2 (evolution beats random search):", "SMOKE RUN, no decision" if SMOKE else "HOLDS" if q2 else "FAILS"); print("Rule F42:", "SMOKE RUN, no decision" if SMOKE else "DESIGN our own evolution step" if q1 and q2 and q3 and q4 else "A POSITIVE CASE, but not a segmentation method" if q1 and q2 and q3 else "NO NIC WIN HERE. Report it")""")])

save("n3_shrink.ipynb", [head("N3: shrinking a segmentation network", "A small U-Net must lose channels until it costs 25 % of the original. Which channels go? Genetic algorithm and ants against random search, annealing and the two standard rules (small weights, small effect). Then every small network gets the same short fine-tuning.\n\n**Our prediction, written before the run: after fine-tuning, NIC does not beat the best rival**, because published work found random choice to be very strong there. Rule: log entry F42.", CELLS, "smoke 10 min; full about 2-4 h. A stopped run continues."), GPU, *cellset(["cellnet.py"]),
  setup("n3_out", extra="SEEDS = 1 if SMOKE else 3; os.environ['N_CFG'] = json.dumps(dict(out=str(OUT), seeds=SEEDS, smoke=SMOKE, **(dict(full=60, tune=20, tests=60) if SMOKE else {})))"), CELLDATA,
  ("code", 'ids = [0] if SMOKE else sorted(range(len(runs)), key=lambda k: runs[k]["seed"])\nok = run_jobs("cellnet.py", [["shrink", k] for k in ids if not (OUT / f"shrink_{k}.csv").exists()], OUT)'),
  ("code", """
from cellnet import NIC3, RIVAL3
assert ok, "Not finished: add this output as Input and run again"
R = pd.concat([pd.read_csv(OUT / f"shrink_{k}.csv") for k in ids]); R.to_csv(OUT / "n3_all.csv", index=False); K, V = R[R.part == "check"], R[(R.part == "val") & (R.stage == "after")]; mean = lambda d: d.groupby(["method", "type"]).ap50.mean().groupby("method").mean()
print("AP50 on the hidden image type, and the cost left"); print(pd.DataFrame(dict(before=mean(K[K.stage == "before"]), after=mean(K[K.stage != "before"]), cost=K.groupby("method").cost.mean(), search_score=K.groupby("method").value.mean())).round(4).to_string())
v = mean(V); n, r = v[NIC3].idxmax(), v[RIVAL3].idxmax(); print(f"\\nchosen on 20 other images: NIC = {n}, rival = {r}"); after, before = K[K.stage == "after"], K[K.stage == "before"]; c = diff(after, n, r); print("after fine-tuning, NIC - rival:", say(c)); print("before fine-tuning, NIC - rival:", say(diff(before, n, r))); print("after fine-tuning, NIC - one random choice:", say(diff(after, n, "one random")))
m_ = mean(after); win = c["diff"] >= .01 and c["lo"] > 0 and c["types"] >= 2 / 3 * c["of"] and m_[n] > m_[RIVAL3].max(); print("Prediction N3 (no NIC win after fine-tuning):", "SMOKE RUN, no decision" if SMOKE else "FAILS: NIC wins here" if win else "HOLDS")""")])

# ------------------------------------------------------------------ A1: what does every part of the system give? (F43)
save("a1_ablations.ipynb", [head("A1: what does every part of the W-Net give?", "Part 1 needs no training: it compares outputs that J1c already saved. Part 2 trains U2 and U3 again with ONE part removed, four times. **Rule: log entry F43.**", "the finished **J1c** (full run), and your scans dataset if Google Drive blocks the download.", "smoke 15 min; full about 7-9 h (an estimate from J1c). It stops by itself after 9 h; then add its output as Input and run again."), GPU, *NETS, src("ablate.py"),
  setup("a1_out", extra="BASE = find('base.json', 'J1c (SMOKE = False)'); S = net_settings(json.loads((BASE / 'base.json').read_text())); J1C = next(p.parent for p in IN.rglob('scores_f2.csv') if 'j1c_out' in str(p)); assert S['flip'] == 'x', 'Add J1c as Input, not J1d'\nC.update(S, base=str(BASE), **(dict(it=dict(u1=30, u2=30, u3=30)) if SMOKE else {})); os.environ['J_CFG'] = json.dumps(C); print('J1c models:', BASE, S)"), DATA,
  ("markdown", "## Part 1: parts that can be removed without training"),
  ("code", MAIN + """
O = pd.concat([pd.read_csv(p) for p in sorted(J1C.glob("scores_f?.csv"))]); keys = ["P1", "P2", "false_slices", "missed_slices", "hd95"]; assert SMOKE or len(O[O.method == MAIN]) == 116
print(O.groupby(["method", "site"])[keys].mean().groupby("method").mean().round(4).to_string()); print("\\nfull system minus the version without the part (P2)")
for n, m in {"exact decoder (instead of threshold 0.5)": "W, threshold 0.5", "averaging U2 and U3 (instead of U2 alone)": "U2 + decoder", "averaging U2 and U3 (instead of U3 alone)": "U3 + decoder", "the second stage (instead of U1 alone)": "U1 + decoder"}.items(): c = compare(O[O.method == MAIN], O[O.method == m]); print(f"{n}: {line(c)} ->", "helps" if c["lo"] > 0 else "not shown")"""),
  ("markdown", "## Part 2: parts that need new training"),
  ("code", """
from ablate import PARTS
folds, parts = ([2], list(PARTS)[:2]) if SMOKE else ([0, 1, 2], list(PARTS)); ok = True
for p in parts:                                          # one part after the other, so finished parts are complete if time runs out
    ok = ok and run_jobs("ablate.py", [["train", p, "--stage", u, "--fold", f] for u in ("u2", "u3") for f in folds if not (OUT / p / f"{u}_f{f}.pt").exists()], OUT)
    ok = ok and run_jobs("ablate.py", [["test", p, "--fold", f] for f in folds if not (OUT / p / f"scores_f{f}.csv").exists()], OUT)"""),
  ("code", """
full = O[O.method == MAIN]; ready = [p for p in parts if all((OUT / p / f"scores_f{f}.csv").exists() for f in folds)]; tab = [full.assign(part="full system")]
for p in ready: tab.append(pd.concat([pd.read_csv(OUT / p / f"scores_f{f}.csv") for f in folds]).query("method == @MAIN").assign(part=p))
A = pd.concat(tab); A.to_csv(OUT / "a1_scores.csv", index=False); print(A.groupby(["part", "site"])[keys].mean().groupby("part").mean().round(4).to_string()); print("\\nfull system minus the version without the part (P2)")
for p in ready: c = compare(full, A[A.part == p]); print(f"{p} ({PARTS[p]}): {line(c)} ->", "SMOKE" if SMOKE else "helps" if c["lo"] > 0 else "not shown")
print("finished:", ready, "| still to run:", [p for p in parts if p not in ready])""")])
print("built", len(list(NB.glob("*.ipynb"))), "notebooks")
