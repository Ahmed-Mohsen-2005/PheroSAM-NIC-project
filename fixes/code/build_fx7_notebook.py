"""
Builds fixes/notebooks/fx7_precision_model.ipynb (N5 of the NIC-only plan; rules: fixes/FIXES_LOG.md, entry F11).

CPU only. It reads fx4's saved outline bank (features + true precision of every candidate outline), trains 7 versions
of the precision model p_hat on RUNMC + weakened RUNMC, and checks them on the 12 development scans with measures that
need no search at all (no DP, no DV, no optimiser): slice regret and slice AUC.
Run from the repository root:   python fixes/code/build_fx7_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "fixes" / "notebooks" / "fx7_precision_model.ipynb"


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n"))


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip("\n"))


cells = [md(r"""
# PheroSAM-3D fixes, notebook 7 (N5): a better precision model p̂ (CPU, 12 development scans)

**Why:** fx4's diagnostic showed that the precision guess p̂ causes almost all the loss (DV 0.786 with p̂, 0.914 with the true precision). Every optimiser, nature-inspired or not, depends on this fitness, so it is fixed first.

**What this notebook does (rules: `fixes/FIXES_LOG.md`, entry F11, written before running):**
1. Reads fx4's outline bank (16,287 C3 outlines with 14 label-free features and the true precision). No MedSAM or MedSAM2 run.
2. Trains 7 versions of p̂ on **RUNMC + weakened RUNMC only** (V0 = fx4's model, V1–V6 = changes).
3. Checks them on the **12 development scans** with measures that use **no search** (no DP, DV or optimiser):
   - **slice regret**: on each prostate slice, best candidate's slice Dice − slice Dice of the candidate with the highest p̂;
   - **slice AUC**: does the slice's highest p̂ tell prostate slices from empty slices (fake / missed end slices)?
4. Applies the F11 rule to each variant against V0 and saves everything.

**How to run:** CPU is enough (a few minutes). On Kaggle: attach the finished fx4 notebook as an input. Locally: run from inside the repository; the bank is found in `new_paper/outputs/fx4_outputs/`. Output folder: `fx7_precision/`.
"""),
    md("## 1 · Inputs and settings"),
    code(r"""
import os, json, time, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

T_START = time.time()
IN_KAGGLE = Path("/kaggle/working").exists()
OUT = Path(os.environ.get("FX7_OUT", "/kaggle/working/fx7_precision" if IN_KAGGLE else "./fx7_precision")); OUT.mkdir(parents=True, exist_ok=True)

def find_bank():
    '''fx4's bank_outlines.csv: a Kaggle input, or the copy saved in the repository.'''
    if os.environ.get("FX7_BANK"): return Path(os.environ["FX7_BANK"])
    hits = sorted(glob.glob("/kaggle/input/**/fx4_main/bank_outlines.csv", recursive=True))
    if not hits:
        for up in [Path.cwd(), *Path.cwd().parents]:
            p = up / "new_paper/outputs/fx4_outputs/results/fx4_main/bank_outlines.csv"
            if p.exists(): hits = [str(p)]; break
    assert hits, "fx4's bank_outlines.csv not found: attach the finished fx4 notebook as an input"
    return Path(hits[0])

BANK_PATH = find_bank()
N_BAG, SEED = 5, 0                                      # as fx1 / fx4: 5 bagged models, bootstrap over scans
HGB_FX = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0)
FX_FEATS = ["stab", "iou_pred", "pieces", "fill", "area_ref", "area_m2", "m2_iou_fair", "m2_iou_mean", "m2_pres", "m2_on",
            "nb_iou", "stab_rank", "pos_c", "out_c"]          # fx4's 14 features (none uses an nnU-Net probability)
RANK_FEATS = ["stab", "iou_pred", "m2_iou_fair", "m2_iou_mean", "nb_iou", "area_ref"]   # V1: percentile inside the scan
SLICE_FEATS = ["stab", "m2_iou_fair", "m2_iou_mean", "nb_iou"]                           # V2: minus the slice's maximum
WEAK_W = 3.0                                            # V5: weight of weakened RUNMC rows
MIN_DROP, MAX_AUC_LOSS, TIE = 0.10, 0.01, 0.002          # F11 rule: regret -10 %, slice AUC -0.01 at most, ties
SIMPLEST = ["V3", "V5", "V1", "V2", "V4", "V6"]          # tie order (simplest first)
FOLDS = [0, 1, 2, 3, 4]                                  # B1's RUNMC folds (V3's out-of-fold calibration)

BANK = pd.read_csv(BANK_PATH)
print(f"Bank: {BANK_PATH} | {len(BANK)} outlines |", BANK.role.value_counts().to_dict())
assert set(BANK.role) <= {"runmc", "runmc_weak", "dev"}, "unexpected roles: only RUNMC and development scans may be used"
"""),
    md(r"""
## 2 · Extra label-free features (V1, V2)

- **V1 (within-scan ranks):** each of 6 features as its percentile among all outlines of the **same scan**. A hospital whose MedSAM confidences are all lower then looks the same as RUNMC.
- **V2 (within-slice gaps):** 4 features minus their maximum on the **same slice**. It tells the model how an outline compares with its rivals.

Both use only features, never labels.
"""),
    code(r"""
for f in RANK_FEATS:
    BANK[f"r_{f}"] = BANK.groupby("scan")[f].rank(pct=True)
for f in SLICE_FEATS:
    BANK[f"g_{f}"] = BANK[f] - BANK.groupby(["scan", "t"])[f].transform("max")
V1_FEATS = FX_FEATS + [f"r_{f}" for f in RANK_FEATS]
V2_FEATS = FX_FEATS + [f"g_{f}" for f in SLICE_FEATS]
ALL_FEATS = FX_FEATS + [f"r_{f}" for f in RANK_FEATS] + [f"g_{f}" for f in SLICE_FEATS]
TRAIN = BANK[BANK.role != "dev"].reset_index(drop=True)
DEV = BANK[BANK.role == "dev"].reset_index(drop=True)
print(f"Training rows {len(TRAIN)} ({TRAIN.scan.nunique()} scans) | development rows {len(DEV)} ({DEV.scan.nunique()} scans, "
      f"{DEV.groupby(['scan', 't']).ngroups} slices, {DEV[DEV.gt_on].groupby(['scan', 't']).ngroups} with prostate)")
"""),
    md(r"""
## 3 · The models

- **Bag** (V0, V1, V2, V5): fx4's model. 5 gradient-boosting regressors, each on a bootstrap sample of **scans**; p̂ = mean of the 5 (κ = 0, as chosen in fx1).
- **TwoPart** (V4, V6): p̂ = P(the outline's slice has prostate) × E[precision | slice has prostate]; both parts bagged the same way.
- **Calibrated** (V3, V6): the model's p̂ is passed through an isotonic curve, fitted on **out-of-fold RUNMC** predictions (train on 4 of B1's folds, predict the 5th).
"""),
    code(r"""
def boot_groups(df, b):
    '''Bootstrap sample of whole scans (same rule as fx1's BagModel).'''
    rng = np.random.default_rng(SEED + b); scans = df.scan.unique(); groups = {s: g for s, g in df.groupby("scan")}
    return pd.concat([groups[s] for s in rng.choice(scans, len(scans), replace=True)])

def weights(df, weak_w):
    return np.where(df.role == "runmc_weak", weak_w, 1.0)

class Bag:
    def __init__(self, feats, weak_w=1.0): self.feats, self.weak_w = feats, weak_w
    def fit(self, df):
        self.models = []
        for b in range(N_BAG):
            part = boot_groups(df, b)
            self.models.append(HistGradientBoostingRegressor(**HGB_FX, random_state=b).fit(part[self.feats], part.prec, sample_weight=weights(part, self.weak_w)))
        return self
    def predict(self, df):
        return np.clip(np.mean([m.predict(df[self.feats]) for m in self.models], 0), 0, 1)

class TwoPart:
    def __init__(self, feats): self.feats = feats
    def fit(self, df):
        self.cls, self.reg = [], []
        for b in range(N_BAG):
            part = boot_groups(df, b); on = part[part.gt_on]
            self.cls.append(HistGradientBoostingClassifier(**HGB_FX, random_state=b).fit(part[self.feats], part.gt_on.astype(int)))
            self.reg.append(HistGradientBoostingRegressor(**HGB_FX, random_state=b).fit(on[self.feats], on.prec))
        return self
    def predict(self, df):
        p_on = np.mean([m.predict_proba(df[self.feats])[:, 1] for m in self.cls], 0)
        prec = np.clip(np.mean([m.predict(df[self.feats]) for m in self.reg], 0), 0, 1)
        return np.clip(p_on * prec, 0, 1)

class Calibrated:
    '''Isotonic curve fitted on out-of-fold RUNMC predictions of the same kind of model.'''
    def __init__(self, make): self.make = make
    def fit(self, df):
        oof = np.full(len(df), np.nan)
        for f in FOLDS:
            tr, te = df.fold != f, df.fold == f
            if te.any(): oof[te.values] = self.make().fit(df[tr]).predict(df[te])
        ok = ~np.isnan(oof)
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof[ok], df.prec.values[ok])
        self.model = self.make().fit(df)
        return self
    def predict(self, df):
        return self.iso.predict(self.model.predict(df))

VARIANTS = {
    "V0": ("fx4's model (14 features)", lambda: Bag(FX_FEATS)),
    "V1": ("+ within-scan ranks", lambda: Bag(V1_FEATS)),
    "V2": ("+ within-slice gaps", lambda: Bag(V2_FEATS)),
    "V3": ("V0 + isotonic calibration", lambda: Calibrated(lambda: Bag(FX_FEATS))),
    "V4": ("two parts: P(prostate) x precision", lambda: TwoPart(FX_FEATS)),
    "V5": ("V0, weakened RUNMC x 3", lambda: Bag(FX_FEATS, WEAK_W)),
    "V6": ("V1 + V2 + V4, calibrated", lambda: Calibrated(lambda: TwoPart(ALL_FEATS))),
}
"""),
    md(r"""
## 4 · Measures (no search of any kind)

Per development scan:
- **regret** = mean over its prostate slices of (best slice Dice among the candidates − slice Dice of the candidate with the highest p̂);
- **chosen Dice** = mean slice Dice of the highest-p̂ candidate on its prostate slices (reported).

Pooled over the 12 scans:
- **slice AUC**: the slice's highest p̂ as a score for "this slice has prostate";
- **outline AUC** (precision > 0.5), **Spearman** (p̂, precision), **MAE** |p̂ − precision|, **mean p̂ on empty slices** (reported).
"""),
    code(r"""
def per_scan(df, col):
    rows = []
    for (site, case), g in df.groupby(["site", "case"]):
        on = g[g.gt_on]
        if on.empty: continue
        best = on.groupby("t").dice.max()
        pick = on.loc[on.groupby("t")[col].idxmax()].set_index("t").dice
        rows.append(dict(site=site, case=case, regret=float((best - pick).mean()), chosen_dice=float(pick.mean()), best_dice=float(best.mean())))
    return pd.DataFrame(rows)

def pooled(df, col):
    sl = df.groupby(["scan", "t"]).agg(maxp=(col, "max"), on=("gt_on", "first")).reset_index()
    good = df.prec > 0.5
    return dict(slice_auc=roc_auc_score(sl.on, sl.maxp) if sl.on.nunique() == 2 else np.nan,
                outline_auc=roc_auc_score(good, df[col]) if good.nunique() == 2 else np.nan,
                spearman=float(stats.spearmanr(df[col], df.prec)[0]), mae=float((df[col] - df.prec).abs().mean()),
                p_on_empty=float(df[~df.gt_on][col].mean()) if (~df.gt_on).any() else np.nan)

def boot_ci(d, n=10000):
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
"""),
    md("## 5 · Train every variant on RUNMC, predict the development outlines"),
    code(r"""
PRED = DEV[["scan", "site", "case", "t", "rid", "prec", "dice", "gt_on"]].copy()
for vid, (name, make) in VARIANTS.items():
    t0 = time.time(); PRED[vid] = make().fit(TRAIN).predict(DEV)
    print(f"{vid} {name}: trained and predicted in {time.time() - t0:.1f} s")
PRED.to_csv(OUT / "dev_predictions.csv", index=False)

SCAN = pd.concat([per_scan(PRED, v).assign(variant=v) for v in VARIANTS])
SCAN.to_csv(OUT / "per_scan.csv", index=False)
POOL = pd.DataFrame([dict(variant=v, name=VARIANTS[v][0], regret=SCAN[SCAN.variant == v].regret.mean(),
                          chosen_dice=SCAN[SCAN.variant == v].chosen_dice.mean(), **pooled(PRED, v)) for v in VARIANTS]).set_index("variant")
HOSP = pd.concat([pd.DataFrame([dict(variant=v, site=h, regret=SCAN[(SCAN.variant == v) & (SCAN.site == h)].regret.mean(),
                                     **pooled(PRED[PRED.site == h], v)) for h in sorted(PRED.site.unique())]) for v in VARIANTS])
POOL.to_csv(OUT / "variants.csv"); HOSP.to_csv(OUT / "per_hospital.csv", index=False)
pd.set_option("display.width", 200)
print(POOL.round(4).to_string())
best_possible = SCAN[SCAN.variant == "V0"].best_dice.mean()
print(f"\nMean best slice Dice on prostate slices (a limit, labels): {best_possible:.3f}")
print(f"V0 reproduces fx4? development outline AUC {POOL.loc['V0', 'outline_auc']:.3f} (fx4: 0.857; F11 asks within 0.01)")
"""),
    md("## 6 · The F11 rule: each variant against V0"),
    code(r"""
base = SCAN[SCAN.variant == "V0"].set_index(["site", "case"]).regret
rows = []
for v in [x for x in VARIANTS if x != "V0"]:
    d = (SCAN[SCAN.variant == v].set_index(["site", "case"]).regret - base).values     # < 0 = less regret than V0
    lo, hi = boot_ci(d); p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    drop = -d.mean() / max(base.mean(), 1e-9); auc_loss = POOL.loc["V0", "slice_auc"] - POOL.loc[v, "slice_auc"]
    ok = bool(drop >= MIN_DROP and hi < 0 and auc_loss <= MAX_AUC_LOSS)
    rows.append(dict(variant=v, name=VARIANTS[v][0], regret_diff=d.mean(), ci_low=lo, ci_high=hi, rel_drop=drop,
                     better_on=int((d < 0).sum()), worse_on=int((d > 0).sum()), p=p, slice_auc_loss=auc_loss, passed=ok))
GATE = pd.DataFrame(rows).sort_values("p").reset_index(drop=True); run, holm = 0.0, []
for i, p in enumerate(GATE.p):
    run = max(run, min(1.0, p * (len(GATE) - i))); holm.append(run)
GATE["p_holm"] = holm; GATE = GATE.set_index("variant").loc[[x for x in VARIANTS if x != "V0"]].reset_index()
GATE.to_csv(OUT / "gate.csv", index=False)
print(GATE.round(4).to_string(index=False))

passed = GATE[GATE.passed]
if passed.empty:
    CHOSEN = "V0"; VERDICT = "NOT PASSED: no variant beats V0 by the F11 rule; p_hat stays fx4's model"
else:
    best = passed.regret_diff.min()
    near = passed[passed.regret_diff <= best + TIE].variant.tolist()
    CHOSEN = sorted(near, key=SIMPLEST.index)[0]; VERDICT = f"PASSED: {CHOSEN} ({VARIANTS[CHOSEN][0]})"
print("\nN5:", VERDICT)
"""),
    md("## 7 · Saved files"),
    code(r"""
lines = ["# fx7 (N5): precision model p_hat, 12 development scans (rules: FIXES_LOG F11)", "",
         f"- Bank: `{BANK_PATH.name}` ({len(BANK)} outlines; training rows {len(TRAIN)}, development rows {len(DEV)})",
         f"- Verdict: **{VERDICT}**", "", "## Variants (pooled over the 12 development scans)", "",
         POOL.round(4).to_string(), "", "## Rule F11, each variant against V0", "", GATE.round(4).to_string(index=False), "",
         "## Per hospital", "", HOSP.round(4).to_string(index=False)]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
(OUT / "fx7_info.json").write_text(json.dumps(dict(task="fixes fx7 / N5: precision model, development scans", bank=str(BANK_PATH),
    n_train=len(TRAIN), n_dev=len(DEV), variants={k: v[0] for k, v in VARIANTS.items()}, chosen=CHOSEN, verdict=VERDICT,
    minutes=round((time.time() - T_START) / 60, 2)), indent=1), encoding="utf-8")
print("Saved:", sorted(p.name for p in OUT.iterdir()), f"| {(time.time() - T_START) / 60:.1f} min")
"""),
]

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {NB.relative_to(ROOT)} ({len(cells)} cells)")
