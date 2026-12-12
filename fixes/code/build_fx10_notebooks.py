"""
Builds the one-shot final test (rules: fixes/FIXES_LOG.md, entry F18, written before any fx10 run):

  fixes/notebooks/fx10_0_test_proposer.ipynb   DA5 nnU-Net maps for the 64 test scans (fx6's saved model, no training)
  fixes/notebooks/fx10a_nic_test.ipynb         NIC benchmark on the test scans (3 shards)
  fixes/notebooks/fx10b_prompt_test.ipynb      MedSAM2 prompt search on the test scans (2 shards)
  fixes/notebooks/fx10_report.ipynb            merges the shards and applies the F18 rules (CPU)

fx10a / fx10b reuse fx8 / fx9 cells (via build_nic_notebooks) with small patches: the evaluated scans are the test shard
instead of the 12 development scans, the precision model is V1 (F16), the settings are fx8's tuned ones (frozen).
fx10_0 reuses fx6's cells verbatim where possible.
Run from the repository root:   python fixes/code/build_fx10_notebooks.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_nic_notebooks import (NB_DIR, md, code, src, patch, save, setup_cells, SETTINGS_FX4, NIC_SET, DA5_CELL,
                                 MEDSAM2_RUNS, PART_A, SCORE, MODEL_CELL, METHODS, STATS, RUN_N1, V1_CELL,
                                 RUN_MEDSAM2_MULTI, PROMPTS9, RUN9)

FX6 = json.loads((NB_DIR / "fx6_nnunet_strong.ipynb").read_text(encoding="utf-8"))

# =================================================================================================
# The test set (shared by every fx10 notebook; needs `cases`, `dev_list` = the 12 development scans, `interleave`)
# =================================================================================================
TEST_CODE = r"""
# ---- the final test set (FIXES_LOG F18, written before running) ----
TEST_SITES_F18 = ["BMC", "BIDMC", "HK", "I2CVB", "UCL"]
V13_QUICK = {"BMC": ["Case02", "Case03"], "BIDMC": ["Case03", "Case04"], "HK": ["Case40", "Case41"],
             "I2CVB": ["Case02", "Case03"], "UCL": ["Case27", "Case28"]}     # v1.3's quick-test scans (mask files in the repo)
DEV12 = list(dev_list)
heldout_all = [(s, c) for s in TEST_SITES_F18 for c in sorted(cases[cases.site == s].case) if (s, c) not in DEV12]
per_site = {s: [c for x, c in heldout_all if x == s] for s in TEST_SITES_F18}
assert all(per_site[s][2:4] == V13_QUICK[s] for s in TEST_SITES_F18), \
    "v1.3's scan order is not reproduced, so its 10 training scans cannot be identified: " + str({s: per_site[s][:4] for s in per_site})
SEEN_V13 = [(s, c) for s in TEST_SITES_F18 for c in per_site[s][:2]]       # v1.3 trained on these 10 -> excluded
TEST_FINAL = [k for k in heldout_all if k not in SEEN_V13]
assert len(heldout_all) == 74 and len(TEST_FINAL) == 64, (len(heldout_all), len(TEST_FINAL))
print("Held-out", len(heldout_all), "| excluded (v1.3 trained on them):", SEEN_V13)
print("Final test scans:", len(TEST_FINAL), pd.Series([s for s, _ in TEST_FINAL]).value_counts().to_dict())
"""

INTERLEAVE = r"""
def interleave(keys):
    '''BMC, BIDMC, HK, ... so that every shard (and a run stopped early) has every hospital.'''
    by = {}
    for k in keys: by.setdefault(k[0], []).append(k)
    return [g[i] for i in range(max(map(len, by.values()))) for g in by.values() if i < len(g)]
"""

# =================================================================================================
# fx10_0: DA5 maps for the test scans
# =================================================================================================
FX10_0_TITLE = r"""
# PheroSAM-3D fixes, notebook 10-0: the DA5 nnU-Net maps for the 64 final-test scans

**Rules:** `fixes/FIXES_LOG.md`, entry F18, written before running.
- fx6 trained the DA5 nnU-Net (2D, heavy augmentation, all 30 RUNMC scans) and predicted only the 12 development scans.
- This notebook loads **fx6's saved model** (no training) and predicts the **64 final-test scans**: the 74 held-out scans minus the 10 that v1.3 trained on.
- The maps are saved as `test_prob/<site>_<case>.npy` (float16, our orientation), the same format as fx6's `dev_prob/`.
- **It prints no Dice and no other result on the test scans.** The test is read once, in fx10a / fx10b.

**How to run on Kaggle:**
- GPU T4, Internet on.
- Input: **the finished fx6 notebook** (its output `fx6_2d_DA5/` with `nnunet_results/`).
- Save & Run All. Estimate: 20–40 min.
- Then add this notebook's output as an input to every fx10a and fx10b copy.
"""

FX10_0_SETTINGS = r"""
import os, sys, time, json, shutil, subprocess, random, zipfile, warnings
from pathlib import Path
from importlib.metadata import version as pkg_version
import numpy as np
import pandas as pd

CONFIG, TRAINER = "2d", "nnUNetTrainerDA5_100epochs"      # fx6's DA5 variant (F10)
T_START = time.time()
IN_KAGGLE = os.path.exists("/kaggle/working")
OUT = Path("/kaggle/working/fx10_da5" if IN_KAGGLE else "./fx10_da5")
TMP = Path("/tmp/fx10_da5_tmp")
INPUT_ROOTS = [Path("/kaggle/input")] if IN_KAGGLE else [Path("./data")]
PROSTATE_GDRIVE_ID = "1TtrjnlnJ1yqr5m4LUGMelKTQXtvZaru-"
SOURCE_SITE = "RUNMC"
TEST_SITES = ["BMC", "BIDMC", "HK", "I2CVB", "UCL"]
DEV_EXPECTED = [("BMC", "Case12"), ("BMC", "Case14"), ("BMC", "Case21"), ("BMC", "Case28"),
                ("BIDMC", "Case05"), ("BIDMC", "Case06"), ("BIDMC", "Case09"), ("BIDMC", "Case12"),
                ("HK", "Case42"), ("HK", "Case43"), ("HK", "Case46"), ("HK", "Case49")]
DATASET_ID, DATASET_NAME = 501, "Dataset501_ProstateRUNMC"
MODEL_SUB = f"{TRAINER}__nnUNetPlans__{CONFIG}"
RES = next((p.parent for r in INPUT_ROOTS for p in sorted(Path(r).rglob(DATASET_NAME))
            if (p / MODEL_SUB / "fold_all" / "checkpoint_final.pth").exists()), None)
assert RES is not None, "fx6's trained DA5 model not found: add the finished fx6 notebook (output fx6_2d_DA5/nnunet_results) as an input"
os.environ.update(nnUNet_raw=str(TMP / "raw"), nnUNet_preprocessed=str(TMP / "preprocessed"),
                  nnUNet_results=str(RES), nnUNet_compile="f")
RAW = TMP / "raw" / DATASET_NAME
for p in (OUT / "logs", OUT / "test_prob", RAW / "imagesTs"): p.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore", category=UserWarning); random.seed(0); np.random.seed(0)
def hours(): return (time.time() - T_START) / 3600
print("nnunetv2", pkg_version("nnunetv2"), "| model", RES / MODEL_SUB / "fold_all" / "checkpoint_final.pth", "| output", OUT)
"""


def fx6_cell(marker):
    hits = [src(c) for c in FX6["cells"] if marker in src(c)]
    assert len(hits) == 1, marker
    return hits[0]


FX6_INSTALL = fx6_cell("%pip install -q nnunetv2==2.8.1")
FX6_DATA = fx6_cell("def find_site_dirs(roots):")
_c4 = fx6_cell("def write_case(")
FX6_WRITE = _c4[:_c4.index("def make_splits(")]                       # write_case + to_ours, verbatim
_c5 = fx6_cell("import nnunetv2")
FX6_TRAINER = _c5[:_c5.index("t0 = time.time()\nrun([\"nnUNetv2_plan_and_preprocess\"")]   # run() + the DA5 100-epoch class, verbatim
_pred = _c5[_c5.index("pdir = TMP / \"pred\""):]                         # the predict command, verbatim
assert "nnUNetv2_predict" in _pred and "checkpoint_final.pth" in _pred

FX10_0_WRITE = FX6_WRITE + r"""
AX = {}
for s, c in TEST_FINAL:                                  # the 64 final-test scans only
    r = cases[(cases.site == s) & (cases.case == c)].iloc[0]
    AX[f"{s}_{c}"] = write_case(r.img, r.seg, f"{s}_{c}", RAW / "imagesTs")
print("Converted", len(AX), "test scans for prediction")
"""

FX10_0_PREDICT = FX6_TRAINER + "t0 = time.time()\n" + _pred + r"""
print(f"Prediction of {len(TEST_FINAL)} scans: {(time.time() - t0) / 60:.1f} min")
"""

FX10_0_SAVE = r"""
rows = []
for s, c in TEST_FINAL:
    ident = f"{s}_{c}"; v = get_vol(s, c)
    prob = to_ours(np.load(pdir / f"{ident}.npz")["probabilities"][1], AX[ident]).astype(np.float32)
    assert prob.shape == v["gt"].shape, f"{ident}: {prob.shape} vs {v['gt'].shape}"
    np.save(OUT / "test_prob" / f"{ident}.npy", prob.astype(np.float16))
    rows.append(dict(site=s, case=c, slices=prob.shape[0], da5_ml=float((prob > 0.5).sum() * np.prod(v["spacing"]) / 1000)))
    VOLS.pop((s, c), None)
T = pd.DataFrame(rows); T.to_csv(OUT / "test_scans.csv", index=False)       # label-free: no Dice here
print(T.groupby("site").agg(scans=("case", "count"), slices=("slices", "mean"), da5_ml=("da5_ml", "median")).round(1).to_string())
(OUT / "fx10_da5_info.json").write_text(json.dumps(dict(variant="2d_DA5", trainer=TRAINER, config=CONFIG, model=str(RES / MODEL_SUB),
     test_final=TEST_FINAL, seen_v13=SEEN_V13, n=len(TEST_FINAL), nnunetv2=pkg_version("nnunetv2"),
     minutes=round((time.time() - T_START) / 60, 1)), indent=1))
print(f"Saved {len(T)} maps to {OUT / 'test_prob'} in {(time.time() - T_START) / 60:.1f} min")
"""

save([md(FX10_0_TITLE), code(FX6_INSTALL), code(FX10_0_SETTINGS),
      md("## 1 · Data and the final test set (fx6's loader; the test set of F18)"), code(FX6_DATA + "\n" + INTERLEAVE + TEST_CODE),
      md("## 2 · Write the 64 test scans for nnU-Net (fx6's writer)"), code(FX10_0_WRITE),
      md("## 3 · Predict with fx6's saved DA5 model (fx6's trainer class and predict command)"), code(FX10_0_PREDICT),
      md("## 4 · Save the maps (our orientation, float16) and a label-free list"), code(FX10_0_SAVE)],
     "fx10_0_test_proposer.ipynb")

# =================================================================================================
# Shared pieces of fx10a / fx10b
# =================================================================================================
SHARD_A = r"""
# ---- which part of the test set this copy runs (FIXES_LOG F18) ----
SHARD, N_SHARDS = 0, 3        # fx10a: run 3 copies with SHARD = 0, 1, 2 (e.g. one per Kaggle account); change nothing else
"""
SHARD_B = r"""
# ---- which part of the test set this copy runs (FIXES_LOG F18) ----
SHARD, N_SHARDS = 0, 2        # fx10b: run 2 copies with SHARD = 0, 1 (e.g. one per Kaggle account); change nothing else
"""

TEST_DA5 = DA5_CELL
TEST_DA5 = patch(TEST_DA5, '''def find_da5():
    \'\'\'fx6's DA5 nnU-Net maps for the development scans (our orientation, float16).\'\'\'
    for r in INPUT_ROOTS:
        for info in sorted(Path(r).rglob("fx6_info.json")):
            j = json.loads(info.read_text())
            if "DA5" in str(j.get("variant", "")) and (info.parent / "dev_prob").exists(): return info.parent / "dev_prob", j
    return None, None''', '''def find_da5():
    \'\'\'fx10_0's DA5 nnU-Net maps for the 64 test scans (fx6's model; our orientation, float16).\'\'\'
    for r in INPUT_ROOTS:
        for info in sorted(Path(r).rglob("fx10_da5_info.json")):
            j = json.loads(info.read_text())
            if "DA5" in str(j.get("variant", "")) and (info.parent / "test_prob").exists(): return info.parent / "test_prob", j
    return None, None''')
TEST_DA5 = patch(TEST_DA5, '''assert DA5_DIR is not None, "fx6's DA5 output not found: add the finished fx6 notebook (variant 2d_DA5) as an input"
print("DA5 maps:", DA5_DIR, "| fx6 development Dice", round(DA5_INFO.get("dev_dice", float("nan")), 3))''',
                 '''assert DA5_DIR is not None, "fx10_0's output not found: add the finished fx10_0 notebook (fx10_da5/) as an input"
assert [tuple(k) for k in DA5_INFO["test_final"]] == TEST_FINAL, "fx10_0 predicted a different test list"
print("DA5 maps:", DA5_DIR, "|", DA5_INFO["n"], "test scans")''')
TEST_DA5 = TEST_CODE + r"""
SHARD_LIST = interleave(TEST_FINAL)[SHARD::N_SHARDS]
dev_list = SHARD_LIST          # from here on, the "dev" role means the test scans of this shard (they never train anything)
print(f"Shard {SHARD} of {N_SHARDS}: {len(SHARD_LIST)} test scans", pd.Series([s for s, _ in SHARD_LIST]).value_counts().to_dict())
""" + TEST_DA5

MODEL_T = patch(MODEL_CELL, "development outline AUC (precision > 0.5)", "outline AUC on this shard's test scans (precision > 0.5)")
FITNESS_V1 = patch(V1_CELL, '''print(f"V1 model ready | development outline AUC''', '''print(f"V1 model ready | outline AUC on this shard's test scans''') + r"""
final_score = lambda: NewScoreV1(MODEL_V1, G_SCALE, **SETTINGS_F)      # F18: the fitness of the final test uses V1 (F16)
print("Fitness of the final test: F with the V1 precision model")
"""


def setup_fx10(title, out_name, shard_cell):
    return [md(title), code(shard_cell)] + setup_cells(out_name) + [
        md("## 9 · Settings: fx4's (unchanged) and the NIC-only ones"), code(SETTINGS_FX4), code(NIC_SET_T),
        md(r"""
## 10 · The final test set, this shard, and the DA5 proposer with the fallback window

The 64 test scans are the 74 held-out scans minus the 10 that v1.3 trained on (FIXES_LOG F18). They are interleaved over the hospitals and split into shards. As in fx8 / fx9, fx6's DA5 map leads (here predicted by fx10_0), and the RUNMC location window takes over if DA5 finds almost nothing. RUNMC scans keep B1's out-of-fold maps.
"""), code(TEST_DA5),
        md("## 11 · MedSAM2 from 3 key slices (fx4, unchanged)"), code(MEDSAM2_RUNS),
        md("## 12 · Part A: problems, label-free features, the bank (as fx8)"), code(PART_A),
        md("## 13 · Part B: the new score F (no DV), the precision models V0 and V1; the fitness uses V1 (F16 / F18)"),
        code(SCORE), code(MODEL_T), code(FITNESS_V1)]


# =================================================================================================
# fx10a: NIC benchmark on the test scans
# =================================================================================================
NIC_SET_T = patch(NIC_SET, "SEEDS_N1 = [0, 1, 2, 3, 4]                            # 5 seeds for every algorithm",
                  "SEEDS_N1 = [0, 1, 2]                                  # F18: 3 seeds for every algorithm (final test)")

FX10A_TITLE = r"""
# PheroSAM-3D fixes, notebook 10a: the final test of the nature-inspired optimisers (64 unseen scans, one shard)

**Rules:** `fixes/FIXES_LOG.md`, entry F18, written before running. **Run once.** No setting is changed after seeing the results.

- **Test scans:** the 74 held-out scans minus the 10 that v1.3 trained on = **64** (BMC, BIDMC, HK, I2CVB, UCL). This copy runs one shard: set `SHARD` in the first code cell.
- **Frozen method:** exactly fx8:
  - C3 candidates;
  - the DA5 proposer with the fallback window;
  - fitness F (all extras off);
  - budget 1000;
  - no DP/DV.
  - **Changes from fx8:**
    - the precision model is **V1** (F16);
    - the settings are fx8's tuning winners, fixed in the code (no re-tuning);
    - 3 seeds;
    - CMA-ES is left out (cost);
    - "ACO without nudging" is added (F16's best variant).
- **Arms:** ACO (ours), ACO without nudging, ACS, GA, SA, PSO, DE, random search.
- **References:** nnU-Net DA5 / B1, MedSAM + DA5 box, MedSAM2 fair / vote, greedy path, perfect per-slice choice (labels).

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs:
  - `v1-1-taskb1`;
  - `nic-ph2-step1`;
  - **the finished fx10_0 notebook**.
- Make 3 copies with `SHARD = 0, 1, 2`, and Save & Run All each.
- **Estimate:** 6–8 h per shard. The 11 h guard and resume work as in fx8: if a shard stops, run it again with its own output attached.
- **Send back** each saved notebook and its folder `fx10_nic/`. The rules are applied in `fx10_report` after all shards finish.
"""

FX10A_ALGOS = r"""
# ---- F18: the arms of the final test and their frozen settings (fx8's equal-tuning winners, FIXES_LOG F17) ----
NIC.pop("CMA-ES", None)                                   # left out of the final test (the slowest; last but one in fx8)
ACO_NN = "ACO, no nudging"
NIC[ACO_NN] = lambda P, rng, b, refine=True: aco(P, rng, b, refine=False)   # fx8b's "no ACO_R nudging" variant (F16)
TUNED = {ACO: dict(RHO=0.2, BETA=2.0), "ACS (+ ACO_R)": dict(ACS_Q0=0.5, ACS_RHO=0.1), "GA": dict(GA_POP=20, GA_PMUT=0.05),
         "DE": dict(DE_F=0.5, DE_CR=0.1), "PSO": dict(PSO_W=0.7, PSO_C1=1.5, PSO_C2=1.5), "SA": dict(SA_T0=0.01, SA_T1=0.0001),
         "random search": {}}
TUNED[ACO_NN] = TUNED[ACO]
assert set(TUNED) == set(NIC), (set(TUNED) ^ set(NIC))
print(len(NIC), "arms:", list(NIC), "| seeds", SEEDS_N1, "| budget", BUDGET_N1)
"""

RUN_A = RUN_N1
RUN_A = patch(RUN_A, 'RUNS = previous_rows("methods_per_run.csv")', 'RUNS = previous_rows(f"methods_per_run_s{SHARD}.csv")')
RUN_A = patch(RUN_A, 'OUT / "methods_per_run.csv"', 'OUT / f"methods_per_run_s{SHARD}.csv"')
RUN_A = patch(RUN_A, 'OUT / "references_per_scan.csv"', 'OUT / f"references_per_scan_s{SHARD}.csv"')

SHARD_RESULT_A = r"""
ALGOS = list(NIC); n_expected = len(ALGOS) * len(SEEDS_N1) * len(dev_list)
COMPLETE = len(RUNS) == n_expected
print(f"Shard {SHARD} of {N_SHARDS}: {len(RUNS)} of {n_expected} runs, {RUNS[['site', 'case']].drop_duplicates().shape[0]} of {len(dev_list)} scans"
      + ("" if COMPLETE else " -> NOT complete: run this shard again with its output attached"))
scan = pd.concat([RUNS.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                  REFS[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB = method_table(scan).sort_values("dice", ascending=False)
pd.set_option("display.width", 260); print(TAB.round(3).to_string())
(OUT / f"shard_{SHARD}_info.json").write_text(json.dumps(dict(task="fixes fx10a: NIC final test (F18)", shard=SHARD, n_shards=N_SHARDS,
     scans=dev_list, complete=COMPLETE, n_runs=len(RUNS), n_expected=n_expected, arms=ALGOS, tuned=TUNED, seeds=SEEDS_N1,
     budget=BUDGET_N1, fitness="F, V1 precision model", g_scale=G_SCALE, fallback_ml=FALLBACK_ML, medsam2_sha256=MEDSAM2_SHA,
     minutes=round((time.time() - T_START) / 60, 1)), indent=1, default=str))
print("This shard's table only. The F18 rules are applied in fx10_report after all shards finish.")
"""

save(setup_fx10(FX10A_TITLE, "fx10_nic", SHARD_A) + [
    md("## 14 · The nature-inspired algorithms (fx8's code) and the final-test arms with frozen settings"),
    code(METHODS), code(FX10A_ALGOS),
    md("## 15 · Runs: this shard's test scans, 8 arms × 3 seeds, budget 1000, with references"), code(RUN_A),
    md("## 16 · This shard's table (the rules come in fx10_report)"), code(SHARD_RESULT_A)],
    "fx10a_nic_test.ipynb")

# =================================================================================================
# fx10b: prompt search on the test scans
# =================================================================================================
FX10B_TITLE = r"""
# PheroSAM-3D fixes, notebook 10b: the final test of the MedSAM2 prompt search (64 unseen scans, one shard)

**Rules:** `fixes/FIXES_LOG.md`, entry F18, written before running. **Run once.**

- **Test scans:** as fx10a (64 scans). This copy runs one shard: set `SHARD` in the first code cell.
- **Frozen method:** exactly fx9:
  - 7 key slices × 3 boxes;
  - sets of 1–5 prompts;
  - 30 MedSAM2 runs per method and scan;
  - every method tries the fair prompt first.
  - **Changes:**
    - fitness with the **V1** precision model (F16);
    - 3 seeds;
    - only the **prompt colony (ours)** and **random search** (cost).
- **References:** MedSAM2 fair / vote, nnU-Net DA5, the best tried set by true Dice (labels, a limit).

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs:
  - `v1-1-taskb1`;
  - `nic-ph2-step1`;
  - **the finished fx10_0 notebook**.
- Make 2 copies with `SHARD = 0, 1`, and Save & Run All each.
- **Estimate:** 3–5 h per shard. If a shard stops, run it again with its own output attached, and it skips the finished scans.
- **Send back** each saved notebook and its folder `fx10_prompts/`.
"""

PREV_ROWS = r"""
def previous_rows(fname):
    '''Resume: rows of an earlier run of this notebook attached as an input (same output folder name).'''
    hits = sorted(p for r in INPUT_ROOTS for p in Path(r).rglob(f"{OUT.name}/{fname}"))
    if not hits: return []
    print("Resuming from", hits[0]); return pd.read_csv(hits[0]).to_dict("records")
"""

PROMPTS_T = PROMPTS9
PROMPTS_T = patch(PROMPTS_T, "GROW9, MAX_SET9, BUDGET9, SEEDS9 = 0.15, 5, 30, [0, 1, 2, 3, 4]",
                  "GROW9, MAX_SET9, BUDGET9, SEEDS9 = 0.15, 5, 30, [0, 1, 2]          # F18: 3 seeds")
PROMPTS_T = patch(PROMPTS_T, 'PROMPT_METHODS = {P_OURS: prompt_colony, "GA": ga_prompts, "(1+1)-EA": ea_prompts, "simulated annealing": sa_prompts, "random search": random_prompts}',
                  'PROMPT_METHODS = {P_OURS: prompt_colony, "random search": random_prompts}        # F18: the two arms of the final test')

RUN_B = RUN9
RUN_B = patch(RUN_B, "t0 = time.time(); ROWS9, REF9 = [], []; STOPPED9 = False",
              '''t0 = time.time(); STOPPED9 = False
REF9 = previous_rows(f"prompt_references_per_scan_s{SHARD}.csv"); DONE9 = {(x["site"], x["case"]) for x in REF9}
ROWS9 = [x for x in previous_rows(f"prompt_methods_per_run_s{SHARD}.csv") if (x["site"], x["case"]) in DONE9]   # resume: finished scans only''')
RUN_B = patch(RUN_B, "for k in interleave(dev_list):\n    ts = time.time(); P, M = DEV_P[k], DEV_M[k]",
              "for k in interleave(dev_list):\n    if k in DONE9: continue\n    ts = time.time(); P, M = DEV_P[k], DEV_M[k]")
RUN_B = patch(RUN_B, '    for lab, m in refs.items(): REF9.append(dict(site=k[0], case=k[1], label=lab, **measures(m, v["gt"], sp)))',
              '    if not STOPPED9:                                     # a scan stopped half-way is redone on resume\n'
              '        for lab, m in refs.items(): REF9.append(dict(site=k[0], case=k[1], label=lab, **measures(m, v["gt"], sp)))')
RUN_B = patch(RUN_B, 'pd.DataFrame(ROWS9).to_csv(OUT / "prompt_methods_per_run.csv", index=False); pd.DataFrame(REF9).to_csv(OUT / "prompt_references_per_scan.csv", index=False)',
              'pd.DataFrame(ROWS9).to_csv(OUT / f"prompt_methods_per_run_s{SHARD}.csv", index=False); pd.DataFrame(REF9).to_csv(OUT / f"prompt_references_per_scan_s{SHARD}.csv", index=False)')
RUN_B = patch(RUN_B, "f\" | MedSAM2 fair {rd['MedSAM2 fair (B3)']:.3f}\")", "f\" | MedSAM2 fair {rd.get('MedSAM2 fair (B3)', float('nan')):.3f}\")")

SHARD_RESULT_B = r"""
n_scans = REF9[["site", "case"]].drop_duplicates().shape[0]; COMPLETE = n_scans == len(dev_list)
print(f"Shard {SHARD} of {N_SHARDS}: {n_scans} of {len(dev_list)} scans" + ("" if COMPLETE else " -> NOT complete: run this shard again with its output attached"))
scan = pd.concat([ROWS9.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                  REF9[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB = method_table(scan).sort_values("dice", ascending=False); pd.set_option("display.width", 240); print(TAB.round(3).to_string())
(OUT / f"shard_{SHARD}_info.json").write_text(json.dumps(dict(task="fixes fx10b: prompt-search final test (F18)", shard=SHARD, n_shards=N_SHARDS,
     scans=dev_list, complete=COMPLETE, methods=list(PROMPT_METHODS), seeds=SEEDS9, budget_runs=BUDGET9, max_set=MAX_SET9,
     fitness="F, V1 precision model", medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1)), indent=1, default=str))
print("This shard's table only. The F18 rules are applied in fx10_report after all shards finish.")
"""

save(setup_fx10(FX10B_TITLE, "fx10_prompts", SHARD_B) + [
    md("## 14 · MedSAM2 with several prompts at once (fx5, unchanged)"), code(RUN_MEDSAM2_MULTI),
    md("## 15 · Prompts, the cached evaluator and the two arms (fx9's code)"), code(PREV_ROWS), code(PROMPTS_T),
    md("## 16 · Run over this shard's test scans"), code(RUN_B),
    md("## 17 · This shard's table (the rules come in fx10_report)"), code(SHARD_RESULT_B)],
    "fx10b_prompt_test.ipynb")

# =================================================================================================
# fx10_report: merge the shards, apply the F18 rules (CPU)
# =================================================================================================
_s = SETTINGS_FX4
HELPERS = _s[_s.index("def boot_ci("):_s.index("def method_table(")] + _s[_s.index("def method_table("):]
HELPERS = HELPERS[:HELPERS.index("return tab.join(") + len("return tab.join(scan.pivot_table(index=\"label\", columns=\"site\", values=\"dice\"))")]
assert "def compare(" in HELPERS and "def gate(" in HELPERS and "MEAS = [" in HELPERS

FX10R_TITLE = r"""
# PheroSAM-3D fixes, notebook 10 report: the final test, all shards merged, rules F18

**Rules:** `fixes/FIXES_LOG.md`, entry F18, written before any fx10 run. This notebook only reads the shard outputs and applies the rules; it changes nothing.

**How to run on Kaggle:**
- CPU is enough, no Internet needed.
- Inputs: **all finished fx10a copies (3) and fx10b copies (2)**.
- Save & Run All.
- **Send back** the saved notebook and the folder `fx10_report/`.
"""

REPORT_LOAD = r"""
import os, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

T_START = time.time()
IN_KAGGLE = os.path.exists("/kaggle/working")
INPUT_ROOTS = [Path("/kaggle/input")] if IN_KAGGLE else [Path("./data")]
OUT = Path("/kaggle/working/fx10_report" if IN_KAGGLE else "./fx10_report"); (OUT / "figures").mkdir(parents=True, exist_ok=True)
N_TEST, SEEDS_A, SEEDS_B = 64, 3, 3
MIN_GAIN, BETTER_SHARE = 0.01, 2 / 3              # F18 gate: >= +0.01, CI above 0, better on >= 2/3 of the scans
ACO, ACO_NN, P_OURS = "ACO: MMAS + ACO_R (ours)", "ACO, no nudging", "prompt colony (ours)"
CHECKPOINTS = [25, 50, 100, 200, 300, 400, 600, 800, 1000]; READ_AT = [200, 600, 1000]
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}

def read_shards(folder, stem):
    '''One file per shard (stem_s<k>.csv); a shard found twice (e.g. a resumed copy) keeps its longest file.'''
    best = {}
    for r in INPUT_ROOTS:
        for p in Path(r).rglob(f"{folder}/{stem}_s*.csv"):
            k = p.stem.split("_s")[-1]; n = sum(1 for _ in open(p))
            if k not in best or n > best[k][0]: best[k] = (n, p)
    for k, (n, p) in sorted(best.items()): print(f"  {folder}/{p.name}: {n - 1} rows ({p})")
    return pd.concat([pd.read_csv(p).assign(shard=int(k)) for k, (n, p) in best.items()], ignore_index=True) if best else pd.DataFrame()

print("fx10a shards:"); RUNS = read_shards("fx10_nic", "methods_per_run"); REFS = read_shards("fx10_nic", "references_per_scan")
print("fx10b shards:"); ROWS9 = read_shards("fx10_prompts", "prompt_methods_per_run"); REF9 = read_shards("fx10_prompts", "prompt_references_per_scan")
assert len(RUNS) and len(ROWS9), "Add all fx10a and fx10b copies as inputs"
REFS = REFS.drop_duplicates(["site", "case", "label"], keep="last"); REF9 = REF9.drop_duplicates(["site", "case", "label"], keep="last")
ARMS = sorted(RUNS.method.unique())
n_a, n_b = RUNS[["site", "case"]].drop_duplicates().shape[0], REF9[["site", "case"]].drop_duplicates().shape[0]
COMPLETE_A = n_a == N_TEST and len(RUNS) == len(ARMS) * SEEDS_A * N_TEST and RUNS.groupby(["site", "case", "method"]).seed.nunique().eq(SEEDS_A).all()
COMPLETE_B = n_b == N_TEST and ROWS9.groupby(["site", "case", "method"]).seed.nunique().eq(SEEDS_B).all() and ROWS9.method.nunique() == 2
print(f"fx10a: {n_a} scans, {len(RUNS)} runs, arms {ARMS} -> {'complete' if COMPLETE_A else 'NOT complete'}")
print(f"fx10b: {n_b} scans, {len(ROWS9)} runs -> {'complete' if COMPLETE_B else 'NOT complete'}")
if not (COMPLETE_A and COMPLETE_B): print("WARNING: the rules below are only final when both are complete")
"""

REPORT_HELPERS = HELPERS + "\n\n" + STATS.replace("mean rank over the development scans", "mean rank over the 64 test scans") + r"""

def gate_f18(cmp, other, n, need_better=True):
    '''F18 gate: mean >= +0.01, bootstrap CI above 0, better on >= 2/3 of the scans (N6-style tests skip the last part).'''
    r = cmp[cmp.other == other].iloc[0]; need = math.ceil(BETTER_SHARE * n)
    ok = bool(r.ours_minus_it >= MIN_GAIN and r.ci_low > 0 and (r.better_on >= need or not need_better))
    return dict(diff=r.ours_minus_it, ci_low=r.ci_low, ci_high=r.ci_high, better=int(r.better_on), worse=int(r.worse_on), need=need if need_better else None,
                p=r.p, passed=ok)
"""

REPORT_A = r"""
pd.set_option("display.width", 260)
scan_a = pd.concat([RUNS.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                    REFS[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB_A = method_table(scan_a).join(RUNS.groupby("method").agg(medsam_calls=("calls", "mean"), seconds=("seconds", "mean"), over_opt=("dice_max_seen", "mean")))
TAB_A["over_opt"] = TAB_A.over_opt - TAB_A.dice
TAB_A["never-used (I2CVB+UCL)"] = scan_a[scan_a.site.isin(["I2CVB", "UCL"])].groupby("label").dice.mean()
TAB_A = TAB_A.sort_values("dice", ascending=False); print("fx10a, 64 test scans (mean over 3 seeds per scan):"); print(TAB_A.round(3).to_string())
wide_a = scan_a.pivot_table(index=["site", "case"], columns="label", values="dice")
n = len(wide_a); RULES = {}

# H2: discrete-choice group vs continuous encodings
DISC, CONT = ["SA", "ACS (+ ACO_R)", ACO, "GA"], ["PSO", "DE"]
w2 = pd.DataFrame({"discrete (SA, ACS, ACO, GA)": wide_a[DISC].mean(1), "continuous (PSO, DE)": wide_a[CONT].mean(1)})
RULES["H2 discrete - continuous"] = gate_f18(compare(w2, "discrete (SA, ACS, ACO, GA)"), "continuous (PSO, DE)", n)
# H3: ACO vs each other algorithm (N1 replicated)
OTHERS = ["SA", "ACS (+ ACO_R)", "GA", "PSO", "DE", "random search"]
CMP_A = compare(wide_a[[ACO] + OTHERS], ACO)
for o in OTHERS: RULES[f"H3 ACO - {o}"] = gate_f18(CMP_A, o, n)
H3_ALL = all(RULES[f"H3 ACO - {o}"]["passed"] for o in OTHERS)
# H5: nudging
RULES["H5 ACO without nudging - ACO"] = gate_f18(compare(wide_a[[ACO_NN, ACO]], ACO_NN), ACO, n)
# H6: fitness bottleneck
algo_means = wide_a[ARMS].mean().sort_values(ascending=False); BEST = algo_means.index[0]
PERF = "perfect per-slice choice (C3, labels)"; c6 = compare(wide_a[[PERF, BEST]], PERF).iloc[0]
H6 = dict(best=BEST, gap=float(c6.ours_minus_it), ci_low=float(c6.ci_low), ci_high=float(c6.ci_high), passed=bool(c6.ours_minus_it >= 0.05 and c6.ci_low > 0))
print(f"\nH6: perfect choice - best algorithm ({BEST}) = {H6['gap']:+.3f} [{H6['ci_low']:+.3f}, {H6['ci_high']:+.3f}] -> {'PASS' if H6['passed'] else 'FAIL'}")
print("\nACO minus each arm and reference (reported):"); CMP_ALL = compare(wide_a, ACO); print(CMP_ALL.round(4).to_string(index=False))

READ = pd.DataFrame({b: RUNS.groupby(["method", "site", "case"])[f"dice@{b}"].mean().groupby("method").mean() for b in READ_AT})
READ.columns = [f"Dice at {b}" for b in READ_AT]; print("\nAnytime view:"); print(READ.round(3).to_string())
FR = {}
for b in READ_AT:
    FR[b] = friedman(RUNS.groupby(["method", "site", "case"])[f"dice@{b}"].mean().unstack(0), ARMS)
    print(f"Friedman at {b}: p = {FR[b][0]:.4g} | CD {FR[b][2]:.2f} | " + ", ".join(f"{m} {r:.2f}" for m, r in FR[b][1].items()))
cd_plot(FR[1000][1], FR[1000][2], OUT / "figures" / "cd_diagram_test.png", "Final test, 1000 evaluations, Nemenyi alpha 0.05")
anytime_plot(RUNS, "method", OUT / "figures" / "anytime_test.png", "Final test: learned fitness (V1), 3 seeds x 64 scans")
print(f"\nScans per hospital: {scan_a.drop_duplicates(['site', 'case']).site.value_counts().to_dict()}")
"""

REPORT_B = r"""
scan_b = pd.concat([ROWS9.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                    REF9[["label", "site", "case"] + MEAS]], ignore_index=True)
TAB_B = method_table(scan_b).join(ROWS9.groupby("method").agg(set_size=("size", "mean"), seconds=("seconds", "mean"), over_opt=("dice_max_seen", "mean")))
TAB_B["over_opt"] = TAB_B.over_opt - TAB_B.dice
TAB_B["never-used (I2CVB+UCL)"] = scan_b[scan_b.site.isin(["I2CVB", "UCL"])].groupby("label").dice.mean()
TAB_B = TAB_B.sort_values("dice", ascending=False); print("fx10b, 64 test scans:"); print(TAB_B.round(3).to_string())
wide_b = scan_b.pivot_table(index=["site", "case"], columns="label", values="dice").dropna(subset=[P_OURS]); nb_ = len(wide_b)
CMP_B = compare(wide_b, P_OURS); print("\nPrompt colony minus each method / reference:"); print(CMP_B.round(4).to_string(index=False))
RULES["H1 prompt colony - MedSAM2 fair"] = gate_f18(CMP_B, "MedSAM2 fair (B3)", nb_)
RULES["H4 prompt colony - random search"] = gate_f18(CMP_B, "random search", nb_, need_better=False)
"""

REPORT_SUM = r"""
R = pd.DataFrame(RULES).T.infer_objects()
order = np.argsort(R.p.values); run, holm = 0.0, np.zeros(len(R))
for i, j in enumerate(order):
    run = max(run, min(1.0, R.p.values[j] * (len(R) - i))); holm[j] = run
R["p_holm (10 tests)"] = holm
R = R.loc[[k for k in ["H1 prompt colony - MedSAM2 fair", "H2 discrete - continuous"] + [f"H3 ACO - {o}" for o in OTHERS] +
           ["H4 prompt colony - random search", "H5 ACO without nudging - ACO"] if k in R.index]]
print("F18 rules (gate: >= +0.01, CI above 0, better on >= 2/3 of the scans; H4 without the last part):")
print(R.to_string(float_format=lambda x: f"{x:.4f}"))
print(f"H3, 'ACO is the best algorithm' (all 6 pairs): {'PASSED' if H3_ALL else 'NOT PASSED'}")
print(f"H6, fitness bottleneck: {'PASSED' if H6['passed'] else 'NOT PASSED'} ({H6})")
TAB_A.to_csv(OUT / "fx10a_methods.csv"); TAB_B.to_csv(OUT / "fx10b_methods.csv"); R.to_csv(OUT / "fx10_rules.csv")
CMP_ALL.to_csv(OUT / "fx10a_comparisons.csv", index=False); CMP_B.to_csv(OUT / "fx10b_comparisons.csv", index=False); READ.to_csv(OUT / "fx10a_anytime.csv")
info = dict(task="fixes fx10: final test, 64 scans (rules F18)", complete_a=COMPLETE_A, complete_b=COMPLETE_B, rules=R.reset_index().to_dict("records"),
            h3_all=H3_ALL, h6=H6, friedman={b: dict(p=FR[b][0], cd=FR[b][2], ranks=FR[b][1].to_dict()) for b in READ_AT})
(OUT / "fx10_info.json").write_text(json.dumps(info, indent=1, default=str))
lines = ["# Fixes fx10: the final test on 64 unseen scans (rules: FIXES_LOG F18)", "",
         f"- fx10a complete: {COMPLETE_A} | fx10b complete: {COMPLETE_B}", "", "## Rules", "", R.to_string(float_format=lambda x: f"{x:.4f}"), "",
         f"- H3 'ACO is the best' (all 6): {'PASSED' if H3_ALL else 'NOT PASSED'}", f"- H6: {H6}", "",
         "## fx10a: NIC benchmark", "", TAB_A.round(3).to_string(), "", "## fx10b: prompt search", "", TAB_B.round(3).to_string(), "",
         "## Anytime", "", READ.round(3).to_string(), "", "## Friedman", ""] + \
        [f"- {b}: p = {FR[b][0]:.4g}, CD {FR[b][2]:.2f}, " + ", ".join(f"{m} {r:.2f}" for m, r in FR[b][1].items()) for b in READ_AT]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {(time.time() - T_START) / 60:.1f} min")
"""

save([md(FX10R_TITLE), md("## 1 · Load every shard and check completeness"), code(REPORT_LOAD),
      md("## 2 · Statistics helpers (fx4 / fx8, unchanged) and the F18 gate"), code(REPORT_HELPERS),
      md("## 3 · fx10a: NIC benchmark, rules H2, H3, H5, H6"), code(REPORT_A),
      md("## 4 · fx10b: prompt search, rules H1, H4"), code(REPORT_B),
      md("## 5 · All rules with Holm correction, files"), code(REPORT_SUM)],
     "fx10_report.ipynb")
