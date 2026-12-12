"""
Builds the one-shot final test (rules: fixes/FIXES_LOG.md, entry F18 and its amendments; amendment 2 sets this design):

  fixes/notebooks/fx10_0_test_proposer.ipynb   DA5 nnU-Net maps for the 64 test scans (fx6's saved model, no training)
  fixes/notebooks/fx10a_nic_test.ipynb         outline choice: DV + 8 NIC algorithms in fx11's setup (2 shards)
  fixes/notebooks/fx10b_prompt_test.ipynb      the final system: fx12's hybrid (prompt search, DV inside) + baselines (3 shards)
  fixes/notebooks/fx10_report.ipynb            merges the shards and applies the rules T1-T7 (CPU)

fx10a reuses fx11's cells and fx10b reuses fx12's cells (via build_nic_notebooks / build_fx12_notebook) with small patches:
the evaluated scans are the test shard instead of the 12 development scans, and nothing is printed per test scan.
fx10_0 reuses fx6's cells verbatim where possible.
Run from the repository root:   python fixes/code/build_fx10_notebooks.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_nic_notebooks import (NB_DIR, md, code, src, patch, save, setup_cells, SETTINGS_FX4, DA5_CELL, MEDSAM2_RUNS,
                                 PART_A, MODEL_CELL, METHODS, STATS, V1_CELL, RUN_MEDSAM2_MULTI, PROMPTS9,
                                 NIC_SET11, SCORE_DV, FX11_SET, TUNING11)
from build_fx12_notebook import FX12_SET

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
# Shared pieces of fx10a / fx10b (F18 amendment 2)
# =================================================================================================
SHARD_A = r"""
# ---- which part of the test set this copy runs (FIXES_LOG F18, amendment 2) ----
SHARD, N_SHARDS = 0, 2        # fx10a: run 2 copies with SHARD = 0, 1 (e.g. one per Kaggle account); change nothing else
"""
SHARD_B = r"""
# ---- which part of the test set this copy runs (FIXES_LOG F18, amendment 2) ----
SHARD, N_SHARDS = 0, 3        # fx10b: run 3 copies with SHARD = 0, 1, 2 (e.g. one per Kaggle account); change nothing else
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
V1_T = patch(V1_CELL, '''print(f"V1 model ready | development outline AUC''', '''print(f"V1 model ready | outline AUC on this shard's test scans''')

TEST_MD = r"""
## 10 · The final test set, this shard, and the DA5 proposer with the fallback window

The 64 test scans are the 74 held-out scans minus the 10 that v1.3 trained on (FIXES_LOG F18). They are interleaved over the hospitals and split into shards. As in fx11 / fx12, fx6's DA5 map leads (here predicted by fx10_0), and the RUNMC location window takes over if DA5 finds almost nothing. RUNMC scans keep B1's out-of-fold maps.
"""


def setup_fx10(title, out_name, shard_cell):
    """fx11 / fx12's shared setup (DV kept), on this shard's test scans."""
    return [md(title), code(shard_cell)] + setup_cells(out_name) + [
        md("## 9 · Settings: fx4's (unchanged) and the NIC ones (DV allowed, as fx11 / fx12)"), code(SETTINGS_FX4), code(NIC_SET11),
        md(TEST_MD), code(TEST_DA5),
        md("## 11 · MedSAM2 from 3 key slices (fx4, unchanged)"), code(MEDSAM2_RUNS),
        md("## 12 · Part A: problems, label-free features, the bank (as fx8 / fx11 / fx12)"), code(PART_A),
        md("## 13 · Part B: the new score F, the shape prior and **DV** (fx4, unchanged), and the precision model V0"),
        code(SCORE_DV), code(MODEL_T),
        md("## 14 · The V1 precision model (adopted in F16; the fitness of the final test) and the true-Dice score"), code(V1_T)]


# =================================================================================================
# fx10a: outline choice, DV + the NIC benchmark, fx11's setup
# =================================================================================================
FX10A_TITLE = r"""
# PheroSAM-3D fixes, notebook 10a: the final test of outline choice: DV and the nature-inspired optimisers (64 unseen scans, one shard)

**Rules:** `fixes/FIXES_LOG.md`, F18 amendment 2 (rules T4–T7), written before any fx10a / fx10b result. **Run once.** No setting is changed after seeing the results.

- **Test scans:** the 74 held-out scans minus the 10 that v1.3 trained on = **64**. This copy runs one shard: set `SHARD` in the first code cell.
- **Frozen method:** exactly fx11's E1 setup:
  - C3 candidates, the DA5 proposer with the fallback window;
  - fitness F with the **V1** precision model;
  - **no box nudging**;
  - equal tuning on weakened RUNMC (6 configurations each, by F, out-of-fold V1 models);
  - budget 1000, 5 seeds.
- **Arms:**
  - **DV (exact)**;
  - ACO (ours), ACS, GA, SA, PSO, DE, CMA-ES, random search;
  - "ACO with nudging (fx8 version)", a reported arm.
- **References:**
  - DV with the true score (labels, a limit);
  - the perfect per-slice choice (labels);
  - the greedy path;
  - MedSAM2 fair / vote;
  - nnU-Net DA5 / B1;
  - MedSAM + DA5 box.
- **Nothing is printed per test scan.** The results are read once, in `fx10_report`.

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs:
  - `v1-1-taskb1`;
  - `nic-ph2-step1`;
  - **the finished fx10_0 notebook**.
- Make 2 copies with `SHARD = 0, 1`, and Save & Run All each.
- **Estimate:** 1.5–3 h per shard. The 11 h guard and resume work as in fx8: if a shard stops, run it again with its own output attached.
- **Send back** each saved notebook and its folder `fx10_nic/`.
"""

FX11_SET_T = patch(FX11_SET, 'ALGOS11 = [ACO, "ACS (+ ACO_R)", "GA", "SA", "random search"]       # PSO, DE, CMA-ES left out (F19)',
                   'ALGOS11 = list(NIC)                                                  # F18 amendment 2: all 8 algorithms')

RUN_A = r"""
# ---- F18 amendment 2: DV, 8 algorithms without nudging, and the fx8-style ACO with nudging, on this shard's test scans ----
NUDGED = "ACO with nudging (fx8 version)"
ARMS = list(NIC) + [NUDGED]
RUNS = previous_rows(f"methods_per_run_s{SHARD}.csv"); REFS = previous_rows(f"references_per_scan_s{SHARD}.csv")
DONE = {(x["site"], x["case"]) for x in REFS}; RUNS = [x for x in RUNS if (x["site"], x["case"]) in DONE]   # resume: finished scans only
t0 = time.time(); STOPPED = False
for i, k in enumerate(interleave(dev_list)):
    if k in DONE: continue
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]; sp = P.spacing; refs, rows = [], []
    v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"])
    def add_ref(lab, m, F=np.nan): refs.append(dict(site=k[0], case=k[1], label=lab, lead=v["lead"], F=F, **measures(m, P.gt, sp)))
    TrueScore().attach(P); add_ref("DV, true score (labels)", *dv_mask(P))
    add_ref("perfect per-slice choice (C3, labels)", P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]))
    v1_score(0.0).attach(P)
    m_dv, F_DV = dv_mask(P); add_ref("DV (exact)", m_dv, F_DV)
    add_ref("greedy path (no search)", P.ids_to_mask(P.resolve(greedy_idx(P)[None])[0]))
    zero = np.zeros(P.gt.shape, bool)
    add_ref("MedSAM2 fair (B3)", M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else zero)
    add_ref("MedSAM2, 3 key slices (vote)", (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else zero)
    add_ref("nnU-Net DA5 alone", v["da5"] > 0.5); add_ref("nnU-Net B1 ensemble alone", v["b1_ens"] > 0.5)
    add_ref("MedSAM + DA5 box", medsam_nnunet_box(dict(v, prob=v["da5"])))
    for name in ARMS:
        ta = time.time()
        for sd in SEEDS_N1:
            if not time_left(): STOPPED = True; break
            row = run_one(P, ACO, sd, BUDGET_N1, refine=True) if name == NUDGED else run_one(P, name, sd, BUDGET_N1, refine=False)
            rows.append(dict(site=k[0], case=k[1], method=name, seed=sd, budget=BUDGET_N1, F_dv=F_DV, beats_dv_F=bool(row["fitness"] > F_DV + 1e-6), **row))
        print(f"   {k[0]} {k[1]} | {name}: {time.time() - ta:.0f} s | RAM {ram_gb():.1f} GB | {(time.time() - T_START) / 3600:.2f} h", flush=True)
        if STOPPED: break
    v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if STOPPED: print(f"STOPPED by the {MAX_HOURS} h guard: run again with this output attached (this scan is redone)"); break
    RUNS += rows; REFS += refs
    pd.DataFrame(RUNS).to_csv(OUT / f"methods_per_run_s{SHARD}.csv", index=False); pd.DataFrame(REFS).to_csv(OUT / f"references_per_scan_s{SHARD}.csv", index=False)
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s (scan {i + 1} of {len(dev_list)})", flush=True)
RUNS, REFS = pd.DataFrame(RUNS), pd.DataFrame(REFS)
print(f"Runs done in {(time.time() - t0) / 60:.1f} min")
"""

SHARD_RESULT_A = r"""
n_expected = len(ARMS) * len(SEEDS_N1) * len(dev_list)
n_scans = REFS[["site", "case"]].drop_duplicates().shape[0] if len(REFS) else 0
COMPLETE = len(RUNS) == n_expected and n_scans == len(dev_list)
print(f"Shard {SHARD} of {N_SHARDS}: {len(RUNS)} of {n_expected} runs, {n_scans} of {len(dev_list)} scans"
      + (" -> complete" if COMPLETE else " -> NOT complete: run this shard again with its output attached"))
(OUT / f"shard_{SHARD}_info.json").write_text(json.dumps(dict(task="fixes fx10a: outline choice, DV + NIC (F18 amendment 2)", shard=SHARD,
     n_shards=N_SHARDS, scans=dev_list, complete=COMPLETE, n_runs=len(RUNS), n_expected=n_expected, arms=ARMS, tuned=TUNED,
     seeds=SEEDS_N1, budget=BUDGET_N1, fitness="F, V1, no nudging (except the nudged ACO arm)", g_scale=G_SCALE,
     fallback_ml=FALLBACK_ML, medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1)), indent=1, default=str))
print("No results are printed here on purpose: the rules are applied in fx10_report after all shards finish.")
"""

save(setup_fx10(FX10A_TITLE, "fx10_nic", SHARD_A) + [
    md("## 15 · The search algorithms (fx8's code)"), code(METHODS),
    md("## 16 · fx11's settings and helpers (DV answer, V1 fitness, out-of-fold V1 models), with all 8 algorithms"), code(FX11_SET_T),
    md("## 17 · Equal tuning on weakened RUNMC (fx11: 6 configurations each, by F with out-of-fold V1 models, no nudging)"), code(TUNING11),
    md("## 18 · Runs on this shard's test scans: DV, 8 algorithms × 5 seeds (no nudging), ACO with nudging, references"), code(RUN_A),
    md("## 19 · Completeness check (the rules come in fx10_report)"), code(SHARD_RESULT_A)],
    "fx10a_nic_test.ipynb")

# =================================================================================================
# fx10b: the final system, fx12's hybrid, and its baselines
# =================================================================================================
FX10B_TITLE = r"""
# PheroSAM-3D fixes, notebook 10b: the final test of the final system: prompt search with DV inside (64 unseen scans, one shard)

**Rules:** `fixes/FIXES_LOG.md`, F18 amendment 2 (rules T1–T3), written before any fx10a / fx10b result. **Run once.**

- **Test scans:** as fx10a (64 scans). This copy runs one shard: set `SHARD` in the first code cell.
- **Frozen method:** exactly fx12:
  - a search proposes 1–5 MedSAM2 prompts (fx9's 21-prompt space);
  - MedSAM2's outlines join the C3 candidates;
  - **DV** picks one outline or none per slice;
  - F of DV's answer is the fitness;
  - V1 precision model;
  - 30 MedSAM2 runs per method and scan;
  - every method tries the fair prompt first.
- **Arms (3 seeds):**
  - **hybrid prompt colony (ours)**;
  - hybrid random search;
  - hybrid simulated annealing;
  - hybrid GA;
  - the fx9-style prompt colony (MedSAM2's outline alone), as a reference.
- **References:**
  - DV alone;
  - DV with the true score (labels);
  - the perfect per-slice choice (labels);
  - MedSAM2 fair / vote;
  - nnU-Net DA5;
  - the best tried set (labels).
- **Nothing is printed per test scan.** The results are read once, in `fx10_report`.

**How to run on Kaggle:**
- GPU T4, Internet on.
- Inputs:
  - `v1-1-taskb1`;
  - `nic-ph2-step1`;
  - **the finished fx10_0 notebook**.
- Make 3 copies with `SHARD = 0, 1, 2`, and Save & Run All each.
- **Estimate:** 4–6 h per shard (fx12: about 17 min per scan for 6 arms × 5 seeds; here 5 arms × 3 seeds). If a shard stops, run it again with its own output attached, and it skips the finished scans.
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
                  "GROW9, MAX_SET9, BUDGET9, SEEDS9 = 0.15, 5, 30, [0, 1, 2]          # F18 amendment 2: 3 seeds")
PROMPTS_T = patch(PROMPTS_T, 'PROMPT_METHODS = {P_OURS: prompt_colony, "GA": ga_prompts, "(1+1)-EA": ea_prompts, "simulated annealing": sa_prompts, "random search": random_prompts}',
                  'PROMPT_METHODS = {P_OURS: prompt_colony, "random search": random_prompts, "simulated annealing": sa_prompts, "GA": ga_prompts}   # F18 amendment 2')

RUN_B = r"""
# ---- F18 amendment 2: the final system (fx12's hybrid) and its baselines on this shard's test scans ----
ARMS_B = list(HYB) + [FX9_OURS]
REFS12 = previous_rows(f"prompt_references_per_scan_s{SHARD}.csv"); DONE12 = {(x["site"], x["case"]) for x in REFS12}
ROWS12 = [x for x in previous_rows(f"prompt_methods_per_run_s{SHARD}.csv") if (x["site"], x["case"]) in DONE12]   # resume: finished scans only
t0 = time.time(); STOPPED = False
for i, k in enumerate(interleave(dev_list)):
    if k in DONE12: continue
    ts = time.time(); P, M = DEV_P[k], DEV_M[k]; refs, rows = [], []
    v = get_vol(*k); P.decode_fn = emb_decoder(v, v["emb"]); sp = P.spacing; n0 = len(P.recs)
    def add_ref(lab, m, F=np.nan): refs.append(dict(site=k[0], case=k[1], label=lab, F=F, **measures(m, P.gt, sp)))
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
        arms = [(name, fn, HP) for name, fn in HYB.items()] + [(FX9_OURS, prompt_colony, PP)]
        for name, fn, prob in arms:
            ta = time.time()
            for sd in SEEDS9:
                if not time_left(): STOPPED = True; break
                tm = time.time(); B = fn(prob, np.random.default_rng(sd), fair); best = prob.eval(B.best)
                rows.append(dict(site=k[0], case=k[1], method=name, seed=sd, **measures(P.ids_to_mask(best["ids"]), P.gt, sp), F=best["F"],
                                 set=str([(prompts[j]["frac"], prompts[j]["src"]) for j in B.best]), size=len(B.best),
                                 prompt_outlines_used=best.get("n_used", np.nan), dice_max_seen=max(x[2] for x in B.traj),
                                 runs_used=BUDGET9 - B.left, seconds=time.time() - tm))
            print(f"   {k[0]} {k[1]} | {name}: {time.time() - ta:.0f} s | {RUN.calls} MedSAM2 runs so far | RAM {ram_gb():.1f} GB", flush=True)
            if STOPPED: break
        if not STOPPED: add_ref("best tried set by true Dice (hybrid, limit)", P.ids_to_mask(max(HP.cache.values(), key=lambda r: r["dice"])["ids"]))
        runs_used = RUN.calls; del HP, PP, RUN
    trim(P, n0); v.pop("emb", None); P.decode_fn = None; del v
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if STOPPED: print(f"STOPPED by the {MAX_HOURS} h guard: run again with this output attached (this scan is redone)"); break
    ROWS12 += rows; REFS12 += refs
    pd.DataFrame(ROWS12).to_csv(OUT / f"prompt_methods_per_run_s{SHARD}.csv", index=False)
    pd.DataFrame(REFS12).to_csv(OUT / f"prompt_references_per_scan_s{SHARD}.csv", index=False)
    print(f"{k[0]} {k[1]}: {time.time() - ts:.0f} s, {runs_used} MedSAM2 runs (scan {i + 1} of {len(dev_list)})", flush=True)
ROWS12, REFS12 = pd.DataFrame(ROWS12), pd.DataFrame(REFS12)
print(f"Runs done in {(time.time() - t0) / 60:.1f} min")
"""

SHARD_RESULT_B = r"""
n_scans = REFS12[["site", "case"]].drop_duplicates().shape[0] if len(REFS12) else 0; COMPLETE = n_scans == len(dev_list)
print(f"Shard {SHARD} of {N_SHARDS}: {n_scans} of {len(dev_list)} scans, {len(ROWS12)} runs"
      + (" -> complete" if COMPLETE else " -> NOT complete: run this shard again with its output attached"))
(OUT / f"shard_{SHARD}_info.json").write_text(json.dumps(dict(task="fixes fx10b: final system, prompt search with DV inside (F18 amendment 2)",
     shard=SHARD, n_shards=N_SHARDS, scans=dev_list, complete=COMPLETE, arms=ARMS_B, seeds=SEEDS9, budget_runs=BUDGET9, max_set=MAX_SET9,
     fitness="F, V1 precision model", medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1)), indent=1, default=str))
print("No results are printed here on purpose: the rules are applied in fx10_report after all shards finish.")
"""

save(setup_fx10(FX10B_TITLE, "fx10_prompts", SHARD_B) + [
    md("## 15 · MedSAM2 with several prompts at once (fx5, unchanged)"), code(RUN_MEDSAM2_MULTI),
    md("## 16 · fx9's prompts, cached evaluator and methods (four arms here, 3 seeds)"), code(PREV_ROWS), code(PROMPTS_T),
    md("## 17 · fx12: V1 fitness and DV answer, the shared MedSAM2 cache and the hybrid evaluator (unchanged)"), code(FX12_SET),
    md("## 18 · Runs on this shard's test scans"), code(RUN_B),
    md("## 19 · Completeness check (the rules come in fx10_report)"), code(SHARD_RESULT_B)],
    "fx10b_prompt_test.ipynb")

# =================================================================================================
# fx10_report: merge the shards, apply the rules T1-T7 (CPU)
# =================================================================================================
_s = SETTINGS_FX4
HELPERS = _s[_s.index("def boot_ci("):]
HELPERS = HELPERS[:HELPERS.index("return tab.join(") + len("return tab.join(scan.pivot_table(index=\"label\", columns=\"site\", values=\"dice\"))")]
assert "def compare(" in HELPERS and "def gate(" in HELPERS and "MEAS = [" in HELPERS

FX10R_TITLE = r"""
# PheroSAM-3D fixes, notebook 10 report: the final test, all shards merged, rules T1–T7 (F18 amendment 2)

**Rules:** `fixes/FIXES_LOG.md`, F18 amendment 2, written before any fx10a / fx10b result. This notebook only reads the shard outputs and applies the rules; it changes nothing.

**How to run on Kaggle:**
- CPU is enough, no Internet needed.
- Inputs: **all finished fx10a copies (2) and fx10b copies (3)**.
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
N_TEST, SEEDS_A, SEEDS_B, N_ARMS_A, N_ARMS_B = 64, 5, 3, 9, 5
MIN_GAIN, BETTER_SHARE = 0.01, 2 / 3              # gate: >= +0.01, CI above 0, better on >= 2/3 of the scans
ACO, NUDGED, DV = "ACO: MMAS + ACO_R (ours)", "ACO with nudging (fx8 version)", "DV (exact)"
ALGOS8 = [ACO, "ACS (+ ACO_R)", "GA", "SA", "PSO", "DE", "CMA-ES", "random search"]
H_OURS, H_RS = "hybrid: prompt colony (ours)", "hybrid: random search"
HYB4 = [H_OURS, H_RS, "hybrid: simulated annealing", "hybrid: GA"]
FX9_OURS = "fx9-style: prompt colony (ours) (MedSAM2 outline alone)"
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
print("fx10b shards:"); ROWS12 = read_shards("fx10_prompts", "prompt_methods_per_run"); REFS12 = read_shards("fx10_prompts", "prompt_references_per_scan")
assert len(RUNS) and len(ROWS12), "Add all fx10a and fx10b copies as inputs"
REFS = REFS.drop_duplicates(["site", "case", "label"], keep="last"); REFS12 = REFS12.drop_duplicates(["site", "case", "label"], keep="last")
n_a, n_b = REFS[["site", "case"]].drop_duplicates().shape[0], REFS12[["site", "case"]].drop_duplicates().shape[0]
COMPLETE_A = (n_a == N_TEST and RUNS.method.nunique() == N_ARMS_A and len(RUNS) == N_ARMS_A * SEEDS_A * N_TEST
              and RUNS.groupby(["site", "case", "method"]).seed.nunique().eq(SEEDS_A).all())
COMPLETE_B = (n_b == N_TEST and ROWS12.method.nunique() == N_ARMS_B
              and ROWS12.groupby(["site", "case", "method"]).seed.nunique().eq(SEEDS_B).all())
print(f"fx10a: {n_a} scans, {len(RUNS)} runs, arms {sorted(RUNS.method.unique())} -> {'complete' if COMPLETE_A else 'NOT complete'}")
print(f"fx10b: {n_b} scans, {len(ROWS12)} runs, arms {sorted(ROWS12.method.unique())} -> {'complete' if COMPLETE_B else 'NOT complete'}")
if not (COMPLETE_A and COMPLETE_B): print("WARNING: the rules below are only final when both are complete")
"""

REPORT_HELPERS = HELPERS + "\n\n" + STATS.replace("mean rank over the development scans", "mean rank over the 64 test scans") + r"""

def gate_t(cmp, other, n, need_better=True):
    '''Amendment-2 gate: mean >= +0.01, bootstrap CI above 0, better on >= 2/3 of the scans (T3 skips the last part).'''
    r = cmp[cmp.other == other].iloc[0]; need = math.ceil(BETTER_SHARE * n)
    ok = bool(r.ours_minus_it >= MIN_GAIN and r.ci_low > 0 and (r.better_on >= need or not need_better))
    return dict(diff=float(r.ours_minus_it), ci_low=float(r.ci_low), ci_high=float(r.ci_high), better=int(r.better_on),
                worse=int(r.worse_on), need=need if need_better else None, p=float(r.p), passed=ok)

def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); out = np.zeros(len(ps)); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, ps[j] * (len(ps) - i))); out[j] = run
    return out

def table(rows, refs, extra):
    scan = pd.concat([rows.rename(columns={"method": "label"}).groupby(["label", "site", "case"])[MEAS].mean().reset_index(),
                      refs[["label", "site", "case"] + MEAS]], ignore_index=True)
    tab = method_table(scan).join(rows.groupby("method").agg(**extra))
    tab["never-used (I2CVB+UCL)"] = scan[scan.site.isin(["I2CVB", "UCL"])].groupby("label").dice.mean()
    return scan, tab
"""

REPORT_B = r"""
pd.set_option("display.width", 260); RULES = {}
scan_b, TAB_B = table(ROWS12, REFS12, dict(set_size=("size", "mean"), prompt_outlines_used=("prompt_outlines_used", "mean"),
                                           seconds=("seconds", "mean"), over_opt=("dice_max_seen", "mean")))
TAB_B["over_opt"] = TAB_B.over_opt - TAB_B.dice; TAB_B = TAB_B.sort_values("dice", ascending=False)
print("fx10b: the final system and its baselines, 64 test scans (mean over 3 seeds per scan):"); print(TAB_B.round(3).to_string())
wide_b = scan_b.pivot_table(index=["site", "case"], columns="label", values="dice").dropna(subset=[H_OURS]); nb_ = len(wide_b)
CMP_B = compare(wide_b, H_OURS); print("\nHybrid colony (ours) minus each method / reference:"); print(CMP_B.round(4).to_string(index=False))
RULES["T1 hybrid colony - MedSAM2 fair"] = gate_t(CMP_B, "MedSAM2 fair (B3)", nb_)
RULES["T2 hybrid colony - DV alone"] = gate_t(CMP_B, "DV alone (C3, exact)", nb_)
RULES["T3 hybrid colony - hybrid random search"] = gate_t(CMP_B, H_RS, nb_, need_better=False)
wb = wide_b[HYB4].dropna(); ranks_b = wb.rank(axis=1, ascending=False).mean().sort_values()
fp_b = stats.friedmanchisquare(*[wb[c] for c in HYB4]).pvalue if len(wb) >= 2 else np.nan
print(f"\nHybrid methods, Friedman p = {fp_b:.4g} | mean ranks: " + ", ".join(f"{m} {r:.2f}" for m, r in ranks_b.items()))
"""

REPORT_A = r"""
scan_a, TAB_A = table(RUNS, REFS, dict(medsam_calls=("calls", "mean"), seconds=("seconds", "mean"), over_opt=("dice_max_seen", "mean")))
TAB_A["over_opt"] = TAB_A.over_opt - TAB_A.dice; TAB_A = TAB_A.sort_values("dice", ascending=False)
print("fx10a: outline choice, 64 test scans (mean over 5 seeds per scan):"); print(TAB_A.round(3).to_string())
wide_a = scan_a.pivot_table(index=["site", "case"], columns="label", values="dice"); n = len(wide_a)
# T4: discrete-choice group vs continuous encodings
DISC, CONT = ["SA", "ACS (+ ACO_R)", ACO, "GA"], ["PSO", "DE", "CMA-ES"]
w4 = pd.DataFrame({"discrete (SA, ACS, ACO, GA)": wide_a[DISC].mean(1), "continuous (PSO, DE, CMA-ES)": wide_a[CONT].mean(1)})
RULES["T4 discrete - continuous"] = gate_t(compare(w4, "discrete (SA, ACS, ACO, GA)"), "continuous (PSO, DE, CMA-ES)", n)
# T5: ACO vs each other algorithm
OTHERS = [a for a in ALGOS8 if a != ACO]; CMP_A = compare(wide_a[[ACO] + OTHERS], ACO)
for o in OTHERS: RULES[f"T5 ACO - {o}"] = gate_t(CMP_A, o, n)
T5_ALL = all(RULES[f"T5 ACO - {o}"]["passed"] for o in OTHERS)
# T6: does any NIC algorithm beat DV?
T6 = pd.DataFrame({a: gate_t(compare(wide_a[[a, DV]], a), DV, n) for a in ALGOS8}).T.infer_objects(); T6["p_holm (8 tests)"] = holm(T6.p.values)
T6_ANY = bool(T6.passed.any())
print("\nT6: each algorithm minus DV (an algorithm beats DV only if it passes the gate):"); print(T6.to_string(float_format=lambda x: f"{x:.4f}"))
DVCHK = RUNS[RUNS.method.isin(ALGOS8)].assign(gap=lambda d: d.fitness - d.F_dv).groupby("method").agg(
    share_runs_F_above_DV=("beats_dv_F", "mean"), mean_F_minus_DV=("gap", "mean"))
print("\nDV optimality check:"); print(DVCHK.round(5).to_string())
# T7: the score is the main limit
PERF = "perfect per-slice choice (C3, labels)"; BEST = wide_a[[DV] + ALGOS8].mean().idxmax(); c7 = compare(wide_a[[PERF, BEST]], PERF).iloc[0]
T7 = dict(best=BEST, gap=float(c7.ours_minus_it), ci_low=float(c7.ci_low), ci_high=float(c7.ci_high), passed=bool(c7.ours_minus_it >= 0.05 and c7.ci_low > 0))
print(f"\nT7: perfect choice - best method ({BEST}) = {T7['gap']:+.3f} [{T7['ci_low']:+.3f}, {T7['ci_high']:+.3f}] -> {'PASS' if T7['passed'] else 'FAIL'}")
# reported: nudging, the hybrid vs the fx9-style colony
NUDGE = gate_t(compare(wide_a[[ACO, NUDGED]], ACO), NUDGED, n)
print(f"Reported: ACO without nudging - ACO with nudging = {NUDGE['diff']:+.4f} [{NUDGE['ci_low']:+.4f}, {NUDGE['ci_high']:+.4f}], {NUDGE['better']}/{NUDGE['worse']}")
H9 = compare(wide_b[[H_OURS, FX9_OURS]].dropna(), H_OURS).iloc[0]
print(f"Reported: hybrid colony - fx9-style colony = {H9.ours_minus_it:+.4f} [{H9.ci_low:+.4f}, {H9.ci_high:+.4f}], {H9.better_on}/{H9.worse_on}")

R_A = RUNS[RUNS.method.isin(ALGOS8)]
READ = pd.DataFrame({b: R_A.groupby(["method", "site", "case"])[f"dice@{b}"].mean().groupby("method").mean() for b in READ_AT})
READ.columns = [f"Dice at {b}" for b in READ_AT]; print(f"\nAnytime view (DV, exact: {wide_a[DV].mean():.3f}):"); print(READ.round(3).to_string())
FR = {}
for b in READ_AT:
    wbb = R_A.groupby(["method", "site", "case"])[f"dice@{b}"].mean().unstack(0); wbb[DV] = wide_a[DV].reindex(wbb.index)
    FR[b] = friedman(wbb, [DV] + ALGOS8)
    print(f"Friedman (DV + 8 algorithms) at {b}: p = {FR[b][0]:.4g} | CD {FR[b][2]:.2f} | " + ", ".join(f"{m} {r:.2f}" for m, r in FR[b][1].items()))
cd_plot(FR[1000][1], FR[1000][2], OUT / "figures" / "cd_diagram_test.png", "Final test: DV and 8 algorithms, 1000 evaluations, Nemenyi alpha 0.05")
anytime_plot(R_A, "method", OUT / "figures" / "anytime_test.png", "Final test: fitness F (V1), no nudging, 5 seeds x 64 scans")
print(f"\nScans per hospital: {scan_a.drop_duplicates(['site', 'case']).site.value_counts().to_dict()}")
"""

REPORT_SUM = r"""
R = pd.DataFrame(RULES).T.infer_objects(); R["p_holm (11 tests)"] = holm(R.p.values)
R = R.loc[[k for k in ["T1 hybrid colony - MedSAM2 fair", "T2 hybrid colony - DV alone", "T3 hybrid colony - hybrid random search",
                       "T4 discrete - continuous"] + [f"T5 ACO - {o}" for o in OTHERS] if k in R.index]]
print("Rules (gate: >= +0.01, CI above 0, better on >= 2/3 of the scans; T3 without the last part):")
print(R.to_string(float_format=lambda x: f"{x:.4f}"))
print(f"T5, 'ACO is the best algorithm at outline choice' (all 7): {'PASSED' if T5_ALL else 'NOT PASSED'}")
print(f"T6, a NIC algorithm beats DV: {'YES: ' + ', '.join(T6.index[T6.passed]) if T6_ANY else 'NO'}")
print(f"T7, the score is the main limit: {'PASSED' if T7['passed'] else 'NOT PASSED'} ({T7})")
for f, x in [("fx10a_methods.csv", TAB_A), ("fx10b_methods.csv", TAB_B), ("fx10_rules.csv", R), ("fx10_t6_nic_vs_dv.csv", T6),
             ("fx10a_dv_check.csv", DVCHK), ("fx10a_anytime.csv", READ)]: x.to_csv(OUT / f)
CMP_A.to_csv(OUT / "fx10a_comparisons.csv", index=False); CMP_B.to_csv(OUT / "fx10b_comparisons.csv", index=False)
info = dict(task="fixes fx10: final test, 64 scans (F18 amendment 2)", complete_a=COMPLETE_A, complete_b=COMPLETE_B,
            rules=R.reset_index().to_dict("records"), t5_all=T5_ALL, t6_any=T6_ANY, t6=T6.reset_index().to_dict("records"), t7=T7,
            nudging=NUDGE, hybrid_minus_fx9_style=dict(diff=float(H9.ours_minus_it), ci_low=float(H9.ci_low), ci_high=float(H9.ci_high)),
            dv_check=DVCHK.reset_index().to_dict("records"), hybrid_friedman=dict(p=fp_b, ranks=ranks_b.to_dict()),
            friedman={b: dict(p=FR[b][0], cd=FR[b][2], ranks=FR[b][1].to_dict()) for b in READ_AT})
(OUT / "fx10_info.json").write_text(json.dumps(info, indent=1, default=str))
lines = ["# Fixes fx10: the final test on 64 unseen scans (rules: FIXES_LOG F18 amendment 2)", "",
         f"- fx10a complete: {COMPLETE_A} | fx10b complete: {COMPLETE_B}", "", "## Rules", "", R.to_string(float_format=lambda x: f"{x:.4f}"), "",
         f"- T5 'ACO is the best' (all 7): {'PASSED' if T5_ALL else 'NOT PASSED'}", f"- T6 (a NIC algorithm beats DV): {'YES' if T6_ANY else 'NO'}",
         f"- T7: {T7}", "", T6.to_string(float_format=lambda x: f"{x:.4f}"), "",
         "## fx10b: the final system", "", TAB_B.round(3).to_string(), "", "## fx10a: outline choice", "", TAB_A.round(3).to_string(), "",
         "## DV optimality check", "", DVCHK.round(5).to_string(), "", "## Anytime", "", READ.round(3).to_string(), "", "## Friedman", ""] + \
        [f"- {b}: p = {FR[b][0]:.4g}, CD {FR[b][2]:.2f}, " + ", ".join(f"{m} {r:.2f}" for m, r in FR[b][1].items()) for b in READ_AT]
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Done in {(time.time() - T_START) / 60:.1f} min")
"""

save([md(FX10R_TITLE), md("## 1 · Load every shard and check completeness"), code(REPORT_LOAD),
      md("## 2 · Statistics helpers (fx4 / fx8, unchanged) and the gate"), code(REPORT_HELPERS),
      md("## 3 · fx10b: the final system, rules T1–T3"), code(REPORT_B),
      md("## 4 · fx10a: outline choice, rules T4–T7, nudging, anytime"), code(REPORT_A),
      md("## 5 · All rules with Holm correction, files"), code(REPORT_SUM)],
     "fx10_report.ipynb")
