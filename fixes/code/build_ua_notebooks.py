"""Builds the UA-MOACO notebooks (FIXES_LOG F24) from the frozen fx10a cells plus the tested core module.

    python fixes/code/build_ua_notebooks.py        (from the repository root, or from anywhere)

ua0_p158_da5.ipynb    GPU  fx6's saved DA5 nnU-Net predicts the 158 Prostate158 exams (no training, no Dice printed)
ua1_develop.ipynb     GPU  development: 76 shifted scans (12 dev + 64 former test, post hoc) + 60 RUNMC scans; calibration,
                           UA-MOACO vs exact DV and same-space baselines, 14 ablations, exact small instances, nested-LOHO
                           selector, D1-D5 report, freeze
ua2_final_p158.ipynb  GPU  the untouched final test (Prostate158), frozen pipeline, run once, nothing printed per exam
ua3_report.ipynb      CPU  pre-registered rules P1-P5 on the ua2 output

The fx10a cells are copied by marker (asserted unique) and patched with asserted single replacements, so a changed source
notebook stops the build instead of producing a silently different pipeline. The core (ua_moaco_core.py) is inlined
byte-for-byte with %%writefile; its SHA-256 is printed by every notebook and checked by ua2 against ua1's freeze.
"""
import ast, hashlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB_DIR = HERE.parent / "notebooks"
FX10A = json.loads((NB_DIR / "fx10a_nic_test.ipynb").read_text(encoding="utf-8"))
FX6 = json.loads((NB_DIR / "fx6_nnunet_strong.ipynb").read_text(encoding="utf-8"))
CORE = (HERE / "ua_moaco_core.py").read_text(encoding="utf-8")
CORE_SHA = hashlib.sha256(CORE.encode("utf-8")).hexdigest()
DV_EXPECTED = json.loads((HERE / "ua_dv_expected.json").read_text(encoding="utf-8"))
assert len(DV_EXPECTED) == 64


def src(c): return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def cell_with(nb, marker, kind="code"):
    hits = [src(c) for c in nb["cells"] if c["cell_type"] == kind and marker in src(c)]
    assert len(hits) == 1, f"{marker!r}: {len(hits)} cells"
    return hits[0]


def patch(text, old, new, count=1):
    assert text.count(old) == count, f"patch target found {text.count(old)} times: {old[:80]!r}"
    return text.replace(old, new)


def md(s): return dict(cell_type="markdown", metadata={}, source=s.strip("\n"))
def code(s): return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n"))


def save(cells, name):
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                         language_info=dict(name="python"), kaggle=dict(accelerator="gpu", isInternetEnabled=True)),
              nbformat=4, nbformat_minor=5)
    for i, c in enumerate(nb["cells"]): c["id"] = f"{name.split('.')[0]}-{i}"
    (NB_DIR / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return nb


# =================================================================================================
# Frozen fx10a cells
# =================================================================================================
code_cells = [src(c) for c in FX10A["cells"] if c["cell_type"] == "code"]
SETUP = [c for c in code_cells if "%pip install -q cma" in c or "T_START = time.time()" in c or "def find_b1_output" in c
         or "sam_model_registry" in c or "class MaskRec" in c]
i0 = next(i for i, c in enumerate(FX10A["cells"]) if c["cell_type"] == "code" and "%pip install -q cma" in src(c))
i1 = next(i for i, c in enumerate(FX10A["cells"]) if c["cell_type"] == "code" and "SEEDS_FX = [0, 1, 2, 3, 4]" in src(c))
SETUP_CELLS = [c for c in FX10A["cells"][i0:i1] if c["cell_type"] == "code"]      # fx10a cells 3-20 (C6 setup), verbatim
assert len(SETUP_CELLS) == 10, len(SETUP_CELLS)
SETUP_SRC = [src(c) for c in SETUP_CELLS]
SETTINGS_FX4 = cell_with(FX10A, "SEEDS_FX = [0, 1, 2, 3, 4]")
NIC_SET = cell_with(FX10A, "NIC-only settings")
MEDSAM2_RUNS = cell_with(FX10A, "def run_medsam2_p(")
PART_A = cell_with(FX10A, "def add_c3(P, M):")
SCORE_DV = cell_with(FX10A, "class NewScore:")
MODEL_CELL = cell_with(FX10A, "FINAL_MODEL = BagModel(")
V1_CELL = cell_with(FX10A, "class BagV1:")
FX11_SET = cell_with(FX10A, "def dv_mask(P):")
COHORT_SRC = cell_with(FX10A, "TEST_SITES_F18 = [")


def setup_cells(out_name):
    cells = list(SETUP_SRC)
    k = next(i for i, c in enumerate(cells) if "T_START = time.time()" in c)
    c = patch(cells[k], 'OUT = Path("/kaggle/working/fx10_nic" if IN_KAGGLE else "./fx10_nic")',
              f'OUT = Path("/kaggle/working/{out_name}" if IN_KAGGLE else "./{out_name}")')
    cells[k] = patch(c, 'TMP = Path("/tmp/fx10_nic_tmp")', f'TMP = Path("/tmp/{out_name}_tmp")')
    return cells


# ---- Part A, patched: UA descriptors per outline, RUNMC problems kept (U_REF, selector training) ----
PART_A_UA = patch(PART_A, "ROWS_A, SCANS_A, PROFILES, WEAK_P, DEV_P, DEV_M = [], [], [], {}, {}, {}",
                  "ROWS_A, SCANS_A, PROFILES, WEAK_P, DEV_P, DEV_M, SRC_P = [], [], [], {}, {}, {}, {}")
PART_A_UA = patch(PART_A_UA, "    v = get_vol(site, case, weak_seed=ws); M = medsam2_runs(v); P = build_problem(v, M)\n",
                  "    v = get_vol(site, case, weak_seed=ws); M = medsam2_runs(v); P = build_problem(v, M)\n"
                  "    add_ua_features(P, v, M)                                 # UA-MOACO: appearance, intensity, MedSAM2 vote (label-free)\n")
PART_A_UA = patch(PART_A_UA, '    if role == "runmc_weak": WEAK_P[case] = P\n',
                  '    if role == "runmc_weak": WEAK_P[case] = P\n    elif role == "runmc": SRC_P[case] = P\n')

MODEL_UA = patch(MODEL_CELL, "outline AUC on this shard's test scans (precision > 0.5)", "outline AUC on the development cohort (precision > 0.5)")
V1_UA = patch(V1_CELL, "outline AUC on this shard's test scans", "outline AUC on the development cohort")

# helpers of fx11 needed here (FOLD_V1, v1_score, dv_mask), verbatim slices of the fx11 cell
_a = FX11_SET.index("FOLD_V1 = {f: (BagV1(")
_b = FX11_SET.index("class NoisyTrue(TrueScore):")
_c = FX11_SET.index("def dv_mask(P):")
_d = FX11_SET.index("def dv_linear(P):")
HELPERS = ("from scipy.special import logsumexp\n" + FX11_SET[_a:_b] + FX11_SET[_c:_d]).rstrip() + \
          '\nprint("fx11 helpers ready (FOLD_V1, v1_score, dv_mask)")'
HELPERS_FINAL = FX11_SET[FX11_SET.index("def v1_score("):_b] + FX11_SET[_c:_d]

# =================================================================================================
# New cells shared by ua1 and ua2
# =================================================================================================
WRITE_CORE = "%%writefile ua_moaco_core.py\n" + CORE
IMPORT_CORE = r"""
import importlib, hashlib, os, sys
sys.path.insert(0, os.getcwd()); os.environ["PYTHONPATH"] = os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", "")
import ua_moaco_core as U
importlib.reload(U)
CORE_SHA = hashlib.sha256(open("ua_moaco_core.py", "rb").read()).hexdigest()
assert CORE_SHA == "%s", "ua_moaco_core.py differs from the tested core: rebuild the notebook with build_ua_notebooks.py"
import sklearn, joblib
N_JOBS = max(1, min(os.cpu_count() or 1, 4))
print("UA-MOACO core", CORE_SHA[:12], "| workers", N_JOBS, "| sklearn", sklearn.__version__)
""" % CORE_SHA

UA_FEATURES = r"""
# ---- label-free outline descriptors for UA-MOACO (FIXES_LOG F24, written before running) ----
SIG_FLOOR = 0.01                     # smallest calibrated error of an outline's precision
_AW = {}
def _aw(n):
    if n not in _AW: _AW[n] = U.area_weights(n)
    return _AW[n]

def add_ua_features(P, v, M):
    # per C3 outline: MedSAM appearance vector (256-d, mean embedding under the outline minus the slice mean),
    # T2 intensity (inside, ring, contrast), overlap with the MedSAM2 3-run vote (nnU-Net lead map > 0.5 if no MedSAM2)
    H, W_ = P.H, P.W; Ry, Rx = _aw(H), _aw(W_); emb = v["emb"]
    vote = (np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else (v["prob"] > 0.5)
    C = int(emb.shape[1])
    P.ua_app = np.zeros((P.L, P.nmax, C), np.float32); P.ua_int = np.zeros((P.L, P.nmax, 3)); P.ua_vote = np.zeros((P.L, P.nmax))
    for t, d in enumerate(P.d_of):
        ids = P.cand_ids[t]
        if len(ids) < 2: continue
        masks = np.zeros((len(ids) - 1, H, W_), bool)
        for i, r in enumerate(ids[1:]): P.recs[r].paste(masks[i])
        e = emb[d].float().cpu().numpy() if hasattr(emb[d], "cpu") else np.asarray(emb[d], np.float32)
        P.ua_app[t, 1:len(ids)] = U.appearance(e, masks, Ry, Rx)
        P.ua_int[t, 1:len(ids)] = U.intensity_stats(v["img255"][d], masks)
        P.ua_vote[t, 1:len(ids)] = (masks & vote[d][None]).sum((1, 2))
    P.ua_vote_total = float(vote.sum())
print("UA descriptors ready")
"""

INSTANCE = r"""
# ---- one UA-MOACO instance per scan (dense arrays; picklable for the worker processes) ----
def iou_table(P):
    S = np.zeros((P.L, P.nmax, P.nmax), np.float32)
    for t in range(P.L):
        ids = P.cand_ids[t]
        for a in range(1, len(ids)):
            S[t, a, a] = 1.0
            for b in range(a + 1, len(ids)): S[t, a, b] = S[t, b, a] = P.iou(ids[a], ids[b])
    return S

def make_instance(P, name, rows):
    # P must have its V1 score attached (P.dv = DV's arrays). mu = DV's own precision values, so DV is reproduced exactly.
    L, nmax, dv = P.L, P.nmax, P.dv
    sd, sc, pr = np.zeros((L, nmax)), np.zeros((L, nmax)), np.zeros((L, nmax))
    pos = {(t, int(r)): j for t in range(L) for j, r in enumerate(P.cand_ids[t])}
    hit = np.zeros((L, nmax), bool)
    for t, r, a, b, c in rows[["t", "rid", "sd_raw", "sig_cal", "prec"]].itertuples(index=False):
        j = pos[(int(t), int(r))]; sd[t, j], sc[t, j], pr[t, j], hit[t, j] = a, b, c, True
    assert hit[dv["ok"]].all(), f"{name}: outlines without a bank row"
    shp = U.ShapePrior(SHAPE_MU, SHAPE_V, SHAPE_E0, PCA_POINTS, PRIORS["log_len_mean"], PRIORS["log_len_std"], P.spacing[0])
    return U.Instance(dv["area"], dv["ok"], dv["prec"], np.maximum(sc, SIG_FLOOR), sd, P.K, dv["T"], P.scorer.G, W_SMOOTH_FX,
                      P.ua_app, P.ua_vote, P.ua_vote_total, P.spacing[0], shp, 1.0, KAPPA_EMPTY, prec=pr, G_true=float(P.gt.sum()),
                      iou_fn=U.TableIoU(iou_table(P)), intensity=P.ua_int, name=name)

def dv_path_sigma(inst):
    ref = U.dv_solve(inst, inst.mu, inst.G_hat); on = np.nonzero(ref)[0]
    return float(np.median(inst.sig_cal[on, ref[on]])) if len(on) else np.nan

def check_instance(P, inst):
    # the core reproduces DV exactly, and the shape prior equals fx4's shape_term on DV's answer
    p_fx = dv_idx(P); p_core = U.dv_solve(inst, inst.mu, inst.G_hat)
    assert p_fx is not None and np.array_equal(p_fx, p_core), f"{inst.name}: core DV differs from dv_idx"
    on = np.nonzero(p_core)[0]; a = np.zeros(P.L); a[on] = inst.area[on, p_core[on]]
    assert abs(inst.shape_fn(a, on[0], on[-1]) - shape_term(a, on[0], on[-1], P.spacing[0])) < 1e-10
    return p_core
"""

RUN_PROTOCOL = r"""
# ---- the protocol on every scan, in parallel worker processes, with resume and the 11 h guard ----
from joblib import Parallel, delayed

def previous_df(fname):
    hits = sorted(p for r in INPUT_ROOTS for p in Path(r).rglob(f"{OUT.name}/{fname}"))
    if not hits: return None
    print("Resuming from", hits[0]); return pd.read_csv(hits[0])

def run_all(names, spec_of, tag):
    old = [previous_df(f"ua_{x}_{tag}.csv.gz") for x in ("runs", "cands", "crops")]
    RUNS_L = [old[0]] if old[0] is not None else []; CANDS_L = [old[1]] if old[1] is not None else []
    CROPS_L = [old[2]] if old[2] is not None else []
    done = set(old[0].scan) if old[0] is not None else set()
    todo = [n for n in names if n not in done]; t0 = time.time(); stopped = False
    with Parallel(n_jobs=N_JOBS, backend="loky") as par:
        for b in range(0, len(todo), 2 * N_JOBS):
            if not time_left(): stopped = True; break
            batch = todo[b:b + 2 * N_JOBS]
            res = par(delayed(U.scan_protocol)(INST[n], REF[n], spec_of(n), META[n]) for n in batch)
            for r in res:
                RUNS_L.append(pd.DataFrame(r["runs"])); CANDS_L.append(pd.DataFrame(r["cands"]))
                if r["crops"]: CROPS_L.append(pd.DataFrame(r["crops"]))
            pd.concat(RUNS_L, ignore_index=True).to_csv(OUT / f"ua_runs_{tag}.csv.gz", index=False)
            pd.concat(CANDS_L, ignore_index=True).to_csv(OUT / f"ua_cands_{tag}.csv.gz", index=False)
            if CROPS_L: pd.concat(CROPS_L, ignore_index=True).to_csv(OUT / f"ua_crops_{tag}.csv.gz", index=False)
            print(f"   {min(b + 2 * N_JOBS, len(todo))} of {len(todo)} scans | {(time.time() - t0) / 60:.1f} min | RAM {ram_gb():.1f} GB", flush=True)
    if stopped: print(f"STOPPED by the {MAX_HOURS} h guard: run again with this output attached (finished scans are kept)")
    R = pd.concat(RUNS_L, ignore_index=True); C = pd.concat(CANDS_L, ignore_index=True)
    K = pd.concat(CROPS_L, ignore_index=True) if CROPS_L else pd.DataFrame()
    return R, C, K, not stopped and set(R.scan) >= set(names)
"""

MASKS = r"""
# ---- masks of the chosen selections and the label-based measures (Dice, HD95, thirds, false / missed slices) ----
def sel_mask(P, key):
    idx = U.from_key(key); return P.ids_to_mask(P.resolve(idx[None])[0])

def measure_keys(P, keys):
    out = {}
    for k in dict.fromkeys(keys):
        out[k] = measures(sel_mask(P, k), P.gt, P.spacing)
    return out
"""


# =================================================================================================
# ua0: DA5 maps for Prostate158
# =================================================================================================
def fx6_cell(marker):
    hits = [src(c) for c in FX6["cells"] if marker in src(c)]
    assert len(hits) == 1, marker
    return hits[0]


FX6_INSTALL = fx6_cell("%pip install -q nnunetv2==2.8.1")
_c4 = fx6_cell("def write_case(")
FX6_WRITE = _c4[:_c4.index("def make_splits(")]
_c5 = fx6_cell("import nnunetv2")
FX6_TRAINER = _c5[:_c5.index("t0 = time.time()\nrun([\"nnUNetv2_plan_and_preprocess\"")]
_pred = _c5[_c5.index("pdir = TMP / \"pred\""):]
assert "nnUNetv2_predict" in _pred and "checkpoint_final.pth" in _pred

UA0_TITLE = r"""
# UA-MOACO, notebook ua0: fx6's DA5 nnU-Net maps for the 158 Prostate158 exams (the untouched final test)

**Rules:** `fixes/FIXES_LOG.md`, entry F24, written before running.
- Prostate158 (Charité, 158 exams) was never used by any fx method, is not in MedSAM's training data, and is the **final test** of UA-MOACO. (The older E1 pipeline was evaluated on it once: DP-old 0.784; disclosed in F24 amendment 1.)
- This notebook loads **fx6's saved DA5 model** (trained on the 30 RUNMC scans only; no training here) and predicts every exam.
- Maps are saved as `p158_prob/<id>.npy` (float16, our orientation), the format of fx6's `dev_prob/` and fx10_0's `test_prob/`.
- **It prints no Dice and no other result.** The final test is read once, in ua3_report.

**How to run on Kaggle:** GPU T4, Internet on. Inputs: **the finished fx6 notebook** (`fx6_2d_DA5/nnunet_results`) and **`v1-1-taskb4`** (B4: Prostate158 images, labels, embeddings). Save & Run All. Estimate: 15–30 min. Then add this output to ua2.
"""

UA0_SETTINGS = r"""
import os, sys, time, json, shutil, subprocess, random, warnings
from pathlib import Path
from importlib.metadata import version as pkg_version
import numpy as np
import pandas as pd

CONFIG, TRAINER = "2d", "nnUNetTrainerDA5_100epochs"      # fx6's DA5 variant (F10)
T_START = time.time()
IN_KAGGLE = os.path.exists("/kaggle/working")
OUT = Path("/kaggle/working/ua0_p158_da5" if IN_KAGGLE else "./ua0_p158_da5")
TMP = Path("/tmp/ua0_tmp")
INPUT_ROOTS = [Path("/kaggle/input")] if IN_KAGGLE else [Path("./data")]
DATASET_ID, DATASET_NAME = 501, "Dataset501_ProstateRUNMC"
MODEL_SUB = f"{TRAINER}__nnUNetPlans__{CONFIG}"
RES = next((p.parent for r in INPUT_ROOTS for p in sorted(Path(r).rglob(DATASET_NAME))
            if (p / MODEL_SUB / "fold_all" / "checkpoint_final.pth").exists()), None)
assert RES is not None, "fx6's trained DA5 model not found: add the finished fx6 notebook (output fx6_2d_DA5/nnunet_results) as an input"
os.environ.update(nnUNet_raw=str(TMP / "raw"), nnUNet_preprocessed=str(TMP / "preprocessed"), nnUNet_results=str(RES), nnUNet_compile="f")
RAW = TMP / "raw" / DATASET_NAME
for p in (OUT / "logs", OUT / "p158_prob", RAW / "imagesTs"): p.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore", category=UserWarning); random.seed(0); np.random.seed(0)

def find_b4_output():
    for root in INPUT_ROOTS:
        for p in sorted(Path(root).rglob("v11_b4_info.json")):
            info = json.loads(p.read_text())
            if info.get("n_exams") == 158 and info.get("orientation_check_passed"): return p.parent
    return None
B4 = find_b4_output()
assert B4 is not None, "B4 output not found: add v1-1-taskb4 (the B4 notebook version that printed 'B4 complete') as an input"
P158_IDS = sorted(pd.read_csv(B4 / "p158_cases.csv").id)
assert len(P158_IDS) == 158 and len(set(P158_IDS)) == 158, len(P158_IDS)
print("nnunetv2", pkg_version("nnunetv2"), "| model", RES / MODEL_SUB, "| B4", B4, "|", len(P158_IDS), "exams")
"""

UA0_WRITE = FX6_WRITE + r"""
def label_shape(case):
    # our orientation of B4's label volume (as load_case: the smallest axis first)
    s = nib.load(str(B4 / "labels" / f"{case}.nii.gz")).shape[:3]; ax = int(np.argmin(s))
    return (s[ax],) + tuple(x for i, x in enumerate(s) if i != ax)

AX = {c: write_case(str(B4 / "images" / f"{c}.nii.gz"), None, c, RAW / "imagesTs") for c in P158_IDS}
print("Converted", len(AX), "Prostate158 exams for prediction")
"""

UA0_PREDICT = FX6_TRAINER + "t0 = time.time()\n" + _pred + r"""
print(f"Prediction of {len(P158_IDS)} exams: {(time.time() - t0) / 60:.1f} min")
"""

UA0_SAVE = r"""
rows = []
for c in P158_IDS:
    prob = to_ours(np.load(pdir / f"{c}.npz")["probabilities"][1], AX[c]).astype(np.float32)
    assert prob.shape == label_shape(c), f"{c}: {prob.shape} vs label {label_shape(c)}"
    np.save(OUT / "p158_prob" / f"{c}.npy", prob.astype(np.float16))
    rows.append(dict(id=c, slices=prob.shape[0], da5_voxels=int((prob > 0.5).sum())))
T = pd.DataFrame(rows); T.to_csv(OUT / "p158_scans.csv", index=False)          # label-free: no Dice here
print(T.describe().round(1).to_string())
(OUT / "ua_p158_da5_info.json").write_text(json.dumps(dict(variant="2d_DA5", trainer=TRAINER, config=CONFIG, model=str(RES / MODEL_SUB),
     ids=P158_IDS, n=len(P158_IDS), nnunetv2=pkg_version("nnunetv2"), minutes=round((time.time() - T_START) / 60, 1)), indent=1))
print(f"Saved {len(T)} maps to {OUT / 'p158_prob'} in {(time.time() - T_START) / 60:.1f} min")
"""

# =================================================================================================
# ua1: development
# =================================================================================================
UA1_TITLE = r"""
# UA-MOACO, notebook ua1: development, ablations and the frozen pipeline

**Rules:** `fixes/FIXES_LOG.md`, entry **F24** (development rules D1–D5, final rules P1–P5), written before running.

**What UA-MOACO is.**
- An uncertainty-aware multi-objective ant colony.
- It searches the space of **surrogate parameters θ**: the coherence weight, the risk aversion at the gland's ends and middle, the volume-guess scale, and extent offsets.
- It decodes **every θ exactly** with Dinkelbach–Viterbi (DV), the exact solver of fx10.
- It keeps a Pareto archive of four label-free objectives:
  - **F**: DV's objective;
  - **LCB**: the risk-adjusted Dice with a *calibrated* per-outline error;
  - **COH**: the 3D appearance coherence of the MedSAM embeddings, which is dense and non-decomposable;
  - **ANAT**: the shape prior.
- A learned, **risk-controlled selector** picks the final answer from the archive, or **abstains to DV**.
- DV is exact for F alone. UA-MOACO never claims to beat DV on F; it changes the answer only where the other objectives and the selector say so.

**Cohort (development).**
- 76 shifted scans: the 12 development scans plus **the 64 former final-test scans**.
- fx10a / fx10b already read those 64. Every number on them here is **post hoc** (F24) and is never reported as a test result.
- 30 RUNMC scans and their 30 weakened copies (source).
- Estimates on shifted scans are **leave-one-hospital-out**: BMC, BIDMC, HK, I2CVB, UCL.
- The untouched final test is Prostate158 (ua2), run once with what this notebook freezes.

**How to run on Kaggle.**
- GPU T4 (×2 for 4 CPU workers), Internet on.
- Inputs:
  - `v1-1-taskb1`;
  - `nic-ph2-step1`;
  - **the finished fx6 notebook** (DA5 `dev_prob/`);
  - **the finished fx10_0 notebook** (`test_prob/`).
- Save & Run All. Estimate: 1.5–2.5 h.
- If the 11 h guard stops it, run it again with its own output attached; finished scans are kept.
- **Send back** the saved notebook and its folder `ua1_develop/`, including `ua_freeze.joblib` and `ua_freeze.json`.
"""

UA1_COHORT = patch(COHORT_SRC, '''SHARD_LIST = interleave(TEST_FINAL)[SHARD::N_SHARDS]
dev_list = SHARD_LIST          # from here on, the "dev" role means the test scans of this shard (they never train anything)
print(f"Shard {SHARD} of {N_SHARDS}: {len(SHARD_LIST)} test scans", pd.Series([s for s, _ in SHARD_LIST]).value_counts().to_dict())
''', '''COHORT = DEV12 + TEST_FINAL                   # F24: development cohort of UA-MOACO (76 shifted scans, 5 hospitals)
POST_HOC = set(TEST_FINAL)                   # read by fx10a / fx10b: every number on them is post hoc
dev_list = interleave(COHORT)                # the "dev" role = the 76 cohort scans (they never train V1, G scale or the shape prior)
print("UA development cohort:", len(dev_list), "shifted scans", pd.Series([s for s, _ in dev_list]).value_counts().to_dict())
''')
UA1_COHORT = patch(UA1_COHORT, '''def find_da5():
    \'\'\'fx10_0's DA5 nnU-Net maps for the 64 test scans (fx6's model; our orientation, float16).\'\'\'
    for r in INPUT_ROOTS:
        for info in sorted(Path(r).rglob("fx10_da5_info.json")):
            j = json.loads(info.read_text())
            if "DA5" in str(j.get("variant", "")) and (info.parent / "test_prob").exists(): return info.parent / "test_prob", j
    return None, None

DA5_DIR, DA5_INFO = find_da5()
assert DA5_DIR is not None, "fx10_0's output not found: add the finished fx10_0 notebook (fx10_da5/) as an input"
assert [tuple(k) for k in DA5_INFO["test_final"]] == TEST_FINAL, "fx10_0 predicted a different test list"
print("DA5 maps:", DA5_DIR, "|", DA5_INFO["n"], "test scans")
''', '''def find_da5(info_name, sub):
    \'\'\'DA5 nnU-Net maps (fx6's model; our orientation, float16): fx6's dev_prob/ (12 dev) or fx10_0's test_prob/ (64).\'\'\'
    for r in INPUT_ROOTS:
        for info in sorted(Path(r).rglob(info_name)):
            j = json.loads(info.read_text())
            if "DA5" in str(j.get("variant", "")) and (info.parent / sub).exists(): return info.parent / sub, j
    return None, None

DA5_DEV_DIR, _ = find_da5("fx6_info.json", "dev_prob")
DA5_TEST_DIR, DA5_INFO = find_da5("fx10_da5_info.json", "test_prob")
assert DA5_DEV_DIR is not None, "fx6's DA5 output not found: add the finished fx6 notebook (variant 2d_DA5) as an input"
assert DA5_TEST_DIR is not None, "fx10_0's output not found: add the finished fx10_0 notebook (fx10_da5/) as an input"
assert [tuple(k) for k in DA5_INFO["test_final"]] == TEST_FINAL, "fx10_0 predicted a different test list"
def da5_file(site, case): return (DA5_DEV_DIR if (site, case) in DEV12 else DA5_TEST_DIR) / f"{site}_{case}.npy"
assert all(da5_file(*k).exists() for k in COHORT), "a DA5 map of the cohort is missing"
print("DA5 maps:", DA5_DEV_DIR, "(12) and", DA5_TEST_DIR, "(64)")
''')
UA1_COHORT = patch(UA1_COHORT, 'da5 = np.load(DA5_DIR / f"{site}_{case}.npy").astype(np.float32)',
                   'da5 = np.load(da5_file(site, case)).astype(np.float32)')
UA1_COHORT = patch(UA1_COHORT, '''for s, c in dev_list:
    v = get_vol(s, c, with_emb=False)
    print(f"{s} {c}: DA5 prostate {v['da5_ml']:.1f} mL -> lead map: {v['lead']}")
del v''', '')

UA1_PART_A_MD = r"""
## 4b · Part A (fx10a's code; patched only to add the UA descriptors and to keep the RUNMC problems)
RUNMC (30) + weakened RUNMC (30) + the 76 cohort scans. Every outline's label-free features, its true precision (labels, for training and evaluation only), and the UA descriptors.
"""

UA1_UNC = r"""
# ---- per-outline uncertainty: raw V1 spread and a calibrated error model EM (F24) ----
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
def members(model, X): return np.stack([m.predict(X[V1_FEATS]) for m in model.models])

SRC_B = BANK_V1[BANK_V1.role != "dev"].copy(); DEV_B = BANK_V1[BANK_V1.role == "dev"].copy()
SRC_B["mu"], SRC_B["sd_raw"] = np.nan, np.nan
for f, (mdl, _) in FOLD_V1.items():                     # source rows: out-of-fold V1 (the fold's model never saw the scan)
    s = (SRC_B.fold == f).values; Y = members(mdl, SRC_B[s])
    SRC_B.loc[s, "mu"], SRC_B.loc[s, "sd_raw"] = np.clip(Y.mean(0), 0, 1), Y.std(0)
assert SRC_B.mu.notna().all(), "a source outline has no out-of-fold V1 prediction"
Y = members(MODEL_V1, DEV_B); DEV_B["mu"], DEV_B["sd_raw"] = np.clip(Y.mean(0), 0, 1), Y.std(0)
EM_FEATS = V1_FEATS + ["mu", "sd_raw"]
for df in (SRC_B, DEV_B): df["res"] = (df.prec - df.mu).abs()
def fit_em(df): return HistGradientBoostingRegressor(**HGB_FX, random_state=0).fit(df[EM_FEATS], df.res)
em_oof = np.zeros(len(SRC_B))
for f in sorted(SRC_B.fold.unique()):
    s = (SRC_B.fold == f).values; em_oof[s] = fit_em(SRC_B[~s]).predict(SRC_B[s][EM_FEATS])
em_oof = np.maximum(em_oof, 1e-4)
EM_SCALE = float(np.quantile(SRC_B.res / em_oof, 0.6827))          # source: |error| <= sigma for 68.27 % (out of fold)
EM_FINAL = fit_em(SRC_B)
SRC_B["sig_cal"] = np.maximum(EM_SCALE * em_oof, SIG_FLOOR)
DEV_B["sig_cal"] = np.maximum(EM_SCALE * np.maximum(EM_FINAL.predict(DEV_B[EM_FEATS]), 1e-4), SIG_FLOOR)

NOMINAL = {0.5: 0.3829, 1.0: 0.6827, 1.5: 0.8664, 2.0: 0.9545}
def calib(df, col):
    r, s = df.res.values, df[col].values; cov = {z: float((r <= z * s).mean()) for z in NOMINAL}
    big = r > 0.2
    return dict(outlines=len(df), cov_z1=cov[1.0], cov_z2=cov[2.0], interval_ece=float(np.mean([abs(cov[z] - NOMINAL[z]) for z in NOMINAL])),
                auc_large_error=roc_auc_score(big, s) if 0 < big.sum() < len(big) else np.nan, spearman=stats.spearmanr(s, r).correlation)
CAL = pd.DataFrame([dict(rows=k, sigma=c, **calib(d, c)) for k, d in [("source (out of fold)", SRC_B), ("shifted (76 scans)", DEV_B)]
                    for c in ("sig_cal", "sd_raw")] +
                   [dict(rows=f"shifted {h}", sigma="sig_cal", **calib(DEV_B[DEV_B.site == h], "sig_cal")) for h in sorted(DEV_B.site.unique())])
CAL.to_csv(OUT / "ua_calibration.csv", index=False)
print(f"EM scale {EM_SCALE:.3f} | calibration of the per-outline error (nominal coverage at z = 1: 0.683, z = 2: 0.954):")
print(CAL.round(3).to_string(index=False))
c_cal = CAL[(CAL.rows == "shifted (76 scans)") & (CAL.sigma == "sig_cal")].cov_z1.item()
c_raw = CAL[(CAL.rows == "shifted (76 scans)") & (CAL.sigma == "sd_raw")].cov_z1.item()
D2 = bool(0.60 <= c_cal <= 0.76 and abs(c_cal - 0.6827) < abs(c_raw - 0.6827))
print(f"D2 (calibrated coverage at z = 1 on shifted scans in [0.60, 0.76] and closer to 0.683 than the raw spread): {c_cal:.3f} vs raw {c_raw:.3f} -> {'MET' if D2 else 'NOT MET'}")
BV = {s: g for s, g in pd.concat([SRC_B, DEV_B]).groupby("scan")}
"""

UA1_INST = r"""
# ---- instances: RUNMC (out-of-fold V1), weakened RUNMC (out-of-fold V1), the 76 cohort scans (V1) ----
DV_EXPECTED = %s      # fx10a's DV Dice on the 64 former test scans (fx10 report), for the reproduction check
INST, REF, META, PROB = {}, {}, {}, {}
t0 = time.time()
for role, store in (("runmc", SRC_P), ("runmc_weak", WEAK_P), ("dev", DEV_P)):
    for key, P in store.items():
        site, case = (SOURCE_SITE, key) if role != "dev" else key
        name = f"{role}:{site}_{case}"
        if role == "dev": v1_score(0.0).attach(P)
        else: v1_score(0.0, *FOLD_V1[FOLD_OF[case]]).attach(P)
        inst = make_instance(P, name, BV[name]); REF[name] = check_instance(P, inst); INST[name] = inst; PROB[name] = P
        META[name] = dict(scan=name, role=role, site=site, case=case, group="source" if role != "dev" else site,
                          post_hoc=(site, case) in POST_HOC)
MED = {n: dv_path_sigma(x) for n, x in INST.items()}
U_REF = float(np.median([MED[n] for n in INST if META[n]["role"] == "runmc"]))
for n, x in INST.items(): x.u_s = MED[n] / U_REF
print(f"{len(INST)} instances in {(time.time() - t0) / 60:.1f} min | core DV == fx10a dv_idx on every scan | U_REF {U_REF:.4f}")
print("shift indicator u_s (median):", pd.Series({g: np.median([INST[n].u_s for n in INST if META[n]["group"] == g])
                                                   for g in sorted({m["group"] for m in META.values()})}).round(2).to_dict())
rep = pd.DataFrame([dict(scan=n, now=U.true_dice(INST[n], REF[n]), fx10a=DV_EXPECTED[f"{META[n]['site']}_{META[n]['case']}"])
                    for n in INST if META[n]["post_hoc"]])
rep["diff"] = rep.now - rep.fx10a
print(f"DV reproduction on the 64 former test scans: mean {rep.now.mean():.4f} (fx10a {rep.fx10a.mean():.4f}) | "
      f"identical (|diff| < 1e-4) on {(rep['diff'].abs() < 1e-4).sum()} of {len(rep)} | max |diff| {rep['diff'].abs().max():.4f}")
if rep["diff"].abs().max() > 0.005: print("WARNING: DV differs from fx10a by > 0.005 on some scans (GPU non-determinism in MedSAM2?); "
                                          "the comparisons below are paired against this run's DV, so they stay valid.")
rep.to_csv(OUT / "ua_dv_reproduction.csv", index=False)
""" % json.dumps(DV_EXPECTED)

UA1_DIAG = r"""
# ---- D3 (F24 amendment 1): do the new label-free signals tell DV's false slices from its TRUE END slices? ----
# Primary: false slices on DV's path vs the first 2 and last 2 gland slices on DV's path (end zone).
# Secondary: false slices vs all gland slices on the path (easier: middle slices are typical).
rows = []
for n, x in INST.items():
    if META[n]["role"] != "dev": continue
    P, ref = PROB[n], REF[n]; on = np.nonzero(ref)[0]; gt_on = P.gt[P.d_of].any((1, 2))
    a = x.area[on, ref[on]]; V = x.app[on, ref[on]].astype(float); S = (a[:, None] * V).sum(0)
    mid = on[len(on) // 3: max(len(on) // 3 + 1, 2 * len(on) // 3)]; ref_int = np.median(x.intensity[mid, ref[mid], 0])
    gl = [t for t in on if gt_on[t]]; ends = set(gl[:2] + gl[-2:])
    for i, t in enumerate(on):
        loo = S - a[i] * V[i]; cos = float(V[i] @ loo / max(np.linalg.norm(loo) * np.linalg.norm(V[i]), 1e-9))
        rows.append(dict(scan=n, site=META[n]["site"], gland=bool(gt_on[t]), end_zone=bool(t in ends), coherence=cos, intensity_ratio=x.intensity[t, ref[t], 0] / max(ref_int, 1e-6),
                         contrast=x.intensity[t, ref[t], 2], mu=x.mu[t, ref[t]], sig_cal=-x.sig_cal[t, ref[t]]))
DIAG = pd.DataFrame(rows); DIAG.to_csv(OUT / "ua_false_slice_signals.csv", index=False)
SIGNALS = ("coherence", "intensity_ratio", "contrast", "mu", "sig_cal")
EZ = DIAG[~DIAG.gland | DIAG.end_zone]
AUC_END = {c: roc_auc_score(EZ.gland, EZ[c]) for c in SIGNALS}
AUC_ALL = {c: roc_auc_score(DIAG.gland, DIAG[c]) for c in SIGNALS}
print(f"DV path: {len(DIAG)} slices, {int((~DIAG.gland).sum())} false slices, {int(EZ.gland.sum())} true end slices")
print("AUC, false vs TRUE END slices (primary):", {k: round(v, 3) for k, v in AUC_END.items()})
print("AUC, false vs all gland slices (secondary):", {k: round(v, 3) for k, v in AUC_ALL.items()})
print("per hospital, coherence (end zone):", {h: round(roc_auc_score(g.gland, g.coherence), 3) for h, g in EZ.groupby("site") if 0 < g.gland.sum() < len(g)})
D3 = bool(AUC_END["coherence"] >= 0.6)
print(f"D3 (coherence AUC >= 0.6, false vs true end slices): {AUC_END['coherence']:.3f} -> {'MET' if D3 else 'NOT MET'}")
"""

UA1_RUN = r"""
# ---- run: development scans get the full protocol, source scans only UA-MOACO and random theta (selector training) ----
ORDER = [n for n in INST if META[n]["role"] == "dev"]
ORDER = [n for k in interleave([(META[n]["site"], n) for n in ORDER]) for n in [k[1]]] + [n for n in INST if META[n]["role"] != "dev"]
RUNS, CANDS, CROPS, COMPLETE = run_all(ORDER, lambda n: U.SPEC_DEV if META[n]["role"] == "dev" else U.SPEC_SOURCE, "dev")
print(f"Protocol: {RUNS.scan.nunique()} of {len(ORDER)} scans | {len(RUNS)} runs | {len(CANDS)} candidates | complete: {COMPLETE}")
assert COMPLETE, "not complete: run again with this output attached"
"""

UA1_SEL = r"""
# ---- the selector: nested leave-one-hospital-out estimate (D1), then the frozen selector for Prostate158 ----
SHIFTED = sorted(CANDS[CANDS.group != "source"].group.unique())
t0 = time.time()
CH, OUTER_MARGINS = U.nested_loho(CANDS, SHIFTED)
FINAL_MARGIN, MARGIN_SCORES = U.pick_margin(CANDS, SHIFTED); SELECTOR = U.fit_selector(CANDS)
CH.to_csv(OUT / "ua_selector_loho.csv", index=False)
print(f"Selector: {(time.time() - t0) / 60:.1f} min | margin per held-out hospital {OUTER_MARGINS} | frozen margin {FINAL_MARGIN} "
      f"(LOHO mean gain per margin {dict((k, round(v, 4)) for k, v in MARGIN_SCORES.items())})")
"""

UA1_MEAS = r"""
# ---- per-scan table: DV, UA-MOACO + selector (mean over seeds), random theta + selector, fixed picks, references ----
sc = CH.groupby(["scan", "arm"]).agg(dice=("dice", "mean"), switched=("switched", "mean")).unstack("arm")
PER = pd.DataFrame(index=sorted(n for n in INST if META[n]["role"] == "dev"))
PER["site"] = [META[n]["site"] for n in PER.index]; PER["post_hoc"] = [META[n]["post_hoc"] for n in PER.index]
PER["DV"] = [U.true_dice(INST[n], REF[n]) for n in PER.index]
PER["UA-MOACO + selector"] = sc[("dice", "UA-MOACO")].reindex(PER.index)
PER["random theta + selector"] = sc[("dice", "random theta")].reindex(PER.index)
PER["switch rate UA"] = sc[("switched", "UA-MOACO")].reindex(PER.index)
fixed = RUNS[RUNS.scan.isin(PER.index)].groupby(["scan", "arm"]).agg(dice_Jsc=("dice_Jsc", "mean"), oracle=("dice_oracle", "mean"), hv=("hv", "mean")).unstack("arm")
for arm in ["UA-MOACO", "random theta", "coarse grid", "full theta grid", "DV fixed point (coherence)", "slice SA (J_sc)"] + ["abl: " + k for k in U.ABLATIONS]:
    PER[f"{arm} | fixed pick"] = fixed[("dice_Jsc", arm)].reindex(PER.index)
    PER[f"{arm} | HV"] = fixed[("hv", arm)].reindex(PER.index)
PER["UA-MOACO | archive oracle (labels)"] = fixed[("oracle", "UA-MOACO")].reindex(PER.index)
PER["DV | HV"] = RUNS[RUNS.arm == "UA-MOACO"].groupby("scan").hv_dv.first().reindex(PER.index)
PER["full theta grid | archive oracle (labels)"] = fixed[("oracle", "full theta grid")].reindex(PER.index)
# HD95 and the slice errors for DV and every distinct selector choice (labels; masks from the outlines)
t0 = time.time(); MROWS = []
for n in PER.index:
    P = PROB[n]; keys = [U.key_str(REF[n])] + CH[CH.scan == n].key.tolist(); M_ = measure_keys(P, keys)
    assert abs(M_[U.key_str(REF[n])]["dice"] - PER.loc[n, "DV"]) < 1e-9, f"{n}: instance Dice != mask Dice"
    MROWS.append(dict(scan=n, arm="DV", seed=0, **M_[U.key_str(REF[n])]))
    for r in CH[CH.scan == n].itertuples(): MROWS.append(dict(scan=n, arm=r.arm + " + selector", seed=r.seed, **M_[r.key]))
    TrueScore().attach(P); MROWS.append(dict(scan=n, arm="DV, true score (labels)", seed=0, **measures(dv_mask(P)[0], P.gt, P.spacing)))
    MROWS.append(dict(scan=n, arm="perfect per-slice choice (labels)", seed=0, **measures(P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]), P.gt, P.spacing)))
    v1_score(0.0).attach(P)
MEAS = pd.DataFrame(MROWS); MEAS.to_csv(OUT / "ua_measures_dev.csv", index=False); PER.to_csv(OUT / "ua_per_scan_dev.csv")
print(f"Measures in {(time.time() - t0) / 60:.1f} min | instance Dice == mask Dice on every scan")
"""

UA1_STATS = r"""
# ---- development report: rules D1-D5 (F24) and the tables of the paper's development section ----
H = PER.site.values
def line(a, b, what):
    r = U.paired(PER[a], PER[b], groups=H); return dict(comparison=f"{a} - {b}", what=what, **r)
TAB = [line("UA-MOACO + selector", "DV", "Dice"), line("random theta + selector", "DV", "Dice"),
       line("UA-MOACO + selector", "random theta + selector", "Dice"), line("UA-MOACO + selector", "UA-MOACO | fixed pick", "Dice"),
       line("UA-MOACO | fixed pick", "DV", "Dice"), line("UA-MOACO | HV", "random theta | HV", "HV"), line("UA-MOACO | HV", "coarse grid | HV", "HV"),
       line("UA-MOACO | HV", "DV | HV", "HV"),
       line("UA-MOACO | HV", "full theta grid | HV", "HV (exhaustive reference)"),
       line("UA-MOACO | fixed pick", "full theta grid | fixed pick", "Dice, fixed pick (exhaustive reference)"),
       line("UA-MOACO | archive oracle (labels)", "full theta grid | archive oracle (labels)", "archive oracle Dice (exhaustive reference)")]
TAB += [line("UA-MOACO | HV", f"abl: {k} | HV", "HV (ablation)") for k in U.ABLATIONS]
TAB += [line("UA-MOACO | fixed pick", f"abl: {k} | fixed pick", "Dice, fixed pick (ablation)") for k in U.ABLATIONS]
TAB = pd.DataFrame(TAB); TAB["p_holm"] = U.holm(TAB.p_wilcoxon.values); TAB.to_csv(OUT / "ua_dev_tests.csv", index=False)
def tab(comp): return TAB[TAB.comparison == comp].iloc[0]
print(TAB.round(4).to_string(index=False))
hd = MEAS.pivot_table(index="scan", columns="arm", values="hd95", aggfunc="mean")
fs = MEAS.pivot_table(index="scan", columns="arm", values="false_slices", aggfunc="mean")
print("\nMean per hospital (Dice):"); print(PER.groupby("site")[["DV", "UA-MOACO + selector", "random theta + selector", "UA-MOACO | archive oracle (labels)"]].mean().round(4).to_string())
print("\nHD95 (mm) mean / false slices per scan:", {a: (round(hd[a].mean(), 2), round(fs[a].mean(), 2)) for a in hd.columns})
ev = RUNS[RUNS.scan.isin(PER.index)].groupby("arm").agg(evaluations=("evals", "mean"), seconds=("seconds", "mean"))
print("\nEvaluations (decodes) and seconds per run:", ev.loc[[a for a in ("UA-MOACO", "random theta", "coarse grid", "full theta grid") if a in ev.index]].round(1).to_dict("index"))
ranks, p_f, cd = U.friedman_nemenyi(PER[["DV", "UA-MOACO + selector", "random theta + selector", "UA-MOACO | fixed pick", "coarse grid | fixed pick", "full theta grid | fixed pick",
                                          "DV fixed point (coherence) | fixed pick", "slice SA (J_sc) | fixed pick"]])
print(f"\nFriedman p {p_f:.2e} | Nemenyi CD {cd:.3f} | mean ranks (1 = best):", ranks.round(2).to_dict())
CROPS.to_csv(OUT / "ua_small_exact.csv", index=False)
gaps = CROPS.groupby("method").agg(instances=("gap", "size"), mean_gap=("gap", "mean"), share_optimal=("gap", lambda g: float((g < 1e-9).mean())))
print("\nD5: small exact instances (brute-force optimum of J_sc; gap = optimum - method):"); print(gaps.round(5).to_string())
d1 = tab("UA-MOACO + selector - DV"); d4 = tab("UA-MOACO | HV - random theta | HV"); fg = tab("UA-MOACO | HV - full theta grid | HV")
D1 = bool(d1["mean"] >= 0.01 and d1.ci_low > 0)
D4 = bool(d4.ci_low > 0)
RULES = dict(D1=D1, D2=D2, D3=D3, D4=D4, D5="reported")
print(f"\nD1 (UA-MOACO + selector - DV, LOHO: mean >= +0.01 and CI > 0): {d1['mean']:+.4f} [{d1.ci_low:+.4f}, {d1.ci_high:+.4f}] -> {'MET' if D1 else 'NOT MET'}")
print(f"D4 (UA-MOACO - random theta, hypervolume CI > 0): {d4['mean']:+.4f} [{d4.ci_low:+.4f}, {d4.ci_high:+.4f}] -> {'MET' if D4 else 'NOT MET'}")
print(f"Colony vs exhaustive grid (8100 decodes; reported, no threshold): HV {fg['mean']:+.4f} [{fg.ci_low:+.4f}, {fg.ci_high:+.4f}] "
      f"with {ev.loc['UA-MOACO', 'evaluations']:.0f} vs {ev.loc['full theta grid', 'evaluations']:.0f} evaluations")
print("GO for Prostate158 (ua2)" if D1 else "NO-GO by D1: ua2 may still be run, but only after the team logs the decision in FIXES_LOG (F24)")
"""

UA1_FREEZE = r"""
# ---- freeze everything ua2 needs (no further change after this cell) ----
FZ = dict(V1_MODELS=list(MODEL_V1.models), EM=EM_FINAL, SELECTOR=SELECTOR)        # plain sklearn objects only (no notebook classes)
joblib.dump(FZ, OUT / "ua_freeze.joblib")
INFO = dict(task="UA-MOACO development (F24)", core_sha256=CORE_SHA, sklearn=sklearn.__version__, g_scale=G_SCALE, em_scale=EM_SCALE,
            u_ref=U_REF, sel_margin=FINAL_MARGIN, outer_margins=OUTER_MARGINS, sig_floor=SIG_FLOOR, profiles=[list(map(float, p)) for p in PROFILES],
            fallback_ml=FALLBACK_ML, loc_centre=LOC_CENTRE, loc_len_mm=LOC_LEN_MM, rules=RULES, n_scans=int(RUNS.scan.nunique()),
            medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1))
(OUT / "ua_freeze.json").write_text(json.dumps(INFO, indent=1, default=str))
print("Frozen:", OUT / "ua_freeze.joblib", "|", {k: INFO[k] for k in ("em_scale", "u_ref", "sel_margin", "rules", "minutes")})
"""

# =================================================================================================
# ua2: the final test on Prostate158
# =================================================================================================
UA2_TITLE = r"""
# UA-MOACO, notebook ua2: the final test on Prostate158 (run once)

**Rules:** `fixes/FIXES_LOG.md`, entry **F24**, rules **P1–P5**, written before any UA-MOACO result.
- Prostate158 is a new hospital (Charité), not in MedSAM's training data. No fx method, setting or model has used it.
- **Disclosure (F24 amendment 1):** the earlier v1.1 pipeline (E1, phase-2 branch) was evaluated on it once (DP-old 0.784), and the team saw that number. No fx or UA-MOACO choice used per-exam Prostate158 results.
- **Everything is frozen in ua1** (`ua_freeze.joblib` / `.json`):
  - the V1 precision model, the G scale, the shape prior;
  - the error model and its scale, U_REF;
  - the selector and its margin;
  - the core's SHA-256.
- Nothing is tuned here.
- **Arms:**
  - DV (exact);
  - **UA-MOACO + selector** (5 seeds);
  - random θ + the same selector (5 seeds);
  - the coarse θ grid;
  - the DV fixed point;
  - the fixed label-free pick.
- **References:** DV with the true score, the perfect per-slice choice, MedSAM2 fair / vote, nnU-Net DA5 alone.
- **Nothing is printed per exam, and no result is printed.** The results are read once, in ua3_report.

**How to run on Kaggle.**
- GPU T4 ×2, Internet on.
- Inputs:
  - `v1-1-taskb1`;
  - `nic-ph2-step1`;
  - `v1-1-taskb4`;
  - **the finished ua0 notebook** (`ua0_p158_da5/`);
  - **the finished ua1 notebook** (`ua1_develop/`).
- Save & Run All. Estimate: 1–2 h; set `N_SHARDS = 2` and run 2 copies if needed.
"""

UA2_SHARD = r"""
# ---- which part of Prostate158 this copy runs (F24) ----
SHARD, N_SHARDS = 0, 1        # one copy runs all 158 exams; for 2 copies set N_SHARDS = 2 and SHARD = 0 / 1; change nothing else
"""

UA2_FREEZE_INFO = r"""
# ---- what ua1 froze (F24) ----
FZ_INFO_P = next((p for r in INPUT_ROOTS for p in sorted(Path(r).rglob("ua_freeze.json")) if (p.parent / "ua_freeze.joblib").exists()), None)
assert FZ_INFO_P is not None, "ua1's output not found: add the finished ua1 notebook (ua1_develop/) as an input"
FZ_INFO = json.loads(FZ_INFO_P.read_text())
FALLBACK_ML, LOC_CENTRE, LOC_LEN_MM = FZ_INFO["fallback_ml"], FZ_INFO["loc_centre"], FZ_INFO["loc_len_mm"]
print("Freeze:", FZ_INFO_P.parent, "| margin", FZ_INFO["sel_margin"], "| development rules", FZ_INFO["rules"])
"""

UA2_COHORT = r"""
# ---- Prostate158 (B4's images, labels, embeddings, nnU-Net B1 maps) + ua0's DA5 maps ----
def find_b4_output():
    for root in INPUT_ROOTS:
        for p in sorted(Path(root).rglob("v11_b4_info.json")):
            info = json.loads(p.read_text())
            if info.get("n_exams") == 158 and info.get("orientation_check_passed"): return p.parent
    return None
B4 = find_b4_output()
assert B4 is not None, "B4 output not found: add v1-1-taskb4 as an input"
P158_IDS = sorted(pd.read_csv(B4 / "p158_cases.csv").id)
assert len(P158_IDS) == 158 and len(set(P158_IDS)) == 158
DA5_INFO_P = next((p for r in INPUT_ROOTS for p in sorted(Path(r).rglob("ua_p158_da5_info.json")) if (p.parent / "p158_prob").exists()), None)
assert DA5_INFO_P is not None, "ua0's output not found: add the finished ua0 notebook (ua0_p158_da5/) as an input"
DA5_DIR = DA5_INFO_P.parent / "p158_prob"; assert json.loads(DA5_INFO_P.read_text())["ids"] == P158_IDS
SHARD_LIST = [("P158", c) for c in P158_IDS][SHARD::N_SHARDS]
dev_list = SHARD_LIST           # the "dev" role = the Prostate158 exams of this shard (they never train anything)
print(f"Prostate158: {len(P158_IDS)} exams | shard {SHARD} of {N_SHARDS}: {len(SHARD_LIST)} exams")

def location_map(shape, sp):
    D, H, W_ = shape; m = np.zeros(shape, np.float32)
    c, half = LOC_CENTRE * (D - 1), LOC_LEN_MM / sp[0] / 2
    lo, hi = max(int(round(c - half)), 0), min(int(round(c + half)), D - 1)
    x0, y0, x1, y1 = [int(round(x)) for x in prior_boxes(H, W_, sp)[0]]
    m[lo:hi + 1, y0:y1 + 1, x0:x1 + 1] = 0.6
    return m

_get_vol_b1 = globals().get("_get_vol_b1", get_vol)
def get_vol(site, case, with_emb=True, weak_seed=None):
    # E1's Prostate158 loader (B4) with fx10a's DA5 lead and fallback window; RUNMC / other hospitals unchanged
    if site != "P158": return _get_vol_b1(site, case, with_emb, weak_seed)
    img, gt, sp = load_case(str(B4 / "images" / f"{case}.nii.gz"), str(B4 / "labels" / f"{case}.nii.gz"))
    maps = [np.load(B4 / "ens_prob" / f"{case}.npy").astype(np.float32)] + \
           [np.load(B4 / "fold_prob" / str(f) / f"{case}.npy").astype(np.float32) for f in FOLDS]
    for m in maps: assert m.shape == gt.shape, f"{case}: map {m.shape} vs mask {gt.shape}"
    v = dict(site=site, case=case, gt=gt, spacing=sp, maps=maps, prob=maps[0], img255=normalize_255(img))
    v["old_unet"] = np.load(B4 / "old_prob" / f"{case}.npy").astype(np.float32)
    if with_emb:
        v["emb"] = torch.load(B4 / "emb" / f"{case}.pt")
        assert v["emb"].shape[0] == gt.shape[0], f"{case}: {v['emb'].shape[0]} embeddings vs {gt.shape[0]} slices"
    da5 = np.load(DA5_DIR / f"{case}.npy").astype(np.float32)
    assert da5.shape == gt.shape, f"{case}: DA5 {da5.shape} vs mask {gt.shape}"
    v["da5"], v["b1_ens"] = da5, v["maps"][0]
    v["da5_ml"] = float((da5 > 0.5).sum() * np.prod(sp) / 1000); v["fallback"] = v["da5_ml"] < FALLBACK_ML
    lead = location_map(da5.shape, sp) if v["fallback"] else da5
    v["maps"] = [lead] + ([da5] if v["fallback"] else []) + v["maps"]
    v["prob"], v["lead"] = v["maps"][0], ("location" if v["fallback"] else "DA5")
    return v
"""

UA2_PART_A = patch(PART_A_UA, '''JOBS = ([("runmc", SOURCE_SITE, c, None) for c in runmc_cases] +
        [("runmc_weak", SOURCE_SITE, c, WEAK_SEED0 + i) for i, c in enumerate(runmc_cases)] +
        [("dev", s, c, None) for s, c in dev_list])''', '''JOBS = [("dev", s, c, None) for s, c in dev_list]          # ua2: Prostate158 only (all models come from ua1's freeze)''')

UA2_LOAD = r"""
# ---- the frozen models (ua1) ----
PROFILES = [np.array(p) for p in FZ_INFO["profiles"]]                       # RUNMC shape profiles, frozen
assert len(PROFILES) == 30
G_SCALE, EM_SCALE, U_REF, SIG_FLOOR = FZ_INFO["g_scale"], FZ_INFO["em_scale"], FZ_INFO["u_ref"], FZ_INFO["sig_floor"]
assert CORE_SHA == FZ_INFO["core_sha256"], "the core differs from the one ua1 froze"
if sklearn.__version__ != FZ_INFO["sklearn"]: print("WARNING: sklearn", sklearn.__version__, "vs", FZ_INFO["sklearn"], "in ua1")
"""

UA2_V1 = V1_CELL[:V1_CELL.index("BANK_V1 = BANK.copy()")] + \
    "BANK_V1 = BANK.copy()\nfor f in V1_RANK: BANK_V1[f\"r_{f}\"] = BANK_V1.groupby(\"scan\")[f].rank(method=\"max\", pct=True)\n" + \
    V1_CELL[V1_CELL.index("class NewScoreV1(NewScore):"):V1_CELL.index("dv1 = BANK_V1[")] + r"""
FZ = joblib.load(FZ_INFO_P.parent / "ua_freeze.joblib")
MODEL_V1 = object.__new__(BagV1); MODEL_V1.models = FZ["V1_MODELS"]; EM_FINAL, SELECTOR = FZ["EM"], FZ["SELECTOR"]
assert len(MODEL_V1.models) == N_BAG
""" + HELPERS_FINAL + r"""
print("Frozen V1, error model and selector loaded")
"""
assert "MODEL_V1 = BagV1(" not in UA2_V1 and "roc_auc_score(" not in UA2_V1

UA2_UNC = r"""
# ---- per-outline uncertainty with the frozen models (no result printed) ----
def members(model, X): return np.stack([m.predict(X[V1_FEATS]) for m in model.models])
EM_FEATS = V1_FEATS + ["mu", "sd_raw"]
DEV_B = BANK_V1.copy(); Y = members(MODEL_V1, DEV_B)
DEV_B["mu"], DEV_B["sd_raw"] = np.clip(Y.mean(0), 0, 1), Y.std(0)
DEV_B["sig_cal"] = np.maximum(EM_SCALE * np.maximum(EM_FINAL.predict(DEV_B[EM_FEATS]), 1e-4), SIG_FLOOR)
DEV_B["res"] = (DEV_B.prec - DEV_B.mu).abs()
DEV_B[["scan", "t", "rid", "prec", "mu", "sd_raw", "sig_cal", "res"]].to_csv(OUT / f"ua_outlines_p158_s{SHARD}.csv.gz", index=False)
BV = {s: g for s, g in DEV_B.groupby("scan")}
"""

UA2_INST = r"""
INST, REF, META, PROB = {}, {}, {}, {}
for key, P in DEV_P.items():
    name = f"dev:{key[0]}_{key[1]}"; v1_score(0.0).attach(P)
    inst = make_instance(P, name, BV[name]); REF[name] = check_instance(P, inst); INST[name] = inst; PROB[name] = P
    META[name] = dict(scan=name, role="test", site="P158", case=key[1], group="P158", post_hoc=False)
for n, x in INST.items(): x.u_s = dv_path_sigma(x) / U_REF
print(len(INST), "instances | core DV == fx10a dv_idx on every exam")
RUNS, CANDS, CROPS, COMPLETE = run_all(list(INST), lambda n: U.SPEC_FINAL, f"p158_s{SHARD}")
assert COMPLETE, "not complete: run again with this output attached"
CH = U.choose(CANDS, SELECTOR, FZ_INFO["sel_margin"]); CH.to_csv(OUT / f"ua_selector_p158_s{SHARD}.csv", index=False)
print(f"Protocol done: {RUNS.scan.nunique()} exams, {len(RUNS)} runs")
"""

UA2_MEAS = r"""
# ---- masks and measures (labels), saved, not printed ----
t0 = time.time(); MROWS = []
for n in INST:
    P, M = PROB[n], DEV_M[(META[n]["site"], META[n]["case"])]
    keys = [U.key_str(REF[n])] + CH[CH.scan == n].key.tolist() + RUNS[RUNS.scan == n].key_Jsc.tolist(); M_ = measure_keys(P, keys)
    assert abs(M_[U.key_str(REF[n])]["dice"] - U.true_dice(INST[n], REF[n])) < 1e-9, f"{n}: instance Dice != mask Dice"
    MROWS.append(dict(scan=n, arm="DV", seed=0, **M_[U.key_str(REF[n])]))
    for r in CH[CH.scan == n].itertuples(): MROWS.append(dict(scan=n, arm=r.arm + " + selector", seed=r.seed, switched=r.switched, **M_[r.key]))
    for r in RUNS[RUNS.scan == n].itertuples(): MROWS.append(dict(scan=n, arm=r.arm + " | fixed pick", seed=r.seed, **M_[r.key_Jsc]))
    TrueScore().attach(P); MROWS.append(dict(scan=n, arm="DV, true score (labels)", seed=0, **measures(dv_mask(P)[0], P.gt, P.spacing)))
    MROWS.append(dict(scan=n, arm="perfect per-slice choice (labels)", seed=0, **measures(P.ids_to_mask(P.resolve(oracle_idx(P)[None])[0]), P.gt, P.spacing)))
    zero = np.zeros(P.gt.shape, bool)
    MROWS.append(dict(scan=n, arm="MedSAM2 fair (B3)", seed=0, **measures(M["fair"]["segs"].astype(bool) if (M is not None and M["b3"]) else zero, P.gt, P.spacing)))
    MROWS.append(dict(scan=n, arm="MedSAM2, 3 key slices (vote)", seed=0, **measures((np.sum([r["segs"] > 0 for r in M["runs"]], 0) >= 2) if M is not None else zero, P.gt, P.spacing)))
    v = get_vol("P158", META[n]["case"], with_emb=False)
    MROWS.append(dict(scan=n, arm="nnU-Net DA5 alone", seed=0, lead=v["lead"], **measures(v["da5"] > 0.5, P.gt, P.spacing))); del v
MEAS = pd.DataFrame(MROWS); MEAS.to_csv(OUT / f"ua_measures_p158_s{SHARD}.csv", index=False)
n_exp = len(INST); n_got = MEAS[MEAS.arm == "DV"].scan.nunique()
(OUT / f"ua2_shard_{SHARD}_info.json").write_text(json.dumps(dict(task="UA-MOACO final test on Prostate158 (F24)", shard=SHARD, n_shards=N_SHARDS,
     exams=n_got, expected=n_exp, complete=bool(n_got == n_exp), core_sha256=CORE_SHA, freeze=str(FZ_INFO_P.parent),
     sel_margin=FZ_INFO["sel_margin"], medsam2_sha256=MEDSAM2_SHA, minutes=round((time.time() - T_START) / 60, 1)), indent=1))
print(f"Shard {SHARD} of {N_SHARDS}: {n_got} of {n_exp} exams measured in {(time.time() - t0) / 60:.1f} min -> "
      + ("complete" if n_got == n_exp else "NOT complete"))
"""

# =================================================================================================
# ua3: the pre-registered report
# =================================================================================================
UA3_TITLE = r"""
# UA-MOACO, notebook ua3: the final test on Prostate158, read once (rules P1–P5 of F24)

CPU is enough. Inputs: every ua2 shard output (`ua2_final_p158/`) and the ua1 output (`ua1_develop/`, for the freeze and the development rules). The rules are applied exactly as written in F24; Holm's correction runs over the four confirmatory tests (P1, P4-Dice, P4-HV, P5).
"""

UA3_CODE = r"""
import os, json, sys
from pathlib import Path
import numpy as np, pandas as pd
IN_KAGGLE = os.path.exists("/kaggle/working")
INPUT_ROOTS = [Path("/kaggle/input")] if IN_KAGGLE else [Path("./data")]
OUT = Path("/kaggle/working/ua3_report" if IN_KAGGLE else "./ua3_report"); OUT.mkdir(parents=True, exist_ok=True)
core = next(p for r in INPUT_ROOTS for p in Path(r).rglob("ua_moaco_core.py"))
sys.path.insert(0, str(core.parent)); import ua_moaco_core as U
infos = [json.loads(p.read_text()) for r in INPUT_ROOTS for p in Path(r).rglob("ua2_shard_*_info.json")]
assert infos and all(i["complete"] for i in infos), "a ua2 shard is missing or not complete"
assert len({i["n_shards"] for i in infos}) == 1 and len(infos) == infos[0]["n_shards"], "not every shard is attached"
read = lambda pat: pd.concat([pd.read_csv(p) for r in INPUT_ROOTS for p in Path(r).rglob(pat)], ignore_index=True)
MEAS, RUNS = read("ua_measures_p158_s*.csv"), read("ua_runs_p158_s*.csv.gz")
FZ = json.loads(next(p for r in INPUT_ROOTS for p in Path(r).rglob("ua_freeze.json")).read_text())
assert all(i["core_sha256"] == FZ["core_sha256"] for i in infos)
n = MEAS[MEAS.arm == "DV"].scan.nunique(); print("Prostate158 exams:", n, "| development rules (ua1):", FZ["rules"])
W = MEAS.pivot_table(index="scan", columns="arm", values="dice", aggfunc="mean")
Hd = MEAS.pivot_table(index="scan", columns="arm", values="hd95", aggfunc="mean")
HV = RUNS.pivot_table(index="scan", columns="arm", values="hv", aggfunc="mean")
UA, RT, DV = "UA-MOACO + selector", "random theta + selector", "DV"
p1 = U.paired(W[UA], W[DV]); p4d = U.paired(W[UA], W[RT]); p4h = U.paired(HV["UA-MOACO"], HV["random theta"])
p5 = U.paired(W[UA], W["UA-MOACO | fixed pick"])
holm = U.holm([p1["p_wilcoxon"], p4d["p_wilcoxon"], p4h["p_wilcoxon"], p5["p_wilcoxon"]])
hd = U.paired(Hd[UA], Hd[DV])
low = {a: int((W[a] < 0.5).sum()) for a in (DV, UA)}
R = pd.DataFrame([
    dict(rule="P1", test="Dice, UA-MOACO + selector - DV", mean=p1["mean"], ci=f"[{p1['ci_low']:+.4f}, {p1['ci_high']:+.4f}]", better=p1["better"], worse=p1["worse"],
         p=p1["p_wilcoxon"], p_holm=holm[0], met=bool(p1["mean"] >= 0.01 and p1["ci_low"] > 0 and holm[0] < 0.05 and p1["better"] > p1["worse"] and p1["p_sign"] < 0.05)),
    dict(rule="P2", test="HD95 (mm), UA-MOACO + selector - DV (non-inferiority, margin +1 mm)", mean=hd["mean"], ci=f"[{hd['ci_low']:+.3f}, {hd['ci_high']:+.3f}]",
         better=hd["worse"], worse=hd["better"], p=np.nan, p_holm=np.nan, met=bool(hd["ci_high"] < 1.0)),
    dict(rule="P3", test="exams with Dice < 0.5 (UA <= DV)", mean=low[UA] - low[DV], ci=str(low), better=np.nan, worse=np.nan, p=np.nan, p_holm=np.nan, met=bool(low[UA] <= low[DV])),
    dict(rule="P4", test="Dice, UA-MOACO + selector - random theta + selector", mean=p4d["mean"], ci=f"[{p4d['ci_low']:+.4f}, {p4d['ci_high']:+.4f}]",
         better=p4d["better"], worse=p4d["worse"], p=p4d["p_wilcoxon"], p_holm=holm[1], met=bool(p4d["ci_low"] > 0 and holm[1] < 0.05)),
    dict(rule="P4", test="hypervolume, UA-MOACO - random theta", mean=p4h["mean"], ci=f"[{p4h['ci_low']:+.4f}, {p4h['ci_high']:+.4f}]",
         better=p4h["better"], worse=p4h["worse"], p=p4h["p_wilcoxon"], p_holm=holm[2], met=bool(p4h["ci_low"] > 0 and holm[2] < 0.05)),
    dict(rule="P5", test="Dice, selector - fixed label-free pick", mean=p5["mean"], ci=f"[{p5['ci_low']:+.4f}, {p5['ci_high']:+.4f}]",
         better=p5["better"], worse=p5["worse"], p=p5["p_wilcoxon"], p_holm=holm[3], met=bool(p5["ci_low"] > 0 and holm[3] < 0.05))])
R.to_csv(OUT / "ua_final_rules.csv", index=False); print(R.round(4).to_string(index=False))
print("\nPRIMARY (P1):", "MET: UA-MOACO improves on exact DV on the new hospital" if R.met[0] else "NOT MET: report the negative result as it is")
S = MEAS.groupby("arm").agg(dice=("dice", "mean"), hd95=("hd95", "mean"), false_slices=("false_slices", "mean"), missed=("missed_slices", "mean"))
S.round(4).to_csv(OUT / "ua_final_summary.csv"); print(); print(S.sort_values("dice", ascending=False).round(4).to_string())
sw = MEAS[MEAS.arm == UA].switched.mean(); print(f"\nSelector switched away from DV in {100 * sw:.1f} % of (exam, seed) pairs")
"""


# =================================================================================================
# Assemble, check, save
# =================================================================================================
def check_nb(nb, name, allow_undefined=()):
    """Every code cell parses (magics removed); every name loaded somewhere is defined somewhere before or in the
    notebook (imports, assignments, defs, for-targets, with-targets, comprehensions) or is a builtin."""
    import builtins
    defined, loaded = set(dir(builtins)), []
    for c in nb["cells"]:
        if c["cell_type"] != "code": continue
        s = src(c)
        if s.startswith("%%writefile"):
            mod = s.split("\n", 1)[0].split()[-1].replace(".py", ""); defined.add(mod); continue
        s = "\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))
        try: tree = ast.parse(s)
        except SyntaxError as e: raise SystemExit(f"{name}: syntax error {e}\n{s[max(0, e.offset or 0) - 200:]}")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names: defined.add((a.asname or a.name).split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                defined.add(node.name)
                for a in node.args.args + node.args.kwonlyargs + ([node.args.vararg] if node.args.vararg else []) + ([node.args.kwarg] if node.args.kwarg else []) if hasattr(node, "args") else []:
                    defined.add(a.arg)
            elif isinstance(node, ast.Name):
                (defined.add if isinstance(node.ctx, (ast.Store, ast.Del)) else lambda x: loaded.append(x))(node.id)
            elif isinstance(node, ast.arg): defined.add(node.arg)
            elif isinstance(node, ast.ExceptHandler) and node.name: defined.add(node.name)
            elif isinstance(node, ast.Global):
                for g in node.names: defined.add(g)
    missing = sorted(set(loaded) - defined - set(allow_undefined))
    assert not missing, f"{name}: names never defined: {missing}"
    return True


def build():
    ua0 = [md(UA0_TITLE), code(FX6_INSTALL), code(UA0_SETTINGS), md("## 1 · Write the 158 exams for nnU-Net (fx6's writer)"), code(UA0_WRITE),
           md("## 2 · Predict with fx6's saved DA5 model (fx6's trainer class and predict command)"), code(UA0_PREDICT),
           md("## 3 · Save the maps (our orientation, float16) and a label-free list"), code(UA0_SAVE)]
    setup1 = setup_cells("ua1_develop")
    ua1 = ([md(UA1_TITLE), md("## 0 · Setup (fx10a cells 3–20, verbatim; only the output folder differs)")] + [code(c) for c in setup1] +
           [md("## 1 · fx4 / NIC settings (fx10a, verbatim)"), code(SETTINGS_FX4), code(NIC_SET),
            md("## 2 · The development cohort and the DA5 proposer with the fallback window (fx10a's cell, cohort changed)"), code(UA1_COHORT),
            md("## 3 · MedSAM2 from 3 key slices (fx10a, verbatim)"), code(MEDSAM2_RUNS),
            md("## 4 · The UA-MOACO core (tested: `fixes/code/test_ua_moaco_core.py`) and the UA descriptors"), code(WRITE_CORE), code(IMPORT_CORE), code(UA_FEATURES),
            md(UA1_PART_A_MD), code(PART_A_UA),
            md("## 5 · F, DV, the shape prior (fx10a, verbatim); precision models V0 and V1 (fx10a)"), code(SCORE_DV), code(MODEL_UA), code(V1_UA), code(HELPERS),
            md("## 6 · Calibrated per-outline uncertainty (rule D2)"), code(UA1_UNC),
            md("## 7 · Instances, the shift indicator, and DV's reproduction"), code(INSTANCE), code(UA1_INST),
            md("## 8 · Do the new signals see DV's false slices? (rule D3)"), code(UA1_DIAG),
            md("## 9 · The protocol on every scan: UA-MOACO, random θ, coarse grid, DV fixed point, slice SA, 14 ablations, small exact instances"), code(RUN_PROTOCOL), code(UA1_RUN),
            md("## 10 · The risk-controlled selector, nested leave-one-hospital-out (rule D1)"), code(UA1_SEL),
            md("## 11 · Per-scan table, HD95, references"), code(MASKS), code(UA1_MEAS),
            md("## 12 · Development report: rules D1–D5"), code(UA1_STATS),
            md("## 13 · Freeze for the final test"), code(UA1_FREEZE)])
    setup2 = setup_cells("ua2_final_p158")
    ua2 = ([md(UA2_TITLE), code(UA2_SHARD), md("## 0 · Setup (fx10a cells 3–20, verbatim; only the output folder differs)")] + [code(c) for c in setup2] +
           [md("## 1 · fx4 / NIC settings (fx10a, verbatim) and the freeze"), code(SETTINGS_FX4), code(NIC_SET), code(UA2_FREEZE_INFO),
            md("## 2 · Prostate158 with the DA5 lead and the frozen fallback window"), code(UA2_COHORT),
            md("## 3 · MedSAM2 (fx10a, verbatim), the core, the UA descriptors"), code(MEDSAM2_RUNS), code(WRITE_CORE), code(IMPORT_CORE), code(UA_FEATURES),
            md("## 4 · Part A on Prostate158 only (fx10a's code)"), code(UA2_PART_A),
            md("## 5 · Frozen models; F and DV (fx10a, verbatim)"), code(UA2_LOAD), code(SCORE_DV), code(UA2_V1), code(UA2_UNC),
            md("## 6 · Instances and the protocol (frozen)"), code(INSTANCE), code(RUN_PROTOCOL), code(UA2_INST),
            md("## 7 · Measures (saved only)"), code(MASKS), code(UA2_MEAS)])
    ua3 = [md(UA3_TITLE), code(UA3_CODE)]
    for cells, name in ((ua0, "ua0_p158_da5.ipynb"), (ua1, "ua1_develop.ipynb"), (ua2, "ua2_final_p158.ipynb"), (ua3, "ua3_report.ipynb")):
        nb = save(cells, name)
        check_nb(nb, name)
        n_code = sum(c["cell_type"] == "code" for c in nb["cells"])
        print(f"{name}: {len(nb['cells'])} cells ({n_code} code) | parse + name check passed")
    print("core SHA-256", CORE_SHA[:16])


if __name__ == "__main__":
    build()
