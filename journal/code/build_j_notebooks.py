"""Builds journal/notebooks/j0 and j1 from the two code files. Run from the repo root: python journal/code/build_j_notebooks.py"""
import json
from pathlib import Path
HERE = Path(__file__).parent; NB = HERE.parent / "notebooks"
src = lambda n: "%%writefile " + n + "\n" + (HERE / n).read_text(encoding="utf-8")

def save(name, cells):
    out = [dict(cell_type=k, metadata={}, source=t.strip("\n"), **({} if k == "markdown" else dict(execution_count=None, outputs=[]))) for k, t in cells]
    for i, c in enumerate(out): c["id"] = f"c{i}"
    NB.mkdir(exist_ok=True); (NB / name).write_text(json.dumps(dict(cells=out, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5), indent=1, ensure_ascii=False), encoding="utf-8")

# ------------------------------------------------------------------ J0
save("j0_data_protocol.ipynb", [("markdown", """
# J0: check the data and the two test protocols (CPU only)

**Run on Kaggle:** Accelerator **None**, Internet **On**, then Save & Run All. No input needed: the scans are downloaded from the same link as before.

**Rule (F27):** J0 passes if 116 scans load, no label has a problem, no scan appears in two hospitals, the metric tests pass, and the published slice rule is confirmed by reading the papers."""),
("code", "%pip install -q nibabel gdown scikit-image"), ("code", src("jdata.py")),
("code", """
import hashlib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from jdata import *
test_metrics()
T = build_cache(); X, Y = np.load(CACHE / "X.npy", mmap_mode="r"), np.load(CACHE / "Y.npy", mmap_mode="r")
rows = []
for r in T.itertuples():
    y = Y[r.first:r.first + r.n]; on = np.where(y.any((1, 2)))[0]; _, gt, sp, _ = load_case(r)
    rows.append(dict(gland_slices=len(on), gap=bool(len(on) and on[-1] - on[0] + 1 != len(on)), volume_ml=gt.sum() * np.prod(sp) / 1000, nan=bool(np.isnan(X[r.first:r.first + r.n]).any())))
T = pd.concat([T, pd.DataFrame(rows)], axis=1)
print("Scans:", len(T), "(expected 116)"); print(T.groupby("site").agg(scans=("n", "size"), slices=("n", "mean"), gland_slices=("gland_slices", "mean"), volume_ml=("volume_ml", "median"), H=("H", "unique"), sz=("sz", "median"), sx=("sx", "median"), hole_in_gland=("gap", "sum")).round(2).to_string())
bad = T[(T.gland_slices == 0) | T.nan]; print("Scans with an empty label or broken values:", len(bad)); print(bad[["site", "case"]].to_string() if len(bad) else "")
T.drop(columns=["img", "seg"]).to_csv("j0_scans.csv", index=False)"""),
("code", """
# Same scan in two hospitals? (1) identical files, (2) nearly identical pictures
h = T.img.map(lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()); same = h[h.duplicated(keep=False)]; print("Identical files:", len(same))
def tiny(r):
    v = X[r.first + np.linspace(0, r.n - 1, 12).round().astype(int)][:, ::8, ::8].astype(np.float32).ravel(); return (v - v.mean()) / (v.std() + 1e-6)
V = np.stack([tiny(r) for r in T.itertuples()]); C = V @ V.T / V.shape[1]; i, j = np.triu_indices(len(T), 1); o = np.argsort(-C[i, j])[:4]
fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for a, q in enumerate(o):                                             # the four most similar pairs: look at them
    for b, k in enumerate((i[q], j[q])):
        r = T.iloc[k]; ax[b, a].imshow(X[r["first"] + r.n // 2].astype(np.float32), cmap="gray"); ax[b, a].set_title(f"{r.site} {r.case}  sim {C[i[q], j[q]]:.2f}"); ax[b, a].axis("off")
plt.suptitle("Most similar pairs: are any two the same patient?"); plt.savefig("j0_similar_pairs.png", dpi=110); plt.show()
near = [(T.site[a], T.case[a], T.site[b], T.case[b], round(float(C[a, b]), 3)) for a, b in zip(i, j) if C[a, b] > .95]; print("Pairs above 0.95 (check by eye):", near)"""),
("code", """
# One middle slice per hospital with its label: the prostate must point the same way everywhere
fig, ax = plt.subplots(1, 6, figsize=(18, 3.4))
for a, s in zip(ax, SITES):
    r = T[T.site == s].iloc[0]; y = Y[r["first"]:r["first"] + r.n]; k = r["first"] + int(y.sum((1, 2)).argmax())
    a.imshow(X[k].astype(np.float32), cmap="gray"); a.contour(Y[k], [.5], colors="lime"); a.set_title(s); a.axis("off")
plt.savefig("j0_hospitals.png", dpi=110); plt.show()
ok = len(T) == 116 and not len(bad) and not len(same) and not near
print("J0 automatic checks:", "PASSED" if ok else "NEEDS A LOOK")
print("Still by hand: read the data section of Mamba-Sea (arXiv 2504.17515) and SAML (arXiv 2007.02035). Do they test only on slices with prostate? Is Dice per scan or per slice?")""")])

# ------------------------------------------------------------------ J1
save("j1_wnet_baseline.ipynb", [("markdown", """
# J1: the W-Net baseline on six hospitals

**Question:** how good is a light W-Net trained on several hospitals, and is it as good as nnU-Net?

**Run on Kaggle:** Accelerator **GPU T4 x2**, Internet **On**. Three runs, changing only the settings cell:
1. `SMOKE = True`, `PART = "wnet"`: a few minutes. It checks everything and prints the expected hours. Do the same once with `PART = "nnunet"`: that part could not be tested before.
2. `SMOKE = False`, `PART = "wnet"`: 9 small trainings, then the tests.
3. `SMOKE = False`, `PART = "nnunet"`: one nnU-Net on fold 0. Add the output of run 2 as **Input**, so the last cell can check both rules.

If a run stops early, add its output as **Input** and run again: finished parts are skipped.

**Rules (F27, written before running):** (a) P1 hospital mean >= 0.87; (b) on fold 0, W-Net >= nnU-Net - 0.01 in P2 (hospital mean). P1 = only slices with prostate, P2 = every slice."""),
("code", "!nvidia-smi -L || echo 'No GPU: Settings > Accelerator > GPU T4 x2'\n%pip install -q nibabel gdown scikit-image"),
("code", """
SMOKE = True            # True = quick check first
PART = "wnet"           # "wnet" or "nnunet"
STOP_AFTER_H = 7.5      # no new training starts after this many hours

import json, os, shutil, subprocess, sys, time
from pathlib import Path
T0 = time.time(); hours = lambda: (time.time() - T0) / 3600
OUT = Path("j1_smoke" if SMOKE else "j1_out"); OUT.mkdir(exist_ok=True)
FULL_IT = dict(u1=4000, u2=8000, u3=6000)
os.environ["J_CFG"] = json.dumps(dict(out=str(OUT), smoke=SMOKE, **(dict(it=dict(u1=60, u2=60, u3=60)) if SMOKE else {})))
if not SMOKE:                                            # results of an earlier session, if added as input
    for p in Path("/kaggle/input").rglob("j1_out/*") if Path("/kaggle/input").exists() else []:
        if p.is_file() and not (OUT / p.name).exists(): shutil.copy(p, OUT / p.name); print("reused", p.name)"""),
("code", src("jdata.py")), ("code", src("wnet.py")),
("code", """
from jdata import *
test_metrics(); T = build_cache(); print(T.groupby("site").size().to_dict(), f"| cache ready after {hours() * 60:.1f} min")"""),
("code", """
import torch
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
def run_jobs(jobs):
    \"\"\"Run commands on all GPUs, one job per GPU at a time. Each job writes its own log file.\"\"\"
    free = Queue(); n = max(torch.cuda.device_count(), 1); [free.put(g) for g in range(n)]
    def one(args):
        g = free.get(); name = "_".join(a for a in args if not a.startswith("--"))
        try:
            if hours() > STOP_AFTER_H: return name, None
            t = time.time()
            with open(OUT / f"{name}.log", "w") as f: code = subprocess.run([sys.executable, "wnet.py", *args], stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}).returncode
            tail = (OUT / f"{name}.log").read_text().strip().splitlines()[-1:]; print(f"{name}: {'done' if code == 0 else 'FAILED'} in {(time.time() - t) / 60:.1f} min | {tail}", flush=True); return name, code
        finally: free.put(g)
    with ThreadPoolExecutor(n) as ex: res = list(ex.map(one, jobs))
    for name, code in res:
        if code: print((OUT / f"{name}.log").read_text()[-3000:])
    assert not any(c for _, c in res), "A job failed: see its log above"
    return all(c == 0 for _, c in res)

if PART == "wnet":
    folds = [0] if SMOKE else [0, 1, 2]; stages = ["u3", "u2", "u1"]
    todo = [["train", "--stage", s, "--fold", str(f)] for s in stages for f in folds if not (OUT / f"{s}_f{f}.pt").exists()]
    if run_jobs(todo): run_jobs([["test", "--fold", str(f)] for f in folds if not (OUT / f"scores_f{f}.csv").exists()])
    else: print("Time limit reached. Save, add this output as Input, and run again.")
    if SMOKE:
        sec = {s: pd.read_csv(OUT / f"log_{s}_f0.csv").sec_per_it.iloc[-1] for s in stages}
        gpu_h = 3 * sum(sec[s] * FULL_IT[s] for s in stages) / 3600; print("seconds per step:", {a: round(b, 3) for a, b in sec.items()})
        print(f"EXPECTED full training: {gpu_h:.1f} GPU-hours = about {gpu_h / max(torch.cuda.device_count(), 1):.1f} h of Kaggle time, plus the tests")"""),
("markdown", "## nnU-Net quality check (only when `PART = \"nnunet\"`)\nThe same recipe as fx6: 2D, heavy augmentation, 100 epochs. It trains on fold 0's four hospitals and is tested on RUNMC + BIDMC."),
("code", """
if PART == "nnunet":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nnunetv2==2.8.1"], check=True)
    import nibabel as nib, numpy as np
    TMP = Path("/tmp/nn"); NAME = "Dataset601_Fold0"; RAW = TMP / "raw" / NAME; PRED = TMP / "pred"
    env = {**os.environ, "nnUNet_raw": str(TMP / "raw"), "nnUNet_preprocessed": str(TMP / "pre"), "nnUNet_results": str((OUT / "nnunet").resolve()), "nnUNet_compile": "f", "CUDA_VISIBLE_DEVICES": "0"}
    for d in ("imagesTr", "labelsTr", "imagesTs"): (RAW / d).mkdir(parents=True, exist_ok=True)
    test = T[T.site.isin(FOLDS[0])]; train = T[~T.site.isin(FOLDS[0])]
    if SMOKE: test = test.groupby("site").head(1)
    def write(src, dst, label=False):
        a = nib.load(src); v = np.asarray(a.dataobj); v = v[..., 0] if v.ndim == 4 else v; v = (v > 0).astype(np.uint8) if label else v.astype(np.float32)
        im = nib.Nifti1Image(v, a.affine); im.set_qform(a.affine, code=1); im.set_sform(a.affine, code=1); nib.save(im, dst)
    for r in train.itertuples(): write(r.img, RAW / "imagesTr" / f"{r.site}_{r.case}_0000.nii.gz"); write(r.seg, RAW / "labelsTr" / f"{r.site}_{r.case}.nii.gz", True)
    for r in test.itertuples(): write(r.img, RAW / "imagesTs" / f"{r.site}_{r.case}_0000.nii.gz")
    (RAW / "dataset.json").write_text(json.dumps(dict(channel_names={"0": "T2"}, labels=dict(background=0, prostate=1), numTraining=len(train), file_ending=".nii.gz", overwrite_image_reader_writer="SimpleITKIO")))
    # nnU-Net finds trainers by name in its own folder; the argument names must be written out (see log entry F6)
    pkg = Path(subprocess.check_output([sys.executable, "-c", "import nnunetv2; print(nnunetv2.__path__[0])"], text=True).strip().splitlines()[-1])
    (pkg / "training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerDA5_J1.py").write_text(f'''import torch
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import nnUNetTrainerDA5
class nnUNetTrainerDA5_J1(nnUNetTrainerDA5):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = {1 if SMOKE else 100}
''')
    def nn_run(*cmd):
        with open(OUT / "nnunet.log", "a") as f: code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        if code: print((OUT / "nnunet.log").read_text()[-4000:]); raise RuntimeError(cmd[0])
    nn_run("nnUNetv2_plan_and_preprocess", "-d", "601", "-c", "2d", "--verify_dataset_integrity", "-np", "4"); t = time.time()
    nn_run("nnUNetv2_train", "601", "2d", "all", "-tr", "nnUNetTrainerDA5_J1"); print(f"nnU-Net training: {(time.time() - t) / 3600:.2f} h")
    nn_run("nnUNetv2_predict", "-i", str(RAW / "imagesTs"), "-o", str(PRED), "-d", "601", "-c", "2d", "-tr", "nnUNetTrainerDA5_J1", "-f", "all", "-chk", "checkpoint_final.pth")
    rows = []
    for r in test.itertuples():
        _, gt, sp, ax = load_case(r); p = np.moveaxis(np.asarray(nib.load(PRED / f"{r.site}_{r.case}.nii.gz").dataobj), ax, 0) > 0
        rows.append(dict(fold=0, site=r.site, case=r.case, method="nnU-Net 2D DA5", **score(p, gt, sp)))
    pd.DataFrame(rows).to_csv(OUT / "scores_nnunet.csv", index=False); shutil.rmtree(OUT / "nnunet", ignore_errors=True)"""),
("markdown", "## Results and rules"),
("code", """
import numpy as np
files = sorted(OUT.glob("scores_*.csv")); R = pd.concat([pd.read_csv(f) for f in files]); R.to_csv(OUT / "j1_all_scores.csv", index=False)
MAIN = "W + decoder (main)"; keys = ["P1", "P2", "false_slices", "missed_slices", "hd95"]
H = R.groupby(["method", "site"])[keys].mean(); pd.set_option("display.width", 200)
print("Per hospital (means over scans)"); print(H.round(3).to_string())
n_sites = R.groupby("method").site.nunique(); print("\\nHospital mean"); print(H.groupby("method").mean().assign(hospitals=n_sites).round(3).to_string())
def verdict(ok): return "PASSED" if ok else "NOT PASSED"
if SMOKE: print("\\nSMOKE RUN: these numbers mean nothing. Set SMOKE = False.")
else:
    if n_sites.get(MAIN, 0) == 6:
        p1 = H.loc[MAIN].P1.mean(); print(f"\\nRule (a) P1 hospital mean {p1:.3f} >= 0.87: {verdict(p1 >= .87)}")
        a, b = (R[R.method == m].set_index(["site", "case"]).P2 for m in (MAIN, "U1 + decoder")); d = (a - b).values
        bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"Rule J3 second stage - U1 in P2: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], better on {(d > 0).sum()} of {len(d)}: {verdict(d.mean() >= .01 and lo > 0)}")
    if "nnU-Net 2D DA5" in n_sites and MAIN in n_sites:
        w, q = H.loc[MAIN].P2[list(FOLDS[0])].mean(), H.loc["nnU-Net 2D DA5"].P2.mean(); print(f"Rule (b) fold 0, P2: W-Net {w:.3f} vs nnU-Net {q:.3f}: {verdict(w >= q - .01)}")
    else: print("Rule (b) needs both parts: add the other part's output as Input and run again.")""")])
print("built", [p.name for p in sorted(NB.glob("*.ipynb"))])
