"""Shared by all journal notebooks: load the six-hospital data, build a cache, measure P1 / P2."""
import os, zipfile
from pathlib import Path
import numpy as np, pandas as pd

SITES = ["RUNMC", "BMC", "I2CVB", "UCL", "BIDMC", "HK"]
FOLDS = [("RUNMC", "BIDMC"), ("BMC", "HK"), ("I2CVB", "UCL")]        # hidden hospitals of each fold (F27)
KAGGLE = os.path.exists("/kaggle/working")
INPUT = Path("/kaggle/input") if KAGGLE else Path("./data")
CACHE = Path("/tmp/jcache") if KAGGLE else Path("./jcache")
GDRIVE_ID = "1TtrjnlnJ1yqr5m4LUGMelKTQXtvZaru-"                       # same file as every earlier notebook
SIDE = 384                                                             # in-plane size of the cache

def find_sites(root):
    found = {}
    for p in sorted(Path(root).rglob("*")) if Path(root).exists() else []:
        if p.is_dir() and p.name.upper() in SITES and p.name.upper() not in found and any(p.glob("*.nii*")): found[p.name.upper()] = p
    return found

def get_cases():
    """One row per scan: site, case, image file, label file."""
    dirs = find_sites(INPUT)
    if len(dirs) < 6: dirs = find_sites(CACHE / "raw")
    if len(dirs) < 6:
        import gdown
        CACHE.mkdir(parents=True, exist_ok=True); z = CACHE / "prostate.zip"
        gdown.download(id=GDRIVE_ID, output=str(z), quiet=False)
        with zipfile.ZipFile(z) as f: f.extractall(CACHE / "raw")
        z.unlink(); dirs = find_sites(CACHE / "raw")
    assert len(dirs) == 6, f"Missing hospitals, found only {list(dirs)}"
    strip = lambda n: n.replace(".nii.gz", "").replace(".nii", "")
    rows = []
    for site in SITES:
        files = sorted(dirs[site].glob("*.nii*"))
        segs = {strip(f.name).lower().replace("_segmentation", "").replace("_seg", ""): f for f in files if "seg" in f.name.lower()}
        rows += [dict(site=site, case=strip(f.name), img=str(f), seg=str(segs[strip(f.name).lower()]))
                 for f in files if "seg" not in f.name.lower() and strip(f.name).lower() in segs]
    return pd.DataFrame(rows)

def load_case(r):
    """-> image (slices, H, W), binary label, spacing (slice, H, W), slice axis in the file."""
    import nibabel as nib
    a = nib.load(r.img); img = np.asarray(a.dataobj, dtype=np.float32); seg = np.asarray(nib.load(r.seg).dataobj)
    if img.ndim == 4: img = img[..., 0]
    if seg.ndim == 4: seg = seg[..., 0]
    zoom = [float(z) for z in a.header.get_zooms()[:3]]; ax = int(np.argmin(img.shape))
    return np.moveaxis(img, ax, 0), (np.moveaxis(seg, ax, 0) > 0).astype(np.uint8), [zoom[ax]] + [z for i, z in enumerate(zoom) if i != ax], ax

def resize(vol, size, order):
    """Resize every slice to size = (H, W)."""
    from skimage.transform import resize as rs
    if vol.shape[1:] == tuple(size): return vol.astype(np.float32)
    return np.stack([rs(s.astype(np.float32), size, order=order, preserve_range=True, anti_aliasing=False) for s in vol])

def build_cache(cases=None, folder=CACHE):
    """All slices of all scans in two arrays (X: images, Y: labels) plus one table (first slice, number of slices)."""
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "index.csv").exists(): return pd.read_csv(folder / "index.csv")
    X, Y, rows, first = [], [], [], 0
    for r in (get_cases() if cases is None else cases).itertuples():
        img, seg, sp, ax = load_case(r)
        lo, hi = np.percentile(img[img > 0] if (img > 0).any() else img, [0.5, 99.5]); img = np.clip(img, lo, hi)
        img = (img - img.mean()) / (img.std() + 1e-6)
        X.append(resize(img, (SIDE, SIDE), 1).astype(np.float16)); Y.append((resize(seg, (SIDE, SIDE), 0) > 0.5).astype(np.uint8))
        rows.append(dict(site=r.site, case=r.case, first=first, n=len(img), H=img.shape[1], W=img.shape[2], sz=sp[0], sy=sp[1], sx=sp[2], ax=ax, img=r.img, seg=r.seg))
        first += len(img)
    np.save(folder / "X.npy", np.concatenate(X)); np.save(folder / "Y.npy", np.concatenate(Y))
    T = pd.DataFrame(rows); T.to_csv(folder / "index.csv", index=False); return T

def dice(a, b):
    s = a.sum() + b.sum(); return 1.0 if s == 0 else float(2.0 * (a & b).sum() / s)

def hd95(a, b, spacing):
    """95 % surface distance in mm (both directions together); nan if one mask is empty."""
    from scipy.ndimage import binary_erosion, distance_transform_edt as edt
    if not a.any() or not b.any(): return float("nan")
    ea, eb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    return float(np.percentile(np.concatenate([edt(~eb, sampling=spacing)[ea], edt(~ea, sampling=spacing)[eb]]), 95))

def score(pred, gt, spacing=None):
    """P1 = only slices that contain prostate (benchmark protocol, uses the label). P2 = every slice."""
    pred, gt = pred.astype(bool), gt.astype(bool); on_g, on_p = gt.any((1, 2)), pred.any((1, 2))
    r = dict(P1=dice(pred[on_g], gt[on_g]), P2=dice(pred, gt), false_slices=int((on_p & ~on_g).sum()), missed_slices=int((on_g & ~on_p).sum()))
    if spacing is not None: r["hd95"] = hd95(pred, gt, spacing)
    return r

def test_metrics():
    g = np.zeros((6, 10, 10), bool); g[2:4, 2:6, 2:6] = True
    p = g.copy(); p[4, 2:6, 2:6] = True                                # one false slice
    s = score(p, g, (3, 1, 1)); assert s["P1"] == 1 and abs(s["P2"] - 0.8) < 1e-9 and s["false_slices"] == 1 and s["missed_slices"] == 0 and s["hd95"] == 3
    s = score(g & False, g); assert s["P1"] == s["P2"] == 0 and s["missed_slices"] == 2
    print("Metric tests passed")

# ---------------------------------------------------------------- comparing two methods
def boot(d, n=10000):
    """95 % paired bootstrap interval of a mean difference."""
    d = np.asarray(d, float); m = np.random.default_rng(0).choice(d, (n, len(d))).mean(1); return np.percentile(m, [2.5, 97.5])

def compare(a, b, key="P2"):
    """a, b = tables with site, case and key (one row per scan). -> mean difference a - b, scan and hospital intervals, wins, p-value."""
    from scipy.stats import wilcoxon
    a, b = (t.groupby(["site", "case"])[key].mean() for t in (a, b)); d = (a - b).dropna(); lo, hi = boot(d); h = d.groupby("site").mean(); hlo, hhi = boot(h)
    return dict(diff=d.mean(), lo=lo, hi=hi, better=int((d > 0).sum()), scans=len(d), hospitals_better=int((h > 0).sum()), hospitals=len(h), hosp_lo=hlo, hosp_hi=hhi, p=wilcoxon(d).pvalue if (d != 0).any() else 1.0)

def hospital_mean(t, keys=("P1", "P2")):
    return t.groupby("site")[list(keys)].mean().mean()

# ---------------------------------------------------------------- Prostate158 (final test only)
def p158_cases():
    """Download the 158 exams, turn them like the RUNMC scans, whole gland = both zones."""
    import hashlib, urllib.request, nibabel as nib
    from nibabel.orientations import io_orientation, ornt_transform
    zips = dict(train=("https://zenodo.org/records/6481141/files/prostate158_train.zip?download=1", "a0d5361b7c4cbf3f17f7ccb9a2e1739c"),
                test=("https://zenodo.org/records/6592345/files/prostate158_test.zip?download=1", "403b3736cb12013ed7585e07cbda6978"))
    ref = get_cases(); ref = io_orientation(nib.load(ref[ref.site == "RUNMC"].img.iloc[0]).affine); D = CACHE / "p158"; D.mkdir(parents=True, exist_ok=True); rows = []
    for part, (url, md5) in zips.items():
        z = D / f"{part}.zip"; urllib.request.urlretrieve(url, z); h = hashlib.md5()
        with open(z, "rb") as f:
            for c in iter(lambda: f.read(1 << 22), b""): h.update(c)
        assert h.hexdigest() == md5, f"{part}: damaged download"
        with zipfile.ZipFile(z) as f:
            for n in sorted(n for n in f.namelist() if n.endswith("/t2.nii.gz")): f.extract(n, D); f.extract(n.replace("t2.nii.gz", "t2_anatomy_reader1.nii.gz"), D); rows.append(D / n)
        z.unlink()
    out = []
    for t2 in rows:
        a, b = nib.load(t2), nib.load(t2.with_name("t2_anatomy_reader1.nii.gz")); assert a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-3), t2
        tr = ornt_transform(io_orientation(a.affine), ref); case = f"P158_{t2.parent.name}"; r = dict(site="P158", case=case, img=str(D / f"{case}.nii.gz"), seg=str(D / f"{case}_seg.nii.gz"))
        nib.save(nib.Nifti1Image(np.asarray(a.dataobj, np.float32), a.affine).as_reoriented(tr), r["img"]); nib.save(nib.Nifti1Image((np.asarray(b.dataobj) > 0).astype(np.uint8), b.affine).as_reoriented(tr), r["seg"]); out.append(r)
    assert len(out) == 158, len(out); return pd.DataFrame(out).sort_values("case").reset_index(drop=True)
