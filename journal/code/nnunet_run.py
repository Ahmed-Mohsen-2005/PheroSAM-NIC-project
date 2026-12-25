"""nnU-Net 2D with heavy augmentation (DA5), 100 epochs: the same recipe as J1 run 4."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from jdata import load_case, score
TR = "nnUNetTrainerDA5_J1"

class NN:
    def __init__(s, out, num, epochs=100, results=None):
        """num = dataset number; results = folder of a model trained earlier (then only predict is used)."""
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nnunetv2==2.8.1"], check=True)
        s.out, s.num, s.tmp = Path(out), str(num), Path("/tmp/nn"); s.raw = s.tmp / "raw" / f"Dataset{num}_Prostate"; s.res = Path(results or s.out / "nnunet").resolve()
        s.env = {**os.environ, "nnUNet_raw": str(s.tmp / "raw"), "nnUNet_preprocessed": str(s.tmp / "pre"), "nnUNet_results": str(s.res), "nnUNet_compile": "f", "CUDA_VISIBLE_DEVICES": "0"}
        pkg = Path(subprocess.check_output([sys.executable, "-c", "import nnunetv2; print(nnunetv2.__path__[0])"], text=True).strip().splitlines()[-1])
        # nnU-Net finds trainers by name in its own folder; the argument names must be written out (log entry F6)
        (pkg / f"training/nnUNetTrainer/variants/data_augmentation/{TR}.py").write_text(f'''import torch
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5 import nnUNetTrainerDA5
class {TR}(nnUNetTrainerDA5):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = {epochs}
''')
    def cmd(s, *c):
        with open(s.out / "nnunet.log", "a") as f: code = subprocess.run(c, stdout=f, stderr=subprocess.STDOUT, env=s.env).returncode
        if code: print((s.out / "nnunet.log").read_text()[-4000:]); raise RuntimeError(c[0])
    def write(s, src, dst, label=False):
        import nibabel as nib
        a = nib.load(src); v = np.asarray(a.dataobj); v = v[..., 0] if v.ndim == 4 else v; v = (v > 0).astype(np.uint8) if label else v.astype(np.float32)
        im = nib.Nifti1Image(v, a.affine); im.set_qform(a.affine, code=1); im.set_sform(a.affine, code=1); nib.save(im, dst)
    def train(s, rows):
        for d in ("imagesTr", "labelsTr"): (s.raw / d).mkdir(parents=True, exist_ok=True)
        for r in rows.itertuples(): s.write(r.img, s.raw / "imagesTr" / f"{r.site}_{r.case}_0000.nii.gz"); s.write(r.seg, s.raw / "labelsTr" / f"{r.site}_{r.case}.nii.gz", True)
        (s.raw / "dataset.json").write_text(json.dumps(dict(channel_names={"0": "T2"}, labels=dict(background=0, prostate=1), numTraining=len(rows), file_ending=".nii.gz", overwrite_image_reader_writer="SimpleITKIO")))
        s.cmd("nnUNetv2_plan_and_preprocess", "-d", s.num, "-c", "2d", "--verify_dataset_integrity", "-np", "4"); t = time.time()
        s.cmd("nnUNetv2_train", s.num, "2d", "all", "-tr", TR); print(f"nnU-Net training: {(time.time() - t) / 3600:.2f} h", flush=True)
    def test(s, rows, tag):
        """-> table with the score of every scan."""
        import nibabel as nib
        ts, pred = s.tmp / "imagesTs", s.tmp / "pred"; [shutil.rmtree(d, ignore_errors=True) for d in (ts, pred)]; ts.mkdir(parents=True); out = []
        for r in rows.itertuples(): s.write(r.img, ts / f"{r.site}_{r.case}_0000.nii.gz")
        s.cmd("nnUNetv2_predict", "-i", str(ts), "-o", str(pred), "-d", s.num, "-c", "2d", "-tr", TR, "-f", "all", "-chk", "checkpoint_final.pth")
        for r in rows.itertuples():
            _, gt, sp, ax = load_case(r); p = np.moveaxis(np.asarray(nib.load(pred / f"{r.site}_{r.case}.nii.gz").dataobj), ax, 0) > 0; out.append(dict(run=tag, site=r.site, case=r.case, method="nnU-Net 2D DA5", **score(p, gt, sp)))
        return pd.DataFrame(out)
