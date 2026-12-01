# PheroSAM-3D — handoff for a new conversation

*Last updated 1 December 2026. Read this whole file first. Then, as needed: **`docs/PLAN_V1.1_IMPROVEMENTS.md`** (the current plan), `docs/PROJECT_STATUS_AND_PLAN.md` (status, rules, correctness review, paper assessment) and `docs/PheroSAM-3D — Phase 2 findings (Steps 1–7).md` (every prostate number). The original proposal and implementation plans are the PDFs in `docs/`.*

---

## 1. The project in one paragraph

A Nature-Inspired Computation (NIC) course project by Ahmed Mohsen Abdelsattar, Abdelrahman Mohamed Mahmoud and Omar Hazem Ahmed (the user is Omar, GitHub `OxHazem`). **PheroSAM-3D** segments organs in 3D scans with a **frozen MedSAM**: MedSAM outlines an organ on one 2D slice very well, but only if it is given a box. A small network (the **proposer**) suggests up to 5 candidate boxes per slice; an **ant colony (MAX–MIN Ant System, MMAS)** chooses one box — or "no organ" — per slice, starts from a **dynamic-programming (DP / Viterbi)** solution, and **nudges** the chosen boxes (move/resize up to ±15%) with continuous **ACO_R** steps, so that the whole 3D result maximises a **label-free score**. A doctor's correction becomes a fixed slice and the colony re-optimises. For several organs, **competing colonies** (one per organ, penalised for overlapping) were proposed.

Course phases: Phase 1 (proposal + first implementation) done; **Phase 2 (full pipeline + evaluation) done on prostate, report written**; **Phase 3** (final code, report/presentation, research paper as .docx + .pdf) in progress. The team also wants to **publish a paper** afterwards. Real deadlines are unknown (the plan assumed Phase 2 ≈ 28 Nov, Phase 3 ≈ 12 Dec 2026) — ask the user.

---

## 2. How the user wants to work (follow this)

- **Notebooks only.** Every piece of code is a self-contained Jupyter notebook; no `.py` package (the user rejected one).
- **Everything runs on Kaggle** (GPU T4, Internet on); datasets are on Kaggle. Locally there is **no torch and no GPU**, and the disk is nearly full — never `dvc pull`.
- **Small steps, plain language.** One notebook per step. Before: say in a few plain sentences what it does. After: read the results, explain them simply, then propose the next step and wait. The user once stopped a long all-in-one run and said they did not understand — keep answers short and concrete.
- **Honesty.** Report small margins and failed claims plainly; the user explicitly thanked Claude for honesty. **Re-check numbers** before reporting (the user asks "check the numbers once more"; one earlier summary had a wrong statement about training epochs).
- **Git:** commit and push **only when asked**, on branch `phase-2`. **Never add Claude as author** — no `Co-Authored-By`, no "Generated with" lines, in commits or PRs. Before committing: secret-scan the staged files and confirm `.dvc/config.local` (contains the DagsHub password) stays ignored.
- **Per-step workflow:** Claude builds `<name>.ipynb` → the user imports it on Kaggle, adds the inputs, clicks **Save Version → Save & Run All** → downloads the finished version into the repo → Claude reads every output, renames the file to `<name>_results.ipynb` in the matching `results/` folder, and updates the docs (`PROJECT_STATUS_AND_PLAN.md`, findings).
- **Documents:** the user likes Markdown files in `docs/` (status, findings, plan, handoff). Summaries in chat should be short; detailed write-ups go into docs when asked.

---

## 3. Repository map (branch `phase-2`, remote `github.com/Ahmed-Mohsen-2005/PheroSAM-NIC-project`)

```
docs/
  HANDOFF.md                                     this file
  PLAN_V1.1_IMPROVEMENTS.md                      CURRENT PLAN: gaps, 9 improvements, expected impact, paper contributions, work plan
  PROJECT_STATUS_AND_PLAN.md                     status tables, departures from the plan, correctness review, paper assessment, rules
  PheroSAM-3D — Phase 2 findings (Steps 1–7).md  plain-language explanation + results summary + every prostate table
  PheroSAM-3D — Phase 2 report.pdf               the Phase 2 report (exported by the user from a Claude doc)
  NIC proposal.pdf, PheroSAM-3D Implementation Plan.pdf, PheroSAM-3D Full-Scope Implementation Plan.pdf
  PheroSAM3D_week7_*.md                          Phase 1 explanations
  PheroSAM3D_phase2_notebook_explained.md        OUTDATED (describes a deleted all-in-one notebook)
prostate/phase1/                                 week 7 notebooks + outputs
prostate/phase2/notebooks/phase2_step1..7_*.ipynb       notebooks to upload to Kaggle
prostate/phase2/results/phase2_step1..7_*_results.ipynb finished Kaggle runs (with outputs)
amos/phase3/notebooks/amos_step1_prepare.ipynb, amos_step2_competing_colonies.ipynb
amos/phase3/results/amos_step1_prepare_results.ipynb, amos_step2_competing_colonies_results.ipynb
.gitignore                                       venv/, data/, .dvc/config.local, .dvc/cache, local outputs
```

**Kaggle inputs:** prostate Step 1 output = Kaggle notebook `nic-ph2-step1` (all later prostate steps take it as input); AMOS Step 1 output = `nic-ph3-step1` (contains `medsam_vit_b.pth` too). AMOS dataset: `christopheronyiuke/amos-dataset` (folder `amos22` with `dataset.json`). The prostate data (multi-site, MS-Net/SAML version) is downloaded by prostate Step 1 from the authors' Google Drive. MedSAM checkpoint: community copy, sha256 starting `34b34b78`.

---

## 4. The story so far, step by step

### Phase 1 (week 7, before this work)

A first notebook (`prostate/phase1/`) loaded the 6-hospital prostate data, trained a small U-Net on RUNMC, ran MedSAM, DP and a first MMAS on 12 test scans. Result: MMAS = DP (0.602 vs 0.603 Dice), as expected with a local-only score; perfect boxes would give 0.888. It showed the boxes, not the choice, were the bottleneck.

### Phase 2 on prostate (Steps 1–7)

Setting: multi-site prostate T2 MRI, 6 hospitals; the proposer learns from **RUNMC only** (24 training + 6 validation scans for choosing settings); the other 5 hospitals are unseen. Every search method gets the **same budget: 600 score evaluations per scan**, 3 seeds; statistics = Wilcoxon per scan + Holm correction.

| Step | What we did and why | Result |
| --- | --- | --- |
| **1 Prepare** (~45 min) | Trained the U-Net on RUNMC with slices resampled to 0.6 mm pixels + zoom/gamma augmentation (to fix BIDMC's different pixel size); saved U-Net maps and MedSAM embeddings for all 92 scans (GPU resize, 5× faster) | U-Net 0.870 on RUNMC; MedSAM checks passed. BIDMC still 0.356 — cause found: an **endorectal probe** next to the prostate, not pixel size |
| **2 First comparison** (12 dev scans = the week-7 scans) | All methods on the same candidates; settings chosen on RUNMC | All +0.06 over week 7, but all search methods **tied** (~0.665): the U-Net drew prostate on ~8.5 empty slices per scan |
| **3 Clean the U-Net** | Keep the U-Net's biggest 3D blob (+ second if ≥ 25%, for the probe) | Ours 0.665 → 0.700, boundary error 20 → 13 mm; still tied with DP; the perfect answer scored **below** DP's answer on 11 of 12 scans |
| **4 Score check** | Diagnostic: split the score into parts; compare slices with/without prostate; tried 10 score variants | Slices just past the gland's ends look like prostate to MedSAM and the U-Net; **no label-free fix raised Dice** → settings frozen. These 12 scans became the **development set**; final results use only the other 74 |
| **5 Final comparison** (74 held-out scans, 2 h 48 min) | All methods, frozen settings, error analysis | **Ours 0.751, best of all, significantly better than every method** (DP +0.007, SA +0.005, plain MMAS +0.004, GA +0.009, best box +0.013, PSO +0.040, random +0.032, greedy +0.328). 9 of 10 worst scans fail at the gland's ends; last third of the gland hardest (0.721); BIDMC hardest hospital (0.562) |
| **6 Corrections, flags, why-not-DP** (56 min) | Simulated doctor fixes 1/2/3/5 flagged slices; flag quality; score gap vs DP as 3D terms grow | Fixes raise all methods (ours 0.751 → 0.796) but **ours and DP gain the same**; flags beat random (0.29 vs 0.16) but **not** lowest confidence (0.34); colony beats DP's *score* on every scan, without higher Dice |
| **7 Ablations, fairer greedy, figures** (79 min) | One part removed at a time; greedy that stops when the U-Net sees nothing; example/score/error figures; fixes to reach a target Dice | **DP seed +0.005 and ACO_R nudging +0.003, both significant**; Ant System vs MMAS and shape term: no clear effect; fairer greedy 0.477 (ours +0.274); Dice ≥ 0.80 after 5 fixes: ours 66%, DP 64%, greedy 11% |

Frozen prostate settings: confidence = MedSAM **stability score** (tracks quality far better than its predicted IoU); score weights conf 1, smooth 1, agree 1, shape 0, pen 0. Upper bounds on held-out: perfect choice among the U-Net's boxes 0.828, perfect boxes 0.876.

### Phase 3: AMOS (multi-organ CT)

Goal: test the proposal's **competing colonies** (RQ3). Organs: liver, spleen, right kidney; labelled CT only. Splits fixed **before any result** in AMOS Step 1 (`splits.csv`, seed 0): 40 U-Net training, 10 validation, 10 development, 30 held-out (held-out not touched yet).

| Step | What we did | Result |
| --- | --- | --- |
| **AMOS 1 Prepare** (~1 h 15 min) | Found AMOS (360 labelled scans: 300 CT, 60 MRI; label ids liver 6, spleen 1, right kidney 2); trained one 3-organ U-Net (no left–right flip — it would swap the kidney's side); saved maps + MedSAM embeddings for the slices around the organs (9.5 GB) | U-Net Dice (validation / development / held-out): liver 0.925 / 0.925 / 0.910; spleen 0.744 / 0.875 / 0.851; right kidney 0.892 / 0.876 / 0.888 (the kidney collapsed to 0 at epochs 10–15, then recovered to 0.907). MedSAM with the true box 0.960 / 0.945 / 0.969 |
| **AMOS 2 Independent vs competing colonies** (10 dev scans) | Learned 8 anatomy rules from training masks; chose confidence, weights (agree 2, shape 1) and overlap weight μ on validation; compared baselines, independent colonies (± overlap fix) and competing colonies (± repulsion) | Mean Dice: U-Net 0.897, best box 0.912, DP 0.914, **independent 0.916 = competing 0.916**, perfect boxes 0.945. **The three organs almost never overlap** (≈ 0.01–0.03 ml per scan) and no rule is broken → competing colonies have nothing to fix; **RQ3 cannot be answered with these organs**. The fairer greedy collapsed (0.356) — possibly a bug, to check |

---

## 5. What we concluded (the analysis that led to the new plan)

- **The ant colony is not the bottleneck.** It finds the highest score of all methods, but beats "MedSAM alone" (best box per slice) by only **+0.013** (prostate) and **+0.004** (AMOS). A better search can add at most ~0.005–0.01.
- **The missing accuracy has three parts** (prostate): **selection gap 0.077** (the right boxes exist but the label-free score cannot recognise them — the perfect answer scores below DP's on 74 of 74 scans), **candidate gap 0.048** (the right box is not among the candidates), **MedSAM gap 0.124** (MedSAM's 2D outline is imperfect even with the perfect box).
- **What the ants optimise today:** confidence (MedSAM stability) + smoothness between neighbouring outlines + agreement with the U-Net. That is not Dice; "agree" pulls the result back to the U-Net's mistakes, and "confident + smooth" favours extending the organ onto doubtful end slices. DP solves the local part exactly, so the colony only adds the small global part and the nudging.
- **Departures from the implementation plan** (important — the user asked): Claude replaced the plan's **2D nnU-Net v2** proposer with a small hand-written 2D U-Net **without ever trying nnU-Net** (the plan's fallback was taken without its trigger condition); the **3D shape autoencoder** was replaced by simple priors (never tried); **Optuna tuning** was replaced by a small grid; the **leakage check**, **MedSAM2 baseline** and **v1.0 tag** are not done. The NIC side follows the plan closely; the input side took shortcuts — and that is the side that limits accuracy.
- **Novelty:** a novel *combination* (ant colony + DP seed + ACO_R choosing prompts for a frozen MedSAM on a slice graph; competing colonies), but modest: GA/RL prompt optimisation for SAM already exists, and our gains over strong baselines are tiny. The strongest new element is the **analysis** (label-free signals cannot locate organ ends). No fresh literature search has been done yet.
- **Paper assessment:** good course paper; for an outside venue it needs one clear win. Realistic targets: NIC/evolutionary-computation venues (e.g. *Swarm and Evolutionary Computation*, *Applied Soft Computing*, GECCO, IEEE CEC) or a medical-imaging workshop.

---

## 6. The current plan (v1.1) — details in `docs/PLAN_V1.1_IMPROVEMENTS.md`

Keep the architecture, but give the colony something real to optimise. Nine improvements:

1. **I1 nnU-Net v2 proposer, 5-fold ensemble** (back to the plan). Five folds give a better proposer, more varied candidates, and **out-of-fold predictions** to train I2 without touching test scans. AMOS: `3d_fullres`.
2. **I2 Learned quality estimator + presence model** (replaces the hand-made score). Gradient-boosted trees trained on source data predict each outline's slice Dice and "is the organ on this slice?" from features (MedSAM signals, outline shape, agreement and fold disagreement, **relative position in the organ**, image contrast). New score = area-weighted predicted Dice + small smoothness + global terms. Must be checked before any ant run (does the perfect path now score highest?).
3. **I3 Richer candidates:** MedSAM's 3 masks per box, boxes from each fold and from flipped predictions, the previous slice's outline, nudges up to ±25%.
4. **I4 Fusion:** ACO_R chooses, per slice, how to mix MedSAM's outline with the nnU-Net probability (attacks MedSAM's boundary errors; a continuous job DP cannot do).
5. **I5 3D clean-up** (biggest component, hole filling, smoothing across slices).
6. **I6 MedSAM2** as baseline and as plug-in (the colony picks keyframes).
7. **I7 Optuna tuning** on cross-validation folds (as the plan said).
8. **I8 AMOS redesigned:** hard, touching organs (pancreas, duodenum, stomach) + **CT→MRI shift**; measure the perfect-choice bound; investigate the greedy collapse.
9. **I9 Credibility:** leakage check, MedSAM2 and 3D nnU-Net baselines, 95% confidence intervals, cost, reproducibility, git tags v1.0 / v1.1.

Not recommended: fine-tuning MedSAM (breaks the frozen-model premise); more tuning of the ants alone.

**Targets:** prostate held-out — ours ≥ +0.03 Dice over MedSAM alone (today +0.013) with a CI excluding 0; AMOS hard organs — competing colonies clearly reduce overlap and anatomy errors. **Go/no-go:** method paper if the learned score closes ≥ ~1/3 of the 0.077 gap or competing colonies clearly win; otherwise an analysis paper.

**Paper contributions we would claim:** (1) learned label-free quality score for prompt search; (2) hybrid swarm prompt search (MMAS + DP seed + ACO_R + fusion) with ablations; (3) competing colonies on touching organs; (4) analysis of when swarm search helps (gap decomposition, organ-end ceiling); (5) fair, reproducible benchmark protocol.

**Work plan:** v1.1-1 nnU-Net 5-fold (prostate) → v1.1-2 learned score + check → v1.1-3 development comparison (go/no-go) → v1.1-4 prostate held-out run → v1.1-5 AMOS hard organs + CT→MRI → v1.1-6 AMOS held-out → paper.

**Rules that still apply:** decisions only on validation/development scans; held-out scans once at the end; any method change is a new version applied to **both** datasets (and the prostate held-out run repeated); same budget for every optimiser; never tune on test scans.

---

## 7. Immediate next step for the new conversation

1. Ask the user about deadlines and whether Phase 3 course deliverables must be finished with the current results first.
2. Optionally tag the current code as **v1.0** (ask first) and help with the **leakage check**.
3. Build **v1.1-1: the nnU-Net 5-fold notebook for prostate**, explained in plain words first:
   - install `nnunetv2`; set `nnUNet_raw` / `nnUNet_preprocessed` / `nnUNet_results` under `/kaggle/working`;
   - convert all 30 RUNMC scans to nnU-Net format (`imagesTr/<case>_0000.nii.gz`, `labelsTr`, `dataset.json`);
   - `nnUNetv2_plan_and_preprocess -c 2d`; train folds 0–4 with a shortened trainer variant (e.g. 100 epochs); save probabilities;
   - out-of-fold probability maps for every RUNMC scan; 5-fold ensemble maps for all 86 test scans;
   - MedSAM embeddings for RUNMC scans too (needed to train the learned score);
   - expect several Kaggle sessions (folds may need to be split); save each output as a notebook version and resume from it.
   Test the data-conversion parts locally on synthetic files before handing it over (see §8).

---

## 8. Technical notes for continuing the code

- **The notebooks in the repo are the source of truth.** Claude's working copies in the scratchpad were wiped many times; regenerate them from the notebooks with the round trip below.

```python
# notebook -> percent-format source (# %% / # %% [markdown])
import json, sys
nb = json.load(open(sys.argv[1])); out = []
for c in nb["cells"]:
    src = "".join(c["source"])
    out.append(("# %% [markdown]\n" + "\n".join(("# " + l) if l else "#" for l in src.splitlines())) if c["cell_type"] == "markdown" else ("# %%\n" + src))
open(sys.argv[2], "w").write("\n\n".join(out) + "\n")
```
```python
# percent-format source(s) -> notebook
import json, sys, re
from pathlib import Path
parts, out = sys.argv[1:-1], sys.argv[-1]; cells = []
for p in parts:
    for chunk in re.split(r'^# %%', Path(p).read_text(), flags=re.M)[1:]:
        header, _, body = chunk.partition("\n"); body = body.strip("\n")
        if "[markdown]" in header:
            src = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append(dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True)))
        else:
            cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=body.splitlines(keepends=True)))
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
          language_info=dict(name="python"), kaggle=dict(accelerator="gpu", isInternetEnabled=True)), nbformat=4, nbformat_minor=5)
Path(out).write_text(json.dumps(nb, indent=1))
```

- **Testing approach:** a scratch venv (numpy, scipy, pandas, matplotlib, nibabel; no torch) runs a notebook's cells on small synthetic volumes, with a stub `torch` module (`Tensor`, `device`, `manual_seed`, `cuda.is_available`, `load`), a stub embedding object indexable as `(case, slice)`, and a fake `medsam_decode` returning an ellipse in the box snapped to the true organ. Torch/MedSAM/U-Net cells are only tested on Kaggle. Fake-data numbers mean nothing — say so.
- **Shared code** (copied into every Phase 2 / AMOS notebook): `VolumeProblem` (window, candidates, mask bank with on-demand MedSAM decoding of nudged boxes, label-free fitness, fixed nodes), `Tracker` (enforces the 600-evaluation budget), `dp_viterbi_idx`, `colony` (MMAS + DP seed + ACO_R), GA / PSO / SA / random search, `greedy_propagation`, `oracle_selection`, `oracle_boxes`. AMOS Step 2 adds `organ_volume`, per-organ priors (`v["priors"]`), learned anatomy rules, a steppable `Colony` class, `Context` (overlap/rule penalty, repulsion), `run_independent`, `run_competing`, `overlap_fix`, `greedy_fair`, `perfect_boxes`.
- **Data handling:** prostate volumes are (slices, H, W) with the slice axis = smallest dimension; AMOS volumes are put in RAS canonical orientation, then (z, y, x) — images look upside down when displayed, which is harmless.
- **Pitfalls met:** a pandas column named `flags` clashes with `DataFrame.flags`; `row.shape` on a pandas row returns its shape, not a "shape" column (use `row["shape"]`); Kaggle "Quick Save" produces no output files — use **Save & Run All**; download the finished *version* from the viewer page, not the editor draft (an output-less file is a sign of this); "ConcurrencyViolation" on save = the notebook is open in two tabs; the harmless `ConstantInputWarning` from `spearmanr` appears when all random paths of a scan have the same Dice.
- **Online docs:** the prostate findings Claude doc (`claude.ai/artifact/T88DEhczAo371zKcdZny7h`) became read-only to Claude ("forbidden, role"); the local Markdown findings file is complete. The Phase 2 report Claude doc is `claude.ai/artifact/F7ja4DmkgfNfYz7yFyPEWb` (it has an open comment asking whether to commit to AMOS in Phase 3); its PDF export is in `docs/`.
