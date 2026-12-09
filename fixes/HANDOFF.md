# PheroSAM-3D: complete handoff of the redesign work (branch `fixes`)

*Update 10 December 2026: fx4 and fx6 have run (FIXES_LOG F9, F10). The newest summary and the NIC-only plan are in `fixes/NIC_REPORT.md`.*

*Later on 10 December:*
- *fx7 (N5, precision model) ran on CPU. V1 passed its rule formally, but a post-hoc check undid the gain, so p̂ stays V0 (F11, F12).*
- *The NIC-only GPU notebooks are built, with no DP or DV anywhere. They are **not run yet**. Rules are in F13 and F14.*
  - *fx8: N1 + N4;*
  - *fx8b: N2 + N3 + V0 vs V1;*
  - *fx9: N6.*
- *Builder: `fixes/code/build_nic_notebooks.py`. How to run them: `fixes/README.md`.*

*Written 9 December 2026. It covers everything done after the course paper's final test (E1): the review, the redesign, the six "fx" notebooks, their rules and results, the paper edits, and what comes next. Every number below comes from a file in this repository; the source is named next to it. Nothing here is an estimate unless it says so.*

---

## Contents

0. How to use this file
1. The project in short (before this work)
2. Why a redesign was needed
3. Where everything is (branches, folders, files)
4. The rules we never break
5. The new idea in full detail
   - 5.1 Candidates (C2+ and C3)
   - 5.2 The new score (surrogate 3D Dice, label-free)
   - 5.3 The precision model and its features
   - 5.4 The volume guess Ĝ
   - 5.5 Shape prior and trust region
   - 5.6 The exact inner solver (DV) and exhaustive-extent DV
   - 5.7 The ACO-DP hybrid (the colony)
   - 5.8 The prompt colony (MedSAM2 prompt search)
   - 5.9 Baselines
   - 5.10 Measures and statistics
6. The experiments, one by one (fx1 to fx6)
7. Results so far, in one place
8. Where we stand: on track or not
9. What to do next (decision tree)
10. Changes to the course paper (branch `phase-2`)
11. How to run, rebuild and test
12. Known issues and traps
13. Commit history of this work
14. Glossary

---

## 0. How to use this file

- **New to the project?** Read sections 1, 2, 5 and 8.
- **Running a notebook?** Read sections 4, 6 and 11.
- **Writing the paper?** Read sections 7, 8 and 10, and take numbers only from `fixes/FIXES_LOG.md` (branch `fixes`) or `docs/paper/numbers.md` (branch `phase-2`).
- **The dated log** of every rule and result is `fixes/FIXES_LOG.md`, entries F1 to F7. This handoff summarises it and adds the "why"; if they disagree, the log wins.

---

## 1. The project in short (before this work)

1. **MedSAM** (frozen, never retrained) outlines an organ on one 2D slice well, but only when it is given a box around the organ.
2. In an automatic system, the boxes come from a **proposer** (nnU-Net, trained on one hospital). At new hospitals the proposer gets worse, and so do its boxes.
3. **PheroSAM-3D** makes many candidate boxes and outlines per slice, and a search picks one outline per slice (or "no organ") for the whole 3D scan:
   - an **ant colony**: MAX–MIN Ant System (MMAS), seeded with the DP answer, plus ACO_R "nudging" that shifts boxes by up to ±15 %;
   - or exact **dynamic programming** (DP / Viterbi).
4. The search maximises a label-free **judge** ("old score"): MedSAM confidence + smoothness between neighbouring slices + agreement with the proposer.
5. Data: prostate MRI.
   - **Training:** RUNMC only (30 scans).
   - **Development:** 12 scans (BMC 12/14/21/28, BIDMC 05/06/09/12, HK 42/43/46/49).
   - **Held-out test:** 74 scans.
   - **Prostate158:** 158 exams that MedSAM never saw.

**Official final test E1** (run once; `docs/V11_LOG.md` entry 47 on `phase-2`):

| | Held-out (74) | Prostate158 (158) |
|---|---|---|
| Perfect choice among our candidates | 0.903 | 0.912 |
| DP (old judge) | 0.700 | **0.784** |
| Ours (MMAS + DP seed + ACO_R) | 0.713 | 0.759 |
| MedSAM2 (one nnU-Net box, tracked) | **0.719** | 0.725 |
| nnU-Net alone | 0.618 | 0.607 |
| MedSAM + nnU-Net box per slice | 0.555 | 0.548 |

- **Gate 3 passed:** ours − (MedSAM + nnU-Net box) = +0.158 on held-out and +0.212 on Prostate158.
- **But** ours ties MedSAM2, and on Prostate158 it **loses to DP** (−0.024, Holm p = 0.005).
- **Over-optimisation:** on Prostate158 the 7 optimisers' ranking by judge score is the exact reverse of their ranking by Dice.

**Earlier surrogate-Dice work (v1.2, v1.3, branch `phase-2`, folder `prostate/v1.1/Ahmed_notebooks/`):**
- **Idea:** replace the judge by an estimate of the real 3D Dice, F = 2 Σ p̂_t |M_t| / (Σ |M_t| + Ĝ).
  - p̂ is the predicted precision of each outline.
  - Ĝ is the predicted true volume.
- **With the true precision** (labels, a ceiling test, Phase 2 setup, 28 scans): colony 0.851 > Dinkelbach 0.834 > perfect per-slice choice 0.831.
- **With a learned precision**, both versions failed:
  - the precision model's AUC stayed at about 0.72, no better than MedSAM's own stability;
  - it collapsed at BIDMC, where the U-Net fails.

---

## 2. Why a redesign was needed

Full text: `docs/SPRINGER_REDESIGN_REVIEW.md` (on `fixes`). The main points:

1. **The colony had no structural job.** One choice per slice, with per-slice and neighbour-pair terms, is a textbook Viterbi problem that DP solves exactly in milliseconds. A metaheuristic can at best tie DP there, and it can only "win" by exploiting the score's errors.
2. **The score was the bottleneck, not the search.**
   - The right outline is among the candidates on 93–94 % of slices; the perfect choice gives 0.90–0.91 Dice.
   - We reached 0.71–0.76. We lose 0.15–0.19 Dice by choosing badly, about twice what we lose from missing candidates.
3. **The old judge is biased toward "more slices".**
   - A fake slice past the gland's end gets MedSAM confidence ≈ 0.79, while "no organ" gets ≈ 0.38.
   - The perfect path scored below DP's path on 74 of 74 scans.
   - A stronger optimiser is therefore a worse segmenter (Goodhart's law).
4. **One proposer is a single point of failure.** nnU-Net sets the search window, the "no organ" confidence, the Agree term and MedSAM2's starting box. Where nnU-Net fails, everything fails together.
5. **The test data is no longer clean** for a new method.
   - MedSAM was trained on all six public prostate sources.
   - We have looked at the Prostate158 results in detail.
   - v1.3 trained on 10 held-out scans.
   - So a journal paper needs a **fresh test set**, used once.
6. **Baselines would be called weak:**
   - nnU-Net was 2D with 100 epochs;
   - MedSAM2 got one box;
   - CMA-ES, beam search and a 3D foundation model were missing;
   - the optimisers were not tuned equally.

**The plan from the review:**
1. **Fix the score first**, with a gate written before any colony run.
2. **Give the colony a problem DP cannot solve:** extents, MedSAM2 prompts, global shape terms. Use DP inside the colony.
3. **Make the evaluation strong:** more seeds, more baselines, equal tuning, HD95, a fresh test set.

**Goal after the course** (memory note `springer-journal-goal`): a Springer journal paper where the nature-inspired method beats DP, MedSAM and MedSAM2.

---

## 3. Where everything is

### Repository and branches

GitHub: `Ahmed-Mohsen-2005/PheroSAM-NIC-project`.

| Branch | What | Local folder |
|---|---|---|
| `fixes` | **This work.** The review, the fx notebooks and their builders, the fixes log, and the runs. It holds only the NIC proposal plus the fixes; the old project files live on `phase-2`. | `Project/PheroSAM-NIC-project` |
| `phase-2` | The whole project up to E1, the course paper (`docs/paper/`), `docs/V11_LOG.md`, and all v1.1 notebooks that the fx builders copy from. | `Project/PheroSAM-phase2-paper` (a git worktree) |
| `main` | Only a README and a DVC pointer. | – |
| `phase-1-proposal`, `failed-experiments` | Older, not used here. | – |

### Files on `fixes`

| Path | What |
|---|---|
| `docs/SPRINGER_REDESIGN_REVIEW.md` | The review and redesign plan (section 2 above). Its checklist (section 8) is ticked with notes. |
| `docs/NIC proposal.pdf` | The original course proposal. |
| `fixes/FIXES_LOG.md` | **The dated log.** F1 to F7: rules before each run, results after. |
| `fixes/README.md` | How to run each notebook: machine, inputs, time, output folders. |
| `fixes/HANDOFF.md` | This file. |
| `fixes/code/build_fx_notebooks.py` | Builds fx1 and fx2. Copies cells 1–19 of the C6 notebook from `phase-2` (via `git show`) and adds the new cells. |
| `fixes/code/build_fx_v2_notebooks.py` | Builds fx4, fx5, fx2b and fx6. Reads fx1's notebook file (never changes it) and B1 from `phase-2`. |
| `fixes/notebooks/fx1_main_dev.ipynb` | fx1: new score + ACO-DP hybrid + all baselines (40 cells). |
| `fixes/notebooks/fx2_nnunet_plateau.ipynb` | fx2: has nnU-Net stopped improving at 100 epochs? (CPU) |
| `fixes/notebooks/fx3_formula_check_dev.ipynb` | fx3: true-precision check in the v1.1 pipeline (a copy of `v11_formula_check_dev.ipynb` from `phase-2`). |
| `fixes/notebooks/fx4_main_v2.ipynb` | fx4: the improved main experiment (42 cells). |
| `fixes/notebooks/fx5_prompt_search.ipynb` | fx5: ant colony over MedSAM2 prompts (34 cells). |
| `fixes/notebooks/fx2b_domain_gap.ipynb` | fx2b: nnU-Net at RUNMC vs at new hospitals (CPU, 2 cells). |
| `fixes/notebooks/fx6_nnunet_strong.ipynb` | fx6: a stronger nnU-Net (DA5 augmentation or 3D) (7 cells). |
| `new_paper/notebooks/fx1_main_runned.ipynb` | fx1 run with outputs (Kaggle, 167 min). |
| `new_paper/notebooks/fx2-nnunet_runned.ipynb` | fx2 run. |
| `new_paper/notebooks/fx2b-domain-gap-runned.ipynb` | fx2b run. |
| `new_paper/notebooks/fx3_formula_runned.ipynb` | fx3 run. |
| `new_paper/outputs/fx3_outputs/` | fx3 text outputs: summary, methods, comparisons, per-run, per-scan reference. |
| `new_paper/notebooks/fx5_prompt_search_runned.ipynb` | fx5 run (38.5 min). |

**Not in the repo yet:** the output folders of fx1, fx2b and fx5 (`fx1_main/`, `fx2b_domain_gap/`, `fx5_prompts/`). They hold per-scan CSVs and the score model `fx_score_model.joblib`. They live in the Kaggle notebooks' outputs.

### Kaggle inputs

- **`v1-1-taskb1`** (owner `omarhazemahmed`): the finished B1 notebook. It has the nnU-Net out-of-fold maps for RUNMC, the 5-fold predictions for the 12 development scans, `oof_dice.csv` and `dev_proposer.csv`.
- **`nic-ph2-step1`** (owner `omarhazemahmed`): Phase 2 Step 1. It has the MedSAM embeddings and priors from 24 RUNMC scans.
- **`pherosam-3d-fixes-notebook-1`** (owner `ahmedmohsen2005`): the finished fx1. fx5 loads `fx1_main/fx_score_model.joblib` from it.

---

## 4. The rules we never break

1. **Decisions use only RUNMC and the 12 development scans.**
   - The 74 held-out scans and Prostate158 are never read, converted or predicted in any fx notebook.
   - E1 is done, so nothing is re-run on them to choose settings.
2. **Every rule is written before its run**, with a date, in `fixes/FIXES_LOG.md`. A result is never used to change the rule that judges it.
3. **Same conditions for every optimiser:**
   - same candidates;
   - same score;
   - at most 600 evaluations of F per run (fx1/fx4), or 20 MedSAM2 runs per scan (fx5);
   - 5 seeds (0–4) for every stochastic method.
4. **The effect-size gate** (fx4, fx5), for "A beats B", needs all three:
   - mean Dice difference ≥ +0.01;
   - paired bootstrap 95 % CI above 0;
   - better on ≥ 8 of 12 scans.
5. **If the score gate fails**, every later number in that notebook is **exploratory** and claims nothing.
6. **Every fx result is a development result.** The journal paper's test must be a fresh dataset, used once (not chosen yet).

---

## 5. The new idea in full detail

### Overview

```
3D MRI scan
 ├─ nnU-Net (proposer)       → search window, boxes
 ├─ MedSAM (frozen)          → outlines per slice from many boxes (C2+ / C3 candidates)
 └─ MedSAM2 (frozen)         → propagated outlines from 3 key slices (25/50/75 %),
                               + per-slice presence score (object_score_logits)
          │
          ▼
 Label-free features of every outline (NO nnU-Net probability)
          │
          ▼
 Bagged precision model p̂ (5 HGB models, trained on RUNMC only)
 Volume guess Ĝ (MedSAM2 presence × outline areas, scaled on RUNMC)
          │
          ▼
 New score F = D̂ + 0.1·Smooth − w_shape·Shape − λ_tr·TrustRegion
          │
          ▼
 Search: DV (exact, linearised) / exhaustive-extent DV / ACO-DP hybrid / baselines
          │
          ▼
 Final 3D mask
```

### 5.1 Candidates

- **C2+** (from C6/E1, unchanged): per slice, MedSAM outlines from the nnU-Net box and from widened or shifted boxes, plus "no organ". The old judge always uses exactly C2+, so old-judge results reproduce E1/C6.
- **MedSAM2 outlines** are added to the new score's options (fx1).
- **C3** (fx4, new): C2+ plus:
  - the outlines and boxes of the 25 % and 75 % MedSAM2 runs;
  - the **RUNMC location boxes** (the typical RUNMC prostate box) on every slice in the window.

  Why: fx3 showed the candidates limit some scans. On BIDMC Case12 even the perfect choice reaches only 0.536.
- **Candidate-set limit** (fx4, labels, reference only): the best 3D Dice any selection of the candidates can reach. It is found with true precision + Dinkelbach. It is the real ceiling of the selection, slightly above the per-slice perfect choice (fx3: 0.891 vs 0.885).

### 5.2 The new score (label-free)

```
F = D̂ + w_s · Smooth − w_shape · Shape − λ_tr · TrustRegion

D̂ = 2 · Σ_t p̂_t · |M_t|  /  (Σ_t |M_t| + Ĝ)        surrogate 3D Dice
```

- **M_t** is the outline chosen on slice t (empty if "no organ"); |M_t| is its area.
- **p̂_t** is the predicted precision of that outline: the share of its pixels that are truly prostate.
- **Ĝ** is the predicted true prostate volume (in pixels).
- **Why this works where the old judge failed:** a fake slice past the gland has p̂ ≈ 0. Adding it raises the denominator but not the numerator, so F goes **down**. A slice is worth adding only if p̂ > D̂/2.
- **Smooth** is the mean IoU between neighbouring chosen outlines; a step to or from "no organ" counts as a constant `KAPPA_EMPTY`. Its weight w_s = 0.1 is fixed.
- **Shape** and **TrustRegion** are in 5.5.
- **Code:** class `NewScore` in fx1 cell 27 (`fixes/code/build_fx_notebooks.py`, "## 12 · Part B"). `attach(P)` makes every optimiser maximise F.

### 5.3 The precision model and its features

- **Model:** `BagModel`, 5 `HistGradientBoostingRegressor` models, each trained on a bootstrap sample of **scans**.
  - Settings: `max_iter=200`, `learning_rate=0.05`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=1.0`.
  - Output: mean and standard deviation.
  - **Pessimism:** p̂ = clip(mean − κ·sd, 0, 1).
- **Training data ("the bank"):** every candidate outline of 30 RUNMC scans plus 30 **weakened** RUNMC copies.
  - A weakened copy is a RUNMC scan whose out-of-fold nnU-Net map is deliberately degraded by `weaken()` (fx1 cell 5; copy i uses seed 1000 + i), so the model sees proposer failure during training. The steps:
    1. erode the map in-plane by a random size;
    2. lower its confidence: random scale × map^(random gamma);
    3. cut a random number of slices off both ends of the gland.
  - Target: the true precision of each outline. Labels are used only for training and checks.
  - fx1 bank: 10,685 outlines from 72 scans (30 RUNMC, 30 weakened, 12 development). The 12 development scans are **not** used for training.
- **Features** (`FX_FEATS`). None uses an nnU-Net probability, which was the main failure of v1.2/v1.3:

  | Feature | Meaning |
  |---|---|
  | `stab` | MedSAM stability score of the outline |
  | `iou_pred` | MedSAM's predicted IoU |
  | `pieces` | number of connected pieces |
  | `fill` | how much of its own box the outline fills |
  | `area_ref` | area vs the scan's typical MedSAM2 area |
  | `area_m2` | area vs MedSAM2's outline on the same slice |
  | `m2_iou_fair` | IoU with the fair (50 %) MedSAM2 outline |
  | `m2_iou_mean` | mean IoU with the 3 MedSAM2 runs |
  | `m2_pres` | MedSAM2 presence score on this slice (sigmoid of `object_score_logits`, max over both directions) |
  | `m2_on` | share of MedSAM2 runs that draw something on this slice |
  | `nb_iou` | best IoU with a candidate on a neighbouring slice |
  | `stab_rank` | stability rank inside the slice |
  | `pos_c` | position relative to the MedSAM2 consensus extent |
  | `out_c` | distance outside the consensus extent |

- **MedSAM2 outlines as candidates:** their stability and predicted-IoU features are both set to MedSAM2's per-slice stability. Stability here is the share of logits > 1 among logits > −1, max over both directions.
- **Result (fx1, development scans, "good" = precision > 0.5):**
  - AUC 0.841 overall, against 0.720 for MedSAM stability alone;
  - per hospital: BIDMC 0.810, BMC 0.871, HK 0.940.
  - This is the first precision model that clearly beats MedSAM's own confidence; v1.2 and v1.3 were stuck at about 0.72.

### 5.4 The volume guess Ĝ

- **g_raw** = Σ_t presence_t × (median area of the slice's 3 most stable outlines).
- **Ĝ** = s × g_raw, where s = median of (true volume / g_raw) over the training scans. In fx1, s = 1.041.
- It no longer uses the U-Net. In v1.3, a too-small Ĝ made the score stop too early on whole scans.

### 5.5 Shape prior and trust region

- **Shape** (0 to 1) = ½ · min(PCA reconstruction error / (3 × typical RUNMC error), 1) + ½ · min(max(0, |z_length| − 1)², 1).
  - The PCA has 3 components and is fitted on the area profiles of the RUNMC ground-truth masks (20 points along z).
  - z_length is the gland length in standard deviations of the RUNMC length prior.
- **TrustRegion** = (distance of the first chosen slice from the consensus start + the same for the end, each minus 1 slice of free play) / consensus length.
  - The consensus extent is the slices where the mean MedSAM2 presence is > 0.5 (nnU-Net's extent if MedSAM2 has nothing).
- **Settings:**
  - grids: κ ∈ {0, 0.5, 1}, w_shape ∈ {0, 0.05, 0.1}, λ_tr ∈ {0, 0.05, 0.1}, i.e. 27 settings;
  - fx1 chose them on the weakened RUNMC copies with out-of-fold models;
  - fx4 chooses them leave-one-hospital-out (section 6, fx4).
- **fx1 chose κ = 0, w_shape = 0, λ_tr = 0**, because all 27 settings were within 0.003 Dice, so the simplicity tie rule applied. So far, **shape, trust region and pessimism are switched off** in every result.

### 5.6 The exact inner solver: DV, and exhaustive-extent DV

- **DV** (Dinkelbach-linearised Viterbi, `dv_idx`):
  - **States per slice:** "before the gland", "outline j", "after the gland". This forces one contiguous gland.
  - **Linearisation:** with λ = the current D̂ and D_k = the current denominator, maximise Σ_t (2p̂_t − λ)|M_t| / D_k + Smooth + TrustRegion exactly by Viterbi. Then update λ and D_k from the new path and repeat until the path repeats (at most 20 steps).
  - It ignores Shape. It is exact for the linearised problem; with Smooth it is not a proof of the global optimum of F.
  - With a fixed extent (first, last slice) it is the hybrid's inner solver.
  - DV calls are not counted as F evaluations. The same rule holds for the DP seed of the old colony.
- **Exhaustive-extent DV** (`ee_dv`): runs DV for every possible extent, nearest to the consensus first, at most 600 extents, and keeps the path with the best F. Because a scan has at most about 600 extents, this tries every extent the ants could choose. That is why the colony cannot beat it on this problem.

### 5.7 The ACO-DP hybrid (the colony, "ours" in fx1/fx4)

- **Matheuristic:** the ants choose the **global** variable DP cannot see as a whole (the gland's start and end slice), and DV solves the per-slice choice **exactly** inside that extent.
- **Pheromone** on start slices and on end slices.
  - Heuristic: closeness to the consensus start/end, with scale max(2, 15 % of the consensus length).
  - MMAS limits on the pheromone. The iteration-best ant deposits first, then the best-so-far.
- **Seeds:** the DV path's extent and MedSAM2's extent. Elitism keeps the best, so the colony's F is never below theirs.
- **ACO_R nudging** (`refine=True`): continuous box offsets (up to ±15 %) for the chosen outlines. MedSAM is re-run on nudged boxes.
- **Settings:** frozen from Phase 2 Step 5 (20 ants × 30 rounds; RHO, BETA etc.).
  - fx4 adds **equal tuning:** 6 configurations per stochastic optimiser, the first being the Phase 2 default.
  - Each configuration runs once (seed 0, no nudging) on 10 weakened RUNMC scans with the out-of-fold model.
  - The highest mean **F** wins; a configuration must beat the default by more than 0.0001.
- **Code:** `hybrid()` in fx1 cell 33.

### 5.8 The prompt colony (fx5)

- **Why:** choosing MedSAM2's prompts has no exact solver. Prompts interact through propagation, and every try costs a full MedSAM2 run (a black box).
- **Search space per scan:**
  - 5 key slices (15 / 30 / 50 / 70 / 85 % of nnU-Net's prostate) × 2 boxes (nnU-Net's box; the box of MedSAM's most stable candidate on that slice), i.e. up to 10 prompts;
  - a solution is a set of 1–3 prompts on different slices.
- **Judge:** fx1's saved score model, used unchanged.
  - F of a set = the new score of that set's MedSAM2 outlines inside the window.
  - The answer is that set's MedSAM2 mask.
- **Budget:** 20 MedSAM2 runs per method and scan. A cached set still costs one run, so every method pays for each set it asks for.
- **Methods:**
  - **prompt colony:** pheromone on each prompt and on the set size; 4 ants × 5 rounds; the first try is the fair B3 prompt; the iteration-best ant deposits for the first 2 rounds, then the best-so-far; ρ = 0.2; limits [0.1, 5];
  - random search;
  - greedy forward selection;
  - (1+1)-EA (add / remove / swap one prompt).
- **Code:** `make_prompts`, `PromptProblem`, `prompt_colony` etc. in `build_fx_v2_notebooks.py`.

### 5.9 Baselines

| Baseline | Where |
|---|---|
| DP with the old judge (E1), and the old colony (E1 "ours") | fx1, fx4 |
| DV and exhaustive-extent DV with the new score | fx1, fx4 |
| Beam search, width 600 (linearised score, final beams rated by F) | fx4 |
| Per-slice MMAS (+ nudging), GA, SA, PSO, random search (+ nudging) | fx1; in fx4, GA/SA/PSO start from the DV path |
| CMA-ES over extent + one shared nudge (population 12, σ0 = 0.15) | fx1, fx4 |
| MedSAM2 fair (B3: nnU-Net box on the middle slice) | all |
| MedSAM2 fair cut to the window; MedSAM2 3-key-slice vote; MedSAM2 with 3 prompts at once | fx1, fx4, fx5 |
| nnU-Net alone; MedSAM + nnU-Net box per slice | all |
| Stronger nnU-Net (DA5 augmentation, 3d_fullres) | fx6 |
| Perfect per-slice choice; candidate-set limit; best tried prompt set (labels, limits only) | fx1, fx4, fx5 |
| **Missing:** a 3D foundation model (SAM-Med3D / SegVol) | not done |

### 5.10 Measures and statistics

- **Measures:**
  - mean 3D Dice;
  - Dice per hospital;
  - false slices (drawn where there is no prostate) and missed slices;
  - Goodhart curves (true Dice vs evaluations) and the over-optimisation drop (best Dice seen − final Dice);
  - fx4 adds HD95 (mm), Dice per gland third, scans below 0.5, MedSAM calls and seconds.
- **Statistics:**
  - paired bootstrap 95 % CI of the per-scan difference;
  - Wilcoxon signed-rank test with Holm correction over all comparisons;
  - scans better / worse.
- **Stochastic methods:** each scan's value is the mean over 5 seeds.

---

## 6. The experiments, one by one

The order they were planned in: fx1, fx2, fx3 (first round, rules F1), then fx4, fx5, fx2b, fx6 (second round, rules F3, changed by F5).

### fx1 · new score + ACO-DP hybrid + all baselines (rules F1, results F4)

- **Question:** does the new score fix the over-optimisation, and does the ACO-DP hybrid beat exhaustive-extent DV and MedSAM2?
- **Run:** Kaggle `pherosam-3d-fixes-notebook-1`, 167 min on GPU, no errors. All 72 scans had MedSAM2's presence score. Saved as `new_paper/notebooks/fx1_main_runned.ipynb`.
- **Rule 1 (settings):** chosen on weakened RUNMC; all 27 settings within 0.003. Chosen: **κ = 0, w_shape = 0, λ_tr = 0**.
- **Rule 2 (score gate): NOT PASSED**, so Part C is exploratory:

  | Check | Result | Verdict |
  |---|---|---|
  | 1. F_new(perfect choice) > F_new(old DP path) on ≥ 60 % of scans | 50 % (6 of 12) | FAIL |
  | 2. BIDMC Spearman (F vs Dice over 200 perturbed paths), new > old | 0.490 vs −0.301 | PASS |
  | 3. Dice of DV (new) ≥ old DP | 0.785 vs 0.730 | PASS |

- **Part C results** (mean 3D Dice, 12 scans):

  | Method | Dice | BIDMC / BMC / HK | False / missed slices |
  |---|---|---|---|
  | perfect per-slice choice | 0.900 | 0.836 / 0.938 / 0.924 | – |
  | DV, new score (= exhaustive-extent DV = hybrid without nudging) | 0.785 | 0.659 / 0.817 / 0.878 | 3.7 / 1.7 |
  | per-slice MMAS (+ nudging), new | 0.784 | | |
  | **hybrid ACO-DP (ours), new** | **0.782** | 0.658 / 0.810 / 0.878 | 3.9 / 1.6 |
  | CMA-ES, new | 0.766 | | |
  | old colony (E1), old judge | 0.742 | 0.552 / 0.798 / 0.875 | 5.3 / 1.5 |
  | DP, old judge | 0.730 | 0.514 / 0.800 / 0.876 | 5.3 / 1.3 |
  | SA / GA / PSO / random, new | 0.720 / 0.709 / 0.677 / 0.649 | | 8–9 false |
  | MedSAM2: 3-key-slice vote / cut / fair | 0.714 / 0.682 / 0.666 | fair: 0.394 / 0.780 / 0.824 | |
  | nnU-Net / MedSAM + nnU-Net box | 0.600 / 0.542 | | |

- **Ours − other methods:**

  | Ours − … | Gain | 95 % CI |
  |---|---|---|
  | exhaustive-extent DV | −0.003 | [−0.006, −0.001] |
  | MedSAM2 fair | +0.116 | [+0.019, +0.237]; Holm p 0.145 |
  | MedSAM2 vote | +0.068 | |
  | DP, old judge | +0.052 | |

- **Rule 3 (final gate): NOT PASSED**, because of exhaustive-extent DV. This was predicted in F2.
- **Over-optimisation drop:** DV 0.000, hybrid 0.006, old colony 0.010, GA 0.032.
- **Reading:**
  - The new score lifts exact search by +0.055 (+0.145 at BIDMC) and closes about a third of the gap to the true-precision limit (0.891).
  - It is still wrong on half the scans. The clearest case is BMC Case28: DV new 0.782 vs DP old 0.859.
  - The colony only ties.

### fx2 · nnU-Net plateau (rules F1, results F2)

- **Rule:** "plateau" if, in every fold, the mean pseudo Dice of epochs 81–100 is < 0.01 above that of epochs 61–80.
- **Result: PLATEAU.**
  - The largest gain is +0.0013.
  - Pseudo Dice is 0.92–0.93.
  - Validation loss rose slightly in 4 of 5 folds (mild overfitting).
  - Training cost about 24 GPU h, so 1000 epochs would cost about 240 h.
- **Wording:** nnU-Net's failure at new hospitals is domain shift, not under-training.

### fx3 · true-precision check in the v1.1 pipeline (rules in its own cell 10, results F2)

- **Checks:** the exactness gap is 0, and C6 reproduces exactly (DP 0.729, ours 0.741).
- **Results** (12 scans, true precision):

  | Method | Dice |
  |---|---|
  | ours | 0.892 |
  | Dinkelbach | 0.891 |
  | MMAS without nudging | 0.891 |
  | perfect per-slice choice | 0.885 |
  | SA / GA / random | 0.817 / 0.798 / 0.697 (7–9 false slices) |
  | MedSAM2 fair | 0.666 |

- **Primary result:** ours − Dinkelbach = +0.0009, CI [+0.00003, +0.0027]. This passes **formally**, but in practice it is a tie. The gain comes from nudging on one scan (BIDMC Case12, +0.010).
- **Lesson:** with a correct score, the existing candidates reach 0.89. **The score is the bottleneck.**

### fx4 · the improved main experiment (rules F3 + F5): **done, results in FIXES_LOG F9 and `NIC_REPORT.md`**

fx1 plus:
1. **C3 candidates** for the new score (5.1).
2. **Candidate-set limit** for C2+ and C3.
3. **Fair starts:** GA and SA start from the DV path; PSO puts one particle on it.
4. **Beam search**, width 600.
5. **Equal tuning** of every stochastic optimiser (5.7).
6. **More measures:** HD95, gland thirds, failures, calls, seconds.
7. **(F5) Score settings chosen leave-one-hospital-out (LOHO):** for each hospital, κ, w_shape and λ_tr are chosen on the other two hospitals by the best mean Dice of exhaustive-extent DV on C3 (tie rule: within 0.005 → simplest), then applied to that hospital. The precision model and Ĝ still come from RUNMC only. fx1's RUNMC choice is kept as a reference row.
8. **(F5) Score diagnostic** (labels, reference only). Per scan, DV is re-solved with:
   - (true precision, Ĝ);
   - (p̂, true volume);
   - (true precision, true volume).

   Ĝ / true volume is also reported. This shows **which guess (precision or volume) makes the score wrong.** Saved as `score_diagnostic.csv`.
9. **(F5) Primary and secondary claims swapped:**
   - **Primary gate:** exhaustive-extent DV with the new score (C3, LOHO settings) against MedSAM2 fair, the MedSAM2 3-key-slice vote, and old-judge DP. Each needs ≥ +0.01, CI > 0 and ≥ 8/12 better.
   - **Secondary gate:** hybrid colony vs exhaustive-extent DV, same thresholds. Expected to fail.

- **Inputs:** `v1-1-taskb1`, `nic-ph2-step1`.
- **Estimate (not measured):** 5–8 h.
- **Send back:** the notebook and `fx4_main/`.

### fx5 · MedSAM2 prompt search (rules F3 + F5, results F7)

- **(F5 fix before running):** MedSAM2 outlines had entered the score with stability = 0. Now they carry MedSAM2's per-slice stability, as in fx1.
- **Run:** Kaggle `pherosam-3d-fixes-notebook-5`, 38.5 min, no errors. Uses fx1's score model (Ĝ scale 1.041). About 86 MedSAM2 runs per scan, shared through the cache. Saved as `new_paper/notebooks/fx5_prompt_search_runned.ipynb`.
- **Results:**

  | Method | Dice | BIDMC | BMC | HK |
  |---|---|---|---|---|
  | best tried set by true Dice (limit) | 0.781 | 0.649 | 0.824 | 0.869 |
  | **prompt colony** | **0.759** | 0.612 | 0.808 | 0.855 |
  | (1+1)-EA | 0.758 | 0.608 | 0.810 | 0.856 |
  | greedy | 0.757 | 0.604 | 0.810 | 0.858 |
  | random search | 0.757 | 0.607 | 0.809 | 0.855 |
  | MedSAM2 3-key-slice vote | 0.714 | 0.530 | 0.786 | 0.826 |
  | MedSAM2 fair cut to window | 0.682 | 0.394 | 0.802 | 0.851 |
  | MedSAM2 fair (B3) | 0.666 | 0.394 | 0.780 | 0.824 |
  | nnU-Net alone | 0.600 | 0.346 | 0.655 | 0.798 |

- **"MedSAM2, 3 prompts at once (30/50/70 %)"** shows 0.781, but over **11 scans only**. Paired over those 11: colony − it = +0.047 [−0.006, +0.124].
- **Rule 1** (vs MedSAM2 fair): +0.093 [+0.008, +0.239], 9/12 better → **PASSED**.
- **Rule 2** (vs random search, the colony claim): +0.001 [−0.002, +0.007], 5/12 → **NOT PASSED**.
- **Reading:**
  - The four searches lie within 0.002 of each other. The space is too small, so the search method doesn't matter.
  - The colony is below the best tried set on all 12 scans (−0.022), so the score sets the limit.
  - BIDMC Case09 failed (0.002): a single prompt at the 15 % slice missed the gland.

### fx2b · nnU-Net domain gap (rules F3; results FIXES_LOG F8)

- **Run:** saved as `new_paper/notebooks/fx2b-domain-gap-runned.ipynb`. CPU, reads B1's tables, trains nothing.

  | Where | Scans | Mean Dice | Median | Min | Below 0.5 |
  |---|---|---|---|---|---|
  | RUNMC, out-of-fold, single fold | 30 | 0.916 | 0.926 | 0.822 | 0 |
  | BIDMC, 5-fold ensemble | 4 | 0.346 | 0.325 | 0.000 | 2 |
  | BMC, 5-fold ensemble | 4 | 0.655 | 0.669 | 0.458 | 1 |
  | HK, 5-fold ensemble | 4 | 0.798 | 0.823 | 0.664 | 0 |
  | 12 development, 5-fold ensemble | 12 | 0.600 | 0.699 | 0.000 | 3 |
  | 12 development, single fold (mean of 5) | 12 | 0.595 | 0.671 | 0.024 | 3 |

- **Domain gap:** 0.916 → 0.595 (a drop of 0.321).
- **Worst scans:**
  - BIDMC Case09: ensemble 0.008, 22 missed slices.
  - BIDMC Case12: ensemble 0.000, 22 missed slices, **window cover 0.000**. nnU-Net's window holds none of the prostate, so no selection over its window can succeed.
- **To do:** log this as a FIXES_LOG entry. It was pushed by a teammate without an entry.

### fx6 · a stronger nnU-Net (rules F3, crash and fix F6): **done (2d_DA5 0.674, rule passed), FIXES_LOG F10**

- **Setup:**
  - one model on all 30 RUNMC scans, 100 epochs, fold "all";
  - `VARIANT` = `2d_DA5` (heavy augmentation, run first), `3d_fullres` or `3d_fullres_DA5`, one per session;
  - predicts the 12 development scans only.
- **Rule:** "stronger proposer" if its mean development Dice ≥ B1's single-fold mean + 0.05 (0.595 + 0.05 = 0.645). If it passes, using it in a later pipeline run is a new, logged decision.
- **First run crashed** with `KeyError: 'args'`: the custom `nnUNetTrainerDA5_100epochs.__init__` took `*args, **kwargs`, which nnU-Net 2.8.1 cannot record. Fixed (entry F6) by listing the named arguments `plans, configuration, fold, dataset_json, device`. The fix was tested locally against a copy of nnU-Net's argument-saving loop, not by a real training run.
- **Estimate (not measured):** 5–9 h.
- **Send back:** the notebook and `fx6_<variant>/`.

---

## 7. Results so far, in one place

All on the 12 development scans; exploratory, because fx1's score gate failed.

| Result | Number | Source |
|---|---|---|
| Old pipeline: DP, old judge | 0.730 | fx1 |
| New score + exact search (DV) | **0.785** | fx1 |
| New score + ACO-DP hybrid | 0.782 | fx1 |
| New score + prompt search (colony / random) | 0.759 / 0.757 | fx5 |
| MedSAM2 fair (B3) | 0.666 | fx1, fx5 |
| MedSAM2 3-key-slice vote | 0.714 | fx1, fx5 |
| nnU-Net alone | 0.600 | fx1, fx2b |
| True-precision limit (C2+, Dinkelbach) | 0.891 | fx3 |
| Perfect per-slice choice | 0.900 (fx1) / 0.885 (fx3) | fx1, fx3 (different candidate pools) |
| Precision model AUC vs MedSAM stability | 0.841 vs 0.720 | fx1 |
| nnU-Net: RUNMC → new hospitals | 0.916 → 0.595 | fx2b |
| nnU-Net at a plateau at 100 epochs | yes (gain ≤ 0.0013) | fx2 |

The colony against the best simple alternative:

| Problem | Colony | Alternative | Difference |
|---|---|---|---|
| Per-slice selection, true score (fx3) | 0.892 | Dinkelbach 0.891 | +0.001 (tie) |
| Per-slice selection, new score (fx1) | 0.782 | EE-DV 0.785 | −0.003 |
| MedSAM2 prompts (fx5) | 0.759 | random search 0.757 | +0.001 (tie) |

---

## 8. Where we stand: on track or not

- **The segmentation system: on track.** Every experiment points the same way: MedSAM + many candidates + the label-free surrogate-Dice score beats MedSAM2 by +0.09 to +0.12 and nnU-Net by about +0.16–0.19 on the development scans. The new precision model is the first to beat MedSAM's own confidence.
- **"The ant colony is what makes it better": not on track.** It has tied a simpler method three times (fx3, fx1, fx5). The reason is structural:
  - per-slice selection is solved (almost) exactly by DV / EE-DV;
  - the fx5 prompt space is small enough for random search.
- **The real limits are two:**
  1. **The score** is still wrong on half the scans (fx1 gate check 1). In fx5 it picks a set 0.022 below the best tried.
  2. **The proposer at new hospitals** (fx2b). At BIDMC nnU-Net reaches 0.346, and on Case12 its window misses the prostate entirely, so no search can recover it.
- **Caution:** 12 scans only; the score gate failed; no fresh test set yet.

---

## 9. What to do next

**Build nothing new until fx4 and fx6 finish.** Then decide with this tree and write the rules in one new FIXES_LOG entry **before** running anything.

1. **Log fx2b** in FIXES_LOG (numbers in section 6). No decision depends on it.
2. **When fx6 finishes:**
   - **If it passes** (dev Dice ≥ 0.645): plan a pipeline run with the stronger proposer. This is a new, logged decision.
   - **If it fails:** add a **fallback window**: when nnU-Net's window is empty or the score is very low, use the RUNMC location boxes or the MedSAM2 consensus. The rule must be written first.
3. **When fx4 finishes:**
   - **Primary gate:** does EE-DV with the new score beat MedSAM2 fair, the vote and old DP by ≥ +0.01, CI > 0, ≥ 8/12?
   - **Score diagnostic:**
     - if (true precision, Ĝ) closes most of the gap → improve **p̂**: harder training data (more aggressive weakening), more MedSAM2-based features, possibly per-hospital calibration;
     - if (p̂, true volume) closes most of it → improve **Ĝ**: e.g. from MedSAM2's propagated volume, or a regression on label-free scan features.
   - **LOHO settings:** if a hospital's chosen setting is not all zero, shape / trust region / pessimism finally show a value.
   - **Candidate-set limit, C2+ vs C3:** shows whether C3 helps BIDMC.
4. **The colony question.** Choose one, and log the choice:
   - **(a) A genuinely hard problem for the colony:** a larger prompt space (more key slices, ACO_R-nudged boxes, sets of up to 5 prompts, both propagation directions), same 20-run budget, where random search should struggle. Rule: colony − random search ≥ +0.01, CI > 0.
   - **(b) Non-decomposable score terms that DV cannot handle exactly**, such as a switched-on shape prior or a 3D connectivity / volume term, where the hybrid can beat EE-DV. Only worth it if fx4's LOHO choice shows these terms help.
   - **(c) Honest reframing:** the paper's contribution is the label-free surrogate-Dice score and the over-optimisation study ("a stronger optimiser is a worse segmenter, and here is a score that fixes it"). The colony is a fairly compared method, not the winner. This is a valid NIC contribution (review section 7).
5. **Before any journal claim:**
   - choose and check a **fresh test set** (e.g. a PI-CAI subset with gland labels, or QIN-Prostate-Repeatability), checked against MedSAM's and MedSAM2's training lists;
   - run it **once**;
   - optionally add a **3D foundation-model baseline** (SAM-Med3D / SegVol) and a second organ/modality (CT multi-organ).
6. **Rebuild the course paper PDF** (`docs/paper/main.pdf` on `phase-2`) where LaTeX is installed. `main.tex` was changed (section 10) but the PDF was not rebuilt.

---

## 10. Changes to the course paper (branch `phase-2`)

Commit `68863c2` "Paper: disclose v1.3 held-out use; update section 6.2 with final-pipeline check" (pushed). Files: `docs/paper/main.tex`, `docs/paper/numbers.md`.

- **Section 6.2** is retitled "With a correct fitness, the colony matches or beats the exact solver".
  - The final-pipeline (fx3) result was added: colony 0.892 vs Dinkelbach 0.891.
  - An "Earlier / Final" table sets the Phase 2 check (0.851 vs 0.834, 28 scans) beside the fx3 check (12 scans).
- **Disclosure in `sec:transfer`:** v1.3 trained its quality models on 10 held-out scans that had been scored in the v1.2 quick run. Those scans can no longer be part of a final test.
- The **abstract, contribution list, discussion, limitations and conclusion** were updated to match.
- **`numbers.md`:** a data note and a new section 10 with the fx3 numbers and their sources.
- **Not done:** `main.pdf` was not rebuilt (no LaTeX here). fx1/fx5 results are **not** in the course paper; they belong to the journal work.

---

## 11. How to run, rebuild and test

### Running on Kaggle

1. Upload the notebook: File → Import Notebook, from `fixes/notebooks/` on branch `fixes`.
2. Settings: GPU T4, Internet on. fx2 and fx2b need no GPU.
3. Add inputs: Add Input → Notebooks.

   | Notebook | Inputs |
   |---|---|
   | fx1, fx3, fx4 | `v1-1-taskb1`, `nic-ph2-step1` |
   | fx5 | the same two, plus the finished fx1 (or fx4) output; fx4's model is preferred when both are attached |
   | fx2, fx2b, fx6 | `v1-1-taskb1` |

4. For fx6 only: set `VARIANT` in the second code cell first.
5. Save Version → **Save & Run All**.
6. Send back the saved notebook with its output folder:
   - fx1: `fx1_main/`
   - fx2: `fx2_nnunet_plateau/`
   - fx2b: `fx2b_domain_gap/`
   - fx3: `v11_formula_check/`
   - fx4: `fx4_main/`
   - fx5: `fx5_prompts/`
   - fx6: `fx6_<variant>/`

### Measured run times

| Notebook | Time |
|---|---|
| fx1 | 167 min |
| fx5 | 38.5 min |
| fx2b | under 1 min |
| B1 nnU-Net fold (for fx6) | about 4.8 h |

fx4 and fx6 have not been timed.

### Rebuilding the notebooks (from the repo root, branch `fixes`)

```
python fixes/code/build_fx_notebooks.py       # fx1, fx2 (needs the phase-2 branch available to git show)
python fixes/code/build_fx_v2_notebooks.py    # fx4, fx5, fx2b, fx6 (reads fixes/notebooks/fx1_main_dev.ipynb)
```

- The builders copy cells from `phase-2` with `git show phase-2:<path>`, so `phase-2` must exist locally.
- `patch()` in the v2 builder asserts that each text replacement matches exactly once, so a change in the source notebook stops the build instead of producing a wrong notebook.
- fx3 is a plain copy of `prostate/v1.1/notebooks/v11_formula_check_dev.ipynb` from `phase-2`.

### Testing done before each hand-over

- **fx1, fx4, fx5:** run end to end on synthetic scans with stand-ins for the data, MedSAM and MedSAM2. The tests included a scan without MedSAM2 and a scan where the B3 rule fails. The test scripts were scratch files and are not in the repo.
- **fx2b:** run on fake B1 tables.
- **fx6:** parsed only. The `KeyError` fix was tested against a copy of nnU-Net 2.8.1's argument-saving loop.
- **Real-data runs:** fx1, fx2, fx2b, fx3, fx5 (all on Kaggle).

---

## 12. Known issues and traps

1. **fx5's "3 prompts at once" row** covers 11 scans, not 12. Its 0.781 is **not** comparable with the colony's 0.759; use the paired comparison (+0.047 for the colony, not significant). The missing scan is probably BIDMC Case09, but this has not been checked against `fx5_prompts/`.
2. **fx1's score gate failed**, so every fx1/fx5 number is exploratory, including "beats MedSAM2".
3. **The weakened RUNMC copies were too easy** to tune κ / w_shape / λ_tr: all 27 settings were within 0.003. That is why fx4 uses leave-one-hospital-out tuning.
4. **Holm-corrected p-values are mostly not significant** with 12 scans, even when the bootstrap CI is above 0. Report both.
5. **fx6's DA5 trainer** is a file written into nnU-Net's package folder at run time. It is untested by a real training run.
6. **The Hugging Face "set a HF_TOKEN" warning** in every notebook is harmless and is **not** a secret. No notebook in the repo contains a token or key (each run was checked before committing).
7. **Notebook outputs on Windows:** printing notebook text in a Windows console needs UTF-8 (`PYTHONUTF8=1`), otherwise Python crashes on characters like "−".
8. **Concurrent pushes:** a teammate pushes to `fixes` too (e.g. the fx6 fix and the fx2b run). Always `git fetch` and rebase before pushing, and check the next free FIXES_LOG entry number. The fx5 entry became F7 because F6 was taken.
9. **The course paper and the journal work are separate.** Do not put fx1/fx4/fx5 numbers into the course paper as if they were part of E1.

---

## 13. Commit history of this work

Branch `fixes`, oldest first:

| Commit | What |
|---|---|
| `a798552`, `c8b397f` | New paper: Phase 0 inventory, Phase 1 plan and decision rules, X0 notebook |
| `2d10e2d`, `aee1acf` | Cleared the fixes branch to the NIC proposal; `.gitignore` |
| `2c44ff3` | The review, FIXES_LOG F1, README, fx1/fx2/fx3 and their builder |
| `c5ce485`, `264e9fb` | fx3 and fx2 runs added |
| `e237ef7` | fx4, fx5, fx2b, fx6 and their builder; FIXES_LOG F2 (fx2/fx3 results) and F3 (new rules) |
| `3745781` | fx1 run added; FIXES_LOG F4 (fx1 results) |
| `719a3b7` | fx4/fx5 changes after fx1; FIXES_LOG F5 |
| `6cc8ff6` | fx6 `KeyError: 'args'` fix; FIXES_LOG F6 (teammate) |
| `44daef0` | fx2b run added (teammate) |
| `f2b8b97` | fx5 run added; FIXES_LOG F7 (fx5 results) |

Branch `phase-2`: `68863c2` (course-paper edits, section 10).

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **B1** | The nnU-Net proposer run: 2D, 100 epochs, 5 folds on RUNMC |
| **B3** | The fair MedSAM2 baseline: nnU-Net's box on the middle slice of its prostate, propagated both ways. "B3 rule" = nnU-Net has a voxel > 0.5 |
| **C2+** | The E1 candidate set (MedSAM outlines from several boxes per slice + "no organ") |
| **C3** | C2+ plus the other MedSAM2 runs' outlines/boxes and the RUNMC location boxes (fx4) |
| **C6 / E1** | The v1.1 pipeline notebook and its final one-shot test |
| **Old judge** | Conf + Smooth + Agree (E1's score) |
| **New score, F** | D̂ + 0.1·Smooth − w_shape·Shape − λ_tr·TrustRegion |
| **D̂** | Surrogate 3D Dice = 2 Σ p̂·|M| / (Σ|M| + Ĝ) |
| **p̂** | Predicted precision of an outline (bagged HGB, pessimism κ) |
| **Ĝ** | Predicted true volume = s × Σ presence × typical area |
| **Presence** | Sigmoid of MedSAM2's `object_score_logits`: "is the object on this slice?" |
| **Stability** | Share of logits > 1 among logits > −1 (MedSAM's / MedSAM2's confidence) |
| **DV** | Dinkelbach-linearised Viterbi: the exact inner solver for D̂ + Smooth + TrustRegion |
| **EE-DV** | Exhaustive-extent DV: DV for every possible gland extent (≤ 600), best by F |
| **Hybrid ACO-DP** | Ants choose the extent, DV fills it exactly, ACO_R nudges boxes |
| **MMAS** | MAX–MIN Ant System (pheromone limits, best ant deposits) |
| **ACO_R** | Ant colony for continuous variables (archive of good solutions, Gaussian sampling) |
| **Dinkelbach** | Method that solves a ratio objective by repeated linear problems |
| **Weakened RUNMC** | RUNMC scans with a deliberately degraded nnU-Net map, to simulate proposer failure in training |
| **LOHO** | Leave-one-hospital-out: settings for a hospital are chosen on the other two |
| **Candidate-set limit** | Best Dice reachable with the candidates, using labels (a ceiling, not a method) |
| **Score gate** | fx1's Rule 2: three checks that the new score ranks paths correctly before trusting any search result |
| **Effect-size gate** | ≥ +0.01 mean Dice, CI > 0, better on ≥ 8 of 12 scans |
| **Goodhart curve** | True Dice against the number of evaluations; shows over-optimisation |
| **Development scans** | BMC 12/14/21/28, BIDMC 05/06/09/12, HK 42/43/46/49: the only non-RUNMC scans used for decisions |
