# PheroSAM-3D — v1.1 implementation plan

*Written 1 December 2026. This is the step-by-step plan for carrying out `docs/PLAN_V1.1_IMPROVEMENTS.md` (which explains the gaps and why each improvement is needed). Read `docs/HANDOFF.md` for the background. Calendar dates are not given because the course deadlines are not confirmed; each step has an effort estimate instead.*

---

## 1. Overview

**Goal.** Turn the current method (frozen MedSAM + ant colony, +0.013 Dice over MedSAM alone on prostate) into a clearly better one by fixing what feeds the colony: a stronger proposer (nnU-Net), a learned label-free score, richer candidates and fusion — then test competing colonies where organs really compete.

**Targets (held-out scans, same candidates for every method):**

| Dataset | Today | Target for a "clear result" |
| --- | --- | --- |
| Prostate (74 held-out scans) | Ours 0.751 vs MedSAM alone 0.738 (+0.013) | Ours ≥ MedSAM alone + 0.03, 95% CI excluding 0; also ahead of DP and MedSAM2 |
| AMOS hard organs (pancreas, duodenum, stomach) | not run | Competing colonies clearly reduce organ overlap and anatomy errors vs independent colonies and the post-hoc overlap fix, without losing Dice |

**Steps and effort (estimates):**

| Step | Content | Build (Claude) | Kaggle run time | Depends on |
| --- | --- | --- | --- | --- |
| 0 | Housekeeping: v1.0 tag, leakage check, course-deliverable decision | — | — | — |
| 1 | nnU-Net v2, 5-fold, prostate | 1 day | 4–6 h over 2–3 sessions | 0 |
| 2 | Learned quality score + presence model | 1–2 days | 1–2 h | 1 |
| **Gate A** | Early decision on three numbers | — | — | 1, 2 |
| 3 | Development comparison: richer candidates, fusion, clean-up, Optuna | 1–2 days | 2–4 h | Gate A |
| 4 | Prostate held-out run + MedSAM2 and nnU-Net baselines | 2 days | 4–6 h | 3 |
| 5 | AMOS hard organs + CT→MRI, development scans | 2–3 days | 5–8 h | Step 1–2 code |
| 6 | AMOS held-out run | 1 day | 3–5 h | 5 |
| **Gate B** | Which paper we write | — | — | 4, 6 |
| 7 | Paper | 1–2 weeks | — | Gate B |

**Roadmap:**

```
Step 0 ─► Step 1 (nnU-Net) ─► Step 2 (learned score) ─► GATE A ─┬─► Step 3 (dev comparison) ─► Step 4 (prostate held-out) ─┐
                                                                │                                                          ├─► GATE B ─► Step 7 (paper)
                                                                └─► (analysis paper path, see Gate A)   Step 5 ─► Step 6 ──┘
                                                                                                       (AMOS hard organs)
```

---

## 2. Rules and conventions (every step)

1. **Notebooks only, on Kaggle.** One self-contained notebook per step; GPU T4, Internet on. The user runs **Save Version → Save & Run All**, downloads the finished version, and Claude reads it.
2. **Naming.** v1.1 notebooks live in `prostate/v1.1/notebooks/` and `amos/v1.1/notebooks/`; finished runs in the matching `results/` folder as `<notebook>_results.ipynb`.
3. **Splits are never changed.** Prostate: RUNMC = source (now used with 5-fold cross-validation), 12 development scans (the week-7 scans), 74 held-out scans. AMOS: `splits.csv` from AMOS Step 1 (40 training, 10 validation, 10 development, 30 held-out); new AMOS MRI splits are fixed in Step 5 before any result.
4. **Decisions only on source folds or development scans.** Held-out scans are evaluated once per dataset, at the end (Steps 4 and 6), with every setting frozen beforehand.
5. **Equal budgets.** Every search method gets the same number of score evaluations (600 per organ per scan); MedSAM calls, seconds and GPU memory are reported.
6. **Same candidates for every method.** "MedSAM alone" and DP use exactly the candidates our method uses, so the comparison isolates the search and the score.
7. **Versioning.** The current method is tagged **v1.0**. Everything in this plan is **v1.1**, applied to both datasets. If a later change is needed, it becomes v1.2 and the held-out runs are repeated.
8. **Testing before Kaggle.** Data-handling and search cells are tested locally on synthetic data with stub MedSAM/torch (see `HANDOFF.md` §8). Fake-data numbers are never reported as results.
9. **Git.** Commit and push only when the user asks; never add Claude as author; secret-scan before committing; `.dvc/config.local` stays ignored.

---

## 3. Step 0 — Housekeeping

| Task | Detail | Output |
| --- | --- | --- |
| 0.1 Course deliverables | Ask the user whether Phase 3 (paper .docx + .pdf, report or slides, final code + README) must be submitted with the current v1.0 results first. If yes, do that before Step 1 | Decision recorded in `PROJECT_STATUS_AND_PLAN.md` |
| 0.2 Tag v1.0 | `git tag v1.0` on the commit with the Phase 2 + AMOS Step 2 results (ask first), push the tag | Tag on GitHub |
| 0.3 Leakage check | Read MedSAM's training-data list (paper supplement / repository); check for NCI-ISBI 2013, I2CVB, PROMISE12 (prostate) and AMOS. Decide: exclude overlapping scans, or report the overlap | One paragraph in the status file and later in the paper |
| 0.4 MedSAM checkpoint | Record that the checkpoint is the community copy (sha256 `34b34b78…`); try the official file once if available | Note in the status file |

---

## 4. Step 1 — nnU-Net v2 5-fold proposer (prostate)

**Notebook:** `prostate/v1.1/notebooks/v11_step1_nnunet_prostate.ipynb`. **Inputs:** prostate data (downloaded as in prostate Step 1), MedSAM checkpoint, prostate Step 1 output (`nic-ph2-step1`, for the existing MedSAM embeddings of the 92 validation/test scans).

**Why 5 folds instead of the plan's one:** a 5-model ensemble for test scans, 5 different maps for candidate diversity, and **out-of-fold maps for all 30 RUNMC scans** to train the learned score (Step 2) without touching any test scan.

### Tasks

| # | Task | Detail |
| --- | --- | --- |
| 1.1 | Install and set up | `pip install nnunetv2`; set `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` to folders under `/kaggle/working/nnunet/` |
| 1.2 | Convert RUNMC to nnU-Net format | `Dataset501_ProstateRUNMC/imagesTr/RUNMC_CaseXX_0000.nii.gz`, `labelsTr/RUNMC_CaseXX.nii.gz` (labels binarised to 0/1, `uint8`, same header/affine as the image); `dataset.json` with `channel_names {"0": "T2"}`, `labels {"background": 0, "prostate": 1}`, `numTraining 30`, `file_ending ".nii.gz"` |
| 1.3 | Convert test scans | All 86 test scans (12 development + 74 held-out) to `imagesTs/<SITE>_<Case>_0000.nii.gz` |
| 1.4 | Plan and preprocess | `nnUNetv2_plan_and_preprocess -d 501 -c 2d --verify_dataset_integrity` |
| 1.5 | Train 5 folds | `nnUNetv2_train 501 2d <fold> -tr nnUNetTrainer_100epochs --npz` for folds 0–4 (`--npz` saves out-of-fold softmax). Time one fold first; if one fold takes more than ~1.5 h, use `nnUNetTrainer_50epochs` or 3 folds (record the change) |
| 1.6 | Resume across sessions | Session A: folds 0–2; save the version. Session B: add Session A's output as input, copy `nnUNet_results` into `/kaggle/working`, train folds 3–4, then predict |
| 1.7 | Out-of-fold maps | For each RUNMC scan, the probability map from the fold in which it was validation (from `--npz`) |
| 1.8 | Test maps | `nnUNetv2_predict -i imagesTs -o pred_ens -d 501 -c 2d -f 0 1 2 3 4 -tr nnUNetTrainer_100epochs --save_probabilities` (ensemble); plus one prediction per fold (`-f k`) for candidate diversity |
| 1.9 | Convert to our format | Save maps as `float16 .npy` in our (slices, H, W) orientation: nnU-Net arrays are (z, y, x) while our prostate loader gives (z, x, y) — swap the last two axes. **Check:** Dice of the out-of-fold maps against our ground truth must be high on RUNMC; a near-zero Dice means a wrong orientation |
| 1.10 | MedSAM embeddings for RUNMC | Encode the 24 RUNMC scans not yet encoded (~480 slices, a few minutes), same GPU preprocessing as prostate Step 1 |
| 1.11 | Report | Proposer Dice per hospital (old U-Net vs nnU-Net ensemble), candidate recall on development scans, share of the gland inside the window, per-fold disagreement |

### Outputs

`v11_step1/`: `oof_prob/RUNMC_*.npy`, `ens_prob/<site>_<case>.npy`, `fold_prob/<k>/<site>_<case>.npy`, `emb_runmc/*.pt`, `nnunet_results/` (models), `v11_step1_info.json`, `proposer_dice.csv`.

### Acceptance checks

- Out-of-fold Dice on RUNMC ≥ the old U-Net's validation Dice (0.870) or close to it.
- Held-out-free check on the 12 development scans: nnU-Net ensemble Dice per hospital vs the old U-Net (HK 0.800, UCL 0.779, BMC 0.708, I2CVB 0.642, BIDMC 0.356 from Phase 2 Step 1, all scans of each hospital).
- Orientation check passed (1.9).

---

## 5. Step 2 — Learned quality score and presence model

**Notebook:** `prostate/v1.1/notebooks/v11_step2_learned_score.ipynb`. **Inputs:** Step 1 output, prostate Step 1 output (embeddings for the 92 scans), MedSAM checkpoint, prostate data.

### Tasks

| # | Task | Detail |
| --- | --- | --- |
| 2.1 | v1.1 candidate generator | Per slice: thresholds 0.3 / 0.5 / 0.7 × margins 0 / 6 px on the **ensemble** map and on **each fold** map; largest component per threshold; duplicates (box IoU > 0.9) removed; keep up to K = 8; each box decoded with **3 MedSAM masks** (`multimask_output=True`) → each mask is a separate candidate; plus "no organ" |
| 2.2 | Build the training table on RUNMC | For each of the 30 RUNMC scans, using its **out-of-fold** maps: window, candidates, MedSAM masks, and the true slice Dice of every candidate (labels used only to build the table) |
| 2.3 | Features per candidate | MedSAM: stability, predicted IoU, logit margin at the outline edge, number of pieces · Shape: area (mm²), area ÷ typical RUNMC slice area, compactness, box size, box aspect, nudge size · Agreement: mean nnU-Net probability inside the outline, probability outside the outline but inside the box, slice Dice with the ensemble map, **standard deviation across the 5 fold maps** inside the outline · Position: **relative slice position in the ensemble's organ extent** (0 = first, 1 = last), distance to the window edge, best IoU with the neighbouring slices' candidates · Image: mean intensity inside vs a 5-px ring outside |
| 2.4 | Features per slice (presence) | Ensemble max and total probability (mm²), fold agreement on presence, relative position, distance to the window edge, best candidate stability |
| 2.5 | Train the models | `sklearn` `HistGradientBoostingRegressor` → predicted slice Dice q̂; `HistGradientBoostingClassifier` → P(organ present). Evaluate with `GroupKFold(5)` grouped by scan; then fit on all 30 RUNMC scans |
| 2.6 | Feature selection | Drop features whose removal does not lower the grouped-CV score (permutation importance); report the final feature list |
| 2.7 | New fitness in `VolumeProblem` | Node utility = q̂ for a mask, P(absent) for "no organ"; F(π) = Σₜ âₜ·utilityₜ / Σₜ âₜ + λₛ·Smooth + λ_g·Global, with âₜ = expected organ area on slice t (from the ensemble), Global = volume and length plausibility. λₛ, λ_g chosen by grouped CV on RUNMC |
| 2.8 | Score check (the key test) | On RUNMC out-of-fold scans and on the 12 development scans: (a) share of scans where the **perfect path scores higher than DP's path** (today 0 of 74); (b) Spearman of F with true Dice among the top 20 paths per scan; (c) presence-model accuracy on the first/last 3 slices of the gland |
| 2.9 | Report | Feature importances, CV scores, the three checks, and "MedSAM alone" vs perfect choice with the new candidates |

### Outputs

`v11_step2/`: `quality_model.pkl`, `presence_model.pkl`, `features.json`, `training_table.parquet`, `score_checks.csv`, `v11_step2_info.json`.

---

## 6. Gate A — early decision (after Steps 1–2)

Look at three numbers on the **12 development scans** (no held-out data):

| Number | Question | Decision |
| --- | --- | --- |
| **A1** nnU-Net ensemble alone vs MedSAM perfect boxes | Is there still room for MedSAM + search? | If nnU-Net alone ≥ perfect boxes − 0.02: the "MedSAM + search" story is weak → make **fusion (I4)** the main method or go to the analysis paper |
| **A2** Learned score: share of scans where the perfect path scores highest; top-path Spearman | Can the score now recognise the right answer? | Continue if clearly better than today (0 of 74; aim for ≥ about 30% of scans and a positive top-path Spearman). Otherwise try the presence model alone; if still no improvement → analysis paper |
| **A3** Candidate recall and perfect-choice Dice with v1.1 candidates | Do the right candidates exist? | If the perfect choice is not above MedSAM alone by ≥ 0.05, more search cannot help → strengthen candidates (more folds, flips, previous-slice boxes) before Step 3 |

Record the decision and the numbers in `PROJECT_STATUS_AND_PLAN.md` before going on.

---

## 7. Step 3 — Development comparison (prostate)

**Notebook:** `prostate/v1.1/notebooks/v11_step3_dev_comparison.ipynb`. **Inputs:** Steps 1–2 outputs, prostate Step 1 output, MedSAM checkpoint.

### Tasks

| # | Task | Detail |
| --- | --- | --- |
| 3.1 | Richer candidates in the search | v1.1 candidates (2.1) + a box from the previous slice's chosen outline + nudges up to ±25% |
| 3.2 | Fusion (I4) | Per slice, final outline = threshold at 0.5 of w·MedSAM mask + (1 − w)·ensemble probability, w ∈ [0, 1] a continuous variable per slice optimised by ACO_R alongside the box choice; "MedSAM alone" and DP get w = 1 (pure MedSAM) and, as extra baselines, a fixed w chosen on RUNMC CV |
| 3.3 | 3D clean-up (I5) | Largest 3D component, hole filling, light smoothing across slices; applied to every method's output equally |
| 3.4 | Optuna tuning (I7) | On RUNMC grouped CV only: candidate thresholds/margins/K, window threshold, λₛ, λ_g, ACO_R limits (±15–30%), ant count vs rounds at a fixed 600 budget; 30 trials per group; frozen in `config_v11.json` |
| 3.5 | Methods | nnU-Net ensemble alone · MedSAM alone (best box, new candidates) · DP (new score) · Ours (MMAS + DP seed + ACO_R, new score) · Ours + fusion · Ours + fusion + clean-up · GA and simulated annealing (same space, same budget) · perfect choice · perfect boxes; 3 seeds |
| 3.6 | Report | Dice, HD95, false/missed slices per method; differences vs MedSAM alone with bootstrap 95% CIs; ablations (no learned score, no fusion, no clean-up) |

**Go/no-go for Step 4:** ours (best variant) ahead of MedSAM alone by ≥ about 0.02 on the development scans and ahead of DP; otherwise revisit Gate A.

---

## 8. Step 4 — Prostate held-out run

**Notebook:** `prostate/v1.1/notebooks/v11_step4_heldout.ipynb`. Settings frozen from Step 3 (`config_v11.json`).

| # | Task | Detail |
| --- | --- | --- |
| 4.1 | Main comparison | All Step 3 methods on the **74 held-out scans**, 3 seeds, same budget |
| 4.2 | MedSAM2 baseline (I6a) | Install MedSAM2 (official repository) and its checkpoint; box on the middle slice of the nnU-Net extent, bidirectional propagation; report Dice and time. If installation fails on Kaggle, record it and drop to future work |
| 4.3 | 3D nnU-Net reference | `nnUNetv2_train 501 3d_fullres <fold>` for at least one fold (all 5 if time allows); predict held-out scans |
| 4.4 | Ablations | Learned score off (old score), fusion off, clean-up off, DP seed off, ACO_R off |
| 4.5 | Statistics | Wilcoxon + Holm vs every method; bootstrap 95% CIs of the Dice difference vs MedSAM alone and vs DP; MedSAM calls, seconds, GPU memory |
| 4.6 | Error analysis | Per hospital, per position in the gland (first/middle/last third), 10 worst scans by cause, as in Phase 2 |

**Outputs:** tables and figures rebuilt from CSVs; summary for the paper.

---

## 9. Steps 5–6 — AMOS: hard organs and CT→MRI

### Step 5 — development (two notebooks)

**5a `amos/v1.1/notebooks/v11_amos_step1_hard_organs.ipynb`**

| # | Task | Detail |
| --- | --- | --- |
| 5a.1 | Organs | Pancreas, duodenum, stomach (label ids read from `dataset.json`; AMOS defaults 10, 13, 7); liver/spleen/right kidney kept as the "easy" control |
| 5a.2 | Splits | CT: reuse AMOS `splits.csv` (40 / 10 / 10 / 30); optionally enlarge the training split for the hard organs (record it). **MRI test set:** fix 10 development + 30 held-out MRI scans with a seed **before any result** |
| 5a.3 | Proposer | nnU-Net v2 (`2d` and `3d_fullres`; pick on validation) trained on **CT only**, 5 folds if time allows, out-of-fold maps for training scans |
| 5a.4 | Cache | Probability maps + MedSAM embeddings for validation, development and held-out scans (CT and MRI), window slices only, disk limit 17 GB (split over two outputs if needed) |
| 5a.5 | Report | Proposer Dice per organ (CT and MRI), MedSAM with the true box per organ, share inside the window, **overlap between organs in the proposer output** |

**5b `amos/v1.1/notebooks/v11_amos_step2_competing.ipynb`**

| # | Task | Detail |
| --- | --- | --- |
| 5b.1 | Learned score per organ | Same features and models as Step 2, trained on CT training out-of-fold maps |
| 5b.2 | Anatomy rules | Learned from training masks (≥ 97.5% rule), including touching relations (e.g. duodenum–pancreas adjacency, stomach above pancreas) |
| 5b.3 | Methods | nnU-Net alone, MedSAM alone, DP (± overlap fix), independent colonies (± overlap fix), competing colonies (± repulsion), perfect choice, perfect boxes; 3 seeds; on CT development scans and MRI development scans |
| 5b.4 | Fairer greedy | Investigate its collapse on AMOS (0.356) before including it; fix if it is a bug, otherwise report |
| 5b.5 | Check before judging RQ3 | Independent colonies must show non-trivial overlap or rule violations on development scans; otherwise RQ3 is reported as "no conflict to resolve" for these organs too |

### Step 6 — AMOS held-out run

`amos/v1.1/notebooks/v11_amos_step3_heldout.ipynb`: frozen settings from Step 5, 30 CT + 30 MRI held-out scans, all methods, statistics with CIs, error analysis per organ and modality.

---

## 10. Gate B and the paper (Step 7)

### Gate B — which paper

| Outcome of Steps 4 and 6 | Paper |
| --- | --- |
| Prostate target met (≥ +0.03 over MedSAM alone, CI > 0) **or** competing colonies clearly win on hard organs | **Method + analysis paper:** *"When does swarm search help foundation-model segmentation?"* |
| Neither | **Analysis paper:** where label-free prompt search hits its limit (gap decomposition, organ-end ceiling), with nnU-Net and MedSAM2 baselines for credibility |

### Paper structure (organised by research question)

1. Introduction (the problem, frozen foundation models, why swarm search).
2. Related work (SAM/MedSAM in 3D, automatic prompting incl. GA/RL, ACO and matheuristics, multi-organ consistency).
3. Method: slice graph, learned label-free score, MMAS + DP seed + ACO_R, fusion, competing colonies, corrections.
4. Experimental setup: datasets, splits, budgets, baselines, metrics, statistics, leakage handling.
5. Results by RQ: RQ1 accuracy vs baselines; RQ2 when DP is not enough (sweep, ablations); RQ3 competing colonies; RQ4 corrections; RQ5 score quality and flags; gap decomposition.
6. Discussion and limitations (organ ends, simulated doctor, MedSAM ceiling, compute).
7. Conclusion and future work (MedSAM2 plug-in, pheromone memory, more organs).

**Figures:** pipeline diagram; Dice by method (both datasets); gap decomposition bar (selection / candidate / segmenter); score-vs-Dice scatter before vs after the learned score; DP-gap sweep; corrections curve; overlap reduction on hard organs; qualitative examples with the pheromone map.

**Venues (check current deadlines):** *Swarm and Evolutionary Computation*, *Applied Soft Computing*, GECCO application tracks, IEEE CEC, EvoApplications, or a medical-imaging workshop (e.g. MICCAI workshops on foundation models).

**Reproducibility package:** public notebooks + README with the run order, fixed splits, seeds, checkpoint hashes, git tags v1.0 / v1.1.

---

## 11. Repository layout and deliverables

```
prostate/v1.1/notebooks/   v11_step1_nnunet_prostate, v11_step2_learned_score, v11_step3_dev_comparison, v11_step4_heldout
prostate/v1.1/results/     <notebook>_results.ipynb for each
amos/v1.1/notebooks/       v11_amos_step1_hard_organs, v11_amos_step2_competing, v11_amos_step3_heldout
amos/v1.1/results/
docs/                      HANDOFF.md, PLAN_V1.1_IMPROVEMENTS.md, IMPLEMENTATION_PLAN_V1.1.md (this file),
                           PROJECT_STATUS_AND_PLAN.md (updated after every step), findings v1.1 (new file after Step 4)
```

After every step: rename the finished run, update `PROJECT_STATUS_AND_PLAN.md` (status table + numbers), and update `HANDOFF.md` §7 ("immediate next step").

---

## 12. Risks and fallbacks

| Risk | Early warning | Fallback |
| --- | --- | --- |
| nnU-Net too slow on Kaggle | One fold > 1.5 h | `nnUNetTrainer_50epochs`, or 3 folds; split sessions; keep the U-Net if nnU-Net fails entirely and say so |
| Orientation/geometry mismatch between nnU-Net and our loader | Near-zero Dice in check 1.9 | Fix the axis swap; compare affines; never continue with a failed check |
| Learned score does not rank the perfect path higher | Gate A2 | Presence model only; simpler features; else analysis paper |
| nnU-Net alone ≈ MedSAM ceiling | Gate A1 | Fusion as the main method, or analysis paper |
| Richer candidates make the search slow | Step 3 time per scan | Cap K, cache masks by box, fewer multimask variants |
| MedSAM2 does not install on Kaggle | Step 4.2 | Report as not run; keep 3D nnU-Net as the strong baseline |
| Hard AMOS organs: MedSAM fails even with true boxes | 5a.5 perfect-box Dice low | Report as a limit of box-prompted 2D MedSAM; keep the easy organs as control |
| Kaggle output limit (20 GB) on AMOS | 5a.4 disk check | Split the cache over two notebooks/outputs; fewer held-out scans (record it before results) |
| Course deadline | Step 0.1 | Submit the course deliverables with v1.0 results first; v1.1 continues for the publication |
