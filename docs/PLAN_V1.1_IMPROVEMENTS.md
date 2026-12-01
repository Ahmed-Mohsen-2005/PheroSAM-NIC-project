# PheroSAM-3D — v1.1 plan: gaps, improvements, expected impact and paper contributions

*Written 1 December 2026. This is the new plan after Phase 2 (prostate) and AMOS Steps 1–2. It replaces the "what to do next" parts of earlier documents; the rules in `PROJECT_STATUS_AND_PLAN.md` (development vs held-out scans, versioning, notebooks on Kaggle) still apply.*

---

## 1. Summary and decision

**Diagnosis.** The ant colony is not the bottleneck. On both datasets it is the best optimiser of its score, but the score and the inputs limit accuracy: our method beats MedSAM alone by only +0.013 Dice on prostate and +0.004 on AMOS. A better search can add at most about 0.005–0.01.

**Decision.** Keep the architecture (frozen MedSAM + ant colony), but give the colony something real to optimise:

1. return to the implementation plan's **nnU-Net v2 proposer**, as a 5-fold ensemble;
2. replace the hand-made label-free score with a **learned quality estimator**;
3. give the search **richer candidates** and a continuous **fusion** job;
4. test competing colonies on **organs that actually touch** and on a **CT→MRI shift**;
5. add the **baselines and checks** reviewers expect.

All of this is **version v1.1**: decided on validation/development scans only, applied to **both** datasets, followed by one final held-out run per dataset.

**Paper story.** *"When does swarm search help foundation-model segmentation?"*: a method with one clear positive result plus an honest analysis of where label-free search hits its limit. Fallback if v1.1 gives no clear win: an analysis paper.

---

## 2. Where we are: the numbers and the three gaps

"MedSAM alone" = MedSAM with the most confident proposer box on each slice (best box).

| | Prostate (74 held-out scans) | AMOS liver/spleen/right kidney (10 development scans) |
| --- | --- | --- |
| U-Net alone | 0.738 | 0.897 |
| **MedSAM alone** | **0.738** | **0.912** |
| DP | 0.744 | 0.914 |
| **Ours (MMAS + DP seed + ACO_R)** | **0.751** (+0.013 over MedSAM alone) | **0.916** (+0.004) |
| Perfect choice among the proposer's boxes | 0.828 | not measured yet |
| Perfect boxes (MedSAM's ceiling) | 0.876 | 0.945 |

The missing accuracy splits into three gaps (prostate):

| Gap | Size | Cause | Which improvements attack it |
| --- | --- | --- | --- |
| **Selection gap** (ours → perfect choice) | **0.077** | The right boxes exist, but the label-free score cannot recognise them (the perfect answer scores below DP's on 74 of 74 scans) | I2 learned score, I3 richer candidates (indirectly) |
| **Candidate gap** (perfect choice → perfect boxes) | **0.048** | The right box is not among the proposer's candidates | I1 nnU-Net, I3 richer candidates |
| **Segmenter gap** (perfect boxes → 1.0) | 0.124 | MedSAM's 2D outline is imperfect even with the perfect box | I4 fusion, I5 3D clean-up, I6 MedSAM2 |

On AMOS the proposer is already strong (Dice about 0.90) and the three organs never overlap, so there is little room and nothing for competing colonies to resolve.

---

## 3. All gaps and vulnerabilities found

### 3.1 Departures from the implementation plan

| Plan | What we built | Triggered by evidence? |
| --- | --- | --- |
| 2D **nnU-Net v2** proposer | Small hand-written 2D U-Net | **No**: the plan's fallback was taken without trying nnU-Net |
| 3D **shape autoencoder** | Simple shape priors | **No**: never tried |
| **Optuna** (20–30 trials) for ACO and baselines | 32-point grid over score weights only | No |
| Leakage check (week 8) | Not done | — |
| MedSAM2 baseline (if time allows) | Not done | — |
| Code tagged v1.0 | Not done | — |
| ACO_R: one archive per slice | One archive per (slice, box), 10 MMAS rounds first | Yes (literal version scored below plain MMAS) |

### 3.2 Gaps by layer

**Data and protocol**
- Prostate: only 24 training scans from one hospital (deliberate domain shift); the BIDMC endorectal probe; slice thickness 1.2–3.6 mm.
- AMOS: easy, well-separated organs; no domain shift; only 40 of about 300 labelled CT scans used for training; CT only.
- Settings tuned on very small sets (6 RUNMC validation scans; 10 AMOS validation scans; 10–12 development scans).
- Leakage not checked (MedSAM may have seen these public datasets).

**Proposer**
- Small 2D network, ~1 hour of training, no 3D context → false slices past the organ's ends.
- All candidates come from one probability map (3 thresholds × 2 margins) → when the proposer is wrong, every candidate is wrong the same way (candidate recall 0.81 on prostate held-out).
- The search window depends on the proposer: an organ it misses is lost before the search.

**MedSAM layer**
- Frozen ViT-B, 2D, box prompts only; its 3 alternative masks are not used (`multimask_output=False`); no 3D context.
- It always draws something in a box, so it cannot say "no organ" → the end-of-organ decision falls on the score.
- Weak confidence signal (stability Spearman 0.57–0.72).

**Score (the biggest weakness)**
- Hand-made: Conf + Smooth + Agree + Shape − Pen, weights from a tiny grid.
- Misaligned at the top: the perfect answer scores below DP's on every prostate scan.
- Circular: "Agree" rewards copying the proposer, including its mistakes.
- Rewards "more volume": confident, smooth outlines on doubtful end slices score well.
- Mostly local: DP solves the local part exactly, so the colony only adds the small global part.

**NIC algorithm**
- Tiny search space (≤ 6 options per slice + ±15% nudges on ~2 slices per ant); DP is near-optimal; convergence flattens early.
- Ant hyperparameters (α, β, γ, ρ, ants, rounds) never tuned (low priority: the space is tiny).
- Competing colonies tested on organs that never overlap; pheromone flags nearly flat.

**Evaluation**
- Small margins; some comparisons on 10–12 scans; simulated doctor; budget counted in evaluations (MedSAM calls reported); MedSAM2 and 3D nnU-Net baselines missing.
- AMOS: the fairer greedy collapses (0.356) — possibly a bug; the perfect-choice upper bound was not measured.

---

## 4. Improvements in detail

Each improvement lists what, why, how (on Kaggle, as notebooks), what it should change, how we check it, and effort.

### I1. nnU-Net v2 proposer, 5-fold ensemble (back to the plan)

- **What:** replace the small U-Net by **2D nnU-Net v2** trained on all 30 RUNMC scans with **5-fold cross-validation** (the plan asked for one fold; five give three extra benefits below). AMOS: `3d_fullres` on the hard organs, trained on CT only.
- **Why:** reviewers will ask "why not nnU-Net?"; the candidate gap (0.048) and the search window both depend on the proposer.
- **Three benefits of 5 folds:**
    1. a better proposer (5-model ensemble at test time);
    2. more varied candidates (one box set per fold → real alternatives for the ants);
    3. **out-of-fold predictions** for every RUNMC scan → realistic training data for the learned score (I2) without touching any test scan.
- **How:** install `nnunetv2`; convert RUNMC to the nnU-Net dataset format; `plan_and_preprocess` for `2d`; train folds 0–4 with a shortened trainer variant (e.g. 100 epochs); predict test scans with `--save_probabilities`. Estimated 30–60 min per fold (uncertain) → split over 2–3 Kaggle sessions; save outputs as notebook versions.
- **Expected change:** better candidate recall and fewer false end slices; mainly helps prostate (and AMOS hard organs). Also raises "MedSAM alone" itself, since it uses the same boxes.
- **Check:** proposer Dice per hospital vs the U-Net (prostate: HK 0.800, UCL 0.779, BMC 0.708, I2CVB 0.642, BIDMC 0.356); candidate recall; share of the organ inside the window.
- **Effort:** high (new pipeline), but standard.

### I2. Learned quality estimator + presence model (replaces the hand-made score)

- **What:** two small models trained on **source data only** (out-of-fold RUNMC scans from I1; AMOS training scans via cross-validation):
    - a **quality model** that predicts each candidate outline's **slice Dice**;
    - a **presence model** that predicts **"is the organ on this slice?"** (targets the end-of-organ error).
- **Model:** gradient-boosted trees (robust on small tables, fast; no GPU). Features chosen by cross-validation — the feature selection the current score lacks:

| Group | Features |
| --- | --- |
| MedSAM | stability score, predicted IoU, edge sharpness of the outline, number of pieces |
| Outline shape | area (mm²), area relative to the typical organ slice, compactness, box size and aspect, nudge size |
| Agreement with nnU-Net | mean probability inside the outline, probability outside it but inside the box, slice Dice with the nnU-Net map, **disagreement between the 5 folds** |
| Position | **relative position in the organ's extent** (0 = first slice, 1 = last), distance to the window edge, best overlap with neighbouring slices' candidates |
| Image | contrast between the outline and a ring around it |

- **New score:**

```latex
F(\pi) = \frac{\sum_t \hat{a}_t\,\hat{q}_t(\pi_t)}{\sum_t \hat{a}_t} \;+\; \lambda_s\,\mathrm{Smooth}(\pi) \;+\; \lambda_g\,\mathrm{Global}(\pi)
```

  q̂ₜ = predicted Dice of the chosen outline (for "no organ": the predicted probability that the organ is absent); âₜ = expected organ area on that slice (large slices count more, as in 3D Dice); Global = volume/length plausibility (+ overlap and anatomy rules on AMOS). λ chosen by cross-validation.
- **Why it keeps the colony relevant:** a purely per-slice score would again be solved exactly by DP. The colony's job is the **global terms**, the **continuous nudging** and fusion (I4), and the **multi-organ terms** (AMOS). State this honestly in the paper.
- **Check before any ant run (go/no-go):** on held-out folds — share of scans where the perfect path scores highest (today 0 of 74), Spearman of the score with true Dice among the top paths, presence-model accuracy on end slices.
- **Expected change:** attacks the largest gap (selection, 0.077 on prostate).
- **Effort:** medium (feature extraction + training, CPU only).

### I3. Richer candidates

- **What:** per slice, candidates from: MedSAM's **3 masks per box** (`multimask_output=True`) as separate options; boxes from **each nnU-Net fold** and from **flipped/shifted predictions**; a box from the **previous slice's chosen outline**; nudges up to **±25%**.
- **Why:** the candidate gap; also gives the search real alternatives instead of near-duplicates.
- **Check:** candidate recall and the perfect-choice upper bound must rise; MedSAM calls and time per scan reported.
- **Effort:** medium (mask bank already supports extra candidates).

### I4. Fusion instead of pure selection (a continuous job for the colony)

- **What:** on each slice, the final outline = threshold of a weighted mix of MedSAM's outline and the nnU-Net probability; the **mix weight per slice** is a continuous variable optimised by **ACO_R** together with the box choice.
- **Why:** choosing a box cannot fix MedSAM's own boundary errors (segmenter gap); fusion can, and it is a natural continuous task for the colony that DP cannot do.
- **Check:** Dice and HD95 vs pure selection on development scans; ablation "fusion off".
- **Effort:** medium.

### I5. 3D clean-up of the final result

- **What:** keep the biggest 3D connected component per organ, fill holes, light smoothing of outlines across slices.
- **Why:** removes scattered errors; nearly free.
- **Check:** applied to every method equally (fair), reported as an ablation.
- **Effort:** low.

### I6. MedSAM2 as candidate source and baseline

- **What:** (a) **baseline:** MedSAM2 with a box on the middle slice, propagated through the volume; (b) **plug-in (proposal contribution 5):** the colony chooses 1–3 keyframes and their boxes, MedSAM2 propagates, the learned score judges the volume.
- **Why:** reviewers expect MedSAM2; the plug-in mode gives the colony a non-local decision (which keyframes) that DP cannot model.
- **Check:** equal number of prompts; time per scan.
- **Effort:** high (new model in the notebooks; fewer ants/rounds because each evaluation re-runs propagation).

### I7. The plan's Optuna tuning, on cross-validation folds

- **What:** tune candidate generation (thresholds, margins, K), window thresholds, score weights (λ), and colony settings with Optuna (20–30 trials each) on **cross-validation folds of the training scans**, never on test scans.
- **Why:** current choices rest on 6–10 scans.
- **Effort:** low–medium (compute only).

### I8. AMOS redesigned so it can answer RQ3

- **What:** (a) **hard, touching organs:** pancreas, duodenum, stomach (small, faint boundaries, they touch → real overlap and confusion); keep liver/spleen/right kidney as the "easy" control; (b) **CT→MRI shift:** proposer trained on CT, tested on AMOS MRI; (c) measure the **perfect-choice** upper bound; (d) **investigate the fairer-greedy collapse** (0.356) before reporting it.
- **Why:** the current organs never overlap, so competing colonies had nothing to fix; the shift creates room for the search.
- **Check:** overlap (ml) and anatomy-rule violations of independent colonies must be non-trivial on development scans before competing colonies can be judged.
- **Effort:** medium–high (new AMOS Step 1 for the new organs).

### I9. Credibility checks reviewers will ask for

- **Leakage check:** compare MedSAM's training-data list with NCI-ISBI 2013, I2CVB, PROMISE12 and AMOS; exclude or report overlap.
- **Baselines:** MedSAM2 (I6) and a 3D nnU-Net reference.
- **Statistics:** effect sizes with 95% confidence intervals (bootstrap over scans), not only p-values; Holm correction kept.
- **Cost:** MedSAM calls, seconds and GPU memory per scan.
- **Reproducibility:** public notebooks + README, fixed splits and seeds, checkpoint hash, git tags (v1.0 = Phase 2 method, v1.1 = this plan).

### Not recommended

- **Fine-tuning MedSAM:** breaks the "frozen foundation model, no retraining" premise of the paper.
- **Further tuning of the ants alone:** measured to be near its ceiling.

---

## 5. Expected impact compared with MedSAM alone

No improvement can be promised before it is measured; the table gives the **room each one can at most recover** and how it is checked. "MedSAM alone" improves too when the proposer improves (I1), so every comparison uses the **same candidates** for both.

| Improvement | Gap it attacks | Prostate room (current) | AMOS room (current) | Measured by |
| --- | --- | --- | --- | --- |
| I1 nnU-Net proposer | candidate gap, window | up to 0.048 (+ fewer false end slices) | small on easy organs; larger on hard organs | candidate recall, perfect choice |
| I2 learned score + presence | selection gap | up to **0.077** | unknown (perfect choice not measured) | perfect path scores highest; top-path Spearman |
| I3 richer candidates | candidate gap | part of 0.048 | part of ~0.03 | candidate recall |
| I4 fusion | segmenter gap | part of 0.124 | part of 0.055 | Dice/HD95 vs pure selection |
| I5 3D clean-up | scattered errors | small | small | ablation |
| I6 MedSAM2 | 3D consistency | unknown | unknown | baseline + plug-in |
| I8 hard organs / CT→MRI | creates room for competition | — | decides RQ3 | overlap, rule violations |

**What would count as a clear result for the paper** (targets, judged on held-out scans, same candidates for all methods):

- **Prostate:** ours ahead of MedSAM alone by **≥ 0.03 Dice** (today +0.013), with a confidence interval that excludes 0, and ahead of DP and MedSAM2.
- **AMOS hard organs:** competing colonies **reduce overlap and anatomy errors** clearly versus independent colonies and the post-hoc overlap fix, without losing Dice.
- **Go/no-go after development runs:** go to the method paper if the learned score closes **at least about a third of the 0.077 selection gap**, or competing colonies clearly win on the hard organs; otherwise write the analysis paper.

---

## 6. Contributions we would claim in the paper

1. **A learned label-free quality score for prompt search.** Trained on source data only, it predicts each MedSAM outline's quality and whether the organ is present, replacing hand-made proxies that we show to be misaligned at the top.
2. **Hybrid swarm prompt search for a frozen foundation model.** MMAS + DP seed + ACO_R on a slice graph, choosing and refining box prompts and fusing outlines with the proposer — with ablations showing that the DP seed and the continuous refinement each help.
3. **Competing colonies for multi-organ consistency** on organs that actually touch (pancreas, duodenum, stomach), versus independent colonies and post-hoc overlap fixing.
4. **An analysis of when swarm search helps.** A decomposition of the remaining error into selection, candidate and segmenter gaps across two datasets, and the finding that label-free signals cannot locate organ ends — the ceiling for every prompt-search method.
5. **A fair, reproducible benchmark protocol:** equal budgets, multi-site held-out evaluation, fixed splits, public notebooks.

**Target venues:** nature-inspired / evolutionary-computation venues (e.g. *Swarm and Evolutionary Computation*, *Applied Soft Computing*, GECCO application tracks, IEEE CEC, EvoApplications) or a workshop at a medical-imaging conference. Check current deadlines.

---

## 7. Work plan (v1.1)

Same workflow as before: one notebook per step on Kaggle, results checked before the next step, development scans for decisions, held-out scans once at the end.

| Step | Notebook | Content | Depends on |
| --- | --- | --- | --- |
| v1.1-1 | nnU-Net 5-fold (prostate) | Convert RUNMC; train 2D nnU-Net folds 0–4; out-of-fold maps for RUNMC; ensemble maps for all test scans; MedSAM embeddings for RUNMC too | — |
| v1.1-2 | Learned score (prostate) | Candidates (incl. multimask, per-fold boxes) on out-of-fold RUNMC; features; train quality + presence models; **check** the perfect-path ranking | v1.1-1 |
| v1.1-3 | Development comparison (prostate) | MedSAM alone, DP, ours, all with the new proposer and score; fusion (I4) and clean-up (I5) as options; **go/no-go** | v1.1-2 |
| v1.1-4 | Held-out run (prostate) | All methods + MedSAM2 baseline on the 74 held-out scans; ablations; CIs | v1.1-3 |
| v1.1-5 | AMOS hard organs + CT→MRI | New AMOS Step 1 (pancreas, duodenum, stomach; MRI test set) with nnU-Net 3d_fullres; learned score; competing vs independent on development scans | v1.1-1/2 code |
| v1.1-6 | AMOS held-out run | Final AMOS numbers | v1.1-5 |
| — | Paper | Write from the Phase 2 report + v1.1 results | all |

Before v1.1-1: finish the course's Phase 3 deliverables with the current results if the deadline requires it, tag the current code as **v1.0**, and do the leakage check.

---

## 8. Risks and fallbacks

| Risk | Early warning | Fallback |
| --- | --- | --- |
| nnU-Net training too slow on Kaggle | One fold > 1.5 h | Fewer folds (3) or shorter trainer; keep the U-Net for the remaining runs and say so |
| Learned score does not rank the perfect path higher | v1.1-2 check fails | Simplify features (presence model only); report the negative result; analysis paper |
| Gains appear for MedSAM alone too (better proposer lifts everyone) | v1.1-3 | That is fine and honest: report both; the claim becomes "the search adds X on top of a strong proposer" |
| Hard AMOS organs: MedSAM itself fails on small faint organs | Perfect boxes low on development scans | Report as a limitation of box-prompted 2D MedSAM; keep the easy organs as the control |
| Deadline pressure | Phase 3 due date | Course deliverables first with current results; v1.1 continues after for the publication |
