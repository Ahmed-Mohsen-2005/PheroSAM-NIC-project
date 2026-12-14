# Fixes log (branch `fixes`)

Dated log of the redesign in `docs/SPRINGER_REDESIGN_REVIEW.md`. This branch has no `docs/V11_LOG.md`, so this file plays that role here. Every rule is written **before** the run it governs.

## Entry F1 · 8 December 2026 · rules written before running fx1, fx2, fx3

**Data.** Decisions use only RUNMC (30 scans; out-of-fold nnU-Net maps from B1, plus one weakened copy per scan) and the 12 development scans (BMC 12/14/21/28, BIDMC 05/06/09/12, HK 42/43/46/49). No held-out scan and no Prostate158 exam is opened. Every fx result is a **development** result. The paper's test must be a fresh dataset, used once (see "Not done here" below).

**Same conditions for every optimiser.** Same C2+ candidates as C6/E1, same score, at most 600 evaluations of F per run, 5 seeds (0–4) for every stochastic method. Inner DV calls are not counted as evaluations. The same holds for the DP seed of the old colony; DV calls are reported separately as "extents tried".

### fx1: new score + ACO-DP hybrid (`fixes/notebooks/fx1_main_dev.ipynb`)

**Settings (fixed now).**
- MedSAM2 key slices at 25 / 50 / 75 % of nnU-Net's prostate.
- Bagging: 5 models.
- Grids: κ ∈ {0, 0.5, 1}; w_shape ∈ {0, 0.05, 0.1}; λ_tr ∈ {0, 0.05, 0.1}.
- Smoothness weight: 0.1.
- Shape: minimum gland 2 slices; trust-region free play 1 slice; PCA with 20 points and 3 components.
- Search: MMAS and ACO_R settings as in Phase 2 Step 5 (20 ants × 30 rounds).
- CMA-ES: population 12, σ0 = 0.15.

**Rule 1: choosing κ, w_shape, λ_tr.**
- Folds: for each of B1's 5 RUNMC folds, the models are trained on the other 4 folds and applied to this fold's weakened copies.
- Probe: exhaustive-extent DV.
- Choice: the setting with the highest mean 3D Dice over the 30 weakened copies.
- Ties: among settings within 0.005 of the best, take the simplest (fewest non-zero terms, then the smallest values).

**Rule 2: score gate (12 development scans).**
- (i) F_new(perfect per-slice choice) > F_new(old-judge DP path) on ≥ 60 % of the scans.
- (ii) On the 4 BIDMC scans, the mean Spearman between F and true Dice over 200 perturbed paths is higher for the new score than for the old judge.
- (iii) Mean Dice of DV (new score) ≥ mean Dice of old-judge DP.

All three must hold to pass. If the gate fails, Part C still runs, but every Part C number is labelled exploratory and is not used to claim anything.

**Rule 3: final gate (12 development scans).** Both of these must hold:
- ours (hybrid ACO-DP) − exhaustive-extent DV has a paired bootstrap 95 % CI above 0;
- ours − MedSAM2 fair (B3) has a paired bootstrap 95 % CI above 0.

Passing allows the one-shot test on a fresh dataset. Failing means the hybrid is not ready, and the paper keeps the honest course-paper framing.

**Secondary results (reported, no rule):**
- ours vs hybrid without nudging (what nudging adds);
- ours vs per-slice MMAS, GA, SA, PSO, random search, CMA-ES;
- ours vs old DP, the MedSAM2 variants, MedSAM + nnU-Net box, nnU-Net;
- Goodhart curves and the over-optimisation drop (best Dice seen minus final Dice);
- p̂ vs MedSAM stability (AUC, per hospital).

### fx2: nnU-Net plateau (`fixes/notebooks/fx2_nnunet_plateau.ipynb`)

**Rule.** The 100-epoch nnU-Net is "at a plateau" if, in every one of the 5 folds, the mean pseudo Dice of epochs 81–100 is less than 0.01 above the mean of epochs 61–80. Otherwise the paper says the proposer may be under-trained.

### fx3: formula check in the v1.1 pipeline (`fixes/notebooks/fx3_formula_check_dev.ipynb`)

This is a copy of `prostate/v1.1/notebooks/v11_formula_check_dev.ipynb` (branch phase-2). Its rules are in its own cell 10:
- reproduction of C6 (DP 0.729, ours 0.741, ±0.005);
- exactness (|F − Dice| < 1e-6);
- primary result: ours − Dinkelbach under the true score. CI above 0 means "colony beats the exact method". A mean above 0 with the CI including 0 means "at least as good". A mean of 0 or below means the result does not reproduce.

### Not done here (and why)

- **Fresh test dataset.** It needs a dataset choice and a check against MedSAM's and MedSAM2's training lists. Candidates in the review: a PI-CAI subset with gland labels, or the QIN-Prostate-Repeatability set. Not chosen yet. This is the next decision for the team.
- **nnU-Net retrained for 1000 epochs.** That costs hundreds of GPU hours. fx2 checks the plateau from the existing logs instead.
- **3D foundation-model baseline (e.g. SAM-Med3D).** It needs its own setup and checkpoint, and is left for after the final gate.
- **irace / automatic tuning of the colony's own settings.** The Phase 2 settings are kept frozen, so only the score settings are tuned (Rule 1).

### Checks done before handing over (8 December 2026)

All three notebooks were built and run **end to end on synthetic scans** with stand-ins for the data, MedSAM and MedSAM2 (fx1 also covered a scan without MedSAM2 and a scan where the B3 rule fails). None of them has run on real data yet. No result above has been seen.

## Entry F2 · 8 December 2026 · results of fx2 and fx3 (development data only)

Runs: `new_paper/notebooks/fx2-nnunet_runned.ipynb` and `new_paper/notebooks/fx3_formula_runned.ipynb`, with fx3's output files in `new_paper/outputs/fx3_outputs/`. fx1 has not run yet.

### fx2: nnU-Net plateau. Rule passed.

| Fold | Mean pseudo Dice, epochs 81–100 | Gain over epochs 61–80 | Best EMA epoch | Hours |
|---|---|---|---|---|
| 0 | 0.9336 | +0.0007 | 92 | 4.5 |
| 1 | 0.9208 | −0.0005 | 66 | 5.0 |
| 2 | 0.9346 | +0.0013 | 93 | 4.5 |
| 3 | 0.9244 | +0.0013 | 98 | 4.8 |
| 4 | 0.9256 | +0.0004 | 95 | 5.1 |

- **Verdict (rule of F1):** PLATEAU. Every fold's gain is below 0.01; the largest is 0.0013.
- Validation loss rose slightly over the last 20 epochs in 4 of the 5 folds (+0.002 to +0.004). That is mild overfitting, not under-training.
- Training cost about 24 GPU hours in total, so 1000 epochs would cost about 240 h.
- **Wording for the paper:** "nnU-Net reached a plateau by epoch 100 on RUNMC (pseudo Dice 0.92–0.93). Its failure at new hospitals is domain shift, not under-training."
- **Limit:** the pseudo Dice is measured on the RUNMC validation folds only.

### fx3: formula check in the v1.1 pipeline (true precision). Rule passed formally; in practice a tie.

**Checks.** Exactness gap 0 on every scan. The old score reproduces C6 exactly: DP 0.729, ours 0.741.

Results, mean 3D Dice over 12 scans (seeds 0–2):

| Method | Dice | False / missed slices |
|---|---|---|
| ours (MMAS + Dinkelbach seed + nudging), true score | 0.892 | 0.0 / 1.1 |
| Dinkelbach (exact), true score | 0.891 | 0.0 / 1.1 |
| MMAS without nudging, true score | 0.891 | 0.0 / 1.1 |
| perfect per-slice choice | 0.885 | – |
| SA / GA / random search (+ nudging), true score | 0.817 / 0.798 / 0.697 | 7.8 / 7.4 / 8.9 false |
| ours, old score / DP, old score | 0.741 / 0.729 | 5.3 / 5.3 false |
| MedSAM2 alone (fair) / nnU-Net alone / MedSAM + nnU-Net box | 0.666 / 0.600 / 0.542 | – |

- **Primary result:** ours − Dinkelbach = +0.0009, with 95 % CI [+0.00003, +0.0027]. Better on 5 scans, worse on 1, equal on 6. Wilcoxon p = 0.094 (Holm 0.19).
- **Verdict by the F1 rule:** "CI above 0", so it passes **formally**.
- **Honest reading, which the paper must use:**
  - The gain is negligible and comes almost entirely from one scan (BIDMC Case12, +0.010).
  - MMAS without nudging returns exactly the Dinkelbach answer, so the pheromone search adds nothing. The small gain comes from ACO_R box nudging, which reaches outlines outside the candidate set.
  - The Phase 2 gain (0.851 vs 0.834, +0.017 on 28 scans) shrinks to +0.001 in the final pipeline.
  - **Wording for section 6.2:** "With the true precision, the colony matches the exact method (0.892 vs 0.891); box nudging gives a small gain on one scan."
- **Main lesson:**
  - With a correct score, the existing C2+ candidates reach 0.89. Compare MedSAM2 at 0.67 and old DP at 0.73. The bottleneck is the **score**, not the search.
  - Under a correct score, GA, SA and random search fail at 600 evaluations (7–9 false slices). A good starting path matters.
  - BIDMC Case12 has poor candidates: even the perfect choice reaches only 0.536.

### Consequences for fx1 (no change to fx1's rules)

- **Expected tie with exhaustive-extent DV.** With at most about 600 possible extents, exhaustive-extent DV tries every extent the ants can choose. The hybrid can therefore only win through nudging, which fx3 shows is worth about +0.001. Rule 3 (ours − exhaustive-extent DV, CI > 0) is expected to **fail**. This expectation is written down before fx1 runs.
- **fx1 is still run unchanged.** Its key question is the score gate (Rule 2): how much of the 0.729 → 0.891 gap a label-free score closes, and whether it beats MedSAM2 (0.666).
- **If the score works but the hybrid only ties:** the next step is a new, pre-registered fx4. There, the nature-inspired search acts where exact search is impossible, for example choosing MedSAM2's prompts (key slices and boxes), where every try needs a new MedSAM2 run.

## Entry F3 · 9 December 2026 · rules for fx4, fx5, fx2b, fx6 (written before any of them runs)

fx1 is still running on Kaggle and is **not changed**; its rules (F1) stay as they are. The new notebooks use what fx2 and fx3 showed (F2). All use only RUNMC and the 12 development scans. No held-out scan and no Prostate158 scan is read, converted or predicted.

### fx4 · the improved main experiment (`notebooks/fx4_main_v2.ipynb`)

fx1, plus these changes, each with its reason:

| Change | Reason (from F2) |
|---|---|
| **C3 candidates** for the new score: C2+ plus the outlines and boxes of the 25 % and 75 % MedSAM2 runs, plus the RUNMC location boxes on every window slice. The old judge keeps exactly E1's C2+. | fx3: the candidates limit some scans (BIDMC Case12: even the perfect choice reaches only 0.536). |
| **Candidate-set limit** (true precision + Dinkelbach) reported for C2+ and C3, next to the per-slice perfect choice. | fx3: this limit (0.891) is the real ceiling of the selection, not the perfect per-slice choice (0.885). |
| **Fair starts:** GA, SA and PSO start from the DV path. | fx3: started far away, they drew 7–9 false slices. |
| **Beam search** (width 600) as a deterministic baseline. | Review: missing baseline. |
| **Equal tuning:** 6 configurations per stochastic optimiser (the first is the Phase 2 default), seed 0, no nudging, on 10 weakened RUNMC scans (2 per fold) with the out-of-fold score model. Highest mean F is used; if no configuration beats the default by more than 0.0001, the default stays. | Review: every optimiser gets the same tuning effort (replaces irace). |
| **More measures:** HD95 (mm), Dice per gland third, scans below 0.5, MedSAM calls, seconds. | Review: Dice alone hides boundary and apex/base errors. |

**Rule (fx4 final gate):** against each of exhaustive-extent DV, MedSAM2 fair (B3) and MedSAM2 3-key-slice vote, ours must have:
- mean Dice difference ≥ **+0.01**;
- a paired bootstrap 95 % CI above 0;
- better on **≥ 8 of 12** scans.

All three → passed. The score gate (fx1's Rule 2) is computed again; if it fails, fx4's results are labelled exploratory.

**Expectation, written before running:** ours ties exhaustive-extent DV (as in fx3), so the fx4 gate is expected to fail against EE-DV. The question fx4 answers is how far the label-free score with C3 gets toward the C3 limit, and whether it beats MedSAM2.

### fx5 · MedSAM2 prompt search (`notebooks/fx5_prompt_search.ipynb`)

- **Why:** the colony can only win where no exact method exists. Choosing MedSAM2's prompts is such a problem. Prompts interact through propagation, and each try costs a full MedSAM2 run.
- **Search space:** per scan, 5 key slices (15 / 30 / 50 / 70 / 85 % of nnU-Net's prostate) × 2 boxes (nnU-Net box; box of the most stable MedSAM candidate) = up to 10 prompts. A solution is a set of 1–3 prompts on different slices.
- **Judge:** fx1's (or fx4's) saved score model, label-free, not retrained. The answer is the chosen set's MedSAM2 mask inside the window.
- **Budget:** 20 MedSAM2 runs per method and scan. Methods:
  - prompt colony (4 ants × 5 rounds, first try = fair B3 prompt);
  - random search;
  - greedy forward selection;
  - (1+1)-EA.
  - Stochastic methods use 5 seeds.
- **Rule 1:** colony − MedSAM2 fair ≥ +0.01 mean Dice, CI above 0, better on ≥ 8 of 12.
- **Rule 2 (the claim that the colony helps):** colony − random search ≥ +0.01, CI above 0.
- Reported, not gated: greedy, (1+1)-EA, MedSAM2 with 3 prompts at once, and the best tried set by true Dice (a limit).

### fx2b · nnU-Net domain gap (`notebooks/fx2b_domain_gap.ipynb`, CPU)

- Reads B1's `oof_dice.csv` (RUNMC, out-of-fold, real 3D Dice) and `dev_proposer.csv` (12 development scans). Nothing is trained.
- Reports the drop from RUNMC to the new hospitals, using the same kind of model: single fold.
- No gate; it gives the number behind the wording "domain shift, not under-training".

### fx6 · a stronger nnU-Net (`notebooks/fx6_nnunet_strong.ipynb`)

- **Setup:** one model on all 30 RUNMC scans, 100 epochs, in one variant per session: `2d_DA5` (heavy augmentation, run first), `3d_fullres`, or `3d_fullres_DA5`. It is tested on the 12 development scans only.
- **Rule:** "stronger proposer" if its mean development Dice ≥ B1's single-fold mean + 0.05. If so, using it in a later pipeline run is a new decision, logged first.
- **Note:** `nnUNetTrainerDA5_100epochs` is a small subclass written into nnU-Net's package folder. It is untested here, because nnU-Net is not installed locally.

### Still not done, and why

- **Fresh test datasets:** need a team decision and a data check first.
- **A 3D foundation-model baseline** (e.g. SAM-Med3D): its setup could not be checked offline.
- **irace proper:** replaced by the equal-effort tuning above.
- **More development scans:** none are left; every other scan is held out.

### Checks done before handing over (9 December 2026)

- **fx4 and fx5:** run end to end on synthetic scans with stand-ins for the data, MedSAM and MedSAM2, including a scan without MedSAM2 and one where the B3 rule fails.
- **fx2b:** run on fake B1 tables.
- **fx6:** every cell parses; it cannot run locally.

None of these has run on real data. No result above has been seen.

## Entry F4 · 9 December 2026 · results of fx1 (development data only)

Run: Kaggle notebook `pherosam-3d-fixes-notebook-1` (fx1 unchanged), 167 min on GPU, no errors. All 72 scans had MedSAM2's presence score (`object_score_logits`). Run saved as `new_paper/notebooks/fx1_main_runned.ipynb`.

### Part A and settings
- **Bank:** 10,685 outlines from 72 scans (30 RUNMC, 30 weakened RUNMC, 12 development). Development scans have 11.3 candidates per slice on average; 11 of 12 meet the B3 rule.
- **Tuning (Rule 1):** all 27 settings fall within 0.003 Dice of each other on the weakened RUNMC copies (0.9118–0.9148). The simplicity rule therefore chose **κ = 0, w_shape = 0, λ_tr = 0**. The final score is D̂ + 0.1·Smooth. **Reading:** the weakened RUNMC copies are too easy to tell these settings apart.

### Score gate (Rule 2): NOT PASSED, so Part C is exploratory
| Check | Result | Verdict |
|---|---|---|
| 1. F_new(perfect choice) > F_new(old DP path) on ≥ 60 % of scans | 50 % (6 of 12) | FAIL |
| 2. BIDMC Spearman, new vs old | 0.490 vs −0.301 | PASS |
| 3. Dice, DV new vs DP old | 0.785 vs 0.730 | PASS |

**Precision model on the development outlines** (good = precision > 0.5):

| Site | AUC, p̂ | AUC, stability |
|---|---|---|
| All | 0.841 | 0.720 |
| BIDMC | 0.810 | 0.680 |
| BMC | 0.871 | 0.767 |
| HK | 0.940 | 0.766 |

This is the first precision model that clearly beats MedSAM's own confidence; v1.2 and v1.3 were stuck at about 0.72.

### Part C: mean 3D Dice over 12 scans (5 seeds for stochastic methods)
| Method | Dice | BIDMC / BMC / HK | False / missed slices |
|---|---|---|---|
| perfect per-slice choice | 0.900 | 0.836 / 0.938 / 0.924 | – |
| DV, new score (= hybrid without nudging = exhaustive-extent DV) | 0.785 | 0.659 / 0.817 / 0.878 | 3.7 / 1.7 |
| per-slice MMAS (+ nudging), new | 0.784 | 0.657 / 0.817 / 0.878 | 3.7 / 1.7 |
| **hybrid ACO-DP (ours), new** | **0.782** | 0.658 / 0.810 / 0.878 | 3.9 / 1.6 |
| CMA-ES, new | 0.766 | 0.642 / 0.803 / 0.851 | 3.5 / 2.0 |
| old colony (E1), old judge | 0.742 | 0.552 / 0.798 / 0.875 | 5.3 / 1.5 |
| DP, old judge | 0.730 | 0.514 / 0.800 / 0.876 | 5.3 / 1.3 |
| SA / GA / PSO / random search, new | 0.720 / 0.709 / 0.677 / 0.649 | – | 8.0–9.0 false |
| MedSAM2: 3-key-slice vote / cut / fair (B3) | 0.714 / 0.682 / 0.666 | fair: 0.394 / 0.780 / 0.824 | – |
| nnU-Net alone / MedSAM + nnU-Net box | 0.600 / 0.542 | – | – |

**Ours minus other methods** (paired bootstrap CI, Wilcoxon with Holm correction):

| Ours − … | Gain | 95 % CI | Better / worse scans | Holm p |
|---|---|---|---|---|
| exhaustive-extent DV | −0.003 | [−0.006, −0.001] | 4 / 8 | 0.27 |
| MedSAM2 fair | +0.116 | [+0.019, +0.237] | 10 / 2 | 0.145 |
| MedSAM2 vote | +0.068 | [+0.003, +0.159] | 9 / 3 | 0.39 |
| DP, old judge | +0.052 | [+0.002, +0.114] | 9 / 3 | 0.39 |
| GA, SA, PSO, random search | +0.06 to +0.13 | all above 0 | 12 / 0 each | 0.008 |

- **Final gate (Rule 3): NOT PASSED**, because of exhaustive-extent DV. Exploratory in any case, since the score gate failed.
- **Over-optimisation** (best Dice seen on the way − final Dice):

  | Method | Drop |
  |---|---|
  | DV, hybrid without nudging | 0.000 |
  | hybrid (ours) | 0.006 |
  | old colony | 0.010 |
  | GA | 0.032 |

### Honest reading
1. **The new score works as a score.** With it, the exact solver gains +0.055 over old DP (+0.145 at BIDMC). It beats MedSAM2 fair by +0.116 (CI above 0, but not significant after Holm correction). It closes about a third of the gap between old DP (0.729) and the true-precision limit (0.891, fx3).
2. **It is still not correct on half the scans** (gate check 1). BMC Case28 is the clearest loss: DV new 0.782 vs DP old 0.859.
3. **The colony does not win here**, as predicted in F2. Exhaustive-extent DV covers every extent, and box nudging slightly hurts (0.782 vs 0.785).
4. **The tuning gave no signal.** Shape prior, trust region and pessimism are off, so their value is untested.
5. **GA / SA / PSO / random search start far away and draw 8–9 false slices.** fx4's fair starts address this.

### Consequences (no change to the F3 rules)
- **fx4:** expected to tie exhaustive-extent DV again. Its value is C3, the candidate-set limit and the extra measures.
- **fx5:** can start now, using fx1's `fx_score_model.joblib` (settings κ = 0, w_shape = 0, λ_tr = 0).
- **Wording for the paper (development data, exploratory):** "A label-free surrogate-Dice score lifts the exact solver from 0.730 to 0.785 and beats MedSAM2 (0.666); with this score, exact search is sufficient for the per-slice choice."

## Entry F5 · 9 December 2026 · changes to fx4 and fx5 after fx1 (written before either runs)

Neither fx4 nor fx5 has run. These changes follow from fx1 (F4); the F3 rules stand except where changed here. fx2b and fx6 are unchanged.

### fx5: fixed a bias in the judge
- **Problem:** every MedSAM2 outline entered the score with stability = 0 and predicted IoU = 0. In fx1, MedSAM2 outlines carry MedSAM2's own per-slice stability, and the precision model learned from that.
- **Fix:** the multi-prompt MedSAM2 run now also computes the per-slice stability, the same way as B3 and fx1: the share of logits > 1 among logits > −1, maximum over both directions. Both confidence features of each outline now use that value.
- The rules for fx5 are unchanged.

### fx4: three changes
1. **Score settings chosen leave-one-hospital-out on the development scans.**
   - **Why:** fx1's choice on weakened RUNMC gave no signal (all 27 settings within 0.003 Dice).
   - **Rule:** for each hospital, choose κ, w_shape and λ_tr on the other two hospitals. Use the best mean Dice of exhaustive-extent DV on C3, with fx1's tie rule (within 0.005 → simplest). Apply the choice to that hospital's scans.
   - **Unchanged:** the precision model and the Ĝ scale still come from RUNMC only.
   - **Reference:** fx1's RUNMC choice is kept as a reference row.
   - **Also reported:** each hospital's setting and its Dice there.
2. **Score diagnostic** (labels, reference only).
   - **What it does:** per scan, DV is re-solved with (true precision, Ĝ), (p̂, true volume) and (true precision, true volume). Ĝ / true volume is also reported.
   - **Purpose:** to find which guess causes fx1's gate check 1 to fail (6 of 12).
   - **Not a decision rule.**
3. **Primary and secondary claims swapped.**
   - **Why:** fx1 and fx3 both showed the colony ties exact search on per-slice selection.
   - **Primary gate:** the new score's selection method (exhaustive-extent DV, C3, leave-one-hospital-out settings) against MedSAM2 fair (B3), the MedSAM2 3-key-slice vote, and old-judge DP. Each comparison needs:
     - mean ≥ +0.01;
     - a 95 % CI above 0;
     - better on ≥ 8 of 12 scans.
   - **Secondary gate:** the hybrid colony against exhaustive-extent DV, same thresholds. It is expected to fail.
   - **Unchanged:** the score gate (fx1's Rule 2) is computed as before. If it fails, all results are exploratory.

### Checks before handing over (9 December 2026)
- fx4 and fx5 were run end to end again on synthetic stand-ins.
- No real data has been seen.

## Entry F6 · 9 December 2026 · fx6 crash at the start of training, and the fix

**What happened:** fx6 (`VARIANT = "2d_DA5"`, Kaggle notebook `fx6-nnunet-strong-runned`) stopped at `nnUNetv2_train 501 2d all -tr nnUNetTrainerDA5_100epochs` with `KeyError: 'args'`. The inputs were fine: data loading and preprocessing finished. No result was produced.

**Cause:** fx6 writes its own 100-epoch trainer, and that trainer's `__init__` took `*args, **kwargs`. nnU-Net 2.8.1 saves the trainer's arguments by name (`nnUNetTrainer.py`, lines 115–117: it reads the argument names from the child class's `__init__`, then looks each one up). It looked up `args`, which does not exist, and crashed. Only the DA5 variants use this class; `3d_fullres` uses nnU-Net's own `nnUNetTrainer_100epochs`.

**Fix:** the class now lists nnU-Net's argument names (`plans, configuration, fold, dataset_json, device`), copied from nnU-Net 2.8.1's own `nnUNetTrainerDA5_10epochs`. 100 epochs, DA5 augmentation and the F3 rules are unchanged.

**Files:** `fixes/code/build_fx_v2_notebooks.py`, `fixes/notebooks/fx6_nnunet_strong.ipynb` (rebuilt; fx4, fx5 and fx2b came out identical).

### Checks before handing over
- Checked against the nnU-Net 2.8.1 source (the version fx6 installs).
- Local test with a copy of nnU-Net's argument-saving loop: the old class fails with `KeyError: 'args'`, as on Kaggle; the new class works (100 epochs, all 5 arguments saved).
- Not tested: a real nnU-Net training run (nnU-Net is not installed locally). The first minutes of the next Kaggle run will show whether training starts.

**Next:** run fx6 again with the same inputs and the same variant.

## Entry F7 · 9 December 2026 · results of fx5 (development data only)

Run: Kaggle notebook `pherosam-3d-fixes-notebook-5` (fx5 as in F5, with the stability fix), 38.5 min on GPU, no errors. Score model: fx1's `fx_score_model.joblib` (κ = 0, w_shape = 0, λ_tr = 0, Ĝ scale 1.041). About 86 MedSAM2 runs per scan, shared through the cache. The output folder `fx5_prompts/` was not inspected here; numbers come from the notebook's printed output.

### Results (12 development scans, mean Dice)
| Method | Dice | BIDMC | BMC | HK |
|---|---|---|---|---|
| best tried set by true Dice (limit, labels) | 0.781 | 0.649 | 0.824 | 0.869 |
| **prompt colony (ours)** | **0.759** | 0.612 | 0.808 | 0.855 |
| (1+1)-EA | 0.758 | 0.608 | 0.810 | 0.856 |
| greedy forward selection | 0.757 | 0.604 | 0.810 | 0.858 |
| random search | 0.757 | 0.607 | 0.809 | 0.855 |
| MedSAM2, 3 key slices (vote) | 0.714 | 0.530 | 0.786 | 0.826 |
| MedSAM2 fair, cut to window | 0.682 | 0.394 | 0.802 | 0.851 |
| MedSAM2 fair (B3) | 0.666 | 0.394 | 0.780 | 0.824 |
| nnU-Net alone | 0.600 | 0.346 | 0.655 | 0.798 |

- "MedSAM2, 3 prompts at once (30/50/70 %)" shows 0.781, but over **11 scans only**: the set was invalid on one scan. Paired over those 11, colony − it = +0.047 [−0.006, +0.124], better on 7, worse on 4, Holm p 0.81. The missing scan is probably BIDMC Case09 (the numbers fit), but this was not checked against the per-scan file.

### Rules (F3)
- **Rule 1 (colony vs MedSAM2 fair):** +0.093 [+0.008, +0.239], better on 9/12 → **PASSED** (Wilcoxon p 0.034; Holm p 0.24 over the 9 comparisons).
- **Rule 2 (colony vs random search, the colony claim):** +0.001 [−0.002, +0.007], better on 5/12 → **NOT PASSED**.

### Reading
1. **The search method makes no difference.** All four searches lie within 0.002 Dice. With at most 10 prompts, sets of 1–3 and 20 runs, the space is small enough that random search finds sets as good (by the score) as the colony.
2. **The score sets the limit, not the search.** The colony is below the best tried set (by true Dice) on all 12 scans, by 0.022 on average (CI [−0.038, −0.011]).
3. **One failure:** BIDMC Case09, colony 0.002 Dice. The chosen set was one prompt at the 15 % slice (MedSAM box), and the mask missed the prostate. BIDMC is the hospital where nnU-Net fails.
4. **What can be said (exploratory, development data):** "Label-free prompt search with the surrogate-Dice score lifts MedSAM2 from 0.666 to 0.759 on the development scans; the colony is no better than random search on this small space."

### Consequence
- fx5 gives **no** evidence for the colony. The colony claim now rests only on fx4's secondary gate (hybrid vs exhaustive-extent DV), which F5 already expects to fail.
- No change to fx4 follows from fx5.

## Entry F8 · 10 December 2026 · results of fx2b (nnU-Net domain gap, no rule)

Run: `new_paper/notebooks/fx2b-domain-gap-runned.ipynb` (CPU, reads B1's `oof_dice.csv` and `dev_proposer.csv`, trains nothing).

| Where | Scans | Mean Dice | Median | Min | Below 0.5 |
|---|---|---|---|---|---|
| RUNMC, out-of-fold, single fold | 30 | 0.916 | 0.926 | 0.822 | 0 |
| BIDMC, 5-fold ensemble | 4 | 0.346 | 0.325 | 0.000 | 2 |
| BMC, 5-fold ensemble | 4 | 0.655 | 0.669 | 0.458 | 1 |
| HK, 5-fold ensemble | 4 | 0.798 | 0.823 | 0.664 | 0 |
| 12 development, 5-fold ensemble | 12 | 0.600 | 0.699 | 0.000 | 3 |
| 12 development, single fold (mean of 5) | 12 | 0.595 | 0.671 | 0.024 | 3 |

- **Domain gap (same kind of model):** 0.916 → 0.595, a drop of 0.321. With fx2 (plateau), the wording "domain shift, not under-training" is supported.
- **Worst scans:**
  - BIDMC Case09: ensemble 0.008, 22 missed slices.
  - BIDMC Case12: ensemble 0.000, 22 missed slices, window cover 0.000. nnU-Net's window contains none of the prostate.

## Entry F9 · 10 December 2026 · results of fx4 (development data only)

Run: `new_paper/notebooks/fx4-main-v2-runned.ipynb`, outputs in `new_paper/outputs/fx4_outputs/results/fx4_main/`. 156.2 min on GPU, no errors. Ĝ scale 0.981.

### Gates (F3 + F5)
- **Score gate: NOT PASSED** (all results exploratory):
  - check 1: 5 of 12 scans (needs ≥ 60 %), FAIL;
  - check 2: BIDMC Spearman, new 0.171 vs old −0.301, PASS;
  - check 3: DV new 0.786 vs DP old 0.730, PASS.
- **Primary gate** (exhaustive-extent DV, new score, C3, LOHO settings: 0.772): **NOT PASSED**.

  | vs | Gain | 95 % CI | Better / worse | Verdict |
  |---|---|---|---|---|
  | MedSAM2 fair | +0.106 | [+0.025, +0.214] | 11 / 1 | pass |
  | MedSAM2 vote | +0.058 | [+0.010, +0.112] | 9 / 3 | pass |
  | DP old | +0.042 | [−0.025, +0.117] | 8 / 4 | fail |

- **Secondary gate** (hybrid 0.774 vs EE-DV 0.772): +0.002, better on 3/12 → **NOT PASSED**.

### Main numbers (mean 3D Dice, 12 scans)

| Method | Dice | BIDMC / BMC / HK |
|---|---|---|
| candidate-set limit C3 / C2+ | 0.915 / 0.902 | 0.869 / 0.944 / 0.931 (C3) |
| perfect per-slice choice C2+ / C3 | 0.900 / 0.898 | |
| beam search (width 600) | 0.799 | 0.688 / 0.826 / 0.884 |
| DV, RUNMC settings (all zero) | 0.792 | 0.665 / 0.826 / 0.884 |
| DV, LOHO settings | 0.786 | 0.647 / 0.826 / 0.884 |
| MMAS (DV seed); GA, SA (DV start) | 0.786 | |
| PSO (DV start) | 0.785 | |
| hybrid ACO-DP, without nudging / with nudging | 0.775 / 0.774 | |
| exhaustive-extent DV (LOHO) | 0.772 | 0.606 / 0.826 / 0.884 |
| CMA-ES | 0.762 | |
| old colony / DP (old judge) | 0.749 / 0.730 | |
| MedSAM2 vote / cut / fair | 0.714 / 0.682 / 0.666 | |
| random search (+ nudging) | 0.631 | |
| nnU-Net / MedSAM + nnU-Net box | 0.600 / 0.542 | |

- Mean HD95 (mm): DV 11.5, MedSAM2 fair 18.5, DP old 17.3.
- **False slices:** DV 3.2, DP old 5.3.

### Score diagnostic (DV, mean Dice)

| p | G | Dice |
|---|---|---|
| p̂ | Ĝ | 0.786 |
| **true p** | **Ĝ** | **0.914** |
| p̂ | true G | 0.771 |
| true p | true G | 0.914 |

- Ĝ / true volume is 1.085 on average (BMC Case14: 1.80; BIDMC Case09: 1.66).

### Reading
1. **The precision guess p̂ causes almost all the loss.** With the true precision, Dice is 0.914, at the candidate-set limit (0.915). The volume guess is not the problem.
2. **Precision model AUC** (development outlines): 0.857 vs 0.747 for stability; per hospital BIDMC 0.834, BMC 0.890, HK 0.955.
3. **All differences between methods are at BIDMC.** On the 8 BMC and HK scans, every new-score method gives the same Dice.
4. **LOHO tuning hurt.** BIDMC got κ = 0.5, w_shape = 0.05 (chosen on BMC + HK), and DV fell from 0.665 to 0.647 there. BMC and HK stayed at all zero. With 4 scans per hospital, the choice is noise.
5. **Over-optimisation again.** On BIDMC Case09, EE-DV found a higher F than DV (0.357 vs 0.339) but a lower Dice (0.265 vs 0.413), through the shape term.
6. **Equal tuning gave no signal.** Every configuration reached F ≈ 0.99 on the weakened RUNMC scans, so all defaults stayed. The weakened copies are too easy (as in fx1).
7. **Fair starts worked.** GA, SA and PSO from the DV path equal DV, with no extra false slices.
8. **Every nature-inspired method in fx4 except random search uses DV or DP** (as a seed, a start, or the inner solver), so fx4 says nothing about NIC algorithms on their own.

## Entry F10 · 10 December 2026 · results of fx6, variant 2d_DA5 (rule F3)

Run: `new_paper/notebooks/fx6-nnunet-strong-runned(1).ipynb` (after the F6 fix).
- nnU-Net 2.8.1, `2d`, `nnUNetTrainerDA5_100epochs`, fold "all" on 30 RUNMC scans.
- Training took 5.71 h on GPU.
- The data was downloaded from the project's Google Drive link inside the notebook.
- **Only the 12 development scans** were converted and predicted. The code writes only `dev_list` to `imagesTs`; the held-out list is built for counting only.

| Hospital | fx6 2d_DA5 | B1 single fold | B1 5-fold ensemble |
|---|---|---|---|
| BIDMC | 0.367 | 0.361 | 0.346 |
| BMC | 0.816 | 0.646 | 0.655 |
| HK | 0.839 | 0.778 | 0.798 |
| **All 12** | **0.674** | 0.595 | 0.600 |

- **Rule (≥ B1 single fold + 0.05 = 0.645): PASSED.** 0.674 is +0.079 over B1's single fold. "Stronger proposer".
- **Where it helps:**
  - BMC Case14: 0.522 → 0.788;
  - BMC Case28: 0.442 → 0.767;
  - HK Case43: 0.640 → 0.852.
- **Where it does not:** BIDMC is unchanged. Case09 scores 0.077 (18 missed slices) and Case12 scores 0.001 (21 missed slices). Heavy augmentation does not fix BIDMC's two failed scans.
- **False slices:** BMC Case21 has 7 and Case28 has 6. The DA5 model draws past the gland at BMC more often.
- **Next (a new decision, not yet taken):** using this proposer in a pipeline run must be logged first. The variants `3d_fullres` and `3d_fullres_DA5` have not been run.

## Entry F11 · 10 December 2026 · rules for N5 / fx7: a better precision model p̂ (written before running)

**Why:** fx4's diagnostic (F9) shows that the precision guess p̂ causes almost all the loss. DV gets 0.786 with p̂ and 0.914 with the true precision. N5 is the first step of the NIC-only plan (`fixes/NIC_REPORT.md`), because every optimiser depends on the fitness.

**Data (no new MedSAM / MedSAM2 run, CPU only):**
- fx4's saved bank `new_paper/outputs/fx4_outputs/results/fx4_main/bank_outlines.csv`:
  - 16,287 candidate outlines (C3) with fx4's 14 label-free features, true precision and slice Dice;
  - roles: RUNMC 5,786; weakened RUNMC 5,106; development 5,395.
- **Training:** RUNMC + weakened RUNMC rows only.
- **Evaluation:** the 12 development scans (352 slices with candidates, 213 with prostate).
- No held-out or Prostate158 scan is used.
- Notebook: `fixes/notebooks/fx7_precision_model.ipynb` (CPU). It can run on Kaggle with fx4's output attached, or locally from the repository.

**Optimiser-free measures** (no DP, DV or any search is used, so they suit the NIC-only paper):
- **Slice regret** (primary 1; lower is better): on each prostate slice, best slice Dice among the candidates − slice Dice of the candidate with the highest p̂. Mean over the scan's prostate slices, then over the 12 scans.
- **Slice AUC** (primary 2): how well the slice's highest p̂ separates prostate slices from non-prostate slices. Pooled over the 12 scans. It targets false and missed end slices.
- **Reported, no rule:**
  - outline AUC (precision > 0.5);
  - Spearman (p̂, precision);
  - mean |p̂ − precision| (calibration);
  - mean p̂ on non-prostate slices;
  - all per hospital.

**Variants** (all use fx4's settings: 5 bagged `HistGradientBoostingRegressor`, bootstrap over scans, κ = 0):

| Id | Change against V0 | Idea |
|---|---|---|
| V0 | none: fx4's 14 features, regression on precision | baseline (must reproduce fx4's development outline AUC 0.857 within 0.01) |
| V1 | + 6 within-scan rank features (percentile inside the scan of stab, iou_pred, m2_iou_fair, m2_iou_mean, nb_iou, area_ref) | hospital-level shifts cancel |
| V2 | + 4 within-slice features (stab, m2_iou_fair, m2_iou_mean, nb_iou minus the slice's maximum) | helps the choice inside a slice |
| V3 | V0 + isotonic calibration, fitted on out-of-fold RUNMC predictions (B1's 5 folds) | fixes systematic over- or under-estimation |
| V4 | two parts: p̂ = P(slice has prostate) × E[precision \| prostate], with an HGB classifier and an HGB regressor | targets fake end slices |
| V5 | V0, with weakened RUNMC rows weighted × 3 | more weight on proposer failure |
| V6 | V1 + V2 + V4, then V3's calibration | all together |

**Rule (each variant against V0, 12 development scans). A variant passes if all three hold:**
1. Mean slice regret falls by ≥ 10 % of V0's.
2. The paired bootstrap 95 % CI of the per-scan regret difference is below 0.
3. Slice AUC does not drop by more than 0.01.

- **Wilcoxon p-values** over the variants are Holm-corrected and reported.
- **Choice:** among the passing variants, the lowest mean regret. Within 0.002 → the simplest (order V3, V5, V1, V2, V4, V6).
- **If none passes:** N5 is **not passed**. p̂ stays V0, and the next step is harder training data (new weakened copies, which needs a GPU run).
- **Honest limits:**
  - The 3D Dice of a whole path cannot be computed from the bank (outline areas are not saved). The chosen p̂ is tested in 3D in the next GPU notebook (N1), with the pure NIC optimisers.
  - Choosing the best of 6 variants on the same 12 scans is optimistic. The fresh test set is the real check.
  - These rules were written after seeing fx4's summary numbers, but before any variant was trained.

## Entry F12 · 10 December 2026 · results of fx7 / N5 (precision model, development data only)

Run: locally on CPU (about 1 min), `new_paper/notebooks/fx7_precision_model_runned.ipynb`, outputs in `new_paper/outputs/fx7_outputs/fx7_precision/`. Trained on 10,892 RUNMC + weakened RUNMC outlines; checked on 5,395 development outlines.
- **Checks:**
  - V0 reproduces fx4's development outline AUC (0.863 vs 0.857, within 0.01);
  - the synthetic test ran end to end before the real run.

| Variant | Slice regret (lower is better) | Slice AUC | Outline AUC | Spearman |
|---|---|---|---|---|
| V0 fx4's model | 0.349 | 0.861 | 0.863 | 0.552 |
| **V1 + within-scan ranks** | **0.283** | 0.868 | 0.864 | 0.546 |
| V2 + within-slice gaps | 0.348 | 0.862 | 0.866 | 0.557 |
| V3 + isotonic calibration | 0.351 | 0.860 | 0.863 | 0.552 |
| V4 two parts | 0.375 | 0.869 | 0.860 | 0.562 |
| V5 weakened × 3 | 0.352 | 0.861 | 0.862 | 0.549 |
| V6 all, calibrated | 0.359 | 0.877 | 0.865 | 0.569 |

- **F11 rule: PASSED, formally, by V1.**
  - Regret −0.066 (−19 %), CI [−0.108, −0.028].
  - Better on 11 of 12 scans.
  - Holm p 0.029.
  - Slice AUC +0.007.
  - Most of the gain is at BMC (0.381 → 0.245) and HK (0.274 → 0.219); BIDMC barely moves (0.391 → 0.385).
- **No other variant passed.** V2, V3 and V5 change almost nothing. V4 and V6 raise the slice AUC (0.869 / 0.877) but increase the regret.

### Post-hoc check (written after seeing the result, exploratory only)
- **Problem with the F11 measure:** the rule's regret picks the outline with the highest p̂ alone. The real fitness chooses inside a slice by (2p̂ − λ) × area, which favours larger outlines. With the highest p̂ alone, the chosen slice Dice is only 0.54–0.60, against a best of 0.887.
- **Area-weighted check:** the same regret, with the choice by (2p̂ − λ) × `area_ref` (area up to a constant per scan):

  | λ | Regret V0 | Regret V1 | V1 − V0 | Better / worse |
  |---|---|---|---|---|
  | 0.6 | 0.178 | 0.181 | +0.003 | 6 / 6 |
  | 0.8 | 0.195 | 0.200 | +0.005 | 3 / 9 |

- **Reading:** when the choice is made the way the fitness makes it, **V1's gain disappears**. The F11 pass reflects a weak measure (my design error in F11), not a better fitness.
- **Decision:** p̂ stays **V0** for now. V1 is not adopted on this evidence. V0 vs V1 are to be compared in 3D (true path Dice) in the next GPU notebook, with its rule written first.
- **Lesson for later rules:** a fitness check must make choices the way the fitness does, i.e. including outline area and the include/exclude threshold. The bank needs outline areas in pixels for that; fx4's bank has only `area_ref`.

## Entry F13 · 10 December 2026 · rules for fx8 and fx8b (N1–N4 of the NIC-only plan), written before any run

**Goal:** a fair comparison of nature-inspired optimisers on the full problem (one outline or none per slice + continuous box nudges, label-free fitness F), with **no DP, DV or any exact solver anywhere**. Development data only: RUNMC (training, tuning) and the 12 development scans (checks). Held-out scans and Prostate158 are not touched.

### Shared setup (both notebooks)
- **Proposer (N4):** fx6's DA5 nnU-Net map leads on the development scans (search window, MedSAM2 key slices); B1's maps stay as extra candidate boxes. RUNMC keeps B1's out-of-fold maps (training data unchanged).
- **Fallback window (N4):** if DA5's prostate (voxels > 0.5) is smaller than **0.25 × the smallest RUNMC gland volume** (computed from RUNMC labels in the notebook), the lead map becomes a **RUNMC location map**: the typical RUNMC box on the typical RUNMC slices (median relative centre and median length, from RUNMC labels). DA5 is then kept as a second map.
- **Candidates:** C3, as fx4.
- **Fitness:** fx4's new score F with fx1/fx4's RUNMC settings (κ = 0, w_shape = 0, λ_tr = 0, w_smooth = 0.1). The precision model V0 is retrained in the notebook exactly as fx4, on RUNMC + weakened RUNMC only.
- **The bank** now also stores each outline's area in pixels (the lesson of F12).
- **No DP / DV:** `dp_viterbi_idx` is replaced by a function that raises an error, so any hidden use would stop the run.
- **Same start for every algorithm:** the greedy path (on each slice, the option with the highest heuristic p̂; "no organ" scores max(0.02, 1 − MedSAM2 presence)). It is evaluated first by every algorithm.
- **Algorithms (8), all from scratch:**
  1. **ACO (ours)** = MMAS + ACO_R box nudging, slice-by-slice construction, no DP seed;
  2. ACS;
  3. GA;
  4. DE (rand/1/bin);
  5. PSO;
  6. SA;
  7. CMA-ES on a continuous encoding of the whole solution;
  8. random search.
- **Equal tuning:** 6 configurations per algorithm (the first is the default), run once (seed 0, no nudging) at the main budget on 10 weakened RUNMC scans (2 per fold), each with its fold's out-of-fold model. The configuration with the highest mean F wins; it must beat the default by more than 0.0001, otherwise the default stays. Tuning is by F, never by Dice.

### fx8 (N1 + N4)
- **Runs:** 8 algorithms × 5 seeds × 12 scans. Budget **1000 fitness evaluations**. Results at 200 and 600 are read from the best-so-far path of the same runs (anytime view, as in COCO).
- **N1 rule:** ACO − each other algorithm, at 1000 evaluations, on the per-scan seed means:
  - ≥ +0.01 mean Dice;
  - paired bootstrap 95 % CI above 0;
  - better on ≥ 8 of 12 scans.
  - **N1 passes only if this holds against all 7.**
- **Reported with N1, no rule:**
  - Friedman test, mean ranks, Nemenyi critical difference (α = 0.05);
  - Holm-corrected Wilcoxon;
  - results at 200 / 600;
  - anytime curves (F and Dice);
  - over-optimisation (best Dice seen − final Dice);
  - time and MedSAM calls;
  - segmentation references (nnU-Net DA5, MedSAM + proposer box, MedSAM2 fair, MedSAM2 3-slice vote), the greedy path, and the perfect per-slice choice (labels).
- **N4 rule:** the perfect per-slice choice (C3) on BIDMC reaches **≥ 0.868** mean Dice (fx4: 0.818, + 0.05). This measures the candidates and the window, independent of the optimiser. The ACO's BIDMC mean is reported next to it.
- **Time guard:** no new block starts after 11 h. A re-run with the previous output attached resumes and skips finished runs.

### fx8b (N2 + N3 + V0 vs V1)
- **N2 (ablation):** ACO variants, 5 seeds × 12 scans, budget 1000:
  - full;
  - no pheromone (α = 0);
  - no heuristic (every allowed option gets the same heuristic value, γ = 0; changed on 10 December, before any run, after the synthetic test showed that β = 0 makes forbidden options possible, because 0⁰ = 1);
  - Ant System update instead of MMAS (no limits);
  - no ACO_R nudging.
  - **Rule:** a part is kept only if removing it costs ≥ 0.005 mean Dice or ≥ 1.0 mean Friedman rank (among the 5 variants).
- **N3 (robustness, reported, no rule):** all 8 algorithms, 3 seeds × 12 scans, budget 600, with:
  - (a) the learned fitness;
  - (b) the true-Dice fitness (true precision and true volume, labels; an upper-limit test).
  - Reported: Dice under each fitness, the gap, the over-optimisation drop, anytime curves.
- **V0 vs V1 (from F12):** the full ACO with V1 (fx7's within-scan rank features, with ranks taken against the scan's C3 outlines) against V0, same seeds and budget as N2. **V1 is adopted for the final test only if** ACO-V1 − ACO-V0 ≥ +0.01 mean Dice, CI above 0, better on ≥ 8 of 12 scans.

### Stated limits
- Tuning runs without nudging (cost).
- The 200 / 600 results are anytime readouts, not separate runs.
- N4's threshold fraction (0.25) and the location-window rule were chosen by me, not by data.
- I have seen fx4's development results (F9), so these rules are not blind.

## Entry F14 · 10 December 2026 · rules for fx9 (N6, larger MedSAM2 prompt search), written before any run

- **Setup:** the same as fx8 (DA5 proposer with the fallback window, C3, fitness F with V0, settings all zero), development scans only.
- **Prompt space per scan:** 7 key slices (10 / 20 / 35 / 50 / 65 / 80 / 90 % of the lead map's prostate slices) × 3 boxes:
  - the proposer's box;
  - the box of MedSAM's most stable candidate outline;
  - the proposer's box grown by 15 %.
  - That gives up to 21 prompts. A solution is a set of 1–5 prompts on different slices. Its fitness is F of MedSAM2's outline inside the window (as fx5).
- **Methods:** 5 seeds each, **30 MedSAM2 runs per method and scan**. Every method tries the fair B3 prompt first. Sets are cached, but every request is charged.
  - **prompt colony (ours):** MMAS on prompts and set size;
  - GA on sets;
  - (1+1)-EA;
  - simulated annealing;
  - random search.
  - No method is tuned (equal effort: none).
- **Rule:** colony − random search ≥ +0.01 mean Dice with the CI above 0.
- **Reported, no rule:** colony against each other method (Holm-Wilcoxon), Friedman mean ranks, MedSAM2 fair and vote, nnU-Net DA5, and the best tried set by true Dice (labels, a limit).

### F13 / F14 amendment, 11 December 2026: fx8's first Kaggle run stalled (engineering fix, no rule change)

- **What happened:**
  - The first fx8 run on Kaggle (T4 × 2) finished 6 development scans by about 12,300 s (1,215–2,763 s per scan).
  - It then printed nothing more until at least 37,300 s (10.4 h). That's more than 10× a normal scan, and the 7th scan (BMC Case21) is an ordinary one (fx4: 28 slices, 796 s).
  - The Output tab stays empty while a run is still going, so it isn't known yet whether any files were kept.
- **Likely cause (my code, not confirmed on Kaggle):**
  - Every nudged box adds a new MedSAM outline to the scan's problem, together with its IoU and p̂ entries.
  - Nothing was freed, so every finished scan kept all of its outlines (DE, PSO, CMA-ES and random search nudge every slice in every evaluation).
  - The memory grows with every scan.
- **Fix (fx8, fx8b, fx9):**
  - After every single run, the problem goes back to its C3 outlines (`trim`).
  - One log line per algorithm (with RAM and hours).
  - The 11 h guard is checked before every seed instead of before every algorithm.
- **No rule, setting or result definition changes.** MedSAM returns the same outline for the same box, so trimming changes only time and memory. Runs no longer share outlines from earlier seeds, which makes them more independent.
- **What to do with the stalled run:**
  - If its output survives, its 6 scans can be resumed from (same seeds, same code path).
  - If not, fx8 starts again.

## Entry F15 · 11 December 2026 · results of fx9 (N6) and the partial first run of fx8 (N1)

### fx9 (rule F14), finished
Run: `new_paper/notebooks/fx9-prompt-search-large-runned.ipynb`, Kaggle T4 × 2, 147.6 min, no errors. The code is the version before the 11 December memory fix; that fix changes only memory and logging, so the result stands. Numbers come from the notebook's printed output.

- **Proposer (N4 setup):** DA5 leads on 10 scans. On BIDMC Case09 (DA5 prostate 2.5 mL) and Case12 (0.0 mL), the RUNMC location window takes over, as F13 says.
- **Precision model V0:** retrained as fx4; development outline AUC 0.900 (fx4: 0.857; the candidates now come from DA5's window).

| Method (12 development scans) | Dice | BIDMC | BMC | HK |
|---|---|---|---|---|
| best tried set by true Dice (limit, labels) | 0.862 | 0.905 | 0.808 | 0.874 |
| **prompt colony (ours)** | **0.831** | 0.840 | 0.799 | 0.853 |
| random search | 0.827 | 0.830 | 0.800 | 0.851 |
| (1+1)-EA | 0.827 | 0.828 | 0.799 | 0.853 |
| simulated annealing | 0.814 | 0.789 | 0.799 | 0.853 |
| GA | 0.807 | 0.768 | 0.799 | 0.854 |
| MedSAM2, 3 key slices (vote) | 0.802 | 0.793 | 0.791 | 0.822 |
| MedSAM2 fair (B3) | 0.798 | 0.786 | 0.791 | 0.817 |
| nnU-Net DA5 alone | 0.674 | 0.367 | 0.816 | 0.839 |

- **Rule (colony − random search ≥ +0.01, CI above 0):** +0.004 [+0.000, +0.008], better on 6, worse on 5 → **NOT PASSED**.
- **Reported, no rule:**
  - Colony − MedSAM2 fair: +0.033 [+0.005, +0.070], better on 9/12, Wilcoxon p 0.012, Holm p 0.085.
    - Most of it comes from two scans: BIDMC Case12 (0.828 vs 0.618) and HK Case43 (0.828 vs 0.715).
  - Colony − MedSAM2 vote: +0.029 [−0.001, +0.069], 7/5, Holm p 0.93.
  - Colony − GA: +0.024; − SA: +0.017; − (1+1)-EA: +0.004. None is significant after Holm.
  - Friedman p 0.60. Mean ranks: colony 2.46, random search 2.79, (1+1)-EA 3.17, GA 3.17, SA 3.42.
  - Colony − best tried set by true Dice: −0.032 [−0.046, −0.018], worse on 12/12. Over-optimisation is small (0.004).
  - GA and SA fail on BIDMC Case12 (0.592, 0.644); the colony (0.828) and (1+1)-EA (0.826) do not.

**Reading:**
1. **As in fx5, the search method makes little difference.** The colony is first in mean rank, but only 0.004 above random search.
2. **The proposer change (N4) is what helped.** Compared with fx5:
   - colony 0.759 → 0.831, BIDMC 0.612 → 0.840;
   - MedSAM2 fair 0.666 → 0.798 (its key slices now come from DA5 or the location window).
   - So our lead over MedSAM2 fair shrank from +0.093 to +0.033.
   - fx5 and fx9 also differ in prompt space (10 → 21 prompts, sets up to 5) and budget (20 → 30 runs). The two changes are not separated.
3. **The score is still the limit:** the search tried sets worth 0.862 Dice, and the score picked 0.831.
4. **What can be said (exploratory, development data):** "Label-free MedSAM2 prompt search reaches 0.831 mean Dice on the development scans, +0.033 over MedSAM2 with the fair prompt (not significant after Holm). The colony is not better than random search."

### fx8 (rule F13), first run, NOT finished
Run: `new_paper/notebooks/fx8-nic-comparison-runned.ipynb`, Kaggle T4 × 2, code before the memory fix (no `trim`).
- **Tuning:** finished, 2.0 min.
- **Development scans:** finished 6 of 12 (BMC Case12, BIDMC Case05, HK Case42, BMC Case14, BIDMC Case06, HK Case43). It then stalled on the 7th (BMC Case21), as the F13/F14 amendment describes. The results cell did not run, so **N1 and N4 have no verdict yet**.

Seed means over the 6 finished scans (Dice, 5 seeds, budget 1000, no DP/DV):

| Algorithm | Mean (6 scans) | Best on |
|---|---|---|
| SA | **0.837** | 5 |
| ACS (+ ACO_R) | 0.805 | 0 |
| GA | 0.800 | 0 |
| ACO: MMAS + ACO_R (ours) | 0.799 | 1 |
| DE | 0.777 | 0 |
| PSO | 0.775 | 0 |
| CMA-ES | 0.746 | 0 |
| random search | 0.687 | 0 |
| perfect per-slice choice (C3, labels) | 0.938 | – |

- For orientation only: on the same 6 scans, fx4's DV got 0.836 and fx4's hybrid 0.834, with B1 as proposer, so this is not the same setup.
- **N4 so far:** the perfect choice on BIDMC Case05 / Case06 is 0.935 / 0.923. BIDMC Case09 and Case12, the hard ones, are among the missing 6.
- **Outlook (not a verdict):** N1 needs ACO to beat all 7 algorithms by ≥ +0.01. With SA ahead by 0.038 on 5 of 6 scans, N1 is very unlikely to pass.

### Next
- **Resume fx8** with the fixed notebook (`fixes/notebooks/fx8_nic_comparison.ipynb`), with the stalled run's output attached.
  - The old loop wrote `fx8_nic/methods_per_run.csv` after every algorithm, so the 6 finished scans are skipped.
  - Same seeds and code path. The trim fix does not change results.
- If that file is missing, run fx8 from scratch.
- fx8b (N2 / N3 / V0 vs V1) is only needed if the colony does well in fx8. The outlook above says it will not.

## Entry F16 · 11 December 2026 · results of fx8b (N2 ablation, N3 robustness, V0 vs V1), rules F13

**Run:**
- Kaggle T4 × 2, finished in 377 min with no errors and no stop by the time guard.
- The code is identical to `fixes/notebooks/fx8b_nic_ablation.ipynb` (commit 635752e, with the memory fix).
- RAM stayed at 3.8–4.1 GB for the whole run, so the memory fix works.
- Saved as `new_paper/notebooks/fx8b-nic-ablation-runned.ipynb`.
- **Setup checks:**
  - Part A: 72 scans in 8.1 min.
  - Precision model V0: development outline AUC 0.900 (fx4: 0.857).
  - V1: AUC 0.901.
  - Lead map: DA5 on 10 development scans, the location window on BIDMC Case09 (2.5 mL) and Case12 (0.0 mL).

### N2: ablation of the ant colony
Budget 1000, 5 seeds × 12 scans. Friedman p = 1.2e-6, critical difference 1.76.

| Variant | Mean Dice | Mean rank | Dice cost | Rank cost | Part kept by the rule |
|---|---|---|---|---|---|
| ACO full | 0.772 | 2.75 | – | – | – |
| no pheromone (α = 0) | 0.769 | 3.17 | 0.003 | 0.42 | **no** |
| no heuristic (flat p̂, γ = 0) | 0.730 | 4.75 | 0.043 | 2.00 | **yes** |
| Ant System update (no MMAS limits) | 0.769 | 3.25 | 0.004 | 0.50 | **no** |
| no ACO_R nudging | **0.792** | **1.08** | −0.019 | −1.67 | **no** (removing it helps) |

- **By the rule, only the heuristic (p̂) is a part worth keeping.**
- Pheromone and the MMAS limits make no measurable difference.
- Box nudging **lowers** Dice by 0.019 with the learned fitness. This is over-optimisation: the nudges raise F, not the true Dice.

### N3: robustness to the fitness
Budget 600, 3 seeds × 12 scans. Reported, no rule.

| Algorithm | Learned fitness (V0) | True-Dice fitness (labels) | Gap | Over-opt (learned) |
|---|---|---|---|---|
| SA | **0.784** | **0.896** | 0.112 | 0.009 |
| ACO: MMAS + ACO_R (ours) | 0.778 | 0.881 | 0.104 | **0.022** (largest) |
| ACS (+ ACO_R) | 0.777 | 0.895 | 0.118 | 0.016 |
| GA | 0.754 | 0.831 | 0.078 | 0.011 |
| CMA-ES | 0.719 | 0.768 | 0.049 | 0.010 |
| PSO | 0.718 | 0.787 | 0.069 | 0.008 |
| DE | 0.700 | 0.763 | 0.063 | 0.015 |
| random search | 0.640 | 0.686 | 0.046 | 0.008 |

- **Mean Friedman ranks, critical difference 3.03:**
  - learned fitness (p = 7.5e-12): SA 1.92, ACS 2.33, ACO 2.42, GA 3.75, PSO 5.58, CMA-ES 5.83, DE 6.50, random search 7.67;
  - true-Dice fitness (p = 3.3e-14): ACS 1.50, SA 1.92, ACO 2.58, GA 4.08, …
- **SA, ACS and ACO are tied at the top** (rank differences well below the critical difference). All three are clearly better than PSO, CMA-ES, DE and random search.
- **The ant colony is not the best single method, and it over-optimises the most.**
- With the true-Dice fitness every method gains about 0.05–0.12 Dice (the ant colony 0.10). As in fx3 / fx4, **the learned fitness, not the optimiser, is the main limit.**

### V0 vs V1 (full ACO, same seeds and budget as N2)
- V1 − V0 = **+0.014** [0.001, 0.036], p = 0.043, better on 9 of 12 scans.
- **Rule passed: V1 is adopted for the final test.**
- **Caveat:** the lower end of the CI is only 0.001 above zero, so this is a narrow pass. It is the proper test that F12 asked for (true 3D Dice), not fx7's flawed per-slice measure.

### What this means (my reading, not a rule)
- **The method:**
  - A plain ant colony with the p̂ heuristic and **no box nudging** is the best colony variant here.
  - The pheromone adds little on these 12 scans.
  - An honest NIC paper has to say so.
- **The comparison:**
  - The population/trajectory methods that use the heuristic or a good start (SA, ACS, ACO, GA) form the top group.
  - The continuous-encoding methods (PSO, CMA-ES, DE) are clearly worse on this discrete problem.
- **Not decided here:** whether the final method drops nudging. That needs a written rule before the final test. These are development-scan results, and the ablation rule only says which parts to keep.

## Entry F17 · 11 December 2026 · results of fx8 (N1 + N4), complete run (rules F13)

**Run:**
- `new_paper/notebooks/nic-fx8-rerun.ipynb`, the fixed notebook (commit 635752e), Kaggle T4.
- It resumed from the stalled first run (F15): "Resuming from …/fx8-nic-comparison-runned/fx8_nic/methods_per_run.csv".
  - The 6 finished scans, and the ACO, ACS, GA and DE runs on BMC Case21, came from the first run.
  - The rest ran in 236 min, with RAM flat at 4.0–4.5 GB.
- 480 of 480 runs (8 algorithms × 5 seeds × 12 scans), budget 1000.
- Outputs are in `new_paper/outputs/fx8_rerun/results/fx8_nic/`.
- I recomputed the means and the SA − ACO difference from `methods_per_run.csv`; they match `summary.md`.

### Results (12 development scans, seed means)
| Method | Dice | BIDMC | BMC | HK |
|---|---|---|---|---|
| perfect per-slice choice (C3, labels) | 0.919 | 0.879 | 0.946 | 0.933 |
| MedSAM2, 3 key slices (vote) | 0.802 | 0.793 | 0.791 | 0.822 |
| MedSAM2 fair (B3) | 0.798 | 0.786 | 0.791 | 0.817 |
| **SA** | **0.796** | 0.688 | 0.825 | 0.874 |
| ACS (+ ACO_R) | 0.775 | 0.671 | 0.808 | 0.845 |
| **ACO: MMAS + ACO_R (ours)** | 0.772 | 0.674 | 0.802 | 0.841 |
| GA | 0.769 | 0.664 | 0.794 | 0.849 |
| PSO | 0.734 | 0.621 | 0.762 | 0.818 |
| DE | 0.733 | 0.607 | 0.763 | 0.830 |
| CMA-ES | 0.721 | 0.611 | 0.744 | 0.808 |
| nnU-Net DA5 alone | 0.674 | 0.367 | 0.816 | 0.839 |
| random search | 0.651 | 0.551 | 0.633 | 0.770 |
| greedy path (no search) | 0.537 | 0.416 | 0.514 | 0.681 |

### Rules
- **N1 (ACO − each, ≥ +0.01, CI above 0, ≥ 8/12, against all 7): NOT PASSED.**

  | ACO − | Difference | CI | Better / worse | Holm p | Passed |
  |---|---|---|---|---|---|
  | PSO | +0.039 | [+0.024, +0.057] | 12/0 | 0.003 | yes |
  | DE | +0.039 | [+0.021, +0.061] | 11/1 | 0.004 | yes |
  | CMA-ES | +0.051 | [+0.039, +0.065] | 12/0 | 0.003 | yes |
  | random search | +0.121 | [+0.081, +0.166] | 12/0 | 0.003 | yes |
  | GA | +0.003 | [−0.010, +0.019] | 5/7 | 1.00 | no |
  | ACS | −0.003 | [−0.010, +0.005] | 5/7 | 0.68 | no |
  | SA | **−0.023** | [−0.039, −0.010] | 3/9 | 0.028 | no (SA is better) |

- **N4 (perfect choice on BIDMC ≥ 0.868): PASSED (0.879; fx4 0.818).** The candidates on BIDMC are now good enough. ACO's BIDMC mean is 0.674.

### Reported, no rule
- **Friedman** (CD 3.03):
  - at 1000: SA 1.42, ACS 2.83, ACO 3.00, GA 3.08, PSO 5.67, DE 5.75, CMA-ES 6.58, random search 7.67 (p = 4.4e-12);
  - at 200: ACS 1.50, ACO 1.75, SA 3.42, GA 4.33, …
  - So the two colonies lead early (Dice at 200: ACS 0.782, ACO 0.765, SA 0.720). SA overtakes them by 600 (0.781).
- **ACO over-optimises:** Dice 0.774 at 600 → 0.772 at 1000. Over-optimisation 0.021 is the largest of all algorithms (SA 0.011).
- **Time:** ACO, ACS and SA use about 13–15 s per run; PSO, DE and CMA-ES use 56–114 s, because their continuous encodings nudge every slice.
- **BIDMC Case12** (location window): every algorithm gets 0.32–0.42, perfect choice 0.752. fx9's prompt colony reached 0.828 on this scan, MedSAM2 fair 0.618.
- **No algorithm beats MedSAM2 fair here:**
  - SA 0.796 vs 0.798. On BIDMC Case05 / Case06, MedSAM2 fair (0.859 / 0.858) is above every algorithm.
  - Leaving out Case12: SA 0.833, ACO 0.808.

### Reading (together with F15 and F16)
1. **The ant colony is not the best NIC method.**
   - SA is significantly better at the full budget.
   - ACS and GA tie with ACO.
   - ACO is clearly better than PSO, DE, CMA-ES and random search, the continuous-encoding methods, which also cost 4–9× more time.
2. **Early-budget advantage:** the colonies are best at 200 evaluations (rank 1.5–1.75), but not significantly better than SA or GA at CD 3.03.
3. **Same conclusion as fx3, fx4, fx5, fx8b-N3 and fx9:** the learned fitness, not the optimiser, sets the limit.
   - Perfect choice 0.919 vs best search 0.796.
   - With the true-Dice fitness, every method gains about 0.05–0.12 (F16).
4. **Best label-free system on the development scans:** fx9's MedSAM2 prompt search (0.831). The outline-selection system (best: SA 0.796) does not beat MedSAM2 fair (0.798).

## Entry F18 · 12 December 2026 · rules for fx10, the one-shot final test (written before any fx10 run)

**Why:** every fx result so far is on the 12 development scans, which were also used to design the method. The paper deadline was extended, so the frozen method is now tested **once** on scans it has never seen. Whatever comes out is reported.

### Test set
- **The 74 held-out scans** (BMC, BIDMC, HK, I2CVB, UCL, minus the 12 development scans), **minus the 10 that v1.3 trained on**.
  - v1.3's rule (`v13_surrogate_dice_prostate_quick.ipynb` on `phase-2`, read only for this list): the first 2 held-out scans of each hospital, in sorted case order.
  - **Check in the notebook:** the next 2 per hospital must be v1.3's quick-test scans, whose mask files are in the repo (BMC Case02/03, BIDMC Case03/04, HK Case40/41, I2CVB Case02/03, UCL Case27/28). Otherwise the notebook stops.
- **64 test scans:** BMC 24, I2CVB 17, UCL 11, BIDMC 6, HK 6.
  - **I2CVB and UCL** were never used by any fx notebook. Not even their development scans were looked at.
- **Honest status:** no fx notebook has read these scans.
  - The old final test E1 (old method) ran on all 74, and we saw its summary numbers.
  - MedSAM was pre-trained on all six public prostate sources (true for the development scans too).
  - So this is a first test of the **new** method, not a test on data nobody has ever seen.

### Frozen method (nothing is chosen on test data)
- Exactly fx8 / fx9:
  - C3 candidates;
  - DA5 proposer with the fallback window (FALLBACK_FRAC 0.25);
  - fitness F with κ = w_shape = λ_tr = 0 and w_smooth = 0.1;
  - budget 1000 fitness evaluations (fx10a) or 30 MedSAM2 runs per method and scan (fx10b);
  - the same code paths, and no DP/DV anywhere.
- **Precision model: V1**, as F16's rule decided ("V1 is adopted for the final test"). It is retrained in the notebook on RUNMC + weakened RUNMC only.
- **Settings:** fx8's equal-tuning winners, **fixed in the code, not re-tuned**:
  - ACO ρ 0.2, β 2.0;
  - ACS q0 0.5, ρ 0.1;
  - GA population 20, mutation 0.05;
  - DE F 0.5, CR 0.1;
  - PSO 0.7 / 1.5 / 1.5;
  - SA T0 0.01, T1 0.0001.
  - They were tuned with V0, which is stated as a limit.
- **DA5 maps for the test scans:** predicted by fx10_0 with fx6's saved DA5 model (no retraining).

### Notebooks
| Notebook | What | Split |
|---|---|---|
| `fx10_0_test_proposer` | DA5 predictions for the 64 scans. It prints no Dice. | 1 run, GPU |
| `fx10a_nic_test` | NIC benchmark: 3 seeds × budget 1000. Arms: ACO (ours), ACO without nudging, ACS, GA, SA, PSO, DE, random search. Plus references: nnU-Net DA5, nnU-Net B1, MedSAM + DA5 box, MedSAM2 fair, MedSAM2 vote, greedy path, perfect per-slice choice. | 3 shards (SHARD = 0, 1, 2) |
| `fx10b_prompt_test` | MedSAM2 prompt search: prompt colony (ours) and random search, 3 seeds, 30 runs; plus MedSAM2 fair / vote and nnU-Net DA5 | 2 shards (SHARD = 0, 1) |
| `fx10_report` | Merges the shards and applies the rules below | CPU |

- **CMA-ES is left out** (the slowest method, and last but one in fx8). (1+1)-EA, SA and GA are left out of fx10b. Both cuts are for cost: everything must fit in Kaggle GPU time.
- The scans are interleaved across hospitals and split into shards by position (`interleave(TEST_FINAL)[SHARD::N_SHARDS]`).
- Each shard has the 11 h guard and resume.

### Rules (per-scan seed means, n = 64)
**Gate "A beats B":** mean Dice difference ≥ +0.01, paired bootstrap 95 % CI above 0, and A better on ≥ 2/3 of the scans (≥ 43 of 64). This is the development gate (≥ 8 of 12) scaled to 64 scans.

| # | Question | Test | Expected from development |
|---|---|---|---|
| **H1** (main system claim) | Does label-free prompt search beat MedSAM2? | prompt colony − MedSAM2 fair, gate | pass (dev +0.033, 9/12) |
| **H2** (encoding) | Do discrete-choice optimisers beat continuous encodings? | per scan, mean of {SA, ACS, ACO, GA} − mean of {PSO, DE}, gate | pass |
| **H3** (N1 replicated) | Is ACO better than each other algorithm? | ACO − each of SA, ACS, GA, PSO, DE, random search, gate per pair. "ACO is best" only if all 6 pass. | pass vs PSO, DE, random; fail vs SA, ACS, GA |
| **H4** (N6 replicated) | In prompt search, is the colony better than random search? | prompt colony − random search, gate without the 2/3 condition (as N6) | fail |
| **H5** (nudging) | Does dropping box nudging help? | ACO without nudging − ACO, gate | pass (dev +0.019) |
| **H6** (bottleneck) | Is the fitness the main limit? | perfect per-slice choice − the best algorithm (highest mean): mean ≥ +0.05 and CI above 0 | pass (dev +0.12) |

- **Holm-corrected Wilcoxon** p-values are reported over the family H1, H2, H4, H5 and the 6 pairs of H3 (10 tests).
- **Reported, no rule:**
  - every method and reference per hospital, with I2CVB and UCL also shown together ("never-used hospitals");
  - HD95, gland thirds, false / missed slices;
  - Friedman mean ranks with the Nemenyi critical difference;
  - anytime curves (200 / 600 / 1000);
  - over-optimisation;
  - fallback-window scans;
  - time and MedSAM calls.

### What follows from the result
- These numbers become the paper's main results. The 12-scan results become "development".
- **No setting is changed after seeing them.** If a shard crashes, it is re-run with the same code; a crash is the only reason to re-run.
- If H5 passes, the paper may recommend dropping box nudging, but the reported numbers stay those of the frozen arms.

### F18 files and checks before handing over (12 December 2026)
- **Builder:** `fixes/code/build_fx10_notebooks.py`. It imports fx8 / fx9's cells from `build_nic_notebooks.py`, whose `save` calls are now under `if __name__ == "__main__"`. Re-running it gives byte-identical fx8 / fx8b / fx9.
- **Notebooks:** `fixes/notebooks/fx10_0_test_proposer.ipynb`, `fx10a_nic_test.ipynb`, `fx10b_prompt_test.ipynb`, `fx10_report.ipynb`.
- **Inputs:** B1 (`v1-1-taskb1`) and Phase 2 Step 1 (`nic-ph2-step1`) already hold nnU-Net maps, MedSAM embeddings and old U-Net maps for **all 86 test scans**. Their code (on `phase-2`) saves them for every test scan, so only the DA5 maps were missing (fx10_0).
- **Checks done:**
  - every code cell parses;
  - no name is used at top level before it is defined (the only flags are comprehension variables, the same false alarms as in the fx8 / fx9 runs);
  - fx10a / fx10b differ from fx8 / fx9 only in the patches listed in their builder;
  - the test-set code was run on a case list built like the real one: it gives 74 held-out, 10 excluded, 64 test (BMC 24, I2CVB 17, UCL 11, BIDMC 6, HK 6), and shards of 22 / 21 / 21 covering every scan once;
  - `fx10_report` was run end to end on fake shard files made from fx8's output.
- **Not tested:** nothing touched real test data or a GPU. fx10_0 stops at once if v1.3's scan order is not reproduced, or if fx6's saved model is missing.
## Entry F19 · 12 December 2026 · rules for fx11 (reference setup: exact DV vs NIC without nudging, score-error study, consensus, cautious score), written before any run

**Why fx11:**
- fx8 / fx8b ran the NIC algorithms without DV, so we don't know how they compare with the exact method in the same setup.
- fx8b showed box nudging hurts (−0.019), so fx11 drops it.
- The question for the journal paper: on the per-slice choice, can any search beat DV, and how does each one react to errors in the score?
- fx11 also tests two cheap ideas against over-optimisation (consensus output, cautious score).
- **Expectation, stated before the run:** DV ≥ every NIC algorithm on F, and no NIC algorithm beats DV on Dice except by luck. If so, the per-slice choice is DV's job, and the NIC must work on the black-box parts (fx12: ants over MedSAM2 prompts + DV inside).

**Setup (fixed, same as fx8b unless stated):**
- DA5 proposer with the RUNMC location window (F13), C3 candidates.
- **No box nudging** anywhere (`refine=False`), so after Part A everything is CPU work.
- **Fitness: V1** (adopted in F16), κ = w_shape = λ_tr = 0, smoothness 0.1.
- DV = fx4's Dinkelbach + Viterbi.
- **NIC algorithms:** ACO (MMAS, no DP seed), ACS, GA, SA, random search.
  - PSO, DE and CMA-ES are left out: they were clearly worst in fx8, and their position-in-list encoding is disputed.
  - All start from the greedy path. Equal tuning as fx8 (6 configurations, weakened RUNMC, F only), now without nudging in both tuning and runs, and with the out-of-fold **V1** models.
- **Budget:** 1000 evaluations, 5 seeds; readouts at 200 / 600 / 1000.

**Selection data:** every choice (τ, κ, tuning) is made on the **30 weakened RUNMC scans**, with out-of-fold V1 models and RUNMC labels. The 12 development scans are used only to report and to apply the rules below. Held-out scans and Prostate158 are not touched.

### E1: DV vs NIC (12 development scans; reported, no rule)
- Dice, HD95 and F for:
  - DV, the 5 algorithms, the greedy path;
  - the perfect per-slice choice;
  - DV with the true score (true precision, true volume);
  - MedSAM2 fair / vote, DA5 alone.
- NIC − DV comparisons (bootstrap CI, Wilcoxon + Holm).
- **DV optimality check:** the share of NIC runs whose F is higher than DV's F (by more than 1e-6). DV is exact for D̂ alone; with the smoothness term the Dinkelbach steps are a fixed-point scheme, so this is measured, not assumed.

### E2: score-error study (12 development scans; reported, no rule)
- **Fitness:** the true score with noise. Each outline's precision is p + σ·ε, clipped to [0, 1], with ε ~ N(0, 1) **fixed per outline** (like a learned model's error, not new noise at every evaluation). Volume = true volume.
- **Levels:** σ ∈ {0, 0.05, 0.1, 0.2, 0.3}, 3 noise seeds (the algorithm seed equals the noise seed).
- **Methods:** DV and the 5 algorithms. True Dice at 200 / 600 / 1000 evaluations.
- **Reference marker:** V1's real error on the development outlines (std of p̂ − p, and their correlation).
- **What it shows:** how each method's Dice falls as the score gets worse, i.e. who over-optimises.

### E3: consensus output
- **DV-FB (exact consensus):** forward–backward on DV's final linearised chain at temperature τ. Each slice's expected mask is the sum of the outlines weighted by their marginal probability; voxels ≥ 0.5 are kept.
- **Elite consensus for each NIC algorithm:** the 50 best distinct solutions it evaluated, weighted by exp((F − F_max)/τ), voxel vote ≥ 0.5.
- **τ choice:** τ ∈ {0.002, 0.005, 0.01, 0.02, 0.05}, chosen on weakened RUNMC by mean true Dice (DV-FB with κ = 0; for each algorithm, its seed-0 run). Ties within 0.002 go to the smallest τ.
- **Rule E3:** DV-FB is adopted for fx12 if DV-FB − DV ≥ +0.01 mean Dice, CI above 0, better on ≥ 8 of 12.
- **Reported:** each algorithm's consensus − its own best solution, and the best colony consensus − DV-FB (the fair comparison for "does the colony's population help beyond the exact method").

### E4: cautious score
- **κ choice:** κ ∈ {0, 0.25, 0.5, 1.0} (p̂ = mean − κ × spread of V1's 5 bagged models), chosen on weakened RUNMC by DV's true Dice. Ties within 0.002 go to the smallest κ.
- **Rule E4:** if κ* > 0, it is adopted if DV(κ*) − DV(κ = 0) ≥ +0.01 mean Dice on the development scans, CI above 0, better on ≥ 8 of 12. If κ* = 0, there is nothing to adopt.

### Stated limits
- The development scans have been used many times since F9; these results are exploratory.
- E2's noise is independent between outlines. A real model's errors are correlated (e.g. a whole hospital is over-estimated), so E2 is a controlled study, not a copy of V1's errors.
- The weakened RUNMC copies are synthetic damage; choices made on them may not carry over.

### F18 amendment, 12 December 2026: the final test is ON HOLD (team decision, before any fx10 run)

- **Decision:** do **not** run `fx10a_nic_test` or `fx10b_prompt_test` yet.
  - `fx10_0_test_proposer` may run now: it only writes the DA5 maps for the test scans and prints no Dice.
- **Why:**
  - The test scans can be used only once.
  - The method is not frozen yet:
    - fx11 (F19) still has to decide on consensus (E3) and the cautious score (E4), and gives the exact DV reference;
    - fx12 (ants over MedSAM2 prompts + exact DV inside) is the design where a NIC win would be real.
  - If fx10 ran now, the frozen pure-NIC method would take the one look at the test scans, and testing the final method on them afterwards would be a second look.
- **Before fx10 runs, F18 gets a written amendment (still before any test result):**
  1. **A DV arm and a "DV, true score" arm.** The exact method must be in the final table; it costs milliseconds per scan.
  2. **The final method's arm(s)** from fx11 / fx12, if their development rules pass.
  3. **The headline "ours" arm is the best development variant.** fx8b: ACO without nudging; the frozen F18 arms stay in as reported arms.
  4. If cost allows, **SA and GA in fx10b** next to random search.
- **Order:**
  1. fx11 (about 1.5 h, only Part A on GPU);
  2. the fx12 decision and run;
  3. freeze the method, amend F18, run fx10 once.
- **Held-out use:** the held-out scans were already used once by E1 (CLAUDE.md rule). Using them again for fx10 is a team decision; the paper must say so, as F18 already notes.

## Entry F20 · 12 December 2026 · results of fx10_0 and fx11 (rules F18 amendment, F19)

### fx10_0: DA5 maps for the 64 test scans (done; no test result seen)
Run: `new_paper/notebooks/fx10-0-test-proposer-runned.ipynb`, Kaggle T4, 6.8 min, no errors.
- Model: fx6's `nnUNetTrainerDA5_100epochs__nnUNetPlans__2d/fold_all/checkpoint_final.pth` (nnU-Net 2.8.1).
- **Test set reproduced:**
  - 74 held-out scans;
  - 10 excluded: BMC Case00/01, BIDMC Case00/02, HK Case38/39, I2CVB Case00/01, UCL Case01/26;
  - **64 test scans** (BMC 24, I2CVB 17, UCL 11, HK 6, BIDMC 6).
  - The v1.3 quick-test check passed.
- The notebook printed no Dice, only slice counts and median DA5 volumes. **Its output is reused when fx10 runs; it is not run again.**

### fx11: DV vs NIC without nudging, score-error study, consensus, cautious score (development scans)
Run: `new_paper/notebooks/fx11-reference-dv-nic-runned.ipynb` (code identical to `fixes/notebooks/fx11_reference_dv_nic.ipynb`), Kaggle T4, 30.2 min, no errors.
- **Setup checks:**
  - V0 development outline AUC 0.900;
  - V1 0.901;
  - lead map: DA5 on 10 scans, the location window on BIDMC Case09 / Case12 (as fx8).
- **Equal tuning, no nudging:**
  - ACO ρ 0.2, β 2.0;
  - ACS q0 0.7, ρ 0.2 (fx8: 0.5 / 0.1);
  - GA population 20, mutation 0.05;
  - SA 0.01 / 0.0001.

**Selection on 30 weakened RUNMC scans:**
- κ: 0 → 0.9162, 0.25 → 0.9158, 0.5 → 0.9156, 1.0 → 0.9146, so **κ\* = 0**.
- τ for DV-FB: 0.002 (0.9188).
- τ for the elite votes: 0.002 for ACO, ACS, GA and SA; 0.02 for random search.

**E1 (12 development scans, 5 seeds, budget 1000, fitness V1):**

| Method | Dice | BIDMC / BMC / HK | HD95 mean | False / missed slices |
|---|---|---|---|---|
| DV, true score (labels) | 0.930 | 0.910 / 0.946 / 0.933 | 2.7 | 0.0 / 0.3 |
| perfect per-slice choice (labels) | 0.919 | 0.879 / 0.946 / 0.933 | 4.5 | 0.0 / 0.0 |
| SA | **0.814** | 0.720 / 0.837 / 0.884 | 13.7 | 5.6 / 1.3 |
| **DV (exact)** | **0.812** | 0.723 / 0.830 / 0.884 | 12.0 | 3.6 / 1.4 |
| DV-FB consensus (τ 0.002) | 0.809 | 0.720 / 0.822 / 0.883 | 13.1 | 7.6 / 0.1 |
| MedSAM2, 3 key slices (vote) | 0.802 | 0.793 / 0.791 / 0.822 | 17.0 | 8.3 / 0.2 |
| MedSAM2 fair (B3) | 0.798 | 0.786 / 0.791 / 0.817 | 16.6 | 8.2 / 0.2 |
| ACO: MMAS (ours) | 0.797 | 0.727 / 0.808 / 0.855 | 13.4 | 5.5 / 0.7 |
| ACS | 0.791 | 0.705 / 0.815 / 0.854 | 13.4 | 5.5 / 0.7 |
| GA | 0.789 | 0.674 / 0.816 / 0.876 | 15.4 | 7.7 / 0.5 |
| random search | 0.700 | 0.585 / 0.697 / 0.817 | 19.2 | 9.5 / 0.4 |
| nnU-Net DA5 alone | 0.674 | 0.367 / 0.816 / 0.839 | 13.4 | 1.5 / 4.8 |
| greedy path (no search) | 0.594 | 0.485 / 0.586 / 0.711 | 15.9 | 5.5 / 0.6 |

- **DV − each algorithm:**

  | DV − | Difference | CI | Better / worse | Holm p |
  |---|---|---|---|---|
  | GA | +0.024 | [+0.013, +0.037] | 12/0 | 0.002 |
  | ACS | +0.021 | [+0.008, +0.033] | 11/1 | 0.021 |
  | ACO | +0.016 | [−0.004, +0.031] | 11/1 | 0.068 |
  | SA | −0.001 | [−0.012, +0.006] | 8/4 | 0.52 |
  | random search | +0.113 | | 12/0 | 0.002 |

- **DV optimality check:** 0 % of NIC runs reached a higher F than DV. Mean F − F_DV: SA −0.010, ACS −0.029, ACO −0.032, GA −0.032, random search −0.134.
- **Friedman** p = 3.5e-8, CD 2.18. Mean ranks: DV 1.50, SA 2.08, ACS 3.67, GA 3.83, ACO 3.92, random search 6.00.
- **Without nudging the colony improves:** ACO 0.772 (fx8, nudging, V0) → 0.797 (V1, no nudging), the same direction as fx8b's ablation.

**E2 (true score with fixed per-outline noise σ, 3 seeds; Dice at 1000 evaluations):**

| σ | DV | SA | ACS | ACO | GA | random search |
|---|---|---|---|---|---|---|
| 0 | **0.930** | 0.918 | 0.908 | 0.900 | 0.878 | 0.740 |
| 0.05 | **0.916** | 0.908 | 0.854 | 0.858 | 0.873 | 0.741 |
| 0.1 | **0.904** | 0.893 | 0.839 | 0.833 | 0.858 | 0.729 |
| 0.2 | **0.857** | 0.839 | 0.790 | 0.799 | 0.799 | 0.700 |
| 0.3 | **0.780** | 0.769 | 0.756 | 0.731 | 0.729 | 0.662 |

- At 200 evaluations, σ = 0: DV 0.930, ACS 0.897, ACO 0.881, SA 0.834, GA 0.797.
- **V1's real error on the development outlines:** std of p̂ − p = 0.326, correlation with the truth 0.710.

**E3 (consensus): NOT PASSED.**
- DV-FB − DV = −0.004 [−0.009, +0.002], better on 5/12.
- Each algorithm's elite vote − its own best solution: ACO +0.000, ACS +0.002, GA −0.000, SA −0.001 (none significant). Random search is the exception: +0.033 [+0.020, +0.047], 12/0.
- Best colony consensus (ACO) − DV = −0.016 (1/11); − DV-FB = −0.012 (2/10).

**E4 (cautious score): κ\* = 0, so nothing to adopt.**

### Reading
1. **On the per-slice choice, the exact method is as good as or better than every NIC algorithm.**
   - No NIC run found a higher fitness than DV.
   - Only SA reaches DV's Dice (a tie). ACO, ACS and GA are 0.016–0.024 below.
   - This confirms F19's stated expectation.
2. **DV is also the most robust to score errors** (E2, every σ).
   - Even with the perfect score (σ = 0), ACO reaches only 0.900 vs DV 0.930: at budget 1000 the colony does not find the optimum.
   - The colonies lead the other NIC methods at 200 evaluations, but not DV.
3. **Over-optimisation is not fixed by consensus or caution** (E3, E4). The remaining gap (0.81 vs 0.93 with the true score) comes from p̂.
4. **For the paper:**
   - DV is the method for the per-slice choice.
   - The NIC comparison is a benchmark (SA ≈ DV > colonies > GA ≫ random search).
   - NIC methods are only needed where no exact method exists, i.e. MedSAM2 prompt choice (fx9, and the planned fx12).
5. **Next (per the F18 amendment):** the fx12 decision; then amend F18 (DV and DV-true arms, ACO without nudging as "ours"); then run fx10 once with fx10_0's output.

## Entry F21 · 12 December 2026 · rules for fx12 (ants choose MedSAM2 prompts, exact DV inside), written before any fx12 run

**Decision:** Omar, 12 December. Ahmed could not be reached; the F18 amendment named fx12 as the next step, and this entry fixes its rules before it is built or run.

**Why fx12:**
- fx11 showed that on the per-slice choice DV is effectively exact: no NIC run beat its F, and only SA tied its Dice. So a NIC method can only have a real job where no exact method exists: **choosing MedSAM2's prompts**. Every prompt set needs a new MedSAM2 run, and prompts interact.
- fx9 searched prompts but used MedSAM2's outline alone. fx12 lets **each part do what it is good at**:
  - the ants choose the prompt set (black box);
  - MedSAM2's outlines from that set **join the C3 candidates**;
  - **DV** picks one outline (or none) per slice from the larger pool (exact).
- **Expectation, stated before the run:**
  - fx5 and fx9 found colony ≈ random search on prompt choice, so R3 below will probably fail again.
  - R1 (the hybrid beats DV alone) is open: prompts rescued BIDMC Case12 in fx9 (0.828 vs DV 0.439 in fx11).

### Setup (fixed)
- **As fx11:**
  - DA5 proposer with the fallback window;
  - C3 candidates;
  - fitness F with the **V1** precision model, κ = 0, all extras off, smoothness 0.1;
  - no box nudging;
  - DV = fx4's Dinkelbach + Viterbi.
- **Prompt space as fx9:** 7 key slices × 3 boxes = up to 21 prompts; a set has 1–5 prompts on different slices.
- **Budget:** 30 MedSAM2 runs per method and scan. Every method tries the fair B3 prompt first, and every request is charged (cached or not).
- **Fitness of a prompt set S:**
  1. Run MedSAM2 with S. On every window slice where its 3D outline is not empty, it gives one new outline.
  2. **p̂ of each new outline is computed with the scan's C3 candidates as its neighbours and rank base**, before it joins the pool. This is exactly as fx9 and as V1 was trained, so new outlines do not support each other.
  3. The new outlines join the pool, DV solves it, and **F of DV's answer** is the fitness of S.
  4. The pool goes back to C3 before the next set.
  - Ĝ (the volume guess) stays the C3 value.
- **Methods (fx9's code and settings, unchanged, not tuned):**
  - **prompt colony (ours)**;
  - GA;
  - (1+1)-EA;
  - simulated annealing;
  - random search.
  - 5 seeds each, all with the hybrid fitness. MedSAM2 runs are cached per set and shared by every method and seed.
- **Extra arm:** the fx9-style prompt colony (fitness = F of MedSAM2's outline alone), 5 seeds, the same V1 fitness. It answers "does DV inside help prompt search?".
- **References:**
  - DV alone (C3, no prompts);
  - **DV + fair prompt (no search)**, i.e. the first evaluation of every method;
  - MedSAM2 fair / vote;
  - nnU-Net DA5;
  - DV with the true score (labels);
  - the perfect per-slice choice on C3 (labels);
  - the best tried set by true Dice (labels).
- **Data:** the 12 development scans only. Held-out scans and Prostate158 are not touched.

### Rules (12 development scans, per-scan seed means; gate = ≥ +0.01 mean Dice, paired bootstrap CI above 0, better on ≥ 8 of 12)
| # | Question | Test |
|---|---|---|
| **R1** | Does the hybrid beat the exact method alone? | hybrid colony − DV alone, gate |
| **R2** | Does searching prompts beat just adding the fair prompt? | hybrid colony − (DV + fair prompt), gate |
| **R3** | Are the ants better than random search here (N6 again)? | hybrid colony − hybrid random search: ≥ +0.01, CI above 0 (no 8/12 condition, as N6) |

- **Reported, no rule:**
  - colony − GA / (1+1)-EA / SA (Holm-Wilcoxon), Friedman ranks;
  - hybrid colony − fx9-style colony;
  - over-optimisation;
  - MedSAM2 runs and time.

### What fx12 decides (for the F18 amendment, written after fx12 and before fx10)
- **The final "ours" system for the test:**
  - the **hybrid (fx12)** if R1 passes **and** the hybrid colony's mean Dice ≥ the fx9-style colony's;
  - otherwise **prompt search alone (fx9 style)** if its mean > DV alone;
  - otherwise **DV**.
- **Whatever wins**, fx10 will also contain DV, the NIC benchmark in fx11's setup, and the winner's random-search counterpart, so every claim has its baseline on the test scans.

### Stated limits
- The development scans have been used many times; fx12 is exploratory.
- The prompt methods are not tuned (as fx9).
- The fair-prompt start is shared, so all methods begin from the same point.

### F21 files and checks before handing over (12 December 2026)
- **Builder:** `fixes/code/build_fx12_notebook.py` imports fx11 / fx9's cells from `build_nic_notebooks.py`; all other notebooks are rebuilt byte-identical.
- **Notebook:** `fixes/notebooks/fx12_prompt_dv_hybrid.ipynb`.
- **New code:**
  - `CachedRunner`: one MedSAM2 run per distinct prompt set, masks stored compressed;
  - `HybridProblem`: fx9's `PromptProblem` interface, with DV over C3 plus the set's outlines.
  - Everything else is fx11 / fx9 code, unchanged.
- **Checks:**
  - every cell parses, and no name is used at top level before it is defined;
  - `HybridProblem` was tested on a synthetic scan with the real `MaskRec`, `VolumeProblem.rebuild / resolve`, `NewScore`, `build_dv` and `dv_idx` code (taken from the fx11 notebook and builder):
    - after every evaluation, the pool, DV's arrays and the smoothness matrix are restored exactly, and DV alone gives the same F;
    - a good prompt raises F and Dice (0.778 → 1.000);
    - a bad prompt cannot lower DV's F (the pool only grows);
    - one MedSAM2 run per distinct set;
    - the compressed cache returns the same mask.
- **Not tested:** nothing ran on real data or a GPU.

## Entry F22 · 12 December 2026 · results of fx12 (rules F21)

Run: `new_paper/notebooks/fx12-prompt-dv-hybrid-runned.ipynb` (code identical to `fixes/notebooks/fx12_prompt_dv_hybrid.ipynb`), Kaggle T4, 216 min, no errors.
- About 380–434 MedSAM2 runs per scan, shared by all arms.
- Setup checks:
  - V0 AUC 0.900, V1 AUC 0.901 (as fx11);
  - lead map as fx11.

| Method (12 development scans, 5 seeds) | Dice | BIDMC / BMC / HK | HD95 mean | False / missed slices |
|---|---|---|---|---|
| DV, true score (labels) | 0.930 | 0.910 / 0.946 / 0.933 | 2.7 | 0.0 / 0.3 |
| perfect per-slice choice on C3 (labels) | 0.919 | 0.879 / 0.946 / 0.933 | 4.5 | 0.0 / 0.0 |
| best tried set by true Dice (hybrid, labels) | 0.837 | 0.782 / 0.836 / 0.894 | 11.3 | 3.6 / 1.3 |
| **hybrid: prompt colony (ours)** | **0.830** | 0.771 / 0.832 / 0.887 | 11.5 | 3.5 / 1.4 |
| hybrid: random search | 0.829 | 0.770 / 0.832 / 0.887 | 11.5 | 3.5 / 1.4 |
| hybrid: (1+1)-EA | 0.828 | 0.766 / 0.831 / 0.887 | 11.6 | 3.6 / 1.4 |
| fx9-style prompt colony (MedSAM2 outline alone) | 0.828 | **0.833** / 0.798 / 0.852 | 12.7 | 6.0 / 0.2 |
| hybrid: GA | 0.826 | 0.759 / 0.831 / 0.888 | 11.5 | 3.6 / 1.4 |
| hybrid: simulated annealing | 0.823 | 0.750 / 0.831 / 0.889 | 11.6 | 3.6 / 1.4 |
| DV alone (C3) | 0.812 | 0.723 / 0.830 / 0.884 | 12.0 | 3.6 / 1.4 |
| DV + fair prompt (no search) | 0.812 | identical to DV alone | | |
| MedSAM2, 3 key slices (vote) | 0.802 | 0.793 / 0.791 / 0.822 | 17.0 | 8.3 / 0.2 |
| MedSAM2 fair (B3) | 0.798 | 0.786 / 0.791 / 0.817 | 16.6 | 8.2 / 0.2 |
| nnU-Net DA5 alone | 0.674 | 0.367 / 0.816 / 0.839 | 13.4 | 1.5 / 4.8 |

**Rules:**
- **R1: PASSED.** Hybrid colony − DV alone = +0.018 [+0.001, +0.048], better on 9/12 (Holm p 0.24).
- **R2: PASSED**, with the same numbers as R1. DV + fair prompt is identical to DV alone on every scan: the fair prompt's MedSAM2 outline is already a C3 candidate (C2+ includes the B3 fair run). So R2 adds no information beyond R1.
- **R3: NOT PASSED.** Colony − random search = +0.0004 [−0.0004, +0.0013], 6/6. Friedman p = 0.36. Mean ranks: SA 2.50, colony 2.67, random search 2.83, GA 3.42, (1+1)-EA 3.58.
- **Final system by F21's rule:** R1 passed and the hybrid colony (0.830) ≥ the fx9-style colony (0.828), so **the hybrid (fx12)**.

**Reported:**
- Hybrid colony − fx9-style colony = +0.002 [−0.040, +0.033], 8/4.
- Hybrid colony − MedSAM2 fair = +0.032 [+0.005, +0.066], 9/3 (Holm p 0.45).
- Over-optimisation 0.001–0.008. The colony's chosen set is 0.008 below the best set it tried.
- DV used the new prompt outlines on about 5 slices per scan.

**Reading:**
1. **The hybrid helps, but the gain is concentrated.** Most of the +0.018 over DV comes from BIDMC Case12 (DV 0.439 → hybrid 0.622). On the other 11 scans the change is −0.005 to +0.009.
2. **The hybrid and MedSAM2-alone prompt search are good at different hospitals.**
   - Hybrid: BMC 0.832 vs 0.798, HK 0.887 vs 0.852.
   - MedSAM2 alone: BIDMC 0.833 vs 0.771; on Case12, 0.816 vs 0.622. There p̂ still lets DV mix in poor C3 outlines.
   - Overall they tie.
3. **For the third time (fx5, fx9, fx12), the search method does not matter on prompt choice.** All five methods lie within 0.007.
4. **The limit is still the score (p̂):**
   - the chosen set is 0.837 − 0.830 = 0.007 below the best tried set;
   - DV with the true score reaches 0.930.

## F18 amendment 2 · 12 December 2026 · the final test, frozen (written after fx12, before any fx10a / fx10b result)

**Decision:** Omar, 12 December. Ahmed's amendment 1 asked for this step once fx11 / fx12 were done.

**What changed since F18:**
- **fx11:** DV is effectively exact on the per-slice choice; box nudging is dropped.
- **fx12:** the final system is the hybrid.

The F18 notebooks (built before fx11 / fx12, never run on test data, stopped before any output was read) are **replaced**. The test set (64 scans) and fx10_0's DA5 maps are unchanged.

### Notebooks
| Notebook | What | Copies |
|---|---|---|
| `fx10a_nic_test` | **Outline choice, fx11's E1 setup** (V1 fitness, κ 0, no nudging, equal tuning on weakened RUNMC with out-of-fold V1 models, budget 1000, 5 seeds). Arms: **DV**; ACO (ours), ACS, GA, SA, PSO, DE, CMA-ES, random search; "ACO with nudging (fx8 version)" as a reported arm. References: DV with the true score, perfect choice, greedy path, MedSAM2 fair / vote, nnU-Net DA5 / B1, MedSAM + DA5 box. | 2 shards |
| `fx10b_prompt_test` | **The final system, fx12's setup** (hybrid evaluator, 30 MedSAM2 runs per method and scan, 3 seeds). Arms: **hybrid prompt colony (ours)**, hybrid random search, hybrid SA, hybrid GA; the fx9-style prompt colony as a reference. References: DV alone, DV with the true score, perfect choice, MedSAM2 fair / vote, nnU-Net DA5, best tried set. | 3 shards |
| `fx10_report` | Merges the shards and applies the rules below | CPU |

- **Cuts for cost:** (1+1)-EA is left out of fx10b, and fx10b uses 3 seeds instead of 5.
- **Interleaving:** shards are interleaved over hospitals, as before.
- **No results while running:** the shard notebooks print no per-scan Dice of the test scans. The rules are read once, in the report.

### Rules on the 64 test scans (per-scan seed means)
**Gate:** ≥ +0.01 mean Dice, paired bootstrap CI above 0, better on ≥ 2/3 of the scans (≥ 43 of 64). These replace F18's H1–H6.

| # | Question | Test | Development result |
|---|---|---|---|
| **T1** (main) | Does the final system beat MedSAM2? | hybrid colony − MedSAM2 fair, gate | +0.032, 9/12 |
| **T2** | Does the hybrid beat the exact method alone? | hybrid colony − DV alone, gate | +0.018, 9/12 |
| **T3** | Do the ants beat random search on prompts? | hybrid colony − hybrid random search, ≥ +0.01 and CI above 0 | +0.000 |
| **T4** | Discrete choice vs continuous encodings | mean of {SA, ACS, ACO, GA} − mean of {PSO, DE, CMA-ES}, gate | (fx8, with nudging) |
| **T5** | Is ACO better than each other algorithm at outline choice? | ACO − each of the 7, gate per pair; "ACO is the best" only if all 7 pass | fails vs SA |
| **T6** | Does any NIC algorithm beat DV? | each algorithm − DV, gate; plus the share of runs whose F beats DV's | no (fx11) |
| **T7** | Is the score the main limit? | perfect choice − the best of DV and the 8 algorithms: ≥ +0.05 and CI above 0 | +0.105 (fx11) |

- **Holm-corrected Wilcoxon** p-values are reported over T1, T2, T3, T4 and the 7 pairs of T5 (11 tests), and separately over the 8 tests of T6.
- **Reported, no rule:**
  - ACO without − with nudging;
  - hybrid colony − fx9-style colony;
  - the four hybrid methods (Friedman);
  - per hospital, with I2CVB + UCL as "never-used hospitals";
  - HD95, thirds, false / missed slices;
  - anytime curves;
  - over-optimisation;
  - time and MedSAM / MedSAM2 calls.
- **No setting is changed after seeing results.** A crashed shard is re-run with the same code and its own output attached.

### Amendment 2 files and checks before handing over (12 December 2026)
- **Builder:** `fixes/code/build_fx10_notebooks.py`, rebuilt.
  - fx10a = fx11's cells + the test shard.
  - fx10b = fx12's cells + the test shard.
  - fx10_0 is unchanged (byte-identical), as are fx8 / fx8b / fx9 / fx11 / fx12.
  - `build_fx12_notebook.py`'s `save` is now under `if __name__ == "__main__"`.
- **Checks:**
  - every cell parses, and no name is used at top level before it is defined;
  - fx10a differs from fx11 only in the output folder, the shard and test set, the AUC labels, "all 8 algorithms", and the run / completeness cells;
  - fx10b differs from fx12 only in the output folder, the shard and test set, the AUC labels, 3 seeds and four hybrid arms, resume, and the run / completeness cells;
  - the shard notebooks print no per-scan result;
  - `fx10_report` was run end to end on fake shard files with the new layout (2 + 3 shards, 2880 + 960 runs): it reports both parts complete and applies T1–T7.
- **Run notebook added:** `new_paper/notebooks/fx12-prompt-dv-hybrid-runned.ipynb`.

## Entry F23 · 13 December 2026 · fx10c: pictures of the final test (visualisation only, no rule)

- **Why:** the paper needs a qualitative figure. The fx10 test saved scores but not masks.
- **What:** `fixes/notebooks/fx10c_test_figures.ipynb` (builder `fixes/code/build_fx10c_figures.py`).
  - It reuses the frozen fx10a cells unchanged: test set, DA5 + fallback, Part A, score with DV, V1.
  - It recomputes, on 5 test scans, the masks of: DV (ours), MedSAM2 fair, nnU-Net DA5, MedSAM + DA5 box.
  - It draws them against the true outline.
- **The 5 scans**, picked from the fx10 per-scan results (after the test, for display only):
  - I2CVB Case17: our largest gain over MedSAM2;
  - BMC Case07 and HK Case40: typical gains;
  - BIDMC Case04: MedSAM2 better than ours, nnU-Net empty, fallback window;
  - BIDMC Case03: our lowest Dice.
- **Check built in:** the recomputed Dice of every drawn mask is compared with the fx10a per-scan files and printed. A difference above 0.002 prints a warning.
- **Nothing is chosen or changed by this notebook.** The fx10 results are final.

### F23 result (13 December 2026)
Run: `new_paper/notebooks/fx10c-runned.ipynb` (code identical to `fixes/notebooks/fx10c_test_figures.ipynb`), no errors. Outputs in `new_paper/outputs/fx10c_output/results(4)/fx10c_figures/`.
- **Check passed:** all 20 recomputed 3D Dice values (5 scans × 4 methods) equal the fx10 test files (largest difference 0.0000). The pictures show exactly the tested masks.
- **What the pictures show:**
  - **BMC Case07, HK Case40:** all methods close; ours hugs the true outline best (HK: nnU-Net under-segments).
  - **I2CVB Case17:** every baseline misses most of the gland (nnU-Net and MedSAM + box outline a neighbouring structure, MedSAM2 a small part). Ours covers the gland but **over-segments** a large region next to it (Dice 0.684).
  - **BIDMC Case04:** nnU-Net finds nothing (fallback window). Ours and MedSAM2 both spill outside the gland on the middle slice; MedSAM2 is better overall.
  - **BIDMC Case03:** on the middle slice all methods look good. The 3D errors are at the ends: ours chooses "no organ" on an early slice and over-segments a late one. **A middle slice alone can hide 3D errors.**
- **For the paper:** use the 3-slice detail figures, or a row per scan with 3 slices. Also rotate the images: the rectum is on the right, while the usual convention puts it at the bottom. Try `ROT = 3` (90° clockwise) and re-run only the last cell.

## Entry F24 · 14 December 2026 · UA-MOACO: rules written before any UA-MOACO run (development D1–D5, final test P1–P5)

- **Why:**
  - fx10 left **+0.098 Dice** between DV (0.835) and DV with the true score (0.933) on the 64 test scans.
  - The search is not the bottleneck: only 1 of 320 SA runs beat DV's F, and prompts add at most +0.009.
  - The gap is in the **objective**: DV draws 6.03 false slices per scan, and with the true extent alone DV reaches 0.890 (post hoc, offline).
  - UA-MOACO adds the information DV's objective lacks, and searches the trade-off with an ant colony whose every answer is decoded **exactly** by DV. The information it adds:
    - a calibrated per-outline error;
    - 3D appearance coherence (MedSAM embeddings);
    - T2 intensity;
    - the shape prior as its own objective.
- **What it is not:** it does not claim to beat DV on F. DV is exact for F; UA-MOACO's claim is about Dice on new hospitals.
- **Method:** `fixes/UA_MOACO.md` (specification, pseudocode, complexity).
- **Code:**
  - core `fixes/code/ua_moaco_core.py` (SHA-256 `50b3d108e86e…`, checked by every notebook);
  - tests `fixes/code/test_ua_moaco_core.py`: 72 checks, all pass. Among them:
    - core DV = fx10a `dv_idx`, F = `NewScore.parts`, T = `build_dv`, ShapePrior = `shape_term`, each on the real fx10a cells;
    - DV ratio-only = brute force;
    - every heuristic ≤ brute force on small instances;
    - parallel = sequential.

### Data roles (fixed)
- **Source:** 30 RUNMC scans + 30 weakened copies.
  - They train V1, the G scale and the shape prior (as fx10a), and the error model.
  - Their source-scan candidates also train the selector.
- **Development cohort:** 76 shifted scans, the 12 development scans + **the 64 former test scans**.
  - fx10a/b read those 64 on 13 December, so every number on them is **post hoc**. It is reported as development, never as a test.
  - All estimates on shifted scans are **leave-one-hospital-out (LOHO)** over BMC, BIDMC, HK, I2CVB and UCL.
- **Final test: Prostate158** (158 exams, Charité).
  - No fx method has used it, and it is not in MedSAM's training data.
  - It is run **once** (ua2) with everything frozen by ua1, and read once (ua3).

### Fixed settings (no tuning on any shifted scan)
- **Objectives:**
  - F (fx10's, unchanged);
  - LCB: Dice-ratio with (μ − σ_cal)₊;
  - COH: area-weighted leave-one-out cosine of MedSAM appearance vectors;
  - ANAT: −shape_term.
- **J_sc** = F + 0.1·COH + 0.1·ANAT. It is used only for the fixed pick, the slice-level baselines and the exact small instances.
- **σ_cal:**
  - an HGB error model of |precision − μ| on V1's features + μ + spread, trained on source rows with out-of-fold V1;
  - scaled so that 68.27 % of source out-of-fold errors are ≤ σ;
  - floor 0.01.
- **Shift indicator:** u_s = median σ_cal on DV's path / the median of that over the 30 RUNMC scans.
- **θ:**
  - w_coh ∈ {0, .05, .1, .2, .4};
  - z_end ∈ {0, .5, 1, 1.5, 2};
  - z_mid ∈ {0, .5, 1};
  - s_G ∈ {.85, 1, 1.15};
  - first / last slice offset ∈ {free, −2..2}.
- **Colony:**
  - budget 300 evaluations, 10 ants, ρ₀ 0.1 in [0.02, 0.3], τ in [0.1, 1];
  - archive 24 with crowding truncation;
  - local search p 0.5, 6 end operators chosen by probability matching;
  - heuristic "adaptive" (target z* = clip(2(u_s − 1), 0, 2));
  - parent = DV with probability 0.3.
  - All values are in `DEFAULT` of the core and were fixed before any run.
- **Selector:**
  - HGB regression of each archive member's Dice gain over DV, from 27 label-free features;
  - switch if the best predicted gain > margin, else keep DV;
  - margin ∈ {0, .0025, .005, .01, .02, .03}, chosen by inner LOHO (ties → larger margin);
  - trained on UA-MOACO archive members only, then applied unchanged to the random-θ archives.
- **Seeds:**
  - development: UA-MOACO 10, random θ 10, each of 14 ablations 5, slice SA 5 (budget 1000);
  - Prostate158: UA-MOACO 5, random θ 5.

### Development rules (ua1; 76 shifted scans, per-scan seed means, LOHO)
- **D1 (go / no-go):** UA-MOACO + selector − DV: mean ≥ **+0.01** Dice and paired bootstrap 95 % CI above 0.
  - If not met, Prostate158 may still be run only after the team writes the decision here (no silent run).
- **D2:** calibrated coverage at z = 1 on shifted outlines in [0.60, 0.76], and closer to 0.683 than the raw ensemble spread's coverage.
- **D3:** on DV's path, the appearance coherence separates gland slices from false slices with AUC ≥ 0.6.
- **D4:** hypervolume, UA-MOACO − random θ (same budget, decoder and archive): CI above 0.
- **D5:** small exact instances (6 slices around each end of DV's gland, 3 outlines per slice, brute force): the optimality gap of DV, UA-MOACO, random θ and slice SA is reported. No threshold.
- **Also reported:**
  - the 14 ablations (HV and fixed-pick Dice);
  - the coarse grid (487 decodes), the DV fixed point and slice SA;
  - HD95, false and missed slices;
  - the per-hospital table;
  - Friedman / Nemenyi;
  - the archive oracle (labels, a limit).

### Final rules on Prostate158 (ua3; per-exam seed means; Holm over the four tests marked H)
- **P1 (primary, H):** UA-MOACO + selector − DV, all four required:
  - mean ≥ **+0.01** Dice;
  - bootstrap CI above 0;
  - Wilcoxon p_Holm < 0.05;
  - more exams better than worse, sign test p < 0.05.
- **P2 (safety):** HD95, UA-MOACO + selector − DV: upper CI < **+1 mm**.
- **P3 (safety):** exams with Dice < 0.5: UA-MOACO + selector ≤ DV.
- **P4 (colony, H×2):** UA-MOACO + selector vs random θ + the same selector, on Dice; and UA-MOACO vs random θ on hypervolume. Each needs CI > 0 and p_Holm < 0.05.
- **P5 (selector, H):** selector vs the fixed label-free pick (best J_sc): CI > 0 and p_Holm < 0.05.
- **Claims:**
  - UA-MOACO improves on exact DV on a new hospital only if P1, P2 and P3 hold.
  - The colony matters only if P4 holds.
  - Any rule not met is reported as not met, with its numbers.

### Notebooks (builder `fixes/code/build_ua_notebooks.py`)
- **`ua0_p158_da5`** (GPU): fx6's saved DA5 model predicts the 158 exams. No training, no Dice.
- **`ua1_develop`** (GPU): fx10a cells 3–34 verbatim, except:
  - the output folder;
  - the cohort (dev12 + 64, DA5 from fx6 and fx10_0);
  - Part A, which adds the UA descriptors and keeps the RUNMC problems;
  - two AUC labels.
  - Then the new cells: calibration (D2), instances with the DV reproduction check against fx10a's 64 values, D3, the protocol (4 worker processes, resume, 11 h guard), the nested-LOHO selector (D1), measures, the D1–D5 report, and the freeze (`ua_freeze.joblib`: plain sklearn models only; `ua_freeze.json`).
- **`ua2_final_p158`** (GPU): the same frozen cells on Prostate158.
  - B4's loader with DA5 lead and the frozen fallback window;
  - Part A on P158 only;
  - V1, the error model, the selector, U_REF and the shape profiles are loaded from the freeze, not trained;
  - the core's hash is checked against the freeze;
  - nothing is printed per exam.
- **`ua3_report`** (CPU): P1–P5 exactly as written above.

### Checks before handing over (14 December 2026)
- Every code cell parses; no name is used at top level before it is defined (all four notebooks).
- **ua1 → ua2 → ua3 ran end to end on a mock cohort**, with the real fx10a cells and the new cells executed as written. Only data and GPU models were mocked:
  - 35 scans across 5 hospitals + source; 8 mock Prostate158 exams.
  - Results: no errors; core DV = `dv_idx` on every scan; instance Dice = mask Dice on every scan; resume files written; the freeze loaded in ua2; ua3 applied P1–P5.
- **Timing of the protocol** (CPU, measured locally at L = 40, 18 outlines per slice): 40 s per development scan (28 s of it ablations), 10 s per source scan, 6 s per Prostate158 exam. Expected run times:
  - ua1: 1–1.5 h on T4 ×2;
  - ua2: 1–1.5 h;
  - ua0: under 30 min.

## F24 amendment 1 · 14 December 2026 · before any UA-MOACO run (no ua0 / ua1 / ua2 output exists)

Three changes after a critical review of F24. They replace the matching parts of F24; everything else stands.

1. **D3 is now tested where it matters.** The old test compared DV's false slices with *all* gland slices on DV's path. Middle slices are typical, so that test could pass by detecting "end slice" rather than "not gland".
   - **New D3:** on DV's path, coherence AUC ≥ 0.6 for the gland label, using only the false slices and the **true end slices** (first 2 and last 2 gland slices of the path), pooled over the 76 shifted scans.
   - The all-slices AUC and per-hospital AUCs are printed as secondary.
2. **Exhaustive reference for the colony.** The θ space has 5·5·3·3·6·6 = **8100** combinations, so it can be enumerated.
   - **New arm "full theta grid":** every θ decoded exactly around DV's answer, same archive rules. It costs about 11 s per scan, and runs on the development cohort only.
   - **Reported, no threshold:** UA-MOACO vs the full grid on HV, fixed-pick Dice and archive-oracle Dice, plus the evaluations used (300 vs 8101).
   - **Claim rule:** the colony may claim efficiency ("the same front with ~96 % fewer decodes") only if its HV is not below the full grid's (CI upper bound > 0). Otherwise the paper says that enumeration is enough on this θ space.
   - P1–P5 are unchanged.
3. **Disclosure.** The v1.1 pipeline E1 (phase-2 branch) was evaluated once on Prostate158 (DP-old 0.784), and the team saw that number. No fx or UA-MOACO setting used per-exam Prostate158 results. The paper states this next to the final test.

- **Code:** the core now has `full_grid` and `decode_with`, which the new arm uses. Core SHA-256 is now **`e9cd0839343205ed…`** and replaces the F24 value.
  - Tests: 75 checks pass, including "full grid decodes all 8100 θ" and "cached decoding = decode()".
- **Notebooks:** ua1 and ua2 were rebuilt.
  - ua1 has the new D3 cell and the full-grid rows.
  - ua2 has the new core and the disclosure.
  - ua0 changed in one markdown line (the disclosure); its code is identical. ua3 is unchanged.
- **Checks:** order check clean; mock ua1 → ua2 → ua3 ran end to end again without errors.

## Entry F25 · 14 December 2026 · ua1 result: D1 NOT MET → NO-GO; ua2 is not run, Prostate158 stays unread

- **Run:** `ua1_develop`, Kaggle T4 ×2, one version, **98.4 min** (Part A 30.7 min, protocol 61.2 min, selector 0.7 min, measures 3.3 min).
  - Code cells identical to the branch notebook (33 of 33). Core SHA-256 `e9cd0839343205ed…` (= amendment 1). No error in any cell.
  - Protocol complete: 136 of 136 scans, 8,648 runs, 64,946 archive candidates.
  - **DV reproduction:** on the 64 former test scans, core DV = fx10a on 64 of 64 (mean 0.8350, max |diff| 0.0000).
  - Precision models as in fx10a: V0 outline AUC 0.911, V1 0.914 on the development cohort.
- **All numbers below are development numbers on 76 shifted scans (12 development + 64 former test scans, so post hoc), per-scan seed means, LOHO.** Source: the ua1 output folder `ua1_develop/` (`ua_dev_tests.csv`, `ua_per_scan_dev.csv`, `ua_calibration.csv`, `ua_small_exact.csv`, `ua_selector_loho.csv`, `ua_freeze.json`) and the notebook log.

### Rules

| Rule | Result | Verdict |
|---|---|---|
| **D1** UA-MOACO + selector − DV ≥ +0.01, CI > 0 | **+0.0031 [−0.0102, +0.0145]**; better 46, worse 21; Wilcoxon p 0.015; Holm p 0.36; hospital-cluster CI [−0.0105, +0.0132] | **NOT MET** |
| **D2** calibrated coverage at z = 1 on shifted outlines in [0.60, 0.76], closer to 0.683 than raw | **0.636** (raw ensemble spread 0.291); interval ECE 0.070 (raw 0.390) | MET |
| **D3** coherence AUC ≥ 0.6, false slices vs true end slices (DV path: 1,644 slices, 429 false, 304 true end) | **0.720** | MET |
| **D4** UA-MOACO − random θ, hypervolume CI > 0 | **+0.0495 [+0.0343, +0.0650]**, 61 / 15 | MET |
| **D5** small exact instances (gap = brute-force optimum of J_sc − method) | mean gap: DV 0.00058 (optimal on 88 %, 152 instances), UA-MOACO 0.00007 (98.5 %), random θ 0.00001 (98.9 %), slice SA 0.00006 (98.5 %; 456 each) | reported |

### Main comparisons (Dice unless marked)

| Arm | Mean Dice (76) | − DV, 95 % CI | Holm p |
|---|---|---|---|
| DV | 0.8314 | – | – |
| UA-MOACO + selector (D1 arm) | 0.8345 | +0.0031 [−0.0102, +0.0145] | 0.36 |
| random θ + the same selector | 0.8398 | +0.0084 [+0.0006, +0.0171]; cluster CI [−0.0049, +0.0153] | 0.46 |
| UA-MOACO, fixed pick (best J_sc, no selector) | 0.8394 | +0.0080 [+0.0022, +0.0149]; cluster CI [+0.0022, +0.0131]; 46 / 21 | 0.065 |
| full θ grid (8,100 θ), fixed pick | 0.8385 | – | – |
| coarse grid (487), fixed pick | 0.8393 | – | – |
| DV fixed point (coherence) | 0.8323 | – | – |
| slice SA on J_sc, fixed pick | 0.8355 | – | – |
| archive oracle, UA-MOACO (labels; a limit) | 0.8785 | – | – |
| archive oracle, full θ grid (labels; a limit) | 0.8715 | – | – |

- **The selector hurts.** Selector − fixed pick: −0.0049 [−0.0167, +0.0053]. It switches away from DV on 83 % of scans; LOHO mean gain per margin is at most +0.0034 (margin 0 frozen; 4 of 5 held-out hospitals chose 0).
  - On the 12 original development scans (not post hoc): DV 0.8123, fixed pick 0.8363, selector **0.8042**.
- **Per hospital** (DV / fixed pick / selector / archive oracle):
  - BIDMC (10) 0.774 / 0.785 / **0.762** / 0.848;
  - BMC (28) 0.858 / 0.873 / 0.876 / 0.910;
  - HK (10) 0.883 / 0.886 / 0.884 / 0.907;
  - I2CVB (17) 0.757 / 0.759 / 0.756 / 0.814;
  - UCL (11) 0.886 / 0.888 / **0.871** / 0.901.
- **Error type:** HD95 DV 9.82 → selector 8.00 mm (random θ + selector 8.09); false slices per scan 5.64 → 3.44 (3.87). With the true score, DV has 2.41 mm and 0 false slices.
- **Friedman** p 0.004, Nemenyi CD 1.204 over 8 arms. Mean ranks: coarse grid 4.03, UA-MOACO + selector 4.13, random θ + selector 4.16, full grid 4.25, UA fixed pick 4.36, slice SA 4.68, DV fixed point 5.11, **DV 5.28**. Only coarse grid vs DV exceeds the CD.
- **D3, secondary:**
  - On the same end-zone test, μ alone (the existing V1 precision) reaches AUC 0.736 and σ_cal 0.715. So coherence (0.720) passes the rule but adds **no separation beyond the existing signal**.
  - T2 intensity ratio: 0.550; contrast: 0.515.
  - All gland slices (secondary): coherence 0.880.
  - Per hospital, coherence: BIDMC 0.642, BMC 0.773, HK 0.762, I2CVB 0.772, UCL 0.724.
- **D2, per hospital** (coverage at z = 1): BIDMC 0.665, BMC 0.661, HK 0.693, I2CVB 0.577, UCL 0.726. EM scale 1.057.
- **Shift indicator u_s** (median): source 1.01, BMC 1.10, UCL 1.18, HK 1.31, I2CVB 2.04, BIDMC 3.01. U_REF 0.0517.

### Colony vs exhaustive grid (amendment 1 claim rule)

- HV, UA-MOACO − full θ grid: **+0.0332 [+0.0172, +0.0492]**, 55 / 21, with 300 vs 8,101 decodes (1.3 s vs 34.7 s per run on Kaggle). The claim rule's condition (CI upper bound > 0) holds.
- **Why the colony can exceed an exhaustive grid:** the grid decodes every θ once around **DV's** answer. The colony decodes around its **own archive members** (parent = an archive member with probability 0.7, so the coherence prototype and the end zones move), and applies end operators. Its reachable set is therefore larger than the grid's.
  - The paper must say this. The HV gain is **iterated decoding plus local search**, not better sampling of the same 8,100 points.
  - Local search alone accounts for little: the no-LS ablation loses 0.0075 HV.
- **In Dice the colony and the grid tie:**
  - fixed pick +0.0008 [−0.0039, +0.0072], Holm 1.0;
  - archive oracle +0.0070 [+0.0034, +0.0109], Holm 0.36.
- **Allowed wording:** "the colony reaches a larger Pareto front than enumerating the 8,100 θ around DV's answer, with 96 % fewer decodes". **Not allowed:** any Dice claim for the colony over the grid or over random θ.

### Ablations (UA-MOACO − ablation; HV on the four label-free objectives)

- **Clear HV losses when removed** (Holm p ≤ 0.002):
  - exact decoder +0.164;
  - Pareto archive +0.103;
  - coherence +0.086;
  - anatomy +0.062;
  - diversity +0.044;
  - local search +0.0075.
  - Removing an objective lowers HV on that axis by construction, so the coherence and anatomy rows show that those objectives are active, not that they help Dice.
- **No effect:**
  - fixed ρ +0.002;
  - single pheromone +0.002;
  - fixed operators +0.000;
  - neutral / conservative heuristic within ±0.003;
  - "explore" heuristic −0.009 (CI below 0; Holm 0.41).
- **Raw σ: −0.033, not comparable.** That ablation computes LCB with the raw spread, so its own objective values (and its HV) are on a different scale.
- **No uncertainty: +0.013 (Holm 0.07).**
- **Fixed-pick Dice:** no ablation changes it beyond ±0.002 (all Holm p ≥ 0.17), except no exact decoder: +0.0080 [+0.0023, +0.0149], Holm 0.057.
  - **The uncertainty and the shift-aware heuristic do not change Dice.**

### Decision (operator, 14 December 2026)

- **ua2 is not run. Prostate158 stays unread.**
- Reasons:
  1. D1 failed.
  2. Random θ with the same selector matches or beats the colony on Dice.
  3. The selector loses to the fixed pick.
  4. So the expected P1 outcome is a fail, and running it would spend the one-time Prostate158 test on a method that did not pass development.
- Prostate158 is kept for a future method that passes its own pre-registered development rule.
- ua0's DA5 maps (Kaggle output `notebook-ua0`, checked 14 December 2026: 158 exams, no empty map, smallest DA5 prostate 25,651 voxels, no Dice printed) remain available for that.

### What this adds to the paper (development evidence, post hoc, never test)

1. **It confirms fx10's main finding with a stronger reference set.** The colony's archive holds answers worth 0.879 (labels), +0.047 over DV, but no label-free selector reaches them. The error is in the score.
2. **Uncertainty and coherence change the error type.** False slices drop 5.64 → 3.44 per scan and HD95 drops 9.82 → 8.00 mm, with no reliable Dice gain (+0.003; the fixed pick +0.008, below the pre-set +0.01).
3. **The fixed label-free pick beats DV** (+0.0080, cluster CI above 0, Holm 0.065). This is exploratory. It may not be promoted to a primary result, because D1 named the selector arm before the run.
4. **A per-outline error model calibrated on one hospital keeps 0.64 coverage at five new hospitals**, against 0.29 for the ensemble spread (D2).

- **Files:** the ua1 output stays on Kaggle and on the operator's machine. It is not committed (28 MB, including the freeze).
- **Docs updated:** `UA_MOACO.md` § 9, `SIMPLE_EXPLANATION_UA_MOACO.md` ("What ua1 found"), `README.md` (UA-MOACO section), `PAPER_OUTLINE.md` (§ 7 item 6, A4 row, open item 8).
