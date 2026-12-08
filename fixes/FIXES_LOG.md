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
