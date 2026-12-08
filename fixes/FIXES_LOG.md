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
