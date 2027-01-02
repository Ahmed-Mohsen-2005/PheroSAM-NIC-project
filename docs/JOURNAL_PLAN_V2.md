# Journal plan V2: ShiftColony

*24 December 2026. **The only journal plan**: it merges the first plan and V2. Status: approved, on condition of few GPU hours. J0, J1 and J3 passed on 25 December (log entry F28). All later notebooks are built and tested on tiny fake scans only; none has run on real data.*

**Labels:** "measured" = we have the number. "Estimate" = a planning guess. "Proposal" = untested.

## 1. Summary

**Goal:** mean Dice of at least 0.90 on hospitals the system never trained on, with a new nature-inspired contribution.

**Main idea:** an ant colony does not search for the prostate. It searches for **the ways a new hospital can break the model**, builds those "virtual hospitals" from the training scans, and the model trains on them.

**Four parts:**
1. A light first U-Net that finds the prostate, trained on several hospitals.
2. A second stage that looks closely at the cropped prostate (2.5D and 3D), which gives the network a W shape.
3. **ShiftColony**, the new ant colony that generates hard but solvable virtual hospitals. This is the main contribution.
4. An exact Dice decoder. A population algorithm (GSK or DE) tunes its few parameters.

**No plan can guarantee 0.90.** This one tests the cheapest and strongest levers first, and stops early if they fail.

## 2. An important finding about the published 0.90

| Source | Average Dice, train on 5 hospitals, test on the 6th |
|---|---|
| SAML, as quoted by DCA-Net | 0.8716 |
| DCA-Net | 0.8816 |
| Best before Mamba-Sea, as quoted by its authors | 0.8861 |
| Mamba-Sea | 0.9002 |

**The benchmark is easier than our test.** SAML, which created it, keeps **only the slices that contain prostate**, and HCDG says it does the same. Our 0.835 is on the **whole scan**, so it also pays for every false slice outside the gland (6.03 per scan, measured).

When our current system is told the true first and last slice, it scores **0.890** (measured, post hoc, 64 scans, one training hospital). That is close to the benchmark's setting, though not identical.

We will therefore report both protocols, always labelled:

| Protocol | Slices used | Target |
|---|---|---|
| **P1, benchmark** | only slices with prostate | **≥ 0.90**, comparable with published work |
| **P2, whole scan** | every slice, as in a real hospital | **≥ 0.88**, stretch 0.90 |

- P1 uses the labels to choose the slices. The paper must say so.
- Confirmed in Mamba-Sea's text (25 December): it skips test slices without prostate, and measures Dice per 3D scan. It also crops images to the prostate region first; our crop is found automatically.
- Claiming 0.90 without naming the protocol would be misleading.

## 3. What limits us today

| Limit | Evidence (measured) | Part that targets it |
|---|---|---|
| One training hospital | the proposer scores 0.367 on BIDMC development scans | multi-hospital training |
| False slices at the gland's ends | true extent: 0.835 → 0.890 | U3, the 3D network |
| Weak precision estimate | true precision and volume: 0.933 | U2 + U3 |
| Candidate outlines have a ceiling | best per-slice choice 0.932 | extra candidates from q, the average of U2 and U3 |
| Searching harder does not help | six failed attempts | the ants get a different job |

## 4. Approaches considered

| Approach | For | Against | Decision |
|---|---|---|---|
| A. Better NIC search for boxes or slices | simple | failed six times; the exact solver already wins | rejected |
| B. NIC tunes the fitness only (V1 plan) | works in the pilot | gain of only about +0.015 | kept as a small part |
| C. **NIC generates virtual hospitals for training** | targets the real cause, hospital shift; no exact solver exists | GPU cost; must beat random augmentation | **chosen** |
| D. Replace nnU-Net with W-Net or Mamba | easy to explain | not our novelty; W-Net has no evidence under hospital shift (appendix B) | not planned; we only use the W shape |
| E. Several touching organs | ants have a natural job | new data and labels; does not help reach 0.90 | second paper (appendix D) |

## 5. Architecture

```
TRAINING (labels from the training hospitals only)

  training scans ──► ShiftColony (ants) ──► virtual hospitals ──► train U2 and U3

TESTING (no labels)

  scan ─► U1 (whole image) ─► crop ─┬─► U2 (2.5D, sharp) ─┐
                                    └─► U3 (3D)          ─┴─► average = q(x)
                                                                  │
          MedSAM outlines (optional extra candidates) ───────────►│
                                                                  ▼
                                                    score F_w ─► exact decoder ─► 3D mask
```

### 5.1 U1: find the prostate
- A 2.5D U-Net (five neighbouring slices) on the whole image at 256 × 256.
- It only has to find the gland, so it trains quickly.

### 5.2 U2 and U3: draw it precisely
- Both see only the area around the prostate, enlarged. **This is the crop improvement.**
- U2 is 2.5D, for sharp edges. U3 is 3D, for the start and end of the gland. Their average is q(x). **This is the 2D + 3D improvement.**
- Both also receive U1's rough mask. In training we use a **damaged copy of the true mask** instead (moved, resized, taken from a nearby slice, or removed). So U2 and U3 learn to correct mistakes, and no out-of-fold U1 maps are needed. This is what removes most of the training hours.
- **Loss:** Dice + cross-entropy with extra weight near the prostate's edge. **This is the boundary improvement.**
- **Precision:** p̂(M) = mean of q inside M. **Volume:** Ĝ = Σ q(x).

### 5.3 The exact decoder
F_w(M) = 2 Σ_t p̃_t |M_t| / (Σ_t |M_t| + e^g Ĝ) + 0.1·Smooth, solved exactly by our DV.

**New candidates:** we add thresholded versions of q to the MedSAM outlines, so MedSAM's shapes no longer set the ceiling.

**A fact we must be honest about:** for a score built only from q, the best possible mask is simply {q > λ*/2}, where λ* is the best score. No other candidate can beat it on that score. This is close to known results (RankSEG). So MedSAM helps only by (a) giving votes to U2, or (b) adding evidence that q does not contain. The ablation without MedSAM decides whether it stays.

### 5.4 The MedSAM problem
MedSAM was trained on collections that include **all six of our hospitals** (measured, task A1). So no MedSAM result on these six is truly "unseen".
- Every main table has a **MedSAM-free** row.
- If that row is as good, MedSAM is removed from the final method.
- Prostate158 is not in MedSAM's published list, so it remains the clean test.

## 6. The new contribution: ShiftColony

### 6.1 What an ant builds
An ant builds a **chain of 1 to 5 MRI changes**, applied in order. Each step chooses a change and one of 3 strengths:

bias field · contrast curve · noise · blur · thicker slices · resolution change · ghosting · frequency-style change · bright endorectal-coil pattern · field-of-view crop

Order matters: blurring and then adding noise is not the same as the reverse. A chain is therefore a path in a graph, which is what ants are designed for. No change is used twice in one chain, so there are about 7.8 million possible chains, and no useful gradient through the choice of steps.

### 6.2 The new fitness: solvable regret
Ordinary adversarial augmentation rewards *any* damage, so it can destroy the image. We reward damage that **some model can still handle**:

R(s) = mean over scans i of [ max_m D_m(i, s) − mean_m D_m(i, s) ]

- D_m(i, s) is the Dice of model m on scan i after chain s. The pool holds small **specialist** models that did not train on scan i's hospital (section 7). It mixes 2.5D, 3D and a different training seed, because models that fail together would hide useful chains.
- Easy chain: all models do well, so R is near 0.
- Destroyed image: all models fail, so R is near 0.
- **Hard but solvable: some succeed and others fail, so R is high.** These are the useful virtual hospitals.

Because few scans are used, the ants rank chains by a cautious value: R_low(s) = R(s) − c·SE(s).

**The split into three failure types is exact.** 1 − Dice is the sum of three parts: pixels in extra slices, pixels in missed slices, and boundary pixels. R_c is the mean of part c over the models minus part c of the best model, so R_1 + R_2 + R_3 = R.

### 6.3 The modified ant equations
**Three colonies**, one per failure type: extra slices, missed slices, wrong boundary. Each uses only the scans' errors of its own type, so R becomes R_c.

**Choosing the next step** (colony c, from change i to change j):

P_c(j | i) ∝ [τ_c(i,j)]^α · [η(j)]^β · [1 + Σ_{c'≠c} τ_{c'}(i,j)]^(−γ)

The last factor is **repulsion**: colonies avoid each other's paths, so the virtual hospitals stay varied. η(j) prefers mild changes.

**Updating the pheromone:**

τ_c(i,j) ← clip( (1−ρ)·τ_c(i,j) + ρ·Σ_{s ∈ best} w_s·1[(i,j) ∈ s], τ_min, τ_max )

w_s = max(R_low,c(s), 0) / Σ_{s'} max(R_low,c(s'), 0), and no deposit when every value is 0.

**Moving target:** after the model retrains, old pheromone is out of date. We partly reset it:

τ_c ← (1−δ)·τ_c + δ·τ_0, with δ = the share of the archive that is no longer hard

**What is new and what is not:**

| Part | Status |
|---|---|
| Max–min pheromone limits, several colonies | known |
| Adversarial and automatic augmentation | known (AdverIN, AutoAugment) |
| Co-evolving problems and solvers | known in other fields (CEPS, DACE) |
| **Solvable regret as the pheromone signal** | we found no earlier use |
| **Ants building ordered MRI shift chains, with colonies split by failure type** | we found no earlier use |
| **Partial reset driven by how much the model has learned** | we found no earlier use in this setting |

This rests on a few searches. A systematic check comes before writing any "first" claim.

### 6.4 The training loop
1. Train U2 and U3 with standard augmentation.
2. Run the ants against the current models (240 chains in round 1, 120 in round 2, on a fixed sample of 16 scans).
3. Keep an archive of the best chains from all rounds.
4. Fine-tune U2 and U3: 50 % normal scans, 50 % scans changed by archive chains.
5. Repeat steps 2–4 once more. Two rounds in total.

### 6.5 Where GSK fits
GSK tunes 8 continuous numbers: the weights of U1, U2 and U3, a slope, a shift, the smoothing along the scan, the volume scale and the end-slice limit. It maximises the **Dice after decoding**, on real and virtual hospitals.

**Our change to its acceptance rule:** accept y over x only if mean(d) > c·SE(d), where d is the per-scan Dice difference. DE gets the same rule, so the test is fair. If DE wins, we use DE. The pilot gave GSK no advantage, so it is a supporting part and not the headline (appendices A and C).

### 6.6 Theory for the paper
1. The decoder is exact for its score.
2. If the score's error is at most ε for every mask, the decoded mask loses at most 2ε Dice.
3. Solvable regret is zero both for chains that every model solves perfectly and for chains where every model scores 0. This follows from the definition and explains why destroyed images are not rewarded.

## 7. Data and leakage control

**All six hospitals (116 scans) become development data for leave-one-hospital-out testing.** We have already seen them, so we cannot call them an untouched test.

**Three folds for every development step.** Each fold hides two hospitals and trains on the other four:

| Fold | Hidden (test) hospitals | Scans |
|---|---|---|
| 0 | RUNMC + BIDMC | 42 |
| 1 | BMC + HK | 42 |
| 2 | I2CVB + UCL | 32 |

- Every hospital is tested once by a model that never saw it.
- This is **harder** than published work (4 training hospitals instead of 5), so it does not flatter us.
- Only the final system is trained in the published way: 6 runs, each hiding one hospital.

**Specialists for the ants.** Three pairs of hospitals × three model types = 9 short trainings. When fold f is hidden, scans of pair g are judged by specialists trained on the third pair g'. So the ants never use a hidden hospital, and no model judges its own training scans.

**The archives can be reused.** The colony of fold f never saw either of its two hidden hospitals, so its chains are also clean for both of the final runs that hide one of them. We need 3 colonies, not 6.

**No model selection on hidden hospitals.** Training length is fixed, and the last averaged weights are used.

**Prostate158:** used once, at the very end, with everything frozen. The old E1 pipeline ran on it once, which the paper will disclose.

**Also in J0:** look for duplicate patients across hospitals, and record each hospital's labelling style.

## 8. Experiments and gates

Rules are copied into `journal/LOG.md` before each run (J0, J1 and J3 are there already, entry F27). "CI" is a 95 % paired bootstrap interval. Every table shows P1, P2, HD95, false and missed slices, and all six hospitals separately.

| Step | Question | Runs | Pass rule | If it fails |
|---|---|---|---|---|
| **J0** data and protocol | Is the setup correct? | CPU | published slice rule confirmed; no leakage; metric tests pass | fix first |
| **J1** W-Net baseline | Is the light network good enough? | U1, U2, U3 on 3 folds; **one** nnU-Net on fold 0 as a quality check | (a) P1 hospital mean **≥ 0.87**; (b) on fold 0, W-Net ≥ nnU-Net − 0.01 in P2 | (a) improve the network first; (b) use nnU-Net in its place and accept the extra hours |
| **J3** second stage | Does the W help? | none: read from J1's outputs | U2+U3 − U1 **≥ +0.01** in P2, CI above 0 | keep U1 alone; attach the ants to it |
| **J4** ShiftColony (**the key test**) | Do the ants beat other ways of choosing shifts? | 6 arms, 3 folds, 2 seeds, **short fine-tuning** from one shared start | ours − random chains **≥ +0.01** in P2, CI above 0, better in at least 4 of 6 hospitals | the main contribution fails; see section 10 |
| **J5** full system | Do we reach 0.90? | winning recipe, 6 leave-one-hospital-out runs; decoder tuning | **P1 ≥ 0.90** and P2 ≥ 0.88 | report the real number; choose the venue to match |
| **J6** external test | Does it hold on new data? | one frozen model, once | ours − nnU-Net: CI above 0 | reported as it is |

*(J2, the 15 nnU-Net models, was removed to save time.)*

**The six arms in J4** (same number of chains, same training time):
1. no extra shifts (only the W-Net's standard image changes)
2. random chains (a fresh one every time)
3. Bayesian search (TPE)
4. genetic algorithm
5. standard MMAS with "damage" as the reward
6. **ShiftColony**

Arm 6 against arm 5 tests our equations. Arm 6 against arm 2 tests whether searching matters at all.

**Ablations of ShiftColony:** no solvable regret; no repulsion; one colony; no reset; no cautious ranking; one round instead of two.

**System ablations:** no MedSAM; no U2; no thresholded candidates; simple 0.5 threshold instead of DV; fixed w; GSK vs DE vs CMA-ES vs a gradient fit.

**Outside baselines:** nnU-Net 2D on the same 3 folds (compared with **our 3-fold result**, so both train on the same hospitals), MedSAM2 from its saved runs, and published numbers under P1, marked "as reported". A re-run of a published method is added only if there is time; reviewers may ask for it.

**Statistics:** paired Wilcoxon with Holm correction, a scan-level bootstrap and a hospital-level bootstrap. With six hospitals, the hospital-level interval will be wide, and we will say so.

## 9. Where the Dice should come from

| Lever | Why we expect help | Confidence |
|---|---|---|
| Training on several hospitals | removes the largest known weakness | high |
| Averaging 2.5D and 3D models | they make different mistakes | medium–high |
| Cropping around the prostate | sharper edges, fewer distractions | medium–high |
| The P1 protocol for benchmark comparison | removes false slices from the metric | certain, but it is a protocol and not an improvement |
| Correcting a rough mask (U2, U3) | sees the image and the neighbouring slices | medium |
| ShiftColony | trains on the failures themselves | **unknown; this is the research question** |
| Decoder tuning | about +0.015 in the pilot | medium, small |

**Honest outlook:** P1 ≥ 0.90 looks realistic but is not certain. P2 ≥ 0.90 is a hard target. J1 will tell us early, before the expensive steps.

**Legitimate ways to push further, if J5 is just short:** a larger nnU-Net preset, longer training, two models per network, or more public training scans. Extra data goes in a separate table, because it breaks the comparison with published work.

**Not allowed:** dropping difficult scans, choosing settings on the hospital being tested, reporting only the best seed, or mixing P1 with P2.

## 10. If a gate fails

| Result | Paper we can still write |
|---|---|
| J4 passes, J5 below 0.90 | the ShiftColony method paper, with a smaller performance claim |
| J4 fails, J5 passes | a medical-imaging paper: W-Net + exact decoder; the ants become an honest negative result |
| Both fail | the current paper, plus the lesson on where NIC does and does not help |

## 11. Kaggle notebooks and GPU time

All notebooks are in `journal/notebooks/`. No session should need more than about 7 hours (estimate); Kaggle's limit is 12. Exact rules: log entries F29-F32, F35 and F37. **J5c is done and passed (P1 0.9076, P2 0.8811; F48); J6 and J7 are done; the final test against nnU-Net on Prostate158 did not pass (F50).** J4 is finished: the ants did not beat random chains, so J5 uses random chains and `j4e` is skipped (F46). N1-N3, J5a, J5b, J5d, J5e and `a1` are done too (F44-F47). Still to run: J6a-c, J7. J1c and the first J4a are done (F33, F34).

| # | Notebook | Content | Add as Input | Accelerator | Kaggle hours |
|---|---|---|---|---|---|
| – | `j0`, `j1` | **done** | – | – | measured: W-Net 2.4, nnU-Net 5 |
| 1 | `j1c_thickness` | reads thin slices with a step; picks the base models | J1 run 3 | T4 x2 | ~2.5 |
| 1b | `j1d_mirror` | corrects the mirror direction (F35). **Done: not adopted, J1c stays (F38).** J4 still uses the J1d output as input | J1c | T4 x2 | 2.3 (measured) |
| 1c | `m1_headroom` | measures how much better fusion could be, and whether the search is hard (F37); no training. **Done: room +0.0275, but random search is enough, so no new NIC search for fusion (F39)** | J1c | T4 x2 | ~0.5 |
| 1d | `m2_score` | trains a label-free score: GSK, DE and CMA-ES against random search, squared error, smoothed gradients and trees (F40). **Done: no trained score beat the plain average, so no new NIC algorithm (F41)** | J1c | T4 x2 | 0.5 (measured) |
| 2 | `j4a_specialists` | nine small judges for the ants; done (F34) and stays valid (F38) | J1d | T4 x2 | 0.5 (measured) |
| 3 | `j4b_ants_seed0` | six arms, three folds, seed 0 | J1d, J4a | T4 x2 | ~4-6 |
| 4 | `j4c_ants_seed1` | the same with seed 1 | J1d, J4a | T4 x2 | ~4-6 |
| 5 | `j4d_decision` | **do the ants win?** Chooses the chains for J5 | J1d, J4b, J4c | None | minutes |
| any | `a1_ablations` | what every part of the W-Net gives (F43) | J1c | T4 x2 | ~7-9 |
| any | `n1_choose_cells` | choosing touching cells: exact against NIC (F42) | none | None | ~1 |
| any | `n2a_evolve` | evolving a filter program against random search and annealing (F42) | none | None | ~3-7 (CPU) |
| after n2a | `n2b_decision` | small U-Net rival and the N2 decision (F42) | N2a | T4 x2 | ~0.7 |
| any | `n3_shrink` | shrinking a network: NIC against random and the standard rules (F42) | none | T4 x2 | ~2-4 |
| 6 | `j4e_ablations` | only if J4 passes | J1d, J4a, J4b | T4 x2 | ~5-7 |
| 7 | `j5a_final_part1` | final system: hide RUNMC, BMC, I2CVB | J4d | T4 x2 | ~3-4 |
| 8 | `j5b_final_part2` | final system: hide UCL, BIDMC, HK | J4d | T4 x2 | ~3-4 |
| 9 | `j5c_decision` | **do we reach 0.90?** Fusion tuning | J4d, J5a, J5b | T4 x2 | ~1 |
| any | `j5d_nnunet_fold1`, `j5e_nnunet_fold2` | nnU-Net baseline, two separate runs | none | T4 x2 | ~6 each |
| 10 | `j6a_train_final` | final model on all six hospitals | J4d | T4 x2 | ~1.5 |
| any | `j6b_nnunet_final` | nnU-Net on all six hospitals | none | T4 x2 | ~7 |
| 11 | `j6c_final_test` | **Prostate158, once**, after the freeze | J5c, J6a, J6b | T4 x2 | ~1.5 |
| 12 | `j6d_look` | where we lost on Prostate158; exploratory, changes nothing (F52) | J6c | None | ~0.3 |
| 13 | `j5f_seed1`, `j5g_seed2` | the final system with two more seeds (F51), two separate runs | J4d | T4 x2 | ~5.5 each |
| 14 | `j7_report` | tables and figures; run it again after J5f and J5g | whatever is ready | None | minutes |

**Still to run (2 January 2027): only `j6e_once`** (input J6c, no GPU, a few minutes; rule F54). J6d, J5f, J5g and J7 are done (F53).

**Changed while building** (all logged before any run): MedSAM is left out of the final method; the random arm draws a fresh chain every time, which makes it harder to beat; half of the ants do a local search around their colony's best chain; the fusion has 8 numbers instead of about 15.

**Where the saving comes from:**

| Change | Effect on quality |
|---|---|
| 3 folds instead of 15 pairs during development | the final result still uses the full published protocol |
| Light W-Net instead of nnU-Net for our own models | **a real risk**, so J1 checks it against one nnU-Net |
| Damaged masks instead of out-of-fold U1 maps | removes a whole set of trainings; no leakage |
| Short fine-tuning in J4 instead of full training per arm | the same for every arm, so the comparison is fair |
| Image changes done on the GPU, two jobs at once on T4 x2 | none |

- The only measured time is 5.7 h for one nnU-Net. All other hours are guesses. The smoke mode prints a real projection before you spend anything.
- **Two improvements are not included:** the larger nnU-Net (ResEnc) and 250 epochs. They cost the most and their gain is the least certain. They stay as a last push if J5 is just short of 0.90.

## 12. Timeline and venue (estimate, one Kaggle account)

| Weeks | Work |
|---|---|
| 1 | J0, J1, literature check → **first decision** |
| 2 | J4 → **second decision** |
| 3 | J5, ablations |
| 4 | freeze, then J6 once |
| 4–7 | writing |

**Venues:** *Neural Computing and Applications* or *Soft Computing* if J4 and J5 pass; *Memetic Computing* if J4 is the strongest result; *Medical Image Analysis* or *IEEE TMI* only if P1 clearly beats 0.90 **and** Prostate158 confirms it.

## 13. Contributions, if the gates pass
1. **ShiftColony:** an ant colony that generates hard but solvable virtual hospitals, with a new pheromone signal.
2. **A light W-shaped network** (find, then correct in 2.5D and 3D) joined to an exact Dice decoder.
3. **A noise-aware acceptance rule** for population algorithms that tune a segmentation score from few scans.
4. **A careful evaluation:** six hospitals, two clearly separated protocols, a MedSAM-free arm and one external test.

**Working title:** *ShiftColony: Ant-Colony Generation of Solvable Virtual Hospitals for Generalisable Prostate MRI Segmentation*

## 14. What was approved
1. Training on several hospitals; the six hospitals become development data.
2. The main NIC contribution is ShiftColony. GSK is a supporting part.
3. 0.90 is claimed under P1, with P2 always shown next to it.
4. The extra improvements: cropping, 2D + 3D, varied models for R, edge-weighted loss.
5. As few GPU hours as possible at the same quality.

**Built now:** `j0_data_protocol` and `j1_wnet_baseline`. J1 decides whether the rest is worth the GPU time.

## Appendix A. The pilot: NIC tunes the score (measured, post hoc)

**Question:** if NIC tunes the fitness parameters to maximise the Dice *after* DV, does an unseen hospital improve?

**Setup:** 17 parameters on top of the V1 precision model; ratio-only DV (the outline overlaps were not saved, so no smoothness term); 3000 evaluations; 3 seeds; 76 shifted scans (12 development + the 64 former test scans). **All numbers are post hoc development numbers.** Files: `fixes/pilot_fitness_learning/`.

**Leave one hospital out (train on the others):**

| Method | Dice | vs V1+DV on the same training data |
|---|---|---|
| V1 + DV | 0.8138 | – |
| Same 17 parameters, trained by MSE | 0.7549 | −0.059 [−0.080, −0.040] |
| Random search | 0.8247 | +0.011 [+0.002, +0.022] |
| GSK | 0.8276 | **+0.014 [+0.005, +0.025]**, 52 better / 24 worse |
| DE | 0.8290 | **+0.015 [+0.007, +0.024]**, 51 / 25 |
| GSK, robust objective | 0.8273 | +0.014 [+0.004, +0.024], 57 / 19 |
| DE, robust objective | 0.8288 | +0.015 [+0.008, +0.023], 55 / 21 |
| Our first modified GSK (DS-GSK) | 0.8280 | +0.014 [+0.005, +0.025], 59 / 17 |
| True precision and volume (labels) | 0.9325 | +0.119 |

**Train on RUNMC only:** no reliable gain. GSK −0.007, DE −0.004, and robust DE +0.005 [+0.000, +0.010].

**What it means:**
1. **The idea has a signal.** Every evolved fitness beat its own baseline on unseen hospitals, with hospital-level intervals above zero for GSK, DE and DS-GSK.
2. **The gain is small:** about 0.015 of a 0.119 gap. The current features limit it, so new information is needed (sections 5 and 6).
3. **It needs several training hospitals.** One hospital is not enough.
4. **The absolute level barely moves.** V1 trained on RUNMC only scores 0.8244 on the same scans. The evolved multi-hospital fitness is only +0.003 to +0.005 above that, and those intervals include zero.
5. **Changing the GSK equation did not help.** DS-GSK − robust GSK = +0.0007 [−0.002, +0.003]. We must not claim a new optimiser from this.
6. Eight variants were compared on the same scans without correction, and the MSE baseline is simple. This justifies an experiment, not a claim.

## Appendix B. W-Net: what the papers support

| Paper | What it is | Useful here? |
|---|---|---|
| [Xia & Kulis 2017](https://arxiv.org/abs/1711.08506) | two U-Nets as an unsupervised autoencoder, natural images | No |
| [Chen et al. 2018](https://arxiv.org/abs/1807.04459), Bridged U-Net | two linked U-Nets, **prostate MRI** (PROMISE12) | Closest. 89.56 vs 86.73 for a plain U-Net on only 5 validation scans; no nnU-Net comparison; no hospital-shift test |
| [Galdran et al. 2020](https://arxiv.org/abs/2009.01907), Little W-Net | second U-Net sees the image + the first output, retinal vessels | **Best pattern for our second stage.** Small gain over U-Net (+0.4 Dice on DRIVE) |
| [nnU-Net Revisited 2024](https://arxiv.org/abs/2404.09556) | careful benchmark | many claimed gains over U-Net vanish against a well-tuned one |

**Decision:** no published W-Net replaces nnU-Net. We borrow only the W shape: find, then correct.

## Appendix C. GSK: the base algorithm

**Base GSK** (Mohamed, Hadi and Mohamed). Every dimension is updated in one of two ways:
- **Number of junior dimensions:** D_junior = D·(1 − G/G_max)^K. The rest are senior.
- **Junior:** x_i + k_f[(x_better − x_worse) ± (x_random − x_i)], using the nearest neighbours in rank.
- **Senior:** x_i + k_f[(x_best-group − x_worst-group) ± (x_middle − x_i)].
- **Usual settings:** k_f = 0.5, k_r = 0.9, K = 10, p = 0.1. Secondary papers disagree on some of these.

The schedule and the groups were checked in later open papers. The exact difference terms are the ones used in the pilot, and **they must be checked against the original paper**, because the publisher's site refused our requests.

**Rule for claims:** *Journal of Heuristics* states that renaming known ideas is not a contribution. A changed equation must solve a problem specific to our task and win in an ablation. GSK must be compared with DE, CMA-ES, random search and a gradient fit.

**Close earlier work to cite:** decision-focused learning ([survey](https://arxiv.org/abs/2307.13565)), and evolution used to build its losses ([IJCNN 2025](https://people.cs.nott.ac.uk/pszjds/research/files/dls_ijcnn2025.pdf)).

## Appendix D. A separate second paper: touching organs

Several organs that touch each other constrain one another, so DV is no longer exact and an ant colony has a real job. We measured 17.5 % overlap between MedSAM's pancreas and duodenum outlines (B2). This needs new data and labels, so it stays out of this paper.

**Extra public prostate data:** check the source hospital first. Much of ProstateX, PI-CAI and MSD prostate comes from Radboud, one of our six hospitals, and PI-CAI's whole-gland masks are partly AI-generated.

## 15. Sources
[SAML](https://arxiv.org/abs/2007.02035) · [HCDG](https://arxiv.org/abs/2109.05742) · [DCA-Net](https://arxiv.org/abs/2109.08852) · [Mamba-Sea](https://arxiv.org/abs/2504.17515) · [RankSEG](https://arxiv.org/abs/2206.13086) · [AdverIN](https://arxiv.org/abs/2304.02720) · [AutoAugment](https://arxiv.org/abs/1805.09501) · [DACE / CEPS](https://arxiv.org/abs/2501.02906) · [Bridged U-Net](https://arxiv.org/abs/1807.04459) · [nnU-Net Revisited](https://arxiv.org/abs/2404.09556)

Read from search summaries, not full papers: SAML, HCDG, DCA-Net, Mamba-Sea, RankSEG, AdverIN, AutoAugment, DACE. Full texts must be read before citing.
