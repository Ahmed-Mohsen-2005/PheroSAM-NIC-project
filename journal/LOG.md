# Journal project log (ShiftColony)

*Rules are written here before each run, results after it. Entries F1-F23 are in `fixes/FIXES_LOG.md` on branch `fixes`; F24 and F25 are on `ua-moaco`. F26 and F27 below are exact copies. The next entry is F49.*

*F26 mentions `docs/JOURNAL_PLAN.md`: that first plan was merged into `docs/JOURNAL_PLAN_V2.md` (the pilot is its appendix A). The "J0" in F26 was an earlier idea, not today's J0.*

## Entry F26 · 24 December 2026 · exploratory offline pilot: NIC learns the fitness (no rule; not evidence for a claim)

*(F24 and F25 are on the `ua-moaco` branch.)*
- **Idea:** tune 17 fitness parameters by NIC to maximise the Dice after exact decoding, instead of searching for the segmentation.
- **Data:** fx8 / fx10a outline banks; 76 shifted scans (12 development + the 64 former test scans), so every number is **post hoc**. Ratio-only DV, no smoothness. 3000 evaluations, 3 seeds. No GPU, no new MedSAM run. Prostate158 not touched.
- **Leave one hospital out:** V1+DV 0.8138; GSK 0.8276 (+0.014 [+0.005, +0.025]); DE 0.8290 (+0.015 [+0.007, +0.024]); random search 0.8247; MSE-trained 0.7549.
- **RUNMC only:** no reliable gain (GSK −0.007; DE −0.004; robust DE +0.005 [+0.000, +0.010]). V1+DV 0.8244, so the evolved multi-hospital fitness is only +0.003 to +0.005 above it (intervals include 0).
- **Modified GSK (DS-GSK, hospital-specialist teachers), one try:** 0.8280, no gain over robust GSK (+0.0007 [−0.002, +0.003]).
- **Reading:** a small signal worth a pre-specified test (J0 in `docs/JOURNAL_PLAN.md`). Eight variants, no multiplicity correction.
- **Files:** `fixes/pilot_fitness_learning/`.

## Entry F27 · 24 December 2026 · rules for J0 and J1 (written before running)

New journal project (`docs/JOURNAL_PLAN_V2.md`). The six hospitals are now development data. Prostate158 is not used.
- **Folds (fixed):** hidden pairs RUNMC + BIDMC, BMC + HK, I2CVB + UCL. Train on the other four hospitals.
- **Metrics:** 3D Dice per scan. **P1** = only slices with prostate (benchmark). **P2** = all slices. "Hospital mean" = the average of the six hospital averages.
- **Main output (fixed):** average of U2 and U3, decoded with the exact ratio threshold, largest 3D piece kept. Every other output is secondary.
- **J0 passes if:** 116 scans load, no label problem, no duplicate scan across hospitals, metric tests pass, and the published slice rule is confirmed by reading the papers.
- **J1 passes if:** (a) P1 hospital mean ≥ 0.87; **and** (b) on fold 0, W-Net ≥ nnU-Net 2D DA5 (100 epochs) − 0.01 in P2 hospital mean.
- **J3 passes if:** main output − U1 ≥ +0.01 in P2 (scan mean), 95 % paired bootstrap interval above 0.
- Training length is fixed and the last averaged weights are used. Nothing is chosen on hidden hospitals. A re-run with changed settings needs a new entry.

## Entry F28 · 25 December 2026 · results of J0 and J1 (rules F27)

Runs: `journal/output/` (j0-v2, j1-run-1 to 4). Only `SMOKE` and `PART` were changed. No errors. One training seed.

**J0: PASSED.** 116 scans, no bad label, no identical file. The most similar pair scores 0.67 and shows different patients. All hospitals face the same way. Slice rule confirmed in the Mamba-Sea paper: test slices without prostate are skipped, and Dice is per 3D scan. SAML also keeps only prostate slices, but does not say how Dice is computed.

**J1: PASSED.**

| Rule | Result | |
|---|---|---|
| (a) P1 hospital mean ≥ 0.87 | **0.884** | passed |
| (b) fold 0, P2: W-Net ≥ nnU-Net − 0.01 | 0.884 vs 0.859 | passed |
| J3: main − U1 ≥ +0.01 in P2 | +0.0232 [+0.0161, +0.0307], better on 98 of 116 | passed |

| Main output | RUNMC | BMC | I2CVB | UCL | BIDMC | HK | Mean |
|---|---|---|---|---|---|---|---|
| P1 | 0.921 | 0.918 | **0.800** | 0.899 | **0.854** | 0.912 | **0.884** |
| P2 | 0.914 | 0.868 | 0.757 | 0.895 | 0.854 | 0.888 | **0.863** |
| False slices | 1.1 | 4.2 | 5.7 | 0.5 | 0.2 | 2.2 | 2.3 |
| Missed slices | 0.3 | 0.1 | 2.0 | 0.9 | 4.3 | 0.1 | 1.3 |

- **Measured time:** nine W-Net trainings = 4.2 GPU-hours; one nnU-Net = 4.78 h.
- **Published (Mamba-Sea, trains on five hospitals):** 0.9002. Its I2CVB is 0.844. Ours trains on four.
- **Limits:** rule (b) is one fold and one seed. Per-scan files were not pushed, so failures were not studied scan by scan.
- **Second review of the same outputs (25 December, merged from a parallel entry):** run 4 did not have run 3 as input, so rule (b) was worked out by hand from the two tables, without an interval. Gain of the main output over U1 in P2 by hospital: BIDMC +0.075, BMC +0.027, RUNMC +0.020, UCL +0.019, HK +0.018, **I2CVB -0.004**. The W-Net samples hospitals equally and keeps the largest 3D piece; the nnU-Net run does neither, so (b) does not show that the W-Net is better than nnU-Net. SAML's own table gives an average of 0.8767; the plan's 0.8716 is DCA-Net's quote of it.

**A design weakness found after the run (hypothesis, not tested).** The networks count slices, not millimetres. U3 sees 16 slices: 48-58 mm in four hospitals, but 35 mm in BIDMC (2.2 mm slices) and 20 mm in I2CVB (1.25 mm slices), where the gland is about 48 and 31 mm long. These two are exactly the weakest hospitals. It cannot be the whole cause: 2D nnU-Net is also weak on BIDMC (0.828), and Mamba-Sea's two lowest domains are its third (I2CVB) and fifth.

## Entry F29 · 25 December 2026 · rule for J1c, the slice-thickness fix (written before running)

- **Change (only one):** scans with thin slices are read with a step, step = max(1, round(3.5 mm / slice thickness)). It is 3 for I2CVB, 2 for BIDMC and 1 for the usual spacing of the other four. U1, U2 and U3 then see neighbours 3-4.4 mm apart everywhere. At test time every slice is still predicted. Same folds, seeds, training length and decoder as J1.
- **Adopt J1c if both hold** (main output, J1c − J1 run 3, same scans): (a) P1 on the I2CVB + BIDMC scans rises by ≥ 0.01, 95 % bootstrap interval above 0; (b) P2, hospital mean of the other four, falls by no more than 0.01.
- Otherwise J1's models stay the base. The notebook copies the winner to `j1c_out/base/`, and J4 starts from it.
- **Disclosure:** the idea came from looking at J1's results on hidden hospitals, so this is a development choice, not a test.

## Entry F30 · 25 December 2026 · rules for J4, ShiftColony (written before running)

**Shared by all arms:** the base U1 (never changed), and U2 / U3 fine-tuned from the base for 1500 / 1200 steps at a peak learning rate of 3e-4. Seeds 0 and 1, all three folds. Half of each batch gets the normal J1 changes, half gets a chain.

**Specialists:** pairs of hospitals = the three folds. For each pair: two 2.5D models (different seeds, 2500 steps) and one 3D model (2000 steps), at 160 × 160, without any rough mask. When fold f is hidden, scans of pair g are judged by specialists of the third pair. No hidden hospital enters a search.

**Search sample:** 4 fixed scans per training hospital (16 per fold), cropped with the true box (training hospitals only), at most 16 slices.

**Chains:** 1-5 different changes out of 10, each at 3 strengths (7.8 million ordered chains).

**Budget:** 240 chains in round 1 and 120 in round 2, the same for every search. Each round adds its best 12 to the archive (24 in total). Between the rounds the specialists are fine-tuned on the archive for 300 steps.

| Arm | Reward | Search |
|---|---|---|
| `none` | – | only the normal changes |
| `random` | – | a **fresh** random chain every time (stronger than a fixed random list) |
| `tpe`, `ga` | solvable regret, R − SE | Bayesian (Optuna TPE), genetic |
| `mmas` | damage = 1 − mean Dice | one standard max-min colony |
| `shiftcolony` | regret per failure type, R_c − SE | three colonies, repulsion, partial reset |

**Exact definitions, fixed here:** 1 − Dice splits exactly into three errors (extra slices, missed slices, boundary). R_c = mean over models of error c − error c of the best model, so R_1 + R_2 + R_3 = R. ρ = 0.5, α = β = γ = 1, τ in [0.05, 1], 24 ants per iteration, each colony deposits with its best 3 of the iteration and its best so far. Reset share δ = part of the archive whose R_low fell below half.

**J4 passes if** (P2 per scan, averaged over the two seeds) shiftcolony − random **≥ +0.01**, 95 % bootstrap interval above 0, and better in at least 4 of 6 hospitals.
**J5 then uses:** shiftcolony's archives if J4 passes; otherwise random chains if random − none has an interval above 0; otherwise no chains.
Ablations (`j4e`) run only if J4 passes. They explain the result and change no decision.

**Amendment 1 to F30, 25 December 2026, before any J4 run.** While testing the code on artificial search problems (no MRI scan, no Dice), the first ant version was barely better than random chains. Changes, for **both** ant arms (`mmas` and `shiftcolony`) and their ablations:
- half of the ants edit their colony's best chain (replace, insert, remove or swap one step), the others build from pheromone;
- τ in [0.01, 1] instead of [0.05, 1];
- a colony learns only from its own ants.

Mean of the 12 best chains on 30 artificial problems, 240 tests each: random 0.62, genetic 0.70, TPE 0.62 (8 problems), one colony 0.67 → 0.79. Three colonies with three goals (mean of each colony's 4 best): random 0.77, colonies 0.78 → 0.81 (final code). These problems were written by us, with interactions between neighbouring steps, which suits ants. So this is a code and settings check, not evidence. Repulsion made no clear difference there; ablation `no_repulsion` will decide whether we may claim it.

## Entry F31 · 25 December 2026 · rules for J5, the full system (written before running)

- Six runs, each hides one hospital and trains U1, U2, U3 on the other five (4000 / 10000 / 8000 steps, chains from the start in all three). A hidden hospital uses the archive of its own fold, whose colony never saw it.
- **J5 passes if** the main output (average of U2 and U3, exact decoder) reaches hospital mean **P1 ≥ 0.90 and P2 ≥ 0.88**.
- **Secondary: fusion tuning.** 8 numbers (weights of U1, U2, U3, slope, shift, smoothing along the scan, volume scale, end-slice limit), tuned on the other five hospitals by GSK, DE and random search with 900 evaluations each. GSK and DE accept a change only if its gain is above its standard error. The method with the best score on the **tuning** hospitals is used. It enters J6 only if tuned − main has an interval above 0 in P2.
- **Known weakness of the tuning:** the models that made the tuning maps had seen the tested hospital in training. So its result here is optimistic, and only J6 tests it cleanly.
- **MedSAM is left out of the final method.** This saves GPU time and keeps the result free of MedSAM's earlier contact with all six hospitals.
- nnU-Net on folds 1 and 2 completes the three-fold baseline. It is compared with our **three-fold** result, not with J5.

## Entry F32 · 25 December 2026 · rules for J6, the final test (written before running)

- Train once on all six hospitals (same lengths as J5, all archives). nnU-Net 2D DA5, 100 epochs, on the same scans.
- Prostate158, 158 exams, **once**, after everything above is frozen and logged. The notebook refuses to run until `FROZEN = True`. Its smoke mode uses RUNMC scans, never Prostate158.
- **J6 passes if** ours − nnU-Net in P2 has a 95 % bootstrap interval above 0. The result is reported whatever it is.
- To disclose: the old E1 pipeline was run on Prostate158 once.

## Entry F33 · 25 December 2026 · result of J1c (rule F29)

File: `journal/output/j1c-full.ipynb` (`SMOKE = False`, J1 run 3 as input, scans from a private Kaggle dataset because Google Drive blocked the download). All 12 jobs finished; 2.4 h.

**ADOPT J1c. Both parts of the rule hold.**
- (a) P1 on the I2CVB + BIDMC scans: **+0.0387 [+0.0228, +0.0567]**, better on 26 of 31 scans (rule: at least +0.01, interval above 0).
- (b) P2, mean of the other four hospitals: **-0.0007** (rule: no worse than -0.01).

| Main output | RUNMC | BMC | I2CVB | UCL | BIDMC | HK | Mean |
|---|---|---|---|---|---|---|---|
| P1, J1 | 0.921 | 0.918 | 0.800 | 0.899 | 0.854 | 0.912 | 0.884 |
| **P1, J1c** | 0.923 | 0.919 | **0.858** | 0.899 | 0.862 | 0.906 | **0.895** |
| P2, J1 | 0.914 | 0.868 | 0.757 | 0.895 | 0.854 | 0.888 | 0.863 |
| **P2, J1c** | 0.917 | 0.869 | **0.814** | 0.896 | 0.859 | 0.880 | **0.873** |

- Most of the gain is in I2CVB (P1 +0.058). BIDMC gains little (+0.008). HK loses a little (-0.006 in P1, -0.008 in P2).
- I2CVB now misses fewer slices (2.0 to 0.6 per scan) but adds more false ones (5.7 to 7.4).
- **Limits:** one seed. The idea came from J1's results on these hospitals, so this is a development result, not a test (see F29).
- **Mirror direction, noted and left unchanged:** the scans are stored sideways, so the training and test-time mirror swaps front and back, not left and right. It is the same in every J4 arm.
- **Next:** J4a, starting from the J1c models.

## Entry F34 · 25 December 2026 · J4a, the nine specialists (rules F30; J4a has no pass rule)

File: `journal/output/j4a-specialist-runned.ipynb` (`SMOKE = False`, full J1c run and the scans dataset as inputs). All 9 trainings finished in 29 min (0.5 h).

Mean over the three folds, 16 training scans per fold, strongest version of each change. a and b are 2.5D, c is 3D.

| Change | a | b | c | Best | Regret |
|---|---|---|---|---|---|
| none | 0.831 | 0.831 | 0.812 | 0.853 | 0.028 |
| bias field | 0.753 | 0.757 | 0.710 | 0.794 | 0.054 |
| contrast curve | 0.769 | 0.767 | 0.789 | 0.832 | **0.056** |
| bright coil | 0.795 | 0.800 | 0.802 | 0.840 | 0.041 |
| random chains (10 per fold) | 0.791 | 0.789 | 0.759 | 0.820 | 0.041 |
| blur, thicker slices, low resolution | 0.810-0.823 | 0.809-0.825 | 0.799-0.813 | 0.834-0.845 | 0.024-0.027 |

- **Usable:** the judges work on unchanged scans, and regret differs between changes, so the ants have a signal.
- **The signal is small:** regret is already 0.028 with no change, and the largest single change gives 0.056. Blur, thicker slices and low resolution are not above the no-change level.
- **a and b have almost the same mean Dice** in every row (they differ only in the seed). Most visible differences are between 2.5D and 3D. Agreement scan by scan was not measured.
- The two strongest changes, bias field and contrast, already exist in a weaker form in the normal training changes. This may leave the ants little to add. J4 tests it; the F30 rule is unchanged.
- **Next:** J4b in smoke mode, then in full.

## Entry F35 · 25 December 2026 · rule for J1d, the mirror direction (written before running)

**Why.** The scans are stored sideways: the rectum is on the right of the picture. The random mirror (training) and the mirrored second prediction (test) flip left and right in the picture, which is **front and back** in the body. The intended mirror is left and right in the body, so it must flip the picture up and down. Checked in `wnet.py` (`theta`, `flip_avg`) and on the J0 picture. All W-Net runs so far (J1, J1c, J4a) have the front-back mirror. Their results are valid, because training and testing used the same one.

**What changes.** Only the mirror axis, in training and in the mirrored prediction. Same seeds, same order of random numbers, same steps, slice step on (F33). All nine networks are trained again, on the three folds.

**Rule: adopt J1d if both hold** (hospital means over all 116 scans, main output, J1d - J1c):
- (a) P2 does not fall: difference >= 0;
- (b) P1 falls by no more than 0.005.

Otherwise keep J1c. The bar is low on purpose: the correct mirror is the natural choice, so it only must not be worse. **We may write "the correct mirror improves Dice" only if** the 95 % bootstrap interval of the paired P2 difference is above 0.

**Consequences.** If adopted, J4a is trained again (its judges used the old mirror) before J4b. If not, J4a stays valid. The rules F30-F32 do not change. J4b does not start in full mode before this result.

**Limits, to disclose:** one seed, and a third training round on the same 116 scans (J1, J1c, J1d). nnU-Net's own recipe mirrors on more than one axis, so a large gain is not expected.

## Entry F36 · 26 December 2026 · J4b, seed 0, was run in full before J1d (rules F30 and F35)

File: `journal/output/j4b-seed0-old-mirror.ipynb` (first pushed by mistake as `j1d-runned.ipynb`; it is J4b, not J1d). It is the older J4b notebook, with the J1c models, the first J4a judges and the front-back mirror. All 18 jobs finished in 4.0 h.

**Departure from F35.** F35 says that J4b does not start in full mode before the J1d result. This run did, and we have now seen its result. It is reported here whatever happens next.

Hospital means, seed 0 only:

| Arm | P1 | P2 | False slices | Missed slices |
|---|---|---|---|---|
| none | 0.8940 | 0.8729 | 2.44 | 0.95 |
| random | 0.9001 | **0.8772** | 2.61 | 0.81 |
| tpe | 0.8996 | 0.8758 | 2.77 | 0.93 |
| ga | 0.8978 | 0.8738 | 2.72 | 0.94 |
| mmas | **0.9014** | 0.8767 | 2.90 | 0.75 |
| **shiftcolony** | 0.8998 | 0.8765 | 2.67 | 0.88 |

- **ShiftColony - random in P2: -0.0007** (hospital means). Rule J4 needs at least +0.01 per scan over two seeds. It is not decided yet, because it needs both seeds, but this seed gives no sign of a pass.
- random - none: +0.0043 in P2, +0.0061 in P1. No interval was computed; the per-scan files are only on Kaggle.
- After the short fine-tuning of the judges, 10, 12 and 12 of the 12 archive chains were no longer hard, so the pheromone was reset by 83-100 %.
- **What this run counts for:** if J1d is not adopted, it is the valid seed 0 and J4c follows. If J1d is adopted, J4a and J4b are run again (F35), and this run is reported beside the new one.

## Entry F37 · 26 December 2026 · rule for M1, the headroom measurement (written before running)

**Why.** J4b cost 4 hours before we learned that the choice of training changes hardly matters (F36). From now on we measure first how much a better choice could give, and whether a simple search already finds it. No new algorithm is built before that.

**What.** Fusion of U1, U2 and U3 plus the start and end slices, on the probability maps that J1c saved for the 116 hidden scans. No training. All levels use the same shrunken maps (64 × 64 around the prostate area) and the same exact decoder; the 8 fusion numbers are those of F31.

| Level | Uses the label of the tested scan? |
|---|---|
| now: average of U2 and U3 | no |
| simple: one setting for everybody, best of 600 random ones on the other five hospitals | no |
| agreement: per scan, the mask that agrees most with the others, out of the 100 best settings of the other five hospitals | no |
| best setting per scan, out of 1000 random ones and every setting that a search found | **yes, a ceiling** |
| best candidate per slice, out of 20 masks or empty (exact, Dinkelbach) | **yes, a ceiling** |
| now, with every false slice removed (this equals P1 by definition) | **yes, a ceiling** |

**Rule** (P2, hospital means):
- (a) **Room:** best setting per scan - simple >= 0.02.
- (b) **Search is hard:** with 600 evaluations, the better of GSK and DE beats random search on the tuning score by >= 0.005, averaged over 6 hidden hospitals × 3 seeds.

**Decision.** (a) fails: we leave fusion. (a) holds, (b) fails: random search is enough, so a new NIC *search* is not built here; the open problem would be a better label-free score. Both hold: we design a NIC algorithm for this problem. Also reported, no decision: agreement - simple, with its interval.

**Limits, to disclose.** Ceilings use labels, so no method can promise them. As in F31, the networks that made the tuning maps had seen the tested hospital, which flatters every tuned level ("simple", "agreement"). (b) speaks only about these 8 numbers. The per-slice ceiling is found exactly, so for a score of that form a NIC search cannot beat the exact method. J1c maps are used; if J1d is adopted, the numbers may move a little. This look at the tuning comes before J5c, which stays as in F31.

## Entry F38 · 26 December 2026 · J1d result (rule F35): not adopted, keep J1c

File: `journal/output/j1d-runned.ipynb`. The code equals the repo notebook, only `SMOKE = False` was changed. No errors; nine trainings in 121.5 min, tests in 11.4 min.

| Hospital means, 116 scans | J1c (old mirror) | J1d (correct mirror) | Difference | Needed |
|---|---|---|---|---|
| (a) P2 | 0.8728 | 0.8695 | **-0.0033** | >= 0: **fails** |
| (b) P1 | 0.8946 | 0.8915 | -0.0032 | >= -0.005: holds |

| P2 | BIDMC | BMC | HK | I2CVB | RUNMC | UCL |
|---|---|---|---|---|---|---|
| J1c | 0.859 | 0.869 | 0.880 | 0.814 | 0.917 | 0.896 |
| J1d | 0.860 | 0.870 | 0.887 | **0.781** | 0.922 | 0.896 |

- **Decision: keep J1c.** We may not write "the correct mirror improves Dice".
- P2 scan by scan: -0.0031 [-0.0195, +0.0073], better on 75 of 116 scans and 5 of 6 hospitals. The interval contains 0, so this run does not show that either mirror is better.
- The whole loss comes from I2CVB (-0.033). Why is not known: the per-scan table is only in the Kaggle output. One seed only.
- We do not change the rule after seeing the result, although most scans were a little better.
- **Consequences:** J4a (F34) stays valid, and the J4b run in F36 is the valid seed 0. M1 uses the J1c maps, which are now the final ones. J4 notebooks still take the J1d output as Input: its `base/` folder holds the J1c models.
- **To disclose in the paper:** the adopted networks were trained with a front-back mirror, and the correct mirror was tested and not adopted.

## Entry F39 · 27 December 2026 · M1 result (rule F37): there is room, but random search is enough

File: `journal/output/m1-headroom-runned.ipynb`. The code equals the repo notebook, only `SMOKE = False` was changed. No errors; under half an hour.

| Level (hospital means, 116 scans, small maps) | P1 | P2 | Uses the label? |
|---|---|---|---|
| now (average of U2 and U3) | 0.8894 | 0.8690 | no |
| simple (one tuned setting) | 0.8897 | 0.8699 | no |
| agreement (per scan) | 0.8858 | 0.8662 | no |
| now, false slices removed | 0.8894 | 0.8894 | yes, ceiling |
| best setting per scan | 0.9072 | 0.8974 | yes, ceiling |
| best candidate per slice (exact) | 0.9240 | 0.9240 | yes, ceiling |

- **(a) Room: +0.0275** (needs >= 0.02): holds.
- **(b) Search is hard: +0.0025** (needs >= 0.005): fails. GSK was above random in all 6 hidden hospitals, but by only 0.0014-0.0032 on the tuning score.
- **Decision by F37:** no new NIC search is built for fusion. The open problem is a score that finds the good choice without labels.
- simple - now, P2: +0.0007 [-0.0010, +0.0026]: tuning the fusion gives nothing we can show, although the tuned level is flattered (F37).
- agreement - simple, P2: -0.0031 [-0.0052, -0.0012]: choosing per scan by agreement is **worse**.
- Removing every false slice would give +0.020 in P2, most in BMC (0.868 to 0.916) and I2CVB (0.806 to 0.845).
- **Limits:** the small maps give slightly lower numbers than full size (P1 0.8894 against 0.8946, P2 0.8690 against 0.8728), so compare levels only with each other. The ceilings are not methods.

## Entry F40 · 27 December 2026 · rule for M2, training the score (written before running)

**Why.** M1 (F39): there is room in the choice of masks, but no label-free score that finds it. M2 trains such a score and asks whether nature-inspired search is the right way to train it. Background and literature: `docs/NIC_DIRECTION_PLAN.md`.

**What.** For every slice, the same 20 candidate masks as in M1 (J1c maps, 64 x 64). A network with 162 weights reads 17 label-free signs of a mask (mean probability inside for U1-U3, agreement with each network, area, overlap with the neighbour slices, position along the gland, uncertainty) and gives the expected precision of the mask and the expected prostate area of the slice. The exact decoder then picks one mask or "empty" per slice. With all weights 0 the score trusts the average of U2 and U3.

| Training method | Group | Budget |
|---|---|---|
| GSK, DE, CMA-ES: maximise P2 after the exact decoder | nature-inspired | 12 000 evaluations, population 60 |
| random search: same fitness | rival | 12 000 evaluations |
| squared error of the precision, Adam | rival | 600 steps, 4 starts |
| gradients through a smoothed decoder, Adam | rival | 600 steps, 4 starts |
| gradient-boosted trees on the precision | rival | up to 200 trees |

CMA-ES counts as nature-inspired here because it is an evolution strategy.

**Protocol.** Every hospital is hidden once. The penalty on large weights (0, 0.003, 0.03; for trees 4, 8, 16 leaves), the nature-inspired method and the rival are chosen by leaving one more hospital out **among the other five**. Then 3 seeds with the fixed choice. Every hospital has the same weight in training.

**Rule** (P2, hospital means; intervals: 95 % paired bootstrap over 116 scans, seeds averaged)
- (a) **Useful:** chosen NIC - current system >= +0.01, interval above 0.
- (b) **NIC needed:** chosen NIC - chosen rival >= +0.005, interval above 0, and the chosen NIC has a higher mean than each of the four rivals.

**Decision.**
- (a) and (b): we design our own NIC algorithm for this training problem, with ablations.
- Only (a), or the chosen rival alone passes the test of (a): a learned score may enter the system, but we make no claim for NIC.
- Otherwise: we stop looking for a NIC win on these data.

**Limits, to disclose.** The networks that made the training maps had seen the tested hospital, which flatters every trained score, NIC and rivals alike. All six hospitals have been looked at many times. The numbers are on small maps and without the "largest piece" step, so a pass must be repeated at full size and then on Prostate158 (once, F32). The 162 weights, the 17 signs and the budgets were fixed by hand, before any run on real data.

## Entry F41 · 28 December 2026 · M2 result (rule F40): stop, a learned score does not help

File: `journal/output/m2-score-runned.ipynb`. The code equals the repo notebook, only `SMOKE = False` was changed. No errors; about 0.55 h. The untrained score gives exactly the current system (P1 0.8894, P2 0.8690), as in M1.

| Hospital means, every hospital hidden once, 3 seeds, small maps | Group | P1 | P2 |
|---|---|---|---|
| **now** (average of U2 and U3) | current system | **0.8894** | **0.8690** |
| random search | rival | 0.8884 | 0.8670 |
| DE | NIC | 0.8889 | 0.8668 |
| GSK | NIC | 0.8883 | 0.8660 |
| CMA-ES | NIC | 0.8860 | 0.8646 |
| squared error | rival | 0.8816 | 0.8602 |
| smoothed decoder | rival | 0.8788 | 0.8576 |
| trees | rival | 0.8783 | 0.8558 |
| NIC, chosen without the hidden hospital | NIC | 0.8889 | 0.8666 |
| rival, chosen without the hidden hospital (always random search) | rival | 0.8884 | 0.8670 |

- **(a) Useful: fails.** NIC - now: -0.0025 (needs >= +0.01). Scan by scan -0.0020 [-0.0037, -0.0001], better on 36 of 116 scans.
- **(b) NIC needed: fails.** NIC - rival: -0.0005 (needs >= +0.005). Scan by scan -0.0003 [-0.0016, +0.0010].
- **No trained score beats the current system**, although all of them are flattered (F40). The best one, random search, is at -0.0017 [-0.0026, -0.0006] scan by scan.
- Training on the final Dice was better than squared error (+0.0052 [+0.0020, +0.0087]), the smoothed decoder (+0.0093 [+0.0034, +0.0177]) and trees (+0.0091 [+0.0055, +0.0135]). But random search trains on the same Dice and does as well, so this is not a result for NIC.
- **Decision by F40: we stop looking for a NIC win on these data.** The average of U2 and U3 with the exact decoder stays.
- **Next:** choose the paper's direction with the team (`docs/NIC_DIRECTION_PLAN.md`, sections 3 and 6). J5d and J5e (nnU-Net) are needed in every version. J4d needs both seeds, so J5 cannot start before J4c.

## Entry F42 · 29 December 2026 · Rules for N1, N2 and N3: does the pre-test predict where NIC helps? (written before any run)

**Why.** On the prostate data NIC gave no clear win in four places. F41 stopped that search. The paper now asks *when* NIC helps in segmentation, so we need cases outside the prostate, with the prediction written first. These are the last new cases: **whatever they show, we do not try another one to hunt for a win.**

**Data.** BBBC038 `stage1_train` (cell nuclei, CC0). Same-looking files are removed (md5). Every picture is cut to its middle 256 x 256. Image type = look (dark, bright, colour, computed from the picture) + picture size. The six largest types with at least 12 images are hidden in turn. If fewer than 5 types exist, we stop and change this rule before running. `stage1_test` stays closed.

**Measure.** AP50 on the hidden type: correct cells at 50 % overlap / (correct + missed + false), averaged per image, then per type. Intervals are paired bootstraps over images and seeds at **97.5 %** instead of 95 %, because N2 and N3 give NIC two chances to win. The types are fixed: the interval does not cover new types.

| | N1: choose cells | N2: evolve a filter program | N3: shrink a network |
|---|---|---|---|
| Search space | sets of candidates without overlap (at most 600 per image) | programs of up to 30 steps, 27 filters | which channels of a small U-Net stay, at 25 % of its cost |
| NIC | genetic, ants | evolution (1+5), genetic | genetic, ants |
| Rivals | greedy, random, **exact integer program (60 s)** | random, random with evolution's program sizes, annealing; also Otsu (simple) and a small U-Net on the same 10 images | one random choice, small weights, small effect (Taylor), random search, random search guided by weights, annealing |
| Budget per search | 2,000 | 10,000 | 2,000 |
| Repeats | 15 images x 6 types | 3 seeds x 6 types | 3 seeds x 6 types |
| **Prediction** | exact wins or ties | **evolution beats random search** | after fine-tuning NIC does **not** beat the best rival |

**How a prediction is judged**
- **N1 holds** if the exact solver proves the best answer on at least 95 % of the images and neither NIC method has a higher AP50 with its interval above 0.
- **N2 holds** if best NIC - best search rival >= +0.02, interval above 0, better on at least 2/3 of the types, and that NIC method is above every search rival on average.
- **N3 fails (NIC wins)** if, after the same fine-tuning, best NIC - best rival >= +0.01, interval above 0, better on at least 2/3 of the types, and above every rival on average. Otherwise it holds.
- "Best" is always chosen on 20 other images that are not of the hidden type, never on the check images.

**More questions for N2:** room: NIC - Otsu >= +0.05, interval above 0, on 2/3 of the types; honest score: rank correlation between training and check score >= 0.5; useful: NIC - small U-Net >= 0. We design our own evolution step **only if all four hold**. If only the last one fails, N2 is a positive case but not a segmentation method.

**Why N3 is predicted to fail for NIC.** Published work found that random channel choice is a very strong rival after fine-tuning (Li et al., CVPR 2022, arXiv 2205.05676). NIC pruning is also not new.

**Limits, to disclose.** We chose these cases after knowing the prostate results and the literature. The budgets were set by hand; N2 was lowered from the planned 20,000 to 10,000 to fit a CPU session. If a smoke run shows that a full run needs more than 11 h, the budget may be lowered once, in a new entry, before the full run. Cells are 2D pictures, not MRI.

## Entry F43 · 29 December 2026 · Rule for A1: what does every part of the W-Net give? (written before any run)

Notebook `a1_ablations`, input J1c. U1 and all settings come from J1c. Four variants train U2 and U3 again on the same 3 folds, seeds and steps, with ONE part removed:

| Variant | What is removed |
|---|---|
| `clean` | the damage: U2 and U3 train with the exact mask as hint |
| `nohint` | the hint: U2 and U3 never see U1's mask |
| `nocrop` | the enlargement: U2 and U3 see the whole slice |
| `noedge` | the higher weight of edge pixels in the loss |

Four comparisons need no training (already saved by J1c): exact decoder against threshold 0.5; U2 and U3 averaged against each alone; second stage against U1 alone.

**Rule.** A part is called useful only if full system - variant is above 0 in P2 with its 95 % interval (paired bootstrap over 116 scans, hospital means). All eight rows are reported. **Nothing in the system changes because of A1**: it explains the system, it does not tune it.

**Limits.** One seed per variant. The no-training rows were partly seen before (F28, F33), so they are descriptive.

## Entry F44 · 29 December 2026 · results of J4c, N1 and N2a (rules F30 and F42)

**J4c, ants, seed 1** (`journal/output/j4c-runned.ipynb`, full run, 18 jobs, 4.0 h; base = the J1c models from J1d's `base/`). Hospital means:

| Arm | P1, seed 1 | P2, seed 1 | P2, seed 0 (F36) | P2, mean of the two |
|---|---|---|---|---|
| none | 0.8939 | 0.8725 | 0.8729 | 0.8727 |
| random | 0.8995 | 0.8762 | 0.8772 | 0.8767 |
| tpe | 0.9009 | 0.8771 | 0.8758 | 0.8765 |
| ga | 0.8999 | 0.8764 | 0.8738 | 0.8751 |
| mmas | 0.9013 | 0.8765 | 0.8767 | 0.8766 |
| **shiftcolony** | 0.8993 | 0.8771 | 0.8765 | 0.8768 |

- ShiftColony - random: +0.0009 in seed 1, -0.0007 in seed 0, **+0.0001 on average**. Rule J4 needs +0.01 per scan. J4d makes the official decision, with scan means and intervals; these hospital means give no sign of a pass.
- random - none: +0.0037 and +0.0043. J4d decides whether its interval is above 0.
- J4d needs the J4c output folder `j4_out_s1`. J4c ran in an interactive session, so this folder is lost if the session closes before it is downloaded; then J4c must run again.

**N1, choosing touching cells: prediction HOLDS** (`journal/output/n1-runned.ipynb`, full run, about 4 min on the CPU; it replaces a smoke run pushed earlier the same day under the same name). Six hidden image types, up to 15 images each, 2,000 tries:

| Method | Share of the exact value | AP50 | Method - exact, AP50 (97.5 % interval) |
|---|---|---|---|
| exact integer program | 1.0000 | 0.5305 | - |
| ants (NIC) | 1.0000 | 0.5305 | +0.0000 [+0.0000, +0.0000] |
| genetic (NIC) | 1.0000 | 0.5305 | +0.0000 [+0.0000, +0.0000] |
| random | 0.9992 | 0.5286 | -0.0019 [-0.0046, +0.0000] |
| greedy | 0.9985 | 0.5252 | -0.0053 [-0.0111, -0.0010] |

- The exact solver proved the best answer on 100 % of the images (needs 95 %), and no NIC method is above it. It took 0.015 s per image; ants 0.19 s and genetic 0.32 s.
- **Limit:** the problem is easy (about 82 candidates per image; greedy already reaches 99.85 % of the best value). So this shows that NIC is not needed here, not that NIC fails on hard selection problems.
- A choice made with the labels would reach 0.7146. The loss comes from the judge's values, not from the search, as in M1.

**N2a, evolving a filter program** (`journal/output/N2_runned.ipynb`, full run, 18 of 18 runs, 6.0 h CPU). AP50, mean over 6 image types and 3 seeds:

| Method | Train | 20 other images | Hidden type (check) |
|---|---|---|---|
| **evolution (NIC)** | 0.518 | **0.428** | **0.432** |
| genetic (NIC) | 0.486 | 0.394 | 0.381 |
| random | 0.426 | 0.377 | 0.392 |
| random, same sizes | 0.431 | 0.377 | 0.374 |
| annealing | **0.521** | 0.413 | 0.346 |
| simple (Otsu) | 0.295 | 0.299 | 0.337 |

- By F42 the methods are chosen on the 20 other images: NIC = evolution, search rival = annealing. On the hidden type evolution - annealing is **+0.086** and evolution - simple **+0.096** (means only). Both are above the needed size, and evolution is above every search rival.
- **Not decided yet:** the intervals, the number of image types won, the rank correlation and the small U-Net come from N2b.
- **Caution:** evolution and annealing are equal on the training images (fitness 0.541 and 0.539) and close on the 20 other images (+0.015). The large gap appears only on the hidden types, so it may be noise or better generalisation, not a stronger search. The gap to plain random search is +0.040.

## Entry F45 · 29 December 2026 · N2b result (rule F42): the prediction holds, but we do not design our own evolution step

File: `journal/output/n2b-runned.ipynb` (full run, saved version, input N2a; only `SMOKE = False` was changed; 18 U-Nets in 35 min).

AP50 on the hidden image type, 3 seeds:

| Method | bright 1024 | colour 256x320 | dark 256 | dark 360 | dark 512x640 | dark 520x696 | Mean |
|---|---|---|---|---|---|---|---|
| **evolution (NIC)** | 0.000 | 0.018 | 0.691 | 0.780 | 0.306 | 0.799 | **0.432** |
| small U-Net, same 10 images | 0.024 | 0.025 | 0.658 | 0.656 | 0.315 | 0.755 | 0.405 |
| random | 0.000 | 0.000 | 0.672 | 0.738 | 0.195 | 0.749 | 0.392 |
| genetic (NIC) | 0.000 | 0.001 | 0.668 | 0.743 | 0.129 | 0.747 | 0.381 |
| random, same sizes | 0.000 | 0.008 | 0.689 | 0.583 | 0.237 | 0.726 | 0.374 |
| annealing | 0.000 | 0.001 | 0.715 | 0.383 | 0.185 | 0.793 | 0.346 |
| simple (Otsu) | 0.000 | 0.000 | 0.581 | 0.591 | 0.304 | 0.546 | 0.337 |

| Question (97.5 % intervals) | Result | |
|---|---|---|
| 1. room: evolution - simple >= 0.05 | +0.0955 [+0.0452, +0.1381], 5 of 6 types | yes |
| 2. hard search: evolution - annealing >= 0.02 | +0.0863 [+0.0311, +0.1355], 4 of 6 types | yes |
| 3. honest score: rank correlation >= 0.5 | 0.18 | **no** |
| 4. useful: evolution - small U-Net >= 0 | +0.0271 [-0.0168, +0.0691], 3 of 6 types | yes (interval contains 0) |

- **Prediction N2 (evolution beats random search): HOLDS.** For information, evolution - random: +0.0400 [+0.0095, +0.0707], 5 of 6 types.
- **Decision by F42: no evolution step of our own**, because question 3 fails. The notebook prints "NO NIC WIN HERE. Report it".
- **The win is narrow.** About three quarters of the gap to annealing comes from one type, dark 360 (+0.397). Without it the gap is about +0.024 (looked at after the run, no interval).
- **All methods fail on two of the six types** (bright and colour: at most 0.025), so in practice the comparison rests on four types.
- Only evolution won. The genetic algorithm did not beat random search (-0.0111 [-0.0570, +0.0288]). We may not write "NIC wins", only "evolution with one parent".
- A higher training score hardly predicts a higher score on a new image type (0.18; one constant type is left out of this number). This is the same problem as in M1: the score, not the search.
- **Next:** N3 (last case), J4d, A1 and the nnU-Net runs. As F42 says, no further case is added after N3.

## Entry F46 · 30 December 2026 · results of J4d (rule F30), N3 (rule F42) and J5e

**J4d: rule J4 NOT PASSED** (`journal/output/j4d-runned.ipynb`, saved version, 116 scans in all 12 arm-seed pairs).

| Arm, both seeds | P1 | P2 | ShiftColony - arm, P2 per scan (95 % interval) |
|---|---|---|---|
| none | 0.8939 | 0.8727 | +0.0027 [+0.0003, +0.0054] |
| **random** | 0.8999 | 0.8768 | **+0.0002 [-0.0008, +0.0012]**, better in 3 of 6 hospitals |
| tpe | 0.9003 | 0.8765 | +0.0002 [-0.0008, +0.0011] |
| ga | 0.8990 | 0.8753 | +0.0014 [+0.0004, +0.0025] |
| mmas | 0.9007 | 0.8760 | +0.0010 [+0.0001, +0.0020] |
| shiftcolony | 0.9003 | 0.8770 | - |

- The rule needs +0.01, an interval above 0 and 4 of 6 hospitals. All three fail. The interval also rules out a gain of 0.01.
- **random - none: +0.0025 [+0.0005, +0.0048]**, 4 of 6 hospitals. So by F30 **J5 and J6 use random chains**, and the ablations J4e are not run.
- ShiftColony is slightly above `ga` and `mmas`, but these gains are about 0.001 and it does not beat random chains. We do not claim it as a win.
- **The J4c file in the repository is not the run that J4d read.** J4d's averages differ from the mean of F36 and F44 by up to 0.0008 (for example mmas P2 0.8760 against 0.8766), so J4c was probably run again as a saved version. The official numbers are the ones above. The saved version's notebook should replace `j4c-runned.ipynb`. The conclusion is the same with both.

**N3, shrinking a network: prediction HOLDS** (`journal/output/n3-runned.ipynb`, full run, 18 runs, 4.9 h). AP50 on the hidden image type at 25 % of the cost, after fine-tuning:

| Full network | ants (NIC) | one random choice | random search | genetic (NIC) | random search, weights | small effect | annealing | small weights |
|---|---|---|---|---|---|---|---|---|
| 0.4735 | 0.4670 | 0.4670 | 0.4664 | 0.4638 | 0.4634 | 0.4632 | 0.4621 | 0.4368 |

- Chosen on 20 other images: NIC = ants, rival = annealing. Difference **+0.0049 [-0.0133, +0.0241]** (97.5 %), 3 of 6 types; the rule for a NIC win needs +0.01 and an interval above 0.
- Ants - one single random choice: -0.0000 [-0.0246, +0.0237]. After fine-tuning the 2,000 tests of the search bring nothing we can measure.
- Before fine-tuning the ants are below annealing: -0.0536 [-0.0930, -0.0211].

**The study is complete: all three predictions of F42 hold** (N1 exact solver is enough, N2 evolution beats its search rivals, N3 no NIC win). As F42 says, no further case is added. **Limit:** three predictions are few, and two of them say "NIC does not win", which is also the usual outcome. The narrow N2 win (F45) is the only positive case.

**J5e, nnU-Net on fold 2** (`journal/output/j5e-runned.ipynb`, full run, 5.15 h). With J1 run 4 (fold 0) four of six hospitals are ready:

| Hospital | nnU-Net P1 / P2 | Ours, J1c P1 / P2 |
|---|---|---|
| RUNMC | 0.903 / 0.894 | 0.923 / 0.917 |
| BIDMC | 0.828 / 0.825 | 0.862 / 0.859 |
| I2CVB | 0.708 / 0.666 | 0.858 / 0.814 |
| UCL | 0.879 / 0.867 | 0.899 / 0.896 |
| Mean of the four | 0.830 / 0.813 | 0.886 / 0.872 |

- Ours is higher in all four. The largest gap is I2CVB. The slice step (J1c) was designed after seeing I2CVB, but J1 without it was also higher there (0.800 / 0.757).
- **Limits:** one seed, no interval yet (needs the per-scan files), and fold 1 (BMC, HK; J5d) is missing. Our network samples hospitals equally and nnU-Net does not, so this compares whole systems, not architectures.

**Next:** J5a and J5b (input J4d), then J5c. J5d, A1 and J6b at any time.

## Entry F47 · 30 December 2026 · results of J5a, J5b (preliminary, rule F31), J5d and A1 (rule F43)

All four are full runs and saved versions; only `SMOKE = False` was changed. J5a and J5b printed `training chains: random | settings: mm True, flip x`, as J4d decided.

**J5a + J5b, the final system, one hospital hidden at a time** (`journal/output/j5a-runned.ipynb`, `j5b-runned.ipynb`; 2.9 h and 2.5 h). Main output:

| | RUNMC | BMC | I2CVB | UCL | BIDMC | HK | **Mean** |
|---|---|---|---|---|---|---|---|
| P1 | 0.919 | 0.922 | 0.899 | 0.903 | 0.888 | 0.915 | **0.908** |
| P2 | 0.910 | 0.866 | 0.833 | 0.899 | 0.885 | 0.893 | **0.881** |

- **Preliminary: both parts of rule F31 hold** (P1 >= 0.90 and P2 >= 0.88). The means are worked out by hand from the rounded tables; the rounding error is at most 0.0005, so it cannot change the result. P2 passes by only 0.001. **J5c gives the official numbers.**
- Published benchmark (Mamba-Sea, also trained on five hospitals): P1 0.9002. We may write "0.908 against the published 0.900", not "significantly better": one seed, no per-scan data of theirs, and these six hospitals are our development data.
- **Noted after the run, nothing is changed:** the threshold 0.5 gives P2 0.883 and U2 alone 0.881, so here neither the exact decoder nor the average with U3 adds anything visible in P2. The main output stays the official one.

**J5d, nnU-Net on fold 1** (`journal/output/j5d-run.ipynb`, 5.35 h). The three-fold baseline is complete. By F31 it is compared with our three-fold result, here J1c (without chains):

| | RUNMC | BMC | I2CVB | UCL | BIDMC | HK | **Mean** | Mean without I2CVB |
|---|---|---|---|---|---|---|---|---|
| nnU-Net P1 / P2 | 0.903 / 0.894 | 0.901 / 0.860 | 0.708 / 0.666 | 0.879 / 0.867 | 0.828 / 0.825 | 0.904 / 0.878 | **0.854 / 0.832** | 0.883 / 0.865 |
| J1c P1 / P2 | 0.923 / 0.917 | 0.919 / 0.869 | 0.858 / 0.814 | 0.899 / 0.896 | 0.862 / 0.859 | 0.906 / 0.880 | **0.895 / 0.873** | 0.902 / 0.884 |

- Ours is higher in all six hospitals, by 0.041 on average in P1 and P2. HK is almost equal (+0.002), and about 60 % of the average gap comes from I2CVB alone. The interval comes from J7 (needs the per-scan files).

**A1, what does every part give?** (`journal/output/a1-run.ipynb`, 7.5 h, all four variants finished). Full system - version without the part, P2:

| Part | Difference | Useful by F43? |
|---|---|---|
| damaged masks as hint in training (`clean`) | +0.0431 [+0.0326, +0.0558], 6 of 6 hospitals | **yes** |
| second stage, against U1 alone | +0.0424 [+0.0326, +0.0540], 6 of 6 | **yes** |
| averaging U2 and U3, against U3 alone | +0.0136 [+0.0101, +0.0174], 6 of 6 | **yes** |
| enlarging the prostate (`nocrop`) | +0.0126 [+0.0083, +0.0174], 6 of 6 | **yes** |
| averaging U2 and U3, against U2 alone | +0.0062 [+0.0021, +0.0116], 6 of 6 | **yes** |
| higher weight of edge pixels (`noedge`) | +0.0032 [+0.0012, +0.0052], 5 of 6 | **yes** |
| U1's mask as hint (`nohint`) | +0.0036 [-0.0016, +0.0109], 3 of 6 | not shown |
| exact decoder, against threshold 0.5 | +0.0008 [-0.0012, +0.0031], 3 of 6 | not shown |

- **Effect on the paper:** the exact decoder and the hint may not be listed as parts that improve the result. The damage only matters if a hint is used: a hint without damage is harmful (0.823), no hint at all is almost as good as the full system (0.870 against 0.873).
- As F43 says, nothing in the system changes. One seed per variant.

**Next:** J5c (running), J6a and J6b. Then the freeze entry, then J6c **once**. J7 (no GPU) can already give the interval against nnU-Net.

## Entry F48 · 31 December 2026 · J5c result (rule F31): PASSED, and the tuned fusion is rejected

File: `journal/output/j5c-runned.ipynb` (full run; only `SMOKE = False` was changed; 116 of 116 scans; no errors). It replaces the preliminary numbers of F47.

| Hospital means, one hospital hidden at a time | P1 | P2 |
|---|---|---|
| **W + exact decoder (main output)** | **0.9076** | **0.8811** |
| W, threshold 0.5 | 0.9074 | 0.8828 |
| U2 + decoder | 0.9061 | 0.8812 |
| U3 + decoder | 0.8961 | 0.8688 |
| U1 + decoder | 0.8815 | 0.8530 |

- **Rule J5: P1 >= 0.90 PASSED, P2 >= 0.88 PASSED.** P2 passes by only 0.0011, with one seed and no interval, so we may not call it a safe margin.
- **Where P2 is lost:** false slices past the gland, 9.6 per scan in I2CVB and 4.7 in BMC (the other hospitals: 0.3 to 1.8).
- After the run: the main output equals the simple threshold and U2 alone to within 0.002 in P2. With A1 (F47) this means that the paper may not claim a gain from the exact decoder. The main output stays the official one.

**Fusion tuning (secondary).**

| | Mean score on the tuning hospitals (six hidden-hospital runs) | P2 on the hidden hospital |
|---|---|---|
| GSK (NIC) | 0.8950 | 0.8677 |
| DE (NIC) | 0.8950 | 0.8697 |
| random search | 0.8937 | 0.8783 |
| not tuned (main output) | - | **0.8811** |

- Tuned - main: **-0.0125 [-0.0159, -0.0092]**, better in 2 of 6 hospitals. **By F31 the tuned fusion does not enter J6.**
- GSK - DE: +0.0001 [-0.0036, +0.0036], no difference.
- GSK and DE reach a slightly higher tuning score than random search and a lower score on the hidden hospital. The tuning maps came from models that had seen that hospital (F31), so the tuning score is not honest. This agrees with question 3 of the pre-test (honest score), but it was not predicted in a log entry, so it is an observation, not a passed prediction.

**All choices for J6 are now decided by the logged rules:** J1c settings (`mm` True, `flip` x), random chains, main output = average of U2 and U3 with the exact decoder, no tuned fusion. **Next:** J6a and J6b, the freeze entry, then J6c once.

**Correction to disclose:** the J6c notebook said that no step of this project had used Prostate158. That was wrong: the course-project pipeline (E1) was run on it once (F32), and a separate MOACO line planned a run that did not happen (F25). The sentence in the notebook is corrected; no code changed.

## Entry F49 · 31 December 2026 · J6a, J6b and J7 checked; EVERYTHING IS FROZEN for J6c (written before J6c)

**Runs** (`journal/output/j6a-run.ipynb`, `j6b-run.ipynb`, `j7-runned.ipynb`). Only `SMOKE = False` was changed in J6a and J6b, nothing in J7. No errors.
- **J6a:** U1, U2 and U3 trained on all 116 scans in 0.9 h. Settings and training lengths equal J5: `mm` True, `flip` x, random chains; 4000, 10000 and 8000 steps.
- **J6b:** nnU-Net 2D DA5, 100 epochs, trained on the same 116 scans in 5.0 h; final checkpoint saved.
- The network code in both runs is identical to the code inside the J6c notebook.

**J7, first tables (hidden hospitals):**

| | P1 | P2 | HD95 (mm) | False slices | Missed slices |
|---|---|---|---|---|---|
| Final system, one hospital hidden | 0.908 | 0.881 | 5.3 | 3.0 | 0.6 |
| W-Net, three folds | 0.895 | 0.873 | 5.4 | 2.5 | 0.9 |
| nnU-Net, three folds | 0.854 | 0.832 | 8.2 | 2.2 | 1.7 |

- **W-Net - nnU-Net, same folds, P2: +0.0399 [+0.0247, +0.0571]**, better on 79 of 116 scans and in 6 of 6 hospitals. nnU-Net has slightly fewer false slices. One seed each; no rule was written for this comparison.
- The final system trains on five hospitals and the three-fold rows on four, so compare it with nnU-Net only through the three-fold rows.

**Freeze.** From this entry on, nothing that J6c tests may change:
- our system = the J6a networks, average of U2 and U3, exact decoder, no tuned fusion;
- the opponent = the J6b nnU-Net;
- the rule = F32: ours - nnU-Net in P2, 95 % interval above 0, on all 158 exams;
- P1, HD95, false and missed slices are reported beside it, whatever they show.

If J6c stops with a technical error, only the error may be fixed, and this is logged. After J6c shows a score it is not run again to look for a better one. Extra seeds of J5 may be run later; they do not change the system tested here.

**Allowed now:** J6c with `SMOKE = False` and `FROZEN = True`, once, after a smoke run and after this entry is on GitHub.

## Entry F50 · 1 January 2027 · J6c, the final test on Prostate158 (rule F32): NOT PASSED

File: `journal/output/j6c-run.ipynb`. Only `SMOKE = False` and `FROZEN = True` were changed; 158 of 158 exams; no errors; 38 min. The freeze (F49) was committed at 13:48 UTC on 31 December and the run started at 14:09 UTC.

| 158 exams | P1 | P2 | HD95 (mm) | False slices | Missed slices |
|---|---|---|---|---|---|
| **W + exact decoder (main output)** | **0.8907** | **0.8845** | 4.54 | 0.87 | 1.33 |
| W, threshold 0.5 | 0.8903 | 0.8846 | 4.58 | 0.80 | 1.44 |
| U2 + decoder | 0.8942 | 0.8868 | 4.57 | 1.01 | 1.30 |
| U3 + decoder | 0.8696 | 0.8640 | 5.32 | 0.85 | 1.53 |
| U1 + decoder | 0.8521 | 0.8409 | 6.61 | 1.61 | 1.29 |
| nnU-Net 2D DA5 | 0.8881 | 0.8786 | 5.04 | 1.44 | 1.19 |

- **Rule J6: ours - nnU-Net in P2 = +0.0059 [-0.0080, +0.0170]. The interval contains 0, so the rule is NOT PASSED.** The paper may not say that the system beats nnU-Net on Prostate158. It may not say that the two are equal either: no equivalence rule was written.
- The main output stays the official one, although U2 alone is 0.002 higher here.

**Seen after the result (exploratory, not a replacement for the rule):**
- Ours is better on 100 of 158 exams, but the mean gain is small and its interval is wide to the left. So a few exams with a large loss are likely. This is not checked: it needs the per-exam file `j6_scores.csv` from the Kaggle output.
- The second stage gains again: W - U1 = +0.044 in P2, close to A1's +0.042 (no interval here).
- The advantage over nnU-Net was 0.040 on the three folds and is 0.006 here. Many things differ (six training hospitals instead of four, other scans), so the cause is not known. About 60 % of the earlier gap came from I2CVB alone (F47).

**J7 was run again** with J6c added (`journal/output/j7-runned.ipynb`): the same tables as in F49, plus `table_prostate158`, which matches the table above.

**J6c is not run again.** Prostate158 may not be used to change the system.

## Entry F51 · 1 January 2027 · rule for two more seeds of J5 (written before running)

Why: the headline numbers (P1 0.908, P2 0.881) come from one training run, and P2 passed its limit by only 0.001.

- `j5f_seed1` and `j5g_seed2` repeat J5a + J5b exactly: same six runs, settings, lengths and random chains. Only the random seed changes (1000 and 2000 are added to the old seed numbers). The code of `wnet.py` is not touched; the new file `seeds.py` only passes the seed.
- **The paper reports the mean of the three seeds and their standard deviation, whatever they are.** J5 seed 0 alone is no longer the headline. No seed is dropped or repeated because of its score; a run is repeated only if it crashes.
- **The paper may say "reaches 0.90" only if the three-seed mean of P1 is >= 0.90**, and the same for P2 >= 0.88. The pass of F31 (seed 0) stays in this log as it was.
- Nothing in the system changes, and J6c is not affected or run again.
- **Limit:** nnU-Net has one seed. So the seeds show how stable our system is, not how stable the gain over nnU-Net is.

## Entry F52 · 1 January 2027 · plan for J6d, a look at the single exams of J6c (written before running, after seeing the J6c averages)

**Exploratory.** It explains F50 and cannot change it: the rule of J6c stays NOT PASSED. Nothing in the system may be changed because of what it shows.

- Input: the saved scores and probability maps of J6c. No network runs, no GPU. Labels are used only to describe the errors.
- It prints: the spread of ours - nnU-Net over the 158 exams (mean, median, both tails); how much of the total loss the worst exams carry; the worst and best 10; the links with gland volume, slice thickness, U1's Dice and volume error; and pictures of the 6 worst exams plus 2 typical ones.
- Every exam with a loss above 0.05 gets **one** label, the first that fits: `U1 failed` (U1 Dice below 0.5), `missed slices` (at least 2 more than nnU-Net), `false slices` (at least 2 more than nnU-Net), otherwise `outline`.
- The mean without the worst exams is **not** printed as a result, because dropping hard scans is not allowed.
- **Limit:** the nnU-Net masks were not saved, so the pictures show only our outline and the label.

## Entry F53 · 2 January 2027 · results of J5f, J5g, J6d and J7 (rules F51 and F52)

**Runs.** All four ran to the end without errors, with our code unchanged (J5f and J5g: only `SMOKE = False`). No secrets: four look-alikes in J6d are random letters inside picture data.

**Three seeds of the final system** (`journal/output/j5f-runned.ipynb`, `j5g-runned.ipynb`, `j7-runned.ipynb`; 116 scans, hospital means):

| Seed | P1 | P2 | HD95 | False slices | Missed slices |
|---|---|---|---|---|---|
| 0 | 0.9076 | 0.8811 | 5.31 | 3.01 | 0.58 |
| 1 | 0.9058 | 0.8804 | 5.26 | 2.92 | 0.63 |
| 2 | 0.9056 | 0.8800 | 5.32 | 2.96 | 0.73 |
| **Mean ± SD** | **0.9064 ± 0.0011** | **0.8805 ± 0.0005** | 5.30 | 2.97 | 0.65 |

- **Rule F51: both limits are reached by the mean** (P1 >= 0.90, P2 >= 0.88). P2 passes by only 0.0005, so the paper says so.
- The spread between seeds is small. It shows that the training is stable, not that the gain over nnU-Net is stable (nnU-Net has one seed).

**J6d, the single exams of Prostate158** (`journal/output/j6d-runned.ipynb`; exploratory, F50 stays NOT PASSED):
- The median difference to nnU-Net is +0.008. 19 exams gain more than 0.05 and 6 lose more than 0.05.
- **The loss sits in very few exams:** the 3 worst carry 63 % of all losses. On exams 104 and 105 we reach 0.087 and nnU-Net 0.711: U1 outlined another region (U1 Dice 0.009), so the crop was wrong and the second stage could not repair it.
- The other four clear losses: 3 `outline`, 1 `false slices`.
- A weak first stage is not always fatal: on exam 132 U1 had 0.486 and the final Dice is 0.933.
- No strong link with gland volume (0.09), slice thickness (0.06) or U1's Dice (-0.01). Where nnU-Net is weak we gain more (-0.41), which is partly automatic, because nnU-Net's Dice is part of the difference.

**Found by J6d: Prostate158 holds the same exam twice.** Exams 104 and 105 have identical scores, volumes and pictures. The saved results of the old pipeline E1 (branch `failed-experiments`) agree: 104 = 105 **and 070 = 071** in all 17 methods. Our loader reads each numbered folder separately, so the copies come from the public files. So the largest loss was counted twice.

## Entry F54 · 2 January 2027 · rule for J6e: count every Prostate158 exam once (written before running, after F53)

**Post hoc.** The idea came from seeing that one copy is our worst exam, so it can only help us. Therefore:
- **The result of F50 stays NOT PASSED, whatever J6e shows**, also if the new interval is above 0. The paper keeps the official 158-exam result first and adds the new one as a sensitivity check, whatever it is.
- Copies are found only by identical saved probability maps, never by a score or a Dice. One exam of every group stays. **No other exam is removed.**
- J6e reads the saved files of J6c. No network runs, nothing is trained or changed.

## Entry F55 · 2 January 2027 · J6e result (rule F54): every Prostate158 exam counted once

File: `journal/output/j6e-runned.ipynb`. Code unchanged, no errors, 38 s. The official block repeats F50 exactly.

- **Three exams are stored twice:** 057 = 129, 070 = 071, 104 = 105 (identical probability maps of all three networks). So there are 155 different exams.
- 070/071 and 104/105 also have the same scores. **057/129 have the same maps but slightly different scores** in the saved E1 results (for example DP 0.8735 and 0.8518), so their labels probably differ a little. J6e keeps the first number of each pair.

| Ours - nnU-Net, P2 | Difference | Better on |
|---|---|---|
| Official, 158 exams (F50) | +0.0059 [-0.0080, +0.0170] | 100 |
| Every exam once, 155 exams | +0.0101 [-0.0012, +0.0194] | 100 |

- Every exam once: ours P1 0.8957, P2 0.8895, HD95 4.36; nnU-Net P1 0.8890, P2 0.8794, HD95 5.02.
- **The result stays NOT PASSED.** By F54 this would hold for any outcome, and here the interval still contains 0 as well.
- **All planned runs are done.**

## Entry F56 · 2 January 2027 · correction found while writing the paper: the budget of the MAX-MIN colony in fx10a

- No new run. We counted the evaluations in the saved fx10a files.
- **The MAX-MIN colony stops after ten rounds without improvement.** 54 % of its 320 test runs used fewer than 1,000 evaluations (mean 706, lowest 221). All other optimisers used exactly 1,000.
- So "same budget for all" is true as an upper limit only. The ACO Dice (0.812) may be a little too low.
- **The main conclusion does not depend on it:** ACS, the other ant colony, used the full budget (0.816) and is also below DV (0.835).
- The test is not repeated. The paper states this in Section VI and in the limitations.
