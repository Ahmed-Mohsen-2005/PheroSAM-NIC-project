# PheroSAM-3D — Phase 2 findings (Steps 1–6)

Nov 29, 2026 · @Omar Hazem

## Overview

After Step 4, our method reaches **0.700 Dice** on the 12 development scans. It beats random search, PSO, greedy propagation and the U-Net alone, but ties with DP. The limit is the label-free score, not the search: without labels, nothing tells the score where the prostate ends.

Phase 2 turns the week 7 baseline into the full method and evaluates it. The ant colony picks one MedSAM box per MRI slice and then **nudges** each box (move or resize by up to 15%, ACO\_R) so the whole 3D outline scores best. MedSAM stays frozen.

The work runs as six small Kaggle notebooks, each checked before the next:

1. **Step 1** prepares everything once: trains the U-Net, saves its guesses and MedSAM's image embeddings.
2. **Step 2** gives the first comparison of all methods on the 12 week 7 scans.
3. **Step 3** cleans the U-Net output and compares again.
4. **Step 4** finds out why the score prefers wrong answers.
5. **Step 5** is the final comparison on the 74 held-out scans (to be added).
6. **Step 6** tests corrections, flags and "why not DP" (to be added).

## Common setup

All steps share the data, the methods and the rules below; only the change named in each step differs.

**Data.** Multi-site prostate T2 MRI from 6 hospitals. The U-Net learns from RUNMC only (24 training scans; 6 validation scans for choosing settings). The other 5 hospitals are unseen test domains: 86 scans in total.

**Development vs held-out scans.** Steps 2–4 use the same 12 scans as week 7 (4 each from BMC, BIDMC, HK). Because design decisions were made by looking at them, they are the **development set**. The final results (Steps 5–6) use the **other 74 scans**, with settings frozen beforehand.

**Methods compared**, all on the same candidate boxes:

| Group | Methods | What it tells us |
| --- | --- | --- |
| Simple pipelines | U-Net only; MedSAM best box per slice; MedSAM greedy propagation | Is a 3D search worth it at all? |
| Other optimizers | DP (Viterbi); random search; GA; PSO; simulated annealing; MMAS without nudging | Why ants, and why not DP? |
| Ours | MMAS + DP seed + ACO\_R nudging | The full method |
| Upper bounds (use the ground truth) | Perfect choice among the U-Net boxes; perfect boxes | How much room there is |

**Equal budget.** Every search method gets exactly 600 score evaluations per scan (20 ants × 30 rounds) and 3 random seeds. A counter refuses anything beyond that.

**The label-free score** every method maximises: confidence of the chosen outlines + smoothness between neighbouring slices + agreement with the U-Net + shape plausibility − a penalty for broken pieces. No ground truth is used inside any method except the two upper bounds.

**Metrics.** 3D Dice (1 = perfect), HD95 boundary error in mm, false slices (prostate drawn where there is none), missed slices, Wilcoxon signed-rank test per scan with Holm correction.

## Step 1 — Prepare everything once

Step 1 worked: the U-Net improved to 0.870 on RUNMC, MedSAM checks passed, and encoding became about 5× faster. BIDMC remains the weak hospital because of a probe next to the prostate.

**What we did** (notebook `phase2_step1_prepare.ipynb`, about 45 minutes on a T4):

- Trained the U-Net on RUNMC only. New in Phase 2: every slice is resized to 0.6 mm pixels first, so the prostate has the same size in pixels at every hospital; training adds random zoom, rotation and brightness changes.
- Ran the U-Net on all 92 scans (86 test + 6 validation) and saved its probability maps.
- Ran MedSAM's slow image encoder once on all 3,421 slices and saved the results. The 1024×1024 resize now runs on the GPU.
- Measured typical prostate size on the RUNMC training masks: about 60 ml and 50 mm long.

**Checks**

| Check | Result | Week 7 |
| --- | --- | --- |
| U-Net Dice on RUNMC validation | 0.870 | 0.844 |
| GPU resize vs MedSAM's own resize (embedding similarity, should be > 0.99) | 0.9983 | — |
| MedSAM with the true box (2D Dice) | 0.945 | 0.956 |
| Encoding time | 0.47 s per slice (27 min for all) | 2.6 s per slice |

**U-Net alone per hospital** (all scans of each hospital; week 7 used only 4 each)

| Hospital | Scans | Mean Dice | Worst | Best |
| --- | --- | --- | --- | --- |
| HK | 12 | 0.800 | 0.678 | 0.898 |
| UCL | 13 | 0.779 | 0.616 | 0.857 |
| BMC | 30 | 0.708 | 0.207 | 0.879 |
| I2CVB | 19 | 0.642 | 0.371 | 0.826 |
| BIDMC | 12 | 0.356 | 0.000 | 0.750 |

**Finding: BIDMC fails because of the probe, not pixel size.** BIDMC scans have a large balloon-shaped endorectal probe pressed against the prostate; RUNMC has none. The pictures showed two mistakes: the U-Net segments inside the balloon (Case03, 09, 12), or outlines only part of the prostate (Case00, 07, 10). The pixel-size fix therefore did not help BIDMC (0.358 → 0.356).

## Step 2 — First comparison on the 12 development scans

Every method improved by about 0.06 Dice over week 7, but all search methods ended at the same Dice, about 0.665. The cause was false slices from the U-Net, which every method inherited.

**What we did** (notebook `phase2_step2_compare.ipynb`, 30 minutes):

- Loaded Step 1's saved files, so nothing slow was redone.
- Chose the score settings on the 6 RUNMC validation scans only: confidence = MedSAM's **stability score** (it matched real quality at 0.72 vs 0.37 for its predicted IoU) and weights agree 0.5, shape 0.5, penalty 0.1.
- Ran every method, 3 seeds each, on the same 12 scans as week 7. Per-method Dice for Step 2 and Step 3 is in the Step 3 chart.

**Results in words**

- All search methods landed at 0.63–0.67 Dice; ours 0.665, DP 0.666, MMAS without nudging 0.671. Greedy propagation was worst at 0.375.
- Our method found the **highest score** of all optimizers (2.264) and was significantly better than random search, PSO and greedy propagation (Holm p < 0.05), even with 12 scans.
- **Nudging works on some slices:** on 14% of prostate slices the nudged box beat every box the U-Net offered. Week 7 could not do this at all.
- Every method kept 5–6 false slices per scan; HD95 was about 20 mm.

**Checks**

| Check | Step 2 | Week 7 |
| --- | --- | --- |
| Room to gain by choosing better boxes (perfect choice − best box) | 0.072 | 0.056 |
| Room to gain from better boxes (perfect boxes − perfect choice) | 0.149 | 0.238 |
| Prostate slices with at least one good box (Dice ≥ 0.7) | 0.656 | 0.53 |
| MedSAM confidence vs real slice quality (Spearman) | 0.602 | 0.33 |
| Score vs real Dice over random paths (median Spearman) | 0.715 | 0.84 |
| Scans where the perfect answer scores higher than DP's | 5 of 12 | — |

**Why the methods tied.** The U-Net marked prostate on about 8.5 slices per scan where there was none. The search window then covered almost the whole scan (for example all 32 slices of BMC Case12, whose prostate spans 11). That shared error hid the differences between methods.

**Cost.** PSO was the slowest method (57 s per scan, about 6,500 MedSAM calls); ours took 14 s per scan for 3 seeds.

## Step 3 — Clean the U-Net output, then compare again

Cleaning the U-Net output raised our method from 0.665 to **0.700 Dice** and halved the boundary error. But ours still ties with DP (0.698), because the score itself prefers wrong answers.

**What we did** (notebook `phase2_step3_clean_unet.ipynb`, 28 minutes). One change from Step 2: before anything else, keep only the U-Net's **biggest connected 3D blob** (the standard nnU-Net clean-up). Also keep the second-biggest blob if it is at least 25% as large, because on BIDMC the biggest blob sometimes sits inside the probe. Candidate boxes come from each kept blob. Everything else stayed the same; settings were re-chosen on RUNMC (confidence = stability; weights agree 1, shape 0, penalty 0).

&#91;embedded content: Step 2 and Step 3 notebook outputs · 12 development scans (BMC, BIDMC, HK) · search methods averaged over 3 seeds\]

The three methods that search the slice graph directly (DP, MMAS, ours) gained about 0.03; GA, simulated annealing and best box did not move. The cleaned U-Net alone dropped to 0.610, because on two BIDMC scans its biggest blob is the probe (Dice 0 there); the second-blob candidates let the search recover those.

**What the clean-up changed**

| Measure | Step 2 | Step 3 |
| --- | --- | --- |
| False U-Net slices per scan | 8.5 | 4.7 |
| False slices in our result | 5.4 | 3.6 |
| HD95 boundary error, ours | 20.2 mm | 13.4 mm |
| BIDMC Dice, ours | 0.448 | 0.528 |
| Prostate slices where the nudged box beats every U-Net box | 14% | 17% (up to 45% on HK) |
| Scans where the perfect answer scores higher than DP's | 5 of 12 | **1 of 12** |

**Statistics (12 scans, Holm-corrected).** Ours is significantly better than random search, PSO, greedy propagation and the cleaned U-Net. It is +0.03 ahead of GA, simulated annealing and best box (not significant with 12 scans) and equal to DP and MMAS.

**The remaining problem.** The false slices left (4.7 per scan) sit right next to the real prostate: the U-Net outline runs a few slices past each end, so they belong to the main blob. And on 11 of 12 scans the perfect answer gets a lower score than DP's answer. Our method finds the highest score of all methods (2.372), so better searching cannot help until the score is right. Step 4 looks into why.

## Step 4 — Why the score prefers the wrong answer

No label-free signal we have can tell the last real prostate slice from the first slice past it: there, MedSAM and the U-Net are almost as sure as on real prostate. None of 10 score fixes improved Dice, so we kept the Step 3 settings.

**What we did** (notebook `phase2_step4_score_check.ipynb`, under 1 minute of computing). No slow methods; on the 12 development scans:

1. Split the score of the perfect answer and of DP's answer into their five parts.
2. Compared what the score sees on slices with and without prostate.
3. Tried 10 versions of the score, measuring how often the perfect answer wins and what Dice DP and the colony reach.

**1. No single part is to blame.** Three parts all prefer DP's (wrong) answer.

| Score part | Weight | Perfect answer | DP's answer | Favours DP on |
| --- | --- | --- | --- | --- |
| Confidence | 1 | 0.786 | 0.866 | 12 of 12 scans |
| Smoothness | 1 | 0.620 | 0.662 | 12 of 12 |
| Agreement with the U-Net | 1 | 0.761 | 0.833 | 10 of 12 |
| Shape | 0 | 0.842 | 0.878 | 8 of 12 |
| Penalty (pieces) | 0 | 0.08 | 0.33 | 0 of 12 |

**2. The slices past the ends look like prostate to every signal.**

| Window slices | Count | MedSAM confidence | U-Net probability inside the outline | "No object" score |
| --- | --- | --- | --- | --- |
| With prostate | 202 | 0.851 | 0.907 | 0.121 |
| Without prostate | 56 | 0.788 | 0.888 | 0.377 |

The wrong slices are not random spots (Step 3 removed those). They are the slices just past the two ends of the gland, where the prostate fades out and the tissue looks almost the same.

**3. The fixes we tried**

| Version of the score | Perfect answer wins | DP Dice | Colony Dice | Colony false slices |
| --- | --- | --- | --- | --- |
| Step 3 setting (kept) | 1 of 12 | 0.698 | 0.699 | 3.58 |
| "No object" next to anything counts as 0.7 overlap | 0 of 12 | 0.696 | 0.697 | 3.25 |
| … counts as 0.9 overlap | 0 of 12 | 0.693 | 0.697 | 2.83 |
| "No object" easier | 1 of 12 | 0.693 | 0.696 | 2.92 |
| Shape part on | 1 of 12 | 0.698 | 0.697 | 3.58 |
| Shape part strict | 1 of 12 | 0.698 | 0.687 | 3.58 |
| Trust an outline only where the U-Net agrees | 0 of 12 | 0.678 | 0.688 | 3.00 |
| … + 0.7 overlap | 0 of 12 | 0.673 | 0.681 | 2.83 |
| … + shape on | 1 of 12 | 0.678 | 0.688 | 3.25 |
| All of the above together | **8 of 12** | 0.638 | 0.669 | 2.50 |

The combined version makes the perfect answer win on 8 of 12 scans and cuts false slices, but Dice drops: removing the doubtful end slices also removes real ones.

**Decision.** Stop tuning the score and freeze the Step 3 settings. Where the gland ends is a limit of label-free signals; we report it as a finding and limitation. It is exactly what a doctor's correction can fix, which Step 6 tests.

## Step 5 — Final comparison on the 74 held-out scans (to fill in)

*Result: to be added after the run.* This step gives the main numbers of the Phase 2 report.

**What it runs** (notebook `phase2_step5_final_heldout.ipynb`, about 3–4 hours): every method on the **74 scans not used in Steps 2–4** (all 5 unseen hospitals), with the **frozen Step 3 settings** (confidence = stability; weights confidence 1, smoothness 1, agreement 1) and the U-Net clean-up. Same 600-evaluation budget and 3 seeds per method.

- [ ] Run Step 5 on Kaggle and download the output
- [ ] Fill in the tables below from `table_main_results.csv`, `table_dice_by_hospital.csv`, `table_statistics.csv`, `table_error_by_position.csv` and `table_worst10_causes.csv`
- [ ] Write the result sentence at the top of this section

**Main results**

| Method | Dice | HD95 (mm) | False slices | Missed slices |
| --- | --- | --- | --- | --- |
| U-Net only (cleaned) |  |  |  |  |
| MedSAM best box |  |  |  |  |
| MedSAM greedy propagation |  |  |  |  |
| DP (Viterbi) |  |  |  |  |
| Random search |  |  |  |  |
| GA |  |  |  |  |
| PSO |  |  |  |  |
| Simulated annealing |  |  |  |  |
| MMAS without nudging |  |  |  |  |
| **Ours** |  |  |  |  |
| Perfect choice (upper bound) |  |  |  |  |
| Perfect boxes (upper bound) |  |  |  |  |

**Dice per hospital** (ours vs the main baselines)

| Hospital | Scans | Ours | DP | Simulated annealing | Greedy | U-Net only |
| --- | --- | --- | --- | --- | --- | --- |
| BMC | 26 |  |  |  |  |  |
| BIDMC | 8 |  |  |  |  |  |
| HK | 8 |  |  |  |  |  |
| I2CVB | 19 |  |  |  |  |  |
| UCL | 13 |  |  |  |  |  |

**Statistics** (Wilcoxon, Holm-corrected, 74 scans)

| Ours vs | Mean Dice difference | Ours better on | Holm p | Significant? |
| --- | --- | --- | --- | --- |
| DP |  |  |  |  |
| MMAS without nudging |  |  |  |  |
| GA |  |  |  |  |
| PSO |  |  |  |  |
| Simulated annealing |  |  |  |  |
| MedSAM best box |  |  |  |  |
| Greedy propagation |  |  |  |  |

**Error analysis** (required by the course)

- Dice by position in the gland (first / middle / last third):
- Hardest hospital and why (U-Net quality, candidate recall):
- Causes of the 10 worst scans:

## Step 6 — Corrections, flags and "why not DP" (to fill in)

*Result: to be added after the run.* This step tests what only the ant colony can do, on the same 74 held-out scans with the same frozen settings.

**What it runs** (notebook `phase2_step6_corrections_flags.ipynb`, about 1.5–2.5 hours):

1. **Doctor corrections (RQ4).** A simulated doctor looks at the 3 slices the colony is least sure about (highest pheromone disagreement) and fixes the worst one with its true box, or marks "no prostate here". The colony re-optimises for 10 rounds from its pheromone. DP and greedy propagation get the same fixed slices. Measured after 1, 2, 3 and 5 fixes.
2. **Flags (RQ5).** How many of the 3 truly worst slices fall among the 3 flagged slices, vs the 3 lowest-confidence slices and 3 random slices.
3. **Why not DP (RQ2).** The 3D parts of the score (agreement, shape, penalty) are multiplied by λ = 0, 0.25, 0.5, 1, 2, 4; how much higher a score the colony reaches than DP, which cannot see those parts.

- [ ] Run Step 6 on Kaggle and download the output
- [ ] Fill in the tables below from `table_corrections.csv`, `table_corrections_statistics.csv`, `table_flags.csv` and `table_why_not_dp.csv`
- [ ] Write the result sentence at the top of this section

**Dice after doctor fixes**

| Fixes | Ours (colony) | DP + same fixes | Greedy + same fixes |
| --- | --- | --- | --- |
| 0 |  |  |  |
| 1 |  |  |  |
| 2 |  |  |  |
| 3 |  |  |  |
| 5 |  |  |  |

Share of fixes that were "no prostate on this slice": —

**Flags: share of the 3 worst slices caught**

| Flags chosen by | Worst slices caught |
| --- | --- |
| Pheromone disagreement (ours) |  |
| Lowest confidence |  |
| Random |  |

**Why not DP: score gap as the 3D parts get stronger**

| λ | Score gap, colony − DP | Score gap, colony + nudging − DP | Colony + nudging beats DP on | Dice DP | Dice ours |
| --- | --- | --- | --- | --- | --- |
| 0 |  |  |  |  |  |
| 0.25 |  |  |  |  |  |
| 0.5 |  |  |  |  |  |
| 1 |  |  |  |  |  |
| 2 |  |  |  |  |  |
| 4 |  |  |  |  |  |

## Findings so far, departures from the plan, limitations

So far the colony is the best optimiser of the score, but the score, not the search, limits Dice. The Step 5 and Step 6 results decide how strong each claim is.

**Findings (development scans, Steps 1–4)**

1. MedSAM's stability score tracks real outline quality far better than its own predicted IoU (0.57–0.72 vs 0.33–0.37).
2. Our method reaches the highest score of all optimisers under the same budget and beats random search, PSO and greedy propagation significantly.
3. Nudging boxes (ACO\_R) produces an outline better than every U-Net box on 14–17% of prostate slices, up to 45% on some scans.
4. Greedy propagation, the common copy-forward approach, is clearly worst (0.375 Dice): one wrong slice spreads through the scan.
5. Cleaning the U-Net output (biggest 3D blob) raised DP, MMAS and ours by about 0.03 and cut boundary error from about 20 to 13 mm.
6. Without labels, the end of the gland cannot be located: the slices just past each end look like prostate to MedSAM and the U-Net. This is why ours ties with DP on Dice, and why doctor corrections matter.

**Departures from the implementation plan** (state these in the report)

| Plan | What we did | Why |
| --- | --- | --- |
| nnU-Net v2 proposer | Improved small U-Net (common pixel spacing, zoom and brightness augmentation) | Plan's documented fallback; faster on Kaggle |
| 3D shape autoencoder | Simple shape priors (volume, length, slice-area profile) | Plan's documented fallback; its weight ended at 0 anyway |
| One ACO\_R archive per slice, refine from round 1 | One archive per (slice, candidate box); 10 rounds of plain MMAS first, then about 2 nudged slices per ant | The literal version scored below plain MMAS in testing |
| Optuna tuning | Small grid over score weights on RUNMC validation | Time; still never tuned on test scans |
| Apex / mid-gland / base | First / middle / last third of the gland's slices | Scan orientation differs between hospitals |
| Random search in the same space as ours | Random search without nudging | Sanity check only; its 6,000 MedSAM calls per scan were too slow |

**Limitations**

- The 12 development scans guided design decisions; only Steps 5–6 (74 other scans) are clean held-out results.
- The simulated doctor uses the true box, as is standard in interactive-segmentation papers.
- The leakage check (does MedSAM's training data include these prostate sources?) is still open and must be done by hand.
- The MedSAM checkpoint is the community copy (sha256 starting 34b34b78); its source should be stated.
- One organ only; competing colonies, pheromone memory and the MedSAM2 plug-in remain future work.

**Notebooks**

| Step | Notebook to run | Kaggle run (output) | Time |
| --- | --- | --- | --- |
| 1 | `phase2_step1_prepare.ipynb` | `nic-step1.ipynb` (Kaggle: nic-ph2-step1) | \~45 min |
| 2 | `phase2_step2_compare.ipynb` | `nic-ph2-step2.ipynb` | 30 min |
| 3 | `phase2_step3_clean_unet.ipynb` | `NIC_PH2_step3.ipynb` | 28 min |
| 4 | `phase2_step4_score_check.ipynb` | `nic-ph2-step4.ipynb` | < 1 min of computing |
| 5 | `phase2_step5_final_heldout.ipynb` | to be added | \~3–4 h |
| 6 | `phase2_step6_corrections_flags.ipynb` | to be added | \~1.5–2.5 h |

Steps 2–6 take the saved Step 1 notebook output as their Kaggle input.
