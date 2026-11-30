# PheroSAM-3D — Phase 2 findings (Steps 1–7)

Nov 30, 2026 · @Omar Hazem

## In plain words: Steps 1–7 at a glance

*A short explanation of everything we did and found. The detailed tables follow in the sections below.*

### The goal

Doctors need a 3D outline of the prostate in an MRI scan, which is a stack of 20–60 slices. **MedSAM** outlines very well on a single slice, but only if someone draws a **box** around the prostate on that slice.

Our idea (**PheroSAM-3D**):

1. A small network (the **U-Net**) suggests a few possible boxes on every slice.
2. An **ant colony** picks the best box on each slice, and can also **nudge** a box (move or resize it a little) so the whole 3D result looks right.
3. **DP** (a classic exact method) gives the ants a good starting point.
4. If a doctor corrects one slice, the ants re-optimise the whole scan.

To prove it works, we compare it with simpler methods under the **same budget**: DP, a genetic algorithm (GA), particle swarm (PSO), simulated annealing (SA), random search, and "greedy propagation" (copy the box from one slice to the next).

The U-Net learns from **one hospital only** (RUNMC) and is tested on **5 other hospitals** it has never seen, since moving to a new hospital is a real problem in medical AI.

### Step 1: preparation

**What:** the slow work, done once and saved. We trained the U-Net on RUNMC (with images resized so the prostate looks the same size at every hospital), saved its guesses for all 92 scans, and ran the slow part of MedSAM once on all 3,421 slices.

**Results:** the U-Net reached **0.870** Dice on its own hospital (week 7: 0.844), MedSAM's checks passed, and processing became **5× faster** (0.47 s per slice).

**Finding:** the U-Net fails on **BIDMC** (0.36) because those scans have a **probe** pressed against the prostate. The U-Net sometimes outlines the probe instead.

### Step 2: first comparison (12 scans)

**What:** all methods on the same 12 scans as week 7.

**Results:** everything improved by about +0.06 over week 7, but all search methods **tied** at about 0.665.

**Why:** the U-Net marked prostate on about 8.5 empty slices per scan, and every method inherited those fake slices. That shared mistake hid the differences between methods.

### Step 3: clean the U-Net output

**What:** keep only the U-Net's biggest 3D blob (plus the second one, for the BIDMC probe problem).

**Results:** ours went from 0.665 to **0.700**, and the boundary error halved. But ours still **tied with DP**.

**Why:** the **score** the methods try to maximise gave the perfect answer a *lower* score than DP's answer on 11 of 12 scans.

### Step 4: why is the score wrong?

**What:** a quick diagnostic. We split the score into its parts, compared slices with and without prostate, and tried 10 fixes.

**Finding:** the slices **just past the two ends of the prostate** look like prostate to both MedSAM and the U-Net. Without labels, nothing can tell where the gland ends. None of the fixes helped, so we **froze the settings** and recorded this as a key finding and limitation.

**Important:** because we made decisions by looking at these 12 scans, they are the **development set**. The final results use only the **other 74 scans**, which we never looked at.

### Step 5: final comparison (74 unseen scans), the main result

**Results:**

- **Ours is the most accurate method: 0.751 Dice.**
- It is **significantly better than every other method**, including DP (+0.007, better on 54 of 74 scans), simulated annealing (+0.005) and plain MMAS (+0.004).
- It is far better than greedy propagation (0.423).
- It is ahead of DP at **every hospital**, and gives the **smoothest** outlines.

**Honest part:** the margins over the strongest methods are **small** (under 0.01), but very consistent.

**Error analysis:** 9 of the 10 worst scans fail **at the gland's ends**; the last third of the gland is the hardest part; BIDMC is the hardest hospital (0.56), because of the probe.

### Step 6: what only the ants can do

- **Doctor corrections:** every method improves with fixes (ours 0.751 → 0.796 after 5), and ours stays ahead. But **ours and DP gain the same** from each fix, so the claim that the ants spread a fix further is not supported.
- **Flags** (which slices to show a doctor): the ants' disagreement finds bad slices **twice as well as random**, but **not better** than simply picking MedSAM's least confident slices.
- **"Why not DP?":** when the score's 3D parts get stronger, the ants beat DP's score on **every scan**. But a higher score does not give a better outline, the same lesson as Step 4.

### Step 7: ablations, a fairer baseline, figures

- **Ablations** (remove one part of our method at a time): removing the **DP seed** costs 0.005 and removing the **nudging** costs 0.003, both significant. Switching Ant System for MMAS, or turning the shape part on, makes no clear difference. So **two of the proposal's own ideas really help**.
- **Fairer greedy** (stops when the U-Net sees no prostate): 0.477, still far behind ours (0.751). Copying boxes slice by slice both overshoots the gland and shrinks the outline, so greedy is genuinely weak, not just badly implemented.
- **Corrections to reach Dice ≥ 0.80:** ours 66% of scans after 5 fixes, DP 64%, greedy 11%.
- **Figures:** example slices with the ants' disagreement map; a score-vs-Dice plot showing the perfect answer always scores *below* DP's yet is more accurate; examples of the two error types (the probe, and the gland's end).

### The big picture

**What we can claim:**

1. PheroSAM-3D is the **most accurate** method on unseen hospitals, under an equal budget.
2. Its **DP seed** and **box nudging** each help significantly.
3. It **beats copy-forward (greedy) methods by a lot** (+0.27 to +0.33).
4. An honest finding: **without labels, no method can tell where the prostate ends**. That is the main source of error for every method.

**What we should state carefully:** the margins over DP and the other strong methods are small; doctor corrections and flags showed **no advantage over DP or simple confidence**.

**What is left:** for Phase 2, the leakage check, the v1.0 tag and the Phase 2 report; later, the AMOS multi-organ experiment (competing colonies), where the ants could beat DP more clearly.

---

## Summary of all results

*Key numbers from every step in one place. Dice: 1 = perfect outline.*

### Results step by step

| Step | Scans | What changed | Key results |
| --- | --- | --- | --- |
| 1. Prepare | 92 (all) | U-Net on a common pixel size; MedSAM run once and saved | U-Net 0.870 on RUNMC (week 7: 0.844); MedSAM checks 0.998 / 0.945; 0.47 s per slice (5× faster); BIDMC U-Net only 0.356 (probe) |
| 2. First comparison | 12 development | All methods, equal budget, 3 seeds | All methods +0.06 over week 7; all search methods tie at ~0.665; greedy 0.375; ~8.5 false U-Net slices per scan |
| 3. Clean the U-Net | 12 development | Keep the U-Net's biggest 3D blob | Ours 0.665 → 0.700; HD95 20.2 → 13.4 mm; still ties DP (0.698); perfect answer scores above DP on 1 of 12 scans |
| 4. Score check | 12 development | Diagnostic only; 10 score fixes tried | Slices past the gland's ends look like prostate (MedSAM 0.79 vs 0.85; U-Net 0.89 vs 0.91); no fix raised Dice; settings frozen |
| 5. Final comparison | 74 held-out | Frozen settings | **Ours 0.751, best of all, significantly better than every method** (DP +0.007, SA +0.005, MMAS +0.004, greedy +0.328); 9 of 10 worst scans fail at the gland's ends |
| 6. Corrections, flags, why not DP | 74 held-out | Doctor fixes, flags, 3D-score sweep | 5 fixes: ours 0.796, DP 0.791, greedy 0.615 (same gain for ours and DP); flags 0.29 vs lowest-confidence 0.34 vs random 0.16; ours beats DP's score on every scan once the 3D parts are on |
| 7. Ablations, fairer greedy | 74 held-out | Remove one part at a time; greedy that stops | DP seed +0.005 and nudging +0.003 (both significant); Ant System and shape part: no clear effect; fairer greedy 0.477; Dice ≥ 0.80 after 5 fixes: ours 66%, DP 64%, greedy 11% |

### Final accuracy on the 74 held-out scans

| Method | Dice | Ours better on (of 74) | Significant? |
| --- | --- | --- | --- |
| Perfect boxes (upper bound) | 0.876 | — | — |
| Perfect choice (upper bound) | 0.828 | — | — |
| **Ours: MMAS + DP seed + nudging** | **0.751** | — | — |
| MMAS without nudging | 0.747 | 53 | Yes |
| Simulated annealing | 0.746 | 51 | Yes |
| DP (Viterbi) | 0.744 | 54 | Yes |
| GA | 0.742 | 56 | Yes |
| MedSAM best box | 0.738 | 59 | Yes |
| U-Net only (cleaned) | 0.738 | 51 | Yes |
| Random search | 0.719 | 64 | Yes |
| PSO | 0.711 | 69 | Yes |
| Greedy, fairer (stops at the gland's end) | 0.477 | 62 | Yes |
| Greedy, original | 0.423 | 68 | Yes |

### Which parts of our method matter (Step 7)

| Part removed or changed | Dice | Effect | Significant? |
| --- | --- | --- | --- |
| None (full method) | 0.751 | — | — |
| No DP seed | 0.746 | −0.005 | Yes |
| No nudging (ACO\_R off) | 0.748 | −0.003 | Yes |
| Ant System instead of MMAS | 0.749 | −0.002 | No |
| Shape part switched on | 0.750 | −0.001 | No |

### Where the errors are (held-out scans, ours)

| Where | Dice |
| --- | --- |
| First third of the gland | 0.821 |
| Middle third | 0.858 |
| Last third | 0.721 |
| Best hospital (HK) | 0.831 |
| Worst hospital (BIDMC, probe) | 0.562 |

Causes of the 10 worst scans: 9 wrong "no object" at the gland's ends, 1 U-Net missed the prostate.

### Research questions

| Question | Answer |
| --- | --- |
| RQ1: Does the colony beat the baselines? | Yes, all of them, significantly; by small margins over DP, SA and MMAS, by a lot over greedy |
| RQ2: When is DP not enough? | When the score has 3D parts, the colony beats DP's score on every scan; the DP seed itself helps (+0.005) |
| RQ3: Competing colonies for several organs | Not tested yet (needs AMOS) |
| RQ4: Do corrections spread better through the colony? | No: fixes help ours and DP equally |
| RQ5: Does the score track Dice; do flags find wrong slices? | The score tracks Dice broadly (0.90) but not at the top; flags beat random but not lowest confidence |
| RQ6: MedSAM2 plug-in | Not tested (future work) |

---

## Overview

On 74 unseen scans, our method reaches **0.751 Dice**, the best of all methods and significantly better than each one, including DP (+0.007). The margins over the strongest search methods are small: the label-free score cannot tell where the prostate ends, which limits every method. The ablations show that two of the proposal's ideas, the DP seed and the box nudging (ACO\_R), each help significantly.

Phase 2 turns the week 7 baseline into the full method and evaluates it. The ant colony picks one MedSAM box per MRI slice and then **nudges** each box (move or resize by up to 15%, ACO\_R) so the whole 3D outline scores best. MedSAM stays frozen.

The work ran as seven small Kaggle notebooks, each checked before the next:

1. **Step 1** prepares everything once: trains the U-Net, saves its guesses and MedSAM's image embeddings.
2. **Step 2** gives the first comparison of all methods on the 12 week 7 scans.
3. **Step 3** cleans the U-Net output and compares again.
4. **Step 4** finds out why the score prefers wrong answers.
5. **Step 5** is the final comparison on the 74 held-out scans.
6. **Step 6** tests corrections, flags and "why not DP".
7. **Step 7** runs the ablations, a fairer greedy baseline and the figures the report needs.

## Common setup

All steps share the data, the methods and the rules below; only the change named in each step differs.

**Data.** Multi-site prostate T2 MRI from 6 hospitals. The U-Net learns from RUNMC only (24 training scans; 6 validation scans for choosing settings). The other 5 hospitals are unseen test domains: 86 scans in total.

**Development vs held-out scans.** Steps 2–4 use the same 12 scans as week 7 (4 each from BMC, BIDMC, HK). Because design decisions were made by looking at them, they are the **development set**. The final results (Steps 5–7) use the **other 74 scans**, with settings frozen beforehand.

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

**Mean 3D Dice on the 12 development scans** (search methods averaged over 3 seeds)

| Method | Step 2 (raw U-Net) | Step 3 (cleaned U-Net) |
| --- | --- | --- |
| Perfect boxes (upper bound) | 0.887 | 0.887 |
| Perfect choice (upper bound) | 0.738 | 0.773 |
| **Ours: MMAS + DP seed + nudging** | 0.665 | **0.700** |
| MMAS without nudging | 0.671 | 0.700 |
| DP (Viterbi) | 0.666 | 0.698 |
| Simulated annealing | 0.669 | 0.669 |
| GA | 0.664 | 0.668 |
| MedSAM best box | 0.666 | 0.667 |
| U-Net only (raw) | 0.657 | 0.657 |
| PSO | 0.629 | 0.655 |
| Random search | 0.641 | 0.653 |
| MedSAM greedy propagation | 0.375 | 0.375 |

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

## Step 5 — Final comparison on the 74 held-out scans

Our method has the **highest Dice of all methods (0.751)** and is **significantly better than every other method, including DP** (+0.007, better on 54 of 74 scans, Holm p < 0.001). The gains over DP, MMAS and simulated annealing are small (0.004–0.007) but consistent.

**What we ran** (notebook `phase2_step5_final_heldout.ipynb`, 2 h 48 min): every method on the 74 scans never used for decisions (BMC 26, BIDMC 8, HK 8, I2CVB 19, UCL 13), with the frozen Step 3 settings and the U-Net clean-up, 600 score evaluations and 3 seeds per search method.

**Mean 3D Dice per method**

| Method | Dice |
| --- | --- |
| Perfect boxes (upper bound) | 0.876 |
| Perfect choice (upper bound) | 0.828 |
| **Ours: MMAS + DP seed + nudging** | **0.751** |
| MMAS without nudging | 0.747 |
| Simulated annealing | 0.746 |
| DP (Viterbi) | 0.744 |
| GA | 0.742 |
| MedSAM best box | 0.738 |
| U-Net only (cleaned) | 0.738 |
| Random search | 0.719 |
| PSO | 0.711 |
| MedSAM greedy propagation | 0.423 |

**Statistics: ours vs each method** (Wilcoxon per scan, Holm-corrected; all significant at 0.05)

| Ours vs | Mean Dice difference | Ours better / worse on (scans) | Holm p |
| --- | --- | --- | --- |
| MedSAM greedy propagation | +0.328 | 68 / 5 | < 0.001 |
| PSO | +0.040 | 69 / 4 | < 0.001 |
| Random search | +0.032 | 64 / 9 | < 0.001 |
| MedSAM best box | +0.013 | 59 / 14 | < 0.001 |
| U-Net only (cleaned) | +0.013 | 51 / 22 | 0.006 |
| GA | +0.009 | 56 / 17 | < 0.001 |
| DP (Viterbi) | +0.007 | 54 / 19 | < 0.001 |
| Simulated annealing | +0.005 | 51 / 22 | 0.001 |
| MMAS without nudging | +0.004 | 53 / 20 | < 0.001 |

**Other measures** (mean per scan)

| Method | HD95 (mm) | False slices | Missed slices | Jumps | MedSAM calls | Seconds per run |
| --- | --- | --- | --- | --- | --- | --- |
| U-Net only (cleaned) | 11.4 | 6.2 | 0.6 | 3.5 | 0 | 0 |
| MedSAM best box | 14.2 | 5.7 | 0.7 | 4.2 | 65 | < 0.01 |
| MedSAM greedy propagation | 28.5 | 22.7 | 0.0 | 2.4 | 38 | 0.3 |
| DP (Viterbi) | 14.3 | 5.5 | 0.9 | 1.9 | 65 | < 0.01 |
| Random search | 14.1 | 5.8 | 1.4 | 4.1 | 65 | 0.1 |
| GA | 14.2 | 5.6 | 0.8 | 3.2 | 1,667 | 8.2 |
| PSO | 14.2 | 5.6 | 1.1 | 4.4 | 6,520 | 27.1 |
| Simulated annealing | 14.2 | 5.9 | 0.7 | 2.7 | 293 | 2.3 |
| MMAS without nudging | 14.3 | 5.7 | 0.8 | 2.7 | 65 | 0.07 |
| **Ours** | 14.3 | 5.6 | 0.8 | **1.7** | 845 | 4.4 |
| Perfect choice (upper bound) | 7.5 | 0 | 0.3 | 1.9 | 65 | — |
| Perfect boxes (upper bound) | 4.1 | 0 | 0 | 1.4 | 17 | — |

Ours gives the **smoothest** result (fewest jumps between neighbouring slices: 1.7). False slices stay at about 5.6 for every search method. The cleaned U-Net alone has the lowest HD95 (11.4 mm) despite a lower Dice; we have not yet checked why.

**Per hospital** (mean 3D Dice)

| Hospital | Scans | Ours | DP | Simulated annealing | Greedy | U-Net only | Candidate recall | False slices (ours) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HK | 8 | 0.831 | 0.814 | 0.823 | 0.580 | 0.811 | 0.80 | 1.3 |
| UCL | 13 | 0.815 | 0.802 | 0.811 | 0.506 | 0.818 | 0.84 | 1.8 |
| BMC | 26 | 0.762 | 0.757 | 0.759 | 0.360 | 0.756 | 0.83 | 4.8 |
| I2CVB | 19 | 0.739 | 0.736 | 0.734 | 0.393 | 0.733 | 0.89 | 10.4 |
| BIDMC | 8 | 0.562 | 0.559 | 0.549 | 0.409 | 0.491 | 0.58 | 7.3 |

Ours is ahead of DP at every hospital.

**Checks on the held-out scans**

| Check | Value |
| --- | --- |
| Room to gain by choosing better boxes (perfect choice − best box) | 0.090 |
| Room to gain from better boxes (perfect boxes − perfect choice) | 0.047 |
| Prostate slices with at least one good box (Dice ≥ 0.7) | 0.81 |
| MedSAM confidence (stability) vs real slice quality (Spearman) | 0.69 |
| Score vs real Dice over random paths (median Spearman) | 0.90 |
| Scans where the perfect answer scores higher than DP's | **0 of 74** |
| Prostate slices where the nudged box beats every U-Net box | 19% |
| False U-Net slices per scan, before → after the clean-up | 12.6 → 7.1 |

**Error analysis**

- **Position in the gland:** our Dice is 0.821 on the first third, 0.858 in the middle and **0.721 on the last third**. The last third is the hardest for every method; even the perfect choice reaches only 0.741 there (perfect boxes: 0.851).
- **Hospitals:** BIDMC is hardest (0.562): the fewest good boxes (candidate recall 0.58) because of the probe. I2CVB has the most false slices (10.4) despite the most good boxes (0.89): the U-Net runs past the gland's ends on its thin-slice scans. Per scan, candidate recall and our Dice correlate at 0.46.
- **The 10 worst scans:** 9 are *wrong "no object" at the ends*, 1 is *U-Net missed the prostate* (BIDMC Case04, Dice 0). This confirms Step 4: where the gland ends is the main error.

## Step 6 — Corrections, flags and "why not DP"

Doctor fixes help every method and ours stays ahead (0.796 after 5 fixes, DP 0.791, greedy 0.615), but **the fixes do not spread better through the colony than through DP**: both gain the same. The flags beat random but not the lowest-confidence slices. Once the score's 3D parts are on, the colony beats DP's score on every scan, but Dice does not improve.

**What we ran** (notebook `phase2_step6_corrections_flags.ipynb`, 56 min) on the same 74 held-out scans with the frozen settings: our method once per scan, then flags, the "why not DP" sweep, and 1, 2, 3, 5 simulated doctor fixes.

### Doctor corrections (RQ4)

**Mean 3D Dice after each number of fixes** (every method gets the same fixed slices; the colony re-runs 10 rounds after each fix)

| Fixes | Ours (colony) | DP + same fixes | Greedy + same fixes |
| --- | --- | --- | --- |
| 0 | 0.751 | 0.744 | 0.423 |
| 1 | 0.761 | 0.755 | 0.471 |
| 2 | 0.771 | 0.765 | 0.507 |
| 3 | 0.780 | 0.773 | 0.552 |
| 5 | **0.796** | 0.791 | 0.615 |

| Comparison | Mean Dice difference | Ours better / worse on (scans) | p |
| --- | --- | --- | --- |
| Ours vs DP after 5 fixes | +0.006 | 47 / 25 | < 0.001 |
| Ours vs greedy after 5 fixes | +0.181 | 62 / 12 | < 0.001 |
| Dice **gain** from the 5 fixes: ours (+0.045) vs DP (+0.047) | −0.001 | 36 / 38 | 0.53 (no difference) |

44% of the fixes were "no prostate on this slice", which matches Step 4: the doubtful slices are at the gland's ends. Ours keeps its lead over DP after every fix, but each fix adds the same to both, so the colony does not spread a fix further than DP does. Greedy gains the most (+0.19), because each fix stops one of its runaway copies.

### Flags (RQ5): which slices to show a doctor

| Flags chosen by | Share of the 3 truly worst slices caught |
| --- | --- |
| Pheromone disagreement (ours) | 0.29 |
| Lowest confidence | 0.34 |
| Random | 0.16 |

Pheromone flags catch almost twice as many bad slices as random flags (p < 0.001), but no more than simply flagging the least confident slices (p = 0.31).

### Why not DP? (RQ2)

The score's 3D parts (agreement 1, shape 1, penalty 0.1) are multiplied by λ; DP cannot see them.

| λ | Score gap: colony − DP | Score gap: ours (with nudging) − DP | Colony beats DP's score on | Ours beats DP's score on | Dice DP | Dice ours |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.000 | 0.014 | 0 / 74 | 73 / 74 | 0.744 | 0.746 |
| 0.25 | 0.009 | 0.023 | 33 / 74 | 73 / 74 | 0.744 | 0.751 |
| 0.5 | 0.028 | 0.039 | 43 / 74 | 74 / 74 | 0.744 | 0.748 |
| 1 | 0.076 | 0.078 | 56 / 74 | 74 / 74 | 0.744 | 0.746 |
| 2 | 0.178 | 0.177 | 62 / 74 | 74 / 74 | 0.744 | 0.746 |
| 4 | 0.390 | 0.391 | 66 / 74 | 74 / 74 | 0.744 | 0.744 |

As designed, the gap grows with the 3D parts (0.01 → 0.39), and even at λ = 0 nudging beats DP's score on 73 of 74 scans, because nudged boxes are options DP never sees. But stronger 3D parts do not raise Dice (0.744–0.751): the score's best answer is still not the true one (Step 4).

## Step 7 — Ablations, a fairer greedy baseline, and the figures

The DP seed and the box nudging each help significantly; MMAS vs Ant System and the shape term make no clear difference. A fairer greedy baseline that stops at the gland's end is still far behind ours (0.477 vs 0.751).

**What we ran** (notebook `phase2_step7_ablations_figures.ipynb`, 79 min) on the same 74 held-out scans with the frozen settings, with Step 6's output attached for the corrections-to-target table.

### Ablations: which part of our method matters (ours = 0.751)

| Our method with… | Dice | Ours minus it | Ours better / worse on | Holm p |
| --- | --- | --- | --- | --- |
| No DP seed | 0.746 | +0.005 | 55 / 18 | < 0.001 |
| No nudging (ACO\_R off) | 0.748 | +0.003 | 48 / 25 | 0.004 |
| Ant System instead of MMAS | 0.749 | +0.002 | 44 / 29 | 0.053 (not significant) |
| Shape part switched on | 0.750 | +0.001 | 35 / 38 | 0.66 (no effect) |

Ours also has the fewest jumps between neighbouring slices (1.69, vs 1.85–2.37 for the ablations).

### A fairer greedy baseline

Our original greedy never stops at the gland's end (MedSAM always draws something in a box). The fairer version stops as soon as the U-Net sees no prostate on the next slice.

| Method | Dice | False slices | HD95 (mm) | Ours better / worse on |
| --- | --- | --- | --- | --- |
| Greedy, original | 0.423 | 22.7 | 28.5 | 68 / 5 |
| Greedy, fairer | 0.477 | 6.3 | 16.5 | 62 / 11 |
| **Ours** | **0.751** | 5.6 | 14.3 | — |

Stopping fixes greedy's runaway copies (false slices 22.7 → 6.3), but it stays far behind (ours +0.274, p < 0.001). The example figure shows why: each copied box shrinks a little, so after a few slices greedy outlines only part of the gland. Greedy's weakness is not caused by a weak implementation.

### Corrections needed to reach a target Dice

Share of the 74 scans at or above the target after each number of fixes:

| Target | Method | 0 fixes | 1 | 2 | 3 | 5 | Never within 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.80 | Ours | 0.49 | 0.53 | 0.54 | 0.57 | 0.66 | 0.34 |
| 0.80 | DP | 0.47 | 0.53 | 0.53 | 0.55 | 0.64 | 0.36 |
| 0.80 | Greedy | 0.00 | 0.03 | 0.04 | 0.07 | 0.11 | 0.86 |
| 0.85 | Ours | 0.24 | 0.28 | 0.28 | 0.31 | 0.37 | 0.62 |
| 0.85 | DP | 0.19 | 0.24 | 0.30 | 0.31 | 0.39 | 0.61 |
| 0.85 | Greedy | 0.00 | 0.00 | 0.01 | 0.01 | 0.04 | 0.95 |

Ours and DP need about the same number of fixes; both need far fewer than greedy. This matches Step 6.

### Figures (in the Step 7 notebook)

- **Example slices with the ants' disagreement map:** on a typical scan (BMC Case29) ours reaches 0.795, DP 0.790, greedy 0.25. Ours draws prostate on 6 slices before the gland starts (slices 4–9), and the disagreement (pheromone entropy) is flat at about 0.8 across slices, so it does not point at those wrong slices. This explains the weak flag result.
- **Score vs Dice:** the perfect choice scores **below** DP's answer on every scan, yet has a **higher** Dice. Random paths show that a higher score usually means a higher Dice, but not near the top. This is the clearest picture of the Step 4 finding.
- **One example per error cause:** BIDMC Case04, where the U-Net found the probe instead of the prostate; BMC Case00, where prostate is drawn over the bladder on a slice past the gland's end.

The 10 worst scans: 9 wrong "no object" at the ends, 1 U-Net missed the prostate (same as Step 5).

## Findings, departures from the plan, limitations

On unseen scans our method is the most accurate of all methods tested, but only by small margins over DP and the other strong search methods. Its clearest wins are over greedy propagation and in finding high scores; doctor corrections and flags showed no colony-specific advantage.

**Findings (Steps 1–7)**

1. On 74 unseen scans, ours has the **highest Dice (0.751)** and is significantly better than every other method: DP +0.007, MMAS without nudging +0.004, simulated annealing +0.005, GA +0.009. The margins over the strongest methods are small but consistent across scans and hospitals.
2. **Two of the proposal's ideas each help significantly:** the DP seed (+0.005) and the box nudging, ACO\_R (+0.003). MMAS vs Ant System and the shape term make no clear difference.
3. Ours gives the **smoothest** outlines (1.7 jumps between neighbouring slices vs 1.9 for DP).
4. Nudging produces an outline better than every U-Net box on **19% of prostate slices**.
5. **Greedy propagation** is by far the worst (0.423); even a fairer version that stops at the gland's end reaches only 0.477, and 0.615 after 5 doctor fixes. Copying boxes from slice to slice both runs past the gland and shrinks the outline.
6. MedSAM's **stability score** tracks outline quality much better than its own predicted IoU (0.57–0.72 vs 0.33–0.37).
7. **The main error is where the gland ends:** 9 of the 10 worst scans, the hardest part is the last third of the gland (0.721), and the perfect answer never scores higher than DP's (0 of 74 scans). Label-free signals cannot locate the ends.
8. **Doctor fixes** raise every method (ours 0.751 → 0.796 after 5 fixes) and ours stays ahead of DP, but a fix does not spread further through the colony than through DP (same gain, p = 0.53); both need about the same number of fixes to reach a target Dice.
9. **Pheromone flags** catch almost twice as many bad slices as random flags (0.29 vs 0.16), but no more than flagging the least confident slices (0.34).
10. **Why not DP:** with the score's 3D parts on, the colony beats DP's score on every scan (gap up to 0.39), but a higher score does not bring a higher Dice.
11. **BIDMC** is the hardest hospital (0.562) because its probe misleads the U-Net.

**Departures from the implementation plan** (state these in the report)

| Plan | What we did | Why |
| --- | --- | --- |
| nnU-Net v2 proposer | Improved small U-Net (common pixel spacing, zoom and brightness augmentation) | Plan's documented fallback; faster on Kaggle |
| 3D shape autoencoder | Simple shape priors (volume, length, slice-area profile) | Plan's documented fallback; its weight was tuned to 0, and switching it on had no effect (Step 7) |
| One ACO\_R archive per slice, refine from round 1 | One archive per (slice, candidate box); 10 rounds of plain MMAS first, then about 2 nudged slices per ant | The literal version scored below plain MMAS in testing |
| Optuna tuning | Small grid over score weights on RUNMC validation | Time; still never tuned on test scans |
| Apex / mid-gland / base | First / middle / last third of the gland's slices | Scan orientation differs between hospitals |
| Random search in the same space as ours | Random search without nudging | Sanity check only; its 6,000 MedSAM calls per scan were too slow |
| Budget in MedSAM decoder calls (proposal section 6.8) | Budget in score evaluations (600, as in the implementation plan); decoder calls reported separately | Both are reported; GA and PSO used more calls than ours |

**Limitations**

- The 12 development scans guided design decisions; the final results (Steps 5–7) come only from the other 74 scans, with settings frozen beforehand.
- The margins over DP, MMAS and simulated annealing are small (0.004–0.007 Dice), though consistent.
- Doctor corrections help ours and DP equally: the claim that the colony spreads a fix further is not supported.
- Pheromone flags are no better than lowest-confidence flags.
- In the main runs the only 3D part of the score is agreement with the U-Net (shape and penalty weights were tuned to 0).
- The simulated doctor uses the true box, as is standard in interactive-segmentation papers.
- The leakage check (does MedSAM's training data include these prostate sources?) is still open.
- The MedSAM checkpoint is the community copy (sha256 starting 34b34b78); its source should be stated.
- One organ only; competing colonies, pheromone memory and the MedSAM2 plug-in remain future work.

**Notebooks**

| Step | Notebook to run (`prostate/phase2/notebooks/`) | Finished run (`prostate/phase2/results/`) | Time |
| --- | --- | --- | --- |
| 1 | `phase2_step1_prepare.ipynb` | `phase2_step1_prepare_results.ipynb` (Kaggle: nic-ph2-step1) | ~45 min |
| 2 | `phase2_step2_compare.ipynb` | `phase2_step2_compare_results.ipynb` | 30 min |
| 3 | `phase2_step3_clean_unet.ipynb` | `phase2_step3_clean_unet_results.ipynb` | 28 min |
| 4 | `phase2_step4_score_check.ipynb` | `phase2_step4_score_check_results.ipynb` | < 1 min of computing |
| 5 | `phase2_step5_final_heldout.ipynb` | `phase2_step5_final_heldout_results.ipynb` | 2 h 48 min |
| 6 | `phase2_step6_corrections_flags.ipynb` | `phase2_step6_corrections_flags_results.ipynb` | 56 min |
| 7 | `phase2_step7_ablations_figures.ipynb` | `phase2_step7_ablations_figures_results.ipynb` | 79 min |

Steps 2–7 take the saved Step 1 notebook output as their Kaggle input; Step 7 also takes Step 6's output.
