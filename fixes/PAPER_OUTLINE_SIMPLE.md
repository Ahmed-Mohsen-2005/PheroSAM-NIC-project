# Paper outline: simplified and tightened

*13 December 2026. A shorter version of `fixes/PAPER_OUTLINE_REVIEWED.md`, which is the corrected copy of Ahmed's `fixes/PAPER_OUTLINE.md`. Every number is copied from those files and the fx10 result files; nothing new was run.*

**Three changes from the full outline:**
1. **3 contributions instead of 6.** C4 and C5 become evidence for contribution 3; C6 (the protocol) goes into the method section.
2. **The development history is cut to half a page.** The full history goes into the supplement (Appendix A of the reviewed outline).
3. **The headline lesson is:** *use an exact solver where the problem allows it; use nature-inspired search only for the parts that have no exact solver.*

**Rule for writing:**
- **"Test"** means the 64 unseen scans (fx10).
- **"Development"** means the 12 scans used while building the method.
- Never mix the two.

---

## 0. Title, story, contributions

**Title (suggestion):** *A Label-Free Surrogate Dice Lets a Frozen Foundation Model Segment at Unseen Hospitals: Exact Search Beats Nature-Inspired Optimisers*

**The story in 3 sentences:**
1. MedSAM segments well with a good box, but the tool that gives the boxes (nnU-Net) fails at new hospitals.
2. We generate many candidate outlines per slice and choose among them with a label-free score that estimates Dice. An exact solver (DV) picks the best combination.
3. On 64 unseen scans this beats MedSAM2 by +0.066. A fair benchmark shows that no nature-inspired optimiser beats the exact solver: the score, not the search, is the limit.

**Three contributions**

| # | Contribution | Main evidence (test, 64 scans) |
|---|---|---|
| **1** | **A label-free surrogate-Dice score, solved exactly (DV), for frozen MedSAM at new hospitals** | DV 0.835 vs MedSAM2 fair 0.769: **+0.066** [+0.046, +0.087], better on 57/64. vs nnU-Net +0.086; vs MedSAM + nnU-Net box +0.134. Never-used hospitals: 0.807 vs 0.727 |
| **2** | **A fair, pre-specified benchmark of 8 nature-inspired optimisers against the exact solver** | No optimiser beats DV (all significantly worse). SA is the best optimiser (0.825), our ant colony 0.812. Discrete-choice methods beat continuous encodings by +0.020 (58/64). Colonies lead at low budget (200 evaluations) |
| **3** | **The score, not the search, is the bottleneck** | Perfect choice 0.932 vs DV 0.835 (gap +0.097). Prompt search, consensus, a cautious score and box nudging gave no gain on test |

**Never claim:**
- that the ant colony is the best optimiser (SA beats it);
- that any nature-inspired method beats the exact solver;
- that prompt search improves segmentation (on test, hybrid = DV);
- that the data is "never seen" without the caveats in Section 3.

---

## 1. Introduction (1 page)
1. Foundation models (MedSAM, MedSAM2) need a prompt (a box).
2. In an automatic system the box comes from a proposer, and proposers break at new hospitals: nnU-Net 0.916 at home → about 0.60 on new hospitals (development).
3. But a good outline is almost always among the candidates: a perfect choice reaches 0.932 (test). **So the problem is choosing, not generating.**
4. Choosing needs (a) a score that works without labels and (b) a search. Is the search a job for nature-inspired optimisation, or for an exact method?
5. The contributions (the table above).

## 2. Related work (1 page)
- SAM, MedSAM, MedSAM2, SAM-Med3D; automatic prompting.
- Domain shift in multi-site prostate MRI.
- Label-free segmentation quality estimation.
- ACO (MMAS, ACS, ACO_R) and fair benchmarking of metaheuristics (equal tuning, Friedman / Nemenyi).
- Fractional objectives (Dinkelbach) and Viterbi / dynamic programming.
- Over-optimisation of learned objectives (Goodhart's law).

## 3. Data and protocol (1 page)
- **Data:** multi-site prostate T2 MRI, 116 scans (RUNMC 30, BMC 30, I2CVB 19, UCL 13, BIDMC 12, HK 12).
  - **Training:** RUNMC only.
  - **Development:** 12 scans (BMC, BIDMC, HK).
  - **Test:** 64 scans (the 74 held-out minus 10 that an earlier version trained on): BMC 24, I2CVB 17, UCL 11, BIDMC 6, HK 6. **I2CVB and UCL were never used during development.**
- **Protocol:**
  - every decision rule was written in a dated log before its run;
  - every optimiser gets the same start, budget and tuning;
  - the test was run **once**, with the method frozen beforehand.
- **Honest caveats (state them):**
  - MedSAM was pretrained on all six public prostate sources;
  - an older pipeline was once evaluated on the held-out scans;
  - the shard notebooks printed a precision-model AUC on the test scans (no Dice), and nothing was changed after it.

## 4. Method (2 pages)
1. **Candidates (C3):**
   - search window = slices where the proposer map > 0.1, ±3 slices;
   - a RUNMC location window if the proposer finds almost nothing;
   - boxes from nnU-Net maps, MedSAM2 runs and location priors;
   - MedSAM on each box gives about 15 candidate outlines per slice, plus "no organ".
2. **The label-free score:**
   - F = D̂ + 0.1·Smooth, with D̂ = 2Σ p̂·|M| / (Σ|M| + Ĝ).
   - **p̂** = predicted precision of each outline (a bag of 5 gradient-boosting models on label-free features; trained on RUNMC + damaged RUNMC copies only).
   - **Ĝ** = predicted gland volume.
   - **Smooth** = mean IoU of the chosen outlines on neighbouring slices.
   - **Why it works:** a fake slice past the gland lowers F (the old score rewarded it).
3. **Exact solver DV:** Dinkelbach turns the ratio into linear steps, and each step is solved by Viterbi over the slices. In the test, no optimiser found a higher F (SA in 0.3 % of runs, by a hair).
4. **The 8 optimisers for the benchmark:**
   - ACO (MMAS, ours), ACS, GA, SA, PSO, DE, CMA-ES, random search;
   - same greedy start, 6 tuning configurations each on damaged RUNMC copies, 1000 evaluations, 5 seeds.

## 5. How we got here (0.5 page; the full history goes in the supplement)
- An earlier hand-made score rewarded fake slices, so a better search gave worse results.
- The new surrogate-Dice score fixed that: development 0.730 → 0.785 with the same solver.
- With a perfect score the exact solver reaches 0.914 (development), which showed that the score is the limit.
- Prompt search for MedSAM2 was tried three times; the search method never mattered.

## 6. Results on the test set (2.5 pages): the main section

**Table 1: segmentation (64 test scans, mean 3D Dice)**

| Method | Dice | HD95 (mm) | Never-used hospitals |
|---|---|---|---|
| perfect per-slice choice (labels, a limit) | 0.932 | 2.4 | 0.924 |
| **ours: surrogate Dice + DV** | **0.835** | **9.4** | **0.807** |
| MedSAM2, 3 key slices (vote) | 0.778 | 16.6 | 0.742 |
| MedSAM2, one prompt | 0.769 | 16.9 | 0.727 |
| nnU-Net (DA5) | 0.749 | 12.4 | 0.716 |
| MedSAM + nnU-Net box | 0.702 | 12.3 | 0.667 |

Per hospital, ours − MedSAM2:

| BIDMC | BMC | HK | I2CVB | UCL |
|---|---|---|---|---|
| +0.041 | +0.059 | +0.047 | **+0.123** | +0.014 |

**Table 2: the optimiser benchmark (same score, same budget)**

| Method | Dice | Friedman rank | Dice at 200 evaluations |
|---|---|---|---|
| **DV (exact)** | **0.835** | 2.14 | – |
| SA | 0.825 | 2.70 | 0.770 |
| ACS | 0.816 | 3.89 | 0.813 |
| ACO (ours) | 0.812 | 4.59 | 0.800 |
| GA | 0.809 | 4.72 | 0.762 |
| PSO | 0.800 | 5.53 | 0.761 |
| DE | 0.798 | 5.66 | 0.729 |
| CMA-ES | 0.790 | 6.95 | 0.757 |
| random search | 0.724 | 8.81 | 0.709 |

- Every optimiser is significantly below DV.
- Discrete-choice methods beat continuous encodings by +0.020 (58/64).
- Our ant colony beats random search and CMA-ES, ties GA and ACS, and loses to SA.
- At 200 evaluations the two colonies are the best optimisers.

**Figures:** the critical-difference diagram and the anytime curves (both already made by `fx10_report`).

## 7. Why the score is the bottleneck (1 page)
1. Perfect choice 0.932 vs ours 0.835: there is **+0.097** left for a better score.
2. Score-noise study (development): DV degrades least as the score gets noisier; our real score is at the noisy end.
3. Ideas that did not help on test:
   - **prompt search + DV** = DV alone (0.835 = 0.835);
   - **box nudging** lowered both score and Dice (0.797 vs 0.812);
   - **consensus output** and a **cautious score** did not help on development.
4. **The ant colony's strength is its heuristic** (the score guess p̂). Removing the pheromone barely matters, which explains its fast start and its early plateau.

## 8. Discussion: the lesson (1 page)
- **Headline:** if the objective splits along a chain (here, slices), use an exact solver. Put nature-inspired search only on the black-box parts, and expect gains only when the score is accurate.
- **Practical gain:** better Dice and much smaller boundary error than MedSAM2 (HD95 16.9 → 9.4 mm), without any labels from the new hospital.
- **The biggest gain is at the hardest hospital** (I2CVB, +0.123); the smallest is where MedSAM2 already does well (UCL, +0.014).

## 9. Limitations
1. One organ (prostate), one MRI sequence.
2. MedSAM saw these public datasets in pretraining.
3. Development scans were reused many times; the held-out scans were evaluated once before by an older pipeline.
4. No 3D foundation-model baseline (e.g. SAM-Med3D).
5. Budgets were fixed (1000 evaluations; 30 MedSAM2 runs for prompts).

## 10. Conclusion (0.3 page)
- A label-free surrogate Dice, solved exactly, makes a frozen MedSAM beat MedSAM2 at unseen hospitals (+0.066 on 64 scans).
- No nature-inspired optimiser beats the exact solver.
- The next gain will come from a better score, not a better search.

---

## Figures (to make)
1. Pipeline: proposer → candidate boxes → MedSAM outlines → score → DV → 3D mask.
2. Example scans: MedSAM2 vs ours vs the truth, one good and one hard (I2CVB or BIDMC).
3. Critical-difference diagram (ready: `cd_diagram_test.png`).
4. Anytime curves (ready: `anytime_test.png`).

## Supplement
- The full development history and every experiment (Appendix A of `PAPER_OUTLINE_REVIEWED.md`).
- Mistakes found and fixed (Appendix B there).
- Prompt-search details (fx5, fx9, fx12, fx10b).
- The ablation and noise study (fx8b, fx11).

## Before submitting
1. Write the text from this outline.
2. Make figures 1 and 2.
3. Optional: a SAM-Med3D baseline (declared as an extra look at the test set).
4. Venue:
   - **EvoApplications (Springer LNCS)**: the best fit for a fair-benchmark paper with an honest negative NIC result;
   - or *Soft Computing* (journal; expect requests for a 3D baseline and more organs).
