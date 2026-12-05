# PheroSAM-3D — paper assessment: questions, results, weak points, how to write it (updated 5 December 2026)

*An honest review of where the paper stands **after the final test (E1) is complete**: 74 held-out scans plus all 158 Prostate158 exams, analysed once with the rules fixed in advance. Sources: `V11_LOG.md` (entries 14–47; the official E1 numbers are in entry 47), `prostate/v1.1/results/v11_e1_analysis_results.ipynb`, `AUDIT_V11.md`, `WORK_PLAN_V1.1_SHORT.md`. The 4 December version of this file was based on part 1 only.*

---

## 1. The paper in one paragraph

> MedSAM, a large AI model trained on medical images, draws excellent outlines **if a person gives it a box** around the organ on each slice. In a fully automatic system, the boxes come from a smaller model (the proposer), and that model gets much worse at new hospitals. We turn **choosing the boxes** into a search over the whole 3D scan: candidate boxes from several helpers, a **judge score that needs no doctor's answer**, and a search method (exact DP, or an ant colony seeded by DP). Tested once at hospitals it never saw, this beats MedSAM with the proposer's boxes by **+0.16 to +0.21 Dice** and the best standard model, nnU-Net, by **+0.10 to +0.15**, and it matches MedSAM2, a newer 3D model, with fewer failures. We also show **why** the stronger searches don't win: the label-free judge is **over-optimised**, so pushing it harder lowers the real accuracy.

---

## 2. Final results (E1, official)

**Gate 3 (target: ours − MedSAM + nnU-Net box ≥ 0.03, CI above 0): met on both test sets.**

| Method | Held-out (74) | Prostate158 (158, never seen by MedSAM) |
| --- | --- | --- |
| *Perfect choice from our candidates (upper limit)* | *0.903* | *0.912* |
| DP | 0.700 | **0.784** |
| Best single box | 0.694 | 0.775 |
| Colony without nudging | 0.700 | 0.774 |
| **Ours (MMAS + DP seed + nudging)** | **0.713** | 0.759 |
| Ant System | 0.706 | 0.753 |
| Genetic algorithm | 0.692 | 0.740 |
| Simulated annealing | 0.703 | 0.727 |
| MedSAM2 alone (fair) | **0.719** | 0.725 |
| Particle swarm | 0.642 | 0.662 |
| Random search | 0.636 | 0.661 |
| nnU-Net alone | 0.618 | 0.607 |
| MedSAM + nnU-Net box per slice | 0.555 | 0.548 |

**Ours − each method (95% bootstrap CI, Holm-corrected Wilcoxon p):**

| Comparison | Held-out | Prostate158 |
| --- | --- | --- |
| ours − MedSAM + box | **+0.158** (+0.116 to +0.204) | **+0.212** (+0.190 to +0.235) |
| ours − nnU-Net | **+0.095** (+0.052 to +0.144) | **+0.152** (+0.129 to +0.176) |
| ours − MedSAM2 | −0.006, p = 0.54 (tie) | +0.035, p = 0.42 (tie; failures below 0.5: ours 9, MedSAM2 19) |
| ours − DP | +0.013, p = 0.33 (tie) | **−0.024**, p = 0.005 (DP better) |
| ours − GA / SA | tie | **+0.020 / +0.032** (ours better) |
| ours − PSO / random | **+0.071 / +0.078** | **+0.098 / +0.099** |

**Ablations (Prostate158, all certain):** the richer candidates (C2+) add +0.061; the DP seed adds +0.017; the learned judge (C1 v2) costs −0.078.

---

## 3. The research questions: did we succeed?

| # | Question | Answer | Verdict |
| --- | --- | --- | --- |
| **RQ1** | Are we more accurate than the strong alternatives? | Yes against MedSAM + box and nnU-Net on both test sets, by large and certain margins. Tied with MedSAM2 on both, with half as many failures on Prostate158 | ✅ **Yes** |
| **RQ2** | What does the colony add that DP can't? | The colony beats GA, SA, PSO and random search on Prostate158, but **not DP**: tie on held-out, DP better on Prostate158 (−0.024). The reason is the judge (RQ5). With a correct score, the colony beats the exact method (Ahmed's check: 0.851 vs 0.834) | ⚠️ **Partly**: an honest, explained negative |
| **RQ3** | Do competing colonies help organs that touch? | The problem is real (pancreas–duodenum overlap 17.5%), but the full test wasn't run | ❌ **Future work** |
| **RQ4** | Do doctor corrections spread better through the colony? | Corrections help a lot (0.751 → 0.796 after 5), but DP gains just as much | ✅ Answered: no special advantage |
| **RQ5** | Can a label-free score recognise a good result? | **As a failure detector, yes**: AUC 0.83–0.86 for spotting scans with Dice < 0.5. **As a target to optimise, no**: pushing it harder lowers the real Dice (section 4). Three attempts to improve it (C1 learned judge, C7, Ahmed's v1.2 / v1.3) didn't transfer to new hospitals | ⚠️ **Partly**: a clear, useful two-sided answer |
| **RQ6** | Where is the limit of label-free search? | The **choosing** step: it loses 0.15–0.19 Dice, about twice the loss from missing options (≈ 0.09). A good box is among the options 93–94% of the time | ✅ **Yes**: a clear finding |

**Summary:** 3 clear answers, 2 partial with explanations, 1 future work.

---

## 4. The key scientific finding: the judge is over-optimised

On Prostate158, sort the 7 strong optimisers by **judge score**, then by **real Dice**, and the two orders are **exactly reversed**:

| Optimiser | Judge score | Rank by judge | Real Dice | Rank by Dice |
| --- | --- | --- | --- | --- |
| Simulated annealing | 2.251 | 1 | 0.727 | 7 |
| Genetic algorithm | 2.242 | 2 | 0.740 | 6 |
| Ant System | 2.239 | 3 | 0.753 | 5 |
| Ours | 2.234 | 4 | 0.759 | 4 |
| Colony without nudging | 2.225 | 5 | 0.774 | 3 |
| Best single box | 2.218 | 6 | 0.775 | 2 |
| DP | 2.218 | 7 | 0.784 | 1 |

- On **all 43** Prostate158 exams where DP's outline is clearly better (> 0.02 Dice), the judge gives ours the **higher** score; on held-out, 9 of 9.
- Meaning: the label-free score rewards some wrong choices (mainly extra slices past the gland's ends). **The harder a search pushes the score, the more of those wrong choices it finds.** DP pushes least, so it wins.
- Note: an earlier statement (Phase 2 / C6) that the colony is "the best optimiser of the score" doesn't hold in E1. SA and GA reach higher scores. The correct, stronger claim is the over-optimisation above (`V11_LOG.md` entry 47).
- **The other side**, Ahmed's experiment (credit: Ahmed Mohsen): with a score that measures the right thing (true precision), the colony wins: colony 0.851, Dinkelbach (exact method) 0.834, perfect selection 0.831. So **the colony isn't the problem; the judge is.**

This is the result a NIC audience will find most useful: **a swarm search is only as good as its fitness function, and a proxy fitness can be over-optimised.**

---

## 5. What we can claim as contributions

1. **A training-free, label-free framework that makes MedSAM work automatically at new hospitals:** candidate boxes from several helpers (nnU-Net, old U-Net, MedSAM2), a label-free judge, and a search over the whole 3D scan. **+0.21 over MedSAM with nnU-Net's box and +0.15 over nnU-Net on a clean dataset MedSAM never saw.**
2. **Competitive with MedSAM2** without any 3D training, with half as many failures on Prostate158 (9 vs 19 exams below 0.5).
3. **A fair comparison of nature-inspired optimisers:** ant colony (3 variants), GA, PSO, SA, random search, DP and best box, all with the same candidates, the same judge and the same 600-evaluation budget, on 232 test scans.
4. **The over-optimisation finding** (section 4) and its counterpart: with a correct score the colony beats the exact method.
5. **An honest analysis of where the limit is:** selection, not candidates (RQ6), and the judge as a reliable failure flag (RQ5).

---

## 6. Our weak points, and how to handle each in writing

| Weak point | How serious | How to write it |
| --- | --- | --- |
| **The colony loses to DP on Prostate158** (−0.024, certain) | **Serious** if the paper claims "ACO is the best method"; **not serious** if the paper is honest | Never claim the colony is the overall winner. Present the framework with both solvers, then the over-optimisation analysis as the explanation, plus Ahmed's check showing the colony wins with a correct score |
| **Only tied with MedSAM2** | Medium | "Competitive without 3D training, with half the failures." The two fail on different scans |
| **Nudging (ACO_R) is inconsistent:** helps on held-out (+0.013, certain), hurts on Prostate158 (−0.015, certain) | Medium | Report both; it fits the over-optimisation story (more search, more overfitting of the judge) |
| **The judge couldn't be fixed** (C1, C7, Ahmed's v1.2 / v1.3) | Medium | A negative result with a clear cause: scores tuned on a few hospitals don't transfer |
| **v1.1 is below Phase 2 on the 74 held-out scans** (Phase 2 ours 0.751, v1.1 ours 0.713; the main change is the proposer, nnU-Net) | Medium | State it. Prostate158, the clean test, was only run with v1.1 |
| **Only prostate, only MRI** | Medium | A limitation; the abdomen (CT) is future work |
| **Small development set** (12 scans) | Small | Handled: the final test is 232 scans, used once, with the rules fixed before |
| **Random search and PSO ran 1 seed instead of 3** | Small | State it; fixed before running (`V11_LOG.md` entry 39) |

---

## 7. Is it publishable?

**Yes, if the story matches the results.**

- **Option A, a medical-imaging framework paper:** *"Label-free prompt search makes MedSAM work at new hospitals without retraining."* Main table, both solvers, MedSAM2 comparison, the per-hospital rescue (BIDMC: ours 0.490, MedSAM2 0.422, nnU-Net 0.312). Fits workshops and mid-level medical-imaging venues.
- **Option B, a nature-inspired computation paper:** *"When does swarm search help? Over-optimisation of label-free fitness in prompting medical foundation models."* The optimiser comparison, section 4, and Ahmed's correct-score check. Fits NIC conferences and the course well.
- **What would be rejected:** "ant colony optimisation is our best method". The data doesn't support it.

**Recommendation for the course paper (due about 12 Dec): Option B**, using the Option A results as the setting and main table.

---

## 8. How to write it: suggested structure

| Section | What goes in | Our material |
| --- | --- | --- |
| **Title** | e.g. *"Swarm Search over Box Prompts for Label-Free 3D Segmentation with MedSAM: Gains under Domain Shift and the Limits of Proxy Fitness"* | |
| **Abstract** | Problem → framework → key numbers → over-optimisation finding | Section 2, section 4 |
| **1. Introduction** | Foundation models need prompts; proposers fail at new hospitals; our idea; contributions | B1: 0.916 at home → 0.600 at new hospitals |
| **2. Related work** | MedSAM / SAM, MedSAM2, nnU-Net, automatic prompting, ACO and proxy fitness | `docs/LITERATURE.md` |
| **3. Method** | Candidates (C2+) → judge → solvers (DP; MMAS + DP seed + ACO_R); one pipeline figure | Phase 2, C2, C6 |
| **4. Experiments** | 6 hospitals + Prostate158, train on RUNMC, 12 development scans, rules fixed before the test, baselines, statistics | B1–B4, `V11_LOG.md` entry 39 |
| **5. Results** | Main table (both sets), optimiser comparison, ablations, per hospital, gland position | Entry 47 |
| **6. Analysis** | Over-optimisation (section 4 table + figure), gap decomposition, the judge as a failure flag, the correct-score check | E1 section 5b, Ahmed's v1.3 |
| **7. Limitations and future work** | One organ; judge transfer; competing colonies; better judges | Section 6, section 9 |
| **8. Conclusion** | 3–4 sentences | |

**Figures:**
1. pipeline diagram;
2. main bar chart, already made by the analysis notebook;
3. **judge score vs real Dice for the 7 optimisers** (the reversed ranking);
4. example scans (ours vs DP vs MedSAM2 vs nnU-Net), from the outlines saved by E1;
5. per-hospital chart.

---

## 9. Can we improve our work?

### Before the deadline (about 12 Dec): no new methods on the test sets

Changing the method after seeing the test results would break the "test once" rule. The best use of the time:

- the figures above, especially the over-optimisation figure and example outlines;
- an error analysis of the 9 Prostate158 failures and the last third of the gland (the weakest part for every method);
- clear, honest writing.

**Optional, small:** repeat Ahmed's correct-score check in our own v1.1 setting on the 12 development scans (development data only, so the test rule isn't broken). It makes the key Option B claim come from our exact pipeline.

### After the deadline (journal version)

1. **A judge that resists over-optimisation:** for example, penalise extra slices at the gland's ends, or use agreement with MedSAM2 as a second opinion. The headroom is large (perfect choice 0.91 vs ours 0.76).
2. **Competing colonies on the abdomen (E2):** several organs must not overlap; DP can't handle that easily, competing colonies can.
3. **Combining MedSAM2 and ours per scan without labels:** they fail on different scans.
4. **The MedSAM2 plug-in:** the colony chooses MedSAM2's keyframes (`FUTURE_IDEAS_MEDSAM2.md`, idea 1).

---

## 10. In one sentence

The framework clearly works (large, certain gains over MedSAM with a proposer's box and over nnU-Net, on a clean dataset, matching MedSAM2 with fewer failures). The colony doesn't beat DP because the label-free judge is over-optimised, which is itself the paper's most useful scientific lesson.
