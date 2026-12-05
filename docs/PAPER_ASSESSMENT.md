# PheroSAM-3D — paper assessment: questions, results, weak points, how to write it (4 December 2026)

*An honest review of where the paper stands after E1 part 1, the 74 held-out scans. Prostate158 (E1 parts 2–4) is still running, so every statement about the final results is provisional until the analysis notebook (`v11_e1_analysis.ipynb`) has run. Sources: `V11_LOG.md` (entries 14–40), `AUDIT_V11.md`, `WORK_PLAN_V1.1_SHORT.md`, `PROGRESS_REPORT_V11.md`.*

---

## 1. The paper in one paragraph

> MedSAM, a large AI model trained on medical images, draws excellent outlines **if a person gives it a box** around the organ on each slice. In a fully automatic system, the boxes come from a smaller model (the proposer), and that model gets much worse at new hospitals. We turn **choosing the boxes** into a search problem: an **ant colony** picks one box per slice, through the whole 3D scan, guided by a **judge score that needs no doctor's answer**. Tested at hospitals it never saw, this beats MedSAM with the proposer's boxes (+0.158) and the best standard model, nnU-Net (+0.095), and it matches MedSAM2, a newer 3D model.

---

## 2. The research questions: did we succeed?

| # | Question | Answer | Verdict |
| --- | --- | --- | --- |
| **RQ1** | Are we more accurate than the strong alternatives? | Yes against MedSAM alone and nnU-Net; tied with MedSAM2 | ✅ **Yes** (Prostate158 pending) |
| **RQ2** | What does the colony add that DP can't? | Small, consistent gain (+0.013 on held-out scans), not statistically certain | ⚠️ **Partly**: weak |
| **RQ3** | Do competing colonies help organs that touch? | Showed the problem is real (pancreas–duodenum overlap 17.5%), but didn't run the full test | ❌ **Future work** |
| **RQ4** | Do doctor corrections spread better through the colony? | Corrections help a lot (0.751 → 0.796 after 5), but DP gains just as much | ✅ Answered (the answer is "no special advantage") |
| **RQ5** | Can a label-free score recognise a good result? | Good enough to beat everything except MedSAM2, but it often picks the wrong option (perfect choice 0.885 vs ours 0.741 on the development scans) | ⚠️ **Partly**: it's the core, and also the weak spot |
| **RQ6** | Where is the limit of label-free search? | Clear answer: the limit is **choosing**, not the box options (the right box exists about 89% of the time) | ✅ **Yes**: a useful finding |

**Summary:** 3 clear answers, 2 partial, 1 future work. That's normal for a real research project. Not every question comes out positive, and honest negative answers (RQ4, part of RQ2) are still results.

---

## 3. What we can claim as contributions

1. **A new way to use MedSAM automatically:** search over box prompts for the whole 3D scan, with a label-free judge. That's the main contribution.
2. **It survives hospital changes:** much better than MedSAM alone (+0.158) and nnU-Net (+0.095) at unseen hospitals, with far fewer failures (7 scans below Dice 0.5, against 20 for nnU-Net and 24 for MedSAM alone).
3. **Competitive with MedSAM2** without any 3D training, and the two fail on different scans (the best of both per scan would give 0.761).
4. **A fair comparison of nature-inspired optimisers:** ant colony vs genetic algorithm, particle swarm, simulated annealing and random search, all with the same box choices and the same 600-evaluation budget. That's important for the NIC course.
5. **An honest analysis of where the limit is:** the choosing step (the judge) is the bottleneck. That's a useful lesson for anyone who builds on this.

### Key numbers so far (E1 part 1, 74 held-out scans; first reading, `V11_LOG.md` entry 40)

| Method | Mean Dice | Scans with Dice < 0.5 |
| --- | --- | --- |
| **Ours** | **0.713** | **7** |
| MedSAM2 alone (fair) | 0.719 | 8 |
| DP | 0.700 | 9 |
| nnU-Net alone | 0.618 | 20 |
| MedSAM + nnU-Net box per slice ("MedSAM alone") | 0.555 | 24 |

Ours − MedSAM alone: **+0.158** (95% CI +0.117 to +0.206). Ours − nnU-Net: +0.095 (+0.052 to +0.143). Ours − DP: +0.013 (−0.005 to +0.032). Ours − MedSAM2: −0.006 (−0.034 to +0.024).

---

## 4. Our weak points, and how to handle each in writing

| Weak point | How serious | How to write it |
| --- | --- | --- |
| **The colony is barely better than DP** | **Serious** (reviewers will ask "why not just DP?") | Say it openly. Show the colony is the best of the nature-inspired methods, explain that it starts from DP and refines boxes DP can't nudge, and point to competing colonies (several organs) as where a colony should matter more |
| **Only tied with MedSAM2** | Medium | Frame as "competitive without 3D training". Mention that MedSAM2 may have seen the public scans (its training list is not public); Prostate158 is the fair comparison |
| **The judge picks wrong** (0.741 vs 0.885 possible on the development scans) | Medium | Present it as a finding (RQ6): "the bottleneck is choosing, not the options" |
| **Only prostate, only MRI** | Medium | State it as a limitation, with the abdomen as future work |
| **The learned judge failed** (C1) | Small | A useful negative result: a judge learned at one hospital doesn't transfer to new hospitals |
| **Small development set** (12 scans) | Small | Already handled: the final test is 232 scans, used once |
| **Random search and particle swarm ran 1 seed instead of 3** | Small | State it; it was fixed before running (`V11_LOG.md` entry 39) |

---

## 5. Is our progress good or bad?

**Good, and honestly so.**

- **For the course:** very good. A complete method, strong baselines (nnU-Net, MedSAM2), a fair comparison of nature-inspired methods, a clean test set (Prostate158) and correct statistics. Most course projects don't reach this level.
- **For publishing:** realistic for a **workshop or mid-level conference**, or a journal paper in applied computing / medical imaging, if Prostate158 confirms part 1. For a **top venue** (MICCAI main track, top journals), the gain over DP and the tie with MedSAM2 aren't strong enough yet; that would need the journal extensions (section 7).
- **Scientifically:** the strongest results are the rescue at new hospitals and the clear finding about where the limit is. The weakest is the colony's own added value.

---

## 6. How to write it: suggested structure

| Section | What goes in | Our material |
| --- | --- | --- |
| **Title** | e.g. *"Ant Colony Search over Box Prompts for Label-Free 3D Segmentation with MedSAM under Domain Shift"* | |
| **Abstract** | Problem → method → key numbers → honest limit | E1 tables |
| **1. Introduction** | Foundation models need prompts; proposers fail at new hospitals; our idea; the 4–5 contributions | B1 numbers (0.916 at home → 0.618 at new hospitals) |
| **2. Related work** | MedSAM / SAM, MedSAM2, nnU-Net, automatic prompting, ant colony optimisation | `docs/LITERATURE.md` |
| **3. Method** | Box candidates → judge score → colony (MMAS + DP seed + ACO_R nudging); one clear pipeline figure | Phase 2 + C2 / C6 |
| **4. Experiments** | Data (6 hospitals, Prostate158), setting (train on 1 hospital), baselines, metrics, statistics; development vs test split | B1–B4, E1 rules (`V11_LOG.md` entry 39) |
| **5. Results** | Main table (both test sets), per hospital, nature-inspired comparison, ablations, gap analysis | E1 analysis |
| **6. Discussion** | Why it works; why the judge is the limit; colony vs DP honestly; MedSAM2 complementarity | C1, C6, E1 |
| **7. Limitations and future work** | One organ; colony vs DP; competing colonies; MedSAM2 plug-in | `FUTURE_IDEAS_MEDSAM2.md` |
| **8. Conclusion** | 3–4 sentences | |

**Figures:**
1. pipeline diagram;
2. bar chart of all methods (made by the analysis notebook);
3. a few example scans (ours vs MedSAM2 vs nnU-Net), possible from the outlines saved by E1;
4. per-hospital chart.

---

## 7. Can we improve our work?

### Before the deadline (about 12 Dec): no new methods

Changing the method after seeing the test results would break the "test once" rule and make the results untrustworthy. The best use of the time:

- excellent **figures**, especially example outlines;
- a clear **error analysis**: which scans fail and why (helper missed the prostate, wrong slices at the ends, and so on);
- clear, honest **writing**.

### After the deadline (journal version): the most valuable improvements

1. **Competing colonies on the abdomen (E2):** the best chance to show a clear advantage of the colony over DP. Several organs must not overlap; DP can't easily handle that, competing colonies can.
2. **A better judge:** the biggest headroom (up to 0.885 possible). For example, a judge that also asks "does this look like MedSAM2's answer?", using MedSAM2 as a second opinion.
3. **Combining MedSAM2 and ours per scan without labels:** the best of both would give 0.761.
4. **The MedSAM2 plug-in:** the colony chooses MedSAM2's keyframes (`FUTURE_IDEAS_MEDSAM2.md`, idea 1).

**How to decide on the journal version:** after the Prostate158 results, and after a 2-day pilot of competing colonies on about 5 abdominal scans. If the colony clearly beats DP there, the journal version has a strong new result.

---

## 8. In one sentence

The work is solid and honest, and it answers its main question positively. Its weakest point is the colony's own added value, which the journal version can address with multi-organ competing colonies. For now, the best thing to do is finish the Prostate158 runs and write a clear, honest paper.
