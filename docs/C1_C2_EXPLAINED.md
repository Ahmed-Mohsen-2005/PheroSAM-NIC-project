# PheroSAM-3D — C1 and C2 explained (3 December 2026)

*Plain-language explanation of tasks C1 (learned label-free score) and C2 (wider candidate boxes): which problems they fix, how, and how we will know whether they worked. Notebook: `prostate/v1.1/notebooks/v11_c1c2_candidates_score.ipynb`. Background: `GATE1_DECISION.md`. Detailed log: `V11_LOG.md` entry 27.*

---

## 1. How our method works (reminder)

1. **The proposer (nnU-Net)** looks at each slice of the scan and suggests **boxes** around where it thinks the prostate is.
2. **The ant colony** chooses one box per slice (or "no prostate here"), and can nudge the boxes slightly.
3. **MedSAM** (frozen, never retrained) draws the outline of the prostate inside each chosen box.
4. **A label-free score** tells the ants how good their whole choice is, without knowing the right answer (on a new patient there is no answer key).

The ants can only be as good as **the boxes they choose from** (step 1) and **the score that judges them** (step 4).

## 2. The two problems Gate 1 found

| Problem | Evidence | Which step |
| --- | --- | --- |
| **The proposer gives bad boxes on new hospitals** | nnU-Net: 0.916 at its own hospital, 0.600 on the development scans; it draws the prostate too small and sees nothing at all on two BIDMC scans. With a correct box, MedSAM2 reaches 0.881 on BIDMC, so the images themselves are fine | Step 1 |
| **The score cannot recognise the right answer** | Phase 2: the perfect choice never scored higher than DP's answer (0 of 74 scans). 9 of the 10 worst scans failed at the ends of the gland (prostate drawn where there is none, or missed at the ends). MedSAM2 has the same weakness (about 7–8 extra slices per scan) | Step 4 |

**C2 fixes step 1. C1 fixes step 4.**

## 3. C2: more and better candidate boxes

### The idea

If the proposer only offers bad boxes, the ants can only choose a bad one. So we give them **more options**, so that a good box exists on each slice even when nnU-Net is wrong.

### What changes

| New candidate boxes | Why |
| --- | --- |
| From **each of the 5 nnU-Net models**, not only their average | The models make different mistakes; on both failed BIDMC scans one of them still sees something |
| At a **low threshold (0.1)**, in addition to 0.5 / 0.3 / 0.7 | Picks up places where nnU-Net is unsure but partly right |
| **Enlarged** boxes (+20% on each side) | nnU-Net draws the prostate too small on new hospitals |
| **Two location boxes** per slice: the typical prostate position and size, learned from the RUNMC masks | Gives the ants options even when nnU-Net sees nothing at all |
| A **wider search window** (slices where any map > 0.1, plus 3 each side); the **whole scan** if nnU-Net sees nothing | Phase 2's window came from the proposer only, so a proposer miss meant no search at all |

At most 12 boxes per slice. Every box is turned into an outline by MedSAM once and stored, so trying many boxes is cheap.

### Analogy

Before, the ants chose from a few photos taken by one weak photographer. Now they also get photos from five slightly different photographers, wider shots, and a fixed camera that always points at where the prostate usually is.

### The question C2 answers

**"Do good boxes now exist among the options?"** Measured by the **perfect choice**: the best possible result if we always picked the best available outline on each slice (this uses the true mask, only to measure).

- Phase 2 candidates (old U-Net): **0.773** on the 12 development scans
- The ceiling (MedSAM with a perfect box on every slice): **0.887**
- C2 should move the perfect choice closer to 0.887, especially on BIDMC.

## 4. C1: a learned label-free score

### The idea

The old score was built from **hand-made rules** (MedSAM's own confidence, smoothness between slices, agreement with nnU-Net). It often preferred the wrong answer, and it could not tell where the prostate ends.

The new score is **learned from examples**. We show it many outlines from the 30 RUNMC scans, where we know the true answer, and it learns what a good outline looks like and when a slice has no prostate.

### The two models

| Model | Question it answers | Learned from |
| --- | --- | --- |
| **Quality model** | "How good is this outline?" (predicts its slice Dice) | MedSAM's confidence, the outline's size and shape, how much nnU-Net agrees with it, where the slice is in the gland, how well it matches the neighbouring slices |
| **Presence model** | "Is the prostate on this slice at all?" | nnU-Net's strength on the slice, the slice's position, how confident MedSAM's outlines on that slice are |

**Honest training:** the RUNMC maps used for training come from nnU-Net models that **never saw those scans** (B1's 5 folds), so the score learns from realistic mistakes, not from near-perfect predictions. The test hospitals are never used for training.

### The new score (what the ants maximise)

For a choice that gives, on each slice *t* of the search window (*L* slices), either an outline or "no prostate here":

$$F_{\text{new}} = \frac{1}{L}\sum_{t=1}^{L} u_t \;+\; \lambda_s \cdot \text{Smooth}$$

$$u_t = \begin{cases} p_t \times \hat q_t & \text{if an outline is chosen} \\ 1 - p_t & \text{if "no prostate here" is chosen} \end{cases}$$

- *p_t*: the presence model's probability that the prostate is on slice *t*.
- *q̂_t*: the quality model's predicted Dice of the chosen outline.
- **Smooth**: mean overlap of outlines on neighbouring slices; a pair with "no prostate" counts as *κ*.
- *λ_s* and *κ* are chosen on RUNMC only (*λ_s* from 0 / 0.25 / 0.5 / 1, *κ* from 0.5 / 0.7 / 0.9).
- **In C6** a shape term is added, *+ λ_g · Shape* (realistic total volume and length). That whole-organ rule cannot be handled by DP, only by the colony.

In words: an outline scores high only if the prostate is likely there **and** the outline looks good; "no prostate" scores high only if the prostate is likely **not** there. That is exactly what the old score was missing at the gland's ends.

### Compared with the old score

| | Old score (Phase 2) | New score (C1) |
| --- | --- | --- |
| How good is an outline? | MedSAM's own stability | **Learned** predicted Dice |
| Is the prostate on this slice? | A fixed rule from nnU-Net's map | **Learned** presence model |
| "No prostate" next to an outline | fixed 0.5 | *κ*, chosen on RUNMC |
| Agreement with nnU-Net | separate term | used inside the learned features |

### Analogy

Before, the judge only checked "does this look neat and confident?". Now the judge has been trained on many examples with known answers, and also knows when there is nothing to find on a slice.

### The questions C1 answers

| Check (12 development scans) | Today | Goal |
| --- | --- | --- |
| Does the perfect choice score at least as high as DP's answer? | 0 of 74 scans (Phase 2) | about 30% of scans or more |
| Does the score order agree with the Dice order (Spearman, best 20 paths)? | weak | clearly positive |
| Does the presence model find the gland's ends? | old rule often wrong there | clearly more correct decisions at the ends |
| Does DP with the new score give a better 3D Dice than with the old score? | — | yes, on the same boxes |

## 5. How we keep the comparison fair

- **Same boxes for both scores**, so the effect of the new score is measured on its own.
- DP is also run **without the location boxes**, so the effect of the location boxes is measured separately. (A test on synthetic data showed that identical location boxes on every slice can look perfectly "smooth" to the old score on slices with no prostate.)
- **No colony yet:** the ants run with the new boxes and score in C6, against all the other methods (GA, PSO, simulated annealing, DP, MedSAM2, nnU-Net alone) with the same budget.
- **No held-out scan is touched.** Decisions use RUNMC and the 12 development scans only.

## 6. The main risk, and what we do if it happens

The score learns at RUNMC, where nnU-Net is excellent. At new hospitals nnU-Net is much worse, so a score that leans on "agreement with nnU-Net" might trust it too much. The check will show this directly: the quality model's accuracy on the development scans vs RUNMC, and the perfect-wins count.

**If it fails:**
1. Reduce the weight of nnU-Net-based features (rely more on MedSAM confidence, shape and neighbouring slices).
2. Train on deliberately degraded nnU-Net maps, to mimic new hospitals.
3. Use the presence model alone.
4. If none of these helps, the paper becomes the analysis version ("why choosing boxes without labels is hard").

## 7. Why this matters for the paper

If C1 and C2 work, our method can do what MedSAM2 cannot: **recover when the proposer fails**. MedSAM2 gets one box and cannot recover from a wrong one; our colony searches through many boxes on every slice, judged by a score that knows where the organ is and is not. That is the reason our method could beat both nnU-Net alone (0.600) and MedSAM2 (0.666) on new hospitals.

## 8. Practical details

- **Run:** Kaggle, GPU T4, internet on. Inputs: the finished B1 output (`v1-1-taskb1`, "B1 complete") and `nic-ph2-step1`. About 30–60 minutes.
- **Outputs (for C6):** the two models, the chosen *λ_s* and *κ*, the candidate settings, and the check tables.
- **Next:** C6 (the ant colony with the new boxes and score, against all methods) → Gate 2 → final test (E1).
