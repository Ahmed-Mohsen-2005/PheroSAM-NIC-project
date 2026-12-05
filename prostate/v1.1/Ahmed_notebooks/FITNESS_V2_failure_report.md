# Why the first version of the surrogate 3D Dice score did not pass (NO-GO)

*A review of `3d-dice-first-version.ipynb` and `FITNESS_V2.md` ("PheroSAM-3D v1.2"), written 5 December 2026. Every number comes from the notebook's own printed outputs; every statement about the method comes from its code.*

---

## 1. Summary

The notebook tests a new label-free score that **estimates the 3D Dice directly**:

> F(path) = 2 · Σ_t p̂_t · |M_t| / ( Σ_t |M_t| + Ĝ )

- **p̂_t** is the predicted precision of the chosen MedSAM mask on slice t, from a learned model.
- **Ĝ** is the predicted true prostate area of the scan, from a second learned model.

Its own go/no-go rule, on its 18 training scans (each scored out of fold), gave **NO-GO**:

| Check (18 training scans, out of fold) | Old score | New score | Needed for GO |
| --- | --- | --- | --- |
| Colony's Dice | 0.760 | **0.724** | new > old ❌ |
| Spearman (score vs true Dice, 200 random paths) | 0.790 | **0.765** | new > old ❌ |

A quick test on 10 held-out scans, which ran because quick mode turns the stop off, pointed the same way:

| Method (10 held-out scans, 1 seed) | Dice |
| --- | --- |
| DP (Dinkelbach, new score) | **0.760** |
| PheroSAM v1.0 (old score) | 0.758 |
| MMAS selection only (new score) | 0.755 |
| DP (Viterbi, old score) | 0.753 |
| **PheroSAM v1.2 (new score, with nudges)** | **0.745** |
| MedSAM best box | 0.745 |
| Oracle selection | 0.852 |

**In one sentence:** the formula is sound, but its key ingredient (the predicted precision of each mask) could not be predicted well enough. With a noisy ingredient, the exact solver and the colony end up picking masks whose precision the model *over*-estimated. The new score therefore did not fix the end-slice error it was designed for.

---

## 2. What the idea gets right

These are worth keeping:

1. **The diagnosis is correct.** The old score averages per-slice values, so a confident fake slice past the gland's end raises it. The old score also preferred its own optimum over the perfect path on 74/74 scans in Phase 2. Our own work (C1, C6, C7) reached the same conclusion independently.
2. **The formula has the right shape.** In a Dice ratio, adding a slice raises the score only if its precision is above half the current Dice, so a truly empty slice (precision ≈ 0) lowers it. If p̂ were accurate, the end-slice error would disappear by construction.
3. **Dinkelbach + DP is a clever exact solver** for a ratio of per-slice sums. It was the best method on the quick held-out test (0.760).
4. **The evaluation design is good:** out-of-fold scoring by scan, a go/no-go rule written before the held-out run, an honest note that 12 of the 18 training scans come from test hospitals, and very useful figures.

---

## 3. Why it failed: the reasons, with evidence

### Reason 1 (main): the precision model barely predicts precision

From the cross-validation table (out of fold, 3,974 masks from 18 scans):

| Check | Value | What a working model would need |
| --- | --- | --- |
| Predicted vs true precision (Spearman) | **0.202** | well above 0.5 |
| MedSAM stability vs true precision (the old signal) | 0.168 | — |
| Mean absolute error of predicted precision (precision is between 0 and 1) | **0.354** | well below 0.1 |
| Separating empty-slice masks (precision < 0.1) from good ones (AUC; 0.5 = coin toss) | **0.637** | above 0.85 |
| Area model vs true area (Spearman) | 0.744 | (this one is reasonable) |

The whole method rests on p̂. With an error of 0.35 on a 0-to-1 scale, the rule "add the slice only if p̂ is above half the Dice" is close to a coin toss for many slices. The model gains only a little over MedSAM's own stability (0.20 vs 0.17).

### Reason 2: the features mostly repeat the proposer, which is the circularity the document criticises

Of the 13 features, 8 come from the U-Net's probability map:
- `prob_inside`, `prob_cover`, `soft_dice_prob`;
- `slice_mass`, `slice_pmax`, `mass_rel_peak`;
- and, indirectly, `rel_pos` / `edge_dist` (the search window is built from the U-Net).

The others are MedSAM's own confidence (`stab`, `iou_pred`), the mask size, and the overlap with neighbouring candidates.

So where the U-Net is wrong (at the gland's ends, at BIDMC), the features are wrong in the same direction, and the precision model is least reliable exactly where it is needed. `FITNESS_V2.md` names the old score's "Agree" term as circular. The precision model inherits the same circularity through its inputs.

The feature the document expected to help most at the ends, **disagreement of the 5 nnU-Net folds**, could not be used: the notebook is built on Phase 2's single U-Net, which has no folds.

### Reason 3: the optimiser exploits the model's mistakes (the "winner's curse")

When you maximise a noisy estimate, you tend to pick the options whose value was **over**-estimated. The notebook shows this clearly in the order of its own methods:

| Method (new score) | How hard it searches | Dice, 18 training scans | Dice, 10 held-out scans |
| --- | --- | --- | --- |
| Dinkelbach (exact, existing candidates only) | moderate | 0.732 | **0.760** |
| MMAS, selection only (no nudges) | moderate | — | 0.755 |
| **Colony with nudges (v1.2)** | **hardest** | **0.724** | **0.745** |

The harder the search, the worse the result, which is the opposite of what a correct score would give. The nudges make it worse:
- every nudge creates a **new mask**, and the precision of each new mask is guessed by a model trained on only **3 random nudges per box**;
- the colony's nudges are not random: they are chosen *because* the model gives them high predicted precision. So they land where the model is most over-optimistic.

The notebook's own check agrees: the new score's predicted Dice for v1.2's answer differs from the real Dice by **0.098 on average**.

### Reason 4: no 3D smoothness term

`W_SMOOTH_NEW = 0.0`, so the score is a "pure" surrogate Dice. The score then decides every slice almost independently: Dinkelbach is literally a separate choice per slice for a given λ. The old score's smoothness term kept neighbouring slices consistent; with a noisy p̂ there is nothing left to stop the chosen mask switching from slice to slice.

The held-out quick test shows a higher boundary error for v1.2: **HD95 14.4 mm**, against 13.5 mm for v1.0 and 13.4 mm for Dinkelbach.

### Reason 5: the end-slice error it was built to fix was not fixed

The design goal was to remove false slices past the gland's ends. On the 10 held-out scans:

| Method | False slices per scan | Missed slices per scan |
| --- | --- | --- |
| v1.0 (old score) | 4.8 | 1.2 |
| **v1.2 (new score)** | **4.7** | 0.6 |
| Dinkelbach (new score) | 4.1 | 0.9 |
| Oracle selection | 0.0 | 0.2 |

False slices barely changed (4.8 → 4.7). This follows from Reason 1: the model cannot tell an empty end slice from a real one (AUC 0.64), so those fake slices do not get a precision near 0, and the formula keeps them.

### Reason 6: the training set is small and mixed

- **18 scans:** 6 RUNMC validation scans plus 12 development scans from BMC, BIDMC and HK. The 3,974 masks are strongly correlated within each scan, so the effective sample size is about 18, not 3,974.
- Cross-validation trains each fold model on about 15 scans from 4 different hospitals, then tests on a scan whose hospital may look quite different.
- The biggest losses on the training scans are on the hardest scans:
  - BIDMC Case09: 0.742 → 0.439;
  - BIDMC Case12: 0.230 → 0.068;
  - RUNMC Case16: 0.868 → 0.781.

  Those are the scans least like the rest of the training set. This is the same lesson as our C1: a learned quality model trained on a few scans does not transfer well to new hospitals.

---

## 4. Two notes on the evaluation itself

1. **The "ranking" check (oracle vs the score's own optimum) cannot pass for this score, by construction.** Dinkelbach finds the exact maximum of the new score over the candidates. The oracle path is also made of candidates, so the score of Dinkelbach's answer is always at least the oracle's score. The check can therefore only "pass" on scans where the oracle has the *lower* Dice. The printed "new 0/18" is guaranteed and says nothing about the score's quality. (The same flaw was found for our learned scores; `AUDIT_V11.md`, "perfect wins" check.) The GO rule itself correctly does not use this check.
2. **The held-out quick test is too small to conclude anything on its own:** 10 scans, 1 seed, and no difference between v1.2 and v1.0 / DP / MedSAM is statistically certain (all confidence intervals include 0). The NO-GO comes from the development check; the held-out test only agrees with it. Note also that these 10 scans belong to the 74 held-out scans already used in Phase 2 Step 5 (and in our E1). Prostate158 was not touched.

---

## 5. What would be needed to make it work

In order of expected impact:

1. **A precision model with better inputs**, so that the score stops depending on the proposer:
   - **nnU-Net fold disagreement** (available in v1.1 from B1's 5 folds, as the document already proposes);
   - **MedSAM consistency:** do slightly moved boxes, or MedSAM's 3 multimask outputs, give the same mask?
   - **image evidence:** the intensity inside the mask vs a ring just outside it;
   - **agreement with an independent model**, e.g. MedSAM2's outline.

   Target before anything else: an out-of-fold Spearman well above 0.5, and an AUC for empty end-slice masks above 0.85.
2. **Protect against the winner's curse:**
   - optimise a cautious estimate (e.g. predicted precision minus its uncertainty) instead of the raw prediction;
   - limit nudging, or train on many more nudged masks (the colony makes hundreds per scan, not 3 per box);
   - or use Dinkelbach without nudges, which was already the best variant.
3. **Put back a small smoothness term** (`W_SMOOTH_NEW > 0`), chosen on the training scans, to keep the 3D shape consistent while p̂ is noisy.
4. **More and more varied training scans**, or weakened copies of the training-hospital maps (as in our C1 v2), so the model sees "new-hospital-like" failures during training.
5. **Calibrate p̂**, so that a predicted precision of 0.7 really means about 70% correct; the Dice formula assumes it.

---

## 6. Bottom line

| | |
| --- | --- |
| **Decision** | NO-GO, correctly reached by the notebook's own rule |
| **Main cause** | The predicted precision p̂ is too inaccurate (Spearman 0.20, error 0.35, AUC 0.64 for empty slices) |
| **What made it worse** | Features that copy the proposer; an optimiser that exploits the model's over-estimates (nudges hurt most); no smoothness term |
| **What it did not fix** | The end-slice false positives (4.8 → 4.7 per scan) |
| **What to keep** | The diagnosis, the Dice-ratio formula, Dinkelbach + DP, the evaluation design and the figures |
| **Fair verdict** | A well-reasoned first version whose bottleneck is clear and fixable. It needs a much better precision model before the formula can show its value |

Independently, our own attempts at a better label-free score (C1, C1 v2, the C6 mixed judge, C7) also failed to transfer across hospitals. Together, these results show that **predicting segmentation quality without labels, at a new hospital, is the hard open problem**. The surrogate-Dice formula is a good way to *use* such a prediction once it exists.
