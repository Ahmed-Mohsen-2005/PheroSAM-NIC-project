# PheroSAM-3D v1.3 (Ahmed's surrogate 3D Dice, second version): results, how it fails, and why

*Review of `prostate/v1.1/Ahmed_notebooks/v13_surrogate_dice_prostate_quick.ipynb` and its results folder (`results (1)/v13/`), written 5 December 2026. The numbers come from the result tables (`summary.md`, `table_*.csv`); the statements about the method come from the notebook's code. Where I give my interpretation, I say so.*

---

## 1. In one paragraph

v1.3 fixed the search side of v1.2:
- the cautious use of several models stopped the colony from exploiting model errors;
- the "formula check" proved that the surrogate-Dice formula, with a correct input, lets the ant colony beat both the exact method and the per-slice perfect choice.

But the input itself, **the predicted precision of each MedSAM outline, still carries no more information than MedSAM's own confidence**. So v1.3 is **NO-GO again** by its own rule.

The most important finding is *where* it fails:
- **on the 22 training scans outside BIDMC, v1.3 ties the old score exactly (0.818 vs 0.817);**
- **on the 6 BIDMC scans, it collapses (0.548 → 0.345).**

BIDMC is the hospital where the U-Net proposer fails. The new score still leans on the proposer, through its anchors, its area model and its strongest features, so it is harmless where the proposer works and harmful where it fails. That is the opposite of what a label-free score must do.

---

## 2. What v1.3 changed (from the notebook)

| # | Change | Setting in the code |
| --- | --- | --- |
| 1 | **Anchors:** per scan, the 3 window slices with the most U-Net mass, and on each the candidate MedSAM is surest of. They define "what the prostate looks like in this scan" | `N_ANCHOR = 3`, ring `RING_PX = 12` |
| 2 | **New features against the anchors:** MedSAM-embedding similarity to the anchor prototype and to the background ring; intensity, texture, contrast, edges; distance and size vs the anchors | 15 new features (`MASK_F_NEW`) |
| 3 | **MedSAM's 3 alternative outlines** for the same box: how well they agree | `mm_agree`, `mm_iou_*` |
| 4 | **Two models:** "is the outline on the prostate?" (classifier, precision ≥ 0.5) × "how precise is it if so?" (regressor) | `ON_THR = 0.5` |
| 5 | **Bagged models used cautiously:** the search uses mean − 1 × spread of the predictions | `N_BAGS = 3` / `5`, `PESSIMISM = 1.0` |
| 6 | **28 training scans:** 6 RUNMC + 12 development + 10 held-out scans seen in the v1.2 quick run (excluded from evaluation) | `CV_FOLDS = 7` |
| 7 | A quick test on **10 new held-out scans**, 1 seed | `QUICK = True` |
| — | Still **no smoothness term** | `W_SMOOTH_NEW = 0.0` |

**Go/no-go rule** (from the notebook): GO only if the precision model separates on- from off-prostate outlines **at least 0.10 AUC better than MedSAM's stability**, **and** v1.3 beats v1.0's Dice on the training scans (out of fold).

---

## 3. The results

### 3.1 The quality models (out of fold, 28 training scans)

| Check | v1.3 model | v1.2 features only | MedSAM stability alone |
| --- | --- | --- | --- |
| On vs off the prostate (AUC; 0.5 = coin toss) | **0.721** | 0.728 | 0.710 |
| Predicted vs true precision (Spearman) | **0.237** | — | **0.256** |
| Mean absolute error of predicted precision | 0.338 | — | — |
| Predicted vs true slice area (Spearman) | 0.726 | — | — |

**Each feature on its own** (AUC for on vs off the prostate):

| Group | Best features |
| --- | --- |
| U-Net-based (old) | `slice_pmax` **0.764**, `soft_dice_prob` 0.740, `rel_area` 0.728, `slice_mass` 0.708 |
| New: image | `int_sd` (texture) 0.735, `int_z` (brightness) 0.690, `contrast` 0.564, `edge_ratio` 0.538 |
| New: geometry | `center_dist` 0.704, `area_vs_anchor` 0.687, `fill` 0.574, `pieces` 0.525 |
| New: MedSAM embeddings | `emb_in` 0.655, `emb_margin` 0.620, `emb_out` 0.539 |
| New: MedSAM's 3 outlines | `mm_iou_max` 0.643, `mm_iou_std` 0.602, `mm_agree` 0.593, `mm_agree_min` 0.504 |

### 3.2 Go/no-go (28 training scans, out of fold)

| Method | Dice |
| --- | --- |
| **v1.0 (old score)** | **0.759** |
| MedSAM best box | 0.739 |
| v1.3 without nudges | 0.718 |
| Dinkelbach (new score) | 0.718 |
| v1.3 | 0.717 |

The rule needed +0.10 AUC over MedSAM's stability: it got **+0.011**. And v1.3 had to beat v1.0's Dice: **0.717 vs 0.759**. Both conditions fail, so **NO-GO**. Quick mode does not stop, so the held-out part ran anyway.

### 3.3 The formula check (true precision as input, 28 training scans)

| With the true precision of every outline | Dice |
| --- | --- |
| **Ant colony with nudging** | **0.851** |
| Dinkelbach (exact, no nudging) | 0.834 |
| Perfect choice per slice (oracle) | 0.831 |
| *(v1.0, the old score, for comparison)* | *0.759* |

### 3.4 Quick held-out test (10 new scans, 1 seed)

| Method | Dice | False slices | Missed slices | HD95 (mm) |
| --- | --- | --- | --- | --- |
| **v1.0 (old score)** | **0.729** | 4.5 | 1.0 | 13.7 |
| U-Net only | 0.727 | 5.2 | 0.5 | 11.5 |
| DP (Viterbi, old score) | 0.718 | 4.4 | 1.4 | 14.2 |
| MMAS selection only (new score) | 0.717 | 3.4 | 2.3 | 13.0 |
| Dinkelbach / v1.3 without nudges | 0.716 | 2.4 | 3.2 | 12.6 |
| **v1.3** | **0.714** | 3.4 | 2.2 | 13.0 |
| MedSAM best box | 0.713 | 4.7 | 0.9 | 14.1 |
| Oracle selection | 0.782 | 0.0 | 0.5 | 9.9 |

- Share of the gap closed (MedSAM best box → oracle selection): v1.0 23%, v1.3 1%.
- No difference between v1.3 and any automatic method is statistically certain (Holm p = 1).
- Score vs true Dice over random paths: old 0.954, new 0.917.

---

## 4. How it fails: the loss is concentrated at BIDMC

My breakdown of `table_go_no_go_per_scan.csv`:

| Training scans | v1.0 (old score) | v1.3 | Dinkelbach (new score) | Formula with true precision (colony) | Oracle selection |
| --- | --- | --- | --- | --- | --- |
| **All other hospitals (22)** | 0.817 | **0.818** | 0.819 | 0.886 | 0.870 |
| **BIDMC (6)** | 0.548 | **0.345** | 0.350 | 0.725 | 0.687 |
| All 28 | 0.759 | 0.717 | 0.718 | 0.851 | 0.831 |

- **Outside BIDMC, v1.3 is exactly as good as the old score.** No gain, but no harm.
- **All 4 losses larger than 0.1 are BIDMC scans:**
  - Case09: 0.742 → 0.211;
  - Case00: 0.654 → 0.265;
  - Case02: 0.523 → 0.378;
  - Case12: 0.230 → 0.101.
- **On those scans the new score is no longer related to the true Dice at all.** Spearman over random paths: Case05 −0.21, Case09 0.06, Case12 −0.53, Case00 0.03, Case02 0.01; BMC Case00, also a scan where the proposer fails, 0.02. On most other scans it is above 0.9.
- **In the held-out quick test** the same pattern appears on the 2 BIDMC scans: v1.3 0.288 vs v1.0 0.331, while at I2CVB v1.3 is better (0.794 vs 0.778).
- **Where it fails, it stops too early.** False slices go down (4.5 → 2.4–3.4) but missed slices go up (1.0 → 2.2–3.2). Dice in the first and last thirds of the gland drops (0.72 / 0.74 → 0.61 / 0.68 for Dinkelbach), while the middle third is unchanged (about 0.81).

**So v1.3 does not fail everywhere.** It fails on exactly the scans where the proposer fails. And those are the scans a label-free score exists to rescue.

---

## 5. Why it fails (my interpretation, with the evidence for each point)

### 5.1 The new score still depends on the proposer, in three places

The notebook calls the anchor features "self-referenced", but in the code the reference itself comes from the U-Net:

1. **The anchors are chosen by U-Net mass** (`np.argsort(-mass)` over `P.prob`). Where the U-Net is wrong, the "this is what prostate looks like in this scan" prototype is built on the wrong tissue. Every anchor feature (embedding similarity, intensity, distance, size vs anchors) then measures similarity to the error.
2. **The area model Ĝ uses only U-Net slice features** (`SLICE_F`: slice mass, maximum, position). Where the U-Net misses the gland, Ĝ is too small. In the Dice formula a too-small Ĝ makes every added slice look less worth it, which is consistent with the early stopping and the extra missed slices at BIDMC.
3. **The strongest precision features are still U-Net features** (`slice_pmax` 0.764, `soft_dice_prob` 0.740). The best new feature, texture (0.735), only matches them.

The old score also uses the U-Net, but its other parts (MedSAM confidence + smoothness) keep it working when the U-Net is weak (BIDMC 0.548). The new score has **no smoothness term** (`W_SMOOTH_NEW = 0`) and puts more weight on U-Net-derived inputs, so it breaks down more completely (0.345).

### 5.2 The new features do not carry new information

- The combined model is not better than its v1.2 features alone (AUC 0.721 vs 0.728), nor than MedSAM's stability alone (0.710).
- Its precision ranking is even slightly *worse* than stability's (Spearman 0.237 vs 0.256).

My interpretation: the new signals are either weak on their own (MedSAM's 3-outline agreement 0.50–0.64, embedding similarity 0.54–0.66, edges 0.54), or they mostly restate what MedSAM's stability already says. And the anchor-based ones inherit the anchors' errors (5.1).

### 5.3 The training set is still small, and the hard hospital is small in it

28 scans, of which only 6 are from BIDMC, and cross-validation by scan holds each one out. The model therefore learns mostly from scans where the proposer works. On a held-out BIDMC scan it meets a situation it has rarely seen; that is where its predictions fail. This is the same lesson as our C1 and C7: what is learned or tuned on some hospitals does not transfer to a different one.

### 5.4 The surrogate Dice formula is unforgiving of a wrong area estimate

This follows from the formula itself. Adding a slice raises the score only if its predicted precision is above half the current predicted Dice, and that threshold depends on Ĝ. An error in Ĝ therefore shifts the stopping point for the whole scan at once. The old score has no such global lever, so its errors stay local.

---

## 6. What v1.3 got right

1. **The winner's curse is fixed.** With the cautious, bagged precision, nudging no longer hurts (v1.3 0.717 vs no nudges 0.718; in v1.2 nudging cost 0.015). This idea is worth keeping for any learned score.
2. **The formula check is the most valuable result of both versions.** With the true precision, the colony reaches 0.851 against Dinkelbach's 0.834 and the per-slice oracle's 0.831. This shows:
   - the surrogate-Dice **formula is right**;
   - **the ant colony beats the exact method when the score is right** (+0.017), because nudging creates better outlines than any existing box. This directly supports our paper's argument that the colony is limited by the score, not by the search. It is an upper-limit experiment (it uses labels), and should be reported as such.
3. **Where the proposer works, v1.3 is safe** (0.818 vs 0.817), and it removes false slices (4.5 → 2.4–3.4 held-out).
4. **The evaluation is careful:** out-of-fold checks, a go/no-go rule written before running, development scans clearly separated from held-out ones, and per-feature AUCs that show exactly which signals help.

---

## 7. What I would do next

1. **Break the dependence on the proposer where it matters:**
   - choose the anchors **without the U-Net**, e.g. by MedSAM's confidence plus agreement between MedSAM and MedSAM2, or by consistency across all helpers;
   - give the area model inputs that do not come from the U-Net (anchor size from MedSAM, MedSAM2's volume, prior size from RUNMC).
2. **Make the score degrade gracefully:** put back a small smoothness term, and/or fall back to the old score when the helpers disagree strongly (a sign the proposer is failing).
3. **Train on harder cases:** weakened copies of the training maps (as in our C1 v2), so the model sees "proposer failure" during training, not only at test time.
4. **Report the formula check prominently:** it is the clearest evidence that a better label-free precision estimate would pay off, and by how much.

---

## 8. Bottom line

| | v1.2 | v1.3 |
| --- | --- | --- |
| Go/no-go | NO-GO | **NO-GO** |
| Precision model better than MedSAM's stability? | barely (0.20 vs 0.17 Spearman) | **no** (0.24 vs 0.26; AUC 0.72 vs 0.71) |
| Colony exploiting model errors | yes | **fixed** |
| Formula right with true precision? | not tested | **yes: colony 0.851 > Dinkelbach 0.834 > oracle 0.831** |
| Outside BIDMC vs old score | — | **equal** (0.818 vs 0.817) |
| At BIDMC (proposer fails) vs old score | — | **much worse** (0.345 vs 0.548) |
| Held-out quick (10 scans) | 0.745 (old 0.758) | 0.714 (old 0.729) |

**My verdict:** v1.3 is real progress on the method. The search is now robust, and the formula is proven correct with good input. But it fails in the one place that matters most: **when the proposer fails, the new score fails with it**, because its anchors, its area estimate and its best features all come from the proposer. Predicting outline quality without labels, in a way that does not depend on the proposer, remains the open problem. That conclusion matches our own attempts (C1, C1 v2, the C6 mixed judge, C7), and it is now supported from two independent directions.
