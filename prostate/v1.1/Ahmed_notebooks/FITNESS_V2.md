# PheroSAM-3D — a new label-free fitness: the surrogate 3D Dice

*2 December 2026. Written after reading the `phase-2` branch: all docs, the prostate Phase 2 results (Steps 1–7), AMOS Steps 1–2 and v1.1 B1/B2.*

## 1. Why ours ≈ MedSAM alone

| | Prostate (74 held-out) | AMOS liver/spleen/R. kidney (10 dev) |
|---|---|---|
| MedSAM alone (best box) | 0.738 | 0.912 |
| Ours (MMAS + DP seed + ACO_R) | 0.751 (+0.013) | 0.916 (+0.004) |
| Perfect choice among the boxes | 0.828 | not measured |
| Perfect boxes | 0.876 | 0.945 |

The colony is the best optimiser of its score on both datasets; the **score** is the bottleneck. Three structural reasons, all visible in Step 4:

1. **It is an average of per-slice values, not a 3D Dice.** A fake slice past the gland end gets MedSAM confidence 0.79 against 0.38 for "no organ", so keeping it raises the average, even though in 3D Dice it adds only false positives. Every term (Conf, Smooth, Agree) has this "more slices is better" bias, which is why the perfect answer scored below DP on 74 of 74 scans and why 9 of the 10 worst scans fail at the ends.
2. **It is circular.** "Agree" rewards copying the proposer, including its overshoot.
3. **It is mostly local**, so DP already solves it; the colony can only add the small global part (+0.007 over DP).

AMOS adds a fourth reason that no score can fix: liver/spleen/right kidney never touch (overlap 0.03%) and the proposer is already at 0.90, so there is only 0.03 Dice of room and nothing for competing colonies to resolve.

## 2. The new score

Optimise an **estimate of the metric we are graded on**:

```
3D Dice = 2 Σ_t |M_t ∩ G_t| / (Σ_t |M_t| + Σ_t |G_t|)

F(path) = 2 Σ_t p̂_t · |M_t|  /  ( Σ_t |M_t| + Ĝ )      [+ small λ_s·Smooth, λ_v·Volume]
```

- **p̂_t = predicted precision** of the chosen MedSAM mask (|M∩G|/|M|), from a small gradient-boosted model.
- **Ĝ = Σ_t ĝ_t, the predicted true organ area** per slice, from a second small model. It does not depend on the path.
- Both models are trained on **source scans only** (RUNMC out-of-fold nnU-Net maps from B1; AMOS training scans), so the method stays label-free at test time.

**Why it fixes the end-slice error by construction:** adding a slice with precision p raises the Dice only if p > (current Dice)/2. A slice past the gland end, with p ≈ 0, now **lowers** the score, whatever MedSAM's confidence. No hand-set "no-object" value is needed.

**Features** (normalised, so one model serves prostate and every AMOS organ; organ id is a feature):
MedSAM stability and predicted IoU; mask area / typical organ slice area; mean proposer probability inside the mask; share of the slice's proposer mass covered; soft Dice with the proposer map; best IoU with candidates on the neighbouring slices; relative position in the window and distance to its edge; slice proposer mass and max; slice mass / peak slice mass; **disagreement of the 5 nnU-Net folds** (from B1, likely the most useful feature at the ends).

**Multi-organ (AMOS):** mean surrogate Dice over organs minus overlapping voxels as a share of all claimed voxels, so overlap is penalised in the same Dice units (`joint_fitness`).

## 3. What is left for the colony (honest)

A ratio of per-slice sums can be maximised **exactly** with Dinkelbach + DP (`dinkelbach_dp`). That is the new strongest baseline and the colony's seed. The colony is needed only for what this exact method cannot do, so the paper should claim the colony's value there:

1. **ACO_R nudges** create new masks (continuous search);
2. **Fusion** (new): a per-slice weight mixing the MedSAM logit with the proposer probability, optimised by ACO_R. This attacks the segmenter gap (0.124 on prostate), the largest gap;
3. **Smoothness/volume terms** (pairwise and global);
4. **Competing colonies** on organs that touch.

## 4. Changes to make both datasets work with one architecture

| Change | Prostate | AMOS |
|---|---|---|
| nnU-Net 5-fold proposer (B1, in progress) | yes | 3d_fullres or 2D, CT only |
| Surrogate-Dice score + fold disagreement | yes | yes, one model with organ id |
| MedSAM `multimask_output=True` → 3 masks per box as candidates | yes | yes |
| Fusion weight per slice (ACO_R) | yes | yes |
| Per-piece boxes when an organ has several pieces on a slice | — | duodenum (33% of slices) |
| Organs that touch | — | pancreas, duodenum, stomach (B2: 17.5% overlap) |
| Clean test set MedSAM never saw | Prostate158 | WORD |

## 5. Order of work and go/no-go

1. **Score check first, no ants** (development / out-of-fold scans): `cross_validate` (precision and area Spearman), then `score_check` per scan: the oracle path must score above the DP path on most scans (old score: 0/74), and Spearman(F, Dice) over random paths must rise above the old 0.72.
2. Dinkelbach-DP with the new score vs MedSAM alone. If this alone closes a third of the 0.077 selection gap, the score works.
3. Colony with nudges + fusion vs Dinkelbach-DP (this is the NIC claim).
4. AMOS hard organs: competing vs independent colonies vs post-hoc overlap fix, judged on Dice and leak.
5. Held-out runs once at the end.

## 6. Status of the code

`surrogate_dice.py` implements features, training tables, scan-grouped cross-validation, the `SurrogateDice` fitness (drop-in for `P.fitness`; caches predictions for nudged masks), `joint_fitness`, `dinkelbach_dp` and `score_check`, using the attributes of the existing `Problem` class.

Tested only on synthetic volumes with a stand-in MedSAM (fake end slices with confidence ~0.8 and zero precision). There the old score ranked the oracle path below its own wrong path on 10/10 scans (the same failure as Step 4), the new score ranked the oracle higher on 10/10, and the surrogate path reached the oracle's Dice. This shows the code runs and the mechanism is right; it says nothing about the size of the real gain, which depends on how separable real end slices are. Real numbers come only from step 1 above.
