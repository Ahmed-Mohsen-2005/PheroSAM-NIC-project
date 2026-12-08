# PheroSAM-3D: senior review and redesign plan for a Springer journal paper

*Written 8 December 2026 after reading CLAUDE.md, `PROJECT_SUMMARY_FOR_TEAM.md`, `PAPER_ASSESSMENT.md`, `paper/main.tex`, `paper/numbers.md`, `V11_LOG.md` (entries 20–25, 47), `FUTURE_IDEAS_MEDSAM2.md`, Ahmed's `FITNESS_V2.md`, `FITNESS_V3_v13_report.md`, `surrogate_dice.py`, and the result outputs of `3d-dice-first-version.ipynb` and `v13_surrogate_dice_prostate_quick.ipynb`. **No new experiment was run for this review.** Every number comes from those files. Anything marked "proposal" has not been tested.*

---

## 0. The short answer

1. **The ant colony loses to DP for a structural reason, not a tuning reason.** We built a problem that DP solves exactly: one choice per slice, with a score made of per-slice and neighbour-pair terms. On such a problem a metaheuristic can at best equal DP. It can only "win" by exploiting the score's errors, and that is exactly what we measured (the judge ranking is the reverse of the Dice ranking).
2. **The score (judge) is the real bottleneck.** The right outline is among the candidates on 93–94% of slices, and the perfect choice gives 0.90–0.91 Dice. We reach 0.71–0.76. We lose 0.15–0.19 Dice by choosing badly, twice as much as we lose from missing candidates.
3. **Ahmed's surrogate Dice is the right idea, but it did not beat DP with a learned input.** To be precise about the numbers:
   - with the **true** precision (labels used, an upper-limit test): colony 0.851 > Dinkelbach 0.834 > perfect per-slice choice 0.831;
   - with the **learned** precision (the real, label-free method): v1.3 colony 0.717 = Dinkelbach 0.718, both **below** the old judge (0.759) and MedSAM's best box (0.739). In the quick held-out test: v1.3 0.714, Dinkelbach 0.716, old DP 0.718, MedSAM best box 0.713.
   So the colony beat DP only when it was given the answer. The precision model is the missing piece, and it fails because it depends on the U-Net (BIDMC 0.548 → 0.345).
4. **To make the nature-inspired method genuinely better than DP, change the problem, not just the colony:** add the things DP cannot handle (a global 3D shape/extent term, continuous prompts, MedSAM2 propagation from chosen keyframes), and use DP *inside* the colony as a local solver. Then the colony's solution space contains DP's answer and MedSAM2's answer as special cases.
5. **To make the Dice gain real, fix the score first, with a gate before any colony run:** a score must rank the perfect path above DP's path on most development scans. The old score did this on 0 of 74 scans, v1.2 on 0 of 18, v1.3 on 1 of 10.
6. **For a Springer paper, the evaluation must also change:** our prostate test data has now been seen (by MedSAM in training, and by us during E1 analysis). A new architecture needs **fresh test data** never used by MedSAM, MedSAM2 or the team, and at least one more organ/modality.

The rest of this file explains each point and gives a concrete plan.

---

## 1. What we have reached (one table)

| | Held-out (74) | Prostate158 (158) |
| --- | --- | --- |
| Perfect choice among our candidates | 0.903 | 0.912 |
| **DP** | 0.700 | **0.784** |
| **Ours (MMAS + DP seed + ACO_R)** | 0.713 | 0.759 |
| MedSAM2 (one nnU-Net box, tracked) | **0.719** | 0.725 |
| nnU-Net alone | 0.618 | 0.607 |
| MedSAM + nnU-Net box per slice | 0.555 | 0.548 |

Statistically: we clearly beat MedSAM + proposer box (+0.16 / +0.21) and nnU-Net (+0.10 / +0.15). We **tie** MedSAM2 (−0.006 / +0.035, n.s.). We **tie** DP on held-out and **lose** to DP on Prostate158 (−0.024, Holm p = 0.005).

---

## 2. What is bad in our approach (ranked by how much it hurts the paper)

### 2.1 Fundamental (a reviewer can reject the paper for these)

**(a) The problem is solved exactly by DP, so the colony has no structural role.**
- The solution is a chain: one candidate per slice. Conf is a sum over slices, Smooth a sum over neighbour pairs. That is a textbook Viterbi problem, solved exactly in milliseconds (DP < 0.01 s vs ours 5.6 s).
- The only parts DP cannot handle are the Agree ratio (a weak global term) and the ±15% nudges. So the colony can add only a little, and that little is exactly where the score is least trustworthy.
- A NIC reviewer will ask: *"Why use an ant colony on a problem with a known exact polynomial algorithm?"* We currently have no good answer.

**(b) The score is a biased proxy, and stronger search exploits the bias (Goodhart's law).**
- A fake slice past the gland's end gets MedSAM confidence ≈ 0.79, while "no organ" gets ≈ 0.38. So adding a wrong end slice *raises* the average. All three terms (Conf, Smooth, Agree) reward "more slices".
- Evidence: the perfect path scored *below* DP's path on 74/74 scans (Phase 2); on Prostate158 the 7 optimisers' judge ranking is the exact reverse of their Dice ranking; on all 43 exams where DP is clearly better, the judge prefers ours.
- **Correction (`V11_LOG.md` entry 50):** on Prostate158 the colony's loss to DP is *not* mainly extra end slices: the colony has slightly fewer false slices (2.6 vs 2.8) but more missed slices (2.4 vs 2.0) and lower Dice in all three gland thirds. A likely second cause is the **Agree** term: only the stochastic optimisers maximise it (DP ignores it), and nnU-Net under-segments at new hospitals, so agreeing with it pulls outlines too small. Both mechanisms are hypotheses; both point to the score, not the search.
- Consequence: in this setup, a better optimiser is a worse segmenter. No colony design can fix that.

**(c) One proposer is a single point of failure, and the score is circular.**
- nnU-Net sets the search window, the "no organ" confidence, the Agree term and MedSAM2's starting box. Agree rewards copying nnU-Net, including its mistakes.
- Evidence: switching the proposer from the old U-Net to nnU-Net lowered our held-out result from 0.751 to 0.713 on the same 74 scans. Ahmed's v1.3 collapses exactly where the U-Net fails (BIDMC).

**(d) The test data is no longer clean for a new method.**
- MedSAM was trained on all six public prostate sources (our A1 check). MedSAM2's training list is not public.
- Prostate158 is clean for MedSAM, but **we have now looked at its results in detail** (per-exam failures, gland thirds, fitness vs Dice). Any new method designed after E1 and then "tested" on Prostate158 is no longer a one-shot test.
- Ahmed's v1.3 trained its quality models on **10 held-out scans** that had been scored in the v1.2 quick run. Those 10 scans are now training data, so they cannot be part of any future final test. This must be disclosed.

**(e) The baselines will be called weak.**
- nnU-Net: **2D, 100 epochs** (default is 1000), one site, 30 scans. A reviewer will say it is under-trained. Either retrain with the default schedule (at least one fold, to show the plateau) or justify with a training curve.
- MedSAM2: one box on one slice from nnU-Net. A stronger, fairer MedSAM2 baseline uses several keyframes and the same candidate boxes we use. Otherwise "we tie MedSAM2" is against a weak version.
- Missing baselines a Springer reviewer expects: CMA-ES (for continuous prompts), beam search / ILP (exact for global terms on small cases), a 3D foundation model (e.g. SAM-Med3D or SegVol), and an automatic-prompting method (e.g. AutoSAM-style).

### 2.2 Serious but fixable

| Problem | Evidence | Fix |
| --- | --- | --- |
| Main error is the gland's ends | last third 0.659 (ours) vs 0.858 (perfect) on Prostate158; 9 of 10 worst scans fail there | A global extent/shape term (section 4.2) and an object-presence signal (section 4.1) |
| Nudging is inconsistent | +0.013 held-out, −0.015 Prostate158 | Pessimistic scoring (Ahmed's mean − σ already fixed this in v1.3) and a trust region |
| Optimisers not tuned equally | fixed defaults; PSO and random only 1 seed | Same tuning budget for all (e.g. irace on development scans), ≥ 5 seeds for every stochastic method |
| Weights all 1, "no organ" rule hand-made | `main.tex` §3.3 | Replace by a calibrated probabilistic score (section 4.1) |
| One organ, one modality | prostate MRI only | Add at least one CT multi-organ task, ideally with touching organs (pancreas–duodenum overlap 17.5% already measured) |

### 2.3 What is genuinely good (keep it)

- The pre-registered gates, one-shot tests, Holm-corrected paired statistics and the dated log. This is better practice than most published papers.
- **Rich candidates** (C2+): +0.061 Dice, and a 0.91 oracle. The candidate generator works.
- **The over-optimisation finding.** It is a real scientific result, rarely shown so cleanly in segmentation. Keep it as a section of any future paper; it is what motivates the redesign.
- **Ahmed's formula** (surrogate 3D Dice) and **Dinkelbach + DP** exact solver. The formula is proven right with correct inputs.
- **The pessimistic (mean − σ) predictions**: fixed the winner's curse in v1.3.
- The judge as a **failure flag** (AUC 0.83–0.86).

---

## 3. Why Ahmed's surrogate Dice failed with a learned input (in plain words)

The formula F = 2 Σ p̂_t |M_t| / (Σ |M_t| + Ĝ) is correct. With p̂ = true precision it beats everything. The problem is only p̂ and Ĝ:

1. **p̂ carries no more information than MedSAM's own stability.** AUC on/off the prostate: v1.3 model 0.721, stability alone 0.710. Spearman with true precision: 0.237 vs 0.256.
2. **Its best inputs come from the U-Net** (`slice_pmax` 0.764, `soft_dice_prob` 0.740). The anchors are chosen by U-Net mass, and Ĝ uses only U-Net features. Where the U-Net fails, everything fails together.
3. **Ĝ is a global lever.** A slice is worth adding only if p̂ > F/2, and F depends on Ĝ. A too-small Ĝ makes the score stop too early on the whole scan (BIDMC missed slices 1.0 → 2.2–3.2).
4. **No smoothness term** (`W_SMOOTH_NEW = 0`), so slices are chosen almost independently.
5. **Small, unbalanced training set:** 28 scans, 6 from BIDMC.

The lesson is not "the surrogate Dice is wrong". It is: **a label-free score must be built from signals that fail independently of the proposer, and must include 3D structure the per-slice terms cannot see.**

---

## 4. The proposed new architecture (proposal, not yet tested)

Working name: **PheroSAM-3D v2: robust surrogate fitness + ant-colony matheuristic over 3D prompt programs.**

```
                 3D scan
                    │
   ┌────────────────┼──────────────────────────────┐
   ▼                ▼                              ▼
 Proposers       MedSAM (per slice,             MedSAM2 (video propagation
 (nnU-Net folds,  frozen; 3 masks/box)          from CHOSEN keyframes; frozen;
  aug. U-Net)                                   gives masks + object-presence score)
   │                │                              │
   └──── candidate boxes & outlines per slice ─────┘
                    │
                    ▼
     ROBUST SURROGATE 3D DICE  (label-free)
     • precision p̂ from signals that fail independently of the proposer
       (MedSAM stability, SAM2 object-presence, MedSAM↔MedSAM2 agreement,
        fold disagreement), rank-normalised within each scan
     • 3D shape prior on the area profile along z + gland-length prior
       (learned from training labels only)
     • pessimistic: mean − κ·σ of bagged predictions
     • trust region: − λ · distance from the consensus solution
                    │
                    ▼
   ACO MATHEURISTIC (two levels)
   • Ants choose the GLOBAL variables DP cannot handle:
       gland start/end slice, 1–3 MedSAM2 keyframes, a box (+ continuous
       offset, ACO_R) on each keyframe
   • For each ant, DP (Viterbi / Dinkelbach) solves the per-slice choice
     EXACTLY inside that extent, over MedSAM + MedSAM2 outlines
   • Seeds: the plain DP path and the plain MedSAM2 path (so both are
     inside the search space; elitism keeps the best)
                    │
                    ▼
              final 3D mask
```

### 4.1 Fix the score first (the biggest lever: up to 0.15–0.19 Dice)

1. **Keep Ahmed's surrogate-Dice formula** and Dinkelbach as the exact solver for its decomposable part.
2. **New precision signals that do not come from the proposer:**
   - **SAM2's object-presence score.** MedSAM2 is built on SAM2.1, whose mask decoder predicts whether the object is present in a frame (`object_score_logits`, trained for occlusion in video). This is a learned, label-free "is the organ still on this slice?" signal, aimed exactly at our main error (the gland's ends). *Check first that the MedSAM2 checkpoint keeps this head active.*
   - **Agreement between independent models:** MedSAM outline vs MedSAM2 propagated outline on the same slice; MedSAM2 propagated from two different keyframes; MedSAM's 3 alternative masks. These fail in different ways from nnU-Net.
   - **Within-scan rank normalisation** of every feature (as C1 v2 did), so hospital-level intensity or confidence shifts cancel.
3. **Replace Ĝ's U-Net dependence by a 3D shape model:** fit a small PCA model of the normalised area profile a(z) (and the gland length in mm) on the training masks. At test time, Ĝ and the extent come from the profile that best fits the *consensus* of MedSAM + MedSAM2, not from the U-Net.
4. **Two safety rails against over-optimisation** (both well known from the proxy-reward literature, Gao et al. 2023):
   - pessimism: mean − κ·σ of bagged predictions (already shown to work in v1.3);
   - a trust region: F − λ · (fraction of slices that differ from the consensus solution). λ and κ are chosen on development scans only, by plotting true Dice against search budget (the "Goodhart curve").
5. **Train the quality model on deliberately broken proposers** (weakened maps, shifted intensities, as C1 v2), so "proposer failure" is seen in training, not only at test time.

**Gate before any colony run (write it down before running), development scans only:**
- the score ranks the perfect path above DP's path on **≥ 60%** of scans (old score: 0%);
- Spearman (score, Dice) over random paths **> old score** on BIDMC scans;
- Dinkelbach on the new score **≥ old DP** in Dice.
If the gate fails, do not run the colony; go back to the score.

### 4.2 Change the search problem so the colony has a real job

DP stays exact only for per-slice and neighbour-pair terms. The colony must own the parts that are **global, continuous or expensive**:

| Decision | Why DP cannot do it | Who does it |
| --- | --- | --- |
| Gland start / end slice (extent) | couples all slices through the shape prior | ants (discrete) |
| MedSAM2 keyframes (1–3 slices) and their boxes | each choice re-runs MedSAM2 propagation over the whole scan (black box) | ants + ACO_R |
| Continuous box offsets and point prompts | continuous, black-box MedSAM decoder | ACO_R (compare with CMA-ES) |
| 3D shape prior, volume prior, connectivity | non-decomposable | evaluated on each ant's full solution |
| Several organs that must not overlap | couples organs | competing colonies (AMOS / WORD) |
| Per-slice candidate choice inside the extent | decomposable | **DP inside each ant (exact)** |

Why this is strong for a NIC journal:
- It is a **matheuristic** (metaheuristic + exact solver), a recognised design that reviewers in Springer *Memetic Computing*, *Natural Computing* and *Swarm Intelligence* respect.
- **DP's answer and MedSAM2's answer are special cases** of an ant's solution, and both are used as seeds with elitism. So the colony's *fitness* is never below either. Whether the *Dice* is also higher depends only on the score, which is why 4.1 comes first.
- The ablation is clean: remove the global terms and the colony reduces to DP. That shows exactly what the colony adds.
- Ahmed's upper-limit check already shows the continuous part matters: colony 0.851 beats the per-slice oracle 0.831, which no discrete method can do.

Cost estimate (proposal): MedSAM2 propagation ≈ 2 s per scan on a T4 (B3 log). With image features cached and 100–150 evaluations per scan, about 3–5 min per scan.

### 4.3 Simple code sketch (inner loop of one ant)

```python
# One ant: choose global variables, let DP do the rest exactly.
def ant_solution(ant, scan):
    z0, z1   = ant.sample_extent()                 # from pheromone on (start, end)
    keys     = ant.sample_keyframes(z0, z1)         # 1-3 slices
    boxes    = [ant.sample_box(k) for k in keys]    # candidate + ACO_R offset
    m2_masks = medsam2_propagate(scan, keys, boxes) # cached features, black box
    cands    = scan.medsam_candidates + m2_masks    # per-slice options
    path     = viterbi(cands, z0, z1, unary=p_hat, pair=smooth)  # exact inside
    return path, robust_surrogate_dice(path, shape_prior, trust_region)
```

---

## 5. The evaluation a Springer reviewer will expect

### 5.1 Data

| Role | Proposal |
| --- | --- |
| Training | RUNMC (as now), optionally plus other organs' training splits |
| Development (decisions) | the 12 development scans + any extra non-test scans; **all** score and colony decisions made here |
| **Fresh test 1 (prostate MRI)** | a dataset **never** used by MedSAM, by MedSAM2 (as far as can be checked) and never looked at by us. Candidates to *verify* against MedSAM's published dataset list and MedSAM2's paper: datasets released after early 2025, or an in-house set from a partner hospital (the cleanest option) |
| **Fresh test 2 (CT, several organs)** | WORD (B2 used it only for a true-box overlap check; verify that no Dice of our method was looked at) or another post-2025 CT set; must include touching organs (pancreas, duodenum) |
| Secondary, disclosed | the 74 held-out scans and Prostate158 as "used in an earlier version", never as the primary claim |

### 5.2 Baselines (all with the same candidates and budget where it applies)

- MedSAM + proposer box per slice; nnU-Net (2D **and** 3d_fullres, default schedule or a documented plateau); nnU-Net with stronger augmentation (e.g. the `nnUNetTrainerDA5` variant, *check it exists in our nnunetv2 version*); the old augmented U-Net.
- MedSAM2: one box from the proposer (as now) **and** several keyframes with the same boxes we use **and** MedSAM2 cut by the same extent model (so our extent model is not credited only to us).
- A 3D foundation model (SAM-Med3D or SegVol) with the proposer's box.
- Optimisers: DP, Dinkelbach-DP, GA, PSO, SA, random, **CMA-ES**, beam search; **≥ 5 seeds each; same tuning budget** (e.g. irace on development scans).

### 5.3 Reporting

- Paired bootstrap CIs and Holm-corrected Wilcoxon (as now); per-hospital and per-gland-third tables; failures below 0.5; HD95.
- **Goodhart curves:** true Dice and fitness against the number of evaluations for every optimiser, old score vs new score. This single figure shows the over-optimisation and its fix.
- Wall-clock time and number of MedSAM/MedSAM2 calls.
- Pre-registered decision rules in `V11_LOG.md` before each run (keep the current discipline).

---

## 6. A realistic schedule

| When | What | Notes |
| --- | --- | --- |
| **by 12 Dec (course paper)** | Submit draft 1 as planned (Option B: framework + over-optimisation + Ahmed's check). Optionally run the true-precision check in the v1.1 pipeline (CLAUDE.md task 2) | **Do not change the method or re-test now.** E1 is frozen; changing it after seeing the results breaks the paper's own rules |
| Weeks 1–2 after | **Score redesign (4.1)** on development scans only, with the gate written first | The most important step; everything else depends on it |
| Weeks 3–4 | **Search redesign (4.2)**: ACO-DP matheuristic, MedSAM2 keyframes, extent variable; Goodhart curves on development scans | Gate: colony > DP and > MedSAM2 on development scans, CI above 0 |
| Weeks 4–5 | Fresh test data prepared (and checked against MedSAM / MedSAM2 lists); stronger baselines trained | Nobody looks at fresh-test results before the one-shot run |
| Week 6 | **One-shot final test** on fresh data, all methods | |
| Weeks 7–8 | Journal write-up | |

Possible Springer venues: *Memetic Computing* or *Natural Computing* (if the matheuristic and the over-optimisation analysis lead), *Swarm Intelligence* (if ACO leads), *Neural Computing and Applications* (broader), or a MICCAI workshop in LNCS for a shorter version first.

---

## 7. Honest expectations

- **Nobody can promise the new design beats DP, MedSAM and MedSAM2.** What the design guarantees is narrower: the colony's *fitness* will be ≥ DP's and ≥ MedSAM2's, because both are inside its search space. The *Dice* follows only if the score passes the gate in 4.1.
- **The headroom is large:** the perfect choice is 0.91; DP is 0.78 on Prostate158. Closing one third of our selection gap would put the method around 0.82–0.84 there, above DP and MedSAM2. That is an estimate from the gap sizes, not a measured result.
- **If the score gate fails again**, the paper is still publishable as an over-optimisation study ("a stronger optimiser is a worse segmenter, here is why, and here is a robust fitness that limits it"). That is a valid and useful NIC contribution.
- **A claim that would be rejected:** "ACO beats DP" when the same score is decomposable and DP is exact. Always show *which non-decomposable part* gives the colony its advantage.

---

## 8. Checklist of concrete changes

- [x] Freeze the course paper; add the disclosure that v1.3 used 10 held-out scans for training. *(disclosure added to `docs/paper/main.tex` on phase-2, 9 Dec, uncommitted)*
- [x] Run the true-precision check in the v1.1 pipeline (12 development scans) for the course paper. *(fx3: 0.892 vs Dinkelbach 0.891, a tie; FIXES_LOG F2)*
- [x] Write the score gate (4.1) before building the new score. *(FIXES_LOG F1, fx1 section 14)*
- [x] Add SAM2 object-presence, MedSAM↔MedSAM2 agreement and within-scan rank features; drop U-Net-chosen anchors. *(fx1; fx4 adds C3 candidates from the other MedSAM2 runs)*
- [x] Build the area-profile shape model and gland-length prior from training masks. *(fx1)*
- [x] Add pessimism (κ) and trust region (λ). *(fx1; chosen on weakened RUNMC instead of development curves, so the development scans stay a test)*
- [x] Implement the ACO-DP matheuristic with extent variables and DP/MedSAM2 seeds. *(fx1/fx4)* Keyframes as a search variable: **fx5** (prompt colony over key slices and boxes).
- [~] Add CMA-ES, beam search, multi-keyframe MedSAM2, a 3D foundation model, and a fully trained nnU-Net as baselines; ≥ 5 seeds; equal tuning. *(done: CMA-ES, multi-keyframe MedSAM2, 5 seeds (fx1); beam search, equal tuning (fx4); nnU-Net plateau (fx2) and stronger variants (fx6). Open: a 3D foundation model.)*
- [ ] Find and verify fresh test sets (prostate MRI + multi-organ CT); prepare without looking at results.
- [ ] One-shot final test; write the journal paper around the Goodhart curves and the matheuristic.
