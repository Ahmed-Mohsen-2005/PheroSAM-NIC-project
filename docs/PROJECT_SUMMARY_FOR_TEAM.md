# PheroSAM-3D: everything we did and found, in plain words (for the whole team)

*Written 5 December 2026, after the final test (E1) was complete. It is meant for anyone on the team who wants to write the paper without reading every notebook. Every number comes from the project's result notebooks and logs. The detailed sources are listed in section 13.*

**Team:** Ahmed Mohsen Abdelsattar, Abdelrahman Mohamed Mahmoud, Omar Hazem Ahmed.
**Course:** Nature-Inspired Computation (NIC). **Paper due:** about 12 December 2026.

---

## Contents

1. The project in five sentences
2. Words you need (glossary)
3. The data and the rules we followed
4. How the method works (with a diagram)
5. The timeline: every stage, what we did, what we found
6. The final test (E1): the official results
7. Ahmed's work: the surrogate 3D Dice score (v1.2 and v1.3)
8. Everything that did not work, and why
9. The main findings of the whole project
10. The research questions: final answers
11. Weak points and how to write about them
12. Drafts ready for the paper
13. Where everything is (files)

---

## 1. The project in five sentences

1. **MedSAM** is a large, frozen medical AI model that outlines an organ on one image slice very well, **but only if someone gives it a box** around the organ.
2. In a fully automatic system, those boxes must come from a smaller model (a **proposer**), and proposers get much worse at **hospitals they were not trained on**.
3. Our idea, **PheroSAM-3D**: offer many possible boxes on every slice, then let a **search method** choose one box per slice through the whole 3D scan. The search is either an **ant colony** (our nature-inspired method) or an exact method (**DP**).
4. The search is guided by a **"judge" score that needs no doctor's answer** (label-free), so it works on brand-new scans.
5. **Result:** at new hospitals, this beats MedSAM with the proposer's boxes by **+0.16 to +0.21 Dice** and the best standard model (nnU-Net) by **+0.10 to +0.15**, and it matches MedSAM2, a newer 3D model. But **the ant colony does not beat DP**, because the judge score can be **"over-optimised"**: searching harder for a higher judge score gives worse outlines.

---

## 2. Words you need (glossary)

| Word | Meaning in plain words |
| --- | --- |
| **Slice / scan** | An MRI scan is a stack of 2D images (slices), usually 20–60 per scan. The prostate appears on about 12–25 of them. |
| **Dice** | How well our outline matches the doctor's outline. 1.0 = perfect, 0 = no overlap. **3D Dice** is computed over the whole scan. Our main measure. |
| **HD95** | The boundary error in mm (smaller is better). |
| **False slices / missed slices** | Slices where we drew prostate but there is none / slices where we missed it. |
| **MedSAM** | A frozen foundation model (based on Meta's SAM, trained on medical images). It needs a box. We never retrain it. |
| **MedSAM2** | A newer version of MedSAM for 3D/video: give it one box on one slice and it "tracks" the organ through the scan. Our strongest competitor. |
| **Proposer** | A smaller model that guesses where the organ is and gives the boxes. We used a small **U-Net** (Phases 1–2) and **nnU-Net** (v1.1). |
| **nnU-Net** | The standard, strongest "ordinary" segmentation network in medical imaging. Reviewers always expect it as a baseline. We trained 5 copies (5 "folds"). |
| **Candidates** | The possible boxes offered on each slice (plus the option "no organ here"). |
| **Judge (label-free score, fitness)** | The number the search tries to maximise. It doesn't use the doctor's answer. Ours = **MedSAM's confidence + smoothness between neighbouring slices + agreement with the proposer**. |
| **DP (dynamic programming, Viterbi)** | An exact, classic method. It finds the best choice for the parts of the judge that only look at a slice and its neighbour. |
| **Ant colony (MMAS)** | Our nature-inspired search: 20 "ants" build choices slice by slice, leave "pheromone" on good choices, and repeat for 30 rounds (600 judge evaluations). MMAS = MAX–MIN Ant System. |
| **DP seed** | The colony starts from DP's answer. |
| **Nudging (ACO_R)** | The ants can also move or resize a box by up to 15%, creating boxes no proposer offered. |
| **Other optimisers** | GA (genetic algorithm), PSO (particle swarm), SA (simulated annealing), random search, Ant System. All get the same candidates, the same judge and the same budget (600 evaluations). |
| **Perfect choice (oracle)** | The best possible result if you always picked the right candidate, using the doctor's answer. It's an upper limit, not a real method. |
| **Candidate recall** | Share of prostate slices where at least one candidate gives a good outline (2D Dice ≥ 0.7). |
| **Selection gap / candidate gap** | Selection gap = what we lose by choosing wrong among the candidates. Candidate gap = what we lose because no good candidate exists. |
| **Development / held-out scans** | Development scans: we were allowed to look at them and make decisions. Held-out scans: used **once**, at the end. |
| **Domain shift** | A model trained at one hospital gets worse at another (different scanner, settings, patients). |
| **Bootstrap CI, Wilcoxon, Holm** | Statistics: a 95% range for a difference (if it doesn't include 0, the difference is "certain"); a paired test per scan; a correction for testing many comparisons at once. |
| **Gate** | A decision point whose rule was written **before** seeing the results. |

---

## 3. The data and the rules we followed

### Data

| Dataset | What | How we used it |
| --- | --- | --- |
| **Multi-site prostate MRI** | 6 hospitals: RUNMC, BMC, BIDMC, HK, I2CVB, UCL (116 scans) | **Train only on RUNMC (30 scans).** The other 5 hospitals are "new hospitals". |
| ↳ Development scans | 12 scans: BMC 12/14/21/28, BIDMC 05/06/09/12, HK 42/43/46/49 | Decisions and tuning allowed |
| ↳ Held-out scans | 74 scans: BMC 26, I2CVB 19, UCL 13, HK 8, BIDMC 8 | Final test, once |
| **Prostate158** | 158 exams from a German hospital | **Never seen by MedSAM.** Final test, once. The "clean" test. |
| **AMOS / WORD** | Abdominal CT, several organs | Side experiments on touching organs (future work) |

**Why Prostate158 matters:** our leakage check (A1) found that MedSAM had already seen the 6 public prostate hospitals during its training. Prostate158 answers the reviewer question "did MedSAM just remember the scans?". MedSAM2's training list isn't public, so Prostate158 is also the fair comparison with MedSAM2.

### Rules (kept throughout)

- Decisions use only RUNMC and the 12 development scans.
- The held-out scans and Prostate158 are used **once**.
- Every decision rule (gate) is **written before** the run.
- Every search method gets **the same candidates, the same judge and the same budget** (600 evaluations); 3 random seeds (1 for random search and PSO, decided in advance).
- Every step is logged with a date (`docs/V11_LOG.md`).

---

## 4. How the method works

```
              MRI scan (a stack of slices)
                         │
        ┌────────────────┼──────────────────┐
        ▼                ▼                  ▼
   nnU-Net (5 folds)   old U-Net         MedSAM2
   = main proposer     (Phase 2)      (started from nnU-Net's box
        │                │              on the middle slice)
        └──────┬─────────┴──────────────────┘
               ▼
   CANDIDATES on every slice (about 10–30 per slice)
   boxes from nnU-Net average + each fold, at several thresholds,
   enlarged boxes, old U-Net boxes, MedSAM2's outline and box,
   boxes copied from neighbouring slices, and "no organ here"
               │
               ▼
   MedSAM (frozen) draws an outline for every candidate box
               │
               ▼
   JUDGE (no doctor's answer needed)
   = MedSAM confidence + smoothness between slices + agreement with nnU-Net
               │
               ▼
   SEARCH: choose one candidate per slice for the whole scan
   • DP (exact for the local parts of the judge)
   • OURS: ant colony (MMAS), starts from DP's answer,
     20 ants × 30 rounds, nudges boxes ±15% after round 10
               │
               ▼
   Final 3D outline
```

**Important details:**
- **nnU-Net is the main proposer.** It decides the search window (which slices to search), gives most boxes, gives the confidence for "no organ here", is the reference for "agreement", and starts MedSAM2.
- **The old U-Net and MedSAM2 add extra options only.** They don't change the judge.
- **The judge has three parts**, which is the key to everything later:
  - **Confidence:** MedSAM's stability score for each outline;
  - **Smoothness:** neighbouring outlines should overlap;
  - **Agreement:** the outline should overlap nnU-Net's map.

---

## 5. The timeline: every stage, what we did, what we found

### Stage overview

| Stage | When | Main question | Main answer |
| --- | --- | --- | --- |
| Phase 1 (week 7) | Oct–Nov | Does MedSAM + boxes + ants work at all? | Yes. The colony matches the exact DP; the boxes are the bottleneck. |
| Phase 2 (Steps 1–7) | Nov | Is the full method (nudging, DP seed) better than everything? | Yes, best of 11 methods (0.751), **but by tiny margins** (+0.013 over MedSAM). |
| AMOS Steps 1–2 | 1 Dec | Do competing colonies help on several organs? | No difference on easy organs (they never touch). |
| v1.1 groundwork (A1, A2, B1–B4) | 1–4 Dec | Strong baselines, clean test set, room for improvement? | Big room (Gate 1 passed); nnU-Net weak at new hospitals; MedSAM2 needs a good box. |
| v1.1 method (C1, C2, C6, C7) | 3–5 Dec | Better candidates and a better judge? | Candidates: big success. Judge: every attempt failed to transfer. |
| E1 final test | 4–5 Dec | Does it hold on 232 unseen scans? | Yes for the framework (Gate 3 passed); the colony loses to DP on Prostate158. |
| Ahmed's surrogate Dice (v1.2, v1.3) | 2–5 Dec | Can a score that estimates Dice directly fix the judge? | Not yet (NO-GO twice), but the formula is proven right. |

### Phase 1, week 7: proof of concept (12 scans)

| Method | 3D Dice |
| --- | --- |
| Perfect boxes (upper limit) | 0.888 |
| Perfect choice among the U-Net's boxes | 0.650 |
| DP | 0.603 |
| **Ant colony (MMAS)** | **0.602** |
| Proposer (U-Net) alone | 0.599 |
| MedSAM best box | 0.595 |
| Random search | 0.587 |
| Greedy propagation (copy the box to the next slice) | 0.520 |

**Findings:**
- The colony reached 99.2% of the best possible judge score, vs 94.6% for random search with the same budget (significant).
- Colony = DP, as expected: with only local terms, DP is already exact.
- **The boxes were the bottleneck:** perfect boxes 0.888, but the best choice among the offered boxes was only 0.650. A good box existed on only 53% of slices.
- MedSAM can't say "nothing here": it confidently outlines anything inside a box.
- The judge already preferred wrong answers near the top (the perfect path scored *lower* than DP's).

### Phase 2: the full method (74 held-out scans)

What was added: a better U-Net (common pixel size, augmentation), U-Net clean-up (largest 3D blob), nudging (ACO_R), the DP seed, doctor corrections and flags.

| Method (74 held-out scans) | 3D Dice |
| --- | --- |
| Perfect boxes | 0.876 |
| Perfect choice | 0.828 |
| **Ours (MMAS + DP seed + nudging)** | **0.751** |
| MMAS without nudging | 0.747 |
| Simulated annealing | 0.746 |
| DP | 0.744 |
| GA | 0.742 |
| MedSAM best box | 0.738 |
| U-Net only (cleaned) | 0.738 |
| Random search | 0.719 |
| PSO | 0.711 |
| Greedy propagation | 0.423 |

**Findings:**
- Ours was **significantly better than every method**, but by **tiny margins** (+0.007 over DP, +0.013 over MedSAM best box). Too small for a strong paper.
- **The DP seed (+0.005) and the nudging (+0.003) each helped significantly.**
- **The main error is the ends of the gland:** slices just past the gland look like prostate to every signal; 9 of the 10 worst scans fail there. The perfect answer scored *lower* than DP's answer on **74 of 74** scans.
- **Doctor corrections:** 5 corrections raise ours from 0.751 to 0.796, but DP gains exactly as much, so there's no special colony advantage.
- **Flags** (which slices to show a doctor): pheromone flags beat random (0.29 vs 0.16) but not "least confident" (0.34).
- **BIDMC is the hardest hospital** (0.562): an endorectal probe confuses the proposer.

### AMOS Steps 1–2: several organs, abdominal CT (10 development scans)

- Liver, spleen and right kidney: ours 0.916, MedSAM best box 0.912, perfect boxes 0.945.
- Competing colonies (one colony per organ, fighting over the same pixels) gave the same result as independent colonies, because **these organs never touch** (overlap 0.03%).

### v1.1 groundwork (1–4 December)

**Why v1.1 existed:** Phase 2 worked, but the gain was too small for a paper. v1.1 attacked each cause: a stronger proposer, more candidates, a better judge, the baselines reviewers expect (nnU-Net, MedSAM2), and a clean test set.

| Task | What we did | What we found | Decision |
| --- | --- | --- | --- |
| **A1** Leakage check | Read MedSAM's and MedSAM2's training lists | All our prostate and AMOS data is in MedSAM's training; MedSAM2's list isn't public | Add clean test sets (Prostate158) |
| **A2** Literature | Searched for earlier work | No earlier work uses ants / swarm search over SAM / MedSAM prompts across a 3D scan | The idea is new (a final Scholar check is still to do) |
| **B2** Touching organs | MedSAM with true boxes on WORD / AMOS | Pancreas and duodenum overlap **17.5%** | Competing colonies are justified → journal version |
| **B1** nnU-Net, 5 folds | Trained on RUNMC, 100 epochs | **0.916 at home**, only **0.600 at new hospitals** (HK 0.798, BMC 0.655, BIDMC 0.346); missed the prostate completely on 2 BIDMC scans | The stronger network at home generalises worse than the old U-Net (0.657) |
| **B3** MedSAM2 | One box on the middle slice, tracked | Perfect box 0.836; **fair box (from nnU-Net) 0.666**; draws 7–8 slices past the gland | MedSAM2 is the bar to beat |
| **Gate 1** | Rules written before | Gap to the ceiling 0.287 (0.600 vs 0.887) | **Passed** → method paper |
| **B4** Prostate158 | Downloaded, converted, orientation checked, all helpers pre-run | 158 exams ready, 14.4 GB; no score looked at | Clean test ready |

### v1.1 method (3–5 December)

| Task | What we tried | Result | Decision |
| --- | --- | --- | --- |
| **C2** More candidates | Boxes from nnU-Net average + each fold, several thresholds, enlarged boxes, wider window | Perfect choice 0.771 (BIDMC 0.57 → 0.67). "Location" boxes fooled the judge | Keep map boxes, drop location boxes |
| **C1** Learned judge | Two small models trained on RUNMC: "how good is this outline?" and "is the prostate on this slice?" | At RUNMC 0.761 → **0.892**; at new hospitals **worse** (0.627 vs 0.683) | Not used |
| **C1 v2** Learned judge, hospital-robust | Features compared within each scan, training on deliberately weakened maps | Ranks outlines better than MedSAM (0.81 vs 0.67), but 3D result not better (0.671 vs 0.683) | Keep the old judge |
| **C2+ / C6** Richer candidates + full comparison | C2 + old U-Net boxes + MedSAM2 outlines + neighbour boxes | **Perfect choice jumped to 0.885** (almost the 0.887 ceiling). **Ours 0.741 = best of all 12 methods** on the development scans | **Gate 2 passed** → frozen for E1 |
| **C7** New judge versions | 36 versions: higher "no organ" mark, shape term on, agreement with all helpers ("consensus") | Best version +0.024 on the 12 scans, but **−0.010** when tested on a hospital not used to choose it | Old judge kept |

**C6 on the 12 development scans** (the result that sent us to the final test):

| Method | Dice |
| --- | --- |
| Perfect choice (C2+) | 0.885 |
| **Ours** | **0.741** |
| Colony without nudging | 0.740 |
| Ant System | 0.730 |
| DP | 0.729 |
| GA | 0.699 |
| Best box | 0.698 |
| Simulated annealing | 0.694 |
| MedSAM2 (fair) | 0.666 |
| PSO | 0.644 |
| Random search | 0.638 |
| nnU-Net alone | 0.600 |
| MedSAM + nnU-Net box per slice | 0.542 |

---

## 6. The final test (E1): the official results

Run once, in 4 Kaggle parts (74 held-out + 3 × ~53 Prostate158), about 16 GPU hours in total. Every scan was present exactly once, with zero errors. The reproducibility check matched C6 exactly in every part.

### Gate 3: passed on both test sets ✅

Rule (written before): ours − (MedSAM + nnU-Net box per slice) ≥ 0.03, with the 95% CI above 0, on each test set.

| Test set | Ours | MedSAM + nnU-Net box | Gain (95% CI) |
| --- | --- | --- | --- |
| Held-out (74) | 0.713 | 0.555 | **+0.158** (+0.116 to +0.204) |
| Prostate158 (158) | 0.759 | 0.548 | **+0.212** (+0.190 to +0.235) |

### Main table (mean 3D Dice)

| Method | Held-out (74) | Prostate158 (158) |
| --- | --- | --- |
| *Perfect choice C2+ (upper limit)* | *0.903* | *0.912* |
| *Perfect choice C2 (upper limit)* | *0.794* | *0.793* |
| DP | 0.700 | **0.784** |
| Best single box | 0.694 | 0.775 |
| Colony without nudging | 0.700 | 0.774 |
| **Ours (MMAS + DP seed + nudging)** | **0.713** | **0.759** |
| Ant System | 0.706 | 0.753 |
| GA | 0.692 | 0.740 |
| Simulated annealing | 0.703 | 0.727 |
| MedSAM2 alone (fair) | **0.719** | 0.725 |
| PSO | 0.642 | 0.662 |
| Random search | 0.636 | 0.661 |
| nnU-Net alone | 0.618 | 0.607 |
| MedSAM + nnU-Net box per slice | 0.555 | 0.548 |

### Ours vs each method (✅ = certain after Holm correction)

| Ours minus… | Held-out | Prostate158 |
| --- | --- | --- |
| MedSAM + nnU-Net box | **+0.158** ✅ | **+0.212** ✅ (better on 154 of 158) |
| nnU-Net alone | **+0.095** ✅ | **+0.152** ✅ |
| MedSAM2 | −0.006 (tie) | +0.035 (tie; but failures < 0.5: ours 9, MedSAM2 19) |
| DP | +0.013 (tie) | **−0.024** ✅ (DP better) |
| Colony without nudging | **+0.013** ✅ | **−0.015** ✅ (no-nudging better) |
| GA / SA | tie | **+0.020 / +0.032** ✅ |
| PSO / random | **+0.071 / +0.078** ✅ | **+0.098 / +0.099** ✅ |

### Ablations (what each part of ours is worth, Prostate158; all certain)

| Our method… | Dice | Effect of the part |
| --- | --- | --- |
| full | 0.759 | — |
| without the DP seed | 0.743 | DP seed worth **+0.017** |
| with the C2 candidates only (no old U-Net, MedSAM2, neighbours) | 0.699 | richer candidates worth **+0.061** |
| with the learned judge (C1 v2) | 0.682 | learned judge **costs 0.078** |

### Per hospital (held-out, mean Dice)

| Method | BIDMC | BMC | HK | I2CVB | UCL |
| --- | --- | --- | --- | --- | --- |
| **Ours** | **0.490** | 0.761 | 0.827 | 0.649 | 0.779 |
| DP | 0.451 | **0.765** | **0.855** | 0.642 | 0.714 |
| MedSAM2 | 0.422 | 0.760 | 0.773 | **0.663** | **0.868** |
| nnU-Net | 0.312 | 0.690 | 0.503 | 0.569 | 0.805 |
| MedSAM + box | 0.280 | 0.626 | 0.433 | 0.501 | 0.735 |

**On the hardest hospital (BIDMC, with the probe), ours is the best of all methods.**

### Where in the gland (Prostate158)

| Method | First third | Middle third | Last third |
| --- | --- | --- | --- |
| Ours | 0.776 | 0.828 | **0.659** |
| DP | 0.814 | 0.859 | 0.730 |
| MedSAM2 | 0.668 | 0.792 | 0.750 |
| Perfect choice | 0.905 | 0.936 | 0.858 |

The **last third of the gland is the weakest part** for every label-free method.

### The gaps (where accuracy is lost)

| | Held-out | Prostate158 |
| --- | --- | --- |
| Candidate recall (a good box exists) | 94.0% | 93.1% |
| Perfect choice C2+ | 0.903 | 0.912 |
| Ours | 0.713 | 0.759 |
| **Selection gap** (we chose wrong) | **0.190** | **0.152** |
| Candidate gap (no good box) | 0.097 | 0.088 |

**Choosing loses about twice as much as missing candidates.** The judge is the main limit.

### The judge as a failure detector

Over the scans, our judge score correlates with real Dice (Spearman 0.55 held-out, 0.62 Prostate158), and it spots failed scans (Dice < 0.5) with **AUC 0.83 / 0.86**. **So the judge is good at saying "this scan probably failed", even though it's bad as a target to push hard.**

### The key finding: the judge is over-optimised

On Prostate158, sort the 7 strong optimisers by judge score, then by real Dice. **The two orders are exactly reversed:**

| Optimiser | Judge score | Rank by judge | Real Dice | Rank by Dice |
| --- | --- | --- | --- | --- |
| Simulated annealing | 2.251 | 1 | 0.727 | 7 |
| GA | 2.242 | 2 | 0.740 | 6 |
| Ant System | 2.239 | 3 | 0.753 | 5 |
| Ours | 2.234 | 4 | 0.759 | 4 |
| Colony without nudging | 2.225 | 5 | 0.774 | 3 |
| Best single box | 2.218 | 6 | 0.775 | 2 |
| DP | 2.218 | 7 | 0.784 | 1 |

- On **all 43** Prostate158 exams where DP's outline is clearly better than ours (> 0.02 Dice), the judge gives **ours** the higher score. On held-out: 9 of 9.
- **Meaning:** the judge rewards some wrong choices (mainly extra slices past the gland's ends, where everything "looks like prostate"). The harder a method pushes the score up, the more of those wrong choices it finds. DP pushes least, so DP wins.
- **This explains the whole project history:** Phase 1 and Phase 2 already showed that the perfect answer scores *below* DP's answer. E1 shows the consequence on 232 scans.

### Why Phase 2 had a higher number on the same 74 scans (0.751 vs 0.713)

This must be stated honestly in the paper.

| Held-out hospital | Phase 2 ours (old U-Net proposer) | v1.1 ours (nnU-Net proposer) | Phase 2 U-Net alone | v1.1 nnU-Net alone |
| --- | --- | --- | --- | --- |
| HK | 0.831 | 0.827 | 0.811 | 0.503 |
| UCL | 0.815 | 0.779 | 0.818 | 0.805 |
| BMC | 0.762 | 0.761 | 0.756 | 0.690 |
| I2CVB | 0.739 | 0.649 | 0.733 | 0.569 |
| BIDMC | 0.562 | 0.490 | 0.491 | 0.312 |
| **All 74** | **0.751** | **0.713** | **0.738** | **0.618** |

**Why:** the Phase 2 U-Net was trained with every slice resized to a common pixel size and with strong augmentation. It generalised **better** to new hospitals than nnU-Net (0.738 vs 0.618). In v1.1, nnU-Net is the main proposer: it sets the search window, the "no organ" confidence and the agreement term. So its weakness at new hospitals pulls the whole result down, even though the colony rescues a lot (0.618 → 0.713).

Note what this comparison does **not** show: v1.1's gains **over MedSAM** are much larger than Phase 2's (+0.158 vs +0.013), because the v1.1 baseline uses the weaker nnU-Net boxes. When writing, compare methods **within** the same setup, and mention this difference.

---

## 7. Ahmed's work: the surrogate 3D Dice score (v1.2 and v1.3)

*Credit: Ahmed Mohsen Abdelsattar. Files in `prostate/v1.1/Ahmed_notebooks/`. Ahmed's experiments use the **Phase 2 setup** (the single old U-Net as proposer), not the v1.1 nnU-Net setup.*

### 7.1 The idea (very good)

Ahmed saw the same problem we did: the old judge **averages per-slice values**, so a confident fake slice past the gland's end *raises* the score.

His solution: **make the score an estimate of the real 3D Dice itself:**

> F = 2 · Σ (predicted precision of slice t × area of outline t) / ( Σ area of outlines + predicted true organ area )

- **Predicted precision** = how much of the outline is really prostate (from a small learned model).
- **Why it's clever:** in a Dice formula, adding a slice raises the score only if its precision is above half the current Dice. A truly empty slice (precision ≈ 0) would **lower** the score, automatically.
- He also added an exact solver for this kind of ratio (**Dinkelbach + DP**).

### 7.2 Version 1.2: NO-GO

| Check (18 training scans, out of fold) | Old judge | v1.2 | Needed |
| --- | --- | --- | --- |
| Colony's Dice | 0.760 | **0.724** | new > old ❌ |
| Score vs real Dice (Spearman, random paths) | 0.790 | 0.765 | new > old ❌ |

**Why it failed:**
1. **The precision model barely worked:** Spearman 0.20 with the true precision, error 0.35 on a 0–1 scale, AUC 0.64 for spotting empty slices. The whole formula rests on this number.
2. **Most features came from the U-Net**, so where the U-Net is wrong, the precision model is wrong too.
3. **"Winner's curse":** the colony picked exactly the outlines whose precision the model over-estimated; nudges made it worse (each nudge creates a new outline the model had barely seen).
4. **No smoothness term**, so slices were chosen almost independently.
5. The end-slice error it was designed for **wasn't fixed** (false slices 4.8 → 4.7).

### 7.3 Version 1.3: NO-GO again, but with the most valuable result

What changed: "anchor" slices to describe what the prostate looks like in each scan, 15 new image / embedding / geometry features, MedSAM's 3 alternative outlines, two models (on prostate? how precise?), **cautious bagged predictions** (mean − spread), and 28 training scans.

| Method (28 training scans, out of fold) | Dice |
| --- | --- |
| **Old judge (v1.0)** | **0.759** |
| MedSAM best box | 0.739 |
| Dinkelbach (new score) | 0.718 |
| v1.3 | 0.717 |

The go rule needed +0.10 AUC over MedSAM's own confidence; it got **+0.011**. NO-GO.

**Where it fails (very important):**

| Scans | Old judge | v1.3 |
| --- | --- | --- |
| 22 scans outside BIDMC | 0.817 | **0.818** (a tie) |
| 6 BIDMC scans (where the U-Net fails) | 0.548 | **0.345** (collapse) |

The new score still depends on the U-Net in three places (the anchors are picked by U-Net mass, the area model uses only U-Net features, and the strongest features are U-Net features). **So it's harmless where the U-Net works and harmful exactly where the U-Net fails**, which is where a label-free score is needed most.

### 7.4 Ahmed's most important result: the formula check

Ahmed ran the formula with the **true** precision (using labels, so it's an upper-limit experiment):

| With the true precision of every outline (28 scans) | Dice |
| --- | --- |
| **Ant colony with nudging** | **0.851** |
| Dinkelbach (exact method, no nudging) | 0.834 |
| Perfect choice per slice | 0.831 |
| *(old judge, for comparison)* | *0.759* |

**This is the strongest evidence in the whole project that the ant colony is valuable.** With a score that measures the right thing, the colony beats the exact method (+0.017) **and** even the per-slice perfect choice, because nudging creates better outlines than any existing box. **The colony isn't the problem; the judge is.**

### 7.5 Is Ahmed's work good or bad?

| | Verdict |
| --- | --- |
| The diagnosis (the old judge rewards fake slices) | ✅ **Correct**, and it matches our own findings |
| The formula (estimate 3D Dice directly) | ✅ **Right**: proven by the formula check |
| Dinkelbach + DP | ✅ A clever exact solver; best variant in v1.2's quick test |
| The cautious bagged predictions (v1.3) | ✅ Fixed the winner's curse: nudging no longer hurts |
| The evaluation design | ✅ Careful: go/no-go rules written before, out-of-fold checks, per-feature AUCs |
| The precision model (the key ingredient) | ❌ **Not good enough**: no better than MedSAM's own confidence |
| Dependence on the U-Net | ❌ Fails exactly where the proposer fails |
| Can we use his judge in our final method? | ❌ **No**: NO-GO twice, and E1 is already frozen with the old judge |
| Can we use his work in the paper? | ✅ **Yes**: the formula check is the key evidence for the NIC story (section 9), and v1.2 / v1.3 are a careful negative result. Report it with his name |

**One correction to Ahmed's text (`FITNESS_V2.md`):** it says "the colony is the best optimiser of its score". In E1, SA and GA reach *higher* judge scores than the colony (section 6). The correct claim is that **pushing the score harder lowers the Dice**, which supports Ahmed's diagnosis even more strongly.

---

## 8. Everything that did not work, and why

| Attempt | Who | What it tried | Result | Why it failed |
| --- | --- | --- | --- | --- |
| Phase 2 score fixes (Step 4) | Omar | 10 versions of the judge | None raised Dice | Slices past the gland's ends look like prostate to every signal |
| C1 learned judge | Omar | Learn outline quality at RUNMC | RUNMC 0.892, new hospitals worse (0.627 vs 0.683) | Learned nnU-Net's confidence, which drops at new hospitals |
| C1 v2 | Omar | Within-scan features, weakened training maps | Better outline ranking (0.81) but 3D not better (0.671 vs 0.683) | Lost on the scans where nnU-Net fails |
| C6 mixed judge | Omar | Learned quality + old "no organ" rule | Worse than the old judge | Same transfer problem |
| C7 (36 versions) | Omar | Higher "no organ" mark, shape term, consensus of all helpers | +0.024 on the 12 scans, **−0.010** on a left-out hospital | The best setting depends on the hospital |
| Surrogate Dice v1.2 | Ahmed | Estimate 3D Dice directly | 0.724 vs 0.760 | Precision model too weak; winner's curse |
| Surrogate Dice v1.3 | Ahmed | Better features, cautious predictions | 0.717 vs 0.759 | Still no better than MedSAM's confidence; collapses at BIDMC |
| Competing colonies (AMOS) | Omar | One colony per organ | Same as independent | Easy organs never touch |
| nnU-Net as proposer | Omar | Stronger standard proposer | Worse at new hospitals than the old U-Net | Overfits to its home hospital |
| Doctor corrections spread by the colony | Omar | Corrections + colony | Helps, but DP gains the same | The colony doesn't spread a fix further |

**Common lesson:** **predicting segmentation quality without labels, at a new hospital, is the hard open problem.** Six attempts in v1.1 (C1, C1 v2, the C6 mixed judge, C7, v1.2, v1.3), from two people, plus Phase 2's ten hand-made fixes, all reached the same wall. That's itself a strong, reportable finding.

---

## 9. The main findings of the whole project

1. **The framework works under domain shift.** On 232 unseen scans, choosing MedSAM boxes with a label-free search beats MedSAM with the proposer's box (+0.16 / +0.21) and nnU-Net (+0.10 / +0.15), by large, certain margins. On Prostate158 it's better on 154 of 158 exams.
2. **As good as MedSAM2, with half the failures** on the clean test (9 vs 19 exams below 0.5), with no 3D training. The two fail on different scans.
3. **Rich candidates are the biggest single improvement:** the right outline exists on 93–94% of slices; richer candidates add +0.061.
4. **The judge is the bottleneck:** choosing loses 0.15–0.19 Dice, twice as much as missing candidates.
5. **The judge is over-optimised:** pushing it harder lowers the real Dice. The ranking by judge score is the exact reverse of the ranking by Dice. **So DP beats the ant colony on Prostate158.**
6. **With a correct score, the colony wins** (Ahmed's check: colony 0.851 > exact method 0.834 > perfect choice 0.831).
7. **Among the nature-inspired methods, the colony family is best:** it beats GA, SA, PSO and random search on Prostate158. Starting from DP helps (+0.017).
8. **Label-free quality prediction does not transfer across hospitals:** six attempts failed in the same way.
9. **The judge is a good failure flag** (AUC 0.83–0.86), even though it's a bad target.
10. **Stronger at home ≠ better away:** nnU-Net (0.916 at home) generalised worse than a simple, well-augmented U-Net.
11. **The ends of the gland are the main error** for every label-free method, from Phase 1 to E1.

---

## 10. The research questions: final answers

| # | Question | Answer | Verdict |
| --- | --- | --- | --- |
| RQ1 | Are we more accurate than the strong alternatives? | Yes vs MedSAM + box and nnU-Net on both test sets; tie with MedSAM2, with fewer failures | ✅ Yes |
| RQ2 | What does the colony add that DP can't? | Beats every other nature-inspired optimiser, but not DP (tie on held-out, DP better on Prostate158), because of the judge. With a correct score, it beats the exact method | ⚠️ Partly, explained |
| RQ3 | Do competing colonies help touching organs? | The problem is real (17.5% overlap), but the full test wasn't run | ❌ Future work |
| RQ4 | Do corrections spread better through the colony? | Corrections help a lot (0.751 → 0.796), but DP gains the same | ✅ Answered: no special advantage |
| RQ5 | Can a label-free score recognise a good result? | Yes as a failure flag (AUC 0.83–0.86); no as an optimisation target; six attempts to improve it didn't transfer | ⚠️ Partly, clear two-sided answer |
| RQ6 | Where is the limit of label-free search? | Choosing, not candidates (selection gap ≈ 2× candidate gap) | ✅ Yes |

---

## 11. Weak points and how to write about them

| Weak point | How to write it |
| --- | --- |
| **The colony loses to DP on Prostate158** | Never claim "ACO is the best method overall". Show both solvers in the framework, then the over-optimisation analysis as the explanation, then Ahmed's formula check |
| **Only tied with MedSAM2** | "Competitive without 3D training, with half the failures on the clean test" |
| **Nudging helps on held-out (+0.013) but hurts on Prostate158 (−0.015)** | Report both; it fits over-optimisation (more search → more overfitting of the judge) |
| **The judge couldn't be fixed** | A negative result with a clear cause; six attempts, two people |
| **v1.1 below Phase 2 on the same 74 scans** | State it, with the proposer explanation (section 6) |
| **One organ, one modality** | Limitation; the abdomen (CT, touching organs) is future work |
| **Many decisions on 12 development scans** | Protected by pre-written rules and a final test on 232 scans used once |
| **Random search and PSO: 1 seed instead of 3** | Fixed before running; stated |
| **MedSAM saw the public prostate data** | That's why Prostate158 exists; results hold there |

---

## 12. Drafts ready for the paper

*Drafts to edit, not final text. Numbers are the official E1 numbers.*

### Possible titles

- *Swarm Search over Box Prompts for Label-Free 3D Segmentation with MedSAM: Gains under Domain Shift and the Limits of Proxy Fitness* (NIC story, recommended for the course)
- *Label-Free Prompt Search Makes MedSAM Work at Unseen Hospitals* (medical-imaging story)

### Draft abstract

> Foundation models such as MedSAM segment medical images accurately when given a bounding-box prompt, but in automatic pipelines the prompts come from a task-specific proposer that degrades at unseen hospitals. We cast prompt selection for a 3D scan as a combinatorial search: candidate boxes from several helper models are decoded by frozen MedSAM, and a search method chooses one candidate per slice under a label-free fitness combining MedSAM confidence, inter-slice smoothness and agreement with the proposer. We compare a MAX–MIN ant colony with dynamic-programming seeding and continuous box refinement (ACO_R) against exact dynamic programming and five other optimisers under an equal budget. Trained on one hospital and tested once on 74 scans from five unseen hospitals and on 158 exams of the external Prostate158 dataset, the framework improves 3D Dice over MedSAM with proposer boxes by 0.158 and 0.212, and over nnU-Net by 0.095 and 0.152, and matches MedSAM2 with half as many failures. However, the ant colony does not outperform dynamic programming on the external set. We show that the label-free fitness is over-optimised: across optimisers, a higher fitness gives a lower Dice, with the two rankings exactly reversed. With a fitness based on true precision, the colony outperforms the exact solver (0.851 vs 0.834), indicating that the fitness, not the search, limits swarm-based prompt selection.

### Draft contributions

1. A training-free, label-free framework that selects MedSAM box prompts across a 3D scan by combinatorial search over candidates from several helper models.
2. A controlled comparison of eight optimisers (three ant-colony variants, GA, PSO, SA, random search, DP) with the same candidates, fitness and budget on 232 unseen scans.
3. Evidence of fitness over-optimisation in label-free segmentation search, and an upper-limit experiment showing that the colony outperforms the exact solver with a correct fitness.
4. An analysis of the remaining error: selection, not candidates, is the bottleneck, concentrated at the gland's ends; the label-free fitness is nevertheless a reliable failure flag.

### Draft results paragraph

> Gate 3 was met on both test sets: ours improved 3D Dice over MedSAM with nnU-Net boxes by 0.158 (95% CI 0.116–0.204) on the held-out scans and by 0.212 (0.190–0.235) on Prostate158, and over nnU-Net by 0.095 and 0.152 (Holm p < 0.01). Against MedSAM2, differences were not significant on either set (−0.006 and +0.035), but ours failed on fewer Prostate158 exams (9 vs 19 below Dice 0.5). Among optimisers, the ant colony outperformed GA, simulated annealing, PSO and random search on Prostate158, but dynamic programming was better (0.784 vs 0.759, Holm p = 0.005); on the held-out scans the two were tied (+0.013, n.s.).

### Draft discussion paragraph (over-optimisation)

> Why does a stronger optimiser give worse segmentations? On Prostate158, ranking the seven strongest optimisers by their mean fitness gives exactly the reverse of their ranking by Dice, and on all 43 exams where dynamic programming was clearly more accurate, the colony's solution had the higher fitness. The label-free fitness rewards confident, smooth outlines on slices just beyond the gland's ends, where every available signal resembles prostate. Stronger search finds more of these rewarded but wrong choices. This is a form of proxy over-optimisation: the fitness is informative on average (AUC 0.83–0.86 for detecting failed scans) but misleading at its maximum. With a fitness based on true outline precision, the same colony outperformed both the exact solver and the per-slice oracle (0.851 vs 0.834 and 0.831), so the limitation lies in the fitness, not in the search.

### Draft limitations paragraph

> The study covers one organ and one modality. Six attempts to learn or tune a better label-free fitness (by two team members) did not transfer to hospitals not used for tuning. Using nnU-Net as the main proposer lowered the held-out result compared with our earlier pipeline built on a smaller, more strongly augmented U-Net (0.713 vs 0.751). MedSAM was trained on the public prostate sources, which we address with the external Prostate158 test. Competing colonies for touching organs, motivated by a 17.5% pancreas–duodenum overlap, are left for future work.

### Figures to make

1. Pipeline diagram (section 4).
2. Bar chart of all methods on both test sets (made by the analysis notebook).
3. **Judge score vs real Dice for the 7 optimisers** (the reversed ranking): the key figure.
4. Example scans: ours vs DP vs MedSAM2 vs nnU-Net (outlines saved by E1).
5. Per-hospital chart.
6. Ahmed's formula check (colony vs Dinkelbach vs oracle with the true precision).

### Who did what (for the paper's contribution statement; please check with the team)

| Work | Who |
| --- | --- |
| Phase 1, Phase 2, AMOS steps, v1.1 (B1–B4, C1–C7), E1 and analysis | committed to the repository by Omar Hazem Ahmed; the team should confirm who contributed to each part |
| Surrogate 3D Dice score v1.2 and v1.3, Dinkelbach + DP, the formula check | Ahmed Mohsen Abdelsattar |
| Other contributions | *to be filled in by the team* |

---

## 13. Where everything is (files)

| What | Where |
| --- | --- |
| Dated log of every step (entries 1–47) | `docs/V11_LOG.md` |
| Paper assessment (RQs, weak points, structure) | `docs/PAPER_ASSESSMENT.md` |
| Phase 1 results explained | `docs/PheroSAM3D_week7_results_explained.md` |
| Phase 2 findings | `docs/PheroSAM-3D — Phase 2 findings (Steps 1–7).md` |
| v1.1 up to C6 | `docs/PROGRESS_REPORT_V11.md` |
| Gate 1 decision | `docs/GATE1_DECISION.md` |
| C1 / C2 explained | `docs/C1_C2_EXPLAINED.md` |
| Literature and leakage | `docs/LITERATURE.md` |
| Work plan and status | `docs/WORK_PLAN.md` |
| v1.1 notebooks | `prostate/v1.1/notebooks/` |
| v1.1 finished runs | `prostate/v1.1/results/`. Main ones: `v11_e1_part1–4_results.ipynb`, `v11_e1_analysis_results.ipynb`, `v11_c6_results.ipynb`, `v11_c7_dev_results.ipynb` |
| Phase 2 notebooks and runs | `prostate/phase2/` |
| AMOS / touching organs | `amos/` |
| Ahmed's notebooks, results and the two reviews | `prostate/v1.1/Ahmed_notebooks/` (`FITNESS_V2.md`, `FITNESS_V2_failure_report.md`, `FITNESS_V3_v13_report.md`) |
