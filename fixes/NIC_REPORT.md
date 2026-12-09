# Report: all fixes so far, and a plan for a NIC-only paper

*10 December 2026. Sources: `fixes/FIXES_LOG.md` entries F1–F10 and the run notebooks in `new_paper/`. All results are on the 12 development scans only and are **exploratory** (the score gate never passed). Nothing here has been tested on held-out data.*

---

## 1. The short answer

1. **Six fix notebooks have run.** They show that the **new label-free score works**:
   - it beats MedSAM2 by about +0.10 Dice and nnU-Net by about +0.17;
   - with the true precision, the same pipeline would reach **0.914**.
2. **The weak point is the precision model p̂**, not the search (fx4 diagnostic).
3. **Every "ant colony" result so far was mixed with DP or DV**: as a seed, a start or the inner solver.
   - So **we have no evidence yet about nature-inspired algorithms on their own.**
   - The only pure-NIC comparison (fx5, MedSAM2 prompts) was a tie between all methods, on a search space that was too small.
4. **For a NIC-only paper, the next experiment must be a fair, pure NIC comparison:**
   - every algorithm starts from zero, with no DP/DV anywhere;
   - same fitness, same budget, same tuning effort, 5 seeds.
   - This is N1 in section 5. It has not been run.
5. **fx6 passed its rule.** nnU-Net with heavy augmentation gets 0.674 vs 0.595. Use it as the proposer in the NIC paper. It does not fix BIDMC.

---

## 2. Every fix notebook: what it asked, what it found

| # | Question | Result | Verdict | Good | Bad |
|---|---|---|---|---|---|
| **fx1** | Does the new score fix over-optimisation? Does the ACO-DP hybrid beat EE-DV and MedSAM2? | DV new 0.785, hybrid 0.782, DP old 0.730, MedSAM2 fair 0.666 | Score gate failed (check 1: 6/12); final gate failed | New score +0.055 over the old judge; precision AUC 0.841 vs 0.720; ACO beat GA/SA/PSO/random by +0.06 to +0.13 on 12/12 | The ACO had a DV seed and GA/SA/PSO did not, so that comparison was unfair; the hybrid tied DV |
| **fx2** | Was nnU-Net under-trained at 100 epochs? | Plateau in every fold (gain ≤ 0.0013) | Rule passed | Justifies the 100-epoch proposer | – |
| **fx3** | With the true precision, does the colony beat Dinkelbach? | 0.892 vs 0.891 | Formal pass, a real tie | With a correct score the candidates reach 0.89 | Colony gain only +0.001 |
| **fx4** | Improved main experiment: C3, fair starts, beam search, LOHO settings, diagnostic | DV 0.786, beam 0.799, hybrid 0.774, MedSAM2 fair 0.666; true precision → 0.914 | Score gate (check 1: 5/12), primary and secondary gates all failed | **The diagnostic: p̂ is the only problem.** C3 limit 0.915. HD95 11.5 vs 18.5 mm | LOHO tuning hurt BIDMC; over-optimisation on BIDMC Case09; equal tuning had no signal |
| **fx5** | Do NIC algorithms choose better MedSAM2 prompts than the fair prompt and than random search? | Colony 0.759, (1+1)-EA 0.758, greedy 0.757, random 0.757, MedSAM2 fair 0.666 | Rule 1 passed, Rule 2 failed | Pure NIC, no DP; beats MedSAM2 by +0.093 | All NIC methods tie: the space (≤ 10 prompts, sets of 1–3) is too small |
| **fx2b** | How large is nnU-Net's domain gap? | RUNMC 0.916 → new hospitals 0.595 | No rule | Supports "domain shift, not under-training" | BIDMC 0.346; Case12's window has none of the prostate |
| **fx6** | Does a stronger nnU-Net help? (2d + DA5 augmentation) | 0.674 vs B1 0.595 (BMC 0.816, HK 0.839, BIDMC 0.367) | **Rule passed** (≥ 0.645) | Better proposer for BMC and HK | BIDMC Case09/12 still fail; more false slices at BMC |

---

## 3. fx6 review (the newest run)

- **Run:** variant `2d_DA5` (nnU-Net 2.8.1, heavy augmentation, 100 epochs, fold "all" on 30 RUNMC scans). Training took 5.71 h. The run is clean: only the 12 development scans were converted and predicted.
- **Rule (F3):** stronger proposer if mean development Dice ≥ B1 single fold + 0.05 = 0.645. **Result 0.674, so it PASSED** (+0.079).

| Scan | fx6 DA5 | B1 single fold | Change |
|---|---|---|---|
| BMC Case14 | 0.788 | 0.522 | **+0.266** |
| BMC Case28 | 0.767 | 0.442 | **+0.325** |
| HK Case43 | 0.852 | 0.640 | **+0.212** |
| BMC Case12 / 21 | 0.881 / 0.827 | 0.808 / 0.810 | +0.07 / +0.02 |
| HK 42 / 46 / 49 | 0.885 / 0.822 / 0.796 | 0.838 / 0.872 / 0.761 | +0.05 / −0.05 / +0.04 |
| BIDMC 05 / 06 | 0.690 / 0.701 | 0.631 / 0.702 | +0.06 / 0.00 |
| **BIDMC Case09** | **0.077** | 0.088 | still fails (18 missed slices) |
| **BIDMC Case12** | **0.001** | 0.024 | still fails (21 missed slices) |

- **Good:** large gains on the BMC and HK scans where B1 was weak. A better proposer gives better windows and boxes, and so better candidates for every optimiser.
- **Bad:**
  - BIDMC is not fixed. Two of its four scans still have almost no prostate in the window.
  - More false slices at BMC (7 on Case21, 6 on Case28).
- **Not run:** `3d_fullres` and `3d_fullres_DA5`. They may help BIDMC (3D context), but that is untested.
- **Recommendation:** use the DA5 model as the proposer in the next pipeline run. This is a new decision, to be logged first. Add a simple fallback window for scans where the proposer finds almost nothing (section 5, N4).

---

## 4. What we know for sure now

1. **The fitness function matters more than the optimiser.** With the true precision, every reasonable optimiser reaches about 0.91. With the learned p̂ they reach about 0.79.
2. **Over-optimisation is real and measurable.** A stronger optimiser can find a higher fitness with a lower Dice. It happened in E1, and in fx4 on BIDMC Case09. This is a NIC-relevant finding (Goodhart's law for fitness surrogates).
3. **The candidates are good enough.** The best reachable Dice is 0.915 with C3.
4. **The proposer limits BIDMC.** No optimiser can choose an outline that is not in the window.
5. **No pure-NIC comparison has been done on the main problem.** fx1's "ACO beats GA/SA/PSO" was unfair (the ACO had a DV seed). In fx4 everyone had the DV start, so everyone tied.

---

## 5. Recommendations for a NIC-only paper (no DP, no DV)

### 5.1 One honest point first

The **simplified** version of our problem (per-slice choice with a sum-type score) can be solved exactly by dynamic programming. A NIC reviewer who knows this will ask about it.

What makes a NIC-only paper honest is to **solve a problem DP cannot solve exactly**. Our full problem is such a problem:
- discrete choices (one outline per slice, or none);
- **continuous** box adjustments (MedSAM re-run on moved boxes);
- a fitness that is a **ratio** with global terms (surrogate 3D Dice; optionally shape and volume).

This is a mixed discrete–continuous, black-box problem, the natural ground for NIC.

**My advice:** no DP or DV as methods or baselines anywhere in the paper. Add **one sentence** in the related work or limitations: "a simplified per-slice relaxation can be solved by dynamic programming; our full problem, with continuous prompts and a global ratio fitness, cannot". That protects the paper without making it about DP. Leaving even this sentence out is your decision, but a reviewer may then raise it themselves.

**Keep MedSAM2 and nnU-Net as segmentation baselines.** They are not DP, and every medical-imaging reader expects them.

### 5.2 The paper's research questions (proposal)

- **RQ1.** Which nature-inspired optimiser best solves label-free 3D outline selection with foundation models, at equal budget?
- **RQ2.** Which parts of the ant colony matter (ablation)?
  - pheromone;
  - the heuristic p̂;
  - MMAS limits;
  - ACO_R box nudging.
- **RQ3.** How robust is each optimiser to an imperfect fitness? Measure the over-optimisation drop and Goodhart curves.
- **RQ4.** Does the best NIC pipeline beat MedSAM2 and nnU-Net at new hospitals?

### 5.3 The NIC algorithms to compare (all from scratch, no DP/DV anywhere)

| Family | Algorithm | Role |
|---|---|---|
| **Ant colony** | **MMAS + ACO_R (ours)**: ants build the path slice by slice, with heuristic p̂ and continuous box nudging | main method |
| Ant colony | MMAS without nudging; Ant Colony System (ACS) | ablation / variant |
| Evolutionary | GA; Differential Evolution (DE) | standard NIC baselines |
| Swarm | PSO | standard |
| Physics | Simulated annealing | standard |
| Evolution strategy | CMA-ES (on a continuous encoding) | strong modern baseline |
| None | Random search | floor |

**Important code change (not done yet):** remove every DP/DV use from the algorithms.
- The per-slice MMAS currently starts with a DP/DV seed.
- The hybrid uses DV inside.
- CMA-ES uses DV inside.
- In fx4, GA/SA/PSO start from DV.

Every algorithm must start from random solutions (or from the same simple heuristic start for all, e.g. nnU-Net's own extent).

### 5.4 The experiments (each rule logged in FIXES_LOG before running)

| Id | What | Rule written before running |
|---|---|---|
| **N1** | **Pure NIC comparison** on the full selection problem. All algorithms above; budgets 200 / 600 / 2000 fitness evaluations; 5 seeds; same fitness (fx4 model, settings all zero); the DA5 proposer. | ACO − each other NIC algorithm ≥ +0.01 mean Dice, CI above 0, better on ≥ 8 of 12 scans. Also a Friedman test with post-hoc Holm over all algorithms, and mean ranks. |
| **N2** | **Ablation of the ant colony:** without pheromone (heuristic only), without heuristic (pheromone only), without MMAS limits, without ACO_R. | Each part kept only if removing it costs ≥ 0.005 Dice or ≥ 1 rank. |
| **N3** | **Robustness to the fitness:** run all algorithms with the learned p̂ and with the true precision (labels, an upper-limit test). Plot Dice vs evaluations (Goodhart curves). | Reported, no gate. It shows which optimiser over-optimises least. |
| **N4** | **Better proposer + fallback:** DA5 proposer; when it finds fewer than X voxels, use a RUNMC location window. X is fixed on RUNMC before running. | BIDMC mean Dice ≥ fx4's + 0.05. |
| **N5** | **Better precision model p̂** (the biggest lever, helps every optimiser equally): harder training copies, a ranking loss, within-scan calibration. | The score gate check 1 must reach ≥ 8 of 12. |
| **N6** (optional) | **A larger MedSAM2 prompt space** (more key slices, nudged boxes, sets of up to 5): a black-box problem where only NIC applies. | Colony − random search ≥ +0.01, CI above 0. |
| **Final** | **A fresh test set**, chosen and checked against MedSAM/MedSAM2 training lists, run once. | Written before opening it. |

**Order:** N5 and N4 first (they fix the fitness and the window that every NIC algorithm depends on), then N1 + N2 + N3 in one notebook, then N6 if time allows, then the final test.

### 5.5 Fair-comparison rules (what NIC reviewers check)

- **Same fitness, same candidates, same budget** (fitness evaluations, and MedSAM calls reported).
- **Same tuning effort for every algorithm.**
  - Tune on RUNMC scans **without any DP start**. The weakened copies with a DV start gave F ≈ 0.99 for everything, so they could not tell settings apart.
  - Tune by fitness F, never by Dice.
  - Use a small irace-style racing, or the same 6 configurations per algorithm.
- **≥ 5 seeds** for every stochastic algorithm. Report mean ± sd.
- **Statistics:**
  - Friedman test with mean ranks;
  - paired Wilcoxon with Holm correction;
  - bootstrap CIs;
  - a critical-difference diagram.
- **Anytime curves:** fitness and Dice against evaluations.
- **Runtime and MedSAM calls** per algorithm.

### 5.6 What to expect (an expectation, not a result)

- fx1 hints that ant colonies suit this problem: a constructive slice-by-slice build with the heuristic p̂ fits a sequence problem. But that hint is **unfair evidence**, because the ACO had a DV seed. Only N1 can show it.
- If the ACO wins N1 fairly, the paper's claim is "ACO is the best NIC optimiser for this problem, and here is why (N2)".
- If it ties, the paper can still be a fair NIC benchmark plus the over-optimisation study (N3). That is publishable, but a weaker claim.

---

## 6. Proposed paper outline (NIC-only)

1. **Introduction:** foundation models (MedSAM) need prompts; automatic prompts fail at new hospitals; choosing outlines across a 3D scan is a hard mixed discrete–continuous problem; NIC is a natural fit.
2. **Related work:** SAM/MedSAM/MedSAM2; automatic prompting; ACO (MMAS, ACS, ACO_R); fitness surrogates and over-optimisation.
3. **Problem formulation:** candidates, continuous box offsets, the label-free surrogate-Dice fitness.
4. **PheroSAM-3D:** MMAS + ACO_R design, the heuristic p̂, pheromone update.
5. **Experimental setup:**
   - data (RUNMC training, development scans, fresh test set);
   - algorithms;
   - fair-comparison protocol (5.5).
6. **Results:**
   - RQ1: NIC ranking;
   - RQ2: ablation;
   - RQ3: Goodhart / robustness;
   - RQ4: vs MedSAM2 and nnU-Net.
7. **Discussion and limitations.**
8. **Conclusion.**

---

## 7. What is not done (open)

- **FIXES_LOG F8, F9, F10** now record fx2b, fx4 and fx6. **No rule has been written yet for N1–N6.**
- The NIC algorithms still contain DP/DV seeds or inner solvers in the existing notebooks. That must be removed before N1.
- fx6 `3d_fullres` variants: not run.
- No fresh test set has been chosen.
- The output folders of fx1, fx2b and fx5 are not in the repository (fx4's is).

---

## 8. Update, 10 December 2026: N5 (fx7) has run

- **Rule F11:** V1 (within-scan rank features) passed formally. Regret −19 %, better on 11 of 12 scans.
- **Post-hoc check:** when outlines are chosen the way the fitness chooses them (precision × area), V1's gain disappears.
- **So p̂ stays V0 for now** (FIXES_LOG F12).
- **Next:** the next GPU notebook must save outline areas, and compare V0 vs V1 by true 3D path Dice, alongside the pure NIC comparison (N1).

## 9. Update, 10 December 2026: the NIC notebooks are built (not run yet)

- **Rules:** F13 (fx8, fx8b) and F14 (fx9), written before any run.
- **fx8:** N1 (8 algorithms from scratch, same greedy start, equal tuning, budget 1000, 5 seeds, Friedman + critical difference) and N4 (DA5 + fallback window).
- **fx8b:** N2 ablation, N3 learned vs true-Dice fitness, and V0 vs V1.
- **fx9:** N6, a larger prompt search.
- **No DP / DV:** the DV code is removed, and the DP function raises an error if called.
- **Tested:** only on synthetic stand-ins. Two bugs were found and fixed before any run:
  - a column-name clash in fx8b;
  - β = 0 in the "no heuristic" ablation made forbidden options possible (0⁰ = 1).
- **Next:** run the three on Kaggle, then log the results as F15 onwards.
