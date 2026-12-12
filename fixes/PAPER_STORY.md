# The paper story: what we write, and where every number comes from

*12 December 2026. Sources: the `fixes` branch only (`fixes/FIXES_LOG.md` F1–F17, the run notebooks in `new_paper/notebooks/`, the outputs in `new_paper/outputs/`).*
- **All results are on the 12 development scans** (BMC, BIDMC, HK; 4 each) from three hospitals never used for training.
- RUNMC (30 scans) is the only training hospital.
- The held-out scans and Prostate158 were never read.

---

## 1. The story in one sentence

> **When a foundation model like MedSAM is used at a new hospital, how we score the candidate segmentations matters much more than which nature-inspired algorithm searches them.**

**Suggested title:**
**"Label-free selection of foundation-model segmentations at unseen hospitals: a fair benchmark of nature-inspired optimisers"**

---

## 2. The story in 5 steps

| Step | What we say | Key number | Source |
|---|---|---|---|
| 1. Problem | Foundation models need a prompt (a box). At a new hospital the tool that gives the box (nnU-Net) breaks. | nnU-Net 0.916 on RUNMC → 0.595 at new hospitals | F8 (fx2b) |
| 2. Idea | Make many candidate outlines per slice, then **choose** with a label-free score that estimates Dice. | A perfect choice would reach 0.919 | F17 (fx8) |
| 3. Benchmark | 8 nature-inspired algorithms, same start, fitness, budget and tuning. | SA 0.796 best; ACO 0.772 in the top group; random search 0.651 | F17 (fx8) |
| 4. Bottleneck | With the true fitness, every method gains a lot; with the learned fitness, stronger search can make things worse. | +0.05 to +0.12 Dice with the true fitness | F16 (fx8b), F9 (fx4) |
| 5. Best system | The same score used to choose **MedSAM2 prompts** gives the best result. | 0.831 vs MedSAM2 0.798 | F15 (fx9) |

---

## 3. Contributions (for the introduction)

1. **A label-free estimated-Dice fitness** for choosing foundation-model outputs without labels.
2. **A fair benchmark of 8 nature-inspired algorithms** on this problem:
   - same start, budget and tuning;
   - pass/fail rules written in the log before each run;
   - Friedman, Nemenyi, Holm-Wilcoxon and bootstrap statistics.
3. **Evidence that the fitness is the main bottleneck,** with three supporting analyses:
   - learned vs true fitness;
   - an ACO ablation;
   - an over-optimisation analysis.
4. **A prompt-search system** that improves MedSAM2 at unseen hospitals (0.831 vs 0.798 mean Dice).

---

## 4. What we must NOT claim, and the safe wording

| Do not claim | Why | Safe wording |
|---|---|---|
| "ACO is the best algorithm" | SA beat it: −0.023, worse on 9/12, Holm p 0.028 (F17) | "ACO is in the top group with SA, ACS and GA, and leads at small budgets." |
| "We significantly beat MedSAM2" | +0.033, Holm p 0.085 (F15) | "Prompt search raised MedSAM2 from 0.798 to 0.831 mean Dice (better on 9 of 12 scans; not significant after Holm correction)." |
| "A final / test result" | Only 12 development scans, also used to design the method | "A development study on 12 scans from three unseen hospitals." |
| "Pre-registered" | The rules were written in our own log, not in a public registry | "Pass/fail rules were fixed in a dated log before each run." |
| "Pheromone helps" | Removing it costs only 0.003 (F16) | "The heuristic (p̂) drives the colony; pheromone adds little on this problem." |

---

## 5. Abstract (draft)

> Box-prompted foundation models such as MedSAM segment well when the box is right, but the automatic tools that supply boxes fail on scans from new hospitals.
> We instead generate many candidate MedSAM outlines per slice and choose among them with a label-free fitness that estimates the 3D Dice from learned per-outline precision and an estimated gland volume.
> This turns 3D prostate segmentation into a combinatorial problem. On it we benchmark eight nature-inspired optimisers (MMAS-based ACO, ACS, GA, DE, PSO, SA, CMA-ES and random search) with the same start, budget and tuning.
> On 12 MRI scans from three unseen hospitals, methods that work directly on the discrete choice (SA 0.796, ACS 0.775, ACO 0.772, GA 0.769 mean Dice) clearly beat continuous encodings (PSO 0.734, DE 0.733, CMA-ES 0.721) and random search (0.651). The ant colonies lead at small budgets, and SA leads at 1000 evaluations.
> The fitness, however, is the main limit. A perfect choice among the same candidates reaches 0.919, and replacing the learned fitness with the true Dice raises every optimiser by 0.05–0.12. A stronger search can even lower the true Dice through over-optimisation.
> Using the same fitness to choose MedSAM2 prompts raises MedSAM2 from 0.798 to 0.831 mean Dice. Most of the gain comes on scans where the automatic box fails.
> For nature-inspired optimisation, the lesson is that in label-free medical segmentation, fitness design matters more than the choice of optimiser.

---

## 6. Paper layout, section by section

### 1. Introduction
- MedSAM / MedSAM2 need prompts. Automatic prompts come from a detector such as nnU-Net.
- **Domain shift breaks the detector:** nnU-Net 0.916 on RUNMC (out-of-fold) → 0.595 on the 12 development scans (F8).
  - It is not under-trained: it reached a plateau by epoch 100, pseudo Dice 0.92–0.93 (F2, fx2).
  - The worst case: on BIDMC Case12, nnU-Net finds none of the prostate (Dice 0.000).
- So: don't trust one box; generate many candidates and choose.
- With no labels at a new hospital, the choice needs a **label-free fitness**, and searching it is a job for nature-inspired optimisation.
- End with the contributions (section 3 above).

### 2. Related work (topics only; add the citations when writing)
- Foundation models for medical segmentation: SAM, MedSAM, MedSAM2.
- nnU-Net and domain shift in multi-site prostate MRI.
- Label-free segmentation quality estimation.
- ACO: MMAS, ACS, ACO_R. Other metaheuristics: GA, DE, PSO, SA, CMA-ES.
- Fair benchmarking practice for optimisers: equal budget and tuning, anytime curves (COCO style), Friedman + Nemenyi.
- Over-optimisation of surrogate objectives.

### 3. Problem and fitness
- **Candidates:** on each slice, MedSAM outlines from many boxes:
  - boxes from nnU-Net, MedSAM2 and neighbouring slices (candidate set C3);
  - plus a "no organ" option.
- **Solution:** one option per slice. About 15^30 possible solutions per scan.
- **Fitness:**

  ```
  F = D_hat + 0.1 * Smooth
  D_hat = 2 * sum(p_hat * |M|) / (sum |M| + G_hat)
  ```

  - **p̂** = the estimated share of an outline that is prostate. It comes from 5 bagged gradient-boosting regressors on 14 features (MedSAM stability and IoU prediction, area, agreement with MedSAM2, …), trained on RUNMC only.
  - **Ĝ** = the estimated gland volume, from MedSAM2's presence score and stable-outline areas.
  - Development outline AUC of p̂ (precision > 0.5): 0.900 (F15).
- **Why this form:** the old fitness rewarded adding fake slices, so better search gave worse results. In the new fitness, a low-p̂ slice lowers F. A small worked example is in `SIMPLE_EXPLANATION.md` section 3.
  - The new fitness gives 0.785 vs 0.730 for the old one with the same exact solver (F4, fx1).
- **Extra settings** (shape prior, trust region, pessimism κ) were tuned on RUNMC and all came out 0, so they are switched off (F4, F9).

### 4. Algorithms and the fair setup (F13)
- **8 algorithms:**
  1. ACO = MMAS + ACO_R box nudging (ours);
  2. ACS;
  3. GA;
  4. DE/rand/1/bin;
  5. PSO;
  6. SA;
  7. CMA-ES;
  8. random search.
- **Encodings:**
  - ACO, ACS, GA and SA work on the discrete choice per slice.
  - PSO, DE and CMA-ES use a continuous encoding: a position in the list of allowed options, plus 4 box offsets.
- **Same start:** the greedy path (the highest-p̂ option on each slice), evaluated first by every algorithm.
- **No exact solver anywhere:** DP/DV are disabled in the code (calling them stops the run).
- **Budget:** 1000 fitness evaluations, 5 seeds × 12 scans. Anytime readouts at 200 and 600.
- **Equal tuning:** 6 configurations per algorithm, chosen by fitness F (never by Dice) on 10 weakened RUNMC scans.
- **Statistics:**
  - paired bootstrap 95 % CI;
  - Wilcoxon with Holm correction;
  - Friedman test with Nemenyi critical difference (α = 0.05).
- **Proposer:** a stronger nnU-Net (2D, heavy augmentation "DA5", 0.674 vs 0.595, F10). If it finds almost no prostate (< 25 % of the smallest RUNMC gland), a fallback **location window** from RUNMC statistics is used instead (BIDMC Case09 and Case12).

### 5. Result A: the NIC benchmark (Table 2, Figures 1–2)
- **Top group (discrete):** SA 0.796, ACS 0.775, ACO 0.772, GA 0.769.
- **Bottom group (continuous):** PSO 0.734, DE 0.733, CMA-ES 0.721. They are also 4–9× slower (56–114 s per run vs 13–18 s).
- **ACO vs each:**
  - beats PSO, DE, CMA-ES and random search (11–12 of 12 scans, Holm p ≤ 0.004);
  - ties ACS and GA;
  - loses to SA (−0.023, Holm p 0.028).
- **Anytime behaviour (Figure 2):**
  - The colonies start high and lead early. Dice at 200: ACS 0.782, ACO 0.765, SA 0.720. Friedman ranks at 200: ACS 1.50, ACO 1.75.
  - But they **stall**: ACO's F rises only from about 0.79 to 0.81 over 1000 evaluations.
  - SA keeps improving (F about 0.84 at 1000) and overtakes by 600 evaluations.
  - Reading: the colony converges early, around the heuristic's choices.

### 6. Result B: the fitness is the bottleneck (Tables 3–4)
- **Candidates are good:** a perfect per-slice choice reaches 0.919 (BIDMC 0.879; F17). The best search reaches 0.796.
- **True vs learned fitness:** with the true Dice as fitness, every algorithm gains 0.05–0.12. SA goes 0.784 → 0.896, ACO 0.778 → 0.881 (F16, N3).
- **Which part of the fitness:** with the true precision p instead of p̂, Dice rises 0.786 → 0.914. With the true volume G instead of Ĝ, it does not rise (0.771). So **p̂ is the weak part** (F9, fx4).
- **ACO ablation (F16, N2):**
  - removing the heuristic costs 0.043 (the only part that matters by the rule);
  - removing the pheromone costs 0.003;
  - removing the MMAS limits costs 0.004;
  - **removing box nudging improves Dice by 0.019** (0.772 → 0.792).
- **Over-optimisation:**
  - box nudging raises F but not the true Dice;
  - ACO has the largest gap between best Dice seen and final Dice (0.021 vs SA 0.011; F17);
  - with the old fitness, the stronger search added fake slices (F4: old DP 0.730; GA's drop 0.032);
  - on BIDMC Case09 (fx4), a search found higher F (0.357 vs 0.339) but lower Dice (0.265 vs 0.413).

### 7. Result C: the best system, MedSAM2 prompt search (Table 1)
- **Search space:**
  - 7 key slices × 3 boxes = up to 21 prompts;
  - a solution is a set of 1–5 prompts;
  - its fitness is F of MedSAM2's 3D result;
  - 30 MedSAM2 runs per method and scan.
- **Result:** prompt colony 0.831, random search 0.827, (1+1)-EA 0.827, SA 0.814, GA 0.807. MedSAM2 fair 0.798, nnU-Net 0.674, MedSAM + nnU-Net box 0.615 (F15, F17).
- **The search method barely matters here either:** colony − random search = +0.004 (F15).
- **Robustness where the box fails:**
  - BIDMC Case12: 0.828 vs MedSAM2 fair 0.618;
  - HK Case43: 0.828 vs 0.715.
- **The fitness is the limit again:** the best set tried reaches 0.862 by true Dice, and the fitness picked 0.831.

### 8. Discussion
1. **For NIC researchers:** on label-free selection problems, effort spent on the fitness pays more than effort spent on the optimiser. A stronger optimiser on a flawed fitness can lower the true quality.
2. **Encoding matters:** discrete-choice methods beat continuous encodings of the same problem, at a fraction of the time.
3. **ACO's role:** a fast, strong anytime method (best at small budgets), driven by its heuristic. Its pheromone adds little here, and it stalls early.
4. **The exact solver:** the per-slice choice with a fixed candidate set can be solved nearly exactly (Dinkelbach-linearised Viterbi, "DV": 0.786 in fx4, 0.2 s).
   - Report this honestly as a reference: where an exact method exists, metaheuristics are not needed.
   - Prompt search (fx9) has no exact solver, which is where NIC methods are actually needed.
5. **The improved p̂ (V1)** passed a 3D test narrowly (+0.014 [0.001, 0.036], F16). It is a direction for future work, not a main result.

### 9. Limitations (write them all)
- **12 development scans**, also used to design the method. There is no untouched final test.
- The rules were written before each run, but after seeing earlier results (not blind).
- **The headline gain over MedSAM2 is not significant** after Holm correction and comes mostly from 2 scans.
- **No 3D foundation-model baseline** (SAM-Med3D, SegVol).
- **The MedSAM2 baseline uses one fair prompt.** A 3-prompt MedSAM2 was not beaten in fx4 (F9).
- **Tuning used weakened RUNMC scans**, which turned out too easy to separate settings (F4, F9).
- **fx5 vs fx9:** the gain mixes the stronger proposer and the larger prompt space; they were not separated.

---

## 7. Tables, ready to paste

### Table 1: segmentation results, 12 development scans (mean 3D Dice)
| Method | Dice | BIDMC | BMC | HK | Source |
|---|---|---|---|---|---|
| **Prompt search + our fitness (colony)** | **0.831** | **0.840** | 0.799 | 0.853 | F15 |
| Prompt search + our fitness (random search) | 0.827 | 0.830 | 0.800 | 0.851 | F15 |
| Outline choice + our fitness (SA, best NIC) | 0.796 | 0.688 | 0.825 | 0.874 | F17 |
| MedSAM2, 3 key slices (vote) | 0.802 | 0.793 | 0.791 | 0.822 | F15 |
| MedSAM2, fair prompt (B3) | 0.798 | 0.786 | 0.791 | 0.817 | F15 |
| nnU-Net (DA5) alone | 0.674 | 0.367 | 0.816 | 0.839 | F15 |
| MedSAM + nnU-Net (DA5) box | 0.615 | 0.327 | 0.770 | 0.747 | F17 |
| *Limit: perfect outline choice (labels)* | *0.919* | *0.879* | *0.946* | *0.933* | F17 |
| *Limit: best prompt set tried (labels)* | *0.862* | *0.905* | *0.808* | *0.874* | F15 |

### Table 2: NIC benchmark (budget 1000, 5 seeds × 12 scans, no exact solver; F17)
| Algorithm | Dice | Mean rank | ACO − it | CI | Better / worse | Holm p | s / run |
|---|---|---|---|---|---|---|---|
| SA | **0.796** | **1.42** | −0.023 | [−0.039, −0.010] | 3 / 9 | 0.028 | 15 |
| ACS (+ ACO_R) | 0.775 | 2.83 | −0.003 | [−0.010, +0.005] | 5 / 7 | 0.68 | 13 |
| **ACO: MMAS + ACO_R (ours)** | 0.772 | 3.00 | – | – | – | – | 13 |
| GA | 0.769 | 3.08 | +0.003 | [−0.010, +0.019] | 5 / 7 | 1.00 | 18 |
| PSO | 0.734 | 5.67 | +0.039 | [+0.024, +0.057] | 12 / 0 | 0.003 | 70 |
| DE | 0.733 | 5.75 | +0.039 | [+0.021, +0.061] | 11 / 1 | 0.004 | 56 |
| CMA-ES | 0.721 | 6.58 | +0.051 | [+0.039, +0.065] | 12 / 0 | 0.003 | 114 |
| random search | 0.651 | 7.67 | +0.121 | [+0.081, +0.166] | 12 / 0 | 0.003 | 137 |

Friedman p = 4.4e-12, Nemenyi CD = 3.03. Greedy start (no search): 0.537.

### Table 3: learned vs true fitness (budget 600, 3 seeds × 12 scans; F16, N3)
| Algorithm | Learned fitness | True-Dice fitness | Gap |
|---|---|---|---|
| SA | 0.784 | 0.896 | 0.112 |
| ACO (ours) | 0.778 | 0.881 | 0.104 |
| ACS | 0.777 | 0.895 | 0.118 |
| GA | 0.754 | 0.831 | 0.078 |
| CMA-ES | 0.719 | 0.768 | 0.049 |
| PSO | 0.718 | 0.787 | 0.069 |
| DE | 0.700 | 0.763 | 0.063 |
| random search | 0.640 | 0.686 | 0.046 |

### Table 4: ACO ablation (budget 1000, 5 seeds × 12 scans; F16, N2)
| Variant | Dice | Mean rank | Cost of removing |
|---|---|---|---|
| full ACO | 0.772 | 2.75 | – |
| no pheromone (α = 0) | 0.769 | 3.17 | 0.003 |
| no heuristic (flat p̂) | 0.730 | 4.75 | **0.043** |
| Ant System update (no MMAS limits) | 0.769 | 3.25 | 0.004 |
| no box nudging | **0.792** | **1.08** | **−0.019** (removing helps) |

### Table 5: which part of the fitness limits us (exact solver DV, fx4; F9)
| Precision | Volume | Dice |
|---|---|---|
| p̂ (learned) | Ĝ (learned) | 0.786 |
| **true p** | Ĝ (learned) | **0.914** |
| p̂ (learned) | true G | 0.771 |
| true p | true G | 0.914 |

### Optional table: old vs new fitness (fx1; F4)
| Solver | Old fitness | New fitness |
|---|---|---|
| exact (DP / DV) | 0.730 | 0.785 |

---

## 8. Figures

| Figure | What it shows | File |
|---|---|---|
| 1 | Critical-difference diagram, 8 algorithms at 1000 evaluations | `new_paper/outputs/fx8_rerun/results/fx8_nic/figures/cd_diagram.png` |
| 2 | Anytime curves: fitness F and true Dice vs evaluations | `new_paper/outputs/fx8_rerun/results/fx8_nic/figures/anytime.png` |
| 3 | Pipeline diagram: boxes → MedSAM candidates → fitness → search → 3D mask | to draw |
| 4 (optional) | Example slices: BIDMC Case12, nnU-Net box vs our result | to make |

---

## 9. Open items before submitting

1. **Draw Figure 3** (pipeline).
2. **Write the citations** for section 2.
3. **The final test (fx10, rules F18) is built.** Once it has run, its numbers replace the development numbers as the main results, and the 12-scan results become "development". Optional: a 3D foundation-model baseline.
4. **Target venue:**
   - Springer LNCS / CCIS proceedings, or *SN Computer Science* (fits a development study with an honest benchmark).
   - Stronger journals (*Soft Computing*, *Neural Computing and Applications*, *Memetic Computing*) would want the final test first.
