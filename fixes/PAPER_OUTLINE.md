# Paper outline (Springer journal version), reviewed copy

*Reviewed copy of `fixes/PAPER_OUTLINE.md` (Ahmed, 13 December 2026), checked on 13 December 2026 against the fx10 result files and `fixes/FIXES_LOG.md`.*
- *Corrections are marked **[fixed]**; numbers added from the test files are marked **[added]**.*
- *Numbers that come only from `phase-2` sources (`log #`, `num §`, `P2 findings`) were **not** re-checked; the ones also repeated in the fixes docs match.*
- *The list of changes is at the end ("Review notes").*

*Written 13 December 2026, after the one-shot final test (fx10). Every number has a source in brackets:*
- *`Fn` = `fixes/FIXES_LOG.md` entry n;*
- *`log #n` = `docs/V11_LOG.md` entry n on branch `phase-2`;*
- *`num §n` = `docs/paper/numbers.md` section n on `phase-2`;*
- *`fx10 report` = `new_paper/outputs/fx10_report_output/results/fx10_report/summary.md`;*
- *`P2 findings` = `docs/PheroSAM-3D — Phase 2 findings (Steps 1–7).md` on `phase-2`.*

*Rules for writing:*
- *Copy numbers only from these sources.*
- *Numbers from the 12 development scans are always called "development". Only fx10 numbers are "test".*
- *This outline replaces nothing. `fixes/PAPER_STORY.md` is the earlier story, written before the test. This file is now the reviewed outline (it replaced the first version).*

---

## 0. Title, story, contributions

**Working title:** *Label-Free Surrogate Dice for Foundation-Model Segmentation at Unseen Hospitals: When Do Nature-Inspired Optimisers Beat Exact Search?*

**Story in one sentence:** a frozen foundation model (MedSAM) becomes reliable at new hospitals, without labels, when 3D segmentation is posed as a selection problem with a label-free surrogate-Dice fitness. A benchmark with rules fixed in a dated log before each run then shows **[fixed: "preregistered" → pre-specified]** where nature-inspired (NIC) search helps and where an exact solver should replace it.

**Contributions**

| # | Contribution | Key evidence (test = 64 unseen scans) |
|---|---|---|
| **C1** | A label-free surrogate 3D Dice fitness F = 2Σp̂\|M\| / (Σ\|M\| + Ĝ) + 0.1·Smooth, with a precision model trained on the source hospital only, solved exactly by Dinkelbach + Viterbi (DV) | DV 0.835 vs MedSAM2 fair 0.769: +0.066 [+0.046, +0.087], better on 57/64, Holm p < 0.001; never-used hospitals 0.807 vs 0.727 (fx10 report, T1). **[added]** Recomputed for DV itself (not the hybrid): the same +0.066 [+0.046, +0.087], 57/64. DV vs nnU-Net DA5 +0.086 [+0.046, +0.131], 48/64; DV vs MedSAM + DA5 box +0.134 [+0.094, +0.178], 56/64 |
| **C2** | A pre-specified (rules in a dated log before each run), equal-tuning NIC benchmark on a real medical selection problem (8 algorithms, 5 seeds, Friedman/Nemenyi, Holm) | Discrete-choice > continuous encodings: +0.020 [+0.015, +0.025], 58/64 (T4). Colonies are the best NIC methods at 200 evaluations; SA is best at 1000. Box nudging hurts: 0.797 vs 0.812; without − with nudging = +0.015 [+0.011, +0.019], 57/64 **[added]** (fx10 report, per-run files) |
| **C3** | Exact vs NIC: when the problem decomposes, the exact solver dominates. A guideline for where NIC belongs | All 8 NIC methods are significantly below DV; only SA ever found a higher F than DV, in 0.3 % of runs (T6). DV is the most robust to score noise (F20, E2) |
| **C4** | Over-optimisation analysis: the learned fitness, not the optimiser, is the limit | Perfect per-slice choice 0.932 vs DV 0.835: gap 0.097 [0.082, 0.114] (T7); DV with the true score (true precision **and** true volume) 0.933, gap 0.098 [0.082, 0.115] **[fixed]**. The old judge's optimiser ranking was the exact reverse of the Dice ranking (num §6). **[fixed]** With true precision the colony beat the exact method only in the Phase 2 setup (0.851 vs 0.834, num §9); in the final pipeline this shrank to a tie (fx3: 0.892 vs 0.891, F2) |
| **C5** | Prompt search for MedSAM2: a negative result. The search method does not matter | Across fx5, fx9, fx12 and fx10b, colony ≈ random search. On test, the hybrid = DV alone (−0.000, T2), and colony − random = +0.0007 (T3) |
| **C6** | A reproducible protocol: rules written in a dated log before each run, a one-shot test, a proposer fallback for failing scans | F1–F22; F18 amendments 1–2; N4 (F13, F17) |

**Do not claim:**
- that the ant colony is the best optimiser (T5 failed: SA beats ACO by 0.013, fx10 report);
- that any NIC method beats the exact solver (T6);
- that prompt search improves segmentation (T2, T3);
- "unseen data" without saying that MedSAM was pretrained on all six prostate sources (log #3).

---

## 1. Introduction (≈1 page)

1. **Foundation models need prompts.** MedSAM and MedSAM2 segment well with a good box. MedSAM2 with the true box reaches 0.836 on development (log #22).
2. **In an automatic system the boxes come from a proposer, and proposers fail at new hospitals.**
   - nnU-Net reaches 0.916 at home (RUNMC, out-of-fold), but 0.595–0.600 on the development scans and 0.346 on BIDMC (F8, log #14).
   - On test, MedSAM with nnU-Net's box gets 0.702 (fx10 report).
3. **The gap is in selection, not in the candidates.** A good outline is almost always among the candidates: the perfect per-slice choice gets 0.932 on test (fx10 report).
4. **Problem:** choose, without labels, one outline (or none) per slice for the whole 3D scan.
5. **NIC question:** is this a job for nature-inspired search (ant colonies are the natural fit for path-like choice), or for an exact method?
6. **Contributions** C1–C6, ending with the honest summary: "the fitness is the bottleneck, not the optimiser".

## 2. Related work (≈1 page; add citations when writing)

- **SAM and its medical variants:** SAM, MedSAM, MedSAM2, SAM-Med3D; prompt engineering and automatic prompting.
- **Proposer + foundation-model pipelines:** domain shift in prostate MRI (multi-site data, Prostate158).
- **Label-free quality estimation:** segmentation quality control, IoU/Dice prediction, uncertainty as a failure flag.
- **ACO and fair benchmarking:**
  - ACO for path and assignment problems (MMAS, ACS, ACO_R);
  - fair benchmarking of metaheuristics: equal tuning, Friedman/Nemenyi, critiques of "novel metaphor" algorithms.
- **Fractional objectives:** Dinkelbach; Viterbi / dynamic programming over slices.
- **Over-optimisation of learned objectives:** Goodhart's law, surrogate-assisted optimisation, reward hacking.

## 3. Data and protocol (≈1 page)

### Data
- **Multi-site prostate T2 MRI, 116 scans:** RUNMC 30, BMC 30, I2CVB 19, UCL 13, BIDMC 12, HK 12.
- **Training:** RUNMC only (30 scans), plus one weakened copy per scan for training the precision model (F1).
- **Development (12):** BMC 12/14/21/28, BIDMC 05/06/09/12, HK 42/43/46/49 (F1).
- **Test (64):** the 74 held-out scans minus the 10 that v1.3 trained on (F18, F20):
  - BMC 24, I2CVB 17, UCL 11, BIDMC 6, HK 6;
  - I2CVB and UCL were never used by any fixes experiment.
- **Prostate158:** used once by the old pipeline (E1), **never by the new method**. Say this.

### Protocol
- Every decision rule was written before its run, with a date (F1–F22), in the project's git log. This is not a public preregistration; call it "pre-specified".
- Every optimiser gets the same budget and the same tuning effort.
- **One-shot test:**
  - frozen in F18 amendment 2, before any result;
  - the shard notebooks printed no segmentation result (no Dice). **[fixed]** They did print the precision model's outline AUC on their test scans (0.90–0.91), which uses labels. Nothing was changed after it; say so for honesty;
  - the rules were applied once, in `fx10_report`.

### Honest status of the test set (from F18; state it in the paper)
- The old pipeline's E1 ran on all 74 held-out scans, and its summary numbers were seen (log #47).
- MedSAM was pretrained on all six public prostate sources (log #3).
- So this is a first test of the **new** method, not a test on data nobody has ever seen.

### Models
- **MedSAM** ViT-B, frozen.
- **MedSAM2:** `MedSAM2_latest.pt`, code commit 332f30d.
- **nnU-Net** v2.8.1, 2D:
  - B1: 5 folds, 100 epochs (log #14);
  - DA5: heavy augmentation, trained on all of RUNMC (F10).
- **Hardware:** Kaggle T4 GPUs.

## 4. Method (≈2 pages)

### 4.1 Candidates
- **Window:** proposer map > 0.1, ±3 slices.
- **Fallback window** (F13): if DA5's prostate is smaller than 0.25 × the smallest RUNMC gland, a RUNMC location window is used instead. This happened on BIDMC Case09 and Case12 (F17).
- **Candidate sets:**
  - C2: proposer boxes at several thresholds and margins (log #27);
  - C2+: C2 + old U-Net boxes + MedSAM2 outlines + neighbour boxes (log #32);
  - C3: C2+ + MedSAM2 key-slice outlines at 25 % and 75 % + RUNMC location boxes (F3).
- **MedSAM** runs on every box. **[fixed]** C2+ gave about 11.3 candidates per slice on development (F4). C3, the set used in the test, gives about **15.4** per slice (fx10a `bank_scans.csv`).

### 4.2 The label-free surrogate Dice (C1)
- **Precision model p̂:**
  - predicts each outline's precision from label-free features: MedSAM stability, predicted IoU, shape, agreement with MedSAM2 and neighbours, position (F11 feature list);
  - V1 adds within-scan rank features (F11; adopted in F16);
  - a bag of 5 gradient-boosting models, trained on RUNMC + weakened RUNMC only.
- **Ĝ** = predicted total gland **volume** (in pixels, summed over slices) **[fixed]**: Σ over window slices of (MedSAM2 presence × median area of the 3 most stable outlines), times a scale learned on RUNMC (median of true / raw = 0.981; fx4, F9, and printed again by every test shard; fx1 had 1.041) (`g_raw` in the code).
- **The score:** F = D̂ + 0.1·Smooth, with D̂ = 2Σp̂|M| / (Σ|M| + Ĝ).
- **Smooth [fixed, from the code]:** the mean IoU between the chosen outlines of neighbouring slices, with an empty slice added before the first and after the last slice. A pair that includes a "no organ" slice counts 0.5 (`KAPPA_EMPTY`).
- **Extra terms tested and switched off** by a selection rule written before the run: cautious κ, shape prior, trust region (F4 Rule 1: all 27 settings within 0.9118–0.9148; F20: κ* = 0).
- **Why this form:** a false slice past the gland (precision ≈ 0) **lowers** F. The old judge rewarded such slices.

### 4.3 Exact solver: Dinkelbach + Viterbi (DV)
- Dinkelbach turns the ratio into a series of linear problems; each one is solved by Viterbi over the slices.
- It is exact for D̂. With the smoothness term it is a fixed-point scheme (F19).
- **Check:** no NIC run ever found a higher F than DV, except SA in 0.3 % of runs (T6).

### 4.4 The NIC optimisers (same space, same fitness, same budget)
- **Algorithms:** ACO (MMAS + ACO_R, ours), ACS, GA, SA, PSO, DE, CMA-ES, random search.
- **Same conditions for all:**
  - the same greedy start;
  - 6 tuning configurations each, on weakened RUNMC (F13);
  - budget 1000 evaluations, 5 seeds.
- **Box nudging (ACO_R)** is reported as an ablation, not as part of "ours".

### 4.5 The prompt-search hybrid (for C5)
- A search method picks 1–5 MedSAM2 prompts from 21 options (7 key slices × 3 boxes), with 30 MedSAM2 runs per scan.
- MedSAM2's outlines from that set join C3, and DV picks the outline on each slice (F21).

## 5. How the method was developed (≈1.5 pages)

Tell this history briefly; it explains every design choice. The full list is in Appendix A.

1. **Phase 1–2: an ant colony with a hand-made judge.**
   - The colony ties DP everywhere: development 0.700 vs 0.698; held-out 74: ours 0.751 vs DP 0.744 (P2 findings).
   - Doctor corrections help both equally (0.796 vs 0.791, p = 0.53).
2. **v1.1 (nnU-Net proposer, C2+ candidates, old judge) and the final test E1:**
   - Gate 3 passed: ours − MedSAM with nnU-Net's box = +0.158 / +0.212 (num §1).
   - But DP is better on Prostate158 (0.784 vs 0.759), and the judge is over-optimised: on Prostate158 the optimisers' ranking by judge score is the exact reverse of their ranking by Dice (num §6).
   - The judge is still a good failure flag: AUC 0.827 / 0.859 (num §5).
3. **v1.2 / v1.3, the first surrogate-Dice attempts: NO-GO** (`FITNESS_V2_failure_report.md`, `FITNESS_V3_v13_report.md`).
   - The precision model's AUC was about 0.72, no better than MedSAM's stability (0.710).
   - It collapsed on BIDMC.
   - **The key formula check:** with the true precision plugged in, colony with nudging 0.851 > Dinkelbach 0.834 > perfect per-slice choice 0.831 (num §9).
4. **Fixes fx1–fx4: the new score works, but nothing beats DV.**
   - DV with the new score vs old DP: 0.785 vs 0.730 (F4); 0.786 vs 0.730 (F9).
   - The hybrid ACO-DV equals DV (F4, F9).
   - With the true precision DV reaches 0.914 (F9), so the score is the limit.
5. **Proposer fixes:**
   - nnU-Net was already at its training plateau (F2);
   - its domain gap: 0.916 → 0.595 (F8);
   - DA5 raised development Dice from 0.595 to 0.674 (F10);
   - the fallback window fixed BIDMC's candidates: perfect choice on BIDMC 0.879 (F17, N4).
6. **NIC without DP/DV (development):**
   - fx8: SA 0.796 > ACS 0.775 ≈ ACO 0.772 ≈ GA 0.769 ≫ PSO / DE / CMA-ES ≫ random search 0.651 (F17);
   - fx8b: only the heuristic matters; nudging hurts (+0.019 when removed); V1 adopted (F16);
   - fx11: DV 0.812 ≈ SA 0.814 > ACO 0.797; consensus and the cautious score do not help (F20).
7. **Prompt search:** fx5 (F7), fx9 (F15), fx12 (F22).
   - Each time, colony ≈ random search.
   - The hybrid was chosen as the final system by F21's rule.

## 6. Results on the test set (≈2.5 pages): the main section

### Table 1: segmentation, 64 test scans, mean 3D Dice (fx10 report)

| Method | Dice | HD95 mean (mm) | Never-used (I2CVB + UCL) |
|---|---|---|---|
| DV, true score: true precision and true volume (upper limit, labels) **[fixed]** | 0.933 | 2.4 | 0.924 |
| perfect per-slice choice (C3, labels) | 0.932 | 2.4 | 0.924 |
| **DV with surrogate Dice (ours, C1)** | **0.835** | 9.4 | **0.807** |
| hybrid prompt colony + DV (fx12 system) | 0.835 | 9.3 | 0.807 |
| SA (best NIC method) | 0.825 | 12.3 | 0.788 |
| fx9-style prompt colony (MedSAM2 alone) | 0.815 | 11.9 | 0.783 |
| MedSAM2, 3 key slices (vote) | 0.778 | 16.6 | 0.742 |
| MedSAM2 fair | 0.769 | 16.9 | 0.727 |
| nnU-Net DA5 | 0.749 | 12.4 | 0.716 |
| MedSAM + DA5 box | 0.702 | 12.3 | 0.667 |
| nnU-Net B1 ensemble | 0.620 | 17.7 | 0.645 |

- **Per hospital:** add the full BIDMC / BMC / HK / I2CVB / UCL table from `fx10a_methods.csv`. **[added]** DV − MedSAM2 fair per hospital:

  | Hospital | Scans | DV | MedSAM2 fair | Difference |
  |---|---|---|---|---|
  | BIDMC | 6 | 0.808 | 0.767 | +0.041 |
  | BMC | 24 | 0.862 | 0.803 | +0.059 |
  | HK | 6 | 0.882 | 0.835 | +0.047 |
  | I2CVB | 17 | 0.756 | 0.633 | **+0.123** |
  | UCL | 11 | 0.886 | 0.871 | +0.014 |
- **Rules:**
  - T1: +0.066 [+0.046, +0.087], better on 57/64, Holm p < 0.001 → **PASSED**;
  - T2 (hybrid − DV): −0.000 → **NOT PASSED**;
  - T7: gap 0.097 [0.082, 0.114] → **PASSED**.
- **To check before writing:** E1's old pipeline on the **same 64 scans**. E1's "ours" was 0.713 on all 74 (num §1), so compute the old-vs-new improvement on the same scans from the E1 per-run CSVs (copies are on `failed-experiments`).

### Table 2: NIC benchmark, 64 test scans, budget 1000, 5 seeds (fx10 report)

| Method | Dice | Dice at 200 / 600 / 1000 | Friedman rank at 1000 | F − F_DV |
|---|---|---|---|---|
| DV (exact) | 0.835 | – | 2.14 | 0 |
| SA | 0.825 | 0.770 / 0.811 / 0.825 | 2.70 | −0.013 |
| ACS | 0.816 | 0.813 / 0.815 / 0.816 | 3.89 | −0.025 |
| **ACO (ours)** | 0.812 | 0.800 / 0.810 / 0.812 | 4.59 | −0.034 |
| GA | 0.809 | 0.762 / 0.799 / 0.809 | 4.72 | −0.039 |
| PSO | 0.800 | 0.761 / 0.791 / 0.800 | 5.53 | −0.054 |
| DE | 0.798 | 0.729 / 0.775 / 0.798 | 5.66 | −0.057 |
| ACO with nudging (fx8 version) | 0.797 | – | – | – |
| CMA-ES | 0.790 | 0.757 / 0.779 / 0.790 | 6.95 | −0.068 |
| random search | 0.724 | 0.709 / 0.717 / 0.724 | 8.81 | −0.139 |

- **Friedman:** critical difference 1.50. At 200 evaluations: DV 1.55, ACS 2.36, ACO 3.17, SA 4.80. **The colonies are the best NIC methods at low budget.**
- **T4** (discrete − continuous): +0.020 [+0.015, +0.025], better on 58/64 → **PASSED**.
- **T5** (ACO − each other algorithm):

  | ACO − | Difference | CI | Better on | Passed |
  |---|---|---|---|---|
  | random search | +0.089 | [+0.074, +0.105] | 63/64 | yes |
  | CMA-ES | +0.022 | [+0.015, +0.031] | 52/64 | yes |
  | DE | +0.015 | [+0.007, +0.024] | 40/64 | no (needs ≥ 43) |
  | PSO | +0.012 | [+0.005, +0.020] | 37/64 | no |
  | GA | +0.004 | [−0.003, +0.010] | 36/64 | no |
  | ACS | −0.004 | [−0.008, +0.001] | 22/64 | no |
  | SA | −0.013 | [−0.020, −0.006] | 20/64 | no |

  → "ACO is the best" **NOT PASSED**.
- **T6:** every algorithm − DV is significantly negative (Holm p ≤ 0.0001). **No NIC method beats DV.**
- **Figures:** `cd_diagram_test.png`, `anytime_test.png`.

### Table 3: prompt search, 64 test scans, 3 seeds, 30 MedSAM2 runs per scan (fx10 report)
- **Hybrid results:** colony 0.835, SA 0.835, GA 0.835, random search 0.834. Best tried set by true Dice: 0.844.
- **T3** (colony − random search): +0.0007 [+0.0001, +0.0013], better on 39/64 → **NOT PASSED** (below +0.01).
- **Hybrid − fx9-style colony:** +0.020 [+0.004, +0.032], better on 52/64.
- **On BIDMC the order reverses:** fx9-style 0.862 vs hybrid 0.805. So the two are complementary (report it; there is no rule for it).

## 7. Analysis: why the fitness is the bottleneck (≈1.5 pages, C4)

1. **Upper limits:**
   - DV with the true score: 0.933 on test; the perfect per-slice choice 0.932 (T7). With the true precision only (estimated volume): 0.914 on development (F9) **[fixed]**;
   - with the true score, every algorithm gains about 0.05–0.12 (F16, N3).
2. **Score-noise study** (development, F20 E2):
   - fixed noise σ is added to the true precision;
   - DV is the most robust at every σ. At σ 0.1: DV 0.904, SA 0.893, GA 0.858, ACO 0.833;
   - V1's real error: std 0.326, correlation with the truth 0.710.
3. **Over-optimisation:**
   - Old judge: the optimisers' ranking by score was the exact reverse of their ranking by Dice on Prostate158 (num §6).
   - **[fixed]** Box nudging: on development it cost 0.019 Dice (F16). On test it lowered **both** F (0.828 vs 0.846) and Dice (0.797 vs 0.812; without − with = +0.015 [+0.011, +0.019], 57/64). So on test it is a less efficient search at equal budget, not over-optimisation (higher F with lower Dice).
   - ACO over-optimises the most (F16, F17).
4. **When NIC *might* win: an accurate score plus a continuous part [fixed: weaker evidence than first written].**
   - Phase 2 setup, with the true precision: the colony with box nudging beat the exact method (0.851 vs 0.834, num §9).
   - **But** in the final pipeline the same check gave a tie: 0.892 vs 0.891, with the +0.001 coming from one scan (fx3, F2).
   - Without nudging and with a perfect score, DV beat the colony: 0.930 vs 0.900 (fx11 E2, F20).
   - Nudging creates outlines that are not in the candidate list, so DV cannot reach them; that is the only route by which NIC could add value here.
   - **Discussion only (development data): a possibility, not a shown result.**
5. **Fixes that did not help:**
   - consensus output (F20 E3);
   - the cautious score κ (F20 E4, F4);
   - leave-one-hospital-out tuning, which hurt BIDMC (F9);
   - per-slice precision-model variants (F12).
6. **A richer search does not fix it: UA-MOACO (F24 rules, F25 result; development, 76 shifted scans, 64 of them post hoc, LOHO).**
   - **Setup:** an uncertainty-aware multi-objective colony chooses the settings of a surrogate that DV solves exactly. The objectives are F, a lower-confidence score, 3D appearance coherence and anatomy. A learned selector picks from the Pareto archive or abstains to DV.
   - **The archive contains far better answers:** oracle (labels) 0.879 vs DV 0.831.
   - **A label-free choice gains little:**
     - the selector +0.003 [−0.010, +0.015]; the registered rule D1 (+0.01) was not met;
     - the fixed best-J_sc pick +0.008 [+0.002, +0.015], exploratory.
   - **Why:** the new appearance signal separates false from true end slices with AUC 0.720, no better than V1's μ (0.736).
   - **What it did change:**
     - false slices 5.6 → 3.4 per scan;
     - HD95 9.8 → 8.0 mm;
     - a calibrated per-outline error model holds 0.64 coverage at five new hospitals (nominal 0.68; ensemble spread 0.29).
   - **Search side:**
     - the colony's front beats random θ (HV +0.050) and the exhaustive 8,100-θ grid (+0.033, 27× fewer decodes, by decoding around its own archive members);
     - Dice ties with both.
   - **Use:** a short subsection or supplement, labelled development and post hoc. Prostate158 was not run (F25), so no test number exists.

## 8. Discussion (≈1 page)

- **A guideline for NIC users:**
  - if the objective decomposes along a chain (here, slices), use an exact solver;
  - put NIC on the black-box, non-decomposable parts;
  - expect NIC gains only when the fitness is accurate.
- **Why the ant colonies are fast but not best:** the heuristic p̂ does most of the work. Removing it costs 0.043; removing pheromone costs 0.003 (F16). This explains both the early-budget lead and the late plateau.
- **Why prompt search adds nothing:**
  - the prompt space is nearly saturated: the best set tried is only 0.009 above the colony's choice;
  - DV already has MedSAM2's fair outline among its candidates (F22).
- **Clinical angle:** HD95 drops from 16.9 mm (MedSAM2 fair) to 9.4 mm (DV). **[fixed]** The Dice gain over MedSAM2 is largest at I2CVB (+0.123), a never-used hospital, but smallest at UCL (+0.014), the other never-used hospital.
- **The judge as a failure flag** (num §5) stays useful even where it fails as an optimisation target.

## 9. Limitations (write them all)

1. **One organ** (prostate) and one MRI sequence. The 3-organ AMOS CT experiment (Phase 2) could not answer the multi-organ question, because the organs never touch.
2. **MedSAM was pretrained on all six prostate sources** (log #3). MedSAM2's training list is not public.
3. **Data reuse:** the development scans were used many times, and the held-out scans were seen once before (E1, old method).
4. **No 3D foundation-model baseline** (e.g. SAM-Med3D). Adding one now would be a declared extra look at the test set; it changes none of our settings.
5. **Tuning:** fx8's settings were tuned with V0; fx10a was re-tuned with V1 on weakened RUNMC (F18 amendment 2).
6. **Weakened RUNMC copies** are synthetic damage and were too easy for tuning (F4, F9).
7. **Budgets:** 1000 evaluations for outline choice, 30 MedSAM2 runs for prompts. Other budgets could change the ranking; the anytime curves show how much.

## 10. Conclusion (≈0.3 page)

- A label-free surrogate Dice solved exactly beats MedSAM2 at new hospitals: +0.066 on 64 unseen scans.
- In a fair benchmark, NIC methods do not beat the exact solver. Ant colonies lead at low budget; SA leads at the full budget.
- The next gain will come from a better fitness, not a better optimiser.

---

## Appendix A: every experiment, all branches

**What each branch holds:**
- `main`: no experiments (DVC pointer only).
- `phase-1-proposal`: the proposal and the week-7 notebooks, identical to those on `phase-2`.
- `failed-experiments`: plans only (X0, E2–E9); nothing was run.
- `phase-2`: Phase 1–2, AMOS, v1.1, v1.2, v1.3 and E1.
- `fixes`: fx1–fx12 and fx10.

### A1. Phase 1 and Phase 2 (`phase-2`)

| Experiment | What | Data | Key numbers | Outcome |
|---|---|---|---|---|
| Phase 1 proof of concept | U-Net boxes → MedSAM → best box / DP / random / MMAS | 6 scans | proposer 0.497, DP 0.496, MMAS 0.500, perfect boxes 0.904 | concept works; boxes are the limit |
| Week-7 baseline | local fitness only | development | DP 0.603, MMAS 0.602, perfect choice 0.650, perfect boxes 0.888; candidate recall 0.53 | colony = DP |
| Step 1 | U-Net retrained (0.6 mm, augmentation), MedSAM embeddings cached | 92 scans | U-Net RUNMC 0.870, BIDMC 0.356 | adopted |
| Step 2 | first comparison | development | ours 0.665, DP 0.666, MMAS 0.671 | tie (false U-Net slices) |
| Step 3 | keep the largest 3D blob | development | ours 0.700, DP 0.698, perfect choice 0.773 | adopted |
| Step 4 | 10 score fixes | development | none raised Dice; MedSAM confidence 0.788 outside vs 0.851 inside the gland | settings frozen |
| Step 5 | final Phase 2 comparison | held-out 74 | ours 0.751, MMAS 0.747, SA 0.746, DP 0.744, GA 0.742, PSO 0.711, perfect choice 0.828 | best, but small margins |
| Step 6 | doctor corrections, failure flags, "why not DP" | held-out 74 | corrections: ours 0.796, DP 0.791 (p 0.53); pheromone flag 0.29 vs lowest-confidence flag 0.34 | no colony-specific advantage |
| Step 7 | ablations | held-out 74 | no DP seed 0.746; no nudging 0.748; Ant System 0.749 | DP seed and nudging kept |
| AMOS S1/S2 | 3 CT organs, independent vs competing colonies | AMOS 10 | 0.916 = 0.916; DP 0.914 | multi-organ question not answerable |

### A2. v1.1 (`phase-2`, `docs/V11_LOG.md`)

| Experiment | What | Key numbers | Outcome |
|---|---|---|---|
| A1 | leakage check | all six prostate sources are in MedSAM's training data | Prostate158 added (log #3, #20) |
| B1 | nnU-Net 2D, 5 folds, RUNMC only | out-of-fold 0.916; development 0.600 (BIDMC 0.346) | adopted as proposer (log #14–24) |
| B2 | touching organs (WORD / AMOS) | pancreas–duodenum overlap 17.5 % | deferred to the journal version (log #13) |
| B3 | MedSAM2, one box on the middle slice | true box 0.836; fair 0.666 | baseline (log #22, #25) |
| Gate 1 | rules written before the run | gap 0.287 | passed (log #26) |
| C1 / C2 | wider candidates, learned score | C2 perfect choice 0.771; C1 on development 0.627 vs old 0.683 | C1 not adopted (log #27–28) |
| C1 v2 | scan-relative features | Spearman 0.809 vs 0.668; DP 0.671 vs 0.683 | not adopted (log #29–30) |
| C6 | candidate sets × judges; all methods | C2+ perfect choice 0.885; ours 0.741 > DP 0.729 > GA 0.699 > SA 0.694 > MedSAM2 0.666 > PSO 0.644 > random 0.638 | Gate 2 passed (log #32–33) |
| B4 | prepare Prostate158 | 158 exams | done (log #34–38) |
| **E1** | final test, run once | held-out 74 / Prostate158: ours 0.713 / 0.759; DP 0.700 / 0.784; MedSAM2 0.719 / 0.725; nnU-Net 0.618 / 0.607; MedSAM + box 0.555 / 0.548 | Gate 3 passed (log #47, num §1) |
| C7 | 36 judge variants | best +0.024 on development; −0.010 leave-one-hospital-out | not adopted (log #41–42) |

### A3. The surrogate-Dice line before fixes (`phase-2`, `prostate/v1.1/Ahmed_notebooks/`)

| Experiment | Key numbers | Outcome |
|---|---|---|
| v1.2 | colony 0.724 vs old 0.760; precision AUC 0.637 | NO-GO |
| v1.3 | v1.3 0.717, Dinkelbach 0.718, old 0.759; AUC 0.721 vs stability 0.710; BIDMC 0.345 vs 0.548 | NO-GO |
| Formula check (true precision, 28 scans) | colony with nudging 0.851 > Dinkelbach 0.834 > perfect choice 0.831 | Phase 2 setup only; a tie in the final pipeline (fx3: 0.892 vs 0.891) |

### A4. Fixes (`fixes`, `fixes/FIXES_LOG.md`)

| Notebook | Entry | What | Key numbers | Outcome |
|---|---|---|---|---|
| fx2 | F2 | nnU-Net plateau check | gain per fold ≤ 0.0013 | plateau confirmed (PASSED) |
| fx3 | F2 | formula check in the v1.1 pipeline (true precision) | ours 0.892, Dinkelbach 0.891, perfect choice 0.885 | tie with the exact method |
| fx1 | F4 | new score, score gate, hybrid | DV new 0.785 vs old DP 0.730; hybrid 0.782; p̂ AUC 0.841 vs stability 0.720 | score gate NOT PASSED (check i: 6/12); Rule 3 NOT PASSED |
| fx5 | F7 | MedSAM2 prompt colony | colony 0.759 vs MedSAM2 fair 0.666: +0.093 (PASSED); vs random search +0.001 (NOT PASSED) | – |
| fx2b | F8 | nnU-Net domain gap | 0.916 → 0.595; BIDMC 0.346 | – |
| fx4 | F9 | C3, LOHO tuning, equal tuning, diagnostics | DV 0.792 (RUNMC settings) / 0.786 (LOHO); exhaustive-extent DV (LOHO) 0.772 **[fixed]**; hybrid 0.774; DV with true precision **0.914**; HD95 DV 11.5 vs old DP 17.3 mm | primary and secondary gates NOT PASSED |
| fx6 | F10 | stronger nnU-Net (DA5) | 0.674 vs 0.595 | PASSED; BIDMC not fixed |
| fx7 | F11–F12 | precision-model variants (CPU) | V1 regret −19 %, but the gain disappears when outlines are chosen the way the fitness chooses | V0 kept; flawed measure admitted |
| fx9 | F15 | larger prompt search | colony 0.831 vs random 0.827 (NOT PASSED); vs MedSAM2 fair +0.033 | – |
| fx8b | F16 | ablation, robustness, V0 vs V1 | only the heuristic matters; nudging −0.019; V1 +0.014 | V1 adopted |
| fx8 | F17 | 8 NIC algorithms, no DP/DV | SA 0.796 > ACS 0.775 ≈ ACO 0.772; BIDMC perfect choice 0.879 | N1 NOT PASSED; N4 PASSED |
| fx10_0 | F20 | DA5 maps for the 64 test scans | no Dice printed | done |
| fx11 | F20 | DV vs NIC, noise study, consensus, κ | DV 0.812 ≈ SA 0.814 > ACO 0.797; 0 % of NIC runs above DV's F | E3, E4 not adopted |
| fx12 | F22 | prompt colony + DV hybrid | hybrid 0.830 vs DV 0.812 (R1 PASSED, Holm p 0.24); colony ≈ random (R3 NOT PASSED) | hybrid chosen for the test |
| **fx10a / fx10b** | fx10 report | **one-shot test, 64 scans** | Tables 1–3 above | T1, T4, T7 PASSED; T2, T3, T5, T6 NOT PASSED |
| ua0 / ua1 (`ua-moaco`) | F24, F25 | UA-MOACO development, 76 shifted scans (64 post hoc), LOHO | selector − DV +0.0031 [−0.0102, +0.0145]; fixed pick +0.0080; archive oracle 0.879 vs DV 0.831; coverage 0.636; HV vs random θ +0.050 | D1 NOT MET; D2–D4 MET; ua2 (Prostate158) not run |

## Appendix B: mistakes found and corrected (for the supplement; shows rigour)

| Mistake | Entry | What was done |
|---|---|---|
| fx5's judge gave MedSAM2 outlines stability 0 and predicted IoU 0 | F5 | fixed before the run |
| fx6 trainer crash (`KeyError: 'args'`) | F6 | fixed and rerun |
| Weakened RUNMC copies too easy for tuning | F4, F9 | noted as a limit |
| LOHO tuning was noise and hurt BIDMC | F9 | dropped |
| fx7's regret measure ignored outline area, so V1's pass was spurious | F12 | V1 rejected there; it later passed a proper 3D test (F16) |
| fx8 memory stall: nudged outlines were never freed | F15 | `trim` fix; results unchanged |
| The fx10 test was designed before fx11 / fx12 | F18 amendments 1–2 | held, then frozen before any test result |

## Appendix C: figures to make

1. **Pipeline diagram:** proposer → candidates → p̂ → DV / NIC → 3D mask.
2. **Qualitative figure:** one good and one hard test scan (BIDMC), showing MedSAM2 fair vs DV vs ground truth.
3. **Critical-difference diagram:** `cd_diagram_test.png`.
4. **Anytime curves:** `anytime_test.png`.
5. **Noise robustness:** Dice vs σ for each method (F20 E2, development).
6. **Over-optimisation:** F vs Dice for nudged vs plain ACO, and the old judge's rank reversal (num §6).

## Open items before submission

1. Compute E1's old pipeline on the **same 64 test scans**, from the E1 per-run CSVs. **[resolved]** Both are true: no new experiment ran on `failed-experiments`, but it holds read-only copies of E1's results in `new_experiments/results/old_e1/part1–3/` (`e1_runs.csv`, `e1_scans.csv`).
2. ~~Define the Smooth term and Ĝ precisely~~ (done in 4.2 of this copy).
3. Make the per-hospital tables from `fx10a_methods.csv` / `fx10b_methods.csv`.
4. Decide on a SAM-Med3D baseline (optional, declared as an extra look at the test set).
5. Prepare the code release, the list of notebooks, and the data and model licences.
6. Full draft: `new_paper/paper/main.tex` (see its README); corrected to match this copy.
7. Choose the venue:
   - *Soft Computing* or *Neural Computing and Applications* (Springer journals);
   - or EvoApplications (Springer LNCS) for a shorter version.
8. Decide whether UA-MOACO (§ 7 item 6, F25) goes in the main text as one subsection or in the supplement only. It is development evidence and must be labelled post hoc either way.

---

## Review notes (13 December 2026)

**Checked against the fx10 result files** (`new_paper/outputs/fx10*_outputs/`, `fx10_report_output/`) and `fixes/FIXES_LOG.md`.
- **Correct as written:**
  - Table 1 (all Dice and HD95 values);
  - Table 2 (Dice, anytime, ranks, F − F_DV);
  - the T5 table;
  - Table 3;
  - T1–T7;
  - the never-used-hospital column;
  - the fx11 noise numbers;
  - the fixes appendix (except fx4, below).

**Changes in this copy:**
1. **7.3:** on test, box nudging lowered both F and Dice (it is not "higher F, lower Dice").
2. **7.4 and C4:** the "colony beats the exact method with the true precision" result was the Phase 2 setup only. In the final pipeline it was a tie (fx3), and without nudging DV won (fx11 E2).
3. **C4, Table 1, 7.1:** "DV, true precision" is the true score (true precision and true volume). The 0.097 gap is perfect choice − DV; DV-true − DV is 0.098.
4. **4.1:** C3 has about 15.4 candidates per slice (11.3 was C2+ in fx1).
5. **4.2:** Ĝ is a volume, not an area. Smooth is defined from the code.
6. **8:** the gain over MedSAM2 is largest at I2CVB but smallest at UCL.
7. **Appendix A4, fx4:** 0.772 is exhaustive-extent DV (LOHO), not DV.
8. **Protocol:** the shard notebooks printed a precision-model AUC on the test scans (no Dice).
9. **Wording:** "preregistered" → "pre-specified / rules in a dated log". There was no public registry.

**Added from the test files (recomputed):**
- DV − MedSAM2 fair = +0.066 [+0.046, +0.087], 57/64 (the same as the hybrid);
- DV − nnU-Net DA5 = +0.086 [+0.046, +0.131], 48/64;
- DV − MedSAM + DA5 box = +0.134 [+0.094, +0.178], 56/64;
- without − with nudging = +0.015 [+0.011, +0.019], 57/64;
- the per-hospital DV − MedSAM2 table.

**Resolved:** the E1 per-run CSVs are on `failed-experiments` in `new_experiments/results/old_e1/part1–3/` (open item 1).

**Slips fixed after the review:** Ĝ scale source (F9, not F4); one remaining "preregistered" in 4.2; Appendix A3's formula-check outcome now matches 7.4.

