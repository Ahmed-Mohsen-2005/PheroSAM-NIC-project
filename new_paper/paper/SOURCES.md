# Where every part of the paper comes from (`main_reviewed.tex`)

*13 December 2026. `main_reviewed.tex` is a reviewed copy of Ahmed's `main.tex` (draft 1). Since then `main.tex` has become draft 2, the IEEE two-column version; part E below covers it. This file lists:*
1. *what was changed, and why;*
2. *for every part of the paper, the notebook that produced it and the file where the numbers can be checked.*

*All 285 decimal numbers in `main_reviewed.tex` were matched by script against the sources below, and the test numbers were also recomputed from the raw per-run files.*

---

## A. What was changed (main.tex → main_reviewed.tex)

| # | Where | Before | After | Why |
|---|---|---|---|---|
| 1 | Abstract | "64 prostate MRI scans from **five unseen hospitals**" | "64 unseen prostate MRI scans from five hospitals not used for training (two of them never used during development)" | BMC, BIDMC and HK also supplied the 12 development scans; only the scans are unseen |
| 2 | Introduction, ¶2 | nnU-Net "0.595 … and 0.346" | "0.600 … and 0.346 (5-fold ensemble)" | 0.595 is the single-fold mean, 0.346 the ensemble; now both are the ensemble (F8) |
| 3 | Contributions | 5 contributions (C1–C5) | **3 contributions**: (1) surrogate Dice + DV beats MedSAM2; (2) fair benchmark, no NIC beats DV; (3) the fitness is the bottleneck. They are repeated as "First / Second / Third" in the conclusion | Makes our contribution clear; the old C3 merged into 2, the old C4 and C5 into 3 |
| 4 | Contribution 1 | only vs MedSAM2 | adds vs nnU-Net (+0.086) and vs MedSAM + proposer box (+0.134) | recomputed from the fx10a per-scan files |
| 5 | §3.2 Protocol | test-notebook AUC "0.905–0.909" | "0.905–0.932 over the five test notebooks" | the values printed in the 5 shard notebooks are 0.905–0.932 |
| 6 | §3.2 Status of the test data | I2CVB / UCL "never used in any experiment, not even for development" | "never used to develop the present method" | the old pipeline (E1) did run on them once |
| 7 | §4.1 Candidates | "four sources" | the full list, with "including" (nnU-Net folds, old U-Net, MedSAM2 outlines and boxes, neighbours, location) | the C3 code has more sources than four |
| 8 | §4.1 Fallback window | "raised the best achievable Dice on BIDMC to 0.879" | "together with the stronger proposer (DA5) … from 0.818 to 0.879" | 0.879 came from DA5 + fallback together (F17 N4) |
| 9 | §4.2 Features | position "relative to the lead map" | "relative to the gland extent indicated by MedSAM2" | in the code (`pos_c`, `out_c`) it is relative to MedSAM2's extent (c0, c1) |
| 10 | §4.3 DV | "one contiguous run **of at least two slices**" | "one contiguous run of slices without gaps" | `dv_idx` has no minimum length; the 2-slice minimum (`MIN_LEN`) only applies to the exhaustive-extent variant |
| 11 | §4.3 DV | "the **pairwise** rewards … after scaling by the current denominator" | "the per-slice terms are divided by the current denominator and the pairwise smoothness rewards are added unscaled" | that is what the code does (`U = (2p − λ)·area / Dk`; `T = w_s/(L+1)·IoU`) |
| 12 | §4.3 DV | "A DV solve takes milliseconds" | "well under a second (0.2 s per scan on average in our development runs)" | fx4: DV 0.202 s mean per scan (`fx4_outputs/.../methods_per_run.csv`) |
| 13 | §4.4 Optimisers | "All optimisers search the same space" | adds: the optimisers' space is larger (it allows gaps inside the gland); DV is exact only over gap-free selections, and still nobody beat it | `allowed_lists` vs DV's before / inside / after states |
| 14 | §4.4 PSO / DE / CMA-ES | "… plus box offsets" | "(plus four box offsets per slice in the refinement variant, which was not used in the test)" | the test ran without refinement (`refine=False`) |
| 15 | §5 step 4 | "A hybrid … tied DV (0.774 vs 0.772)" | "A hybrid … (the colony chooses the extent, DV fills it) tied DV (0.782 vs 0.785)" | 0.772 was exhaustive-extent DV, while DV itself was 0.786 in fx4; fx1's numbers are the correct pair (F4) |
| 16 | §6.1 per hospital | on BIDMC, "ACS and the MedSAM2-only colony beat DV" | adds ACO (0.821) | ACO also beats DV on BIDMC (0.821 vs 0.808) |
| 17 | §6.2 T4 | "the continuous encodings also took 4–9 times longer" | "without refinement (as in the test) all optimisers are fast: 0.5–2 s per run; in the development race with refinement …" | on the test they are not slower (fx10a `seconds` column) |
| 18 | §6.2 Box refinement | "since each move spends evaluations on new MedSAM outlines" | "probably because its evaluations are spread over new box positions" | the reason is a guess, now worded as one |
| 19 | §8 Practical value | "adds milliseconds" / "roughly halved the HD95" | "well under a second" / "almost halved the mean HD95 (16.9 to 9.4 mm)" | as #12; 9.4 / 16.9 = −44 % |
| 20 | §10 Conclusion | one paragraph | "We made three contributions. First … Second … Third …" | the contributions are visible again at the end |

**Unchanged and correct** (checked):
- all test tables (Tables 2, 3, 4);
- the ablation, learned-vs-true and noise tables (Tables 1, 5, 6);
- all phase-2 numbers (checked in the sources listed in part C);
- the appendix inventory (its "C6: best choice 0.775 → 0.885" is right; `numbers.md` §7).
- the ablation table's 0.004 for the Ant System update (computed from unrounded values in F16).

---

## B. The final test (the main results): which notebook gave what

**The test was split over five GPU notebooks and one report notebook.** All six run notebooks have code identical to the frozen versions in `fixes/notebooks/`; only the `SHARD` line differs between copies.

| Run notebook (`new_paper/notebooks/`) | Frozen code | What it computed | Output folder (`new_paper/outputs/`) |
|---|---|---|---|
| `fx10-0-test-proposer-runned.ipynb` | `fx10_0_test_proposer.ipynb` | the 64 test scans (list and check), DA5 nnU-Net maps for them | (Kaggle output `fx10_da5/`, used as input) |
| `fx10a-runned.ipynb` (shard 0, 32 scans) | `fx10a_nic_test.ipynb` | DV, 8 NIC optimisers × 5 seeds, ACO with refinement, all references | `fx10a_outputs/first_run_shard/results(1)/fx10_nic/` |
| `fx10a-runned-2.ipynb` (shard 1, 32 scans) | same | same | `fx10a_outputs/second_run_shaed/results (1)/fx10_nic/` |
| `fx10b-prompt-test-shard0.ipynb` (shard 0, 22 scans) | `fx10b_prompt_test.ipynb` | the hybrid (prompt search + DV) × 4 optimisers × 3 seeds, the MedSAM2-only prompt colony, references | `fx10b_outputs/fx10b_shard2/results(3)/fx10_prompts/` ⚠ |
| `fx10b-prompt-test-shard1.ipynb` (shard 1, 21 scans) | same | same | `fx10b_outputs/fx10b_shard1/results(2)/fx10_prompts/` |
| `fx10b-prompt-test-shard2.ipynb` (shard 2, 21 scans) | same | same | `fx10b_outputs/fx10b_shard0/results(1)/fx10_prompts/` ⚠ |
| `fx_10_report.ipynb` (CPU) | `fx10_report.ipynb` | merges all shards; rules T1–T7; tables; both figures | `fx10_report_output/results/fx10_report/` |

⚠ **Folder names vs shards:** folder `fx10b_shard0` holds shard 2, and folder `fx10b_shard2` holds shard 0. The shard number inside the files (`shard_k_info.json`, `*_s{k}.csv`) is the correct one, and the report used those, so the results are not affected. Renaming the folders would avoid confusion.

### Paper parts that come from the final test

| Paper part | Numbers | Notebook | File to check |
|---|---|---|---|
| **Abstract**, sentences 6–9 | 0.835 vs 0.769, +0.066 [0.046, 0.087], 57/64; 0.807 vs 0.727; 0.3 %; +0.020, 58/64; 0.933 | `fx_10_report` (from fx10a + fx10b) | `fx10_report/summary.md`, `fx10b_comparisons.csv` |
| **Introduction ¶2–3** | MedSAM + box 0.702; best choice 0.932 | `fx10a` shards → report | `fx10a_methods.csv` |
| **Contribution 1** | +0.066 / 57 of 64; +0.086 (nnU-Net); +0.134 (MedSAM + box) | `fx10a` shards (per-scan references) | recomputed from `references_per_scan_s0/s1.csv`: DV − nnU-Net DA5 +0.086 [0.046, 0.131], 48/64; DV − MedSAM + DA5 box +0.134 [0.094, 0.178], 56/64 |
| **Contribution 2** | no NIC beats DV; discrete > continuous; colonies best at 200; SA best at 1000; refinement hurts | `fx10a` → report | `fx10_t6_nic_vs_dv.csv`, `fx10_rules.csv` (T4, T5), `fx10a_anytime.csv` |
| **Contribution 3** | 0.933 vs 0.835 | `fx10a` → report | `fx10a_methods.csv` (row "DV, true score (labels)") |
| **§3.1 Data, test split** | 74 → 64; BMC 24, I2CVB 17, UCL 11, BIDMC 6, HK 6 | `fx10-0-test-proposer-runned` (prints the excluded 10 and the 64) | that notebook's output, cell "Final test scans" |
| **§3.2 Protocol, AUC printed** | 0.905–0.932 | the five shard notebooks (cells "Precision model V0" and "V1 model ready") | fx10a shard 0: 0.906 / 0.909; shard 1: 0.928 / 0.932; fx10b shard 0: 0.905 / 0.906; shard 1: 0.927 / 0.932; shard 2: 0.917 / 0.921 |
| **§4.1, 15.4 candidates per slice** | 15.4 | `fx10a` shards (Part A) | `fx10_nic/bank_scans.csv`, column `cands`, role `dev` (= the test scans in fx10) |
| **§4.4 Equal tuning settings** | ACO ρ 0.2, β 2; ACS q0 0.7, ρ 0.2; GA 20 / 0.05; SA 0.01 / 1e-4 | `fx10a` shards (equal-tuning cell; identical in both shards and to fx11) | `fx10_nic/equal_tuning.csv`, `shard_k_info.json` → `tuned` |
| **§4.3 / §6.2, "2,560 runs" and "0.3 %"** | 8 optimisers × 5 seeds × 64 scans; SA 0.00312 | `fx10a` → report | `fx10a_dv_check.csv` |
| **Table 2 (main, segmentation)** | every row | `fx10a` (DV, SA, references) and `fx10b` (hybrid, MedSAM2-only colony) → report | `fx10a_methods.csv`, `fx10b_methods.csv` (columns dice, never-used, hd95_mean, below_05) |
| **§6.1 text** | T1 +0.066 …; never-used 0.807 vs 0.727; I2CVB +0.123, UCL +0.014; +0.086, +0.134; 0 failures vs 5; HD95 16.9 → 9.4; thirds 0.868 / 0.927 / 0.855 vs 0.872 / 0.908 / 0.862 | `fx10a` → report | `fx10a_methods.csv` (third1–3, hd95_mean, below_05, per-hospital columns); per-hospital differences recomputed from `references_per_scan_s*.csv` |
| **Table 3 (per hospital)** | every cell | `fx10a` (DV, SA, ACS, ACO, references) and `fx10b` (MedSAM2-only colony) | `fx10a_methods.csv`, `fx10b_methods.csv` (columns BIDMC … UCL) |
| **Table 4 (NIC benchmark)** | Dice at 200 / 600 / 1000; ranks; F − F_DV; refinement 0.797 | `fx10a` → report | `fx10a_anytime.csv`, `summary.md` ("Friedman"), `fx10a_dv_check.csv`, `fx10a_methods.csv` |
| **§6.2 T6** | SA −0.010 [−0.015, −0.005]; ACO −0.023 [−0.032, −0.014] | report | `fx10_t6_nic_vs_dv.csv` |
| **§6.2 T4, T5** | +0.020 [0.015, 0.025], 58/64; ACO vs each | report | `fx10_rules.csv` |
| **§6.2 Budget matters** | ACS 0.813, ACO 0.800, SA 0.770 at 200; ranks 2.36 / 3.17 / 4.80; CD 1.50; runs 0.5–2 s | report; `fx10a` per-run files | `summary.md` ("Friedman", "Anytime"), `fx10a_methods.csv` (`seconds`) |
| **§6.2 Box refinement** | 0.797 vs 0.812; +0.015 [0.011, 0.019], 57/64; F 0.828 vs 0.846 | `fx10a` (arm "ACO with nudging (fx8 version)") | recomputed from `methods_per_run_s0/s1.csv` (dice, fitness) |
| **Figures 2 and 3** | CD diagram, anytime curves | report | `fx10_report/figures/cd_diagram_test.png`, `anytime_test.png` (copied to `new_paper/paper/figures/`) |
| **§6.3 Prompt search** | hybrid = DV (−0.000 [−0.002, +0.001]); ~6 prompt outlines; 0.835 / 0.835 / 0.835 / 0.834; +0.0007; best tried 0.844; MedSAM2-only 0.815, BIDMC 0.862 | `fx10b` shards → report | `fx10b_comparisons.csv`, `fx10b_methods.csv` (`prompt_outlines_used`) |
| **§7 Upper limits (test)** | 0.933, +0.098 [0.082, 0.115]; 0.932, +0.097 [0.082, 0.114] | `fx10a` / `fx10b` → report | `fx10b_comparisons.csv` (rows "DV, true score", "perfect per-slice choice"), `summary.md` (T7) |
| **§9 Limitations, §10 Conclusion** | 0.066, ≈0.1 | as above | as above |

---

## C. Development results and history: which notebook gave what

### Fixes experiments (`fixes` branch; rules and results in `fixes/FIXES_LOG.md`)

| Paper part | Numbers | Run notebook (`new_paper/notebooks/`) | Log entry |
|---|---|---|---|
| §1 ¶2, §5 step 5 (nnU-Net at home vs new hospitals) | 0.916; 0.600 (ensemble); 0.346 (BIDMC); loss 0.32 | `fx2b-domain-gap-runned.ipynb` | F8 |
| §5 step 5 (nnU-Net plateau) | each fold gained < 0.0014 | `fx2-nnunet_runned.ipynb` | F2 |
| §5 step 5 (stronger proposer) | DA5 0.674 vs 0.595 | `fx6-nnunet-strong-runned(1).ipynb` | F10 |
| §4.1 / §5 step 5 (fallback window) | 0.0 and 2.5 mL; BIDMC best choice 0.818 → 0.879 | `nic-fx8-rerun.ipynb` (N4 rule) | F13, F17 |
| §4.2 (switched-off terms) | 27 settings within 0.9118–0.9148 | `fx1_main_runned.ipynb` | F4 |
| §4.2 (κ chosen again = 0) | κ* = 0 | `fx11-reference-dv-nic-runned.ipynb` (E4) | F20 |
| §5 step 3 (formula check, final pipeline) | colony 0.892 vs exact 0.891 | `fx3_formula_runned.ipynb` | F2 |
| §5 step 4 (new fitness + DV) | DV 0.785–0.786 vs old DP 0.730; hybrid 0.782 vs DV 0.785 | `fx1_main_runned.ipynb` (0.785, 0.782); `fx4-main-v2-runned.ipynb` (0.786) | F4, F9 |
| §5 step 4 (precision AUC) | 0.857 vs 0.747 | `fx4-main-v2-runned.ipynb` | F9 |
| §5 step 4 / §7 (true precision, development) | DV 0.914 | `fx4-main-v2-runned.ipynb` (score diagnostic) | F9 |
| §4.3 (DV time) | 0.2 s per scan | `fx4-main-v2-runned.ipynb` | `new_paper/outputs/fx4_outputs/results/fx4_main/methods_per_run.csv` (`seconds`, method DV: mean 0.202) |
| §5 step 6 (8-optimiser race without DV) | SA 0.796, ACS 0.775, ACO 0.772, GA 0.769, PSO / DE / CMA-ES 0.721–0.734, random 0.651 | `fx8-nic-comparison-runned.ipynb` + `nic-fx8-rerun.ipynb` (resumed) | F17 |
| §5 step 6, **Table 1 (ablation)** | 0.772 / 0.769 / 0.730 / 0.769 / 0.792; ranks; Friedman p 1.2e-6, CD 1.76 | `fx8b-nic-ablation-runned.ipynb` (N2) | F16 |
| §5 step 6 (V1 adopted) | +0.014 [0.001, 0.036] | `fx8b-nic-ablation-runned.ipynb` (V0 vs V1) | F16 |
| **Table 5 (learned vs true fitness)** | all rows | `fx8b-nic-ablation-runned.ipynb` (N3) | F16 |
| §5 step 7 (DV vs NIC, development) | DV 0.812, SA 0.814, ACO 0.797; consensus and cautious score no help | `fx11-reference-dv-nic-runned.ipynb` (E1, E3, E4) | F20 |
| **Table 6 (noise study)**, §7 robustness | all cells; V1 error std 0.326, correlation 0.710 | `fx11-reference-dv-nic-runned.ipynb` (E2) | F20 |
| §5 step 7 / §6.3 (prompt search, development) | fx5 +0.093 / +0.001; fx9 +0.033 / +0.004 | `fx5_prompt_search_runned.ipynb`; `fx9-prompt-search-large-runned.ipynb` | F7; F15 |
| §5 step 7 (hybrid, development) | +0.018 over DV, chosen for the test | `fx12-prompt-dv-hybrid-runned.ipynb` | F21 (rules), F22 (results) |
| Appendix row "Precision-model variants (fx7)" | gain disappeared | `fx7_precision_model_runned.ipynb` | F12 |
| §3.1 test split, §3.2 one-shot protocol | 64 scans; rules frozen before the test | `fx10-0-test-proposer-runned.ipynb`; rules only | F18 + amendments 1–2, F20 |

### Before the fixes (`phase-2` branch; read only to check these numbers)

| Paper part | Numbers | Source on `phase-2` | Produced by |
|---|---|---|---|
| §1 ¶1 (MedSAM2 with the true box) | 0.836 | `docs/paper/numbers.md` §7 (`docs/V11_LOG.md` entries 22, 25) | v1.1 task B3 notebook |
| §5 step 1 (first colony, judge) | 0.700 vs 0.698 (development) | `docs/PheroSAM-3D — Phase 2 findings (Steps 1–7).md`, Step 3 | Phase 2 Step 3 notebook |
| §5 step 1 | 0.751 vs 0.744 (74 held-out); corrections 0.796 vs 0.791, p = 0.53 | same file, Steps 5–6; `numbers.md` §8 | Phase 2 Steps 5–6 |
| §5 step 2 (E1, the first final test) | 0.713 / 0.759; MedSAM + box 0.555 / 0.548 (+0.158 / +0.212); MedSAM2 0.719 / 0.725; DP 0.784 on Prostate158 | `numbers.md` §1–2 | `prostate/v1.1/results/v11_e1_analysis_results.ipynb` |
| §5 step 2 (rank reversal) | the 7 optimisers' judge ranking is the exact reverse of their Dice ranking on Prostate158 | `numbers.md` §6 (fitness and Dice per optimiser) | same E1 analysis notebook |
| §5 step 2 / §8 (failure flag) | AUC 0.827 / 0.859 | `numbers.md` §5 | same |
| §5 step 3 (v1.2 / v1.3) | precision AUC ≈ 0.72; collapse on BIDMC; true-precision check 0.851 / 0.834 / 0.831 (28 scans) | `numbers.md` §9; `prostate/v1.1/Ahmed_notebooks/FITNESS_V2_failure_report.md`, `FITNESS_V3_v13_report.md` | Ahmed's v1.2 / v1.3 notebooks |
| Appendix, "Proof of concept" | colony 0.500, DP 0.496, perfect boxes 0.904 | `prostate/phase1/phase1_proof_of_concept.ipynb` (results table) | Phase 1 notebook |
| Appendix, "Baseline (local fitness)" | colony 0.602, DP 0.603 | `docs/PheroSAM3D_week7_results_explained.md`, `docs/HANDOFF.md` | week-7 notebook |
| Appendix, "Phase 2 comparison" and ablations | SA 0.746, GA 0.742, PSO 0.711; no DP seed 0.746; no refinement 0.748 | Phase 2 findings, Steps 5 and 7 | Phase 2 Steps 5, 7 |
| Appendix, "Candidate sets (C6)" | best choice 0.775 → 0.885; colony 0.741 > DP 0.729 | `numbers.md` §7 (`V11_LOG` entry 33) | v1.1 C6 notebook; reproduced in `fx3_formula_runned.ipynb` (F2: DP 0.729, ours 0.741) |
| Appendix, "nnU-Net proposer (B1)", "MedSAM2 baseline" | 0.916 / 0.600; 0.836 / 0.666 | `numbers.md` §7 | v1.1 B1 and B3 notebooks |
| §9 Limitations (MedSAM pretraining; AMOS) | — | `numbers.md` §7 (A1); Phase 2 findings (AMOS) | v1.1 A1; Phase 3 AMOS |

---

## E. The IEEE version (`main.tex`, draft 2)

*13 December 2026. `main.tex` is now the IEEE two-column paper (`IEEEtran`). It has all of the corrections in part A except #3: it keeps six contributions (C1–C6) where this copy has three; the team still has to choose.*

**Further corrections made in draft 2 after checking against the sources:**

| Where | Correction | Source |
|---|---|---|
| Appendix / Table 1, C6 | perfect choice **0.775** → 0.885 (draft 2 had 0.771 for a while) | `numbers.md` §7, `V11_LOG` entry 33 |
| §5 stage 3, inventory | hybrid ACO-DV **0.782 vs DV 0.785** (fx1); draft 2 had 0.774 | F4 |
| §5 stage 4, ablation | removing the MMAS limits costs **0.004** (from unrounded values; 0.772 − 0.769 of the rounded values looks like 0.003) | F16 table |
| Figure and table captions | I2CVB and UCL "never used **to develop the present method**", not "in any experiment" (E1 ran on them once) | part A #6 |
| Conclusion | "64 unseen scans from five hospitals", not "unseen hospitals" | part A #1 |
| Discussion | the new fitness as a failure flag is a possibility; it was not tested | – |
| NIC table | DV time 0.2 s per scan is marked as a development measurement | fx4 `methods_per_run.csv` |

**Review fixes (13 December 2026, 14 text changes, no new runs):**

| Fix | Change | Source |
|---|---|---|
| T1 | Rule T1 was written for the hybrid; the paper now says so, and that DV's comparisons were computed after the test | `summary.md` line "T1 hybrid colony − MedSAM2 fair 0.0656 [0.0464, 0.0871], 57" |
| Judge vs Dice ranking | "exactly the reverse" → Spearman 0.50 (held-out) / 0.07 (Prostate158) over 9 optimisers; reversed for 7 of them, one tie | `numbers.md` §6 on `phase-2` |
| fx1 hybrid | "tied DV" → slightly worse, −0.003 [−0.006, −0.001], 4 of 12 | F4 table |
| DV vs ACO (fx11) | "beat" → ahead, +0.016 [−0.004, +0.031], 11 of 12, not significant | F20 |
| Features | area relative to this scan's median MedSAM2 area; adds `m2_on` and `stab_rank` | fx11 / fx10a code (`area_ref`, `P.ref_area`, `m2_on`, `stab_rank`) |
| SA | best mean rank at 1000, not significantly better than ACS (rank gap 1.19 < CD 1.50); geometric cooling over the full budget | `summary.md`; `fx10a` code (`T = SA_T0 * (SA_T1/SA_T0) ** (k/(steps-1))`) |
| Hospitals | scans better per hospital; hospital-weighted mean +0.057; CIs [0.048, 0.084] (resampled within hospitals) and [0.027, 0.099] (whole hospitals resampled), 10,000 resamples, seed 0 | recomputed from `references_per_scan_s0/s1.csv` |
| Limitations | four new items: continuous encoding, SA schedule, unequal search spaces, hand tuning; E1 had seen the held-out scans | – |
| Names | "ACO (ours)" → "ACO (MMAS)" in text, table and figures | – |
| Novelty | one sentence: DV is classical; the surrogate-Dice formulation and the study are new | – |
| Abstract, title | 239 words; title says "prostate" and "hospital shift" | – |

**Second review round (13 December 2026):**

| Fix | Change | Source |
|---|---|---|
| Hospital-weighted mean | +0.057 now has its own CI [0.041, 0.073] (resampling within hospitals, 10,000 resamples, seed 0); [0.048, 0.084] and [0.027, 0.099] stay with the pooled +0.066 | recomputed from `references_per_scan_s0/s1.csv` |
| v1.2 / v1.3 row | two different AUCs: v1.2 empty-slice AUC 0.637 (18 training scans, out of fold), v1.3 on/off-prostate AUC 0.721 vs stability 0.710 (28 scans) | `PROJECT_SUMMARY_FOR_TEAM.md` §7.2 and `numbers.md` §9 on `phase-2` |
| "Seven optimisers" | "the seven strongest (all except PSO and random search)". `V11_LOG` does say "the 7 optimisers that start from DP or the best box", but that list includes DP and the best box themselves, so the old wording was inaccurate | `V11_LOG` E1 analysis entry; `numbers.md` §6 |
| `m2_on` | the share of MedSAM2's three runs that mark the slice (0, 1/3, 2/3, 1) | fx10a code: `m2_on = mean([x.area > 0 for x in m2])` |
| DV optimum | "over the gap-free selections of the candidate set" | – |
| Splits table | adds "Excluded: 10 (trained on by an earlier version)"; 30 + 12 + 64 + 10 = 116 | F18 |
| AMOS row (0.916 = 0.916; DP 0.914) | **verified**: mean Dice over liver, spleen and right kidney (10 development scans): independent colonies 0.916, competing colonies 0.916, DP 0.914 | `amos/phase3/results/amos_step2_competing_colonies_results.ipynb` on `phase-2`; `PROJECT_SUMMARY_FOR_TEAM.md` |
| Authors | names, Zewail City affiliation, e-mails; no funding | – |

**Draft 2's figures** are made by `new_paper/paper/make_figures.py` (run from the repository root):

| Figure | Data |
|---|---|
| `scatter_dv_medsam2`, `per_hospital`, `anytime`, `fitness_gap`, `refinement`, `cd_ranks` | raw test files: `fx10a_outputs/*/fx10_nic/methods_per_run_s*.csv`, `references_per_scan_s*.csv`, `fx10_report/fx10a_methods.csv`. The ranks are recomputed and match `summary.md` exactly (200: DV 1.55, ACS 2.36, ACO 3.17, SA 4.80; 1000: DV 2.14 … random 8.81) |
| `ablation`, `learned_vs_true` | F16 (fx8b N2, N3), copied into the script |
| `noise` | F20 (fx11 E2), copied into the script |
| `qualitative_middle.png`, `qualitative_bidmc03.png` | copied unchanged from fx10c (`fx10c_output/results(4)/fx10c_figures/figures/`, F23); its Dice check matched the test files for all 20 masks |

**Extra test numbers in draft 2** (all from `fx10a_methods.csv` / `fx10b_methods.csv`):
- HD95 median;
- false and missed slices per scan;
- greedy start 0.644;
- run time per optimiser (`seconds`);
- prompt set size and prompt outlines used.

---

## D. Still to do (not changed in this copy)
1. Authors, affiliations, declarations (marked TODO).
2. Check the 9 new references (Ahmed's README lists them).
3. Compile the file once (e.g. on Overleaf). The structure checks passed: braces balance, every environment closes, every `\cite` has a bib entry, every `\ref` has a label.
4. Figure 1 is a simple TikZ diagram. A qualitative figure (MedSAM2 vs DV vs ground truth on one good and one hard test scan) still has to be made.
5. Optionally, rename the fx10b output folders to match their shards (see part B).
