# Numbers sheet for the paper (single source of truth)

*Every number in `main.tex` must appear here with its source. Made 8 December 2026. "Analysis" = `prostate/v1.1/results/v11_e1_analysis_results.ipynb` (official E1 analysis, CPU run 5 Dec). Dice = mean 3D Dice per scan; stochastic methods averaged over seeds per scan.*

## 1. Final test (E1). Source: Analysis, main tables

| Method | Held-out (74) | Prostate158 (158) |
| --- | --- | --- |
| Perfect choice C2+ (oracle) | 0.903 | 0.912 |
| Perfect choice C2 (oracle) | 0.794 | 0.793 |
| DP | 0.700 | 0.784 |
| Best box | 0.694 | 0.775 |
| MMAS without nudging | 0.700 | 0.774 |
| Ours (MMAS + DP seed + ACO_R) | 0.713 | 0.759 |
| Ant System (+ DP seed, nudging) | 0.706 | 0.753 |
| GA | 0.692 | 0.740 |
| Simulated annealing | 0.703 | 0.727 |
| MedSAM2 alone (fair) | 0.719 | 0.725 |
| PSO | 0.642 | 0.662 |
| Random search | 0.636 | 0.661 |
| nnU-Net alone | 0.618 | 0.607 |
| MedSAM + nnU-Net box per slice | 0.555 | 0.548 |

Medians: held-out ours 0.771, MedSAM2 0.803, DP 0.763; Prostate158 ours 0.788, MedSAM2 0.799, DP 0.811.
HD95 median (mm): held-out ours 22.3, DP 25.1, MedSAM2 16.5, nnU-Net 11.1, MedSAM + box 11.4; Prostate158 ours 10.8, DP 10.8, MedSAM2 9.5, nnU-Net 12.0, MedSAM + box 12.2.
False / missed slices per scan: held-out ours 9.7 / 1.0, DP 10.4 / 0.6, MedSAM2 11.6 / 1.1, nnU-Net 2.5 / 4.4; Prostate158 ours 2.6 / 2.4, DP 2.8 / 2.0, MedSAM2 2.8 / 1.2, nnU-Net 0.9 / 4.8.
Jumps per scan: held-out ours 0.93, DP 0.31; Prostate158 ours 0.85, DP 0.33. Pieces: held-out ours 2.8, DP 2.2; Prostate158 ours 2.0, DP 1.6.
Evaluations: stochastic methods 600, except MMAS without nudging 248 (held-out) / 220 (Prostate158), early stop. Search time per run: ours 5.6 s / 5.0 s; DP < 0.01 s.
Seed SD of ours: 0.019 / 0.020.
Scans with Dice < 0.5 (from the per-scan printouts of the 4 part notebooks): held-out ours 7, DP 9, MedSAM2 8, nnU-Net 20, MedSAM + box 24; Prostate158 ours 9, DP 6, MedSAM2 19, nnU-Net 42, MedSAM + box 56.

## 2. Ours minus each method. Source: Analysis (paired bootstrap 95% CI, 10,000 resamples; Wilcoxon + Holm)

| Ours − | Held-out: diff [CI], Holm p, better/worse | Prostate158: diff [CI], Holm p, better/worse |
| --- | --- | --- |
| MedSAM + nnU-Net box | +0.158 [0.116, 0.204], <0.001, 65/9 | +0.212 [0.190, 0.235], <0.001, 154/4 |
| nnU-Net alone | +0.095 [0.052, 0.144], 0.007, 44/30 | +0.152 [0.129, 0.176], <0.001, 142/16 |
| MedSAM2 | −0.006 [−0.034, 0.023], 0.54, 25/49 | +0.035 [0.010, 0.061], 0.42, 76/82 |
| DP | +0.013 [−0.005, 0.032], 0.33, 31/21 | −0.024 [−0.041, −0.010], 0.005, 41/71 |
| MMAS without nudging | +0.013 [0.004, 0.024], 0.008, 33/14 | −0.015 [−0.024, −0.007], 0.003, 34/65 |
| Best box | +0.019 [−0.003, 0.043], 1.0, 41/33 | −0.015 [−0.029, −0.002], 0.42, 69/89 |
| Ant System | +0.008 [−0.001, 0.018], 1.0, 25/29 | +0.007 [−0.000, 0.013], 0.11, 60/44 |
| GA | +0.021 [−0.001, 0.045], 1.0, 41/33 | +0.020 [0.010, 0.030], <0.001, 100/58 |
| SA | +0.010 [−0.008, 0.032], 1.0, 36/38 | +0.032 [0.021, 0.044], <0.001, 100/58 |
| PSO | +0.071 [0.050, 0.093], <0.001, 63/11 | +0.098 [0.082, 0.114], <0.001, 140/18 |
| Random search | +0.078 [0.060, 0.096], <0.001, 65/9 | +0.099 [0.086, 0.112], <0.001, 146/12 |

Gate 3 (ours − MedSAM + box ≥ 0.03, CI above 0): met on both sets.

## 3. Ablations (ours − ablation). Source: Analysis

| Ablation | Held-out: Dice, diff [CI], Holm p | Prostate158: Dice, diff [CI], Holm p |
| --- | --- | --- |
| Without DP seed | 0.703, +0.010 [−0.009, 0.030], 1.0 | 0.743, +0.017 [0.006, 0.027], <0.001 |
| C2 candidates only | 0.669, +0.044 [0.014, 0.076], 0.30 | 0.699, +0.061 [0.047, 0.075], <0.001 |
| Learned judge (C1 v2) | 0.670, +0.043 [0.005, 0.085], 1.0 | 0.682, +0.078 [0.060, 0.095], <0.001 |

## 4. Per hospital (held-out) and gland thirds. Source: Analysis

| Method | BIDMC | BMC | HK | I2CVB | UCL |
| --- | --- | --- | --- | --- | --- |
| Ours | 0.490 | 0.761 | 0.827 | 0.649 | 0.779 |
| DP | 0.451 | 0.765 | 0.855 | 0.642 | 0.714 |
| MedSAM2 | 0.422 | 0.760 | 0.773 | 0.663 | 0.868 |
| nnU-Net | 0.312 | 0.690 | 0.503 | 0.569 | 0.805 |
| MedSAM + box | 0.280 | 0.626 | 0.433 | 0.501 | 0.735 |
| Perfect choice C2+ | 0.768 | 0.932 | 0.921 | 0.893 | 0.931 |

Thirds (first / middle / last): held-out ours 0.796 / 0.866 / 0.734, DP 0.846 / 0.881 / 0.780, MedSAM2 0.805 / 0.812 / 0.779, perfect 0.898 / 0.923 / 0.873; Prostate158 ours 0.776 / 0.828 / 0.659, DP 0.814 / 0.859 / 0.730, MedSAM2 0.668 / 0.792 / 0.750, perfect 0.905 / 0.936 / 0.858.

C4 clean-up (largest 3D component): held-out ours 0.713 → 0.737, DP 0.700 → 0.712; Prostate158 ours 0.759 → 0.767, DP 0.784 → 0.794.

## 5. Gaps, recall, failure flag. Source: Analysis

Candidate recall (share of in-window prostate slices with a candidate of 2D Dice ≥ 0.7): 0.940 / 0.931. Window covers the gland: 1.000 / 0.992. Window fallback: 0 / 0. MedSAM2 failed to start: 0 / 0.
Selection gap (perfect choice C2+ − ours): 0.190 / 0.152. Remaining error of perfect choice (1 − 0.903 / 1 − 0.912): 0.097 / 0.088.
Fitness vs Dice across scans (ours): Spearman 0.551 / 0.621; AUC for Dice < 0.5: 0.827 (7 failures) / 0.859 (9 failures).

## 6. Fitness vs Dice across optimisers. Source: Analysis section 5b

| Optimiser | Held-out fitness / Dice | Prostate158 fitness / Dice |
| --- | --- | --- |
| SA | 2.236 / 0.703 | 2.251 / 0.727 |
| GA | 2.235 / 0.692 | 2.242 / 0.740 |
| Ant System | 2.223 / 0.706 | 2.239 / 0.753 |
| Best box | 2.220 / 0.694 | 2.218 / 0.775 |
| Ours | 2.218 / 0.713 | 2.234 / 0.759 |
| MMAS without nudging | 2.208 / 0.700 | 2.225 / 0.774 |
| DP | 2.193 / 0.700 | 2.218 / 0.784 |
| PSO | 2.053 / 0.642 | 2.095 / 0.662 |
| Random search | 1.903 / 0.636 | 1.966 / 0.661 |

Spearman between the two rankings (9 optimisers): 0.50 / 0.07. Ours' fitness ≥ DP's on 100% of scans (both sets). DP clearly better (> 0.02 Dice): 9 scans (held-out), 43 exams (Prostate158); ours has the higher fitness on all of them.

## 7. Motivation and development numbers. Source: `docs/V11_LOG.md`

- nnU-Net (B1): out-of-fold Dice 0.916 at RUNMC; 0.600 on the 12 development scans (HK 0.798, BMC 0.655, BIDMC 0.346); missed the prostate on 2 BIDMC scans (entry 24). Old U-Net 0.657 there.
- MedSAM with the true box per slice, development scans: 0.887 (entry 26).
- MedSAM2 (B3): true box 0.836, nnU-Net box 0.666; 7–8 false slices per scan (entries 22, 25).
- C6 development scans: ours 0.741, DP 0.729, MMAS without nudging 0.740, Ant System 0.730, GA 0.699, best box 0.698, SA 0.694, MedSAM2 0.666, PSO 0.644, random 0.638, nnU-Net 0.600, MedSAM + box 0.542; perfect choice C2 0.775 → C2+ 0.885 (entry 33).
- C1: DP at RUNMC 0.761 → 0.892; development 0.627 vs 0.683 (entry 28). C1 v2: outline ranking Spearman 0.809 vs stability 0.668; DP 0.671 vs 0.683 (entry 30).
- C7: best of 36 variants +0.024 on development (0.765 vs 0.741); leave-one-hospital-out −0.010 (entry 42).
- B2: pancreas–duodenum overlap 17.5% with true boxes (WORD) (entry 13).
- A1: MedSAM's training data includes the public prostate sources (NCI-ISBI 2013, I2CVB, PROMISE12); MedSAM2's list is not public (entries 3, 20).

## 8. Earlier pipeline (Phase 2). Source: `docs/PheroSAM-3D — Phase 2 findings (Steps 1–7).md`

74 held-out: ours 0.751, DP 0.744, MedSAM best box 0.738, U-Net only 0.738; per hospital ours HK 0.831, UCL 0.815, BMC 0.762, I2CVB 0.739, BIDMC 0.562. Perfect answer scored above DP's answer on 0 of 74 scans. Corrections: ours 0.751 → 0.796 after 5, DP 0.744 → 0.791 (same gain, p = 0.53). End slices: MedSAM confidence 0.788 outside vs 0.851 inside the gland.

## 9. Surrogate 3D Dice (Ahmed Mohsen Abdelsattar). Source: `prostate/v1.1/Ahmed_notebooks/FITNESS_V2_failure_report.md`, `FITNESS_V3_v13_report.md`

Earlier (Phase 2) pipeline, single U-Net proposer.
- v1.2 (18 scans, out of fold): colony 0.724 vs old fitness 0.760; precision model Spearman 0.20.
- v1.3 (28 scans, out of fold): v1.3 0.717, Dinkelbach 0.718, old fitness 0.759; AUC on vs off prostate 0.721 vs stability 0.710; outside BIDMC 0.818 vs 0.817; BIDMC (6) 0.345 vs 0.548.
- **True-precision check (28 scans):** colony with nudging 0.851, Dinkelbach (exact) 0.834, per-slice oracle selection 0.831, old fitness 0.759.
- **Data note:** v1.3's 28 training scans include 10 held-out scans that the v1.2 quick run had scored (`FITNESS_V3_v13_report.md`, row 6). Neither version was adopted, and neither changed the method used in the final test (E1).

## 10. True-precision check in the final pipeline (added 9 Dec 2026). Source: branch `fixes`, `fixes/FIXES_LOG.md` entry F2; run `new_paper/notebooks/fx3_formula_runned.ipynb`, outputs `new_paper/outputs/fx3_outputs/`

Final pipeline: nnU-Net proposer, C2+ candidates, 12 development scans only, seeds 0–2.
- True precision: colony with nudging 0.892; Dinkelbach (exact) 0.891; MMAS without nudging 0.891; per-slice perfect choice 0.885.
- Ours − Dinkelbach +0.0009, 95 % CI [+0.00003, +0.0027]; better on 5 scans, worse on 1; Wilcoxon p = 0.094 (Holm 0.19). The gain comes almost entirely from BIDMC Case12 (+0.010).
- Hand-made fitness on the same scans: ours 0.741, DP 0.729 (reproduces C6). MedSAM2 alone 0.666; nnU-Net 0.600; MedSAM + nnU-Net box 0.542.
