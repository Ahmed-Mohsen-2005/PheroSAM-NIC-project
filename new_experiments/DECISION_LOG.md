# Decision log (new paper)

*Rules (from the task): every entry is written and committed **before** its experiment runs. All choices use the 12 development scans only. The test sets (74 held-out scans, 158 Prostate158 exams) have already been used by an earlier pipeline (held-out, Phase 2) and by the old paper (both sets); every new test-set number is a **post-hoc analysis** and is labelled so.*

---

## 2026-12-08 — D0. Scope and frozen configuration

- **Target:** two papers from the same experiments: an IEEE conference paper and a longer journal paper (venues and templates to be named by the authors before Phase 3).
- **E1 (3D nnU-Net, 1000 epochs × 5 folds) is skipped**: about 300–500 Kaggle GPU hours (`INVENTORY.md` §4). It is stated as a limitation.
- **Main method (frozen, unchanged from 4 Dec 2026, old `V11_LOG.md` entries 32–33 and 39):** DP (Viterbi) over the C2+ candidate set with the hand-made label-free fitness (Conf + Smooth, as DP optimises it); search window from the 2D nnU-Net (any map > 0.1, ±3 slices); candidates and settings exactly as in `prostate/v1.1/notebooks/v11_e1_final_test.ipynb`. **No new experiment may change this configuration.** E2 and E6b tune baselines only, on development scans.
- **Names used in the new paper:** "mask" (not "outline"); "box offset" for the ACO_R box changes; "fitness" for the label-free objective; "perfect choice" for the per-slice oracle.

## 2026-12-08 — D1. Shared statistics (used by every experiment)

- **Unit:** one scan. Stochastic methods: per-scan metric averaged over seeds.
- **Metrics (E7):** 3D Dice (primary), HD95 (mm), false slices, missed slices, for every method.
- **Confidence intervals:** 10,000 bootstrap resamples, seed 0.
  - *Held-out set:* hierarchical: resample the 5 hospitals with replacement, then scans within each drawn hospital with replacement.
  - *Held-out splits:* "fully unseen sites" = I2CVB + UCL (32 scans; 2 hospitals, so hierarchical CIs will be wide); "sites that also gave development scans" = BMC + BIDMC + HK (42 scans).
  - *Prostate158:* one hospital: resample exams.
- **Tests:** Wilcoxon signed-rank on per-scan paired differences; Holm correction within each family below.
- **Holm families** (each separately per test set: held-out, Prostate158):
  - **F-main:** DP − each of {MedSAM2 fair, nnU-Net alone, nnU-Net + 3D largest component, MedSAM + tight nnU-Net box, MedSAM + E2-margin box, colony (old E1 "ours"), each E5 competitor that passes its checks}.
  - **F-cand:** DP with C2+ − DP with each E3 candidate variant.
  - **F-opt:** DP − each tuned optimiser of E6b.
  - Splits of the held-out set are reported descriptively, with CIs, without extra tests.
- **Equivalence (TOST):** two methods are called "equivalent" only if the 90% bootstrap CI of the mean paired Dice difference lies entirely inside **(−0.02, +0.02)** (TOST at α = 0.05, margin fixed here). Otherwise we say "no significant difference" or report the direction, never "tied".
- **Failure counts** (Dice < 0.5): exact McNemar test, reported as secondary (not in a Holm family).

## 2026-12-08 — X0. Cache the candidate masks (infrastructure)

- **What:** Kaggle GPU notebook `new_experiments/notebooks/x0_cache_candidates.ipynb`. For the 12 development scans and both test sets, it rebuilds the C2+ candidates exactly as the old E1 code does, and saves per scan: every candidate mask (cropped, bit-packed), its source label, MedSAM stability, predicted IoU, area, nnU-Net probability sum inside the mask (for Agree), per-slice ground-truth intersection (for oracles and the true-precision check), the "no organ" confidence, the window, MedSAM2 fair masks, the ground truth, and spacing. Also the neighbour boxes for three variants (from C2 only; from C2 + small U-Net; from C2 + small U-Net + MedSAM2), so E3 needs no GPU.
- **Also computed there (cheap, no decisions):** E2 margin masks; nnU-Net alone and nnU-Net + largest 3D connected component.
- **Consistency check (must pass before any use):** DP recomputed from the cache must reproduce the old E1 DP Dice per scan within 0.001; MedSAM + tight box and MedSAM2 fair likewise. If not, stop and report.

## 2026-12-08 — E2. Fair MedSAM baseline: box margin

- **Run:** MedSAM with the nnU-Net box (ensemble > 0.5, largest connected component per slice, ≥ 30 px) plus a margin, for margins {tight (0), 6 px, 5%, 10%, 20% of the box width/height on each side}.
- **Choice rule (development scans only):** the margin with the highest mean 3D Dice over the 12 development scans; if several are within 0.005 of the best, the smallest of them.
- **Then:** the chosen margin is written here (new dated line) and evaluated on both test sets (post hoc). Results: `results/E2_margin_dev.csv`, `results/E2_margin_test.csv`.

## 2026-12-08 — E3. Candidate-source ablation with DP

- **Variants:** C2 only; C2 + small U-Net; C2 + MedSAM2 (mask + its box); C2 + neighbour boxes (from C2 masks); full C2+; C2+ without MedSAM2 (small U-Net + neighbour boxes from C2 + small U-Net masks).
- **Run:** DP with the frozen fitness on each variant; perfect choice per variant; **source usage** = share of DP's non-empty slice choices from each source (a deduplicated box keeps the label of the first source that proposed it; reported with that caveat).
- **Decision:** none. The main method stays full C2+ (D0). E3 is descriptive; family F-cand on the test sets (post hoc). Results: `results/E3_sources_{dev,test}.csv`, `results/E3_source_usage.csv`.

## 2026-12-08 — E4. Main comparison

- **Methods:** DP (C2+), MedSAM2 fair, nnU-Net alone, nnU-Net + 3D largest component, MedSAM + tight box, MedSAM + E2 margin, colony (old E1 "ours", 3 seeds, with box offsets), E5 competitors.
- **Statistics:** family F-main, TOST as in D1, McNemar on failure counts, all per test set, held-out also split (E7).
- **Success criterion (stated before analysis):** the main claim "DP over C2+ makes MedSAM work at unseen hospitals" is supported on a test set if DP − MedSAM + E2-margin box > 0 with Holm p < 0.05 and DP − nnU-Net alone > 0 with Holm p < 0.05. The claim "DP is the best way to make the choice" is supported only if no optimiser in F-opt is significantly better than DP on either test set. If MedSAM2 (or an E5 competitor) is significantly better than DP on a test set, this is reported and the framing is revisited with the authors before writing (Phase 2).
- Results: `results/E4_main.csv`, `results/E4_tost.csv`.

## 2026-12-08 — E5. Published competitors

- **Inclusion rule** for a competitor: public code and weights; research-use licence; runs on a Kaggle T4 for all 244 scans within one 12 h session; documented training data. If the training data includes Prostate158 or the six-site sources, it is still run but flagged, and that test set is reported as possibly contaminated.
- **Candidates to check:** SAM-Med3D (3D, point prompts); MedSAM2 prompted on three slices (boxes from the nnU-Net largest 3D component at 25%, 50% and 75% of its slice extent, fixed here, no tuning); nnU-Net + largest 3D connected component (CPU, from X0).
- **Automatic prompts** for promptable competitors come from the same nnU-Net ensemble (no ground truth), fixed before running: SAM-Med3D gets one positive point at the centroid of the nnU-Net largest 3D component.
- **Decision:** none on test data. Licence and training-data findings are recorded in `results/E5_checks.md` before running. Results: `results/E5_competitors.csv`.

## 2026-12-08 — E6. Optimiser study (secondary finding)

All parts use the frozen candidates and fitness; budget 600 fitness evaluations; **5 seeds** for every stochastic method; without box offsets on CPU (from X0) unless stated.

- **E6a. Same objective as DP.** MMAS (tuned settings from E6b) on Conf + Smooth only, started from a random path (not from DP), and from DP. Compare the fitness reached with DP's exact optimum and the Dice. Question: does the colony find DP's optimum when the objective is the same?
- **E6b. Fair optimiser comparison.** GA, SA, PSO, Ant System and MMAS, **all started from the DP solution**, on the full fitness (Conf + Smooth + Agree), without offsets.
  - **Tuning (development scans only):** each optimiser gets the same grid size, 8 configurations of its main hyperparameters (listed in `configs/E6b_grids.json` before running), × 3 seeds × 12 scans. **Choice rule: highest mean fitness** (the optimiser's own objective, not Dice); ties within 0.001 → the first configuration in the list.
  - **Then:** chosen settings written here; 5 seeds on development and both test sets (post hoc); family F-opt.
  - **With box offsets:** the tuned optimisers with offsets on the 12 development scans only (Kaggle GPU), reported separately.
- **E6c. Exact optimum of the full fitness (without offsets).** The full fitness is Conf + Smooth + 2A/(B + P) (A: nnU-Net probability inside the chosen masks; B: their area; P: constant), which is not a pure ratio, so plain Dinkelbach does not apply. We use a Lagrangian bound: for μ ≥ 0, g(μ) = max{ max_c [L + μA], 2 − μP + max_c [L + μA − μB] }, with L = Conf + Smooth; each inner max is a Viterbi DP, and g(μ) ≥ optimum for every μ. **Upper bound** = min over μ (golden-section search, 60 steps); **lower bound** = best true fitness among the DP solutions visited. We report the gap per scan and call the optimum exact where the gap < 0.001. Each optimiser's fitness is compared with these bounds.
- **E6d. True-precision check (development scans).** With the true precision and true gland area, the surrogate-Dice fitness equals the 3D Dice, and Dinkelbach + per-slice maximisation finds its exact optimum over the candidates. Compare: exact Dinkelbach optimum; colony without offsets (5 seeds; it cannot exceed the optimum); colony **with** offsets (Kaggle GPU, reported separately, as the earlier companion experiment did). This tests whether the colony's earlier advantage came only from the larger search space.
- Results: `results/E6{a,b,c,d}_*.csv`.

## 2026-12-08 — E7. Reporting

- Every method in E2–E6 reported with Dice, HD95, false and missed slices; held-out overall and split (D1); hierarchical bootstrap CIs. Built by `make_tables.py` from the result files only.

## 2026-12-08 — E8. Failure flag

- AUC of the label-free fitness of DP's solution (and of the colony's) for detecting scans with Dice < 0.5, per test set, with bootstrap 95% CIs (hierarchical on held-out). No threshold is chosen. Results: `results/E8_flag.csv`.

## 2026-12-08 — E9. Runtime

- Kaggle GPU notebook on the 12 development scans: per-scan time of nnU-Net inference (5 folds + ensemble), small U-Net, MedSAM image encoding of all slices, MedSAM2 propagation, decoding of all candidates, DP, colony. Mean and SD per component. No decisions. Results: `results/E9_runtime.csv`.

## 2026-12-08 — X0 addendum (before running X0)

- **Notebook built and tested offline:** `notebooks/x0_cache_candidates.ipynb` copies 10 cells of the old E1 notebook unchanged; only the scan list, output paths and the X0 functions are new. Offline tests (with a fake MedSAM): definition order, syntax, a dry run on 3 synthetic scans (DP from the cache = live DP in Dice and fitness; rebuilt neighbour boxes = E1's), main loop, summary and resume.
- **"nnU-Net + largest 3D component"** (E4/E5) is defined as E1's C4 clean-up: `largest_cc` (scipy `ndimage.label`, default face connectivity) applied to nnU-Net alone. It equals the `clean_*` columns of "nnU-Net alone" in the old E1 files; X0 computes it again as a check.
- **Old E1 per-run files** copied (read-only) to `results/old_e1/part1..4/` (`e1_runs.csv`, `e1_scans.csv`, `e1_info.json`): 232 scans, 17 methods, 0 errors; they reproduce the old analysis means exactly (e.g. DP 0.700 / 0.784, MedSAM2 0.719 / 0.725).
