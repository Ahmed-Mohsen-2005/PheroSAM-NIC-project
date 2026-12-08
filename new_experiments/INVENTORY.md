# Phase 0 inventory (8 December 2026)

*Branch `new-paper`, created from `phase-2` at commit 7118a1d. Nothing existing was edited, moved or deleted. This file lists what exists, what can be reused, what is missing, and the GPU cost of each planned experiment.*

---

## 1. What exists in the repository (local)

### 1.1 The old paper
| Path | Content | Git status |
| --- | --- | --- |
| `docs/paper/main.tex`, `main.pdf`, `refs.bib` | Old paper (IEEE conference, 7 pages) | **Untracked**: not committed on any branch yet |
| `docs/paper/numbers.md` | Every number of the old paper with its source | Untracked |
| `docs/paper/figures/` (`fig_main_results.*`, `fig_fitness_vs_dice.*`, `make_figures.py`) | Old figures; the script has the numbers typed in (from the analysis notebook printout), not read from CSV | Untracked |

### 1.2 Notebooks (the code) and finished runs (printed outputs only)
| Stage | Notebook (code) | Finished run (outputs as printed text) |
| --- | --- | --- |
| nnU-Net 2D, 5 folds, 100 epochs (B1) | `prostate/v1.1/notebooks/v11_step1_nnunet_prostate.ipynb` | `prostate/v1.1/results/v11_step1_session{1,2_restart,3,4}_results.ipynb` |
| MedSAM2 baseline (B3) | `v11_b3_medsam2_baseline.ipynb` | `v11_b3_true_box_results.ipynb`, `v11_b3_fair_results.ipynb` |
| Prostate158 preparation (B4) | `v11_b4_prostate158.ipynb` | `v11_b4_results.ipynb` |
| Candidates + learned score (C1/C2, C1 v2) | `v11_c1c2_candidates_score.ipynb`, `v11_c1v2_learned_score.ipynb` | `v11_c1c2_results.ipynb`, `v11_c1v2_results.ipynb` |
| Development comparison (C6) | `v11_c6_dev_comparison.ipynb` | `v11_c6_results.ipynb` |
| Fitness variants (C7) | `v11_c7_judge_dev.ipynb`, `v11_c7_judge_test.ipynb` (never run) | `v11_c7_dev_results.ipynb` |
| Final test (old E1), 4 parts | `v11_e1_final_test.ipynb` | `v11_e1_part{1..4}_results.ipynb` |
| Old E1 analysis | `v11_e1_analysis.ipynb` | `v11_e1_analysis_results.ipynb` (printed tables) |
| Phase 2 (earlier pipeline, small U-Net) | `prostate/phase2/notebooks/phase2_step{1..7}_*.ipynb` | `prostate/phase2/results/*_results.ipynb` |
| Phase 1 | `prostate/phase1/*.ipynb` | `prostate/phase1/week7_outputs/` (CSV, 1.5 MB, the only local CSVs) |
| Touching organs (B2), AMOS | `amos/v1.1/`, `amos/phase3/` | `*_results.ipynb` |
| Ahmed's surrogate Dice (v1.2, v1.3; Phase 2 pipeline) | `prostate/v1.1/Ahmed_notebooks/*.ipynb` | `Ahmed_notebooks/results (1)/v13/*.csv` (local CSVs of v1.3) |

`data/` is empty locally (DVC data is never pulled; all data and caches live on Kaggle).

### 1.3 Kaggle outputs referenced by the finished runs (not local)
| Kaggle source | Holds (from the code) |
| --- | --- |
| `omarhazemahmed/nic-ph2-step1` | Phase 2 Step 1: small U-Net (`proposer_unet.pt`), its probability maps, **MedSAM embeddings for the 92 six-site scans**, `volumes.csv` |
| `omarhazemahmed/v1-1-taskb1` (+ `omarhazem2023/v1-1-taskb1-part2`) | B1: nnU-Net 2D models (5 folds, `checkpoint_final.pth`), out-of-fold maps for RUNMC, **ensemble + 5 fold maps for the 86 test scans**, MedSAM embeddings for RUNMC, `oof_dice.csv`, `dev_proposer.csv`, `fold_timings.json` |
| `omarhazem2023/v1-1-taskb4` | B4: Prostate158 converted to our format, ground truth (whole gland), **nnU-Net ensemble + fold maps, small U-Net maps, MedSAM embeddings for all 158 exams**, `p158_cases.csv` |
| `omarhazem2023/v1-1-taskc1v2` | C1 v2 learned-judge models (`c1v2_models.joblib`) |
| `omarhazem2023/v1-1-taske1-part{1..4}` | Old E1 per-run results: **`e1_runs.csv`** (every method × scan × seed: Dice, HD95, false/missed slices, jumps, pieces, thirds, clean-up versions, fitness, evaluations, decoder calls, seconds), **`e1_scans.csv`** (per-scan facts: window, recall, …), `e1_info.json`, `masks/*.npz` (ground truth + 5 methods, seed 0) |
| Old E1 analysis output (Kaggle CPU run) | `e1_main_*.csv`, `e1_ablations_*.csv`, `e1_judge_vs_dice_*.csv`, `e1_per_scan.csv`, `e1_analysis_info.json` |
| `omarhazemahmed/nic-ph3-step1` | AMOS preparation (not needed) |
| MedSAM checkpoint | `medsam_vit_b.pth`, community copy, sha256 34b34b78… (not the authors' official file) |
| MedSAM2 | `wanglab/MedSAM2`, `MedSAM2_latest.pt` (sha256 c92743b9…), code commit 332f30d, config `sam2.1_hiera_t512` |

---

## 2. What can be reused, and what must be recomputed

| Need | Reusable? | How |
| --- | --- | --- |
| nnU-Net 2D (100 ep.) maps, small U-Net maps, MedSAM embeddings for all 244 scans | ✅ | Attach B1, Phase 2 Step 1, B4 outputs as Kaggle inputs |
| Per-scan Dice / HD95 / false / missed slices for every old method (DP, colony, GA, …, MedSAM2, nnU-Net, MedSAM + tight box) | ✅ | **Download `e1_runs.csv` + `e1_scans.csv` from the 4 old E1 outputs** into `new_experiments/results/old_e1/` (read-only copies) |
| Fitness per run (for the failure flag, E8) | ✅ | `fitness` column in `e1_runs.csv` |
| **Candidate masks (C2+), their confidences, agreement sums, per-slice ground-truth Dice** | ❌ **never saved** | Old E1 decoded them on the fly. **New notebook `X0_cache_candidates`** must decode and save them once (compact, cropped, bit-packed) for the 12 development + 74 + 158 scans. After that, every DP / colony-without-offsets / ablation / oracle run is **CPU-only and can run here** |
| Box-offset (ACO_R) runs | ❌ | Need MedSAM decoding of new boxes → GPU (Kaggle) |
| MedSAM + nnU-Net box with margins (E2) | ❌ | New, cheap; can run inside `X0` |
| 3D nnU-Net (E1) | ❌ | New training |
| Published competitors (E5) | ❌ | New |
| Phase 2 results ("earlier work") | ⚠ | Only as printed outputs of unpublished notebooks; rule says do not use in the paper unless rerun |
| Ahmed's true-precision check | ⚠ | Phase 2 pipeline, 28 scans including 10 held-out; must be redone (E6d) |

---

## 3. What is missing or uncertain

1. **Candidate masks are not cached anywhere** (section 2). This is the main reason a first Kaggle notebook (`X0`) is needed before most experiments.
2. **Per-scan CSVs are only on Kaggle.** You need to download 8 files (2 per old E1 part) for E4, E7, E8.
3. **Kaggle GPU quota.** Kaggle usually gives about **30 GPU hours per week**, and sessions stop at 12 h. Please check your remaining quota: it decides what fits before the deadline.
4. **Measured nnU-Net speed** (B1, `V11_LOG.md` entry 14): 2D, 384×384 patches, **3.2 min per epoch on one T4** (5.4 h per fold for 100 epochs).
5. **Training-data overlap for competitors** (E5): MedSAM2's training list is not public; SAM-Med3D's training set (SA-Med3D-140K) must be checked for Prostate158 and the six-site sources. Not done yet (needs reading the papers and data lists).
6. **The old paper is not committed.** It exists only as untracked files in the working folder. Committing it (on `phase-2`) would protect it under rule 1.
7. **Phase 2 notebooks exist but their numbers are unpublished**, so by the rules they can't be cited in the new paper unless rerun.

---

## 4. GPU cost of each planned experiment (estimates; T4)

| ID | Experiment | Where | Estimated GPU time | Notes |
| --- | --- | --- | --- | --- |
| **X0** | Cache C2+ candidates (masks, confidences, agreement, slice Dice, source labels) + MedSAM2 fair outputs for 244 scans; also E2 margins and nnU-Net + 3D largest-component | Kaggle | **3–5 h** (1 session) | Old E1 took 286 s/scan for *all* methods; candidates + MedSAM2 alone are a fraction of that |
| **E1** | 3D full-res nnU-Net, **1000 epochs × 5 folds** | Kaggle | **≈ 300–500 h** | 2D took 3.2 min/epoch; 3D is slower. **Not feasible on Kaggle** (≈ 10–17 weeks of quota). Options: 3D, 100 epochs, 5 folds (≈ 25–45 h, 1–1.5 weeks); 3D, 250 epochs, 1 fold (≈ 15–25 h); 2D 1000 epochs (≈ 270 h, not feasible). Then rebuild candidates + DP (≈ 3 h) |
| **E2** | MedSAM + nnU-Net box with margins (0, 5, 10, 20%, 6 px) | Inside X0 | ≈ 0.3 h | Decoder only; margin chosen on 12 dev scans |
| **E3** | Candidate-source ablation with DP + source usage | **CPU here** (after X0) | 0 | — |
| **E4** | Main comparison + TOST | **CPU here** | 0 | Uses old E1 CSVs + X0 + E2 |
| **E5** | SAM-Med3D (or similar) inference; MedSAM2 prompted on several slices | Kaggle | **2–4 h** | After licence / training-data checks; nnU-Net + 3D largest component is CPU (inside X0) |
| **E6a, c, d** | Colony on Conf + Smooth; exact Dinkelbach optimum of the full fitness; true-precision check without offsets | **CPU here** (after X0) | 0 | Without offsets every optimiser only needs cached masks |
| **E6b** | All optimisers from the DP start, tuned on dev, 5 seeds | Dev: Kaggle (with offsets) or CPU (without) | Dev tuning with offsets ≈ 3–6 h; **test sets with offsets ≈ 25–30 h** | Proposal: with offsets on the 12 dev scans only; without offsets on everything (CPU) |
| **E6d+** | True-precision check **with** offsets (reported separately) | Kaggle | ≈ 1 h | Dev scans |
| **E7** | Reporting splits + hierarchical bootstrap | **CPU here** | 0 | — |
| **E8** | Failure-flag AUC with bootstrap CI | **CPU here** | 0 | — |
| **E9** | Full per-scan runtime (nnU-Net 5 folds, MedSAM encoder, candidate decoding, search) | Kaggle | ≈ 0.5 h | ~10 scans |

**Total without the full E1:** about 10–17 GPU hours (X0, E5, E6b dev, E6d+, E9), i.e. roughly one Kaggle week. **E1 as written (1000 epochs) cannot be done on Kaggle**; a reduced E1 adds 15–45 h.
