# Phase 1 plan: experiments for the new paper

*8 December 2026. The rules for each experiment are in `DECISION_LOG.md` (entries D0–D1, X0, E2–E9). E1 is skipped (decision D0). This file gives the order, who runs what, and the result files.*

## New framing (from the task)

DP over a pool of candidate boxes from several helper models makes a frozen MedSAM work at unseen hospitals. The ant colony and other optimisers are a secondary, honest finding: under a label-free proxy fitness, stronger stochastic search does not help.

## Order of work

| Step | What | Who / where | GPU h | Output (in `new_experiments/results/`) |
| --- | --- | --- | --- | --- |
| 0 | Commit `DECISION_LOG.md`, `PLAN.md`, `INVENTORY.md` on `new-paper` | Claude, after your approval | — | git commit |
| 1 | **Download the old E1 per-run files**: from each Kaggle output `v1-1-taske1-part1..4`, the files `v11_e1_partN/e1_runs.csv` and `v11_e1_partN/e1_scans.csv` → put them in `new_experiments/results/old_e1/partN/` | You | 0 | 8 CSVs (read-only copies) |
| 2 | Build `x0_cache_candidates.ipynb` and test it offline (structure, order and syntax checks, as for B4 / E1) | Claude | — | notebook |
| 3 | **Run X0 on Kaggle** (inputs: B1, Phase 2 Step 1, B4 outputs, MedSAM checkpoint, MedSAM2), bring back its output folder | You | 3–5 | `x0_cache/` (candidate cache, E2 masks' metrics, nnU-Net + LCC metrics) |
| 4 | Consistency check (cache reproduces old E1 DP, MedSAM + box, MedSAM2 per scan) | Claude (CPU) | 0 | `X0_consistency.csv` |
| 5 | E2 margin choice on dev → write the chosen margin in the log → test sets | Claude (CPU) | 0 | `E2_*.csv` |
| 6 | E3, E6a, E6b tuning (dev) → write settings in the log → E6b on all sets, E6c, E6d (no offsets), E7, E8 | Claude (CPU) | 0 | `E3_*`, `E6*_*`, `E7_*`, `E8_*` |
| 7 | E5 checks (licences, training data) → `E5_checks.md`; build the E5 notebook | Claude | — | notebook |
| 8 | **Run on Kaggle:** E5 competitors; E6b + E6d with box offsets (dev only); E9 runtime (one notebook or three) | You | 3–6 | `E5_*.csv`, `E6b_offsets_dev.csv`, `E6d_offsets_dev.csv`, `E9_runtime.csv` |
| 9 | Phase 2: `make_tables.py` builds every table and figure; `RESULTS_SUMMARY.md`; STOP and show you | Claude | — | tables, figures, summary |

**Total Kaggle GPU time: about 6–11 hours** (two to three sessions), plus about 10 minutes of your time per download.

## What could change the framing (checked in Phase 2, before writing)

- MedSAM2 or an E5 competitor significantly better than DP on a test set.
- A tuned optimiser (E6b) significantly better than DP.
- The E2 margin baseline closing most of the gap to DP.

If any of these happens, I report it and propose a new framing before writing.

## Two papers (Phase 3)

`new_paper/conference/` (IEEE conference template) and `new_paper/journal/` (journal template), from the same result files. Before Phase 3, please name the conference and the journal so I can use their exact templates and page limits.
