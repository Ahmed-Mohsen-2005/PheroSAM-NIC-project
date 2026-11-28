# PheroSAM-3D — Phase 2 notebook, explained

This file explains what `nic-phase2-notebook.ipynb` does, why each part was added, and how to run it. It covers weeks 8–11 of the single-organ implementation plan: the complete pipeline, the optimization experiments, and the evaluation for the Phase 2 submission. Section numbers match the headings inside the notebook.

---

## The big picture in one paragraph

The Phase 2 notebook keeps the week 7 pipeline (proposer → candidate boxes → frozen MedSAM → slice graph → search) and adds what week 7 showed was missing. The boxes can now be **moved and resized** by the ant colony (ACO_R refinement). The score that guides the search has **global 3D terms**, so masks stop running past the ends of the prostate and dynamic programming (DP) is no longer exact. Every method is compared **under the same budget of 600 evaluations**, on **all 86 volumes from the 5 unseen hospitals**, with 3 seeds and statistics. The notebook also runs the ablations, the "why not DP" sweep, the pheromone flags and the simulated doctor corrections. Ground truth is used **only for evaluation**, except in the two oracles, which are labelled upper bounds.

```
MRI volume ──► proposer (U-Net on 0.6 mm pixels) ──► ≤ 5 candidate boxes per slice + "no object"
                                                        │
                                                        ▼
                         MedSAM (frozen): mask + confidence per box; refined boxes decoded on demand
                                                        │
                                                        ▼
        fitness  F = Conf + Smooth + Agree + Shape − Pen   (Agree, Shape, Pen are global: DP cannot do them)
                                                        │
     ┌──────────┬──────────┬─────┬────────┬────┬─────┬────┬───────────────────────────────────────┐
     ▼          ▼          ▼     ▼        ▼    ▼     ▼    ▼                                       ▼
  best box   greedy       DP   random    GA   PSO   SA   MMAS (selection only)    MMAS + DP seed + ACO_R (full)
     └──────────┴──────────┴─────┴────────┴────┴─────┴────┴───────────────────────────────────────┘
                                                        │   same 600-evaluation budget
                                                        ▼
              3D mask ──► Dice, HD95, false/missed slices, statistics, flags, corrections, error analysis
```

---

## Why Phase 2 looks the way it does: what week 7 told us

Every change in this notebook answers a specific week 7 finding (see `PheroSAM3D_week7_results_explained.md`).

| Week 7 finding | What it means | Phase 2 answer |
| --- | --- | --- |
| Oracle boxes 0.888 vs oracle selection 0.650 vs methods ≈ 0.60 | The candidate boxes are the bottleneck, not the choice between them | **ACO_R box refinement** (Section 6) |
| 2.4–2.8 pieces per volume, HD95 ≈ 25 mm | Masks continue on slices past the ends of the prostate | Stricter window, better "no object", **Agree** and **Shape** terms (Section 4) |
| MedSAM confidence vs true Dice: Spearman 0.33 | MedSAM is confident even when there is no prostate | Confidence source chosen on validation; "no object" judged by the proposer (Sections 4–5) |
| F(oracle path) < F(DP path) | The score rewards the wrong path near the top | Global terms + new **top-end check** in the go/no-go table (Sections 5, 10) |
| Proposer 0.358 on BIDMC | BIDMC pixels are 0.36 mm vs 0.52 mm: the prostate looks 1.4× bigger | Proposer works on a **common pixel spacing** (Section 2) |
| MMAS = DP | Expected with local terms only | Global terms make DP inexact; the "why not DP" sweep measures the gap (Section 7) |
| Encoding 2.6 s per slice | Mostly CPU resizing | GPU resize, batching, disk cache (Section 3) |
| 12 test volumes, nothing significant vs greedy | Too few volumes | All 86 test volumes, 3 seeds, Wilcoxon + Holm |

---

## Section 0 — Setup and CONFIG

As in week 7, **every setting lives in one CONFIG cell**. The ones that are new or changed:

| Setting | Default | Meaning |
| --- | --- | --- |
| `TEST_SITES` | BMC, BIDMC, HK, I2CVB, UCL | Every unseen hospital (week 7 used 3) |
| `N_TEST_PER_SITE` | `None` | All 86 test volumes. Set to `4` for a quick check run |
| `TARGET_SPACING` | 0.6 mm | Pixel size the proposer works at |
| `UNET_EPOCHS` | 60 | Week 7 used 40 |
| `AUG_SCALE`, `AUG_GAMMA` | (0.75, 1.35), (0.7, 1.5) | Random zoom and gamma during proposer training |
| `WINDOW_THR` | 0.5 | Week 7 used 0.3, which searched far more slices than the prostate covers |
| `CONF_SOURCE` | `mean` | Overwritten in Section 5 by the best one on validation |
| `EMPTY_CONF` | `area` | How the "no object" option is scored (see Section 4) |
| `W` | conf 1, smooth 1, agree 1, shape 1, pen 0.1 | Fitness weights. Agree, shape and pen are overwritten in Section 5 |
| `BUDGET` | 600 | Fitness evaluations per volume, the same for **every** optimizer |
| `OFF_LIMIT` | 0.15 | Box offsets are limited to ±15% of the box size |
| `ARCHIVE_K`, `XI` | 10, 0.85 | ACO_R archive size and spread (plan values) |
| `REFINE_START`, `N_REFINE` | 10, 2 | Rounds of plain MMAS before refining; slices per ant that try a new offset |
| `GA_*`, `PSO_*`, `SA_*` | | Settings of the comparison optimizers |
| `N_FLAGS`, `CORRECTION_STEPS`, `CORRECTION_ROUNDS` | 3, [1, 2, 3, 5], 10 | Flags and corrections (plan values) |
| `RUN_ABLATIONS`, `RUN_SWEEP`, `RUN_CORRECTIONS` | True | Switch the extra experiments off to save time |

The setup cell also defines `find_file`. It looks for a file first in this session's working folder, then in every Kaggle input. That is how the notebook **resumes** from a saved earlier run (see "Running on Kaggle" below).

---

## Section 1 — Data

Same loader as week 7: the six hospital folders are found automatically under `/kaggle/input`, or downloaded from the dataset authors' Google Drive if missing.

- **Splits:** the same RUNMC train/validation split as week 7 (24/6 volumes, by volume), and **all volumes** of BMC, BIDMC, HK, I2CVB and UCL as test: 86 volumes.
- **New: shape priors.** From the RUNMC *training* masks the notebook measures the typical prostate volume (ml), cranio-caudal length (mm) and largest slice area (mm²). They are used by the Shape term and the "no object" score. They are in physical units because a millimetre means the same thing at every hospital; a pixel count does not.

---

## Section 2 — Proposer on a common pixel spacing

The proposer is the same small 2D U-Net as week 7, still trained on RUNMC only. Two changes target the BIDMC collapse:

1. **Common spacing.** Before the U-Net sees a slice, the slice is resampled to 0.6 mm pixels and centre-cropped or padded to 256×256 (a 154 mm field of view). The prediction is mapped back to the original grid. A prostate is now about the same size in pixels at every hospital.
2. **Stronger augmentation:** random zoom (0.75–1.35), small rotations (±10°), small shifts, gamma, contrast and brightness.

The trained weights are saved as `cache/proposer_unet_phase2.pt`; if the file is found (also in a Kaggle input), training is skipped. The cell prints the proposer's 3D Dice per site next to the week 7 values (HK 0.836, BMC 0.603, BIDMC 0.358), so the effect of the spacing fix is visible at once.

> **Plan note.** The plan's preferred proposer is nnU-Net; this improved U-Net is the plan's documented fallback ("keep the week 7 small U-Net as the proposer"). State this in the report.

---

## Section 3 — MedSAM: faster encoding, cached on disk

MedSAM is unchanged and **frozen**. What changed is speed and caching:

- **GPU resize + batching.** Week 7 resized each slice to 1024×1024 on the CPU (skimage), which took most of the 2.6 s per slice. The resize now runs on the GPU and slices go through the encoder 4 at a time.
- **Preprocessing check.** Because the fast resize is not bit-identical to MedSAM's own, one cell encodes one slice both ways and prints the cosine similarity of the two embeddings. It should be above 0.99.
- **Disk cache.** Embeddings are saved as float16 in `cache/emb/<site>_<case>.pt` (about 2 MB per slice). They are kept on disk, not in RAM, and loaded one volume at a time.
- **Sanity check** (true box → 2D Dice, week 7: 0.956) and the **cost of one decoder call**, as in week 7.

The cell also records the checkpoint file and its SHA-256, which week 7 flagged as something to report.

---

## Section 4 — The search problem and the full fitness

This is the core of Phase 2.

### Candidates and window
Candidates are built as in week 7: thresholds 0.5/0.3/0.7 × margins 0/6 px, at most 5 per slice, plus "no object". The search window is stricter (`WINDOW_THR = 0.5` instead of 0.3).

### A solution now has two parts
For every slice in the window:
1. a **candidate index** (0 = "no object"), as in week 7;
2. for the hybrid methods, a **box offset** δ = (dx, dy, dw, dh): shift and resize as a fraction of the box size, at most ±15%.

### The mask bank
Refined boxes are new boxes, so MedSAM must decode them. A refined box is rounded to a 2-pixel grid and decoded **only the first time it appears**. The mask is stored, cropped to its bounding box, in a per-volume *mask bank*, so trying the same box again costs nothing. All new boxes of one round are decoded in one batch per slice.

### The full label-free fitness

$$F = w_c\,\text{Conf} + w_s\,\text{Smooth} + w_a\,\text{Agree} + w_h\,\text{Shape} - w_p\,\text{Pen}$$

| Term | Plain meaning | How it is computed | Local / global |
| --- | --- | --- | --- |
| **Conf** | The chosen masks look good | Mean confidence of the chosen nodes. Boxes: MedSAM (`CONF_SOURCE`). "No object": 1 − proposer evidence on that slice | local |
| **Smooth** | Neighbouring slices agree | Mean IoU of consecutive masks; transitions with "no object" get a neutral 0.5 (as in week 7) | local |
| **Agree** *(new)* | The 3D result matches what the proposer sees | Soft Dice between all chosen masks together and the proposer's probability map over the window | **global** |
| **Shape** *(new)* | The 3D result looks like a prostate | Mean of three scores: total volume plausible, length plausible (both 1 inside ±1 std of the RUNMC priors, falling off outside), and how *unimodal* the slice-area profile is (one rise, one fall) | **global** |
| **Pen** | No broken results | Number of extra disconnected pieces along the slice axis | **global** |

**The better "no object" score.** Week 7 scored "no object" as 1 − (highest proposer probability on the slice), so a single bright pixel made "no object" unlikely. Now the proposer's total probability mass on the slice is converted to mm² and compared with a quarter of a typical prostate slice. Little evidence → "no object" is likely.

**Why Agree targets the main week 7 error.** MedSAM outlines *something* in any box, even on slices with no prostate. Agree compares the result with the proposer as a whole, so masks where the proposer sees nothing lower the score.

**Why this makes the colony necessary.** Conf and Smooth are sums over slices and neighbouring pairs, so DP solves them exactly (that is why MMAS = DP in week 7). Agree is a ratio over the whole volume, and Shape and Pen depend on the whole path. DP cannot represent them; the ants can.

### Fixed nodes (for doctor corrections)
A slice can be *fixed* to the doctor's box (its confidence becomes 1) or to "no object". Every method, including DP, respects fixed slices, so corrections plug in without changing any optimizer.

---

## Section 5 — Week 8 checks and tuning, on RUNMC validation only

Everything chosen here uses only the **6 held-out RUNMC volumes** (the source hospital), never the test hospitals.

1. **Confidence source.** Spearman correlation between MedSAM's confidence and the true slice Dice, for `iou_pred`, `stability` and their `mean`. The best one is used from then on (week 7's `iou_pred`: 0.33 on the test sites). Table: `table_confidence_source_val.csv`.
2. **Fitness weights.** A small grid over the global-term weights (Agree and Shape ∈ {0, 0.5, 1, 2}, Pen ∈ {0, 0.1}: 32 combinations), each scored by the mean 3D Dice of the DP-seeded colony on the validation volumes. The best is frozen. Table: `table_weight_tuning_val.csv`; the printout also gives the score with local terms only, so the gain from the global terms is visible.

The go/no-go checks themselves are computed on the test volumes in Section 7 and reported in Section 10.

---

## Section 6 — Optimizers: one interface, one budget

Every search method is called the same way and goes through a **`Tracker`** that **refuses to evaluate more than 600 solutions**. The comparison is fair by construction, not by trust. The tracker also records the best-so-far curve (for the convergence figure) and the MedSAM decoder calls of each run.

| Method | Searches | How |
| --- | --- | --- |
| MedSAM best box | candidates | Most confident node on each slice, independently |
| MedSAM greedy propagation | new boxes | Box of slice d+1 = bounding box of the mask on slice d (+5 px), as in week 7 |
| DP (Viterbi) | candidates | Exact optimum of the **local** part (Conf + Smooth) |
| Random search | candidates + offsets | 600 random solutions |
| **GA** *(new)* | candidates + offsets | Chromosome = (index, offset) per slice; binary tournament, uniform crossover, mutation, elitism; 20 × 30 |
| **PSO** *(new)* | candidates + offsets | 5 continuous dimensions per slice (index position, floored, + 4 offsets); inertia 0.7, c1 = c2 = 1.5 |
| **Simulated annealing** *(new)* | candidates + offsets | One slice changed per step (new index, or a nudged offset); geometric cooling |
| MMAS (selection only) | candidates | The week 7 colony, now on the full fitness |
| **PheroSAM-3D: MMAS + DP seed + ACO_R** | candidates + offsets | The full method, below |
| Oracle selection / oracle boxes | — | Ground-truth upper bounds |

GA, PSO and SA search the same space as the full colony (index + offset), so a win for the colony is not just "it was allowed to move boxes".

### The full method, step by step
1. **DP seed.** DP's path for the local terms is computed first. Its edges start at τ_max, all others at 0.5·τ_max (plan values), so the ants begin near a good answer but can leave it.
2. **Rounds 1–10: plain MMAS.** Each of 20 ants walks the slices and picks a candidate with probability ∝ τ^α · η^β · (κ+ε)^γ, as in week 7. Only the best ant deposits; τ is clipped to [τ_min, τ_max].
3. **From round 11: ACO_R refinement.** Each ant tries a **new offset on about 2 of its slices**. The offset is sampled ACO_R-style: pick an entry of that box's archive by rank, then draw from a Gaussian around it with spread σ = ξ · (mean distance to the other archive entries), ξ = 0.85. On all other slices the ant reuses the **best offset found so far** for that box (0 at the start).
4. **Archive update.** After each round, each box keeps the 10 best distinct offsets that were tried with it, ranked by the fitness of the whole solution they belonged to.
5. **Pheromone entropy per slice** is computed at the end; it drives the flags.

The hybrid colony uses its whole budget, like GA, PSO and SA; only the selection-only colony keeps week 7's early stop.

### Two deliberate changes from the plan's ACO_R description
The first version followed the plan literally: one archive per slice, every ant refining every slice from round 1. In testing it **scored lower than plain MMAS under the same budget**. With every box jittered in every ant, a good path was never re-tried exactly, so the discrete search could not settle. Two changes fixed it:

- **One archive per (slice, candidate box)** instead of per slice: an offset of "+10% width" means something different for a tight box and a box with a 6-px margin.
- **Staged refinement:** 10 rounds of plain MMAS first, then about 2 refined slices per ant. The full method therefore starts exactly like the selection-only colony and can only add to it.

After the change, the full method found the highest fitness of all optimizers in testing. Describe both changes in the report's method section.

---

## Section 7 — Running everything, one test volume at a time

For each of the 86 test volumes the notebook loads the embeddings, builds the problem once and runs:

1. **Main comparison (RQ1).** Proposer only, greedy propagation, oracle boxes, best box, DP, oracle selection, and every stochastic optimizer × 3 seeds.
2. **Go/no-go inputs.** Candidate recall, MedSAM confidence vs true slice Dice, and Spearman of F vs true Dice over 200 random paths plus the DP, best-box and oracle paths. New: **does the oracle path score higher than the DP path?** This is the direct test of week 7's "the score is wrong near the top" problem.
3. **Beating the proposer.** On how many prostate slices is the refined mask better than *every* candidate box? Above 0 means refinement exceeds the proposer's ceiling.
4. **Ablations (RQ2).** Ant System instead of MMAS; no DP seed; no ACO_R; no Shape term (× 3 seeds).
5. **"Why not DP" sweep (RQ2).** The global-term weights are multiplied by λ ∈ {0, 0.25, 0.5, 1, 2, 4}. For each λ: the full score and Dice of DP vs the DP-seeded colony (with and without ACO_R). At λ = 0 they must be equal; the gap should grow with λ.
6. **Flags (RQ5).** The 3 slices with the highest pheromone entropy vs the 3 with the lowest confidence vs 3 random slices: how many of the 3 truly worst slices does each catch?
7. **Corrections (RQ4).** The simulated doctor looks at the 3 flagged slices and fixes the worst with its true box (or "no object" if the slice has no prostate). That slice becomes a fixed node and the colony re-runs 10 rounds **from its current pheromone and archive**. DP and greedy propagation get **the same corrected slices**. Recorded after 1, 2, 3 and 5 corrections.

Results are written to CSV **after every volume**, so a session that stops early keeps what it finished. Memory is freed after each volume.

---

## Section 10 — Tables, statistics, figures, error analysis

Everything here is rebuilt from the CSV files. Stochastic methods are averaged over seeds per volume first, so each volume counts once.

### Tables
| File | Contents |
| --- | --- |
| `table_main_results.csv` | Per method: 3D Dice, HD95, pieces, jumps, **false slices** (predicted where there is no prostate), **missed slices**, fitness, decoder calls, seconds |
| `table_dice_by_site.csv` | Dice per method per hospital |
| `table_wilcoxon_full_method.csv` | Full method vs every other method: mean difference, wins/losses, Wilcoxon p, Holm-corrected p |
| `table_go_no_go.csv` | Headroom, box gap, candidate recall, confidence Spearman, fitness Spearman, top-end check, each next to its week 7 value |
| `table_ablations.csv`, `table_ablations_wilcoxon.csv` | Ablation results and tests |
| `table_dp_gap_sweep.csv` | Score gap and Dice vs λ |
| `table_flags.csv` | Catch rate of entropy, lowest-confidence and random flags |
| `table_corrections.csv` | Mean Dice after 0, 1, 2, 3, 5 corrections: colony, DP, greedy |
| `table_cost.csv` | Seconds, decoder calls, evaluations per method; encoding time per slice |
| `table_refined_beats_all_candidates.csv` | Share of slices where refinement beats every candidate |

### Figures
| File | Shows |
| --- | --- |
| `fig2_proposer_training.png` | Proposer loss and validation Dice |
| `fig3_dice_by_method.png` | One dot per volume per method; full colony in blue, oracles light |
| `fig4_qualitative.png` | Greedy vs DP vs full colony on three slices of the volume where the colony gains most, plus the pheromone-entropy bar chart with the flags |
| `fig5_convergence.png` | Best F vs evaluations for every optimizer, relative to the DP path |
| `fig8_dp_gap_sweep.png` | The "why not DP" gap as λ grows, and its effect on Dice |
| `fig9_corrections.png` | Dice vs number of corrections: colony, DP, greedy |
| `fig10_score_and_flags.png` | F vs true Dice over random paths; flag catch rates |

### Error analysis (required by the course)
1. **By site** (`table_error_by_site.csv`): Dice, candidate recall, false and missed slices, and proposer Dice per hospital. Is the proposer the reason a site is hard?
2. **By position in the gland** (`table_error_by_position.csv`): Dice on the first, middle and last third of the ground-truth slice range. Which end is apex and which is base depends on the scan orientation, so the table says "first/last third"; the ends are usually the hard part.
3. **The 10 worst volumes sorted into causes** (`table_worst10_causes.csv`), by simple rules checked in this order:
   - *proposer missed the organ*: candidate recall < 0.3;
   - *wrong "no object" at the ends*: ≥ 2 false slices or ≥ 2 missed slices;
   - *fitness preferred a wrong path*: oracle selection is ≥ 0.05 Dice better yet scores a lower F;
   - *MedSAM mask leaks / wrong inside the box*: everything else.

   These rules are a first sort. Look at one example of each cause before writing about it.

---

## Section 11 — Summary and download

Writes `summary.md` (the key numbers, ready to adapt for the report), `config_used.json` (every setting, including the weights and confidence source chosen in Section 5), and zips the outputs to `phase2_outputs.zip`.

---

## How it was tested

Before Kaggle, every search and evaluation cell (Sections 4–11) was run locally on synthetic prostate-shaped volumes with a stand-in for MedSAM. The checks:

- DP finds the exact optimum of the local terms (compared against 3,000 random paths);
- no method ever exceeds the 600-evaluation budget, and every convergence curve is non-decreasing;
- every method respects fixed (corrected) slices;
- a volume where the proposer finds nothing is handled (all graph methods return an empty mask);
- all tables and figures are produced.

**Not tested locally:** proposer training and the MedSAM cells (Sections 2–3), because they need the GPU. The Kaggle run is their first real test. The synthetic numbers say nothing about real accuracy; whether refinement closes the box gap is for the real run to show.

---

## Running on Kaggle

1. Upload `nic-phase2-notebook.ipynb`. Settings: **Accelerator GPU (T4 or P100)**, **Internet on**.
2. Inputs: the MedSAM checkpoint (`medsam_vit_b.pth`). The prostate data is downloaded automatically from the authors' Google Drive if it is not an input; it is not available as a public Kaggle dataset, so either rely on the download or upload it once as your own private Kaggle dataset.
3. **First a quick run:** set `N_TEST_PER_SITE = 4` (20 volumes, about 20–30 minutes) and check that the proposer, the preprocessing check and the sanity check look right.
4. **Then the full run:** set `N_TEST_PER_SITE = None` and use **Save & Run All (Commit)**, so it runs in the background. Estimated 2–3 hours for 86 volumes.
5. **Resuming:** save the notebook output as a Kaggle dataset and add it as an input next time. The notebook finds `proposer_unet_phase2.pt` and the embeddings and skips training and encoding.

---

## What to look at first in the results

1. **Proposer by site.** Did BIDMC improve from 0.358?
2. **Go/no-go table.** Is the oracle path now scored higher than DP (top-end check)? Did candidate recall and confidence improve?
3. **Main table.** Full method vs DP and vs the best baseline (likely SA or GA). Fewer false slices and a lower HD95 than week 7?
4. **`table_refined_beats_all_candidates.csv`.** Does refinement exceed the proposer's boxes at all?
5. **DP-gap figure.** Does the gap grow with λ?
6. **Corrections.** Does the colony's Dice rise faster than DP's and greedy's with the same corrections?

If the colony does not beat DP on Dice, that is still a result. The plan's fallback is to make refinement, flags and corrections the main story. The sweep and the correction curves are designed to show where the colony is needed even then.

---

## Departures from the plan (state these in the report)

| Plan | What the notebook does | Why |
| --- | --- | --- |
| nnU-Net v2 proposer | Improved small U-Net (common spacing + augmentation) | Plan's documented fallback; much faster on Kaggle |
| 3D shape autoencoder | Simple priors: volume, length, unimodal area profile | Plan's documented fallback ("use simple priors instead") |
| One ACO_R archive per slice, refine from the start | One archive per (slice, candidate box); 10 MMAS rounds first, then ~2 refined slices per ant | The literal version scored below plain MMAS in testing (Section 6) |
| 20–30 Optuna trials per method | A 32-point grid over the global-term weights; GA/PSO/SA use fixed standard settings | Time; all choices still use RUNMC validation only |
| Slice positions "apex, mid-gland, base" | First / middle / last third of the gland | Orientation differs between scans |

## Known limitations

- The doctor is simulated (true box on the flagged slice), as is standard in interactive-segmentation papers.
- The leakage check (does MedSAM's training data include these prostate sources?) is **not** in the notebook; it has to be done by hand from the MedSAM paper's data list.
- One organ only; competing colonies, pheromone memory and the MedSAM2 plug-in stay future work, as in the plan.
- The cause sorting of the worst volumes is rule-based; confirm it by looking at examples.

## If something goes wrong

| Problem | Likely cause | Fix |
| --- | --- | --- |
| `RUNMC not found` | Prostate data not in inputs and the Drive download failed | Upload the data as a private Kaggle dataset, or retry later (Drive quota) |
| Preprocessing cosine below 0.99 | GPU resize differs too much from MedSAM's | Replace `prep_gpu` with `prep_reference` inside `encode_volume` (slower, exact) |
| Sanity Dice well below 0.9 | Wrong checkpoint | Use the official `medsam_vit_b.pth` |
| CUDA out of memory while encoding | Batch too large | Lower `batch` in `encode_volume` to 2 or 1 |
| Session stops before the end | 12-hour limit or crash | The CSVs up to the last finished volume are kept; save the output and rerun with it as an input (training and encoding are skipped) |
| Too slow | Full run with all extras | Set `RUN_ABLATIONS = False` or `RUN_SWEEP = False`, or fewer test volumes |
