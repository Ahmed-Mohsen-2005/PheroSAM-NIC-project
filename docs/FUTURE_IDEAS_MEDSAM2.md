# PheroSAM-3D — future project ideas with MedSAM2 (recorded 4 December 2026)

*Ideas discussed during v1.1 for later work (journal version or a new project). None of them is part of the 12 December course paper, except the simple form of idea 2, which is tested in C6. Evidence comes from B3 (`V11_LOG.md` entries 22, 25), the quick review (entry 31) and the proposal (contribution 5, RQ6, step 8).*

---

## Why MedSAM2 matters

MedSAM2 (Ma et al., 2025) segments a whole 3D scan from **one box on one slice**: it outlines that slice and tracks the organ to the other slices, like following an object through a video. What we measured on the 12 prostate development scans:

| MedSAM2 with… | 3D Dice | Main error |
| --- | --- | --- |
| a perfect box on the middle slice | 0.836 | keeps tracking past the gland's ends (about 7 extra slices per scan) |
| nnU-Net's box on the middle slice (fair) | 0.666 | fails completely where nnU-Net misses the prostate (two BIDMC scans: 0.000); about 8 extra slices per scan |

- Its training list is not public, so it may have seen public prostate datasets (caveat for any paper).
- It runs in about 2 seconds per scan on a Kaggle T4 (float32).

---

## Idea 1 — "Plug-in mode": the ant colony chooses MedSAM2's keyframes

**Origin:** the original proposal (contribution 5 "model-agnostic layer", RQ6 "Can the colony improve MedSAM2 by choosing its keyframes?", pipeline step 8).

**How it works:**
- The search graph changes. Instead of one box per slice, an ant chooses **a few keyframes** (for example 1–3 slices) and **a box on each** (from the proposer's candidates, nudged with ACO_R).
- MedSAM2 propagates from those keyframes through the scan.
- The same label-free score judges the 3D result; pheromone learns which keyframes and boxes work.
- Possible extra decisions for the ants: where MedSAM2 should **stop** at each end (MedSAM2's main error), and which object to keep if MedSAM2 drifts.

**Why it could work:** MedSAM2's result depends strongly on which slice gets the box and on that box. Its main error, overshooting the gland's ends, is a choice the colony could correct (a keyframe near each end, or a learned stopping point).

**Cost:** each evaluation re-runs MedSAM2 (about 2 s per scan), so fewer evaluations than the 600 used for MedSAM (the proposal already says "fewer ants and rounds"). About 100 evaluations per scan ≈ 3–4 min per scan → 12 development scans ≈ 40 min, 74 held-out scans ≈ 4–5 h on Kaggle. Caching MedSAM2's image features per scan would make it faster.

**What it would show:** the colony is a layer that **improves the strongest model** instead of competing with it.

**Baselines:** MedSAM2 with the middle-slice box (as in the MedSAM2 paper); MedSAM2 with boxes on several fixed keyframes (e.g. evenly spaced); random keyframes with the same budget; GA / PSO / simulated annealing over keyframes; our per-slice method.

**Possible paper:** "Ant colony keyframe selection for promptable 3D medical segmentation models", as a short conference paper or as a section of the journal version.

---

## Idea 2 — Combining MedSAM and MedSAM2 slice by slice (simple form tested in C6)

**Origin:** the quick review on 4 Dec (`V11_LOG.md` entry 31): **our method and MedSAM2 fail on different scans**.

| Scan | Our method (DP, old score) | Fair MedSAM2 |
| --- | --- | --- |
| BIDMC Case09 | **0.458** | 0.000 |
| BIDMC Case12 | **0.212** | 0.000 |
| BMC Case28 | 0.453 | **0.775** |
| BMC Case14 | 0.584 | **0.648** |
| HK Case42 | 0.863 | **0.920** |

Taking the better of the two on each scan would give **0.735** (ours 0.683, MedSAM2 0.666).

**How it works:** MedSAM2's outline on each slice (and its box decoded by MedSAM) is added to the colony's candidates, so the colony chooses slice by slice between MedSAM and MedSAM2 outlines, judged by the same score.

**Status:** tested in **C6** (candidate set "C2+"). A fuller version for later: several MedSAM2 runs from different keyframes (from idea 1) all added as candidates.

**Possible paper:** "Swarm search over the outputs of several foundation models", a general hybrid layer, also applicable to other promptable models (SAM2, future models).

---

## Idea 3 — Semi-automatic segmentation from one doctor box

**Origin:** discussed on 2 Dec when explaining why a proposer is needed.

**How it works:** no proposer network at all. A doctor draws **one box on one slice**; the colony spreads it through the scan (choosing and nudging boxes on the other slices, or MedSAM2 keyframes), with the label-free score. Optionally the doctor corrects a flagged slice and the colony re-optimises (the correction mechanism already built in Phase 2).

**Why it could matter:** it removes the proposer, the main source of failure at new hospitals (nnU-Net: 0.916 at home, 0.600 at new hospitals). It is directly comparable with MedSAM2's own interactive use (one box on the middle slice), so MedSAM2 becomes the main baseline.

**Evaluation:** Dice vs number of doctor boxes (1, 2, 3, …); time per scan; the same hospitals and the clean test sets (Prostate158, WORD).

**Possible paper:** an interactive / semi-automatic segmentation paper. A different story from the current one (fully automatic), so a separate project.

---

## Practical notes for whoever starts these

- **Reusable code:**
  - MedSAM2 setup and fair run: `prostate/v1.1/notebooks/v11_b3_medsam2_baseline.ipynb` (and `v11_c6_dev_comparison.ipynb`, which adds a per-slice confidence);
  - the colony, DP and all baselines: Phase 2 Step 5 code, copied into C6;
  - the candidate generator and mask bank: C1 + C2 / C6.
- **Data already prepared:** prostate (6 hospitals, fixed development / held-out split), nnU-Net maps (B1), MedSAM embeddings (Phase 2 Step 1, B1); WORD and AMOS loaders (B2).
- **Rules to keep:** decisions on development scans only, held-out scans used once, choice rules written before each run, MedSAM2's unknown training list stated as a caveat.
