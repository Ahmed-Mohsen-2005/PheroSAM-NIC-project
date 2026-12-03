# PheroSAM-3D — Gate 1 decision (3 December 2026)

*This file explains, in plain words, what Gate 1 was, what the three deciding experiments found, what we decided, and what we do next. The detailed log is in `V11_LOG.md` (entries 13, 24, 25, 26); the task list is in `WORK_PLAN.md` and `WORK_PLAN_V1.1_SHORT.md`.*

---

## 1. What Gate 1 is

Before building the improved method (Phase C), we ran three small experiments to check whether the paper's main idea still holds. The decision rules were written in `WORK_PLAN.md` **before** any result was seen, so the outcome could not be bent to fit our hopes. All numbers below come from training, validation or development scans only; the held-out test scans have not been touched.

| Experiment | Question |
| --- | --- |
| **B1** nnU-Net (strong proposer) | With a strong standard network, is there still room for MedSAM + our ant search? |
| **B2** touching organs | Do organs that touch (pancreas, duodenum, stomach) really conflict, so competing colonies have work to do? |
| **B3** MedSAM2 | Is the newer MedSAM2 already better than our pipeline? |

## 2. What the experiments found

### B1: nnU-Net is excellent at its own hospital but weak on new hospitals

nnU-Net (2D, 5 folds, trained on the 30 RUNMC scans) was trained in 4 Kaggle runs.

| Where | nnU-Net | Old U-Net (Phase 2) |
| --- | --- | --- |
| Its own hospital (RUNMC, scans it never trained on) | **0.916** | 0.87 |
| Other hospitals (12 development scans) | **0.600** | 0.657 |
| — HK | 0.798 | 0.820 |
| — BMC | 0.655 | 0.681 |
| — BIDMC | **0.346** | 0.472 |

- On two BIDMC scans nnU-Net sees (almost) no prostate at all (Dice 0.008 and 0.000).
- Elsewhere it draws the prostate too small and misses end slices (6.7 per scan), but it almost never draws prostate where there is none (1.4 false slices per scan, vs 8.5 for the old U-Net).
- **Finding:** the stronger network at its own hospital generalises *worse* to new hospitals.

### B2: the touching organs really conflict

MedSAM with the true box per organ and slice, on WORD (an abdominal CT dataset MedSAM never trained on) and AMOS.

- Pancreas and duodenum outlines overlap by **17.5%**; 13.9% of the duodenum's outline lies inside the pancreas. Easy organs (liver, spleen, kidney) overlap by 0.03%.
- MedSAM outlines pancreas (0.86) and stomach (0.95) well; the duodenum only at 0.64, because it appears in several pieces on a third of its slices.

### B3: MedSAM2 is strong with a perfect box, but not with a realistic one

MedSAM2 gets one box on the middle slice of the prostate and spreads the outline through the scan.

| Method (12 development scans) | Dice |
| --- | --- |
| MedSAM, perfect box on **every** slice (ceiling of our approach) | 0.887 |
| MedSAM2, perfect box on **one** slice | 0.836 |
| Our method, Phase 2 (old U-Net) | 0.700 |
| MedSAM best box per slice, Phase 2 (old U-Net) | 0.667 |
| **MedSAM2, fair (box from nnU-Net)** | **0.666** |
| nnU-Net alone | 0.600 |

- The fair MedSAM2 loses most on the two BIDMC scans where nnU-Net fails: no box at all on one, a box on the wrong slice on the other (both Dice 0). With one box, MedSAM2 cannot recover.
- On the 10 scans where nnU-Net finds the prostate, fair MedSAM2 reaches 0.799 (true box 0.826).
- MedSAM2 does not know where the gland ends: about 7–8 extra slices per scan.
- Its training-data list is not public, so it may have seen public prostate datasets (stated as a caveat in the paper).

## 3. The decision

| Rule (fixed before the results) | Result | Outcome |
| --- | --- | --- |
| If nnU-Net alone is within 0.02 of MedSAM with perfect boxes, there is little room for MedSAM + search | 0.600 vs 0.887: gap **0.287** | ✅ **Plenty of room.** Our approach is worth improving |
| If touching organs overlap clearly and MedSAM's Dice on them is usable (≥ about 0.75), competing colonies are a real contribution | 17.5% overlap; pancreas 0.86, stomach 0.95 | ✅ **Competing colonies are a real contribution** |
| If neither of the two above holds, write an analysis paper | — | Not the case |
| If MedSAM2 clearly beats MedSAM alone, it becomes the bar every method is compared with | 0.666 vs 0.667 | ❌ **Not clearly.** MedSAM2 is still reported as a baseline in every table |

**Gate 1 result: we follow the method-paper path and go to Phase C.**

Caveat: our Phase 2 numbers used the old U-Net. The like-for-like comparison (our method and MedSAM2 with the same nnU-Net information) comes in task C6.

## 4. What we learned

1. **The story for the paper is clear:** a standard specialist network (nnU-Net) is excellent at its own hospital but drops sharply at new hospitals. A frozen foundation model (MedSAM), guided by our ant colony, is meant to close exactly that gap, and the gap is large (0.600 → 0.887).
2. **Everything depends on the proposer finding the organ.** Where nnU-Net misses, every method that relies on it fails, MedSAM2 included. Our per-slice search can recover *if* it is given enough candidate boxes; MedSAM2 with one box cannot. This could become a real advantage of our method.
3. **The organ's ends are the common weakness.** Our Phase 2 method failed mainly at the gland's ends, and MedSAM2 overshoots them. A score that knows where the organ is and is not (the presence model) addresses both.

## 5. What we do next

### Phase C (prostate, development scans only)

| Order | Task | What it does | Why now |
| --- | --- | --- | --- |
| 1 | **C2: wider candidate boxes** | Boxes from each of the 5 nnU-Net models, lower probability thresholds, a search window not limited to nnU-Net's extent, and enlarged boxes (nnU-Net draws too small); MedSAM's 3 masks per box | So the colony still has good boxes where nnU-Net misses or under-segments (the BIDMC failures) |
| 2 | **C1: learned score + presence model** | Small models trained on RUNMC scans that nnU-Net never saw: they predict how good each outline is, and whether the prostate is on a slice | Fixes the gland-end problem and the old score's inability to recognise the right answer |
| 3 | **C6: development comparison** | All methods with the same nnU-Net candidates and the new score, 3 seeds, on the 12 development scans, including MedSAM2 | The like-for-like comparison, and Gate 2 |
| — | **B4: prepare Prostate158** | The clean prostate test set | Needed for the final test |

C1 and C2 are built together in one notebook, because the score is trained on the candidates.

**Gate 2 (after C6):** our method must beat MedSAM alone by about 0.02 or more on the development scans, and beat DP. Then the final test (E1), run once on the 74 held-out scans and Prostate158.

### After that

- **Short plan (by 12 December, course + conference version):** final prostate test (E1) and the paper. Competing colonies are reported with B2's evidence and stated as future work.
- **Long plan (journal version):** our own nnU-Net on AMOS CT, then competing vs independent colonies on real scans (AMOS held-out + WORD), CT→MRI, fusion, tuning.

## 6. Open decisions (for the team)

1. **Short plan or long plan** for the conference version (the journal version follows the long plan either way).
2. **MedSAM2 plug-in mode** (from the proposal: the colony chooses MedSAM2's keyframes and where it stops). With realistic boxes MedSAM2 is less of a threat than it looked, so this is no longer urgent; it remains a good addition, especially for the journal.

## 7. Risks

- **C2 may not find good boxes on the scans where nnU-Net sees nothing.** Fallback: add the old U-Net's boxes as a second proposer (it found something on those BIDMC scans).
- **C1 may not improve the score enough.** Fallback: the presence model alone; if that fails too, the paper becomes the analysis version ("why choosing boxes without labels is hard").
- **Time:** about 9 days to 12 December. A failed Kaggle run costs about a day.
