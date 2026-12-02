# PheroSAM-3D — v1.1 short plan (10 days to 12 December)

*Written 2 December 2026. This is the cut-down version of `WORK_PLAN.md`, made because the Phase 3 deadline is about **12 December 2026** (10 days) and the paper must be finished by then. `WORK_PLAN.md` stays as the full plan: its tables give the details of every task, and this file says which of them we still do, which we shorten and which we cut. Every step is still logged in `V11_LOG.md`.*

---

## 1. Why a short plan

- Our method works but its gain is small (+0.013 Dice over MedSAM alone on prostate). The full v1.1 plan was built to make that gain bigger, but it needs several weeks.
- We have 10 days. So we keep the parts that matter most for the paper, cut the rest, and write the paper **while Kaggle runs**, not after.
- Cut parts are not lost: they go into the paper as **future work**, and the biggest ones (full AMOS, CT→MRI) become the new material for the later journal version.

## 2. What stays exactly the same

These rules do not change at all:

- **The method:** frozen MedSAM (never retrained), ant colony (MMAS), DP starting point, box nudging (ACO_R), 600 score evaluations per scan, same candidate boxes for every method.
- **Fair testing:** all decisions on training, validation or development scans only; the **held-out scans are used once**, at the end; thresholds are fixed before we look at results.
- **Statistics:** Wilcoxon tests with Holm correction, 95% confidence intervals.
- **Clean test sets:** Prostate158 is held-out only (rule from `V11_LOG.md` entry 5).
- **B1 settings:** nnU-Net v2 2.8.1, 2D, 100 epochs, the same 5 folds.
- **Gates 1 and 2:** same rules and thresholds as in `WORK_PLAN.md`.
- **How we work:** Claude builds and checks each notebook, Omar runs it on Kaggle, Claude reads the results, explains them and logs them.

## 3. Task by task: kept, shortened or cut

| ID | Task (from `WORK_PLAN.md`) | Decision | What changes |
| --- | --- | --- | --- |
| A1 | Leakage check | ✅ Kept (done) | — |
| A2 | Literature search | ✂ Shortened | No new broad search; only a check of the key references while writing the related-work section |
| A3 | Tag v1.0 in git | ✅ Kept | Quick; only when Omar agrees |
| A4 | Deadlines and venue | ✅ Done | Deadline about 12 Dec. The conference is chosen after the course version is finished |
| B1 | nnU-Net, 5 folds, prostate | ✅ Kept | Running (session 2 of 3) |
| B2 | Touching organs check | ✅ Kept (done) | GO; its results go into the paper as they are |
| B3 | MedSAM2 baseline | ✅ Kept | — |
| B4 | Prepare Prostate158 | ✅ Kept | — |
| C1 | Learned score + presence model | ✅ Kept: **the most important task** | — |
| C2 | Richer candidates | ✂ Shortened | Keep boxes from all 5 folds and MedSAM's 3 masks per box (almost free, built into C1). Drop the larger ±25% nudges (nudges stay at ±15%) |
| C3 | Fusion of MedSAM and nnU-Net outlines | ❌ Cut | Future work |
| C4 | 3D clean-up | ✂ Shortened | Only "keep the biggest 3D blob", applied to every method equally; nothing else |
| C5 | Optuna tuning | ❌ Cut | Keep the Phase 2 settings; the new score's weights are chosen inside C1 (cross-validation on RUNMC) |
| C6 | Development comparison | ✅ Kept | Run together with C1 to save a session |
| D1 | AMOS preparation (nnU-Net on CT, MRI, WORD, CHAOS) | ❌ Cut | Future work / journal version |
| D2 | Competing colonies on AMOS | ✂ Replaced by an **optional** small test | Competing colonies on WORD validation scans with **simulated boxes** (true boxes with random errors), reusing B2's code: no network to train. Only if there is time on 8 Dec |
| E1 | Final prostate test: 74 held-out + Prostate158 | ✂ Shortened | All methods, as in Phase 2: **our ant colony (MMAS + DP seed + ACO_R nudging)**, the other nature-inspired optimisers **GA, PSO, simulated annealing**, Ant System, MMAS without nudging, random search, DP, greedy, MedSAM alone; plus the new baselines **MedSAM2 and nnU-Net alone** (2D ensemble; the 3D nnU-Net is cut). Every optimiser gets the same 600 evaluations and the same candidates. Ablations: learned score, DP seed, nudging. Doctor corrections: Phase 2 results reused, not re-run |
| E2 | Final AMOS + WORD test | ❌ Cut | Future work / journal version |
| F1 | Write as we go | ✅ Kept, **starts now** | Introduction, related work and method are drafted while B1 trains |
| F2 | Paper (.docx + .pdf) | ✅ Kept | — |
| F3 | Course report / slides | ✅ Kept | — |
| F4 | Code package, tag v1.1 | ✅ Kept | — |
| F5 | Submission | ✂ Moved | Conference submission after 12 Dec, from the finished course paper |

## 4. The research questions after the cut

| RQ | Question | Answered? | From |
| --- | --- | --- | --- |
| RQ1 | Are we more accurate than the strong alternatives? | ✅ Yes, on prostate | E1 (held-out + Prostate158) |
| RQ2 | What does the colony add that DP cannot? | ✂ Partly | E1 ablations (DP seed, nudging) + Phase 2. Fusion is cut |
| RQ3 | Do competing colonies help touching organs? | ✂ Partly | B2 (the conflict is real) + the optional WORD test. The full answer is future work |
| RQ4 | Do doctor corrections spread better through the colony? | ✅ Yes, from Phase 2 | Phase 2 Steps 6–7 (answer: no difference from DP) |
| RQ5 | Can a label-free score recognise a good result? | ✅ Yes: **the core** | C1, E1 |
| RQ6 | Where is the limit of label-free search? | ✅ Yes, without CT→MRI | Phase 2 + E1 gap analysis |

## 5. Day-by-day plan

| Date | Kaggle (Omar runs) | Claude (in parallel) |
| --- | --- | --- |
| **2 Dec** | B1 session 2 (folds 2–3, about 6 h) | Build the B3 notebook (MedSAM2); start the paper: introduction, related work, method |
| **3 Dec** | Session 2 ends → start **B1 session 3** at once (fold 4 + predictions, about 6 h) | Build the C1 notebook with session 2's 24 out-of-fold scans |
| **4 Dec** | Session 3 ends → run **B3** | **Gate 1** decision |
| **5–6 Dec** | Run **C1 + development comparison** | **Gate 2** decision; build **B4** (Prostate158) |
| **7 Dec** | **Final test, once** (E1) | Tables and figures |
| **8 Dec** | Optional: competing colonies on WORD | Write the results section |
| **9–11 Dec** | — | Finish the paper, the discussion, the course report and slides |
| **12 Dec** | — | Submit |

**Kaggle time:** about 25 h this week in total (B1 about 12 h, the rest about 13 h). Check the GPU quota before each run.

## 6. Decisions and fallbacks

- **Gate 1 (4 Dec):** as in `WORK_PLAN.md`. If nnU-Net alone is already about as good as MedSAM with perfect boxes, the paper becomes the analysis version.
- **Gate 2 (6 Dec):** our method must beat MedSAM alone by about ≥ 0.02 on the development scans and beat DP; otherwise we go to E1 with the analysis framing.
- **Gate 3 (after E1):** prostate target met (≥ +0.03 over MedSAM alone, confidence interval above 0) → **method + analysis paper**. Not met → **analysis paper**: "why choosing the right box without labels is hard", backed by the nnU-Net and MedSAM2 comparisons.
- **If a Kaggle run fails:** we lose about a day. The optional WORD test is dropped first, then the extra ablations in E1. The final test and the paper are never dropped.
- **If C1 is late:** E1 runs with the hand-made score and the new proposer; the learned score becomes future work.

## 7. Where we are now

B1 session 2 running on Kaggle (started 2 Dec). B2 done (GO). Next for Claude: B3 notebook and the paper draft.
