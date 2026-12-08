# PheroSAM-3D — work plan to the paper

> **2 Dec 2026: the deadline is about 12 December, so we now follow the cut-down plan in `WORK_PLAN_V1.1_SHORT.md`.** This file stays as the full plan and the detail of every task.

*Written 1 December 2026. Every step, decision and result is logged in `docs/V11_LOG.md`. This is the working plan we follow together, task by task, until the paper is submitted. The Phase 3 course paper and the paper we publish are the same paper. It keeps the content of `IMPLEMENTATION_PLAN_V1.1.md` (the technical details of each step are there) but changes the order: the experiments that decide whether the paper works come first. Tick the status column as tasks finish.*

---

## 1. The goal in plain words

We want one paper that is good enough for a conference (IEEE CEC, GECCO or EvoApplications) and later, extended, for a journal (*Applied Soft Computing* or *Swarm and Evolutionary Computation*). The same paper is our Phase 3 course deliverable.

Today our method is the most accurate of 11 methods on unseen prostate scans, but only by +0.013 Dice over "MedSAM alone". Reviewers will not accept that. The work below either produces **one clear win** (method paper) or, if not, a **clear explanation of the limit** (analysis paper). Either way we finish with a paper.

## 2. How we work

- Claude builds one notebook per task and explains it in a few plain sentences first.
- Omar runs it on Kaggle (**Save Version → Save & Run All**) and downloads the finished version into the repo.
- Claude reads every output, explains the results simply, updates this file and `PROJECT_STATUS_AND_PLAN.md`, and proposes the next task. Nothing moves on until the results are checked.
- Decisions use only training, validation or development scans. The held-out scans are used **once**, at the end (Phase E).
- Every method gets the same budget (600 score evaluations per organ per scan) and the same candidate boxes.

## 3. The questions the paper answers

| RQ | Question | Why it matters |
| --- | --- | --- |
| **RQ1** | Is our method more accurate than the strong alternatives (MedSAM alone, DP, nnU-Net, MedSAM2, GA, PSO, SA) under the same budget? | The main result; without it there is no method paper |
| **RQ2** | What does the ant colony add that DP cannot? (DP seed, nudging, fusion, global terms) | Answers "why ants and not DP?", the first question an NIC reviewer asks |
| **RQ3** | Do competing colonies reduce overlap and anatomy errors between organs that touch? | Our most original NIC contribution: a rule over all organs and slices at once, which no single-path method can handle |
| **RQ4** | Do doctor corrections spread further through the colony than through DP? | Already answered on prostate (no); re-checked once with the final method |
| **RQ5** | Can a label-free score recognise a good result? (hand-made vs learned score; flags) | The score was the bottleneck in Phase 2 |
| **RQ6** | Where is the limit of label-free prompt search? (selection / candidate / segmenter gaps, organ ends, CT→MRI shift) | Our strongest finding so far; the core of the analysis paper if the method does not win |

---

## 4. The tasks

### Phase A — foundations (no Kaggle; Claude does these)

| ID | Task | What it is used for | What it answers | Output | Status |
| --- | --- | --- | --- | --- | --- |
| **A1** | **Leakage check:** read MedSAM's (and MedSAM2's) training-data list; look for NCI-ISBI 2013, I2CVB, PROMISE12 and AMOS | Credibility; reviewers always ask. Decides whether we exclude scans or report the overlap | "Did MedSAM already see our test scans?" | Paragraph for the paper's setup section | ☑ done 1 Dec: all our test data is in MedSAM's training pool (`LITERATURE.md` §1). Decided: add clean test sets (B4, D1) |
| **A2** | **Literature search:** automatic prompting for SAM/MedSAM (incl. GA/RL/swarm), 3D consistency for SAM, ACO in segmentation, multi-organ consistency, quality estimation without labels | Make sure our combination is new; choose baselines; write related work; correct the proposal's placeholder references | "Has someone done this already? What must we compare against?" | `docs/LITERATURE.md` with verified references | ◐ first pass done 1 Dec: no prior swarm/ACO prompt search for SAM found; Scholar/Scopus check and full reading still to do |
| **A3** | **Tag v1.0** in git (current code + Phase 2 + AMOS Step 2 results) | Reproducibility: the Phase 2 numbers stay traceable | — | git tag `v1.0` (only when Omar agrees) | ☐ |
| **A4** | **Deadlines and target venue:** course Phase 3 date; conference deadline and page limit | The venue fixes the paper's length and format; the date fixes how much of Phases C–D fits | "How much time do we have?" | Dates written into section 6 | ☐ |

### Phase B — the deciding experiments (Kaggle; small, early)

These three tell us, in the first week, which paper we are writing.

| ID | Task | What it is used for | What it answers | Output | Status |
| --- | --- | --- | --- | --- | --- |
| **B1** | **nnU-Net v2, 5 folds, prostate:** train on all 30 RUNMC scans; out-of-fold maps for RUNMC; ensemble and per-fold maps for the 86 test scans; MedSAM embeddings for the RUNMC scans (details: `IMPLEMENTATION_PLAN_V1.1.md` Step 1) | (1) The proposer reviewers expect; (2) better and more varied candidate boxes; (3) honest training data for the learned score (C1) | "With a strong network, is there still room for MedSAM + search?" (Gate 1, number 1) | `v11_step1` output: maps, models, proposer Dice on RUNMC (out-of-fold) and development scans | ☑ done 3 Dec (4 Kaggle runs): out-of-fold Dice **0.916** at RUNMC, but only **0.600** on the 12 development scans (old U-Net 0.657); fails on 2 BIDMC scans. **Gate 1 number 1: +0.287 room** to MedSAM's perfect boxes (0.887). C2 must widen candidates (folds, low thresholds, wider window). `V11_LOG.md` entry 24 |
| **B2** | **AMOS touching-organs check:** pancreas, duodenum, stomach on training/validation scans only. MedSAM with the true box per organ and slice: Dice per organ, and how much the outlines of different organs **overlap**; how often their boxes overlap; how much the organs touch in the true masks | Decides whether competing colonies (RQ3) can be tested at all, before we build the whole AMOS pipeline | "Do these organs really compete? Can MedSAM outline them?" (Gate 1, number 2) | Table: Dice and overlap per organ pair, on WORD (abdominal CT dataset MedSAM never trained on) and AMOS | ☑ done 1 Dec (`amos/v1.1/results/v11_b2_touching_organs_results.ipynb`): **GO**: pancreas–duodenum overlap 17.5% and 13.9% leak on WORD; MedSAM usable for pancreas (0.86) and stomach (0.95), duodenum weak (0.64). See `V11_LOG.md` entry 13 |
| **B3** | **MedSAM2 baseline, 12 prostate development scans:** box on the middle slice of the nnU-Net extent, propagate both ways | The strongest baseline reviewers will ask for | "Is MedSAM2 already better than our pipeline?" (Gate 1, number 3) | Dice and time per scan; or a note that it does not install on Kaggle | ☑ done 3 Dec: MedSAM2 **fair (nnU-Net box) 0.666**, true box 0.836; fails where nnU-Net misses (2 BIDMC scans); 0.799 on the 10 scans where nnU-Net finds the prostate; overshoots gland ends (7.8 false slices). Training list not public (leakage caveat). `V11_LOG.md` entries 22, 25 |
| **B4** | **Prepare Prostate158 (clean prostate test set):** download, convert to our format, whole-gland mask = union of zones, nnU-Net predictions with the B1 models, MedSAM embeddings. **All exams are held-out only** (rule fixed 1 Dec, `V11_LOG.md` entry 5) | Answers the leakage concern: a prostate test MedSAM never trained on | "Do our results hold on scans MedSAM never saw?" (evaluated once, in E1) | Prostate158 cache | ☑ done 4 Dec: 158 exams prepared (nnU-Net 5 folds + average, old U-Net, MedSAM embeddings; 14.4 GB). Runs 1–2 failed (no GPU; `dice3d` defined too late), fixed and tested (`V11_LOG.md` entries 34–38) |

**Gate 1 — decide the paper's main result** — *outcome 3 Dec (`V11_LOG.md` entry 26): room for MedSAM + search (gap 0.287); competing colonies are a real contribution; MedSAM2 not clearly better than MedSAM alone → method-paper path, go to Phase C (C2 + C1 first).* (development scans only; rough thresholds, fixed before we look):

| If… | Then… |
| --- | --- |
| nnU-Net alone ≥ MedSAM with perfect boxes − 0.02 on prostate | MedSAM + search has little room on prostate → fusion (C3) becomes the main prostate method, and AMOS carries the NIC story |
| MedSAM perfect-box outlines of touching organs overlap clearly, and MedSAM Dice on them is usable (about ≥ 0.75) | Competing colonies are a real contribution → Phase D is high priority |
| Neither of the two above | Analysis paper: RQ6 is the main story, with nnU-Net and MedSAM2 baselines for credibility |
| MedSAM2 clearly beats MedSAM alone | MedSAM2 becomes the bar every method must be compared with in the paper |

### Phase C — building the method on prostate (development scans only)

| ID | Task | What it is used for | What it answers | Output | Status |
| --- | --- | --- | --- | --- | --- |
| **C1** | **Learned quality score + presence model:** small tree models trained on out-of-fold RUNMC scans predict each outline's Dice and "is the prostate on this slice?"; they replace the hand-made score | Attacks the biggest gap (selection, 0.077): the score could not recognise the right answer | RQ5: "Can a label-free score now recognise the right answer?" Check: the perfect path scores highest on ≥ about 30% of scans (today 0 of 74) | Models, feature list, score checks | ◐ run 1 done 3 Dec: works at RUNMC (DP 0.761 → 0.892) but not on the development scans (0.627 vs old score 0.683; perfect wins 0/12): too dependent on nnU-Net's confidence. C1 v2 run 4 Dec: outline ranking better (Spearman 0.809 vs stability 0.668) but DP Dice 0.671 vs old score 0.683 → **choice rule: old score + map boxes go to C6**; learned v2b kept as an extra arm for RQ5. `V11_LOG.md` entries 28–30 |
| **C2** | **Richer candidates:** MedSAM's 3 masks per box, boxes from every nnU-Net fold, nudges up to ±25% | Attacks the candidate gap (0.048): sometimes no candidate box is good | "Do the right boxes now exist?" (candidate recall, perfect-choice Dice) | Candidate statistics | ◐ run 1 done 3 Dec: window covers the whole gland on all development scans; perfect choice 0.771 (BIDMC 0.570 → 0.674); candidate gap to 0.887 remains |
| **C3** | **Fusion:** on each slice the ants also choose how much to mix MedSAM's outline with nnU-Net's map (a continuous value) | Attacks MedSAM's own boundary errors; gives the colony a continuous job DP cannot do | RQ2: "What can the colony do that DP cannot?" | Dice with and without fusion | ☐ |
| **C4** | **3D clean-up:** biggest 3D blob, fill holes, light smoothing; applied to every method equally | Removes scattered errors; keeps the comparison fair | — (ablation only) | — | ☐ |
| **C5** | **Light tuning** of thresholds and score weights on RUNMC cross-validation folds (small Optuna run) | Replaces choices made on only 6 scans | — | `config_v11.json` (frozen) | ☐ |
| **C6** | **Development comparison:** all methods with the new proposer, candidates and score, 3 seeds, on the 12 development scans | Final check before touching held-out scans | RQ1 preview | Table with 95% confidence intervals | ☑ done 4 Dec: **ours 0.741, best of all methods** (DP 0.729, MedSAM2 0.666, nnU-Net 0.600, MedSAM + nnU-Net box 0.542); candidates C2+ (old U-Net, MedSAM2 outlines, neighbour boxes) close the candidate gap (perfect choice 0.885 vs ceiling 0.887); old judge kept. `V11_LOG.md` entry 33 |
| **C7** | **A new version of the label-free score** (added 5 Dec): a higher "stop" mark, the shape term switched on, and agreement with the consensus of all helpers; 36 versions tuned on the 12 development scans with a leave-one-hospital-out check | Attacks the selection gap (ours 0.741 vs perfect choice 0.885), mainly the extra slices past the gland's ends | "Can a better label-free score close the gap?" (RQ5) | Extra experiment next to E1 | ☑ done 5 Dec: best version +0.024 on the 12 scans but −0.010 in the leave-one-hospital-out check → **old score kept** by the rule (`V11_LOG.md` entry 42); C7 test not run |

**Gate 2:** our best variant ahead of MedSAM alone by about ≥ 0.02 on the development scans and ahead of DP → go to E1. Otherwise go back to Gate 1 with what we learned. — *outcome 4 Dec: **passed** (ours 0.741 vs MedSAM + nnU-Net box 0.542 and DP 0.729), `V11_LOG.md` entry 33.*

### Phase D — AMOS: touching organs and CT→MRI (only if Gate 1 says yes)

| ID | Task | What it is used for | What it answers | Output | Status |
| --- | --- | --- | --- | --- | --- |
| **D1** | **Prepare:** nnU-Net on CT only (pancreas, duodenum, stomach; liver/spleen/kidney kept as the easy control); fix the MRI development and held-out scans **before any result**; cache maps and MedSAM embeddings; add **WORD** as a clean test hospital (official test split held-out only, validation split as clean development scans; split file written before any WORD result) and optionally **CHAOS** MRI | Data for the multi-organ experiment and the CT→MRI test | — | AMOS v1.1 cache, splits file | ☐ |
| **D2** | **Competing vs independent colonies** on CT and MRI development scans: learned score per organ, anatomy rules (incl. which organs touch), overlap fix as baseline; also find out why the fairer greedy collapsed (0.356) | The core NIC contribution | RQ3: "Do competing colonies reduce overlap and anatomy errors without losing Dice?"; RQ6: CT→MRI | Dice, overlap (ml), rule violations per method | ☐ |

### Phase E — final held-out runs (once, with everything frozen)

| ID | Task | What it is used for | What it answers | Output | Status |
| --- | --- | --- | --- | --- | --- |
| **E1** | **Prostate, 74 held-out scans + Prostate158 (clean):** all methods + MedSAM2 + 3D nnU-Net; ablations (learned score, fusion, DP seed, ACO_R off); corrections and flags with the final method; 95% confidence intervals; error analysis per hospital and gland position | The paper's main results table | RQ1, RQ2, RQ4, RQ5, RQ6 | Final prostate tables and figures | ☑ done 5 Dec (74 held-out: ours 0.713, MedSAM2 0.719, DP 0.700; Prostate158 158: DP 0.784, ours 0.759, MedSAM2 0.725, nnU-Net 0.607, MedSAM + box 0.548). **Gate 3 met on both sets** → method + analysis paper. Judge over-optimisation shown (entries 40, 43, 45–47) |
| **E2** | **AMOS held-out + WORD test (clean):** 30 AMOS CT + 30 MRI + WORD official test scans, all methods, same statistics | The multi-organ results table | RQ3, RQ6 (CT→MRI) | Final AMOS tables and figures | ☐ |

**Gate 3 — which paper we write:** prostate target met (≥ +0.03 over MedSAM alone, confidence interval above 0) **or** competing colonies clearly win → **method + analysis paper**. Neither → **analysis paper**. Both are written from the same results.

### Phase F — writing and delivery

| ID | Task | What it is used for | Output | Status |
| --- | --- | --- | --- | --- |
| **F1** | **Write as we go:** method and setup sections start after Phase B; results sections fill in after each Phase E run | Saves time at the end; Phase 2 report text is reused | Draft sections | ◐ plan written 8 Dec (`PAPER_WRITING_PLAN.md`, `V11_LOG.md` entry 49) |
| **F2** | **Paper** (.docx + .pdf from the same file), organised by RQ; figures rebuilt from CSVs; every number checked against a CSV | Course Phase 3 deliverable and conference submission | Paper | ◐ draft 1 written 8 Dec (`docs/paper/`, `V11_LOG.md` entry 50) |
| **F3** | **Course report or slides** from the paper's figures | Course Phase 3 deliverable | Report / slides | ☐ |
| **F4** | **Code package:** public notebooks, README with the run order, fixed splits, seeds, checkpoint hashes; git tag `v1.1` | Course deliverable; reproducibility for reviewers | Repository ready | ☐ |
| **F5** | **Submission:** conference first; later a journal version with substantial new material (e.g. full AMOS + MRI), declared to the journal | Publication | Submitted paper | ☐ |

### Cut from the plan (future work in the paper)

MedSAM2 plug-in mode (the colony picks MedSAM2's keyframes), pheromone memory across hospitals, M&Ms cardiac and MSD Liver datasets, fine-tuning MedSAM (it would break the "frozen model" idea).

---

## 5. How the tasks fill the paper

| Paper section | Comes from |
| --- | --- |
| Introduction, contributions | Gate 3 outcome; A2 |
| Related work | A2 |
| Method | B1, C1–C4, D2 (and the Phase 2 method) |
| Experimental setup | A1 (leakage), splits, budgets, baselines (B1, B3), statistics |
| RQ1 accuracy | E1, E2 |
| RQ2 what the colony adds | E1 ablations, C3 fusion, Phase 2 DP sweep |
| RQ3 competing colonies | B2, D2, E2 |
| RQ4 corrections | E1 (and Phase 2 Steps 6–7) |
| RQ5 score quality, flags | C1, E1 |
| RQ6 limits | Gap decomposition (Phase 2 + E1), organ-end analysis, CT→MRI (E2) |
| Discussion, limitations | Everything above, stated honestly |

**Planned figures:** pipeline diagram · Dice by method (both datasets) · gap decomposition bar · score vs Dice before/after the learned score · DP-gap sweep · corrections curve · organ overlap before/after competing colonies · example slices with the pheromone map.

## 6. Dates

| Item | Date |
| --- | --- |
| Course Phase 3 deadline | **about 12 Dec 2026** (confirmed by the user on 2 Dec); the paper must be finished by then, same version for the course and the later submission |
| Target conference and deadline | *to choose (A4)* |

## 7. Where we are now

*(4 Dec 2026)* Phase B done (B4 complete 4 Dec). Gate 1 passed. C1 (learned score) not chosen; C2 + C6 done. **Gate 2 passed:** ours 0.741 on the development scans, best of all methods (C2+ candidates: nnU-Net + old U-Net + MedSAM2 outlines + neighbour boxes; old judge). Next: **E1 final test (held-out + Prostate158; notebooks built 4 Dec, entry 39) → paper.** Remaining weakness: selection by the label-free score (perfect choice 0.885 vs ours 0.741; too many false slices at the gland's ends) and the small margin over DP.
