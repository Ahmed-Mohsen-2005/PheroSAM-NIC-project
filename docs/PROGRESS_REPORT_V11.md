# PheroSAM-3D — progress report: everything up to C6 and Gate 2 (4 December 2026)

*One document that explains what the project is, every step we took in v1.1, the result of each step, and every decision we made, up to C6 and Gate 2. Details: `V11_LOG.md` (dated log, entries 1–33). Plans: `WORK_PLAN.md`, `WORK_PLAN_V1.1_SHORT.md`. Other explanations: `GATE1_DECISION.md`, `C1_C2_EXPLAINED.md`, `AUDIT_V11.md`, `FUTURE_IDEAS_MEDSAM2.md`.*

---

## 1. The project in plain words

**The problem.** Doctors need 3D outlines of organs (here, the prostate on MRI). A scan is a stack of 20–40 slices; outlining every slice by hand is slow. AI models trained at one hospital often fail at another.

**The ready-made tool.** **MedSAM** is a frozen medical AI model that outlines an organ on a slice very well, **if you give it a box** around the organ. It cannot find the organ by itself, and it needs a box on every slice.

**Our idea (PheroSAM-3D).** Give MedSAM the right boxes automatically, without retraining it:

1. **A box-suggester (proposer)** guesses roughly where the organ is on each slice and proposes candidate boxes.
2. **An ant colony** (MAX–MIN Ant System, a nature-inspired search) chooses one box per slice, or "no organ here", and can **nudge** boxes (ACO_R). It starts from a dynamic-programming (DP) solution.
3. **A label-free score** (the "judge") tells the ants how good a whole 3D choice is, without knowing the right answer: MedSAM's confidence, smoothness between slices, agreement with the proposer.
4. **MedSAM** draws the final outline inside each chosen box.

**The goal.** One research paper: the course's Phase 3 paper (deadline about **12 December 2026**), then a **conference** version, then an extended **journal** version.

**Data.** Prostate MRI from 6 hospitals. We learn only from **RUNMC** (30 scans). The other 5 hospitals are "new": **12 development scans** (BMC, BIDMC, HK; used for decisions) and **74 held-out scans** (used only once, in the final test). All numbers below are **3D Dice** (1.0 = perfect overlap with the doctor's outline).

## 2. Where we started (before v1.1)

- **Phase 1 (week 7):** first proof that MedSAM + boxes + ants can work.
- **Phase 2 (prostate), finished and reported.** On the 74 held-out scans:
  - **Our method was the best of 11 methods: 0.751.** MedSAM alone 0.738; DP 0.744; simulated annealing 0.746; GA 0.742; PSO 0.711. The DP seed and the nudging each helped significantly.
  - **But the gain was small** (+0.013 over MedSAM alone), too small for a publication.
  - Perfect boxes would give 0.876, so there was a big gap. Where it was lost: the proposer (a small U-Net, 0.657 on the development scans) gave poor boxes, and the score could not recognise the right answer (it never scored the perfect choice above DP's answer, 0 of 74 scans), mainly at the **ends of the gland**.
- **AMOS steps 1–2 (abdominal CT, easy organs):** competing colonies gave the same result as independent ones (0.916), because liver, spleen and kidney never touch.

## 3. Why v1.1, and how we planned it

**Why.** The idea worked but the gain was small. v1.1 attacks each cause of the small gain: a stronger proposer, a better score, more candidate boxes, the baselines reviewers expect (nnU-Net, MedSAM2), clean test sets, and touching organs for competing colonies.

**Plans.**
- `WORK_PLAN.md`: every task (A = groundwork, B = deciding experiments, C = build the method, D = abdomen, E = final tests, F = writing) with **three gates** (decision points whose rules are written **before** the results).
- Deadline confirmed: about **12 December** → `WORK_PLAN_V1.1_SHORT.md` keeps prostate (B1–B4, C1, C2, C6, E1, paper) and moves the abdomen work (competing colonies on real scans, CT→MRI), fusion and Optuna to the **journal version**.
- **Publication route:** short version → conference; extended version (with the abdomen and competing colonies) → journal. This is allowed with enough new material and proper citation.

**Rules we kept throughout:**
- decisions use only RUNMC and the 12 development scans;
- held-out scans are used once;
- choice rules are written before each run;
- every method gets the same budget (600 score evaluations) and the same candidates;
- every step is logged.

## 4. Every step: why, what, result, decision

### A1 — Leakage check (1 Dec)
- **Why:** reviewers ask whether the frozen model has already seen the test scans.
- **Result:** all our prostate and AMOS sources are in **MedSAM's** training pool. **MedSAM2's** list is not public (checked the paper, its source files, the code repository, the model page).
- **Decision:** add **clean test sets** MedSAM never trained on: **Prostate158** (all exams held-out) and **WORD** (abdominal CT). State the caveat in the paper.

### A2 — Literature search (1 Dec, first pass)
- **Result:** no earlier work using an ant colony or swarm to search prompts for SAM/MedSAM across 3D scans. The idea is new.
- **Still to do:** a Google Scholar / Scopus check.

### B2 — Do touching organs really compete? (1 Dec)
- **Why:** competing colonies (our most original nature-inspired idea) only make sense if organs really fight over the same tissue.
- **What:** MedSAM with the true box per organ and slice, on WORD and AMOS.
- **Result:** pancreas and duodenum outlines **overlap by 17.5%**; 13.9% of the duodenum's outline lies inside the pancreas. Easy organs: 0.03%. MedSAM outlines pancreas (0.86) and stomach (0.95) well; duodenum only 0.64 (it is in pieces on a third of its slices).
- **Decision:** **GO.** Competing colonies are justified. Moved to the journal version for time.

### B1 — A strong proposer: nnU-Net, 5 folds (1–3 Dec)
- **Why:** reviewers expect the standard network; the 5 folds also give honest "never seen" maps for training a learned score; 5 models give more varied boxes.
- **What:** 4 Kaggle runs. One run wasted: the earlier output was not attached, so it restarted from zero. Fixed with a safety stop.
- **Result:** **0.916 at its own hospital** (scans it never trained on), but only **0.600 at the new hospitals**. The old U-Net got 0.657 there. It completely missed the prostate on 2 BIDMC scans. Training is reproducible (0.917 vs 0.919).
- **Finding:** the stronger network at home generalises **worse** to new hospitals.

### B3 — MedSAM2, the newest competitor (2–3 Dec)
- **What:** MedSAM2 gets one box on the middle slice and tracks the prostate through the scan.
- **Result:** with a perfect box **0.836**; with nnU-Net's box (fair) **0.666**. It fails completely where nnU-Net misses the prostate, and it **keeps drawing past the gland's ends** (7–8 extra slices per scan).

### Gate 1 — Is the idea still worth it? (3 Dec)
- **Rules (written before):** if nnU-Net alone is within 0.02 of MedSAM with perfect boxes, there is no room; if touching organs overlap and MedSAM handles them, competing colonies are a contribution; if MedSAM2 clearly beats MedSAM alone, it becomes the bar.
- **Result:** the gap is **0.287** (0.600 vs 0.887) → plenty of room. Competing colonies are justified. MedSAM2 is not clearly better than MedSAM alone (0.666 vs 0.667).
- **Decision:** **method-paper path, go to Phase C** (`GATE1_DECISION.md`).

### C2 — More candidate boxes (3 Dec)
- **Why:** the colony can only choose among the boxes it is given, and nnU-Net gives poor boxes at new hospitals.
- **What:**
  - boxes from nnU-Net's average map **and each of the 5 folds' maps**;
  - an extra low threshold (0.1);
  - enlarged boxes;
  - two "location" boxes per slice (the typical prostate position);
  - a wider search window.
- **Result:** the search window now covers the whole gland on every development scan. The best possible choice rose on the hardest hospital (BIDMC 0.57 → 0.67), but overall it stayed at 0.771. The location boxes **fooled the old score** (identical boxes look perfectly "smooth" on empty slices).
- **Decision:** keep the map boxes; drop the location boxes.

### C1 — A learned label-free score (3–4 Dec)
- **Why:** the old score could not recognise the right answer, especially at the gland's ends.
- **What (v1):** two small models trained on RUNMC with "never seen" maps: one predicts **how good an outline is**, one predicts **whether the prostate is on a slice**.
- **Result (v1):** at RUNMC a big gain (DP 0.761 → 0.892). At the new hospitals **worse** than the old score (0.627 vs 0.683). It relied on nnU-Net's absolute confidence, which drops at new hospitals.
- **What (v2):** features compared **within each scan**, plus training on deliberately **weakened** maps.
- **Result (v2):** ranks single outlines much better than MedSAM's own confidence (Spearman **0.81 vs 0.67**). But the final 3D result was not better (0.671 vs 0.683): it loses on the 2 scans where nnU-Net fails.
- **Decision:** by the rule written before the run, **keep the old score**. The learned score stays as an extra arm and an honest finding for the paper.
- **Mistake found and recorded:** the "perfect answer scores highest" check cannot work for the learned score (DP always finds its exact best). It will be replaced.

### Quick review (4 Dec)
- **Finding:** **our method and MedSAM2 fail on different scans.**
  - Where nnU-Net misses the prostate (BIDMC), MedSAM2 scores 0 but our search still finds part of it.
  - Where nnU-Net draws too small (BMC Case28, BMC Case14, HK Case42), MedSAM2's tracking does better than any of our boxes.
  - Taking the better of the two per scan would give 0.735.
- **Decision:** give the colony **MedSAM2's outlines** as extra options, together with the **old U-Net's boxes** and **"neighbour" boxes** (a box made from a good outline on the next slice). This is a simple form of the proposal's "MedSAM2 plug-in" contribution.

### Audit (4 Dec)
- Checked everything against the proposal and both plans (`AUDIT_V11.md`). Steps were done correctly; all changes are documented.
- **Gaps found:**
  - HD95, slice jumps and candidate recall are not yet computed in v1.1 (to add in the final test);
  - research question 6 (MedSAM2) had been rewritten in the plan, and must be answered or stated as not done;
  - many choices were made on only 12 scans (protected by pre-written rules and by the final test).

### C6 — The colony with all the v1.1 parts, against every method (4 Dec)
- **What:** pass A chose the candidate set and the judge; pass B ran every method on that choice with the same budget.
  - **C2:** the map boxes.
  - **C2+:** C2 + old U-Net + MedSAM2 outlines + neighbour boxes.
  - **Judges:** old; or mixed (learned outline quality + the old "no organ" rule).
- **Check:** it reproduced the earlier 0.683 exactly.
- **Pass A:** **C2+ with the old judge** won. The best possible choice jumped from **0.775 to 0.885**, almost the maximum (0.887): **a good outline now exists on almost every slice.** The mixed judge was worse.
- **Pass B results:**

| Method (12 development scans) | 3D Dice |
| --- | --- |
| perfect choice (upper bound) | 0.885 |
| **ours (ants: MMAS + DP seed + nudging)** | **0.741** |
| ants without nudging | 0.740 |
| Ant System | 0.730 |
| DP | 0.729 |
| GA | 0.699 |
| best box | 0.698 |
| simulated annealing | 0.694 |
| MedSAM2 alone | 0.666 |
| PSO | 0.644 |
| random search | 0.638 |
| nnU-Net alone | 0.600 |
| MedSAM + nnU-Net box on every slice | 0.542 |

- **By hospital (ours):** HK 0.875, BMC 0.803, BIDMC 0.545.
- **Statistics (12 scans):** ours is significantly better than PSO, random search, nnU-Net alone and MedSAM + nnU-Net box. It is not significantly better than the DP family, GA, simulated annealing or MedSAM2 (too few scans to tell).

### Gate 2 — Good enough for the final test? (4 Dec)
- **Rule (written before):** ours ≥ MedSAM with nnU-Net's box on every slice + 0.02, **and** ours > DP.
- **Result:** ours 0.741 ≥ 0.562 ✅ and 0.741 > 0.729 ✅ → **PASSED. Go to the final test (E1).**

## 5. All the main numbers in one place (12 development scans)

| Stage | Best result | Note |
| --- | --- | --- |
| nnU-Net alone | 0.600 | strong at home (0.916), weak away |
| MedSAM2 alone (fair) | 0.666 | 0.836 with a perfect box |
| Phase 2 method (old U-Net) | 0.700 | the result before v1.1 |
| C1 + C2 (DP, old score, map boxes) | 0.683 | more boxes; learned score not better |
| **C6: ours (C2+, old score, ants)** | **0.741** | **best of all methods** |
| Perfect choice with C2+ | 0.885 | the right outline almost always exists |
| MedSAM with a perfect box on every slice | 0.887 | the ceiling of our approach |

## 6. What we have learned (the paper's findings)

1. **Specialist networks fail at new hospitals:** nnU-Net drops from 0.916 to 0.600, and the stronger network at home generalises worse than the weaker one.
2. **MedSAM2 is strong only with a good box:** 0.836 → 0.666 with a realistic box. It cannot recover from a wrong box and overshoots the organ's ends.
3. **Searching over the outlines of two foundation models works:** our colony, choosing slice by slice between MedSAM and MedSAM2 outlines, beats every single model and every other search algorithm (0.741).
4. **The candidate problem is solved; the judge is now the bottleneck:** the right outline exists almost everywhere (0.885), but the label-free score picks wrong at the gland's ends (now too many slices drawn beyond the end).
5. **A learned judge ranks outlines better but inherits the proposer's hospital problem:** honest, reportable.
6. **Touching abdominal organs really conflict** (17.5% overlap): competing colonies are needed. This is the journal version's experiment.
7. **Ants vs DP:** the colony is the best search, but only slightly ahead of DP (+0.012). Most of the gain comes from the candidates.

## 7. Every decision, in order

| Date | Decision | Why |
| --- | --- | --- |
| 1 Dec | Follow the v1.1 plan; write the work plan with gates | Phase 2's gain was too small for a paper |
| 1 Dec | Add clean test sets (Prostate158, WORD) | MedSAM trained on our sources |
| 1 Dec | B2 verdict GO | pancreas–duodenum overlap 17.5% |
| 2 Dec | Keep 100 epochs for all nnU-Net folds | consistency; fits in the time |
| 2 Dec | Deadline about 12 Dec → short plan; abdomen work to the journal version | the full plan needs weeks |
| 2 Dec | Conference first, then an extended journal version | allowed with enough new material |
| 2 Dec | No ready-made abdominal segmenter (e.g. TotalSegmentator) as proposer | no honest "never seen" maps, unknown leakage, inconsistent method |
| 3 Dec | Gate 1 passed → method-paper path | gap 0.287; competing colonies justified |
| 3 Dec | Build C1 and C2 together | the score is trained on the candidates |
| 4 Dec | Keep the old score (C1 v2 rule) | best 3D result on development scans |
| 4 Dec | Add MedSAM2 outlines, old U-Net and neighbour boxes (C2+) | our method and MedSAM2 fail on different scans |
| 4 Dec | Record future MedSAM2 ideas (keyframe plug-in, hybrid, semi-automatic) | possible journal work or a new project |
| 4 Dec | C6 rule chose C2+ with the old judge; Gate 2 passed → E1 | 0.741, best of all methods |

## 8. Problems and mistakes (all recorded and handled)

- B1 run 2 restarted from zero → safety stop added.
- B2's first run failed (AMOS file search, encrypted WORD zip) → fixed and checked on real files.
- C1 + C2's first run used the CPU → results unaffected; instructions now say to check the GPU.
- Location boxes fooled the old score → dropped.
- The "perfect answer wins" check was invalid for the learned score → to be replaced.
- Research question 6 was rewritten in the plan → recorded; C6 starts to answer it.
- Many choices made on only 12 scans → rules written before each run; the final test decides.

## 9. What comes next

1. **B4 — prepare Prostate158:**
   - convert the scans;
   - whole-gland mask = union of the zones;
   - nnU-Net and old U-Net predictions;
   - MedSAM embeddings.
2. **E1 — the final test, run once,** with the frozen C6 setting (C2+, old score, Phase 2 search settings):
   - on the 74 held-out scans + Prostate158;
   - every method, 3 seeds;
   - adding HD95, slice jumps and candidate recall;
   - statistics.

   C6 took 1.5 h for 12 scans, so E1 must be split over several Kaggle runs, or use fewer seeds for the slowest baselines.
3. **The paper** (8–11 Dec), stating clearly what is not done: competing colonies on real abdominal scans; MedSAM2 keyframe plug-in mode; pheromone memory; other datasets.

**Remaining risks:**
- the held-out numbers may be lower than the development ones (choices were made on the development scans);
- the margin over DP is small;
- BIDMC stays hard;
- time.

## 10. Files

| What | Where |
| --- | --- |
| Notebooks | `prostate/v1.1/notebooks/` (B1, B3, C1 + C2, C1 v2, C6), `amos/v1.1/notebooks/` (B2) |
| Results (finished Kaggle runs) | `prostate/v1.1/results/`, `amos/v1.1/results/` |
| Dated log of every step | `docs/V11_LOG.md` |
| Plans | `docs/WORK_PLAN.md`, `docs/WORK_PLAN_V1.1_SHORT.md` |
| Explanations | `docs/GATE1_DECISION.md`, `docs/C1_C2_EXPLAINED.md`, `docs/AUDIT_V11.md`, `docs/FUTURE_IDEAS_MEDSAM2.md` |
| Literature and leakage | `docs/LITERATURE.md` |
