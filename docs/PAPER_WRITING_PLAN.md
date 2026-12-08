# PheroSAM-3D — step-by-step plan to write the paper (8–12 December 2026)

*Written 8 December 2026. Course paper due about **12 December**. All results are final (E1 done 5 Dec; `V11_LOG.md` entry 47). This plan says what to write, in which order, from which files, and how to know each step is done. Background for writers: `docs/PROJECT_SUMMARY_FOR_TEAM.md` (all findings in plain words) and `docs/PAPER_ASSESSMENT.md`.*

**Why this order:** write the parts with ready material first (method, setup, results), the hardest thinking part next (analysis), and the introduction and abstract **last**. They are much easier once the rest exists.

---

## Overview

| Step | Day | What | Output |
| --- | --- | --- | --- |
| 0 | 8 Dec | Decisions: story, authors, template, who writes what | Agreed list (1 hour) |
| 1 | 8 Dec | One "numbers sheet", the single source of every number | `docs/paper/numbers.md` |
| 2 | 8 Dec | Tables and figures | 3 tables + 4 figures |
| (opt.) | 8–9 Dec | Formula check in our v1.1 setup (Kaggle, in parallel) | 1 number for section 6 |
| 3 | 9 Dec | Method | Section 3 |
| 4 | 9 Dec | Experimental setup | Section 4 |
| 5 | 9 Dec | Results | Section 5 |
| 6 | 10 Dec | Analysis: why the colony doesn't win | Section 6 |
| 7 | 10 Dec | Related work + references | Section 2 |
| 8 | 10 Dec | Discussion, limitations, conclusion | Sections 7–8 |
| 9 | 11 Dec | Introduction, abstract, title | Section 1, abstract |
| 10 | 11 Dec | Checks: numbers, claims, references, length | Checked draft |
| 11 | 12 Dec | Final read, format, submit | Submitted paper |

---

## Step 0 — Decisions (8 Dec, about 1 hour, whole team)

Decide and write down:

1. **The story:** the NIC framing (recommended):
   > *"Label-free swarm search over MedSAM box prompts works at unseen hospitals; the label-free fitness gets over-optimised; with a correct fitness, the ant colony beats the exact method."*
2. **Title** (draft): *"Swarm Search over Box Prompts for Label-Free 3D Segmentation with MedSAM: Gains under Domain Shift and the Limits of Proxy Fitness"*.
3. **Authors and order**, and how Ahmed's experiment is credited (section 6.2 is built on it).
4. **Format:** the course's required template, if any; otherwise a standard 2-column conference template (e.g. IEEE, LaTeX or Word), about **8–10 pages** + references.
5. **Who writes what** (suggestion; change as you like):

| Person | Writes | Because |
| --- | --- | --- |
| Omar | Method, Setup, Results, figures | Ran B1–E1; knows the pipeline and numbers |
| Ahmed | Analysis 6.2 (correct-fitness check), 6.4 (fitness attempts), part of Related work | His v1.2 / v1.3 experiments |
| Abdelrahman | Related work, Introduction draft, reference check, final proofreading | Fresh eyes; checks that the paper is clear to outsiders |

**Done when:** all five decisions are written at the top of the draft.

---

## Step 1 — The numbers sheet (8 Dec, 1 hour)

Make `docs/paper/numbers.md`: **every number the paper uses, with its source file.** Writers copy numbers only from this sheet. It prevents typos and contradictions.

| Group | Numbers | Source |
| --- | --- | --- |
| Main table (both test sets) | All methods' Dice, HD95, failures < 0.5 | `prostate/v1.1/results/v11_e1_analysis_results.ipynb` (main tables) |
| Comparisons | Ours − each method, CI, Holm p | Same notebook (Gate 3 cell) |
| Ablations | DP seed, C2 only, learned judge | Same notebook (ablations) |
| Judge vs Dice | 7 optimisers' judge score and Dice, 43/43 | Same notebook (section 5b) |
| Gaps, recall, failure flag | Selection / candidate gap, recall, AUC | Same notebook (cells 10–12) |
| Per hospital, gland thirds | | Same notebook |
| Motivation | nnU-Net 0.916 → 0.600; MedSAM2 0.836 / 0.666; MedSAM perfect box 0.887 | `V11_LOG.md` entries 24–26 |
| Development (C6) | 0.741 etc. | `V11_LOG.md` entry 33 |
| Fitness attempts | C1, C1 v2, C7 | `V11_LOG.md` entries 28, 30, 42 |
| Ahmed's check | 0.851 / 0.834 / 0.831; v1.2 / v1.3 numbers | `prostate/v1.1/Ahmed_notebooks/FITNESS_V3_v13_report.md` |
| Phase 2 comparison | 0.751, per hospital | `docs/PheroSAM-3D — Phase 2 findings (Steps 1–7).md` |
| Leakage, overlap | MedSAM training data; 17.5% | `V11_LOG.md` entries 3, 13 |

**Done when:** every number in `PROJECT_SUMMARY_FOR_TEAM.md` sections 6–7 appears in the sheet with its source.

---

## Step 2 — Tables and figures (8 Dec)

Make them before writing. Each section is then written "around" its table or figure.

| # | Content | How |
| --- | --- | --- |
| **Table 1** | Main results: 13 methods × 2 test sets (Dice, failures) + perfect choice | From the numbers sheet |
| **Table 2** | Ours − each optimiser and baseline, both sets, 95% CI and Holm p | From the numbers sheet |
| **Table 3** | Ablations (DP seed, candidates, learned judge) | From the numbers sheet |
| **Fig 1** | Pipeline: helpers → candidates → MedSAM → judge → DP / colony → 3D outline | Draw (draw.io / PowerPoint), based on the diagram in `PROJECT_SUMMARY_FOR_TEAM.md` section 4 |
| **Fig 2** | **Judge score vs real Dice for the 7 optimisers** (the reversed ranking): the key figure | Small CPU notebook from `e1_judge_vs_dice_*.csv` (analysis output) |
| **Fig 3** | Example slices: ours / DP / MedSAM2 / nnU-Net / ground truth, on 2–3 scans (one success, one "end of gland" error, one BIDMC) | CPU notebook from the E1 `masks/` outputs + the B4 / B1 images |
| **Fig 4** | Correct-fitness check: colony vs exact method vs perfect choice | Bar chart from 3 numbers (or a small table) |

**Done when:** all tables have numbers and all figures exist as image files.

---

## (Optional, in parallel) — the formula check in our v1.1 setup

- **What:** on the 12 **development** scans, run the colony and DP with a judge that uses the **true** precision of each outline (an upper-limit experiment, like Ahmed's).
- **Why:** it makes the key claim of section 6.2 come from our exact final pipeline, not only from Ahmed's Phase 2 setup.
- **Cost:** one notebook, about 1–2 GPU hours. Development scans only, so the test-once rule is kept.
- **Deadline:** results by **10 Dec** morning. Otherwise, write section 6.2 with Ahmed's numbers only.

---

## Step 3 — Method (9 Dec morning, about 1.5 pages)

| Subsection | Content | Source |
| --- | --- | --- |
| 3.1 Overview | The pipeline in 4 sentences + Fig 1 | `PROJECT_SUMMARY_FOR_TEAM.md` §4 |
| 3.2 Candidates | nnU-Net average and 5 folds at thresholds 0.5 / 0.1 / 0.3 / 0.7, margins 0 / +6 px, enlarged boxes; old U-Net boxes; MedSAM2 outline and box; neighbour boxes; "no organ"; search window (maps > 0.1, ±3 slices) | C2 / C6 notebooks; `V11_LOG.md` entries 27, 32 |
| 3.3 Label-free fitness | Formula: F = Conf + Smooth + Agree; what each term means; KAPPA_EMPTY = 0.5 for empty transitions | E1 notebook (`VolumeProblem`) |
| 3.4 Solvers | DP (Viterbi, exact on Conf + Smooth); MMAS: 20 ants × 30 rounds = 600 evaluations, DP seed, ACO_R nudging ±15% after round 10; **pseudocode box** | Phase 2 Step 5 + E1 notebook |

**Done when:** someone outside the project could re-implement the method from the text.

---

## Step 4 — Experimental setup (9 Dec, about 1 page)

1. **Data:** RUNMC training (30); 12 development scans; 74 held-out (5 hospitals); Prostate158 (158). One table: hospital, scans, role.
2. **Leakage:** MedSAM was trained on the public prostate sources → Prostate158 is the clean test; MedSAM2's list is unknown.
3. **Protocol:** all decisions on development scans; rules (gates) fixed before each run; test sets used once; dated log.
4. **Baselines:** nnU-Net alone; MedSAM + nnU-Net box per slice; MedSAM2 (fair, nnU-Net box); best box; 7 optimisers (random, GA, PSO, SA, Ant System, MMAS without nudging, DP), all with the **same candidates, fitness and budget (600)**; perfect choice as upper limit.
5. **Metrics and statistics:** 3D Dice, HD95, false / missed slices; 3 seeds (1 for random search and PSO); paired bootstrap 95% CI; Wilcoxon + Holm.
6. **Implementation:** frozen MedSAM ViT-B (checkpoint hash), MedSAM2 commit, nnU-Net v2 2D 5 folds 100 epochs, Kaggle T4.

**Done when:** a reviewer can't ask "how exactly was this tested?".

---

## Step 5 — Results (9 Dec afternoon, about 2 pages)

Organise by research question; one paragraph per point, each starting with the finding:

1. **Accuracy (Table 1, Table 2):** Gate 3 met (+0.158 / +0.212 over MedSAM + box); +0.095 / +0.152 over nnU-Net; tie with MedSAM2 (9 vs 19 failures on Prostate158).
2. **Optimiser comparison (Table 2):** the colony beats GA, SA, PSO and random search on Prostate158; tie with DP on held-out; **DP better on Prostate158** (−0.024).
3. **Ablations (Table 3):** candidates +0.061; DP seed +0.017; learned judge −0.078.
4. **Per hospital and gland position** (short, or a small figure): best at BIDMC; the last third is the weakest part.

**Rule:** report results here, explain them in section 6. Say "better" only when the difference is statistically certain.

---

## Step 6 — Analysis: why the colony doesn't win (10 Dec morning, about 1.5 pages)

The heart of the paper. Five short subsections:

| Subsection | Message | Evidence |
| --- | --- | --- |
| 6.1 Fitness over-optimisation | Higher fitness → lower Dice | Fig 2: reversed ranking; 43 of 43 exams; the colony's fitness ≥ DP's on 100% of scans |
| 6.2 With a correct fitness, the colony wins | The search isn't the problem | Ahmed's check: 0.851 > 0.834 > 0.831 (+ the v1.1 check, if run). Label it an upper-limit experiment |
| 6.3 Where accuracy is lost | Selection, not candidates | Selection gap 0.15–0.19 vs candidate gap ≈ 0.09; recall 93–94%; the gland's ends |
| 6.4 Better fitnesses don't transfer | Hard open problem | C1, C1 v2, C6 mixed judge, C7, surrogate Dice v1.2 / v1.3: one short table |
| 6.5 The fitness as a failure flag | Still useful | AUC 0.83–0.86 for spotting failed scans |

**Done when:** a reader understands *why* DP wins and *why* that's a useful lesson for swarm methods.

---

## Step 7 — Related work + references (10 Dec, about 0.75 page)

Four paragraphs, each ending with how we differ:

1. SAM, MedSAM, automatic prompting of SAM.
2. MedSAM2 and 3D / video propagation.
3. Ant colony and other swarm methods in image segmentation.
4. Proxy / surrogate fitness and over-optimisation (surrogate-assisted evolution; Goodhart's law).

**Every reference must be real and checked** (title, authors, year, venue) on Google Scholar. Start from `docs/LITERATURE.md`. **Done when:** every citation has been opened and confirmed.

---

## Step 8 — Discussion, limitations, conclusion (10 Dec evening, about 0.75 page)

- **Discussion:** what the results mean for using foundation models at new hospitals, and for swarm search with proxy fitness.
- **Limitations (write them yourself):**
  - one organ, one imaging type;
  - the fitness doesn't transfer across hospitals;
  - nnU-Net as the proposer lowered held-out vs Phase 2 (0.713 vs 0.751);
  - MedSAM2's training data is unknown;
  - 1 seed for random search and PSO.
- **Future work:** competing colonies for touching organs (17.5% overlap shown), a fitness that resists over-optimisation, combining with MedSAM2.
- **Conclusion:** 3–4 sentences, the same message as the abstract.

---

## Step 9 — Introduction, abstract, title (11 Dec morning)

- **Introduction** (about 1 page, 4 paragraphs):
  1. foundation models need prompts;
  2. automatic prompts break at new hospitals (with numbers);
  3. our idea: prompt selection as swarm optimisation;
  4. contributions (3–4 bullets) + "the paper is organised as…".
- **Abstract** (about 200 words): problem → method → main result → the twist (colony vs DP) → the evidence (correct-fitness check). Draft: `PROJECT_SUMMARY_FOR_TEAM.md` §12.
- **Title:** confirm it matches what the paper actually shows.

---

## Step 10 — Checks (11 Dec afternoon)

| Check | How |
| --- | --- |
| **Numbers** | Every number in the text = the numbers sheet (one person reads, another ticks) |
| **Claims** | Search for "better", "outperform", "significant": each must have a certain difference behind it |
| **No overclaim** | Nowhere says the colony is the most accurate method |
| **References** | All checked (step 7); the citation style is consistent |
| **Figures and tables** | Each one is referenced in the text, readable in black and white, with a caption that explains it alone |
| **Credit** | Ahmed's experiment credited; author list agreed |
| **Length and format** | Within the page limit; template followed |
| **Readability** | Abdelrahman (or someone outside) reads it once and marks every unclear sentence |

---

## Step 11 — Final read and submit (12 Dec)

1. One full read, aloud if possible.
2. Export to PDF; check figures, tables and equations in the PDF.
3. Submit to the course.
4. Tag the code (`v1.1`) and link the repository / notebooks in the paper if allowed.

---

## After 12 December (publication version)

1. Choose the venue (evolutionary / swarm computation conference or journal for this story); read its call for papers: deadline, page limit, anonymity rules.
2. Adapt the course paper: length, template, anonymous version if required.
3. Optional strengthening: the formula check in v1.1 (if not done); a second organ later (journal version).
