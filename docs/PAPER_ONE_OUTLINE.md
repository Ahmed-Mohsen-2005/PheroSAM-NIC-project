# One paper: outline and writing plan

*31 December 2026. Decision: one strong paper, not two. Every experiment is listed in `docs/EXPERIMENT_MAP.md`. Numbers here come from that map and `journal/LOG.md`. `[TO RUN]` marks a result that does not exist yet.*

## 1. The one question

> When segmentation fails at a new hospital, what fixes it: a **stronger search**, a **more honest score**, or **better training and design**?

Rule for the whole text: an experiment that does not help answer this goes to the supplement.

**Working title:** *Search, Score or Training? When Nature-Inspired Optimisation Helps Medical Image Segmentation at Unseen Hospitals*

## 2. The answer, with its evidence

| Fix | System 1: MedSAM candidates + selection | System 2: W-Net |
|---|---|---|
| Stronger search | no optimiser beats the exact solver (64 test scans: DV 0.835, best annealing 0.825, best colony 0.816) | ShiftColony - random chains +0.0002 [-0.0008, +0.0012]; tuned fusion 0.868-0.870 against 0.881 untuned |
| More honest score | true score 0.933 against learned score 0.835 (uses labels, so it shows the room, not a method) | tuning on a score that does not transfer lowers the result |
| Better training and design | stronger augmentation of the proposer: 0.595 to 0.674 (12 development scans) | second stage +0.042, slice step (P1 0.884 to 0.895), damaged-mask training +0.043 against exact masks |

**Limits of this table (say them in the paper):**
- The two systems use different training hospitals, scans and slice rules. Never subtract their numbers.
- Damaged-mask training makes the hint **safe**. A network without a hint is almost as good (difference 0.0036, not shown), so do not write "the hint improves the result".

## 3. Contributions (three only)

1. **A label-free estimate of the 3D Dice with an exact solver (DV).** +0.066 [+0.046, +0.087] over MedSAM2 on 64 scans, better on 57.
2. **A two-stage system for unseen hospitals (W-Net), with a measured value for each part.** P1 0.906 and P2 0.880 (mean of three seeds) with one hospital hidden; above nnU-Net in all six hospitals on three folds (P2 +0.040 [+0.025, +0.057]). **On Prostate158 the gain over nnU-Net is not shown** (+0.006 [-0.008, +0.017], rule F32 not passed), and the paper must say this beside the first result, also in the abstract.
3. **A fair study of nature-inspired search on 13 problems, and a three-question check before using it:** is there room, is the search hard, is the score honest?

## 4. Sections

| Section | Content | Source | State |
|---|---|---|---|
| Abstract | question, two systems, the answer, Prostate158 | - | last |
| 1 Introduction | failure at new hospitals; the question; contributions | draft on `fixes` | rewrite |
| 2 Related work | domain generalisation; promptable models; NIC in segmentation; fair benchmarking | draft + new reading | extend |
| 3 Data and rules | six hospitals, Prostate158, cell images; P1 and P2; what was seen before | draft, F27-F32 | extend |
| 4 System 1 | candidates, label-free Dice, DV | draft, method section | shorten |
| 5 System 2 | U1, crop, U2 and U3, slice step, decoder | F27-F35 | write |
| 6 The search methods | eight optimisers, ShiftColony, fusion tuning, budgets | draft, F30, F31 | write |
| 7.1 Segmentation results | fx10; J5; nnU-Net; ablation A1; Prostate158 (rule not passed) | F20-F22 (`fixes`), F47, F48, F50 | tables from J7 |
| 7.2 Search inside both systems | fx10a benchmark, J4, M1, J5c | same | write |
| 7.3 Search on other problems | N1, N2, N3 with the prediction logged before each run | F44-F46 | write |
| 7.4 The 13 cases | one table | `EXPERIMENT_MAP.md` | ready |
| 8 Discussion | the three-question check; when to use NIC | - | write |
| 9 Limitations | section 6 below | - | write |
| Supplement | Phase 1-2, AMOS, v1.1-v1.3, E1, fx1-fx9, prompt search, UA-MOACO, F26, M2, J1d | logs | copy tables |

**Main figures (6):** (1) both systems in one picture; (2) DV against MedSAM2 per scan; (3) optimisers against budget; (4) W-Net against nnU-Net per hospital; (5) the 13 cases by gain over the strongest rival; (6) example masks, good and bad.

## 5. Decision to settle first: simulated annealing

Count simulated annealing as a **rival** (not nature-inspired) everywhere. N2 and N3 logged it that way before their runs. The logged fx10 tests compare single algorithms, so none of them changes; only the words change (the best nature-inspired method becomes ant colony system, 0.816).

## 6. What the paper must admit

1. Nature-inspired search beat the strongest rival clearly in one case of 13 (filter programs), and most of that gain comes from one image type.
2. The three questions were written after most cases. Only N1-N3 had logged predictions, so the check is **supported, not proven**.
3. The rules were dated in our own log, not in a public registry.
4. Prostate158 and the 64 test scans were used once before, by the old pipeline.
5. MedSAM was pretrained on the six prostate hospitals.
6. P2 passed its limit by 0.0011 with one seed. No significance claim against Mamba-Sea (0.900), whose per-scan results we do not have.

7. The final test on Prostate158 did not pass its rule against nnU-Net (F50). The clear gain on the three folds comes for about 60 % from one hospital (I2CVB).

## 7. Runs still needed

All runs are done (F53, F55). The table below is history.

| Order | Run | Inputs | Time (estimate) |
|---|---|---|---|
| 1 | `j6d_look`: per-exam look at Prostate158, exploratory (F52) | J6c | 10-20 min, no GPU |
| 2 | `j5f_seed1` and `j5g_seed2`: the final system with two more seeds (F51) | J4d | about 5.5 h each |
| 3 | `j7_report` a last time (new version, reads the seeds) | as before, plus J5f and J5g | minutes |

More seeds change only how J5 is reported (the mean of three seeds, whatever it is). They do not change the result of J6c.

## 8. Order of writing

**Springer version, 2 January 2027:** rewritten for `sn-jnl`, 11 detail tables in the appendices, review in `paper/REVIEW.md`.

**Status, 2 January 2027:** the long version is in `paper/main.tex` (sources: `paper/SOURCES.md`): literature table, data processing, equations, pseudocode, settings, cost, ablations, generalisation and seeds. Open: two declarations (competing interests, each author's work), and the first compile.

1. Sections 3, 4 and 6: no new result needed.
2. Section 5 and results 7.2-7.4: all results exist.
3. Related work: read the closest papers in full; check that the three-question check is new.
4. Results 7.1 after J6c and J7.
5. Discussion, introduction, abstract.
6. Compile, then check every number against its source file.
