# Referee-style review of the paper

*2 January 2027. An internal review written with an AI assistant, not a real journal review. It judges the version before the Springer rewrite and says what the rewrite fixed.*

## Summary
The paper asks whether stronger search, a better score, or better training and design improves segmentation at unseen hospitals. It tests nature-inspired search on 13 problems inside and outside two prostate MRI systems.

## Score

| Criterion | Score / 10 | Reason |
|---|---|---|
| Question and relevance | 8 | useful question, rarely tested with strong comparators |
| Novelty | 6 | the study and the label-free score are new as far as we found; the network parts are known ideas |
| Evidence | 6 | strong inside the development hospitals, not confirmed on Prostate158 |
| Statistics and honesty | 8 | intervals, corrections, failed criteria reported |
| Reproducibility | 7 | code, notebooks and log are public; no README, licence or release yet |
| Presentation | 5 before, about 7 after the rewrite | was too long and informal |

**Recommendation: major revision.** A careful empirical study, not a state-of-the-art method paper.

## Strengths
1. Structured solvers and random search are compared with equal budget limits.
2. The error of the search is separated from the error of the score (0.835 against 0.933 with the true score).
3. Criteria that were not met are reported.

## Major points

| # | Point | Status |
|---|---|---|
| M1 | System 2 is not confirmed on the independent cohort: +0.006 [-0.008, +0.017] | stated in abstract, results, limitations; cannot be fixed by writing |
| M2 | nnU-Net is 2D, 100 epochs, one seed; System 2 averages a 2.5D and a 3D network | **needs new runs**; the most likely request of a referee |
| M3 | About 60 % of the System 2 gain comes from I2CVB | stated |
| M4 | Nature-inspired search clearly wins once in 13, and the 13 cases share scans | stated; the three checks are "supported, not proven" |
| M5 | The MAX-MIN colony often stopped before its 1,000 evaluations | stated; a rerun would reuse the test scans |
| M6 | Two systems and 13 problems make the story hard to follow | rewritten around one question; details moved to the appendices |
| M7 | The six hospitals guided the design of System 2 | stated |

## Minor points

| # | Point | Status |
|---|---|---|
| m1 | Informal words ("signs", "room", "look") | fixed |
| m2 | DV called "exact" although the smoothness term has no proof | fixed: "structured solver" in text, tables and figures |
| m3 | "Logged rules" can be mistaken for a public registration | fixed: "pre-specified", defined as written in our project log |
| m4 | Too many tables in the main text (27) | 16 in the main text, 11 in the appendices |
| m5 | Figure labels ("fitness", "exact") differed from the text | fixed: charts redrawn from the same data |
| m6 | No statement on AI tools | open; the authors chose not to include one, check the journal policy |
| m7 | The name W-Net is used by other papers | open; one macro (`\sysB`) changes the system name in the text |
| m8 | The qualitative figure shows only System 1 | open |
| m9 | No clinical reading of the results | open; needs a clinical opinion |

## What would raise the chance most
1. nnU-Net with more seeds and a 3D configuration in the same folds (M2).
2. The three checks on another organ, with predictions written before the runs (M4).
3. A README, a licence and a fixed release of the code.
