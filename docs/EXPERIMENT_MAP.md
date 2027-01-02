# Every experiment and what it showed

*31 December 2026. Covers all 7 branches on GitHub. Numbers come from the logs and result files named in each row. The headline numbers of Phase 2, C6, E1, fx3, fx10, fx12, AMOS and the V2 runs J4c-J5e, A1 and N1-N3 were also checked in the printed output of the notebooks. The other numbers were copied from the logs, not checked again.*

## 1. How many notebooks

143 different notebook files: **74 contain results**, 69 are the code versions. The 74 include repeated, partial and smoke runs, so they are fewer than 74 separate experiments.

| Branch | Content | State |
|---|---|---|
| `phase-1-proposal` | proposal, week-7 baseline | done |
| `main` | data pointer only | no experiments |
| `phase-2`, `failed-experiments` | Phase 1-2, abdominal CT, v1.1, v1.2, v1.3, final test E1. `failed-experiments` adds plans that were never run | done |
| `fixes` | fx1-fx12, final test fx10, full paper draft | done |
| `ua-moaco` | multi-objective colony (F24, F25) | stopped by its own rule |
| `V2` | W-Net, ShiftColony, M1, M2, N1-N3, A1, J5 | J6 and J7 done; final test against nnU-Net not passed (F50) |

## 2. The story in five stages

Dice in different stages is **not** comparable: the training hospitals, the scans and the slice rule differ.

| Stage | Idea | Main result | Lesson |
|---|---|---|---|
| 1. Phase 1-2 | small U-Net gives boxes, MedSAM draws, ants choose | 74 scans: ours 0.751, DP 0.744 | works, but the gain is tiny |
| 2. v1.1 and E1 | nnU-Net boxes, more candidates | beats MedSAM + nnU-Net box by 0.158 and 0.212; on Prostate158 DP 0.784, ours 0.759 | searching a wrong score harder gives worse masks |
| 3. fx1-fx12 | the score becomes an estimate of the 3D Dice, solved exactly (DV) | 64 scans: **DV 0.835**, MedSAM2 0.769 | the exact solver beats all nature-inspired methods |
| 4. UA-MOACO | colony sets the score's parameters | +0.003 over DV, rule not met | better answers are in the archive (0.879 with labels), but no label-free score finds them |
| 5. V2 | own network (W-Net), five training hospitals | **P1 0.906, P2 0.880** (mean of 3 seeds, F53) | the best segmentation; ants are not part of it |

## 3. Every place where nature-inspired search (NIC) was tried

"Rival" is the strongest method without NIC that was run.

| # | Search problem | Data | NIC | Rival | Verdict | Why |
|---|---|---|---|---|---|---|
| 1 | one box per slice, hand-made score (Phase 2) | 74 scans | colony 0.751 | DP 0.744 | small win, did not last | nudging reaches boxes that DP cannot |
| 2 | same, better candidates (E1) | 158 exams | colony 0.759 | DP 0.784 | **loses** | wrong score |
| 3 | one outline per slice, learned score (fx10a) | 64 scans | ACS 0.816, ants 0.812, GA 0.809 | **DV 0.835**; random 0.724 | **loses to exact, beats random by 0.09** | an exact solver exists |
| 4 | prompts for MedSAM2 (fx5, fx9, fx12, fx10b) | 64 scans | colony 0.835 | random 0.834 | tie, four times | almost no room |
| 5 | several organs, competing colonies (AMOS) | CT, 10 development scans | 0.916 | independent colonies 0.916 (also NIC) | tie | the organs do not touch |
| 6 | settings of the score (UA-MOACO) | 76 scans, post hoc | 0.839 (fixed pick) | full grid 0.839 | tie in Dice, wider Pareto front | score cannot pick |
| 7 | weights of the score (pilot F26) | 76 scans, post hoc | DE 0.829, GSK 0.828 | random 0.825; untrained 0.814 | small gain over untrained, little over random | exploratory, no rule |
| 8 | weights of the score (M2) | 116 scans | 0.8666 | random 0.8670; untrained 0.8690 | loses to doing nothing | score does not transfer |
| 9 | training changes, ShiftColony (J4) | 116 scans, 2 seeds | 0.8770 | random 0.8768 | tie | most changes do about the same |
| 10 | fusion of networks (M1, J5c) | 116 scans | GSK 0.868, DE 0.870 | random 0.878; untuned **0.881** | loses | tuning score is not honest |
| 11 | touching cells (N1) | 6 image types | 0.5305 | exact 0.5305 | tie | easy for the exact solver |
| 12 | **filter program (N2)** | 6 image types | **evolution 0.432** | random 0.392; annealing 0.346 (the rival chosen by the rule) | **win, narrow** | no exact solver, large space |
| 13 | shrinking a network (N3) | 6 image types | ants 0.467 | one random choice 0.467 | tie | fine-tuning removes the difference |

**Pattern over the 13 cases:** NIC beats the strongest rival clearly in one (12) and slightly in one (1). It is far above random search in case 3, but there an exact solver is better still.

**Three questions explain the cases:** Is there room? Is the search hard, with no exact solver and with random search failing? Is the score honest, so that a higher score means a better mask?

**What this pattern is not:** a test of the three questions. They were written down after most of these cases. For N1-N3 a prediction was logged before the run. Even the winning case fails the third question (rank correlation 0.18). Many cases share the same scans, so they are not 13 independent pieces of evidence.

## 4. Findings we can defend

1. **The score is the limit, not the search.** On the 64 test scans DV reaches 0.835 with the learned score and 0.933 with the true score. Seen again in E1, UA-MOACO, M1, M2 and J5c.
2. **Searching harder on a wrong score makes masks worse.** On Prostate158 the ranking of the methods by score was the reverse of their ranking by Dice (E1).
3. **A label-free estimate of the 3D Dice, solved exactly, beats MedSAM2:** +0.066 [+0.046, +0.087], 57 of 64 scans, rules written first (fx10).
4. **Ant colonies are good at low budgets:** best nature-inspired methods at 200 evaluations, passed by annealing at 1000 (fx10a).
5. **Training on damaged masks is what makes the hint safe:** +0.043 in P2 against training on exact masks (A1). A network without any hint is almost as good as the full system, so the hint itself is not shown to help.
6. **The W-Net reaches P1 0.906 ± 0.001 (3 seeds)** when one hospital is hidden (published 0.900), and is above nnU-Net in all six hospitals on three folds (0.895 against 0.854 in P1). **On Prostate158 this gain is not shown:** P2 0.885 against 0.879, +0.006 [-0.008, +0.017].

## 5. What we cannot claim

- that ants, or any new equation of ours, beat simple search. ShiftColony, DS-GSK, prompt colonies and UA-MOACO did not;
- that the exact decoder or U1's hint improves the W-Net (A1);
- that the W-Net beats nnU-Net on Prostate158 (the rule was not passed, F50);
- that MedSAM is part of the final V2 system. It is not;
- that the 64 test scans or Prostate158 were never seen. E1 used both once, with the old method; MedSAM was pretrained on the six hospitals;
- a fair comparison between 0.835 (stage 3) and 0.881 (stage 5).

## 6. What to publish: one paper

Decision of 31 December 2026: one strong paper around one question: does a stronger search, a more honest score, or better training and design fix segmentation at a new hospital? The outline, the runs still needed and the writing order are in `docs/PAPER_ONE_OUTLINE.md`. A full draft of the first half exists on branch `fixes` (`new_paper/paper/main.tex`).

## 7. To fix before writing

1. **Simulated annealing changes sides.** fx10 counts it among the nature-inspired methods, N2 and N3 count it as a rival. Proposal: a rival everywhere (see the outline, section 5).
2. State for every case whether its rule was written before the run.
3. Use one measure for the size of a win: difference to the strongest rival, with its interval.
4. Read the closest papers in full and check that the three-question test is new.
5. The draft has never been compiled.
