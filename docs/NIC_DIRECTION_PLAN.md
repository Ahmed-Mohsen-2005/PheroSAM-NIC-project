# Which NIC contribution? Literature check and short plan

*27 December 2026. No GPU was used. The user approved M2 on the same day. Its rule is log entry F40 and its notebook is `journal/notebooks/m2_score.ipynb`. Where this plan and F40 differ, F40 counts. **Result (F41): both parts of the rule failed, so the third row of the decision table applies: the paper is part A with more cases, plus the full system.** The new cases are proposed in `docs/NIC_NEW_PROBLEM_PLAN.md`.*

## 1. Short answer

- **The paper can stay a NIC paper.** The best route has two parts: (A) a **pre-test** that says when a nature-inspired optimiser is worth using, and (B) one new problem, **M2**, where the pre-test is applied and NIC may really help.
- In this limited search I found no paper that proposes such a pre-test for segmentation. That is not proof that none exists.
- Part A alone is mostly negative results. Part B decides how strong the paper is.

## 2. What is already published

| Paper | What it does | What it means for us | How I read it |
|---|---|---|---|
| [Critical review of metaheuristics for medical AI, *Algorithms* 2026](https://www.mdpi.com/1999-4893/19/12/1049) | review of 169 studies; says the evidence does not establish consistent superiority over conventional methods | supports our question; it has **no experiments and no pre-test** | abstract, introduction and methods; the rest as a summary |
| [Valsecchi et al., WCCI 2014](https://sci2s.ugr.es/sites/default/files/ficherosPublicaciones/1894_Valsecchi-etal-WCCI14-97-104.pdf) | a GA learns the weights of a segmentation method from examples; GA beat random and grid search on 4 datasets (brain MRI Dice 0.758, 0.729, 0.724) | **a case where NIC helped.** Also a limit: "NIC learns the weights of a segmentation score" is **not new by itself** | results and discussion |
| [Large-scale benchmarking of metaphor-based heuristics, 2024](https://arxiv.org/abs/2402.09800) | 294 implementations on standard functions; budget and measure change the ranking | the benchmark design must be fixed first | abstract |
| ["Beyond metaphors", *npj Artificial Intelligence* 2026](https://iridia.ulb.ac.be/~mdorigo/Published_papers/All_Dorigo_papers/CamStuDor2026npjAI.pdf) | leading ant-colony authors argue against new metaphor algorithms | **a renamed or slightly changed ant colony is a weak contribution** | search summary |
| [*Swarm Intelligence* editorial](https://tsukuba.repo.nii.ac.jp/record/2004150/files/SI_16-2-1.pdf) | the journal rejects "novel" metaphor algorithms without strict conditions | same | search summary |
| [HPO x ELA, 2022](https://arxiv.org/abs/2208.00220) | measures landscape features of tuning problems | the closest method family to our pre-test; must be cited and compared | search summary |
| [EvanySeg, 2024](https://arxiv.org/abs/2409.14874) | a network predicts mask quality without labels and picks the best mask | a baseline for M2 | abstract |
| [MedSAMix, 2025](https://arxiv.org/abs/2508.11032) | Bayesian search merges segmentation models, guided by labelled Dice | near, but no evolution and no unseen-hospital test | most of the text |
| [Decision-focused learning survey, 2024](https://arxiv.org/abs/2307.13565) and [evolved perturbations, IJCNN 2025](https://people.cs.nott.ac.uk/pszjds/research/files/dls_ijcnn2025.pdf) | learn a model through an optimiser; evolution samples the training points | the theory behind M2; gives the gradient-based rivals | abstract; parts of the text |

**Must be read in full before we cite them:** every row not marked as read in full. The exact dynamic-programming paper for Otsu thresholds ([Merzban and Elbayoumi 2019](https://www.bohrium.com/paper-details/efficient-solution-of-otsu-multilevel-image-thresholding-a-comparative-study/812997636406640642-2452)) could not be opened and matters for part A.

## 3. Part A: the pre-test (three questions before using NIC)

1. **Room:** with a perfect choice, how much would the final Dice improve?
2. **Hard search:** do random search, an exact method or a gradient method already get there with the same budget?
3. **Honest score:** does a higher score really mean a higher Dice?

NIC is worth using only if there is room, the simple methods fall short, and the score is honest.

| Our case | Room | Hard search | Honest score | What happened |
|---|---|---|---|---|
| Choosing boxes (course project) | yes, 0.097 | **no**, an exact solver exists | partly | the exact solver won |
| Choosing training changes (J4b, one seed) | **not seen**: all arms within 0.0043 | not tested | weak (F34) | ants = random |
| Fusing the networks (M1) | yes, 0.0275 | **no**, GSK +0.0025 only | **no**, agreement made it worse | no NIC built |

**Weak points a reviewer will raise**
- The first two cases were judged after we knew the result. Only M1 had its rule written first. A pre-test must *predict*, so it needs new cases, with the prediction logged before the run.
- Three cases, one organ. We need about three more, at least one from published NIC work (for example multilevel thresholding, where an exact method exists) and at least one where NIC wins.
- The course paper already asks "when do nature-inspired optimisers beat exact search?". The journal paper must be clearly larger and must say so.

**Correction.** The 0.851 against 0.834 win of the ants (true score, 28 scans, old Phase 2 setup) is **not** solid evidence that NIC wins: in the final pipeline the same gain shrank to +0.001 (`fixes/FIXES_LOG.md`).

## 4. Part B: M2, NIC learns the score

**Idea.** M1 showed that the missing piece is a score that knows which choice is good. In M2, NIC does not search for the segmentation. It **trains the score**: a very small network (162 weights) looks at label-free signs of each candidate mask (confidence, agreement of the three networks, area, change from the neighbour slices, position in the scan) and also scores "no prostate here". The exact decoder then picks the best 3D result. NIC changes the weights to raise the **final Dice on the training hospitals**.

**Why NIC could help here**
- The final Dice after an exact decoder moves in steps, so ordinary gradients do not work directly.
- 100-300 weights is far more than the 8 numbers of M1, so random search should do badly. *This is an expectation, not a result.*
- Our pilot gave a small signal in the same direction on older data (F26, post hoc): NIC-trained score +0.014 / +0.015 on unseen hospitals; the same parameters trained by squared error lost 0.059. But random search also got +0.011.

**The fair rivals:** random search; the same network trained by squared error; the same network trained by gradient on a smoothed decoder; a standard tree model. GSK, DE and CMA-ES get the same number of evaluations.

**Proposed rule (to be logged before the run), P2, hospital means, each hospital hidden once**
- (a) **Useful:** the NIC-trained score - current system >= +0.01, 95 % interval above 0.
- (b) **NIC needed:** the NIC-trained score - the best rival >= +0.005, 95 % interval above 0.

| Result | Decision |
|---|---|
| (a) and (b) hold | design our own NIC equation for this problem (noisy fitness from few hospitals), with ablations. **Strongest paper** |
| only (a) | the score improves the system, but NIC is not the reason. A segmentation paper with part A |
| (a) fails | stop looking for a NIC win on this data. Paper = part A with more cases |

**Cost.** One notebook, no network training; it reads the maps that J1c saved. My estimate is 1-2 hours on Kaggle; the smoke run will print a measured one.

**Limits.** All six hospitals have been looked at many times, so a win here needs the single Prostate158 test at the end. As in M1, the networks behind the tuning maps had seen the tested hospital, which flatters every trained score.

## 5. My estimate of the chances (judgement, not measured)

| Outcome | Chance |
|---|---|
| M2 (a) holds | about 35-40 % |
| M2 (a) and (b) hold | about 15-20 % |
| A decent journal accepts part A + the full system, even if M2 fails | about 50-60 %, after adding new cases |

## 6. Order of work

1. Choose the direction (this document).
2. Log the M2 rule, build M2, run it (1-2 h).
3. J5d and J5e (nnU-Net, about 6 h each) can run at any time; every version of the paper needs them.
4. After M2: either the new NIC equation, or the extra cases for part A. J4c (second seed for the ants) is needed if J4b is used as a case.
5. Freeze, final system (J5, J6), then Prostate158 once.
