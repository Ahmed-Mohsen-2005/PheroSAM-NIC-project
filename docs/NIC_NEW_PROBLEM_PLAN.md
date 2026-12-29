# Can NIC win on a new problem? Search result and measurement plan

*29 December 2026. Approved and built; not run yet. The binding rules are in `journal/LOG.md`, entry F42. This follows `docs/NIC_DIRECTION_PLAN.md` (M2, finished).*

## 1. Short answer

- **Touching cells, chosen from a list of candidates, is probably the wrong problem.** It looks hard, but exact solvers already handle it. It is the same trap as DP in our course project.
- **A better problem is evolving a segmentation pipeline.** Evolution builds a small program out of image filters. There is no known practical exact solver, no direct gradient, and the search space is huge. Published work reports good results with very few training images.
- **The gap:** the main paper (Kartezio) does not compare evolution with random search. We can test that fairly.
- We measure both on the same open cell images. Our pre-test predicts: exact wins on N1, evolution beats random on N2. If both predictions hold, the pre-test has shown it can tell the two cases apart.

## 2. What the literature says

| Paper | Finding | What it means for us | How I read it |
|---|---|---|---|
| [Zhang et al. 2017](https://arxiv.org/abs/1709.07337), exact cell selection | choosing cells that do not overlap is an integer program with a linear score; in practice its relaxation usually ends as a whole-number solution; the normalised gap was below 0.1 on 99 %, 80 % and 100 % of the problems in three datasets | strong rival for N1 | web text, partly summarised; result tables not readable |
| [Ultrack, ECCV 2024](https://arxiv.org/abs/2308.04526) | selects and tracks cells with integer programming, up to millions of variables, by solving overlapping time windows | same | web text, partly summarised |
| [Kartezio, *Nature Communications* 2023](https://www.nature.com/articles/s41467-023-42664-x) | evolves filter pipelines (30 nodes, 5 children, 20,000 rounds = about 100,000 evaluations). Best score 0.89 against 0.91 for Cellpose; on average it matched Mask R-CNN with 6 training images instead of 89 | evolution can work here. **It names no random search, annealing or Bayesian rival** | method and main results, in the arXiv version, not the journal version |
| [Biau et al. 2021](https://doi.org/10.5220/0010640000003063) | new insert and delete steps improve evolved filters | its rivals are other versions of evolution, not random search | abstract, method, parts of the results |
| [Network stacking with genetic programming, 2023](https://run.unl.pt/bitstream/10362/159556/1/Semantic_segmentation_network_stacking_with_genetic_programming.pdf) | genetic programming combines several segmentation networks | **"evolution combines networks" is not new either** | search summary only; the page was blocked |

**Not new, so we cannot claim it:** evolving segmentation pipelines, or combining networks with genetic programming.
**Possibly new, still to be checked in full texts:** a fair test of evolution against equal-budget rivals here, a pre-test that predicts the answer, and an evolution step made for unseen image types (section 6).

### Did we already do this? (checked 29 December)

The code of all 126 different notebooks on all GitHub branches was searched, together with the journal code. **No run evolves a filter program that makes the segmentation.** The closest work is J4:

| | J4, ShiftColony | N2, proposed |
|---|---|---|
| What is chained | MRI changes (blur, noise, contrast, ...) | filters, edges, thresholds, mask operations |
| What it is applied to | training images | the image to be segmented |
| What makes the mask | the W-Net | the evolved program itself |
| Search size | 1-5 steps, 30 choices, 360 tests | up to about 30 steps, about 20,000 tests |
| Result | ants = random (seed 0: 0.8765 against 0.8772, F36) | not run |

**J4 is a warning:** searching over chains of image operations gave ants no advantage there. N2 differs in its much larger budget and in its direct score, but that is a reason to test, not a proof.

## 3. Data

[BBBC038, the 2018 Data Science Bowl nuclei](https://bbbc.broadinstitute.org/BBBC038): about 840 images, 37,333 hand-marked nuclei, public domain (CC0) according to its paper. It mixes fluorescence, brightfield and stained tissue, so we can test on an image type that was not used in training, like an unseen hospital.

To check in the first cell: number of images, image types, duplicates. Sources disagree on the exact counts.

**Split, fixed before the run:** by image type, so near-identical images do not cross. Three parts: *search* (evolution sees the labels), *check* (the measurement below), *final* (closed until a new algorithm is frozen, then used once). If there are too few image types for this, the split is redesigned before anything is logged.

## 4. The two measurements

### N1: choose cells from overlapping candidates
- Candidates: many thresholds and watershed settings per image. Score: a small model that rates each candidate, trained on the search part.
- Arms: greedy, random search, GA, ant colony, exact integer program (open solver, time limit 60 s per image).
- **Prediction: exact wins or ties.** It holds if the exact solver proves the best solution on at least 95 % of the images within the limit.

### N2: evolve a filter pipeline
- Every search arm uses the same filter list, the same maximum length, the same last step (watershed), the same images and the same number of evaluations (10,000). Training: 10 images. 6 hidden image types x 3 seeds.

| Arm | Type |
|---|---|
| evolution, standard (1 parent, 5 children) | NIC |
| genetic algorithm with a population | NIC |
| random search | rival |
| random search with the same pipeline sizes as evolution | rival, removes an unfair size advantage |
| simulated annealing | rival |
| Otsu threshold + watershed | simple method |
| small U-Net trained on the same 10 images | learning method |

- **Prediction: evolution beats random search.**

### N3: shrink a segmentation network (added 29 December)
- A small U-Net must lose channels until it costs 25 % of the original. Then every small network gets the same short fine-tuning.
- NIC: genetic algorithm, ants. Rivals: one random choice, small weights, small effect (Taylor), random search, random search guided by weights, annealing.
- **Prediction: NIC does not win after fine-tuning.** [Li et al., CVPR 2022](https://arxiv.org/abs/2205.05676) found random choice to be a very strong rival, and pruning with NIC is already published. An earlier suggestion that this was a likely NIC win was too optimistic.

## 5. Rules

The rules are in `journal/LOG.md`, **entry F42**, written before any run. F42 replaces the draft that was here. Main changes: N3 added; 97.5 % intervals, because N2 and N3 give two chances; 6 hidden image types x 3 seeds; the best method is chosen on 20 other images.

## 6. If it passes: where our own equation could go

Ideas only, chosen after the measurement:
- **Fitness for unseen image types:** reward the worst image type, not the average, so that evolution does not overfit to the easy ones.
- **Ants that build the pipeline:** pheromone on "which filter follows which", learned over image types. It must beat standard evolution at the same budget.

Each needs an ablation, the rivals of section 4, and one test on the closed *final* part.

## 7. Cost, chances and limits

- **Cost (estimates):** N1 about 1 h CPU; N2a 3-7 h CPU; N2b about 40 min GPU; N3 about 2-4 h GPU. N2a's smoke run prints a better number.
- **My judgement, not measured:** N2 question 2 holds about 40-50 %; all four hold about 20-25 % (both lowered after comparing with J4); if so, a new step beats standard evolution about 30-40 %.
- **Reviewer risk 1:** standard evolution with one parent is close to hill climbing. The simulated annealing arm answers this. If annealing ties, the win belongs to local search, not to NIC.
- **Reviewer risk 2:** cells and prostate in one paper. The link is the pre-test, and the text must say so from the first page.
- **Kartezio's code is for non-commercial use.** We write our own small version and cite theirs.
- All problems we tried are reported, including the ones where NIC lost.

## 8. Order of work

1. Push the rules (F42, F43) and the notebooks.
2. Smoke run of each notebook, then N1, N2a, N2b (needs N2a) and N3 in full.
3. The prostate runs (J4c, J4d, J5, A1) continue independently.
