# PheroSAM-3D — leakage check and literature search (tasks A1, A2)

*Written 1 December 2026. First pass, done with web searches and by reading MedSAM's supplementary material directly. Before submission, repeat the search in Google Scholar / Scopus and read every paper we cite in full: entries marked "(snippet)" were seen only as a search-result summary.*

---

## 1. Leakage check (A1)

### What MedSAM was trained on

Source: MedSAM supplementary information (Ma et al., *Nature Communications* 2024, Supplementary Tables 1–2), downloaded and read. The tables list every dataset. Datasets **without** a ∗ are "internal" datasets: they were used for training, with a part kept for internal validation. Datasets **with** a ∗ are external: used only for testing, never for training.

| Our data | Comes from | In MedSAM's training pool? |
| --- | --- | --- |
| Prostate RUNMC, BMC | NCI-ISBI 2013 | **Yes** ("NCI-ISBI", internal, 48 scans) |
| Prostate I2CVB | I2CVB | **Yes** ("I2CVB", internal, 19 scans) |
| Prostate UCL, BIDMC, HK | PROMISE12 | **Yes** ("PROMISE", internal, 50 scans) |
| AMOS CT | AMOS 2022 | **Yes** ("AMOS-CT", internal, 200 scans) |
| AMOS MRI | AMOS 2022 | **Yes** ("AMOS-MR", internal, 40 scans) |

Also in the training pool: MSD-Prostate, PI-CAI, AbdomenCT-1K (liver, kidneys, pancreas, spleen), MSD-Pancreas, TotalSegmentator (whole-body organs).

**Conclusion: every scan we test on, prostate and AMOS, may have been in MedSAM's training data.** We cannot tell which individual scans were in MedSAM's training part and which in its internal-validation part.

### What this means for our results

- **Comparisons between search methods stay fair:** every method (DP, GA, PSO, SA, ours, MedSAM alone) uses the same MedSAM, so the leakage helps them all equally.
- **Absolute MedSAM numbers may be too optimistic:** MedSAM with perfect boxes (0.876 prostate, 0.945 AMOS) and every MedSAM-based method may score higher than on truly new scans.
- **Comparisons with networks trained only by us are biased in our favour:** the U-Net / nnU-Net learns only from RUNMC, while MedSAM may have seen the test scans. A reviewer will point this out for "ours vs nnU-Net".
- **"Unseen hospitals" is true for the proposer only**, not for MedSAM. The paper must say "hospitals unseen by the proposer".

### Clean datasets MedSAM never trained on (marked external in its supplement)

| Dataset | Content | Possible use |
| --- | --- | --- |
| **WORD** (150 CT scans, 16 abdominal organs incl. pancreas, duodenum, stomach, liver, spleen, kidneys, colon) | External in MedSAM | **Clean test set for the touching-organs experiment (RQ3):** train the proposer on AMOS CT, test on WORD (a new hospital, unseen by both the proposer and MedSAM) |
| **CHAOS** (MRI T1/T2: liver, kidneys, spleen; 60 scans) | External in MedSAM | Clean CT→MRI test for the easy organs |
| **Prostate158** (158 prostate MRI exams) | Not in MedSAM's tables | Clean external prostate test set (proposer trained on RUNMC) |
| QUBIQ prostate | External in MedSAM | Small; probably too small to be useful |

**MedSAM2's training list (checked 2 Dec 2026): not publicly available.** The paper (arXiv 2504.03600v1, the only version) says its training data are public datasets listed in "Supplementary Table 1", but that table is not in the arXiv HTML, the PDF or the arXiv source files (which contain only the main text, bibliography and four figures); medsam-datasetlist.github.io is a general catalogue of medical datasets and does not say which ones MedSAM2 used; the GitHub README and the Hugging Face card say only "public datasets and newly annotated medical imaging data". **Decision:** treat MedSAM2 as possibly trained on any public prostate set, including our sources and Prostate158, and say so in the paper. B3 and E1 report MedSAM2 on the development/held-out scans and on Prostate158 separately, with this caveat; if the authors' table becomes available, update this paragraph.

**Decision (Omar, 1 Dec 2026): add the clean test sets** (WORD for the organ experiment, Prostate158 for prostate; CHAOS optional), fixed before any result. Rules: `V11_LOG.md` entry 5.

### Text for the paper (draft)

> MedSAM's training pool includes the public collections our test data come from (NCI-ISBI 2013, I2CVB, PROMISE12 and AMOS; MedSAM supplementary Tables 1–2). Our test scans are therefore unseen by the proposer but possibly not by MedSAM. Because every compared search method uses the same frozen MedSAM, this affects them equally; it may inflate absolute MedSAM-based scores and favour MedSAM-based methods over networks trained only on our source hospital. We therefore also report results on [WORD / Prostate158], which MedSAM did not train on. MedSAM2's training datasets are listed only in a supplementary table that is not publicly available; we therefore cannot rule out that it saw any public prostate collection, including Prostate158, and its scores should be read with this in mind.

---

## 2. Literature search (A2)

### Main finding

**We found no published work that uses an ant colony, a swarm, or any metaheuristic to choose box prompts for SAM/MedSAM across the slices of a 3D scan; none that uses dynamic programming over slices for prompt choice; and none that resolves overlaps between organs with competing searches in a training-free SAM pipeline.** The combination remains new as far as these searches show. The closest work and what it means for us:

### 2.1 Searching for prompts at inference time (closest to our method)

| Work | What it does | Why it matters for us |
| --- | --- | --- |
| EVOL-SAM3 (arXiv 2512.24702) | Evolutionary search over prompt hypotheses at inference time (generate–evaluate–evolve); an LLM proposes boxes for SAM 3; 2D, natural images | The nearest "evolutionary prompt search"; must be cited. Different: 2D, LLM-driven, no 3D slice structure |
| RL prompt placement for lesions (arXiv 2412.17943) | Reinforcement learning chooses point prompts for SAM on 4 lesion datasets | Prompt optimisation for medical SAM exists, but with RL, points, 2D |
| SAMPOT / task-driven prompt evolution (arXiv 2310.17128) | Refines a prompt with gradients of a segmentation score | Gradient-based alternative to our search |
| TEPO (Shen et al., 2023) | RL prompt optimisation for SAM | Already in the proposal |
| MedSAM2-Anatomy (arXiv 2608.00195, July 2026) | Training-free: a frozen expert CNN gives prompts, MedSAM2 propagates from several slices, results fused and filtered for anatomical plausibility | **Closest in spirit:** frozen network + frozen foundation model, no training. Reported: better than the expert CNN on MRI, worse on CT (snippet). Strong argument for our B3 baseline and for fusion (C3) |

### 2.2 Automatic prompting for SAM / MedSAM (learned, not searched)

MedSAM-U (arXiv 2409.00924, uncertainty-guided multi-prompt); MaskSAM (ICCV 2025, auto-prompting for volumetric images); Proxy Prompt (arXiv 2502.03501); lightweight box predictor for MedSAM (arXiv 2606.04705); prompts learned with weak few-shot supervision (2024, frozen MedSAM); RoBox-SAM (predicts box corrections); MedicoSAM (automatic box placement strategies); MedSAM++ (atlas-guided box prompts). These **train** a prompt generator; ours **searches** at test time without training anything new except the proposer.

### 2.3 SAM / SAM2 in 3D

MedSAM2 (arXiv 2504.03600): box on one slice, memory-based propagation; trained on 455k 3D pairs. Zero-shot SAM2 on 3D CT (arXiv 2603.23116): 80 inference configurations; boxes better than points. SAM2 on 2D and 3D medical images (PMC13700920). DiffuSAM (arXiv 2604.24719). ProMISe (arXiv 2310.19721). These are the "propagation" family our greedy baseline stands for; MedSAM2 must be a baseline (B3).

### 2.4 Label-free quality estimation (affects C1)

| Work | What it does |
| --- | --- |
| EvanySeg (arXiv 2409.14874) | Predicts the quality of SAM masks in medical images without ground truth |
| SQA-SAM (arXiv 2312.09899) | Earlier version from the same group; quality scores correlate with Dice |
| Robinson et al. 2018 (arXiv 1806.06244) | CNN that predicts per-case Dice in real time |

**Consequence:** predicting a mask's quality without labels is **not new**. Our learned score (C1) cannot be claimed as a contribution on its own. What can be claimed: using a learned quality and presence estimate as the **objective of a 3D prompt search**, and showing that it fixes the "wrong answer scores higher" problem. EvanySeg should be cited, and if possible tried as an alternative score.

### 2.5 Multi-organ consistency (affects RQ3)

PG-SAM (arXiv 2503.18227): prior-guided SAM for multi-organ segmentation, **trained**. MedSAM2-Anatomy: overlaps settled by a fixed overwrite rule. A CREATIS project posting proposes anatomical priors through the loss or an RL reward (training-based). **We found no training-free method that resolves organ overlaps with constraints during the search.** RQ3 (competing colonies) remains our most original contribution, provided the organs actually overlap (B2).

### 2.6 NIC in medical segmentation (background)

Mostly thresholding and contour methods: improved PSO for multilevel thresholding (PMC11687925); PSO-driven active contours for cardiac images (PMC3665182); ACO with self-reproduction for PET volumes (Springer, 2011); ACO for cardiac MRI volume (PMC3305048). Supports the proposal's claim that NIC in segmentation is mostly classic thresholding, not prompt search for foundation models.

---

## 3. What changes in the plan

1. **Leakage:** add clean test sets (WORD, Prostate158; CHAOS optional), fixed before any result, if Omar agrees. Check MedSAM2's training list before B3.
2. **Contribution wording:** the learned score is "a learned objective for prompt search", not "a new quality estimator"; cite EvanySeg / SQA-SAM.
3. **Baselines:** MedSAM2 propagation (B3) is essential; a MedSAM2-Anatomy-style baseline (proposer prompts + MedSAM2 + fusion) would be the strongest training-free competitor.
4. **RQ3 stays the most novel part:** do B2 early, as planned; WORD is a clean place to test it.
5. **Before submission:** repeat the search in Google Scholar / Scopus (search terms: "ant colony" + "segment anything"; "metaheuristic" + "prompt" + "SAM"; "slice consistency" + "MedSAM"), and read each cited paper in full.
