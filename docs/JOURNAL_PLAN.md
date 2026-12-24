# Journal paper plan: evolve the fitness, not the solution

> **Superseded in part (24 Dec 2026):** the architecture and experiments are now in `JOURNAL_PLAN_V2.md`. The pilot results in section 3 still stand.

*24 December 2026. Written after re-reading the logs (F1–F25, including the `ua-moaco` branch), the fx10 test and the earlier redesign review, checking the W-Net and GSK literature, and running one small offline pilot. "Measured" means we have the number. "Proposal" means nobody has tested it yet.*

## 1. The decision in one page

**Stop using NIC to search for the segmentation. Use NIC to learn the fitness that the exact solver maximises.**

| Question | Answer |
|---|---|
| Can a better ant colony win on the current problem? | No. DV is exact, and six attempts (fx5, fx8, fx9, fx12, fx10, UA-MOACO) did not give a reliable NIC gain in Dice. |
| Where is the missing Dice? | In the fitness: DV gets 0.835 with the learned score and 0.933 with the true one. |
| Where is NIC really needed? | In **training the fitness**. "Dice after an exact argmax" is piecewise constant in the fitness parameters, so it has no useful gradient, and no exact solver exists for it. |
| Replace U-Net / nnU-Net with W-Net? | **Not as a replacement.** Use the W *shape*: a second U-Net that checks the MedSAM outlines (section 4). |
| Use GSK? | **Yes, as the trainer of the fitness**, not as a slice selector. It must still beat DE and gradient methods to be a headline. |

**Working title:** *Evolving the Fitness, Not the Solution: Decision-Focused Nature-Inspired Learning for Foundation-Model Segmentation under Hospital Shift*

## 2. What we already know

| Finding | Evidence | Consequence |
|---|---|---|
| Good outlines already exist | best per-slice choice 0.932 (test) | do not add more candidates |
| DV beats every NIC optimiser | fx10: SA 0.825, ACS 0.816, ACO 0.812 vs DV 0.835 | keep DV as the decoder |
| Prompt search adds nothing | fx10b: hybrid = DV | drop it |
| Half the gap is the gland's start and end | DV with the true extent 0.890 (`UA_MOACO.md`, post hoc) | the new model must see the gland's ends |
| Uncertainty, coherence and a Pareto colony were not enough | UA-MOACO: +0.003 [−0.010, +0.015], NO-GO; random θ did as well | more search over the same signals will not work |
| Its archive held 0.879 answers that no selector could find | F25 | we lack **information**, not search power |

## 3. The pilot (measured, 24 December)

**Question:** if NIC tunes the fitness parameters to maximise the Dice *after* DV, does an unseen hospital improve?

**Setup:** 17 parameters on top of the V1 precision model; ratio-only DV (the outline overlaps were not saved, so no smoothness term); 3000 evaluations; 3 seeds; 76 shifted scans (12 development + the 64 former test scans). **All numbers are post hoc development numbers.** Files: `fixes/pilot_fitness_learning/`.

**Leave one hospital out (train on the others):**

| Method | Dice | vs V1+DV on the same training data |
|---|---|---|
| V1 + DV | 0.8138 | – |
| Same 17 parameters, trained by MSE | 0.7549 | −0.059 [−0.080, −0.040] |
| Random search | 0.8247 | +0.011 [+0.002, +0.022] |
| GSK | 0.8276 | **+0.014 [+0.005, +0.025]**, 52 better / 24 worse |
| DE | 0.8290 | **+0.015 [+0.007, +0.024]**, 51 / 25 |
| GSK, robust objective | 0.8273 | +0.014 [+0.004, +0.024], 57 / 19 |
| DE, robust objective | 0.8288 | +0.015 [+0.008, +0.023], 55 / 21 |
| Our first modified GSK (DS-GSK) | 0.8280 | +0.014 [+0.005, +0.025], 59 / 17 |
| True precision and volume (labels) | 0.9325 | +0.119 |

**Train on RUNMC only:** no reliable gain. GSK −0.007, DE −0.004, and robust DE +0.005 [+0.000, +0.010].

**What it means:**
1. **The idea has a signal.** Every evolved fitness beat its own baseline on unseen hospitals, with hospital-level intervals above zero for GSK, DE and DS-GSK.
2. **The gain is small:** about 0.015 of a 0.119 gap. The current features limit it, so new information is needed (section 4).
3. **It needs several training hospitals.** One hospital is not enough.
4. **The absolute level barely moves.** V1 trained on RUNMC only scores 0.8244 on the same scans. The evolved multi-hospital fitness is only +0.003 to +0.005 above that, and those intervals include zero.
5. **Changing the GSK equation did not help.** DS-GSK − robust GSK = +0.0007 [−0.002, +0.003]. We must not claim a new optimiser from this.
6. Eight variants were compared on the same scans without correction, and the MSE baseline is simple. This justifies an experiment, not a claim.

## 4. Proposed architecture: W-DFE

*Working name: W-shaped verifier + Decision-Focused Evolution. Proposal, not tested.*

```
 MRI ─► U1: nnU-Net proposer ─► boxes ─► frozen MedSAM / MedSAM2 ─► candidate outlines
  │                                                                     │
  │                                                  vote map, disagreement map
  └──────────────► U2: verifier U-Net (2.5D) ◄──────────────────────────┘
                          │  q(x) = P(pixel x is prostate)
                          ▼
        precision p̂ and volume Ĝ  ─► fitness F_w ─► DV (exact) ─► 3D mask
                                          ▲
                       w learned by NIC on the Dice AFTER DV (training only)
```

### 4.1 The second U: a verifier
- **Input:** the slice and its neighbours (2.5D), U1's probability, the average of all candidate outlines, and their disagreement.
- **Output:** q(x), the chance that each pixel is prostate.
- **Link to our formula:**
  - p̂(M) = (1/|M|) Σ_{x∈M} q(x)
  - Ĝ = Σ_x q(x)
  - If q is calibrated, these are the expected precision and the expected volume. The verifier fits our equation directly.
- **Why it may work:** today's precision model sees about 20 summary numbers per outline and never sees the image. This one does, including the slices around the gland's ends.
- **Training:** out-of-fold U1 maps, plus deliberately damaged proposals, so U2 learns what proposer failure looks like.

### 4.2 The fitness
F_w(x) = 2 Σ p̃_t |M_t| / (Σ|M_t| + e^g Ĝ), with p̃ = σ(w₀·logit p̂_V1 + w₁·logit p̂_U2 + wᵀφ + b)

About 20–40 parameters: small enough for NIC and for few training scans.

### 4.3 What NIC optimises
max over w: ½[mean_h D_h(w) + min_h D_h(w)] − γ‖w − w₀‖²

D_h(w) is the mean **true Dice after DV** on training hospital h. The second term protects the worst hospital. The last keeps w near the current model.

### 4.4 Theory section (short and provable)
1. **DV is exact** for the ratio over gap-free selections.
2. **Error bound.** With area A = Σ|M_t|:
   |D̂ − D| ≤ (2 Σ|M_t||p̂_t − p_t| + |Ĝ − G|) / (A + Ĝ)
3. **Regret bound.** If the error is at most ε for every selection, DV's answer loses at most 2ε Dice. So a better fitness is the only route to a better result.
4. **No gradient.** The Dice after DV is piecewise constant in w. This is the formal reason to use NIC.

## 5. The algorithm: GSK and our change

**Base GSK** (Mohamed, Hadi and Mohamed). Every dimension is updated in one of two ways:
- **Number of junior dimensions:** D_junior = D·(1 − G/G_max)^K. The rest are senior.
- **Junior:** x_i + k_f[(x_better − x_worse) ± (x_random − x_i)], using the nearest neighbours in rank.
- **Senior:** x_i + k_f[(x_best-group − x_worst-group) ± (x_middle − x_i)].
- **Usual settings:** k_f = 0.5, k_r = 0.9, K = 10, p = 0.1. Secondary papers disagree on some of these.

The schedule and the groups were checked in later open papers. The exact difference terms are the ones used in the pilot, and **they must be checked against the original paper**, because the publisher's site refused our requests.

**Do not sell "GSK + a new term" as the contribution.** *Journal of Heuristics* states that renaming known ideas is not a contribution, and our first modification gave nothing. A change is worth publishing only if it solves a problem specific to *learning a fitness from few scans*. Candidates, in order:

| Change | Equation | Problem it targets |
|---|---|---|
| **A. Paired acceptance** | accept y over x only if mean(d) > c·SE(d), where d = the per-scan Dice difference | accepting lucky changes with few scans |
| **B. Gap-controlled learning** | replace G/G_max by the measured train − validation gap; shrink towards w₀ when the gap grows | overfitting (train +0.03, unseen +0.014 in the pilot) |
| **C. Scan racing** | test each y on a few scans first and stop early if it is clearly worse | cost, once U2 is included |
| ~~D. Hospital specialists (DS-GSK)~~ | teachers drawn from the hospital where x_i is weakest | tested: no gain |

**Test A–C inside both GSK and DE.** If they help both, the contribution is a general *selection rule for learned fitness*. That is stronger than one more GSK variant.

**Required opponents:**
- DE, L-SHADE, CMA-ES and random search;
- **gradient-based methods:** structured hinge loss (DV gives its inner maximum) and a perturbed-optimiser loss;
- a well-weighted MSE / calibration model.

"Why not gradients?" will be the first reviewer question.

## 6. W-Net: what the papers support

| Paper | What it is | Useful here? |
|---|---|---|
| [Xia & Kulis 2017](https://arxiv.org/abs/1711.08506) | two U-Nets as an unsupervised autoencoder, natural images | No |
| [Chen et al. 2018](https://arxiv.org/abs/1807.04459), Bridged U-Net | two linked U-Nets, **prostate MRI** (PROMISE12) | Closest. 89.56 vs 86.73 for a plain U-Net on only 5 validation scans; no nnU-Net comparison; no hospital-shift test |
| [Galdran et al. 2020](https://arxiv.org/abs/2009.01907), Little W-Net | second U-Net sees the image + the first output, retinal vessels | **Best pattern for U2.** Small gain over U-Net (+0.4 Dice on DRIVE) |
| [nnU-Net Revisited 2024](https://arxiv.org/abs/2404.09556) | careful benchmark | many claimed gains over U-Net vanish against a well-tuned one |

**Decision:** keep nnU-Net DA5 as U1. Test a W-Net proposer once, as a baseline. A better proposer alone would not close the gap, because good candidates already exist.

## 7. The biggest risk to the paper

**Published methods on the same six hospitals already score higher when trained on five of them:** SAML 87.16 and DCA-Net 88.16 ([DCA-Net paper](https://arxiv.org/pdf/2109.08852)); Mamba-Sea 90.02 ([paper](https://arxiv.org/pdf/2504.17515)). Ours is 0.835, trained on **one** hospital and tested on 64 scans, so the settings differ. Once we train on several hospitals, reviewers will compare directly.

So the target must be:
- **Leave-one-hospital-out over all six hospitals**, the standard protocol, with U1 and U2 also retrained without the held-out hospital.
- **At least 0.88** to be competitive, and above 0.90 to lead. The candidates' limit (0.932) allows it, but nothing so far shows we can reach it.
- **U2's own mask as a baseline.** If U2 alone beats the full system, MedSAM + DV has no role, and we must say so.

## 8. Experiments and gates

Each rule goes into `FIXES_LOG.md` before its run. Gates use development data only. GPU times are estimates.

| Step | What | Pass rule | If it fails |
|---|---|---|---|
| **J0** (CPU, 2–3 days) | Repeat the pilot properly: saved overlaps, stronger non-NIC baselines, 10 seeds, nested leave-one-hospital-out | evolved − best non-NIC baseline ≥ +0.01, hospital CI above 0 | NIC is not the headline; go to section 10 |
| **J1** (GPU, ~10–20 h) | Train U2 | gland-end AUC ≥ 0.80 (now 0.736) **and** DV with U2 − DV ≥ +0.02, CI above 0 | stop W-DFE |
| **J2** (CPU, 1 week) | Evolve F_w with U2; test changes A–C in GSK and DE | the change beats plain GSK **and** DE, corrected | use plain DE or GSK; claim the framework only |
| **J3** (GPU, ~30–60 h) | Full six-hospital protocol, all baselines | mean ≥ 0.88, and above U2 alone | target a smaller venue |
| **J4** (GPU, ~20–40 h) | Second organ or dataset, frozen recipe | reported whatever happens | limits the claim |
| **J5** (once) | Final test on Prostate158 | ours − DV and ours − MedSAM2: CI above 0 | reported as is |

**Do J0 and J1 first.** They are the cheapest and decide everything.

### Data rules
- **The 76 shifted scans are development data now.** They can support a leave-one-hospital-out table, but not a claim of an untouched test. The paper must say so.
- **Prostate158 is unread by every fx and UA method.** The old E1 pipeline ran on it once, which must be disclosed. Keep it for J5.
- **ProstateX, PI-CAI and MSD prostate:** check the source hospital and overlap first. Much of this data comes from Radboud, our training hospital, so it may not be a new hospital. PI-CAI's whole-gland masks are partly AI-generated.
- Check every new set against MedSAM's training list.

### Baselines
nnU-Net DA5 (2D and 3D), W-Net proposer, U2 alone, MedSAM + box, MedSAM2, V1 + DV, one 3D foundation model (SAM-Med3D or SegVol), two published domain-generalisation methods, and the optimisers in section 5.

### Ablations
No U2; U2 without the vote map; no evolution; no worst-hospital term; no shrinkage; gradient instead of NIC; per-slice argmax instead of DV.

## 9. Contributions, if the gates pass

1. **Formulation:** learning a segmentation fitness by the Dice *after* an exact fractional decoder, with regret bounds.
2. **Architecture:** a W-shaped verifier whose output gives the precision and volume terms of that fitness.
3. **Algorithm:** a noise-aware selection rule for evolving a fitness from few scans and several hospitals.
4. **Evidence:** six hospitals, an external test and a second organ, with NIC, gradient and exact baselines.
5. **Insight:** NIC fails as a solver of the decomposable problem but helps as the learner of its objective.

**Novelty check so far:** decision-focused learning is an established field ([survey](https://arxiv.org/abs/2307.13565)), and evolution has already been used to build its losses ([IJCNN 2025](https://people.cs.nott.ac.uk/pszjds/research/files/dls_ijcnn2025.pdf)). We found no work combining it with a fractional Dice decoder, segmentation and hospital shift. A few searches are not a full review; do a systematic one before writing.

## 10. If NIC loses again

- **J0 fails, J1 passes:** a medical-imaging paper on the verifier + exact decoder.
- **J1 fails:** publish the current paper with its negative results.
- **Separate NIC route:** several touching organs. The organs then constrain each other, DV is no longer exact, and an ant colony has a real job. We measured 17.5 % overlap between MedSAM's pancreas and duodenum outlines (B2). It is a bigger project, so start it only as a second paper.

## 11. Schedule (12 weeks, estimate)

| Weeks | Work |
|---|---|
| 1 | Systematic literature check; original GSK paper; write the J0 and J1 rules |
| 1–2 | J0 |
| 2–4 | J1 → **go / no-go meeting** |
| 5–6 | J2 |
| 6–9 | J3 and J4 |
| 10 | Freeze, then J5 once |
| 10–12 | Writing and internal review |

**Venues:** *Neural Computing and Applications* or *Soft Computing* for the full method; *Memetic Computing* or *Natural Computing* if J2 gives a clear algorithmic result; *Medical Image Analysis* (Elsevier) only if J3 leads the published results. Check scope and quartile before choosing.

## 12. What to decide now

1. Keep the course paper as it is, and start this as a separate paper.
2. Accept multi-hospital training. It changes the claim from "one source hospital" to "several source hospitals".
3. Agree that a gate failure stops the idea, as with UA-MOACO.
