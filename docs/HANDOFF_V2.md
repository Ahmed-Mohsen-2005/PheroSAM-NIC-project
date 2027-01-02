# Handoff: PheroSAM-3D → ShiftColony (journal paper)

*24 December 2026. For a teammate or a new Claude session that knows nothing about the project. It covers what was done, what was decided and why, what exists now, and exactly what to do next. Newer than `fixes/HANDOFF.md` (10 December), which is still useful for details of the fx1–fx9 notebooks.*

**How to read the numbers:** "measured" = from a run. "Estimate" = a planning guess. "Post hoc" = computed on data we had already seen, so it cannot support a claim.

## 0. Start here

> **Update, 25 December:** J0, J1 and J3 **passed**: P1 0.884, P2 0.863, W-Net better than nnU-Net on fold 0. See F28 in `journal/LOG.md`. The slice rule in section 10 is confirmed. The "next steps" below and sections 8 and 9 describe the state before these runs.
>
> **All remaining notebooks are built** (J1c, J4a-e, J5a-e, J6a-c, J7). The order, inputs and times are in section 11 of the plan, and the rules are F29-F32 in the log. They were tested on 18 tiny fake scans only. **Not tested:** real data, GPU speed and memory, real nnU-Net commands in the new helper, and the Prostate158 download. **Next: run J1c in smoke mode, then in full.** Rebuild with `python -X utf8 journal/code/build_notebooks.py`.

**All experiments of all branches on one page:** `docs/EXPERIMENT_MAP.md` (31 December), with what they support and what they do not. **The plan for the one paper:** `docs/PAPER_ONE_OUTLINE.md`. **The first full draft (2 January 2027):** `paper/main.tex`, with `paper/SOURCES.md`.

**Where we are**
- The course project is finished. Its paper draft is complete but has never been compiled.
- A new, larger journal paper has started. The plan is approved: `docs/JOURNAL_PLAN_V2.md`.
- **Update, 25 December: J0, J1 and J3 passed** (P1 0.884, P2 0.863; entry F28 in `journal/LOG.md`). The steps below and sections 8 to 10 were written before these runs.

**Springer version (2 January 2027):** `paper/main.tex` uses the class `sn-jnl` (not compiled); the review is in `paper/REVIEW.md`. **Paper (F56, 2 January 2027):** the long version is written, never compiled; the MAX-MIN colony of fx10a often stopped before its 1,000 evaluations. **Results (F53, 2 January 2027):** the final system over three seeds: P1 0.9064 ± 0.0011, P2 0.8805 ± 0.0005, rule F51 met. Prostate158 holds three exams twice; with every exam counted once the difference to nnU-Net is +0.010 [-0.001, +0.019], and F50 stays not passed (F54, F55). All runs are done. **Before that (F50, 1 January 2027):** the final test J6c is done and its rule is **not passed**: P2 0.885 against 0.879 for nnU-Net, +0.006 [-0.008, +0.017]. J6c is not run again. **J1c passed and is adopted** (P1 0.895, P2 0.873; F33). J4a is done (F34). J1d (correct mirror, F35) is done and **not adopted**: P2 0.8695 against 0.8728, so J1c and J4a stay (F38). J4b seed 0 is done and valid: ShiftColony did not beat random chains (F36). M1 (fusion headroom, F37) is done: a perfect choice would add 0.0275 in P2, but random search is enough, so no new NIC search is built there (F39). M2 (training the score, F40) is done and **failed both parts**: no trained score, NIC or not, beats the current system, so we stop looking for a NIC win on these data (F41). **Direction chosen (29 December):** a strong segmentation system plus a study of when NIC helps, tested on three new cases outside the prostate (`docs/NIC_NEW_PROBLEM_PLAN.md`). The notebooks N1, N2a, N2b, N3 (rule F42) and A1 (rule F43) are built and were tested on tiny fake data only, never on real data or a GPU. J4c, N1 and N2a are done (F44): the ants equal random chains in both seeds; N1's prediction holds (the exact solver is enough); N2's prediction holds too: evolution beats its search rivals, but its training score is not honest, so we design no evolution step of our own (F45). J4d, N3 and J5e are done (F46): **rule J4 is not passed**, so J5 and J6 use random chains and J4e is skipped; N3's prediction holds, so all three predictions of the study hold and no case is added; J5a, J5b, J5d and A1 are done (F47): the final system reaches **P1 0.908 and P2 0.881** (both above the J5 targets), nnU-Net on the same three folds as J1c gives 0.854 / 0.832 against 0.895 / 0.873, and A1 shows no gain from the exact decoder or the hint. J5c is done (F48) and makes it official: **P1 0.9076, P2 0.8811, rule J5 passed**; the tuned fusion (GSK, DE) is worse than no tuning and is rejected. **Next:** J6a and J6b, then the freeze entry in the log, then J6c once. Attach the scans as a Kaggle dataset: Google Drive blocks the download.

**Done (the original steps)**
1. Use branch `V2`. The J0 and J1 pass rules are in `journal/LOG.md`, pushed before any run.
2. Run J0, then the two J1 smoke runs (section 8).
3. Send the results for review **before** starting the full J1 runs.
4. Read the data sections of Mamba-Sea and SAML (section 10, item 1).

**The one-sentence idea:** ants no longer search for the prostate. They search for image changes that break the model but can still be solved, and we train on those changes so the model survives a new hospital.

## 1. The project so far

| Stage | What was tried | Result |
|---|---|---|
| Course project | An ant colony picks one MedSAM box per slice, guided by a label-free score | Beats MedSAM with the proposer's box, but not exact dynamic programming (DP) |
| First final test, E1 | 74 held-out scans + 158 Prostate158 scans | ours 0.713 / 0.759; DP 0.700 / 0.784; MedSAM2 0.719 / 0.725 |
| Redesign, fx1–fx12 | A new score (surrogate Dice) with an exact solver (DV) | Final test fx10: **0.835** on 64 scans |
| UA-MOACO | A multi-objective ant colony over the decoder's settings | Failed its rule: +0.003 [−0.010, +0.015] |
| Pilot, 24 December | NIC tunes the score's parameters | Small signal, about +0.015, post hoc |
| **Now: ShiftColony** | Ants create hard training images | Plan approved; J0 and J1 built |

### Final test fx10 (measured, 64 scans, 5 hospitals, one run)

| Method | Dice |
|---|---|
| DV with the **true** score (uses labels) | 0.933 |
| **DV with our score** | **0.835** |
| SA, the best NIC optimiser | 0.825 |
| MedSAM2, fair prompt | 0.769 |
| nnU-Net DA5 | 0.749 |
| MedSAM + nnU-Net box | 0.702 |

- DV − MedSAM2 = +0.066 [0.046, 0.087], better on 57 of 64 scans.
- DV makes 6.0 false slices and 0.50 missed slices per scan.

### What we learned
1. **The search is not the problem.** DV is exact for its score, and no NIC optimiser beat it reliably.
2. **The score is the problem:** 0.835 with our score, 0.933 with the true one.
3. **About half of that gap is the gland's start and end.** Given the true first and last slice, DV reaches 0.890 (post hoc).
4. **Hospital shift is the main cause of failures.** The DA5 proposer scores 0.367 on the BIDMC development scans.
5. **Prompt search never clearly beat random search** (fx5, fx9, fx10b, fx12).

## 2. Words used everywhere

| Word | Meaning |
|---|---|
| **DV** | Dinkelbach + Viterbi: finds the exact best mask for our score |
| **Surrogate Dice** | our estimate of the 3D Dice without labels |
| **p̂ and Ĝ** | estimated precision of an outline, and estimated prostate volume |
| **P1** | Dice only on slices that contain prostate (the published benchmark's rule) |
| **P2** | Dice on the whole scan (harder, realistic) |
| **Hospital mean** | the average of the six hospital averages |
| **W-Net** | our new network: U1 finds, then U2 and U3 redraw |
| **ShiftColony** | the new ant colony that builds hard but solvable training images |
| **R** | "solvable regret", the ants' fitness |
| **Gate** | a pass rule written before the run |
| **LOHO** | leave one hospital out |

## 3. Repository

Remote: `origin`. **The journal paper lives on `V2`; everything older lives on the other branches.** Paths starting with `new_paper/` or `fixes/` (except `fixes/pilot_fitness_learning/`) exist on `fixes`, not on `V2`.

| Branch | Last commit | Content |
|---|---|---|
| `main` | `5038897` | README and a data pointer only |
| `phase-2` | `68863c2` | the course project, the old log `docs/V11_LOG.md`, the first paper draft |
| `fixes` | `bd0db4f` | fx1–fx12, the test results, the current paper draft |
| `ua-moaco` | `cbb1264` | UA-MOACO code and log entries F24 and F25; not merged |
| `failed-experiments` | `c8b397f` | an earlier version of the new paper: the X0 notebook, old E1 per-run files, decision-log notes |
| **`V2`** | see `git log` | **started empty:** the plan, this handoff, the journal log, the J0 and J1 notebooks with their code, and the pilot |

### A note on the logs

F26 and F27 were also added to `fixes/FIXES_LOG.md` on one computer, but not committed on `fixes`. The copy in `journal/LOG.md` is the one to use. Write new journal entries there, starting at F56. F51 (two more seeds of J5) and F52 (J6d) are rules whose notebooks are built but not run.

`new_paper/README.md` is a stray old copy; the real one is `new_paper/paper/README.md`. Leave it out of commits.

### Where things are

| Need | File |
|---|---|
| The approved plan | `docs/JOURNAL_PLAN_V2.md` |
| Journal rules and results, dated | `journal/LOG.md` |
| Older rules and results (F1–F23) | `fixes/FIXES_LOG.md` on `fixes` |
| Journal notebooks | `journal/notebooks/` |
| Their source code | `journal/code/` (`jdata.py`, `wnet.py`, `build_j_notebooks.py`) |
| Course paper | `new_paper/paper/main.tex`; every number's source is in `SOURCES.md` beside it |
| fx notebooks | `fixes/notebooks/` (clean), `new_paper/notebooks/` (with results) |
| Saved results | `new_paper/outputs/` |

**Rebuild the notebooks after any code change.** Edit the files in `journal/code/`, never the notebook, then run this from the repository root:

```powershell
python -X utf8 journal/code/build_j_notebooks.py
```

## 4. Data

116 T2 prostate MRI scans from six hospitals. The notebooks download them from the project's Google Drive link.

| Hospital | Scans |
|---|---|
| RUNMC | 30 |
| BMC | 30 |
| I2CVB | 19 |
| UCL | 13 |
| BIDMC | 12 |
| HK | 12 |

**Rules about data**
- **All six hospitals are now development data.** We have seen them, so no result on them may be called an untouched test.
- **Prostate158 is locked.** It is used once, in J6, after everything is frozen. The old E1 pipeline ran on it once, and the paper must say so. No fx, UA or journal method has read it.
- **MedSAM was trained on collections that include all six hospitals.** Every main table therefore needs a row without MedSAM. MedSAM2's training list is not public.

## 5. The new architecture

```
scan ─► U1 (whole slice) ─► rough mask ─► crop ─┬─► U2 (2.5D) ─┐
                                                └─► U3 (3D)   ─┴─► average q ─► decoder ─► mask
```

| Part | Input | Job | Status |
|---|---|---|---|
| **Preparation** | scan | clip extreme values, standardise, resize slices to 384 × 384 | built |
| **U1** | 5 slices, 256 × 256 | find the prostate | built |
| **Crop** | U1's mask | square around it, 1.5 × its size | built |
| **U2** | 5 cropped slices at 256 × 256 + rough mask | sharp borders | built |
| **U3** | 16 cropped slices at 160 × 160 + rough mask | start and end of the gland | built |
| **q** | U2 and U3 | their average: a probability for every pixel | built |
| **Decoder** | q | exact best cut-off, then keep the largest piece | built |
| **MedSAM outlines** | crop boxes | optional extra candidates | not built |
| **Tuned score F_w** | q, MedSAM, volume | final score with about 15 weights, tuned by GSK or DE | not built |

**Decoder in J1.** The score is 2·Σ(q inside the mask) / (mask size + Σq). Its best mask is exactly "all pixels with q > λ/2", where λ is the best score. The code repeats this until λ stops changing. The method is close to known work (RankSEG), so it is not our novelty.

**How the networks are trained**

| Choice | Value | Reason |
|---|---|---|
| Steps for U1 / U2 / U3 | 4000 / 8000 / 6000 | first guess, never tuned |
| Batch size | 16 / 16 / 2 | first guess for a 16 GB GPU |
| Optimiser | AdamW, one-cycle learning rate, peak 1e-3 | standard |
| Weights kept | running average at the last step | nothing is chosen on hidden hospitals |
| Loss | Dice + cross-entropy; pixels near the border count up to 3 × | better borders |
| Sampling | hospital, then scan, then slice | every hospital counts the same |
| Rough mask in training | the **true mask, damaged**: moved, resized, taken up to 2 slices away, removed 20 % of the time | teaches correction and avoids extra trainings |
| Image changes | contrast, bias field, blur, brightness, noise, zoom, rotation, shift, mirror | run on the GPU |

## 6. ShiftColony, the main contribution (designed, not built)

**One ant builds one chain** of 1 to 5 image changes, in order. There are 10 possible changes with 3 strengths each: bias field, contrast curve, noise, blur, thicker slices, resolution change, ghosting, frequency-style change, bright endorectal-coil pattern, field-of-view crop.

**Fitness**

R(s) = average over scans of [ best model's Dice − average Dice of the models ]

| Models on the changed image | R | Meaning |
|---|---|---|
| all succeed | near 0 | too easy |
| all fail | near 0 | probably destroyed |
| **some succeed, others fail** | **high** | **hard but solvable: useful** |

**Changes to the ant equations**

| Part | Equation | Purpose |
|---|---|---|
| Ranking | R_low = R − c·SE | do not reward luck on a few scans |
| Next step | P_c(j given i) ∝ τ_c^α · η^β · (1 + Σ τ of the other colonies)^(−γ) | three colonies avoid each other |
| Update | τ_c ← clip((1−ρ)τ_c + ρ·Σ w_s, τ_min, τ_max), w_s ∝ max(R_low, 0) | better chains leave more pheromone |
| Partial reset | τ_c ← (1−δ)τ_c + δτ_0, δ = share of old chains that are no longer hard | the model changes after each training |

- **Three colonies:** extra slices, missed slices, wrong borders.
- **Models that judge the chains:** 9 small "specialists" (3 hospital pairs × 3 model types). None judges a hospital it trained on, and none uses a hidden hospital.
- **Loop:** ants → archive of hard chains → short training of U2 and U3 → once more.

**How new is it?**
- Known: pheromone limits, several colonies, repulsion, adversarial augmentation, automatic augmentation, co-evolution.
- No earlier use found: solvable regret as the pheromone signal, and ants that build ordered MRI change chains split by failure type.
- This rests on a few searches only. **Do a systematic search before writing "first".**

**Known weakness:** if every model fails on an image that is actually solvable, R is near 0 and the ants miss it. The specialists must therefore be varied.

**GSK** is a supporting part. In the pilot it did no better than DE, and our first modified GSK gained nothing (+0.0007 [−0.002, +0.003]). Its original equations still need checking against the original paper.

**W-Net from the literature:** the papers we read show no evidence that it beats nnU-Net or handles hospital shift. We use the W *shape* (find, then correct), not a published W-Net.

## 7. Experiments and pass rules

**Folds (fixed)**

| Fold | Hidden hospitals | Scans | Trained on |
|---|---|---|---|
| 0 | RUNMC + BIDMC | 42 | the other four |
| 1 | BMC + HK | 42 | the other four |
| 2 | I2CVB + UCL | 32 | the other four |

The final system (J5) hides one hospital at a time and trains on five, as in published work.

| Step | Question | Pass rule | If it fails | GPU hours (estimate) |
|---|---|---|---|---|
| **J0** | Is the data right? | 116 scans, no label problem, no duplicate across hospitals, metric tests pass, published slice rule confirmed | fix first | 0 |
| **J1a** | Is the W-Net good? | P1 hospital mean ≥ 0.87 | improve the network | ~3 |
| **J1b** | Is it as good as nnU-Net? | fold 0, P2: W-Net ≥ nnU-Net − 0.01 | more W-Net training, or use nnU-Net | ~6–7 |
| **J3** | Do U2 and U3 help? | main output − U1 ≥ +0.01 in P2, CI above 0 | keep U1 only | 0 |
| **J4** | **Do the ants help?** | ours − random chains ≥ +0.01 in P2, CI above 0, better in at least 4 of 6 hospitals | the main contribution fails | ~20 |
| **J5** | Do we reach the target? | P1 ≥ 0.90 and P2 ≥ 0.88 | report the real number | ~25 |
| **J6** | New data? | ours − nnU-Net on Prostate158, CI above 0 | report as it is | ~9 |

- J2 was removed to save time.
- J0, J1 and J3 rules are logged in F27. **The J4, J5 and J6 rules are only in the plan. Copy them to the log before running.**
- **J4 compares six arms:** no extra changes, random chains, Bayesian search (TPE), genetic algorithm, standard MMAS rewarded for damage, ShiftColony. Same number of chains and same training time for all.

**If gates fail**

| Result | Paper |
|---|---|
| J4 passes, J5 misses 0.90 | ShiftColony method paper with a smaller performance claim |
| J4 fails, J5 passes | medical-imaging paper; the ants become a negative result |
| Both fail | the current course paper |

## 8. How to run J0 and J1 on Kaggle

No code change and no input is needed for the first run. **Internet must be On.** Use Save Version → Save & Run All.

| # | Notebook | `SMOKE` | `PART` | Accelerator | Input | Time (estimate) |
|---|---|---|---|---|---|---|
| 1 | J0 | – | – | None | none | 5–15 min |
| 2 | J1 | `True` | `"wnet"` | GPU T4 x2 | none | 5–15 min |
| 3 | J1 | `True` | `"nnunet"` | GPU T4 x2 | none | 10–25 min |
| | **Stop and review** | | | | | |
| 4 | J1 | `False` | `"wnet"` | GPU T4 x2 | none | ~3 h (2–5) |
| 5 | J1 | `False` | `"nnunet"` | GPU T4 x2 | **output of run 4** | ~6–7 h |

**What to check**

| Run | Look for |
|---|---|
| 1 | `J0 automatic checks: PASSED`; the similar-pairs picture (are any two the same patient?); the hospital picture (does the prostate face the same way everywhere?) |
| 2 | the line `EXPECTED full training`; no memory error. The Dice values mean nothing here |
| 3 | it finishes without an error |
| 4 | `Rule (a)` and `Rule J3` |
| 5 | `Rule (b)` |

Start run 5 only if run 4 gives P1 ≥ 0.87.

**Problems**

| Problem | Solution |
|---|---|
| Google Drive refuses the download | upload the scans as a Kaggle dataset with one folder per hospital name; the code finds them |
| The W-Net run stops early | add its output as input and run again: finished parts are skipped |
| The nnU-Net run stops early | it starts from zero, so have at least 8 hours of quota left first |
| GPU memory error | lower `bs` in `wnet.py`, rebuild the notebook, and log the change |

Sources disagree on Kaggle's session limit (9 or 12 hours). Check it in the account before run 5.

## 9. What has been checked, and what has not

| Item | Status |
|---|---|
| J0, whole notebook | ran to the end on 18 small fake scans, on a CPU |
| J1, W-Net part | smoke mode and full path ran to the end on fake scans, with a much smaller network, on a CPU |
| Decoder | equal to brute force on 200 small random examples |
| P1 / P2 metric code | small tests pass |
| J1, nnU-Net part | ran on 25 December on fold 0 (F28) |
| Real data, a GPU, real speed, real memory use | worked on T4 x2; nnU-Net training took 4.78 h (F28) |
| Resuming a half-finished run | **never tested** |
| W-Net quality on real scans | P1 0.884, P2 0.863 (F28) |
| ShiftColony, fusion tuning, J1c, J4–J7 | built; tested on tiny fake scans only, never on real data or a GPU |

## 10. Open items

### For the journal paper
1. **Confirm the slice rule.** SAML and HCDG keep only slices with prostate, according to search summaries. For Mamba-Sea (0.9002) it is **not confirmed**. Also check whether Dice is per scan or per slice. J0 does not fully pass until this is done.
2. Read the full papers before citing: SAML, HCDG, DCA-Net, Mamba-Sea, RankSEG, AdverIN, AutoAugment, DACE.
3. Do a systematic novelty search for ShiftColony.
4. Copy the J4–J6 rules into the log before those runs.
5. Settle three details before building J4: the constants α, β, γ, ρ and c; how "no longer hard" is measured for δ; and how each failure type is scored for its colony.

### For the course paper
1. Compile `new_paper/paper/` on Overleaf; it has never been compiled.
2. Fill in the repository link, competing interests and author contributions.
3. Check the 9 references listed in its README.
4. Optional: rotate the MRI pictures (`ROT = 3` in the last cell of fx10c).

## 11. How likely is 0.90?

**It is a target, not a promise.** These are personal estimates, not measurements:

| Target | Chance |
|---|---|
| P1 ≥ 0.90 | about 50 % |
| P2 ≥ 0.90 | about 15–20 % |
| W-Net within 0.01 of nnU-Net | about 60–65 % |

**Published numbers, training on five hospitals:** SAML 0.8716, DCA-Net 0.8816, Mamba-Sea 0.9002. Do not compare them directly with our 0.835: that was the whole scan, with one training hospital.

**Did cutting the GPU time lower the quality?** We do not know yet. The plan went from about 250 to about 65 GPU hours (both estimates). The largest risk is using our own W-Net instead of nnU-Net. J1b checks this on one fold and one seed only, so it can reveal a large loss but cannot prove equal quality.

**If quality is too low, add time in this order** (log it first):
1. double the W-Net's training steps: about +3 h;
2. train each network twice and average: about +3 h;
3. use nnU-Net instead: the most expensive.

## 12. Rules that must not be broken
1. Write every pass rule in the log, with a date, **before** the run.
2. Never choose a setting on a hidden hospital.
3. Prostate158 is used once, in J6.
4. Always show P2 next to P1, and always name the protocol beside a number.
5. Same candidates, same budget and same training time for every method compared.
6. Report failed gates. Do not drop hard scans or show only the best seed.
7. Say what was not run. Do not write "because" without a test.
8. Commit and push only when asked. Never commit passwords or keys.
9. Do not run experiments on the local computer; build Kaggle notebooks. Small code tests on fake data are fine.
10. Keep code short, readable and commented, and explain things simply.

## 13. Mistakes already made, so they are not repeated

| Mistake | Lesson |
|---|---|
| A pass rule measured something the score never uses (fx7, F12) | test the quantity that makes the decision |
| fx8 stalled for hours because every outline stayed in memory | free memory after each run, log often, check the time per seed |
| nnU-Net crashed with `KeyError: 'args'` (F6) | a custom trainer must list its argument names; J1 does this |
| Stronger optimisers scored higher but had lower Dice (E1) | a better score is not always a better mask |
| A claim that the system beats MedSAM2 "at unseen hospitals" | three of the five test hospitals had also supplied development scans |
| 0.90 compared with 0.835 | the test rules differ; name the protocol |

## 14. First message for a new Claude session

> Read `docs/HANDOFF_V2.md`, then `docs/JOURNAL_PLAN_V2.md`, then entry F27 in `journal/LOG.md`. We are at J0 and J1. Here are the outputs of my runs: … Check them against the F27 rules, tell me honestly whether they pass, and say what to run next. Do not build J4 until J1 passes.

## 15. Sources
[SAML](https://arxiv.org/abs/2007.02035) · [HCDG](https://arxiv.org/abs/2109.05742) · [DCA-Net](https://arxiv.org/abs/2109.08852) · [Mamba-Sea](https://arxiv.org/abs/2504.17515) · [RankSEG](https://arxiv.org/abs/2206.13086) · [AdverIN](https://arxiv.org/abs/2304.02720) · [AutoAugment](https://arxiv.org/abs/1805.09501) · [DACE / CEPS](https://arxiv.org/abs/2501.02906) · [Bridged U-Net](https://arxiv.org/abs/1807.04459) · [Little W-Net](https://arxiv.org/abs/2009.01907) · [nnU-Net Revisited](https://arxiv.org/abs/2404.09556)
