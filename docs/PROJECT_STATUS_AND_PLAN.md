# PheroSAM-3D — project status and plan

*Last updated: 30 November 2026*

**Since 1 December 2026 the live status is in `docs/WORK_PLAN.md` (tasks) and `docs/V11_LOG.md` (dated log); this file keeps the Phase 2 and AMOS v1.0 record.** This file records what has been done so far, what is still missing, and the plan we agreed on for the rest of the project. **The current plan (v1.1) is in `docs/PLAN_V1.1_IMPROVEMENTS.md`**; section 7 below is the earlier plan. The detailed Phase 2 results (every table and explanation, Steps 1–7) are in `docs/PheroSAM-3D — Phase 2 findings (Steps 1–7).md`. The online version of the findings doc ([link](https://claude.ai/artifact/T88DEhczAo371zKcdZny7h)) has the charts but stops at Step 6.

---

## 1. The idea in one paragraph

MedSAM outlines an organ on one MRI/CT slice very well, but only if it is given a box. A small U-Net suggests a few boxes per slice. An **ant colony** (MMAS) chooses one box per slice and **nudges** it (move/resize up to ±15%, ACO_R), so the whole 3D result scores best on a **label-free score**. Dynamic programming (DP) gives the colony a starting point. A doctor can correct a slice, and the colony spreads that correction through the scan. MedSAM is never retrained.

---

## 2. Where everything is

```
docs/                          proposal, implementation plans, explanations, this file
amos/
└── phase3/
    ├── notebooks/             the AMOS notebooks to upload to Kaggle (Step 1 so far)
    └── results/               finished AMOS Kaggle runs
prostate/
├── phase1/                    Phase 1 (week 7) notebooks and outputs
└── phase2/
    ├── notebooks/             the Phase 2 notebooks to upload to Kaggle (Steps 1–7)
    └── results/               finished Kaggle runs, named <notebook>_results.ipynb
```

- All experiments run **on Kaggle** (GPU T4, Internet on).
- Steps 2–7 take the **saved output of the Step 1 notebook** as their Kaggle input (Kaggle name: `nic-ph2-step1`). Step 7 can also take Step 6's output (optional, for corrections-to-target).
- Work is on the git branch `phase-2`.
- `docs/PheroSAM3D_phase2_notebook_explained.md` describes an old all-in-one notebook that no longer exists; the findings file replaces it (it can be deleted).

---

## 3. What has been done

### Phase 1 (week 7) — done

- Data loads (6 hospitals), U-Net baseline, MedSAM baseline, DP and a first ant colony on 12 test scans.
- Result: the colony matched DP (0.602 vs 0.603 Dice), as expected with a local-only score; perfect boxes would give 0.888.
- Files: `prostate/phase1/`.

### Phase 2 — prostate

| Step | What it did | Main result | Status |
| --- | --- | --- | --- |
| 1. Prepare | Trained the U-Net on RUNMC (common pixel size, augmentation); saved U-Net guesses and MedSAM embeddings for all 92 scans | U-Net 0.870 on RUNMC; MedSAM checks passed; encoding 5× faster. BIDMC still bad (0.36) because of a probe next to the prostate | Done |
| 2. First comparison (12 dev scans) | All methods, equal budget, 3 seeds | Everything about +0.06 Dice over week 7, but all search methods tied at ~0.665: the U-Net drew prostate on ~8.5 empty slices per scan | Done |
| 3. Clean the U-Net output | Kept the U-Net's biggest 3D blob (+ the second one if large) | Ours 0.665 → **0.700**, boundary error 20 → 13 mm; still ties DP (0.698); the perfect answer scores higher than DP's on only 1 of 12 scans | Done |
| 4. Why the score is wrong | Split the score into parts; looked at slices with/without prostate; tried 10 score fixes | Slices just past the gland's ends look like prostate to MedSAM and the U-Net; no fix improved Dice. Settings frozen (Step 3) | Done |
| 5. Final comparison (74 held-out scans) | All methods on scans never looked at, frozen settings, error analysis | **Ours best: 0.751 Dice**, significantly better than every method incl. DP (+0.007), MMAS (+0.004), SA (+0.005); greedy 0.423. 9 of the 10 worst scans fail at the gland's ends | Done |
| 6. Corrections, flags, "why not DP" (74 held-out scans) | Doctor fixes 1/2/3/5 slices; flag quality; score gap vs DP as the 3D parts grow | Fixes raise all methods (ours 0.751 → 0.796, DP 0.744 → 0.791) but spread no further through the colony than through DP; flags beat random (0.29 vs 0.16) but not lowest confidence (0.34); colony beats DP's score on every scan, without better Dice | Done |
| 7. Ablations, fairer greedy, figures (74 held-out scans) | Ours vs Ant System / no DP seed / no nudging / shape on (3 seeds); greedy that stops when the U-Net sees nothing; example slices with the pheromone map, score-vs-Dice scatter, one example per error cause; corrections to reach a target Dice | DP seed matters most (+0.005, p < 0.001), nudging +0.003 (p = 0.004), MMAS vs Ant System +0.002 (p = 0.053, not significant), shape on: no effect. Fairer greedy 0.477 (false slices 22.7 → 6.3) but ours still +0.274. Dice ≥ 0.80 after 5 fixes: ours 66%, DP 64%, greedy 11% | Done (79 min) |

**Important rule:** the 12 scans used in Steps 2–4 are the **development set** (we made decisions by looking at them). The final results come only from the **other 74 scans** (Steps 5–7).

### What we learned (final, Steps 1–7)

1. On 74 unseen scans, **ours has the highest Dice (0.751)** and is significantly better than every other method, including DP (+0.007), MMAS without nudging (+0.004) and simulated annealing (+0.005). The margins over the strongest methods are small but consistent.
2. **The DP seed (+0.005) and the box nudging, ACO_R (+0.003), each help significantly** (Step 7 ablations); MMAS vs Ant System and the shape term make no clear difference.
3. Ours gives the **smoothest** outlines (fewest jumps between slices), and nudging beats every U-Net box on **19% of prostate slices**.
4. **Greedy propagation** is by far the worst (0.423; a fairer version that stops at the gland's end: 0.477).
5. MedSAM's **stability score** shows outline quality much better than its own predicted IoU (0.57–0.72 vs 0.33–0.37).
6. **The main error is where the gland ends** (9 of the 10 worst scans; last third of the gland 0.721). Without labels nobody can tell where it ends: the perfect answer never scores higher than DP's (0 of 74).
7. **Doctor fixes** raise all methods (ours 0.751 → 0.796 after 5) but help ours and DP equally; **pheromone flags** beat random (0.29 vs 0.16) but not lowest-confidence flags (0.34).
8. There is still room: perfect boxes give **0.876** on the held-out scans, we are at 0.751 (losses at the gland's ends and on BIDMC).

### 3a. Step 7 results (74 held-out scans)

**Ablations** — which part of our method matters (ours = 0.751 Dice):

| Our method with… | Dice | Ours minus it | Ours better / worse on | Holm p |
| --- | --- | --- | --- | --- |
| No DP seed | 0.746 | +0.005 | 55 / 18 | < 0.001 |
| No nudging (ACO_R off) | 0.748 | +0.003 | 48 / 25 | 0.004 |
| Ant System instead of MMAS | 0.749 | +0.002 | 44 / 29 | 0.053 (not significant) |
| Shape part switched on | 0.750 | +0.001 | 35 / 38 | 0.66 (no effect) |

The DP seed and the nudging both help significantly; MMAS vs Ant System and the shape term make no clear difference. Ours also has the fewest jumps (1.69 vs 1.85–2.37).

**Fairer greedy baseline** (stops when the U-Net sees no prostate):

| Method | Dice | False slices | HD95 (mm) | Ours better / worse on |
| --- | --- | --- | --- | --- |
| Greedy, original | 0.423 | 22.7 | 28.5 | 68 / 5 |
| Greedy, fairer | 0.477 | 6.3 | 16.5 | 62 / 11 |
| Ours | 0.751 | 5.6 | 14.3 | — |

Stopping fixes greedy's runaway copies (false slices 22.7 → 6.3) but it stays far behind (+0.274 for ours, p < 0.001). The example figure shows why: each copied box shrinks a little, so greedy outlines only part of the gland after a few slices. Greedy's weakness is not a strawman artefact.

**Corrections needed to reach a target Dice** (share of the 74 scans at or above the target):

| Target | Method | 0 fixes | 1 | 2 | 3 | 5 | Never within 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.80 | Ours | 0.49 | 0.53 | 0.54 | 0.57 | 0.66 | 0.34 |
| 0.80 | DP | 0.47 | 0.53 | 0.53 | 0.55 | 0.64 | 0.36 |
| 0.80 | Greedy | 0.00 | 0.03 | 0.04 | 0.07 | 0.11 | 0.86 |
| 0.85 | Ours | 0.24 | 0.28 | 0.28 | 0.31 | 0.37 | 0.62 |
| 0.85 | DP | 0.19 | 0.24 | 0.30 | 0.31 | 0.39 | 0.61 |
| 0.85 | Greedy | 0.00 | 0.00 | 0.01 | 0.01 | 0.04 | 0.95 |

Ours and DP need about the same number of fixes; both need far fewer than greedy. This matches Step 6: fixes help ours and DP equally.

**Figures** (in the Step 7 notebook):

- *Example slices with the pheromone map:* on a typical scan (BMC Case29) ours 0.795, DP 0.790, greedy 0.25. Ours draws prostate on 6 slices before the gland starts (slices 4–9), and the ants' disagreement is flat (about 0.8) across slices, so it does not point at those wrong slices. This explains the weak flag result.
- *Score vs Dice:* the perfect choice scores **below** DP's answer on every scan, yet has a **higher** Dice; random paths show that a higher score usually means a higher Dice, but not near the top. Clearest picture of the Step 4 finding.
- *Error-cause examples:* BIDMC Case04, the U-Net found the probe instead of the prostate; BMC Case00, prostate drawn over the bladder on a slice past the gland's end.

**Worst 10 scans:** 9 wrong "no object" at the ends, 1 U-Net missed the prostate (same as Step 5).

### Departures from the implementation plan (must be stated in the report)

| Plan | What we did | Why |
| --- | --- | --- |
| nnU-Net v2 proposer | Improved small U-Net | Plan's documented fallback; faster |
| 3D shape autoencoder | Simple shape priors (volume, length, area profile) | Plan's fallback; its weight was tuned to 0, and switching it on had no effect (Step 7) |
| ACO_R: one archive per slice, refine from round 1 | One archive per (slice, box); 10 MMAS rounds first, then ~2 nudged slices per ant | The literal version scored below plain MMAS |
| Optuna tuning | Small grid on RUNMC validation | Time; never tuned on test scans |
| Apex / mid / base | First / middle / last third of the gland | Scan orientation differs between hospitals |
| Budget in MedSAM decoder calls (proposal 6.8) | Budget in score evaluations (600, as in the plan); decoder calls reported separately | Both reported; GA and PSO used more calls than ours |
| Random search in the same space as ours | Random search without nudging | Sanity check only; 6,000 MedSAM calls per scan were too slow |

---

## 4. What is still missing

### For Phase 2 (prostate) — before the Phase 2 report

- [x] **Steps 5 and 6 results** → in `prostate/phase2/results/` and in the findings file.
- [x] **Step 7 notebook** — run (`phase2_step7_ablations_figures_results.ipynb`, 79 min); results in section 3a:
    - ablations on the held-out scans: Ant System vs MMAS, with/without DP seed, with/without nudging;
    - missing figures: example slices (greedy vs DP vs ours) **with the pheromone map**, score-vs-Dice scatter, one example per error cause;
    - a **fairer greedy baseline** that stops when the U-Net sees no prostate on the next slice (see section 5, weak point 1).
- [x] **"Corrections needed to reach a target Dice"** — done in Step 7 (section 3a).
- [ ] **Leakage check** (by hand): does MedSAM's training data include our prostate sources (NCI-ISBI 2013, I2CVB, PROMISE12)? Decide: exclude overlapping scans or report the overlap.
- [ ] State which **MedSAM checkpoint** was used (community copy, sha256 starting `34b34b78`).
- [ ] Tag the final code as **v1.0** in git.
- [ ] **Write the Phase 2 report** from the findings file.

### From the proposal (general idea) — not done yet

| Proposal part | Status |
| --- | --- |
| 1. Hybrid search (pick + nudge) | Done; nudging helps significantly (+0.003, Step 7) and beats every U-Net box on 19% of slices |
| 2. DP-seeded colony, "why not DP" | Done; DP seed helps significantly (+0.005, Step 7); ours beats DP on Dice (+0.007) and on score on every scan once the 3D parts are on (Step 6) |
| 3. **Competing colonies for several organs** | Not done → planned with AMOS |
| 4. Doctor corrections that spread | Done; fixes help, but ours and DP gain the same (Steps 6–7): no colony-specific advantage |
| 5. MedSAM2 plug-in mode | Not done → future work (or optional MedSAM2 baseline) |
| Pheromone memory across hospitals | Not done → future work |
| Research questions | RQ1, RQ2, RQ4, RQ5 answered (Steps 5–7); **RQ3** (several organs) needs AMOS; RQ6 (MedSAM2) future work |

---

## 5. Is the implementation correct?

**Mostly yes.** The method matches what the proposal and the prostate plan describe, and the checks we ran support that it works. There are a few weak points: two are worth fixing, the rest must be stated in the report.

### What is implemented as described, and how we know

| Part | Matches the proposal? | Evidence it works |
| --- | --- | --- |
| U-Net trained on one hospital, tested on unseen ones; split by scan, not by slice | Yes | Validation 0.870; clear drop on other hospitals, as expected |
| MedSAM frozen, its own preprocessing | Yes | Fast resize matches MedSAM's own (0.998); true-box check 0.945–0.954 |
| Slice graph: candidate boxes + "no object" | Yes | — |
| Ant choice rule: pheromone^α × confidence^β × overlap^γ | Yes (the proposal's formula) | — |
| MMAS: best ant deposits, evaporation, τmin/τmax limits | Yes (standard Stützle & Hoos formulas) | — |
| DP seed: DP edges start at τmax, others at 0.5 τmax | Yes (plan values) | — |
| DP (Viterbi) | Yes | Tested: exact optimum of the local score, checked against 3,000 random paths |
| ACO_R nudging (archive, Gaussian sampling, ξ = 0.85, ±15%) | Yes, with 2 documented changes | Nudged box beats every U-Net box on 19% of slices; switching it off costs 0.003 Dice (p = 0.004) |
| Score: confidence + smoothness + agreement + shape − penalty | Yes (shape uses the plan's simpler fallback) | — |
| Same budget for all search methods (600 evaluations) | Yes | A counter blocks evaluation 601; tested |
| Flags from pheromone disagreement; corrections as fixed slices | Yes | Tested: every method respects fixed slices |
| Tuning on RUNMC only; development vs held-out scans | Yes | — |
| Wilcoxon + Holm, 3 seeds | Yes | — |

### Weak points

**Worth fixing (1 done in Step 7; 2 is a reporting point):**

1. **Our greedy baseline may be too weak.** MedSAM always draws something in a box, so our greedy propagation never stops at the gland's end. **Resolved in Step 7:** the fairer greedy (stops when the U-Net sees nothing) reaches 0.477, still far below ours (0.751). Report both versions.
2. **The budget counts score evaluations, not MedSAM calls.** The proposal (section 6.8) says "same number of MedSAM decoder calls"; the plan says 600 evaluations, which is what we did. Calls differ a lot: DP ~64 per scan, ours ~850, GA ~1,500, PSO ~6,500. Our method is not advantaged (GA and PSO used more), but the report must say which budget we used and show both numbers (Step 5's cost table has them).

**State in the report (no code change needed):**

3. **In the main runs, the only "3D" part of the score is agreement with the U-Net.** Tuning on RUNMC set the shape and penalty weights to 0, so in Steps 5–7 the "DP cannot do this" argument rests on that one global term. The Step 6 sweep switches all three back on.
4. **ACO_R simplification:** each nudge is judged by the score of the whole solution it belonged to. A common shortcut, but not textbook ACO_R.
5. **"Perfect choice" is an approximate upper bound:** it picks the best box on each slice separately, which is very close to, but not exactly, the best 3D answer.
6. **Still open:** the leakage check, and naming the MedSAM checkpoint file (a community copy that passes the sanity checks).

### How sure we are

The search and evaluation code was tested on synthetic scans (DP exactness, budget limits, fixed slices, every table produced), and the real runs behave sensibly: upper bounds above all methods, sanity checks passing, results consistent from Step 2 to Step 3. **No one else has reviewed the code yet**: before the paper, one teammate should read through the notebooks.

- [x] Fairer greedy baseline in Step 7 (weak point 1): 0.477 Dice, ours still +0.274 (62 of 74 scans)
- [ ] Report both budgets: evaluations and MedSAM calls (weak point 2)
- [ ] Weak points 3–6 in the report's method and limitations sections
- [ ] A teammate reviews the notebooks

---

## 6. Is it a good paper? (assessment after Phase 2)

**For the course: yes.** A complete method, a fair comparison (same budget, 3 seeds, corrected statistics), settings frozen before the final 74 held-out scans, ablations, and an error analysis that explains why the method fails where it does.

**For an outside venue: not yet.** What a reviewer would likely raise:

1. **The gains are tiny.** +0.007 Dice over DP is significant but clinically invisible.
2. **The absolute accuracy is modest** (0.751). State-of-the-art multi-site prostate methods report roughly the mid-0.8s or higher, usually with more training data or stronger networks, so not like-for-like, but reviewers will ask why not just use a better network.
3. **The proposer is weak** (small U-Net, not nnU-Net); a stronger proposer might shrink the gains further.
4. **The strongest baseline is missing:** MedSAM2.
5. **Two headline claims did not hold:** corrections do not spread better than with DP; flags are not better than simple confidence.
6. **One organ, one dataset.**

**What is genuinely valuable:**

- The insight that **label-free signals cannot tell where an organ ends**, so every prompt-search method is limited by that, not by the search (the perfect answer scores below DP's on every scan).
- A rigorous, reusable protocol.
- Clear evidence that slice-to-slice copying is bad (+0.27 to +0.33 for ours).

**What would make it publishable outside the course:**

- [ ] **AMOS with a clear win:** competing colonies that visibly reduce organ overlap and beat DP (CT organs also have clearer ends). The most important next step.
- [ ] **MedSAM2** as a baseline.
- [ ] **Honest framing**, e.g. *"Ant-colony prompt search for MedSAM: where it helps, and where label-free 3D search hits its limit"*: an analysis paper with a positive multi-organ result.
- Realistic target: a workshop at a medical-imaging conference (e.g. a MICCAI workshop) rather than a main conference.

---

## 7. The plan we agreed on

1. ~~**Steps 5 and 6** → results into the findings doc.~~ Done.
2. ~~**Step 7** (ablations + figures)~~ Done. Still to do: the **leakage check** and the **v1.0 tag** (the method is now frozen).
3. **Phase 2 report** (prostate only) — next.
4. **AMOS, 3 organs** (liver, spleen, right kidney) with **competing colonies**: new Steps 1–6 for AMOS. **Start writing the paper at the same time** (method and prostate parts are already fixed).
5. **MSD Liver** (liver + tumour) only if there is time left.
6. **Finish the paper**: results, discussion, introduction, abstract last.

### AMOS progress

| Step | What it does | Status |
| --- | --- | --- |
| 1. Prepare (`amos/phase3/notebooks/amos_step1_prepare.ipynb`) | Fixes the splits (40 U-Net training, 10 validation, 10 development, 30 held-out labelled CT scans); trains one 3-organ U-Net (liver, spleen, right kidney; no left–right flip); saves U-Net probabilities and MedSAM embeddings for the slices around the organs; organ size priors | Done (~1 h 15 min run). U-Net held-out Dice: liver 0.910, spleen 0.851, right kidney 0.888; MedSAM with true box 0.945–0.969; 98–100% of each organ inside the saved slices; 3,114 slices encoded (9.5 GB) |
| 2. Independent vs competing colonies (`amos/phase3/notebooks/amos_step2_competing_colonies.ipynb`) | Learns anatomy rules from the training masks; chooses confidence, score weights and the overlap weight μ on the 10 validation scans; on the 10 development scans compares U-Net, best box, fairer greedy, DP (± overlap fix), independent colonies (± overlap fix) and competing colonies (± repulsion), 3 seeds; reports Dice per organ, overlap (ml), broken rules | Done (`amos_step2_competing_colonies_results.ipynb`). Mean Dice: independent 0.916 = competing 0.916, DP 0.914, best box 0.912, U-Net 0.897, perfect boxes 0.945. The three organs almost never overlap (≈ 0.01–0.03 ml per scan) and no rules are broken, so competing colonies have nothing to fix: RQ3 not answerable with these organs. Fairer greedy collapses (0.356): to investigate |

### Why this choice of datasets

| Dataset | What it would show | Decision |
| --- | --- | --- |
| **AMOS** (CT, 3 organs) | Competing colonies: organs must not overlap, a rule over all slices and organs at once that DP cannot handle. CT organs have clear ends, so the Step 4 problem should be smaller. This is where the colony can beat DP. | **Do first** |
| **MSD Liver** (CT, liver + tumour) | The honest tumour case: irregular shapes, smaller expected gains | Second, if time allows |
| **M&Ms** (cardiac MRI) | Only ~10 slices per scan, so the 3D search has little to do | Skip → future work |

### Rules for the new datasets

- **Reuse, don't rewrite**: keep the same 6-step notebook structure and code; change only data loading, preprocessing (CT window instead of MRI normalisation), organ labels, and add competing colonies for AMOS.
- **Same method and procedure on every dataset**: same colony code, budget (600 evaluations), seeds, baselines, metrics and statistics; U-Net trained on one source only; settings chosen on that dataset's own validation scans with the **same grid**. What may differ: preprocessing, the U-Net, shape priors, the chosen settings, and competing colonies (AMOS only).
- **AMOS baseline for competing colonies** = one independent colony per organ, i.e. exactly the prostate method (this answers RQ3).
- **Versioning**: freeze the method as **v1.0** after Step 7. Any bug fix or method change → new version (v1.1), applied to **both** datasets, with the prostate held-out run (Step 5) rerun, so the paper reports one single method. Never tweak one dataset after looking at its held-out results.
- Pick the **development scans and held-out scans before** looking at any result.
- Keep each new dataset in its own folder next to `prostate/` (e.g. `amos/phase3/...`).
- In the paper, present AMOS as the **planned second experiment** from the proposal, not as "we changed data until the method won". The prostate results stay, including the honest finding about the gland's ends.
- **Scope rule from the plan:** any new idea goes into Future work, not into the code.

---

## 8. Open questions

- [ ] **Real deadlines** for Phase 2 and Phase 3. The plan assumed Phase 2 on 28 Nov and Phase 3 around 12 Dec. If that is right, only AMOS fits and the paper must start now.
- [ ] Is the Phase 1 report already submitted (with the fixed "arg arg" equations and checked references)?
- [ ] Does Abdelrahman's 58 GB DVC upload on `main` contain AMOS / MSD Liver, and do they match the Kaggle copies?
