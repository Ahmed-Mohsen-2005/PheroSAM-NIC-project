# PheroSAM-3D — project status and plan

*Last updated: 29 November 2026*

This file records what has been done so far, what is still missing, and the plan we agreed on for the rest of the project. The detailed Phase 2 results (tables, chart, explanations) are in the shared findings doc: [PheroSAM-3D — Phase 2 findings](https://claude.ai/artifact/T88DEhczAo371zKcdZny7h).

---

## 1. The idea in one paragraph

MedSAM outlines an organ on one MRI/CT slice very well, but only if it is given a box. A small U-Net suggests a few boxes per slice. An **ant colony** (MMAS) chooses one box per slice and **nudges** it (move/resize up to ±15%, ACO_R), so the whole 3D result scores best on a **label-free score**. Dynamic programming (DP) gives the colony a starting point. A doctor can correct a slice, and the colony spreads that correction through the scan. MedSAM is never retrained.

---

## 2. Where everything is

```
docs/                          proposal, implementation plans, explanations, this file
prostate/
├── phase1/                    Phase 1 (week 7) notebooks and outputs
└── phase2/
    ├── notebooks/             the Phase 2 notebooks to upload to Kaggle (Steps 1–6)
    └── results/               finished Kaggle runs, named <notebook>_results.ipynb
```

- All experiments run **on Kaggle** (GPU T4, Internet on).
- Steps 2–7 take the **saved output of the Step 1 notebook** as their Kaggle input (Kaggle name: `nic-ph2-step1`). Step 7 can also take Step 6's output (optional, for corrections-to-target).
- Work is on the git branch `phase-2`.
- `docs/PheroSAM3D_phase2_notebook_explained.md` describes an old all-in-one notebook that no longer exists; the findings doc replaces it.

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
| 7. Ablations, fairer greedy, figures (74 held-out scans) | Ours vs Ant System / no DP seed / no nudging / shape on (3 seeds); greedy that stops when the U-Net sees nothing; example slices with the pheromone map, score-vs-Dice scatter, one example per error cause; corrections to reach a target Dice | — | **Built, to run** (`phase2_step7_ablations_figures.ipynb`, ~1.5–2 h) |

**Important rule:** the 12 scans used in Steps 2–4 are the **development set** (we made decisions by looking at them). The final results come only from the **other 74 scans** (Steps 5–6).

### What we learned (Steps 1–4; final numbers from Steps 5–6 are in the findings doc)

1. MedSAM's **stability score** shows outline quality much better than its own predicted IoU (0.57–0.72 vs 0.33–0.37).
2. Our colony finds the **highest score** of all methods under the same budget and beats random search, PSO and greedy propagation significantly.
3. Nudging gives an outline better than every U-Net box on **14–17% of prostate slices**, but the average Dice gain is about zero.
4. **Greedy propagation** (copy the box to the next slice) is the worst method (0.375): one error spreads.
5. On Dice, **ours ties with DP** (0.700 vs 0.698).
6. The limit is information, not search: without labels nobody can tell where the gland ends. This is exactly what a **doctor's correction** can fix (tested in Step 6).
7. There is still a lot of room: perfect boxes give **0.887**, we are at 0.700 (losses at the gland's ends and on BIDMC).

### Departures from the implementation plan (must be stated in the report)

| Plan | What we did | Why |
| --- | --- | --- |
| nnU-Net v2 proposer | Improved small U-Net | Plan's documented fallback; faster |
| 3D shape autoencoder | Simple shape priors (volume, length, area profile) | Plan's fallback; its weight was tuned to 0 anyway |
| ACO_R: one archive per slice, refine from round 1 | One archive per (slice, box); 10 MMAS rounds first, then ~2 nudged slices per ant | The literal version scored below plain MMAS |
| Optuna tuning | Small grid on RUNMC validation | Time; never tuned on test scans |
| Apex / mid / base | First / middle / last third of the gland | Scan orientation differs between hospitals |

---

## 4. What is still missing

### For Phase 2 (prostate) — before the Phase 2 report

- [x] **Steps 5 and 6 results** → in `prostate/phase2/results/` and in the findings doc.
- [ ] **Step 7 notebook** — built (`phase2_step7_ablations_figures.ipynb`), still to run on Kaggle (about 1.5–2 h):
    - ablations on the held-out scans: Ant System vs MMAS, with/without DP seed, with/without nudging;
    - missing figures: example slices (greedy vs DP vs ours) **with the pheromone map**, score-vs-Dice scatter, one example per error cause;
    - a **fairer greedy baseline** that stops when the U-Net sees no prostate on the next slice (see section 5, weak point 1).
- [ ] **"Corrections needed to reach a target Dice"** — built into Step 7 (attach Step 6's output as a second input).
- [ ] **Leakage check** (by hand): does MedSAM's training data include our prostate sources (NCI-ISBI 2013, I2CVB, PROMISE12)? Decide: exclude overlapping scans or report the overlap.
- [ ] State which **MedSAM checkpoint** was used (community copy, sha256 starting `34b34b78`).
- [ ] Tag the final code as **v1.0** in git.
- [ ] **Write the Phase 2 report** from the findings doc.

### From the proposal (general idea) — not done yet

| Proposal part | Status |
| --- | --- |
| 1. Hybrid search (pick + nudge) | Done |
| 2. DP-seeded colony, "why not DP" | Done; sweep results in Step 6 |
| 3. **Competing colonies for several organs** | Not done → planned with AMOS |
| 4. Doctor corrections that spread | Done; results in Step 6 |
| 5. MedSAM2 plug-in mode | Not done → future work (or optional MedSAM2 baseline) |
| Pheromone memory across hospitals | Not done → future work |
| Research questions | RQ1 answered; RQ2, RQ4, RQ5 answered by Steps 5–6; **RQ3** (several organs) needs AMOS; RQ6 (MedSAM2) future work |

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
| ACO_R nudging (archive, Gaussian sampling, ξ = 0.85, ±15%) | Yes, with 2 documented changes | Nudged box beats every U-Net box on 14–17% of slices |
| Score: confidence + smoothness + agreement + shape − penalty | Yes (shape uses the plan's simpler fallback) | — |
| Same budget for all search methods (600 evaluations) | Yes | A counter blocks evaluation 601; tested |
| Flags from pheromone disagreement; corrections as fixed slices | Yes | Tested: every method respects fixed slices |
| Tuning on RUNMC only; development vs held-out scans | Yes | — |
| Wilcoxon + Holm, 3 seeds | Yes | — |

### Weak points

**Worth fixing (cheap, goes into Step 7):**

1. **Our greedy baseline may be too weak.** MedSAM always draws something in a box, so our greedy propagation never stops at the gland's end and keeps copying the box onward (about 15 false slices per scan, 0.375 Dice). A reviewer could call it a "strawman". Fix: add a fairer greedy that stops when the U-Net sees no prostate on the next slice, and report both versions.
2. **The budget counts score evaluations, not MedSAM calls.** The proposal (section 6.8) says "same number of MedSAM decoder calls"; the plan says 600 evaluations, which is what we did. Calls differ a lot: DP ~64 per scan, ours ~850, GA ~1,500, PSO ~6,500. Our method is not advantaged (GA and PSO used more), but the report must say which budget we used and show both numbers (Step 5's cost table has them).

**State in the report (no code change needed):**

3. **In the main runs, the only "3D" part of the score is agreement with the U-Net.** Tuning on RUNMC set the shape and penalty weights to 0, so in Steps 5–6 the "DP cannot do this" argument rests on that one global term. The Step 6 sweep switches all three back on.
4. **ACO_R simplification:** each nudge is judged by the score of the whole solution it belonged to. A common shortcut, but not textbook ACO_R.
5. **"Perfect choice" is an approximate upper bound:** it picks the best box on each slice separately, which is very close to, but not exactly, the best 3D answer.
6. **Still open:** the leakage check, and naming the MedSAM checkpoint file (a community copy that passes the sanity checks).

### How sure we are

The search and evaluation code was tested on synthetic scans (DP exactness, budget limits, fixed slices, every table produced), and the real runs behave sensibly: upper bounds above all methods, sanity checks passing, results consistent from Step 2 to Step 3. **No one else has reviewed the code yet**: before the paper, one teammate should read through the notebooks.

- [ ] Fairer greedy baseline in Step 7 (weak point 1)
- [ ] Report both budgets: evaluations and MedSAM calls (weak point 2)
- [ ] Weak points 3–6 in the report's method and limitations sections
- [ ] A teammate reviews the notebooks

---

## 6. The plan we agreed on

1. **Steps 5 and 6** → results into the findings doc.
2. **Step 7** (ablations + figures) and the **leakage check**.
3. **Phase 2 report** (prostate only).
4. **AMOS, 3 organs** (liver, spleen, right kidney) with **competing colonies**: new Steps 1–6 for AMOS. **Start writing the paper at the same time** (method and prostate parts are already fixed).
5. **MSD Liver** (liver + tumour) only if there is time left.
6. **Finish the paper**: results, discussion, introduction, abstract last.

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

## 7. Open questions

- [ ] **Real deadlines** for Phase 2 and Phase 3. The plan assumed Phase 2 on 28 Nov and Phase 3 around 12 Dec. If that is right, only AMOS fits and the paper must start now.
- [ ] Is the Phase 1 report already submitted (with the fixed "arg arg" equations and checked references)?
- [ ] Does Abdelrahman's 58 GB DVC upload on `main` contain AMOS / MSD Liver, and do they match the Kaggle copies?
