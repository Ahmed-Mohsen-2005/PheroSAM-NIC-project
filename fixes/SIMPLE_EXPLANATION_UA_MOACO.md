# UA-MOACO: the new phase after the final test, in simple words

*14 December 2026. Branch `ua-moaco`. Sources: `fixes/FIXES_LOG.md` (F24 and its amendment 1), `fixes/UA_MOACO.md` (the technical version), the fx10 report, and the new code in `fixes/code/`. **No UA-MOACO notebook has run on real data yet**, so this file contains no UA-MOACO result. Numbers marked **(post hoc)** were computed after the final test, on the same 64 scans. They guided the design, but they are not test results.*

---

## 0. The whole story in one page

**Where we are.** The final test (fx10, 64 new scans) is done:
- Our system (DV, the exact method) scores **0.835** Dice.
- With the *true* score it would reach **0.933**.
- No nature-inspired algorithm beats DV. The best one, simulated annealing, gets 0.825.

**What that teaches us.** The search is not the problem. DV already finds the best answer *for the score we give it*. The **score is wrong in a specific place**: the two ends of the gland. DV adds about **6 slices per scan where there is no prostate**.

**The new idea (UA-MOACO).**
- The ants stop competing with DV.
- Instead, the ants **choose the rules DV plays by**: how careful to be with doubtful outlines, how much to reward outlines that look like the rest of the gland, and where the gland may start and end.
- **DV then solves each rule set exactly.**
- At the end, a small learned judge picks one of the answers, or says **"keep DV's answer"** when it is not sure.

**How we test it.**
- Develop it on the 76 scans we already have, always predicting a hospital the method did not learn from.
- Then test it **once** on **Prostate158**, a new hospital that no fx method has used.
- The pass / fail rules are written down before anything runs (F24).

**Honest odds.**
- The diagnosis is solid: we measured where the error is.
- That this method fixes it is uncertain. My estimate is about **1 chance in 4** that it passes the development rule, and **about 1 in 8** for a clean win on Prostate158.
- If it fails, we still have a strong, honest paper (section 11).

---

## 1. What the final test told us

| Method (64 new scans) | Dice |
|---|---|
| DV with the **true** score (labels; a limit, not a method) | 0.933 |
| Perfect choice among our outlines (labels; a limit) | 0.932 |
| **DV (our system)** | **0.835** |
| Ants choose MedSAM2 prompts + DV (fx10b) | 0.835 (same as DV) |
| SA / ACS / ant colony / GA / PSO / DE / CMA-ES | 0.825 / 0.816 / 0.812 / 0.809 / 0.800 / 0.798 / 0.790 |
| Random search | 0.724 |
| MedSAM2 alone | 0.769 |

Two things follow:
1. **Better search can't help.** Only 1 of 320 simulated-annealing runs found a higher score than DV, and by a tiny amount (0.0002).
2. **More outlines can't help much.** The outlines we already make allow 0.932. Even the best prompt set adds less than +0.01.

So the missing **0.098 Dice** is between *our score* and *the truth*.

---

## 2. Where exactly is the missing Dice? (post hoc)

I rebuilt DV from the saved fx10a data and asked "what if DV knew one true thing?":

| If DV knew… | Dice | Gain |
|---|---|---|
| nothing extra (normal DV) | 0.838 (reported 0.835) | — |
| the true **total size** of the prostate | 0.847 | +0.009 |
| the true **first and last slice** of the gland | **0.890** | **+0.052** |
| the true quality of every outline | 0.933 | +0.098 |

**Half of the gap is just the two ends of the gland.** The problem is worst at I2CVB: DV gets 0.754 there and adds 13.6 wrong slices per scan.

**Why the score gets the ends wrong:** the outlines on those wrong slices *look like prostate* to every signal we use today. They get a predicted quality of 0.66, MedSAM2 says "organ present" with 0.98, and the outlines agree with each other at 0.88. With these signals alone, the mistake is invisible.

**Two more facts that shaped the design:**
- If we let DV try many different rule settings, the pile of answers it produces contains answers worth **0.877** on average (if we could always pick the best one).
- But with today's signals, a learned picker gains only **+0.005** (unsure: it could be 0). Better answers exist; we can't yet *recognise* them without labels.

**So the new method must add new information.** It adds two signals:
- **Appearance:** does this outline *look like* the rest of the gland? This uses MedSAM's own internal image description of the region under the outline.
- **Brightness:** the T2 brightness inside and around the outline, compared with the middle of the gland.

---

## 3. The new idea, step by step

**The old way (fx1–fx10):** ants tried to pick one outline per slice. DV does that exactly, so the ants could only tie or lose.

**The new way:** the ants pick **settings**. DV turns each setting into an answer, exactly.

```
  ants choose a SETTING                    DV solves it EXACTLY            the pile of answers
  ------------------------                 --------------------            -------------------
  how careful at the ends?    (5 choices)                                    answer A
  how careful in the middle?  (3 choices)  ---> best answer for       --->   answer B   ---> the judge picks one,
  reward "looks like gland"?  (5 choices)       this setting                 answer C        or says "keep DV"
  size guess x0.85 / x1 / x1.15            (DV is exact, < 0.01 s)            ...
  start / end slice moved?    (6 x 6)
```

**What each setting means:**
- **"How careful"** (risk): every outline has an estimated quality *and* an estimated error (section 5). A careful setting trusts doubtful outlines less, *especially at the ends*, where the mistakes are.
- **"Looks like gland"** (coherence): rewards outlines whose appearance matches the rest of the chosen gland.
- **Size guess:** our guess of the gland's volume, slightly smaller or larger.
- **Start / end:** force the gland to start or end up to 2 slices earlier or later than DV's answer.

**Why ants at all?** There are 8,100 possible settings, and each scan is different. The ants learn which settings work well **for this scan**, using pheromone, as before. They are also:
- **more careful on scans that look very different from the training hospital** (we measure how unusual each scan is);
- able to keep **several goals at once** instead of one number (section 4).

**Honest note:** 8,100 settings can also simply all be tried, in about 11 s per scan. We now do exactly that as a comparison (section 8). If trying everything is just as good, the paper will say so.

---

## 4. The four goals (all without labels)

An answer is judged on four things at once. None of them uses the true outline.

| Goal | In simple words |
|---|---|
| **F** (the old score) | DV's score from fx10: predicted overlap + smooth between slices |
| **LCB** (careful score) | the same, but each outline counts as "predicted quality minus its possible error" |
| **COH** (coherence) | do all the outlines look like parts of the *same* organ? |
| **ANAT** (anatomy) | does the gland's shape from top to bottom look like a normal prostate? |

**DV can only follow F.** COH and ANAT depend on *all slices together*, so DV cannot handle them directly. The ants can, because they judge whole answers.

**No single winner:** an answer can be best on F but worse on COH. So we keep a **pile of non-dominated answers**: answers that no other answer beats on all four goals at once. This pile is called the **Pareto archive**.

---

## 5. "How sure are we?": the uncertainty

The quality model (V1) predicts each outline's quality. Until now we didn't know **how wrong** each prediction might be.

**The new error model** learns, on the training hospital, how big V1's mistakes usually are for each kind of outline. It is then scaled so that:

> for **68 %** of outlines, the true quality is within "prediction ± error".

(68 % is the usual "one standard deviation".)

**Check (post hoc):** on the training hospital the true quality falls inside 68 % of the time, by design. On the new hospitals it falls inside **65 %**. The old way (the spread of V1's 5 models) covered only **30 %**. So the new error estimate is honest even at new hospitals.

**We also measure how unusual each scan is:** the typical error on DV's answer for that scan, divided by the typical error at the training hospital. Above 1 means "this scan looks unusual, be careful".

---

## 6. The final pick: a judge that can say "keep DV"

The pile has up to 24 answers. Which one do we return?

- A small learned **judge** looks at each answer and predicts: *"how much better than DV is this?"* It uses only label-free facts: the four goals, how far the ends moved, how the end slices look and how bright they are, agreement with MedSAM2, and how unusual the scan is.
- If the best prediction is **above a safety margin**, we return that answer.
- Otherwise we return **DV's answer**.

**How the judge is trained without cheating:**
- It learns from the training hospital and from the other new hospitals, **never from the hospital it is being tested on**. This is "leave one hospital out".
- The safety margin is chosen the same way.

**Why this is safe:** in the worst case the judge always says "keep DV", and we get exactly DV's result. It can only move away from DV when evidence from *other* hospitals says it helps.

---

## 7. "But DV is exact, so how can anything beat it?"

DV is exact for **its score F**. We never claim to beat DV on F; that would be impossible.

The claim is about **real overlap with the true outline (Dice)** at new hospitals. F is not Dice: it is a guess of Dice, and the guess is wrong at the ends of the gland. UA-MOACO keeps DV as its engine but **changes what DV is asked to solve**, using more information. A better final Dice is possible because the question changes, not because the solver gets better.

---

## 8. How we test it fairly

**Three groups of scans:**

| Group | Scans | Role |
|---|---|---|
| Training hospital | 30 RUNMC + 30 weakened copies | trains every model (as in fx10) |
| **Development** | **76**: the 12 old development scans + the **64 former test scans** | building and checking, always "leave one hospital out" |
| **Final test** | **Prostate158**: 158 exams from a new hospital (Charité) | used **once**, at the very end, with everything frozen |

**Important honesty points:**
- The 64 former test scans were already used in fx10, so every number on them is marked **post hoc**. They are development now, not a test.
- Prostate158 was never used by any fx method, and MedSAM never saw it in training. But the **old v1.1 pipeline (E1)** was tested on it once (0.784), and the team saw that number. This is disclosed (F24 amendment 1).

**What UA-MOACO is compared with** (same engine, same goals, same pile rules):

| Comparison | What it tells us |
|---|---|
| **DV** | is the whole thing better than our current system? |
| **Random settings** (same number of tries) | do the ants learn anything, or is random just as good? |
| **All 8,100 settings** | do we even need ants, or is "try everything" enough? |
| Coarse grid (487 settings) | a cheaper "try many" baseline |
| Repeated DV with the appearance reward | the simplest non-random version of the idea |
| Simulated annealing on the new goals | the best fx10 algorithm, given the new goals |
| **14 versions with one part switched off** | which parts of UA-MOACO matter (uncertainty, pheromone per goal, archive, …) |
| **Tiny puzzles solved perfectly** | 6-slice pieces where we can check every possible answer and see how far each method is from the best |

**The tiny puzzles matter for reviewers.** They show exactly how close each method gets to the true best on the new goals, which no "beat the exact solver" claim can fake.

---

## 9. The rules, written before anything runs

### Development (notebook ua1, 76 scans, "leave one hospital out")

| Rule | Question | Pass if |
|---|---|---|
| **D1 (go / no-go)** | Is UA-MOACO + judge better than DV? | at least **+0.01** Dice, and sure it's above 0 (95 % range) |
| D2 | Is the error estimate honest at new hospitals? | inside "prediction ± error" for 60–76 % of outlines, and closer to 68 % than the old spread |
| D3 | Can the appearance signal tell wrong slices from **real end slices**? | AUC ≥ 0.6 (0.5 = coin flip, 1 = perfect) |
| D4 | Do the ants beat random settings? | the archive of answers is surely bigger (hypervolume) |
| D5 | How close is each method to the true best on tiny puzzles? | reported, no threshold |

**If D1 fails:** we don't run the final test silently. The team writes a decision in FIXES_LOG first.

### Final test (notebooks ua2 + ua3, Prostate158, once)

| Rule | Question | Pass if |
|---|---|---|
| **P1 (main)** | UA-MOACO + judge better than DV? | **+0.01** or more, sure it's above 0, more exams better than worse, significant after Holm |
| P2 (safety) | Is the boundary error (HD95) not worse? | less than 1 mm worse, at most |
| P3 (safety) | Are there not more failed exams (Dice < 0.5)? | UA ≤ DV |
| P4 | Do the ants beat random settings? | on Dice, and on the archive (hypervolume) |
| P5 | Does the judge beat a simple fixed rule? | yes, significantly |

**We may say "UA-MOACO improves on DV at a new hospital" only if P1, P2 and P3 all pass.** Anything that fails is reported as failed, with its numbers.

---

## 10. How sure am I? (honest odds)

| Statement | My confidence | Why |
|---|---|---|
| The error is in the score, mostly at the ends | ~90 % | measured (section 2) |
| Better answers exist in the pile | ~90 % | measured: 0.877 vs 0.835 |
| D1 passes (+0.01, sure) | ~25 % | today's signals give +0.005; the new signals must double that, in every hospital |
| P1 passes on Prostate158, given D1 passed | ~45 % | a new scanner; quality unknown |
| The ants themselves matter (not just the judge) | ~15 % | 8,100 settings can be tried directly |

**Five things that could go wrong:**
1. **The ants may not be needed.** Trying all 8,100 settings is cheap. We now measure this directly.
2. **"Wrong slices" may partly be labelling habits.** Hospitals disagree on where the prostate ends (apex, base, seminal vesicles). No method without labels can learn a hospital's habit, so part of the end error may be impossible to fix.
3. **The appearance signal could just detect "end slice".** End slices look different even when they are real prostate. That is why D3 now compares wrong slices with *real end slices* only.
4. **Few hospitals.** Five new hospitals of different sizes means wide uncertainty ranges.
5. **Prostate158 was seen once by the old pipeline.** This is disclosed and must be stated in the paper.

---

## 11. What each outcome means for the paper

| Outcome | What we write |
|---|---|
| D1 ✗ | **Honest negative paper:** "an exact solver beats 8 nature-inspired algorithms; the remaining error is in the score, half of it at the gland's ends; an uncertainty-aware colony with a safe judge could not fix it without stronger signals." Still publishable, with full ablations and tiny-puzzle results. |
| D1 ✓, P1 ✗ | Development gain that does not transfer to the new hospital. Reported as is. |
| D1 ✓, P1 ✓, P4 ✗ | **The method works, but the gain comes from the new goals and the judge, not the ants.** We say "try all settings" is enough. |
| D1 ✓, P1 ✓, P4 ✓ | Best case: UA-MOACO improves on the exact method at a new hospital, and the ants matter. |

**Recommended framing either way:** the strong, already-measured story is *"when an exact solver exists, nature-inspired search loses; the error lives in the score"*. UA-MOACO is the attempted fix on top. This fits an applied medical-imaging or soft-computing Q1 journal better than a pure swarm-intelligence journal.

---

## 12. How to run it on Kaggle

| Step | Notebook | GPU | Inputs to add | Time |
|---|---|---|---|---|
| 1 | `ua0_p158_da5` | T4 | finished **fx6** output, **v1-1-taskb4** | 20–35 min |
| 1 | `ua1_develop` (at the same time) | T4 ×2 | **v1-1-taskb1**, **nic-ph2-step1**, finished **fx6**, finished **fx10_0** | 1.2–1.6 h |
| 2 | `ua2_final_p158` (only after reading D1) | T4 ×2 | v1-1-taskb1, nic-ph2-step1, v1-1-taskb4, finished **ua0**, finished **ua1** | 1–1.3 h |
| 3 | `ua3_report` | CPU | finished **ua2**, finished **ua1** | under 1 min |

- **Internet on** for all notebooks; upload the `.ipynb` files from the branch `ua-moaco`.
- Run with **Save Version → Save & Run All**. Only a saved version's output can be added as an input.
- **Nothing to change inside the notebooks.** For ua2, optionally set `N_SHARDS = 2` and run 2 copies.
- If a notebook stops early, run it again **with its own output attached**. Finished scans are kept.
- ua2 prints **nothing per exam and no result**. The final test is read once, in ua3.
- **Send back after step 1:** the saved ua1 notebook and its folder `ua1_develop/`. We read D1–D5 from it.

**Total:** about 3 h of GPU time.

---

## 13. What was checked before handing over

- The new code gives **exactly** DV's answers, DV's score and the shape prior of fx10a. These are tested against the real fx10a notebook code.
- On tiny puzzles, no method ever beats the true best (sanity check).
- Running scans in parallel gives the same results as one at a time.
- **75 automatic checks pass.**
- All four notebooks ran **end to end on fake scans** with the real fx10a code: no errors, all files written, and the final report applied P1–P5.
- Every rule was written down (F24 + amendment 1) **before** any real run.

---

## 14. The files

| File | What it is |
|---|---|
| `fixes/SIMPLE_EXPLANATION_UA_MOACO.md` | this file |
| `fixes/UA_MOACO.md` | the technical version: formulas, pseudocode, comparison with published methods, reviewer risks, paper plan |
| `fixes/FIXES_LOG.md`, entry **F24** + **amendment 1** | the rules, written before running |
| `fixes/code/ua_moaco_core.py` | the method itself (one file, copied into every notebook) |
| `fixes/code/test_ua_moaco_core.py` | the 75 checks |
| `fixes/code/build_ua_notebooks.py` | builds the four notebooks from the frozen fx10a code |
| `fixes/notebooks/ua0…ua3` | the notebooks to run |

---

## Glossary (new words)

| Term | Meaning |
|---|---|
| UA-MOACO | Uncertainty-Aware Multi-Objective Ant Colony Optimisation: the new method |
| Setting (θ) | the rules DV plays by: carefulness, appearance reward, size guess, start / end moves |
| Exact decoder | DV used inside the colony: it turns every setting into its best answer |
| Uncertainty / error estimate (σ) | how wrong an outline's predicted quality might be |
| Calibrated | the error estimate is honest: the truth falls inside "prediction ± error" 68 % of the time |
| Shift indicator | how unusual a scan looks compared with the training hospital (1 = normal) |
| Coherence (COH) | do the chosen outlines look like parts of the same organ? |
| Pareto archive | the pile of answers that no other answer beats on all goals at once |
| Hypervolume (HV) | one number for how good and how varied the pile is (bigger = better) |
| Judge / selector | learned model that picks from the pile, or keeps DV's answer |
| Abstain | the judge says "keep DV's answer" |
| Leave one hospital out (LOHO) | train on all hospitals but one, test on that one, repeat for each |
| Post hoc | computed after the results were seen: guides the design, but is not a test result |
| Ablation | the method with one part switched off, to see if that part matters |
| Full grid | trying all 8,100 settings: the "do we need ants?" check |
| Tiny puzzles | 6-slice pieces small enough to find the true best answer by checking everything |
| AUC | how well a signal separates two groups: 0.5 = coin flip, 1 = perfect |
| HD95 | boundary error in millimetres (smaller = better) |
| Pre-registration | writing the pass / fail rules before running |
