# PheroSAM-3D: the fixes and the road to a Springer paper, in simple words

*11 December 2026. Sources: the `fixes` branch only (`fixes/FIXES_LOG.md` F1–F17, `fixes/HANDOFF.md`, `fixes/NIC_REPORT.md`, the run notebooks and outputs in `new_paper/`). Every number comes from those files. All results are on the 12 development scans.*

---

## 0. The whole story in one page

**What we build:** a system that outlines the prostate in MRI scans from new hospitals. It uses a frozen AI model (MedSAM) plus a **search method** that picks the best outline on every slice.

**What the paper wants to show:** that a **nature-inspired search (the ant colony)** helps.

**What happened, step by step:**

1. **Course project.** The old score liked fake slices, so a better search gave a worse result. The ant colony lost to a simple exact method (DP).
2. **Review.** The real problem was the score, not the search. And the ant colony had no real job, because this problem has an exact solution.
3. **Fixes fx1–fx6 (done).** A new score works (0.73 → 0.79). Our system beats MedSAM clearly, and simple MedSAM2 (not firmly). The weak part of the score is p_hat. The ant colony always tied.
4. **fx7 (done).** We tried to improve p_hat. It did not really help, so p_hat stays as it was.
5. **fx9 (done).** A bigger MedSAM2 prompt search reaches **0.831**, our best label-free result so far. But the ant colony is again **no better than random search**.
6. **fx8 (done).** The fair race with no DP or DV. **Simulated annealing beats our ant colony** (0.796 vs 0.772). The colony ties ACS and GA and beats PSO, DE, CMA-ES and random search.
7. **fx8b (done, Ahmed).** What matters in the colony is p_hat, not the pheromone. Box nudging hurts. The improved p_hat (V1) passed in 3D.

**After that:** decide the paper's story from the results → one final test on unseen scans → write the paper.

---

## 1. The project

**The task.** An MRI scan is a stack of about 30 images, called **slices**, like slices of bread. On every slice we want the **outline of the prostate**. Stacked together, the outlines make a 3D shape.

**How we measure.** **Dice** is a number from 0 to 1 that says how much our shape overlaps the true one. 1 is perfect; 0.9 is very good.

**The tools.** We train none of the big models:
- **MedSAM** draws a very good outline on one slice, but only if you give it a **box** around the organ.
- **nnU-Net** is trained at one hospital (RUNMC). It guesses where the prostate is, and that guess gives the boxes.
- **MedSAM2** is a newer model. You give it a box on one slice and it carries the outline to the other slices by itself.

**The problem.** At new hospitals nnU-Net guesses badly: 0.92 Dice at RUNMC, 0.60 at the new hospitals (fx2b). Bad box, bad outline.

**The data.**
- Training: 30 RUNMC scans.
- Development: 12 scans from three new hospitals (BMC, BIDMC, HK). Every fixes result comes from these 12.

---

## 2. Our idea: try many boxes, then choose

On every slice we try **many boxes** (from nnU-Net, bigger ones, shifted ones, MedSAM2's), so MedSAM gives about **11–15 possible outlines per slice**. We also add the option **"no prostate on this slice"**.

Then we **pick one option per slice**:

```
            slice 1   slice 2   slice 3   ...   slice 30
option 0:   none      none      none            none
option 1:   outline   outline   outline         outline
option 2:   outline   outline   outline         outline
 ...
option 15:  outline   outline   outline         outline

Answer = one choice in every column  ->  a 3D shape
```

There are about 15^30 possible answers, far too many to try one by one.

**Good news:** the right outline is almost always among the options. A perfect pick would reach **0.915 Dice** (fx4). So the hard part is **choosing**, not making the options.

---

## 3. The score: how we choose without knowing the answer

At test time we don't have the true outline, so we need a **score** that guesses how good an answer is.

**The old score** rewarded confident outlines, smooth shapes and agreement with nnU-Net. Its flaw: adding a **fake slice** past the end of the prostate made the score go **up**. So the better the search, the more fake slices it added.

**The new score (the fixes)** estimates the Dice directly:

```
                  2 x sum( p_hat x area of chosen outline )
estimated Dice = -------------------------------------------
                  (total area chosen)  +  G_hat
```

- **p_hat**: "what share of this outline is really prostate?" (0 to 1). A small model guesses it from clues like MedSAM's confidence and agreement with MedSAM2.
- **G_hat**: "how big is this prostate in total?", also guessed.

**A tiny example**, with G_hat = 300:

| Chosen outlines | Top | Bottom | Score |
|---|---|---|---|
| 3 good slices (areas 100, 120, 100; p_hat 0.9, 0.9, 0.8) | 556 | 620 | **0.897** |
| + 1 fake slice (area 80, p_hat 0.1) | 572 | 700 | **0.817** (down) |

The fake slice makes the score go **down**, so the search rejects it. That is the fix.

---

## 4. The search: how we find the best choice

Once we have a score, a **search method** finds the answer with the highest score.

- **DV:** an exact method. It checks all possibilities cleverly, like a **GPS finding the best route**. Takes 0.2 seconds.
- **DP:** the same kind of exact method, but for the **old** score.
- **The ant colony (ours):** virtual ants walk from slice to slice, picking options. Good choices get more "pheromone" and attract more ants.
- **Other nature-inspired methods:** GA, PSO, simulated annealing (SA), CMA-ES, random search.
- **Beam search:** builds the answer slice by slice, keeping only the 600 best partial answers at each step.

**Why the colony can only tie here:** "one choice per slice" is a problem DV solves **exactly**. You cannot beat an exact answer; you can only match it.

---

## 5. The fix experiments

| Fix | Question | Answer |
|---|---|---|
| **fx1** | Does the new score help? | Yes: 0.730 → **0.785**. The ant colony gets 0.782, a tie. |
| **fx2** | Was nnU-Net trained enough? | Yes. Its failure is because the new hospitals are different. |
| **fx3** | With a perfect p_hat, does the colony win? | Tie (0.892 vs 0.891). **The score is the bottleneck, not the search.** |
| **fx4** | Improved main experiment | With the true p_hat, Dice jumps from 0.786 to **0.914**. **p_hat is the weak part.** |
| **fx5** | Can ants choose better MedSAM2 prompts? | Beats MedSAM2 (0.759 vs 0.666), but all search methods tie, because the choice was too small. |
| **fx2b** | How much does nnU-Net drop at new hospitals? | From 0.916 to 0.595. |
| **fx6** | Does a stronger nnU-Net help? | Yes: 0.674 vs 0.595. BIDMC is still not fixed. |
| **fx7** | Can we improve p_hat cheaply? | One version looked better at first, but the gain disappeared under a fair check. **p_hat stays as it was.** |
| **fx9** | Bigger MedSAM2 prompt search, ants vs others | Best result so far: **0.831** (MedSAM2 0.798). Ants tie with random search (0.831 vs 0.827). |
| **fx8** | Fair race, no DP/DV | **SA 0.796** wins; ants 0.772 tie ACS/GA, beat PSO/DE/CMA-ES/random. |
| **fx8b** | Which parts of the colony matter? | Only p_hat. Pheromone adds nothing; box nudging hurts. V1 p_hat adopted. |

---

## 6. Did we beat MedSAM and MedSAM2?

| Hospital | Ours | MedSAM (nnU-Net box) | MedSAM2 (one box) | MedSAM2 (3-slice vote) |
|---|---|---|---|---|
| BIDMC | **0.606** | 0.316 | 0.394 | 0.530 |
| BMC | **0.826** | 0.583 | 0.780 | 0.786 |
| HK | **0.884** | 0.728 | 0.824 | 0.826 |
| All 12 | **0.772** | 0.542 | 0.666 | 0.714 |

- **MedSAM: yes, clearly.** +0.23, better on 12 of 12 scans, significant.
- **MedSAM2: only the simple version, and not firmly.**
  - +0.106 vs one-box MedSAM2, but not significant after the strict (Holm) correction.
  - About two thirds of that gain comes from **two scans** where MedSAM2 scored 0, because nnU-Net gave it a bad box. On the other 10 scans the gain is about +0.04.
  - The **strongest** MedSAM2 (3 prompts at once) was **not beaten**.
- **All of this is development data** (we designed the method on these 12 scans), so it is **not proven yet**.

**Safe wording:**
> "On 12 development scans from three unseen hospitals, our method beat MedSAM with automatic boxes (+0.23 Dice) and the standard one-prompt MedSAM2 (+0.11, mainly by being robust when nnU-Net fails). It did not beat a multi-prompt MedSAM2, and a test on fresh data is still needed."

---

## 7. Did our ant colony beat the other nature-inspired algorithms?

**Short answer: not in a fair test yet.**

**The starting point is the key.** Every search method needs a first answer to start from. Some of our methods started from **DV's answer** (already very good); others started from a weak or random answer.

**fx1: the ants "won", but they started ahead.**

| Method | Started from | Dice |
|---|---|---|
| Our hybrid colony | DV's answer | 0.782 |
| Per-slice MMAS (another ant colony) | DV's answer | 0.784 |
| CMA-ES | DV's answer | 0.766 |
| Simulated annealing | a weak answer | 0.720 |
| GA | a weak answer | 0.709 |
| PSO | random | 0.677 |
| Random search | random | 0.649 |

It is like a race where two runners start 90 metres ahead.

**fx4: same start for everyone, and everyone tied.**

| Method | Started from | Dice |
|---|---|---|
| GA, SA, per-slice MMAS | DV's answer | 0.786 |
| PSO | DV's answer | 0.785 |
| Our hybrid colony | DV's answer | 0.774 |
| CMA-ES | DV's answer | 0.762 |

Once the others got the same start, they caught up completely. So the fx1 "win" came from the head start.

**fx5: no DV for anyone, and everyone tied.** The colony (0.759), (1+1)-EA (0.758), greedy (0.757) and random search (0.757) were the same. The choice was too small.

- **Can say:** "Starting from a good answer matters a lot."
- **Cannot say yet:** "Ants are better than GA, SA, PSO or CMA-ES."
- **To find out:** the fair race in **fx8** (section 11).

---

## 8. DV alone: why it gets the same result as all the NIC algorithms

| Method | Dice | Tries | Time per scan |
|---|---|---|---|
| **DV alone** | **0.786** | **1** | **0.2 s** |
| GA, SA, PSO, per-slice MMAS | 0.785–0.786 | 600 | 6–23 s |
| Our hybrid colony | 0.774 | 600 | 5.5 s |
| DP alone (old score) | 0.730 | 1 | 0.2 s |

**DP vs DV:** the same kind of exact method with different scores. The +0.056 gain comes from the **new score**, not from a better search.

**Why the NIC algorithms ended with DV's answer:**
1. They **started** from DV's answer.
2. They tried changes and scored each one.
3. At the end, each returned **the best-scoring answer it ever saw**.

DV's answer was already at the top, so almost every change scored lower:

```
try 1:    DV's answer           score 0.84   <- best so far
try 2:    swap slice 7          score 0.81   worse, keep DV's
try 3:    move box on slice 3   score 0.83   worse, keep DV's
...
try 600:  another change        score 0.80   worse, keep DV's

result:   DV's answer
```

**When the colony did find a higher score,** the outline was actually **worse** (BIDMC Case09: 0.413 → 0.313), because the score is not perfect. This is called **over-optimisation**.

---

## 9. Did we really achieve anything?

**Yes.** Not the result we hoped for ("ants win"), but real results:

1. **Found and fixed the old score's flaw.** 0.730 → 0.785.
2. **A better confidence model.** p_hat tells good outlines from bad ones much better than MedSAM's own confidence (0.86 vs 0.75).
3. **Clearly beats MedSAM** at new hospitals (+0.23).
4. **More robust than simple MedSAM2** when nnU-Net fails.
5. **We know exactly what limits us:** p_hat. With the true p_hat we would reach 0.914.
6. **We showed over-optimisation clearly:** a stronger search can give a worse result.
7. **Honest work:** rules written before every run, and failures reported.

**Not achieved yet:** proof that the ant colony is better, a firm win over MedSAM2, and a test on unseen data.

---

## 10. Things found when checking the real outputs

1. **Beam search's 0.799 "best result" is one lucky scan.** On BIDMC Case09 it failed at its own job but happened to land on a better outline. On the other 11 scans it equals DV.
2. **In fx4, GA, SA, PSO and MMAS never moved** from DV's answer.
3. **The main gate used the weakest exact method** (exhaustive-extent DV, 0.772, below plain DV's 0.786), because of over-optimisation on Case09.
4. **BIDMC Case12's search area does contain the prostate** in the fix notebooks (a perfect pick gives 0.786). So BIDMC's loss comes from p_hat. A single MedSAM2 prompt even reached 0.863 there (fx5).
5. **fx6 mixes two changes:** heavy augmentation, and more training scans (30 instead of 24).
6. **Small mismatch:** FIXES_LOG F9 says "DV 0.786" for gate check 3; the notebook printed 0.792. Same verdict.

---

## 11. What we are doing right now: fx8, fx9 and fx8b

### Why we run them

The paper is a **nature-inspired computing paper**, so reviewers will ask two questions:
1. **"Does your system segment well?"** Mostly answered: it beats MedSAM and simple MedSAM2 on the development scans.
2. **"Is your nature-inspired method better than other nature-inspired methods?"** **Not answered yet.** fx8 and fx9 answer it.

### What each notebook does

| Notebook | What it does | Why it matters for the paper |
|---|---|---|
| **fx8** | **The fair race.** 8 algorithms (our ant colony, ACS, GA, DE, PSO, SA, CMA-ES, random search), all from the **same start**, same score, same number of tries, **no DP or DV**. Also tests the stronger nnU-Net from fx6, with a backup search area for scans where nnU-Net finds almost nothing. | The first fair test of "do ants beat the others?" |
| **fx9** | **A bigger MedSAM2 prompt search** (21 prompts, sets of 1–5). No exact method exists for this, so only search methods can do it. | The colony's best chance of a real win. Prompts matter a lot (Case12: 0.613 by choosing outlines vs 0.863 by choosing prompts). |
| **fx8b** | Removes one part of the colony at a time (pheromone, heuristic, limits, box moves). Compares the learned score with the perfect score. | Explains **why** the colony wins. Only needed if fx8 shows it wins. |

### How to run them on Kaggle

| Notebook | Machine | Inputs | Time |
|---|---|---|---|
| fx8 | GPU T4, Internet on | `v1-1-taskb1`, `nic-ph2-step1`, finished **fx6** notebook | about 7–9 h (estimate) |
| fx9 | GPU T4, Internet on | same three | about 3–5 h (estimate) |
| fx8b | GPU T4, Internet on | same three | about 6–8 h (estimate) |

- Times are **estimates**, not measured. fx8 and fx8b stop starting new work after 11 h; re-run with the previous output attached to continue.
- They have **only been tested on fake data**. Watch the first 10–15 minutes for errors. A check against the real inputs before uploading is a good idea.
- **Suggested order:** fx8 and fx9 first, fx8b only if needed.

### Removing DP/DV: what it means

Two different things:
- **Remove DV from inside the algorithms** (no DV start, no DV help): **yes**. That is what makes the race fair, and what fx8 does.
- **Remove DV from the paper:** **no**. Keep DV's result as a **reference row** ("the exact method for the simple version gets 0.786"), so reviewers see we are not hiding it.

Without DV's help, the NIC algorithms will probably score **below** 0.786. That is expected and fine, because the race is NIC vs NIC.

### What the results will mean

| Result | Paper story |
|---|---|
| Ants win fx8 or fx9 | "ACO is the best nature-inspired method for this problem." The strongest paper. |
| Everyone ties | "A fair benchmark: the score matters more than the search, and a stronger search can even hurt." Still publishable, a weaker claim. |
| Ants lose | An honest finding. Better to learn it now than from a reviewer. |

---

## 11b. Results of fx9 and fx8 (11 December)

### fx9: finished

| Method (12 scans) | Dice | BIDMC (the hard hospital) |
|---|---|---|
| best set it tried, judged with the true answer (a limit) | 0.862 | 0.905 |
| **ant colony (ours)** | **0.831** | 0.840 |
| random search | 0.827 | 0.830 |
| (1+1)-EA | 0.827 | 0.828 |
| simulated annealing | 0.814 | 0.789 |
| GA | 0.807 | 0.768 |
| MedSAM2 (fair, one prompt) | 0.798 | 0.786 |
| nnU-Net alone | 0.674 | 0.367 |

**In simple words:**
- **The rule failed.** Ants needed to beat random search by 0.01. They won by only 0.004, the same story as fx5.
- **Good news: BIDMC is fixed.** In fx5, BIDMC got 0.612; now it gets 0.840. This comes from the stronger nnU-Net (fx6) and the backup search area for scans where nnU-Net finds almost nothing.
- **We beat MedSAM2 by +0.033**, on 9 of 12 scans. This isn't firm proof yet (significant before the multiple-test correction, not after). Most of the gain comes from 2 scans.
- **The score is still the limit:** the search tried sets worth 0.862, but the score picked 0.831.

### fx8: finished (the fair race, no DP/DV)

It continued from the stuck run, and the memory fix worked (RAM stayed flat).

| Algorithm (12 scans) | Dice | Our colony vs it |
|---|---|---|
| perfect choice (with the true answer) | 0.919 | – |
| MedSAM2 (fair, one prompt) | 0.798 | – |
| **simulated annealing** | **0.796** | **colony loses** (−0.023, on 9 of 12 scans) |
| ACS (another ant colony) | 0.775 | tie |
| **our ant colony** | 0.772 | – |
| GA | 0.769 | tie |
| PSO | 0.734 | colony wins (12 of 12) |
| DE | 0.733 | colony wins (11 of 12) |
| CMA-ES | 0.721 | colony wins (12 of 12) |
| random search | 0.651 | colony wins (12 of 12) |

**In simple words:**
- **The rule failed.** Our colony had to beat all 7 others. It beat 4 (PSO, DE, CMA-ES, random search), tied with 2 (ACS, GA), and **lost to simulated annealing**.
- **Two groups:**
  - **Top group:** SA, the two ant colonies and GA. These pick one outline per slice directly.
  - **Bottom group:** PSO, DE, CMA-ES and random search. These turn the choice into numbers and lose. They are also 4–9× slower.
- **Ants are fastest at the start.** After 200 tries, the two colonies are best (ACS 0.782, ours 0.765, SA 0.720). By 600 tries SA catches up and passes them.
- **The second rule (N4) passed:** with the stronger nnU-Net, the perfect choice on BIDMC is 0.879 (it was 0.818). So the candidates are good now; choosing among them is the problem.
- **Choosing outlines doesn't beat MedSAM2 here.** The best (SA, 0.796) is level with MedSAM2 fair (0.798). The prompt search from fx9 is better (0.831), mostly because of one scan, BIDMC Case12 (0.38 here vs 0.83 in fx9).

### fx8b (Ahmed, F16): what parts of the colony matter?

| Remove this part | Dice | Matters? |
|---|---|---|
| nothing (full colony) | 0.772 | – |
| pheromone (the "memory" of ants) | 0.769 | **no** |
| MMAS limits | 0.769 | **no** |
| heuristic (p_hat guiding the ants) | 0.730 | **yes, a lot** |
| box nudging | **0.792** | removing it **helps** |

- What makes the colony work is **p_hat**, not the pheromone.
- **Box nudging hurts.** It makes the score look better, not the real result.
- **The perfect score test:** with the true answer as the score, every method gains about 0.05–0.12. **The score is the limit, not the search.**
- **The improved p_hat (V1) passed its test in 3D** (+0.014, on 9 of 12 scans), so it is used for the final test. It passed only narrowly.

### What this means for the paper

All the tests now agree (fx3, fx4, fx5, fx8, fx8b, fx9):
1. **The ant colony is not the best nature-inspired method.** It ties with ACS and GA, loses to SA, and beats PSO, DE, CMA-ES and random search.
2. **The score, not the search, sets the limit.** Perfect choice 0.919 vs best search 0.796.
3. **The best system** is the MedSAM2 prompt search with our label-free score (fx9: **0.831**, MedSAM2 alone 0.798).

**The honest paper story:**
> "A fair benchmark of nature-inspired algorithms for choosing foundation-model segmentations without labels. Methods that choose directly (SA, ACO, GA) beat methods that encode the choice as numbers (PSO, DE, CMA-ES). But the learned score, not the optimiser, is the bottleneck."

This is a real, publishable finding. The paper must **not** claim "ants are the best".

---

## 11c. fx11, fx12 and the final test (fx10)

### fx11 (Ahmed): the exact method vs the nature-inspired algorithms
- **For picking one outline per slice, DV (the exact method) is as good as or better than every algorithm.** No algorithm ever found a better score than DV. SA tied it; the ants were slightly below it.
- **DV also suffers least when the score makes mistakes.**
- So for picking outlines the ants have no real job. They can only help where no exact method exists: choosing **MedSAM2's prompts**.

### fx12: ants choose the prompts, DV picks the outlines
- **Ants + DV beat DV alone:** 0.830 vs 0.812, better on 9 of 12 scans. Most of the gain comes from one hard scan (BIDMC Case12).
- **The ants equal random search** (0.830 vs 0.829). This is the third time (fx5, fx9, fx12): on prompt choice, the search method doesn't matter.
- By the rule written before the run, **ants + DV is our final system**.

### The final test (fx10): checking everything on 64 new scans

**Why:** all our results come from the same 12 scans we used to build the method. That's like practising on 12 exam questions and then grading yourself on the same 12. So we test **once** on 64 scans the method has never seen.
- They are the 74 "held-out" scans minus 10 that an old version (v1.3) trained on.
- Two of the five hospitals (**I2CVB and UCL**) were never used in any fix experiment.

**The rules are written first** (FIXES_LOG, F18 amendment 2). Nothing is changed after seeing the results.

| # | Question | On the 12 scans |
|---|---|---|
| T1 (main) | Does ants + DV beat MedSAM2? | yes (+0.032) |
| T2 | Does ants + DV beat DV alone? | yes (+0.018) |
| T3 | Do the ants beat random search on prompts? | no |
| T4 | Do "choose directly" algorithms beat "numbers" algorithms? | yes |
| T5 | Is our ant colony better than each other algorithm at picking outlines? | no (SA wins) |
| T6 | Does any nature-inspired algorithm beat DV? | no |
| T7 | Is the score still the main limit? | yes |

**How to run on Kaggle:**

| Step | Notebook | Copies | Inputs | Time (estimate) |
|---|---|---|---|---|
| done | `fx10_0_test_proposer` | — | — | already ran; its output is reused |
| 1 | `fx10a_nic_test` (picking outlines: DV + 8 algorithms) | **2** (`SHARD = 0, 1`) | `v1-1-taskb1`, `nic-ph2-step1`, finished **fx10_0** | 1.5–3 h each |
| 1 | `fx10b_prompt_test` (the final system: ants + DV) | **3** (`SHARD = 0, 1, 2`) | the same three | 4–6 h each |
| 2 | `fx10_report` | 1 (CPU) | all 5 finished fx10a / fx10b copies | a few minutes |

- All GPU notebooks: **GPU T4, Internet on**.
- The only thing to change in each copy is `SHARD` in the first code cell.
- The 5 copies in step 1 can run at the same time.
- The shard notebooks **print no results on purpose**. The results are read once, in `fx10_report`.
- If a copy stops early, run it again with its own output attached. It continues where it stopped.

---

## 12. Should we fix p_hat?

**Yes eventually, but not first.**

- **For:** it is the biggest lever. 0.786 → 0.914 with a perfect p_hat, and it is the only way to pass the score gate.
- **Why not first:**
  1. The cheap fixes were tried in fx7 and did not work. The next try needs harder training data, more GPU time, and the result is uncertain.
  2. A better p_hat helps **every** algorithm equally, so it does not show whether ants are better.
  3. The paper can stand without it, if the score gate failure is reported honestly.

**Plan:** run fx8 and fx9 first; then one time-limited attempt at p_hat.

---

## 13. Can we publish at Springer?

**Short answer: yes, but the claim must match the evidence.**

- **Now:** possible only as a modest paper (Springer LNCS / CCIS conference proceedings, or a broad journal like *SN Computer Science*), clearly saying "development study".
- **After fx8/fx9 and a final test:** stronger journals such as *Soft Computing*, *Neural Computing and Applications*, *Evolutionary Intelligence* or *Memetic Computing*.

**The claim we can make today:**
> "Choosing among many foundation-model outlines with a label-free estimated-Dice score gives robust 3D segmentation at new hospitals, and a badly designed score makes stronger optimisers worse."

**Not yet:** "beats MedSAM2" as a firm result, or "the ant colony is better" (waiting for fx8/fx9).

**What reviewers would say today:**
1. "Only 12 scans, the same ones used to design the method." (dangerous)
2. "Your own score gate failed." (dangerous)
3. "What does the ant colony add?" (fx8/fx9 answer this)
4. "No 3D foundation-model baseline."

**How the paper would look:**

| Section | What it says | Evidence |
|---|---|---|
| Introduction | MedSAM needs boxes; boxes fail at new hospitals | fx2b |
| Problem | pick one outline per slice | – |
| Method | the estimated-Dice score and the ant colony | fx1, fx4 |
| Result 1 | beats the old score, MedSAM and MedSAM2 | fx1, fx4 |
| Result 2 | fair race of nature-inspired algorithms | **fx8, fx9** |
| Result 3 | over-optimisation: a stronger search can be worse | fx4 |
| Result 4 | what limits us: p_hat | fx4, fx7 |
| Final test | run once on unseen scans | **not done yet** |

---

## 14. What is still missing

1. **A fresh test set, run once (most important).**
   - Like an exam: practising on the same 12 questions doesn't prove you can answer new ones.
   - Freeze the method, write the rules first, run once, and report whatever comes out.
   - **Faster option:** the 74 held-out scans were never read by any fix notebook. Remove the 10 an earlier version trained on, leaving **64**. They are not perfectly clean, so call it a "secondary test" and say why.
2. **A better p_hat** (section 12).
3. **A 3D foundation-model baseline** (SAM-Med3D or SegVol). These models work on the whole 3D scan at once. Reviewers will ask, "why not just use a 3D model?"

---

## 15. Next steps, in order

1. ~~Run fx8, fx8b and fx9~~ (all done, section 11b).
2. **Decide the paper's story** (section 11b): "fair NIC benchmark; the score matters more than the search; best system = prompt search".
3. **Run the final test fx10** (section 11c).
4. ~~A better p_hat~~ (done: V1 passed in fx8b; used in fx10).
5. **Add the 3D baseline** (if time allows).
6. **Write the paper** with fx10 as the main results.

---

## Glossary

| Term | Meaning |
|---|---|
| Slice | one 2D image of the 3D scan |
| Dice | overlap between our shape and the true shape, 0 to 1 |
| MedSAM | model that outlines an organ on one slice, given a box |
| MedSAM2 | model that carries an outline from one slice to the others |
| nnU-Net | model trained at RUNMC that guesses where the prostate is (gives the boxes) |
| Prompt | the hint given to MedSAM2: a slice and a box |
| Score | label-free guess of how good an answer is |
| p_hat | guessed share of an outline that is really prostate |
| G_hat | guessed total size of the prostate |
| DV | exact search method for the new score, like a GPS |
| DP | exact search method for the old score |
| Ant colony | nature-inspired search: ants and pheromone |
| GA, PSO, SA, DE, ACS, CMA-ES | other nature-inspired search methods |
| Beam search | keeps the best 600 partial answers, slice by slice |
| Head start | starting a search from DV's answer instead of from scratch |
| Fair race | every method has the same start, score and number of tries |
| Reference row | a result shown for comparison, not part of the race |
| Score gate | check that the score rates the perfect answer above the old method's answer on at least 8 of 12 scans |
| Over-optimisation | a stronger search finds a higher score but a worse real result |
| Development scans | the 12 scans from new hospitals used to build and check the method |
| Fresh test set | new scans, used once at the very end |
| Holm correction | a stricter significance test used when many comparisons are made |
