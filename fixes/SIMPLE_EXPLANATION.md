# PheroSAM-3D: the fixes and the road to a Springer paper, in simple words

*10 December 2026. Sources: the `fixes` branch only (`fixes/FIXES_LOG.md` F1–F10, `fixes/HANDOFF.md`, `fixes/NIC_REPORT.md`, the run notebooks and outputs in `new_paper/`). Every number comes from those files. All results are on the 12 development scans.*

---

## 1. The project in one page

**The task.** An MRI scan is a stack of about 30 images, called **slices**, like slices of bread. On every slice we want the **outline of the prostate**. Stacked together, the outlines make a 3D shape.

**How we measure.** **Dice** is a number from 0 to 1 that says how much our shape overlaps the true one. 1 is perfect; 0.9 is very good.

**The tools.** We train none of the big models:
- **MedSAM** draws a very good outline on one slice, but only if you give it a **box** around the organ.
- **nnU-Net** is trained at one hospital (RUNMC). It guesses where the prostate is, and that guess gives the boxes.
- **MedSAM2** is a newer model. You give it a box on one slice and it carries the outline to the other slices by itself.

**The problem.** At new hospitals nnU-Net guesses badly: 0.92 Dice at RUNMC, 0.60 at the new hospitals (fx2b). Bad box, bad outline.

**The data used in the fixes.**
- Training: 30 RUNMC scans.
- Development: 12 scans from three new hospitals (BMC, BIDMC, HK). Every fixes result comes from these 12.

---

## 2. Our idea: try many boxes, then choose

On every slice we try **many boxes** (from nnU-Net, bigger ones, shifted ones, MedSAM2's), so MedSAM gives about **11–15 candidate outlines per slice**. We also add the option **"no prostate on this slice"**.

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

**Good news:** the right outline is almost always among the options. A perfect pick would reach **0.915 Dice** (fx4, "candidate-set limit"). So the hard part is **choosing**, not making candidates.

---

## 3. The score: how we choose without knowing the answer

At test time we don't have the true outline, so we need a **score** that guesses how good an answer is.

**The old score** rewarded confident outlines, smooth shapes and agreement with nnU-Net. Its flaw: adding a **fake slice** past the end of the prostate made the score go **up**. So the better the search, the more fake slices it added and the worse the result.

**The new score (the fixes)** estimates the Dice directly:

```
                  2 x sum( p_hat x area of chosen outline )
estimated Dice = -------------------------------------------
                  (total area chosen)  +  G_hat
```

- **p_hat**: "what share of this outline is really prostate?" (0 to 1). A small model predicts it from label-free clues: MedSAM's confidence, agreement with MedSAM2, MedSAM2's "is the organ on this slice?" signal, position.
- **G_hat**: "how big is this prostate in total?", also predicted.
- A small smoothness bonus is added (weight 0.1).

**A tiny example**, with G_hat = 300 pixels:

| Chosen outlines | Top | Bottom | Score |
|---|---|---|---|
| 3 good slices (areas 100, 120, 100; p_hat 0.9, 0.9, 0.8) | 2 x (90+108+80) = 556 | 320 + 300 = 620 | **0.897** |
| + 1 fake slice (area 80, p_hat 0.1) | 556 + 16 = 572 | 620 + 80 = 700 | **0.817** (down) |

The fake slice makes the score go **down**, so the search rejects it. That is the fix for the old score's flaw.

---

## 4. The search: how we find the best choice

Once we have a score, a **search method** finds the answer with the highest score.

- **DV (dynamic programming):** checks all possibilities cleverly, like a GPS finding the best route. Exact and fast (0.2 seconds).
- **The ant colony (our nature-inspired method):** virtual ants walk from slice to slice, picking options. Good choices get more "pheromone" and attract more ants.
- **Others tried:** GA, PSO, simulated annealing, random search, CMA-ES, beam search.

**Beam search, simply:** build the answer slice by slice and keep only the 600 best partial answers at each step. At the end, rate the 600 finished answers with the real score and return the best.

**Why the colony can only tie here.** "One choice per slice, with neighbour terms" is a problem that DV solves **exactly**. A search method cannot beat an exact answer; it can only match it, or "win" by luck when the score is wrong.

---

## 5. The six fix experiments

| Fix | Question | Answer in plain words |
|---|---|---|
| **fx1** | Does the new score help? Does the colony beat exact search? | The new score lifts exact search from 0.730 to **0.785**. The colony gets 0.782: a tie. The score gate failed (6 of 12 scans). |
| **fx2** | Was nnU-Net under-trained? | No. It had stopped improving by epoch 100. Its failure at new hospitals comes from the hospitals being different. |
| **fx3** | With the *true* p_hat (labels), does the colony beat exact search? | 0.892 vs 0.891: a tie. With a correct score, the candidates reach 0.89. **The score is the bottleneck, not the search.** |
| **fx4** | The improved main experiment (more candidates, fair starts, more baselines, a diagnostic) | All gates failed. **Key result:** with the true p_hat, Dice jumps from 0.786 to **0.914**. The wrong part is p_hat, not the volume guess and not the search. |
| **fx5** | Can ants choose better MedSAM2 prompts? | Prompt search beats one-box MedSAM2 (0.759 vs 0.666). But ants, random search, greedy and (1+1)-EA all tie (0.757–0.759), because the space is tiny (at most 130 prompt sets). |
| **fx2b** | How much does nnU-Net drop at new hospitals? | From 0.916 (RUNMC) to 0.595 (new hospitals). |
| **fx6** | Does a stronger nnU-Net help? | With heavy augmentation: 0.674 vs 0.595. Its rule passed. BIDMC is still not fixed. |

**The three lessons:**
1. The new score works: 0.79 vs 0.73 for the old score.
2. The weak part is **p_hat**. With the true p_hat we would reach 0.914.
3. The ant colony **ties** the exact method. It never clearly wins.

---

## 6. Did we beat MedSAM and MedSAM2?

### At each new hospital (fx4)

| Hospital | Ours (new score) | MedSAM (nnU-Net box) | MedSAM2 (one box) | MedSAM2 (3-slice vote) |
|---|---|---|---|---|
| BIDMC | **0.606** | 0.316 | 0.394 | 0.530 |
| BMC | **0.826** | 0.583 | 0.780 | 0.786 |
| HK | **0.884** | 0.728 | 0.824 | 0.826 |
| All 12 | **0.772** | 0.542 | 0.666 | 0.714 |

### The honest answer

- **MedSAM: yes, clearly.** +0.23 Dice, better on 12 of 12 scans, significant even after the strict (Holm) correction.
- **MedSAM2: only the simple version, and not firmly.**
  - vs one-box MedSAM2: +0.106. The confidence range is above 0, but it is **not significant** after Holm correction.
  - About **two thirds** of that gain comes from **two BIDMC scans** where MedSAM2 scored 0, because its box came from nnU-Net, which failed there. On the other 10 scans the gain is about +0.04.
  - The **strongest** MedSAM2 (3 prompts at once, fx5) was **not beaten** (+0.047, confidence range includes 0).
- **All of this is development data.** We designed the method by looking at these 12 scans, and the score gate failed. By our own rules, the results are **exploratory**.

### Safe wording for now

> "On 12 development scans from three unseen hospitals, our method beat MedSAM with automatic boxes (+0.23 Dice) and the standard one-prompt MedSAM2 (+0.11, mainly through robustness when the proposer fails). It did not beat a multi-prompt MedSAM2, and a confirmation on fresh test data is still needed."

---

## 7. Did our ant colony beat the other nature-inspired algorithms?

### Short answer

**Not in a fair test yet.** It looked like a win in fx1, but only because the ants had a better starting point.

### The starting point is the key

Every search method needs a **first answer** to start from. In our notebooks, some methods started from **DV's answer** (already very good), and others started from a weak or random answer.

### fx1: the ants "won", but they started ahead

| Method | Started from | Dice |
|---|---|---|
| Our hybrid colony | DV's answer | 0.782 |
| Per-slice MMAS (another ant colony) | DV's answer | 0.784 |
| CMA-ES | DV's answer | 0.766 |
| Simulated annealing | a weak answer | 0.720 |
| GA | a weak answer | 0.709 |
| PSO | random | 0.677 |
| Random search | random | 0.649 |

The two ant colonies tied with each other and beat SA, GA, PSO and random search on all 12 scans. But they started from DV's answer and the others did not. It is like a race where two runners start 90 metres ahead.

### fx4: same starting point for everyone, and everyone tied

| Method | Started from | Dice |
|---|---|---|
| GA, SA, per-slice MMAS | DV's answer | 0.786 |
| PSO | DV's answer | 0.785 |
| Our hybrid colony | DV's answer | 0.774 |
| CMA-ES | DV's answer | 0.762 |

Once GA, SA and PSO got the same start, they caught up completely. Our hybrid colony was even slightly lower. So the fx1 "win" came from the head start, not from the ants searching better.

### fx5: no DV for anyone, and everyone tied again

In the MedSAM2 prompt search, nobody used DV. The colony (0.759), (1+1)-EA (0.758), greedy (0.757) and random search (0.757) all tied. The search space was too small for any method to stand out.

### What we can and cannot say

- **Can say:** "Starting from a good answer matters a lot. Without it, GA, SA, PSO and random search add 8–9 fake slices."
- **Cannot say yet:** "Ants are better than GA, SA, PSO or CMA-ES."
- **To find out:** a fair race, where every method starts from the same place with no DV, with the same score and the same number of tries. This is experiment **N1** in `NIC_REPORT.md`.

---

## 8. DV alone: why it gets the same result as all the NIC algorithms

### The numbers (fx4)

| Method | Dice | Tries | Time per scan |
|---|---|---|---|
| **DV alone** | **0.786** | **1** | **0.2 seconds** |
| GA, SA, PSO, per-slice MMAS | 0.785–0.786 | 600 | 6–23 seconds |
| Our hybrid colony | 0.774 | 600 | 5.5 seconds |
| DP alone (old score) | 0.730 | 1 | 0.2 seconds |

DV alone, with one try, did as well as every nature-inspired algorithm with 600 tries.

### DP and DV: what is the difference?

Both are the same kind of exact method. The only difference is the **score** they use:
- **DP** uses the **old score** → 0.730
- **DV** uses the **new score** → 0.786

So the +0.056 gain comes from the new score, not from a better search.

### How DV finds the best answer

DV works like a **GPS finding the best route**:
1. It goes slice by slice.
2. For each option on a slice, it remembers only the **best way to get there** from the slices before.
3. At the last slice, it traces back the best route.

This always finds the best answer, because the score is made of small pieces (one per slice, plus one per pair of neighbouring slices).

### Why the NIC algorithms end with the same answer

1. They **start** from DV's answer.
2. They try changes (swap an outline, move a box) and score each one.
3. At the end, each returns **the best-scoring answer it ever saw**.

DV's answer is already at the top, so almost every change scores lower. When they stop, the best answer they ever saw is still DV's:

```
try 1:    DV's answer           score 0.84   <- best so far
try 2:    swap slice 7          score 0.81   worse, keep DV's
try 3:    move box on slice 3   score 0.83   worse, keep DV's
...
try 600:  another change        score 0.80   worse, keep DV's

result:   DV's answer
```

### And when an algorithm did find a higher score?

Sometimes our hybrid colony found an answer with a **higher score** than DV's. But because the score is not perfect, the outline was actually **worse** (BIDMC Case09: Dice fell from 0.413 to 0.313). Beating DV's score only showed where the score makes mistakes.

### In one sentence

DV already lands on the best score, so algorithms that start there have nowhere better to go, and that is why every NIC method tied with it.

---

## 9. Things found when checking the real outputs

These come from re-reading the notebooks' printed results and saved files.

1. **Beam search's 0.799 "best result" is one lucky scan.** On BIDMC Case09 beam search failed at its own job (score 0.065 vs DV's 0.339), but its answer happened to overlap the prostate better (Dice 0.571 vs 0.413). That one scan is its whole lead. On the other 11 scans it gives the same answer as DV.
2. **"Fair starts worked" means the methods never moved.** In fx4, GA, SA, PSO and the per-slice colony start from the DV answer and return that same answer on 10–12 of 12 scans. That is also why "equal tuning" gave the same score (0.9900) for every setting.
3. **The main gate used the weakest exact method.** Exhaustive-extent DV (0.772) is below plain DV (0.786), almost entirely because of Case09: it found a higher score but a lower Dice (0.265). That is the score being wrong again, and it is why the gate against old DP failed.
4. **"BIDMC Case12's window has none of the prostate" is not true for the fix pipeline.** In the fix notebooks the search area does include the prostate: a perfect pick gives 0.786 on Case12 and 0.855 on Case09. So BIDMC's loss comes from p_hat, not from the search area. In fx5, a single prompt even reached **0.863** on Case12.
5. **fx6 has two things mixed together.** It was trained on all 30 RUNMC scans, while each earlier nnU-Net model saw 24. Part of the +0.079 may come from more data, not from the augmentation. Also, as a single model it would give fewer candidate boxes than the earlier five models.
6. **Small mismatch:** FIXES_LOG F9 says gate check 3 was "DV 0.786"; the notebook printed 0.792. The verdict is the same.

---

## 10. Can we publish at Springer?

### Short answer

**Yes, but only in a smaller venue and with an honest framing.** A good Springer journal would very likely say "major revision" or "reject" because of the 12 scans and the missing test.

### The claim the results support

> "Choosing among many foundation-model outlines with a label-free estimated-Dice score gives robust 3D segmentation at new hospitals, and a badly designed score makes stronger optimisers worse (over-optimisation)."

**Supported:** the new score beats the old one, beats MedSAM, and beats one-box MedSAM2 (not significant); over-optimisation is real; p_hat is the bottleneck.

**Not supported:** "beats MedSAM2" as a firm result; "the ant colony is better".

### How the paper would look

| Section | What it says | Evidence |
|---|---|---|
| Introduction | MedSAM needs boxes; boxes fail at new hospitals | fx2b |
| Problem | pick one outline per slice (the grid) | – |
| Method | the estimated-Dice score; DV and the ant colony as searchers | fx1, fx4 |
| Result 1 | the new score beats the old score, MedSAM and MedSAM2 | fx1, fx4 |
| Result 2 | over-optimisation: a stronger search can be worse | fx4 |
| Result 3 | fair comparison of all search methods | fx1, fx4, fx5 |
| Result 4 | what limits us: p_hat (0.786 -> 0.914) | fx4 |
| Final test | everything run once on unseen data | **not done yet** |

### What reviewers would say

1. "Only 12 scans, the same ones used to design the method."
2. "Your own score gate failed."
3. "The ant colony never beats the exact method. What is the nature-inspired contribution?"
4. "No 3D foundation-model baseline."

Points 1 and 2 are the dangerous ones.

### Do not hide DP

Do not remove DP/DV from the paper to make the colony look better. Reviewers in this field know that this problem has an exact solution. Keep DV as "the exact solver of the simple version" and say clearly what the colony is for.

### Possible venues

- **Now:** a conference or workshop paper (Springer LNCS / CCIS proceedings), or a broad journal such as *SN Computer Science*.
- **After a real test:** *Soft Computing*, *Neural Computing and Applications*, *Evolutionary Intelligence*, *Memetic Computing*.

---

## 11. What is missing

### 11.1 A fresh test set, run once (most important)

**What:** scans nobody has used before: not us, and not MedSAM's or MedSAM2's training. Freeze the method, then run it **once** and report whatever comes out.

**Why:** like an exam. Practising on the same 12 questions again and again doesn't show you can answer new ones. We changed the method after looking at these 12 scans many times.

**Steps:**
1. Choose the data (the fixes log suggests a PI-CAI subset with gland outlines, or QIN-Prostate-Repeatability). Check that good gland labels exist.
2. Check it is not in MedSAM's training list (MedSAM2's list is not fully public; say so).
3. Freeze the method and write the rules in FIXES_LOG **before** opening the data.
4. Run once. No changes afterwards.

**A faster option:** the fixes rules say the **74 held-out scans were never read by any fix notebook**. Remove the 10 that an earlier version trained on, leaving **64**. They are not perfectly clean (the team saw the old method's results on them, and MedSAM trained on the same public sources), so they would be a **secondary test, disclosed honestly**. Still, 64 scans run once is much stronger than 12 development scans.

### 11.2 A better p_hat (the biggest gain)

**What:** p_hat guesses how much of each outline is really prostate.

**Why:** with the true p_hat, Dice goes from 0.786 to **0.914**. About 0.13 Dice is lost only because p_hat guesses wrong. A better search cannot fix that.

**How p_hat goes wrong:** the score adds a slice only if its p_hat is high enough (about 0.4).
- p_hat too high on a fake slice -> the fake slice is added.
- p_hat too low on a real end slice -> the real slice is dropped.

**The score gate:** the score must rate the perfect answer above the old method's answer on at least 8 of 12 scans. We got 6 (fx1) and 5 (fx4).

**Ideas to try:**
- Harder training examples: the "damaged" RUNMC copies were too easy (every setting scored the same).
- Train it to **rank** outlines within a slice, not just to predict a number.
- Calibrate within each scan, so a hospital with lower confidence overall is not punished.
- More clues from MedSAM2.

**Careful:** don't tune p_hat by looking at the 12 development scans again. Choose on RUNMC, or leave one hospital out.

### 11.3 A 3D foundation-model baseline

**What:** models such as **SAM-Med3D** or **SegVol** work on the whole 3D scan at once, instead of one slice at a time like MedSAM.

**Why:** reviewers will ask, "Why stitch 2D outlines when a 3D model exists?" If we beat it, the paper is stronger. Either way, it must be compared.

**How:** give it the same automatic prompt from nnU-Net that MedSAM2 gets, check its training data, and run it on the same scans.

### Order and effort (estimates, not measured)

| Step | Why this order | Effort |
|---|---|---|
| 1. Better p_hat | everything depends on the score | days to a few weeks |
| 2. 3D baseline | must exist before the final test | a few days |
| 3. Choose and check the test set | can run in parallel | a few days |
| 4. Freeze, write the rules, run once | always last | one run |

---

## 12. Recommended next steps

1. **Decide the framing:** the paper is about the **score** and **over-optimisation**, with a fair comparison of search methods. The ant colony is one of the methods, not the winner.
2. **If time is short:** freeze fx4's method, write the rules in FIXES_LOG, and run it once on the 64 untouched held-out scans. Then submit with the honest framing.
3. **If there is more time:** improve p_hat first, add the 3D baseline, then do the one-shot test on a truly fresh dataset.
4. **Optional, for the ant colony:** give it a problem with no exact solution, such as a **much larger MedSAM2 prompt space**. Prompts clearly matter (BIDMC Case12: 0.613 by selection vs 0.863 by prompt search), but fx5's space was too small for the ants to show an advantage.

---

## Glossary

| Term | Meaning |
|---|---|
| Slice | one 2D image of the 3D scan |
| Dice | overlap between our shape and the true shape, 0 to 1 |
| MedSAM | model that outlines an organ on one slice, given a box |
| MedSAM2 | model that carries an outline from one slice to the others |
| nnU-Net | model trained at RUNMC that guesses where the prostate is (gives the boxes) |
| Candidate | one possible outline on a slice |
| Score | label-free guess of how good an answer is |
| p_hat | predicted share of an outline that is really prostate |
| G_hat | predicted total size of the prostate |
| DV | exact search method (dynamic programming), like a GPS |
| EE-DV | DV tried for every possible start and end slice of the gland |
| Ant colony | nature-inspired search: ants and pheromone |
| Beam search | keeps the best 600 partial answers slice by slice |
| Score gate | check that the score rates the perfect answer above the old method's answer on at least 8 of 12 scans |
| Exploratory | results we cannot claim as proven, because a gate failed or the data was used for design |
| Over-optimisation | a stronger search finds a higher score but a worse real result, because the score is wrong |
| Development scans | the 12 scans from new hospitals used to build and check the method |
| Fresh test set | new scans, used once at the very end |
| Holm correction | a stricter significance test used when many comparisons are made |
