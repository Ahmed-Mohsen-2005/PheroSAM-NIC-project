# PheroSAM-3D — audit: what was done, against the proposal and the work plans (4 December 2026)

*Checks every part of the proposal (`NIC proposal.pdf`) and of the work plans (`WORK_PLAN.md`, `WORK_PLAN_V1.1_SHORT.md`): what we did, the results, the findings, and whether it was done correctly. Sources: `PROJECT_STATUS_AND_PLAN.md` (Phase 2), `V11_LOG.md` (entries 1–32), the result notebooks.*

Legend: ✅ done as planned · ◐ done partly / with a documented change · ❌ not done · ⚠ a problem to know about

---

## 1. The proposal, part by part

### 1.1 The five contributions

| # | Contribution (proposal) | Status | What we did and found |
| --- | --- | --- | --- |
| 1 | Hybrid search: choose a box, then nudge it (ACO_R) | ✅ | Phase 2: nudging helps significantly (+0.003 Dice, 74 held-out scans) and beats every proposer box on 19% of slices. Change (documented): one ACO_R archive per (slice, box), refinement after 10 rounds, because the literal version scored below plain MMAS |
| 2 | DP-seeded colony; answer "why not DP?" | ✅ | Phase 2: the DP seed helps (+0.005); ours beats DP (+0.007, significant). In v1.1 the colony has not run yet (C6) |
| 3 | Competing colonies for touching organs | ◐ | AMOS Step 2 (easy organs): no difference, because the organs never touch. B2: touching organs really conflict (pancreas–duodenum 17.5% overlap) → the experiment is justified, but **not yet run**. Moved to the journal version |
| 4 | Doctor corrections that spread | ✅ | Phase 2 Steps 6–7: fixes help (0.751 → 0.796 after 5), but ours and DP gain the same, so there is no colony-specific advantage. Pheromone flags beat random (0.29 vs 0.16) but not "lowest confidence" (0.34) |
| 5 | Plug-in layer for MedSAM2 (the colony chooses MedSAM2's keyframes) | ◐ | Not in the proposal's form. C6 adds MedSAM2's outlines as candidates the colony can choose, slice by slice: a simpler form of the same idea, motivated by the finding that our method and MedSAM2 fail on different scans. Keyframe selection itself is not done |

### 1.2 The pipeline steps

| Step (proposal §8) | Status | Note |
| --- | --- | --- |
| 1. Fingerprint of the scan | ❌ | Only needed for the pheromone memory (cut) |
| 2. Candidate boxes from a 2D nnU-Net (thresholds, margins, "no object") | ✅ | Phase 2 used a small U-Net (the plan's fallback); v1.1 uses **nnU-Net v2, 5 folds** (B1) and wider candidates (C2) |
| 3. MedSAM once per slice, decoder per box, cached | ✅ | As described (embeddings cached; a mask bank stores every decoded box) |
| 4. Slice graph with IoU edges | ✅ | As described |
| 5. Colony (MMAS, τ/η/κ rule, best-ant deposit, limits) | ✅ | As described. Change: η = MedSAM **stability**, not predicted IoU (Phase 2 measured that stability tracks quality much better: 0.57–0.72 vs 0.33–0.37), documented |
| Fitness F = Conf + Smooth + Shape + Agree − Pen | ◐ | Shape uses **simple priors** (volume, length, area profile) instead of a shape autoencoder (plan's fallback); its weight was tuned to 0 (no effect). v1.1 added a **learned** confidence (C1), not chosen by the rule (see §2) |
| 5a. DP seed | ✅ | |
| 5b. ACO_R refinement | ✅ | With the documented change above |
| 5c. Competing colonies, repulsive pheromone | ❌ | Not yet run (see contribution 3) |
| Pheromone memory across hospitals | ❌ | Cut, future work (`WORK_PLAN.md` "Cut from the plan") |
| 6. Uncertainty flags (entropy) | ✅ | Phase 2 Step 6 |
| 7. Doctor corrections (1, 2, 3, 5, 10) | ✅ | Phase 2 Steps 6–7 |
| 8. MedSAM2 plug-in mode | ◐ | See contribution 5 |

### 1.3 Research questions

| RQ (proposal) | Status |
| --- | --- |
| 1. Better and more consistent than the baselines at the same budget; beats the best proposer box? | ◐ Phase 2: yes on prostate, small margins. v1.1: C6 (development) then E1 (held-out) |
| 2. When is DP insufficient; how much does the DP seed help? | ◐ Phase 2: the DP seed helps; ours beats DP by a small margin. The global-term sweep showed little effect |
| 3. Competing colonies reduce overlap? | ❌ Only shown that the problem exists (B2) |
| 4. Corrections needed for a target Dice | ✅ Phase 2 |
| 5. Does the label-free score correlate with Dice; are flags useful? | ◐ Phase 2 + C1: a learned score ranks outlines better (Spearman 0.81 vs 0.67) but does not give a better 3D result at new hospitals |
| 6. Can the colony improve MedSAM2 by choosing its keyframes? | ⚠ In `WORK_PLAN.md` RQ6 was rewritten as "where is the limit of label-free search?". That silently dropped the proposal's question (noted on 3 Dec). It must either be answered (C6 is a first step) or be stated openly as not done |

### 1.4 Datasets

| Proposal | Status |
| --- | --- |
| Multi-site prostate MRI (main) | ✅ RUNMC for training; 5 other hospitals for testing; 12 development + 74 held-out scans, fixed since week 7 |
| AMOS (multi-organ CT/MRI) | ◐ Step 1 (prepared), Step 2 (easy organs), B2 (touching organs, with WORD) |
| M&Ms (cardiac), MSD Liver | ❌ Cut, future work |
| **Added (not in the proposal):** WORD (abdominal CT), Prostate158 | Added on 1 Dec after the leakage check: clean test sets MedSAM never trained on |

### 1.5 Evaluation metrics

| Metric (proposal §9) | Status |
| --- | --- |
| 3D Dice | ✅ everywhere |
| HD95 | ◐ Phase 2 only; **not computed in the v1.1 notebooks yet** → must be added in E1 |
| Slice Area Consistency Error / jumps | ◐ Phase 2 only (jumps) → add in E1 |
| Candidate recall, gain over oracle selection | ◐ "perfect choice" reported (C2, C6); candidate recall as defined (share of slices with a good box) not reported → add in E1 |
| Overlap between organs, broken rules | ◐ B2 (true boxes only) |
| Dice after 1, 2, 3, 5, 10 corrections | ✅ Phase 2 |
| ACO vs DP as the global-term weight grows | ✅ Phase 2 (DP-gap sweep) |
| Spearman of F with true Dice | ✅ Phase 2, C1 |
| Flags catching bad slices | ✅ Phase 2 |
| Cost: seconds, decoder calls, RAM/VRAM | ◐ seconds and decoder calls yes; RAM/VRAM not logged |
| Wilcoxon + Holm, ≥ 3 seeds | ✅ Phase 2, C6 |

## 2. The work plan (`WORK_PLAN.md`), task by task

| Task | Status | What we did | Results and findings | Done correctly? |
| --- | --- | --- | --- | --- |
| **A1** Leakage check | ✅ | Read MedSAM's and MedSAM2's training lists | All our prostate and AMOS sources are in MedSAM's training pool. MedSAM2's list is not public. Decision: add clean test sets (Prostate158, WORD) | ✅ Yes; caveat sentences drafted for the paper |
| **A2** Literature | ◐ | First pass (`LITERATURE.md`) | No earlier ant/swarm prompt search for SAM/MedSAM found | ◐ Google Scholar / Scopus check still to do |
| **A3** Tag v1.0 | ❌ | — | — | To do (needs your OK) |
| **A4** Deadlines | ✅ | — | Course deadline about 12 Dec; conference + journal later | ✅ |
| **B1** nnU-Net, 5 folds | ✅ | 4 Kaggle runs (one wasted) | 0.916 at RUNMC (out-of-fold), **0.600** on the development scans (old U-Net 0.657); fails on 2 BIDMC scans; reproducible (0.917 vs 0.919) | ✅ Yes. ⚠ Run 2 restarted from zero (input not attached); fixed with a safety stop |
| **B2** Touching organs | ✅ | MedSAM with true boxes on WORD + AMOS | Pancreas–duodenum overlap 17.5%; pancreas 0.86, stomach 0.95, duodenum 0.64 → GO | ✅ Yes. Needed two fixes before it ran (AMOS file search, encrypted WORD zip) |
| **B3** MedSAM2 | ✅ | True box and fair (nnU-Net box) on the 12 development scans | True box 0.836; **fair 0.666**; fails where nnU-Net misses; overshoots the gland ends (7–8 extra slices) | ✅ Yes; ⚠ training list not public |
| **Gate 1** | ✅ | Rules fixed in advance | Plenty of room (gap 0.287); competing colonies justified; MedSAM2 not clearly better → method-paper path | ✅ Yes (`GATE1_DECISION.md`) |
| **B4** Prostate158 | ❌ | — | — | To do before E1 |
| **C1** Learned score | ◐ | v1 and v2 (scan-relative features, weakened-map training) | At RUNMC a big gain (DP 0.761 → 0.89–0.90). At new hospitals outline ranking is better (Spearman 0.81 vs 0.67) but the 3D result is not (0.671 vs 0.683). **Choice rule kept the old score** | ✅ Implemented correctly and tested. ⚠ The "perfect wins" check is invalid for scores without a global term (my mistake; to be replaced) |
| **C2** Wider candidates | ◐ | Ensemble + fold boxes, threshold 0.1, enlarged, location boxes, wider window | Window covers the whole gland on all development scans. Best possible choice 0.771 (BIDMC 0.57 → 0.67). Location boxes hurt the old score | ✅ Yes. MedSAM's 3 masks per box and larger nudges dropped (documented) |
| **C3** Fusion | ❌ | — | — | Cut (short plan) |
| **C4** 3D clean-up | ❌ | — | — | Short plan kept only "largest 3D blob"; **not yet added** → decide for E1 |
| **C5** Optuna tuning | ❌ | — | — | Cut (short plan); Phase 2 settings kept, weights chosen on RUNMC |
| **C6** Development comparison | ◐ | Notebook built 4 Dec, not run | — | Tested on synthetic data; to run |
| **Gate 2** | — | Rule fixed in advance | — | After C6 |
| **D1, D2** AMOS touching organs, CT→MRI | ❌ | — | — | Journal version (long plan) |
| **E1** Final prostate test | ❌ | — | — | After Gate 2 and B4 |
| **E2** Final AMOS test | ❌ | — | — | Journal version |
| **F1–F5** Writing and delivery | ❌ | — | — | Paper not started yet |

## 3. Problems found, and what was done about them

| Problem | Effect | Status |
| --- | --- | --- |
| B1 run 2 started from zero (earlier output not attached) | Half a day lost | Fixed: the notebook now stops at once if no earlier output is attached |
| B2 first run failed (AMOS file search dropped a fallback; WORD zip encrypted) | One extra run | Fixed and checked on real files; rule saved: reuse proven loaders, verify data assumptions on real evidence |
| C1 + C2 first run used the CPU | None (results identical) | Instructions now say to check the GPU |
| Location boxes fool the old score (identical boxes look "smooth" on empty slices) | Old score 0.552 with them vs 0.683 without | Handled: compared with and without; C6 does not use them |
| "Perfect wins" check invalid for the learned scores | That check's result for v1/v2 means nothing | Recorded (entry 30); to be replaced by the rank of the perfect choice among perturbed paths |
| RQ6 rewritten in the work plan without saying so | The proposal's MedSAM2 question was silently dropped | Recorded; C6 starts to answer it; the paper must say clearly what is and is not done |
| Many configurations compared on only 12 development scans | Risk of choosing by luck | Choice rules written before each run; the final test (E1, held-out) protects the reported numbers |
| MedSAM saw our source datasets; MedSAM2's list unknown | Possible optimistic absolute scores | Stated as a caveat; clean test sets (Prostate158, WORD) added |

## 4. What is still needed to match the plans

**By 12 December (short plan, course + conference version):**
1. **C6** run → **Gate 2**.
2. **B4** Prostate158 preparation.
3. **E1** final test, once, on the 74 held-out scans + Prostate158, with HD95, jumps and candidate recall added (§1.5), and the largest-3D-blob clean-up applied to every method (C4) if kept.
4. **Paper** (F1–F3), stating clearly what is not done: competing colonies on real proposer boxes, keyframe plug-in mode, pheromone memory, other datasets.
5. **A3** (tag v1.0) and the A2 Scholar check.

**Journal version (long plan):** D1, D2, E2 (AMOS + WORD, CT→MRI, competing colonies), C3 fusion, C5 tuning, the full MedSAM2 plug-in mode.

## 5. Overall verdict

- **Done correctly:** the leakage check, B1, B2, B3, Gate 1, C1, C2 were all run as planned, with rules fixed before the results, no held-out scan touched, and every step logged. The code reused proven parts and was tested before each Kaggle run (after the B2 lesson).
- **Changes from the proposal** (all documented): small U-Net in Phase 2 then nnU-Net in v1.1; stability instead of predicted IoU; shape priors instead of an autoencoder; competing colonies, pheromone memory, MedSAM2 keyframe mode and extra datasets moved to future work or the journal version.
- **Results so far:** our best development result is 0.683 (DP, old score, C2 boxes). That beats nnU-Net alone (0.600) and fair MedSAM2 (0.666) but not yet Phase 2's 0.700. C6 is the first run of the colony with the v1.1 parts and decides Gate 2.
- **To fix before the paper:** add HD95 / jumps / candidate recall in E1; replace the invalid check; say openly what is not done (RQ3 on real boxes, RQ6 in its proposal form).
