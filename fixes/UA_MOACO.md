# UA-MOACO: Uncertainty-Aware Multi-Objective Ant Colony Optimisation with an exact inner decoder

This file is the method record behind FIXES_LOG **F24** (and its amendment 1): the audit, the offline evidence, the specification, the positioning and the paper plan. The F24 rules govern; if this file and F24 differ, F24 wins. **This file states no result of ua1 / ua2: none exists yet.**

---

## 1 · Stage 0 audit: what the repository already establishes

| Fact (fx10 final test, 64 scans, read 13 Dec 2026) | Value | Source |
|---|---|---|
| DV (exact, fitness F with V1) | 0.835 Dice | fx10 report |
| DV with the true score (labels) | 0.933 | fx10 report |
| Perfect per-slice choice from the same candidates | 0.932 | fx10 report |
| Best nature-inspired optimiser on F (SA) | 0.825; ACS 0.816, ACO 0.812, GA 0.809, PSO 0.800, DE 0.798, CMA-ES 0.790, random 0.724 | fx10a |
| SA runs that beat DV's F | 1 of 320 | fx10a |
| Prompt search (hybrid, fx10b) | 0.835 (= DV); best prompt set tried 0.844 | fx10b |
| MedSAM2 fair | 0.769 | fx10 report |
| DV false / missed slices per scan | 6.03 / 0.50 | fx10 report |

**What this rules out.**
- **(a) "A better optimiser of F."** DV is exact for F. Every metaheuristic lands below it, and at most 1 of 320 runs beats DV's F.
- **(b) "More candidates."** The candidates already allow 0.932, and prompt search adds at most +0.009.

The whole gap of +0.098 is between F and the truth. The objective is the problem, not the search.

**Discrepancies between the master prompt and the repository** (the repository wins):
- The prompt's premise that candidate expansion or prompt search is the lever is refuted by (b).
- The hybrid prompt-search arm equals DV on the test (0.835), not above it.
- Any ablation numbers quoted in the prompt that are not in `fixes/FIXES_LOG.md` or the fx10 report have no source in the repository and are not used.
- The prompt asks to make the method "strong against the exact solvers". On the same objective and space that is impossible by construction, and claiming it would be false. The defensible claim is a **different objective, searched with an exact decoder inside**, judged by Dice on new hospitals against exact DV.

## 2 · Offline feasibility (post hoc, on the 64 former test scans; scratchpad scripts, not a result of the paper)

All numbers below come from the fx10a outline banks (CSV), so they are post hoc. They decided the design; they are not claims.

| Check | Number |
|---|---|
| Ratio-only DV rebuilt from the bank | 0.8377 (reported 0.835); 6.02 false slices (6.03) |
| DV given the true extent | **0.890 (+0.052)**, so the extent carries half the gap |
| DV given the true volume G | 0.847 (+0.009) |
| DV given the true precision | 0.933 |
| I2CVB: DV / true extent / false slices | 0.754 / 0.849 / 13.6 |
| Off-gland outlines: mean p̂ / share with p̂ > 0.42 | 0.228 / 22 % |
| False-slice outlines on existing features | p̂ 0.66, presence 0.98, agreement 0.88: they look like gland |
| Calibrated error model, coverage at 1σ | 0.680 on source, 0.649 on shifted (raw spread: 0.298) |
| θ-archive oracle (best Dice in the archive, labels) | 0.877 |
| LOHO selector on existing features only | +0.0048 [−0.002, +0.011]; better 39, worse 25 |
| Presence model (AUC 0.943) | +0.007 [+0.003, +0.012] |

**Reading.**
- The archive holds much better answers (0.877 vs 0.835), but the existing label-free signals cannot pick them reliably (+0.005, CI crosses 0).
- The design therefore adds **new information**: 3D appearance coherence from the MedSAM embeddings, and T2 intensity at the ends.
- D3 tests whether the new signal separates false slices from the **true end slices** (amendment 1), not merely from typical middle slices. D1 is the go / no-go.
- If D3 fails, UA-MOACO is reported as a negative result with its full ablation, which is still a finding: "an exact solver fails on the end slices, and the uncertainty-aware colony cannot fix it without new evidence".

## 3 · Specification

**Instance (one scan).**
- Slices t = 1..L; candidate outlines j = 1..n_t (C3 candidates of fx10a); j = 0 means "no organ".
- Per outline:
  - area a_tj;
  - V1 precision μ_tj;
  - calibrated error σ_tj;
  - unit appearance vector e_tj ∈ ℝ²⁵⁶ (mean MedSAM embedding under the outline minus the slice mean);
  - T2 intensity (inside, ring, contrast);
  - overlap with the MedSAM2 vote.
- Neighbour IoU K_t(i, j), the volume guess Ĝ, and the shape prior s(·).

**Feasible set 𝒮.** Selections x ∈ ∏ {0..n_t} whose non-zero entries form **one contiguous, non-empty run**. This is the same set as DV's.

**Objectives (all label-free, maximised).**
- J1  F(x) = 2 Σ μ a / (Σ a + Ĝ) + w_s · Smooth(x)  (fx10's fitness; DV maximises it exactly at w_s = 0)
- J2  LCB(x) = 2 Σ (μ − σ)₊ a / (Σ a + Ĝ)
- J3  COH(x) = Σ_t a_t cos(e_t, Σ_{s≠t} a_s e_s) / Σ a  (dense pairwise, non-decomposable)
- J4  ANAT(x) = −shape(area profile, first, last)  (non-decomposable)

DV cannot optimise J2–J4 together, and J3 / J4 are not chain-decomposable at all.

**Search space of the colony.** θ = (w_coh, z_end, z_mid, s_G, Δfirst, Δlast) (values in F24).

**Exact decoder.** Each θ and a parent solution x^p (DV's answer, or an archive member) define the linear-fractional surrogate

  max_{x∈𝒮, extent constraints}  2 Σ p̃ a / (Σ a + s_G Ĝ) + w_s Smooth(x),
  p̃_tj = μ_tj − z(t) σ_tj + (w_coh / 2)(cos(e_tj, proto(x^p)) − c̄(x^p)).

- z(t) = z_end in the end zones of x^p and z_mid elsewhere.
- The coherence term is the first-order linearisation of COH around the parent, so repeated decoding is a majorise-and-decode step.
- **DV solves the surrogate exactly** for its ratio part (Dinkelbach + Viterbi), with optional fixed first / last slice.

**Colony.**
- Pheromone matrices per objective, τ_q[c][v] for each θ component c and value v.
- Each ant:
  1. draws Dirichlet weights λ (as in P-ACO, Doerner et al. 2004) and samples θ from Σ_q λ_q τ_q · η with an exploration bonus;
  2. decodes θ exactly;
  3. with probability p_ls, applies one end operator chosen by **probability matching** (adaptive operator selection);
  4. offers the result to a **Pareto archive with crowding truncation**.
- Evaporation ρ adapts to pheromone entropy, stagnation and the scan's shift indicator u_s, within MMAS bounds.
- On stagnation the pheromone is smoothed (MMAS pheromone-trail smoothing).
- The heuristic η on the risk components targets z* = clip(2(u_s − 1), 0, 2): the colony is **more cautious on scans that look more shifted**.

**Decision maker.**
- A regression model predicts each archive member's Dice gain over DV from 27 label-free features (objective differences, extent shifts, end-slice μ / σ / coherence / intensity, vote agreement, u_s).
- It switches only if the best prediction exceeds a margin chosen by nested leave-one-hospital-out; otherwise it **abstains to DV**.
- So the method can only move away from the exact solver when its own out-of-hospital evidence says so.

**Pseudocode (one scan).**
```
x_DV ← DV(μ, Ĝ); archive ← {x_DV}; τ_q ← τ_max
while evaluations < B:
    for ant in 1..A:
        λ ~ Dirichlet(1); θ ~ ∝ (Σ_q λ_q τ_q)^α η^β (1 + bonus)
        x^p ← x_DV w.p. 0.3 else a random archive member
        x ← DV(p̃(θ, x^p), s_G Ĝ, extent(θ, x^p));  archive.add(x, J(x))
        w.p. p_ls: o ~ PM(quality); x' ← op_o(x);  archive.add(x', J(x')); update quality(o)
    ρ ← clip(ρ0 (1 + H(τ) − stall/patience)(1 − U/2), ρ_min, ρ_max); τ ← (1 − ρ) τ
    reinforce: per objective q, the archive's best on J_q; plus every new archive entry; clip to [τ_min, τ_max]
    if stall ≥ patience: τ ← τ + ½(τ_max − τ)
return selector(archive, x_DV)          # DV if no predicted gain above the margin
```

**Complexity.**
- One decode: O(I · L · n̄²) with I ≤ 20 Dinkelbach steps.
- One evaluation: O(L · D) for COH plus O(L) for the rest.
- One run of budget B: O(B · (I L n̄² + L D)).
- Measured: B = 300 at L = 45, n̄ = 19, D = 256 takes **0.5 s** on one CPU core (DV itself takes < 1 ms).
- The coarse grid (487 decodes) takes 0.9 s; the full grid (8101 decodes, precision term cached per (w_coh, z_end, z_mid)) takes 11 s.

## 4 · Evaluation design (fixed in F24)

- **Arms on the same decoder, objectives and archive:**
  - UA-MOACO;
  - **random θ** (same budget): isolates the colony;
  - **coarse θ grid** (487);
  - **full θ grid**: all 8100 θ decoded exactly (amendment 1), the exhaustive reference for the colony;
  - **deterministic DV fixed point** on the coherence surrogate;
  - **slice-level SA on J_sc** (budget 1000), the strongest fx10 metaheuristic moved to the new objective.
- **Baseline:** exact DV.
- **14 ablations:**
  - no uncertainty / raw σ;
  - single pheromone / no Pareto archive;
  - fixed ρ / no diversity;
  - fixed operators / no local search;
  - no coherence / no anatomy;
  - no exact decoder (slice-wise ants);
  - neutral / conservative / explore heuristic.
- **Exact small instances:** brute force over every contiguous selection on 6-slice windows at each end of the gland. These report the optimality gap of every method, the evidence against "the metaheuristic is just noise".
- **Statistics:**
  - per-scan seed means;
  - paired bootstrap and **hospital-cluster bootstrap** CIs;
  - Wilcoxon with Holm;
  - sign test;
  - Friedman / Nemenyi;
  - hypervolume on one box per scan with shared Monte-Carlo samples (paired across arms).
- **Final test:** Prostate158 once (P1–P5).

## 5 · Positioning (what is new, and what is not)

**Not new by itself:**
- multi-objective ACO with weight vectors (P-ACO);
- MMAS bounds and pheromone smoothing;
- probability-matching operator selection;
- Dinkelbach for ratios;
- Viterbi for chains;
- selective prediction / abstention.

**New in combination, and claimed:**
1. **ACO over the parameters of an exactly solvable surrogate.** Ants never build a segmentation. They build a surrogate that DV solves to optimality, so every evaluated solution is optimal for some risk / coherence / extent trade-off. This gives an exact solver a multi-objective, non-decomposable reach it does not have alone.
2. **Uncertainty-awareness at three levels:**
   - a calibrated per-outline error enters the surrogate (risk aversion z) and the objectives (LCB);
   - the scan's shift indicator steers the heuristic and the evaporation;
   - the final choice is risk-controlled, with abstention to the exact solver.
3. **A falsifiable protocol against an exact solver:**
   - same space, same decoder, random-θ and grid controls;
   - exact small instances;
   - leave-one-hospital-out;
   - an untouched external hospital.

**Claim boundaries.** UA-MOACO never claims a better F than DV; DV is exact for F. The claim is Dice on new hospitals, with P1–P3, and a colony effect, with P4.

## 6 · Reviewer risks and the answer built into the design

| Risk | Answer |
|---|---|
| The 64 former test scans are reused for development | They are labelled post hoc. Estimates are LOHO. The claim rests on Prostate158, with the pipeline frozen before the run. |
| Prostate158 was seen before | The older E1 pipeline was evaluated on it once (DP-old 0.784). This is disclosed in F24 amendment 1 and in the paper; no fx or UA-MOACO choice used per-exam Prostate158 results. |
| False slices may be annotation convention (apex, base, seminal vesicles differ by hospital) | Not measurable from our data. Stated as a limit; the per-hospital tables show where the gap sits. |
| "Why a colony if the θ space can be enumerated?" | The full 8100-θ grid is an arm (amendment 1). The colony claims only efficiency, and only if its HV is not below the grid's; otherwise the paper says enumeration is enough. |
| "The selector does all the work, not the colony" | Random θ + the same selector (P4). Fixed pick vs selector (P5). The no-Pareto and single-pheromone ablations. |
| "A metaheuristic cannot beat an exact solver" | It does not try to on F. The exact small instances show the gaps; DV's own F is never beaten and never claimed. |
| Small effect (offline +0.005 with existing signals) | D1 is a go / no-go at +0.01. A negative result is reported with the full ablation. |
| Calibration without guarantees | Coverage, interval ECE and per-hospital coverage are reported (D2). No conformal guarantee is claimed. |
| Many arms and tests | Holm over the confirmatory tests. Development tables are labelled exploratory. |
| Cost | 0.5 s per run on a CPU core vs < 1 ms for DV; the protocol cost per scan is reported. |
| One organ, one modality | Stated as a limit. The method needs only outlines, a precision model and embeddings, so it transfers in principle; this is not claimed. |

## 7 · Manuscript plan (no numbers until ua1 / ua3 exist)

- **Title (working):** *Uncertainty-aware multi-objective ant colonies with an exact inner decoder for label-free foundation-model segmentation under hospital shift.*
- **Contributions:** the three numbered points of § 5, plus the negative result of fx10 (no metaheuristic beats exact DV on F) as the motivation.
- **Sections:**
  1. Introduction
  2. Related work (MO-ACO, matheuristics, SAM / MedSAM under shift, selective prediction)
  3. Problem
  4. Method (§ 3)
  5. Protocol (§ 4)
  6. Development results (ua1: D1–D5, ablations, exact instances)
  7. Final test (ua3: P1–P5, exactly as pre-registered)
  8. Discussion (claim boundaries, § 6)
  9. Limits
- **Figures:**
  - method diagram (θ → exact DV → archive → selector);
  - Pareto front of one scan, with DV marked;
  - anytime HV curves;
  - ablation forest plot;
  - per-hospital Dice;
  - fx10c-style qualitative panels.
- **Tables:**
  - same-space benchmark;
  - ablations;
  - exact-instance gaps;
  - calibration;
  - Prostate158 P1–P5.
- **Reproducibility:** builders, the tested core with its hash, the F24 rules dated before the runs, the freeze files and the per-scan CSVs.

## 8 · Run order

1. `ua0_p158_da5` (inputs: fx6 output, v1-1-taskb4).
2. `ua1_develop` (inputs: v1-1-taskb1, nic-ph2-step1, fx6 output, fx10_0 output). Read D1–D5 and log them in F24.
3. If D1 is met, or the team logs a decision: `ua2_final_p158` (inputs: as ua1 + v1-1-taskb4 + ua0 + ua1 outputs).
4. `ua3_report` (inputs: ua2 + ua1 outputs). Log P1–P5 in F24 and write the paper's results from them.
