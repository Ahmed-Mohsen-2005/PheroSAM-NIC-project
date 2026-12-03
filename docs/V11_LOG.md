# PheroSAM-3D — v1.1 work log

*A dated record of every step, decision and result on the way to the paper. Newest entries at the bottom. The plan with task status is `docs/WORK_PLAN.md`; this file says what actually happened and why.*

Each entry: **what** we did · **why** · **result** · **files** · **next**.

---

## 1 December 2026

### 1. Honest assessment: is the paper publishable as it stands?

- **What:** reviewed all project documents and judged the work as a reviewer would.
- **Result:** the idea is reasonable and the protocol rigorous, but the main number does not show the method is needed: ours 0.751 vs the cleaned U-Net alone 0.738 (+0.013). Missing: nnU-Net and MedSAM2 baselines, a leakage check, and a real test of competing colonies (the AMOS organs never touch). Two proposal claims failed (corrections spread, flags). A good venue would most likely reject it today.
- **Structural point:** a better per-slice score is solved exactly by DP, so the colony is needed only for whole-scan or multi-organ terms (fusion, competing colonies). Competing colonies on organs that touch are the best chance of a clear NIC contribution.
- **Decision (Omar):** the Phase 3 course paper and the published paper are the same paper; aim for a conference first, then an extended journal version.

### 2. Work plan written

- **What:** `docs/WORK_PLAN.md`: all tasks (phases A–F) with what each is for, which research question it answers, its output and a status box; three gates; paper sections mapped to tasks.
- **Why:** the v1.1 plan built for weeks before learning whether the paper works. The new order runs the deciding experiments first (B1 nnU-Net, B2 touching organs, B3 MedSAM2).
- **Cut to future work:** MedSAM2 plug-in mode, pheromone memory, M&Ms, MSD Liver, fine-tuning MedSAM.

### 3. Task A1: leakage check — done

- **What:** downloaded and read MedSAM's supplementary information (Ma et al., Nature Communications 2024, Supplementary Tables 1–2).
- **Result:** **every source of our test data is in MedSAM's training pool**: NCI-ISBI (→ RUNMC, BMC), I2CVB, PROMISE (→ UCL, BIDMC, HK), AMOS-CT and AMOS-MR are all "internal" datasets. Datasets MedSAM never trained on ("external") include **WORD** (abdominal CT), **CHAOS** (MRI) and QUBIQ; **Prostate158** is not in its tables.
- **Meaning:** comparisons between search methods stay fair (all use the same MedSAM); absolute MedSAM numbers may be optimistic; "ours vs nnU-Net" is biased in our favour; the paper must say "hospitals unseen by the proposer".
- **Still open:** MedSAM2's training list (needed before B3).
- **Files:** `docs/LITERATURE.md` §1 (with draft paper text).

### 4. Task A2: literature search — first pass done

- **Result:** no published work found that uses an ant colony, swarm or other metaheuristic to choose SAM/MedSAM prompts across the slices of a 3D scan, DP over slices for prompt choice, or competing searches to resolve organ overlaps without training. The combination still looks new.
- **Closest work:** EVOL-SAM3 (evolutionary prompt search, 2D, LLM-driven); RL prompt placement for lesions; MedSAM2-Anatomy (July 2026: frozen CNN prompts + MedSAM2 + fusion, training-free) — must be cited and approximated as a baseline.
- **Correction to our plan:** label-free quality estimation for SAM masks already exists (EvanySeg, SQA-SAM). The learned score (C1) is claimed only as "the objective of a 3D prompt search", not as a new estimator.
- **Still to do:** repeat in Google Scholar / Scopus; read every cited paper in full.
- **Files:** `docs/LITERATURE.md` §2–3.

### 5. Decision: add clean test sets MedSAM never trained on

- **Decision (Omar, 1 Dec):** yes.
- **Rules fixed now, before any result on them:**
  - **Prostate158:** every exam of the official release (its training and test parts) is a **held-out test scan only**. Nothing is tuned or decided on it. The proposer stays trained on RUNMC only. Whole-gland mask = union of the zone labels. Evaluated once, in the final prostate run (E1).
  - **WORD:** the organ experiment's proposer is trained on AMOS CT only; WORD is a new hospital unseen by both the proposer and MedSAM. WORD's **official test split** is held-out only; its official validation split may serve as clean development scans. The exact split file is written in D1 before any WORD result.
  - **CHAOS (MRI):** optional clean CT→MRI test for liver, kidneys and spleen; same rules if used.
- **To check when preparing them:** download source and licence for WORD and Prostate158; label format; whether MedSAM2 trained on them (affects only the MedSAM2 baseline).
- **Plan changes:** new task B4 (prepare Prostate158); WORD added to D1 (and possibly B2).

### 6. Task B1: nnU-Net notebook built

- **What:** `prostate/v1.1/notebooks/v11_step1_nnunet_prostate.ipynb`.
  1. Downloads the prostate data (same source and loader as Phase 2).
  2. Converts the 30 RUNMC scans and 86 test scans to nnU-Net format (image and label written with the same geometry; labels 0/1).
  3. Fixes the 5 folds (seed 12345; 6 RUNMC validation scans per fold) and saves them, so every session uses the same folds.
  4. Encodes all 30 RUNMC scans with MedSAM (for C1), with the two Phase 2 checks (GPU resize > 0.99; true-box Dice).
  5. Trains 2D nnU-Net, 100 epochs per fold, two folds at once on Kaggle's two T4 GPUs; never starts a fold that would end after 9.5 h; continues a half-finished fold in the next session.
  6. Out-of-fold maps for all 30 RUNMC scans, with the **orientation check** (out-of-fold Dice must be high, otherwise it stops).
  7. When all folds are done: each fold predicts the 86 test scans; ensemble = average of the 5.
  8. Report **on RUNMC (out-of-fold) and the 12 development scans only**: nnU-Net vs old U-Net, false/missed slices, share of the prostate inside the search window, fold disagreement, and Gate 1 number 1 (nnU-Net alone vs MedSAM with perfect boxes, 0.887). The 74 held-out scans are predicted but **not evaluated**.
- **Why these choices:** 5 folds give out-of-fold maps for C1 without touching test scans, five different candidate maps, and an ensemble; reporting only on development scans keeps the held-out scans clean for the final run.
- **Local tests (synthetic scans, SimpleITK reading files the way nnU-Net does):** image/label written with identical geometry and correct spacing; labels binary; nnU-Net's (z, y, x) array maps back exactly to our (slices, H, W) orientation for slice axis first, last, and 4D files; a wrong mapping is detected; folds deterministic, every scan validated exactly once. All passed. Not testable locally: nnU-Net training/prediction and MedSAM (need the GPU); the Kaggle run is their first real test.
- **Consistency check built in:** the old U-Net's Dice on the development scans, recomputed from `nic-ph2-step1`, should match Phase 2 Step 3 (0.657).
- **Run time: unknown until measured.** Epoch time on a Kaggle T4 depends on the patch size nnU-Net chooses and on Kaggle's ~4 CPU cores (nnU-Net's data augmentation often waits on the CPU, and two parallel folds share them). Rough range: 30 s–2.5 min per epoch → about 1–4 h per fold → about 3–12+ h for 5 folds, possibly two sessions. The notebook prints epoch progress every 10 min and records each fold's time in `fold_timings.json`. Fallback if a fold takes over ~3 h: 50 epochs or 3 folds, recorded as a change.
- **Next:** Omar runs it on Kaggle (GPU T4 x2, Internet on; inputs: something containing `medsam_vit_b.pth`, e.g. `nic-ph3-step1`, plus `nic-ph2-step1`). If it reports "B1 NOT complete yet", add its own output as an input and run again.

### 7. B1 started on Kaggle

- **What:** Omar started the B1 notebook on Kaggle (GPU T4 x2). Results pending.

### 8. WORD (abdominal CT dataset): access checked

- **What:** read the official README (github.com/HiLab-git/WORD) and listed the authors' public Google Drive folder.
- **Result:** the authors **removed the access request**. `WORD-V0.1.0.zip` (6.3 GB) is publicly downloadable; the unzip password (`word@uestc`) is published in the README; licence GPL-3.0, academic research only (cite Luo et al., *Medical Image Analysis* 2022). The Drive folder also holds the authors' pretrained nnU-Net models (not used). A Hugging Face mirror (MedOtter/word) is private (HTTP 401), so it is not used.
- **Meaning:** WORD can be downloaded inside a Kaggle notebook, like the prostate data.

### 9. Task B2: touching-organs notebook built

- **What:** `amos/v1.1/notebooks/v11_b2_touching_organs.ipynb`. For **pancreas, duodenum, stomach** (hard) and **liver, spleen, right kidney** (easy control), MedSAM gets the **true box** of each organ on every slice, plus boxes **10% and 20% larger** on each side (closer to a proposer's boxes). It measures:
  1. MedSAM 3D Dice per organ;
  2. outline overlap per organ pair (ml, and % of the smaller outline): what competing colonies penalise;
  3. leak: share of one organ's outline that lies inside the other organ;
  4. whether organs touch in the true masks, how often their boxes overlap, and how often an organ appears in several pieces on one slice.
- **Data (fixed before any result):** **WORD**: 20 scans of its official *training* split, chosen with seed 0 (its validation and test splits stay untouched for D1/E2). **AMOS**: 15 scans of our AMOS *U-Net training* split, seed 0 (development and held-out untouched). AMOS vs WORD also gives a rough view of MedSAM on data it trained on vs data it never saw (confounded by dataset differences; stated as such).
- **Decision rule, fixed before the run (Gate 1, number 2):**
  - *organs compete* if, on WORD with the 10%-larger boxes, at least one hard pair has mean outline overlap ≥ 2% of the smaller outline **or** mean leak ≥ 5%, and that is ≥ 3× the easy pairs' value;
  - *MedSAM usable* if mean 3D Dice with the true box ≥ 0.75 for at least two of the three hard organs;
  - both → GO for competing colonies (Phase D); otherwise RQ3 is reported as "no conflict to resolve" or "MedSAM cannot outline these organs".
- **Why the 10% box:** the true box is MedSAM's best case; a near-zero overlap there would not prove the organs never conflict, so the decision uses the more realistic enlarged box. Caveat: still not the proposer's real boxes; D2 measures those.
- **Built-in checks:** label ids read by name from each `dataset.json`; liver must be the largest organ and the "right kidney" must lie on the liver's side (catches a wrong label mapping).
- **Local tests:** label-name matching for AMOS and WORD naming styles; loading in RAS orientation; the measurement with a stand-in MedSAM that returns the filled box on synthetic organs (Dice 1.0 with tight boxes; touching pancreas–duodenum detected; overlap and leak grow with box size; separated organs give zero). WORD zip member selection and password extraction tested on a small fake zip. Found and fixed: `unzip` cannot create nested missing folders, so the code silently fell back to slow Python extraction; the folder is now created first. All tests pass. MedSAM itself only runs on Kaggle.
- **Next:** Omar runs it on Kaggle (GPU T4, Internet on; inputs: AMOS dataset `christopheronyiuke/amos-dataset` and `nic-ph3-step1`). Expected about 1 hour, not measured. If Kaggle does not allow a second GPU session while B1 runs, run it after B1.

### 10. B1, session 1: first look at the running log (after ~48 min)

- **Seen:** data and folds correct (30 RUNMC; 86 test = 12 development + 74 held-out; 6 validation scans per fold). GPU-resize check 0.9983 (> 0.99). MedSAM true-box check 0.878 on one RUNMC slice (Phase 2: 0.945 on a BMC slice; a single-slice check, above the 0.85 alarm level). RUNMC encoding 4.9 min for 578 slices. nnU-Net chose **2D patch 384 × 384, batch 22**, spacing 0.52 mm. Folds 0 and 1 started together at 0.15 h.
- **Problem (ours):** the progress line kept saying "starting". Cause: Python buffers a program's output when it goes to a file, so the epoch lines had not reached our log yet; training itself was most likely running. **Fixed in the repo notebook for later sessions:** training/prediction processes run with `PYTHONUNBUFFERED=1`, and progress is read from nnU-Net's own `training_log_*.txt`. The running session keeps the old code.
- **Speed:** full-slice 384 × 384 patches with batch 22 are heavy for a T4 with 4 shared CPU cores. Revised guess: about 3–6 h per fold, so session 1 will probably finish folds 0–1 and stop on its own (the time guard does not start a fold it cannot finish); folds 2–4 need one or two more sessions.
- **Decision:** let session 1 run. When it ends, read `fold_timings.json`; if 100 epochs per fold is too expensive, **all** folds restart at 50 epochs (settings must be the same for all 5 folds; recorded as a change).

### 11. B2, first Kaggle run: failed at the AMOS file search (our bug), fixed

- **Seen:** `AssertionError: AMOS scans missing in the input` for all 15 chosen AMOS scans, right after "AMOS splits read from …/nic-ph3-step1/amos_step1/splits.csv". Nothing had been measured yet (it stops in section 2).
- **Cause (most likely):** B2 only looked for AMOS files through AMOS's `dataset.json`. In AMOS Step 1 that route also gave nothing and the scans were found by its **folder-search fallback** (probably because `dataset.json` names files `.nii.gz` while the Kaggle copy stores them differently). B2 left that fallback out.
- **Fix:** B2 now (1) accepts `.nii` or `.nii.gz` whatever `dataset.json` says, (2) adds AMOS Step 1's folder search (`imagesTr`/`imagesVa` + `labelsTr`/`labelsVa`), and (3) prints how many scans each route found, so a future failure explains itself. Tested on a fake input tree (`.nii.gz` in `dataset.json`, `.nii` on disk, one scan only in `imagesVa`): all found. Earlier B2 tests still pass. The chosen scans and the decision rule are unchanged.
- **Next:** Omar re-imports `amos/v1.1/notebooks/v11_b2_touching_organs.ipynb` and runs it again.

### 12. B2: WORD unzip fixed and the data path checked against the real WORD zip

- **Found before the rerun:** the real WORD zip's file list (read from its last 2 MB with an HTTP range request, no full download) shows **AES encryption (method 99)** on all 395 files. `unzip` and Python's `zipfile` cannot open AES zips, so B2 would have failed at extraction after downloading 6.3 GB. The earlier local test used a ZipCrypto zip I made myself: an unverified assumption.
- **Fix:** extraction and listing now use **pyzipper 0.3.6** (added to the install line).
- **Verified against the real archive:**
  - layout `WORD-V0.1.0/imagesTr`, `labelsTr` (100 each, identical names `word_XXXX.nii.gz`), `imagesVal`/`labelsVal` (20), `imagesTs` (30), `dataset.json`, `readme.txt`;
  - pyzipper decrypts real members (WORD's `dataset.json`, and scan `word_0051` with its label, pulled out of the real zip);
  - WORD's label names: liver 1, spleen 2, left_kidney 3, right_kidney 4, stomach 5, gallbladder 6, esophagus 7, pancreas 8, duodenum 9, … (B2 reads them by name; no defaults needed);
  - B2's own WORD code run unchanged on a local AES zip with all real member names: the 20 chosen training scans extracted, label ids correct;
  - the real scan `word_0051` through B2's loading and measurement code (stand-in MedSAM): 162 × 512 × 512, spacing 3.0 × 0.98 × 0.98 mm, volumes liver 894 ml, stomach 372, spleen 147, right kidney 117, pancreas 102, duodenum 54; both label-mapping checks pass; 55 slices to encode.
- **Real observation (true masks, one scan, no MedSAM):** the duodenum is in several pieces on 50% of its slices and the pancreas on 22%, so a single box per slice also covers the tissue between the pieces. B2 measures what this does to MedSAM.
- **The 20 WORD training scans B2 uses (seed 0):** word_0003, 0005, 0009, 0027, 0040, 0046, 0070, 0078, 0087, 0089, 0091, 0094, 0096, 0101, 0109, 0113, 0116, 0128, 0142, 0143.
- **Still not verifiable locally:** the 6.3 GB gdown download on Kaggle (if Google Drive refuses because of its download quota, upload the zip as a private Kaggle dataset: B2 looks for `WORD*.zip` in the inputs first); MedSAM itself (same code as AMOS Step 1, which worked); run time (about 1 hour, not measured).
- **All tests re-run:** synthetic measurement, AMOS file search, real WORD data: all pass. Notebook rebuilt.

### 13. B2 results: touching organs really compete → Gate 1, number 2 = GO

- **Run:** `amos/v1.1/results/v11_b2_touching_organs_results.ipynb` (renamed from Kaggle's `notebook2b6df1abdd.ipynb`), 25.4 min on a T4. The fixes worked: AMOS 360 labelled scans found; WORD downloaded (6.81 GB, 2 min 15 s) and extracted with pyzipper; label ids read by name for both datasets; both label-mapping checks 100% on both datasets; MedSAM sha256 34b34b78…
- **MedSAM 3D Dice with the true box (WORD / AMOS):** stomach 0.946 / 0.855, pancreas 0.858 / 0.762, **duodenum 0.644 / 0.657**; easy organs 0.93–0.96. With boxes 10% larger: duodenum 0.739 / 0.750, pancreas 0.878 / 0.795, stomach 0.954 / 0.865. With 20% larger boxes, big organs drop (WORD liver 0.961 → 0.797).
- **Outline overlap and leak (WORD, box +10%; % of the smaller outline):**
  - **pancreas – duodenum: overlap 17.5% (13.8 ml per scan); 13.9% of the duodenum's outline lies inside the true pancreas.** Even with the exact true box: 16.4% overlap, 16.3% leak;
  - duodenum – stomach: overlap 2.4% (2.2 ml);
  - pancreas – stomach: 1.3% (1.2 ml);
  - easy pairs (liver/spleen/right kidney): 0.03% on average, i.e. none (this explains why competing colonies had nothing to fix in AMOS Step 2).
- **Why:** the duodenum is a C-shaped tube around the head of the pancreas and appears in several pieces on 33% of its slices (WORD; AMOS 26%). One box per slice around all pieces also covers the pancreas head, and MedSAM outlines pancreas inside the duodenum's box. The true masks touch in 100% of WORD scans for all three hard pairs.
- **Decision rule (fixed beforehand), result:** organs compete = yes (pancreas–duodenum 17.5% and 13.9% leak; duodenum–stomach 2.37%, just above the 2% threshold; both ≥ 3× the easy pairs). MedSAM usable = yes (pancreas 0.858, stomach 0.946 ≥ 0.75; duodenum 0.644 is below). **→ GO: competing colonies have real conflicts to resolve on these organs.**
- **Leakage view (AMOS, which MedSAM trained on, vs WORD, which it did not):** MedSAM is **not** better on AMOS; it is similar or worse (pancreas 0.762 vs 0.858; stomach 0.855 vs 0.946). This shows no sign of inflated scores from leakage here, but it does not measure the leakage effect cleanly: the datasets differ (scanners, slice thickness, contrast).
- **What this means for the paper and for Phase D:**
  1. RQ3 can now be answered, on pancreas–duodenum mainly (and duodenum–stomach), on WORD (clean) and AMOS.
  2. **The fair baseline is hard to beat on overlap alone:** a post-hoc overlap fix (each voxel to the more confident organ) can remove overlap without any search. Competing colonies must win on **Dice and leak** (choosing boxes whose outlines do not grab the neighbour), not only on overlap. This is how D2 will judge them.
  3. **The duodenum needs more than one box on about a third of its slices.** The proposal already foresaw this ("organs with two parts on one slice get two colonies"). D1/D2 must allow candidate boxes per piece for the duodenum; otherwise its ceiling stays at about 0.64–0.74.
  4. Caveat: these are true (and enlarged true) boxes; real conflicts with nnU-Net's boxes are measured in D2.
- **Next:** wait for B1. Gate 1 needs B1's number 1 (nnU-Net vs MedSAM with perfect boxes on prostate) and B3.

---

## 14. 2 Dec 2026: B1 session 1 results: folds 0–1 trained; keep 100 epochs; plan for sessions 2–3

**What:** read the finished Kaggle session 1 of B1 (renamed to `prostate/v1.1/results/v11_step1_session1_results.ipynb`; Kaggle's name was `v1-1-taskb1.ipynb`).

**Result:**
- Setup checks all passed: nnunetv2 **2.8.1**; RUNMC 30 scans, test 86 = 12 development + 74 held-out; 5 folds of 6 validation scans; MedSAM checkpoint sha256 34b34b78…; GPU-resize check 0.9983; MedSAM true-box check on one slice 0.878; 30 RUNMC scans (578 slices) encoded in 4.9 min; preprocessing 0.9 min, 2D patch 384×384, batch 22, spacing 0.52 mm.
- **Folds 0 and 1 trained in parallel (one per T4), 100 epochs each, 5.35 h and 5.37 h** (about 3.2 min per epoch). No failures.
- **Out-of-fold Dice on 12 RUNMC scans: mean 0.919, min 0.824** (fold 0: 0.933, fold 1: 0.905). The orientation check passed (threshold 0.3). For reference, the old U-Net had 0.87 on its own 6 validation scans (different scans, so only a rough comparison).
- Session time 5.51 h, output 2.4 GB. Folds 2–4 still to train; test predictions and the development report wait until all 5 folds exist. **No held-out scan was evaluated** (by design).

**What it means (honest):** nnU-Net is clearly stronger than the old U-Net on its own hospital, as expected. But out-of-fold Dice is on the **training hospital (RUNMC)**; the question that matters for Gate 1 is how it does on the **other hospitals** (the 12 development scans), compared with MedSAM + perfect boxes (0.887). That number comes only after all 5 folds.

**Decision: keep 100 epochs for all folds.** Folds 0–1 already used 100, all folds must use the same setting, and 100 epochs fits in three sessions in total, so switching to 50 is not needed (the fallback in entry 10 was only for "too slow").

**Notebook changes for sessions 2–3** (repo notebook `prostate/v1.1/notebooks/v11_step1_nnunet_prostate.ipynb`):
1. Install line pinned to `nnunetv2==2.8.1` (the version session 1 used, read from its output), so folds 2–4 cannot be trained with a newer nnU-Net.
2. Data-augmentation workers = CPUs ÷ number of folds training at the same time (was CPUs ÷ GPUs). Folds 2 and 3 still get 2 workers each; fold 4, training alone in session 3, gets all 4. This only changes speed, not the training recipe (same trainer, plans, epochs, splits).
- Also already in the repo notebook since entry 10: unbuffered logs and progress read from nnU-Net's own training log (session 1 ran the older code, hence the stale "Epoch time:" status lines).

**Expected schedule (from the measured 5.4 h per fold):**
- **Session 2:** copies session 1's output, then trains folds 2 and 3 in parallel (about 6 h in total). Fold 4 is *not* started, because the time guard sees 5.9 h needed and only ~3.5 h left before the 9.5 h budget. The session ends with "B1 NOT complete yet".
- **Session 3:** trains fold 4 alone (expected 3–5.5 h), then predicts the 86 test scans with all 5 folds, builds the ensemble and writes the development report (Gate 1, number 1).
- How to run each: Kaggle → Add Input → Your Work → this notebook's latest finished version (its output contains `v11_step1/`; the notebook finds it under `/kaggle/input/*/*/*/v11_step1` and copies it), GPU T4 ×2, internet on, Save & Run All.

**Files:** `prostate/v1.1/results/v11_step1_session1_results.ipynb`; notebook edited as above.

**Next:** user runs session 2 → read it → session 3 → Gate 1 number 1. B3 (MedSAM2) still waits for the user's go-ahead.

---

## 15. 2 Dec 2026: deadline confirmed: about 12 December, so the plan must be cut down

**What:** the user confirmed the Phase 3 deadline is **about 12 December 2026** (10 days from today) and wants the paper finished by then; the same paper is submitted to a conference afterwards.

**Why it matters:** the full v1.1 plan (Phases C–F, including nnU-Net for AMOS, Optuna, fusion, CT→MRI) needs several weeks. It does not fit in 10 days. A cut-down plan is proposed to the user (next entry once agreed).

**Also:** B1 session 2 started on Kaggle on 2 Dec (folds 2–3, about 6 h).

---

## 16. 2 Dec 2026: short plan written (`WORK_PLAN_V1.1_SHORT.md`)

**What:** wrote the cut-down plan for the 12 December deadline, at the user's request, as a separate file; `WORK_PLAN.md` stays as the full plan and now points to it.

**Decisions:** kept: B1, B2, B3, B4, C1 (the core), C6, E1, writing (starts now). Shortened: A2, C2 (fold boxes + 3 MedSAM masks only), C4 (biggest 3D blob only), D2 (optional WORD test with simulated boxes), E1 (no 3D nnU-Net; corrections from Phase 2). Cut (future work / journal version): C3 fusion, C5 Optuna, D1, E2, CT→MRI. Unchanged: method, fair-testing rules, statistics, gates and thresholds.

**Next:** B3 notebook (MedSAM2) and the first paper sections, while B1 session 2 runs.

---

## 17. 2 Dec 2026: B1 run 2 started from zero (earlier output not attached); notebook now refuses to do that again

**What happened:** run 2 printed `No earlier run found: starting from the beginning.` and `folds still to train: [0, 1, 2, 3, 4]`. Its Kaggle inputs list only the same two notebook outputs as run 1 (`dataSources` 375446854 and 376396295, the MedSAM/Phase 2 notebooks); run 1's output was **not attached**. So run 2 **retrained folds 0 and 1** (4.60 h and 5.05 h) instead of folds 2 and 3. File: `prostate/v1.1/results/v11_step1_session2_restart_results.ipynb` (Kaggle name `v1-1-taskb1.ipynb`).

**What we still learned:**
- **nnU-Net is reproducible:** out-of-fold Dice 0.917 (fold 0: 0.932, fold 1: 0.902) vs 0.919 (0.933, 0.905) in run 1.
- The fixes from entries 10 and 14 work: nnunetv2 2.8.1 installed from the pin; progress lines show the real epoch every 10 min.
- Run time per fold 4.6–5.1 h (run 1: 5.35 h).

**Status:** still 2 of 5 folds. Two more runs are needed (folds 2–3, then fold 4 + predictions + report). About half a day lost against the short plan.

**Fix in the notebook** (`prostate/v1.1/notebooks/v11_step1_nnunet_prostate.ipynb`):
1. New setting `MUST_RESUME = True`: if no earlier B1 output is attached, the notebook prints the inputs it can see and **stops with an error in the first minutes**, instead of training from zero for 5 h.
2. `find_previous_output()` now collects **every** earlier `v11_step1` output in the inputs (one folder level deeper than before as well) and uses the one with the **most trained folds**, printing each one it saw. So attaching an extra, older output can no longer pick the wrong one.
- Tested locally on a copy of the real Kaggle layout (`/kaggle/input/notebooks/<user>/<notebook>/…`, as shown by the real MedSAM path in the run log): two outputs (2 and 4 folds) → picks the 4-fold one; none → returns nothing, so `MUST_RESUME` stops the run.

**How the next runs attach the earlier output (two notebooks, taking turns):** Kaggle may not offer a notebook's own output as its input, so we alternate between two notebooks: run 3 in a new notebook `v1-1-taskb1-part2` with input = `v1-1-taskb1` (folds 0–1), trains folds 2–3; run 4 back in `v1-1-taskb1` with input = `v1-1-taskb1-part2` (folds 0–3), trains fold 4 and makes the predictions and the report.

**Next:** run 3.

---

## 18. 2 Dec 2026: B1 run 3 started

Run 3 started on Kaggle in the new notebook `v1.1_taskb1part2`, with the B1 notebook `v1-1-taskb1` (folds 0–1) attached as input. Expected: folds 2 and 3 in about 5.5 h, ending with "B1 NOT complete yet" (fold 4 is for run 4).

---

## 19. 2 Dec 2026: decision: no ready-made segmenter (e.g. TotalSegmentator) as proposer

**Context:** Claude had suggested a ready-made abdominal segmenter as a shortcut to test competing colonies on real boxes before 12 December.

**Decision (agreed with the user):** not used in either plan.
- **Why:** (1) it cannot give out-of-fold maps for our training scans, so the learned score (C1) could not be trained for the abdomen; (2) its training data may include WORD or AMOS (leakage unknown); (3) the method would use different proposers for prostate and abdomen; (4) a rushed partial abdominal result adds little to the conference paper, and the journal needs the full version anyway.
- **Conference / course version (short plan):** prostate results + B2 (the organs really conflict); competing colonies stated as future work.
- **Journal version (long plan):** our own nnU-Net, 5 folds, trained on AMOS CT (pancreas, duodenum, stomach), then the learned score per organ and competing vs independent colonies; tested once on AMOS held-out and WORD.

**Also noted (B3 groundwork):** MedSAM2 run details confirmed from its official code (checkpoint `MedSAM2_latest.pt` from Hugging Face, 512×512 input, box on the middle slice, propagate forward and backward, torch ≥ 2.5.1, CUDA extension optional via `SAM2_BUILD_CUDA=0`). Its training-data list is in a separate Supplementary Table 1 / https://medsam-datasetlist.github.io, not in the main PDF: still to check for leakage.

---

## 20. 2 Dec 2026: B3 leakage check: MedSAM2's training list is not public

**What:** looked for MedSAM2's training-data list in every public place: the arXiv paper (HTML, PDF and the LaTeX source files: v1 is the only version), the GitHub README and file tree, the Hugging Face model card, and medsam-datasetlist.github.io.

**Result:** the list is only in the paper's "Supplementary Table 1", which is **not available** in any of these. The source files hold just the main text, bibliography and four figures; the website is a general catalogue of medical datasets, not MedSAM2's list; the model card says only "public datasets and newly annotated medical imaging data".

**Decision:** treat MedSAM2 as possibly trained on any public prostate collection (our sources and Prostate158) and say so in the paper (draft sentence added to `LITERATURE.md` §1). B3/E1 still report MedSAM2, with this caveat, on the development/held-out scans and on Prostate158 separately. Since our own method uses MedSAM, which *did* see our source collections, the comparison is between two models with possible exposure, not a clean-vs-leaked one.

**Next:** build the B3 notebook.

---

## 21. 2 Dec 2026: B3 notebook built (MedSAM2 baseline)

**What:** `prostate/v1.1/notebooks/v11_b3_medsam2_baseline.ipynb`, MedSAM2 on the **12 development scans** only, used as the MedSAM2 paper uses it: one box on the middle slice of the target, propagation forward and backward, then MedSAM2's own largest-3D-component post-processing (raw result also scored).

**Two versions:**
1. **Fair (nnU-Net box):** key slice = middle of the slices where the B1 nnU-Net ensemble > 0.5 (cleaned to its largest 3D blob); box = tight box of the largest outline on that slice. Needs the **finished** B1 output as input; skipped with a message otherwise.
2. **Best case (true box):** key slice and box from the real mask. Runs without B1.
- Also reported per scan: nnU-Net ensemble alone; false and missed slices; key-slice Dice; seconds per scan. Reference numbers printed beside them (same 12 scans, Phase 2 Step 3): our method 0.700 (old U-Net), MedSAM with a perfect box on every slice 0.887, old U-Net alone 0.657.

**How MedSAM2 is set up (all from its official code, read 2 Dec):** code cloned from `bowang-lab/MedSAM2` (commit hash saved), put on the Python path instead of `pip install -e` so Kaggle's PyTorch is not replaced; `build_sam2_video_predictor_npz("configs/sam2.1_hiera_t512.yaml", MedSAM2_latest.pt)` (checkpoint from Hugging Face `wanglab/MedSAM2`, sha256 saved); frames = 0–255 slices → RGB 512×512 → ImageNet mean/std (`resize_grayscale_to_rgb_and_resize` copied); box in original pixel coordinates; forward pass, reset, same box, reverse pass, combined. The optional CUDA extension is not built (SAM2 then skips filling holes ≤ 8 px, with a warning). Precision: bfloat16 on new GPUs as in MedSAM2's script, float32 on the T4 (no native bfloat16).
- Slices are given with the two in-slice axes swapped; for files stored with the slice axis last (the usual layout) that is exactly SimpleITK's view, which MedSAM2's script uses (checked on real NIfTI files written with nibabel and read with SimpleITK). Image, mask and nnU-Net map are swapped together, so Dice is unchanged.
- **Sanity check:** on the first development scan, the true box must give Dice > 0.5 on the key slice, or the notebook stops (would mean a setup or orientation problem).

**Verified before handoff:** data loader and development list copied verbatim from B1 (worked on Kaggle twice) with the same assertion; B1 output names (`v11_step1/ens_prob/<site>_<case>.npy`, our orientation) taken from B1's code; Kaggle input layout from the real MedSAM path in B1's log; MedSAM2's API (`init_state(images, H, W)`, `add_new_points_or_box`, `propagate_in_video(reverse=True)`, `reset_state`, `device`, config location, `.float()` on frames) read in its source; local tests of key slice/box order, largest component, frame shape, finding B1's output (complete vs incomplete) and the report on fake results.
**Not verifiable before Kaggle:** that MedSAM2's code runs with Kaggle's PyTorch version (printed; MedSAM2 asks for ≥ 2.5.1), the Hugging Face download, and speed/memory on a T4.

**Also:** B1's instructions at the top of its notebook now describe the two-notebook method and `MUST_RESUME`.

**Next:** run B3 once now (true-box version only; tests the setup early, about 20 min on one T4), and again after B1 run 4 with the finished B1 output attached (fair version).

---

## 22. 2 Dec 2026: B3 first run (true-box version): MedSAM2 is strong, but it does not know where the gland ends

**What:** ran the B3 notebook without B1's output, so only the best-case version ran (true box on the middle slice). File: `prostate/v1.1/results/v11_b3_true_box_results.ipynb` (Kaggle name `v1-1-taskb3.ipynb`).

**Setup worked first time:** Kaggle torch 2.11.0+cu130 (MedSAM2 asks for ≥ 2.5.1: fine); MedSAM2 code commit 332f30d (2025-07-11); checkpoint `MedSAM2_latest.pt` 156 MB, sha256 c92743b99f00d078…; float32 on the T4; 1.5 min in total, about 2 s per scan. Sanity check: Dice 0.969 on the key slice of BMC Case12. The figure shows the outlines sitting on the prostate in the expected anatomical view (prostate above the rectum), so the orientation is right.

**Result (12 development scans, true box on ONE slice):**
- **3D Dice 0.836** on average (BIDMC 0.881, HK 0.833, BMC 0.794); range 0.653 (BMC Case14) to 0.928 (HK Case42). The largest-component step changed nothing (raw = 0.836).
- Key-slice Dice 0.936–0.973: the outline on the slice with the box is excellent.
- **The error is at the ends of the gland:** on average **6.75 false slices** per scan (prostate drawn above/below the real gland; BMC Case14: 17, BMC Case21: 12, HK Case43: 10) and only 0.17 missed slices. MedSAM2 keeps tracking past the end of the prostate instead of stopping.
- Reference on the same 12 scans: MedSAM with a perfect box on **every** slice 0.887; our method in Phase 2 (old U-Net) 0.700; old U-Net alone 0.657.

**What it means (honest):**
1. MedSAM2 is a **strong competitor**: one perfect box gives 0.836, far above our Phase 2 result (0.700). The fair version (nnU-Net's box) will probably be somewhat lower, but the box on the middle slice is the easy part, so it may stay near 0.80. Our v1.1 pipeline must reach about that level to claim a win.
2. **Its main error is the same as ours: where the organ ends.** That is exactly what the presence model in C1 targets. For a fair comparison, a "MedSAM2 + stop where the presence model says the gland ends" variant should be considered in C6/E1, so any gain from C1 is not only credited to our search.
3. This also makes the cut idea "MedSAM2 plug-in mode" (the colony controls MedSAM2) more interesting; to be discussed at Gate 1, not started now.

**Next:** fair version after B1 run 4 (attach the finished B1 output to the same B3 notebook and run again).

---

## 23. 3 Dec 2026: B1 run 3 done: folds 2–3 trained, 4 of 5 folds finished

**What:** run 3 in the second Kaggle notebook `v1-1-taskb1-part2`, with `v1-1-taskb1` (run 2's output, folds 0–1) attached. File: `prostate/v1.1/results/v11_step1_session3_results.ipynb`.

**Result:**
- The resume worked: `earlier output in the inputs: …/v1-1-taskb1/v11_step1 (2 trained folds)` → copied; MedSAM embeddings reused ("already done"); `folds still to train: [2, 3, 4]`.
- **Folds 2 and 3 trained in 4.60 h and 4.85 h**, no failures; fold 4 not started (time guard), as planned.
- **Out-of-fold Dice on 24 RUNMC scans: mean 0.916, min 0.822** (fold 0: 0.932, 1: 0.902, 2: 0.918, 3: 0.913). Folds 0–1 here are run 2's models (same settings as run 1, which gave 0.933 / 0.905).
- Output 3.7 GB, session 4.92 h.

**Next:** run 4 (last) in `v1-1-taskb1` with `v1-1-taskb1-part2` attached: trains fold 4 alone (all 4 CPUs for data augmentation), then predicts the 86 test scans with all 5 folds, builds the ensemble and writes the development report (Gate 1, number 1). Expected about 4.5–5.5 h.

---

## 24. 3 Dec 2026: B1 complete: nnU-Net is excellent at its own hospital but weak on new hospitals (Gate 1, number 1)

**What:** run 4 (last) in `v1-1-taskb1` with `v1-1-taskb1-part2` (folds 0–3) attached. File: `prostate/v1.1/results/v11_step1_session4_results.ipynb`. Resume worked (`4 trained folds`, `folds still to train: [4]`); fold 4 trained alone in 5.18 h (all 4 CPUs did not make it faster than the paired folds: 4.6–5.4 h); test predictions for all 5 folds + ensemble for the 86 test scans in 0.45 h; session 5.71 h; output 10.2 GB. **"B1 complete."**

**Result 1: own hospital (RUNMC, out-of-fold, 30 scans): Dice 0.916** (min 0.822; folds 0.932 / 0.902 / 0.918 / 0.913 / 0.914). Old U-Net: 0.87 on its 6 validation scans.

**Result 2: the 12 development scans (other hospitals): nnU-Net ensemble alone 0.600**, *lower* than the old U-Net (0.657 here; matches Phase 2 Step 3's 0.657 exactly, so the comparison is consistent).

| Hospital | nnU-Net ensemble | old U-Net | nnU-Net false / missed slices | old U-Net false slices |
| --- | --- | --- | --- | --- |
| HK | 0.798 | 0.820 | 0.25 / 2.75 | 3.0 |
| BMC | 0.655 | 0.681 | 1.5 / 2.25 | 9.5 |
| BIDMC | **0.346** | 0.472 | 2.5 / **15.0** | 13.0 |
| **Mean (12)** | **0.600** | **0.657** | 1.4 / 6.7 | 8.5 |

- **BIDMC fails:** Case09 0.008 and Case12 0.000. nnU-Net sees (almost) no prostate there (22 missed slices each; on Case12 its search window covers 0% of the gland). Single folds see a little (fold 1: 0.278 on Case09, 0.118 on Case12).
- **Elsewhere nnU-Net under-segments:** its outlines sit inside the real gland (figure: BMC Case14/28, BIDMC Case05/06), and it misses end slices (6.7 per scan) rather than adding false ones.
- **It is far more careful than the old U-Net about false slices** (1.4 vs 8.5 per scan): it rarely draws prostate where there is none.
- Fold disagreement is highest where it fails (fold_std 0.38 on BIDMC Case09 vs 0.06–0.09 on good scans): a usable warning signal for C1.

**Gate 1, number 1:** nnU-Net alone 0.600 vs MedSAM with perfect boxes 0.887 → difference **+0.287**, far above the 0.02 rule. **There is a lot of room for MedSAM + search.** Fusion does *not* need to become the main method.

**What it means (honest):**
1. A clear finding for the paper: **the stronger in-domain network (0.916 vs 0.87) generalises worse to new hospitals (0.600 vs 0.657).** That is exactly the case where a frozen foundation model guided by search should help.
2. **But our method needs candidate boxes from the proposer.** Where nnU-Net sees nothing (BIDMC Case09/12), boxes from its ensemble at > 0.5 give the colony nothing to work with. C2's candidate generator must therefore include: each fold's map (fold 1 sees something on both scans), lower thresholds (e.g. 0.1–0.3), a search window that is not limited to the ensemble's extent, and enlarged boxes (nnU-Net's boxes are too small where it under-segments). These choices are made on development scans only.
3. The fair MedSAM2 version (B3) uses nnU-Net's box on the middle slice, so it will also fail on BIDMC Case12; same information for both methods.

**Next:** run B3 again with this finished B1 output attached (fair version, about 5 min), then the Gate 1 decision.

---

## 25. 3 Dec 2026: B3 fair version: MedSAM2 with nnU-Net's box 0.666

**What:** B3 notebook run again with the finished B1 output attached (`B1 output … complete: True | folds: [0, 1, 2, 3, 4]`). File: `prostate/v1.1/results/v11_b3_fair_results.ipynb`. 1.9 min. The true-box numbers reproduced exactly (0.836).

**Result (12 development scans):**

| Method | Dice | false / missed slices |
| --- | --- | --- |
| MedSAM, perfect box on every slice (Phase 2) | 0.887 | — |
| MedSAM2, true box on one slice | 0.836 | 6.75 / 0.17 |
| Our method, Phase 2 (old U-Net) | 0.700 | — |
| MedSAM "best box" per slice, Phase 2 (old U-Net) | 0.667 | — |
| **MedSAM2, nnU-Net box on one slice (fair)** | **0.666** | 7.82 / 1.91 |
| nnU-Net alone | 0.600 | 1.42 / 6.67 |

- Per hospital (fair MedSAM2 / nnU-Net alone): HK 0.824 / 0.798, BMC 0.780 / 0.655, **BIDMC 0.394 / 0.346**.
- **The two BIDMC failures come from the proposer:** on Case12 nnU-Net sees nothing, so there is no box ("no target found"); on Case09 nnU-Net's largest blob is a false detection on slice 46, outside the gland, so MedSAM2 is prompted on a slice without prostate → Dice 0.
- **On the 10 scans where nnU-Net finds the prostate**, its middle-slice box is almost as good as the true box: fair MedSAM2 **0.799** vs true box 0.826 (nnU-Net alone 0.719 on those 10).
- MedSAM2 again overshoots the gland ends: 7.8 false slices per scan.

**What it means:** MedSAM2's quality is limited by (1) the proposer finding the prostate at all and (2) not knowing where the gland ends. With one box it cannot recover from a proposer miss; our per-slice search can, in principle, if C2 supplies candidates from the folds / lower thresholds.

---

## 26. 3 Dec 2026: Gate 1 outcome (rules fixed in `WORK_PLAN.md` before the results)

| Gate 1 rule | Result | Outcome |
| --- | --- | --- |
| nnU-Net alone ≥ MedSAM perfect boxes − 0.02 → little room for MedSAM + search | 0.600 vs 0.887 (gap 0.287) | **Not triggered: plenty of room.** Fusion does not become the main method |
| Touching organs overlap clearly and MedSAM Dice on them usable (≥ about 0.75) | B2: pancreas–duodenum 17.5% overlap; pancreas 0.86, stomach 0.95 | **Triggered: competing colonies are a real contribution** (Phase D high priority) |
| Neither of the two above → analysis paper | — | Not triggered |
| MedSAM2 clearly beats MedSAM alone → MedSAM2 becomes the bar | Fair MedSAM2 0.666 vs MedSAM best box (Phase 2, old U-Net) 0.667 and our Phase 2 method 0.700 | **Not clearly.** MedSAM2 is still reported as a baseline in every table. Caveat: the Phase 2 numbers used the old U-Net; the like-for-like comparison (same nnU-Net candidates) comes in C6 |

**Gate 1 result: method-paper path; go to Phase C.** Priorities from the evidence:
1. **C2 (candidates) first, together with C1:** where nnU-Net misses or under-segments, the colony needs candidates from each fold's map, lower thresholds, a wider search window and enlarged boxes. Otherwise it inherits the BIDMC failures.
2. **C1 (learned score + presence model):** both our method and MedSAM2 lose most at the gland ends.
3. **Open decisions for the user:** short plan vs long plan; whether to bring back MedSAM2 plug-in mode (the colony chooses MedSAM2's keyframes and where it stops).

**Gate 1 explained in plain words:** `docs/GATE1_DECISION.md` (3 Dec 2026).

---

## 27. 3 Dec 2026: C1 + C2 notebook built (wider candidates + learned score)

**What:** `prostate/v1.1/notebooks/v11_c1c2_candidates_score.ipynb`. Uses only RUNMC (training the score) and the 12 development scans (checks). No held-out scan. No colony yet (that is C6).

**C2, candidates (settings fixed before running):**
- **Search window:** slices where any nnU-Net map (ensemble or any fold) > 0.1, plus 3 slices each side. **Whole scan** if nnU-Net sees nothing (BIDMC Case12).
- **Boxes from each map:** ensemble and each of the 5 folds' maps on test scans; the out-of-fold map on RUNMC. Thresholds 0.5 / **0.1** / 0.3 / 0.7, margins 0 / 6 px, plus the 0.5 box **enlarged by 20%** on each side; at most 5 per map.
- **Two location boxes per slice:** the median RUNMC prostate box (centre as a fraction of the image, size in mm; middle third of each gland), at 1.0× and 1.4×.
- At most 12 boxes per slice. MedSAM's 3 masks per box were dropped: it would break Phase 2's one-mask-per-box mask bank, which C6's optimisers rely on.

**C1, learned score:**
- **Quality model:** gradient boosting predicting each outline's slice Dice. Features: MedSAM stability/IoU, area, pieces, box size/aspect/fill, nnU-Net agreement inside and outside the outline, slice position relative to nnU-Net's prostate slices, best overlap with neighbouring slices.
- **Presence model:** gradient boosting predicting P(prostate on slice) from slice features.
- **Training:** both trained on the **30 RUNMC scans** with B1's out-of-fold maps. 5-fold CV grouped by scan gives honest predictions; the final models are fitted on all 30.
- The box's origin is **not** a feature, so the model judges the outline itself. The planned fold-disagreement feature is dropped: RUNMC scans have only one honest map each.
- **New score:** outline = P(prostate) × predicted Dice; "no object" = 1 − P(prostate); plus λs × smoothness, with κ for "no object" transitions. **λs and κ are chosen on RUNMC only** (DP 3D Dice with the CV predictions). The shape term's weight is left to C6.

**Checks on the 12 development scans:**
- C2: perfect choice among the new candidates, also by source (main map / folds / location) vs Phase 2's 0.773 and the 0.887 ceiling.
- C1: model R²/Spearman (vs MedSAM stability), presence AUC; DP and best box with the old and the new score on the same candidates, also **without the location boxes** (`_maps_only`); perfect-wins count (Phase 2: 0/74); score-vs-Dice Spearman on 200 perturbed paths (all / top 20); presence accuracy at the gland's ends vs the old "no object" rule.

**Verified before handoff:**
- The search code is copied from Phase 2 Step 5 (DP, mask bank, terms, MedSAM decoder; ran on Kaggle).
- Data loader and development list as in B1/B3, with the same assertion.
- B1 output names (`oof_prob`, `ens_prob`, `fold_prob/<k>`, `emb_runmc`, `splits_final.json`, `v11_step1_info.json` with `complete`) taken from B1's code.
- Phase 2 Step 1 output (`step1_info.json` with `priors`, `emb/`, the MedSAM checkpoint) from Step 1's and Step 5's code and from B1's run, which loaded the checkpoint from `nic-ph2-step1`.
- B1's RUNMC embeddings use the same format as Phase 2's (half precision, same preprocessing; read in B1's code).
- Two MedSAM true-box sanity checks (one Phase 2 embedding, one B1 embedding) stop the notebook if they fail.
- **Local end-to-end run** of every cell after the MedSAM cell on synthetic scans with a stand-in MedSAM: all cells run (9 s), all files are written, the whole-scan fallback and location boxes appear where expected.

**What the synthetic test also showed (to watch on real data):**
1. With the old score, the identical location boxes can win on slices without prostate (perfectly "smooth"); hence the `_maps_only` variant.
2. **Main risk of C1:** the models learn on RUNMC, where nnU-Net's maps are excellent; at new hospitals the maps are worse, and a score that leans on nnU-Net agreement may not transfer. The development check (quality R² and Spearman on development vs RUNMC, perfect wins) will show it. If it fails, reduce the weight of nnU-Net-based features or train on deliberately degraded maps.

**Not verifiable before Kaggle:** real MedSAM outlines for the new boxes, run time (expected 30–60 min).

**B4 timing:** Prostate158 preparation is built next, to run on Kaggle while the C1 + C2 results are read (about 5–6 Dec, before E1).

**C1 and C2 explained in plain words:** `docs/C1_C2_EXPLAINED.md` (3 Dec 2026).
