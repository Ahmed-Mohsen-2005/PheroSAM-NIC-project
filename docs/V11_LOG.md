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

---

## 28. 3 Dec 2026: C1 + C2 results: the new boxes help where nnU-Net fails; the learned score works at RUNMC but does not transfer

**What:** first run of the C1 + C2 notebook. File: `prostate/v1.1/results/v11_c1c2_results.ipynb`. **It ran on CPU** (no GPU was selected): 15.0 min, results unaffected; C6 will need the GPU. Checks passed: MedSAM true-box sanity 0.954 (Phase 2 embeddings) and 0.878 (B1 embeddings; same scan and value as in B1). The typical RUNMC prostate box is centred at (0.48, 0.50) of the image, 45 × 53 mm.

**C2 (candidates), 12 development scans:**
- The new window covers **100% of the gland on every development scan** (with nnU-Net's ensemble alone, BIDMC Case12 was 0%). No scan needed the whole-scan fallback, because the fold maps at 0.1 see something everywhere. On average 6.9 candidates per slice (RUNMC 4.4).
- **Perfect choice 0.771** (Phase 2 candidates with the old U-Net: 0.773; ceiling 0.887). With the ensemble map's boxes only it would be about 0.740.
- The gain is all at BIDMC: perfect choice 0.570 (ensemble only) → **0.674**; **BIDMC Case12 0.152 → 0.473** (location boxes chosen on 19 slices), **Case09 0.407 → 0.529** (fold boxes). HK and BMC do not change.
- On some scans the per-slice perfect choice with all candidates is slightly below the ensemble-only one (e.g. BMC Case14 0.586 vs 0.629): it picks the best slice Dice per slice, which is not exactly the best 3D Dice. Minor.
- **A candidate gap remains:** 0.771 vs 0.887.

**C1 (learned score):**

| | RUNMC (cross-validated) | development scans |
| --- | --- | --- |
| Quality model R² / Spearman | 0.813 / **0.890** | 0.610 / **0.748** |
| MedSAM stability Spearman (old confidence) | 0.741 | 0.668 |
| Presence AUC | 0.951 | 0.872 |
| **DP 3D Dice, new score** | **0.892** | 0.627 |
| **DP 3D Dice, old score** (same candidates) | 0.761 | 0.552 |

- **In-domain the learned score is a big step up:** DP 0.761 → **0.892** on RUNMC (honest CV predictions). Chosen weights: λs = 0.5, κ = 0.9.
- **On the development scans it does not reach its goals:**
  - perfect-wins **0/12** (old score 7/12); score-vs-Dice Spearman lower than the old score (top 20: 0.17 vs 0.33);
  - **DP Dice:** old score *without location boxes* **0.683** (best), new score 0.627, new without location boxes 0.619, old score with location boxes 0.552;
  - the new score almost never draws false slices (0.75 per scan) but **misses many** (6.9 per scan). It is too cautious on new hospitals: **BIDMC Case09 → 0.000** (26 missed slices), BIDMC Case12 0.213.
  - Presence at the gland's ends: better inside the gland's end slices (0.60 vs 0.36 correct) but worse beyond the ends (0.78 vs 0.95).
- **Why (diagnosis):** the most important features of both models are nnU-Net-based (`slice_mass_rel`, `p_frac50`, `p_in`, `p_out_box`). At RUNMC nnU-Net's maps are excellent, so "trust nnU-Net's strength" is right. At BIDMC/BMC nnU-Net is weak and under-confident, so the models conclude "no prostate" or "bad outline" where there is a good one (figure: many good outlines with predicted Dice near 0.1). **This is exactly the risk named before the run** (entry 27, `C1_C2_EXPLAINED.md` §6).
- **The old score falls for the location boxes** as feared: 6.1 false slices per scan with them vs 1.3 without.

**What it means:**
1. C2's map boxes are useful; the location boxes only help with a score that can reject them on empty slices.
2. **Best so far on the development scans: DP with the old score and the map boxes, 0.683.** That is above nnU-Net alone (0.600) and fair MedSAM2 (0.666), but not above Phase 2's DP / colony with the old U-Net (0.698 / 0.700).
3. The learned score must stop depending on nnU-Net's **absolute** confidence, which shifts between hospitals. Fallbacks named in advance: (a) scan-relative nnU-Net features (each slice compared with the scan's own strongest slice, so a generally weaker map does not look like "no prostate"); (b) training on deliberately weakened RUNMC maps; (c) fewer nnU-Net features.
4. For the paper this is also a finding: a label-free quality score learned at one hospital inherits the proposer's hospital shift (RUNMC +0.131 Dice over the old score; new hospitals −0.056).

**Next:** decision with the user: build C1 v2 with fallbacks (a)+(b) as one more short run (about 15 min, GPU), comparing against "old score + map boxes" on the development scans with a rule fixed beforehand; then C6.

---

## 29. 3 Dec 2026: C1 v2 notebook built (a learned score that should survive the hospital shift)

**What:** `prostate/v1.1/notebooks/v11_c1v2_learned_score.ipynb`. Same candidates as C1 + C2 (unchanged), same inputs. Fixes the problem found in entry 28: the learned score leaned on nnU-Net's absolute confidence, which drops at new hospitals.

**Two fixes (the fallbacks named before the first run):**
1. **Scan-relative nnU-Net features:**
   - probability inside/outside the outline and the slice maximum, divided by the scan's strongest nnU-Net value (`pmax`, at least 0.05);
   - slice mass divided by the scan's largest slice mass;
   - the share of the outline above 0.5 × `pmax`;
   - position relative to the slices where nnU-Net > 0.5 × `pmax`.

   nnU-Net's absolute values are not used. MedSAM and shape features are unchanged.
2. **Training on weakened maps:** each RUNMC scan also gets 2 weakened copies of its out-of-fold map, with their own boxes and outlines:
   - confidence × U(0.2, 0.7), raised to U(1, 2);
   - grey erosion with a 3–9 px window (smaller outlines);
   - 0–3 end slices removed at each end.

   Training only; a scan and its copies always sit in the same cross-validation part.

**Compared in one run (DP on the 12 development scans, same candidates):**
- old score;
- v1 (absolute features, as in the first run);
- v2a (relative features);
- v2b (relative + weakened training);

each with and without the location boxes. Each learned score's λs and κ are chosen on RUNMC only, as before.

**Choice rule (written before running):** the configuration with the best mean development DP Dice goes to C6; within 0.005 of it, the simpler one wins (old before learned; without location boxes before with).

**Verified before handoff:**
- Sections 0–3 are the C1 + C2 notebook's code, rebuilt from the committed notebook (exact round trip checked). The only changes: output folder, new settings, `weaken`, the scan-relative values in `VolumeProblemV11`, and the stored-prediction fallback now uses a DataFrame with named features.
- Local end-to-end run of every cell after the MedSAM cell on synthetic scans (14 s): all 8 configurations, the choice rule, the presence-at-the-ends table, the figure and all files work.

**To check on Kaggle:** that the GPU is on (the first run used the CPU); expected 25–45 min on the GPU (90 volumes: 30 RUNMC + 60 weakened copies + 12 development, minus decoding already cached per volume).

**Next:** user runs it; read the results; apply the choice rule; then C6.

---

## 30. 4 Dec 2026: C1 v2 results: better outline ranking, but not a better 3D result; choice rule → old score + map boxes for C6

**What:** C1 v2 run on the GPU (3.6 min). File: `prostate/v1.1/results/v11_c1v2_results.ipynb`. Sanity checks identical to the first run (0.954 / 0.878). The weakened RUNMC copies behaved as designed: absolute nnU-Net probability inside the outlines dropped to 0.325 (development scans 0.439, real RUNMC 0.693), the relative value stayed at 0.637.

**Outline ranking (quality model, Spearman with the true slice Dice on the development scans):**

| | v1 | v2a | v2b | MedSAM stability (old) |
| --- | --- | --- | --- | --- |
| Spearman | 0.748 | 0.778 | **0.809** | 0.668 |
| R² | 0.610 | 0.671 | **0.703** | — |

At RUNMC all three stay at about 0.89 Spearman, and DP reaches 0.896–0.901 vs 0.761 with the old score.

**3D result (DP's answer, 12 development scans):**

| Configuration | DP Dice | false / missed slices |
| --- | --- | --- |
| **old score, without location boxes** | **0.683** | 1.3 / 5.3 |
| learned v2b, without location boxes | 0.671 | 1.6 / 5.5 |
| learned v2a, without / with location boxes | 0.652 / 0.651 | — |
| learned v2b, with location boxes | 0.650 | 2.2 / 4.8 |
| learned v1, with / without location boxes | 0.642 / 0.630 | — |
| old score, with location boxes | 0.552 | 6.1 / 0.8 |

- v2b is better than the old score at **BMC** (0.736 vs 0.685) and equal at HK (0.828 vs 0.827). On the 10 scans where nnU-Net does not fail it is slightly better on average (0.771 vs 0.753; better on 5 of 10).
- **It loses on the two scans where nnU-Net nearly fails:** BIDMC Case09 0.179 vs 0.458, Case12 0.163 vs 0.212. There the learned scores still trust weak nnU-Net evidence too little or too much; the old score's simpler rule does better.
- Presence at the gland's ends, v2b vs the old rule: much better on the gland's own end slices (0.847 vs 0.361 correct) but much worse just beyond them (0.559 vs 0.949). v2b moved from "too cautious" (v1) to "draws a bit too far".
- **Choice rule (fixed beforehand): best mean DP Dice = old score without location boxes, 0.683 → this configuration goes to C6.**

**A flaw in one check (my mistake):** "perfect wins" (perfect choice scores ≥ DP's answer) is structurally 0 for the learned scores. They have no global term (agree = shape = 0), so DP finds their exact maximum and the perfect choice can only tie. The old score has a global term (agree), so there the check is meaningful (7/12). For the learned scores, the outline ranking (Spearman) and the DP Dice are the valid measures. The check must be redefined before it is used again (e.g. the rank of the perfect choice among the perturbed paths).

**What it means (honest):**
1. **C1's goal is only half met.** The learned score ranks individual outlines clearly better than MedSAM's own confidence (0.809 vs 0.668), and at the training hospital it is a large gain. But turned into a 3D choice at new hospitals, it does not beat the old score: −0.012 on average, driven by the two scans where nnU-Net fails.
2. **Best on the development scans so far: 0.683** (DP, old score, C2's map boxes). That is above nnU-Net alone (0.600) and fair MedSAM2 (0.666), but still below Phase 2's DP / colony with the old U-Net (0.698 / 0.700). The main reason is the proposer: nnU-Net generalises worse than the old U-Net (0.600 vs 0.657).
3. For the paper (RQ5): a learned label-free score ranks outlines better and transfers better with scan-relative features and weakened-map training (Spearman 0.748 → 0.809), but its advantage disappears where the proposer fails. That is an honest, reportable finding.

**Next (proposed to the user):**
1. **C6** with the chosen configuration (old score, map boxes): the colony and every baseline on the development scans → Gate 2. Learned v2b runs as an extra arm (for RQ5), clearly marked as not chosen.
2. Add the old U-Net's boxes as an extra candidate source (backup named in `GATE1_DECISION.md` §7): it is weaker at home but stronger than nnU-Net at new hospitals (0.657 vs 0.600) and found something on both failed BIDMC scans. It needs no training for the old score.

---

## 31. 4 Dec 2026: quick review: what else can be done (no new run; from results we already have)

**1. Our method and MedSAM2 fail on different scans (new finding; per-scan numbers from entries 25 and 28):**

| Scan | ours (DP, old score, map boxes) | best possible with our boxes | fair MedSAM2 |
| --- | --- | --- | --- |
| BIDMC Case09 | **0.458** | 0.529 | 0.000 |
| BIDMC Case12 | **0.212** | 0.473 | 0.000 |
| BMC Case28 | 0.453 | 0.642 | **0.775** |
| BMC Case14 | 0.584 | 0.586 | **0.648** |
| HK Case42 | 0.863 | 0.881 | **0.920** |

- Where the proposer fails (BIDMC Case09/12), MedSAM2 gets no usable box and scores 0, while our per-slice search still finds part of the gland.
- Where nnU-Net finds the gland but under-segments (BMC Case28/14, HK Case42), MedSAM2's propagation from one box gives a **better outline than any combination of our candidates** (it beats our best possible on 3 scans).
- Taking the better of the two per scan would give **0.735** (ours 0.683, MedSAM2 0.666).

→ **Biggest opportunity: add MedSAM2's propagated outlines (and their boxes, decoded by MedSAM) as extra candidates in our slice graph.** The colony then chooses, slice by slice, between MedSAM outlines and MedSAM2 outlines, scored by the same label-free score. This is the proposal's contribution 5 (the colony as a layer on top of any promptable model, "MedSAM2 plug-in mode") in its simplest form, and the evidence now supports it. MedSAM2 runs in about 2 s per scan (B3), so this is cheap. Fair comparison: MedSAM2 alone stays a baseline.

**2. Missed end slices:** with the old score and map boxes, DP misses 5.3 gland slices per scan (of 17.8). On many end slices no map box exists, so only "no object" is possible, and nudging cannot help (it only moves existing boxes). → **Neighbour boxes:** a box made from a candidate outline on the next slice (its bounding box + margin), so good outlines can reach slices where the proposer is silent. Two-pass candidate building; cheap.

**3. Old U-Net boxes as an extra source** (backup in `GATE1_DECISION.md` §7): stronger than nnU-Net at new hospitals (0.657 vs 0.600) and sees something on both failed BIDMC scans. No training needed with the old score.

**4. Mixing the two judges:** the old "no object" rule is right just beyond the gland's ends (0.95 vs 0.56 for v2b), while v2b rates outlines better (Spearman 0.81 vs 0.67) and gets the gland's own end slices right (0.85 vs 0.36). A mixed score (v2b's outline quality, the old rule's "no object" value) combines them.

**5. Already planned for C6:** box nudging (±15%, and test ±25%) and the global shape term, which only the colony can use.

**6. Process:**
- (a) Replace the "perfect wins" check (invalid for scores without a global term, entry 30) with the rank of the perfect choice among perturbed paths.
- (b) Keep the number of configurations compared on the 12 development scans small, with the choice rule written before running, because many variants on 12 scans risk fitting noise. The final test (E1, held-out) protects the paper's numbers.
- (c) Time: 8 days to the deadline. C6 must go to Kaggle by about 5 Dec.

**Proposed C6 design:**
- **Candidate sets:** (i) the current map boxes; (ii) map boxes + neighbour boxes + old U-Net boxes + MedSAM2 outlines.
- **Judges:** old; mixed.
- **Search:** DP and the colony (MMAS + DP seed + nudging + shape term, weight chosen at RUNMC).
- **Baselines on the chosen setting:** GA, PSO, simulated annealing, MedSAM2 alone, nnU-Net alone, MedSAM best box.
- **Gate 2 rule as in `WORK_PLAN.md`.**

---

## 32. 4 Dec 2026: C6 notebook built (first colony run with the v1.1 parts; Gate 2)

**What:** `prostate/v1.1/notebooks/v11_c6_dev_comparison.ipynb`, on the 12 development scans only. Inputs: B1 output, `nic-ph2-step1`, C1 v2 output (for the mixed judge).

**Pass A, which candidates and which judge** (DP + our colony with 3 seeds, each combination):
- **Candidates C2:** C1 v2's chosen candidates (ensemble and fold boxes, thresholds 0.5 / 0.1 / 0.3 / 0.7, enlarged boxes; no location boxes).
- **Candidates C2+:** C2 plus
  - the **old U-Net's boxes** (Phase 2 map, same box rule);
  - **MedSAM2's outline** on each slice (fair version as in B3: nnU-Net box on the middle slice; the outline is a candidate as it is, its confidence computed from MedSAM2's logits like MedSAM's stability) and its bounding box decoded by MedSAM;
  - **neighbour boxes:** the bounding box + 4 px of the 2 most confident outlines on each neighbouring slice, from the first-pass outlines only, added while a slice has fewer than 16 candidates.

  C2 and C2+ share the window and the C2 boxes. C2 just switches the new sources off.
- **Judges:** old (Phase 2 frozen score); mixed (the same score with C1 v2's v2b learned outline quality instead of MedSAM's stability; "no object" keeps the old rule).
- **Choice rule (fixed):** best mean colony Dice; within 0.005 the simpler wins (C2 before C2+, old before mixed).
- **Sanity line:** DP with the old judge on C2 must reproduce C1 v2's 0.683.

**Pass B, every method on the chosen setting** (600 evaluations each, 3 seeds for stochastic ones): best box, DP, random search, GA, PSO, simulated annealing, MMAS without nudging, Ant System (+ DP seed, nudging), ours (MMAS + DP seed + nudging; Phase 2 frozen settings, ±15% nudges).
- **References:** nnU-Net alone, MedSAM with nnU-Net's box on every slice (the simplest automatic pipeline), MedSAM2 alone (fair), perfect choice.
- **Statistics:** paired Wilcoxon of ours vs each method over the 12 scans, Holm-corrected (low power; development numbers only).
- **Gate 2 (`WORK_PLAN.md`):** ours ≥ MedSAM + nnU-Net box per slice + 0.02 **and** ours > DP.

**Not included (decided for time):** the global shape term (Phase 2 Step 7 found no effect; weight stays 0), larger nudges (±25%), location boxes.

**Verified before handoff:**
- Sections 0–4 come from the C1 v2 notebook, rebuilt from the committed file. Changes: output folder, MedSAM2 install/clone, settings, `get_vol` now also returns `img255` and the old U-Net map.
- The search methods are copied unchanged from Phase 2 Step 5 (ran on Kaggle).
- The MedSAM2 code is copied from B3 (ran on Kaggle twice), with an added per-slice confidence.
- The old U-Net maps' location (`step1/prob/<site>_<case>.npy`) comes from Phase 2 Step 1's code and from B1, which read them.
- Local end-to-end run on synthetic scans with stand-ins for MedSAM, MedSAM2 and the C1 v2 model: both passes, all 9 methods, the statistics, Gate 2 and all files work (3.4 min on CPU). It showed a slice can hold 17 candidates, because the cap of 16 only limits neighbour boxes; harmless, comment corrected.

**To watch on Kaggle:** GPU on; expected about 1–1.5 h (random search and PSO need the most MedSAM calls); whether the sanity line reproduces 0.683.

**Audit against the proposal and the work plans:** `docs/AUDIT_V11.md` (4 Dec 2026).

**Future project ideas with MedSAM2 recorded:** `docs/FUTURE_IDEAS_MEDSAM2.md` (4 Dec 2026): (1) plug-in mode, the colony chooses MedSAM2's keyframes; (2) combining MedSAM and MedSAM2 slice by slice (simple form in C6); (3) semi-automatic segmentation from one doctor box.

---

## 33. 4 Dec 2026: C6 results: our method is the best of all methods on the development scans; Gate 2 passed

**What:** C6 on the GPU, 93.5 min. File: `prostate/v1.1/results/v11_c6_results.ipynb`. Mixed judge loaded (C1 v2 v2b, 18 features). MedSAM2 loaded (same checkpoint and code as B3). **Sanity line reproduced exactly:** DP with the old judge on C2 = 0.683, as C1 v2 reported.

**Pass A (mean 3D Dice, 12 development scans; colony = 3 seeds):**

| Candidates | Judge | DP | ours (colony) | false / missed slices (ours) |
| --- | --- | --- | --- | --- |
| C2 | old | 0.683 | 0.657 | 1.4 / 5.3 |
| C2 | mixed | 0.634 | 0.630 | 0.8 / 7.4 |
| **C2+** | **old** | **0.729** | **0.741** | 5.3 / 1.5 |
| C2+ | mixed | 0.673 | 0.647 | 0.8 / 7.2 |

- **Perfect choice: C2 0.775 → C2+ 0.885** (ceiling: MedSAM with a perfect box on every slice, 0.887). With the old U-Net boxes, MedSAM2's outlines and the neighbour boxes, **the right outline now exists on almost every slice: the candidate gap is essentially closed.** Largest gains: BMC Case14 0.651 → 0.947, BMC Case28 0.727 → 0.925, BIDMC Case09 0.586 → 0.832, BIDMC Case12 0.231 → 0.536.
- The mixed judge is worse with both candidate sets: it misses about 7 slices per scan.
- **Choice rule → C2+ with the old judge** (0.741; nothing within 0.005).

**Pass B (C2+, old judge; 600 evaluations each; 3 seeds for stochastic methods):**

| Method | Dice | ours minus it | ours better on | Holm p |
| --- | --- | --- | --- | --- |
| perfect choice (upper bound) | 0.885 | −0.144 | 0/12 | — |
| **ours (MMAS + DP seed + nudging)** | **0.741** | — | — | — |
| MMAS without nudging | 0.740 | +0.001 | 2/12 | 1.00 |
| Ant System (+ DP seed, nudging) | 0.730 | +0.011 | 3/12 | 1.00 |
| DP | 0.729 | +0.012 | 2/12 | 1.00 |
| GA | 0.699 | +0.042 | 10/12 | 0.39 |
| best box | 0.698 | +0.044 | 10/12 | 0.37 |
| simulated annealing | 0.694 | +0.047 | 10/12 | 0.38 |
| MedSAM2 alone (fair) | 0.666 | +0.075 | 7/12 | 0.93 |
| PSO | 0.644 | +0.097 | 12/12 | 0.006 |
| random search | 0.638 | +0.103 | 12/12 | 0.006 |
| nnU-Net alone | 0.600 | +0.142 | 11/12 | 0.012 |
| MedSAM + nnU-Net box per slice | 0.542 | +0.199 | 12/12 | 0.006 |

- Per hospital (ours): HK 0.875, BMC 0.803, BIDMC 0.545 (BIDMC Case09 0.458, Case12 0.291).
- **Gate 2: ours 0.741 ≥ 0.542 + 0.02 = 0.562 and > DP 0.729 → PASSED → go to the final test (E1).**

**What it means (honest):**
1. **First clear win of v1.1:** ours 0.741 is the best of all methods. It is above Phase 2's 0.700, fair MedSAM2 (0.666), nnU-Net alone (0.600) and the simplest MedSAM pipeline (0.542).
2. **Where the gain comes from:** mostly the **candidates**. DP 0.683 (C2) → 0.729 (C2+) = +0.046, driven by combining MedSAM with MedSAM2's outlines, the old U-Net and neighbour boxes. The colony adds +0.012 over DP on top. This supports idea 2 of `FUTURE_IDEAS_MEDSAM2.md`: the per-slice search over the outputs of two foundation models recovers where either fails alone.
3. **"Why ants and not DP?" is still weak:** ours vs DP +0.012 and vs MMAS without nudging +0.001, both not significant, and better on only 2 scans (mostly ties). Nudging adds almost nothing here, because the candidates already contain near-perfect outlines. Same as Phase 2: the colony is best, but by small margins over the DP family.
4. **The bottleneck has moved:** the candidate gap is closed (0.885 vs 0.887), so **almost all the remaining loss is selection by the label-free score** (0.885 → 0.741 = 0.144). The old judge now draws too far: 5.3 false slices per scan (MedSAM2's outlines run past the gland's ends). Improving the judge at the ends is the clearest next lever.
5. **Statistics:** 12 scans give little power. Only the differences against PSO, random search, nnU-Net alone and MedSAM + nnU-Net box are significant after Holm. Several choices were made on these 12 scans (candidate set, judge), so these numbers are optimistic; **the held-out test (E1) gives the real numbers.**
6. **Run time:** pass B took 71.5 min for 12 scans (PSO 34 s and random search 67 s per run: thousands of MedSAM calls). E1 on 74 held-out scans plus Prostate158 needs a plan: split over several Kaggle runs, or fewer seeds for the slowest baselines (same budget, as in Phase 2).

**Next:** B4 (Prostate158 preparation, including nnU-Net, old U-Net and MedSAM inputs), then E1 with the frozen C6 setting (C2+, old judge, Phase 2 search settings), adding HD95, slice jumps and candidate recall (`AUDIT_V11.md` §1.5).

**Progress report up to C6 and Gate 2:** `docs/PROGRESS_REPORT_V11.md` (4 Dec 2026).

---

## 34. 4 Dec 2026: B4 notebook built (Prostate158, the clean prostate test set)

**What:** `prostate/v1.1/notebooks/v11_b4_prostate158.ipynb`. Prepares Prostate158 for the final test (E1) exactly like our other test scans. **No Prostate158 result is looked at** (rule of entry 5: all 158 exams held-out, evaluated once in E1).

**Verified on the real data before writing any code** (official Zenodo records read on 4 Dec, then the archives' tables of contents and one train and one test exam read directly from the archives with range requests):
- **Archives:** `prostate158_train.zip` (record 6481141, 2,779,077,552 bytes, md5 a0d5361b…) and `prostate158_test.zip` (record 6592345, 202,851,041 bytes, md5 403b3736…); open access, no login.
- **Layout:** `prostate158_train/train/<id>/` (139 exams, ids 020–158) and `prostate158_test/test/<id>/` (19 exams, ids 001–019); `t2.nii.gz` and `t2_anatomy_reader1.nii.gz` in every exam (the test set also has reader 2).
- **Splits:** `train.csv` (119), `valid.csv` (20), `test.csv` (19); column `ID` (integer) plus file columns. **158 exams in total.**
- **Images:** `(H, W, slices)` with slices last; 0.40–0.47 mm in-plane, 3.0–3.15 mm thick; axis codes LPS.
- **Labels:** values 0 / 1 / 2 (background and the two zones), same geometry as the T2 image.
- On test exam 001 the two readers' whole glands agree at Dice 0.886 (inter-reader reference; not a result of ours).

**What the notebook does:**
1. Downloads both archives and checks Zenodo's md5.
2. Extracts T2 + reader-1 zone labels and builds the **whole gland = zone label > 0**.
3. **Turns every exam into RUNMC's orientation**, image and mask together. It prints the orientation of every hospital, and the reference is the most common at RUNMC. Reason: nnU-Net and the old U-Net learned from RUNMC files without reorientation.
4. Writes nnU-Net's input files with **B1's `write_case`**.
5. Runs the **5 B1 nnU-Net models** (B1's prediction command) and saves the fold maps and their average, mapped back with **B1's `to_ours`**.
6. **Orientation check** as pass/fail only (ensemble Dice > 0.3; the value is not printed, to avoid looking at test results).
7. Runs the **old U-Net** (Phase 2 Step 1's code and `proposer_unet.pt`).
8. Computes **MedSAM embeddings** (B1's preprocessing).
9. Writes `p158_cases.csv` (exam, official split, orientation before/after, shape) and an info file.

**Verified before handoff:**
- Loader, `write_case`, `to_ours`, MedSAM loading and preprocessing copied verbatim from B1 (ran on Kaggle); the old U-Net code copied verbatim from Phase 2 Step 1.
- **Local test on the real Prostate158 files (2 exams × 3 target orientations: LPS, RAS, LAS):** after reorientation image and mask stay aligned and keep every gland voxel; a nnU-Net output read in nnU-Net's own axis order and mapped back with `to_ours` equals our mask exactly.

**Not verifiable before Kaggle:** that `nnUNetv2_predict` reads B1's models from the read-only input folder (the same command worked in B1 run 4, from B1's own folder); run time (about 1.5–2.5 h); output size (about 12–14 GB, under Kaggle's 20 GB).

**Planning note for E1:** C6's pass B took about 6 min per scan with every method. E1 has 74 held-out + 158 Prostate158 = 232 scans, so it needs splitting over several Kaggle runs (by hospital / by Prostate158 half), or one seed for the slowest baselines (PSO, random search).

### 35. B4 first run failed: no GPU attached (4 Dec 2026)

**What happened:** the first Kaggle run of `v11_b4_prostate158.ipynb` ran **without a GPU** (`nvidia-smi: command not found`, torch `2.11.0+cpu`, device cpu). Saved as `prostate/v1.1/results/v1-1-taskb4.ipynb`.

**What worked (so the code is right up to there):**
- RUNMC orientation read: every hospital is LPS; the reference is LPS.
- Both Zenodo archives downloaded (16.8 + 1.7 min) and **matched the published md5**.
- 158 exams extracted (train 119, valid 20, test 19), all LPS, with no reorientation needed; 158 nnU-Net input files written (slice axis 2 for all).

**Where it stopped:** `nnUNetv2_predict` fold 0 → `RuntimeError: Cannot access accelerator device when none is available`. No Prostate158 result was computed or looked at.

**Fix:** the setup cell used to print only a warning when no GPU was found. It now **stops at once** (`assert torch.cuda.is_available()`) before the download, with instructions to set Accelerator → GPU T4 ×2. If only 1 GPU is present it prints a note and continues (slower). Nothing else changed. Re-run with GPU T4 ×2.

### 36. B4 second run failed: a function used before it was defined (4 Dec 2026)

**What happened:** the second run (the same code as run 1, now with GPU T4 ×2) worked through the **5 nnU-Net models on all 158 exams** (0.59 h). It then stopped at the orientation check: `NameError: name 'dice3d' is not defined`. Result saved over `prostate/v1.1/results/v1-1-taskb4.ipynb`. No Prostate158 result was computed or seen.

**Cause (my mistake):** `dice3d` was defined only in the later sections (old U-Net, MedSAM), after its first use in section 4. My pre-handoff name check tested only whether each name existed somewhere in the notebook, not whether it was defined before use.

**Fix:**
- B1's `dice3d` (verbatim) moved to section 3, before its first use; the two later copies removed.
- Two new checks run on the notebook, both passing: (1) every cell uses only names defined in itself or an earlier cell; (2) every top-level statement, including the functions it calls, uses only names defined before it.
- From now on these order checks are part of the verification before every notebook handoff.

Re-run needed (about 1.5–2.5 h), with this fixed version imported.

### 37. B4 tested end to end before the third run (4 Dec 2026)

Asked by the team: test the notebook, and check that it does exactly what B4 is meant to do.

**1 · Copied code is really unchanged.** Every function was compared, as parsed code, with its source:
- **Identical to B1:** `hours`, `load_case`, `normalize_255`, `write_case`, `to_ours`, `dice3d`, `find_ckpt`, `prep_gpu`.
- **Identical to Phase 2 Step 1:** the loader functions, `UNet2D`, `to_common`, `from_common`, `zscore`, `predict_volume`.
- **Identical to C6:** `find_b1_output`.
- **New:** only `axcodes`, `md5sum`, `write_reoriented`.
- The old U-Net and embedding loops call these exactly as Phase 2 Step 1 / B1 did (same inputs, batch 32 / 4, float16 / half saving).

**2 · Outputs match what C6 (and so E1) reads:**
- `fold_prob/<k>/`, `ens_prob/`, `old_prob/`: float16 (slices, H, W).
- `emb/`: one 256×64×64 embedding per slice; C6 asserts the slice count.
- MedSAM2 is not run here: C6 runs it on the fly from the images, and E1 will do the same.

**3 · Full run on 4 real Prostate158 exams** (test 001 and 002, valid 020, train 024; read from Zenodo by range requests):
- **Run as on Kaggle:** every cell in order, in one namespace, from small archives with the real internal layout.
- **Stand-ins:**
  - numpy versions of the torch layers, which check channel wiring and do the real resizing;
  - a fake MedSAM encoder, which checks a (B, 3, 1024, 1024) input in [0, 1];
  - a fake `nnUNetv2_predict`, which reads with SimpleITK as nnU-Net does and returns the true mask in nnU-Net's array order.
- **Test-only changes:** expect 4 exams instead of 158; the 6-hospital cell only defines its functions (it ran on Kaggle twice).
- **Repeated with reference orientations LPS** (the real one: no turning needed), **RAS, LAS and PIR** (real turning, including a different slice axis).
- **Result: 43 of 43 checks passed in all four:**
  - right ids and the official splits;
  - mask = both zones, every gland voxel kept;
  - image and mask at the same physical place as the originals;
  - all 5 fold maps and the ensemble come back exactly on the true mask;
  - old U-Net maps and embeddings in the right shapes;
  - CSV and info file written; temporary files deleted; "B4 complete" printed.
- **Output size:** 0.3 GB for 4 exams (98 slices), so about 12 GB for all 158.

**Still only testable on Kaggle:** the real networks' outputs, and loading the real old U-Net weights. nnU-Net reading B1's models from the input folder already worked in run 2 (5 folds × 158 exams); the MedSAM loading is B1's code, which ran on Kaggle.

### 38. B4 complete: Prostate158 prepared (4 Dec 2026)

Third run (the fixed and tested notebook, GPU T4 ×2). Saved as `prostate/v1.1/results/v11_b4_results.ipynb`.

- **Setup:** 2 × Tesla T4; nnunetv2 2.8.1; inputs `v1-1-taskb1` (B1 complete) and `nic-ph2-step1`.
- **Orientation:** every hospital LPS, so the reference is LPS. All 158 Prostate158 exams were already LPS (no turning needed); slice axis 2 for all.
- **Download:** both Zenodo archives (13.2 + 1.5 min) **matched the published md5**. Exams: train 119, valid 20, test 19 = **158**, all held-out.
- **nnU-Net:** 5 B1 models on all 158 exams (0.63 h). The **orientation check passed** (pass/fail only; no value printed).
- **Old U-Net:** maps for all 158 exams.
- **MedSAM:** checkpoint sha256 34b34b78… (the same as in every earlier step); embeddings for 158 exams, **4,029 slices**, in 32 min.
- **Output:** 14.4 GB (estimate was about 12 GB; under Kaggle's 20 GB); 1.19 h in total.

No Prostate158 accuracy was computed or looked at. The test set stays unused until E1.

**Next: E1**, the final test on 74 held-out scans + 158 Prostate158 exams, with the setting frozen in C6.

### 39. E1 built: the final test, with its rules fixed before running (4 Dec 2026)

**Two notebooks:**
- `prostate/v1.1/notebooks/v11_e1_final_test.ipynb`: runs every method; GPU T4; 4 parts.
- `prostate/v1.1/notebooks/v11_e1_analysis.ipynb`: tables, confidence intervals, Gate 3; CPU; reads the 4 part outputs.

**Test scans (never used for a decision):**
- **Part 1:** the 74 held-out scans (BMC 26, I2CVB 19, UCL 13, HK 8, BIDMC 8).
- **Parts 2–4:** the 158 Prostate158 exams from B4, in groups of 53 / 53 / 52, sorted by exam number.

**Rules fixed before running** (none of them may change after a result is seen):
1. **Setting** frozen in C6: C2+ candidates, old judge, Phase 2 search settings, 600 evaluations per optimiser.
2. **Methods** (C6 pass B): best box, DP, random search, GA, PSO, simulated annealing, MMAS without nudging, Ant System, ours (MMAS + DP seed + nudging). **References:** nnU-Net alone, MedSAM + nnU-Net box per slice ("MedSAM alone", as at Gate 2), MedSAM2 alone (fair), perfect choice C2 / C2+.
3. **Ablations of ours:** without DP seed; with C2 candidates only; with the learned judge (C1 v2 "v2b", the C6 mixed judge), included only if the C1 v2 output is attached.
4. **Seeds:**
   - 3 seeds (0, 1, 2) for every stochastic method, except **random search and PSO: 1 seed (0)**. They took about 75% of C6's time, and 3 seeds would need about 30 GPU hours. Every optimiser still gets the same 600 evaluations.
   - Per scan, results are the mean over seeds.
5. **Measures** (Phase 2 Step 5 code, unchanged): 3D Dice, HD95 (mm), pieces, jumps, false / missed slices, Dice per third of the gland; **candidate recall** = share of prostate slices in the window with a candidate of 2D Dice ≥ 0.7.
   - Also recorded: share of the gland inside the window, window fallback, whether MedSAM2 could start, and the number of candidates per source.
6. **C4 clean-up** (shortened plan): the largest 3D blob, applied to every method's final mask. **Reported next to the raw result as a secondary analysis**; the main table and Gate 3 use the raw masks (the frozen C6 setting).
7. **Statistics, per test set** (held-out and Prostate158 separately):
   - ours − each method per scan, paired bootstrap 95% CI (10,000 resamples, seed 0);
   - Wilcoxon signed-rank with Holm's correction over the 11 comparisons (8 optimisers + 3 references);
   - the ablations as a separate Holm family. Perfect choice is reported as an upper bound only.
8. **Gate 3:** ours − (MedSAM + nnU-Net box per slice) ≥ 0.03 **and** bootstrap CI lower bound > 0, **on each test set separately**. Met on both → method + analysis paper; otherwise → analysis paper (say on which set it was met).
9. **Quality flag (RQ5):** Spearman between ours' label-free score and its true Dice across scans; AUC of the score for spotting failures (Dice < 0.5).
10. **Not in E1** (shortened plan): MedSAM greedy propagation (Phase 2; not in C6), the 3D nnU-Net (cut), doctor corrections (Phase 2 results reused).

**Safety features:**
- **Reproducibility check first** (every part): one development scan (BMC Case12) must give C6's numbers again. DP, nnU-Net and MedSAM + box within 0.01; ours and MedSAM2 within 0.03. The run stops otherwise.
- Results are saved after every scan.
- No new scan is started after 11 h.
- A part that stops can be rerun with its own output attached: finished scans are skipped and their masks kept.
- An error on one scan is recorded and the part is marked "NOT complete".
- The ground truth and 5 masks per scan (ours seed 0, DP, MedSAM2, MedSAM + box, nnU-Net) are saved for figures.

**Verified before handoff:**
- **Copied code:** all 54 functions and classes copied from C6 are identical; `hd95`, `mask_iou`, `volume_metrics` are identical to Phase 2 Step 5. Order checks pass for both notebooks.
- **Full local run of the E1 notebook, top to bottom:**
  - **Data:** made-up 6-hospital data (case names chosen so the development-scan selection reproduces Phase 2's 12 scans exactly) and **the 4 real Prostate158 exams** in B4's output layout.
  - **Stand-ins:** for MedSAM and MedSAM2 only; all search code was real.
  - **Results:**
    - all 17 methods, references and ablations present, with the right number of seeds;
    - each optimiser used exactly 600 evaluations, except MMAS without nudging, which stops early when it stalls (as in C6);
    - all measures recorded; saved masks match the table;
    - a scan where nnU-Net finds nothing (window fallback) and a scan with **no candidate at all** both ran;
    - **resume**, the **time limit** and the **error path** each behaved as designed.
- **Analysis notebook** on made-up results in the real output format:
  - all 4 parts present → full tables and Gate 3 (tested once with the target met, once not met);
  - only part 1 → partial tables, and Gate 3 waits.

**Not testable before Kaggle:** the real MedSAM / MedSAM2 / GPU behaviour (the code is C6's, which ran), and the run time.

**Run time estimate** (from C6's timings, with 1 seed for random search and PSO): about 4–5 min per scan.
- Part 1 about 5–7 h; parts 2–4 about 3.5–4.5 h each; about 17–21 GPU hours in total.

### 40. E1 part 1 complete: the 74 held-out scans (4 Dec 2026)

Run: GPU T4, all inputs attached (including C1 v2, so the learned-judge ablation ran). Saved as `prostate/v1.1/results/v11_e1_part1_results.ipynb`. **74 of 74 scans, no errors, 5.9 h** (286 s per scan).

**Reproducibility check** (BMC Case12, against C6): DP 0.854, nnU-Net 0.824, MedSAM + box 0.742, MedSAM2 0.844, ours 0.843. **All identical to C6.**

**First numbers.** Computed here from the per-scan line the notebook prints: 3 decimals, ours = mean of 3 seeds. The official table, with every method, Holm's correction and the other measures, comes from `v11_e1_analysis.ipynb`.

| Method | Mean Dice | Median | Scans with Dice < 0.5 |
| --- | --- | --- | --- |
| **Ours** | **0.713** | 0.772 | **7** |
| MedSAM2 alone (fair) | 0.719 | 0.804 | 8 |
| DP | 0.700 | 0.764 | 9 |
| nnU-Net alone | 0.618 | 0.708 | 20 |
| MedSAM + nnU-Net box per slice | 0.555 | 0.635 | 24 |

**Ours − each method** (paired bootstrap 95% CI, 74 scans; Wilcoxon p before Holm):

| Comparison | Difference | 95% CI | Ours better / worse on | p |
| --- | --- | --- | --- | --- |
| vs MedSAM + box per slice | **+0.158** | +0.117 to +0.206 | 65 / 9 scans | 1e-10 |
| vs nnU-Net alone | +0.095 | +0.052 to +0.143 | 44 / 30 | 0.0009 |
| vs DP | +0.013 | −0.005 to +0.032 | 28 / 16 | 0.053 |
| vs MedSAM2 | −0.006 | −0.034 to +0.024 | 25 / 48 | 0.11 |

**Per hospital** (ours / DP / MedSAM2 / nnU-Net / MedSAM + box):
- BIDMC 0.490 / 0.450 / 0.422 / 0.312 / 0.280
- BMC 0.761 / 0.765 / 0.760 / 0.690 / 0.626
- HK 0.827 / 0.855 / 0.773 / 0.503 / 0.432
- I2CVB 0.649 / 0.642 / 0.663 / 0.569 / 0.501
- UCL 0.779 / 0.714 / **0.868** / 0.805 / 0.735

**What it means (first reading):**
- **Gate 3 target on the held-out set looks met:** +0.158 over MedSAM with nnU-Net's box, CI well above 0 (rule: ≥ 0.03 and CI above 0). The official decision waits for Prostate158 and the analysis notebook.
- **Development 0.741 → held-out 0.713:** a small drop, as expected (the setting was chosen on the development scans).
- **Ours and MedSAM2 are tied on average.**
  - MedSAM2 is better on more scans and has the higher median.
  - Ours fails less often (7 vs 8 scans below 0.5) and is better where nnU-Net is weak (BIDMC, HK).
  - MedSAM2 is clearly better at UCL.
  - The best of the two per scan would give 0.761: they still fail on different scans.
  - MedSAM2's training list is not public, and these public scans may have been in it (caveat); Prostate158 is the clean comparison.
- **Ours vs DP:** +0.013, not significant (as in C6). The colony's gain over its own DP seed stays small.

*Paper assessment (4 Dec 2026, after E1 part 1): research questions, contributions, weak points, how to write the paper, possible improvements → [`PAPER_ASSESSMENT.md`](PAPER_ASSESSMENT.md).*

### 41. C7 built: a new version of the label-free score, with its rules fixed before running (5 Dec 2026)

**Why.** The team asked earlier to fix the label-free score and close its gap. None of the attempts was adopted:
- the learned scores (C1, C1 v2) and the mixed judge (C6) all did worse at new hospitals;
- so E1 runs with **Phase 2's score unchanged**.

This was not said clearly enough before E1 started. C7 is the direct attempt now.

**Gap.** Development scans: ours 0.741, while perfect choice among the same candidates gives 0.885. The clearest error is about 5 extra slices past the gland's ends: the "stop" transition scores 0.5, which is less than a typical end-slice overlap.

**The new score.**

> Confidence + Smoothness (with "stop" mark κ) + a × Agreement (with map M) + s × Shape

The four choices:

| Choice | Values | Old |
| --- | --- | --- |
| κ, the "stop" mark | 0.5, 0.6, 0.7, 0.8 | 0.5 |
| s, the shape weight | 0, 0.5, 1 | 0 |
| (a, M), the agreement | (1, nnU-Net), (0.5, nnU-Net), **(1, consensus)** | (1, nnU-Net) |

- **Shape:** the existing Phase 2 term, until now switched off. It measures volume and length plausibility against the RUNMC priors, plus how smoothly the size profile rises and falls.
- **Consensus (new part):** on each scan, the mean of the helpers' maps: nnU-Net ensemble, old U-Net, and MedSAM2's outline when MedSAM2 ran. It uses the same formula as the old agreement.

That gives **36 versions**. Note: DP maximises only confidence + smoothness, so shape and agreement act through the colony.

**Notebooks:**
- `v11_c7_judge_dev.ipynb`: the 12 development scans only; DP and ours (3 seeds) with every version; about 1 h.
- `v11_c7_judge_test.ipynb`: only if a new version is adopted. DP and ours with the old score and with the C7 score, side by side.
  - **PART 1:** the 74 held-out scans, a **second look**, reported as exploratory (E1 already used them).
  - **PART 2:** the 158 Prostate158 exams, a **clean test**. The C7 score is frozen before any Prostate158 result is analysed: E1 part 2's output is saved but not analysed until then.

**Choice rule (fixed now):**
1. The score of a version = mean Dice of ours (3-seed mean per scan).
2. Choose the best version. Versions within 0.005 of it count as tied; among tied versions, the one with the fewest changes from the old score wins.
3. **Leave one hospital out:** for each of BMC, BIDMC and HK, choose on the other two and measure on it.
4. **Adopt only if** the chosen version beats the old score by **≥ 0.01 on all 12 scans and ≥ 0.01 in the leave-one-hospital-out check.** Otherwise the old score stays, and that is reported.
5. **Sanity check:** the old version must reproduce C6 (ours 0.741, DP 0.729, within 0.005).

**In the paper:** E1 (old score) stays the main result, for every method. C7 is reported as an additional experiment on ours and DP: the clean Prostate158 result, plus the held-out second look marked as such. Reported whatever the outcome.

**What it could change:** ours vs MedSAM2 is a tie on the held-out scans (0.713 vs 0.719). A gain of about 0.03 would be needed to be clearly better; the realistic range is about 0 to +0.04. Not promised.

**C7 verified before handoff (5 Dec):**
- **Order check** passes for both notebooks. It was extended to also check base classes, decorators and default values, which run as soon as a class or function is defined. The extension caught a real bug: the new class was placed before C6's class. Every earlier notebook passes the extended check too.
- **Local run of `v11_c7_judge_dev.ipynb`**, top to bottom:
  - **Setup:** made-up 6-hospital data, MedSAM / MedSAM2 stand-ins, all search code real; reduced to 3 development scans (one per hospital) and 12 of the 36 versions, covering both ends of every choice including the consensus part.
  - **Caught a second real bug:** a progress line still grouped the results by 3 choices instead of 4. Fixed.
  - **Results:**
    - with the old setting, the C7 code gives **exactly C6's score** (50 random paths, difference 0) and the colony picks identical outlines;
    - the consensus part uses the 3 helpers, stays in [0, 1] and changes only the agreement;
    - the stop mark reaches DP's and the colony's transition table;
    - a higher stop mark gives fewer false slices;
    - the choice rule, the leave-one-hospital-out check and `c7_choice.json` work.
- **Local run of `v11_c7_judge_test.ipynb`:**
  - PART 1 (2 held-out scans, including one with no candidates) and PART 2 (2 real Prostate158 exams): 4 methods per scan, the right number of seeds, all measures, the frozen setting recorded, and the summary printed.
  - With a "keep the old score" decision, it refuses to run, with a clear message.

### 42. C7 result: the old score stays (5 Dec 2026)

Run on Kaggle, GPU T4: 12 development scans × 36 versions, 1.75 h. Saved as `prostate/v1.1/results/v11_c7_dev_results.ipynb`. **Sanity check passed:** the old version gives ours 0.741 and DP 0.729, exactly C6.

**Best version on all 12 scans:** stop mark 0.6, shape weight 1, agreement with nnU-Net at weight 1.
- Ours: **0.765** (old 0.741, **+0.024**).
- False slices: 5.28 → 3.64. Missed slices: 1.50 → 2.67.

**Leave-one-hospital-out check:** choosing on two hospitals and testing on the third gives **−0.010**.

| Left out | Chosen on the other two | Dice on the left-out hospital | Old score there |
| --- | --- | --- | --- |
| BMC | the old version | 0.803 | 0.803 |
| BIDMC | (0.5, 1, 1, nnU-Net) | 0.525 | 0.545 |
| HK | (0.6, 1, 1, nnU-Net) | 0.865 | 0.875 |

**Choice rule (entry 41): KEEP the old score.** The +0.024 does not transfer to a hospital the choice was not made on. The C7 test notebook is therefore **not run**; it would refuse anyway.

**What it shows:**
- **The best setting depends on the hospital.** Per scan, some version is often much better than the old score (BMC Case14: 0.667 → 0.926 with consensus agreement). But no single version is better everywhere.
- **The "stop" mark is a trade-off.** A higher mark removes extra slices at the ends but cuts real end slices too: at 0.6 the missed slices rise from 1.5 to 2.7; at 0.7–0.8 the Dice falls below the old score.
- **Consensus agreement** (the new part) did not help on average (best consensus version 0.748).
- **For the paper (RQ5 / RQ6):** a fourth independent attempt at a better label-free score did not transfer across hospitals, after C1, C1 v2 and the C6 mixed judge (and, separately, a teammate's first surrogate-Dice version). This strengthens the finding that selection without labels is the hard part. The leave-one-hospital-out check stopped an apparent +0.024 that would likely not hold on new scans.

**Decision:** E1 (old score) stays the final method. With C7 decided, E1 part 2 (Prostate158) may now be analysed.

### 43. E1 part 2 complete: Prostate158 exams 1–53 (5 Dec 2026)

Run: GPU T4. Saved as `prostate/v1.1/results/v11_e1_part2_results.ipynb`. **53 of 53 exams, no errors, 3.06 h.** The reproducibility check gave C6's numbers exactly. Analysed only after the C7 decision (entry 42), as planned.

**First numbers.** Computed here from the per-scan printout (ours = mean of 3 seeds). The official tables come from `v11_e1_analysis.ipynb` once all four parts are done.

| Method | Mean Dice | Median | Exams with Dice < 0.5 |
| --- | --- | --- | --- |
| **DP** | **0.783** | 0.810 | 3 |
| Ours | 0.741 | 0.784 | 4 |
| MedSAM2 alone (fair) | 0.713 | 0.760 | 7 |
| nnU-Net alone | 0.554 | 0.563 | 19 |
| MedSAM + nnU-Net box per slice | 0.497 | 0.521 | 25 |

| Comparison (paired bootstrap 95% CI) | Difference | 95% CI | Better / worse on | Wilcoxon p |
| --- | --- | --- | --- | --- |
| ours − MedSAM + box | **+0.244** | +0.204 to +0.286 | 52 / 1 | 3e-10 |
| ours − nnU-Net | +0.187 | +0.147 to +0.229 | 50 / 3 | 9e-10 |
| ours − MedSAM2 | +0.028 | −0.013 to +0.072 | 25 / 27 | 0.51 |
| **ours − DP** | **−0.042** | −0.072 to −0.015 | 8 / 28 | 0.0007 |
| **DP − MedSAM2** | **+0.070** | +0.029 to +0.113 | 31 / 22 | 0.009 |

**What it means (first reading, 53 of 158 exams):**
- **The framework works well on the clean test set.** Candidates, MedSAM and the label-free score beat MedSAM with nnU-Net's box by +0.24 and nnU-Net by +0.19, on exams MedSAM never saw. The Gate 3 target (≥ 0.03, CI above 0) is met by a wide margin on this third.
- **But the colony is worse than its own DP seed here** (−0.042, significant). DP beats ours by more than 0.10 on 11 exams; ours beats DP by more than 0.05 on only 2; they are equal on 24.
  - On the held-out scans it was the other way round (ours +0.013, not significant).
  - **Likely reason:** DP maximises only Confidence + Smoothness. The colony also maximises the global part, the agreement with nnU-Net's map. nnU-Net is weak on Prostate158 (0.554), so a better optimiser of the full score moves away from good answers toward nnU-Net's errors.
  - To be confirmed in the analysis notebook: (1) ours should have a higher score (fitness) than DP on those exams; (2) the other score maximisers (GA, simulated annealing) should drop in the same way.
- **On scans MedSAM2 never saw, DP beats MedSAM2 significantly** (+0.070). Ours vs MedSAM2 is +0.028, not significant.
- **Consequence for the paper:**
  - the main contribution is the **label-free prompt-selection framework** (candidates + score + exact or heuristic search);
  - the nature-inspired search does **not** beat the exact DP on the clean set. The NIC part becomes an honest analysis: the colony optimises the score better, but the score's global part is misleading when the proposer is weak.
  - Final conclusions wait for parts 3–4 and the analysis.

### 44. Analysis notebook: new "judge score vs real Dice" section (5 Dec 2026)

**Why.** E1 part 2 (Prostate158 1–53) showed ours below DP (−0.042, entry 43). The team asked whether the ant colony fails because of the label-free score.

**Phase 2 evidence** (Step 5, the same 74 held-out scans), from its results notebook:
- ours had the **highest** judge score of all methods (2.379; DP 2.365);
- the perfect choice had one of the **lowest** (2.186), although its Dice was by far the best (0.828).

So the colony optimises the score best, and the score prefers worse outlines.

**Added to `v11_e1_analysis.ipynb`** (section 5b). It is analysis only and reads results E1 already saves; no method, rule or Gate 3 decision changes. It is added after seeing part 2, so it is a post-hoc diagnostic and is reported as such.
1. **Per test set:** each optimiser's mean judge score next to its mean real Dice, both rankings, and the Spearman between the two rankings.
2. **Ours vs DP per scan:** the share of scans where ours reaches a judge score at least as high as DP's. Among the scans where DP's outline is clearly better (> 0.02 Dice), how many give ours the **higher** judge score, i.e. the judge prefers the worse outline.
- Results are saved to `e1_judge_vs_dice_<set>.csv` and to `judge_vs_dice` in `e1_analysis_info.json`.

**Tested:** the order check passes. The notebook was run on synthetic part outputs in the real format, where the judge was built to favour ours although DP is better: the section reports exactly that (122 of 122 such scans). With 2 of 4 parts it gives partial tables and Gate 3 waits; with all 4, the full tables and Gate 3.

### 45. E1 part 3 complete: Prostate158 exams 54–106 (5 Dec 2026)

Run: GPU T4. Saved as `prostate/v1.1/results/v11_e1_part3_results.ipynb`. **53 of 53 exams, no errors, 3.43 h.** The reproducibility check gave C6's numbers exactly. Part 4 (exams 107–158) is running.

**First numbers.** Computed from the per-scan printout; ours = mean of 3 seeds. The official tables come from the analysis notebook.

| | Part 3 (53) | Parts 2 + 3 (106) |
| --- | --- | --- |
| DP | **0.788** | **0.786** |
| Ours | 0.768 | 0.755 |
| MedSAM2 (fair) | 0.741 | 0.727 |
| nnU-Net alone | 0.658 | 0.606 |
| MedSAM + nnU-Net box per slice | 0.594 | 0.545 |

**Parts 2 + 3 together (106 Prostate158 exams), paired bootstrap 95% CI:**

| Comparison | Difference | 95% CI | Better / worse on | Wilcoxon p |
| --- | --- | --- | --- | --- |
| ours − MedSAM + box | **+0.209** | +0.182 to +0.238 | 104 / 2 | 5e-19 |
| ours − nnU-Net | +0.149 | +0.122 to +0.178 | 96 / 10 | 4e-17 |
| ours − MedSAM2 | +0.028 | −0.002 to +0.059 | 50 / 55 | 0.59 |
| **ours − DP** | **−0.031** | −0.052 to −0.012 | 19 / 42 | 0.003 |
| DP − MedSAM2 | +0.059 | +0.025 to +0.095 | 59 / 47 | 0.03 |

Exams with Dice < 0.5: ours 7, DP 4, MedSAM2 12, nnU-Net 27, MedSAM + box 37.

**Reading:**
- Part 3 confirms part 2. The framework is far above MedSAM with nnU-Net's box and above nnU-Net alone; the Gate 3 target is met by a wide margin on both parts.
- Ours vs MedSAM2: ours higher on average but not certain.
- **DP is significantly above ours and above MedSAM2** on Prostate158. In part 3 alone, ours − DP is −0.020 (not significant); together −0.031 (significant).
- Part 4 and the analysis notebook (all methods, the judge-score check in section 5b) will give the final picture.

### 46. E1 part 4 complete: Prostate158 exams 107–158; all of Prostate158 done (5 Dec 2026)

Run: GPU T4. Saved as `prostate/v1.1/results/v11_e1_part4_results.ipynb` (renamed from the Kaggle name `v1-1-taske1-part4.ipynb`). **52 of 52 exams, no errors, 3.45 h.** The reproducibility check gave C6's numbers exactly. **All 4 E1 parts are now done** (74 held-out scans + 158 Prostate158 exams).

**First numbers.** Computed from the per-scan printout; ours = mean of 3 seeds. The official tables come from the analysis notebook.

| | Part 4 (52) | All Prostate158 (158) | Held-out (74, part 1) |
| --- | --- | --- | --- |
| DP | **0.780** | **0.784** | 0.700 |
| Ours | 0.769 | 0.759 | 0.713 |
| MedSAM2 (fair) | 0.720 | 0.725 | **0.719** |
| nnU-Net alone | 0.609 | 0.607 | 0.618 |
| MedSAM + nnU-Net box per slice | 0.552 | 0.548 | 0.555 |

**All 158 Prostate158 exams, paired bootstrap 95% CI:**

| Comparison | Difference | 95% CI | Better / worse on | Wilcoxon p |
| --- | --- | --- | --- | --- |
| ours − MedSAM + box | **+0.212** | +0.190 to +0.235 | 154 / 4 | 3e-27 |
| ours − nnU-Net | +0.152 | +0.130 to +0.176 | 142 / 15 | 5e-24 |
| ours − MedSAM2 | +0.035 | +0.010 to +0.061 | 76 / 81 | 0.3 |
| **ours − DP** | **−0.024** | −0.041 to −0.009 | 30 / 60 | 0.001 |
| DP − MedSAM2 | +0.059 | +0.032 to +0.088 | 88 / 70 | 0.008 |

Exams with Dice < 0.5: ours 9, DP 6, MedSAM2 19, nnU-Net 42, MedSAM + box 56.

**Reading:**
- Part 4 confirms parts 2 and 3. **Gate 3 is met on both test sets** (first reading): ours − MedSAM + box is +0.158 [+0.116, +0.206] on the held-out scans and +0.212 [+0.190, +0.235] on Prostate158, both far above 0.03 with the CI above 0.
- Ours vs MedSAM2 on Prostate158: the mean is higher with a bootstrap CI above 0, but the Wilcoxon test is not significant (p = 0.3) and ours is better on only 76 of 158 exams. **The mean gain comes from MedSAM2's failures** (19 exams below 0.5 against 9 for ours), not from being better on a typical exam. Write it as "fewer failures, similar typical quality".
- **DP is significantly above ours on Prostate158** (−0.024, p = 0.001), and DP is significantly above MedSAM2 (+0.059). On the held-out scans the order is reversed (ours +0.013 over DP, not significant).
- Next: run `v11_e1_analysis.ipynb` (CPU) with the 4 part outputs for the official tables, Holm correction, all optimisers and ablations, and the judge-score check (section 5b).

### 47. E1 analysis complete: the official results (5 Dec 2026)

Run: CPU, inputs = the 4 E1 part outputs. Saved as `prostate/v1.1/results/v11_e1_analysis_results.ipynb` (renamed from the Kaggle name `analysis-e1.ipynb`). Coverage check passed: 74 of 74 held-out scans, 158 of 158 Prostate158 exams, every part complete, 0 errors.

**Gate 3: met on both test sets → "method + analysis paper".**

| Test set | Ours | MedSAM + nnU-Net box | Difference (95% CI) |
| --- | --- | --- | --- |
| Held-out (74) | 0.713 | 0.555 | +0.158 (+0.116 to +0.204) |
| Prostate158 (158) | 0.759 | 0.548 | +0.212 (+0.190 to +0.235) |

**Main tables (mean 3D Dice; ours − method with 95% CI and Holm p):**

| Method | Held-out | ours − it (Holm p) | Prostate158 | ours − it (Holm p) |
| --- | --- | --- | --- | --- |
| perfect choice C2+ | 0.903 | | 0.912 | |
| perfect choice C2 | 0.794 | | 0.793 | |
| DP | 0.700 | +0.013 (0.33) | **0.784** | **−0.024 (0.005)** |
| best box | 0.694 | +0.019 (1.0) | 0.775 | −0.015 (0.42) |
| MMAS without nudging | 0.700 | **+0.013 (0.008)** | 0.774 | **−0.015 (0.003)** |
| **ours** | **0.713** | | 0.759 | |
| Ant System | 0.706 | +0.008 (1.0) | 0.753 | +0.007 (0.11) |
| GA | 0.692 | +0.021 (1.0) | 0.740 | **+0.020 (<0.001)** |
| simulated annealing | 0.703 | +0.010 (1.0) | 0.727 | **+0.032 (<0.001)** |
| MedSAM2 alone (fair) | **0.719** | −0.006 (0.54) | 0.725 | +0.035 (0.42) |
| PSO | 0.642 | **+0.071 (<0.001)** | 0.662 | **+0.098 (<0.001)** |
| random search | 0.636 | **+0.078 (<0.001)** | 0.661 | **+0.099 (<0.001)** |
| nnU-Net alone | 0.618 | **+0.095 (0.007)** | 0.607 | **+0.152 (<0.001)** |
| MedSAM + nnU-Net box | 0.555 | **+0.158 (<0.001)** | 0.548 | **+0.212 (<0.001)** |

**Ablations (ours − ablation):** without DP seed +0.010 (held-out, n.s.) / **+0.017** (Prostate158, Holm p < 0.001); C2 candidates only +0.044 (n.s. after Holm) / **+0.061**; learned judge C1 v2 +0.043 (n.s.) / **+0.078**. The richer candidates (C2+) and the DP seed help; the learned judge hurts.

**Per hospital (held-out):** ours is best at BIDMC (0.490 vs DP 0.451, MedSAM2 0.422, nnU-Net 0.312); MedSAM2 is best at UCL (0.868 vs 0.779); DP is best at HK.

**Gland position:** the last third is the weakest part for every label-free method. On Prostate158: ours 0.659, DP 0.730, MedSAM2 0.750 (perfect choice 0.858).

**C4 clean-up (secondary):** ours +0.024 on held-out (0.713 → 0.737) and +0.008 on Prostate158.

**Gap decomposition:** candidate recall 0.940 (held-out) and 0.931 (Prostate158). Perfect choice C2+ → ours: selection gap 0.190 / 0.152, candidate gap 0.097 / 0.088. **The selection step (the judge) is the main limit**, as on the development scans.

**Label-free score as a quality flag:** Spearman with true Dice 0.551 / 0.621; AUC for spotting failures (Dice < 0.5) **0.827 / 0.859**.

**Judge score vs real Dice (section 5b):**
- Prostate158, the 7 optimisers that start from DP or the best box, ordered by judge score: SA 2.251 > GA 2.242 > Ant System 2.239 > ours 2.234 > MMAS without nudging 2.225 > best box 2.218 ≈ DP 2.218. **Ordered by real Dice, it's exactly the reverse** (DP 0.784 > best box 0.775 > MMAS without nudging 0.774 > ours 0.759 > Ant System 0.753 > GA 0.740 > SA 0.727). Over all 9 optimisers the Spearman is only 0.07, because PSO and random search are last on both.
- On all 43 Prostate158 exams where DP is clearly better (> 0.02 Dice), ours has the higher judge score; on held-out, 9 of 9.
- Correction to an earlier statement (Phase 2 / C6): **in E1 the colony is not the strongest optimiser of the judge**; SA and GA reach higher judge scores and get lower Dice. The correct statement is that **pushing the judge score higher lowers the real Dice**: the judge is over-optimised.

**Reading for the paper:**
- RQ1: yes against MedSAM + box and nnU-Net on both sets; vs MedSAM2 no significant difference on either set (Holm p 0.54 / 0.42), with fewer failures for ours on Prostate158 (9 vs 19 below 0.5).
- RQ2: the colony beats GA, SA, PSO and random search on Prostate158, but not DP; on held-out it's tied with DP. Nudging (ACO_R) helps on held-out (+0.013) and hurts on Prostate158 (−0.015).
- RQ5: the score is a good failure flag (AUC 0.83–0.86) but a poor objective to push hard.
- RQ6: the selection gap (0.15–0.19) is about twice the candidate gap (≈ 0.09).

`docs/PAPER_ASSESSMENT.md` updated with these final results and the over-optimisation finding (5 Dec 2026).

### 48. Team summary document written (5 Dec 2026)

`docs/PROJECT_SUMMARY_FOR_TEAM.md`: a plain-language summary of the whole project for the team (Phase 1 to E1, Ahmed's surrogate-Dice work v1.2 / v1.3 with what is good and bad in it, everything that failed and why, the final findings, research-question answers, weak points, and draft paper text). No new experiment.

### 49. Paper writing plan (8 Dec 2026)

`docs/PAPER_WRITING_PLAN.md`: step-by-step plan to write the course paper by about 12 Dec: decisions (story, authors, template, who writes what), a numbers sheet with sources, tables and figures first, then method, setup, results, analysis, related work, discussion, introduction and abstract last, then checks and submission. Optional: the correct-fitness (formula) check in the v1.1 setup on the 12 development scans. No new experiment run.

### 50. Paper draft 1 written (8 Dec 2026)

`docs/paper/`: `main.tex` / `main.pdf` (IEEE conference template, 7 pages), `refs.bib`, `numbers.md` (every number with its source), figures (main results; fitness vs Dice across optimisers) and `README.md` (what is left before submission). Framing: label-free swarm prompt search works under domain shift; the fitness is over-optimised; with a correct fitness the colony beats the exact solver (Ahmed's check, credited). Ten references checked online; the others need a final check.

**Correction found while writing:** on Prostate158, the colony's loss against DP is not caused by extra end slices (the colony has slightly fewer false slices, 2.6 vs 2.8, but more missed slices, 2.4 vs 2.0, and lower Dice in all three thirds). A likely cause is the Agree term: only the stochastic optimisers maximise it, and nnU-Net under-segments at new sites. The paper states both mechanisms as hypotheses. Earlier summaries that blamed end slices alone are too simple.

### 51. Springer redesign review (8 Dec 2026)

`docs/SPRINGER_REDESIGN_REVIEW.md`: a review of the whole project for a later journal version: why DP beats the colony (the per-slice + neighbour score is solved exactly by DP; the score is over-optimised), why the learned surrogate Dice did not beat DP (with the learned precision v1.3 ties Dinkelbach, 0.717 vs 0.718; only with the true precision does the colony win), and a proposed redesign (proposer-independent score checked by a gate first, an ant-colony + DP hybrid over global choices such as gland extent and MedSAM2 keyframes, fresh test data). Proposal only; nothing tested. It also records that v1.3 trained on 10 held-out scans (scored in the v1.2 quick run), which must be disclosed and which can no longer be used in a final test. Updated the same day with the entry-50 correction (Agree term, not only end slices).

### 52. Formula check in the v1.1 pipeline: notebook built (8 Dec 2026)

**What:** `prostate/v1.1/notebooks/v11_formula_check_dev.ipynb`, built by `prostate/v1.1/Ahmed_notebooks/code/build_v11_formula_check_notebook.py` (cells 1–19 copied unchanged from C6 except the output folder; new cells for the score, the run and the results). It repeats Ahmed's v1.3 formula check (true precision of every outline in the surrogate 3D Dice) in the final pipeline: nnU-Net proposer, C2+ candidates, C6 / E1 search code, **12 development scans only** (no held-out scan, no Prostate158 exam). Upper-limit experiment: it uses labels.

**Methods:** under the true score: Dinkelbach (exact over the candidate boxes), ours (MMAS + Dinkelbach seed + nudging), MMAS without nudging, GA, SA, random search (all with nudging; 600 evaluations; 3 seeds), perfect per-slice choice. Under the old score (reproduces C6): DP and ours. References: nnU-Net alone, MedSAM + nnU-Net box per slice, MedSAM2 alone. One change from v1.3: G = all true prostate voxels of the scan, so the score equals the real 3D Dice exactly (checked on every scan; the notebook stops otherwise).

**Rules written before running:**
- Reproducibility: DP and ours with the old score must match C6 (0.729, 0.741) within 0.005, otherwise a warning is printed.
- Primary comparison, ours − Dinkelbach under the true score (12 scans, seeds averaged, paired bootstrap 95% CI): CI above 0 → the paper may say "with a correct score, the colony beats the exact method in our final pipeline"; mean above 0 with the CI including 0 → "at least as good; gain not certain on 12 scans"; mean 0 or below → the Phase 2 result does not reproduce in the v1.1 pipeline, and Section 6.2 must say so.
- Secondary (reported, no rule): ours vs perfect choice, vs MMAS without nudging, vs GA / SA / random search.

**Checked before Kaggle:** every cell run locally end to end on synthetic scans, with stand-ins only for the data, MedSAM and MedSAM2 (exactness gap 0; nudging rounds reached; all tables, the figure and the files written). **Not checked:** the real run (needs the B1 output and `nic-ph2-step1` as inputs, GPU T4, about 45–60 min).

**Next:** run it once on Kaggle and send back the notebook and the `v11_formula_check/` folder.
