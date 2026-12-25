# Journal project log (ShiftColony)

*Rules are written here before each run, results after it. Entries F1-F23 are in `fixes/FIXES_LOG.md` on branch `fixes`; F24 and F25 are on `ua-moaco`. F26 and F27 below are exact copies. The next entry is F29.*

*F26 mentions `docs/JOURNAL_PLAN.md`: that first plan was merged into `docs/JOURNAL_PLAN_V2.md` (the pilot is its appendix A). The "J0" in F26 was an earlier idea, not today's J0.*

## Entry F26 · 24 December 2026 · exploratory offline pilot: NIC learns the fitness (no rule; not evidence for a claim)

*(F24 and F25 are on the `ua-moaco` branch.)*
- **Idea:** tune 17 fitness parameters by NIC to maximise the Dice after exact decoding, instead of searching for the segmentation.
- **Data:** fx8 / fx10a outline banks; 76 shifted scans (12 development + the 64 former test scans), so every number is **post hoc**. Ratio-only DV, no smoothness. 3000 evaluations, 3 seeds. No GPU, no new MedSAM run. Prostate158 not touched.
- **Leave one hospital out:** V1+DV 0.8138; GSK 0.8276 (+0.014 [+0.005, +0.025]); DE 0.8290 (+0.015 [+0.007, +0.024]); random search 0.8247; MSE-trained 0.7549.
- **RUNMC only:** no reliable gain (GSK −0.007; DE −0.004; robust DE +0.005 [+0.000, +0.010]). V1+DV 0.8244, so the evolved multi-hospital fitness is only +0.003 to +0.005 above it (intervals include 0).
- **Modified GSK (DS-GSK, hospital-specialist teachers), one try:** 0.8280, no gain over robust GSK (+0.0007 [−0.002, +0.003]).
- **Reading:** a small signal worth a pre-specified test (J0 in `docs/JOURNAL_PLAN.md`). Eight variants, no multiplicity correction.
- **Files:** `fixes/pilot_fitness_learning/`.

## Entry F27 · 24 December 2026 · rules for J0 and J1 (written before running)

New journal project (`docs/JOURNAL_PLAN_V2.md`). The six hospitals are now development data. Prostate158 is not used.
- **Folds (fixed):** hidden pairs RUNMC + BIDMC, BMC + HK, I2CVB + UCL. Train on the other four hospitals.
- **Metrics:** 3D Dice per scan. **P1** = only slices with prostate (benchmark). **P2** = all slices. "Hospital mean" = the average of the six hospital averages.
- **Main output (fixed):** average of U2 and U3, decoded with the exact ratio threshold, largest 3D piece kept. Every other output is secondary.
- **J0 passes if:** 116 scans load, no label problem, no duplicate scan across hospitals, metric tests pass, and the published slice rule is confirmed by reading the papers.
- **J1 passes if:** (a) P1 hospital mean ≥ 0.87; **and** (b) on fold 0, W-Net ≥ nnU-Net 2D DA5 (100 epochs) − 0.01 in P2 hospital mean.
- **J3 passes if:** main output − U1 ≥ +0.01 in P2 (scan mean), 95 % paired bootstrap interval above 0.
- Training length is fixed and the last averaged weights are used. Nothing is chosen on hidden hospitals. A re-run with changed settings needs a new entry.

## Entry F28 · 25 December 2026 · results of J0 and J1 against the F27 rules

Files: `journal/output/` (`j0-v2`, `j1-run-1` to `j1-run-4`). Runs 1 and 2 were smoke tests. Runs 3 (W-Net, 3 folds) and 4 (nnU-Net, fold 0) are the full runs. `jdata.py` and `wnet.py` in run 3 are identical to `journal/code/`.
- **J0: PASSED.** 116 scans, no empty label, no identical file, highest similarity between two scans 0.67 (limit 0.95), metric tests pass, same orientation in the six example pictures. Slice rule: Mamba-Sea "skip[s] 2D slices that do not contain any prostate regions during testing" and computes Dice on the 3D volume, so **P1 matches it**. SAML keeps only prostate slices; it does not say whether Dice is per scan or per slice.
- **J1 (a): PASSED.** P1 hospital mean 0.884 (rule 0.87). P2 hospital mean 0.863.
- **J1 (b): PASSED, worked out by hand.** Fold 0, P2: W-Net 0.884, nnU-Net 0.859 (+0.025). Run 4 did not have run 3's output as input, so the notebook did not print this rule. No interval was computed.
- **J3: PASSED.** W-Net - U1 in P2: +0.0232 [+0.0161, +0.0307], better on 98 of 116. By hospital: BIDMC +0.075, BMC +0.027, RUNMC +0.020, UCL +0.019, HK +0.018, **I2CVB -0.004**.

| Main output | RUNMC | BMC | I2CVB | UCL | BIDMC | HK | mean |
|---|---|---|---|---|---|---|---|
| P1 | 0.921 | 0.918 | 0.800 | 0.899 | 0.854 | 0.912 | 0.884 |
| P2 | 0.914 | 0.868 | 0.757 | 0.895 | 0.854 | 0.888 | 0.863 |
| False slices per scan | 1.1 | 4.2 | 5.7 | 0.5 | 0.2 | 2.2 | 2.3 |
| Missed slices per scan | 0.3 | 0.1 | 2.0 | 0.9 | 4.3 | 0.1 | 1.3 |

- **Limits:** one seed; nnU-Net on one fold only, 2D, 100 epochs. The W-Net also samples hospitals equally and keeps the largest 3D piece; the nnU-Net run does neither. So (b) supports "good enough to build on", not "better than nnU-Net".
- **Correction:** SAML's own table gives an average of 0.8767. The plan's 0.8716 is DCA-Net's quote of it.
- **Next:** settle the open J4 details and log the J4 rule before building J4.
