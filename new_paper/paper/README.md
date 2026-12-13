# Paper draft 1 (13 December 2026)

**Files**
- `main.tex`: the full paper, built from `fixes/PAPER_OUTLINE.md`.
- `refs.bib`: 31 references from the phase-2 draft, plus 9 added.
- `figures/`: the critical-difference diagram and the anytime curves, copied from the fx10 report.

**Compile**
- `pdflatex main && bibtex main && pdflatex main && pdflatex main`, or upload the folder to Overleaf.
- The file uses the plain `article` class. For submission, move the text into the Springer Nature LaTeX template (`sn-jnl`).
- **Not compiled yet:** no LaTeX installation was available when this draft was written. The structure was checked by script:
  - environments and braces balance;
  - every `\cite` has a bib entry;
  - every `\ref` has a label.

**Number check**
- All 220 decimal numbers in `main.tex` were matched by script against their sources (after the review corrections of 13 December; the test-shard AUC 0.909 was read from the fx10a run notebook):
  - `fixes/FIXES_LOG.md` and the fx10 report;
  - on branch `phase-2`: `docs/paper/numbers.md`, `docs/V11_LOG.md`, the Phase 2 findings, the v1.3 report and the Phase 1 outputs.

**Still to do (marked `[TODO]` in red, or listed here)**
1. Authors, affiliations, declarations.
2. Check every reference, especially the 9 new ones: `dorigo1997acs`, `hansen2001cmaes`, `storn1997de`, `demsar2006`, `friedman1937`, `sorensen2015metaphor`, `bergstra2012random`, `wang2023sammed3d`, `robinson2019qc`.
3. A qualitative figure: one good and one hard test scan, MedSAM2 vs DV vs ground truth.
4. The noise-robustness figure (F20 E2), if a figure is preferred over Table 6.
5. Old pipeline (E1) on the same 64 test scans, from the E1 per-run CSVs (optional row in Table 2).
6. Optional baselines for a Q1 venue: SAM-Med3D; a second dataset.
