# Paper draft 2: IEEE two-column (13 December 2026)

**Files**
- `main.tex`: the full paper in IEEE journal format (`IEEEtran`, two columns), built from `fixes/PAPER_OUTLINE.md`.
  - The earlier one-column draft (`article` class) is in git commit `a027691`.
- `refs.bib`: 31 references from the phase-2 draft, plus 9 added.
- `make_figures.py`: makes the 9 PDF figures in `figures/` from the saved result files.
  - Run it from the repository root: `python new_paper/paper/make_figures.py`.
  - Test figures read the raw fx10 CSVs. Development figures use the numbers logged in FIXES_LOG F16 and F20; they are copied in the script with their source.
- `figures/`:
  - the 9 figures: `scatter_dv_medsam2`, `per_hospital`, `cd_ranks`, `anytime`, `fitness_gap`, `refinement`, `ablation`, `learned_vs_true`, `noise`;
  - two qualitative pictures copied from fx10c (F23): `qualitative_middle.png` (5 scans, middle slice) and `qualitative_bidmc03.png` (worst scan, 3 slices);
  - the two original PNGs from the fx10 report, kept for reference.

**What is in the paper**
- 7 tables: data splits, every experiment (full width), test rules T1–T7, main results, per hospital, the NIC benchmark, ACO vs each optimiser, prompt search.
- 12 figures: the pipeline (TikZ), the 9 data figures and the 2 qualitative pictures.

**Compile**
- `pdflatex main && bibtex main && pdflatex main && pdflatex main`, or upload the folder to Overleaf. `IEEEtran` is part of TeX Live and Overleaf.
- **Not compiled yet:** no LaTeX installation was available. Checked by script instead:
  - environments and braces balance;
  - every `\cite` has a bib entry;
  - every `\ref` has a label;
  - every figure file exists.

**Venue**
- `IEEEtran` is the IEEE format. Springer journals use their own template: `sn-jnl` (Springer Nature), or `svjour3` with the `twocolumn` option for some journals (e.g. Soft Computing).
- Moving to either one only changes the preamble; the body, tables and figures stay the same.

**Number check**
- All 259 decimal numbers in `main.tex` were matched by script against their sources:
  - FIXES_LOG and the fx10 report CSVs;
  - on `phase-2`: `numbers.md`, `V11_LOG.md`, the Phase 2 findings, the v1.3 report and the Phase 1 outputs.
- The test-shard AUC 0.909 was read from the fx10a run notebook.
- The figure ranks were recomputed from the raw runs and match the report exactly.

**Still to do**
1. Authors, affiliations, declarations and the repository link (red `[TODO]` markers).
2. Check the 9 new references:
   - `dorigo1997acs`, `hansen2001cmaes`, `storn1997de`;
   - `demsar2006`, `friedman1937`, `sorensen2015metaphor`;
   - `bergstra2012random`, `wang2023sammed3d`, `robinson2019qc`.
3. Qualitative figure: done (fx10c). Optional: rotate the images so the rectum is at the bottom (`ROT = 3` in fx10c's last cell, re-run that cell only), as F23 suggests.
4. Optional: the old pipeline (E1) on the same 64 test scans, from `failed-experiments/new_experiments/results/old_e1/`.
