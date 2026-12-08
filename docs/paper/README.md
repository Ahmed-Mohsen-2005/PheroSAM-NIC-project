# The paper (course version, draft 1, 8 December 2026)

| File | What |
| --- | --- |
| `main.tex` | The paper (IEEE conference template, 7 pages) |
| `main.pdf` | Compiled version |
| `refs.bib` | References (see the check status below) |
| `numbers.md` | Every number in the paper with its source file; change numbers here first |
| `figures/` | Figures (PDF for the paper, PNG for viewing); `make_figures.py` rebuilds them (needs matplotlib) |

**Build:** `latexmk -pdf main.tex`, or upload the folder to Overleaf.

## Still to do before submission

1. **Authors:** confirm the order, the affiliation (`[Department, University, City, Country]`) and the "Author contributions" paragraph (Abdelrahman's part).
2. **Repository URL** in "Code and data availability".
3. **Course template / page limit:** if the course requires a different template, move the text over.
4. **Qualitative figure (recommended):** example slices (ours / DP / MedSAM2 / nnU-Net / ground truth) from the E1 saved masks. This needs a small Kaggle CPU notebook, because the masks and images live in the Kaggle outputs.
5. **References:** checked online (8 Dec): MedSAM2, Prostate158, SAML (Liu et al.), Gao et al., Mazurowski et al., Huang et al., AutoSAM, Tao et al., Valindria et al., Jin. The others are standard references written from memory: check each one's details (pages, volume) on Google Scholar.
6. **Number check:** one person reads every number in `main.tex` against `numbers.md`.
7. **Optional:** the upper-bound (true-precision) check in our v1.1 pipeline, to replace or join Table V.
