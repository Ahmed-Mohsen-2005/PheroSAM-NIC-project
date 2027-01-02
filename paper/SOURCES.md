# Sources of the numbers in `main.tex`

*2 January 2027. First full draft. Plan: `docs/PAPER_ONE_OUTLINE.md`. F-numbers up to F25 are in `fixes/FIXES_LOG.md` (branch `fixes`; F24-F25 on `ua-moaco`), F26 and later in `journal/LOG.md` (branch `V2`).*

## Springer version (2 January 2027)

- `main.tex` now uses the Springer Nature class `sn-jnl`. The IEEE version is in git (commit `478811b`, same path). Parts below are named by their LaTeX label.
- A script compared the decimal numbers of both versions: none added, none dropped. This does not prove that every sentence around a number is right.
- `make_figures.py` now draws all four charts. The System 1 charts are read from the fx10a files on branch `fixes`; only labels and style changed.
- Still not compiled. `sn-jnl.cls` and `sn-mathphys-num.bst` come with the Springer Nature template on Overleaf.

## Where each part comes from

| Part of the paper | Source |
|---|---|
| `sec:data`: data, folds, P1/P2 | `journal/LOG.md` F27-F32; `journal/code/jdata.py`; cells: F42, `journal/code/cells.py` |
| `sec:seen`: prior exposure | F23 and limitations of the old draft (`fixes`), F48 (`V2`), E1 in `docs/V11_LOG.md` (`phase-2`) |
| `sec:sys1`: System 1 | old draft, method section (`fixes`: `new_paper/paper/main.tex`) and its `SOURCES.md` |
| `sec:sys2`: System 2 | `journal/code/wnet.py`, `jdata.py`, `shifts.py`; F27, F29 (slice step) |
| `sec:search`: search methods | F18-F21 (System 1), F30 + `ants.py` (ShiftColony), F31 (fusion), F37 and F40 (room, mask score), F42 + `pick.py`, `evolve.py`, `cellnet.py` (N1-N3) |
| `tab:sys1`, `tab:hosp1`, `fig:scatter`, `fig:qual` (System 1) | `fixes`: `new_paper/outputs/fx10_report_output/results/fx10_report/` (`fx10a_methods.csv`, `fx10_rules.csv`); picture: fx10c |
| `tab:sys2`, `tab:hosp2`, `fig:systems` (System 2) | `journal/output/j7-runned.ipynb` (`table_systems`) |
| Three seeds of the final system | `journal/output/j7-runned.ipynb` (`table_seeds`); rule F51, result F53 |
| Every exam counted once | `journal/output/j6e-runned.ipynb`; rule F54, result F55 |
| Exam-by-exam look, repeated exams | `journal/output/j6d-runned.ipynb`; F53 |
| `tab:p158` (Prostate158) | `journal/output/j7-runned.ipynb` (`table_prostate158`); rule and verdict: F32, F50 |
| `tab:parts` | `journal/LOG.md` F43 (rule), F47 (A1 results) |
| `tab:nic`, `fig:anytime` (optimisers) | `fx10_report/` (`fx10a_anytime.csv`, `fx10_t6_nic_vs_dv.csv`, `summary.md`) |
| `fig:true` (true score) | `FIXES_LOG.md` F16 |
| `tab:arms` (training changes) | `journal/LOG.md` F46 (J4d) |
| Fusion tuning, mask score | `journal/LOG.md` F48 (J5c) and the M1 and M2 result entries |
| `tab:cells`, `tab:n2` (N1-N3) | `journal/LOG.md` F44 (N1), F45 (N2), F46 (N3) |
| `tab:cases` (13 problems) | `docs/EXPERIMENT_MAP.md`, section 3; "Rule" column checked against the logs |

## Checks done

- A script compared all 223 different decimal numbers with the logs and result files. All were found, 3 of them after rounding (0.1355, 0.5305, 0.4621), except 99.5 (the image percentile, from `wnet.py`/`jdata.py`).
  - This shows that a number exists in a source, not that it stands in the right sentence. The main sentences were also read against the log.
- Environments and braces balance; every `\cite` has an entry, every `\ref` a label, every figure a file.
- **Not compiled:** no LaTeX is installed on this computer.

## Differences between a log and the paper

- **Simulated annealing** is a rival in the whole paper. The rule of fx10 (F18) had grouped it with the nature-inspired methods. Section VI says so.
- **ShiftColony's lowest pheromone** is 0.01. F30 first said 0.05 and then records the change to 0.01.

## Related work: how every new source was read

| Key | Read | Note |
|---|---|---|
| `cheng2025mambasea` | PDF text (arXiv v1): data, protocol, results | 0.9002 on average, five sources train; "we skip 2D slices that do not contain any prostate regions during testing"; images "cropped to the 3D prostate region" |
| `valsecchi2014evolutionary` | PDF text: abstract, results, discussion | GA above grid and random search on all four data sets |
| `cortacero2023kartezio` | full text of the journal version, searched by keyword | no "random search" in the text; matched Mask R-CNN (89 images) with 6 images, on average |
| `elshorbagy2026review` | journal page, about 40 % word for word, the rest as a summary | 169 studies; its section 2.2 once says 85 |
| `molina2025paradox` | arXiv page, partly as a summary | the journal version (Swarm Evol. Comput. 98) was not read |
| `vermetten2024large`, `schneider2022hpo`, `gu2021dcanet`, `zhang2023adverin`, `senbi2024evanyseg`, `liu2020saml` | text of the arXiv version: the parts on data, method and results | the numbers in the table of published results come from here |
| `camacho2026beyond` | the full text (PDF, 3 pages; a Comment, so an opinion and not a study) | supports our sentence; also used for the early metaphor methods, weak rivals and automatic design. It does not mention GSK |

## Reference check (2 January 2027)

All 60 entries of `refs.bib` were looked up. Authors, title, journal, volume, pages and year were compared with Crossref, or with the source named here:

- **arXiv:** `ma2025medsam2`, `ravi2024sam2`, `manheim2018goodhart`, `zhang2023adverin`, `senbi2024evanyseg`, `chen2018bridged`, `shaharabany2023autosam`, `molchanov2017pruning` (its page says ICLR 2017).
- **Publisher page:** `demsar2006`, `bergstra2012random`, `dai2023rankseg` (JMLR), `gao2023overopt` (PMLR), `bergstra2011tpe` (NeurIPS; it shows no pages).
- **Catalogues:** `bloch2015nciisbi` (DataCite), `goldberg1989ga` (Open Library), `holm1979` (OpenAlex; its issue number was not shown).

**Corrected:** pages of `kirillov2023sam` (now as in IEEE Xplore); published version instead of the preprint for `cortacero2023kartezio`, `vermetten2024large`, `molina2025paradox`; conference name of `valsecchi2014evolutionary`; missing volumes and pages added; the uncited `wang2023sammed3d` removed.

**Small remarks:**
- `shaharabany2023autosam` is now cited as the arXiv paper, because its BMVC page could not be opened.
- `chen2018bridged`: we cite the arXiv version, which is the one we read for the numbers. The IJCNN 2019 version has one more author.
- `efron1993bootstrap`: Crossref gives 1994 for the later edition; the first print is 1993 (from general knowledge, not seen).
- `ronneberger2015unet`: LNCS volume 9351 was not shown by Crossref.

## Still to fill (`\todo` in the text)

| Where | Needs |
|---|---|
| Declarations | competing interests; what each of the five authors did (the repository link and the shared first authorship are in) |

## Added on 2 January 2027 (long version)

**Table numbers in the list above are those of the short draft.** The long version has 27 tables, so look a table up by its label.

| Part (label) | Source |
|---|---|
| Hospitals (`tab:data`) | counted on the scan files; slice step from `journal/code/jdata.py` |
| Published results (`tab:published`) | tables in the papers; hospital order follows their domain numbers A-F |
| Per hospital, System 1 (`tab:hosp1`) | `fx10a_methods.csv`, `fx10b_methods.csv` |
| Per hospital, System 2 (`tab:hosp2`), seeds (`tab:seeds2`) | `j7-runned.ipynb` |
| Seeds, System 1 (`tab:seeds1`) | counted from the saved per-run files of fx10a (branch `fixes`) |
| Ant parts, noise (`tab:acoparts`, `tab:noise`) | `FIXES_LOG.md` F16 (ant parts) and F20 (noise) |
| Steps of System 2 (`tab:steps`) | `LOG.md` F28, F33, F46, F53 |
| Arms, mask score, N2 per type (`tab:arms`, `tab:score`, `tab:n2`) | `LOG.md` F46, F41, F45 and the run notebooks |
| Settings (`tab:hp1`, `tab:hp2`, `tab:hp3`) | the code: `wnet.py`, `shifts.py`, `ants.py`, `pick.py`, `evolve.py`, `cellnet.py`, fx10a |
| Cost (`tab:cost`) | times printed in the run notebooks; peak GPU memory was never measured |

**Found while writing:** the MAX-MIN colony in fx10a stops after ten rounds without improvement. 54 % of its 320 runs used fewer than 1,000 evaluations (mean 706). The short draft said that all methods got 1,000; this is corrected in Section VI and in the limitations. ACS used the full budget.

**Two Holm values for ACO against ACS:** 0.036 over 7 tests (`fx10a_comparisons.csv`), 0.067 over the 11 tests of the logged rule (`summary.md`). The paper uses 0.067.

**Number check, long version:** the script found every number in the logs or result files except the table values that come from the scan files, the published papers, the code, or the per-seed count. Those were compared with our notes, not by the script.
