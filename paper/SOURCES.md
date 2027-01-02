# Sources of the numbers in `main.tex`

*2 January 2027. Draft of the ready sections. Plan: `docs/PAPER_ONE_OUTLINE.md`. F-numbers up to F25 are in `fixes/FIXES_LOG.md` (branch `fixes`; F24-F25 on `ua-moaco`), F26 and later in `journal/LOG.md` (branch `V2`).*

## Where each part comes from

| Part of the paper | Source |
|---|---|
| Sec. III data, folds, P1/P2 | `journal/LOG.md` F27-F32; `journal/code/jdata.py`; cells: F42, `journal/code/cells.py` |
| Sec. III what had been seen before | F23 and limitations of the old draft (`fixes`), F48 (`V2`), E1 in `docs/V11_LOG.md` (`phase-2`) |
| Sec. IV System 1 | old draft, method section (`fixes`: `new_paper/paper/main.tex`) and its `SOURCES.md` |
| Sec. V System 2 | `journal/code/wnet.py`, `jdata.py`, `shifts.py`; F27, F29 (slice step) |
| Sec. VI search methods | F18-F21 (System 1), F30 + `ants.py` (ShiftColony), F31 (fusion), F37 and F40 (room, mask score), F42 + `pick.py`, `evolve.py`, `cellnet.py` (N1-N3) |
| Table II and Fig. 2, 3 (System 1) | `fixes`: `new_paper/outputs/fx10_report_output/results/fx10_report/` (`fx10a_methods.csv`, `fx10_rules.csv`); picture: fx10c |
| Table III and Fig. 4 (System 2) | `journal/output/j7-runned.ipynb` (`table_systems`) |
| Three seeds of the final system | `journal/output/j7-runned.ipynb` (`table_seeds`); rule F51, result F53 |
| Exam-by-exam look, repeated exams | `journal/output/j6d-runned.ipynb`; F53 |
| Table IV (Prostate158) | `journal/output/j7-runned.ipynb` (`table_prostate158`); rule and verdict: F32, F50 |
| Table V (parts) | `journal/LOG.md` F43 (rule), F47 (A1 results) |
| Table VI and Fig. 5 (optimisers) | `fx10_report/` (`fx10a_anytime.csv`, `fx10_t6_nic_vs_dv.csv`, `summary.md`) |
| Fig. 6 (true score) | `FIXES_LOG.md` F16 |
| Table VII (training changes) | `journal/LOG.md` F46 (J4d) |
| Fusion tuning, mask score | `journal/LOG.md` F48 (J5c) and the M1 and M2 result entries |
| Table VIII (N1-N3) | `journal/LOG.md` F44 (N1), F45 (N2), F46 (N3) |
| Table IX (13 problems) | `docs/EXPERIMENT_MAP.md`, section 3; "Rule" column checked against the logs |

## Checks done

- A script compared all 223 different decimal numbers with the logs and result files. All were found, 3 of them after rounding (0.1355, 0.5305, 0.4621), except 99.5 (the image percentile, from `wnet.py`/`jdata.py`).
  - This shows that a number exists in a source, not that it stands in the right sentence. The main sentences were also read against the log.
- Environments and braces balance; every `\cite` has an entry, every `\ref` a label, every figure a file.
- **Not compiled:** no LaTeX is installed on this computer.

## Differences between a log and the paper

- **Simulated annealing** is a rival in the whole paper. The rule of fx10 (F18) had grouped it with the nature-inspired methods. Section VI says so.
- **ShiftColony's lowest pheromone** is 0.01. F30 first said 0.05 and then records the change to 0.01.

## References to check before submission

- Title and authors read on arXiv: Mamba-Sea, Little W-Net, Bridged U-Net, RankSEG, random channel pruning, Molchanov (pruning), nnU-Net Revisited. Volume and pages are missing where they were not seen.
- **Not checked, written from memory:** `caicedo2019dsb`, `mohamed2020gsk`, `bergstra2011tpe`, `miller2000cgp`, and nine entries of the old draft (`dorigo1997acs`, `hansen2001cmaes`, `storn1997de`, `demsar2006`, `friedman1937`, `sorensen2015metaphor`, `bergstra2012random`, `wang2023sammed3d`, `robinson2019qc`).
- Mamba-Sea's 0.900 and its P1 rule must be read once more in the PDF before we cite them.

## Still to fill (`\todo` in the text)

| Where | Needs |
|---|---|
| Prostate158 with every exam counted once | J6e (rule F54) |
| Abstract, introduction, related work, discussion, conclusion | reading the closest papers in full; the results above |
| Declarations | public repository link, competing interests, author contributions |
