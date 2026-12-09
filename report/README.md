# Report draft

First draft of the final report (10 November 2026). Deadline: 11 January 2027. Requirements are in `../ProjectInstructions.md`, "Final report": a short conference paper in English, five pages excluding tables, figures and references, in the course template (LaTeX preferred).

## Files

| File | Contents |
|---|---|
| `main.tex` | The draft, in the course LaTeX conference template (Canvas, Templates page: `conference_101719.tex`) |
| `appendix.tex` | The appendix (one table: CV scores of all model variants), included by `\input{appendix}` in `main.tex`. Comment that line out to build without it. |
| `IEEEtran.cls` | The class file from the course template (V1.8b), so the build does not depend on the installed version |
| `references.bib` | BibTeX entries. Entries marked `CHECK` have not been compared with the publication |
| `figures/make_figures.py` | Draws the four figures from the committed result files; fits no model and computes no new score |
| `figures/report_numbers.py` | Prints the rows of Tables I and II, of further tables that are not in the report at present, and the numbers quoted in "Model and Feature Selection", from the same files |
| `figures/fig_scores.pdf`, `fig_impact.pdf`, `fig_feature_sets.pdf`, `fig_holdout.pdf` | Fig. 1 to Fig. 4 |

## Build

```bash
.venv/bin/python report/figures/make_figures.py
.venv/bin/python report/figures/report_numbers.py   # to check the tables against the result files
cd report && latexmk -pdf main.tex
```

`main.pdf` and the LaTeX build files are not committed.

## Open points in the text

Every `TODO` in `main.tex` is something the group has to decide, check or fill in. Search for `TODO` (the keywords are still `todo`). The larger ones are also steps in `../FINISHING_PLAN.md`.

## Where the numbers come from

The sections "Model Choices", "Experimental Setup" and "Model and Feature Selection" use the final CV runs (modelling plan, Phase 11) and the third hold-out evaluation of 2 December 2026. The two-stage models, the ensembles and LightGBM and XGBoost with a reused configuration are left out of the report (3 December 2026), so its counts cover 10 model variants for delay and 9 for severity. Only the feature-removal experiment (Fig. 2) uses a reused configuration, which the report calls a fixed configuration. The other sections are still to be written or revised.

Paths are relative to `frankfurt_munich/advanced_modeling/`.

| In the report | Source |
|---|---|
| Fig. 1 and Table II (CV scores, model variants against tuned LightGBM) | `fold_metrics.csv` of the latest run of each experiment under `results/` |
| Choices of the selection step (no table at present) | `search_results.csv` of the runs with automatically chosen feature groups (`*_auto_groups`) |
| Fig. 2 and the single-feature statements | `results/feature_impact.csv` (modelling plan, step 11.8) |
| Fig. 3 and Table I (weather feature sets against railway only) | `fold_metrics.csv`, as for Table II |
| Fig. 4 and the hold-out counts | `results/advanced_holdout/` (`scores.csv`, `references.csv`, the comparison files and `registration.json`); `report_numbers.py` prints the counts over the 80 registered models and the 160 intervals |
| Fig. 4, row "Observations + forecasts" | `results/advanced_holdout_added_pair/`, written by `advanced_modeling/added_holdout_pair.py` from the saved predictions of the third hold-out evaluation (same bootstrap). This comparison was not part of that evaluation and was added on 9 December 2026. |
