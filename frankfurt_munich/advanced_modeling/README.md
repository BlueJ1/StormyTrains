# Advanced modelling: Frankfurt (Main) Hbf → München Hbf

The experiments of the [advanced modelling plan](PLAN.md), added in PR #12: inputs known at the cutoff, new feature groups, nested tuning, other model families, ensembles, neural networks, transfer learning, and the one-time hold-out evaluation of railway-only against weather models. The plan is also published at https://claude.ai/artifact/KAso5U9ubq5rFxMy7juUna (same content as `PLAN.md` and `plan.html`).

**Outcome.** Most of this work is exploratory screening, scored on the same five CV week folds as [`../modeling/`](../modeling/README.md). New input features gave the clearest gains: recent reliability (step 2.1) reached the minimum gain we agreed on in advance (D12: 0.1 min RMSE, 0.003 log loss) in 17 of 20 comparisons, and all new groups together in 19 of 20. Changes to the learner rarely helped. Seed and configuration bagging reached it in 8 of 120 comparisons and pooling the horizons in 6 of 20. The two-stage models, CatBoost, the explainable boosting machine, the distributional models, calibration, stacking, weighted ensembles and corridor or network transfer never did, and the plain MLP never did against LightGBM. In the second hold-out evaluation (24 November 2026), the finalists are LightGBM with nested tuning and automatically chosen feature groups for all ten tasks and horizons, each with four feature sets (railway only, observed weather, forecasts, both). On the 23 hold-out weeks, neither observed weather nor forecasts improved either task. 33 of the 50 comparisons are exactly zero because both models are the same, and the only interval that excludes zero shows observed weather raising delay RMSE at 24 h by 0.143 min (95% interval 0.039 to 0.246). The first hold-out evaluation (6 November 2026), with LightGBM and linear regression as finalists, found no gain from observed weather either: all ten 95% intervals included zero.

## Layout

| Files | Purpose |
|---|---|
| `scheduled_timetable.py`, `history_features.py`, `recent_reliability.py`, `holiday_features.py` | Inputs known at the cutoff, built from the plan and change snapshots: planned timetable, live delay and its dynamics, recent reliability, network state, holidays |
| `build_advanced_weather.py`, `build_corridor_inputs.py`, `network_transfer.py`, `sequence_inputs.py` | Weather on the planned route, other corridors (8.3), network-wide delay pairs (8.4), upstream sequences (7.5) |
| `build_forecast_weather.py` | GFS forecast weather for the hours of the planned journey (step 10.8, decision D17), alongside the observed weather |
| `build_extreme_weather.py`, `extreme_weather_weights.json` | Heat and extreme-weather columns from the DWD observations (step 11.1, decision D20): heat above 30 °C, 24-hour rain above 30 mm and gusts above 22 m/s, each averaged over the route stations, and the weights that combine them. Built for the CV set and read by the runs of Phase 11 (below), made on 30 November and 1 December 2026. The hold-out build runs only after the hold-out gate has passed and only with the weights file whose checksum the committed registration stores |
| `extreme_weather_columns.py`, `extreme_weather_outcomes.py`, `phase11_comparisons.py`, `merge_horizons.py` | Phase 11: the names of the heat and extreme-weather columns, the outcome shares on heat, rain and gust days in the CV set (step 11.2), the eleven comparisons of the new feature sets (decision D21), and the merge of a run split by prediction time into one run folder (finishing plan H3) |
| `feature_impact.py` | Impact of every feature (step 11.8): the variants that drop each column from the full set with all weather or add it to timetable-only, the permutation importance and SHAP values of the full run, and the tables below |
| `holdout_gate.py` | Refuses to build hold-out inputs unless the code still matches the checksums stored in the committed finalist list (`finalists.json`) |
| `run_advanced.py`, `experiment_specs.py`, `experiment_models.py`, `advanced_data.py` | The CV steps of the plan: which runs exist (model, inputs and feature set), their models and inputs |
| `representations.py`, `group_selection.py`, `decomposed.py`, `ensembles.py`, `extra_models.py`, `distributions.py`, `neural.py`, `gated_neural.py`, `sequence_model.py`, `corridor_transfer.py` | Phase 1 and 3 to 8 methods |
| `compare.py`, `report_cv.py`, `audit_cv_results.py` | Paired fold comparisons, the CV tables below, and the output audit of the CV runs |
| `run_final.py`, `final_analysis.py`, `result_plots.py`, `finalists.json` | Registration of finalists and the hold-out evaluation |
| `flat_searches/` | The eight flat searches of the first models (LightGBM and XGBoost, with and without weather, both tasks), moved from `../modeling/results/` on 16 November 2026 |
| `results/` | One folder per CV experiment, `results/advanced_holdout/` (third hold-out evaluation), `results/advanced_holdout_second/` and `results/advanced_holdout_first/` (the second and the first, each with its finalist list) |
| `tests/` | `.venv/bin/python -m pytest frankfurt_munich/advanced_modeling/tests` |
| `_paths.py` | Puts `../modeling` and `..` on the import path |

The cross-validation, tuning, feature sets and model factories are shared with the earlier models in `../modeling/` (`cv.py`, `tuning.py`, `features.py`, `models.py`, `data.py`). Generated inputs are written to `../data/advanced/`, which is not committed. The distributional learners need the separate environment in [requirements-distributions.txt](requirements-distributions.txt).

## Inputs and runs

The earlier scores in [`../modeling/`](../modeling/README.md) use recorded-route inputs. `run_advanced.py` runs the CV experiments in [PLAN.md](PLAN.md) with the new cutoff-specific inputs. It keeps the same prediction rows and week folds. The recorded route fields are available only in the step 0.7 leakage comparison and the historical reproduction commands.

The advanced runner reads generated CV inputs in `../data/advanced/`. It requires the timestamped timetable and reconstructed live-delay data and checks that they cover the same prediction keys. It reads advanced weather only for runs with weather.

Download the 27 `monthly_processed_data_plan` files for July 2024 through September 2026 into `data/monthly_processed_data_plan/`. [Pinned plan archive](https://huggingface.co/datasets/piebro/deutsche-bahn-data/tree/d27b9c413536bb5fe393954371f572050e55176b/monthly_processed_data_plan)

The legacy fetcher used the requested timetable hour in plan filenames. Following the user decision on 5 November 2026, the primary build accepts these legacy fields regardless of fetch time, using the earliest plan per stop as its static schedule. Following the decision of 12 November 2026, the plans with exact request stamps (from 3 November 2025) are treated the same way. The 45-minute bound applies to the separate change archive. [Legacy fetcher](https://github.com/piebro/deutsche-bahn-data/blob/f19888b770a68d5f9010adac33af70e400e2395d/fetch_data.py)

The prediction cohort supplies the planned Frankfurt departure and München arrival. The additional timetable fields come from the scheduled train's plan available at the cutoff. If the branch is unavailable, the weather pipeline retains the two endpoint temperatures and leaves the route aggregates missing. The live delay requires both a visible change report and a visible plan. For retained replacements, the scheduled service supplies live history until the link to the replacement becomes visible. When the monthly files record no replaced train (17 CV journeys), no other scheduled train is known, and the operated run supplies the history as for an ordinary train. Those runs have no plan snapshot, so `current_delay` stays missing for them; only the report count is filled. Seven further CV replacements name a replaced train that no plan matched, and their history stays missing.

Recent-reliability candidates come from the same target-free stop roster for CV and holdout. Both builds reconstruct past outcomes from snapshots available at each cutoff. The resulting rates describe journeys with observed outcomes. A missing arrival report stays unknown. An archive check found a destination arrival report somewhere in the snapshots for 16,550 of 16,551 completed CV journeys. That check measures archive coverage. At an individual cutoff, the builder still requires a visible report and an arrival time at or before the cutoff.

Input coverage after the rebuild of 13 November 2026 (corrected dataset, static plans in both archive periods). The CV results below were rerun on these inputs (finishing plan B4, 13–15 November 2026).

| Input coverage | 24 h | 6 h | 1 h | 20 min | 0 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| CV prediction rows | 17,463 | 17,366 | 17,096 | 16,975 | 16,926 |
| Planned route available | 17,364 | 17,267 | 16,998 | 16,878 | 16,830 |
| Weather branch available | 17,363 | 17,266 | 16,997 | 16,877 | 16,829 |
| Snapshot-based `current_delay` used by models | — | — | 6,654 | 7,331 | 8,758 |
| GFS forecast, route features (built 17 November 2026) | 17,363 | 17,266 | 16,997 | 16,877 | 16,829 |
| Heat and extreme-weather columns (step 11.1) | 17,363 | 17,266 | 16,997 | 16,877 | 16,829 |

The GFS forecast Frankfurt temperature is known for every CV row and the München temperature for all but 10 (two journeys on 30 September 2026 arrive after the end of the extract); the route features need the weather branch, like the observed weather. Each row uses the latest GFS run that started by its cutoff (a run counts as available from its start, decision D17) and the hours from the planned departure to the planned arrival. The forecast runs of step 10.9 use them in CV (results below), and the second hold-out evaluation (step 10.6, finishing plan B6) used them on the hold-out weeks.

The snapshot-based `current_delay` is missing for about half the rows because the archive fetched live updates in blocks about six hours apart: for most journeys the last fetch before the cutoff came before the train had reported from any stop before Frankfurt (finishing plan B1). Since 13 November 2026 it does not use the departure from Frankfurt itself, as in the dataset's `current_delay`.

Inputs that follow the archive's fetch clock rather than the trains are not used (decisions of 13 November 2026): the network state (step 2.5; its builder `network_state.py` was deleted, see the git history), the corridor reliability over 3 h, the time since the last report and `current_delay_change_min`. When the latest report is an arrival, `current_delay` counts the time the train has stood there since its planned departure only if the same snapshot shows the departure after the cutoff, or the stop is Frankfurt. The scheduled train type is missing for 24 of the 230 kept replacement journeys, whose replaced train no plan matched; the loader sets it to `unknown`.

```bash
.venv/bin/python frankfurt_munich/advanced_modeling/scheduled_timetable.py
.venv/bin/python frankfurt_munich/advanced_modeling/history_features.py --feature all
.venv/bin/python frankfurt_munich/advanced_modeling/build_advanced_weather.py
.venv/bin/python frankfurt_munich/advanced_modeling/build_forecast_weather.py
.venv/bin/python frankfurt_munich/advanced_modeling/build_extreme_weather.py
.venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 0.7 --jobs 4
.venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 1.1 --jobs 4
.venv/bin/python frankfurt_munich/advanced_modeling/report_cv.py --write-readme
```

`run_advanced.py --help` lists the CV steps and filters. Each weather run has two forecast versions (decision D17, step 10.9): `_forecast` (GFS forecasts in place of the observations) and `_weather_forecast` (observations plus forecasts), except XGBoost with nested tuning, CatBoost and the runs built on them. `--weather-arm` picks the feature sets to run (`railway`, `weather`, `forecast`, `weather_forecast`), and `audit_cv_results.py --arm` audits only those. Both forecast versions reuse the observed-weather flat configuration. Fixed configurations come from the eight flat searches of the first models in `flat_searches/`: `config.json` gives the configuration chosen per prediction time, and `search_results.csv` supplies the top-five averages of the configuration bagging (step 5.2). The runs record these sources relative to `flat_searches/`. Following the user decision on 5 November, remaining booster and CatBoost searches use 20 configurations inside each outer training set. Six completed 50-configuration baseline searches also supply budget-matched 20-configuration controls by reusing their fixed first 20 inner-score rows and refitting the outer models. The saved configurations link to the original searches. The starting-score tables below and each run configuration record the actual count. Final registration uses at most 20 configurations. Neural searches use eight. The `auto_groups` and `auto_representations` options to `--nested-variant` also select features inside each outer training set. For runs with weather, `auto_groups` (automatically chosen feature groups) has a second step, the weather selection step (decided 23 November 2026, review of PR #18): starting from the railway groups that the first step chose, it screens all of the run's weather groups, none, and each group dropped once (observed and forecast groups separately), over the same three configurations; ties keep all weather. The fold's choice is saved as `weather_variant`. The eight weather runs of step 0.8 with `auto_groups` were rerun with it on 23–24 November 2026 from commit `432a86e`. Over their 200 outer folds it kept all weather in 19, dropped all weather in 71 and dropped one group in 110 (most often precipitation: observed 26, forecast 24). A variant fixed after seeing the exploratory results retains that label even when its parameters are tuned again.

When running a subset of horizons with `--prediction-time`, set a separate `--results-dir`. Reports and registration select the latest timestamp in each run directory, so a partial run in the main results directory can replace the complete run in those reports.

The model-family screens use the cutoff-safe base columns for their learner comparisons. The boosters with nested tuning and automatically chosen feature groups (step 0.8) evaluate the expanded Phase 2 inputs separately.
The corrected policy ranks each feature variant by its best inner-fold score across the first three configurations in the same search. It then tunes the selected variant over the full 20 configurations. The extra screening fits reuse configurations from that budget.

All 354 active CV runs were repeated on the rebuilt inputs at commit `7e0e96a` (finishing plan B4, 13–15 November 2026): the 366 runs of the rebuild decision (D14) less the four network-state runs (2.5) and the eight network-state ablations in 3.1, dropped on 13 November. The four observed-weather `auto_groups` runs of step 0.8 come from the rerun at `432a86e` (above), so the audit takes both commits; all 354 passed (`audit_cv_results.py --commit 7e0e96a2569f4722c545856aeae96c0170d7ee80 432a86e53e5a9bda366207f7c1a8c562c56751bb`). It checks that each run has its files, was made from a clean commit, has the expected horizons with five folds each, and has summaries equal to its fold means. It also checks that the saved predictions cover every CV row once in its committed fold, are valid, and reproduce the fold scores. The automatic feature-group selection reached the minimum gain we agreed on (D12: 0.1 min RMSE, 0.003 log loss) in 19 of 20 LightGBM comparisons and 13 of 20 XGBoost comparisons. Before the weather selection step it was 20 of 20; LightGBM severity with weather at 24 h now improves by 0.0023, below the minimum. None of the 12 network-transfer comparisons reached it.

The 12 random forest and support vector regression runs of step 0.8 (decision D18) were run on 25–26 November 2026 from commit `a9911e4` on the university machine arrhenius, not on the laptop. They use nested tuning with 20 configurations on the base inputs, in all four feature sets, and are in the step 0.8 table below. All 12 passed the output audit (`audit_cv_results.py --steps 0.8 --arm railway weather forecast weather_forecast --commit a9911e49f28dd22b025dc9bb2b219693e1ff1d94`). The environment differs from the laptop's (x86_64 instead of arm64, numpy 2.5.4, pyarrow 26.0.0, CPU build of torch); each run's `config.json` records it under `runtime`. These runs are not in the counts of 354 and 364 above and not in `forecast_comparisons.py`. Their 12 result folders were committed on 30 November 2026; the pull request of the runs (#23) had left them out.

The 364 forecast runs (decision D17, step 10.9, finishing plan B17) were run on 19–20 November 2026 from commit `7300d61`; their four `auto_groups` runs of step 0.8 come from the rerun at `432a86e`. All 364 passed the output audit (`audit_cv_results.py --commit 7300d61bf69e7c504b15a327c48092b6a8532481 432a86e53e5a9bda366207f7c1a8c562c56751bb --arm forecast weather_forecast --accept-b17-dirty-flag`). 356 of them recorded "(uncommitted changes)" although nothing outside `results/` had changed: `cv.git_commit` read its `results/` exclusion relative to `modeling/`, so new advanced results counted as changes. The exclusion is now anchored at the repository top, and the audit option accepts the flag only for forecast runs from `7300d61` (group decision, 20 November 2026). `forecast_comparisons.py` pairs each forecast run with the run of the same step, model and variant in the other feature sets. It writes the differences fold by fold (same folds for both runs), and whether their mean reaches the minimum gain, to `results/forecast_arm_comparisons.csv`. They are exploratory unless both runs use nested tuning. The summary leaves out the recorded-route leakage diagnostic (0.7) and pairs whose two runs have the same inputs at every horizon (group-ablation variants of 3.1 that contain neither run's weather) and keeps ties. For the linear models and boosters:

| Comparison (first against second) | Comparisons | First ahead by the minimum gain | Second ahead by the minimum gain | First has the lower mean |
| --- | --- | --- | --- | --- |
| Forecasts against railway only | 234 | 3 | 29 | 119 |
| Forecasts against observations | 426 | 43 | 8 | 343 |
| Observations plus forecasts against observations | 506 | 5 | 4 | 186 |
| Observations plus forecasts against forecasts | 506 | 0 | 76 | 72 |

The `configuration` column of the CSV matters for the first row. Fixed-configuration boosters take the flat search of their own feature set (D2), so in 149 of the 234 comparisons the forecast run used the observed-weather configuration and the railway run the railway one; railway only reached the minimum gain in 23 of these and forecasts in none. These pairs compare two pipelines, not inputs alone. Of the other 85, 65 share a configuration (forecasts ahead by the minimum gain in 2, railway only in 6) and 20 are tuned separately for each feature set (1 and 0).

Forecasts did better than observations but not better than railway inputs alone, and neither source added anything to the other. The EBM and the neural networks did worse with either source than with railway inputs alone (railway only ahead by the minimum gain in 36 of 66 comparisons with forecasts), less so with forecasts than with observations (forecasts ahead by the minimum gain in 45 of 66). LightGBMLSS (4.2, 6.5) is unstable in every run, with fold RMSE up to 24,340 min, and its pairs are not interpreted. Forecast extremes (step 1.5) reached the minimum gain against the same run's raw inputs in 5 of 10 comparisons with forecasts alone and 7 of 10 with both sources; the 24-hour forecast change reached it in none and was worse by the minimum gain in 2 and 4. The weather subsets (step 3.4) reached the minimum gain against all weather of their run in 1 of 40 (forecasts) and 8 of 40 (both). In the group ablation (step 3.1), adding forecast temperature to timetable-only inputs reached the minimum gain in all 20 comparisons of each feature set, the other forecast groups in none, and dropping a forecast group from the full inputs in none of 80 per feature set.

The review of 10 November asked for the neural networks and the pooled model to be compared with LightGBM with nested tuning (step 0.8), not only with the MLP or the fixed-configuration booster. These comparisons use the same fold-by-fold differences (`compare.py`), against the step 0.8 LightGBM run of the same task and feature set on the same horizons:

| Step | Comparisons | Lower mean error than LightGBM with nested tuning | Reached minimum gain |
| --- | ---: | ---: | ---: |
| 7.1 MLP | 20 | 0 | 0 |
| 7.2 multi-task MLP | 20 | 0 | 0 |
| 7.3 TabGNS | 20 | 0 | 0 |
| 7.4 RealMLP and TabM | 40 | 1 | 0 |
| 7.5 GRU (1 h on) | 12 | 0 | 0 |
| 8.2 pooled prediction times (exploratory) | 20 | 19 | 4 |

The one neural network with a lower mean error is TabM with weather for delay at 24 h (0.010 min, three folds improved). The pooled model reached the minimum gain for severity at 0 min, for severity with weather at 1 h and 20 min, and for delay with weather at 6 h. The pooled models reuse flat-search configurations, so these comparisons are exploratory.

The distributional models (steps 6.5 and 4.2) use a separate Python 3.13 environment with [requirements-distributions.txt](requirements-distributions.txt). NGBoost and LightGBMLSS constrain dependencies to older releases than the main environment uses. In the CV rerun on the corrected inputs (finishing plan B4) they ran in that environment with `OMP_NUM_THREADS=1`, for example `OMP_NUM_THREADS=1 <distribution-python> frankfurt_munich/advanced_modeling/run_advanced.py 6.5 --jobs 3`. Set it as well when `run_final.py evaluate` is given `--distribution-python`. Without that setting LightGBMLSS crashes on macOS, because scikit-learn, LightGBM and torch each load their own OpenMP runtime. The models are single-threaded, so the setting does not change their results. The run of 4.2 and 6.5 before the rebuild had recorded the main environment's numpy, pandas and scikit-learn versions, not these pins.

The LightGBMLSS adapter standardizes delay within each training fold and returns the Gaussian mixture in minutes. Fitting uses the package's Gumbel-softmax relaxation. Prediction uses softmax weights from the fitted logits, giving a mean and CDF independent of prediction batch order. [LightGBMLSS API reference](https://statmixedml.github.io/LightGBMLSS/api/)

The transfer from other corridors (step 8.3) uses railway inputs from the three auxiliary corridors. The builder drops ambiguous shared departures, replacements and additional endpoint stops. Each fit admits only source runs whose origin, run start, planned destination and reported outcome weeks are eligible. The inner and outer fits also exclude validation journey IDs. The network-wide delay propagation (step 8.4) applies the same run exclusion and checks the planned, reported and cutoff weeks of its network pairs.

```bash
.venv/bin/python frankfurt_munich/advanced_modeling/build_corridor_inputs.py
.venv/bin/python frankfurt_munich/advanced_modeling/network_transfer.py
.venv/bin/python frankfurt_munich/advanced_modeling/sequence_inputs.py
```

### Heat and extreme weather (Phase 11)

Phase 11 of the plan (decisions D20–D23) adds two columns, each a weather group of one column: `heat_degree_hours_24h_log` (heat) and `extreme_weather_24h_log` (extreme weather: heat, rain and gusts combined). Its 164 CV runs are the final ones of the project; they were made on 30 November and 1 December 2026 from commit `4b6018e` and passed the output audit (steps 11.4 to 11.7). Below: how the runs are named and made, the outcome shares on heat, rain and gust days (11.2), the eleven comparisons of the new feature sets (11.9) and the impact of every feature (11.8). How the finalists are registered from these runs and scored on the hold-out weeks is described under "Hold-out evaluation".

A run can use four weather sources: observed weather, forecasts, heat and extreme weather. The name of its folder ends with the sources it uses, in that order: `advanced_0_7_lightgbm_heat`, `advanced_0_8_xgboost_forecast_extreme_weather_auto_groups`, and `weather_forecast_heat_extreme_weather` for all weather. The four new feature sets add heat, extreme weather, forecasts plus heat, or forecasts plus extreme weather to the railway features. All weather adds every weather source. It exists only for LightGBM and XGBoost with nested tuning and automatically chosen feature groups (step 11.5) and for the impact of every feature (step 11.8), where the full feature set has 48 columns at 24 h and 6 h and 51 from 1 h on.

The 164 runs are listed in `experiment_specs.phase11_runs`, apart from the runs of the earlier phases, whose names and inputs are unchanged. `--phase11` runs them by the step whose design they repeat:

```bash
.venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 0.7 --phase11 --jobs 4
.venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 0.8 --phase11 --weather-arm heat extreme_weather --jobs 4
.venv/bin/python frankfurt_munich/advanced_modeling/audit_cv_results.py --phase11 --commit <commit of the runs>
.venv/bin/python frankfurt_munich/advanced_modeling/phase11_comparisons.py
```

| Step given with `--phase11` | Runs | What they are |
| --- | ---: | --- |
| 0.7 | 24 | Linear and logistic regression, LightGBM and XGBoost with fixed configurations, in the four new feature sets (plan step 11.4) |
| 0.8 | 56 | LightGBM, XGBoost, random forest and SVR with nested tuning in the four new feature sets (28 runs); LightGBM and XGBoost with automatically chosen feature groups in the four new feature sets and with all weather (20); XGBoost with forecasts and with observations plus forecasts, with nested tuning alone and with chosen feature groups, which did not exist yet (8) (11.5) |
| 7.1, 7.2, 7.4 | 32 | MLP and multi-task MLP in the four new feature sets; TabM with a search in the four earlier and the four new feature sets (11.6) |
| 4.1, 4.3, 4.4, 4.5 | 16 | The two-stage models in the four new feature sets (11.7) |
| 5.1, 5.3, 5.4 | 36 | The averages, the greedy weighted ensemble and stacking in the four new feature sets (11.7). The averages (5.1) combine the saved predictions of the step 0.7 runs of the same feature set. The weighted ensemble (5.3) and stacking (5.4) fit their members again and are then compared with those 0.7 runs. So the 0.7 runs come first |

For the runs of Phase 11 the audit also checks that each saved `config.json` is that of the planned run. Name, step, task, model, variant and feature set must be recorded and right. A nested search must have the planned number of candidates and selection steps, and chosen settings for exactly the planned prediction times and outer folds 1 to 5. Each chosen setting must be the candidate of the planned search with the same number. A TabM run also saves its five candidates, which must be those of step 11.6. A fixed configuration must come from exactly the planned flat search, with that search's settings saved at each planned prediction time. An average's members must be the step 0.7 runs of the same feature set, and the weighted ensemble and stacking must name the models they fit and the flat search of each. The audit prints `FAIL` with the reasons for each run that does not pass. Its exit code is 0 when every selected run passes, 1 when a run fails and 2 when no run matches the selection.

The runs are spread over several machines (finishing plan H3), all from the same commit. Three options choose a part of a step's runs: `--model` the models, `--variant` a variant such as `auto_groups` (`--variant ""` the runs without a variant), and `--weather-arm` the feature sets:

```bash
# LightGBM and XGBoost with nested tuning and no group selection (20 runs)
.venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 0.8 --phase11 --model lightgbm lightgbm_classifier xgboost xgboost_classifier --variant "" --jobs 16
# random forest and SVR (12 runs)
.venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 0.8 --phase11 --model random_forest random_forest_classifier svr --jobs 8
# one booster with automatically chosen feature groups, one feature set (1 of the 24 such runs)
.venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 0.8 --phase11 --variant auto_groups --model xgboost_classifier --weather-arm heat
# TabM for delay on the first GPU, three feature sets (3 of the 16 TabM runs)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 7.4 --phase11 --device cuda --model tabm --weather-arm railway heat extreme_weather
```

After a run the runner compares it with the run it builds on (for a run with chosen groups, the same model with nested tuning alone), and prints "comparison pending" when that run, or its saved predictions (which are not in git), is on another machine. The ensembles of 5.1, 5.3 and 5.4 do the same when their step 0.7 runs are not there. Once all result folders are gathered in `results/`, the same command with `--compare-only` writes those comparisons without fitting anything.

Fixed-configuration boosters use the flat search of the observed-weather models when the run has observed weather or forecasts, and the railway one otherwise. Heat and extreme weather alone therefore run with the railway configuration. The weather selection step of `auto_groups` applies to every run with a weather source. With heat or extreme weather alone the run has one weather group, and the step compares keeping it with dropping it. With all weather it has ten groups (four observed, four forecast, heat, extreme weather).

TabM (step 7.4) now searches five settings inside each outer training set: the library default and four drawn from `tuning.SPACES["tabm"]` (decision D21, step 11.6). By group decision of 30 November 2026 these runs keep the names of the earlier TabM runs (`advanced_7_4_tabm` and so on). Reports read the latest run in each folder, so once the new runs exist they replace the runs with the default settings in the tables below. By decision of the same day the TabM runs were made on GPUs: on T4 GPUs on Kaggle (12 hours) and on Google Colab, and four of them on an L4 GPU on Colab (step 11.6): `run_advanced.py 7.4 --phase11 --device cuda` sends the fits of step 7.4 to the named device (default `cpu`; with several GPUs, choose one per process with `CUDA_VISIBLE_DEVICES`), and `config.json` saves it under `device`. A run saved without that entry was fitted on the CPU. A fit on a GPU need not give exactly the numbers of the same fit on a CPU.

`phase11_comparisons.py` pairs the runs for the eleven comparisons of D21 (36 model variants, 18 per target, so 396 pairs of runs) and writes the fold-by-fold differences to `results/phase11_comparisons.csv`. Every pair is labelled exploratory (rule 4 of the plan). Each row also names where the configurations of its two runs come from (the nested search, or the flat searches of a fixed configuration, for an average and for the weighted ensemble and stacking those of every member), their package versions and their commits. The script writes nothing unless every run of the pairs exists and its newest saved run passes the check of the audit; otherwise it lists the runs concerned and stops with an error. This guards the TabM folders: until a feature set has its TabM run with the search, the newest run there is the one with the default settings, and a comparison with it would not be between runs tuned the same way. `forecast_comparisons.py` labels such a pair "search in one run only".

#### Outcome shares on heat, rain and gust days (step 11.2)

`extreme_weather_outcomes.py` splits the CV prediction rows by whether a station of the planned route was beyond the onset in the 24 hours up to the cutoff: a temperature above 30 °C, more than 30 mm of rain, or a gust above 22 m/s. It writes every number, also fold by fold and for the rows without the condition, to [results/extreme_weather_outcomes.csv](results/extreme_weather_outcomes.csv). The table is descriptive: no model is fitted, no hold-out row is read and nothing is chosen with it. "Rows with" and "Days with" count the prediction rows and the days with the condition. "Folds higher with" counts the folds in which the value is higher with the condition than without. The mean delay is the arrival delay of the journeys that completed.

| Condition | Prediction time | Rows with | Days with | 60+ min or cancelled: with | 60+ min or cancelled: without | 60+ min or cancelled: folds higher with | Mean delay (min): with | Mean delay (min): without | Mean delay: folds higher with |
|---|---|---|---|---|---|---|---|---|---|
| heat | 24h | 2,448 | 115 | 17.1% | 10.5% | 5 of 5 | 23.7 | 17.5 | 5 of 5 |
| heat | 6h | 2,307 | 109 | 16.4% | 10.2% | 5 of 5 | 22.9 | 17.7 | 4 of 5 |
| heat | 1h | 2,371 | 114 | 14.8% | 8.8% | 5 of 5 | 23.1 | 17.6 | 4 of 5 |
| heat | 20min | 2,341 | 114 | 13.8% | 8.2% | 5 of 5 | 23.1 | 17.6 | 4 of 5 |
| heat | 0min | 2,340 | 115 | 13.6% | 8.0% | 5 of 5 | 23.1 | 17.6 | 4 of 5 |
| rain | 24h | 356 | 38 | 13.5% | 11.4% | 3 of 5 | 21.3 | 18.3 | 4 of 5 |
| rain | 6h | 358 | 32 | 15.1% | 10.9% | 4 of 5 | 22.9 | 18.3 | 3 of 5 |
| rain | 1h | 345 | 36 | 15.1% | 9.5% | 3 of 5 | 24.6 | 18.3 | 3 of 5 |
| rain | 20min | 340 | 37 | 14.4% | 8.9% | 3 of 5 | 25.4 | 18.2 | 3 of 5 |
| rain | 0min | 342 | 37 | 14.3% | 8.6% | 4 of 5 | 25.4 | 18.2 | 3 of 5 |
| gust | 24h | 314 | 33 | 10.8% | 11.5% | 2 of 5 | 17.7 | 18.4 | 2 of 5 |
| gust | 6h | 324 | 27 | 11.4% | 11.0% | 2 of 5 | 21.6 | 18.3 | 2 of 5 |
| gust | 1h | 313 | 34 | 11.8% | 9.6% | 2 of 5 | 22.2 | 18.3 | 2 of 5 |
| gust | 20min | 308 | 34 | 11.0% | 9.0% | 2 of 5 | 21.9 | 18.3 | 2 of 5 |
| gust | 0min | 309 | 33 | 11.3% | 8.7% | 2 of 5 | 22.2 | 18.3 | 2 of 5 |

At every prediction time, journeys after heat were more often 60+ min late or cancelled than the others, in all five folds. Rain above 30 mm shows a smaller difference on 32 to 38 days, in three or four of the five folds (fold 1 has a single rain day at 24 h). Gusts above 22 m/s show no consistent difference. The table does not separate heat from the season: the heat rows fall in May to September. By group decision (30 November 2026) it has no snow row.

<!-- BEGIN PHASE 11 COMPARISONS -->

#### The eleven comparisons of Phase 11 (step 11.9)

Written by `phase11_comparisons.py` from 396 pairs of runs. A pair is the same model variant with two feature sets, on the same rows and folds. One pair at one prediction time is a comparison, and there are 1,958 of them. Every one is exploratory (rule 4 of the plan). The result of a comparison is the mean of its five paired fold differences in error, the first-named feature set minus the second-named one, so a negative mean favors the first-named feature set.

- "Reaches ... (for / against)" counts the comparisons whose mean favors the first-named feature set by at least the given gain, and after the slash those that favor the second-named one. The gains are the minimum gain of D12 (0.1 min RMSE, 0.003 log loss) and its stricter check for the log loss (0.01).
- "Lower" counts the comparisons in which the first-named feature set has the lower mean error, however small the difference, out of all comparisons of the row. The totals differ between the targets because SVR predicts the delay only and because the two-stage models and the plain averages have different numbers of variants per target.
- "Mean difference" is the mean over the comparisons of the row.

Every pair, with its fold differences and the configuration, package versions, hardware and commit of both runs, is in [results/phase11_comparisons.csv](results/phase11_comparisons.csv). Its column `contrast` names the comparison (`heat_vs_railway` and so on).

| Comparison | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) |
|---|---|---|---|---|---|---|---|
| heat against railway only: does the heat column help? | 16 / 1 | 81 of 88 | -0.073 | 13 / 0 | 1 / 0 | 83 of 90 | -0.0021 |
| extreme weather against railway only: does the extreme-weather column help? | 41 / 2 | 81 of 88 | -0.084 | 22 / 0 | 1 / 0 | 83 of 90 | -0.0023 |
| extreme weather against heat: do rain and gusts add anything to heat? | 1 / 0 | 56 of 88 | -0.012 | 1 / 1 | 0 / 0 | 57 of 90 | -0.0002 |
| heat against observed weather: does one column do what the 14 observed-weather columns did not? | 42 / 2 | 83 of 88 | -0.143 | 61 / 6 | 10 / 1 | 83 of 90 | -0.0048 |
| extreme weather against observed weather: does one column do what the 14 observed-weather columns did not? | 48 / 1 | 83 of 88 | -0.155 | 60 / 6 | 10 / 1 | 82 of 90 | -0.0050 |
| forecasts plus heat against forecasts: does heat add to the forecasts? | 2 / 3 | 35 of 88 | +0.006 | 2 / 6 | 0 / 0 | 30 of 90 | +0.0004 |
| forecasts plus extreme weather against forecasts: does extreme weather add to the forecasts? | 3 / 1 | 68 of 88 | -0.018 | 5 / 5 | 0 / 0 | 61 of 90 | -0.0003 |
| forecasts plus heat against heat: do the forecasts add to heat? | 2 / 22 | 19 of 88 | +0.078 | 5 / 48 | 1 / 9 | 12 of 90 | +0.0037 |
| forecasts plus extreme weather against extreme weather: do the forecasts add to extreme weather? | 3 / 23 | 17 of 88 | +0.066 | 4 / 46 | 1 / 5 | 17 of 90 | +0.0033 |
| forecasts plus heat against railway only: does the combination help? | 8 / 9 | 46 of 88 | +0.005 | 6 / 37 | 2 / 3 | 34 of 90 | +0.0016 |
| forecasts plus extreme weather against railway only: does the combination help? | 11 / 9 | 59 of 88 | -0.019 | 10 / 25 | 1 / 2 | 35 of 90 | +0.0010 |

The tables below split each comparison by model family. Two columns say what else differs between the two runs of a pair, besides the feature set (D21):

- "Configurations of the two runs". A nested search tunes each run on its own, inside the CV. A flat search is an earlier search that chose one configuration with all five folds; runs with a fixed configuration reuse it. A row marked **pipeline comparison** pairs two fixed configurations from different flat searches, so it compares two pipelines and not the feature sets alone.
- "Runs on different hardware". 90 of the 396 pairs compare runs made on different hardware (a run on an arm64 laptop with a run on an x86 server, or TabM runs on two GPU types), so their differences can contain an effect of the hardware. The column names the target whose pairs are affected.

**Heat against railway only: does the heat column help?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 5 of 5 | -0.059 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0018 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 0 | 5 of 5 | -0.054 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0013 | same configuration in both runs (flat search of LightGBM with railway features only) |  |
| XGBoost, fixed configuration | 1 / 0 | 5 of 5 | -0.069 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0015 | same configuration in both runs (flat search of XGBoost with railway features only) |  |
| LightGBM, nested tuning | 1 / 0 | 5 of 5 | -0.070 | 2 / 0 | 0 / 0 | 5 of 5 | -0.0028 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 2 / 0 | 5 of 5 | -0.099 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0023 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| Random forest, nested tuning | 2 / 0 | 5 of 5 | -0.092 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0009 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 0 / 0 | 5 of 5 | -0.076 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 1 | 3 of 5 | +0.030 | 0 / 0 | 0 / 0 | 2 of 5 | -0.0004 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 3 / 0 | 3 of 5 | -0.116 | 0 / 0 | 0 / 0 | 2 of 5 | -0.0001 | each run tuned on its own (nested search, 20 candidates) | delay |
| MLP | 0 / 0 | 3 of 5 | -0.027 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0041 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 4 / 0 | 4 of 5 | -0.150 | 2 / 0 | 0 / 0 | 5 of 5 | -0.0044 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 3 / 0 | 5 of 5 | -0.098 | 3 / 0 | 1 / 0 | 5 of 5 | -0.0047 | each run tuned on its own (nested search, 5 candidates) |  |
| Two-stage models | 0 / 0 | 8 of 8 | -0.063 | 0 / 0 | 0 / 0 | 10 of 10 | -0.0014 | same configuration in both runs (flat search of LightGBM with railway features only) |  |
| Plain averages | 0 / 0 | 10 of 10 | -0.073 | 1 / 0 | 0 / 0 | 15 of 15 | -0.0020 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only) |  |
| Weighted ensemble | 0 / 0 | 5 of 5 | -0.073 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0021 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model) |  |
| Stacking | 0 / 0 | 5 of 5 | -0.077 | 1 / 0 | 0 / 0 | 5 of 5 | -0.0020 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model) |  |

**Extreme weather against railway only: does the extreme-weather column help?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 5 of 5 | -0.063 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0019 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 3 / 0 | 5 of 5 | -0.081 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0014 | same configuration in both runs (flat search of LightGBM with railway features only) |  |
| XGBoost, fixed configuration | 2 / 0 | 5 of 5 | -0.089 | 1 / 0 | 0 / 0 | 5 of 5 | -0.0021 | same configuration in both runs (flat search of XGBoost with railway features only) |  |
| LightGBM, nested tuning | 4 / 0 | 5 of 5 | -0.101 | 2 / 0 | 0 / 0 | 5 of 5 | -0.0036 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 4 / 0 | 5 of 5 | -0.115 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0029 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| Random forest, nested tuning | 3 / 0 | 5 of 5 | -0.106 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0019 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 0 / 0 | 5 of 5 | -0.077 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 2 | 2 of 5 | +0.035 | 0 / 0 | 0 / 0 | 1 of 5 | +0.0007 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 3 / 0 | 4 of 5 | -0.132 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0006 | each run tuned on its own (nested search, 20 candidates) | delay |
| MLP | 0 / 0 | 4 of 5 | -0.013 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0035 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 4 / 0 | 4 of 5 | -0.119 | 3 / 0 | 0 / 0 | 4 of 5 | -0.0039 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 3 / 0 | 4 of 5 | -0.092 | 3 / 0 | 1 / 0 | 4 of 5 | -0.0050 | each run tuned on its own (nested search, 5 candidates) | severity |
| Two-stage models | 5 / 0 | 8 of 8 | -0.091 | 1 / 0 | 0 / 0 | 10 of 10 | -0.0014 | same configuration in both runs (flat search of LightGBM with railway features only) |  |
| Plain averages | 4 / 0 | 10 of 10 | -0.094 | 3 / 0 | 0 / 0 | 15 of 15 | -0.0024 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only) |  |
| Weighted ensemble | 3 / 0 | 5 of 5 | -0.096 | 1 / 0 | 0 / 0 | 5 of 5 | -0.0023 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model) |  |
| Stacking | 3 / 0 | 5 of 5 | -0.099 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0025 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model) |  |

**Extreme weather against heat: do rain and gusts add anything to heat?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 3 of 5 | -0.004 | 0 / 0 | 0 / 0 | 3 of 5 | -0.0001 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 0 | 3 of 5 | -0.027 | 0 / 0 | 0 / 0 | 3 of 5 | -0.0001 | same configuration in both runs (flat search of LightGBM with railway features only) |  |
| XGBoost, fixed configuration | 0 / 0 | 4 of 5 | -0.020 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0006 | same configuration in both runs (flat search of XGBoost with railway features only) |  |
| LightGBM, nested tuning | 0 / 0 | 3 of 5 | -0.031 | 1 / 0 | 0 / 0 | 3 of 5 | -0.0008 | each run tuned on its own (nested search, 20 candidates) |  |
| XGBoost, nested tuning | 0 / 0 | 4 of 5 | -0.016 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0006 | each run tuned on its own (nested search, 20 candidates) |  |
| Random forest, nested tuning | 0 / 0 | 3 of 5 | -0.015 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0010 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 0 / 0 | 3 of 5 | -0.002 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 0 | 3 of 5 | +0.005 | 0 / 1 | 0 / 0 | 1 of 5 | +0.0011 | each run tuned on its own (nested search, 20 candidates) |  |
| XGBoost, nested tuning with chosen feature groups | 1 / 0 | 3 of 5 | -0.016 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0005 | each run tuned on its own (nested search, 20 candidates) |  |
| MLP | 0 / 0 | 2 of 5 | +0.014 | 0 / 0 | 0 / 0 | 1 of 5 | +0.0006 | each run tuned on its own (nested search, 8 candidates) |  |
| Multi-task MLP | 0 / 0 | 1 of 5 | +0.031 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0005 | each run tuned on its own (nested search, 8 candidates) |  |
| TabM | 0 / 0 | 3 of 5 | +0.006 | 0 / 0 | 0 / 0 | 3 of 5 | -0.0003 | each run tuned on its own (nested search, 5 candidates) | severity |
| Two-stage models | 0 / 0 | 6 of 8 | -0.028 | 0 / 0 | 0 / 0 | 6 of 10 | 0.0000 | same configuration in both runs (flat search of LightGBM with railway features only) |  |
| Plain averages | 0 / 0 | 7 of 10 | -0.021 | 0 / 0 | 0 / 0 | 12 of 15 | -0.0004 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only) |  |
| Weighted ensemble | 0 / 0 | 4 of 5 | -0.023 | 0 / 0 | 0 / 0 | 3 of 5 | -0.0003 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model) |  |
| Stacking | 0 / 0 | 4 of 5 | -0.021 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0006 | same configuration in both runs (flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model) |  |

**Heat against observed weather: does one column do what the 14 observed-weather columns did not?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 5 of 5 | -0.065 | 3 / 0 | 0 / 0 | 5 of 5 | -0.0034 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 3 / 0 | 5 of 5 | -0.101 | 5 / 0 | 0 / 0 | 5 of 5 | -0.0054 | **pipeline comparison**: flat search of LightGBM with railway features only against flat search of LightGBM with observed weather |  |
| XGBoost, fixed configuration | 2 / 0 | 5 of 5 | -0.113 | 2 / 0 | 0 / 0 | 5 of 5 | -0.0031 | **pipeline comparison**: flat search of XGBoost with railway features only against flat search of XGBoost with observed weather |  |
| LightGBM, nested tuning | 2 / 0 | 5 of 5 | -0.100 | 2 / 0 | 0 / 0 | 5 of 5 | -0.0035 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 3 / 0 | 5 of 5 | -0.111 | 1 / 0 | 0 / 0 | 5 of 5 | -0.0021 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| Random forest, nested tuning | 5 / 0 | 5 of 5 | -0.235 | 5 / 0 | 0 / 0 | 5 of 5 | -0.0070 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 1 / 0 | 5 of 5 | -0.033 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 1 / 1 | 3 of 5 | +0.019 | 1 / 0 | 0 / 0 | 5 of 5 | -0.0016 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 0 / 1 | 3 of 5 | -0.003 | 0 / 5 | 0 / 1 | 0 of 5 | +0.0071 | each run tuned on its own (nested search, 20 candidates) | delay |
| MLP | 5 / 0 | 5 of 5 | -0.548 | 5 / 0 | 5 / 0 | 5 of 5 | -0.0170 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 5 / 0 | 5 of 5 | -0.613 | 5 / 0 | 5 / 0 | 5 of 5 | -0.0197 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 1 / 0 | 4 of 5 | -0.064 | 2 / 1 | 0 / 0 | 3 of 5 | -0.0007 | each run tuned on its own (nested search, 5 candidates) |  |
| Two-stage models | 6 / 0 | 8 of 8 | -0.127 | 10 / 0 | 0 / 0 | 10 of 10 | -0.0050 | **pipeline comparison**: flat search of LightGBM with railway features only against flat search of LightGBM with observed weather |  |
| Plain averages | 4 / 0 | 10 of 10 | -0.098 | 12 / 0 | 0 / 0 | 15 of 15 | -0.0041 | **pipeline comparison**: flat search of LightGBM and XGBoost with railway features only against flat search of LightGBM and XGBoost with observed weather |  |
| Weighted ensemble | 2 / 0 | 5 of 5 | -0.076 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0037 | **pipeline comparison**: flat search of LightGBM and XGBoost with railway features only against flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model in both |  |
| Stacking | 2 / 0 | 5 of 5 | -0.075 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0040 | **pipeline comparison**: flat search of LightGBM and XGBoost with railway features only against flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model in both |  |

**Extreme weather against observed weather: does one column do what the 14 observed-weather columns did not?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 5 of 5 | -0.069 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0035 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 3 / 0 | 5 of 5 | -0.128 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0055 | **pipeline comparison**: flat search of LightGBM with railway features only against flat search of LightGBM with observed weather |  |
| XGBoost, fixed configuration | 3 / 0 | 5 of 5 | -0.133 | 3 / 0 | 0 / 0 | 5 of 5 | -0.0037 | **pipeline comparison**: flat search of XGBoost with railway features only against flat search of XGBoost with observed weather |  |
| LightGBM, nested tuning | 4 / 0 | 5 of 5 | -0.131 | 3 / 0 | 0 / 0 | 5 of 5 | -0.0043 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 3 / 0 | 5 of 5 | -0.127 | 1 / 0 | 0 / 0 | 5 of 5 | -0.0027 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| Random forest, nested tuning | 5 / 0 | 5 of 5 | -0.249 | 5 / 0 | 0 / 0 | 5 of 5 | -0.0081 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 0 / 0 | 4 of 5 | -0.035 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 1 | 3 of 5 | +0.024 | 0 / 0 | 0 / 0 | 3 of 5 | -0.0005 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 0 / 0 | 4 of 5 | -0.019 | 0 / 5 | 0 / 1 | 0 of 5 | +0.0066 | each run tuned on its own (nested search, 20 candidates) | delay |
| MLP | 5 / 0 | 5 of 5 | -0.534 | 5 / 0 | 5 / 0 | 5 of 5 | -0.0164 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 5 / 0 | 5 of 5 | -0.582 | 5 / 0 | 5 / 0 | 5 of 5 | -0.0192 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 2 / 0 | 4 of 5 | -0.058 | 1 / 1 | 0 / 0 | 4 of 5 | -0.0011 | each run tuned on its own (nested search, 5 candidates) | severity |
| Two-stage models | 6 / 0 | 8 of 8 | -0.155 | 9 / 0 | 0 / 0 | 10 of 10 | -0.0050 | **pipeline comparison**: flat search of LightGBM with railway features only against flat search of LightGBM with observed weather |  |
| Plain averages | 6 / 0 | 10 of 10 | -0.119 | 12 / 0 | 0 / 0 | 15 of 15 | -0.0045 | **pipeline comparison**: flat search of LightGBM and XGBoost with railway features only against flat search of LightGBM and XGBoost with observed weather |  |
| Weighted ensemble | 3 / 0 | 5 of 5 | -0.099 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0040 | **pipeline comparison**: flat search of LightGBM and XGBoost with railway features only against flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model in both |  |
| Stacking | 3 / 0 | 5 of 5 | -0.096 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0046 | **pipeline comparison**: flat search of LightGBM and XGBoost with railway features only against flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model in both |  |

**Forecasts plus heat against forecasts: does heat add to the forecasts?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 5 of 5 | -0.023 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0004 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 0 | 0 of 5 | +0.012 | 0 / 0 | 0 / 0 | 1 of 5 | +0.0005 | same configuration in both runs (flat search of LightGBM with observed weather) |  |
| XGBoost, fixed configuration | 0 / 0 | 2 of 5 | +0.003 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0002 | same configuration in both runs (flat search of XGBoost with observed weather) |  |
| LightGBM, nested tuning | 0 / 0 | 0 of 5 | +0.042 | 0 / 0 | 0 / 0 | 1 of 5 | 0.0000 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 0 / 0 | 3 of 5 | -0.012 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0001 | each run tuned on its own (nested search, 20 candidates) |  |
| Random forest, nested tuning | 0 / 0 | 2 of 5 | -0.005 | 0 / 0 | 0 / 0 | 0 of 5 | +0.0005 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 0 / 0 | 5 of 5 | -0.016 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 0 | 1 of 5 | +0.029 | 0 / 1 | 0 / 0 | 1 of 5 | +0.0009 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 0 / 0 | 0 of 5 | +0.028 | 1 / 1 | 0 / 0 | 2 of 5 | -0.0001 | each run tuned on its own (nested search, 20 candidates) | severity |
| MLP | 0 / 1 | 2 of 5 | +0.023 | 0 / 2 | 0 / 0 | 0 of 5 | +0.0025 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 2 / 2 | 3 of 5 | +0.018 | 0 / 2 | 0 / 0 | 2 of 5 | +0.0016 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 0 / 0 | 3 of 5 | -0.003 | 1 / 0 | 0 / 0 | 3 of 5 | -0.0012 | each run tuned on its own (nested search, 5 candidates) | severity |
| Two-stage models | 0 / 0 | 1 of 8 | +0.007 | 0 / 0 | 0 / 0 | 2 of 10 | +0.0004 | same configuration in both runs (flat search of LightGBM with observed weather) |  |
| Plain averages | 0 / 0 | 2 of 10 | +0.007 | 0 / 0 | 0 / 0 | 6 of 15 | +0.0003 | same configuration in both runs (flat search of LightGBM and XGBoost with observed weather) |  |
| Weighted ensemble | 0 / 0 | 3 of 5 | -0.002 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0001 | same configuration in both runs (flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model) |  |
| Stacking | 0 / 0 | 3 of 5 | -0.012 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0001 | same configuration in both runs (flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model) |  |

**Forecasts plus extreme weather against forecasts: does extreme weather add to the forecasts?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 5 of 5 | -0.032 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0009 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 0 | 3 of 5 | -0.011 | 0 / 0 | 0 / 0 | 2 of 5 | -0.0002 | same configuration in both runs (flat search of LightGBM with observed weather) |  |
| XGBoost, fixed configuration | 0 / 0 | 4 of 5 | -0.021 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0004 | same configuration in both runs (flat search of XGBoost with observed weather) |  |
| LightGBM, nested tuning | 0 / 0 | 2 of 5 | +0.012 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0005 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 0 / 0 | 5 of 5 | -0.026 | 0 / 0 | 0 / 0 | 4 of 5 | -0.0004 | each run tuned on its own (nested search, 20 candidates) |  |
| Random forest, nested tuning | 0 / 0 | 5 of 5 | -0.015 | 0 / 0 | 0 / 0 | 3 of 5 | 0.0000 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 0 / 0 | 5 of 5 | -0.040 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 0 | 2 of 5 | +0.037 | 0 / 1 | 0 / 0 | 1 of 5 | +0.0010 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 0 / 0 | 2 of 5 | +0.015 | 2 / 0 | 0 / 0 | 3 of 5 | -0.0009 | each run tuned on its own (nested search, 20 candidates) | severity |
| MLP | 0 / 0 | 5 of 5 | -0.061 | 0 / 2 | 0 / 0 | 2 of 5 | +0.0011 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 3 / 1 | 3 of 5 | -0.042 | 2 / 2 | 0 / 0 | 3 of 5 | -0.0006 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 0 / 0 | 3 of 5 | -0.014 | 1 / 0 | 0 / 0 | 2 of 5 | -0.0011 | each run tuned on its own (nested search, 5 candidates) | severity |
| Two-stage models | 0 / 0 | 7 of 8 | -0.019 | 0 / 0 | 0 / 0 | 6 of 10 | -0.0001 | same configuration in both runs (flat search of LightGBM with observed weather) |  |
| Plain averages | 0 / 0 | 8 of 10 | -0.015 | 0 / 0 | 0 / 0 | 11 of 15 | -0.0004 | same configuration in both runs (flat search of LightGBM and XGBoost with observed weather) |  |
| Weighted ensemble | 0 / 0 | 4 of 5 | -0.023 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0005 | same configuration in both runs (flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model) |  |
| Stacking | 0 / 0 | 5 of 5 | -0.030 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0005 | same configuration in both runs (flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model) |  |

**Forecasts plus heat against heat: do the forecasts add to heat?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 2 of 5 | -0.010 | 0 / 0 | 0 / 0 | 0 of 5 | +0.0007 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 1 | 1 of 5 | +0.064 | 0 / 4 | 0 / 0 | 0 of 5 | +0.0059 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| XGBoost, fixed configuration | 0 / 1 | 1 of 5 | +0.058 | 0 / 1 | 0 / 0 | 1 of 5 | +0.0019 | **pipeline comparison**: flat search of XGBoost with observed weather against flat search of XGBoost with railway features only |  |
| LightGBM, nested tuning | 0 / 3 | 0 of 5 | +0.109 | 0 / 1 | 0 / 0 | 0 of 5 | +0.0022 | each run tuned on its own (nested search, 20 candidates) |  |
| XGBoost, nested tuning | 0 / 0 | 1 of 5 | +0.051 | 0 / 0 | 0 / 0 | 1 of 5 | +0.0009 | each run tuned on its own (nested search, 20 candidates) |  |
| Random forest, nested tuning | 0 / 3 | 0 of 5 | +0.145 | 0 / 5 | 0 / 0 | 0 of 5 | +0.0058 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 0 / 0 | 3 of 5 | -0.014 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 1 / 1 | 2 of 5 | +0.001 | 0 / 1 | 0 / 0 | 1 of 5 | +0.0011 | each run tuned on its own (nested search, 20 candidates) |  |
| XGBoost, nested tuning with chosen feature groups | 1 / 0 | 2 of 5 | -0.009 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0047 | each run tuned on its own (nested search, 20 candidates) | delay |
| MLP | 0 / 5 | 0 of 5 | +0.351 | 0 / 5 | 0 / 5 | 0 of 5 | +0.0134 | each run tuned on its own (nested search, 8 candidates) |  |
| Multi-task MLP | 0 / 4 | 0 of 5 | +0.310 | 0 / 5 | 0 / 4 | 0 of 5 | +0.0133 | each run tuned on its own (nested search, 8 candidates) |  |
| TabM | 0 / 0 | 3 of 5 | +0.010 | 1 / 0 | 1 / 0 | 3 of 5 | -0.0019 | each run tuned on its own (nested search, 5 candidates) |  |
| Two-stage models | 0 / 1 | 0 of 8 | +0.072 | 0 / 8 | 0 / 0 | 0 of 10 | +0.0054 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| Plain averages | 0 / 1 | 1 of 10 | +0.057 | 0 / 11 | 0 / 0 | 0 of 15 | +0.0037 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only |  |
| Weighted ensemble | 0 / 1 | 1 of 5 | +0.041 | 0 / 3 | 0 / 0 | 0 of 5 | +0.0030 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |
| Stacking | 0 / 1 | 2 of 5 | +0.032 | 0 / 4 | 0 / 0 | 1 of 5 | +0.0033 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |

**Forecasts plus extreme weather against extreme weather: do the forecasts add to extreme weather?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 0 / 0 | 2 of 5 | -0.015 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0003 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 1 | 1 of 5 | +0.068 | 0 / 4 | 0 / 0 | 0 of 5 | +0.0053 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| XGBoost, fixed configuration | 0 / 1 | 0 of 5 | +0.054 | 0 / 1 | 0 / 0 | 1 of 5 | +0.0018 | **pipeline comparison**: flat search of XGBoost with observed weather against flat search of XGBoost with railway features only |  |
| LightGBM, nested tuning | 0 / 3 | 0 of 5 | +0.110 | 0 / 2 | 0 / 0 | 1 of 5 | +0.0026 | each run tuned on its own (nested search, 20 candidates) |  |
| XGBoost, nested tuning | 0 / 1 | 0 of 5 | +0.053 | 0 / 0 | 0 / 0 | 1 of 5 | +0.0010 | each run tuned on its own (nested search, 20 candidates) |  |
| Random forest, nested tuning | 0 / 3 | 0 of 5 | +0.150 | 0 / 5 | 0 / 0 | 0 of 5 | +0.0063 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 2 / 0 | 3 of 5 | -0.036 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 0 | 2 of 5 | +0.004 | 0 / 0 | 0 / 0 | 3 of 5 | +0.0001 | each run tuned on its own (nested search, 20 candidates) |  |
| XGBoost, nested tuning with chosen feature groups | 0 / 0 | 3 of 5 | -0.006 | 3 / 0 | 0 / 0 | 5 of 5 | -0.0051 | each run tuned on its own (nested search, 20 candidates) | delay |
| MLP | 0 / 5 | 0 of 5 | +0.253 | 0 / 5 | 0 / 3 | 0 of 5 | +0.0113 | each run tuned on its own (nested search, 8 candidates) |  |
| Multi-task MLP | 0 / 4 | 0 of 5 | +0.219 | 0 / 5 | 0 / 2 | 0 of 5 | +0.0106 | each run tuned on its own (nested search, 8 candidates) |  |
| TabM | 1 / 0 | 2 of 5 | -0.007 | 1 / 0 | 1 / 0 | 2 of 5 | -0.0015 | each run tuned on its own (nested search, 5 candidates) | severity |
| Two-stage models | 0 / 2 | 0 of 8 | +0.074 | 0 / 8 | 0 / 0 | 0 of 10 | +0.0048 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| Plain averages | 0 / 1 | 1 of 10 | +0.055 | 0 / 10 | 0 / 0 | 0 of 15 | +0.0034 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only |  |
| Weighted ensemble | 0 / 1 | 1 of 5 | +0.043 | 0 / 3 | 0 / 0 | 1 of 5 | +0.0026 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |
| Stacking | 0 / 1 | 2 of 5 | +0.036 | 0 / 3 | 0 / 0 | 1 of 5 | +0.0032 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |

**Forecasts plus heat against railway only: does the combination help?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 1 / 0 | 5 of 5 | -0.069 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0012 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 0 | 2 of 5 | +0.010 | 0 / 4 | 0 / 0 | 0 of 5 | +0.0046 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| XGBoost, fixed configuration | 0 / 0 | 3 of 5 | -0.011 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0004 | **pipeline comparison**: flat search of XGBoost with observed weather against flat search of XGBoost with railway features only |  |
| LightGBM, nested tuning | 0 / 0 | 0 of 5 | +0.039 | 0 / 1 | 0 / 0 | 4 of 5 | -0.0006 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 0 / 0 | 4 of 5 | -0.048 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0014 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| Random forest, nested tuning | 0 / 1 | 1 of 5 | +0.053 | 0 / 5 | 0 / 0 | 0 of 5 | +0.0049 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 2 / 0 | 5 of 5 | -0.090 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 0 | 1 of 5 | +0.031 | 0 / 0 | 0 / 0 | 1 of 5 | +0.0007 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 3 / 0 | 4 of 5 | -0.125 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0048 | each run tuned on its own (nested search, 20 candidates) |  |
| MLP | 0 / 5 | 0 of 5 | +0.324 | 0 / 5 | 0 / 1 | 0 of 5 | +0.0093 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 0 / 3 | 0 of 5 | +0.160 | 0 / 5 | 0 / 2 | 0 of 5 | +0.0089 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 2 / 0 | 4 of 5 | -0.089 | 2 / 0 | 2 / 0 | 5 of 5 | -0.0066 | each run tuned on its own (nested search, 5 candidates) |  |
| Two-stage models | 0 / 0 | 3 of 8 | +0.009 | 0 / 8 | 0 / 0 | 0 of 10 | +0.0040 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| Plain averages | 0 / 0 | 6 of 10 | -0.016 | 0 / 6 | 0 / 0 | 4 of 15 | +0.0017 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only |  |
| Weighted ensemble | 0 / 0 | 4 of 5 | -0.032 | 0 / 1 | 0 / 0 | 2 of 5 | +0.0010 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |
| Stacking | 0 / 0 | 4 of 5 | -0.045 | 0 / 2 | 0 / 0 | 1 of 5 | +0.0014 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |

**Forecasts plus extreme weather against railway only: does the combination help?**

| Models | Delay: reaches 0.1 min (for / against) | Delay: lower | Delay: mean difference (min RMSE) | Severity: reaches 0.003 log loss (for / against) | Severity: reaches 0.01 log loss (for / against) | Severity: lower | Severity: mean difference (log loss) | Configurations of the two runs | Runs on different hardware |
|---|---|---|---|---|---|---|---|---|---|
| Linear and logistic regression | 1 / 0 | 5 of 5 | -0.078 | 0 / 0 | 0 / 0 | 5 of 5 | -0.0016 | same configuration in both runs (fixed settings, no search) |  |
| LightGBM, fixed configuration | 0 / 1 | 4 of 5 | -0.013 | 0 / 3 | 0 / 0 | 0 of 5 | +0.0040 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| XGBoost, fixed configuration | 0 / 0 | 5 of 5 | -0.035 | 0 / 0 | 0 / 0 | 3 of 5 | -0.0003 | **pipeline comparison**: flat search of XGBoost with observed weather against flat search of XGBoost with railway features only |  |
| LightGBM, nested tuning | 0 / 0 | 1 of 5 | +0.009 | 1 / 0 | 0 / 0 | 4 of 5 | -0.0010 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning | 1 / 0 | 5 of 5 | -0.062 | 1 / 0 | 0 / 0 | 5 of 5 | -0.0019 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| Random forest, nested tuning | 0 / 0 | 1 of 5 | +0.044 | 0 / 5 | 0 / 0 | 0 of 5 | +0.0044 | each run tuned on its own (nested search, 20 candidates) |  |
| SVR, nested tuning | 3 / 0 | 5 of 5 | -0.114 |  |  |  |  | each run tuned on its own (nested search, 20 candidates) |  |
| LightGBM, nested tuning with chosen feature groups | 0 / 0 | 0 of 5 | +0.039 | 0 / 0 | 0 / 0 | 1 of 5 | +0.0008 | each run tuned on its own (nested search, 20 candidates) | delay, severity |
| XGBoost, nested tuning with chosen feature groups | 3 / 0 | 5 of 5 | -0.138 | 4 / 0 | 0 / 0 | 5 of 5 | -0.0057 | each run tuned on its own (nested search, 20 candidates) |  |
| MLP | 0 / 5 | 0 of 5 | +0.239 | 0 / 5 | 0 / 1 | 0 of 5 | +0.0078 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| Multi-task MLP | 0 / 3 | 0 of 5 | +0.101 | 0 / 5 | 0 / 1 | 0 of 5 | +0.0067 | each run tuned on its own (nested search, 8 candidates) | delay, severity |
| TabM | 3 / 0 | 5 of 5 | -0.099 | 3 / 0 | 1 / 0 | 5 of 5 | -0.0065 | each run tuned on its own (nested search, 5 candidates) |  |
| Two-stage models | 0 / 0 | 7 of 8 | -0.016 | 0 / 7 | 0 / 0 | 0 of 10 | +0.0035 | **pipeline comparison**: flat search of LightGBM with observed weather against flat search of LightGBM with railway features only |  |
| Plain averages | 0 / 0 | 8 of 10 | -0.039 | 0 / 0 | 0 / 0 | 4 of 15 | +0.0010 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only |  |
| Weighted ensemble | 0 / 0 | 4 of 5 | -0.053 | 0 / 0 | 0 / 0 | 2 of 5 | +0.0003 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |
| Stacking | 0 / 0 | 4 of 5 | -0.063 | 1 / 0 | 0 / 0 | 1 of 5 | +0.0007 | **pipeline comparison**: flat search of LightGBM and XGBoost with observed weather against flat search of LightGBM and XGBoost with railway features only; fixed settings for the linear model in both |  |

<!-- END PHASE 11 COMPARISONS -->

<!-- BEGIN FEATURE IMPACT -->

#### Impact of every feature (step 11.8)

This step measures the impact of every single column in the full feature set: every railway group and all weather (48 columns at 24 h and 6 h, 51 from 1 h on, when the three columns of the current-delay group exist). The models are linear and logistic regression and LightGBM with a fixed configuration (`feature_impact.py`; runs from commit 1c19073). Every number is exploratory (rule 4). There are four measures. Two are refits, each compared by the five paired fold differences: the gain from the column in the full set (the full set against the full set without the column) and the gain from adding it to the timetable-only set. The third is the permutation importance: the rise of the error on the validation folds when the column is shuffled, with five repeats. The fourth, for LightGBM only, is the mean absolute SHAP value. In the first three measures a positive number says that the model is better with the column. The mean absolute SHAP value is never negative: it says how much the column moves the predictions, not whether the model is better with it.

When several columns carry overlapping information, shuffling or dropping one of them can understate their joint importance. So each weather group with several columns is also dropped and permuted as a whole, and so are heat and extreme weather together, because the extreme-weather column contains the heat part (the last rows of each table). Every number, for all four models, is in [results/feature_impact.csv](results/feature_impact.csv).

How often a single column reaches the minimum gain (D12: 0.1 min RMSE, 0.003 log loss). A refit is one column at one prediction time. Each model has 249 refits with a column dropped from the full set (48 or 51 columns at each of the five prediction times) and 234 with a column added to the timetable-only set, which holds the three timetable columns already. After a column, "all 5" stands for all five prediction times:

- Delay, linear regression, a column dropped from the full set: the column reaches the minimum gain in 5 of 249 refits: `current_delay` (1h, 20min, 0min), `weekday` (24h, 6h).
- Delay, linear regression, a column added to the timetable-only set: the column reaches the minimum gain in 90 of 234 refits: `service_severe_or_cancelled_rate_7d` (all 5), `service_mean_delay_min_7d` (all 5), `service_severe_or_cancelled_rate_28d` (all 5), `service_mean_delay_min_28d` (all 5), `corridor_severe_or_cancelled_rate_24h` (6h, 1h, 20min, 0min), `corridor_mean_delay_min_24h` (all 5), `current_delay` (1h, 20min, 0min), `planned_minutes_remaining_before_frankfurt` (0min), `origin_temperature_c` (all 5), `destination_temperature_c` (all 5), `route_temp_max_c` (all 5), `route_temp_min_c` (all 5), `route_temp_max_24h_c` (1h, 20min, 0min), `forecast_origin_temperature_c` (all 5), `forecast_route_temp_max_c` (all 5), `forecast_route_temp_min_c` (all 5), `heat_degree_hours_24h_log` (all 5), `extreme_weather_24h_log` (6h, 1h, 20min, 0min), `hour` (all 5), `route_id` (all 5).
- Severity, logistic regression, a column dropped from the full set: the column reaches the minimum gain in 6 of 249 refits (0 also reach 0.01 log loss): `current_delay` (1h, 20min, 0min), `weekday` (24h, 6h, 1h).
- Severity, logistic regression, a column added to the timetable-only set: the column reaches the minimum gain in 97 of 234 refits (24 also reach 0.01 log loss): `service_severe_or_cancelled_rate_7d` (all 5), `service_mean_delay_min_7d` (all 5), `service_severe_or_cancelled_rate_28d` (all 5), `service_mean_delay_min_28d` (all 5), `corridor_severe_or_cancelled_rate_24h` (6h, 1h, 20min, 0min), `corridor_mean_delay_min_24h` (all 5), `current_delay` (1h, 20min, 0min), `planned_minutes_remaining_before_frankfurt` (0min), `origin_temperature_c` (all 5), `destination_temperature_c` (all 5), `route_temp_max_c` (all 5), `route_temp_min_c` (all 5), `route_temp_max_24h_c` (24h, 1h, 20min, 0min), `forecast_origin_temperature_c` (all 5), `forecast_route_temp_max_c` (all 5), `forecast_route_temp_min_c` (all 5), `heat_degree_hours_24h_log` (all 5), `extreme_weather_24h_log` (all 5), `hour` (all 5), `weekday` (all 5), `route_id` (all 5).
- Delay, LightGBM, a column dropped from the full set: the column reaches the minimum gain in 6 of 249 refits: `current_delay` (1h, 20min, 0min), `weekday` (24h, 1h, 20min).
- Delay, LightGBM, a column added to the timetable-only set: the column reaches the minimum gain in 88 of 234 refits: `upstream_planned_min` (all 5), `service_severe_or_cancelled_rate_7d` (24h, 1h, 20min, 0min), `service_mean_delay_min_7d` (all 5), `service_severe_or_cancelled_rate_28d` (all 5), `service_mean_delay_min_28d` (all 5), `corridor_severe_or_cancelled_rate_24h` (1h, 20min, 0min), `corridor_mean_delay_min_24h` (all 5), `current_delay` (1h, 20min, 0min), `upstream_stops_reported` (0min), `planned_minutes_remaining_before_frankfurt` (1h, 20min, 0min), `origin_temperature_c` (all 5), `destination_temperature_c` (all 5), `route_temp_max_c` (all 5), `route_temp_min_c` (all 5), `route_temp_max_24h_c` (24h, 20min, 0min), `forecast_origin_temperature_c` (all 5), `forecast_route_temp_max_c` (all 5), `forecast_route_temp_min_c` (24h, 1h, 20min, 0min), `heat_degree_hours_24h_log` (0min), `extreme_weather_24h_log` (0min), `hour` (all 5), `weekday` (24h, 1h, 20min, 0min), `route_id` (6h).
- Severity, LightGBM, a column dropped from the full set: the column reaches the minimum gain in 10 of 249 refits (1 also reaches 0.01 log loss): `corridor_mean_delay_min_24h` (0min), `current_delay` (1h, 20min, 0min), `hour` (24h), `weekday` (all 5).
- Severity, LightGBM, a column added to the timetable-only set: the column reaches the minimum gain in 83 of 234 refits (20 also reach 0.01 log loss): `public_holiday_he` (24h, 20min, 0min), `public_holiday_bw` (24h, 20min, 0min), `planned_stops` (24h, 20min, 0min), `upstream_planned_min` (24h, 1h, 20min, 0min), `service_severe_or_cancelled_rate_7d` (24h, 1h, 20min, 0min), `service_mean_delay_min_7d` (24h, 1h, 20min, 0min), `service_severe_or_cancelled_rate_28d` (24h, 1h, 20min, 0min), `service_mean_delay_min_28d` (all 5), `corridor_mean_delay_min_24h` (1h, 20min, 0min), `current_delay` (1h, 20min, 0min), `upstream_stops_reported` (1h, 20min, 0min), `planned_minutes_remaining_before_frankfurt` (1h, 20min, 0min), `origin_temperature_c` (24h, 1h, 20min, 0min), `destination_temperature_c` (24h, 1h, 20min, 0min), `route_temp_max_c` (24h, 1h, 20min, 0min), `route_temp_min_c` (24h, 1h, 20min, 0min), `snow_on_route_24h` (24h, 1h, 20min, 0min), `forecast_origin_temperature_c` (24h, 1h, 20min, 0min), `forecast_route_temp_max_c` (24h), `hour` (24h, 1h, 20min, 0min), `weekday` (24h, 1h, 20min, 0min), `month` (24h, 1h, 20min, 0min), `route_id` (24h, 1h, 20min, 0min).

**Delay, LightGBM with a fixed configuration: permutation importance (RMSE in min), by prediction time.** The mean rise of the validation error over the five folds and five repeats when the column, or the group of columns in the last rows, is shuffled. "—": the column does not exist at that prediction time.

| Column or group | Feature group | 24h | 6h | 1h | 20min | 0min |
|---|---|---|---|---|---|---|
| `planned_travel_min` | timetable | +0.029 | +0.002 | +0.072 | +0.077 | +0.116 |
| `public_holiday_he` | calendar | +0.011 | +0.004 | +0.013 | +0.012 | +0.014 |
| `public_holiday_bw` | calendar | +0.005 | +0.002 | +0.007 | +0.005 | +0.006 |
| `school_holiday_he` | calendar | -0.005 | +0.001 | -0.007 | -0.009 | -0.007 |
| `school_holiday_bw` | calendar | -0.001 | +0.000 | +0.000 | +0.005 | +0.002 |
| `school_holiday_by` | calendar | +0.000 | -0.000 | -0.000 | -0.001 | -0.001 |
| `bridge_day` | calendar | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| `day_before_holiday` | calendar | +0.000 | +0.000 | -0.000 | -0.000 | -0.000 |
| `day_after_holiday` | calendar | +0.001 | +0.000 | +0.000 | +0.000 | +0.000 |
| `planned_stops` | route | +0.000 | +0.003 | -0.001 | -0.001 | +0.001 |
| `upstream_planned_min` | route | +0.034 | +0.021 | +0.013 | +0.016 | +0.022 |
| `service_severe_or_cancelled_rate_7d` | recent reliability | +0.003 | -0.001 | -0.003 | -0.001 | -0.000 |
| `service_mean_delay_min_7d` | recent reliability | +0.026 | +0.119 | +0.086 | +0.092 | +0.095 |
| `service_severe_or_cancelled_rate_28d` | recent reliability | +0.005 | +0.009 | +0.006 | +0.009 | +0.009 |
| `service_mean_delay_min_28d` | recent reliability | +0.075 | +0.186 | +0.107 | +0.096 | +0.085 |
| `corridor_severe_or_cancelled_rate_24h` | recent reliability | +0.001 | +0.004 | +0.003 | +0.001 | -0.004 |
| `corridor_mean_delay_min_24h` | recent reliability | +0.037 | +0.112 | +0.237 | +0.225 | +0.215 |
| `current_delay` | delay | — | — | +0.764 | +0.943 | +0.951 |
| `upstream_stops_reported` | delay | — | — | -0.000 | -0.001 | +0.000 |
| `planned_minutes_remaining_before_frankfurt` | delay | — | — | -0.004 | +0.002 | +0.130 |
| `origin_temperature_c` | temperature | -0.015 | +0.003 | +0.000 | -0.001 | -0.001 |
| `destination_temperature_c` | temperature | +0.050 | +0.004 | -0.003 | -0.003 | +0.003 |
| `route_temp_max_c` | temperature | +0.002 | +0.001 | -0.016 | -0.023 | -0.017 |
| `route_temp_min_c` | temperature | +0.032 | +0.003 | -0.005 | +0.000 | +0.005 |
| `route_temp_max_24h_c` | temperature | +0.014 | +0.000 | +0.000 | +0.004 | +0.005 |
| `route_temp_min_24h_c` | temperature | +0.033 | +0.001 | -0.003 | +0.005 | +0.011 |
| `route_precip_max_mm` | precipitation | -0.001 | -0.000 | -0.000 | +0.001 | +0.000 |
| `route_precip_24h_mm` | precipitation | -0.011 | -0.001 | -0.014 | -0.015 | -0.012 |
| `route_wind_max_ms` | wind | +0.002 | -0.000 | +0.005 | -0.003 | -0.002 |
| `route_wind_max_24h_ms` | wind | -0.005 | -0.002 | -0.006 | -0.003 | +0.001 |
| `route_gust_max_ms` | wind | -0.002 | -0.000 | -0.003 | +0.002 | +0.004 |
| `route_gust_max_24h_ms` | wind | +0.016 | -0.001 | +0.009 | +0.004 | +0.001 |
| `route_snow_depth_cm` | snow | -0.000 | -0.001 | -0.000 | -0.000 | +0.000 |
| `snow_on_route_24h` | snow | +0.001 | +0.000 | -0.000 | -0.001 | -0.000 |
| `forecast_origin_temperature_c` | forecast temperature | +0.070 | +0.038 | +0.004 | -0.006 | -0.004 |
| `forecast_destination_temperature_c` | forecast temperature | +0.018 | +0.000 | -0.000 | -0.000 | +0.003 |
| `forecast_route_temp_max_c` | forecast temperature | +0.028 | +0.035 | -0.002 | -0.007 | -0.001 |
| `forecast_route_temp_min_c` | forecast temperature | +0.017 | +0.001 | -0.003 | -0.001 | -0.002 |
| `forecast_route_precip_max_mm` | forecast precipitation | -0.007 | +0.001 | -0.000 | -0.001 | -0.003 |
| `forecast_route_precip_total_mm` | forecast precipitation | -0.002 | -0.000 | +0.003 | -0.001 | -0.001 |
| `forecast_route_wind_max_ms` | forecast wind | +0.012 | +0.003 | +0.002 | +0.003 | -0.001 |
| `forecast_route_gust_max_ms` | forecast wind | +0.002 | -0.001 | -0.003 | -0.003 | -0.004 |
| `forecast_route_snow_depth_cm` | forecast snow | +0.002 | -0.001 | -0.001 | -0.004 | -0.005 |
| `heat_degree_hours_24h_log` | heat | +0.000 | -0.001 | -0.001 | -0.006 | -0.004 |
| `extreme_weather_24h_log` | extreme weather | +0.017 | +0.001 | -0.013 | -0.007 | -0.006 |
| `train_type` | timetable | +0.001 | +0.000 | +0.000 | +0.000 | -0.000 |
| `starts_at_origin` | timetable | +0.002 | +0.003 | -0.000 | +0.000 | -0.000 |
| `hour` | calendar | +0.311 | +0.191 | +0.193 | +0.210 | +0.212 |
| `weekday` | calendar | +0.258 | +0.113 | +0.198 | +0.195 | +0.187 |
| `month` | calendar | +0.001 | +0.007 | +0.001 | +0.001 | -0.006 |
| `route_id` | route | +0.456 | +0.198 | +0.321 | +0.337 | +0.327 |
| all observed temperature columns |  | +0.080 | +0.032 | +0.007 | +0.021 | +0.016 |
| all observed precipitation columns |  | -0.011 | -0.001 | -0.014 | -0.014 | -0.011 |
| all observed wind columns |  | +0.004 | -0.003 | -0.024 | -0.024 | -0.017 |
| all observed snow columns |  | +0.001 | -0.001 | -0.000 | -0.001 | -0.000 |
| all forecast temperature columns |  | +0.303 | +0.125 | +0.031 | -0.003 | +0.006 |
| all forecast precipitation columns |  | -0.007 | +0.000 | +0.004 | +0.001 | -0.003 |
| all forecast wind columns |  | +0.012 | +0.002 | +0.002 | +0.003 | -0.002 |
| heat and extreme weather together |  | +0.031 | +0.002 | -0.018 | -0.008 | -0.008 |

**Delay, LightGBM with a fixed configuration: gain from the column in the full set (RMSE in min), by prediction time.** The error of the refit without the column, or without the group, minus the error of the full set. Positive: the model is better with the column. Bold: at least the minimum gain.

| Column or group | Feature group | 24h | 6h | 1h | 20min | 0min |
|---|---|---|---|---|---|---|
| `planned_travel_min` | timetable | +0.022 | +0.000 | +0.022 | +0.020 | +0.021 |
| `public_holiday_he` | calendar | +0.009 | +0.001 | +0.004 | -0.002 | -0.007 |
| `public_holiday_bw` | calendar | +0.003 | +0.001 | -0.007 | -0.005 | -0.013 |
| `school_holiday_he` | calendar | +0.003 | +0.001 | -0.004 | -0.005 | -0.020 |
| `school_holiday_bw` | calendar | +0.005 | +0.001 | +0.007 | -0.006 | -0.011 |
| `school_holiday_by` | calendar | -0.002 | +0.000 | +0.001 | -0.006 | -0.014 |
| `bridge_day` | calendar | -0.001 | +0.001 | +0.006 | -0.006 | -0.009 |
| `day_before_holiday` | calendar | -0.009 | +0.001 | +0.007 | -0.006 | -0.008 |
| `day_after_holiday` | calendar | -0.005 | +0.001 | +0.007 | -0.010 | -0.008 |
| `planned_stops` | route | -0.001 | +0.001 | +0.001 | -0.006 | -0.013 |
| `upstream_planned_min` | route | +0.024 | +0.009 | +0.018 | +0.009 | +0.003 |
| `service_severe_or_cancelled_rate_7d` | recent reliability | +0.006 | -0.000 | -0.000 | -0.012 | -0.009 |
| `service_mean_delay_min_7d` | recent reliability | +0.012 | +0.022 | +0.023 | +0.014 | +0.004 |
| `service_severe_or_cancelled_rate_28d` | recent reliability | -0.005 | +0.008 | +0.006 | +0.009 | -0.002 |
| `service_mean_delay_min_28d` | recent reliability | -0.002 | +0.016 | +0.010 | -0.004 | -0.010 |
| `corridor_severe_or_cancelled_rate_24h` | recent reliability | -0.021 | -0.001 | -0.005 | +0.001 | -0.012 |
| `corridor_mean_delay_min_24h` | recent reliability | +0.023 | +0.042 | +0.062 | +0.052 | +0.064 |
| `current_delay` | delay | — | — | **+0.309** | **+0.367** | **+0.313** |
| `upstream_stops_reported` | delay | — | — | +0.005 | -0.006 | -0.008 |
| `planned_minutes_remaining_before_frankfurt` | delay | — | — | +0.012 | -0.003 | +0.013 |
| `origin_temperature_c` | temperature | -0.013 | -0.006 | +0.004 | +0.010 | -0.017 |
| `destination_temperature_c` | temperature | +0.005 | -0.004 | +0.002 | +0.010 | -0.003 |
| `route_temp_max_c` | temperature | +0.005 | -0.003 | +0.004 | -0.004 | -0.001 |
| `route_temp_min_c` | temperature | +0.015 | -0.006 | +0.002 | +0.003 | -0.007 |
| `route_temp_max_24h_c` | temperature | +0.015 | -0.007 | +0.001 | +0.002 | -0.009 |
| `route_temp_min_24h_c` | temperature | +0.019 | -0.004 | +0.013 | -0.001 | +0.001 |
| `route_precip_max_mm` | precipitation | +0.015 | -0.004 | +0.002 | +0.005 | -0.000 |
| `route_precip_24h_mm` | precipitation | -0.001 | -0.004 | -0.007 | -0.011 | -0.022 |
| `route_wind_max_ms` | wind | +0.015 | -0.005 | +0.009 | -0.002 | -0.001 |
| `route_wind_max_24h_ms` | wind | -0.008 | -0.007 | -0.013 | -0.011 | -0.011 |
| `route_gust_max_ms` | wind | +0.012 | -0.007 | +0.005 | +0.001 | -0.011 |
| `route_gust_max_24h_ms` | wind | +0.016 | -0.007 | -0.005 | +0.001 | -0.011 |
| `route_snow_depth_cm` | snow | +0.016 | -0.005 | +0.014 | +0.006 | -0.009 |
| `snow_on_route_24h` | snow | +0.008 | -0.005 | +0.008 | +0.004 | -0.006 |
| `forecast_origin_temperature_c` | forecast temperature | -0.022 | -0.001 | +0.009 | +0.005 | -0.003 |
| `forecast_destination_temperature_c` | forecast temperature | -0.000 | -0.005 | +0.006 | +0.002 | -0.005 |
| `forecast_route_temp_max_c` | forecast temperature | +0.005 | +0.009 | +0.004 | +0.005 | -0.001 |
| `forecast_route_temp_min_c` | forecast temperature | +0.008 | -0.008 | +0.012 | +0.005 | -0.003 |
| `forecast_route_precip_max_mm` | forecast precipitation | +0.006 | -0.007 | +0.003 | +0.002 | -0.013 |
| `forecast_route_precip_total_mm` | forecast precipitation | -0.004 | -0.009 | +0.004 | +0.006 | -0.002 |
| `forecast_route_wind_max_ms` | forecast wind | +0.011 | -0.008 | +0.003 | +0.006 | -0.005 |
| `forecast_route_gust_max_ms` | forecast wind | +0.003 | -0.008 | +0.007 | +0.003 | -0.010 |
| `forecast_route_snow_depth_cm` | forecast snow | -0.019 | -0.007 | +0.009 | -0.002 | -0.007 |
| `heat_degree_hours_24h_log` | heat | +0.002 | -0.008 | +0.011 | +0.011 | -0.008 |
| `extreme_weather_24h_log` | extreme weather | +0.017 | -0.009 | +0.020 | +0.024 | +0.003 |
| `train_type` | timetable | +0.007 | -0.006 | +0.010 | +0.012 | -0.012 |
| `starts_at_origin` | timetable | +0.005 | -0.004 | +0.014 | +0.013 | -0.012 |
| `hour` | calendar | +0.081 | +0.058 | +0.049 | +0.057 | +0.036 |
| `weekday` | calendar | **+0.148** | +0.072 | **+0.109** | **+0.102** | +0.099 |
| `month` | calendar | -0.023 | -0.004 | +0.008 | -0.010 | -0.019 |
| `route_id` | route | +0.053 | +0.025 | +0.030 | +0.020 | +0.029 |
| all observed temperature columns |  | +0.030 | -0.003 | -0.007 | -0.028 | -0.027 |
| all observed precipitation columns |  | +0.008 | +0.001 | -0.010 | -0.010 | -0.017 |
| all observed wind columns |  | +0.029 | -0.005 | -0.037 | -0.035 | -0.033 |
| all observed snow columns |  | +0.041 | +0.002 | +0.006 | -0.006 | -0.002 |
| all forecast temperature columns |  | +0.023 | +0.024 | +0.029 | +0.002 | +0.002 |
| all forecast precipitation columns |  | +0.036 | -0.001 | -0.002 | +0.001 | -0.012 |
| all forecast wind columns |  | +0.022 | +0.002 | -0.000 | -0.005 | -0.018 |
| heat and extreme weather together |  | +0.024 | -0.004 | +0.009 | +0.012 | -0.003 |

**Severity, LightGBM with a fixed configuration: permutation importance (log loss), by prediction time.** The mean rise of the validation error over the five folds and five repeats when the column, or the group of columns in the last rows, is shuffled. "—": the column does not exist at that prediction time.

| Column or group | Feature group | 24h | 6h | 1h | 20min | 0min |
|---|---|---|---|---|---|---|
| `planned_travel_min` | timetable | +0.0033 | +0.0013 | +0.0021 | +0.0021 | +0.0027 |
| `public_holiday_he` | calendar | +0.0006 | +0.0002 | +0.0002 | +0.0005 | +0.0002 |
| `public_holiday_bw` | calendar | +0.0003 | +0.0001 | +0.0005 | +0.0005 | +0.0003 |
| `school_holiday_he` | calendar | -0.0001 | -0.0000 | -0.0000 | -0.0000 | -0.0000 |
| `school_holiday_bw` | calendar | -0.0002 | -0.0000 | +0.0000 | -0.0001 | -0.0001 |
| `school_holiday_by` | calendar | -0.0000 | -0.0000 | +0.0001 | -0.0000 | +0.0000 |
| `bridge_day` | calendar | -0.0000 | +0.0000 | +0.0000 | -0.0000 | -0.0000 |
| `day_before_holiday` | calendar | +0.0001 | +0.0000 | -0.0000 | +0.0000 | -0.0000 |
| `day_after_holiday` | calendar | +0.0001 | +0.0000 | -0.0000 | -0.0000 | -0.0000 |
| `planned_stops` | route | -0.0001 | +0.0002 | +0.0001 | +0.0001 | +0.0002 |
| `upstream_planned_min` | route | +0.0019 | +0.0017 | +0.0011 | +0.0013 | +0.0016 |
| `service_severe_or_cancelled_rate_7d` | recent reliability | -0.0002 | +0.0002 | -0.0002 | -0.0002 | +0.0002 |
| `service_mean_delay_min_7d` | recent reliability | +0.0020 | +0.0050 | +0.0035 | +0.0041 | +0.0042 |
| `service_severe_or_cancelled_rate_28d` | recent reliability | +0.0015 | +0.0015 | +0.0015 | +0.0012 | +0.0013 |
| `service_mean_delay_min_28d` | recent reliability | +0.0037 | +0.0053 | +0.0031 | +0.0030 | +0.0031 |
| `corridor_severe_or_cancelled_rate_24h` | recent reliability | +0.0007 | +0.0006 | -0.0003 | -0.0006 | -0.0001 |
| `corridor_mean_delay_min_24h` | recent reliability | +0.0016 | +0.0046 | +0.0063 | +0.0062 | +0.0075 |
| `current_delay` | delay | — | — | +0.0181 | +0.0239 | +0.0239 |
| `upstream_stops_reported` | delay | — | — | +0.0000 | +0.0001 | +0.0001 |
| `planned_minutes_remaining_before_frankfurt` | delay | — | — | +0.0008 | +0.0014 | +0.0061 |
| `origin_temperature_c` | temperature | -0.0001 | +0.0000 | +0.0002 | +0.0007 | +0.0005 |
| `destination_temperature_c` | temperature | +0.0006 | +0.0000 | -0.0001 | -0.0000 | -0.0001 |
| `route_temp_max_c` | temperature | +0.0001 | +0.0001 | -0.0002 | -0.0006 | -0.0005 |
| `route_temp_min_c` | temperature | +0.0004 | -0.0000 | -0.0001 | -0.0000 | -0.0001 |
| `route_temp_max_24h_c` | temperature | -0.0009 | -0.0002 | -0.0007 | -0.0005 | -0.0004 |
| `route_temp_min_24h_c` | temperature | +0.0004 | +0.0002 | -0.0001 | +0.0001 | +0.0002 |
| `route_precip_max_mm` | precipitation | -0.0001 | +0.0000 | -0.0001 | +0.0000 | -0.0001 |
| `route_precip_24h_mm` | precipitation | -0.0006 | -0.0001 | -0.0004 | -0.0006 | -0.0008 |
| `route_wind_max_ms` | wind | +0.0002 | -0.0000 | -0.0000 | +0.0001 | +0.0001 |
| `route_wind_max_24h_ms` | wind | +0.0003 | -0.0002 | -0.0002 | -0.0006 | -0.0000 |
| `route_gust_max_ms` | wind | -0.0003 | +0.0000 | +0.0001 | +0.0002 | -0.0001 |
| `route_gust_max_24h_ms` | wind | -0.0005 | -0.0002 | -0.0003 | -0.0004 | +0.0000 |
| `route_snow_depth_cm` | snow | +0.0001 | +0.0000 | +0.0001 | +0.0001 | +0.0000 |
| `snow_on_route_24h` | snow | -0.0000 | -0.0000 | -0.0001 | -0.0000 | +0.0000 |
| `forecast_origin_temperature_c` | forecast temperature | +0.0016 | +0.0019 | +0.0001 | -0.0002 | +0.0001 |
| `forecast_destination_temperature_c` | forecast temperature | -0.0006 | +0.0000 | +0.0000 | +0.0001 | +0.0001 |
| `forecast_route_temp_max_c` | forecast temperature | -0.0007 | +0.0005 | -0.0004 | -0.0004 | -0.0005 |
| `forecast_route_temp_min_c` | forecast temperature | -0.0001 | +0.0001 | -0.0002 | -0.0000 | -0.0002 |
| `forecast_route_precip_max_mm` | forecast precipitation | -0.0004 | -0.0001 | -0.0001 | -0.0002 | -0.0002 |
| `forecast_route_precip_total_mm` | forecast precipitation | -0.0005 | -0.0001 | -0.0003 | -0.0004 | -0.0003 |
| `forecast_route_wind_max_ms` | forecast wind | -0.0003 | +0.0000 | -0.0006 | -0.0005 | -0.0006 |
| `forecast_route_gust_max_ms` | forecast wind | -0.0004 | -0.0000 | -0.0006 | -0.0004 | -0.0005 |
| `forecast_route_snow_depth_cm` | forecast snow | +0.0004 | +0.0001 | +0.0001 | +0.0002 | -0.0001 |
| `heat_degree_hours_24h_log` | heat | -0.0001 | +0.0000 | -0.0002 | -0.0003 | -0.0005 |
| `extreme_weather_24h_log` | extreme weather | +0.0004 | +0.0001 | -0.0001 | -0.0005 | -0.0003 |
| `train_type` | timetable | +0.0008 | +0.0002 | +0.0004 | +0.0005 | +0.0004 |
| `starts_at_origin` | timetable | +0.0001 | +0.0003 | -0.0000 | -0.0000 | +0.0000 |
| `hour` | calendar | +0.0133 | +0.0086 | +0.0094 | +0.0101 | +0.0098 |
| `weekday` | calendar | +0.0114 | +0.0054 | +0.0087 | +0.0095 | +0.0087 |
| `month` | calendar | +0.0013 | +0.0009 | +0.0002 | +0.0002 | +0.0003 |
| `route_id` | route | +0.0228 | +0.0119 | +0.0203 | +0.0192 | +0.0196 |
| all observed temperature columns |  | +0.0020 | +0.0006 | +0.0009 | +0.0019 | +0.0014 |
| all observed precipitation columns |  | -0.0007 | -0.0001 | -0.0005 | -0.0006 | -0.0009 |
| all observed wind columns |  | -0.0006 | -0.0003 | +0.0001 | -0.0000 | +0.0003 |
| all observed snow columns |  | +0.0001 | +0.0000 | +0.0000 | +0.0001 | +0.0000 |
| all forecast temperature columns |  | +0.0072 | +0.0044 | +0.0011 | +0.0004 | +0.0006 |
| all forecast precipitation columns |  | -0.0006 | -0.0001 | -0.0002 | -0.0002 | -0.0003 |
| all forecast wind columns |  | -0.0004 | +0.0000 | -0.0008 | -0.0005 | -0.0007 |
| heat and extreme weather together |  | +0.0003 | +0.0003 | -0.0002 | -0.0007 | -0.0006 |

**Severity, LightGBM with a fixed configuration: gain from the column in the full set (log loss), by prediction time.** The error of the refit without the column, or without the group, minus the error of the full set. Positive: the model is better with the column. Bold: at least the minimum gain.

| Column or group | Feature group | 24h | 6h | 1h | 20min | 0min |
|---|---|---|---|---|---|---|
| `planned_travel_min` | timetable | +0.0017 | +0.0007 | +0.0008 | +0.0010 | +0.0014 |
| `public_holiday_he` | calendar | +0.0006 | +0.0002 | +0.0001 | +0.0004 | +0.0002 |
| `public_holiday_bw` | calendar | +0.0003 | +0.0001 | -0.0003 | +0.0003 | +0.0002 |
| `school_holiday_he` | calendar | +0.0006 | +0.0001 | +0.0002 | +0.0004 | +0.0004 |
| `school_holiday_bw` | calendar | +0.0006 | +0.0001 | +0.0002 | +0.0004 | +0.0003 |
| `school_holiday_by` | calendar | +0.0009 | +0.0001 | +0.0002 | +0.0005 | +0.0003 |
| `bridge_day` | calendar | +0.0005 | +0.0001 | -0.0001 | +0.0005 | +0.0001 |
| `day_before_holiday` | calendar | +0.0004 | +0.0001 | +0.0000 | +0.0005 | +0.0003 |
| `day_after_holiday` | calendar | +0.0007 | +0.0001 | -0.0000 | +0.0005 | +0.0003 |
| `planned_stops` | route | +0.0007 | +0.0001 | -0.0001 | +0.0006 | +0.0003 |
| `upstream_planned_min` | route | +0.0011 | +0.0004 | +0.0007 | +0.0007 | +0.0008 |
| `service_severe_or_cancelled_rate_7d` | recent reliability | +0.0005 | +0.0001 | +0.0002 | +0.0002 | +0.0007 |
| `service_mean_delay_min_7d` | recent reliability | +0.0011 | +0.0012 | +0.0007 | +0.0008 | +0.0014 |
| `service_severe_or_cancelled_rate_28d` | recent reliability | +0.0006 | +0.0005 | -0.0002 | +0.0002 | +0.0006 |
| `service_mean_delay_min_28d` | recent reliability | +0.0006 | +0.0004 | -0.0001 | -0.0004 | -0.0000 |
| `corridor_severe_or_cancelled_rate_24h` | recent reliability | +0.0011 | +0.0002 | -0.0001 | -0.0003 | +0.0000 |
| `corridor_mean_delay_min_24h` | recent reliability | +0.0015 | +0.0015 | +0.0023 | +0.0029 | **+0.0030** |
| `current_delay` | delay | — | — | **+0.0072** | **+0.0101** | **+0.0071** |
| `upstream_stops_reported` | delay | — | — | -0.0001 | +0.0000 | +0.0005 |
| `planned_minutes_remaining_before_frankfurt` | delay | — | — | +0.0004 | +0.0006 | +0.0012 |
| `origin_temperature_c` | temperature | +0.0005 | +0.0000 | +0.0002 | +0.0004 | +0.0004 |
| `destination_temperature_c` | temperature | +0.0007 | +0.0001 | +0.0002 | -0.0003 | +0.0003 |
| `route_temp_max_c` | temperature | +0.0006 | +0.0001 | +0.0001 | -0.0001 | +0.0004 |
| `route_temp_min_c` | temperature | +0.0013 | +0.0001 | -0.0004 | -0.0001 | +0.0005 |
| `route_temp_max_24h_c` | temperature | +0.0001 | -0.0001 | -0.0006 | -0.0005 | -0.0001 |
| `route_temp_min_24h_c` | temperature | +0.0012 | +0.0002 | +0.0002 | -0.0004 | +0.0003 |
| `route_precip_max_mm` | precipitation | +0.0008 | +0.0001 | -0.0000 | -0.0005 | +0.0000 |
| `route_precip_24h_mm` | precipitation | +0.0002 | +0.0000 | -0.0004 | -0.0007 | -0.0003 |
| `route_wind_max_ms` | wind | +0.0006 | +0.0000 | -0.0004 | -0.0003 | +0.0001 |
| `route_wind_max_24h_ms` | wind | +0.0013 | -0.0000 | -0.0003 | -0.0011 | +0.0000 |
| `route_gust_max_ms` | wind | +0.0001 | +0.0001 | -0.0002 | +0.0000 | +0.0001 |
| `route_gust_max_24h_ms` | wind | +0.0004 | -0.0000 | +0.0001 | -0.0000 | +0.0002 |
| `route_snow_depth_cm` | snow | +0.0005 | +0.0002 | +0.0002 | -0.0005 | +0.0001 |
| `snow_on_route_24h` | snow | +0.0007 | +0.0002 | +0.0001 | -0.0006 | +0.0001 |
| `forecast_origin_temperature_c` | forecast temperature | +0.0008 | +0.0009 | +0.0001 | -0.0006 | +0.0001 |
| `forecast_destination_temperature_c` | forecast temperature | -0.0000 | +0.0002 | -0.0002 | -0.0005 | -0.0000 |
| `forecast_route_temp_max_c` | forecast temperature | +0.0004 | +0.0001 | -0.0001 | -0.0005 | +0.0002 |
| `forecast_route_temp_min_c` | forecast temperature | +0.0006 | +0.0002 | -0.0003 | -0.0004 | -0.0001 |
| `forecast_route_precip_max_mm` | forecast precipitation | +0.0004 | +0.0001 | +0.0002 | -0.0006 | -0.0000 |
| `forecast_route_precip_total_mm` | forecast precipitation | +0.0004 | +0.0001 | -0.0002 | -0.0004 | +0.0000 |
| `forecast_route_wind_max_ms` | forecast wind | -0.0000 | +0.0001 | -0.0008 | -0.0004 | -0.0000 |
| `forecast_route_gust_max_ms` | forecast wind | +0.0002 | +0.0000 | -0.0003 | -0.0009 | -0.0003 |
| `forecast_route_snow_depth_cm` | forecast snow | +0.0000 | +0.0002 | -0.0002 | -0.0005 | -0.0003 |
| `heat_degree_hours_24h_log` | heat | +0.0004 | +0.0001 | -0.0001 | -0.0004 | -0.0002 |
| `extreme_weather_24h_log` | extreme weather | +0.0005 | +0.0001 | +0.0003 | -0.0002 | +0.0002 |
| `train_type` | timetable | +0.0005 | +0.0005 | +0.0003 | -0.0000 | +0.0002 |
| `starts_at_origin` | timetable | +0.0008 | +0.0004 | -0.0000 | +0.0000 | +0.0000 |
| `hour` | calendar | **+0.0039** | +0.0029 | +0.0015 | +0.0024 | +0.0030 |
| `weekday` | calendar | **+0.0070** | **+0.0037** | **+0.0043** | **+0.0042** | **+0.0048** |
| `month` | calendar | +0.0016 | +0.0005 | +0.0012 | +0.0001 | +0.0007 |
| `route_id` | route | +0.0012 | +0.0011 | +0.0006 | +0.0000 | +0.0008 |
| all observed temperature columns |  | +0.0008 | -0.0005 | -0.0001 | -0.0009 | -0.0001 |
| all observed precipitation columns |  | +0.0000 | -0.0000 | -0.0000 | -0.0008 | -0.0008 |
| all observed wind columns |  | -0.0001 | -0.0005 | -0.0002 | -0.0008 | +0.0001 |
| all observed snow columns |  | +0.0004 | +0.0001 | +0.0002 | -0.0001 | +0.0002 |
| all forecast temperature columns |  | +0.0004 | +0.0011 | +0.0000 | -0.0006 | +0.0001 |
| all forecast precipitation columns |  | -0.0001 | -0.0001 | -0.0002 | -0.0007 | -0.0001 |
| all forecast wind columns |  | -0.0002 | +0.0000 | -0.0007 | -0.0011 | -0.0009 |
| heat and extreme weather together |  | +0.0003 | +0.0001 | -0.0001 | -0.0006 | +0.0003 |

**Heat and extreme weather: mean SHAP value by the value of the column (LightGBM, delay, min).** The columns are log(1 + value), and the bins are on that scale. A positive SHAP value raises the predicted delay. Means over the validation rows of the five folds. The values of the severity model, by class and in log-odds (not in probability), are in [results/feature_impact_shap_shape.csv](results/feature_impact_shap_shape.csv).

| Column | Prediction time | 0 | (0, 1] | (1, 2] | (2, 3] | above 3 | missing |
|---|---|---|---|---|---|---|---|
| `heat_degree_hours_24h_log` | 24h | -0.05 (14,186 rows) | -0.05 (737 rows) | +0.22 (565 rows) | +0.47 (478 rows) | +0.41 (487 rows) | +0.17 (95 rows) |
| `extreme_weather_24h_log` | 24h | -0.04 (13,754 rows) | -0.05 (717 rows) | -0.02 (676 rows) | -0.60 (675 rows) | +1.56 (631 rows) | +0.19 (95 rows) |
| `heat_degree_hours_24h_log` | 6h | -0.04 (14,298 rows) | -0.06 (707 rows) | -0.01 (500 rows) | +0.62 (422 rows) | +0.87 (515 rows) | +0.31 (95 rows) |
| `extreme_weather_24h_log` | 6h | -0.05 (13,854 rows) | -0.05 (696 rows) | +0.08 (626 rows) | +0.34 (628 rows) | +0.48 (638 rows) | +0.33 (95 rows) |
| `heat_degree_hours_24h_log` | 1h | +0.03 (14,193 rows) | -0.08 (761 rows) | -0.39 (520 rows) | -0.14 (447 rows) | -0.40 (518 rows) | +0.01 (95 rows) |
| `extreme_weather_24h_log` | 1h | -0.14 (13,766 rows) | -0.20 (743 rows) | +0.31 (645 rows) | +1.99 (633 rows) | +2.34 (652 rows) | +0.22 (95 rows) |
| `heat_degree_hours_24h_log` | 20min | +0.01 (14,192 rows) | -0.05 (757 rows) | -0.14 (526 rows) | +0.17 (450 rows) | +0.23 (513 rows) | +0.04 (95 rows) |
| `extreme_weather_24h_log` | 20min | -0.13 (13,766 rows) | -0.16 (737 rows) | +0.24 (653 rows) | +1.55 (633 rows) | +1.95 (649 rows) | +0.16 (95 rows) |
| `heat_degree_hours_24h_log` | 0min | +0.00 (14,185 rows) | -0.05 (765 rows) | -0.14 (522 rows) | +0.15 (450 rows) | +0.12 (514 rows) | +0.00 (95 rows) |
| `extreme_weather_24h_log` | 0min | -0.14 (13,755 rows) | -0.17 (748 rows) | +0.30 (650 rows) | +1.84 (630 rows) | +2.20 (653 rows) | +0.31 (95 rows) |

<!-- END FEATURE IMPACT -->

### Hold-out evaluation

The 23 hold-out weeks were scored three times: on 6 November, on 24 November and on 2 December 2026 (decision D22). The heat and extreme-weather columns were built after the first two evaluations. The procedure of the third evaluation comes first, then the results of the three evaluations, the latest first.

#### Procedure of the third hold-out evaluation (steps 11.10 and 11.11)

`run_final.py` registers eight feature sets: railway only, observed weather, forecasts, observations plus forecasts, heat, extreme weather, forecasts plus heat, and forecasts plus extreme weather (decision D22). `register` ranks the pipelines that have CV results for all eight feature sets by their railway-only CV score. For each task and prediction time it writes the top-ranked pipeline, with all eight feature sets, to `finalists.json`: 2 tasks × 5 prediction times × 8 feature sets = 80 models. In a pipeline that chooses its feature groups automatically (step 0.8), the railway feature groups are chosen on the railway-only feature set and reused in the other seven. Each feature set with weather then chooses on the CV weeks whether to keep all, none or all but one of its weather groups. With heat or extreme weather alone it keeps the column or drops it. `register` also tunes the hyperparameters of every model on the five CV folds. TabM is not a candidate, because its library cannot refit it on all CV weeks without holding weeks back for validation. All weather together (step 11.5) is not registered.

`register` reads no hold-out file. It refuses unless all of the following hold:

- PLAN.md lists no step of Phases 0 to 8 as todo or running, and lists each of the steps 11.2 to 11.9 as done.
- The tables of steps 11.8 and 11.9 exist (`results/feature_impact.csv`, `results/phase11_comparisons.csv`).
- The CV results are those in the repository (`--results-dir` inside `frankfurt_munich/`), and everything under `frankfurt_munich/` is committed. The registration then names one commit that holds the code, the plan and the CV results it was made from.
- The audit of the CV build of the heat and extreme-weather columns (`extreme_weather_cv_audit.json`) holds the checksums of the weights file, of the file with the heat and extreme-weather CV columns and of the prediction-row files the columns were built from, as they are now.

The registration stores the package versions and checksums of the code, of the CV inputs it used, of the weights file and of every CV run the ranking read (the losing candidates too). The commit and the checksums of the code, the plan, all CV inputs and those CV runs are taken before the selection and must be the same at the end; a refusal names what changed. `--jobs` runs the selection and the tuning in parallel. `register` does not overwrite an existing `finalists.json`; the lists of the earlier evaluations are in `results/advanced_holdout_second/` and `results/advanced_holdout_first/`. Commit the new file, together with the plan entry that records the registration, before the hold-out columns for heat and extreme weather are built.

```bash
.venv/bin/python frankfurt_munich/advanced_modeling/run_final.py register --jobs 8
# After committing finalists.json and the plan entry that records it
.venv/bin/python frankfurt_munich/advanced_modeling/build_extreme_weather.py --split holdout
.venv/bin/python frankfurt_munich/advanced_modeling/run_final.py evaluate
```

`build_extreme_weather.py --split holdout` uses the weights stored from the CV rows and refuses any weights file but the one whose checksum the committed registration holds. The other hold-out inputs (timetable, delay history, recent reliability, observed weather, forecasts) were built for the second evaluation on 24 November 2026 and are used as they are. Their builders have changed only in comments since.

`evaluate` refuses, before it scores any model, unless all of the following hold:

- `finalists.json` is committed exactly as it is, and the code and the CV inputs have the checksums stored at registration.
- The installed packages are those of the registration.
- The files of the second evaluation are in `results/advanced_holdout_second/`, with one score for each of its 40 models.
- Every hold-out input other than the heat and extreme-weather columns is listed in the second evaluation with the same checksum as now. The heat and extreme-weather hold-out columns are the file that their build audit names. That file was built with the registered weights, from the prediction rows and the timetable as they are now, and from the same weather tables as the CV columns.
- The registration has not been evaluated in another folder. The file `finalists.json.evaluation` names the folder of the evaluation, so that another `--results-dir` cannot score the hold-out weeks again. It is written only after all the checks above have passed.
- The evaluation in that folder is not complete.

`evaluate` then refits each registered model on the 95 CV weeks and scores it once on the 23 hold-out weeks, each model in its own process. A worker process scores only when the running evaluation started it (it must know the content of `.evaluation.lock`). It records the checksum of every input file (`provenance.json`) and the interpreter and package versions of each model. It writes to `results/advanced_holdout/`:

- `scores.csv`: the scores of the 80 models.
- `references.csv`: the two baselines on the same rows (class shares for severity, the training mean for delay), fitted on the CV weeks.
- 95% bootstrap intervals over whole ISO weeks and errors by subgroup for 16 comparisons: the five of the second evaluation and the eleven of Phase 11. The files are `{task}_weather.csv` and `{task}_errors.csv` for observed weather against railway only, and `{task}_<candidate>_vs_<reference>.csv` and `..._errors.csv` for the other 15.
- Calibration, risk trajectories and SHAP summaries.
- `reproduction.csv`: the scores of the four earlier feature sets next to those of the second evaluation.

On a retry, `evaluate` reuses the models that are already scored when the committed finalist list and the checksums of both splits match. Each model saves its predictions and its score together, as one folder that appears in a single step, before anything else is written for it. A retry after a failure that happened later reads them back and does not score the model again. A model whose process stopped before that step is scored on the retry. After a forced stop, retry with the same finalist list once `evaluate` and its worker processes have exited and the stale `.evaluation.lock` in the results folder has been removed. If a distributional learner is registered, supply its pinned interpreter via `--distribution-python`.

#### Third hold-out evaluation (2 December 2026)

The finalist list ([finalists.json](finalists.json); modelling plan 11.10) fixed 80 models before the hold-out columns for heat and extreme weather were built: for both tasks at all five prediction times, LightGBM with nested tuning and automatically chosen feature groups, each with the eight feature sets. As in the second registration, it uses all railway feature groups, except for severity at 6 h, where recent reliability is the only added group. The weather selection step kept no weather column in 49 of the 70 models with a weather feature set. Those 49 have the same columns and settings as the railway-only model, so they are the same model and score identically: 8 of 10 with observed weather, 6 with forecasts, 9 with both, 5 with heat, 5 with extreme weather, 8 with forecasts plus heat and 8 with forecasts plus extreme weather. The heat column is in 6 registered models (heat: delay at 1 h and 20 min, severity at 24 h, 6 h and 20 min; forecasts plus heat: delay at 6 h) and the extreme-weather column in 6 (extreme weather: delay at 24 h, 1 h and 20 min, severity at 1 h and 20 min; forecasts plus extreme weather: delay at 20 min).

Each model was refitted on the 95 CV weeks and scored once on the 23 hold-out weeks (`run_final.py evaluate`, 5 minutes on the laptop). Among the hold-out rows, the heat column is above zero in 9.9% and the extreme-weather column in 12.2%. The 95% intervals come from a bootstrap with 2,000 resamples that draws whole ISO weeks, the same weeks for both models of a comparison; each interval is computed on its own (pointwise). [scores](results/advanced_holdout/scores.csv), [baselines](results/advanced_holdout/references.csv)

Delay RMSE (min). The training mean is the baseline. "= railway" marks a model that is identical to the railway-only model.

| Prediction time | Rows | Railway | Observed weather | Forecasts | Both | Heat | Extreme weather | Forecasts + heat | Forecasts + extreme weather | Training mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 24 h | 4,089 | 25.106 | 25.249 | = railway | = railway | = railway | 25.119 | = railway | = railway | 26.409 |
| 6 h | 4,086 | 24.995 | = railway | 25.025 | = railway | = railway | = railway | 24.984 | = railway | 26.398 |
| 1 h | 4,084 | 24.562 | = railway | 24.557 | = railway | 24.620 | 24.647 | 24.557 | 24.557 | 26.390 |
| 20 min | 4,084 | 24.553 | = railway | = railway | = railway | 24.550 | 24.556 | = railway | 24.532 | 26.390 |
| 0 min | 4,084 | 24.468 | = railway | = railway | = railway | = railway | = railway | = railway | = railway | 26.390 |

Severity log loss, with macro-F1 in parentheses. Class shares are the baseline.

| Prediction time | Rows | Railway | Observed weather | Forecasts | Both | Heat | Extreme weather | Forecasts + heat | Forecasts + extreme weather | Class shares |
|---|---|---|---|---|---|---|---|---|---|---|
| 24 h | 4,313 | 0.9137 (0.245) | 0.9170 (0.209) | 0.9120 (0.241) | 0.9156 (0.208) | 0.9145 (0.243) | = railway | = railway | = railway | 0.9708 (0.194) |
| 6 h | 4,294 | 0.9049 (0.222) | = railway | 0.9041 (0.215) | = railway | 0.9044 (0.218) | = railway | = railway | = railway | 0.9633 (0.195) |
| 1 h | 4,237 | 0.8616 (0.259) | = railway | = railway | = railway | = railway | 0.8627 (0.258) | = railway | = railway | 0.9347 (0.196) |
| 20 min | 4,204 | 0.8412 (0.271) | = railway | = railway | = railway | 0.8394 (0.266) | 0.8398 (0.270) | = railway | = railway | 0.9150 (0.197) |
| 0 min | 4,188 | 0.8221 (0.276) | = railway | = railway | = railway | = railway | = railway | = railway | = railway | 0.9046 (0.198) |

Every registered model beats its baseline at every prediction time.

The 40 models with the four earlier feature sets are the same models as in the second registration (same columns and settings), and each reproduces its score of 24 November exactly: the saved scores of the two evaluations are identical. The differences of 1e-16 in three rows of the reproduction file come from reading the archived scores from their CSV file. [reproduction](results/advanced_holdout/reproduction.csv)

There are 160 comparisons: 16 pairs of feature sets for each of the ten combinations of task and prediction time. 92 of the 160 differences are exactly zero, because both models are the same. Six intervals exclude zero. At 95%, eight would be expected to do so among 160 independent comparisons without any real difference; here only 68 differences are not zero, and many of the comparisons share a model. By decision of a group member on 30 November 2026, no single interval that excludes zero is read as a finding on its own. Below, a difference is the error of the first-named model minus that of the second, so a negative difference is a lower error for the first.

- Five of the six show one fact, known from the second evaluation: at 24 h the registered delay model with observed weather is worse than the railway-only model, by +0.143 min (95% interval +0.039 to +0.246 min). The delay models with forecasts, with both and with heat at 24 h are the railway-only model, so their comparisons with observed weather show the same difference with the opposite sign. The fifth is extreme weather against observed weather at 24 h, where the extreme-weather model is a model of its own: -0.130 min (-0.238 to -0.012 min).
- The sixth is forecasts plus heat against forecasts for delay at 6 h: -0.041 min (-0.068 to -0.012 min). That is less than the minimum gain (D12: 0.1 min RMSE), and against railway only the same model differs by -0.011 min (-0.190 to +0.188 min).

Heat and extreme weather against railway only, the question of Phase 11: in 10 of the 20 comparisons the registered model is the railway-only model. The other 10 are below. No interval excludes zero, and no difference reaches the minimum gain (0.1 min RMSE, 0.003 log loss) in either direction. A negative difference means a lower error with the column.

| Task | Feature set | Prediction time | Difference from railway only | 95% interval |
|---|---|---|---|---|
| Delay (min RMSE) | Heat | 1 h | +0.058 | -0.090 to +0.213 |
| Delay (min RMSE) | Heat | 20 min | -0.003 | -0.138 to +0.129 |
| Delay (min RMSE) | Extreme weather | 24 h | +0.013 | -0.051 to +0.077 |
| Delay (min RMSE) | Extreme weather | 1 h | +0.085 | -0.061 to +0.241 |
| Delay (min RMSE) | Extreme weather | 20 min | +0.003 | -0.132 to +0.132 |
| Severity (log loss) | Heat | 24 h | +0.0007 | -0.0026 to +0.0044 |
| Severity (log loss) | Heat | 6 h | -0.0005 | -0.0023 to +0.0009 |
| Severity (log loss) | Heat | 20 min | -0.0017 | -0.0058 to +0.0024 |
| Severity (log loss) | Extreme weather | 1 h | +0.0011 | -0.0025 to +0.0052 |
| Severity (log loss) | Extreme weather | 20 min | -0.0014 | -0.0061 to +0.0035 |

On the hold-out rows with heat (about 400 per prediction time), the delay models with the heat or the extreme-weather column had a higher RMSE than the railway-only model, by 0.13 to 0.32 min at the prediction times where a model kept its column (24 h, 1 h and 20 min). These are errors by subgroup without intervals. [All comparisons](results/advanced_holdout/), [subgroup errors, heat against railway only](results/advanced_holdout/delay_heat_vs_railway_errors.csv)

The hold-out weeks have now been scored three times. The heat and extreme-weather columns were designed after the first two evaluations, with thresholds and weights from the CV rows only, and the registration and its checksums were committed before their hold-out columns were built.

#### Second hold-out evaluation (24 November 2026)

How it was registered (the files moved to `results/advanced_holdout_second/` on 2 December 2026): after the CV steps were complete, `run_final.py register` ranked the pipelines that have CV results for all four feature sets (railway only, observed weather, forecasts, observations plus forecasts) by their railway-only CV score. It writes the top-ranked pipeline for each task and horizon, with all four feature sets, to `finalists.json` (finishing plan B6, group decisions of 24 November 2026). The railway feature groups are chosen on the railway-only version and reused in every feature set. In the pipelines that choose feature groups automatically (step 0.8), each weather version then chooses on its own CV weeks whether to keep all, none or all but one of its weather groups; the weather versions of nested group selection (step 3.3) keep all their weather groups. With the CV results of 24 November, LightGBM with nested tuning and automatically chosen feature groups was chosen for all ten tasks and horizons. The hold-out inputs were then built with:

```bash
.venv/bin/python frankfurt_munich/advanced_modeling/scheduled_timetable.py --split holdout
.venv/bin/python frankfurt_munich/advanced_modeling/history_features.py --split holdout
.venv/bin/python frankfurt_munich/advanced_modeling/build_advanced_weather.py --split holdout
.venv/bin/python frankfurt_munich/advanced_modeling/build_forecast_weather.py --split holdout
```

Build any additional inputs named by the finalists with `--split holdout`. Use `history_features.py --feature reliability` for recent reliability and `sequence_inputs.py` for upstream sequences. The second evaluation compared five pairs of feature sets (observed weather against railway only; forecasts against railway only and against observations; observations plus forecasts against observations and against forecasts).

The finalist list ([results/advanced_holdout_second/finalists.json](results/advanced_holdout_second/finalists.json); finishing plan B6, modelling plan 10.5) fixed 40 models before any hold-out input was built: for both tasks at all five horizons, LightGBM with nested tuning and automatically chosen feature groups, each with four feature sets (railway only, observed weather, forecasts, both). It uses all railway feature groups, except for severity at 6 h, where recent reliability is the only added group. A second step chose, on all 95 CV weeks, whether each weather version keeps all, none or all but one of its weather groups. It kept weather in only 7 of the 30 weather versions. The other 23 have the same columns and settings as the railway-only model, so they are the same model and score identically. The group chose to score the finalists as registered. Each model was refitted on the 95 CV weeks and scored once on the 23 hold-out weeks. The 95% intervals come from a bootstrap with 2,000 resamples that draws whole ISO weeks, the same weeks for both models of a comparison; each interval is computed on its own (pointwise). [scores](results/advanced_holdout_second/scores.csv)

Delay RMSE (min). The training mean is the baseline. "= railway" marks a model that is identical to the railway-only model.

| Horizon | Rows | Railway | Observed weather | Forecasts | Both | Training mean |
|---|---|---|---|---|---|---|
| 24 h | 4,089 | 25.106 | 25.249 | = railway | = railway | 26.409 |
| 6 h | 4,086 | 24.995 | = railway | 25.025 | = railway | 26.398 |
| 1 h | 4,084 | 24.562 | = railway | 24.557 | = railway | 26.390 |
| 20 min | 4,084 | 24.553 | = railway | = railway | = railway | 26.390 |
| 0 min | 4,084 | 24.468 | = railway | = railway | = railway | 26.390 |

Severity log loss, with macro-F1 in parentheses. Class shares are the baseline.

| Horizon | Rows | Railway | Observed weather | Forecasts | Both | Class shares |
|---|---|---|---|---|---|---|
| 24 h | 4,313 | 0.9137 (0.245) | 0.9170 (0.209) | 0.9120 (0.241) | 0.9156 (0.208) | 0.9708 (0.194) |
| 6 h | 4,294 | 0.9049 (0.222) | = railway | 0.9041 (0.215) | = railway | 0.9633 (0.195) |
| 1 h | 4,237 | 0.8616 (0.259) | = railway | = railway | = railway | 0.9347 (0.196) |
| 20 min | 4,204 | 0.8412 (0.271) | = railway | = railway | = railway | 0.9150 (0.197) |
| 0 min | 4,188 | 0.8221 (0.276) | = railway | = railway | = railway | 0.9046 (0.198) |

There are 50 comparisons: five pairs of feature sets for each of the ten task–horizon combinations. 33 of them are exactly zero, because both models are the same. Only one comparison has an interval that excludes zero: at 24 h, observed weather raised delay RMSE by 0.143 min compared with railway only (95% interval 0.039 to 0.246). Forecasts against observations and both against observations show the same difference with the opposite sign, because at 24 h the delay models with forecasts and with both equal the railway-only model. The other nonzero differences are smaller than the minimum gain we agreed on (D12: 0.1 min RMSE, 0.003 log loss) or have intervals that include zero. The largest is forecasts against observations for severity at 24 h: 0.0050 lower log loss (−0.0110 to 0.0004). Every finalist beats its baseline at every horizon. [Comparisons](results/advanced_holdout_second/), [subgroup errors](results/advanced_holdout_second/severity_errors.csv)

`run_final.py` did not include the two baselines, so they were scored after the main run, on the same training and hold-out rows, with [score_references.py](results/advanced_holdout_second/score_references.py) ([baseline scores](results/advanced_holdout_second/references.csv)). The group decided to report them on the hold-out set (finishing plan Q7); nothing is chosen with them. The hold-out inputs were rebuilt with the corrected code on 24 November 2026 in `../data/advanced/`; the first evaluation's inputs stay archived in `../data/advanced_original_065b077/`.

#### First hold-out evaluation (6 November 2026)

`results/advanced_holdout_first/` keeps the finalist list and results of the first hold-out evaluation, run at commit `065b077`; they moved there on 24 November 2026 to make room for the second evaluation. The source has changed since registration (the review fixes, then the move into this folder on 8 November 2026), so the hold-out builders, which check the code against the checksums in the finalist list, refuse to run with this list. The PR review changed the development pipeline after that evaluation. The scores below belong to the original inputs and source, and the review reruns use CV only. The original hold-out inputs predate the review fixes. Two of those fixes could change the scores: the recent-reliability features (2.1) of the hold-out rows drew past journeys from both splits, while the CV rows used CV journeys only; and before a replacement was announced, `current_delay` and the delay dynamics (2.4) of a train that was later replaced were set to missing. For the original protocol and the checksums of its code, use commit `065b077` and its recorded inputs. The original feature inputs are archived locally in `../data/advanced_original_065b077/`, and the corrected CV inputs are in `../data/advanced/`. The evaluator refuses to overwrite the completed results.

The finalist list fixed 20 models (ten pairs of railway-only and weather models) before the hold-out labels were read. Each model was refitted on the 95 CV weeks and scored on the same rows as the other model of its pair across 23 held-out ISO weeks. LightGBM was selected for all severity horizons and for delay at 24 h and departure. Full-group linear regression was selected for delay at 6 h, 1 h and 20 min. The LightGBM pairs share railway features, and each model was tuned separately over the same 20 configurations. [Finalist list](results/advanced_holdout_first/finalists.json)

Weather minus railway is reported below, with negative deltas favoring weather. The 95% intervals come from a bootstrap with 2,000 resamples of whole ISO weeks, the same weeks for both models; each interval is computed on its own (pointwise). All ten intervals include zero. The weather model had higher delay RMSE at all five horizons, by 0.017 to 0.193 min. Severity log loss changed most at 24 h, increasing by 0.00486. These results cover the held-out weeks on this corridor under the stratified week split. Route weather aggregates were present for 57–65% of severity rows across horizons. This retrospective comparison uses DWD observation hours ending by the cutoff and assumes publication at the labeled hour. Actual publication latency was unmeasured.

| Horizon | Rows | Railway log loss | Weather log loss | Δ log loss | 95% interval | Railway macro-F1 | Weather macro-F1 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 24 h | 4,315 | 0.91979 | 0.92466 | +0.00486 | [−0.00144, +0.01119] | 0.2210 | 0.2149 |
| 6 h | 4,298 | 0.90663 | 0.90572 | −0.00091 | [−0.00622, +0.00378] | 0.2535 | 0.2132 |
| 1 h | 4,243 | 0.86349 | 0.86411 | +0.00062 | [−0.00279, +0.00386] | 0.2645 | 0.2551 |
| 20 min | 4,210 | 0.83962 | 0.84073 | +0.00111 | [−0.00283, +0.00486] | 0.2650 | 0.2662 |
| Departure | 4,194 | 0.82026 | 0.82025 | −0.00001 | [−0.00322, +0.00348] | 0.2852 | 0.2681 |

| Horizon | Completed journeys | Railway RMSE (min) | Weather RMSE (min) | Δ RMSE (min) | 95% interval (min) |
| --- | ---: | ---: | ---: | ---: | --- |
| 24 h | 4,090 | 25.147 | 25.340 | +0.193 | [−0.006, +0.401] |
| 6 h | 4,090 | 25.027 | 25.103 | +0.076 | [−0.026, +0.173] |
| 1 h | 4,090 | 24.614 | 24.689 | +0.076 | [−0.016, +0.179] |
| 20 min | 4,090 | 24.486 | 24.597 | +0.111 | [−0.008, +0.238] |
| Departure | 4,090 | 24.272 | 24.288 | +0.017 | [−0.132, +0.172] |

At departure, weather lowered log loss for normal or minor delays by 0.00866 and raised it for severe delays by 0.02732 and cancellations by 0.01909. It raised RMSE for severe delays by 0.490 min. Departure severity log loss moved by less than 0.0006 in either period and in opposite directions on the Nürnberg and Stuttgart branches. The heavy-rain groups contain two to four rows per horizon, and 1,486 departure severity rows lack a branch assignment. These subgroup differences are descriptive. [Severity subgroup scores](results/advanced_holdout_first/severity_errors.csv), [delay subgroup scores](results/advanced_holdout_first/delay_errors.csv)

For severe delays and cancellations, the calibration bins at or above 0.5 have at most five observations per nonempty bin. Departure hour led the SHAP rankings for all ten severity models. Planned travel time and service reliability also ranked highly. The runner uses TreeSHAP for LightGBM and sampled permutation SHAP for linear regression. [Reliability plots](results/advanced_holdout_first/calibration.svg), [SHAP summaries](results/advanced_holdout_first/shap.csv)

The risk trajectories show the earliest journey with all five horizons in each realized class. The railway-only model's severe-or-cancelled probability for the severe example rose from 10.4% at 24 h to 18.5% at 6 h and was 10.1% at departure. The cancelled example stayed between 5.9% and 8.3% with the railway-only model. [Risk trajectories](results/advanced_holdout_first/risk.svg)

<!-- BEGIN ADVANCED CV -->

### Advanced CV results

Scores use the five committed CV week folds. A difference is a run's score minus the score of the run it is compared with, on the same folds, so positive differences favor the run it is compared with. The column `arm` is the feature set (railway only, plus observed weather, plus forecasts, plus both; from Phase 11 also heat, extreme_weather, forecast_heat, forecast_extreme_weather and, for all weather, weather_forecast_heat_extreme_weather); `contrast` says whether a group-ablation variant of step 3.1 is compared with timetable-only or with full inputs. `reaches_minimum_gain` applies the minimum gain of D12 (0.003 log loss, 0.1 min RMSE); `reaches_sensitivity_gain` applies its sensitivity check, 0.01 log loss with RMSE unchanged.

#### Step 0.7 starting scores (inputs known at the cutoff)

| Model | Search configs | Score | 24h | 6h | 1h | 20min | 0min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [class_shares](results/advanced_0_7_class_shares/20261113-212614) | fixed | log_loss | 0.967992 | 0.958166 | 0.922901 | 0.904186 | 0.896396 |
| [lightgbm](results/advanced_0_7_lightgbm/20261113-212635) | fixed | rmse | 24.495471 | 24.505243 | 24.080572 | 24.020343 | 23.721266 |
| [lightgbm_classifier](results/advanced_0_7_lightgbm_classifier/20261113-212808) | fixed | log_loss | 0.920320 | 0.911833 | 0.865819 | 0.845798 | 0.828542 |
| [lightgbm_classifier + extreme weather](results/advanced_0_7_lightgbm_classifier_extreme_weather/20261130-220331) | fixed | log_loss | 0.919393 | 0.910832 | 0.864145 | 0.844247 | 0.826748 |
| [lightgbm_classifier + forecast](results/advanced_0_7_lightgbm_classifier_forecast/20261119-162945) | fixed | log_loss | 0.928039 | 0.912640 | 0.869074 | 0.850085 | 0.833054 |
| [lightgbm_classifier + forecast + extreme weather](results/advanced_0_7_lightgbm_classifier_forecast_extreme_weather/20261130-220405) | fixed | log_loss | 0.927068 | 0.912771 | 0.868444 | 0.850224 | 0.833559 |
| [lightgbm_classifier + forecast + heat](results/advanced_0_7_lightgbm_classifier_forecast_heat/20261130-220403) | fixed | log_loss | 0.927139 | 0.913125 | 0.869461 | 0.851307 | 0.834331 |
| [lightgbm_classifier + heat](results/advanced_0_7_lightgbm_classifier_heat/20261130-220331) | fixed | log_loss | 0.918611 | 0.910385 | 0.864546 | 0.844569 | 0.827676 |
| [lightgbm_classifier + weather](results/advanced_0_7_lightgbm_classifier_weather/20261113-212856) | fixed | log_loss | 0.922384 | 0.916049 | 0.869455 | 0.850772 | 0.834340 |
| [lightgbm_classifier + weather + forecast](results/advanced_0_7_lightgbm_classifier_weather_forecast/20261119-163049) | fixed | log_loss | 0.925491 | 0.914796 | 0.871908 | 0.852550 | 0.836367 |
| [lightgbm + extreme weather](results/advanced_0_7_lightgbm_extreme_weather/20261130-220140) | fixed | rmse | 24.471141 | 24.478025 | 23.960121 | 23.891063 | 23.615956 |
| [lightgbm + forecast](results/advanced_0_7_lightgbm_forecast/20261119-162654) | fixed | rmse | 24.575030 | 24.444375 | 24.046055 | 24.014528 | 23.733145 |
| [lightgbm + forecast + extreme weather](results/advanced_0_7_lightgbm_forecast_extreme_weather/20261130-220139) | fixed | rmse | 24.599441 | 24.457891 | 24.014095 | 23.972880 | 23.713462 |
| [lightgbm + forecast + heat](results/advanced_0_7_lightgbm_forecast_heat/20261130-220139) | fixed | rmse | 24.577680 | 24.463976 | 24.052690 | 24.023035 | 23.755465 |
| [lightgbm + heat](results/advanced_0_7_lightgbm_heat/20261130-220140) | fixed | rmse | 24.435267 | 24.468291 | 24.030940 | 23.949698 | 23.667396 |
| [lightgbm + weather](results/advanced_0_7_lightgbm_weather/20261113-212638) | fixed | rmse | 24.513819 | 24.501714 | 24.163462 | 24.090464 | 23.787463 |
| [lightgbm + weather + forecast](results/advanced_0_7_lightgbm_weather_forecast/20261119-162701) | fixed | rmse | 24.534664 | 24.472006 | 24.166255 | 24.101728 | 23.822051 |
| [linear_regression](results/advanced_0_7_linear_regression/20261113-212614) | fixed | rmse | 24.628921 | 24.634678 | 24.191326 | 24.148835 | 23.906206 |
| [linear_regression + extreme weather](results/advanced_0_7_linear_regression_extreme_weather/20261130-220117) | fixed | rmse | 24.582691 | 24.566987 | 24.125780 | 24.077424 | 23.841640 |
| [linear_regression + forecast](results/advanced_0_7_linear_regression_forecast/20261119-162633) | fixed | rmse | 24.568709 | 24.566650 | 24.156443 | 24.111695 | 23.874428 |
| [linear_regression + forecast + extreme weather](results/advanced_0_7_linear_regression_forecast_extreme_weather/20261130-220118) | fixed | rmse | 24.535594 | 24.531137 | 24.127458 | 24.079138 | 23.846354 |
| [linear_regression + forecast + heat](results/advanced_0_7_linear_regression_forecast_heat/20261130-220118) | fixed | rmse | 24.523102 | 24.537530 | 24.143637 | 24.096273 | 23.863398 |
| [linear_regression + heat](results/advanced_0_7_linear_regression_heat/20261130-220117) | fixed | rmse | 24.551448 | 24.566452 | 24.143067 | 24.095299 | 23.859760 |
| [linear_regression + weather](results/advanced_0_7_linear_regression_weather/20261113-212615) | fixed | rmse | 24.605495 | 24.644969 | 24.208634 | 24.161579 | 23.918108 |
| [linear_regression + weather + forecast](results/advanced_0_7_linear_regression_weather_forecast/20261119-162635) | fixed | rmse | 24.588301 | 24.613677 | 24.212568 | 24.164154 | 23.923117 |
| [logistic_regression](results/advanced_0_7_logistic_regression/20261113-212619) | fixed | log_loss | 0.930236 | 0.920970 | 0.876390 | 0.856842 | 0.841432 |
| [logistic_regression + extreme weather](results/advanced_0_7_logistic_regression_extreme_weather/20261130-220123) | fixed | log_loss | 0.929050 | 0.919203 | 0.874284 | 0.854527 | 0.839114 |
| [logistic_regression + forecast](results/advanced_0_7_logistic_regression_forecast/20261119-162644) | fixed | log_loss | 0.929791 | 0.920103 | 0.875706 | 0.856061 | 0.840557 |
| [logistic_regression + forecast + extreme weather](results/advanced_0_7_logistic_regression_forecast_extreme_weather/20261130-220124) | fixed | log_loss | 0.928626 | 0.919090 | 0.874963 | 0.855189 | 0.839865 |
| [logistic_regression + forecast + heat](results/advanced_0_7_logistic_regression_forecast_heat/20261130-220124) | fixed | log_loss | 0.928835 | 0.919297 | 0.875492 | 0.855815 | 0.840614 |
| [logistic_regression + heat](results/advanced_0_7_logistic_regression_heat/20261130-220123) | fixed | log_loss | 0.928059 | 0.919169 | 0.874780 | 0.855003 | 0.839691 |
| [logistic_regression + weather](results/advanced_0_7_logistic_regression_weather/20261113-212624) | fixed | log_loss | 0.931270 | 0.924145 | 0.877911 | 0.857848 | 0.842388 |
| [logistic_regression + weather + forecast](results/advanced_0_7_logistic_regression_weather_forecast/20261119-162651) | fixed | log_loss | 0.931855 | 0.924428 | 0.878428 | 0.858195 | 0.842820 |
| [training_mean](results/advanced_0_7_training_mean/20261113-212613) | fixed | rmse | 25.423325 | 25.431851 | 25.403242 | 25.404544 | 25.404926 |
| [xgboost](results/advanced_0_7_xgboost/20261113-212830) | fixed | rmse | 24.478576 | 24.484618 | 24.085617 | 23.999789 | 23.697279 |
| [xgboost_classifier](results/advanced_0_7_xgboost_classifier/20261113-212944) | fixed | log_loss | 0.920912 | 0.911975 | 0.865809 | 0.848441 | 0.831868 |
| [xgboost_classifier + extreme weather](results/advanced_0_7_xgboost_classifier_extreme_weather/20261130-220322) | fixed | log_loss | 0.919125 | 0.909509 | 0.862030 | 0.847379 | 0.830399 |
| [xgboost_classifier + forecast](results/advanced_0_7_xgboost_classifier_forecast/20261119-163020) | fixed | log_loss | 0.920114 | 0.910251 | 0.868163 | 0.849405 | 0.831858 |
| [xgboost_classifier + forecast + extreme weather](results/advanced_0_7_xgboost_classifier_forecast_extreme_weather/20261130-220445) | fixed | log_loss | 0.919275 | 0.909199 | 0.868086 | 0.849420 | 0.831575 |
| [xgboost_classifier + forecast + heat](results/advanced_0_7_xgboost_classifier_forecast_heat/20261130-220444) | fixed | log_loss | 0.919636 | 0.909817 | 0.868796 | 0.850259 | 0.832352 |
| [xgboost_classifier + heat](results/advanced_0_7_xgboost_classifier_heat/20261130-220322) | fixed | log_loss | 0.918520 | 0.909980 | 0.862945 | 0.848469 | 0.831532 |
| [xgboost_classifier + weather](results/advanced_0_7_xgboost_classifier_weather/20261113-213111) | fixed | log_loss | 0.920159 | 0.913658 | 0.869298 | 0.850174 | 0.833422 |
| [xgboost_classifier + weather + forecast](results/advanced_0_7_xgboost_classifier_weather_forecast/20261119-163115) | fixed | log_loss | 0.920630 | 0.912798 | 0.870900 | 0.851810 | 0.834791 |
| [xgboost + extreme weather](results/advanced_0_7_xgboost_extreme_weather/20261130-220210) | fixed | rmse | 24.437286 | 24.399524 | 23.926742 | 23.946047 | 23.590446 |
| [xgboost + forecast](results/advanced_0_7_xgboost_forecast/20261119-162741) | fixed | rmse | 24.455409 | 24.423039 | 24.119006 | 23.972568 | 23.705033 |
| [xgboost + forecast + extreme weather](results/advanced_0_7_xgboost_forecast_extreme_weather/20261130-220220) | fixed | rmse | 24.462381 | 24.405218 | 24.075256 | 23.951925 | 23.677583 |
| [xgboost + forecast + heat](results/advanced_0_7_xgboost_forecast_heat/20261130-220220) | fixed | rmse | 24.455742 | 24.415733 | 24.137947 | 23.980254 | 23.701365 |
| [xgboost + heat](results/advanced_0_7_xgboost_heat/20261130-220209) | fixed | rmse | 24.403031 | 24.421067 | 23.979309 | 23.971044 | 23.627727 |
| [xgboost + weather](results/advanced_0_7_xgboost_weather/20261113-212859) | fixed | rmse | 24.445143 | 24.478797 | 24.209807 | 24.065709 | 23.766262 |
| [xgboost + weather + forecast](results/advanced_0_7_xgboost_weather_forecast/20261119-162757) | fixed | rmse | 24.449038 | 24.471733 | 24.221998 | 24.057736 | 23.787437 |

#### Step 0.8 starting scores with nested tuning

| Model | Search configs | Score | 24h | 6h | 1h | 20min | 0min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [lightgbm](results/advanced_0_8_lightgbm/20261113-221438) | 20 | rmse | 24.521828 | 24.555725 | 24.118380 | 24.022716 | 23.776330 |
| [lightgbm_classifier](results/advanced_0_8_lightgbm_classifier/20261113-230146) | 20 | log_loss | 0.924414 | 0.915752 | 0.868344 | 0.845636 | 0.833885 |
| [lightgbm_classifier + extreme weather](results/advanced_0_8_lightgbm_classifier_extreme_weather/20261201-003203) | 20 | log_loss | 0.920164 | 0.912938 | 0.865420 | 0.843272 | 0.828106 |
| [lightgbm_classifier + forecast](results/advanced_0_8_lightgbm_classifier_forecast/20261119-183411) | 20 | log_loss | 0.923411 | 0.912694 | 0.867925 | 0.848411 | 0.832955 |
| [lightgbm_classifier + forecast + extreme weather](results/advanced_0_8_lightgbm_classifier_forecast_extreme_weather/20261201-014402) | 20 | log_loss | 0.922592 | 0.912004 | 0.867393 | 0.848365 | 0.832712 |
| [lightgbm_classifier + forecast + heat](results/advanced_0_8_lightgbm_classifier_forecast_heat/20261201-014131) | 20 | log_loss | 0.922577 | 0.912783 | 0.868002 | 0.848661 | 0.833124 |
| [lightgbm_classifier + heat](results/advanced_0_8_lightgbm_classifier_heat/20261201-003557) | 20 | log_loss | 0.919879 | 0.912717 | 0.866271 | 0.843897 | 0.831236 |
| [lightgbm_classifier + weather](results/advanced_0_8_lightgbm_classifier_weather/20261114-000751) | 20 | log_loss | 0.922686 | 0.915433 | 0.870172 | 0.849489 | 0.833584 |
| [lightgbm_classifier + weather + forecast](results/advanced_0_8_lightgbm_classifier_weather_forecast/20261119-191602) | 20 | log_loss | 0.923066 | 0.914795 | 0.869869 | 0.850357 | 0.834324 |
| [lightgbm + extreme weather](results/advanced_0_8_lightgbm_extreme_weather/20261130-225724) | 20 | rmse | 24.514058 | 24.454957 | 23.988804 | 23.904859 | 23.628350 |
| [lightgbm + forecast](results/advanced_0_8_lightgbm_forecast/20261119-171241) | 20 | rmse | 24.546744 | 24.558150 | 24.085562 | 24.037148 | 23.753036 |
| [lightgbm + forecast + extreme weather](results/advanced_0_8_lightgbm_forecast_extreme_weather/20261130-233300) | 20 | rmse | 24.538512 | 24.478811 | 24.137792 | 24.061074 | 23.825034 |
| [lightgbm + forecast + heat](results/advanced_0_8_lightgbm_forecast_heat/20261130-233250) | 20 | rmse | 24.586310 | 24.571733 | 24.137977 | 24.071750 | 23.820663 |
| [lightgbm + heat](results/advanced_0_8_lightgbm_heat/20261130-225943) | 20 | rmse | 24.466983 | 24.535616 | 24.041520 | 23.904768 | 23.695590 |
| [lightgbm + weather](results/advanced_0_8_lightgbm_weather/20261113-223957) | 20 | rmse | 24.545003 | 24.574248 | 24.131414 | 24.071326 | 23.822866 |
| [lightgbm + weather + forecast](results/advanced_0_8_lightgbm_weather_forecast/20261119-173139) | 20 | rmse | 24.527007 | 24.589642 | 24.173748 | 24.130543 | 23.852086 |
| [random_forest](results/advanced_0_8_random_forest/20261126-061407) | 20 | rmse | 24.541963 | 24.573545 | 24.110140 | 24.016068 | 23.742227 |
| [random_forest_classifier](results/advanced_0_8_random_forest_classifier/20261126-071823) | 20 | log_loss | 0.923704 | 0.915227 | 0.871177 | 0.850910 | 0.834459 |
| [random_forest_classifier + extreme weather](results/advanced_0_8_random_forest_classifier_extreme_weather/20261201-014902) | 20 | log_loss | 0.922772 | 0.913545 | 0.869001 | 0.848068 | 0.832520 |
| [random_forest_classifier + forecast](results/advanced_0_8_random_forest_classifier_forecast/20261126-160052) | 20 | log_loss | 0.929252 | 0.918336 | 0.874989 | 0.855278 | 0.839864 |
| [random_forest_classifier + forecast + extreme weather](results/advanced_0_8_random_forest_classifier_forecast_extreme_weather/20261201-081518) | 20 | log_loss | 0.929661 | 0.918758 | 0.874889 | 0.855193 | 0.839095 |
| [random_forest_classifier + forecast + heat](results/advanced_0_8_random_forest_classifier_forecast_heat/20261201-081032) | 20 | log_loss | 0.929878 | 0.918720 | 0.875385 | 0.855905 | 0.840221 |
| [random_forest_classifier + heat](results/advanced_0_8_random_forest_classifier_heat/20261201-015427) | 20 | log_loss | 0.922630 | 0.914527 | 0.870585 | 0.849013 | 0.834372 |
| [random_forest_classifier + weather](results/advanced_0_8_random_forest_classifier_weather/20261126-153230) | 20 | log_loss | 0.930372 | 0.922410 | 0.876284 | 0.856890 | 0.840368 |
| [random_forest_classifier + weather + forecast](results/advanced_0_8_random_forest_classifier_weather_forecast/20261126-213700) | 20 | log_loss | 0.929666 | 0.919835 | 0.877317 | 0.856546 | 0.840932 |
| [random_forest + extreme weather](results/advanced_0_8_random_forest_extreme_weather/20261201-012330) | 20 | rmse | 24.513122 | 24.526812 | 23.959783 | 23.844720 | 23.607353 |
| [random_forest + forecast](results/advanced_0_8_random_forest_forecast/20261126-143658) | 20 | rmse | 24.617111 | 24.564299 | 24.131419 | 24.134095 | 23.830043 |
| [random_forest + forecast + extreme weather](results/advanced_0_8_random_forest_forecast_extreme_weather/20261201-065000) | 20 | rmse | 24.597935 | 24.552996 | 24.111522 | 24.110168 | 23.829463 |
| [random_forest + forecast + heat](results/advanced_0_8_random_forest_forecast_heat/20261201-064446) | 20 | rmse | 24.584030 | 24.572812 | 24.136361 | 24.115218 | 23.842850 |
| [random_forest + heat](results/advanced_0_8_random_forest_heat/20261201-012644) | 20 | rmse | 24.504551 | 24.487284 | 23.971303 | 23.904361 | 23.658410 |
| [random_forest + weather](results/advanced_0_8_random_forest_weather/20261126-144031) | 20 | rmse | 24.625680 | 24.667650 | 24.265705 | 24.167938 | 23.971957 |
| [random_forest + weather + forecast](results/advanced_0_8_random_forest_weather_forecast/20261126-200653) | 20 | rmse | 24.624051 | 24.635137 | 24.197429 | 24.150751 | 23.901296 |
| [svr](results/advanced_0_8_svr/20261126-094747) | 20 | rmse | 24.933888 | 24.941791 | 24.408421 | 24.347279 | 24.060302 |
| [svr + extreme weather](results/advanced_0_8_svr_extreme_weather/20261201-033621) | 20 | rmse | 24.876207 | 24.862478 | 24.314549 | 24.263584 | 23.987594 |
| [svr + forecast](results/advanced_0_8_svr_forecast/20261126-151704) | 20 | rmse | 24.805286 | 24.850874 | 24.334497 | 24.293336 | 24.038993 |
| [svr + forecast + extreme weather](results/advanced_0_8_svr_forecast_extreme_weather/20261201-090727) | 20 | rmse | 24.770403 | 24.758707 | 24.303979 | 24.268677 | 24.020969 |
| [svr + forecast + heat](results/advanced_0_8_svr_forecast_heat/20261201-090952) | 20 | rmse | 24.775853 | 24.824224 | 24.320021 | 24.286457 | 24.035871 |
| [svr + heat](results/advanced_0_8_svr_heat/20261201-033249) | 20 | rmse | 24.862521 | 24.851583 | 24.321854 | 24.277239 | 24.000441 |
| [svr + weather](results/advanced_0_8_svr_weather/20261126-160521) | 20 | rmse | 24.866806 | 24.952915 | 24.336317 | 24.292033 | 24.032162 |
| [svr + weather + forecast](results/advanced_0_8_svr_weather_forecast/20261126-180727) | 20 | rmse | 24.843239 | 24.915696 | 24.461719 | 24.428893 | 24.141815 |
| [xgboost](results/advanced_0_8_xgboost/20261113-224228) | 20 | rmse | 24.508199 | 24.520966 | 24.081305 | 24.000247 | 23.692860 |
| [xgboost_classifier](results/advanced_0_8_xgboost_classifier/20261114-001244) | 20 | log_loss | 0.920901 | 0.912369 | 0.867531 | 0.847626 | 0.832320 |
| [xgboost_classifier + extreme weather](results/advanced_0_8_xgboost_classifier_extreme_weather/20261201-010053) | 20 | log_loss | 0.919873 | 0.908847 | 0.863907 | 0.844609 | 0.828925 |
| [xgboost_classifier + forecast](results/advanced_0_8_xgboost_classifier_forecast/20261201-032236) | 20 | log_loss | 0.920588 | 0.910120 | 0.865498 | 0.846253 | 0.830741 |
| [xgboost_classifier + forecast + extreme weather](results/advanced_0_8_xgboost_classifier_forecast_extreme_weather/20261201-023723) | 20 | log_loss | 0.919532 | 0.909339 | 0.865439 | 0.846290 | 0.830582 |
| [xgboost_classifier + forecast + heat](results/advanced_0_8_xgboost_classifier_forecast_heat/20261201-024500) | 20 | log_loss | 0.919787 | 0.910035 | 0.866074 | 0.846681 | 0.831012 |
| [xgboost_classifier + heat](results/advanced_0_8_xgboost_classifier_heat/20261201-011406) | 20 | log_loss | 0.919291 | 0.910084 | 0.864933 | 0.845248 | 0.829718 |
| [xgboost_classifier + weather](results/advanced_0_8_xgboost_classifier_weather/20261114-013919) | 20 | log_loss | 0.920159 | 0.913658 | 0.866848 | 0.847307 | 0.831830 |
| [xgboost_classifier + weather + forecast](results/advanced_0_8_xgboost_classifier_weather_forecast/20261201-042550) | 20 | log_loss | 0.920761 | 0.912274 | 0.867050 | 0.847856 | 0.832221 |
| [xgboost + extreme weather](results/advanced_0_8_xgboost_extreme_weather/20261130-231858) | 20 | rmse | 24.433296 | 24.419004 | 23.932891 | 23.870864 | 23.574959 |
| [xgboost + forecast](results/advanced_0_8_xgboost_forecast/20261201-003708) | 20 | rmse | 24.477675 | 24.495848 | 23.990341 | 23.965877 | 23.695489 |
| [xgboost + forecast + extreme weather](results/advanced_0_8_xgboost_forecast_extreme_weather/20261201-001001) | 20 | rmse | 24.467448 | 24.426537 | 23.963173 | 23.955217 | 23.681965 |
| [xgboost + forecast + heat](results/advanced_0_8_xgboost_forecast_heat/20261201-000729) | 20 | rmse | 24.467924 | 24.439252 | 23.983261 | 23.971810 | 23.701795 |
| [xgboost + heat](results/advanced_0_8_xgboost_heat/20261130-232117) | 20 | rmse | 24.423873 | 24.439671 | 23.944430 | 23.891120 | 23.609910 |
| [xgboost + weather](results/advanced_0_8_xgboost_weather/20261113-233729) | 20 | rmse | 24.469813 | 24.486058 | 24.077068 | 24.065709 | 23.766262 |
| [xgboost + weather + forecast](results/advanced_0_8_xgboost_weather_forecast/20261201-010536) | 20 | rmse | 24.418160 | 24.499521 | 24.088223 | 24.056152 | 23.780652 |

#### Smallest differences by step, task and horizon (same folds for both runs)

| step | task | evaluation | prediction_time | method | variant | arm | contrast | mean | folds_improved | reaches_minimum_gain | reaches_sensitivity_gain | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.7 | delay | exploratory | 0min | lightgbm | recorded_route | forecast |  | -0.103568 | 4 | True | True | [folds](results/advanced_0_7_lightgbm_forecast_recorded_route/20261119-162657/paired_vs_base.csv) |
| 0.7 | delay | exploratory | 1h | xgboost | recorded_route | weather |  | -0.107646 | 4 | True | True | [folds](results/advanced_0_7_xgboost_weather_recorded_route/20261113-212921/paired_vs_base.csv) |
| 0.7 | delay | exploratory | 20min | lightgbm | recorded_route | forecast |  | -0.104656 | 4 | True | True | [folds](results/advanced_0_7_lightgbm_forecast_recorded_route/20261119-162657/paired_vs_base.csv) |
| 0.7 | delay | exploratory | 24h | lightgbm | recorded_route | weather |  | -0.129485 | 4 | True | True | [folds](results/advanced_0_7_lightgbm_weather_recorded_route/20261113-212651/paired_vs_base.csv) |
| 0.7 | delay | exploratory | 6h | lightgbm | recorded_route | railway |  | -0.107571 | 5 | True | True | [folds](results/advanced_0_7_lightgbm_recorded_route/20261113-212642/paired_vs_base.csv) |
| 0.7 | severity | exploratory | 0min | xgboost_classifier | recorded_route | weather |  | -0.004221 | 5 | True | False | [folds](results/advanced_0_7_xgboost_classifier_weather_recorded_route/20261113-213135/paired_vs_base.csv) |
| 0.7 | severity | exploratory | 1h | xgboost_classifier | recorded_route | weather_forecast |  | -0.003349 | 5 | True | False | [folds](results/advanced_0_7_xgboost_classifier_weather_forecast_recorded_route/20261119-163150/paired_vs_base.csv) |
| 0.7 | severity | exploratory | 20min | xgboost_classifier | recorded_route | weather |  | -0.003986 | 5 | True | False | [folds](results/advanced_0_7_xgboost_classifier_weather_recorded_route/20261113-213135/paired_vs_base.csv) |
| 0.7 | severity | exploratory | 24h | lightgbm_classifier | recorded_route | forecast |  | -0.004121 | 5 | True | False | [folds](results/advanced_0_7_lightgbm_classifier_forecast_recorded_route/20261119-162958/paired_vs_base.csv) |
| 0.7 | severity | exploratory | 6h | xgboost_classifier | recorded_route | weather_forecast |  | -0.004022 | 5 | True | False | [folds](results/advanced_0_7_xgboost_classifier_weather_forecast_recorded_route/20261119-163150/paired_vs_base.csv) |
| 0.8 | delay | exploratory | 0min | lightgbm | auto_groups | forecast_extreme_weather |  | -0.413220 | 4 | True | True | [folds](results/advanced_0_8_lightgbm_forecast_extreme_weather_auto_groups/20261201-020539/paired_vs_base.csv) |
| 0.8 | delay | exploratory | 1h | lightgbm | auto_groups | forecast_heat |  | -0.364173 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_forecast_heat_auto_groups/20261201-020909/paired_vs_base.csv) |
| 0.8 | delay | exploratory | 20min | lightgbm | auto_groups | forecast_extreme_weather |  | -0.369455 | 4 | True | True | [folds](results/advanced_0_8_lightgbm_forecast_extreme_weather_auto_groups/20261201-020539/paired_vs_base.csv) |
| 0.8 | delay | exploratory | 24h | lightgbm | auto_groups | forecast_heat |  | -0.290708 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_forecast_heat_auto_groups/20261201-020909/paired_vs_base.csv) |
| 0.8 | delay | exploratory | 6h | lightgbm | auto_groups | forecast_heat |  | -0.378323 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_forecast_heat_auto_groups/20261201-020909/paired_vs_base.csv) |
| 0.8 | delay | nested | 0min | lightgbm | auto_groups | weather |  | -0.429845 | 4 | True | True | [folds](results/advanced_0_8_lightgbm_weather_auto_groups/20261123-235912/paired_vs_base.csv) |
| 0.8 | delay | nested | 1h | lightgbm | auto_groups | weather |  | -0.385901 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_weather_auto_groups/20261123-235912/paired_vs_base.csv) |
| 0.8 | delay | nested | 20min | lightgbm | auto_groups | weather |  | -0.422638 | 4 | True | True | [folds](results/advanced_0_8_lightgbm_weather_auto_groups/20261123-235912/paired_vs_base.csv) |
| 0.8 | delay | nested | 24h | lightgbm | auto_groups | weather |  | -0.246184 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_weather_auto_groups/20261123-235912/paired_vs_base.csv) |
| 0.8 | delay | nested | 6h | lightgbm | auto_groups | forecast |  | -0.393689 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_forecast_auto_groups/20261124-000146/paired_vs_base.csv) |
| 0.8 | severity | exploratory | 0min | lightgbm_classifier | auto_groups | forecast_heat |  | -0.012585 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_classifier_forecast_heat_auto_groups/20261201-044153/paired_vs_base.csv) |
| 0.8 | severity | exploratory | 1h | lightgbm_classifier | auto_groups | heat |  | -0.012026 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_classifier_heat_auto_groups/20261201-023149/paired_vs_base.csv) |
| 0.8 | severity | exploratory | 20min | lightgbm_classifier | auto_groups | forecast_heat |  | -0.013071 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_classifier_forecast_heat_auto_groups/20261201-044153/paired_vs_base.csv) |
| 0.8 | severity | exploratory | 24h | lightgbm_classifier | auto_groups | forecast_heat |  | -0.006970 | 5 | True | False | [folds](results/advanced_0_8_lightgbm_classifier_forecast_heat_auto_groups/20261201-044153/paired_vs_base.csv) |
| 0.8 | severity | exploratory | 6h | lightgbm_classifier | auto_groups | extreme_weather |  | -0.009611 | 5 | True | False | [folds](results/advanced_0_8_lightgbm_classifier_extreme_weather_auto_groups/20261201-022627/paired_vs_base.csv) |
| 0.8 | severity | nested | 0min | xgboost_classifier | auto_groups | weather_forecast |  | -0.017024 | 5 | True | True | [folds](results/advanced_0_8_xgboost_classifier_weather_forecast_auto_groups/20261201-132950/paired_vs_base.csv) |
| 0.8 | severity | nested | 1h | xgboost_classifier | auto_groups | weather_forecast |  | -0.012838 | 5 | True | True | [folds](results/advanced_0_8_xgboost_classifier_weather_forecast_auto_groups/20261201-132950/paired_vs_base.csv) |
| 0.8 | severity | nested | 20min | lightgbm_classifier | auto_groups | weather_forecast |  | -0.015494 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_classifier_weather_forecast_auto_groups/20261124-031730/paired_vs_base.csv) |
| 0.8 | severity | nested | 24h | lightgbm_classifier | auto_groups | weather_forecast |  | -0.007470 | 5 | True | False | [folds](results/advanced_0_8_lightgbm_classifier_weather_forecast_auto_groups/20261124-031730/paired_vs_base.csv) |
| 0.8 | severity | nested | 6h | lightgbm_classifier | auto_groups | railway |  | -0.014266 | 5 | True | True | [folds](results/advanced_0_8_lightgbm_classifier_auto_groups/20261114-040128/paired_vs_base.csv) |
| 1.1 | delay | exploratory | 0min | lightgbm | calendar_cyclic | railway |  | -0.037526 | 4 | False | False | [folds](results/advanced_1_1_lightgbm_calendar_cyclic/20261114-081158/paired_vs_base.csv) |
| 1.1 | delay | exploratory | 1h | lightgbm | calendar_cyclic | railway |  | -0.060085 | 5 | False | False | [folds](results/advanced_1_1_lightgbm_calendar_cyclic/20261114-081158/paired_vs_base.csv) |
| 1.1 | delay | exploratory | 20min | lightgbm | calendar_cyclic | railway |  | -0.037351 | 5 | False | False | [folds](results/advanced_1_1_lightgbm_calendar_cyclic/20261114-081158/paired_vs_base.csv) |
| 1.1 | delay | exploratory | 24h | linear_regression | calendar_combined | railway |  | -0.000006 | 4 | False | False | [folds](results/advanced_1_1_linear_regression_calendar_combined/20261114-081157/paired_vs_base.csv) |
| 1.1 | delay | exploratory | 6h | linear_regression | calendar_combined | railway |  | -0.000003 | 4 | False | False | [folds](results/advanced_1_1_linear_regression_calendar_combined/20261114-081157/paired_vs_base.csv) |
| 1.1 | severity | exploratory | 0min | lightgbm_classifier | calendar_cyclic | railway |  | -0.001720 | 4 | False | False | [folds](results/advanced_1_1_lightgbm_classifier_calendar_cyclic/20261114-081302/paired_vs_base.csv) |
| 1.1 | severity | exploratory | 1h | lightgbm_classifier | calendar_cyclic | railway |  | -0.002585 | 5 | False | False | [folds](results/advanced_1_1_lightgbm_classifier_calendar_cyclic/20261114-081302/paired_vs_base.csv) |
| 1.1 | severity | exploratory | 20min | lightgbm_classifier | calendar_cyclic | railway |  | -0.001793 | 5 | False | False | [folds](results/advanced_1_1_lightgbm_classifier_calendar_cyclic/20261114-081302/paired_vs_base.csv) |
| 1.1 | severity | exploratory | 24h | logistic_regression | calendar_combined | railway |  | +0.000078 | 2 | False | False | [folds](results/advanced_1_1_logistic_regression_calendar_combined/20261114-081202/paired_vs_base.csv) |
| 1.1 | severity | exploratory | 6h | logistic_regression | calendar_combined | railway |  | +0.000043 | 2 | False | False | [folds](results/advanced_1_1_logistic_regression_calendar_combined/20261114-081202/paired_vs_base.csv) |
| 1.2 | delay | exploratory | 0min | lightgbm | minute_of_day | railway |  | -0.049968 | 4 | False | False | [folds](results/advanced_1_2_lightgbm_minute_of_day/20261114-081354/paired_vs_base.csv) |
| 1.2 | delay | exploratory | 1h | lightgbm | minute_of_day | railway |  | -0.041076 | 5 | False | False | [folds](results/advanced_1_2_lightgbm_minute_of_day/20261114-081354/paired_vs_base.csv) |
| 1.2 | delay | exploratory | 20min | linear_regression | day_of_year | railway |  | -0.036690 | 2 | False | False | [folds](results/advanced_1_2_linear_regression_day_of_year/20261114-081338/paired_vs_base.csv) |
| 1.2 | delay | exploratory | 24h | linear_regression | day_of_year | railway |  | -0.043554 | 3 | False | False | [folds](results/advanced_1_2_linear_regression_day_of_year/20261114-081338/paired_vs_base.csv) |
| 1.2 | delay | exploratory | 6h | linear_regression | day_of_year | railway |  | -0.043075 | 2 | False | False | [folds](results/advanced_1_2_linear_regression_day_of_year/20261114-081338/paired_vs_base.csv) |
| 1.2 | severity | exploratory | 0min | lightgbm_classifier | minute_of_day | railway |  | -0.002075 | 4 | False | False | [folds](results/advanced_1_2_lightgbm_classifier_minute_of_day/20261114-081503/paired_vs_base.csv) |
| 1.2 | severity | exploratory | 1h | logistic_regression | day_of_year | railway |  | -0.001733 | 3 | False | False | [folds](results/advanced_1_2_logistic_regression_day_of_year/20261114-081342/paired_vs_base.csv) |
| 1.2 | severity | exploratory | 20min | logistic_regression | day_of_year | railway |  | -0.001853 | 3 | False | False | [folds](results/advanced_1_2_logistic_regression_day_of_year/20261114-081342/paired_vs_base.csv) |
| 1.2 | severity | exploratory | 24h | lightgbm_classifier | minute_of_day | railway |  | -0.001301 | 3 | False | False | [folds](results/advanced_1_2_lightgbm_classifier_minute_of_day/20261114-081503/paired_vs_base.csv) |
| 1.2 | severity | exploratory | 6h | lightgbm_classifier | minute_of_day | railway |  | -0.001252 | 3 | False | False | [folds](results/advanced_1_2_lightgbm_classifier_minute_of_day/20261114-081503/paired_vs_base.csv) |
| 1.3 | delay | exploratory | 0min | lightgbm | route_onehot | railway |  | -0.013491 | 4 | False | False | [folds](results/advanced_1_3_lightgbm_route_onehot/20261114-081530/paired_vs_base.csv) |
| 1.3 | delay | exploratory | 1h | lightgbm | route_onehot | railway |  | -0.015656 | 3 | False | False | [folds](results/advanced_1_3_lightgbm_route_onehot/20261114-081530/paired_vs_base.csv) |
| 1.3 | delay | exploratory | 20min | linear_regression | route_target | railway |  | -0.019671 | 2 | False | False | [folds](results/advanced_1_3_linear_regression_route_target/20261114-081531/paired_vs_base.csv) |
| 1.3 | delay | exploratory | 24h | lightgbm | route_onehot | railway |  | -0.109568 | 5 | True | True | [folds](results/advanced_1_3_lightgbm_route_onehot/20261114-081530/paired_vs_base.csv) |
| 1.3 | delay | exploratory | 6h | lightgbm | route_onehot | railway |  | -0.112356 | 5 | True | True | [folds](results/advanced_1_3_lightgbm_route_onehot/20261114-081530/paired_vs_base.csv) |
| 1.3 | severity | exploratory | 0min | lightgbm_classifier | route_onehot | railway |  | -0.001761 | 5 | False | False | [folds](results/advanced_1_3_lightgbm_classifier_route_onehot/20261114-081650/paired_vs_base.csv) |
| 1.3 | severity | exploratory | 1h | lightgbm_classifier | route_onehot | railway |  | -0.001457 | 4 | False | False | [folds](results/advanced_1_3_lightgbm_classifier_route_onehot/20261114-081650/paired_vs_base.csv) |
| 1.3 | severity | exploratory | 20min | lightgbm_classifier | route_onehot | railway |  | -0.001523 | 4 | False | False | [folds](results/advanced_1_3_lightgbm_classifier_route_onehot/20261114-081650/paired_vs_base.csv) |
| 1.3 | severity | exploratory | 24h | lightgbm_classifier | route_onehot | railway |  | -0.001387 | 3 | False | False | [folds](results/advanced_1_3_lightgbm_classifier_route_onehot/20261114-081650/paired_vs_base.csv) |
| 1.3 | severity | exploratory | 6h | lightgbm_classifier | route_onehot | railway |  | -0.001393 | 3 | False | False | [folds](results/advanced_1_3_lightgbm_classifier_route_onehot/20261114-081650/paired_vs_base.csv) |
| 1.4 | delay | exploratory | 0min | lightgbm | delay_missing | railway |  | -0.005123 | 3 | False | False | [folds](results/advanced_1_4_lightgbm_delay_missing/20261114-081741/paired_vs_base.csv) |
| 1.4 | delay | exploratory | 1h | lightgbm | delay_clipped | railway |  | -0.004195 | 5 | False | False | [folds](results/advanced_1_4_lightgbm_delay_clipped/20261114-081732/paired_vs_base.csv) |
| 1.4 | delay | exploratory | 20min | linear_regression | delay_clipped | railway |  | -0.002789 | 3 | False | False | [folds](results/advanced_1_4_linear_regression_delay_clipped/20261114-081723/paired_vs_base.csv) |
| 1.4 | severity | exploratory | 0min | logistic_regression | delay_bins | railway |  | -0.000137 | 2 | False | False | [folds](results/advanced_1_4_logistic_regression_delay_bins/20261114-081728/paired_vs_base.csv) |
| 1.4 | severity | exploratory | 1h | lightgbm_classifier | delay_missing | railway |  | -0.000599 | 5 | False | False | [folds](results/advanced_1_4_lightgbm_classifier_delay_missing/20261114-081834/paired_vs_base.csv) |
| 1.4 | severity | exploratory | 20min | lightgbm_classifier | delay_missing | railway |  | -0.000106 | 3 | False | False | [folds](results/advanced_1_4_lightgbm_classifier_delay_missing/20261114-081834/paired_vs_base.csv) |
| 1.5 | delay | exploratory | 0min | lightgbm | weather_extremes | weather_forecast |  | -0.140177 | 4 | True | True | [folds](results/advanced_1_5_lightgbm_weather_forecast_weather_extremes/20261119-230148/paired_vs_base.csv) |
| 1.5 | delay | exploratory | 1h | lightgbm | weather_extremes | weather_forecast |  | -0.164510 | 5 | True | True | [folds](results/advanced_1_5_lightgbm_weather_forecast_weather_extremes/20261119-230148/paired_vs_base.csv) |
| 1.5 | delay | exploratory | 20min | lightgbm | weather_extremes | weather_forecast |  | -0.142909 | 3 | True | True | [folds](results/advanced_1_5_lightgbm_weather_forecast_weather_extremes/20261119-230148/paired_vs_base.csv) |
| 1.5 | delay | exploratory | 24h | lightgbm | weather_extremes | forecast |  | -0.152433 | 4 | True | True | [folds](results/advanced_1_5_lightgbm_forecast_weather_extremes/20261119-230148/paired_vs_base.csv) |
| 1.5 | delay | exploratory | 6h | lightgbm | weather_extremes | weather_forecast |  | +0.020806 | 1 | False | False | [folds](results/advanced_1_5_lightgbm_weather_forecast_weather_extremes/20261119-230148/paired_vs_base.csv) |
| 1.5 | severity | exploratory | 0min | lightgbm_classifier | weather_extremes | weather_forecast |  | -0.008511 | 4 | True | False | [folds](results/advanced_1_5_lightgbm_classifier_weather_forecast_weather_extremes/20261119-230300/paired_vs_base.csv) |
| 1.5 | severity | exploratory | 1h | lightgbm_classifier | weather_extremes | weather_forecast |  | -0.009688 | 5 | True | False | [folds](results/advanced_1_5_lightgbm_classifier_weather_forecast_weather_extremes/20261119-230300/paired_vs_base.csv) |
| 1.5 | severity | exploratory | 20min | lightgbm_classifier | weather_extremes | weather_forecast |  | -0.008230 | 4 | True | False | [folds](results/advanced_1_5_lightgbm_classifier_weather_forecast_weather_extremes/20261119-230300/paired_vs_base.csv) |
| 1.5 | severity | exploratory | 24h | lightgbm_classifier | weather_extremes | forecast |  | -0.008232 | 4 | True | False | [folds](results/advanced_1_5_lightgbm_classifier_forecast_weather_extremes/20261119-230258/paired_vs_base.csv) |
| 1.5 | severity | exploratory | 6h | lightgbm_classifier | weather_extremes | weather_forecast |  | -0.000732 | 3 | False | False | [folds](results/advanced_1_5_lightgbm_classifier_weather_forecast_weather_extremes/20261119-230300/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 0min | linear_regression | drop_month | weather_forecast_heat_extreme_weather | full | -0.051927 | 4 | False | False | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_drop_month/20261202-175213/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 0min | lightgbm | add_current_delay | weather_forecast_heat_extreme_weather | timetable-only | -0.920649 | 5 | True | True | [folds](results/advanced_11_8_lightgbm_weather_forecast_heat_extreme_weather_add_current_delay/20261202-181331/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 1h | linear_regression | drop_month | weather_forecast_heat_extreme_weather | full | -0.065639 | 5 | False | False | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_drop_month/20261202-175213/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 1h | linear_regression | add_service_mean_delay_min_28d | weather_forecast_heat_extreme_weather | timetable-only | -0.546769 | 5 | True | True | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_add_service_mean_delay_min_28d/20261202-175047/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 20min | linear_regression | drop_month | weather_forecast_heat_extreme_weather | full | -0.058545 | 5 | False | False | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_drop_month/20261202-175213/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 20min | lightgbm | add_current_delay | weather_forecast_heat_extreme_weather | timetable-only | -0.592039 | 5 | True | True | [folds](results/advanced_11_8_lightgbm_weather_forecast_heat_extreme_weather_add_current_delay/20261202-181331/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 24h | linear_regression | drop_month | weather_forecast_heat_extreme_weather | full | -0.091834 | 5 | False | False | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_drop_month/20261202-175213/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 24h | linear_regression | add_service_mean_delay_min_28d | weather_forecast_heat_extreme_weather | timetable-only | -0.484857 | 5 | True | True | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_add_service_mean_delay_min_28d/20261202-175047/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 6h | linear_regression | drop_month | weather_forecast_heat_extreme_weather | full | -0.068418 | 5 | False | False | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_drop_month/20261202-175213/paired_vs_base.csv) |
| 11.8 | delay | exploratory | 6h | linear_regression | add_service_mean_delay_min_28d | weather_forecast_heat_extreme_weather | timetable-only | -0.550519 | 5 | True | True | [folds](results/advanced_11_8_linear_regression_weather_forecast_heat_extreme_weather_add_service_mean_delay_min_28d/20261202-175047/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 0min | logistic_regression | drop_route_id | weather_forecast_heat_extreme_weather | full | -0.002500 | 4 | False | False | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_drop_route_id/20261202-181019/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 0min | lightgbm_classifier | add_current_delay | weather_forecast_heat_extreme_weather | timetable-only | -0.027326 | 5 | True | True | [folds](results/advanced_11_8_lightgbm_classifier_weather_forecast_heat_extreme_weather_add_current_delay/20261202-182533/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 1h | logistic_regression | drop_route_id | weather_forecast_heat_extreme_weather | full | -0.002730 | 5 | False | False | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_drop_route_id/20261202-181019/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 1h | logistic_regression | add_service_mean_delay_min_28d | weather_forecast_heat_extreme_weather | timetable-only | -0.019929 | 5 | True | True | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_add_service_mean_delay_min_28d/20261202-175234/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 20min | logistic_regression | drop_route_id | weather_forecast_heat_extreme_weather | full | -0.003119 | 5 | True | False | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_drop_route_id/20261202-181019/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 20min | logistic_regression | add_service_mean_delay_min_28d | weather_forecast_heat_extreme_weather | timetable-only | -0.020279 | 5 | True | True | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_add_service_mean_delay_min_28d/20261202-175234/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 24h | logistic_regression | drop_month | weather_forecast_heat_extreme_weather | full | -0.003564 | 4 | True | False | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_drop_month/20261202-181136/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 24h | logistic_regression | add_hour | weather_forecast_heat_extreme_weather | timetable-only | -0.017517 | 5 | True | True | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_add_hour/20261202-175255/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 6h | logistic_regression | drop_group_temperature | weather_forecast_heat_extreme_weather | full | -0.002356 | 5 | False | False | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_drop_group_temperature/20261202-181218/paired_vs_base.csv) |
| 11.8 | severity | exploratory | 6h | logistic_regression | add_service_mean_delay_min_28d | weather_forecast_heat_extreme_weather | timetable-only | -0.019721 | 5 | True | True | [folds](results/advanced_11_8_logistic_regression_weather_forecast_heat_extreme_weather_add_service_mean_delay_min_28d/20261202-175234/paired_vs_base.csv) |
| 2.1 | delay | exploratory | 0min | linear_regression | recent_reliability | railway |  | -0.383250 | 5 | True | True | [folds](results/advanced_2_1_linear_regression_recent_reliability/20261114-082052/paired_vs_base.csv) |
| 2.1 | delay | exploratory | 1h | linear_regression | recent_reliability | railway |  | -0.392831 | 5 | True | True | [folds](results/advanced_2_1_linear_regression_recent_reliability/20261114-082052/paired_vs_base.csv) |
| 2.1 | delay | exploratory | 20min | linear_regression | recent_reliability | railway |  | -0.395945 | 5 | True | True | [folds](results/advanced_2_1_linear_regression_recent_reliability/20261114-082052/paired_vs_base.csv) |
| 2.1 | delay | exploratory | 24h | linear_regression | recent_reliability | railway |  | -0.249050 | 5 | True | True | [folds](results/advanced_2_1_linear_regression_recent_reliability/20261114-082052/paired_vs_base.csv) |
| 2.1 | delay | exploratory | 6h | linear_regression | recent_reliability | railway |  | -0.402704 | 5 | True | True | [folds](results/advanced_2_1_linear_regression_recent_reliability/20261114-082052/paired_vs_base.csv) |
| 2.1 | severity | exploratory | 0min | logistic_regression | recent_reliability | railway |  | -0.014766 | 5 | True | True | [folds](results/advanced_2_1_logistic_regression_recent_reliability/20261114-082058/paired_vs_base.csv) |
| 2.1 | severity | exploratory | 1h | logistic_regression | recent_reliability | railway |  | -0.014679 | 5 | True | True | [folds](results/advanced_2_1_logistic_regression_recent_reliability/20261114-082058/paired_vs_base.csv) |
| 2.1 | severity | exploratory | 20min | logistic_regression | recent_reliability | railway |  | -0.014624 | 5 | True | True | [folds](results/advanced_2_1_logistic_regression_recent_reliability/20261114-082058/paired_vs_base.csv) |
| 2.1 | severity | exploratory | 24h | logistic_regression | recent_reliability | railway |  | -0.008698 | 5 | True | False | [folds](results/advanced_2_1_logistic_regression_recent_reliability/20261114-082058/paired_vs_base.csv) |
| 2.1 | severity | exploratory | 6h | logistic_regression | recent_reliability | railway |  | -0.014694 | 5 | True | True | [folds](results/advanced_2_1_logistic_regression_recent_reliability/20261114-082058/paired_vs_base.csv) |
| 2.2 | delay | exploratory | 0min | lightgbm | planned_timetable | railway |  | -0.117382 | 4 | True | True | [folds](results/advanced_2_2_lightgbm_planned_timetable/20261114-082258/paired_vs_base.csv) |
| 2.2 | delay | exploratory | 1h | lightgbm | planned_timetable | railway |  | -0.118120 | 4 | True | True | [folds](results/advanced_2_2_lightgbm_planned_timetable/20261114-082258/paired_vs_base.csv) |
| 2.2 | delay | exploratory | 20min | lightgbm | planned_timetable | railway |  | -0.126810 | 5 | True | True | [folds](results/advanced_2_2_lightgbm_planned_timetable/20261114-082258/paired_vs_base.csv) |
| 2.2 | delay | exploratory | 24h | lightgbm | planned_timetable | railway |  | -0.207707 | 5 | True | True | [folds](results/advanced_2_2_lightgbm_planned_timetable/20261114-082258/paired_vs_base.csv) |
| 2.2 | delay | exploratory | 6h | lightgbm | planned_timetable | railway |  | -0.223698 | 5 | True | True | [folds](results/advanced_2_2_lightgbm_planned_timetable/20261114-082258/paired_vs_base.csv) |
| 2.2 | severity | exploratory | 0min | logistic_regression | planned_timetable | railway |  | -0.002254 | 3 | False | False | [folds](results/advanced_2_2_logistic_regression_planned_timetable/20261114-082248/paired_vs_base.csv) |
| 2.2 | severity | exploratory | 1h | lightgbm_classifier | planned_timetable | railway |  | -0.002090 | 4 | False | False | [folds](results/advanced_2_2_lightgbm_classifier_planned_timetable/20261114-082412/paired_vs_base.csv) |
| 2.2 | severity | exploratory | 20min | logistic_regression | planned_timetable | railway |  | -0.001681 | 3 | False | False | [folds](results/advanced_2_2_logistic_regression_planned_timetable/20261114-082248/paired_vs_base.csv) |
| 2.2 | severity | exploratory | 24h | lightgbm_classifier | planned_timetable | railway |  | -0.004379 | 4 | True | False | [folds](results/advanced_2_2_lightgbm_classifier_planned_timetable/20261114-082412/paired_vs_base.csv) |
| 2.2 | severity | exploratory | 6h | lightgbm_classifier | planned_timetable | railway |  | -0.004231 | 4 | True | False | [folds](results/advanced_2_2_lightgbm_classifier_planned_timetable/20261114-082412/paired_vs_base.csv) |
| 2.3 | delay | exploratory | 0min | lightgbm | holidays | railway |  | -0.002987 | 3 | False | False | [folds](results/advanced_2_3_lightgbm_holidays/20261114-082433/paired_vs_base.csv) |
| 2.3 | delay | exploratory | 1h | linear_regression | holidays | railway |  | -0.004998 | 3 | False | False | [folds](results/advanced_2_3_linear_regression_holidays/20261114-082417/paired_vs_base.csv) |
| 2.3 | delay | exploratory | 20min | lightgbm | holidays | railway |  | -0.007948 | 2 | False | False | [folds](results/advanced_2_3_lightgbm_holidays/20261114-082433/paired_vs_base.csv) |
| 2.3 | delay | exploratory | 24h | linear_regression | holidays | railway |  | -0.010071 | 3 | False | False | [folds](results/advanced_2_3_linear_regression_holidays/20261114-082417/paired_vs_base.csv) |
| 2.3 | delay | exploratory | 6h | linear_regression | holidays | railway |  | -0.010398 | 3 | False | False | [folds](results/advanced_2_3_linear_regression_holidays/20261114-082417/paired_vs_base.csv) |
| 2.3 | severity | exploratory | 0min | lightgbm_classifier | holidays | railway |  | +0.001639 | 2 | False | False | [folds](results/advanced_2_3_lightgbm_classifier_holidays/20261114-082547/paired_vs_base.csv) |
| 2.3 | severity | exploratory | 1h | lightgbm_classifier | holidays | railway |  | +0.001081 | 3 | False | False | [folds](results/advanced_2_3_lightgbm_classifier_holidays/20261114-082547/paired_vs_base.csv) |
| 2.3 | severity | exploratory | 20min | lightgbm_classifier | holidays | railway |  | +0.001629 | 3 | False | False | [folds](results/advanced_2_3_lightgbm_classifier_holidays/20261114-082547/paired_vs_base.csv) |
| 2.3 | severity | exploratory | 24h | lightgbm_classifier | holidays | railway |  | +0.000274 | 3 | False | False | [folds](results/advanced_2_3_lightgbm_classifier_holidays/20261114-082547/paired_vs_base.csv) |
| 2.3 | severity | exploratory | 6h | lightgbm_classifier | holidays | railway |  | +0.000178 | 2 | False | False | [folds](results/advanced_2_3_lightgbm_classifier_holidays/20261114-082547/paired_vs_base.csv) |
| 2.4 | delay | exploratory | 0min | lightgbm | delay_dynamics | railway |  | -0.043798 | 5 | False | False | [folds](results/advanced_2_4_lightgbm_delay_dynamics/20261114-082600/paired_vs_base.csv) |
| 2.4 | delay | exploratory | 1h | lightgbm | delay_dynamics | railway |  | -0.036659 | 4 | False | False | [folds](results/advanced_2_4_lightgbm_delay_dynamics/20261114-082600/paired_vs_base.csv) |
| 2.4 | delay | exploratory | 20min | lightgbm | delay_dynamics | railway |  | -0.060889 | 5 | False | False | [folds](results/advanced_2_4_lightgbm_delay_dynamics/20261114-082600/paired_vs_base.csv) |
| 2.4 | severity | exploratory | 0min | lightgbm_classifier | delay_dynamics | railway |  | -0.002985 | 5 | False | False | [folds](results/advanced_2_4_lightgbm_classifier_delay_dynamics/20261114-082653/paired_vs_base.csv) |
| 2.4 | severity | exploratory | 1h | lightgbm_classifier | delay_dynamics | railway |  | -0.003230 | 5 | True | False | [folds](results/advanced_2_4_lightgbm_classifier_delay_dynamics/20261114-082653/paired_vs_base.csv) |
| 2.4 | severity | exploratory | 20min | lightgbm_classifier | delay_dynamics | railway |  | -0.002352 | 5 | False | False | [folds](results/advanced_2_4_lightgbm_classifier_delay_dynamics/20261114-082653/paired_vs_base.csv) |
| 2.all | delay | exploratory | 0min | lightgbm | all_groups | railway |  | -0.386688 | 5 | True | True | [folds](results/advanced_2_all_lightgbm_all_groups/20261114-082725/paired_vs_base.csv) |
| 2.all | delay | exploratory | 1h | linear_regression | all_groups | railway |  | -0.333216 | 5 | True | True | [folds](results/advanced_2_all_linear_regression_all_groups/20261114-082701/paired_vs_base.csv) |
| 2.all | delay | exploratory | 20min | lightgbm | all_groups | railway |  | -0.378661 | 5 | True | True | [folds](results/advanced_2_all_lightgbm_all_groups/20261114-082725/paired_vs_base.csv) |
| 2.all | delay | exploratory | 24h | linear_regression | all_groups | railway |  | -0.244677 | 5 | True | True | [folds](results/advanced_2_all_linear_regression_all_groups/20261114-082701/paired_vs_base.csv) |
| 2.all | delay | exploratory | 6h | linear_regression | all_groups | railway |  | -0.382828 | 5 | True | True | [folds](results/advanced_2_all_linear_regression_all_groups/20261114-082701/paired_vs_base.csv) |
| 2.all | severity | exploratory | 0min | lightgbm_classifier | all_groups | railway |  | -0.011990 | 5 | True | True | [folds](results/advanced_2_all_lightgbm_classifier_all_groups/20261114-082910/paired_vs_base.csv) |
| 2.all | severity | exploratory | 1h | lightgbm_classifier | all_groups | railway |  | -0.010606 | 5 | True | True | [folds](results/advanced_2_all_lightgbm_classifier_all_groups/20261114-082910/paired_vs_base.csv) |
| 2.all | severity | exploratory | 20min | lightgbm_classifier | all_groups | railway |  | -0.010677 | 5 | True | True | [folds](results/advanced_2_all_lightgbm_classifier_all_groups/20261114-082910/paired_vs_base.csv) |
| 2.all | severity | exploratory | 24h | lightgbm_classifier | all_groups | railway |  | -0.005692 | 5 | True | False | [folds](results/advanced_2_all_lightgbm_classifier_all_groups/20261114-082910/paired_vs_base.csv) |
| 2.all | severity | exploratory | 6h | logistic_regression | all_groups | railway |  | -0.011190 | 5 | True | True | [folds](results/advanced_2_all_logistic_regression_all_groups/20261114-082717/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 0min | linear_regression | drop_route | forecast | full | -0.037511 | 3 | False | False | [folds](results/advanced_3_1_linear_regression_forecast_drop_route/20261119-230448/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 0min | lightgbm | add_delay | forecast | timetable-only | -0.965828 | 5 | True | True | [folds](results/advanced_3_1_lightgbm_forecast_add_delay/20261119-230606/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 1h | lightgbm | drop_wind | weather_forecast | full | -0.035293 | 4 | False | False | [folds](results/advanced_3_1_lightgbm_weather_forecast_drop_wind/20261119-231606/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 1h | linear_regression | add_recent_reliability | forecast | timetable-only | -0.819301 | 5 | True | True | [folds](results/advanced_3_1_linear_regression_forecast_add_recent_reliability/20261119-230446/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 20min | lightgbm | drop_temperature | weather | full | -0.046254 | 3 | False | False | [folds](results/advanced_3_1_lightgbm_weather_drop_temperature/20261114-083124/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 20min | linear_regression | add_recent_reliability | forecast | timetable-only | -0.812501 | 5 | True | True | [folds](results/advanced_3_1_linear_regression_forecast_add_recent_reliability/20261119-230446/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 24h | lightgbm | drop_precipitation | weather | full | -0.048063 | 5 | False | False | [folds](results/advanced_3_1_lightgbm_weather_drop_precipitation/20261114-083133/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 24h | linear_regression | add_calendar | forecast | timetable-only | -0.560817 | 5 | True | True | [folds](results/advanced_3_1_linear_regression_forecast_add_calendar/20261119-230447/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 6h | linear_regression | drop_temperature | weather_forecast | full | -0.024329 | 5 | False | False | [folds](results/advanced_3_1_linear_regression_weather_forecast_drop_temperature/20261119-231114/paired_vs_base.csv) |
| 3.1 | delay | exploratory | 6h | linear_regression | add_recent_reliability | forecast | timetable-only | -0.767714 | 5 | True | True | [folds](results/advanced_3_1_linear_regression_forecast_add_recent_reliability/20261119-230446/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 0min | lightgbm_classifier | drop_forecast_wind | forecast | full | -0.002161 | 5 | False | False | [folds](results/advanced_3_1_lightgbm_classifier_forecast_drop_forecast_wind/20261119-231316/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 0min | logistic_regression | add_recent_reliability | forecast | timetable-only | -0.032062 | 5 | True | True | [folds](results/advanced_3_1_logistic_regression_forecast_add_recent_reliability/20261119-230507/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 1h | logistic_regression | drop_route | weather_forecast | full | -0.002114 | 4 | False | False | [folds](results/advanced_3_1_logistic_regression_weather_forecast_drop_route/20261119-231237/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 1h | logistic_regression | add_recent_reliability | forecast | timetable-only | -0.031938 | 5 | True | True | [folds](results/advanced_3_1_logistic_regression_forecast_add_recent_reliability/20261119-230507/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 20min | logistic_regression | drop_route | weather | full | -0.002094 | 5 | False | False | [folds](results/advanced_3_1_logistic_regression_weather_drop_route/20261114-082946/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 20min | logistic_regression | add_recent_reliability | forecast | timetable-only | -0.031606 | 5 | True | True | [folds](results/advanced_3_1_logistic_regression_forecast_add_recent_reliability/20261119-230507/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 24h | logistic_regression | drop_temperature | weather_forecast | full | -0.001727 | 5 | False | False | [folds](results/advanced_3_1_logistic_regression_weather_forecast_drop_temperature/20261119-231401/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 24h | logistic_regression | add_recent_reliability | forecast | timetable-only | -0.022182 | 5 | True | True | [folds](results/advanced_3_1_logistic_regression_forecast_add_recent_reliability/20261119-230507/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 6h | logistic_regression | drop_temperature | weather_forecast | full | -0.002252 | 5 | False | False | [folds](results/advanced_3_1_logistic_regression_weather_forecast_drop_temperature/20261119-231401/paired_vs_base.csv) |
| 3.1 | severity | exploratory | 6h | logistic_regression | add_recent_reliability | forecast | timetable-only | -0.030013 | 5 | True | True | [folds](results/advanced_3_1_logistic_regression_forecast_add_recent_reliability/20261119-230507/paired_vs_base.csv) |
| 3.3 | delay | nested | 0min | linear_regression | backward | railway |  | -0.042898 | 3 | False | False | [folds](results/advanced_3_3_linear_regression_backward/20261114-090529/paired_vs_base.csv) |
| 3.3 | delay | nested | 1h | linear_regression | forward | forecast |  | -0.049022 | 3 | False | False | [folds](results/advanced_3_3_linear_regression_forecast_forward/20261120-000533/paired_vs_base.csv) |
| 3.3 | delay | nested | 20min | linear_regression | backward | weather_forecast |  | -0.066757 | 3 | False | False | [folds](results/advanced_3_3_linear_regression_weather_forecast_backward/20261120-001546/paired_vs_base.csv) |
| 3.3 | delay | nested | 24h | linear_regression | forward | weather |  | +0.017868 | 3 | False | False | [folds](results/advanced_3_3_linear_regression_weather_forward/20261114-090701/paired_vs_base.csv) |
| 3.3 | delay | nested | 6h | linear_regression | backward | weather |  | +0.018640 | 1 | False | False | [folds](results/advanced_3_3_linear_regression_weather_backward/20261114-090837/paired_vs_base.csv) |
| 3.3 | severity | nested | 0min | logistic_regression | backward | weather_forecast |  | -0.002717 | 4 | False | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_backward/20261120-005732/paired_vs_base.csv) |
| 3.3 | severity | nested | 1h | logistic_regression | forward | forecast |  | -0.003559 | 5 | True | False | [folds](results/advanced_3_3_logistic_regression_forecast_forward/20261120-001521/paired_vs_base.csv) |
| 3.3 | severity | nested | 20min | logistic_regression | backward | weather_forecast |  | -0.002916 | 4 | False | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_backward/20261120-005732/paired_vs_base.csv) |
| 3.3 | severity | nested | 24h | logistic_regression | backward | weather_forecast |  | -0.002581 | 4 | False | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_backward/20261120-005732/paired_vs_base.csv) |
| 3.3 | severity | nested | 6h | logistic_regression | backward | weather_forecast |  | -0.003516 | 4 | True | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_backward/20261120-005732/paired_vs_base.csv) |
| 3.3 | severity | prespecified | 0min | logistic_regression | l1 | weather_forecast |  | -0.004607 | 5 | True | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_l1/20261120-003435/paired_vs_base.csv) |
| 3.3 | severity | prespecified | 1h | logistic_regression | l1 | weather_forecast |  | -0.005002 | 5 | True | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_l1/20261120-003435/paired_vs_base.csv) |
| 3.3 | severity | prespecified | 20min | logistic_regression | l1 | weather_forecast |  | -0.005063 | 5 | True | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_l1/20261120-003435/paired_vs_base.csv) |
| 3.3 | severity | prespecified | 24h | logistic_regression | l1 | weather_forecast |  | -0.004538 | 5 | True | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_l1/20261120-003435/paired_vs_base.csv) |
| 3.3 | severity | prespecified | 6h | logistic_regression | l1 | weather_forecast |  | -0.005303 | 5 | True | False | [folds](results/advanced_3_3_logistic_regression_weather_forecast_l1/20261120-003435/paired_vs_base.csv) |
| 3.4 | delay | exploratory | 0min | lightgbm | weather_extremes | weather_forecast |  | -0.086510 | 4 | False | False | [folds](results/advanced_3_4_lightgbm_weather_forecast_weather_extremes/20261120-005816/paired_vs_base.csv) |
| 3.4 | delay | exploratory | 1h | lightgbm | weather_extremes | weather_forecast |  | -0.070507 | 3 | False | False | [folds](results/advanced_3_4_lightgbm_weather_forecast_weather_extremes/20261120-005816/paired_vs_base.csv) |
| 3.4 | delay | exploratory | 20min | lightgbm | weather_extremes | weather_forecast |  | -0.109324 | 4 | True | True | [folds](results/advanced_3_4_lightgbm_weather_forecast_weather_extremes/20261120-005816/paired_vs_base.csv) |
| 3.4 | delay | exploratory | 24h | lightgbm | weather_extremes | weather_forecast |  | -0.110163 | 2 | True | True | [folds](results/advanced_3_4_lightgbm_weather_forecast_weather_extremes/20261120-005816/paired_vs_base.csv) |
| 3.4 | delay | exploratory | 6h | lightgbm | temperature | weather |  | -0.016882 | 4 | False | False | [folds](results/advanced_3_4_lightgbm_weather_temperature/20261114-092933/paired_vs_base.csv) |
| 3.4 | severity | exploratory | 0min | lightgbm_classifier | weather_extremes | weather_forecast |  | -0.004705 | 5 | True | False | [folds](results/advanced_3_4_lightgbm_classifier_weather_forecast_weather_extremes/20261120-010259/paired_vs_base.csv) |
| 3.4 | severity | exploratory | 1h | lightgbm_classifier | weather_extremes | weather_forecast |  | -0.003031 | 4 | True | False | [folds](results/advanced_3_4_lightgbm_classifier_weather_forecast_weather_extremes/20261120-010259/paired_vs_base.csv) |
| 3.4 | severity | exploratory | 20min | lightgbm_classifier | weather_extremes | weather_forecast |  | -0.003736 | 5 | True | False | [folds](results/advanced_3_4_lightgbm_classifier_weather_forecast_weather_extremes/20261120-010259/paired_vs_base.csv) |
| 3.4 | severity | exploratory | 24h | lightgbm_classifier | temperature | weather_forecast |  | -0.002603 | 4 | False | False | [folds](results/advanced_3_4_lightgbm_classifier_weather_forecast_temperature/20261120-010128/paired_vs_base.csv) |
| 3.4 | severity | exploratory | 6h | lightgbm_classifier | temperature | weather_forecast |  | -0.001155 | 4 | False | False | [folds](results/advanced_3_4_lightgbm_classifier_weather_forecast_temperature/20261120-010128/paired_vs_base.csv) |
| 4.1 | severity | exploratory | 0min | lightgbm_classifier | cancellation_then_class | weather |  | +0.000105 | 2 | False | False | [folds](results/advanced_4_1_lightgbm_classifier_weather_cancellation_then_class/20261114-093418/paired_vs_base.csv) |
| 4.1 | severity | exploratory | 1h | lightgbm_classifier | cancellation_then_class | weather_forecast |  | -0.000701 | 4 | False | False | [folds](results/advanced_4_1_lightgbm_classifier_weather_forecast_cancellation_then_class/20261120-010548/paired_vs_base.csv) |
| 4.1 | severity | exploratory | 20min | lightgbm_classifier | cancellation_then_class | weather |  | -0.000312 | 2 | False | False | [folds](results/advanced_4_1_lightgbm_classifier_weather_cancellation_then_class/20261114-093418/paired_vs_base.csv) |
| 4.1 | severity | exploratory | 24h | lightgbm_classifier | cancellation_then_class | forecast |  | -0.000758 | 3 | False | False | [folds](results/advanced_4_1_lightgbm_classifier_forecast_cancellation_then_class/20261120-010459/paired_vs_base.csv) |
| 4.1 | severity | exploratory | 6h | lightgbm_classifier | cancellation_then_class | forecast |  | +0.000054 | 2 | False | False | [folds](results/advanced_4_1_lightgbm_classifier_forecast_cancellation_then_class/20261120-010459/paired_vs_base.csv) |
| 4.2 | severity | exploratory | 0min | quantile_forest_severity |  | weather_forecast |  | +0.025696 | 0 | False | False | [folds](results/advanced_4_2_quantile_forest_severity_weather_forecast/20261120-013315/paired_vs_base.csv) |
| 4.2 | severity | exploratory | 1h | quantile_forest_severity |  | weather_forecast |  | +0.021421 | 0 | False | False | [folds](results/advanced_4_2_quantile_forest_severity_weather_forecast/20261120-013315/paired_vs_base.csv) |
| 4.2 | severity | exploratory | 20min | quantile_forest_severity |  | weather_forecast |  | +0.022344 | 0 | False | False | [folds](results/advanced_4_2_quantile_forest_severity_weather_forecast/20261120-013315/paired_vs_base.csv) |
| 4.2 | severity | exploratory | 24h | quantile_forest_severity |  | weather |  | +0.021106 | 0 | False | False | [folds](results/advanced_4_2_quantile_forest_severity_weather/20261114-222012/paired_vs_base.csv) |
| 4.2 | severity | exploratory | 6h | quantile_forest_severity |  | weather |  | +0.027903 | 0 | False | False | [folds](results/advanced_4_2_quantile_forest_severity_weather/20261114-222012/paired_vs_base.csv) |
| 4.3 | severity | exploratory | 0min | lightgbm_classifier | cancellation_then_ordinal | weather |  | +0.001280 | 1 | False | False | [folds](results/advanced_4_3_lightgbm_classifier_weather_cancellation_then_ordinal/20261114-093557/paired_vs_base.csv) |
| 4.3 | severity | exploratory | 1h | lightgbm_classifier | cancellation_then_ordinal | weather_forecast |  | +0.000853 | 1 | False | False | [folds](results/advanced_4_3_lightgbm_classifier_weather_forecast_cancellation_then_ordinal/20261120-010802/paired_vs_base.csv) |
| 4.3 | severity | exploratory | 20min | lightgbm_classifier | cancellation_then_ordinal | weather |  | +0.000391 | 2 | False | False | [folds](results/advanced_4_3_lightgbm_classifier_weather_cancellation_then_ordinal/20261114-093557/paired_vs_base.csv) |
| 4.3 | severity | exploratory | 24h | lightgbm_classifier | cancellation_then_ordinal | forecast_heat |  | -0.000017 | 3 | False | False | [folds](results/advanced_4_3_lightgbm_classifier_forecast_heat_cancellation_then_ordinal/20261201-070631/paired_vs_base.csv) |
| 4.3 | severity | exploratory | 6h | lightgbm_classifier | cancellation_then_ordinal | forecast |  | +0.001407 | 0 | False | False | [folds](results/advanced_4_3_lightgbm_classifier_forecast_cancellation_then_ordinal/20261120-010724/paired_vs_base.csv) |
| 4.4 | delay | exploratory | 0min | lightgbm | mixture_of_experts | forecast_heat |  | -0.066637 | 4 | False | False | [folds](results/advanced_4_4_lightgbm_forecast_heat_mixture_of_experts/20261201-071021/paired_vs_base.csv) |
| 4.4 | delay | exploratory | 1h | lightgbm | mixture_of_experts | heat |  | -0.091570 | 4 | False | False | [folds](results/advanced_4_4_lightgbm_heat_mixture_of_experts/20261201-070814/paired_vs_base.csv) |
| 4.4 | delay | exploratory | 20min | lightgbm | mixture_of_experts | weather_forecast |  | -0.051201 | 4 | False | False | [folds](results/advanced_4_4_lightgbm_weather_forecast_mixture_of_experts/20261120-010933/paired_vs_base.csv) |
| 4.4 | delay | exploratory | 24h | lightgbm | mixture_of_experts | forecast_extreme_weather |  | -0.055783 | 3 | False | False | [folds](results/advanced_4_4_lightgbm_forecast_extreme_weather_mixture_of_experts/20261201-071133/paired_vs_base.csv) |
| 4.4 | delay | exploratory | 6h | lightgbm | mixture_of_experts | extreme_weather |  | -0.043037 | 5 | False | False | [folds](results/advanced_4_4_lightgbm_extreme_weather_mixture_of_experts/20261201-070955/paired_vs_base.csv) |
| 4.5 | delay | exploratory | 0min | lightgbm | change_then_level | weather_forecast |  | +0.003545 | 3 | False | False | [folds](results/advanced_4_5_lightgbm_weather_forecast_change_then_level/20261120-010956/paired_vs_base.csv) |
| 4.5 | delay | exploratory | 1h | lightgbm | change_then_level | heat |  | -0.011535 | 2 | False | False | [folds](results/advanced_4_5_lightgbm_heat_change_then_level/20261201-071044/paired_vs_base.csv) |
| 4.5 | delay | exploratory | 20min | lightgbm | change_then_level | weather_forecast |  | +0.005027 | 2 | False | False | [folds](results/advanced_4_5_lightgbm_weather_forecast_change_then_level/20261120-010956/paired_vs_base.csv) |
| 5.1 | delay | exploratory | 0min | lightgbm | plus_catboost | weather |  | -0.063649 | 4 | False | False | [folds](results/advanced_5_1_lightgbm_weather_plus_catboost/20261115-055728/paired_vs_base.csv) |
| 5.1 | delay | exploratory | 1h | lightgbm | plus_linear | weather |  | -0.104592 | 3 | True | True | [folds](results/advanced_5_1_lightgbm_weather_plus_linear/20261115-055728/paired_vs_base.csv) |
| 5.1 | delay | exploratory | 20min | lightgbm | plus_linear | weather |  | -0.076194 | 3 | False | False | [folds](results/advanced_5_1_lightgbm_weather_plus_linear/20261115-055728/paired_vs_base.csv) |
| 5.1 | delay | exploratory | 24h | lightgbm | plus_linear | weather_forecast |  | -0.027705 | 4 | False | False | [folds](results/advanced_5_1_lightgbm_weather_forecast_plus_linear/20261120-015920/paired_vs_base.csv) |
| 5.1 | delay | exploratory | 6h | lightgbm | plus_linear | weather_forecast |  | -0.034312 | 4 | False | False | [folds](results/advanced_5_1_lightgbm_weather_forecast_plus_linear/20261120-015920/paired_vs_base.csv) |
| 5.1 | severity | exploratory | 0min | lightgbm_classifier | plus_catboost | weather |  | -0.003296 | 4 | True | False | [folds](results/advanced_5_1_lightgbm_classifier_weather_plus_catboost/20261115-055729/paired_vs_base.csv) |
| 5.1 | severity | exploratory | 1h | lightgbm_classifier | plus_catboost | weather |  | -0.003655 | 5 | True | False | [folds](results/advanced_5_1_lightgbm_classifier_weather_plus_catboost/20261115-055729/paired_vs_base.csv) |
| 5.1 | severity | exploratory | 20min | lightgbm_classifier | plus_catboost | weather |  | -0.004283 | 5 | True | False | [folds](results/advanced_5_1_lightgbm_classifier_weather_plus_catboost/20261115-055729/paired_vs_base.csv) |
| 5.1 | severity | exploratory | 24h | lightgbm_classifier | geometric | heat |  | -0.001314 | 4 | False | False | [folds](results/advanced_5_1_lightgbm_classifier_heat_geometric/20261201-080217/paired_vs_base.csv) |
| 5.1 | severity | exploratory | 6h | lightgbm_classifier | geometric | heat |  | -0.000826 | 3 | False | False | [folds](results/advanced_5_1_lightgbm_classifier_heat_geometric/20261201-080217/paired_vs_base.csv) |
| 5.2 | delay | exploratory | 0min | xgboost | top5_flat | railway |  | -0.044814 | 5 | False | False | [folds](results/advanced_5_2_xgboost_top5_flat/20261115-055915/paired_vs_base.csv) |
| 5.2 | delay | exploratory | 1h | xgboost | top5_flat | weather_forecast |  | -0.121145 | 5 | True | True | [folds](results/advanced_5_2_xgboost_weather_forecast_top5_flat/20261120-020725/paired_vs_base.csv) |
| 5.2 | delay | exploratory | 20min | lightgbm | top5_flat | forecast |  | -0.057763 | 5 | False | False | [folds](results/advanced_5_2_lightgbm_forecast_top5_flat/20261120-020115/paired_vs_base.csv) |
| 5.2 | delay | exploratory | 24h | lightgbm | top5_flat | forecast |  | -0.135763 | 5 | True | True | [folds](results/advanced_5_2_lightgbm_forecast_top5_flat/20261120-020115/paired_vs_base.csv) |
| 5.2 | delay | exploratory | 6h | lightgbm | seeds | railway |  | -0.037025 | 4 | False | False | [folds](results/advanced_5_2_lightgbm_seeds/20261115-055922/paired_vs_base.csv) |
| 5.2 | delay | nested | 0min | lightgbm | top5_nested | weather |  | -0.097550 | 4 | False | False | [folds](results/advanced_5_2_lightgbm_weather_top5_nested/20261115-060105/paired_vs_base.csv) |
| 5.2 | delay | nested | 1h | lightgbm | top5_nested | weather_forecast |  | -0.063314 | 5 | False | False | [folds](results/advanced_5_2_lightgbm_weather_forecast_top5_nested/20261120-020049/paired_vs_base.csv) |
| 5.2 | delay | nested | 20min | lightgbm | top5_nested | forecast |  | -0.090016 | 5 | False | False | [folds](results/advanced_5_2_lightgbm_forecast_top5_nested/20261120-020024/paired_vs_base.csv) |
| 5.2 | delay | nested | 24h | lightgbm | top5_nested | forecast |  | -0.082676 | 5 | False | False | [folds](results/advanced_5_2_lightgbm_forecast_top5_nested/20261120-020024/paired_vs_base.csv) |
| 5.2 | delay | nested | 6h | lightgbm | top5_nested | forecast |  | -0.111321 | 5 | True | True | [folds](results/advanced_5_2_lightgbm_forecast_top5_nested/20261120-020024/paired_vs_base.csv) |
| 5.2 | severity | exploratory | 0min | xgboost_classifier | top5_flat | railway |  | -0.002645 | 5 | False | False | [folds](results/advanced_5_2_xgboost_classifier_top5_flat/20261115-060637/paired_vs_base.csv) |
| 5.2 | severity | exploratory | 1h | lightgbm_classifier | top5_flat | railway |  | -0.002322 | 5 | False | False | [folds](results/advanced_5_2_lightgbm_classifier_top5_flat/20261115-060209/paired_vs_base.csv) |
| 5.2 | severity | exploratory | 20min | xgboost_classifier | top5_flat | weather_forecast |  | -0.003514 | 5 | True | False | [folds](results/advanced_5_2_xgboost_classifier_weather_forecast_top5_flat/20261120-022017/paired_vs_base.csv) |
| 5.2 | severity | exploratory | 24h | lightgbm_classifier | top5_flat | forecast |  | -0.005712 | 5 | True | False | [folds](results/advanced_5_2_lightgbm_classifier_forecast_top5_flat/20261120-020724/paired_vs_base.csv) |
| 5.2 | severity | exploratory | 6h | lightgbm_classifier | top5_flat | weather |  | -0.001888 | 5 | False | False | [folds](results/advanced_5_2_lightgbm_classifier_weather_top5_flat/20261115-060817/paired_vs_base.csv) |
| 5.2 | severity | nested | 0min | lightgbm_classifier | top5_nested | railway |  | -0.004957 | 5 | True | False | [folds](results/advanced_5_2_lightgbm_classifier_top5_nested/20261115-055934/paired_vs_base.csv) |
| 5.2 | severity | nested | 1h | lightgbm_classifier | top5_nested | railway |  | -0.002698 | 5 | False | False | [folds](results/advanced_5_2_lightgbm_classifier_top5_nested/20261115-055934/paired_vs_base.csv) |
| 5.2 | severity | nested | 20min | xgboost_classifier | top5_nested | railway |  | -0.001477 | 5 | False | False | [folds](results/advanced_5_2_xgboost_classifier_top5_nested/20261115-060637/paired_vs_base.csv) |
| 5.2 | severity | nested | 24h | lightgbm_classifier | top5_nested | railway |  | -0.003319 | 5 | True | False | [folds](results/advanced_5_2_lightgbm_classifier_top5_nested/20261115-055934/paired_vs_base.csv) |
| 5.2 | severity | nested | 6h | lightgbm_classifier | top5_nested | railway |  | -0.003799 | 5 | True | False | [folds](results/advanced_5_2_lightgbm_classifier_top5_nested/20261115-055934/paired_vs_base.csv) |
| 5.3 | delay | exploratory | 0min | lightgbm | greedy | weather |  | -0.036564 | 4 | False | False | [folds](results/advanced_5_3_lightgbm_weather_greedy/20261115-061906/paired_vs_base.csv) |
| 5.3 | delay | exploratory | 1h | lightgbm | greedy | weather |  | -0.100464 | 4 | True | True | [folds](results/advanced_5_3_lightgbm_weather_greedy/20261115-061906/paired_vs_base.csv) |
| 5.3 | delay | exploratory | 20min | lightgbm | greedy | weather |  | -0.071008 | 4 | False | False | [folds](results/advanced_5_3_lightgbm_weather_greedy/20261115-061906/paired_vs_base.csv) |
| 5.3 | delay | exploratory | 24h | lightgbm | greedy | weather_forecast |  | -0.034836 | 4 | False | False | [folds](results/advanced_5_3_lightgbm_weather_forecast_greedy/20261120-022421/paired_vs_base.csv) |
| 5.3 | delay | exploratory | 6h | lightgbm | greedy | weather |  | -0.015177 | 2 | False | False | [folds](results/advanced_5_3_lightgbm_weather_greedy/20261115-061906/paired_vs_base.csv) |
| 5.3 | severity | exploratory | 0min | lightgbm_classifier | greedy | weather |  | -0.002335 | 4 | False | False | [folds](results/advanced_5_3_lightgbm_classifier_weather_greedy/20261115-063353/paired_vs_base.csv) |
| 5.3 | severity | exploratory | 1h | lightgbm_classifier | greedy | weather_forecast |  | -0.003104 | 5 | True | False | [folds](results/advanced_5_3_lightgbm_classifier_weather_forecast_greedy/20261120-024405/paired_vs_base.csv) |
| 5.3 | severity | exploratory | 20min | lightgbm_classifier | greedy | weather_forecast |  | -0.003592 | 5 | True | False | [folds](results/advanced_5_3_lightgbm_classifier_weather_forecast_greedy/20261120-024405/paired_vs_base.csv) |
| 5.3 | severity | exploratory | 24h | lightgbm_classifier | greedy | heat |  | -0.000988 | 4 | False | False | [folds](results/advanced_5_3_lightgbm_classifier_heat_greedy/20261201-072523/paired_vs_base.csv) |
| 5.3 | severity | exploratory | 6h | lightgbm_classifier | greedy | heat |  | -0.000443 | 3 | False | False | [folds](results/advanced_5_3_lightgbm_classifier_heat_greedy/20261201-072523/paired_vs_base.csv) |
| 5.4 | delay | exploratory | 0min | lightgbm | stack | weather |  | -0.037648 | 4 | False | False | [folds](results/advanced_5_4_lightgbm_weather_stack/20261115-063702/paired_vs_base.csv) |
| 5.4 | delay | exploratory | 1h | lightgbm | stack | weather |  | -0.118885 | 4 | True | True | [folds](results/advanced_5_4_lightgbm_weather_stack/20261115-063702/paired_vs_base.csv) |
| 5.4 | delay | exploratory | 20min | lightgbm | stack | weather |  | -0.082396 | 4 | False | False | [folds](results/advanced_5_4_lightgbm_weather_stack/20261115-063702/paired_vs_base.csv) |
| 5.4 | delay | exploratory | 24h | lightgbm | stack | forecast_heat |  | -0.050495 | 4 | False | False | [folds](results/advanced_5_4_lightgbm_forecast_heat_stack/20261201-075802/paired_vs_base.csv) |
| 5.4 | delay | exploratory | 6h | lightgbm | stack | weather_forecast |  | -0.010000 | 3 | False | False | [folds](results/advanced_5_4_lightgbm_weather_forecast_stack/20261120-024808/paired_vs_base.csv) |
| 5.4 | severity | exploratory | 0min | lightgbm_classifier | stack | weather |  | +0.000477 | 3 | False | False | [folds](results/advanced_5_4_lightgbm_classifier_weather_stack/20261115-065142/paired_vs_base.csv) |
| 5.4 | severity | exploratory | 1h | lightgbm_classifier | stack | forecast_heat |  | -0.000264 | 3 | False | False | [folds](results/advanced_5_4_lightgbm_classifier_forecast_heat_stack/20261201-081648/paired_vs_base.csv) |
| 5.4 | severity | exploratory | 20min | lightgbm_classifier | stack | weather_forecast |  | -0.001453 | 3 | False | False | [folds](results/advanced_5_4_lightgbm_classifier_weather_forecast_stack/20261120-030753/paired_vs_base.csv) |
| 5.4 | severity | exploratory | 24h | lightgbm_classifier | stack | heat |  | +0.001540 | 0 | False | False | [folds](results/advanced_5_4_lightgbm_classifier_heat_stack/20261201-075530/paired_vs_base.csv) |
| 5.4 | severity | exploratory | 6h | lightgbm_classifier | stack | weather |  | +0.002416 | 2 | False | False | [folds](results/advanced_5_4_lightgbm_classifier_weather_stack/20261115-065142/paired_vs_base.csv) |
| 6.1 | delay | nested | 0min | catboost |  | weather |  | -0.016223 | 3 | False | False | [folds](results/advanced_6_1_catboost_weather/20261114-122923/paired_vs_base.csv) |
| 6.1 | delay | nested | 1h | catboost |  | weather |  | -0.111373 | 5 | True | True | [folds](results/advanced_6_1_catboost_weather/20261114-122923/paired_vs_base.csv) |
| 6.1 | delay | nested | 20min | catboost |  | railway |  | +0.012945 | 2 | False | False | [folds](results/advanced_6_1_catboost/20261114-113030/paired_vs_base.csv) |
| 6.1 | delay | nested | 24h | catboost |  | weather |  | -0.034199 | 3 | False | False | [folds](results/advanced_6_1_catboost_weather/20261114-122923/paired_vs_base.csv) |
| 6.1 | delay | nested | 6h | catboost |  | weather |  | -0.029309 | 4 | False | False | [folds](results/advanced_6_1_catboost_weather/20261114-122923/paired_vs_base.csv) |
| 6.1 | severity | nested | 0min | catboost_classifier |  | weather |  | -0.000027 | 3 | False | False | [folds](results/advanced_6_1_catboost_classifier_weather/20261115-055718/paired_vs_base.csv) |
| 6.1 | severity | nested | 1h | catboost_classifier |  | weather |  | +0.000227 | 3 | False | False | [folds](results/advanced_6_1_catboost_classifier_weather/20261115-055718/paired_vs_base.csv) |
| 6.1 | severity | nested | 20min | catboost_classifier |  | weather |  | +0.001187 | 2 | False | False | [folds](results/advanced_6_1_catboost_classifier_weather/20261115-055718/paired_vs_base.csv) |
| 6.1 | severity | nested | 24h | catboost_classifier |  | weather |  | +0.000487 | 3 | False | False | [folds](results/advanced_6_1_catboost_classifier_weather/20261115-055718/paired_vs_base.csv) |
| 6.1 | severity | nested | 6h | catboost_classifier |  | weather |  | +0.000960 | 1 | False | False | [folds](results/advanced_6_1_catboost_classifier_weather/20261115-055718/paired_vs_base.csv) |
| 6.2 | severity | nested | 0min | lightgbm_classifier | temperature | railway |  | -0.000581 | 4 | False | False | [folds](results/advanced_6_2_lightgbm_classifier_temperature/20261115-065325/paired_vs_base.csv) |
| 6.2 | severity | nested | 1h | lightgbm_classifier | temperature | weather |  | -0.000378 | 4 | False | False | [folds](results/advanced_6_2_lightgbm_classifier_weather_temperature/20261115-065502/paired_vs_base.csv) |
| 6.2 | severity | nested | 20min | lightgbm_classifier | temperature | railway |  | -0.000366 | 3 | False | False | [folds](results/advanced_6_2_lightgbm_classifier_temperature/20261115-065325/paired_vs_base.csv) |
| 6.2 | severity | nested | 24h | lightgbm_classifier | temperature | railway |  | -0.000196 | 4 | False | False | [folds](results/advanced_6_2_lightgbm_classifier_temperature/20261115-065325/paired_vs_base.csv) |
| 6.2 | severity | nested | 6h | catboost_classifier | temperature | railway |  | -0.000459 | 4 | False | False | [folds](results/advanced_6_2_catboost_classifier_temperature/20261115-072723/paired_vs_base.csv) |
| 6.3 | delay | nested | 0min | ebm |  | railway |  | +0.154187 | 0 | False | False | [folds](results/advanced_6_3_ebm/20261114-162523/paired_vs_base.csv) |
| 6.3 | delay | nested | 1h | ebm |  | railway |  | +0.214240 | 1 | False | False | [folds](results/advanced_6_3_ebm/20261114-162523/paired_vs_base.csv) |
| 6.3 | delay | nested | 20min | ebm |  | railway |  | +0.257095 | 1 | False | False | [folds](results/advanced_6_3_ebm/20261114-162523/paired_vs_base.csv) |
| 6.3 | delay | nested | 24h | ebm |  | railway |  | +0.112140 | 0 | False | False | [folds](results/advanced_6_3_ebm/20261114-162523/paired_vs_base.csv) |
| 6.3 | delay | nested | 6h | ebm |  | railway |  | +0.086063 | 1 | False | False | [folds](results/advanced_6_3_ebm/20261114-162523/paired_vs_base.csv) |
| 6.3 | severity | nested | 0min | ebm_classifier |  | railway |  | +0.009253 | 0 | False | False | [folds](results/advanced_6_3_ebm_classifier/20261114-162949/paired_vs_base.csv) |
| 6.3 | severity | nested | 1h | ebm_classifier |  | railway |  | +0.011103 | 0 | False | False | [folds](results/advanced_6_3_ebm_classifier/20261114-162949/paired_vs_base.csv) |
| 6.3 | severity | nested | 20min | ebm_classifier |  | railway |  | +0.015673 | 0 | False | False | [folds](results/advanced_6_3_ebm_classifier/20261114-162949/paired_vs_base.csv) |
| 6.3 | severity | nested | 24h | ebm_classifier |  | railway |  | +0.010166 | 0 | False | False | [folds](results/advanced_6_3_ebm_classifier/20261114-162949/paired_vs_base.csv) |
| 6.3 | severity | nested | 6h | ebm_classifier |  | railway |  | +0.009921 | 0 | False | False | [folds](results/advanced_6_3_ebm_classifier/20261114-162949/paired_vs_base.csv) |
| 6.5 | delay | nested | 0min | ngboost |  | railway |  | -0.016746 | 2 | False | False | [folds](results/advanced_6_5_ngboost/20261114-220700/paired_vs_base.csv) |
| 6.5 | delay | nested | 1h | ngboost |  | forecast |  | -0.020427 | 3 | False | False | [folds](results/advanced_6_5_ngboost_forecast/20261120-015138/paired_vs_base.csv) |
| 6.5 | delay | nested | 20min | ngboost |  | railway |  | +0.032981 | 3 | False | False | [folds](results/advanced_6_5_ngboost/20261114-220700/paired_vs_base.csv) |
| 6.5 | delay | nested | 24h | ngboost |  | forecast |  | +0.024547 | 3 | False | False | [folds](results/advanced_6_5_ngboost_forecast/20261120-015138/paired_vs_base.csv) |
| 6.5 | delay | nested | 6h | ngboost |  | forecast |  | -0.037456 | 4 | False | False | [folds](results/advanced_6_5_ngboost_forecast/20261120-015138/paired_vs_base.csv) |
| 6.6 | delay | exploratory | 0min | lightgbm | log_shift | weather_forecast |  | +0.072627 | 2 | False | False | [folds](results/advanced_6_6_lightgbm_weather_forecast_log_shift/20261120-032330/paired_vs_base.csv) |
| 6.6 | delay | exploratory | 1h | lightgbm | log_shift | weather |  | +0.047583 | 2 | False | False | [folds](results/advanced_6_6_lightgbm_weather_log_shift/20261114-163707/paired_vs_base.csv) |
| 6.6 | delay | exploratory | 20min | lightgbm | log_shift | weather |  | +0.056928 | 2 | False | False | [folds](results/advanced_6_6_lightgbm_weather_log_shift/20261114-163707/paired_vs_base.csv) |
| 6.6 | delay | exploratory | 24h | lightgbm | log_shift | forecast |  | +0.059750 | 2 | False | False | [folds](results/advanced_6_6_lightgbm_forecast_log_shift/20261120-032326/paired_vs_base.csv) |
| 6.6 | delay | exploratory | 6h | lightgbm | log_shift | railway |  | +0.204537 | 0 | False | False | [folds](results/advanced_6_6_lightgbm_log_shift/20261114-163652/paired_vs_base.csv) |
| 7.1 | delay | exploratory | 0min | mlp |  | heat |  | +0.433665 | 0 | False | False | [folds](results/advanced_7_1_mlp_heat/20261201-000657/paired_vs_base.csv) |
| 7.1 | delay | exploratory | 1h | mlp |  | heat |  | +0.383445 | 1 | False | False | [folds](results/advanced_7_1_mlp_heat/20261201-000657/paired_vs_base.csv) |
| 7.1 | delay | exploratory | 20min | mlp |  | heat |  | +0.618548 | 0 | False | False | [folds](results/advanced_7_1_mlp_heat/20261201-000657/paired_vs_base.csv) |
| 7.1 | delay | exploratory | 24h | mlp |  | heat |  | +0.420852 | 0 | False | False | [folds](results/advanced_7_1_mlp_heat/20261201-000657/paired_vs_base.csv) |
| 7.1 | delay | exploratory | 6h | mlp |  | heat |  | +0.411944 | 0 | False | False | [folds](results/advanced_7_1_mlp_heat/20261201-000657/paired_vs_base.csv) |
| 7.1 | delay | nested | 0min | mlp |  | railway |  | +0.425626 | 0 | False | False | [folds](results/advanced_7_1_mlp/20261114-165121/paired_vs_base.csv) |
| 7.1 | delay | nested | 1h | mlp |  | railway |  | +0.349914 | 0 | False | False | [folds](results/advanced_7_1_mlp/20261114-165121/paired_vs_base.csv) |
| 7.1 | delay | nested | 20min | mlp |  | railway |  | +0.437380 | 0 | False | False | [folds](results/advanced_7_1_mlp/20261114-165121/paired_vs_base.csv) |
| 7.1 | delay | nested | 24h | mlp |  | railway |  | +0.461818 | 0 | False | False | [folds](results/advanced_7_1_mlp/20261114-165121/paired_vs_base.csv) |
| 7.1 | delay | nested | 6h | mlp |  | railway |  | +0.380262 | 0 | False | False | [folds](results/advanced_7_1_mlp/20261114-165121/paired_vs_base.csv) |
| 7.1 | severity | exploratory | 0min | mlp_classifier |  | heat |  | +0.009465 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier_heat/20261201-000756/paired_vs_base.csv) |
| 7.1 | severity | exploratory | 1h | mlp_classifier |  | heat |  | +0.013703 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier_heat/20261201-000756/paired_vs_base.csv) |
| 7.1 | severity | exploratory | 20min | mlp_classifier |  | extreme_weather |  | +0.014430 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier_extreme_weather/20261201-000715/paired_vs_base.csv) |
| 7.1 | severity | exploratory | 24h | mlp_classifier |  | heat |  | +0.018716 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier_heat/20261201-000756/paired_vs_base.csv) |
| 7.1 | severity | exploratory | 6h | mlp_classifier |  | heat |  | +0.013153 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier_heat/20261201-000756/paired_vs_base.csv) |
| 7.1 | severity | nested | 0min | mlp_classifier |  | railway |  | +0.012711 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier/20261114-165118/paired_vs_base.csv) |
| 7.1 | severity | nested | 1h | mlp_classifier |  | railway |  | +0.015032 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier/20261114-165118/paired_vs_base.csv) |
| 7.1 | severity | nested | 20min | mlp_classifier |  | railway |  | +0.017340 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier/20261114-165118/paired_vs_base.csv) |
| 7.1 | severity | nested | 24h | mlp_classifier |  | railway |  | +0.016576 | 1 | False | False | [folds](results/advanced_7_1_mlp_classifier/20261114-165118/paired_vs_base.csv) |
| 7.1 | severity | nested | 6h | mlp_classifier |  | railway |  | +0.014627 | 0 | False | False | [folds](results/advanced_7_1_mlp_classifier/20261114-165118/paired_vs_base.csv) |
| 7.2 | delay | exploratory | 0min | multitask |  | forecast_heat |  | -0.360399 | 5 | True | True | [folds](results/advanced_7_2_multitask_forecast_heat/20261201-001146/paired_vs_base.csv) |
| 7.2 | delay | exploratory | 1h | multitask |  | extreme_weather |  | -0.222201 | 4 | True | True | [folds](results/advanced_7_2_multitask_extreme_weather/20261201-001335/paired_vs_base.csv) |
| 7.2 | delay | exploratory | 20min | multitask |  | extreme_weather |  | -0.407470 | 5 | True | True | [folds](results/advanced_7_2_multitask_extreme_weather/20261201-001335/paired_vs_base.csv) |
| 7.2 | delay | exploratory | 24h | multitask |  | forecast_heat |  | -0.361361 | 5 | True | True | [folds](results/advanced_7_2_multitask_forecast_heat/20261201-001146/paired_vs_base.csv) |
| 7.2 | delay | exploratory | 6h | multitask |  | forecast_heat |  | -0.248337 | 3 | True | True | [folds](results/advanced_7_2_multitask_forecast_heat/20261201-001146/paired_vs_base.csv) |
| 7.2 | delay | nested | 0min | multitask |  | weather_forecast |  | -0.391624 | 4 | True | True | [folds](results/advanced_7_2_multitask_weather_forecast/20261120-041417/paired_vs_base.csv) |
| 7.2 | delay | nested | 1h | multitask |  | forecast |  | -0.270089 | 4 | True | True | [folds](results/advanced_7_2_multitask_forecast/20261120-041442/paired_vs_base.csv) |
| 7.2 | delay | nested | 20min | multitask |  | weather_forecast |  | -0.532935 | 5 | True | True | [folds](results/advanced_7_2_multitask_weather_forecast/20261120-041417/paired_vs_base.csv) |
| 7.2 | delay | nested | 24h | multitask |  | forecast |  | -0.219541 | 4 | True | True | [folds](results/advanced_7_2_multitask_forecast/20261120-041442/paired_vs_base.csv) |
| 7.2 | delay | nested | 6h | multitask |  | weather_forecast |  | -0.272310 | 4 | True | True | [folds](results/advanced_7_2_multitask_weather_forecast/20261120-041417/paired_vs_base.csv) |
| 7.2 | severity | exploratory | 0min | multitask_classifier |  | forecast_extreme_weather |  | -0.002848 | 4 | False | False | [folds](results/advanced_7_2_multitask_classifier_forecast_extreme_weather/20261201-001249/paired_vs_base.csv) |
| 7.2 | severity | exploratory | 1h | multitask_classifier |  | extreme_weather |  | -0.001543 | 3 | False | False | [folds](results/advanced_7_2_multitask_classifier_extreme_weather/20261201-001206/paired_vs_base.csv) |
| 7.2 | severity | exploratory | 20min | multitask_classifier |  | heat |  | -0.001721 | 3 | False | False | [folds](results/advanced_7_2_multitask_classifier_heat/20261201-001055/paired_vs_base.csv) |
| 7.2 | severity | exploratory | 24h | multitask_classifier |  | forecast_heat |  | -0.004914 | 4 | True | False | [folds](results/advanced_7_2_multitask_classifier_forecast_heat/20261201-001341/paired_vs_base.csv) |
| 7.2 | severity | exploratory | 6h | multitask_classifier |  | forecast_extreme_weather |  | -0.000519 | 1 | False | False | [folds](results/advanced_7_2_multitask_classifier_forecast_extreme_weather/20261201-001249/paired_vs_base.csv) |
| 7.2 | severity | nested | 0min | multitask_classifier |  | weather_forecast |  | -0.003675 | 4 | True | False | [folds](results/advanced_7_2_multitask_classifier_weather_forecast/20261120-041451/paired_vs_base.csv) |
| 7.2 | severity | nested | 1h | multitask_classifier |  | railway |  | -0.001589 | 2 | False | False | [folds](results/advanced_7_2_multitask_classifier/20261114-173937/paired_vs_base.csv) |
| 7.2 | severity | nested | 20min | multitask_classifier |  | weather_forecast |  | -0.004564 | 4 | True | False | [folds](results/advanced_7_2_multitask_classifier_weather_forecast/20261120-041451/paired_vs_base.csv) |
| 7.2 | severity | nested | 24h | multitask_classifier |  | railway |  | -0.001436 | 2 | False | False | [folds](results/advanced_7_2_multitask_classifier/20261114-173937/paired_vs_base.csv) |
| 7.2 | severity | nested | 6h | multitask_classifier |  | weather_forecast |  | -0.001080 | 4 | False | False | [folds](results/advanced_7_2_multitask_classifier_weather_forecast/20261120-041451/paired_vs_base.csv) |
| 7.3 | delay | nested | 0min | tabgns |  | weather_forecast |  | -0.845147 | 5 | True | True | [folds](results/advanced_7_3_tabgns_weather_forecast/20261120-042653/paired_vs_base.csv) |
| 7.3 | delay | nested | 1h | tabgns |  | weather |  | -0.602559 | 5 | True | True | [folds](results/advanced_7_3_tabgns_weather/20261114-181426/paired_vs_base.csv) |
| 7.3 | delay | nested | 20min | tabgns |  | weather_forecast |  | -0.949654 | 5 | True | True | [folds](results/advanced_7_3_tabgns_weather_forecast/20261120-042653/paired_vs_base.csv) |
| 7.3 | delay | nested | 24h | tabgns |  | weather_forecast |  | -0.801969 | 5 | True | True | [folds](results/advanced_7_3_tabgns_weather_forecast/20261120-042653/paired_vs_base.csv) |
| 7.3 | delay | nested | 6h | tabgns |  | weather_forecast |  | -0.793875 | 5 | True | True | [folds](results/advanced_7_3_tabgns_weather_forecast/20261120-042653/paired_vs_base.csv) |
| 7.3 | severity | nested | 0min | tabgns_classifier |  | weather_forecast |  | -0.011705 | 5 | True | True | [folds](results/advanced_7_3_tabgns_classifier_weather_forecast/20261120-042534/paired_vs_base.csv) |
| 7.3 | severity | nested | 1h | tabgns_classifier |  | weather_forecast |  | -0.008042 | 5 | True | False | [folds](results/advanced_7_3_tabgns_classifier_weather_forecast/20261120-042534/paired_vs_base.csv) |
| 7.3 | severity | nested | 20min | tabgns_classifier |  | weather_forecast |  | -0.013248 | 4 | True | True | [folds](results/advanced_7_3_tabgns_classifier_weather_forecast/20261120-042534/paired_vs_base.csv) |
| 7.3 | severity | nested | 24h | tabgns_classifier |  | weather_forecast |  | -0.017823 | 5 | True | True | [folds](results/advanced_7_3_tabgns_classifier_weather_forecast/20261120-042534/paired_vs_base.csv) |
| 7.3 | severity | nested | 6h | tabgns_classifier |  | weather_forecast |  | -0.018349 | 5 | True | True | [folds](results/advanced_7_3_tabgns_classifier_weather_forecast/20261120-042534/paired_vs_base.csv) |
| 7.4 | delay | exploratory | 0min | tabm |  | forecast_heat |  | -0.629687 | 5 | True | True | [folds](results/advanced_7_4_tabm_forecast_heat/20261201-000731/paired_vs_base.csv) |
| 7.4 | delay | exploratory | 1h | tabm |  | forecast_heat |  | -0.543316 | 5 | True | True | [folds](results/advanced_7_4_tabm_forecast_heat/20261201-000731/paired_vs_base.csv) |
| 7.4 | delay | exploratory | 20min | tabm |  | forecast_heat |  | -0.715275 | 5 | True | True | [folds](results/advanced_7_4_tabm_forecast_heat/20261201-000731/paired_vs_base.csv) |
| 7.4 | delay | exploratory | 24h | tabm |  | forecast_extreme_weather |  | -0.731287 | 5 | True | True | [folds](results/advanced_7_4_tabm_forecast_extreme_weather/20261201-023720/paired_vs_base.csv) |
| 7.4 | delay | exploratory | 6h | tabm |  | forecast_heat |  | -0.782837 | 5 | True | True | [folds](results/advanced_7_4_tabm_forecast_heat/20261201-000731/paired_vs_base.csv) |
| 7.4 | delay | nested | 0min | tabm |  | weather_forecast |  | -1.059715 | 5 | True | True | [folds](results/advanced_7_4_tabm_weather_forecast/20261201-012656/paired_vs_base.csv) |
| 7.4 | delay | nested | 1h | tabm |  | weather_forecast |  | -0.820691 | 5 | True | True | [folds](results/advanced_7_4_tabm_weather_forecast/20261201-012656/paired_vs_base.csv) |
| 7.4 | delay | nested | 20min | tabm |  | weather_forecast |  | -1.165698 | 5 | True | True | [folds](results/advanced_7_4_tabm_weather_forecast/20261201-012656/paired_vs_base.csv) |
| 7.4 | delay | nested | 24h | tabm |  | weather_forecast |  | -1.111488 | 5 | True | True | [folds](results/advanced_7_4_tabm_weather_forecast/20261201-012656/paired_vs_base.csv) |
| 7.4 | delay | nested | 6h | tabm |  | weather_forecast |  | -1.147276 | 5 | True | True | [folds](results/advanced_7_4_tabm_weather_forecast/20261201-012656/paired_vs_base.csv) |
| 7.4 | severity | exploratory | 0min | tabm_classifier |  | forecast_heat |  | -0.011435 | 4 | True | True | [folds](results/advanced_7_4_tabm_classifier_forecast_heat/20261201-020303/paired_vs_base.csv) |
| 7.4 | severity | exploratory | 1h | tabm_classifier |  | forecast_heat |  | -0.017536 | 4 | True | True | [folds](results/advanced_7_4_tabm_classifier_forecast_heat/20261201-020303/paired_vs_base.csv) |
| 7.4 | severity | exploratory | 20min | tabm_classifier |  | forecast_heat |  | -0.013372 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_forecast_heat/20261201-020303/paired_vs_base.csv) |
| 7.4 | severity | exploratory | 24h | tabm_classifier |  | forecast_heat |  | -0.022273 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_forecast_heat/20261201-020303/paired_vs_base.csv) |
| 7.4 | severity | exploratory | 6h | tabm_classifier |  | forecast_heat |  | -0.017500 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_forecast_heat/20261201-020303/paired_vs_base.csv) |
| 7.4 | severity | nested | 0min | tabm_classifier |  | weather_forecast |  | -0.023620 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_weather_forecast/20261201-034155/paired_vs_base.csv) |
| 7.4 | severity | nested | 1h | tabm_classifier |  | weather_forecast |  | -0.024253 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_weather_forecast/20261201-034155/paired_vs_base.csv) |
| 7.4 | severity | nested | 20min | tabm_classifier |  | weather_forecast |  | -0.025223 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_weather_forecast/20261201-034155/paired_vs_base.csv) |
| 7.4 | severity | nested | 24h | tabm_classifier |  | weather_forecast |  | -0.031314 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_weather_forecast/20261201-034155/paired_vs_base.csv) |
| 7.4 | severity | nested | 6h | tabm_classifier |  | weather_forecast |  | -0.026047 | 5 | True | True | [folds](results/advanced_7_4_tabm_classifier_weather_forecast/20261201-034155/paired_vs_base.csv) |
| 7.5 | delay | nested | 0min | sequence_gru |  | railway |  | +0.051973 | 2 | False | False | [folds](results/advanced_7_5_sequence_gru/20261114-210059/paired_vs_base.csv) |
| 7.5 | delay | nested | 1h | sequence_gru |  | weather_forecast |  | +0.081956 | 2 | False | False | [folds](results/advanced_7_5_sequence_gru_weather_forecast/20261120-062723/paired_vs_base.csv) |
| 7.5 | delay | nested | 20min | sequence_gru |  | forecast |  | +0.005143 | 2 | False | False | [folds](results/advanced_7_5_sequence_gru_forecast/20261120-062652/paired_vs_base.csv) |
| 7.5 | severity | nested | 0min | sequence_gru_classifier |  | forecast |  | -0.002751 | 3 | False | False | [folds](results/advanced_7_5_sequence_gru_classifier_forecast/20261120-062734/paired_vs_base.csv) |
| 7.5 | severity | nested | 1h | sequence_gru_classifier |  | forecast |  | -0.001493 | 2 | False | False | [folds](results/advanced_7_5_sequence_gru_classifier_forecast/20261120-062734/paired_vs_base.csv) |
| 7.5 | severity | nested | 20min | sequence_gru_classifier |  | weather_forecast |  | -0.001841 | 3 | False | False | [folds](results/advanced_7_5_sequence_gru_classifier_weather_forecast/20261120-062756/paired_vs_base.csv) |
| 8.2 | delay | exploratory | 0min | lightgbm |  | weather |  | -0.014614 | 4 | False | False | [folds](results/advanced_8_2_lightgbm_weather_pooled/20261114-163727/paired_vs_base.csv) |
| 8.2 | delay | exploratory | 1h | lightgbm |  | weather |  | -0.088032 | 4 | False | False | [folds](results/advanced_8_2_lightgbm_weather_pooled/20261114-163727/paired_vs_base.csv) |
| 8.2 | delay | exploratory | 20min | lightgbm |  | weather |  | -0.075066 | 5 | False | False | [folds](results/advanced_8_2_lightgbm_weather_pooled/20261114-163727/paired_vs_base.csv) |
| 8.2 | delay | exploratory | 24h | lightgbm |  | forecast |  | -0.107083 | 4 | True | True | [folds](results/advanced_8_2_lightgbm_forecast_pooled/20261120-062810/paired_vs_base.csv) |
| 8.2 | delay | exploratory | 6h | lightgbm |  | weather |  | -0.034767 | 4 | False | False | [folds](results/advanced_8_2_lightgbm_weather_pooled/20261114-163727/paired_vs_base.csv) |
| 8.2 | severity | exploratory | 0min | lightgbm_classifier |  | weather |  | -0.003529 | 4 | True | False | [folds](results/advanced_8_2_lightgbm_classifier_weather_pooled/20261114-163847/paired_vs_base.csv) |
| 8.2 | severity | exploratory | 1h | lightgbm_classifier |  | weather_forecast |  | -0.003246 | 4 | True | False | [folds](results/advanced_8_2_lightgbm_classifier_weather_forecast_pooled/20261120-062921/paired_vs_base.csv) |
| 8.2 | severity | exploratory | 20min | lightgbm_classifier |  | weather |  | -0.005264 | 5 | True | False | [folds](results/advanced_8_2_lightgbm_classifier_weather_pooled/20261114-163847/paired_vs_base.csv) |
| 8.2 | severity | exploratory | 24h | lightgbm_classifier |  | forecast |  | -0.004237 | 5 | True | False | [folds](results/advanced_8_2_lightgbm_classifier_forecast_pooled/20261120-062857/paired_vs_base.csv) |
| 8.2 | severity | exploratory | 6h | lightgbm_classifier |  | weather |  | -0.002808 | 5 | False | False | [folds](results/advanced_8_2_lightgbm_classifier_weather_pooled/20261114-163847/paired_vs_base.csv) |
| 8.3 | delay | exploratory | 0min | lightgbm | stacked | railway |  | +0.023619 | 1 | False | False | [folds](results/advanced_8_3_lightgbm_stacked/20261114-164223/paired_vs_base.csv) |
| 8.3 | delay | exploratory | 1h | lightgbm | init_model | railway |  | +0.018429 | 1 | False | False | [folds](results/advanced_8_3_lightgbm_init_model/20261114-164021/paired_vs_base.csv) |
| 8.3 | delay | exploratory | 20min | lightgbm | init_model | railway |  | +0.016414 | 2 | False | False | [folds](results/advanced_8_3_lightgbm_init_model/20261114-164021/paired_vs_base.csv) |
| 8.3 | delay | exploratory | 24h | lightgbm | init_model | railway |  | +0.023085 | 2 | False | False | [folds](results/advanced_8_3_lightgbm_init_model/20261114-164021/paired_vs_base.csv) |
| 8.3 | delay | exploratory | 6h | lightgbm | init_model | railway |  | +0.022009 | 2 | False | False | [folds](results/advanced_8_3_lightgbm_init_model/20261114-164021/paired_vs_base.csv) |
| 8.3 | severity | exploratory | 0min | lightgbm_classifier | stacked | railway |  | +0.001886 | 0 | False | False | [folds](results/advanced_8_3_lightgbm_classifier_stacked/20261114-165804/paired_vs_base.csv) |
| 8.3 | severity | exploratory | 1h | lightgbm_classifier | init_model | railway |  | +0.001445 | 1 | False | False | [folds](results/advanced_8_3_lightgbm_classifier_init_model/20261114-164755/paired_vs_base.csv) |
| 8.3 | severity | exploratory | 20min | lightgbm_classifier | init_model | railway |  | +0.001088 | 2 | False | False | [folds](results/advanced_8_3_lightgbm_classifier_init_model/20261114-164755/paired_vs_base.csv) |
| 8.3 | severity | exploratory | 24h | lightgbm_classifier | init_model | railway |  | +0.000088 | 3 | False | False | [folds](results/advanced_8_3_lightgbm_classifier_init_model/20261114-164755/paired_vs_base.csv) |
| 8.3 | severity | exploratory | 6h | lightgbm_classifier | init_model | railway |  | -0.000295 | 4 | False | False | [folds](results/advanced_8_3_lightgbm_classifier_init_model/20261114-164755/paired_vs_base.csv) |
| 8.4 | delay | exploratory | 0min | lightgbm | network_transfer | weather |  | -0.005895 | 3 | False | False | [folds](results/advanced_8_4_lightgbm_weather_network_transfer/20261114-170025/paired_vs_base.csv) |
| 8.4 | delay | exploratory | 1h | lightgbm | network_transfer | weather_forecast |  | -0.008742 | 3 | False | False | [folds](results/advanced_8_4_lightgbm_weather_forecast_network_transfer/20261120-063136/paired_vs_base.csv) |
| 8.4 | delay | exploratory | 20min | lightgbm | network_transfer | weather |  | -0.009739 | 3 | False | False | [folds](results/advanced_8_4_lightgbm_weather_network_transfer/20261114-170025/paired_vs_base.csv) |
| 8.4 | severity | exploratory | 0min | lightgbm_classifier | network_transfer | weather |  | +0.000019 | 3 | False | False | [folds](results/advanced_8_4_lightgbm_classifier_weather_network_transfer/20261114-170353/paired_vs_base.csv) |
| 8.4 | severity | exploratory | 1h | lightgbm_classifier | network_transfer | forecast |  | -0.000916 | 4 | False | False | [folds](results/advanced_8_4_lightgbm_classifier_forecast_network_transfer/20261120-063244/paired_vs_base.csv) |
| 8.4 | severity | exploratory | 20min | lightgbm_classifier | network_transfer | weather |  | -0.000319 | 3 | False | False | [folds](results/advanced_8_4_lightgbm_classifier_weather_network_transfer/20261114-170353/paired_vs_base.csv) |

#### Step 3.2 importance: leading feature groups (permutation) and features (TreeSHAP)

| task | prediction_time | group | score_increase | feature | mean_abs_shap | details |
| --- | --- | --- | --- | --- | --- | --- |
| severity | 0min | delay | 0.048037 | route_id | 0.183159 | [folds](results/advanced_3_2_lightgbm_classifier_forecast/20261119-235451) |
| severity | 1h | route | 0.027767 | route_id | 0.153901 | [folds](results/advanced_3_2_lightgbm_classifier_forecast/20261119-235451) |
| severity | 20min | route | 0.026987 | route_id | 0.171192 | [folds](results/advanced_3_2_lightgbm_classifier_forecast/20261119-235451) |
| severity | 24h | route | 0.033212 | route_id | 0.166818 | [folds](results/advanced_3_2_lightgbm_classifier_forecast/20261119-235451) |
| severity | 6h | recent_reliability | 0.029232 | route_id | 0.109410 | [folds](results/advanced_3_2_lightgbm_classifier_forecast/20261119-235451) |
| severity | 0min | delay | 0.047600 | route_id | 0.179296 | [folds](results/advanced_3_2_lightgbm_classifier_weather/20261114-090429) |
| severity | 1h | route | 0.026975 | route_id | 0.146786 | [folds](results/advanced_3_2_lightgbm_classifier_weather/20261114-090429) |
| severity | 20min | route | 0.027343 | route_id | 0.167452 | [folds](results/advanced_3_2_lightgbm_classifier_weather/20261114-090429) |
| severity | 24h | route | 0.032388 | route_id | 0.162560 | [folds](results/advanced_3_2_lightgbm_classifier_weather/20261114-090429) |
| severity | 6h | recent_reliability | 0.030979 | route_id | 0.108209 | [folds](results/advanced_3_2_lightgbm_classifier_weather/20261114-090429) |
| severity | 0min | delay | 0.046673 | route_id | 0.178764 | [folds](results/advanced_3_2_lightgbm_classifier_weather_forecast/20261120-000149) |
| severity | 1h | route | 0.027197 | route_id | 0.149278 | [folds](results/advanced_3_2_lightgbm_classifier_weather_forecast/20261120-000149) |
| severity | 20min | route | 0.026538 | route_id | 0.166734 | [folds](results/advanced_3_2_lightgbm_classifier_weather_forecast/20261120-000149) |
| severity | 24h | route | 0.032297 | route_id | 0.165412 | [folds](results/advanced_3_2_lightgbm_classifier_weather_forecast/20261120-000149) |
| severity | 6h | recent_reliability | 0.028388 | route_id | 0.106926 | [folds](results/advanced_3_2_lightgbm_classifier_weather_forecast/20261120-000149) |
| delay | 0min | delay | 1.542232 | hour | 1.965113 | [folds](results/advanced_3_2_lightgbm_forecast/20261119-233114) |
| delay | 1h | delay | 0.785223 | hour | 2.119972 | [folds](results/advanced_3_2_lightgbm_forecast/20261119-233114) |
| delay | 20min | delay | 0.951932 | hour | 2.087963 | [folds](results/advanced_3_2_lightgbm_forecast/20261119-233114) |
| delay | 24h | calendar | 0.612717 | hour | 2.546202 | [folds](results/advanced_3_2_lightgbm_forecast/20261119-233114) |
| delay | 6h | recent_reliability | 0.724633 | hour | 1.665971 | [folds](results/advanced_3_2_lightgbm_forecast/20261119-233114) |
| delay | 0min | delay | 1.520474 | hour | 1.878026 | [folds](results/advanced_3_2_lightgbm_weather/20261114-084127) |
| delay | 1h | delay | 0.772937 | hour | 1.956902 | [folds](results/advanced_3_2_lightgbm_weather/20261114-084127) |
| delay | 20min | delay | 0.930739 | hour | 1.970728 | [folds](results/advanced_3_2_lightgbm_weather/20261114-084127) |
| delay | 24h | calendar | 0.628347 | hour | 2.583592 | [folds](results/advanced_3_2_lightgbm_weather/20261114-084127) |
| delay | 6h | recent_reliability | 0.748895 | service_mean_delay_min_28d | 1.701739 | [folds](results/advanced_3_2_lightgbm_weather/20261114-084127) |
| delay | 0min | delay | 1.511747 | hour | 1.869780 | [folds](results/advanced_3_2_lightgbm_weather_forecast/20261119-233157) |
| delay | 1h | delay | 0.777178 | hour | 1.988849 | [folds](results/advanced_3_2_lightgbm_weather_forecast/20261119-233157) |
| delay | 20min | delay | 0.926486 | hour | 2.001383 | [folds](results/advanced_3_2_lightgbm_weather_forecast/20261119-233157) |
| delay | 24h | route | 0.559674 | hour | 2.515821 | [folds](results/advanced_3_2_lightgbm_weather_forecast/20261119-233157) |
| delay | 6h | recent_reliability | 0.695765 | hour | 1.589368 | [folds](results/advanced_3_2_lightgbm_weather_forecast/20261119-233157) |

#### Step 3.5 feature groups chosen at 24 h and 0 min

| task | arm | direction | prediction_time | group | folds_selected |
| --- | --- | --- | --- | --- | --- |
| delay | railway | backward | 24h | calendar | 5 |
| delay | railway | backward | 24h | recent_reliability | 5 |
| delay | railway | backward | 24h | timetable | 5 |
| delay | railway | backward | 24h | route | 1 |
| delay | railway | backward | 0min | calendar | 5 |
| delay | railway | backward | 0min | delay | 5 |
| delay | railway | backward | 0min | recent_reliability | 5 |
| delay | railway | backward | 0min | timetable | 5 |
| delay | forecast | backward | 24h | calendar | 4 |
| delay | forecast | backward | 24h | forecast_snow | 3 |
| delay | forecast | backward | 24h | forecast_temperature | 5 |
| delay | forecast | backward | 24h | forecast_wind | 3 |
| delay | forecast | backward | 24h | recent_reliability | 5 |
| delay | forecast | backward | 24h | route | 3 |
| delay | forecast | backward | 24h | timetable | 5 |
| delay | forecast | backward | 0min | delay | 5 |
| delay | forecast | backward | 0min | forecast_snow | 4 |
| delay | forecast | backward | 0min | forecast_temperature | 4 |
| delay | forecast | backward | 0min | recent_reliability | 5 |
| delay | forecast | backward | 0min | timetable | 5 |
| delay | forecast | backward | 0min | route | 2 |
| delay | forecast | backward | 0min | calendar | 2 |
| delay | forecast | backward | 0min | forecast_wind | 1 |
| delay | forecast | forward | 24h | calendar | 4 |
| delay | forecast | forward | 24h | forecast_snow | 3 |
| delay | forecast | forward | 24h | forecast_temperature | 5 |
| delay | forecast | forward | 24h | forecast_wind | 3 |
| delay | forecast | forward | 24h | recent_reliability | 5 |
| delay | forecast | forward | 24h | route | 3 |
| delay | forecast | forward | 24h | timetable | 5 |
| delay | forecast | forward | 0min | delay | 5 |
| delay | forecast | forward | 0min | forecast_snow | 4 |
| delay | forecast | forward | 0min | forecast_temperature | 3 |
| delay | forecast | forward | 0min | recent_reliability | 5 |
| delay | forecast | forward | 0min | timetable | 5 |
| delay | forecast | forward | 0min | route | 1 |
| delay | forecast | forward | 0min | calendar | 3 |
| delay | forecast | forward | 0min | forecast_wind | 1 |
| delay | railway | forward | 24h | calendar | 5 |
| delay | railway | forward | 24h | recent_reliability | 5 |
| delay | railway | forward | 24h | timetable | 5 |
| delay | railway | forward | 24h | route | 1 |
| delay | railway | forward | 0min | calendar | 5 |
| delay | railway | forward | 0min | delay | 5 |
| delay | railway | forward | 0min | recent_reliability | 5 |
| delay | railway | forward | 0min | timetable | 5 |
| delay | weather | backward | 24h | recent_reliability | 5 |
| delay | weather | backward | 24h | route | 3 |
| delay | weather | backward | 24h | temperature | 3 |
| delay | weather | backward | 24h | timetable | 5 |
| delay | weather | backward | 24h | calendar | 3 |
| delay | weather | backward | 24h | wind | 1 |
| delay | weather | backward | 0min | delay | 5 |
| delay | weather | backward | 0min | recent_reliability | 5 |
| delay | weather | backward | 0min | temperature | 4 |
| delay | weather | backward | 0min | timetable | 5 |
| delay | weather | backward | 0min | calendar | 4 |
| delay | weather | backward | 0min | wind | 1 |
| delay | weather_forecast | backward | 24h | calendar | 4 |
| delay | weather_forecast | backward | 24h | forecast_snow | 3 |
| delay | weather_forecast | backward | 24h | forecast_temperature | 5 |
| delay | weather_forecast | backward | 24h | forecast_wind | 3 |
| delay | weather_forecast | backward | 24h | recent_reliability | 5 |
| delay | weather_forecast | backward | 24h | route | 3 |
| delay | weather_forecast | backward | 24h | timetable | 5 |
| delay | weather_forecast | backward | 0min | calendar | 4 |
| delay | weather_forecast | backward | 0min | delay | 5 |
| delay | weather_forecast | backward | 0min | forecast_snow | 3 |
| delay | weather_forecast | backward | 0min | recent_reliability | 5 |
| delay | weather_forecast | backward | 0min | timetable | 5 |
| delay | weather_forecast | backward | 0min | wind | 2 |
| delay | weather_forecast | backward | 0min | forecast_temperature | 2 |
| delay | weather_forecast | backward | 0min | temperature | 2 |
| delay | weather_forecast | backward | 0min | forecast_wind | 1 |
| delay | weather_forecast | forward | 24h | calendar | 4 |
| delay | weather_forecast | forward | 24h | forecast_snow | 3 |
| delay | weather_forecast | forward | 24h | forecast_temperature | 5 |
| delay | weather_forecast | forward | 24h | forecast_wind | 3 |
| delay | weather_forecast | forward | 24h | recent_reliability | 5 |
| delay | weather_forecast | forward | 24h | route | 3 |
| delay | weather_forecast | forward | 24h | timetable | 5 |
| delay | weather_forecast | forward | 0min | delay | 5 |
| delay | weather_forecast | forward | 0min | forecast_snow | 4 |
| delay | weather_forecast | forward | 0min | recent_reliability | 5 |
| delay | weather_forecast | forward | 0min | temperature | 3 |
| delay | weather_forecast | forward | 0min | timetable | 5 |
| delay | weather_forecast | forward | 0min | calendar | 4 |
| delay | weather_forecast | forward | 0min | wind | 1 |
| delay | weather_forecast | forward | 0min | forecast_wind | 1 |
| delay | weather_forecast | forward | 0min | forecast_temperature | 1 |
| delay | weather | forward | 24h | recent_reliability | 5 |
| delay | weather | forward | 24h | route | 2 |
| delay | weather | forward | 24h | temperature | 2 |
| delay | weather | forward | 24h | timetable | 5 |
| delay | weather | forward | 24h | calendar | 4 |
| delay | weather | forward | 24h | wind | 1 |
| delay | weather | forward | 0min | delay | 5 |
| delay | weather | forward | 0min | recent_reliability | 5 |
| delay | weather | forward | 0min | temperature | 4 |
| delay | weather | forward | 0min | timetable | 5 |
| delay | weather | forward | 0min | calendar | 4 |
| delay | weather | forward | 0min | wind | 1 |
| severity | railway | backward | 24h | calendar | 4 |
| severity | railway | backward | 24h | recent_reliability | 5 |
| severity | railway | backward | 24h | timetable | 5 |
| severity | railway | backward | 24h | route | 2 |
| severity | railway | backward | 0min | calendar | 1 |
| severity | railway | backward | 0min | delay | 5 |
| severity | railway | backward | 0min | recent_reliability | 5 |
| severity | railway | backward | 0min | timetable | 5 |
| severity | railway | backward | 0min | route | 3 |
| severity | forecast | backward | 24h | calendar | 3 |
| severity | forecast | backward | 24h | forecast_snow | 3 |
| severity | forecast | backward | 24h | forecast_temperature | 5 |
| severity | forecast | backward | 24h | recent_reliability | 5 |
| severity | forecast | backward | 24h | timetable | 5 |
| severity | forecast | backward | 24h | route | 2 |
| severity | forecast | backward | 0min | delay | 5 |
| severity | forecast | backward | 0min | forecast_temperature | 5 |
| severity | forecast | backward | 0min | recent_reliability | 5 |
| severity | forecast | backward | 0min | route | 5 |
| severity | forecast | backward | 0min | timetable | 5 |
| severity | forecast | backward | 0min | forecast_snow | 4 |
| severity | forecast | forward | 24h | calendar | 2 |
| severity | forecast | forward | 24h | forecast_snow | 3 |
| severity | forecast | forward | 24h | forecast_temperature | 5 |
| severity | forecast | forward | 24h | recent_reliability | 5 |
| severity | forecast | forward | 24h | timetable | 5 |
| severity | forecast | forward | 24h | route | 3 |
| severity | forecast | forward | 0min | calendar | 1 |
| severity | forecast | forward | 0min | delay | 5 |
| severity | forecast | forward | 0min | recent_reliability | 5 |
| severity | forecast | forward | 0min | timetable | 5 |
| severity | forecast | forward | 0min | forecast_snow | 4 |
| severity | forecast | forward | 0min | forecast_temperature | 4 |
| severity | forecast | forward | 0min | route | 4 |
| severity | railway | forward | 24h | calendar | 4 |
| severity | railway | forward | 24h | recent_reliability | 5 |
| severity | railway | forward | 24h | timetable | 5 |
| severity | railway | forward | 24h | route | 2 |
| severity | railway | forward | 0min | calendar | 1 |
| severity | railway | forward | 0min | delay | 5 |
| severity | railway | forward | 0min | recent_reliability | 5 |
| severity | railway | forward | 0min | timetable | 5 |
| severity | railway | forward | 0min | route | 3 |
| severity | weather | backward | 24h | calendar | 1 |
| severity | weather | backward | 24h | recent_reliability | 5 |
| severity | weather | backward | 24h | timetable | 5 |
| severity | weather | backward | 24h | route | 3 |
| severity | weather | backward | 24h | temperature | 4 |
| severity | weather | backward | 24h | wind | 1 |
| severity | weather | backward | 0min | delay | 5 |
| severity | weather | backward | 0min | precipitation | 2 |
| severity | weather | backward | 0min | recent_reliability | 5 |
| severity | weather | backward | 0min | route | 4 |
| severity | weather | backward | 0min | temperature | 4 |
| severity | weather | backward | 0min | timetable | 5 |
| severity | weather | backward | 0min | wind | 1 |
| severity | weather_forecast | backward | 24h | calendar | 2 |
| severity | weather_forecast | backward | 24h | forecast_snow | 4 |
| severity | weather_forecast | backward | 24h | forecast_temperature | 5 |
| severity | weather_forecast | backward | 24h | recent_reliability | 5 |
| severity | weather_forecast | backward | 24h | timetable | 5 |
| severity | weather_forecast | backward | 24h | route | 2 |
| severity | weather_forecast | backward | 24h | wind | 1 |
| severity | weather_forecast | backward | 0min | delay | 5 |
| severity | weather_forecast | backward | 0min | precipitation | 1 |
| severity | weather_forecast | backward | 0min | recent_reliability | 5 |
| severity | weather_forecast | backward | 0min | route | 4 |
| severity | weather_forecast | backward | 0min | temperature | 2 |
| severity | weather_forecast | backward | 0min | timetable | 5 |
| severity | weather_forecast | backward | 0min | forecast_snow | 4 |
| severity | weather_forecast | backward | 0min | forecast_temperature | 4 |
| severity | weather_forecast | forward | 24h | calendar | 2 |
| severity | weather_forecast | forward | 24h | forecast_snow | 3 |
| severity | weather_forecast | forward | 24h | forecast_temperature | 5 |
| severity | weather_forecast | forward | 24h | recent_reliability | 5 |
| severity | weather_forecast | forward | 24h | timetable | 5 |
| severity | weather_forecast | forward | 24h | route | 3 |
| severity | weather_forecast | forward | 24h | wind | 1 |
| severity | weather_forecast | forward | 0min | delay | 5 |
| severity | weather_forecast | forward | 0min | precipitation | 1 |
| severity | weather_forecast | forward | 0min | recent_reliability | 5 |
| severity | weather_forecast | forward | 0min | route | 4 |
| severity | weather_forecast | forward | 0min | temperature | 4 |
| severity | weather_forecast | forward | 0min | timetable | 5 |
| severity | weather_forecast | forward | 0min | forecast_snow | 4 |
| severity | weather_forecast | forward | 0min | forecast_temperature | 3 |
| severity | weather | forward | 24h | calendar | 3 |
| severity | weather | forward | 24h | recent_reliability | 5 |
| severity | weather | forward | 24h | timetable | 5 |
| severity | weather | forward | 24h | route | 2 |
| severity | weather | forward | 24h | temperature | 2 |
| severity | weather | forward | 24h | wind | 1 |
| severity | weather | forward | 0min | delay | 5 |
| severity | weather | forward | 0min | precipitation | 2 |
| severity | weather | forward | 0min | recent_reliability | 5 |
| severity | weather | forward | 0min | route | 4 |
| severity | weather | forward | 0min | temperature | 4 |
| severity | weather | forward | 0min | timetable | 5 |
| severity | weather | forward | 0min | wind | 1 |

<!-- END ADVANCED CV -->
