---
title: "The final round of experiments: heat and extreme weather"
subtitle: "Project in Data Science, train delays Frankfurt to München. Summary of Phase 11 of the modelling plan, as of 1 December 2026"
geometry: margin=2.3cm
fontsize: 11pt
mainfont: Palatino
colorlinks: true
---

# 1. What the project is about

We predict how late a long-distance train (ICE or IC) from Frankfurt (Main) Hbf arrives at München Hbf. The research question of the project is whether weather information improves these predictions beyond what railway information alone gives.

There are two prediction tasks:

- **Delay:** the arrival delay in minutes, for trains that complete the journey.
- **Severity:** the probability of each of four outcomes. In our data 62.8% of journeys arrive less than 20 minutes late, 25.5% are 20 to 59 minutes late, 6.2% are 60 minutes or more late, and 5.5% are cancelled.

Each prediction is made at five moments: 24 hours, 6 hours, 1 hour, 20 minutes and 0 minutes before the planned departure from Frankfurt. A model may only use what was known at that moment. From 1 hour on, this includes the current delay of the train if it is already running towards Frankfurt.

# 2. How a model is judged

**Two parts of the data.** The data covers July 2024 to September 2026. About 17,500 journeys in 95 weeks are used for development. Another 23 weeks are kept aside (the hold-out weeks) and are only used at the very end.

**Cross-validation.** The 95 weeks are split into five groups of whole weeks. A model is trained on four groups and scored on the fifth, five times, and the five scores are averaged. Whole weeks stay together because trains on the same day share the same disruptions; splitting by single journeys would let a model see the same bad day in training and in scoring.

**Scores.** Delay is scored by the root mean squared error in minutes (RMSE). Severity is scored by the log loss, which rewards probabilities that are both correct and appropriately confident. Lower is better for both.

**Minimum gain.** A difference between two models counts only if it reaches 0.1 minutes of RMSE or 0.003 of log loss. This threshold was fixed before the experiments, so that small random differences are not reported as findings. As a sensitivity check, added on 1 December 2026 after the results, the comparison tables (11.9) will also show whether a log-loss difference reaches 0.01: the same XGBoost run gave log losses up to 0.003 apart in a single fold (0.001 in the five-fold mean) on different processor types (the laptop and the x86 machines). That was measured on one fixed-configuration severity run; the size of the effect in the tuned runs and for RMSE is not measured.

**One run.** In this document a run is one model, for one task, with one set of inputs, trained and scored at all five prediction times.

# 3. Where we stand

- The best model so far among those whose settings were tuned without the weeks they are scored on (section 8) is a LightGBM that also chooses which groups of railway inputs it uses (section 6). With railway inputs only, it reaches an RMSE of 24.28 minutes at 24 hours and 23.41 minutes at departure. Always predicting the average delay gives 25.42 and 25.40 minutes. For severity it reaches a log loss of 0.918 and 0.821, against 0.968 and 0.896 for always predicting the overall class shares. A LightGBM with fixed settings and all railway inputs scores slightly better at departure (23.33 minutes, 0.817), but its settings were chosen on the weeks it is scored on.
- Observed weather (14 columns from the German weather service, such as temperature, rain, wind and snow at the stations along the route) has not improved any model.
- Weather forecasts (9 columns from the GFS forecast model, covering the hours of the planned journey) did better than observed weather, but not better than railway information alone.
- On the hold-out weeks, scored for the second time on 24 November, no model with weather or forecasts beat its railway-only version by the minimum gain. Observed weather made the delay prediction at 24 hours worse by 0.14 minutes.

# 4. The idea behind the new experiments

Ordinary weather may simply not matter for trains, while rare extreme weather does: heat, heavy rain and storms. Fourteen general weather columns describe every day, and on most days they carry no signal. A single column that is zero on ordinary days and grows with the extremity of the weather may let a model pick up the rare days.

There are two earlier hints in this direction. In an earlier screening, simple yes-or-no flags for extreme weather reached the minimum gain in 5 of 20 comparisons, all from 1 hour before departure on. And an exploration on an older version of the data saw more badly delayed or cancelled trains on hot days. That exploration cannot be reported, because it used inputs the group later corrected, so the new experiments measure the idea again on the corrected data.

# 5. The two new columns

Both use the observed weather of the 24 hours before the prediction moment, at the stations of the train's planned route (7 stations via Nürnberg, 10 via Stuttgart).

- **Heat.** For each station, how many degrees the temperature was above 30 °C, summed over the 24 hours, and then averaged over the stations. One hour at 33 °C counts as 3. The value is above zero in 13.8% of the prediction rows.
- **Extreme weather.** Heat, plus heavy rain, plus strong gusts, in one number:

  extreme weather = heat + 7.46 × rain + 18.68 × gusts

  Rain is the amount by which a station's 24-hour rainfall exceeds 30 mm. Gusts is the amount by which the gust speed exceeds 22 m/s, summed over the 24 hours. Both are averaged over the stations. The two weights make an average rain event and an average gust event count as much as an average heat event. They were computed once, from the weather of all 95 development weeks and without looking at delays. The value is above zero in 16.4% of the rows.

Averaging over the stations, and not summing, keeps the two routes on the same scale. The models receive the logarithm of one plus the value, which shortens the long tail of very hot days.

An observation counts as known from the hour it is labelled with. We have not measured how long the weather service takes to publish it, so a system in live use might not have the newest hour yet. The scores are therefore for archived observations; the same holds for the 14 observed weather columns.

# 6. The sets of inputs

Every model is trained with railway inputs plus one of the sets of weather inputs in the table. The railway inputs come in two versions:

- **Basic railway inputs:** train type, planned travel time, whether the train starts in Frankfurt, hour, weekday and month, and from 1 hour on the current delay. Used by 140 of the 164 runs: the quick screen, the tuned standard models, the neural networks, the two-stage models, the ensembles, and four of the eight added XGBoost forecast runs.
- **Full railway inputs:** the basic ones plus holidays, the planned route, how the delay developed on the way to Frankfurt, and how reliable the same service was in recent days and weeks. Used by the 24 runs in which the model chooses its own inputs (20, and the other four added XGBoost forecast runs), and by the analysis of single inputs (section 9).

A run with weather is always compared with the run that has the same railway inputs.

| Set of inputs | New? | The question it answers |
|:---------------------------|:-----|:------------------------------------------------------------|
| Railway only | no | The reference for every comparison |
| Observed weather | no | Do 14 general weather columns help? |
| Forecasts | no | Do 9 forecast columns help? |
| Observed weather + forecasts | no | Do the two sources add to each other? |
| **Heat** | yes | Does the single heat column help? |
| **Extreme weather** | yes | Do rain and gusts add anything to heat? |
| **Forecasts + heat** | yes | Does heat add to the best weather inputs so far? |
| **Forecasts + extreme weather** | yes | The same, for the combined column |
| **All weather inputs together** | yes | Does it help to drop any one group of weather inputs when all are present? |

The last set is used only by the models that choose their own inputs (4 runs) and by the analysis of single inputs; it is not part of the final evaluation.

Eleven comparisons are fixed in advance: heat and extreme weather, each against railway only (2) and against observed weather (2); extreme weather against heat (1); and each forecast combination against forecasts alone (2), against its column alone (2) and against railway only (2).

# 7. The models and why each is included

We repeat the comparison across several kinds of model, because a single model's verdict could be a property of that model and not of the weather.

| Group | Models | Why | Runs |
|:-------------------|:---------------------------|:--------------------------------------------|----:|
| Quick screen | Logistic and linear regression; LightGBM and XGBoost with fixed settings | A first reading, and the building block for the two-stage models, the ensembles and the feature analysis | 24 |
| Standard models, tuned | LightGBM, XGBoost, random forest, support vector regression | The models named in the report, each with its own search for good settings | 28 |
| Tuned models that choose their own inputs | LightGBM and XGBoost that also decide which groups of railway and weather inputs to keep | LightGBM in this form was the best model at every prediction time; it shows whether the new columns survive when the model may drop them | 20 |
| XGBoost, missing forecast runs | Tuned XGBoost with forecasts and with observed weather plus forecasts, plain (4 runs) and choosing its own inputs (4 runs) | These were skipped earlier; with them XGBoost has every set of inputs | 8 |
| Neural networks | MLP, multi-task MLP, TabM | A different family from tree models. TabM is also run again on the four earlier sets, because it now gets a search of its own | 32 |
| Two-stage models | Four ways of splitting the problem, such as first "cancelled or not", then "how late" | Extreme weather may act mainly through cancellations or through very long delays | 16 |
| Ensembles | Plain averages, a weighted average, and stacking of several models | They show whether a gain survives when several models are combined | 36 |
| | | **Total** | **164** |

Not repeated with the new columns, by decision of the group: CatBoost, the explainable boosting machine, the distributional models, and the neural networks TabGNS, RealMLP and GRU; and, among the methods built on other models, averaging over random seeds and over the best few settings, calibration, other loss functions, one model pooled over all prediction times, and the network-wide delay feature.

# 8. How the settings of a model are chosen

Most models have settings that must be chosen, such as the number of trees or the learning rate.

- **Tuned models.** A list of candidate settings is drawn at random from fixed ranges: 20 candidates for the tree models and the support vector regression, 8 for the MLPs, 5 for TabM (the library's default and four others, confirmed by the group). For each of the five groups of weeks, the other four groups are split once more into four inner parts. Every candidate is scored on the inner parts, the best is retrained on all four groups and scored on the fifth. The group used for scoring never helps to choose the settings, so the score is not flattered by the choice.
- **Fixed settings.** The quick screen, the two-stage models and the members of the ensembles use settings from an earlier search. That search chose and scored on the same five groups, so these results are slightly optimistic and are labelled as exploratory. With heat or extreme weather alone a run uses the settings found for railway only; with a forecast combination it uses the settings of the forecast run.
- **No settings.** Linear regression has none; logistic regression uses its standard penalty.

Where a run is compared with another, both use the same rows and the same groups of weeks. In the tuned runs both are tuned by the same procedure, so they differ only in their inputs, and in 90 of the 396 comparisons also in the hardware they ran on (an arm64 or an x86 processor, or a T4 or an L4 GPU). The effect of the hardware was measured only on two runs with fixed settings: XGBoost differed (see the minimum gain), LightGBM (the check run of step 0.7, severity with heat) did not. In the tuned runs it is not measured. In the runs with fixed settings this holds for five of the eleven comparisons: heat and extreme weather against railway only, extreme weather against heat, and each forecast combination against forecasts alone. The other six also compare two different fixed settings, and the result tables mark them.

# 9. Two further analyses

**Outcome shares on extreme days.** Before any model: how often are trains 60 minutes or more late, or cancelled, on days with heat, heavy rain or strong gusts, compared with other days? This is a plain table by prediction time. It shows whether there is an effect to find, and how many such days there are.

**Impact of every single input.** So far we know the importance of groups of inputs. Now each of the roughly 50 columns is examined on its own, for linear and logistic regression and LightGBM, in three ways: removing it from the full set, adding it alone to a timetable-only model, and shuffling its values to see how much the predictions suffer. A fourth view (SHAP values) shows how the prediction changes as heat and extreme weather grow. Columns that carry the same information share their credit, so each weather group is also removed and shuffled as a whole.

# 10. The final evaluation

1. All new runs are checked for errors and compared in tables.
2. For each task and prediction time, the candidates are the kinds of model that have cross-validation results for all eight sets of inputs. The one with the best railway-only cross-validation score is registered, with all eight sets, before the hold-out weeks are touched. TabM cannot be a candidate, because its library cannot retrain it on all 95 weeks.
3. The two new columns are built for the hold-out weeks with the weights stored from the development weeks. The build refuses any other weights file. No weight, threshold or model choice is taken from the hold-out weeks.
4. The registered models are retrained on all 95 weeks and scored once on the 23 hold-out weeks.
5. Each comparison gets a 95% interval, computed by resampling whole weeks. There are 16 comparisons (the 11 above and 5 among the earlier sets), two tasks and five prediction times, so 160 intervals. Eight is the nominal expected count: the number that would exclude zero by chance if no comparison had a real difference. In fact it can be fewer, because two registered models that turn out identical give an interval of exactly zero. The report states this, and a single interval that excludes zero is not read as a finding on its own (decided by the group).
6. The report's result tables and text are written from this evaluation.

These are the final runs of the project.

# 11. What can and cannot be claimed

- The thresholds of the extreme-weather column (30 mm of rain, 22 m/s gusts) and the idea of a heat column were chosen after looking at outcomes in all five groups of weeks. Cross-validation results for the new columns are therefore somewhat optimistic and are reported as exploratory. The two weights add a smaller effect of the same kind: they use the weather, though no outcomes, of all five groups of weeks.
- The outcomes of the hold-out weeks played no part in those choices, so the final evaluation tests the columns on weeks they were not chosen on. It still reuses those weeks: they will be scored for the third time, and the new columns were chosen after the first two scorings. The report will say both.
- The gain seen in the early exploration was below the minimum gain. It is possible that the final answer is again that weather does not help; that would be a valid result of the project.

# 12. Order of the work

1. Build the two columns (done, for the 95 development weeks).
2. Outcome shares on extreme days (done, 30 November).
3. Teach the experiment code the five new sets of inputs (done, 30 November).
4. Quick screen (done, 30 November).
5. Tuned standard models and the models that choose their own inputs (done, 1 December).
6. Neural networks (done, 1 December).
7. Two-stage models and ensembles (done, 1 December).
8. Impact of every single input.
9. Checks and tables.
10. Register the final models.
11. Score them on the hold-out weeks.
12. Write the results into the report.

# 13. Three points settled on 30 November

These are decision D23 of the modelling plan. A group member left them to the AI assistant that drafted this round, which decided as follows.

- **TabM on the earlier sets: kept.** Because TabM now gets a search, it is run again on the four earlier sets of inputs (8 of the 32 neural-network runs). Without this, a tuned TabM with heat would be compared with an untuned TabM without it.
- **All weather together: kept.** The models that choose their own inputs are also run once with every weather input at the same time (4 runs). Their selection step keeps all ten groups of weather inputs, none, or all but one, so it shows whether dropping a single group helps, not which subset is best. This set is not part of the final evaluation.
- **The finishing plan: updated.** It now has the decision for this round (Q14) and five steps (H1 to H5). Their due dates are proposed from the report dates and are the group's to move; owners are still empty.
