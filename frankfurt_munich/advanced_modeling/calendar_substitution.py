"""Can weather stand in for the month and the departure hour? (step 10.10, decision D19)

LightGBM with nested tuning, with and without the month and the departure hour, for two starting
feature sets (the base inputs and all feature groups) and the four feature sets (railway only,
observed weather, forecasts, both). Every comparison is the mean of five fold-by-fold differences
on the same folds, judged by the minimum gain of D12 (0.1 min RMSE, 0.003 log loss). Negative
means the candidate is better.

    calendar_removed            without month and hour against with them, same feature set
    weather_without_calendar    a weather feature set against railway only, both without month and hour
    weather_with_calendar       a weather feature set against railway only, both with month and hour
    weather_instead_of_calendar a weather feature set without month and hour against railway only with them

`share_recovered` (weather_without_calendar rows) is the part of the railway-only cost of removing
month and hour that the weather feature set wins back: 1 means all of it, 0 none.

The runs without month and hour, and those on all feature groups, are in
results/calendar_substitution/<prediction time>/ (one folder per prediction time, because each
prediction time was run as its own job). The base inputs with month and hour are the registered
step 0.8 runs.

Usage:
    .venv/bin/python frankfurt_munich/advanced_modeling/calendar_substitution.py
"""
from __future__ import annotations

import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
from advanced_data import ADVANCED_RESULTS
from compare import paired_differences
from data import PREDICTION_TIMES
from experiment_models import LIGHTGBM
from experiment_specs import ARMS, Run, latest_run
from tuning import SCORE

RESULTS = ADVANCED_RESULTS / "calendar_substitution"
OUTPUT = RESULTS / "calendar_substitution_comparisons.csv"
# Starting feature set -> (variant with month and hour, variant without them).
STARTING_SETS = {"base": ("", "no_month_hour"), "all_groups": ("all_groups", "all_groups_no_month_hour")}


def fold_metrics(model, arm, variant):
    """Fold metrics of one run at all prediction times."""
    run = Run("0.8", model, "weather" in arm, variant=variant, nested=True, forecast="forecast" in arm)
    if not variant:
        return pd.read_csv(latest_run(ADVANCED_RESULTS, run) / "fold_metrics.csv")
    return pd.concat([pd.read_csv(latest_run(RESULTS / time, run) / "fold_metrics.csv")
                      for time in PREDICTION_TIMES], ignore_index=True)


def comparisons():
    rows = []
    for task, model in zip(("delay", "severity"), LIGHTGBM):
        score = SCORE[task]
        for starting_set, (with_calendar, without_calendar) in STARTING_SETS.items():
            kept = {arm: fold_metrics(model, arm, with_calendar) for arm in ARMS}
            removed = {arm: fold_metrics(model, arm, without_calendar) for arm in ARMS}
            pairs = [("calendar_removed", arm, kept[arm], removed[arm]) for arm in ARMS]
            for arm in ARMS[1:]:
                pairs += [("weather_without_calendar", arm, removed["railway"], removed[arm]),
                          ("weather_with_calendar", arm, kept["railway"], kept[arm]),
                          ("weather_instead_of_calendar", arm, kept["railway"], removed[arm])]
            for comparison, arm, reference, candidate in pairs:
                table = paired_differences(reference, candidate, score)
                means = (frame.groupby("prediction_time")[score].mean() for frame in (reference, candidate))
                reference_mean, candidate_mean = (table["prediction_time"].map(mean).to_numpy() for mean in means)
                table.insert(1, "candidate_score", candidate_mean)
                table.insert(1, "reference_score", reference_mean)
                for position, (name, value) in enumerate((("task", task), ("score", score),
                                                          ("starting_set", starting_set),
                                                          ("comparison", comparison), ("feature_set", arm))):
                    table.insert(position, name, value)
                rows.append(table)
    table = pd.concat(rows, ignore_index=True)
    key = ["task", "starting_set", "prediction_time"]
    cost = (table[(table["comparison"] == "calendar_removed") & (table["feature_set"] == "railway")]
            .set_index(key)["mean"])
    recovered = table["comparison"] == "weather_without_calendar"
    table["share_recovered"] = float("nan")
    table.loc[recovered, "share_recovered"] = (
        -table.loc[recovered, "mean"].to_numpy() / cost.reindex(pd.MultiIndex.from_frame(table.loc[recovered, key])).to_numpy())
    return table


def main():
    table = comparisons()
    table.to_csv(OUTPUT, index=False)
    shown = table[["task", "starting_set", "comparison", "feature_set", "prediction_time", "reference_score",
                   "candidate_score", "mean", "folds_improved", "reaches_minimum_gain", "share_recovered"]]
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.4f}".format):
        print(shown.to_string(index=False))
    print(f"\nwritten: {OUTPUT}")


if __name__ == "__main__":
    main()
