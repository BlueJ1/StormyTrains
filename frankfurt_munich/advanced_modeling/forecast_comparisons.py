"""Forecast runs against the matching runs with other feature sets (step 10.9, decision D17).

Each forecast run is paired with the run of the same step, model and variant with another
feature set, on the same rows and folds, and compared with compare.py (descriptive, judged by
the minimum gain of D12: 0.1 min RMSE, 0.003 log loss; the summary also counts its sensitivity check,
0.01 log loss with RMSE unchanged):

    forecast_vs_railway            forecasts alone against railway only
    forecast_vs_weather            forecasts alone against observed weather
    weather_forecast_vs_weather    observations plus forecasts against observations
    weather_forecast_vs_forecast   observations plus forecasts against forecasts alone

A pair is skipped when the run it is compared with does not exist (railway only has no run for
steps 1.5, 3.2 or 3.4, and the forecast group ablations of 3.1 exist only with forecasts). Negative means favor
the forecast run (the candidate).

The CSV keeps every pair; the summary leaves out the rows marked in `excluded`: the
recorded-route leakage diagnostic of 0.7, and pairs whose two runs have the same inputs at every
horizon (group-ablation variants of 3.1 that contain neither run's weather, such as timetable-only
or a railway add-one), which test nothing. Ties between runs with different inputs are kept.

`configuration` says how the two runs were configured: "tuned per arm" (nested searches, one per feature set),
"search in one run only" (one run has a nested search and the other not, which happens for TabM
while runs with the library's default settings and runs with the search of plan step 11.6 lie in
the same folders),
"same configuration", or "different flat configuration": fixed-configuration boosters take the
flat search of their own feature set (D2), so a forecast run uses the observed-weather configuration and
its railway-only counterpart the railway one. Such a pair compares two pipelines, not inputs alone.

Usage:
    .venv/bin/python frankfurt_munich/advanced_modeling/forecast_comparisons.py
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
from advanced_data import ADVANCED_RESULTS
from audit_cv_results import STEPS, active_arms
from compare import MINIMUM_GAIN, SENSITIVITY_GAIN, compare_runs, reaches
from experiment_models import MODELS, RANDOM_FOREST, SVR
from experiment_specs import latest_run
from tuning import SCORE

CONTRASTS = {
    "forecast_vs_railway": ({"forecast": True, "weather": False}, {"forecast": False, "weather": False}),
    "forecast_vs_weather": ({"forecast": True, "weather": False}, {"forecast": False, "weather": True}),
    "weather_forecast_vs_weather": ({"forecast": True, "weather": True}, {"forecast": False, "weather": True}),
    "weather_forecast_vs_forecast": ({"forecast": True, "weather": True}, {"forecast": True, "weather": False}),
}
OUTPUT = ADVANCED_RESULTS / "forecast_arm_comparisons.csv"


def evaluation(*paths):
    kinds = {json.loads((path / "config.json").read_text())["evaluation"] for path in paths}
    if not kinds <= {"nested", "prespecified"}:
        return "exploratory"
    return "nested" if "nested" in kinds else "prespecified"


def pairs():
    """(comparison name, candidate run, run it is compared with) for every matched pair.

    The random forest and SVR runs of step 0.8 (added 25 November 2026) are left out, so the
    comparisons stay those of step 10.9 until the group decides to include them."""
    registered = {run.name: run for run in active_arms(STEPS) if run.model not in (*RANDOM_FOREST, *SVR)}
    for contrast, (candidate_arm, reference_arm) in CONTRASTS.items():
        for run in registered.values():
            if (run.forecast, run.weather) != (candidate_arm["forecast"], candidate_arm["weather"]):
                continue
            reference = replace(run, **reference_arm)
            if reference.name in registered:
                yield contrast, run, reference


def configuration_sources(path, results_dir):
    """The flat searches a run's configuration comes from, through saved ensemble members too."""
    config = json.loads((path / "config.json").read_text())
    sources = {config["configuration_source"]} if config.get("configuration_source") else set()
    for member in config.get("members", []):
        sources |= configuration_sources(results_dir / member, results_dir)
    return sources


def configuration(candidate_path, reference_path, results_dir):
    configs = [json.loads((path / "config.json").read_text()) for path in (candidate_path, reference_path)]
    searches = ["search" in config for config in configs]
    if all(searches):
        return "tuned per arm"
    if any(searches):
        return "search in one run only"
    same = (configuration_sources(candidate_path, results_dir)
            == configuration_sources(reference_path, results_dir))
    return "same configuration" if same else "different flat configuration"


def inputs(features):
    """The saved input columns per horizon, as a comparable set."""
    def columns(value):
        if isinstance(value, dict):
            return frozenset(column for part in value.values() for column in part)
        return frozenset(value)
    return {pt: columns(value) for pt, value in features.items()}


def excluded(run, candidate_path, reference_path):
    if run.diagnostic:
        return "recorded-route diagnostic"
    features = [json.loads((path / "config.json").read_text()).get("features")
                for path in (candidate_path, reference_path)]
    if all(features) and inputs(features[0]) == inputs(features[1]):
        return "same inputs"
    return ""


def comparisons(results_dir=ADVANCED_RESULTS, pairs=pairs):
    tables = []
    for contrast, run, reference in pairs():
        candidate_path, reference_path = (latest_run(results_dir, r) for r in (run, reference))
        task = MODELS[run.model][0]
        table = compare_runs(reference_path, candidate_path, task)
        tables.append(table.assign(
            contrast=contrast, step=run.step, task=task, model=run.model, variant=run.variant,
            evaluation=evaluation(reference_path, candidate_path),
            configuration=configuration(candidate_path, reference_path, results_dir),
            excluded=excluded(run, candidate_path, reference_path),
            candidate=str(candidate_path.relative_to(results_dir)),
            reference=str(reference_path.relative_to(results_dir))))
    columns = ["contrast", "step", "task", "model", "variant", "evaluation", "configuration", "excluded",
               "prediction_time"]
    table = pd.concat(tables, ignore_index=True)
    return table[columns + [c for c in table if c not in columns]]


def family(row):
    if row.model == "lightgbmlss" or row.model.startswith("lightgbmlss"):
        return "lightgbmlss (unstable)"
    if str(row.step) in ("4.2", "6.5"):
        return "distribution models"
    if str(row.step) in ("6.3", "7.1", "7.2", "7.3", "7.4", "7.5"):
        return "EBM and neural networks"
    return "linear and boosters"


def summary(table, by=("contrast", "family", "task")):
    """Comparisons and how many reach the minimum gain (D12) in each direction, without the excluded rows;
    `*_sensitivity` counts the same with the sensitivity check of D12 (0.01 log loss, RMSE unchanged)."""
    table = table[table["excluded"].fillna("").eq("")]
    score = table["task"].map(SCORE)

    def count(sign, gains):
        return [reaches(sign * mean, name, gains) for mean, name in zip(table["mean"], score)]

    table = table.assign(family=table.apply(family, axis=1), reference_better=count(-1, MINIMUM_GAIN),
                         candidate_sensitivity=count(1, SENSITIVITY_GAIN),
                         reference_sensitivity=count(-1, SENSITIVITY_GAIN))
    return table.groupby(list(by)).agg(
        comparisons=("mean", "size"), candidate_reaches_d12=("reaches_minimum_gain", "sum"),
        reference_reaches_d12=("reference_better", "sum"),
        candidate_reaches_sensitivity=("candidate_sensitivity", "sum"),
        reference_reaches_sensitivity=("reference_sensitivity", "sum"),
        candidate_lower=("mean", lambda m: int((m < 0).sum()))).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    args = parser.parse_args()
    table = comparisons(args.results_dir)
    table.to_csv(args.results_dir / OUTPUT.name, index=False)
    print(summary(table).to_string(index=False))


if __name__ == "__main__":
    main()
