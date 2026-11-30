"""The eleven comparisons of Phase 11 (heat and extreme weather; modelling plan, decision D21 and step 11.9).

Each Phase 11 run is paired with the run of the same step, model and variant with another
feature set, on the same rows and folds, and compared with compare.py (descriptive, judged by
the minimum gain of D12: 0.1 min RMSE, 0.003 log loss). Negative means favor the first-named
feature set (the candidate):

    heat_vs_railway, extreme_weather_vs_railway         does the column help
    extreme_weather_vs_heat                             do rain and gusts add anything to heat
    heat_vs_weather, extreme_weather_vs_weather         does one column do what 14 did not
    forecast_heat_vs_forecast,
    forecast_extreme_weather_vs_forecast                does the column add to the forecasts
    forecast_heat_vs_heat,
    forecast_extreme_weather_vs_extreme_weather         do the forecasts add to the column
    forecast_heat_vs_railway,
    forecast_extreme_weather_vs_railway                 the combination against railway only

Every comparison is labelled exploratory, also where both runs have nested tuning: the columns
and their onsets were chosen after their effect had been seen on all five folds (rule 4).

`configuration` is as in forecast_comparisons.py. In runs with a fixed configuration (D2), heat
or extreme weather alone use the railway-only flat search and a forecast combination the one of
its forecast run, so five of the eleven comparisons have the "same configuration" and differ in
the new column only; the other six have a "different flat configuration" and compare two
pipelines, not inputs alone (D21).

Usage, once the runs exist:
    .venv/bin/python frankfurt_munich/advanced_modeling/phase11_comparisons.py
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _paths  # noqa: F401  shared modelling code and dataset builders
import forecast_comparisons
from advanced_data import ADVANCED_RESULTS
from audit_cv_results import STEPS, active_arms
from experiment_specs import PHASE11_STEPS, SOURCES, Run, phase11_runs


def arm(*sources):
    return {source: source in sources for source in SOURCES}


RAILWAY, WEATHER, FORECAST = arm(), arm("weather"), arm("forecast")
HEAT, EXTREME = arm("heat"), arm("extreme_weather")
FORECAST_HEAT, FORECAST_EXTREME = arm("forecast", "heat"), arm("forecast", "extreme_weather")
# (candidate feature set, feature set it is compared with)
CONTRASTS = {f"{Run('', '', **candidate).arm}_vs_{Run('', '', **reference).arm}": (candidate, reference)
             for candidate, reference in (
                 (HEAT, RAILWAY), (EXTREME, RAILWAY), (EXTREME, HEAT), (HEAT, WEATHER), (EXTREME, WEATHER),
                 (FORECAST_HEAT, FORECAST), (FORECAST_EXTREME, FORECAST),
                 (FORECAST_HEAT, HEAT), (FORECAST_EXTREME, EXTREME),
                 (FORECAST_HEAT, RAILWAY), (FORECAST_EXTREME, RAILWAY))}
OUTPUT = ADVANCED_RESULTS / "phase11_comparisons.csv"
STAGES = {"0.7": "screen, fixed configuration (11.4)", "0.8": "standard models, nested tuning (11.5)",
          "7.1": "neural networks (11.6)", "7.2": "neural networks (11.6)", "7.4": "neural networks (11.6)",
          "5.1": "ensembles (11.7)", "5.3": "ensembles (11.7)", "5.4": "ensembles (11.7)"}


def pairs():
    """(comparison name, candidate run, run it is compared with) for every matched pair.

    The candidates are the Phase 11 runs with one of the four new feature sets. The run it is
    compared with comes from Phase 11 or from the earlier phases."""
    candidates = [run for step in PHASE11_STEPS for run in phase11_runs(step)]
    known = {run.name for run in (*active_arms(STEPS), *candidates)}
    for contrast, (candidate_arm, reference_arm) in CONTRASTS.items():
        for run in candidates:
            reference = replace(run, **reference_arm)
            if run.arm_flags == candidate_arm and reference.name in known:
                yield contrast, run, reference


def stage(row):
    if str(row.step) == "0.8" and row.variant == "auto_groups":
        return "chosen feature groups, nested tuning (11.5)"
    return STAGES.get(str(row.step), "two-stage models (11.7)")


def comparisons(results_dir=ADVANCED_RESULTS):
    table = forecast_comparisons.comparisons(results_dir, pairs=pairs)
    return table.assign(evaluation="exploratory", stage=table.apply(stage, axis=1))


def summary(table):
    """Comparisons and how many reach the minimum gain (D12) in each direction, by comparison, stage and task."""
    return forecast_comparisons.summary(table, by=("contrast", "stage", "configuration", "task"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    args = parser.parse_args()
    table = comparisons(args.results_dir)
    table.to_csv(args.results_dir / OUTPUT.name, index=False)
    print(summary(table).to_string(index=False))


if __name__ == "__main__":
    main()
