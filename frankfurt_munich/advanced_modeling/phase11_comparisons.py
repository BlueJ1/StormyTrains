"""The eleven comparisons of Phase 11 (heat and extreme weather; modelling plan, decision D21 and step 11.9).

Each Phase 11 run is paired with the run of the same step, model and variant with another
feature set, on the same rows and folds, and compared with compare.py (descriptive, judged by
the minimum gain of D12: 0.1 min RMSE, 0.003 log loss; the summary also counts its sensitivity
check, 0.01 log loss with RMSE unchanged). Negative means favor the first-named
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

Each row also says where its two runs come from (step 11.9): `candidate_configuration` and
`reference_configuration` (the nested search with its number of candidates, or the flat searches
a fixed configuration comes from, through the members of an average and the fitted members of
the weighted ensemble and stacking too), `candidate_packages`
and `reference_packages` (the Python and package versions and the processor architecture saved
with the run) and the two commits.

Nothing is written unless every run of the 396 pairs exists and its newest saved run is the run of
the plan (audit_cv_results.metadata_problems). The second check matters for TabM, whose runs with
a search are saved in the folders of the earlier runs with the library's default settings (step
11.6): as long as an earlier feature set has only the old run there, a tuned TabM with heat would
be compared with an untuned TabM without. The script then lists the runs that are missing or
are not the planned ones, and stops with exit code 1. It does the same for a run whose saved
predictions are not on this machine (they are not in git).

Usage, once the runs exist:
    .venv/bin/python frankfurt_munich/advanced_modeling/phase11_comparisons.py
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import _paths  # noqa: F401  shared modelling code and dataset builders
import forecast_comparisons
from advanced_data import ADVANCED_RESULTS
from audit_cv_results import STEPS, active_arms, metadata_problems
from experiment_models import configuration_source
from experiment_specs import PHASE11_STEPS, SOURCES, Run, latest_run, phase11_runs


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


def unusable_runs(results_dir=ADVANCED_RESULTS):
    """{run name: why it cannot be compared} for the runs of the pairs that are missing or are not the planned run.

    A run made by the Phase 11 code gets the full check of the output audit, a run of an earlier
    phase the part its saved configuration can answer (audit_cv_results.metadata_problems)."""
    phase11 = {run.name for step in PHASE11_STEPS for run in phase11_runs(step)}
    problems = {}
    for _, *runs in pairs():
        for run in runs:
            if run.name in problems:
                continue
            try:
                out = latest_run(results_dir, run)
            except FileNotFoundError:
                problems[run.name] = ["no saved run"]
                continue
            config = json.loads((out / "config.json").read_text())
            problems[run.name] = metadata_problems(run, config, phase11=run.name in phase11,
                                                   results_dir=results_dir)
            if not (out / "oof_predictions.parquet").is_file():
                # the predictions are not in git, so a folder from a clone has config.json alone
                problems[run.name].append("its saved predictions (oof_predictions.parquet) are not here")
    return {name: found for name, found in problems.items() if found}


def origin(path, results_dir):
    """Where a run's configuration comes from, for the comparison table (step 11.9)."""
    config = json.loads((results_dir / path / "config.json").read_text())
    if "search" in config:
        return f"nested search, {config['search']['n_configs']} candidates"
    sources = forecast_comparisons.configuration_sources(results_dir / path, results_dir)
    fixed = set()
    # The weighted ensemble and stacking (5.3, 5.4) fit their members again, each with its own fixed
    # configuration. Runs of Phase 11 record them; for earlier runs they follow from the feature set.
    flat_weather = bool(config.get("weather") or config.get("forecast"))
    for recipe in config.get("combination", {}).values():
        recorded = recipe.get("configuration_sources", {})
        for member in recipe.get("members", []):
            source = recorded[member] if member in recorded else configuration_source(member, flat_weather)
            (sources if source else fixed).add(source or member)
    parts = ["flat search " + ", ".join(sorted(sources))] if sources else []
    if fixed:
        parts.append("fixed settings for " + ", ".join(sorted(fixed)))
    return "; ".join(parts) or "fixed settings, no search"


def packages(path, results_dir):
    """The Python and package versions and the processor architecture saved with a run."""
    runtime = json.loads((results_dir / path / "config.json").read_text()).get("runtime", {})
    return ", ".join(f"{name} {version}" for name, version in runtime.items())


def commit(path, results_dir):
    return json.loads((results_dir / path / "config.json").read_text()).get("git_commit", "")


def comparisons(results_dir=ADVANCED_RESULTS):
    problems = unusable_runs(results_dir)
    if problems:
        blocked = sum(candidate.name in problems or reference.name in problems for _, candidate, reference in pairs())
        raise ValueError(
            f"{blocked} of the {len(list(pairs()))} pairs cannot be scored, because {len(problems)} runs are "
            "missing or are not the planned runs:\n"
            + "\n".join(f"  {name}: {'; '.join(found)}" for name, found in sorted(problems.items())))
    table = forecast_comparisons.comparisons(results_dir, pairs=pairs)
    table = table.assign(evaluation="exploratory", stage=table.apply(stage, axis=1))
    for side in ("candidate", "reference"):
        for column, describe in (("configuration", origin), ("packages", packages), ("commit", commit)):
            values = {path: describe(path, results_dir) for path in table[side].unique()}
            table[f"{side}_{column}"] = table[side].map(values)
    return table


def summary(table):
    """Comparisons and how many reach the minimum gain (D12) in each direction, by comparison, stage and task."""
    return forecast_comparisons.summary(table, by=("contrast", "stage", "configuration", "task"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    args = parser.parse_args()
    try:
        table = comparisons(args.results_dir)
    except ValueError as error:
        raise SystemExit(str(error))
    table.to_csv(args.results_dir / OUTPUT.name, index=False)
    print(summary(table).to_string(index=False))


if __name__ == "__main__":
    main()
