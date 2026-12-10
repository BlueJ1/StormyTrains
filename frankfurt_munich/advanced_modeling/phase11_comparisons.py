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
with the run), `candidate_hardware` and `reference_hardware` (the processor architecture and, for a run
fitted on a GPU, the GPU) and the two commits.

--write-readme also writes the tables of step 11.9 into README.md, between the markers
"BEGIN PHASE 11 COMPARISONS" and "END PHASE 11 COMPARISONS": one summary of the eleven comparisons and one
table per comparison by model family, with the counts at the minimum gain and at its sensitivity check,
where the configurations of the two runs come from, and how many pairs were made on different hardware.

Nothing is written unless every run of the 396 pairs exists and its newest saved run is the run of
the plan (audit_cv_results.metadata_problems). The second check matters for TabM, whose runs with
a search are saved in the folders of the earlier runs with the library's default settings (step
11.6): as long as an earlier feature set has only the old run there, a tuned TabM with heat would
be compared with an untuned TabM without. The script then lists the runs that are missing or
are not the planned ones, and stops with exit code 1. It does the same for a run whose saved
predictions are not on this machine (they are not in git).

Usage, once the runs exist:
    .venv/bin/python frankfurt_munich/advanced_modeling/phase11_comparisons.py [--write-readme]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
import forecast_comparisons
from _paths import HERE
from advanced_data import ADVANCED_RESULTS
from audit_cv_results import STEPS, active_arms, metadata_problems
from compare import MINIMUM_GAIN, SENSITIVITY_GAIN, reaches
from experiment_models import LIGHTGBM, LINEAR, RANDOM_FOREST, SVR, XGBOOST, configuration_source
from experiment_specs import PHASE11_STEPS, SOURCES, Run, latest_run, phase11_runs
from tuning import SCORE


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


def hardware(path, results_dir):
    """The processor architecture saved with a run and, where it was fitted on a GPU, the GPU (TabM, step 11.6)."""
    config = json.loads((results_dir / path / "config.json").read_text())
    parts = [config.get("runtime", {}).get("architecture", "not recorded"), config.get("device", {}).get("gpu")]
    return ", ".join(part for part in parts if part)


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
        for column, describe in (("configuration", origin), ("packages", packages), ("hardware", hardware),
                                 ("commit", commit)):
            values = {path: describe(path, results_dir) for path in table[side].unique()}
            table[f"{side}_{column}"] = table[side].map(values)
    return table


def summary(table):
    """Comparisons and how many reach the minimum gain (D12) in each direction, by comparison, stage and task."""
    return forecast_comparisons.summary(table, by=("contrast", "stage", "configuration", "task"))


# ---------------------------------------------------------------------------------------------------------------
# The tables of step 11.9 in README.md

BEGIN, END = "<!-- BEGIN PHASE 11 COMPARISONS -->", "<!-- END PHASE 11 COMPARISONS -->"
QUESTIONS = {
    "heat_vs_railway": "heat against railway only: does the heat column help?",
    "extreme_weather_vs_railway": "extreme weather against railway only: does the extreme-weather column help?",
    "extreme_weather_vs_heat": "extreme weather against heat: do rain and gusts add anything to heat?",
    "heat_vs_weather":
        "heat against observed weather: does one column do what the 14 observed-weather columns did not?",
    "extreme_weather_vs_weather":
        "extreme weather against observed weather: does one column do what the 14 observed-weather columns did not?",
    "forecast_heat_vs_forecast": "forecasts plus heat against forecasts: does heat add to the forecasts?",
    "forecast_extreme_weather_vs_forecast":
        "forecasts plus extreme weather against forecasts: does extreme weather add to the forecasts?",
    "forecast_heat_vs_heat": "forecasts plus heat against heat: do the forecasts add to heat?",
    "forecast_extreme_weather_vs_extreme_weather":
        "forecasts plus extreme weather against extreme weather: do the forecasts add to extreme weather?",
    "forecast_heat_vs_railway": "forecasts plus heat against railway only: does the combination help?",
    "forecast_extreme_weather_vs_railway":
        "forecasts plus extreme weather against railway only: does the combination help?",
}
CHOSEN = "nested tuning with chosen feature groups"
FAMILIES = ("Linear and logistic regression", "LightGBM, fixed configuration", "XGBoost, fixed configuration",
            "LightGBM, nested tuning", "XGBoost, nested tuning", "Random forest, nested tuning",
            "SVR, nested tuning", f"LightGBM, {CHOSEN}", f"XGBoost, {CHOSEN}",
            "MLP", "Multi-task MLP", "TabM", "Two-stage models", "Plain averages", "Weighted ensemble", "Stacking")


def model_family(row):
    """The model family of a comparison row, for the tables of step 11.9 (one of FAMILIES)."""
    step, model = str(row.step), row.model
    variant = row.variant if isinstance(row.variant, str) else ""
    if step in ("7.1", "7.2", "7.4"):
        return {"7.1": "MLP", "7.2": "Multi-task MLP", "7.4": "TabM"}[step]
    if step in ("5.1", "5.3", "5.4"):
        return {"5.1": "Plain averages", "5.3": "Weighted ensemble", "5.4": "Stacking"}[step]
    if step not in ("0.7", "0.8"):
        return "Two-stage models"
    if model in LINEAR:
        return "Linear and logistic regression"
    name = ("LightGBM" if model in LIGHTGBM else "XGBoost" if model in XGBOOST
            else "Random forest" if model in RANDOM_FOREST else "SVR" if model in SVR else None)
    if name is None:
        raise ValueError(f"no model family for {model} in step {step}")
    if step == "0.7":
        return f"{name}, fixed configuration"
    return f"{name}, {CHOSEN}" if variant == "auto_groups" else f"{name}, nested tuning"


LIBRARIES = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}
LINEAR_SETTINGS = "fixed settings for the linear model"


def short_configuration(text):
    """A configuration origin in plain words, without time stamps and task suffixes, so that both tasks share
    one description. A flat search was made with railway features only or with observed weather (the folder
    name ends in _weather); it chose one configuration with all five folds."""
    for old, new in (("_classifier", ""), ("logistic_regression", "the linear model"),
                     ("linear_regression", "the linear model")):
        text = text.replace(old, new)
    parts = []
    for part in text.split("; "):
        if part.startswith("flat search "):
            names = sorted({name.split("/")[0] for name in part.removeprefix("flat search ").split(", ")})
            inputs = {name.endswith("_weather") for name in names}
            if len(inputs) != 1:
                raise ValueError(f"flat searches with different inputs in one configuration: {names}")
            models = " and ".join(LIBRARIES[name.removesuffix("_weather")] for name in names)
            part = f"flat search of {models} with {'observed weather' if inputs.pop() else 'railway features only'}"
        parts.append(part)
    return "; ".join(parts)


def configurations(rows):
    """Where the configurations of the two runs come from, for one row of a family table."""
    described = []
    for kind, part in rows.groupby("configuration", sort=True):
        candidate = sorted({short_configuration(text) for text in part["candidate_configuration"]})
        reference = sorted({short_configuration(text) for text in part["reference_configuration"]})
        if kind == "tuned per arm":
            described.append(f"each run tuned on its own ({'; '.join(candidate)})")
        elif kind == "same configuration":
            described.append(f"same configuration in both runs ({'; '.join(candidate)})")
        else:
            # what both sides share is said once, after the two that differ
            shared = [text.removesuffix(f"; {LINEAR_SETTINGS}") for text in (*candidate, *reference)]
            both = f"; {LINEAR_SETTINGS} in both" if all(
                text.endswith(LINEAR_SETTINGS) for text in (*candidate, *reference)) else ""
            if both:
                candidate, reference = shared[:len(candidate)], shared[len(candidate):]
            label = "**pipeline comparison**" if kind == "different flat configuration" else kind
            described.append(f"{label}: {'; '.join(candidate)} against {'; '.join(reference)}{both}")
    return ". ".join(described)


def counted(rows, task):
    """n, how many means reach the minimum gain for the first-named and for the second-named feature set, the
    same at the sensitivity gain, and the mean of the means, for the rows of one task."""
    rows = rows[rows["task"].eq(task)]
    score = SCORE[task]

    def count(sign, gains):
        return sum(reaches(sign * mean, score, gains) for mean in rows["mean"])
    return {"n": len(rows), "better": count(1, MINIMUM_GAIN), "worse": count(-1, MINIMUM_GAIN),
            "better_strict": count(1, SENSITIVITY_GAIN), "worse_strict": count(-1, SENSITIVITY_GAIN),
            "lower": int((rows["mean"] < 0).sum()), "mean": rows["mean"].mean() if len(rows) else float("nan")}


def cells(rows):
    """The number cells of one table row (NUMBERS). A task without comparisons leaves its cells empty."""
    def mean(value, digits):
        text = f"{value:+.{digits}f}"
        return text[1:] if float(text) == 0 else text  # a mean that rounds to zero has no sign

    def task_cells(task, digits, strict):
        numbers = counted(rows, task)
        if not numbers["n"]:
            return [""] * (4 if strict else 3)
        reached = [f"{numbers['better']} / {numbers['worse']}"]
        if strict:
            reached.append(f"{numbers['better_strict']} / {numbers['worse_strict']}")
        return [*reached, f"{numbers['lower']} of {numbers['n']}", mean(numbers["mean"], digits)]
    return [*task_cells("delay", 3, False), *task_cells("severity", 4, True)]


NUMBERS = ["Delay: reaches 0.1 min (for / against)", "Delay: lower", "Delay: mean difference (min RMSE)",
           "Severity: reaches 0.003 log loss (for / against)", "Severity: reaches 0.01 log loss (for / against)",
           "Severity: lower", "Severity: mean difference (log loss)"]


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join([*lines, *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)])


def crossed_hardware(part, different):
    """Which pairs of runs of one table row were made on different hardware, by task."""
    notes = []
    for task, rows in part.drop_duplicates(["candidate", "reference"]).groupby("task", sort=False):
        crossed = int(different[rows.index].sum())
        if crossed:
            notes.append(task if crossed == len(rows) else f"{task} ({crossed} of {len(rows)} pairs of runs)")
    return ", ".join(notes)


def readme_tables(table):
    """The tables of step 11.9: the eleven comparisons in one summary, then one table per comparison by model
    family. A comparison is one pair of runs at one prediction time; its mean is the mean of the five paired
    fold differences, first-named feature set minus second-named, so negative favors the first-named one."""
    table = table.assign(family=table.apply(model_family, axis=1))
    different = table["candidate_hardware"].ne(table["reference_hardware"])
    pairs = table.drop_duplicates(["candidate", "reference"])
    output = [
        "#### The eleven comparisons of Phase 11 (step 11.9)",
        "",
        f"Written by `phase11_comparisons.py` from {len(pairs)} pairs of runs. A pair is the same model variant "
        "with two feature sets, on the same rows and folds. One pair at one prediction time is a comparison, and "
        f"there are {len(table):,} of them. Every one is exploratory (rule 4 of the plan). The result of a "
        "comparison is the mean of its five paired fold differences in error, the first-named feature set minus "
        "the second-named one, so a negative mean favors the first-named feature set.",
        "",
        "- \"Reaches ... (for / against)\" counts the comparisons whose mean favors the first-named feature set "
        "by at least the given gain, and after the slash those that favor the second-named one. The gains are "
        "the minimum gain of D12 (0.1 min RMSE, 0.003 log loss) and its stricter check for the log loss (0.01).",
        "- \"Lower\" counts the comparisons in which the first-named feature set has the lower mean error, "
        "however small the difference, out of all comparisons of the row. The totals differ between the targets "
        "because SVR predicts the delay only and because the two-stage models and the plain averages have "
        "different numbers of variants per target.",
        "- \"Mean difference\" is the mean over the comparisons of the row.",
        "",
        "Every pair, with its fold differences and the configuration, package versions, hardware and commit of "
        "both runs, is in [results/phase11_comparisons.csv](results/phase11_comparisons.csv). Its column "
        "`contrast` names the comparison (`heat_vs_railway` and so on).",
        "",
        markdown_table(["Comparison", *NUMBERS],
                       [[QUESTIONS[contrast], *cells(rows)] for contrast, rows in table.groupby("contrast", sort=False)]),
        "",
        "The tables below split each comparison by model family. Two columns say what else differs between the "
        "two runs of a pair, besides the feature set (D21):",
        "",
        "- \"Configurations of the two runs\". A nested search tunes each run on its own, inside the CV. A flat "
        "search is an earlier search that chose one configuration with all five folds; runs with a fixed "
        "configuration reuse it. A row marked **pipeline comparison** pairs two fixed configurations from "
        "different flat searches, so it compares two pipelines and not the feature sets alone.",
        f"- \"Runs on different hardware\". {int(different[pairs.index].sum())} of the {len(pairs)} pairs compare "
        "runs made on different hardware (a run on an arm64 laptop with a run on an x86 server, or TabM runs on two "
        "GPU types), so their differences can contain an effect of the hardware. The column names the target "
        "whose pairs are affected.",
    ]
    for contrast, rows in table.groupby("contrast", sort=False):
        body = []
        for family in FAMILIES:
            part = rows[rows["family"].eq(family)]
            if not part.empty:
                body.append([family, *cells(part), configurations(part), crossed_hardware(part, different)])
        output += ["", f"**{QUESTIONS[contrast][0].upper()}{QUESTIONS[contrast][1:]}**", "",
                   markdown_table(["Models", *NUMBERS, "Configurations of the two runs",
                                   "Runs on different hardware"], body)]
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    parser.add_argument("--write-readme", action="store_true",
                        help="also write the tables of step 11.9 into README.md")
    args = parser.parse_args()
    try:
        table = comparisons(args.results_dir)
    except ValueError as error:
        raise SystemExit(str(error))
    table.to_csv(args.results_dir / OUTPUT.name, index=False)
    print(summary(table).to_string(index=False))
    if args.write_readme:
        readme = HERE / "README.md"
        before, sep, remainder = readme.read_text().partition(BEGIN)
        _, close, after = remainder.partition(END)
        if not sep or not close:
            raise ValueError("the README needs both markers of the Phase 11 comparisons")
        # read back from the saved file, so that the README shows what the file holds
        saved = pd.read_csv(args.results_dir / OUTPUT.name)
        readme.write_text(before + BEGIN + "\n\n" + readme_tables(saved) + "\n\n" + END + after)


if __name__ == "__main__":
    main()
