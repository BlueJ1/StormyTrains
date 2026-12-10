"""Impact of every single feature (modelling plan step 11.8).

On the full feature set with all weather (every railway group, observed weather, forecasts, heat
and extreme weather: 48 columns at 24 h and 6 h, 51 from 1 h on), for linear and logistic
regression and LightGBM with a fixed configuration, both tasks. The step extends the group
ablation (3.1) and the group importance (3.2) from feature groups to single columns:

(a) Refits. Each column is dropped from the full set (`drop_<column>`, compared with `full`) and
    added to the timetable-only set (`add_<column>`, compared with `timetable`). Each variant is
    a run of step 11.8 in the usual run format, compared by the paired fold differences.
(b) Permutation importance on the validation folds of the `full` run: the rise of the choosing
    metric (log loss or RMSE) when one column is shuffled, five repeats (permutation.csv).
(c) SHAP values of LightGBM in the `full` run (pred_contrib): the mean absolute value per column
    (shap.csv) and, for the heat and the extreme-weather column, the mean SHAP value by the value
    of the column, in bins (shap_shape.csv).

When several columns carry overlapping information, shuffling or dropping one of them can
understate their joint importance. So every weather group with more than one column is also dropped
(`drop_group_<group>`) and permuted (`group:<group>`) as a whole. Heat and extreme weather are
groups of one column each, and the extreme-weather column contains the heat part, so the two
are also dropped and permuted together (`drop_group_heat_extreme_weather`; added on 2 December
2026, before any run of the step was made).

Every result is exploratory (rule 4): LightGBM uses the flat-search configuration of the
observed-weather models, like every fixed-configuration run with observed weather or forecasts.

Usage (the runs, their audit, then the tables):
    .venv/bin/python frankfurt_munich/advanced_modeling/run_advanced.py 11.8 --jobs 8
    .venv/bin/python frankfurt_munich/advanced_modeling/audit_cv_results.py --impact --commit <commit of the runs>
    .venv/bin/python frankfurt_munich/advanced_modeling/feature_impact.py --write-readme
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
from _paths import HERE
from cv import TARGETS, class_probabilities, score_fold
from data import PREDICTION_TIMES
from extreme_weather_columns import EXTREME_LOG, HEAT_LOG
from features import feature_groups
from folds import cv_folds
from group_selection import columns_for, group_permutation

STEP = "11.8"
ALL_WEATHER = {"weather": True, "forecast": True, "heat": True, "extreme_weather": True}
# Heat and extreme weather, dropped and permuted together: the extreme-weather column contains the heat part.
JOINT = "heat_extreme_weather"
MODELS = ("linear_regression", "logistic_regression", "lightgbm", "lightgbm_classifier")
# Bins of the heat and extreme-weather columns (log(1 + value)) for the shape of their SHAP values.
SHAPE_EDGES = (0.0, 1.0, 2.0, 3.0, np.inf)
BEGIN, END = "<!-- BEGIN FEATURE IMPACT -->", "<!-- END FEATURE IMPACT -->"


def full_groups(prediction_time):
    """The feature groups of the full set with all weather at one prediction time."""
    return feature_groups(prediction_time, **ALL_WEATHER)


def joint_groups(prediction_time):
    """The sets of columns that are dropped and permuted as a whole: {name: (numeric, categorical)}.

    Every weather group with more than one column, and heat with extreme weather."""
    groups = full_groups(prediction_time)
    railway = feature_groups(prediction_time)
    joint = {name: columns for name, columns in groups.items()
             if name not in railway and len(columns[0]) + len(columns[1]) > 1}
    joint[JOINT] = ((*groups["heat"][0], *groups["extreme_weather"][0]), ())
    return joint


def variants():
    """Every variant of the step, as listed before running: full, timetable-only, each column added and
    dropped, and each joint group dropped. Listed at 1 h, where every column exists."""
    groups = full_groups("1h")
    numeric, categorical = columns_for(groups, groups)
    timetable = {*groups["timetable"][0], *groups["timetable"][1]}
    columns = numeric + categorical
    return ("full", "timetable", *(f"add_{column}" for column in columns if column not in timetable),
            *(f"drop_{column}" for column in columns), *(f"drop_group_{group}" for group in joint_groups("1h")))


def variant_columns(variant, prediction_time):
    """The numeric and categorical columns of a variant at a prediction time, in the order of the full set.

    None when the variant does not exist there: a column of the current-delay group at 24 h or 6 h."""
    groups = full_groups(prediction_time)
    numeric, categorical = columns_for(groups, groups)
    timetable = {*groups["timetable"][0], *groups["timetable"][1]}
    if variant == "full":
        kept = {*numeric, *categorical}
    elif variant == "timetable":
        kept = timetable
    elif variant.startswith("add_"):
        column = variant.removeprefix("add_")
        if column not in numeric + categorical:
            return None
        if column in timetable:
            raise ValueError(f"{column} is in the timetable-only set already")
        kept = timetable | {column}
    elif variant.startswith("drop_group_"):
        dropped = joint_groups(prediction_time)[variant.removeprefix("drop_group_")]
        kept = {*numeric, *categorical} - {*dropped[0], *dropped[1]}
    elif variant.startswith("drop_"):
        column = variant.removeprefix("drop_")
        if column not in numeric + categorical:
            return None
        kept = {*numeric, *categorical} - {column}
    else:
        raise ValueError(f"unknown variant {variant!r} of step {STEP}")
    return [c for c in numeric if c in kept], [c for c in categorical if c in kept]


def permutation_units(prediction_time):
    """What is shuffled on the validation rows: each column on its own, then each joint group as a whole."""
    groups = full_groups(prediction_time)
    numeric, categorical = columns_for(groups, groups)
    units = {column: ((column,), ()) for column in numeric}
    units.update({column: ((), (column,)) for column in categorical})
    units.update({f"group:{name}": columns for name, columns in joint_groups(prediction_time).items()})
    return units


def lightgbm_shap(model, X):
    """TreeSHAP values of a LightGBM pipeline: an array (rows, classes, columns) and the column names.

    A regressor has one class. The last entry of each class in LightGBM's output, the expected value, is left out."""
    encoded = model.named_steps["categories"].transform(X)
    booster = model.named_steps["model"].booster_
    values = np.asarray(booster.predict(encoded, pred_contrib=True, num_threads=1))
    return values.reshape(len(X), -1, encoded.shape[1] + 1)[:, :, :-1], list(encoded.columns)


def shap_shape(values, columns, X, classes):
    """Mean SHAP value of the heat and the extreme-weather column by the size of the column.

    Bins of log(1 + value): missing, 0, and (0, 1], (1, 2], (2, 3], above 3. One row per column, bin and class."""
    output = []
    for feature in (HEAT_LOG, EXTREME_LOG):
        column = X[feature].to_numpy(dtype=float)
        bins = np.where(np.isnan(column), "missing", np.where(column == 0, "0", ""))
        for lower, upper in zip(SHAPE_EDGES, SHAPE_EDGES[1:]):
            label = f"({lower:g}, {upper:g}]" if np.isfinite(upper) else f"above {lower:g}"
            bins = np.where((column > lower) & (column <= upper), label, bins)
        contribution = values[:, :, columns.index(feature)]
        for label in pd.unique(bins):
            selected = bins == label
            for index, name in enumerate(classes):
                output.append({"feature": feature, "bin": label, "class": name, "rows": int(selected.sum()),
                               "mean_value": float(np.nanmean(column[selected])) if label != "missing" else np.nan,
                               "mean_shap": float(contribution[selected, index].mean())})
    return pd.DataFrame(output)


def column_importance(rows, prediction_time, task, factory, numeric, categorical):
    """CV of the full set with the permutation importance of every column and joint group and, for
    LightGBM, the SHAP values.

    Returns the fold metrics and predictions of an ordinary run, and three tables with
    prediction_time and fold: permutation (unit, repeat, score_increase), SHAP (feature,
    mean_abs_shap) and the SHAP shape of the heat and extreme-weather columns. The last two are
    empty for a model that is not LightGBM."""
    target = TARGETS[task]
    rows = rows[rows[target].notna()]
    columns = numeric + categorical
    units = permutation_units(prediction_time)
    metrics, predictions, permutations, contributions, shapes = [], [], [], [], []
    for fold, training, validation in cv_folds(rows):
        train, valid = rows.loc[training], rows.loc[validation]
        model = factory(numeric, categorical).fit(train[columns], train[target])
        X = valid[columns]
        prediction = class_probabilities(model, X) if task == "severity" else model.predict(X)
        row, out = score_fold(valid, prediction_time, fold, task, len(train), prediction)
        metrics.append(row)
        predictions.append(out)
        labels = {"prediction_time": prediction_time, "fold": fold}
        permutations.append(group_permutation(model, X, valid[target], task, units)
                            .rename(columns={"group": "unit"}).assign(**labels))
        estimator = getattr(model, "named_steps", {}).get("model")
        if hasattr(estimator, "booster_"):
            values, names = lightgbm_shap(model, X)
            contributions.append(pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=(0, 1))})
                                 .assign(**labels))
            classes = list(estimator.classes_) if task == "severity" else ["delay"]
            shapes.append(shap_shape(values, names, X, classes).assign(**labels))

    def joined(tables):
        return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return pd.DataFrame(metrics), joined(predictions), joined(permutations), joined(contributions), joined(shapes)


# ---------------------------------------------------------------------------------------------------------------
# Tables from the saved runs


def kind_of(unit):
    return "group" if unit.startswith("group:") else "column"


def group_of(column):
    """The feature group of a column in the full set."""
    return next(name for name, (numeric, categorical) in full_groups("1h").items()
                if column in numeric or column in categorical)


MODEL_LABELS = {"linear_regression": "linear regression", "logistic_regression": "logistic regression",
                "lightgbm": "LightGBM", "lightgbm_classifier": "LightGBM"}
FOLDS, REPEATS = 5, 5


def group_label(name):
    """A joint group as the tables name it."""
    if name == JOINT:
        return "heat and extreme weather together"
    source = "forecast" if name.startswith("forecast_") else "observed"
    return f"all {source} {name.removeprefix('forecast_')} columns"


def impact_table(results_dir):
    """One row per task, model, prediction time and column or joint group, with every measure of the step.

    In drop_gain, add_gain and permutation_importance a positive number says that the model is better with the
    column. mean_abs_shap is never negative: it says how much the column moves the predictions.
    drop_gain: score of the run without the column minus the score of the full run. add_gain: score of the
    timetable-only run minus the score of timetable-only plus the column. Both are means of the five paired fold
    differences, in the unit of the metric (minutes of RMSE, or log loss); *_folds_better_with counts the folds
    in which the model with the column is better. permutation_importance: mean rise of the metric over folds and
    repeats when the column is shuffled in the validation rows. mean_abs_shap: mean absolute SHAP value over
    folds (LightGBM only; minutes for delay, log-odds averaged over the four classes for severity).

    Refuses results that do not belong together: a comparison saved against another run than the full or
    timetable-only run read here, a permutation table without five repeats in five folds for every column and
    group, or a LightGBM run without SHAP values for every column."""
    from compare import MINIMUM_GAIN, SENSITIVITY_GAIN, reaches
    from experiment_models import MODELS as REGISTERED
    from experiment_specs import Run, latest_run
    from tuning import SCORE

    records = []
    for model in MODELS:
        task = REGISTERED[model][0]
        metric = SCORE[task]
        bases = {"drop": latest_run(results_dir, Run(STEP, model, variant="full", **ALL_WEATHER)),
                 "add": latest_run(results_dir, Run(STEP, model, variant="timetable", **ALL_WEATHER))}
        full = bases["drop"]

        def differences(variant, side):
            run = latest_run(results_dir, Run(STEP, model, variant=variant, **ALL_WEATHER))
            table = pd.read_csv(run / "paired_vs_base.csv")
            expected = str(bases[side].relative_to(results_dir))
            if set(table["reference"]) != {expected}:
                raise ValueError(f"{run.relative_to(results_dir)} was compared with "
                                 f"{sorted(set(table['reference']))}, not with {expected}: write the comparisons "
                                 "again (run_advanced.py 11.8 --compare-only)")
            return table.set_index("prediction_time")

        expected = {(prediction_time, unit) for prediction_time in PREDICTION_TIMES
                    for unit in permutation_units(prediction_time)}

        def complete(table, keys, value, wanted):
            """Exactly the wanted keys, each once, every value a finite number."""
            listed = list(map(tuple, table[keys].to_numpy().tolist()))
            return len(listed) == len(wanted) and set(listed) == wanted and bool(np.isfinite(table[value]).all())

        raw = pd.read_csv(full / "permutation.csv")
        if not complete(raw, ["prediction_time", "unit", "fold", "repeat"], "score_increase",
                        {(*key, fold, repeat) for key in expected for fold in range(1, FOLDS + 1)
                         for repeat in range(REPEATS)}):
            raise ValueError(f"{full.relative_to(results_dir)}/permutation.csv does not hold {REPEATS} repeats in "
                             f"{FOLDS} folds for every column and group")
        permutation = raw.groupby(["prediction_time", "unit"])["score_increase"].mean()
        shap = pd.Series(dtype=float)
        if model.startswith("lightgbm"):
            saved = pd.read_csv(full / "shap.csv")
            columns = {key for key in expected if kind_of(key[1]) == "column"}
            if not complete(saved, ["prediction_time", "feature", "fold"], "mean_abs_shap",
                            {(*key, fold) for key in columns for fold in range(1, FOLDS + 1)}):
                raise ValueError(f"{full.relative_to(results_dir)}/shap.csv does not hold {FOLDS} folds for "
                                 "every column")
            shap = saved.groupby(["prediction_time", "feature"])["mean_abs_shap"].mean()
        for prediction_time in PREDICTION_TIMES:
            for unit in permutation_units(prediction_time):
                name = unit.removeprefix("group:")
                record = {"task": task, "model": model, "metric": metric, "prediction_time": prediction_time,
                          "feature_or_group": name, "kind": kind_of(unit),
                          "group": name if kind_of(unit) == "group" else group_of(name),
                          "permutation_importance": permutation[(prediction_time, unit)],
                          "mean_abs_shap": shap.get((prediction_time, name), np.nan)}
                variants_of_unit = {"drop": f"drop_group_{name}" if kind_of(unit) == "group" else f"drop_{name}"}
                if kind_of(unit) == "column" and group_of(name) != "timetable":
                    variants_of_unit["add"] = f"add_{name}"
                for side, variant in variants_of_unit.items():
                    row = differences(variant, side).loc[prediction_time]
                    # The saved difference is the variant minus its reference: without the column minus with
                    # it for a dropped column, with it minus without it for an added one.
                    sign = -1 if side == "add" else 1
                    gain = sign * row["mean"]
                    folds = sum(sign * row[f"fold_{fold}"] > 0 for fold in range(1, FOLDS + 1))
                    record.update({f"{side}_gain": gain, f"{side}_folds_better_with": int(folds),
                                   f"{side}_reaches_minimum_gain": reaches(-gain, metric, MINIMUM_GAIN),
                                   f"{side}_reaches_sensitivity_gain": reaches(-gain, metric, SENSITIVITY_GAIN)})
                records.append(record)
    return pd.DataFrame(records)


def shape_table(results_dir):
    """The SHAP shape of the heat and extreme-weather columns in the LightGBM runs: fold means weighted by rows.

    log_value_bin: the bin of the column's value; the columns are log(1 + value), so the bins are on that
    scale. mean_shap is in minutes for delay and in log-odds of the class for severity."""
    from experiment_models import MODELS as REGISTERED
    from experiment_specs import Run, latest_run

    tables = []
    for model in MODELS:
        if not model.startswith("lightgbm"):
            continue
        path = latest_run(results_dir, Run(STEP, model, variant="full", **ALL_WEATHER)) / "shap_shape.csv"
        shape = pd.read_csv(path, keep_default_na=False, na_values=[""]).rename(columns={"bin": "log_value_bin"})
        shape["weighted"] = shape["mean_shap"] * shape["rows"]
        grouped = shape.groupby(["feature", "prediction_time", "class", "log_value_bin"], sort=False)
        table = grouped.agg(rows=("rows", "sum"), weighted=("weighted", "sum")).reset_index()
        table["mean_shap"] = table["weighted"] / table["rows"]
        tables.append(table.drop(columns="weighted").assign(task=REGISTERED[model][0], model=model))
    return pd.concat(tables, ignore_index=True)


def format_score(value, metric):
    if pd.isna(value):
        return ""
    return f"{value:+.3f}" if metric == "rmse" else f"{value:+.4f}"


def wide(table, value, metric, mark=None):
    """Rows: columns and joint groups, in the order of the full set; columns: the prediction times."""
    rows = []
    for name, part in table.groupby("feature_or_group", sort=False):
        part = part.set_index("prediction_time")
        cells = []
        for prediction_time in PREDICTION_TIMES:
            if prediction_time not in part.index or pd.isna(part.loc[prediction_time, value]):
                cells.append("—")
                continue
            cell = format_score(part.loc[prediction_time, value], metric)
            if mark and bool(part.loc[prediction_time, mark]):
                cell = f"**{cell}**"
            cells.append(cell)
        first = part.iloc[0]
        label = group_label(name) if first["kind"] == "group" else f"`{name}`"
        rows.append([label, first["group"].replace("_", " ") if first["kind"] == "column" else "", *cells])
    header = ["Column or group", "Feature group", *PREDICTION_TIMES]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join([*lines, *("| " + " | ".join(row) + " |" for row in rows)])


def ordered(table):
    """Columns first, in the order of the full set at 1 h, then the joint groups."""
    order = {unit.removeprefix("group:"): position for position, unit in enumerate(permutation_units("1h"))}
    return table.assign(position=table["feature_or_group"].map(order)).sort_values(
        ["kind", "position"], kind="stable").drop(columns="position")


def times(prediction_times):
    """The prediction times of a list entry; "all 5" when the column reaches the gain at every one."""
    prediction_times = list(prediction_times)
    return "all 5" if len(prediction_times) == len(PREDICTION_TIMES) else ", ".join(prediction_times)


def counts(table):
    """How many of the refits of single columns reach the minimum gain, by task, model and side, with the names."""
    lines = []
    columns = table[table["kind"].eq("column")]
    for (task, model), part in columns.groupby(["task", "model"], sort=False):
        for side, phrase in (("drop", "a column dropped from the full set"),
                             ("add", "a column added to the timetable-only set")):
            known = part[part[f"{side}_gain"].notna()]
            reached = known[known[f"{side}_reaches_minimum_gain"].astype(bool)]
            strict = int(known[f"{side}_reaches_sensitivity_gain"].astype(bool).sum())
            names = ", ".join(f"`{name}` ({times(group['prediction_time'])})"
                              for name, group in reached.groupby("feature_or_group", sort=False))
            verb = "reaches" if strict == 1 else "reach"
            sensitivity = f" ({strict} also {verb} 0.01 log loss)" if task == "severity" else ""
            lines.append(f"- {task.capitalize()}, {MODEL_LABELS[model]}, {phrase}: the column reaches the minimum "
                         f"gain in {len(reached)} of {len(known)} refits{sensitivity}{': ' + names if names else ''}.")
    return "\n".join(lines)


def render(results_dir):
    table = ordered(impact_table(results_dir))
    table.to_csv(results_dir / "feature_impact.csv", index=False)
    shapes = shape_table(results_dir)
    shapes.to_csv(results_dir / "feature_impact_shap_shape.csv", index=False)
    full = {model: json.loads((Path(results_dir) / path / "config.json").read_text())
            for model, path in ((model, _full_run(results_dir, model)) for model in MODELS)}
    commits = sorted({config["git_commit"][:7] for config in full.values()})
    single = table[table["kind"].eq("column") & table["model"].eq(MODELS[0])]
    dropped, added = int(single["drop_gain"].notna().sum()), int(single["add_gain"].notna().sum())
    output = [
        "#### Impact of every feature (step 11.8)",
        "",
        "This step measures the impact of every single column in the full feature set: every railway group and "
        "all weather (48 columns at 24 h and 6 h, 51 from 1 h on, when the three columns of the current-delay "
        "group exist). The models are linear and logistic regression and LightGBM with a fixed configuration "
        f"(`feature_impact.py`; runs from commit {', '.join(commits)}). Every number is exploratory (rule 4). "
        "There are four measures. Two are refits, each compared by the five paired fold differences: the gain "
        "from the column in the full set (the full set against the full set without the column) and the gain "
        "from adding it to the timetable-only set. The third is the permutation importance: the rise of the "
        "error on the validation folds when the column is shuffled, with five repeats. The fourth, for LightGBM "
        "only, is the mean absolute SHAP value. In the first three measures a positive number says that the "
        "model is better with the column. The mean absolute SHAP value is never negative: it says how much the "
        "column moves the predictions, not whether the model is better with it.",
        "",
        "When several columns carry overlapping information, shuffling or dropping one of them can understate "
        "their joint importance. So each weather group with several columns is also dropped and permuted as a "
        "whole, and so are heat and extreme weather together, because the extreme-weather column contains the heat part "
        "(the last rows of each table). Every number, for all four models, is in "
        "[results/feature_impact.csv](results/feature_impact.csv).",
        "",
        "How often a single column reaches the minimum gain (D12: 0.1 min RMSE, 0.003 log loss). A refit is one "
        f"column at one prediction time. Each model has {dropped} refits with a column dropped from the full set "
        f"(48 or 51 columns at each of the five prediction times) and {added} with a column added to the "
        "timetable-only set, which holds the three timetable columns already. After a column, \"all 5\" stands "
        "for all five prediction times:",
        "",
        counts(table),
    ]
    for task, model, metric, unit in (("delay", "lightgbm", "rmse", "RMSE in min"),
                                      ("severity", "lightgbm_classifier", "log_loss", "log loss")):
        part = table[table["model"].eq(model)]
        output += [
            "",
            f"**{task.capitalize()}, LightGBM with a fixed configuration: permutation importance ({unit}), by "
            "prediction time.** The mean rise of the validation error over the five folds and five repeats when "
            "the column, or the group of columns in the last rows, is shuffled. \"—\": the column does not exist "
            "at that prediction time.",
            "",
            wide(part, "permutation_importance", metric),
            "",
            f"**{task.capitalize()}, LightGBM with a fixed configuration: gain from the column in the full set "
            f"({unit}), by prediction time.** The error of the refit without the column, or without the group, "
            "minus the error of the full set. Positive: the model is better with the column. Bold: at least the "
            "minimum gain.",
            "",
            wide(part, "drop_gain", metric, mark="drop_reaches_minimum_gain"),
        ]
    output += ["", "**Heat and extreme weather: mean SHAP value by the value of the column (LightGBM, delay, "
               "min).** The columns are log(1 + value), and the bins are on that scale. A positive SHAP value "
               "raises the predicted delay. Means over the validation rows of the five folds. The values of the "
               "severity model, by class and in log-odds (not in probability), are in "
               "[results/feature_impact_shap_shape.csv](results/feature_impact_shap_shape.csv).", "",
               shape_markdown(shapes[shapes["task"].eq("delay")])]
    return "\n".join(output)


def _full_run(results_dir, model):
    from experiment_specs import Run, latest_run
    return latest_run(results_dir, Run(STEP, model, variant="full", **ALL_WEATHER)).relative_to(results_dir)


def shape_markdown(shapes):
    order = ["0", *(f"({lower:g}, {upper:g}]" if np.isfinite(upper) else f"above {lower:g}"
                    for lower, upper in zip(SHAPE_EDGES, SHAPE_EDGES[1:])), "missing"]
    header = ["Column", "Prediction time", *order]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for (feature, prediction_time), part in shapes.groupby(["feature", "prediction_time"], sort=False):
        part = part.set_index("log_value_bin")
        cells = [f"{part.loc[label, 'mean_shap']:+.2f} ({int(part.loc[label, 'rows']):,} rows)"
                 if label in part.index else "" for label in order]
        lines.append("| " + " | ".join([f"`{feature}`", prediction_time, *cells]) + " |")
    return "\n".join(lines)


def main():
    from advanced_data import ADVANCED_RESULTS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    parser.add_argument("--write-readme", action="store_true")
    args = parser.parse_args()
    report = render(args.results_dir)
    if args.write_readme:
        readme = HERE / "README.md"
        before, sep, remainder = readme.read_text().partition(BEGIN)
        _, close, after = remainder.partition(END)
        if not sep or not close:
            raise ValueError("the README needs both feature impact markers")
        readme.write_text(before + BEGIN + "\n\n" + report + "\n\n" + END + after)
    else:
        print(report)


if __name__ == "__main__":
    main()
