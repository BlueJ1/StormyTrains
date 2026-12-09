"""The numbers of the report's tables and of its model and feature selection text, from the committed result files.

Run from the repository root:

    .venv/bin/python report/figures/report_numbers.py

Prints the rows of the report's tables (main text and appendix) in LaTeX and the numbers quoted in the text. Like
make_figures.py, it reads saved summaries only (fold_metrics.csv and search_results.csv of the CV runs and the files of
the third hold-out evaluation, with its registration) and fits no model. A comparison is the mean over the five folds of
the difference between two runs at one prediction time.
"""

import json

import pandas as pd

from make_figures import (ALL_WEATHER, BASELINES, FEATURE_SETS, HOLDOUT, RESULTS, SCORE, TASKS, TIMES, cv_scores,
                          differences, feature_set_differences, fold_scores, holdout_differences, impact_rows, latest,
                          run_name, variants)

DIGITS = {"delay": 2, "severity": 4}
TIME_TEX = {"24h": "24~h", "6h": "6~h", "1h": "1~h", "20min": "20~min", "0min": "0~min"}
SHORT = {"weather": "Observations", "forecast": "Forecasts", "weather_forecast": "Obs.\\ + forecasts", "heat": "Heat",
         "extreme_weather": "Extreme weather", "forecast_heat": "Forecasts + heat",
         "forecast_extreme_weather": "Forecasts + extreme"}
ROW_ORDER = ["linear", "random_forest", "svr", "xgboost", "lightgbm", "mlp",
             "multitask", "tabm", "xgboost_selection", "lightgbm_selection"]


def label(task, key, text):
    if key == "linear":
        return "Linear regression" if task == "delay" else "Logistic regression"
    return text


def table_models_summary(scores):
    """Appendix Table II (tab:models): CV scores with railway features only at 24 h and 0 min, and mean difference from
    tuned LightGBM across all eight feature sets and five prediction times. The text of "Models" quotes these means."""
    print("\n% Appendix Table II (tab:models): railway-only CV scores at 24 h and 0 min, and mean diff. vs. tuned LightGBM")
    feature_sets = ("railway", *FEATURE_SETS)
    for task in TASKS:
        baseline = fold_scores(BASELINES[task], task).mean(axis=1)
        digits = DIGITS[task]
        diff_digits = digits + 1 if task == "delay" else 4
        print(f"{'Training mean' if task == 'delay' else 'Class shares'} & {baseline['24h']:.{digits}f} & "
              f"{baseline['0min']:.{digits}f} & -- \\\\")
        names = dict((key, text) for key, text, _, _ in variants(task))
        for key in ROW_ORDER:
            if key not in names:
                continue
            r24 = scores[(task, key, "railway")].mean(axis=1)["24h"]
            r0 = scores[(task, key, "railway")].mean(axis=1)["0min"]
            if key == "lightgbm":
                diff_cell = "ref."
            else:
                mean = pd.concat([differences(scores, (task, key, fs), (task, "lightgbm", fs))
                                  for fs in feature_sets]).mean()
                diff_cell = f"${mean:+.{diff_digits}f}$"
            print(f"{label(task, key, names[key])} & {r24:.{digits}f} & {r0:.{digits}f} & {diff_cell} \\\\")


def table_scores(scores):
    """Not in the report at present (tab:cv_full): CV scores at 24 h and at departure with railway only, heat and extreme."""
    print("\n% Not in the report at present (tab:cv_full)")
    for task in TASKS:
        baseline = fold_scores(BASELINES[task], task).mean(axis=1)
        digits = DIGITS[task]
        print(f"{'Training mean' if task == 'delay' else 'Class shares'} & {baseline['24h']:.{digits}f} & -- & -- & "
              f"{baseline['0min']:.{digits}f} & -- & -- \\\\")
        names = dict((key, text) for key, text, _, _ in variants(task))
        worst = max(scores[(task, key, "railway")].mean(axis=1).sub(baseline).max() for key in names)
        print(f"% with railway features only, every variant is below its baseline at every prediction time: "
              f"largest difference {worst:.4f}")
        best = baseline - scores[(task, "lightgbm_selection", "railway")].mean(axis=1)
        print(f"% LightGBM + selection below the baseline by {best['24h']:.{digits}f} at 24 h and "
              f"{best['0min']:.{digits}f} at departure")
        for key in ROW_ORDER:
            if key not in names:
                continue
            cells = [f"{scores[(task, key, feature_set)].mean(axis=1)[time]:.{digits}f}"
                     for time in ("24h", "0min") for feature_set in ("railway", "heat", "extreme_weather")]
            print(f"{label(task, key, names[key])} & " + " & ".join(cells) + " \\\\")


def table_models(scores):
    """Not in the report at present (tab:model_counts): every variant against tuned LightGBM (8 feature sets x 5 times = 40)."""
    print("\n% Not in the report at present (tab:model_counts): comparisons with a lower error than tuned LightGBM (of 40 per task), and the mean")
    feature_sets = ("railway", *FEATURE_SETS)
    counts = {}
    for task in TASKS:
        for key, _, _, _ in variants(task):
            if key == "lightgbm":
                continue
            deltas = pd.concat([differences(scores, (task, key, fs), (task, "lightgbm", fs)) for fs in feature_sets])
            assert len(deltas) == 40
            assert not deltas.eq(0).any()  # no ties, so "not lower" means a higher error
            counts[(task, key)] = (int((deltas < 0).sum()), deltas.mean())
    names = dict((key, text) for key, text, _, _ in variants("delay"))
    for key in ROW_ORDER:
        if key == "lightgbm":
            continue
        cells = []
        for task in TASKS:
            if (task, key) in counts:
                lower, mean = counts[(task, key)]
                cells += [str(lower), f"${mean:+.{DIGITS[task] + 1 if task == 'delay' else 4}f}$"]
            else:
                cells += ["--", "--"]
        text = "Linear / logistic regression" if key == "linear" else names[key]
        print(f"{text} & " + " & ".join(cells) + " \\\\")
    for first, second in (("tabm", "mlp"), ("multitask", "mlp"), ("xgboost_selection", "xgboost")):
        for task in TASKS:
            deltas = pd.concat([differences(scores, (task, first, fs), (task, second, fs)) for fs in feature_sets])
            print(f"% {first} against {second}, {task}: lower in {int((deltas < 0).sum())} of {len(deltas)}, "
                  f"mean {deltas.mean():+.4f}")


def table_weather_summary(table):
    """Table I (tab:weather): mean CV difference from railway features only for each weather feature set."""
    print("\n% Table I (tab:weather): mean CV difference from railway features only")
    for task in TASKS:
        part = table[table["task"].eq(task)]
        basic = part[~part["selection"]]
        digits = 3 if task == "delay" else 4
        means = {"basic": {}, "lightgbm_selection": {}, "xgboost_selection": {}}
        for feature_set in FEATURE_SETS:
            rows = basic[basic["feature_set"].eq(feature_set)]
            cells = []
            for label_key, chosen in (("basic", rows),
                                      ("lightgbm_selection", part[part["variant"].eq("lightgbm_selection")
                                                                  & part["feature_set"].eq(feature_set)]),
                                      ("xgboost_selection", part[part["variant"].eq("xgboost_selection")
                                                                 & part["feature_set"].eq(feature_set)])):
                mean = chosen["difference"].mean()
                means[label_key][feature_set] = mean
                if label_key != "xgboost_selection":  # its means are printed with tab:weather_counts
                    cells.append(f"${mean:+.{digits}f}$")
            print(f"{SHORT[feature_set]} & " + " & ".join(cells) + " \\\\")
        obs_vals = [means["basic"]["weather"], means["basic"]["weather_forecast"]]
        fc_vals = [means["basic"]["forecast"], means["basic"]["forecast_heat"], means["basic"]["forecast_extreme_weather"]]
        lgb_vals = list(means["lightgbm_selection"].values())
        xgb_vals = list(means["xgboost_selection"].values())
        print(f"% {task}, basic observations range: {min(obs_vals):+.{digits}f} to {max(obs_vals):+.{digits}f}")
        print(f"% {task}, basic forecasts range: {min(fc_vals):+.{digits}f} to {max(fc_vals):+.{digits}f}")
        print(f"% {task}, LGBM + selection range: {min(lgb_vals):+.{digits}f} to {max(lgb_vals):+.{digits}f}")
        print(f"% {task}, XGB + selection range: {min(xgb_vals):+.{digits}f} to {max(xgb_vals):+.{digits}f}")


def table_feature_sets(table):
    """Not in the report at present (tab:weather_counts): every weather feature set against railway only, with Lower counts."""
    print("\n% Not in the report at present (tab:weather_counts): comparisons with a lower error with the feature set: "
          "variants with basic railway features, LightGBM + selection, XGBoost + selection, and the mean difference of the last")
    ties = table[table["difference"].eq(0)]  # both versions chose the same model; counted as not lower
    print(f"% exact ties: {[tuple(row) for row in ties[['task', 'variant', 'feature_set', 'prediction_time']].values]}")
    for task in TASKS:
        part = table[table["task"].eq(task)]
        basic = part[~part["selection"]]
        print(f"% {task}: {basic['variant'].nunique()} variants with basic railway features, "
              f"{len(basic) // len(FEATURE_SETS)} comparisons per feature set")
        for feature_set in FEATURE_SETS:
            rows = basic[basic["feature_set"].eq(feature_set)]
            cells = []
            for chosen in (rows, *(part[part["variant"].eq(key) & part["feature_set"].eq(feature_set)]
                                   for key in ("lightgbm_selection", "xgboost_selection"))):
                assert len(chosen) == (len(rows) if chosen is rows else 5)
                cells.append(str(int(chosen["lower"].sum())))
            cells.append(f"${chosen['difference'].mean():+.{3 if task == 'delay' else 4}f}$")  # XGBoost + selection
            print(f"{SHORT[feature_set]} & " + " & ".join(cells) + " \\\\")
    basic = table[~table["selection"]]
    for feature_set in ("heat", "extreme_weather"):
        rows = basic[basic["feature_set"].eq(feature_set)]
        print(f"% {feature_set}, basic variants, both tasks: lower in {int(rows['lower'].sum())} of {len(rows)}")


def selection_gain(scores, table):
    """The mean gain from heat or extreme weather (basic variants) as a share of what LightGBM gained from feature
    selection over tuned LightGBM (Appendix Table II), the comparison of sizes made in the text."""
    feature_sets = ("railway", *FEATURE_SETS)
    basic = table[~table["selection"]]
    for task in TASKS:
        selection = pd.concat([differences(scores, (task, "lightgbm_selection", fs), (task, "lightgbm", fs))
                               for fs in feature_sets]).mean()
        for feature_set in ("heat", "extreme_weather"):
            mean = basic[basic["task"].eq(task) & basic["feature_set"].eq(feature_set)]["difference"].mean()
            print(f"% {task}, {feature_set}: mean {mean:+.4f} is {mean / selection:.2f} of the gain of LightGBM from "
                  f"feature selection ({selection:+.4f})")


def impact():
    """The single-feature facts of the railway features paragraph (Fig. 2), for LightGBM with a reused
    configuration and, for the largest rise, the linear models."""
    print("\n% Fig. 2 (fig:impact)")
    rows, n_railway = impact_rows()
    weather = pd.concat([part for _, part in rows[n_railway:]])
    table = pd.read_csv(RESULTS / "feature_impact.csv")
    columns = table[table["kind"].eq("column")]
    for task in TASKS:
        part = weather[weather["task"].eq(task)]["drop_gain"]
        lightgbm = columns[columns["task"].eq(task) & columns["model"].str.startswith("lightgbm")]
        largest = lightgbm.groupby("feature_or_group")["drop_gain"].max().sort_values(ascending=False)
        weekday = lightgbm[lightgbm["feature_or_group"].eq("weekday")]["drop_gain"].min()
        print(f"% {task}: largest rise by feature: {', '.join(f'{k} {v:.4f}' for k, v in largest.head(4).items())}")
        print(f"% {task}: weather groups removed as a whole: {part.min():+.4f} to {part.max():+.4f}, error rises in "
              f"{int((part > 0).sum())} of {len(part)}; smallest rise for the weekday {weekday:.4f}")
        linear = columns[columns["task"].eq(task) & ~columns["model"].str.startswith("lightgbm")]
        print(f"% {task}, linear model: largest rise at each time from "
              f"{set(linear.loc[linear.groupby('prediction_time')['drop_gain'].idxmax(), 'feature_or_group'])} "
              "(the current delay exists from 1 h)")


def chosen_groups(stem, feature_set):
    """The 25 selections (five folds at five prediction times) of a run with feature selection."""
    search = pd.read_csv(latest(run_name(stem, feature_set, True)) / "search_results.csv")
    chosen = search[search["chosen"].astype(bool)]
    assert len(chosen) == 25 and not chosen.duplicated(["prediction_time", "outer_fold"]).any()
    return chosen


def table_selection():
    """Not in the report at present (tab:groups): how often the selection step chose all railway groups / kept no weather group."""
    print("\n% Not in the report at present (tab:groups): of 25 selections: all railway groups / no weather group kept; "
          "LightGBM delay, LightGBM severity, XGBoost delay, XGBoost severity")
    runs = [("0_8_lightgbm", "delay"), ("0_8_lightgbm_classifier", "severity"), ("0_8_xgboost", "delay"),
            ("0_8_xgboost_classifier", "severity")]
    kept = {}
    for feature_set, text in (("railway", "Railway only"), *SHORT.items(), (ALL_WEATHER, "All weather features")):
        cells = []
        for stem, _ in runs:
            chosen = chosen_groups(stem, feature_set)
            cells.append(str(int(chosen["feature_variant"].eq("all_groups").sum())))
            if feature_set == "railway":
                cells.append("--")
            else:
                cells.append(str(int(chosen["weather_variant"].eq("no_weather").sum())))
                kept[(feature_set, stem)] = int(chosen["weather_variant"].eq("all_weather").sum())
        print(f"{text} & " + " & ".join(cells) + " \\\\")
    for feature_set in ("heat", "extreme_weather"):
        print(f"% {feature_set} kept in {sum(kept[(feature_set, stem)] for stem, _ in runs)} of 100 selections")
    print("% all weather kept completely:", {stem: kept[(ALL_WEATHER, stem)] for stem, _ in runs})
    late = chosen_groups("0_8_xgboost", "railway")
    late = late[late["prediction_time"].isin(["1h", "20min", "0min"])]
    print(f"% XGBoost delay, railway only, from 1 h: basic features only in "
          f"{int(late['feature_variant'].eq('base').sum())} of {len(late)} selections")


def model_key(spec):
    """What makes two registered models the same model: their features, hyperparameters and design."""
    return json.dumps({"features": {kind: sorted(names) for kind, names in spec["features"].items()},
                       "params": spec.get("params"), "member_params": spec.get("member_params"),
                       "model": spec["model"], "variant": spec["variant"], "step": spec["step"]}, sort_keys=True)


def registered():
    """The 80 registered models, and how many of the 70 with a weather feature set are the railway-only model."""
    finalists = json.loads((HOLDOUT / "registration.json").read_text())["finalists"]
    sources = ("weather", "forecast", "heat", "extreme_weather")
    keys = {(spec["task"], spec["prediction_time"], tuple(source for source in sources if spec.get(source))):
            model_key(spec) for spec in finalists}
    assert len(keys) == len(finalists) == 80
    weather = {key: value for key, value in keys.items() if key[2]}
    same = sum(value == keys[(task, time, ())] for (task, time, _), value in weather.items())
    print(f"% registered models: {len(keys)}; identical to the railway-only model: {same} of {len(weather)}")
    kept = {name: sum(value != keys[(task, time, ())] for (task, time, arm), value in weather.items() if arm == (name,))
            for name in ("heat", "extreme_weather")}
    print(f"% models with the heat or the extreme-weather feature set that kept the feature: {kept}")


def all_intervals():
    """The 160 hold-out intervals: 16 pairs of feature sets for each task and prediction time."""
    frames = []
    for task in TASKS:
        files = [path for path in sorted(HOLDOUT.glob(f"{task}_*_vs_*.csv")) if not path.stem.endswith("_errors")]
        files.append(HOLDOUT / f"{task}_weather.csv")
        assert len(files) == 16, len(files)
        frames += [pd.read_csv(path).assign(task=task, pair=path.stem) for path in files]
    table = pd.concat(frames, ignore_index=True)
    zero = table[["delta", "ci_lower", "ci_upper"]].eq(0).all(axis=1)
    excludes = table[(table["ci_lower"] > 0) | (table["ci_upper"] < 0)]
    print(f"% all pairs of feature sets: {len(table)} intervals, {int(zero.sum())} exactly zero, "
          f"{len(excludes)} exclude zero; nominal 5% of the other {int((~zero).sum())}: {0.05 * (~zero).sum():.1f}")
    print(excludes[["pair", "prediction_time", "delta", "ci_lower", "ci_upper"]].round(4).to_string())


def holdout():
    """The hold-out numbers of the hold-out table (not in the report at present) and of the text."""
    print("\n% the hold-out table (not in the report at present) (tab:holdout) and hold-out text")
    scores = pd.read_csv(HOLDOUT / "scores.csv")
    references = pd.read_csv(HOLDOUT / "references.csv")
    table = holdout_differences().set_index(["task", "feature_set", "prediction_time"])
    for task in TASKS:
        digits = DIGITS[task]
        gains = {}
        for time in TIMES:
            at = lambda table: table["task"].eq(task) & table["prediction_time"].eq(time)  # noqa: E731
            baseline = references[at(references)][SCORE[task]].item()
            railway = scores[at(scores) & scores["arm"].eq("railway")][SCORE[task]].item()
            gains[time] = baseline - railway
            places = digits + 1 if task == "delay" else digits
            for feature_set, name in (("heat", "+H"), ("extreme_weather", "+E")):
                row = table.loc[(task, feature_set, time)]
                first = [TIME_TEX[time], f"{baseline:.{digits}f}", f"{railway:.{digits}f}"]
                interval = f"[${row['ci_lower']:.{places}f}$, ${row['ci_upper']:.{places}f}$]"
                result = ["=", ""] if row["identical"] else [f"${row['delta']:+.{places}f}$", interval]
                first = first if name == "+H" else [""] * 3
                print(" & ".join([*first, name, *result]) + " \\\\")
        print(f"% {task} hold-out gain of railway-only over baseline: {gains['24h']:.{digits}f} at 24 h and "
              f"{gains['0min']:.{digits}f} at departure")
    table = table.reset_index()
    print(f"% against railway only: {len(table)} differences, {int(table['identical'].sum())} identical models")
    other = table[~table["identical"]]
    excludes = other[(other["ci_lower"] > 0) | (other["ci_upper"] < 0)]
    print(f"% of the other {len(other)}: {len(excludes)} intervals exclude zero")
    print(excludes[["task", "feature_set", "prediction_time", "delta", "ci_lower", "ci_upper"]].round(4).to_string())
    registered()
    all_intervals()
    # the ten intervals of the hold-out table (not in the report at present) against zero and against the mean CV difference of basic variants
    cv = feature_set_differences(cv_scores())
    mean = cv[~cv["selection"]].groupby(["task", "feature_set"])["difference"].mean()
    ten = other[other["feature_set"].isin(["heat", "extreme_weather"])]
    ten_excl = ten[(ten["ci_lower"] > 0) | (ten["ci_upper"] < 0)]
    print(f"% of the {len(ten)} non-identical heat / extreme-weather intervals, {len(ten_excl)} exclude zero")
    inside = [row.ci_lower <= min(0, mean[(row.task, row.feature_set)]) and row.ci_upper >= 0
              for row in ten.itertuples()]
    print(f"% intervals of the hold-out table (not in the report at present) that include both zero and the mean CV difference: {sum(inside)} of {len(ten)} "
          "(severity with heat at 24 h misses it by 0.00001, so the text says about half)")


if __name__ == "__main__":
    cv = cv_scores(("railway", *FEATURE_SETS))
    fs_diff = feature_set_differences(cv)
    table_models_summary(cv)
    table_scores(cv)
    table_models(cv)
    table_selection()
    impact()
    table_weather_summary(fs_diff)
    table_feature_sets(fs_diff)
    selection_gain(cv, fs_diff)
    holdout()
