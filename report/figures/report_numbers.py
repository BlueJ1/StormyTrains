"""The numbers of the report's tables and of its model and feature selection text, from the committed result files.

Run from the repository root:

    .venv/bin/python report/figures/report_numbers.py

Prints the rows of Tables I to V in LaTeX and the counts quoted in the text. Like make_figures.py, it
reads saved summaries only (fold_metrics.csv and search_results.csv of the CV runs and the files of the third
hold-out evaluation, with its registration) and fits no model. A comparison is the mean over the five folds of
the difference between two runs at one prediction time; it is "better" or "worse" when it reaches the minimum
gain (0.1 min RMSE, 0.003 log loss).
"""

import json

import pandas as pd

from make_figures import (ALL_WEATHER, BASELINES, FEATURE_SETS, HOLDOUT, MINIMUM_GAIN, RESULTS, SCORE, TASKS, TIMES,
                          cv_scores, differences, feature_set_differences, fold_scores, holdout_differences, latest,
                          run_name, variants)

DIGITS = {"delay": 2, "severity": 4}
TIME_TEX = {"24h": "24~h", "6h": "6~h", "1h": "1~h", "20min": "20~min", "0min": "0~min"}
SHORT = {"weather": "Observations", "forecast": "Forecasts", "weather_forecast": "Obs.\\ + forecasts", "heat": "Heat",
         "extreme_weather": "Extreme weather", "forecast_heat": "Forecasts + heat",
         "forecast_extreme_weather": "Forecasts + extreme"}
ROW_ORDER = ["linear", "random_forest", "svr", "xgboost", "lightgbm", "xgboost_reused", "lightgbm_reused", "mlp",
             "multitask", "tabm", "xgboost_selection", "lightgbm_selection"]


def label(task, key, text):
    if key == "linear":
        return "Linear regression" if task == "delay" else "Logistic regression"
    return text


def table_scores(scores):
    """Table I: CV scores at 24 h and at departure with railway features only, with heat and with extreme weather."""
    print("\n% Table I (tab:cv)")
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
    """Table II: every variant against tuned LightGBM with the same feature set (8 feature sets x 5 times = 40)."""
    print("\n% Table II (tab:models): better / worse than tuned LightGBM, of 40 comparisons per task")
    feature_sets = ("railway", *FEATURE_SETS)
    counts = {}
    for task in TASKS:
        for key, _, _, _ in variants(task):
            if key == "lightgbm":
                continue
            deltas = pd.concat([differences(scores, (task, key, fs), (task, "lightgbm", fs)) for fs in feature_sets])
            assert len(deltas) == 40
            gain = MINIMUM_GAIN[task]
            counts[(task, key)] = (int((deltas <= -gain).sum()), int((deltas >= gain).sum()), deltas.mean())
    names = dict((key, text) for key, text, _, _ in variants("delay"))
    for key in ROW_ORDER:
        if key == "lightgbm":
            continue
        cells = []
        for task in TASKS:
            if (task, key) in counts:
                better, worse, mean = counts[(task, key)]
                cells += [str(better), str(worse), f"${mean:+.{DIGITS[task] + 1 if task == 'delay' else 4}f}$"]
            else:
                cells += ["--", "--", "--"]
        text = "Linear / logistic regression" if key == "linear" else names[key]
        print(f"{text} & " + " & ".join(cells) + " \\\\")
    for first, second in (("tabm", "mlp"), ("multitask", "mlp"), ("xgboost_selection", "xgboost")):
        for task in TASKS:
            deltas = pd.concat([differences(scores, (task, first, fs), (task, second, fs)) for fs in feature_sets])
            print(f"% {first} against {second}, {task}: better {int((deltas <= -MINIMUM_GAIN[task]).sum())}, "
                  f"worse {int((deltas >= MINIMUM_GAIN[task]).sum())} of {len(deltas)}")


def table_feature_sets(table):
    """Table IV: every weather feature set against railway only, the counts behind Fig. 3."""
    print("\n% Table IV (tab:weather): basic variants: n lower, better, worse, mean; LightGBM + selection and "
          "XGBoost + selection: better/worse of 5")
    for task in TASKS:
        part = table[table["task"].eq(task)]
        basic = part[~part["selection"]]
        print(f"% {task}: {basic['variant'].nunique()} variants with basic railway features, "
              f"{len(basic) // len(FEATURE_SETS)} comparisons per feature set")
        for feature_set in FEATURE_SETS:
            rows = basic[basic["feature_set"].eq(feature_set)]
            cells = [str(int(rows["lower"].sum())), str(int(rows["better"].sum())), str(int(rows["worse"].sum())),
                     f"${rows['difference'].mean():+.{3 if task == 'delay' else 4}f}$"]
            for key in ("lightgbm_selection", "xgboost_selection"):
                chosen = part[part["variant"].eq(key) & part["feature_set"].eq(feature_set)]
                assert len(chosen) == 5
                cells.append(f"{int(chosen['better'].sum())}/{int(chosen['worse'].sum())}")
            print(f"{SHORT[feature_set]} & " + " & ".join(cells) + " \\\\")
    basic = table[~table["selection"]]
    for feature_set in ("heat", "extreme_weather"):
        rows = basic[basic["feature_set"].eq(feature_set)]
        print(f"% {feature_set}, basic variants, both tasks: lower in {int(rows['lower'].sum())} of {len(rows)}, "
              f"better in {int(rows['better'].sum())}, worse in {int(rows['worse'].sum())}")


def chosen_groups(stem, feature_set):
    """The 25 selections (five folds at five prediction times) of a run with feature selection."""
    search = pd.read_csv(latest(run_name(stem, feature_set, True)) / "search_results.csv")
    chosen = search[search["chosen"].astype(bool)]
    assert len(chosen) == 25 and not chosen.duplicated(["prediction_time", "outer_fold"]).any()
    return chosen


def table_selection():
    """Table III: how often the selection step chose all railway groups, and how often it kept no weather group."""
    print("\n% Table III (tab:groups): of 25 selections: all railway groups / no weather group kept; "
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
    """The hold-out numbers of Table V and of the text."""
    print("\n% Table V (tab:holdout) and hold-out text")
    scores = pd.read_csv(HOLDOUT / "scores.csv")
    references = pd.read_csv(HOLDOUT / "references.csv")
    table = holdout_differences().set_index(["task", "feature_set", "prediction_time"])
    for task in TASKS:
        digits = DIGITS[task]
        for time in TIMES:
            at = lambda table: table["task"].eq(task) & table["prediction_time"].eq(time)  # noqa: E731
            baseline = references[at(references)][SCORE[task]].item()
            railway = scores[at(scores) & scores["arm"].eq("railway")][SCORE[task]].item()
            places = digits + 1 if task == "delay" else digits
            for feature_set, name in (("heat", "+H"), ("extreme_weather", "+E")):
                row = table.loc[(task, feature_set, time)]
                first = [TIME_TEX[time], f"{baseline:.{digits}f}", f"{railway:.{digits}f}"]
                interval = f"[${row['ci_lower']:.{places}f}$, ${row['ci_upper']:.{places}f}$]"
                result = ["=", ""] if row["identical"] else [f"${row['delta']:+.{places}f}$", interval]
                first = first if name == "+H" else [""] * 3
                print(" & ".join([*first, name, *result]) + " \\\\")
    table = table.reset_index()
    print(f"% against railway only: {len(table)} differences, {int(table['identical'].sum())} identical models")
    other = table[~table["identical"]]
    excludes = other[(other["ci_lower"] > 0) | (other["ci_upper"] < 0)]
    gain = other["task"].map(MINIMUM_GAIN)
    print(f"% of the other {len(other)}: {len(excludes)} intervals exclude zero, "
          f"{int((other['delta'] <= -gain).sum())} reach the minimum gain for the feature set, "
          f"{int((other['delta'] >= gain).sum())} against it")
    print(excludes[["task", "feature_set", "prediction_time", "delta", "ci_lower", "ci_upper"]].round(4).to_string())
    registered()
    all_intervals()
    # the ten intervals of Table V against the mean CV difference of the variants with basic railway features
    cv = feature_set_differences(cv_scores())
    mean = cv[~cv["selection"]].groupby(["task", "feature_set"])["difference"].mean()
    ten = other[other["feature_set"].isin(["heat", "extreme_weather"])]
    inside = [row.ci_lower <= min(0, mean[(row.task, row.feature_set)]) and row.ci_upper >= 0
              for row in ten.itertuples()]
    print(f"% intervals of Table V that include both zero and the mean CV difference: {sum(inside)} of {len(ten)} "
          "(severity with heat at 24 h misses it by 0.00001, so the text says about half)")


if __name__ == "__main__":
    cv = cv_scores(("railway", *FEATURE_SETS))
    table_scores(cv)
    table_models(cv)
    table_selection()
    table_feature_sets(feature_set_differences(cv))
    holdout()
