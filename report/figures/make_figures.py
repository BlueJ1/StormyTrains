"""Figures for the report, drawn from the committed result files.

Run from the repository root:

    .venv/bin/python report/figures/make_figures.py

Fig. 1 (fig_scores.pdf): cross-validation (CV) score at each prediction time, railway features only.
Fig. 2 (fig_impact.pdf): rise of the CV error when a feature, or a weather group, is removed from the
    full feature set (LightGBM with a fixed configuration, reused from an earlier search).
Fig. 3 (fig_feature_sets.pdf): CV score with each weather feature set minus the score with railway
    features only, one mark per model variant and prediction time.
Fig. 4 (fig_holdout.pdf): hold-out score of the model registered with each weather feature set minus
    that of the registered railway-only model, with the 95% interval of a bootstrap over weeks.

Only saved summaries are read (fold_metrics.csv of the CV runs, feature_impact.csv and the comparison
files of the third hold-out evaluation); no model is fitted, no prediction row is read and no new score
is computed. report_numbers.py prints the numbers of the report's tables from the same files.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "frankfurt_munich" / "advanced_modeling" / "results"
OUT = Path(__file__).resolve().parent

TIMES = ["24h", "6h", "1h", "20min", "0min"]
TIME_LABELS = {"24h": "24 h", "6h": "6 h", "1h": "1 h", "20min": "20 min", "0min": "0 min"}
TASKS = ["delay", "severity"]
SCORE = {"delay": "rmse", "severity": "log_loss"}
UNIT = {"delay": "RMSE (min)", "severity": "log loss"}
BAND = {"delay": 0.1, "severity": 0.003}  # half-width of the grey band in Fig. 3, in the unit of the score

# The weather feature sets, in the order of the report. The key is the suffix of the run folders.
FEATURE_SETS = {
    "weather": "Observations",
    "forecast": "Forecasts",
    "weather_forecast": "Observations + forecasts",
    "heat": "Heat",
    "extreme_weather": "Extreme weather",
    "forecast_heat": "Forecasts + heat",
    "forecast_extreme_weather": "Forecasts + extreme weather",
}
ALL_WEATHER = "weather_forecast_heat_extreme_weather"

# The model variants of the report: key, label, run-folder stem for delay and for severity, and whether
# the variant selects its feature groups (the others use the basic railway features). Two-stage models,
# ensembles and LightGBM and XGBoost with a configuration reused from an earlier search are left out of the
# report. Only Fig. 2 uses such a model (the report calls it LightGBM with a fixed configuration).
VARIANTS = [
    ("linear", "Linear / logistic regression", "0_7_linear_regression", "0_7_logistic_regression", False),
    ("random_forest", "Random forest", "0_8_random_forest", "0_8_random_forest_classifier", False),
    ("svr", "SVR", "0_8_svr", None, False),
    ("xgboost", "XGBoost, tuned", "0_8_xgboost", "0_8_xgboost_classifier", False),
    ("lightgbm", "LightGBM, tuned", "0_8_lightgbm", "0_8_lightgbm_classifier", False),
    ("mlp", "MLP", "7_1_mlp", "7_1_mlp_classifier", False),
    ("multitask", "Multi-task MLP", "7_2_multitask", "7_2_multitask_classifier", False),
    ("tabm", "TabM", "7_4_tabm", "7_4_tabm_classifier", False),
    ("lightgbm_selection", "LightGBM + selection", "0_8_lightgbm", "0_8_lightgbm_classifier", True),
    ("xgboost_selection", "XGBoost + selection", "0_8_xgboost", "0_8_xgboost_classifier", True),
]
BASELINES = {"delay": "advanced_0_7_training_mean", "severity": "advanced_0_7_class_shares"}

# Colours: grey for reference marks, then the categorical slots in fixed order. A model keeps its colour
# in every figure, and markers and line styles repeat the identity for greyscale print. Prediction times
# are ordered, so they get one hue from light (24 h) to dark (0 min).
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BAND_COLOUR = "#f0f0f0"
GREY = "#8a8a8a"
LIGHT_GREY = "#a6a6a6"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
TIME_COLOURS = dict(zip(TIMES, ["#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]))
TIME_MARKERS = dict(zip(TIMES, ["o", "s", "^", "D", "v"]))
WIDTH = 7.0  # inches; a figure over both columns of the IEEE template

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "text.color": INK,
    "pdf.fonttype": 42,
})


# ------------------------------------------------------------------------------------------------ data
def latest(name):
    """The most recent completed run of an experiment (one with config.json and fold_metrics.csv)."""
    runs = sorted(p for p in (RESULTS / name).iterdir()
                  if (p / "config.json").is_file() and (p / "fold_metrics.csv").is_file())
    return runs[-1]


def run_name(stem, feature_set, selection):
    suffix = "" if feature_set == "railway" else f"_{feature_set}"
    return f"advanced_{stem}{suffix}{'_auto_groups' if selection else ''}"


def fold_scores(name, task):
    """Score of a run by prediction time (rows) and fold (columns)."""
    metrics = pd.read_csv(latest(name) / "fold_metrics.csv")
    table = metrics.pivot(index="prediction_time", columns="fold", values=SCORE[task]).loc[TIMES]
    assert table.shape == (5, 5) and table.notna().all().all(), name
    return table


def variants(task):
    """(key, label, run-folder stem, selects feature groups) of the variants that exist for the task."""
    for key, label, delay, severity, selection in VARIANTS:
        stem = delay if task == "delay" else severity
        if stem:
            yield key, label, stem, selection


def cv_scores(feature_sets=("railway", *FEATURE_SETS)):
    """Fold scores of every variant and feature set: {(task, variant key, feature set): 5 x 5 table}."""
    return {(task, key, feature_set): fold_scores(run_name(stem, feature_set, selection), task)
            for task in TASKS for key, _, stem, selection in variants(task) for feature_set in feature_sets}


def differences(scores, candidate, reference):
    """Mean over the folds of score(candidate) - score(reference), by prediction time. Negative: the candidate
    is better. Both runs are scored on the same journeys and folds."""
    return (scores[candidate] - scores[reference]).mean(axis=1)


def feature_set_differences(scores):
    """One row per task, variant, weather feature set and prediction time: its CV score minus railway only."""
    rows = []
    for task in TASKS:
        for key, label, _, selection in variants(task):
            for feature_set in FEATURE_SETS:
                delta = differences(scores, (task, key, feature_set), (task, key, "railway"))
                rows += [{"task": task, "variant": key, "selection": selection, "feature_set": feature_set,
                          "prediction_time": time, "difference": delta[time]} for time in TIMES]
    table = pd.DataFrame(rows)
    return table.assign(lower=table["difference"] < 0)


HOLDOUT = RESULTS / "advanced_holdout"
# The comparisons with the railway-only model. Six were part of the third hold-out evaluation. Observations plus
# forecasts was compared there with observations and with forecasts only. Its comparison with railway only was
# computed afterwards from the saved predictions (advanced_modeling/added_holdout_pair.py) and is read from HOLDOUT_ADDED.
HOLDOUT_ADDED = RESULTS / "advanced_holdout_added_pair"
HOLDOUT_FILES = {"weather": "weather", "forecast": "forecast_vs_railway", "weather_forecast": "weather_forecast_vs_railway",
                 "heat": "heat_vs_railway",
                 "extreme_weather": "extreme_weather_vs_railway", "forecast_heat": "forecast_heat_vs_railway",
                 "forecast_extreme_weather": "forecast_extreme_weather_vs_railway"}


def holdout_differences():
    """Hold-out score with a weather feature set minus railway only, with its 95% interval. A registered model
    whose weather groups were all dropped is the railway-only model: its difference and interval are exactly 0."""
    frames = []
    for task in TASKS:
        for feature_set, name in HOLDOUT_FILES.items():
            folder = HOLDOUT_ADDED if feature_set == "weather_forecast" else HOLDOUT
            table = pd.read_csv(folder / f"{task}_{name}.csv")
            frames.append(table.assign(task=task, feature_set=feature_set))
    table = pd.concat(frames, ignore_index=True)
    return table.assign(identical=table[["delta", "ci_lower", "ci_upper"]].eq(0).all(axis=1))


IMPACT_LABELS = {
    "current_delay": "Current delay", "weekday": "Weekday", "hour": "Hour of departure", "month": "Month",
    "corridor_mean_delay_min_24h": "Mean delay on the corridor, last 24 h", "route_id": "Planned route",
    "planned_travel_min": "Planned travel time", "upstream_planned_min": "Planned time before Frankfurt",
    "service_mean_delay_min_7d": "Mean delay of the service, last 7 d",
}
WEATHER_ROWS = [  # (weather group in feature_impact.csv, label)
    ("temperature", "Temperature, observed"), ("precipitation", "Precipitation, observed"),
    ("wind", "Wind, observed"), ("snow", "Snow, observed"),
    ("forecast_temperature", "Temperature, forecast"), ("forecast_precipitation", "Precipitation, forecast"),
    ("forecast_wind", "Wind, forecast"), ("forecast_snow", "Snow, forecast"),
    ("heat", "Heat"), ("extreme_weather", "Extreme weather"),
    ("heat_extreme_weather", "Heat and extreme weather"),
]
RAILWAY_GROUPS = ("timetable", "calendar", "route", "recent_reliability", "delay")
TOP_RAILWAY = 6


def impact_rows():
    """Gain from a feature in the full set (error of the refit without it minus error of the full set), for
    LightGBM with a reused configuration: the railway features that are among the six with the largest gain
    for either task, ordered by their better rank in the two tasks, and every weather group removed as a whole
    (a group of one feature is that feature)."""
    table = pd.read_csv(RESULTS / "feature_impact.csv")
    table = table[table["model"].isin(["lightgbm", "lightgbm_classifier"])]
    columns = table[table["kind"].eq("column")]
    railway = columns[columns["group"].isin(RAILWAY_GROUPS)]
    largest = railway.groupby(["task", "feature_or_group"])["drop_gain"].max()
    # ranks within a task, because the two tasks have different units
    ranks = pd.DataFrame({task: largest[task].rank(ascending=False) for task in TASKS})
    ranks = ranks[ranks.min(axis=1) <= TOP_RAILWAY]
    chosen = ranks.assign(best=ranks.min(axis=1)).sort_values(["best", *TASKS]).index
    rows = [(IMPACT_LABELS[name], columns[columns["feature_or_group"].eq(name)]) for name in chosen]
    for group, label in WEATHER_ROWS:
        whole = table[table["kind"].eq("group") & table["group"].eq(group)]
        single = columns[columns["group"].eq(group)]
        assert len(whole) or single["feature_or_group"].nunique() == 1, group
        rows.append((label, whole if len(whole) else single))
    return rows, len(chosen)


# ------------------------------------------------------------------------------------------------ drawing
def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)


def panel_title(ax, task):
    ax.set_title({"delay": "Delay", "severity": "Severity"}[task], fontsize=8.5, loc="left", fontweight="bold")


def fig_scores(scores):
    series = [  # (variant key, label, colour, marker, line style)
        (None, "Baseline (training mean or class shares)", GREY, "o", ":"),
        ("linear", "Linear or logistic regression", BLUE, "s", "--"),
        ("lightgbm_selection", "LightGBM + selection", ORANGE, "D", "-"),
        ("lightgbm", "LightGBM, tuned", AQUA, "^", "-."),
        ("tabm", "TabM", YELLOW, "v", (0, (5, 1.5))),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
    x = np.arange(len(TIMES))
    for ax, task in zip(axes, TASKS):
        for key, label, colour, marker, line in series:
            table = scores[(task, key, "railway")] if key else fold_scores(BASELINES[task], task)
            ax.plot(x, table.mean(axis=1), color=colour, marker=marker, linestyle=line, linewidth=1.4,
                    markersize=4, label=label)
        ax.set_xticks(x, [TIME_LABELS[time] for time in TIMES])
        ax.set_xlabel("Prediction time before departure")
        ax.set_ylabel(f"CV {UNIT[task]}")
        panel_title(ax, task)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, loc="lower center", ncol=3, handlelength=3.2,
               columnspacing=1.8)
    fig.tight_layout(w_pad=2.0, rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "fig_scores.pdf")
    plt.close(fig)


def difference_axis(ax, task, labels, score, band=False):
    """Shared layout of Fig. 3 and Fig. 4: feature sets on the y axis, difference from railway only on x.
    With band, differences within ±BAND are shaded (Fig. 3 only)."""
    if band:
        ax.axvspan(-BAND[task], BAND[task], color=BAND_COLOUR, zorder=0)
    ax.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlabel(f"{score} {UNIT[task]} minus railway only\n(negative: lower error with weather)")
    panel_title(ax, task)
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)


def fig_feature_sets(table):
    groups = [  # (label, rows of the table, colour, marker, size)
        ("Variant with basic railway features", lambda t: ~t["selection"], LIGHT_GREY, "o", 9),
        ("LightGBM + selection", lambda t: t["variant"].eq("lightgbm_selection"), ORANGE, "D", 16),
        ("XGBoost + selection", lambda t: t["variant"].eq("xgboost_selection"), VIOLET, "^", 18),
    ]
    # Inside a row: the variants with basic railway features are spread over the upper part in a fixed order, so
    # that marks do not hide each other; the two variants with feature selection each get a line below them.
    track = {"LightGBM + selection": 0.2, "XGBoost + selection": 0.36}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharey=True)
    for ax, task in zip(axes, TASKS):
        part = table[table["task"].eq(task)]
        difference_axis(ax, task, list(FEATURE_SETS.values()), "CV", band=True)
        for row, feature_set in enumerate(FEATURE_SETS):
            points = part[part["feature_set"].eq(feature_set)].reset_index(drop=True)
            for label, chosen, colour, marker, size in groups:
                selected = points[chosen(points)]
                basic = label not in track
                y = row + (np.linspace(-0.36, 0.04, len(selected)) if basic else track[label])
                ax.scatter(selected["difference"], np.broadcast_to(y, len(selected)), s=size, color=colour,
                           marker=marker, alpha=0.9 if basic else 1.0, linewidths=0.5,
                           edgecolors="none" if basic else INK, zorder=2 if basic else 3)
        for row in range(1, len(FEATURE_SETS)):
            ax.axhline(row - 0.5, color=GRID, linewidth=0.5)
    handles = [Line2D([], [], color=colour, marker=marker, linestyle="", markersize=np.sqrt(size) + 0.5,
                      markeredgecolor=colour if label not in track else INK, markeredgewidth=0.5, label=label)
               for label, _, colour, marker, size in groups]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=BAND_COLOUR,
                                 label=f"Within ±{BAND['delay']} min RMSE or ±{BAND['severity']} log loss"))
    fig.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower center", ncol=2, columnspacing=2.5,
               handletextpad=0.5)
    fig.tight_layout(w_pad=1.5, rect=(0, 0.11, 1, 1))
    fig.savefig(OUT / "fig_feature_sets.pdf")
    plt.close(fig)


def time_handles():
    return [Line2D([], [], color=TIME_COLOURS[time], marker=TIME_MARKERS[time], linestyle="", markersize=4.5,
                   label=TIME_LABELS[time]) for time in TIMES]


def fig_impact():
    rows, n_railway = impact_rows()
    labels = [label for label, _ in rows]
    offsets = dict(zip(TIMES, np.linspace(-0.26, 0.26, len(TIMES))))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.2), sharey=True)
    for ax, task in zip(axes, TASKS):
        ax.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
        for y, (_, part) in enumerate(rows):
            values = part[part["task"].eq(task)].set_index("prediction_time")["drop_gain"].reindex(TIMES).dropna()
            for time, value in values.items():
                ax.scatter(value, y + offsets[time], s=13, color=TIME_COLOURS[time], marker=TIME_MARKERS[time],
                           linewidths=0.3, edgecolors="white", zorder=3)
        for y in range(1, len(rows)):
            ax.axhline(y - 0.5, color=GRID if y != n_railway else MUTED, linewidth=0.5 if y != n_railway else 0.7)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlabel(f"Rise of the CV {UNIT[task]} when removed\n(positive: the error is lower with it)")
        panel_title(ax, task)
        style(ax, grid="x")
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=time_handles(), title="Prediction time before departure", frameon=False, fontsize=7.5,
               title_fontsize=7.5, loc="lower center", ncol=5, columnspacing=1.6, handletextpad=0.3)
    fig.tight_layout(w_pad=2.0, rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_impact.pdf")
    plt.close(fig)


def fig_holdout():
    table = holdout_differences()
    labels = [FEATURE_SETS[feature_set] for feature_set in HOLDOUT_FILES]
    offsets = dict(zip(TIMES, np.linspace(-0.32, 0.32, len(TIMES))))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9), sharey=True)
    for ax, task in zip(axes, TASKS):
        difference_axis(ax, task, labels, "Hold-out")
        part = table[table["task"].eq(task)].set_index(["feature_set", "prediction_time"])
        for row, feature_set in enumerate(HOLDOUT_FILES):
            for time in TIMES:
                result, y = part.loc[(feature_set, time)], row + offsets[time]
                if result["identical"]:
                    ax.scatter(0, y, s=13, facecolors="white", edgecolors=TIME_COLOURS[time],
                               marker=TIME_MARKERS[time], linewidths=0.8, zorder=3)
                    continue
                ax.plot([result["ci_lower"], result["ci_upper"]], [y, y], color=TIME_COLOURS[time], linewidth=1.1,
                        zorder=3)
                ax.scatter(result["delta"], y, s=15, color=TIME_COLOURS[time], marker=TIME_MARKERS[time],
                           linewidths=0.4, edgecolors="white", zorder=4)
        for row in range(1, len(labels)):
            ax.axhline(row - 0.5, color=GRID, linewidth=0.5)
    handles = time_handles()
    handles.append(Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", linestyle="", markersize=4.5,
                          label="Identical to the railway-only model"))
    fig.legend(handles=handles[:5], title="Prediction time before departure", frameon=False, fontsize=7.5,
               title_fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=5, columnspacing=1.6,
               handletextpad=0.3)
    fig.legend(handles=handles[5:], frameon=False, fontsize=7.5, loc="lower center", ncol=2, columnspacing=2.5,
               handletextpad=0.5)
    fig.tight_layout(w_pad=1.5, rect=(0, 0.14, 1, 1))
    fig.savefig(OUT / "fig_holdout.pdf")
    plt.close(fig)


if __name__ == "__main__":
    cv = cv_scores()
    fig_scores(cv)
    fig_feature_sets(feature_set_differences(cv))
    fig_impact()
    fig_holdout()
    print(f"Wrote fig_scores.pdf, fig_feature_sets.pdf, fig_impact.pdf and fig_holdout.pdf to {OUT}")
