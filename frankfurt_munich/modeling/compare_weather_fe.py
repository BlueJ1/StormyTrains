"""Compare the weather arms of the screen (run_weather_fe_screen.py) and the
tuned heat arm (run_heat_tuning.py).

For each model and prediction time: the mean score of each arm over the 5 week
folds, and for each arm other than railway its paired differences against the
railway arm and the base weather arm: the mean difference and the number of
folds (of 5) in which that arm is better. The tuned heat arm, where it exists,
is also compared with the untuned heat arm. Lower is better for both scores, so
a negative difference favours the arm. `d12` marks a mean gain of at least
0.1 min RMSE or 0.003 log loss (the advanced plan's D12), as a reference only.

Tuning: the railway and base arms use the configurations of their own
searches; fe_replace, fe_add, heat and extreme reuse the base-weather configurations;
heat_tuned has its own search. Linear models have no tuned arm.

Writes results_weather_fe/comparison.csv and prints Markdown tables.
Usage: compare_weather_fe.py
"""
from __future__ import annotations

import pandas as pd

from data import PREDICTION_TIMES
from run_weather_fe_screen import ARMS, LINEAR, SCREEN, TUNED, run_name
from tuning import SCORE

D12 = {"rmse": 0.1, "log_loss": 0.003}
ALL_ARMS = [*ARMS, "heat_tuned"]
# (arm, reference) pairs that get a paired difference
PAIRS = [(arm, ref) for arm in ALL_ARMS if arm != "railway"
         for ref in ("railway", "base") if ref != arm] + [("heat_tuned", "heat"), ("extreme", "heat"),
                                                ("extreme", "heat_tuned")]


def fold_scores(model: str, arm: str, metric: str) -> pd.DataFrame | None:
    runs = sorted((SCREEN / run_name(model, arm)).glob("*/fold_metrics.csv"))
    if not runs:
        return None
    return pd.read_csv(runs[-1]).pivot(index="prediction_time", columns="fold", values=metric)


def compare() -> pd.DataFrame:
    rows = []
    for model, (task, _) in {**LINEAR, **TUNED}.items():
        metric = SCORE[task]
        scores = {arm: fold_scores(model, arm, metric) for arm in ALL_ARMS}
        if any(scores[arm] is None for arm in ARMS):
            continue
        for pt in PREDICTION_TIMES:
            row = {"task": task, "model": model, "prediction_time": pt, "metric": metric,
                   **{arm: (scores[arm].loc[pt].mean() if scores[arm] is not None else None)
                      for arm in ALL_ARMS}}
            for arm, reference in PAIRS:
                if scores[arm] is None or scores[reference] is None:
                    continue
                diff = scores[arm].loc[pt] - scores[reference].loc[pt]
                row[f"{arm}_vs_{reference}"] = diff.mean()
                row[f"{arm}_vs_{reference}_folds"] = int((diff < 0).sum())
                row[f"{arm}_vs_{reference}_d12"] = bool(diff.mean() <= -D12[metric])
            rows.append(row)
    return pd.DataFrame(rows)


def cell(r, key: str, digits: int) -> str:
    if key not in r or pd.isna(r[key]):
        return "–"
    mark = " **D12**" if r[f"{key}_d12"] else ""
    return f"{r[key]:+.{digits}f} ({int(r[f'{key}_folds'])}/5){mark}"


def markdown(table: pd.DataFrame, task: str) -> str:
    part = table[table.task == task]
    digits = 2 if task == "delay" else 4
    names = {"railway": "Railway", "base": "Base", "fe_replace": "FE replace", "fe_add": "FE add",
             "heat": "Heat", "heat_tuned": "Heat tuned", "extreme": "Extreme"}
    scores = ["| Model | Time | " + " | ".join(names[a] for a in ALL_ARMS) + " |",
              "|---|---|" + "---|" * len(ALL_ARMS)]
    versus = ["| Model | Time | " + " | ".join(f"{names[a]} − railway" for a in ALL_ARMS[1:])
              + " | Heat − base | Heat tuned − base | Heat tuned − heat | Extreme − base | Extreme − heat | Extreme − heat tuned |",
              "|---|---|" + "---|" * (len(ALL_ARMS) + 5)]
    for _, r in part.iterrows():
        head = f"| {r.model} | {r.prediction_time} | "
        scores.append(head + " | ".join("–" if pd.isna(r[a]) else f"{r[a]:.{digits}f}"
                                        for a in ALL_ARMS) + " |")
        keys = [f"{a}_vs_railway" for a in ALL_ARMS[1:]]
        keys += ["heat_vs_base", "heat_tuned_vs_base", "heat_tuned_vs_heat",
                 "extreme_vs_base", "extreme_vs_heat", "extreme_vs_heat_tuned"]
        versus.append(head + " | ".join(cell(r, k, digits + 1) for k in keys) + " |")
    return "\n".join(scores) + "\n\nDifferences (folds of 5 in which the arm is better):\n\n" + "\n".join(versus)


if __name__ == "__main__":
    table = compare()
    table.to_csv(SCREEN / "comparison.csv", index=False)
    for task in ("delay", "severity"):
        metric = "RMSE (min)" if task == "delay" else "log loss"
        print(f"\n### {task}: {metric}, mean over 5 folds; differences negative = arm better\n")
        print(markdown(table, task))
