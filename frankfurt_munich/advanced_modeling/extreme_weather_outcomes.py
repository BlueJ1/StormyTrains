"""Outcome shares on heat, rain and gust days in the CV set (modelling plan 11.2; finishing plan C3).

Descriptive: no model is fitted and no hold-out row is read.

For each prediction time and each of the three parts of the extreme-weather column
(build_extreme_weather.py), the CV prediction rows are split into the rows where the part is
above zero ("with") and the rows where it is zero ("without"). A part is above zero when a
station of the planned route was beyond the onset in the 24 hour labels up to the cutoff:
- heat: a temperature above 30 °C;
- rain: more than 30 mm in the 24 hours;
- gust: a gust above 22 m/s.
The rows without a weather branch (494) have no value and are in neither group.

For both groups: the number of rows, the number of departure days among them, the share of
journeys that arrived 60+ min late or were cancelled (severity classes severe and canceled), and
the mean arrival delay of the journeys that completed. Each is given over all CV rows (fold
"all") and for each of the five folds. A journey has a row at every prediction time at which no
cancellation of it was in force, so the rows, and with them the shares, change with the
prediction time.

Writes results/extreme_weather_outcomes.csv and prints the table of advanced_modeling/README.md.

Run from the project root:
.venv/bin/python frankfurt_munich/advanced_modeling/extreme_weather_outcomes.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
from advanced_data import ADVANCED, ADVANCED_RESULTS
from data import DATA, PREDICTION_TIMES, ROW_KEY, TIME_COLUMN, merge_inputs
from extreme_weather_columns import GUST, HEAT, RAIN

CONDITIONS = {"heat": HEAT, "rain": RAIN, "gust": GUST}
OUTPUT = ADVANCED_RESULTS / "extreme_weather_outcomes.csv"
MEASURES = {"severe_or_canceled": "share 60+ min or cancelled", "mean_delay_min": "mean delay (min)"}


def group_outcomes(rows: pd.DataFrame) -> dict:
    return {"rows": len(rows), "days": rows[TIME_COLUMN].dt.normalize().nunique(),
            "severe_or_canceled": rows["severe_or_canceled"].mean(),
            "completed": int(rows["arrival_delay_min"].notna().sum()),
            "mean_delay_min": rows["arrival_delay_min"].mean()}


def outcome_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per condition, prediction time and fold ("all" and each fold), with both groups side by side.

    `rows` holds the prediction rows with their outcomes, their fold and the three parts."""
    records = []
    for condition, part in CONDITIONS.items():
        known = rows[rows[part].notna()]
        for prediction_time in PREDICTION_TIMES:
            at_time = known[known["prediction_time"].astype(str) == prediction_time]
            for fold, frame in [("all", at_time), *at_time.groupby("fold")]:
                above = frame[part] > 0
                record = {"condition": condition, "prediction_time": prediction_time, "fold": fold}
                for group, selected in (("with", frame[above]), ("without", frame[~above])):
                    record.update({f"{name}_{group}": value for name, value in group_outcomes(selected).items()})
                records.append(record)
    return pd.DataFrame(records)


def fold_counts(table: pd.DataFrame, measure: str) -> pd.Series:
    """In how many of the five folds the measure is higher with the condition than without, per condition and time."""
    folds = table[table["fold"].astype(str) != "all"]
    higher = folds[f"{measure}_with"] > folds[f"{measure}_without"]
    return higher.groupby([folds["condition"], folds["prediction_time"]]).sum()


def readme_table(table: pd.DataFrame) -> str:
    overall = table[table["fold"].astype(str) == "all"].set_index(["condition", "prediction_time"])
    counts = {measure: fold_counts(table, measure) for measure in MEASURES}
    header = ["Condition", "Prediction time", "Rows with", "Days with",
              "60+ min or cancelled: with", "60+ min or cancelled: without",
              "60+ min or cancelled: folds higher with",
              "Mean delay (min): with", "Mean delay (min): without", "Mean delay: folds higher with"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for (condition, prediction_time), row in overall.iterrows():
        key = (condition, prediction_time)
        lines.append("| " + " | ".join([
            condition, prediction_time, f"{row.rows_with:,}", str(row.days_with),
            f"{row.severe_or_canceled_with:.1%}", f"{row.severe_or_canceled_without:.1%}",
            f"{counts['severe_or_canceled'].get(key, 0)} of 5",
            f"{row.mean_delay_min_with:.1f}", f"{row.mean_delay_min_without:.1f}",
            f"{counts['mean_delay_min'].get(key, 0)} of 5"]) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs-dir", type=Path, default=ADVANCED)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    args = parser.parse_args(argv)
    rows = pd.read_parquet(DATA / "prediction_rows_cv.parquet",
                           columns=[*ROW_KEY, TIME_COLUMN, "fold", "severe_or_canceled", "arrival_delay_min"])
    parts = pd.read_parquet(args.inputs_dir / "extreme_weather_cv.parquet", columns=[*ROW_KEY, *CONDITIONS.values()])
    table = outcome_shares(merge_inputs(rows, parts))
    table.to_csv(args.results_dir / OUTPUT.name, index=False)
    print(readme_table(table))


if __name__ == "__main__":
    main()
