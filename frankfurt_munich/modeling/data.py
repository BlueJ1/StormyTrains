"""Load the modelling rows for one prediction time.

The rows are data/prediction_rows_<split>.parquet for that prediction time,
joined with the journey columns the features need and with the derived
columns below. With weather=True, the route weather at the prediction time
(see frankfurt_munich/weather_features.py) is merged on from
data/prediction_rows_weather_<split>.parquet; the railway-only models never
read that file. The weather file must hold exactly the prediction rows (same
rows, order and `predicted_at`), or it is out of date and loading fails. So
railway-only and weather models see exactly the same rows. Missing
`current_delay` values are kept; the models decide how to treat them.

Derived columns:
- `planned_travel_min`: planned München arrival minus planned Frankfurt
  departure, in minutes;
- `hour`, `weekday` (0 = Monday), `month`: of the planned Frankfurt departure;
- with weather, `snow_on_route_24h` is turned from a boolean into 0/1, so
  that it can be used as a numeric feature.

CV rows keep their `fold` (see frankfurt_munich/folds.py). The hold-out set is
not to be looked at yet, so loading it needs allow_holdout=True.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.insert(0, str(HERE.parent))
from folds import TIME_COLUMN  # noqa: E402  frankfurt_munich/folds.py
from features import EXTREME_LOG, HEAT_LOG, WEATHER, WEATHER_FE, weather_version  # noqa: E402

PREDICTION_TIMES = ["24h", "6h", "1h", "20min", "0min"]
JOURNEY_COLUMNS = ["journey_id", "train_type", "starts_at_origin",
                   "destination_arrival_planned_local", "observed_stops",
                   "recorded_route", "unobserved_sequence_positions"]
ROW_KEY = ["journey_id", "prediction_time", "predicted_at"]


def load_rows(prediction_time: str, split: str = "cv", allow_holdout: bool = False,
              weather: bool | str = False) -> pd.DataFrame:
    """weather: False (railway only), True or "base", "fe_replace", "fe_add", "heat" or "extreme".

    Every weather arm merges the 14 base columns; the "fe_*" and "heat" arms also
    merge the engineered columns from data/prediction_rows_weather_fe_<split>.parquet
    (see frankfurt_munich/weather_engineered.py), and "heat" adds HEAT_LOG =
    log(1 + heat_degree_hours_24h), which squashes the long tail for the linear
    models and SVR (trees are nearly unaffected by it); "extreme" adds EXTREME_LOG likewise from
    data/prediction_rows_weather_extreme_<split>.parquet (weather_extreme.py). Which columns are features is
    decided by features.weather_columns.
    """
    version = weather_version(weather)
    if prediction_time not in PREDICTION_TIMES:
        raise ValueError(f"unknown prediction time {prediction_time!r}")
    if split not in ("cv", "holdout"):
        raise ValueError(f"unknown split {split!r}")
    if split == "holdout" and not allow_holdout:
        raise PermissionError("The hold-out set is not to be looked at yet; "
                              "pass allow_holdout=True for the final evaluation.")

    rows = pd.read_parquet(DATA / f"prediction_rows_{split}.parquet")
    if version is not None:
        path = DATA / f"prediction_rows_weather_{split}.parquet"
        weather_rows = pd.read_parquet(path, columns=[*ROW_KEY, "weather_hour_utc", *WEATHER])
        if not weather_rows[ROW_KEY].equals(rows[ROW_KEY]):
            raise ValueError(f"{path.name} does not match the prediction rows; "
                             "re-run frankfurt_munich/weather_features.py")
        rows = rows.join(weather_rows.drop(columns=ROW_KEY))
        rows["snow_on_route_24h"] = rows["snow_on_route_24h"].astype(float)
    if version in ("fe_replace", "fe_add", "heat"):
        path = DATA / f"prediction_rows_weather_fe_{split}.parquet"
        engineered = pd.read_parquet(path, columns=[*ROW_KEY, "weather_hour_utc", *WEATHER_FE])
        if not (engineered[ROW_KEY].equals(rows[ROW_KEY])
                and engineered["weather_hour_utc"].equals(rows["weather_hour_utc"])):
            raise ValueError(f"{path.name} does not match the prediction rows; "
                             "re-run frankfurt_munich/weather_engineered.py")
        rows = rows.join(engineered[WEATHER_FE])
    if version == "heat":
        rows[HEAT_LOG] = np.log1p(rows["heat_degree_hours_24h"])
    if version == "extreme":
        path = DATA / f"prediction_rows_weather_extreme_{split}.parquet"
        extreme = pd.read_parquet(path, columns=[*ROW_KEY, "weather_hour_utc", "extreme_weather_24h"])
        if not (extreme[ROW_KEY].equals(rows[ROW_KEY])
                and extreme["weather_hour_utc"].equals(rows["weather_hour_utc"])):
            raise ValueError(f"{path.name} does not match the prediction rows; "
                             "re-run frankfurt_munich/weather_extreme.py")
        rows["extreme_weather_24h"] = extreme["extreme_weather_24h"]
        rows[EXTREME_LOG] = np.log1p(rows["extreme_weather_24h"])
    rows = rows[rows["prediction_time"] == prediction_time]
    journeys = pd.read_parquet(DATA / f"journeys_{split}.parquet",
                               columns=JOURNEY_COLUMNS)
    rows = rows.merge(journeys, on="journey_id", how="left", validate="one_to_one")

    departure = rows[TIME_COLUMN]
    rows["planned_travel_min"] = (
        rows["destination_arrival_planned_local"] - departure).dt.total_seconds() / 60
    rows["hour"] = departure.dt.hour
    rows["weekday"] = departure.dt.dayofweek
    rows["month"] = departure.dt.month
    return rows.reset_index(drop=True)


def merge_inputs(rows: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Join one cutoff-specific input row per prediction, preserving cohort and order."""
    index = pd.MultiIndex.from_frame(rows[ROW_KEY])
    inputs = inputs.set_index(ROW_KEY)
    if not index.is_unique or not inputs.index.is_unique or len(index.difference(inputs.index)):
        raise ValueError("advanced inputs do not uniquely cover the prediction rows")
    aligned = inputs.reindex(index).reset_index(drop=True)
    return rows.reset_index(drop=True).drop(columns=aligned.columns, errors="ignore").join(aligned)
