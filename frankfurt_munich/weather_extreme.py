"""One extreme-weather feature at each prediction time: heat, heavy rain and gusts.

Writes data/prediction_rows_weather_extreme_<split>.parquet (the row key of the
prediction rows, the weather hour, the three parts and their combination). Time
and route follow weather_engineered.py. Every part is built like
heat_degree_hours_24h, a sum over route stations of the amount beyond an onset:

- heat_part: sum over stations and the 24 hours of max(0, T - 32 °C);
- gust_part: sum over stations and the 24 hours of max(0, gust - 22 m/s);
- rain_part: sum over stations of max(0, 24 h total - 30 mm). The onset was read
  from the 24 h total, so the excess is of that total, not of each hour.

extreme_weather_24h = heat_part + w_rain * rain_part + w_gust * gust_part, where
w = mean non-zero heat_part / mean non-zero part over the CV rows. An average
rain or gust event thus counts like an average heat event, in degree-hours. The
weights use weather only, no outcomes; the hold-out set reuses the CV weights.

ONSETS were read off the outcome rates of all five CV folds at 0 min, so CV
scores are optimistic. Cold and snow are left out: no onset was visible.

Run from the project root: .venv/bin/python frankfurt_munich/weather_extreme.py
"""
from __future__ import annotations

import json

import pandas as pd

from weather_engineered import DATA, HERE, ROUTES, ROW_KEY, journey_branches, load_weather, rolling

HEAT_C, GUST_MS, RAIN_24H_MM = 32.0, 22.0, 30.0
PARTS = ["heat_part", "rain_part", "gust_part"]
EXTREME = "extreme_weather_24h"


def branch_parts(t: pd.DataFrame, p: pd.DataFrame, g: pd.DataFrame, stations: list[str]) -> pd.DataFrame:
    """The three parts of one branch by weather hour."""
    t, p, g = t[stations], p[stations], g[stations]
    return pd.DataFrame({
        "heat_part": rolling((t - HEAT_C).clip(lower=0), 24, "sum").sum(axis=1, min_count=1),
        "rain_part": (rolling(p, 24, "sum") - RAIN_24H_MM).clip(lower=0).sum(axis=1, min_count=1),
        "gust_part": rolling((g - GUST_MS).clip(lower=0), 24, "sum").sum(axis=1, min_count=1)})


def parts(rows: pd.DataFrame, branches: pd.Series, tables: dict) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    branch = rows.journey_id.map(branches)
    assert branch.notna().all(), "journey without a branch"
    out = pd.DataFrame(index=rows.index, columns=PARTS, dtype=float)
    for name, stations in ROUTES.items():
        mask = branch.eq(name)
        hourly = branch_parts(tables["t"], tables["p"], tables["g"], stations)
        out.loc[mask, PARTS] = hourly.reindex(rows.weather_hour_utc[mask])[PARTS].to_numpy()
    return out


def main() -> None:
    tables, _ = load_weather()
    branches = journey_branches()
    weights = None
    audit = {"onsets": {"heat_c": HEAT_C, "gust_ms": GUST_MS, "rain_24h_mm": RAIN_24H_MM}}
    for split in ("cv", "holdout"):  # cv first: it sets the weights
        prediction = pd.read_parquet(DATA / f"prediction_rows_{split}.parquet", columns=ROW_KEY)
        base = pd.read_parquet(DATA / f"prediction_rows_weather_{split}.parquet", columns=[*ROW_KEY, "weather_hour_utc"])
        if not base[ROW_KEY].equals(prediction[ROW_KEY]):
            raise ValueError("base weather is out of date; re-run frankfurt_munich/weather_features.py")
        values = parts(base, branches, tables)
        if weights is None:
            means = {c: values.loc[values[c] > 0, c].mean() for c in PARTS}
            weights = {c: means["heat_part"] / means[c] for c in PARTS}
        values[EXTREME] = sum(weights[c] * values[c] for c in PARTS)
        base.join(values).to_parquet(DATA / f"prediction_rows_weather_extreme_{split}.parquet",
                                     index=False, compression="zstd")
        if split == "cv":
            audit["weights"] = weights
            audit["cv"] = {"rows": len(values), "missing": int(values.isna().sum().sum()),
                           "share_nonzero": {c: round(float(values[c].gt(0).mean()), 4) for c in values},
                           "max": {c: round(float(values[c].max()), 1) for c in values}}
    (HERE / "weather_extreme_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
