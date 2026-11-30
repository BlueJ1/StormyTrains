"""Tune the seven non-linear models on the heat-only weather arm.

The heat arm (railway features + log(1 + heat_degree_hours_24h), see
features.weather_columns) was first screened with the configurations chosen
for the base weather (run_weather_fe_screen.py). Here each model gets its own
flat random search on that arm: the same search space, seed and 50
configurations as its railway-only and base-weather searches (tuning.py), so
the three tuned arms are compared on equal terms. Chosen by RMSE (delay) or
log loss (severity).

Runs go to results_weather_fe/<model>_weather_heat_tuned/.
Usage: run_heat_tuning.py [model ...]   (default: all seven, fastest first)
"""
from __future__ import annotations

import sys
import time

import pandas as pd

from run_tuned_models import MODELS
from run_weather_fe_screen import SCREEN, FEATURE_SET, run_name
from tuning import run_search

ORDER = ["lightgbm", "xgboost", "lightgbm_classifier", "xgboost_classifier", "svr",
         "random_forest_classifier", "random_forest"]

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    names = sys.argv[1:] or ORDER
    unknown = set(names) - set(MODELS)
    if unknown:
        sys.exit(f"unknown models: {sorted(unknown)}; choose from {list(MODELS)}")
    for model in names:
        task, factory, space = MODELS[model]
        name = run_name(model, "heat_tuned")
        start = time.perf_counter()
        print(f"\n{name} ({task})", flush=True)
        summary = run_search(name, task, factory, space, weather="heat",
                             feature_set=FEATURE_SET, results_dir=SCREEN)
        print(summary.round(4).to_string(index=False))
        print(f"  {(time.perf_counter() - start) / 60:.1f} min", flush=True)
