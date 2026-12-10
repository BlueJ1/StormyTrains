"""Hold-out comparison of observations plus forecasts with railway features only.

The third hold-out evaluation (run_final.py evaluate, plan 11.11) compared six weather feature sets with railway
features only. Observations plus forecasts was compared only with observations and with forecasts. This script adds
the comparison with railway features only, for the report (Fig. 4). It fits nothing and scores nothing: it reads the
saved predictions of the two final models in results/advanced_holdout and applies the same bootstrap over whole ISO
weeks (final_analysis.paired_bootstrap_ci, same seed and number of resamples). Before it writes anything, it
recomputes the saved comparison of forecasts with railway features only and stops if the result differs.

Output: results/advanced_holdout_added_pair/{delay,severity}_weather_forecast_vs_railway.csv

Run from this folder: ../../.venv/bin/python added_holdout_pair.py
"""
from pathlib import Path

import pandas as pd

from final_analysis import paired_bootstrap_ci

HERE = Path(__file__).resolve().parent
HOLDOUT = HERE / "results" / "advanced_holdout"
OUTPUT = HERE / "results" / "advanced_holdout_added_pair"


def main():
    OUTPUT.mkdir(exist_ok=True)
    for task in ("delay", "severity"):
        railway = pd.read_parquet(HOLDOUT / f"{task}_railway.parquet")
        check = paired_bootstrap_ci(railway, pd.read_parquet(HOLDOUT / f"{task}_forecast.parquet"), task)
        saved = pd.read_csv(HOLDOUT / f"{task}_forecast_vs_railway.csv")
        pd.testing.assert_frame_equal(check.reset_index(drop=True), saved, check_dtype=False, rtol=1e-12, atol=1e-12)
        added = paired_bootstrap_ci(railway, pd.read_parquet(HOLDOUT / f"{task}_weather_forecast.parquet"), task)
        added.to_csv(OUTPUT / f"{task}_weather_forecast_vs_railway.csv", index=False)
        print(added[["prediction_time", "delta", "ci_lower", "ci_upper"]].to_string(index=False))


if __name__ == "__main__":
    main()
