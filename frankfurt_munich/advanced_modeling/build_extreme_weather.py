"""Build the heat and extreme-weather inputs from the DWD observations, without reading targets.

Carried over from the branch `feature-engineering` (weather_engineered.py and
weather_extreme.py, 10-30 November 2026) on 30 November 2026, with two changes
asked for by the group: heat starts at 30 °C in both features (the extreme
feature used 32 °C), and every part is the average over the route stations, not
the sum. With the sum, the Stuttgart branch (10 stations) reached higher values
than the Nürnberg branch (7) in the same weather.

Writes <inputs-dir>/extreme_weather_<split>.parquet: the row key, the weather
hour, the three parts, their combination and the two model columns.

TIME AND ROUTE follow the observed weather of the advanced models
(build_advanced_weather.py): the latest DWD hour label at or before the cutoff
(weather_features.cutoff_utc), and the fixed station list (weather_features.ROUTES)
of the branch in the planned timetable (`weather_branch`). A window of 24 h is
the 24 hour labels H-23 ... H ending with that hour. Rows without a weather
branch get no value, like the route aggregates of the observed weather.

PARTS. Each is an amount beyond an onset, averaged over the route stations:
- heat_degree_hours_24h: per station, the sum over the 24 hours of
  max(0, T - 30 °C);
- rain_excess_24h_mm: per station, max(0, 24 h total - 30 mm). The onset is of
  the 24 h total, so the excess is of that total, not of each hour;
- gust_excess_24h: per station, the sum over the 24 hours of
  max(0, gust - 22 m/s).

extreme_weather_24h = heat + w_rain * rain + w_gust * gust, where
w = mean non-zero heat part / mean non-zero part over the CV rows. An average
rain or gust event thus counts like an average heat event, in degree-hours.
The weights use weather only, no outcomes. They are computed once on the rows
of all five CV folds, so the value of a validation fold's row uses weights that
its own weather helped to set. The CV build computes them and writes them to
extreme_weather_weights.json (committed); the hold-out build reads them from
there.

HOLD-OUT BUILD. Before any hold-out file is read, the hold-out gate
(holdout_gate.py) must pass and the weights file must be the one of the
committed registration: run_final.py stores its checksum there for every
registration with a Phase 11 feature set. The file is read once, and that one
read is checked, parsed and named in the audit. The file's onsets must also
equal the ones in this module. With --inputs-dir other than the default, the
weights are read from and written to that directory unless --weights is given,
so that a trial build does not replace the committed file.

TIME. The cutoff bounds the hour label of an observation, not the time DWD
published it. The publication delay is not measured (modelling plan, rule 2),
so the newest hour may not have been available to a system in use.

MODEL COLUMNS. heat_degree_hours_24h_log = log(1 + heat_degree_hours_24h) and
extreme_weather_24h_log = log(1 + extreme_weather_24h). The logarithm shortens
the long tail for the linear models; tree models are unaffected by it.

ONSETS. The branch read 32 °C, 30 mm and 22 m/s off the outcome rates of all
five CV folds at 0 min, with recorded-route branches and summed parts. So CV
scores of the extreme feature are optimistic. 30 °C for heat was fixed before
any screening (modelling plan 1.5). Cold and snow are left out: the branch saw
no onset for them.

MISSING VALUES. Sums and averages use whatever hours and stations have a value;
a part is missing only if none has (the observation tables have no gaps at
present). The first rows have windows that start before the weather tables
(29 June 2024); they use the hours that exist (counted in the audit).

Run from the project root:
.venv/bin/python frankfurt_munich/advanced_modeling/build_extreme_weather.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
from advanced_data import ADVANCED
from data import DATA, ROW_KEY, TIME_COLUMN, merge_inputs
from extreme_weather_columns import EXTREME, EXTREME_LOG, FEATURES, GUST, HEAT, HEAT_LOG, PARTS, RAIN  # noqa: F401
from holdout_gate import REGISTRY, committed_registration
from weather_features import ROUTES, branch_routes, cutoff_utc, hourly_table

HEAT_C, RAIN_24H_MM, GUST_MS = 30.0, 30.0, 22.0
ONSETS = {"heat_c": HEAT_C, "rain_24h_mm": RAIN_24H_MM, "gust_ms": GUST_MS}
WEIGHTS = Path(__file__).resolve().parent / "extreme_weather_weights.json"
WEIGHTS_FINGERPRINT = "advanced/extreme_weather_weights.json"  # its name among the registration's checksums


def hourly_tables() -> dict[str, pd.DataFrame]:
    """Temperature, precipitation and gust: one column per station, one row per UTC hour."""
    tables = {name: hourly_table(variable, column) for name, variable, column in
              (("t", "temperature", "temperature_c"), ("p", "precipitation", "precipitation_mm"),
               ("g", "gust", "gust_ms"))}
    hours = pd.date_range(min(t.index.min() for t in tables.values()),
                          max(t.index.max() for t in tables.values()), freq="h")
    return {name: table.reindex(hours) for name, table in tables.items()}


def last_24h(table: pd.DataFrame) -> pd.DataFrame:
    """Per station, the sum over the hour labels H-23 ... H, skipping missing values."""
    return table.rolling("24h", min_periods=1).sum()


def branch_parts(tables: dict[str, pd.DataFrame], stations: list[str]) -> pd.DataFrame:
    """The three parts of one branch by weather hour, each averaged over its stations."""
    t, p, g = (tables[name][stations] for name in ("t", "p", "g"))
    return pd.DataFrame({
        HEAT: last_24h((t - HEAT_C).clip(lower=0)).mean(axis=1),
        RAIN: (last_24h(p) - RAIN_24H_MM).clip(lower=0).mean(axis=1),
        GUST: last_24h((g - GUST_MS).clip(lower=0)).mean(axis=1)})


def parts(rows: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The parts of each row. `rows` needs the row key, the planned departure and `weather_branch`."""
    rows = rows.reset_index(drop=True)
    branch, _ = branch_routes(rows["weather_branch"])  # also refuses a branch that is not in ROUTES
    hour = cutoff_utc(rows).dt.floor("h")
    out = pd.DataFrame(np.nan, index=rows.index, columns=PARTS)
    for name, stations in ROUTES.items():
        mask = branch.eq(name)
        out.loc[mask, PARTS] = branch_parts(tables, stations).reindex(hour[mask])[PARTS].to_numpy()
    return rows[ROW_KEY].assign(weather_hour_utc=hour).join(out)


def weights_from(values: pd.DataFrame) -> dict[str, float]:
    """Weights that give an average non-zero rain or gust part the size of an average non-zero heat part."""
    means = {part: values.loc[values[part] > 0, part].mean() for part in PARTS}
    if not all(mean > 0 for mean in means.values()):  # also false for a part that is never above zero
        raise ValueError(f"a part is never above zero, so it has no weight: {means}")
    return {part: float(means[HEAT] / means[part]) for part in PARTS}


def combine(values: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Add the combination and the two model columns."""
    values = values.copy()
    values[EXTREME] = sum(weights[part] * values[part] for part in PARTS)
    values[HEAT_LOG], values[EXTREME_LOG] = np.log1p(values[HEAT]), np.log1p(values[EXTREME])
    return values


def checksum(content: bytes) -> str:
    """SHA-256, as holdout_gate.fingerprint_files computes it for the registration."""
    return hashlib.sha256(content).hexdigest()


def tables_checksum(tables: dict[str, pd.DataFrame]) -> str:
    """One checksum of the hourly weather tables: station names, hours and values."""
    digest = hashlib.sha256()
    for name in sorted(tables):
        table = tables[name]
        digest.update(",".join([name, *table.columns]).encode())
        digest.update(pd.util.hash_pandas_object(table, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def default_weights(inputs_dir: Path) -> Path:
    """The committed file for the default inputs directory, however it is written; else a file in `inputs_dir`."""
    return WEIGHTS if inputs_dir.resolve() == ADVANCED.resolve() else inputs_dir / WEIGHTS.name


def registered_weights(registry: Path, path: Path) -> tuple[dict[str, float], str]:
    """The stored weights for the hold-out build and their checksum, refused unless they are the registered ones.

    Called before any hold-out file is read. The file is read once: the bytes that are checked are the bytes
    that are parsed, so replacing the file afterwards changes nothing."""
    registration = committed_registration(registry)
    content = path.read_bytes()
    if registration["development_fingerprints"].get(WEIGHTS_FINGERPRINT) != checksum(content):
        raise PermissionError(f"{path} is not the weights file of the committed registration")
    stored = json.loads(content)
    if stored["onsets"] != ONSETS or set(stored["weights"]) != set(PARTS):
        raise PermissionError(f"{path} was computed with other onsets or parts than this module's")
    return stored["weights"], checksum(content)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs-dir", type=Path, default=ADVANCED)
    parser.add_argument("--split", choices=("cv", "holdout"), default="cv")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--weights", type=Path,
                        help="default: the committed file, or <inputs-dir>/extreme_weather_weights.json "
                             "when --inputs-dir is given")
    args = parser.parse_args(argv)
    if args.weights is None:
        args.weights = default_weights(args.inputs_dir)
    if args.split == "holdout":
        weights, weights_sha256 = registered_weights(args.registry, args.weights)
    rows_path = DATA / f"prediction_rows_{args.split}.parquet"
    timetable_path = args.inputs_dir / f"timetable_{args.split}.parquet"
    rows = pd.read_parquet(rows_path, columns=[*ROW_KEY, TIME_COLUMN, *(["fold"] if args.split == "cv" else [])])
    timetable = pd.read_parquet(timetable_path, columns=[*ROW_KEY, "weather_branch"])
    rows = merge_inputs(rows, timetable).reset_index(drop=True)
    tables = hourly_tables()
    values = parts(rows, tables)
    if args.split == "cv":
        weights = weights_from(values)
        known = values[PARTS].notna().all(axis=1)
        calibration = {
            "onsets": ONSETS,
            "weights": weights,
            "rows": int(known.sum()),
            "mean_of_non_zero": {part: float(values.loc[values[part] > 0, part].mean()) for part in PARTS},
            # How far the weights move with the rows they are computed on.
            "weights_without_fold": {str(fold): weights_from(values[rows.fold.ne(fold)])
                                     for fold in sorted(rows.fold.unique())},
            "weights_by_prediction_time": {str(time): weights_from(group) for time, group
                                           in values.groupby("prediction_time", observed=True)},
        }
        content = (json.dumps(calibration, indent=2) + "\n").encode()
        args.weights.write_bytes(content)
        weights_sha256 = checksum(content)
    output = combine(values, weights)
    output_path = args.inputs_dir / f"extreme_weather_{args.split}.parquet"
    output.to_parquet(output_path, index=False, compression="zstd")
    first_hour = tables["t"].index.min()
    columns = [*PARTS, EXTREME]
    audit = {
        "rows": len(output),
        "weights": weights,
        "weights_sha256": weights_sha256,
        "output_sha256": checksum(output_path.read_bytes()),  # ties this audit and its weights to the column file
        # What the columns were built from: the files the rows come from, by the names of the evaluation's
        # checksums (run_final.extreme_weather_inputs), and the DWD tables of temperature, precipitation and gusts.
        "inputs_sha256": {f"data/{rows_path.name}": checksum(rows_path.read_bytes()),
                          f"advanced/{timetable_path.name}": checksum(timetable_path.read_bytes())},
        "weather_tables_sha256": tables_checksum(tables),
        "known": {str(k): int(v) for k, v in
                  output.groupby("prediction_time", observed=True)[EXTREME].count().items()},
        "rows_with_window_before_first_hour":
            int(output.weather_hour_utc.lt(first_hour + pd.Timedelta(hours=23)).sum()),
        "share_above_zero": {c: round(float(output[c].gt(0).mean()), 4) for c in columns},
        "max": {c: round(float(output[c].max()), 2) for c in columns},
    }
    (args.inputs_dir / f"extreme_weather_{args.split}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
