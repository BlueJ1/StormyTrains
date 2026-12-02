"""The heat and extreme-weather inputs (build_extreme_weather.py)."""
import json

import numpy as np
import pandas as pd
import pytest

import build_extreme_weather
from advanced_data import ADVANCED
from build_extreme_weather import (EXTREME, EXTREME_LOG, GUST, GUST_MS, HEAT, HEAT_C, HEAT_LOG, ONSETS, PARTS, RAIN,
                                   RAIN_24H_MM, WEIGHTS, WEIGHTS_FINGERPRINT, branch_parts, checksum, combine,
                                   default_weights, hourly_tables, parts, weights_from)
from weather_features import ROUTES

STATIONS = sorted({eva for evas in ROUTES.values() for eva in evas})
NUERNBERG = ROUTES["nuernberg"]
FIRST, SECOND = NUERNBERG[1], NUERNBERG[2]


def calm(start="2025-01-14 00:00", hours=72):
    """Synthetic tables: 20 °C, no rain, gusts of 5 m/s at every station and hour."""
    index = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    frame = lambda value: pd.DataFrame(value, index=index, columns=STATIONS)
    return {"t": frame(20.0), "p": frame(0.0), "g": frame(5.0)}


def rows_at(utc_hours, branch="nuernberg"):
    """One row per UTC hour, with its cutoff 30 minutes after the hour and the departure an hour later."""
    at = pd.DatetimeIndex(pd.to_datetime(utc_hours, utc=True)) + pd.Timedelta(minutes=30)
    local = at.tz_convert("Europe/Berlin").tz_localize(None)
    branches = [branch] * len(at) if isinstance(branch, str) or branch is None else branch
    return pd.DataFrame({
        "journey_id": [f"j{i}" for i in range(len(at))], "prediction_time": "1h",
        "predicted_at": local, "origin_departure_planned_local": local + pd.Timedelta(hours=1),
        "weather_branch": pd.array(branches, dtype="string")})


def test_parts_are_the_excess_over_the_onsets_averaged_over_the_stations():
    tables = calm()
    hour = pd.Timestamp("2025-01-15 12:00", tz="UTC")
    day = lambda start, hours: pd.date_range(start, periods=hours, freq="h", tz="UTC")
    tables["t"].loc[day("2025-01-15 09:00", 3), FIRST] = 33.0   # 3 h, 3 degrees over
    tables["t"].loc[day("2025-01-15 10:00", 2), SECOND] = 31.0  # 2 h, 1 degree over
    tables["t"].loc[hour, NUERNBERG[3]] = HEAT_C                # exactly at the onset: nothing
    tables["p"].loc[day("2025-01-15 05:00", 4), FIRST] = 10.0   # 40 mm in 24 h: 10 over
    tables["p"].loc[day("2025-01-15 05:00", 3), SECOND] = 10.0  # 30 mm: exactly at the onset
    tables["g"].loc[day("2025-01-15 11:00", 2), FIRST] = 25.0   # 2 h, 3 m/s over
    out = parts(rows_at([hour]), tables).iloc[0]
    assert out.weather_hour_utc == hour
    assert out[HEAT] == pytest.approx((3 * 3 + 2 * 1) / len(NUERNBERG))
    assert out[RAIN] == pytest.approx(10 / len(NUERNBERG))
    assert out[GUST] == pytest.approx(2 * 3 / len(NUERNBERG))


def test_window_is_the_24_hour_labels_ending_with_the_weather_hour():
    hour = pd.Timestamp("2025-01-15 12:00", tz="UTC")
    for offset, counted in ((-24, False), (-23, True), (0, True), (1, False)):
        tables = calm()
        tables["t"].loc[hour + pd.Timedelta(hours=offset), FIRST] = 37.0
        heat = parts(rows_at([hour]), tables)[HEAT].iloc[0]
        assert heat == pytest.approx(7 / len(NUERNBERG) if counted else 0), offset


def test_rain_and_gust_windows_have_the_same_24_hour_labels():
    """Rain is the excess of the 24-hour total, so the window decides whether two showers add up."""
    hour = pd.Timestamp("2025-01-15 12:00", tz="UTC")
    for offset, counted in ((-24, False), (-23, True), (1, False)):
        tables = calm()
        tables["p"].loc[hour, FIRST] = 20.0
        tables["p"].loc[hour + pd.Timedelta(hours=offset), FIRST] = 20.0
        tables["g"].loc[hour + pd.Timedelta(hours=offset), FIRST] = 26.0
        out = parts(rows_at([hour]), tables).iloc[0]
        assert out[RAIN] == pytest.approx(10 / len(NUERNBERG) if counted else 0), offset
        assert out[GUST] == pytest.approx(4 / len(NUERNBERG) if counted else 0), offset


def test_same_weather_gives_the_same_value_on_both_branches():
    tables = calm()
    tables["t"][:] = 35.0
    tables["p"][:] = 2.0
    tables["g"][:] = 24.0
    out = parts(rows_at(["2025-01-16 12:00"] * 2, branch=["nuernberg", "stuttgart"]), tables)
    assert len(ROUTES["nuernberg"]) != len(ROUTES["stuttgart"])
    assert out[PARTS].iloc[0].tolist() == pytest.approx(out[PARTS].iloc[1].tolist())
    assert out[PARTS].iloc[0].tolist() == pytest.approx([24 * 5, 24 * 2 - RAIN_24H_MM, 24 * (24 - GUST_MS)])


def test_missing_stations_are_left_out_of_the_average():
    tables = calm()
    tables["t"][:] = 31.0
    tables["t"][FIRST] = np.nan
    out = parts(rows_at(["2025-01-16 12:00"]), tables)
    assert out[HEAT].iloc[0] == pytest.approx(24.0)
    tables["t"][:] = np.nan
    assert parts(rows_at(["2025-01-16 12:00"]), tables)[HEAT].isna().all()


def test_rows_without_a_branch_get_no_value():
    out = parts(rows_at(["2025-01-16 12:00"] * 2, branch=["stuttgart", None]), calm())
    assert out[PARTS].iloc[0].eq(0).all() and out[PARTS].iloc[1].isna().all()
    with pytest.raises(ValueError, match="unrecognized"):
        parts(rows_at(["2025-01-16 12:00"], branch="berlin"), calm())


def test_weights_and_combination():
    values = pd.DataFrame({HEAT: [0.0, 4.0, 8.0, 0.0, np.nan], RAIN: [0.0, 0.0, 2.0, 1.0, np.nan],
                           GUST: [0.5, 0.0, 0.0, 0.0, np.nan]})
    weights = weights_from(values)
    assert weights == pytest.approx({HEAT: 1.0, RAIN: 6 / 1.5, GUST: 6 / 0.5})
    out = combine(values, weights)
    assert out[EXTREME].iloc[:4].tolist() == pytest.approx([6.0, 4.0, 16.0, 4.0])
    assert np.isnan(out[EXTREME].iloc[4])
    np.testing.assert_allclose(out[HEAT_LOG], np.log1p(values[HEAT]))
    np.testing.assert_allclose(out[EXTREME_LOG], np.log1p(out[EXTREME]))
    with pytest.raises(ValueError, match="never above zero"):
        weights_from(values.assign(**{GUST: 0.0}))


def test_real_observations_match_a_computation_by_hand():
    """Recompute the parts value by value from the DWD tables, at each branch's most extreme hours."""
    tables = hourly_tables()
    hours, branches = [], []
    for branch, stations in ROUTES.items():
        table = branch_parts(tables, stations)
        picked = [table[part].idxmax() for part in PARTS] + list(table.index[[30, 5000, 12345]])
        hours += picked
        branches += [branch] * len(picked)
    out = parts(rows_at(hours, branch=branches), tables)
    assert out[PARTS].max().gt(0).all()
    for row, hour, branch in zip(out.itertuples(), hours, branches):
        stations = ROUTES[branch]
        window = slice(hour - pd.Timedelta(hours=23), hour)
        heat = sum(max(0.0, v - 30) for s in stations for v in tables["t"].loc[window, s].dropna()) / len(stations)
        rain = sum(max(0.0, tables["p"].loc[window, s].sum() - 30) for s in stations) / len(stations)
        gust = sum(max(0.0, v - 22) for s in stations for v in tables["g"].loc[window, s].dropna()) / len(stations)
        assert row.weather_hour_utc == hour
        np.testing.assert_allclose([getattr(row, HEAT), getattr(row, RAIN), getattr(row, GUST)],
                                   [heat, rain, gust], atol=1e-9)


def stormy():
    """Synthetic tables with heat, rain and gusts on 15 January 2025, so that every part has a weight."""
    tables = calm()
    day = pd.date_range("2025-01-15 06:00", periods=6, freq="h", tz="UTC")
    tables["t"].loc[day, FIRST], tables["p"].loc[day, FIRST], tables["g"].loc[day, FIRST] = 34.0, 9.0, 27.0
    return tables


def build_inputs(tmp_path, monkeypatch, split, tables):
    """Synthetic prediction rows and timetable for main(), in a temporary data directory."""
    rows = rows_at(["2025-01-14 12:00", "2025-01-15 12:00", "2025-01-15 18:00", "2025-01-16 12:00"])
    data, inputs = tmp_path / "data", tmp_path / "inputs"
    data.mkdir(), inputs.mkdir()
    keys = rows[["journey_id", "prediction_time", "predicted_at"]]
    rows.drop(columns="weather_branch").assign(fold=[0, 1, 0, 1]).to_parquet(data / f"prediction_rows_{split}.parquet")
    keys.assign(weather_branch=rows.weather_branch).to_parquet(inputs / f"timetable_{split}.parquet")
    monkeypatch.setattr(build_extreme_weather, "DATA", data)
    monkeypatch.setattr(build_extreme_weather, "hourly_tables", lambda: tables)
    return inputs


def registration_with(path):
    return {"development_fingerprints": {WEIGHTS_FINGERPRINT: checksum(path.read_bytes())}}


def no_reads(monkeypatch):
    def read(*args, **kwargs):
        raise AssertionError("a data file was read before the hold-out checks passed")
    monkeypatch.setattr(build_extreme_weather.pd, "read_parquet", read)


def test_cv_build_with_another_inputs_dir_leaves_the_committed_weights_alone(tmp_path, monkeypatch):
    committed = WEIGHTS.read_bytes()
    inputs = build_inputs(tmp_path, monkeypatch, "cv", stormy())
    build_extreme_weather.main(["--inputs-dir", str(inputs)])
    assert WEIGHTS.read_bytes() == committed
    stored = json.loads((inputs / WEIGHTS.name).read_text())
    assert stored["onsets"] == ONSETS and set(stored["weights"]) == set(PARTS)
    audit = json.loads((inputs / "extreme_weather_cv_audit.json").read_text())
    assert audit["weights_sha256"] == checksum((inputs / WEIGHTS.name).read_bytes())
    assert audit["output_sha256"] == checksum((inputs / "extreme_weather_cv.parquet").read_bytes())
    # the audit names what the columns were built from: the row files and the weather tables
    assert audit["inputs_sha256"] == {
        "data/prediction_rows_cv.parquet": checksum((tmp_path / "data" / "prediction_rows_cv.parquet").read_bytes()),
        "advanced/timetable_cv.parquet": checksum((inputs / "timetable_cv.parquet").read_bytes())}
    assert audit["weather_tables_sha256"] == build_extreme_weather.tables_checksum(stormy())
    calm = {name: table * 0 for name, table in stormy().items()}
    assert build_extreme_weather.tables_checksum(calm) != audit["weather_tables_sha256"]
    output = pd.read_parquet(inputs / "extreme_weather_cv.parquet")
    assert output[EXTREME].gt(0).tolist() == [False, True, True, False]


def test_holdout_build_uses_the_registered_weights_and_does_not_change_them(tmp_path, monkeypatch):
    inputs = build_inputs(tmp_path, monkeypatch, "holdout", stormy())
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({"onsets": ONSETS, "weights": {HEAT: 1.0, RAIN: 2.0, GUST: 3.0}}))
    before = weights.read_bytes()
    monkeypatch.setattr(build_extreme_weather, "committed_registration", lambda path: registration_with(weights))
    build_extreme_weather.main(["--inputs-dir", str(inputs), "--split", "holdout", "--weights", str(weights)])
    assert weights.read_bytes() == before
    output = pd.read_parquet(inputs / "extreme_weather_holdout.parquet")
    assert output[EXTREME].gt(0).any()
    np.testing.assert_allclose(output[EXTREME], output[HEAT] + 2 * output[RAIN] + 3 * output[GUST])
    audit = json.loads((inputs / "extreme_weather_holdout_audit.json").read_text())
    assert audit["weights_sha256"] == checksum(before)


def test_holdout_build_uses_the_bytes_it_checked_when_the_file_is_replaced_afterwards(tmp_path, monkeypatch):
    inputs = build_inputs(tmp_path, monkeypatch, "holdout", stormy())
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({"onsets": ONSETS, "weights": {HEAT: 1.0, RAIN: 2.0, GUST: 3.0}}))
    registered = checksum(weights.read_bytes())
    monkeypatch.setattr(build_extreme_weather, "committed_registration", lambda path: registration_with(weights))
    compute = build_extreme_weather.parts

    def replace_then_compute(rows, tables):  # runs after the check, before the weights are applied
        weights.write_text(json.dumps({"onsets": ONSETS, "weights": {HEAT: 1.0, RAIN: 20.0, GUST: 30.0}}))
        return compute(rows, tables)
    monkeypatch.setattr(build_extreme_weather, "parts", replace_then_compute)
    build_extreme_weather.main(["--inputs-dir", str(inputs), "--split", "holdout", "--weights", str(weights)])
    output = pd.read_parquet(inputs / "extreme_weather_holdout.parquet")
    assert output[RAIN].gt(0).any() and checksum(weights.read_bytes()) != registered
    np.testing.assert_allclose(output[EXTREME], output[HEAT] + 2 * output[RAIN] + 3 * output[GUST])
    assert json.loads((inputs / "extreme_weather_holdout_audit.json").read_text())["weights_sha256"] == registered


def test_default_weights_file_follows_the_inputs_directory_however_it_is_written(tmp_path):
    assert default_weights(ADVANCED) == WEIGHTS
    assert default_weights(ADVANCED / "nested" / ".." / ".." / ADVANCED.name) == WEIGHTS
    assert default_weights(tmp_path) == tmp_path / WEIGHTS.name


def test_holdout_build_refuses_before_any_read_when_the_gate_fails(tmp_path, monkeypatch):
    def reject(path):
        raise PermissionError("no committed registration")
    monkeypatch.setattr(build_extreme_weather, "committed_registration", reject)
    no_reads(monkeypatch)
    with pytest.raises(PermissionError, match="no committed registration"):
        build_extreme_weather.main(["--inputs-dir", str(tmp_path), "--split", "holdout"])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stored, registered, message", [
    ({"onsets": ONSETS, "weights": {HEAT: 1.0, RAIN: 2.0, GUST: 3.0}}, "another file", "not the weights file"),
    ({"onsets": ONSETS, "weights": {HEAT: 1.0, RAIN: 2.0, GUST: 3.0}}, None, "not the weights file"),
    ({"onsets": ONSETS | {"heat_c": 32.0}, "weights": {HEAT: 1.0, RAIN: 2.0, GUST: 3.0}}, "same", "other onsets"),
    ({"onsets": ONSETS, "weights": {HEAT: 1.0, RAIN: 2.0}}, "same", "other onsets or parts"),
])
def test_holdout_build_refuses_weights_that_are_not_the_registered_ones(tmp_path, monkeypatch, stored, registered,
                                                                         message):
    """Twice the rain weight, a registration from before Phase 11, other onsets, a missing part."""
    weights, other = tmp_path / "weights.json", tmp_path / "other.json"
    weights.write_text(json.dumps(stored))
    other.write_text(json.dumps(stored | {"weights": {HEAT: 1.0, RAIN: 4.0, GUST: 3.0}}))
    registration = {"development_fingerprints": {}} if registered is None else registration_with(
        weights if registered == "same" else other)
    monkeypatch.setattr(build_extreme_weather, "committed_registration", lambda path: registration)
    no_reads(monkeypatch)
    with pytest.raises(PermissionError, match=message):
        build_extreme_weather.main(["--split", "holdout", "--weights", str(weights)])


def test_registration_stores_the_checksum_of_the_weights_with_the_new_columns(tmp_path, monkeypatch):
    import run_final

    data, inputs, source = tmp_path / "data", tmp_path / "data" / "advanced", tmp_path / "modeling"
    inputs.mkdir(parents=True), source.mkdir()
    for name in ("journeys", "prediction_rows"):
        (data / f"{name}_cv.parquet").write_bytes(b"rows")
    for name in ("timetable", "history", "weather", "extreme_weather"):
        (inputs / f"{name}_cv.parquet").write_bytes(b"inputs")
    monkeypatch.setattr(run_final, "HERE", source)
    monkeypatch.setattr(run_final, "DATA", data)
    spec = lambda columns: {"finalists": [{"features": {"24h": columns}}]}
    without = run_final.evaluation_fingerprints(spec(["hour"]), inputs, splits=("cv",))
    assert WEIGHTS_FINGERPRINT not in without and "advanced/extreme_weather_cv.parquet" not in without
    for column in (HEAT_LOG, EXTREME_LOG):
        development = run_final.evaluation_fingerprints(spec(["hour", column]), inputs, splits=("cv",))
        assert development[WEIGHTS_FINGERPRINT] == checksum(WEIGHTS.read_bytes())
        assert "advanced/extreme_weather_cv.parquet" in development
    # A model of a Phase 11 feature set whose selection step dropped the column: the checksum is stored all the same.
    for flag in ("heat", "extreme_weather"):
        dropped = {"finalists": [{"features": {"24h": ["hour"]}, flag: True}]}
        development = run_final.evaluation_fingerprints(dropped, inputs, splits=("cv",))
        assert development[WEIGHTS_FINGERPRINT] == checksum(WEIGHTS.read_bytes())
        assert "advanced/extreme_weather_cv.parquet" in development
