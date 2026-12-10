"""Impact of every feature (modelling plan step 11.8): the variants, the runs and the tables."""
import json

import numpy as np
import pandas as pd
import pytest

import feature_impact
from advanced_data import ADVANCED
from audit_cv_results import horizons, metadata_problems
from data import PREDICTION_TIMES
from experiment_models import configuration_source
from experiment_specs import ALL_WEATHER, PHASE11_ARMS, Run, impact_runs
from extreme_weather_columns import EXTREME_LOG, HEAT_LOG
from features import TIMETABLE, feature_groups
from forecast_columns import FORECAST
from representations import WEATHER
from tuning import SCORE

needs_inputs = pytest.mark.skipif(not (ADVANCED / "extreme_weather_cv.parquet").is_file()
                                  or not (ADVANCED / "history_cv.parquet").is_file(),
                                  reason="the advanced CV inputs are not built here")
LATE = ("1h", "20min", "0min")
TIMETABLE_COLUMNS = [*TIMETABLE[0], *TIMETABLE[1]]


def columns_of(variant, prediction_time):
    numeric, categorical = feature_impact.variant_columns(variant, prediction_time)
    return numeric + categorical


# ---- which variants and runs exist

def test_the_full_set_has_the_column_count_of_the_plan():
    assert feature_impact.ALL_WEATHER == ALL_WEATHER
    for prediction_time in PREDICTION_TIMES:
        columns = columns_of("full", prediction_time)
        assert len(columns) == len(set(columns)) == (51 if prediction_time in LATE else 48)
        assert {*WEATHER, *FORECAST, HEAT_LOG, EXTREME_LOG} <= set(columns)


def test_variants_add_and_drop_every_column_once():
    variants = feature_impact.variants()
    assert len(variants) == len(set(variants)) == 109
    full = columns_of("full", "1h")
    assert [v for v in variants if v.startswith("drop_") and not v.startswith("drop_group_")] == [
        f"drop_{column}" for column in full]
    assert [v for v in variants if v.startswith("add_")] == [
        f"add_{column}" for column in full if column not in TIMETABLE_COLUMNS]
    assert [v for v in variants if v.startswith("drop_group_")] == [
        "drop_group_temperature", "drop_group_precipitation", "drop_group_wind", "drop_group_snow",
        "drop_group_forecast_temperature", "drop_group_forecast_precipitation", "drop_group_forecast_wind",
        "drop_group_heat_extreme_weather"]


def test_step_has_436_runs_with_all_weather_for_four_models():
    runs = list(impact_runs())
    assert len(runs) == len({run.name for run in runs}) == 4 * 109
    assert {run.model for run in runs} == {"linear_regression", "logistic_regression", "lightgbm",
                                          "lightgbm_classifier"}
    assert {run.arm for run in runs} == {PHASE11_ARMS[-1]} and {run.step for run in runs} == {"11.8"}
    assert not any(run.nested for run in runs)
    # LightGBM takes the flat search of the observed-weather models, like every fixed-configuration run with weather
    assert all(run.flat_weather for run in runs)


@pytest.mark.parametrize("prediction_time", PREDICTION_TIMES)
def test_a_variant_changes_exactly_its_columns(prediction_time):
    full = columns_of("full", prediction_time)
    assert columns_of("timetable", prediction_time) == TIMETABLE_COLUMNS
    for column in full:
        assert columns_of(f"drop_{column}", prediction_time) == [c for c in full if c != column]
        if column not in TIMETABLE_COLUMNS:
            added = columns_of(f"add_{column}", prediction_time)
            assert sorted(added) == sorted([*TIMETABLE_COLUMNS, column]) and len(added) == 4
    groups = feature_groups(prediction_time, **ALL_WEATHER)
    wind = groups["wind"][0]
    assert len(wind) > 1 and columns_of("drop_group_wind", prediction_time) == [c for c in full if c not in wind]
    assert columns_of("drop_group_heat_extreme_weather", prediction_time) == [
        c for c in full if c not in (HEAT_LOG, EXTREME_LOG)]


def test_columns_of_the_current_delay_exist_from_one_hour_on_only():
    late_only = [v for v in feature_impact.variants() if feature_impact.variant_columns(v, "24h") is None]
    delay = feature_groups("1h")["delay"][0]
    assert sorted(late_only) == sorted([f"{side}_{column}" for side in ("add", "drop") for column in delay])
    assert "current_delay" in delay
    for variant in late_only:
        assert feature_impact.variant_columns(variant, "6h") is None
        assert all(feature_impact.variant_columns(variant, pt) is not None for pt in LATE)
        assert horizons(Run("11.8", "lightgbm", variant=variant, **ALL_WEATHER)) == list(LATE)
    assert horizons(Run("11.8", "lightgbm", variant="drop_hour", **ALL_WEATHER)) == list(PREDICTION_TIMES)


def test_unknown_variants_are_refused():
    with pytest.raises(ValueError, match="unknown variant"):
        feature_impact.variant_columns("planned_travel_min", "1h")
    with pytest.raises(ValueError, match="in the timetable-only set already"):
        feature_impact.variant_columns("add_train_type", "1h")
    with pytest.raises(KeyError):
        feature_impact.variant_columns("drop_group_heat", "1h")  # a group of one column is dropped as its column


def test_permutation_shuffles_every_column_and_every_joint_group():
    for prediction_time in ("24h", "1h"):
        units = feature_impact.permutation_units(prediction_time)
        full = columns_of("full", prediction_time)
        single = [unit for unit in units if not unit.startswith("group:")]
        assert sorted(single) == sorted(full)
        assert all(len(units[unit][0]) + len(units[unit][1]) == 1 for unit in single)
        assert units["hour"] == ((), ("hour",)) and units[HEAT_LOG] == ((HEAT_LOG,), ())
        assert [unit for unit in units if unit.startswith("group:")] == [
            f"group:{name}" for name in feature_impact.joint_groups(prediction_time)]
        assert units["group:heat_extreme_weather"] == ((HEAT_LOG, EXTREME_LOG), ())


# ---- SHAP shape

def test_shap_shape_bins_the_column_and_averages_its_shap_values():
    X = pd.DataFrame({HEAT_LOG: [0.0, 0.0, 0.5, 1.0, 1.5, 3.5, np.nan], EXTREME_LOG: [0.0] * 7})
    values = np.zeros((7, 2, 2))
    values[:, 0, 0] = [1, 3, 10, 20, 5, 7, 9]     # class a, heat column
    values[:, 1, 0] = -values[:, 0, 0]
    table = feature_impact.shap_shape(values, [HEAT_LOG, EXTREME_LOG], X, ["a", "b"])
    heat = table[table["feature"].eq(HEAT_LOG) & table["class"].eq("a")].set_index("bin")
    assert heat["rows"].to_dict() == {"0": 2, "(0, 1]": 2, "(1, 2]": 1, "above 3": 1, "missing": 1}
    assert heat["mean_shap"].to_dict() == {"0": 2.0, "(0, 1]": 15.0, "(1, 2]": 5.0, "above 3": 7.0, "missing": 9.0}
    assert heat.loc["(0, 1]", "mean_value"] == 0.75 and np.isnan(heat.loc["missing", "mean_value"])
    other = table[table["feature"].eq(HEAT_LOG) & table["class"].eq("b")].set_index("bin")
    assert other.loc["0", "mean_shap"] == -2.0
    assert table[table["feature"].eq(EXTREME_LOG)]["bin"].unique().tolist() == ["0"]


# ---- the runs

def saved(run, folder, monkeypatch, prediction_times=PREDICTION_TIMES):
    """The run folder that run_advanced.py writes, with the fits replaced by one made-up score."""
    import run_advanced

    def scores(prediction_time, task):
        return (pd.DataFrame({"prediction_time": [prediction_time], "fold": [1], SCORE[task]: [1.0]}),
                pd.DataFrame({"prediction_time": [prediction_time]}))

    def importance(rows, prediction_time, task, make_model, numeric, categorical):
        table = pd.DataFrame({"prediction_time": [prediction_time], "fold": [1]})
        return *scores(prediction_time, task), table, table, table

    monkeypatch.setattr(run_advanced, "git_commit", lambda: "test-revision")
    monkeypatch.setattr(run_advanced, "load_advanced_rows", lambda *args, **kwargs: "rows")
    monkeypatch.setattr(run_advanced, "cross_validate",
                        lambda rows, prediction_time, task, *args: scores(prediction_time, task))
    monkeypatch.setattr(run_advanced, "column_importance", importance)
    return run_advanced.evaluate_run(run, inputs_dir=folder, results_dir=folder, prediction_times=prediction_times)


@pytest.mark.parametrize("model, variant", [
    ("linear_regression", "full"), ("logistic_regression", "add_hour"), ("lightgbm", "drop_current_delay"),
    ("lightgbm_classifier", "timetable"), ("lightgbm", "drop_group_heat_extreme_weather"),
    ("lightgbm_classifier", "full")])
def test_the_runner_saves_a_configuration_that_the_audit_accepts(monkeypatch, tmp_path, model, variant):
    run = Run("11.8", model, variant=variant, **ALL_WEATHER)
    assert run.name in {planned.name for planned in impact_runs()}
    out = saved(run, tmp_path, monkeypatch)
    config = json.loads((out / "config.json").read_text())
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == []
    assert config["evaluation"] == "exploratory" and config["step"] == "11.8"
    assert list(config["features"]) == horizons(run)
    for prediction_time, features in config["features"].items():
        assert features["numeric"] + features["categorical"] == columns_of(variant, prediction_time)
    expected = configuration_source(model, True) if model.startswith("lightgbm") else None
    assert config.get("configuration_source") == expected
    # the full run saves the permutation importance and the SHAP tables, the refits do not
    assert (out / "permutation.csv").is_file() == (variant == "full")
    assert (out / "shap_shape.csv").is_file() == (variant == "full")
    other = Run("11.8", model, variant="drop_hour", **ALL_WEATHER)
    assert "variant" in " ".join(metadata_problems(other, config, phase11=True, results_dir=tmp_path))


def test_cli_lists_the_runs_of_the_step(monkeypatch):
    import run_advanced
    started = []
    monkeypatch.setattr(run_advanced, "evaluate_run", lambda run, **kwargs: started.append(run.name))
    monkeypatch.setattr(run_advanced, "compare_to_base", lambda *args, **kwargs: None)
    monkeypatch.setattr("sys.argv", ["run_advanced.py", "11.8", "--model", "lightgbm", "--variant", "full",
                                     "drop_hour", "add_hour"])
    run_advanced.main()
    assert started == [f"advanced_11_8_lightgbm_{PHASE11_ARMS[-1]}_{variant}"
                       for variant in ("full", "add_hour", "drop_hour")]
    for option in (["--phase11"], ["--weather-arm", "heat"]):
        monkeypatch.setattr("sys.argv", ["run_advanced.py", "11.8", *option])
        with pytest.raises(SystemExit):
            run_advanced.main()


def test_a_refit_is_compared_with_the_full_or_the_timetable_only_run(monkeypatch, tmp_path):
    import run_advanced
    compared = []

    def compare_runs(reference, out, task, subset_times):
        compared.append(reference.parent.name.rsplit(PHASE11_ARMS[-1] + "_")[-1])
        return pd.DataFrame({"prediction_time": ["1h"], "mean": [0.0]})

    monkeypatch.setattr(run_advanced, "compare_runs", compare_runs)
    for variant in ("full", "timetable", "add_hour", "drop_hour", "drop_group_wind"):
        run = Run("11.8", "lightgbm", variant=variant, **ALL_WEATHER)
        out = tmp_path / run.name / "20261202-000000"
        out.mkdir(parents=True)
        (out / "config.json").write_text(json.dumps({"evaluation": "exploratory"}))
        (out / "oof_predictions.parquet").touch()
    for variant in ("full", "timetable", "add_hour", "drop_hour", "drop_group_wind"):
        run = Run("11.8", "lightgbm", variant=variant, **ALL_WEATHER)
        run_advanced.compare_to_base(run, tmp_path / run.name / "20261202-000000", tmp_path, require_reference=True)
    assert compared == ["timetable", "full", "full"]
    table = pd.read_csv(tmp_path / Run("11.8", "lightgbm", variant="add_hour", **ALL_WEATHER).name
                        / "20261202-000000" / "paired_vs_base.csv")
    assert table["evaluation"].tolist() == ["exploratory"]


def test_audit_selects_the_runs_of_the_step(monkeypatch, capsys):
    import audit_cv_results
    audited = []
    monkeypatch.setattr(audit_cv_results, "audit", lambda run, commit, results_dir, flagged, phase11: (
        audited.append((run.name, phase11)) or (None, [])))
    monkeypatch.setattr("sys.argv", ["audit_cv_results.py", "--impact", "--commit", "abc"])
    assert audit_cv_results.main() == 0
    assert [name for name, _ in audited] == [run.name for run in impact_runs()]
    assert all(checked for _, checked in audited)  # with the check of the saved configuration
    assert "436 of 436 runs passed" in capsys.readouterr().out


# ---- the tables

def write_results(results_dir, model, differences, permutation):
    """Saved runs of one model: `differences` {variant: fold differences at 1 h}, zero elsewhere."""
    for variant in feature_impact.variants():
        out = results_dir / Run("11.8", model, variant=variant, **ALL_WEATHER).name / "20261202-000000"
        out.mkdir(parents=True)
        (out / "config.json").write_text(json.dumps({"git_commit": "abcdef0123"}))
        if variant in ("full", "timetable"):
            continue
        base = Run("11.8", model, variant="timetable" if variant.startswith("add_") else "full", **ALL_WEATHER)
        rows = []
        for prediction_time in PREDICTION_TIMES:
            if feature_impact.variant_columns(variant, prediction_time) is None:
                continue
            folds = differences.get(variant, [0.0] * 5) if prediction_time == "1h" else [0.0] * 5
            rows.append({"reference": f"{base.name}/20261202-000000", "prediction_time": prediction_time,
                         **{f"fold_{i + 1}": value for i, value in enumerate(folds)},
                         "mean": float(np.mean(folds)), "folds_improved": int(sum(value < 0 for value in folds))})
        pd.DataFrame(rows).to_csv(out / "paired_vs_base.csv", index=False)
    full = results_dir / Run("11.8", model, variant="full", **ALL_WEATHER).name / "20261202-000000"
    rows = [{"prediction_time": prediction_time, "fold": fold, "repeat": repeat, "unit": unit,
             "score_increase": permutation.get(unit, 0.0) if prediction_time == "1h" else 0.0}
            for prediction_time in PREDICTION_TIMES for unit in feature_impact.permutation_units(prediction_time)
            for fold in range(1, 6) for repeat in range(5)]
    pd.DataFrame(rows).to_csv(full / "permutation.csv", index=False)
    return full


def test_impact_table_reads_gains_in_favor_of_the_column(monkeypatch, tmp_path):
    monkeypatch.setattr(feature_impact, "MODELS", ("lightgbm",))
    differences = {
        "drop_current_delay": [0.5, 0.5, 0.5, 0.5, 0.0],       # worse without the column: the column helps
        "add_current_delay": [-0.6, -0.6, -0.6, -0.6, 0.1],    # better with the column added: it helps
        "drop_hour": [-0.2] * 5,                               # better without the column: it hurts
        "add_hour": [0.05] * 5,
        "drop_group_heat_extreme_weather": [0.1, 0.1, 0.1, 0.1, 0.1],
    }
    full = write_results(tmp_path, "lightgbm", differences, {"current_delay": 2.0, "group:wind": 0.25})
    shap = pd.DataFrame([{"prediction_time": prediction_time, "fold": fold, "feature": unit,
                          "mean_abs_shap": 3.0 + (fold > 3) * 2.5 if unit == "current_delay" else 0.0}
                         for prediction_time in PREDICTION_TIMES for fold in range(1, 6)
                         for unit in feature_impact.permutation_units(prediction_time)
                         if not unit.startswith("group:")])
    shap.to_csv(full / "shap.csv", index=False)
    table = feature_impact.impact_table(tmp_path)
    assert set(table["model"]) == {"lightgbm"} and set(table["task"]) == {"delay"}
    assert len(table) == 2 * (48 + 8) + 3 * (51 + 8)
    at_1h = table[table["prediction_time"].eq("1h")].set_index("feature_or_group")
    assert set(table["metric"]) == {"rmse"}
    delay = at_1h.loc["current_delay"]
    assert (delay["kind"], delay["group"]) == ("column", "delay")
    # in every measure, positive says that the model is better with the column
    assert delay["drop_gain"] == pytest.approx(0.4) and delay["drop_folds_better_with"] == 4
    assert delay["drop_reaches_minimum_gain"] and delay["add_reaches_minimum_gain"]
    assert delay["add_gain"] == pytest.approx(0.46) and delay["add_folds_better_with"] == 4
    assert delay["permutation_importance"] == 2.0 and delay["mean_abs_shap"] == 4.0
    hour = at_1h.loc["hour"]
    assert hour["drop_gain"] == pytest.approx(-0.2) and hour["drop_folds_better_with"] == 0
    assert hour["add_gain"] == pytest.approx(-0.05)
    assert not hour["drop_reaches_minimum_gain"] and not hour["add_reaches_minimum_gain"]
    assert hour["add_folds_better_with"] == 0
    joint = at_1h.loc["heat_extreme_weather"]
    assert joint["kind"] == "group" and joint["drop_reaches_minimum_gain"] and pd.isna(joint["add_gain"])
    assert pd.isna(joint["mean_abs_shap"])  # SHAP values are saved by column
    assert at_1h.loc["wind", "permutation_importance"] == 0.25 and at_1h.loc["wind", "kind"] == "group"
    assert pd.isna(at_1h.loc["train_type", "add_gain"])  # a timetable column is in the timetable-only set already
    assert "current_delay" not in table[table["prediction_time"].eq("24h")]["feature_or_group"].tolist()
    # the README part: the refits that reach the minimum gain are counted and named
    text = feature_impact.counts(table)
    assert ("- Delay, LightGBM, a column dropped from the full set: the column reaches the minimum gain in 1 of "
            "249 refits: `current_delay` (1h).") in text
    assert ("- Delay, LightGBM, a column added to the timetable-only set: the column reaches the minimum gain in "
            "1 of 234 refits") in text
    assert "`current_delay` (1h)" in text and "`hour`" not in text
    rendered = feature_impact.wide(feature_impact.ordered(table), "drop_gain", "rmse",
                                   mark="drop_reaches_minimum_gain")
    assert "| `current_delay` | delay | — | — | **+0.400** | +0.000 | +0.000 |" in rendered
    assert "| heat and extreme weather together |  | +0.000 | +0.000 | **+0.100** | +0.000 | +0.000 |" in rendered
    assert "| all forecast wind columns |  |" in rendered
    assert rendered.index("`current_delay`") < rendered.index("all observed temperature columns")


def test_impact_table_refuses_results_that_do_not_belong_together(monkeypatch, tmp_path):
    monkeypatch.setattr(feature_impact, "MODELS", ("lightgbm",))
    full = write_results(tmp_path, "lightgbm", {}, {})
    # a LightGBM run without SHAP values, or with a column or a fold missing, gives no blank cells
    with pytest.raises(FileNotFoundError):
        feature_impact.impact_table(tmp_path)
    columns = [(prediction_time, fold, unit) for prediction_time in PREDICTION_TIMES for fold in range(1, 6)
               for unit in feature_impact.permutation_units(prediction_time) if not unit.startswith("group:")]
    shap = pd.DataFrame(columns, columns=["prediction_time", "fold", "feature"]).assign(mean_abs_shap=1.0)
    shap.iloc[1:].to_csv(full / "shap.csv", index=False)
    with pytest.raises(ValueError, match="shap.csv does not hold 5 folds for every column"):
        feature_impact.impact_table(tmp_path)
    shap.to_csv(full / "shap.csv", index=False)
    feature_impact.impact_table(tmp_path)
    # the permutation table needs five repeats in five folds for every column and group
    permutation = pd.read_csv(full / "permutation.csv")
    permutation[permutation["repeat"].lt(4)].to_csv(full / "permutation.csv", index=False)
    with pytest.raises(ValueError, match="permutation.csv does not hold 5 repeats in 5 folds"):
        feature_impact.impact_table(tmp_path)
    # the right number of rows is not enough: one key 25 times, or a value that is no number, is refused
    copies = permutation.copy()
    first = copies[["prediction_time", "unit"]].eq(copies.loc[0, ["prediction_time", "unit"]]).all(axis=1)
    copies.loc[first, ["fold", "repeat"]] = [1, 0]
    copies.to_csv(full / "permutation.csv", index=False)
    with pytest.raises(ValueError, match="permutation.csv does not hold 5 repeats in 5 folds"):
        feature_impact.impact_table(tmp_path)
    permutation.to_csv(full / "permutation.csv", index=False)
    shap.assign(mean_abs_shap=shap["mean_abs_shap"].where(shap.index != 7)).to_csv(full / "shap.csv", index=False)
    with pytest.raises(ValueError, match="shap.csv does not hold 5 folds for every column"):
        feature_impact.impact_table(tmp_path)
    shap.assign(fold=shap["fold"].where(shap["feature"].ne("hour"), 1)).to_csv(full / "shap.csv", index=False)
    with pytest.raises(ValueError, match="shap.csv does not hold 5 folds for every column"):
        feature_impact.impact_table(tmp_path)
    shap.to_csv(full / "shap.csv", index=False)
    # the full run made again: the saved comparisons of the dropped columns still name the earlier full run
    again = full.with_name("20261203-000000")
    again.mkdir()
    for name in ("config.json", "permutation.csv", "shap.csv"):
        (again / name).write_bytes((full / name).read_bytes())
    with pytest.raises(ValueError, match="was compared with .*20261202-000000.*, not with .*20261203-000000"):
        feature_impact.impact_table(tmp_path)


@needs_inputs
def test_importance_of_the_full_set_gives_the_scores_of_an_ordinary_run(tmp_path):
    """One prediction time of the real full run for linear regression: same fold scores as a plain CV fit,
    one permutation row per unit, fold and repeat, and no SHAP table for a model that is not LightGBM."""
    import run_advanced
    from advanced_data import load_advanced_rows
    from cv import cross_validate
    from experiment_models import MODELS
    run = Run("11.8", "linear_regression", variant="full", **ALL_WEATHER)
    out = run_advanced.evaluate_run(run, inputs_dir=ADVANCED, results_dir=tmp_path, prediction_times=("24h",))
    numeric, categorical = feature_impact.variant_columns("full", "24h")
    rows = load_advanced_rows("24h", inputs_dir=ADVANCED, extra_inputs=tuple(numeric + categorical), **ALL_WEATHER)
    plain, _ = cross_validate(rows, "24h", "delay", MODELS["linear_regression"][1], numeric, categorical)
    again = pd.read_csv(out / "fold_metrics.csv")
    np.testing.assert_allclose(again["rmse"], plain["rmse"], rtol=0, atol=1e-9)
    assert again["validation_rows"].tolist() == plain["validation_rows"].tolist()
    permutation = pd.read_csv(out / "permutation.csv")
    assert len(permutation) == (48 + 8) * 5 * 5
    assert permutation.groupby("unit")["score_increase"].mean()["planned_travel_min"] > 0
    assert not (out / "shap.csv").exists() and not (out / "shap_shape.csv").exists()
