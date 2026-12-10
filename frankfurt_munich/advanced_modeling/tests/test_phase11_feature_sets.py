"""The feature sets and runs of Phase 11 (heat and extreme weather; modelling plan 11.2 and 11.3, decision D21)."""
import json
from collections import Counter
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
import pytest

from advanced_data import ADVANCED, ADVANCED_RESULTS, load_advanced_rows
from audit_cv_results import STEPS, active_arms
from data import PREDICTION_TIMES, ROW_KEY, load_rows
from experiment_models import (LIGHTGBM, LINEAR, MODELS, RANDOM_FOREST, SVR, TABM, TABM_DEFAULT, XGBOOST,
                               configuration_source, flat_choices, tabm_candidates)
from experiment_specs import (ALL_WEATHER, ARMS, DECOMPOSED, FORECAST_ARMS, NEW_ARMS, PHASE11_ARMS, PHASE11_STEPS,
                              SOURCES, Run, latest_run, nested_feature_variants, phase11_runs, registered_runs,
                              weather_group_variants)
from extreme_weather_columns import EXTREME_LOG, GUST, HEAT, HEAT_LOG, RAIN
from features import CURRENT_DELAY_TIMES, feature_columns, feature_groups
from forecast_columns import FORECAST
from representations import WEATHER
from tuning import SCORE

NEW_COLUMNS = {"heat": [HEAT_LOG], "extreme_weather": [EXTREME_LOG],
               "forecast_heat": [*FORECAST, HEAT_LOG], "forecast_extreme_weather": [*FORECAST, EXTREME_LOG]}
# The inputs of the advanced models are built locally and are not in the repository.
needs_inputs = pytest.mark.skipif(not (ADVANCED / "extreme_weather_cv.parquet").is_file()
                                  or not (ADVANCED / "history_cv.parquet").is_file(),
                                  reason="the advanced CV inputs are not built here")


def all_phase11_runs():
    return [run for step in PHASE11_STEPS for run in phase11_runs(step)]


# ---- which runs exist

def test_phase11_lists_164_runs_by_stage():
    runs = all_phase11_runs()
    assert len(runs) == 164 and len({run.name for run in runs}) == 164
    stages = Counter("screen" if run.step == "0.7" else "nested" if run.step == "0.8" else
                     "neural" if run.step.startswith("7.") else "built" for run in runs)
    assert stages == {"screen": 24, "nested": 56, "neural": 32, "built": 52}  # steps 11.4 to 11.7
    built = Counter(run.step for run in runs if run.step[0] in "45")
    assert built == {"4.1": 4, "4.3": 4, "4.4": 4, "4.5": 4, "5.1": 20, "5.3": 8, "5.4": 8}


def test_every_design_gets_the_four_new_feature_sets():
    new = [Run("", "", **arm).arm for arm in NEW_ARMS]
    assert new == list(PHASE11_ARMS[:4]) == ["heat", "extreme_weather", "forecast_heat", "forecast_extreme_weather"]
    designs = {}
    for run in all_phase11_runs():
        designs.setdefault((run.step, run.model, run.variant), set()).add(run.arm)
    assert len(designs) == 36  # 164 runs less the 4 with all weather, the 8 of XGBoost and the 8 of TabM, by four
    for key, arms in designs.items():
        if key[0] == "0.8" and key[1] in XGBOOST:  # also the forecast runs that step 10.9 left out
            assert arms - {"forecast", "weather_forecast", PHASE11_ARMS[-1]} == set(new), key
        else:
            assert set(new) <= arms, key


def test_nested_runs_of_phase11():
    runs = list(phase11_runs("0.8"))
    plain = [run for run in runs if not run.variant and not (run.model in XGBOOST and not run.heat
                                                             and not run.extreme_weather)]
    assert Counter(run.model for run in plain) == dict.fromkeys((*LIGHTGBM, *XGBOOST, *RANDOM_FOREST, *SVR), 4)
    chosen = [run for run in runs if run.variant == "auto_groups" and (run.heat or run.extreme_weather)]
    assert Counter(run.model for run in chosen) == dict.fromkeys((*LIGHTGBM, *XGBOOST), 5)
    assert sum(run.arm == PHASE11_ARMS[-1] for run in chosen) == 4  # all weather, decision D23
    added = [run for run in runs if not run.heat and not run.extreme_weather]
    assert {run.name for run in added} == {
        f"advanced_0_8_{model}{arm}{variant}" for model in XGBOOST for arm in ("_forecast", "_weather_forecast")
        for variant in ("", "_auto_groups")}
    assert all(run.nested and run.n_configs == 20 and run.step == "0.8" for run in runs)
    assert not any(run.variant == "auto_groups" for run in runs if run.model in (*RANDOM_FOREST, *SVR))


def test_fixed_configuration_and_ensemble_runs_of_phase11():
    assert Counter(run.model for run in phase11_runs("0.7")) == dict.fromkeys((*LINEAR, *LIGHTGBM, *XGBOOST), 4)
    assert not any(run.diagnostic or run.variant or run.nested for run in phase11_runs("0.7"))
    averages = Counter(run.variant for run in phase11_runs("5.1"))
    assert averages == {"mean": 8, "plus_linear": 8, "geometric": 4}  # none with CatBoost or the neural networks
    assert {run.variant for run in phase11_runs("5.3")} == {"greedy"}
    assert {run.variant for run in phase11_runs("5.4")} == {"stack"}
    with pytest.raises(ValueError, match="no Phase 11 runs"):
        list(phase11_runs("6.1"))


def test_earlier_runs_are_untouched_and_only_tabm_shares_names_with_them():
    earlier = {run.name for run in active_arms(STEPS)}
    assert len(earlier) == 730
    shared = {run.name for run in all_phase11_runs()} & earlier
    # TabM is run again under its earlier names, with the search (group decision, 30 November 2026)
    assert shared == {f"advanced_7_4_{model}{arm}" for model in TABM
                      for arm in ("", "_weather", "_forecast", "_weather_forecast")}
    assert not any(run.heat or run.extreme_weather for run in active_arms(STEPS))


# ---- names, switches and configurations

def test_arm_names_and_switches():
    assert SOURCES == ("weather", "forecast", "heat", "extreme_weather")
    heat = Run("0.7", "lightgbm", heat=True)
    both = Run("0.8", "lightgbm_classifier", forecast=True, extreme_weather=True, variant="auto_groups", nested=True)
    everything = Run("0.8", "xgboost", variant="auto_groups", nested=True, **ALL_WEATHER)
    assert (heat.arm, heat.name) == ("heat", "advanced_0_7_lightgbm_heat")
    assert both.name == "advanced_0_8_lightgbm_classifier_forecast_extreme_weather_auto_groups"
    assert everything.arm == PHASE11_ARMS[-1] == "weather_forecast_heat_extreme_weather"
    assert heat.arm_flags == {"weather": False, "forecast": False, "heat": True, "extreme_weather": False}
    assert not set(PHASE11_ARMS) & set(ARMS)
    assert Run("0.7", "lightgbm").name == "advanced_0_7_lightgbm" and Run("0.7", "lightgbm").arm == "railway"


@pytest.mark.parametrize("arm, flat_weather", [
    ({"heat": True}, False), ({"extreme_weather": True}, False),
    ({"forecast": True, "heat": True}, True), ({"forecast": True, "extreme_weather": True}, True)])
def test_flat_configuration_and_weather_groups_are_separate_questions(arm, flat_weather):
    run = Run("0.7", "lightgbm", **arm)
    # heat or extreme weather alone: the railway-only configuration; with forecasts: that of the forecast run (D21)
    assert run.flat_weather is flat_weather
    assert run.weather_groups
    assert not Run("0.7", "lightgbm").weather_groups and Run("0.7", "lightgbm", True).weather_groups


@pytest.mark.parametrize("arm", NEW_ARMS)
def test_runner_uses_the_registered_flat_configuration_and_loads_the_new_columns(monkeypatch, tmp_path, arm):
    import run_advanced
    calls = {}

    def load(prediction_time, **kwargs):
        calls["load"] = kwargs
        return "rows"

    def cross_validate(rows, prediction_time, task, make_model, numeric, categorical):
        calls["model"], calls["numeric"] = make_model, numeric
        raise StopIteration

    monkeypatch.setattr(run_advanced, "git_commit", lambda: "test-revision")
    monkeypatch.setattr(run_advanced, "load_advanced_rows", load)
    monkeypatch.setattr(run_advanced, "cross_validate", cross_validate)
    run = Run("0.7", "lightgbm", **arm)
    with pytest.raises(StopIteration):
        run_advanced.evaluate_run(run, inputs_dir=tmp_path, results_dir=tmp_path, prediction_times=("1h",))
    assert {source: calls["load"][source] for source in SOURCES} == run.arm_flags
    assert calls["numeric"] == feature_columns("1h")[0] + NEW_COLUMNS[run.arm]
    assert calls["model"].keywords == flat_choices("lightgbm", bool(arm.get("forecast")))["1h"]["params"]


# ---- feature lists and the loader

@pytest.mark.parametrize("prediction_time", PREDICTION_TIMES)
@pytest.mark.parametrize("feature_set", ["base", "all_groups", "recent_reliability"])
def test_new_feature_sets_add_exactly_their_columns(prediction_time, feature_set):
    base_numeric, base_categorical = feature_columns(prediction_time, feature_set=feature_set)
    for arm in NEW_ARMS:
        numeric, categorical = feature_columns(prediction_time, feature_set=feature_set, **arm)
        added = NEW_COLUMNS[Run("", "", **arm).arm]
        assert categorical == base_categorical
        assert [c for c in numeric if c not in added] == base_numeric
        assert sorted(set(numeric) - set(base_numeric)) == sorted(added) and len(numeric) == len(set(numeric))


@pytest.mark.parametrize("prediction_time", PREDICTION_TIMES)
def test_all_weather_has_ten_weather_groups_and_the_column_count_of_the_plan(prediction_time):
    railway = feature_groups(prediction_time)
    groups = feature_groups(prediction_time, **ALL_WEATHER)
    weather = [group for group in groups if group not in railway]
    assert len(weather) == 10 and weather[-2:] == ["heat", "extreme_weather"]
    assert groups["heat"] == ((HEAT_LOG,), ()) and groups["extreme_weather"] == ((EXTREME_LOG,), ())
    columns = [c for numeric, categorical in groups.values() for c in (*numeric, *categorical)]
    assert len(columns) == len(set(columns))
    numeric, categorical = feature_columns(prediction_time, feature_set="all_groups", **ALL_WEATHER)
    assert sorted(numeric + categorical) == sorted(columns)
    # the impact of every feature (step 11.8): 48 columns at 24 h and 6 h, 51 from 1 h on
    assert len(columns) == (51 if prediction_time in CURRENT_DELAY_TIMES else 48)
    assert len(set(columns) & {*WEATHER, *FORECAST, HEAT_LOG, EXTREME_LOG}) == 14 + 9 + 2


def test_loader_merges_each_new_column_only_when_asked(tmp_path):
    frame = load_rows("24h")
    frame[ROW_KEY].assign(scheduled_train_type="IC", scheduled_starts_at_origin=False).to_parquet(
        tmp_path / "timetable_cv.parquet")
    frame[ROW_KEY].assign(**{HEAT_LOG: 1.5, EXTREME_LOG: 2.5, HEAT: 9.0}).iloc[::-1].to_parquet(
        tmp_path / "extreme_weather_cv.parquet")
    railway = load_advanced_rows("24h", inputs_dir=tmp_path)
    assert not {HEAT_LOG, EXTREME_LOG, HEAT} & set(railway.columns)
    heat = load_advanced_rows("24h", heat=True, inputs_dir=tmp_path)
    assert heat[HEAT_LOG].eq(1.5).all() and not {EXTREME_LOG, HEAT} & set(heat.columns)
    extreme = load_advanced_rows("24h", extreme_weather=True, inputs_dir=tmp_path)
    assert extreme[EXTREME_LOG].eq(2.5).all() and HEAT_LOG not in extreme
    for loaded in (heat, extreme):  # the same rows in the same order
        pd.testing.assert_frame_equal(loaded[railway.columns], railway)


@needs_inputs
@pytest.mark.parametrize("prediction_time", PREDICTION_TIMES)
def test_new_feature_sets_have_the_rows_and_folds_of_the_earlier_ones(prediction_time):
    values = pd.read_parquet(ADVANCED / "extreme_weather_cv.parquet").set_index(ROW_KEY)
    for arm in (*NEW_ARMS, ALL_WEATHER):
        earlier = {source: used for source, used in arm.items() if source in ("weather", "forecast")}
        base = load_advanced_rows(prediction_time, **earlier)
        rows = load_advanced_rows(prediction_time, **arm)
        added = [column for column, source in ((HEAT_LOG, "heat"), (EXTREME_LOG, "extreme_weather")) if arm.get(source)]
        assert list(rows.columns) == [*base.columns, *added]
        pd.testing.assert_frame_equal(rows[base.columns], base)  # rows, order, folds and every other input
        expected = values.loc[pd.MultiIndex.from_frame(rows[ROW_KEY]), added].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[added], expected)
        assert rows[added].notna().mean().min() > 0.99  # missing only without a weather branch


# ---- the weather selection step of the automatically chosen groups

@pytest.mark.parametrize("arm, groups", [
    ({"heat": True}, ["heat"]),
    ({"extreme_weather": True}, ["extreme_weather"]),
    ({"forecast": True, "heat": True},
     ["forecast_temperature", "forecast_precipitation", "forecast_wind", "forecast_snow", "heat"]),
    (ALL_WEATHER, ["temperature", "precipitation", "wind", "snow", "forecast_temperature", "forecast_precipitation",
                   "forecast_wind", "forecast_snow", "heat", "extreme_weather"])])
def test_weather_selection_step_treats_heat_and_extreme_weather_as_groups(arm, groups):
    run = Run("0.8", "lightgbm", variant="auto_groups", nested=True, **arm)
    numeric, categorical = feature_columns("1h", feature_set="holidays", **arm)
    variant = ("factory", numeric, categorical)
    options = weather_group_variants(run, "1h", variant)
    assert options["all_weather"] is variant and list(options)[:2] == ["all_weather", "no_weather"]
    all_groups = feature_groups("1h", **arm)
    weather_columns = {c for group in groups for c in all_groups[group][0]}
    assert options["no_weather"][1] == feature_columns("1h", feature_set="holidays")[0]
    assert set(numeric) - set(options["no_weather"][1]) == weather_columns
    if len(groups) == 1:  # dropping the only group is keeping none: keep or drop, nothing else
        assert set(options) == {"all_weather", "no_weather"}
    else:
        assert set(options) == {"all_weather", "no_weather", *(f"drop_{group}" for group in groups)}
        for group in groups:
            assert set(options[f"drop_{group}"][1]) == set(numeric) - set(all_groups[group][0])
    assert weather_group_variants(replace(run, variant=""), "1h", variant) is None


def test_chosen_groups_runs_get_the_selection_step_and_record_their_feature_set(monkeypatch, tmp_path):
    import run_advanced
    seen = {}

    def nested_search(rows, prediction_time, task, make_model, configs, numeric, categorical, *, variants,
                      weather_variants):
        seen.update(variants=variants, options=weather_variants(variants["all_groups"]), numeric=numeric)
        raise StopIteration

    monkeypatch.setattr(run_advanced, "git_commit", lambda: "test-revision")
    monkeypatch.setattr(run_advanced, "load_advanced_rows", lambda *args, **kwargs: "rows")
    monkeypatch.setattr(run_advanced, "nested_search", nested_search)
    run = Run("0.8", "lightgbm", variant="auto_groups", nested=True, heat=True)
    with pytest.raises(StopIteration):  # heat alone uses the railway-only configuration and still gets the step
        run_advanced.evaluate_run(run, inputs_dir=tmp_path, results_dir=tmp_path, prediction_times=("24h",))
    assert set(seen["options"]) == {"all_weather", "no_weather"}
    assert all(HEAT_LOG in numeric for _, numeric, _ in seen["variants"].values())
    assert HEAT_LOG not in seen["options"]["no_weather"][1]
    variants = nested_feature_variants(replace(run, heat=False), "24h", "delay", "factory")
    assert seen["options"]["no_weather"][1] == variants["all_groups"][1]


# ---- TabM

def test_tabm_candidates_are_the_five_of_the_plan():
    candidates = tabm_candidates()
    assert candidates[0] == TABM_DEFAULT == {"n_blocks": 3, "d_block": 512, "dropout": 0.1, "lr": 0.002,
                                             "weight_decay": 0.0}
    drawn = [(c["n_blocks"], c["d_block"], c["dropout"], float(f"{c['lr']:.2g}"), c["weight_decay"])
             for c in candidates[1:]]
    assert drawn == [(4, 512, 0.3, 0.0025, 0.1), (4, 128, 0.1, 0.00017, 0.001),
                     (5, 1024, 0.4, 0.00077, 0.001), (5, 256, 0.4, 0.0027, 0.0001)]  # modelling plan 11.6
    assert tabm_candidates() == candidates and tabm_candidates() is not candidates


def test_tabm_default_is_the_library_default():
    from pytabkit.models.sklearn.default_params import DefaultParams
    library = DefaultParams.TABM_D_CLASS
    assert DefaultParams.TABM_D_REG is library and library["num_emb_type"] == "none"  # then 'auto' means 3 blocks
    assert {key: library[key] for key in TABM_DEFAULT if key != "n_blocks"} == {
        key: value for key, value in TABM_DEFAULT.items() if key != "n_blocks"}
    assert library["n_blocks"] == "auto" and TABM_DEFAULT["n_blocks"] == 3


def test_tabm_runs_are_nested_everywhere_and_keep_their_names():
    earlier = [run for run in registered_runs("7.4") if run.model in TABM]
    assert sorted(run.name for run in earlier) == sorted(
        f"advanced_7_4_{model}{arm}" for model in TABM for arm in ("", "_weather", "_forecast", "_weather_forecast"))
    assert all(run.nested for run in earlier)
    assert not any(run.nested for run in registered_runs("7.4") if run.model not in TABM)  # RealMLP as before
    new = list(phase11_runs("7.4"))
    assert len(new) == 16 and {run.model for run in new} == set(TABM) and all(run.nested for run in new)
    assert set(earlier) <= set(new)
    assert MODELS["tabm"][2] is not None and MODELS["realmlp"][2] is None


@pytest.mark.parametrize("run, expected", [(Run("7.4", "tabm", nested=True, heat=True), 5),
                                           (Run("7.1", "mlp", nested=True, heat=True), 8)])
def test_runner_searches_the_five_tabm_candidates(monkeypatch, tmp_path, run, expected):
    import run_advanced
    seen = {}

    def nested_search(rows, prediction_time, task, make_model, configs, numeric, categorical, **kwargs):
        seen.update(configs=configs, kwargs=kwargs, numeric=numeric)
        raise StopIteration

    monkeypatch.setattr(run_advanced, "git_commit", lambda: "test-revision")
    monkeypatch.setattr(run_advanced, "load_advanced_rows", lambda *args, **kwargs: "rows")
    monkeypatch.setattr(run_advanced, "nested_search", nested_search)
    with pytest.raises(StopIteration):
        run_advanced.evaluate_run(run, inputs_dir=tmp_path, results_dir=tmp_path, prediction_times=("24h",))
    assert len(seen["configs"]) == expected and HEAT_LOG in seen["numeric"]
    assert seen["kwargs"] == {"variants": None, "weather_variants": None}
    if run.model in TABM:
        assert seen["configs"] == tabm_candidates()


def test_tabkit_model_passes_the_settings_on_to_the_library(monkeypatch):
    import pytabkit
    from neural import TabKitModel
    created = {}

    class Library:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def fit(self, values, y, val_idxs):
            return self

    monkeypatch.setattr(pytabkit, "TabM_D_Regressor", Library)
    frame = load_rows("24h").iloc[::40]  # rows from every week, for the validation split by week
    model = TabKitModel(["planned_travel_min"], ["hour"], task="delay", family="tabm", **tabm_candidates()[1])
    model.fit(frame.assign(planned_travel_min=200.0), frame["arrival_delay_min"].fillna(0.0))
    assert {key: created[key] for key in TABM_DEFAULT} == tabm_candidates()[1]
    assert created["n_epochs"] == 64 and created["n_refit"] == 0 and created["val_metric_name"] == "rmse"
    created.clear()
    TabKitModel(["planned_travel_min"], ["hour"], task="delay", family="tabm").fit(
        frame.assign(planned_travel_min=200.0), frame["arrival_delay_min"].fillna(0.0))
    assert not set(TABM_DEFAULT) & set(created)  # without settings, the library's defaults
    assert created["device"] == "cpu" and created["n_threads"] == 1


def test_tabkit_model_uses_the_device_named_by_the_runner(monkeypatch):
    import pytabkit
    import neural
    created = {}

    class Library:
        classes_ = None

        def __init__(self, **kwargs):
            created.update(kwargs)

        def fit(self, values, y, val_idxs):
            return self

    monkeypatch.setattr(pytabkit, "TabM_D_Classifier", Library)
    monkeypatch.setenv(neural.DEVICE_VARIABLE, "cuda")
    frame = load_rows("24h").iloc[::40]
    neural.TabKitModel(["planned_travel_min"], ["hour"], task="severity", family="tabm").fit(
        frame.assign(planned_travel_min=200.0), frame["severity_class"])
    assert created["device"] == "cuda" and created["n_threads"] == 1
    monkeypatch.delenv(neural.DEVICE_VARIABLE)
    assert neural.tabkit_device() == "cpu"


# ---- command line, audit, tables and comparisons

def test_cli_selects_phase11_runs(monkeypatch):
    import sys
    import run_advanced
    seen = []
    monkeypatch.setattr(run_advanced, "evaluate_run", lambda run, **kwargs: seen.append(run))
    monkeypatch.setattr(run_advanced, "compare_to_base", lambda *args: None)

    def names(*arguments):
        seen.clear()
        monkeypatch.setattr(sys, "argv", ["run_advanced", *arguments])
        run_advanced.main()
        return [run.name for run in seen]

    assert len(names("0.7", "--phase11")) == 24
    assert names("0.7", "--phase11", "--model", "lightgbm", "--weather-arm", "heat", "forecast_heat") == [
        "advanced_0_7_lightgbm_heat", "advanced_0_7_lightgbm_forecast_heat"]
    assert len(names("0.8", "--phase11")) == 56
    assert len(names("0.8", "--phase11", "--variant", "auto_groups")) == 24
    assert len(names("0.8", "--phase11", "--variant", "")) == 32
    assert names("0.8", "--phase11", "--model", "svr", "--weather-arm", "extreme_weather") == [
        "advanced_0_8_svr_extreme_weather"]
    assert len(names("7.4", "--phase11")) == 16 and len(names("5.1", "--phase11")) == 20
    assert len(names("0.7")) == 50  # without the option, the earlier runs as before
    # The device of the TabM fits: the CPU unless named, and only for step 7.4.
    import os
    from neural import DEVICE_VARIABLE
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")  # restored after the test
    assert os.environ[DEVICE_VARIABLE] == "cpu"
    assert len(names("7.4", "--phase11", "--device", "cuda")) == 16 and os.environ[DEVICE_VARIABLE] == "cuda"
    names("7.4", "--phase11")
    assert os.environ[DEVICE_VARIABLE] == "cpu"
    for arguments in (["6.1", "--phase11"], ["0.8", "--phase11", "--nested-variant", "auto_groups"],
                      ["0.8", "--phase11", "--n-configs", "5"], ["0.7", "--phase11", "--device", "cuda"]):
        monkeypatch.setattr(sys, "argv", ["run_advanced", *arguments])
        with pytest.raises(SystemExit):
            run_advanced.main()


def test_audit_selects_phase11_runs(monkeypatch):
    import sys
    import audit_cv_results
    audited = []
    monkeypatch.setattr(audit_cv_results, "audit", lambda run, *args: audited.append(run) or (None, []))
    monkeypatch.setattr(sys, "argv", ["audit", "--commit", "x", "--phase11"])
    audit_cv_results.main()
    assert len(audited) == 164 and {run.name for run in audited} == {run.name for run in all_phase11_runs()}
    audited.clear()
    monkeypatch.setattr(sys, "argv", ["audit", "--commit", "x", "--phase11", "--arm", "heat", "--steps", "0.7", "0.8"])
    audit_cv_results.main()
    assert len(audited) == 6 + 7 + 4 and all(run.arm == "heat" for run in audited)


def test_tables_name_the_feature_set_from_every_switch():
    from report_cv import arm
    assert arm({"weather": False}) == "railway" and arm({"weather": True, "forecast": True}) == "weather_forecast"
    for run in all_phase11_runs():
        assert arm(run.arm_flags) == run.arm


def test_phase11_comparisons_pair_every_design_eleven_times():
    from phase11_comparisons import CONTRASTS, pairs
    found = list(pairs())
    assert list(CONTRASTS) == [
        "heat_vs_railway", "extreme_weather_vs_railway", "extreme_weather_vs_heat", "heat_vs_weather",
        "extreme_weather_vs_weather", "forecast_heat_vs_forecast", "forecast_extreme_weather_vs_forecast",
        "forecast_heat_vs_heat", "forecast_extreme_weather_vs_extreme_weather", "forecast_heat_vs_railway",
        "forecast_extreme_weather_vs_railway"]
    # 36 designs have the four new feature sets and every run they are compared with
    assert Counter(contrast for contrast, _, _ in found) == dict.fromkeys(CONTRASTS, 36)
    known = {run.name for run in (*active_arms(STEPS), *all_phase11_runs())}
    for contrast, run, reference in found:
        assert (run.step, run.model, run.variant, run.nested) == (
            reference.step, reference.model, reference.variant, reference.nested)
        assert f"{run.arm}_vs_{reference.arm}" == contrast and reference.name in known
    # with fixed configurations, five comparisons differ in the new column only and six also in the
    # flat configuration (D21)
    fixed = Counter(contrast for contrast, run, reference in found
                    if run.step == "0.7" and run.model == "lightgbm" and run.flat_weather == reference.flat_weather)
    assert sorted(fixed) == sorted(["heat_vs_railway", "extreme_weather_vs_railway", "extreme_weather_vs_heat",
                                    "forecast_heat_vs_forecast", "forecast_extreme_weather_vs_forecast"])


def test_comparisons_with_a_phase11_feature_set_are_labelled_exploratory(monkeypatch, tmp_path):
    import run_advanced
    from phase11_comparisons import comparisons

    def save(run, evaluation="nested"):
        out = tmp_path / run.name / "20261201-000000"
        out.mkdir(parents=True)
        from audit_cv_results import candidates
        search = {"n_configs": 20}
        if run.variant == "auto_groups":
            search |= {"feature_selection": "...", "weather_selection": "..."}
        (out / "config.json").write_text(json.dumps({
            "name": run.name, "step": run.step, "task": "delay", "model": run.model, "variant": run.variant,
            **run.arm_flags, "evaluation": evaluation, "search": search, "features": {"24h": [run.arm]},
            "chosen": {pt: {str(fold): {"config_id": 3, "params": candidates(run)[3]} for fold in range(1, 6)}
                       for pt in PREDICTION_TIMES},
            "git_commit": "abc", "runtime": {"python": "3.13.7", "lightgbm": "4.7.0"}}))
        (out / "oof_predictions.parquet").touch()
        return out

    differences = pd.DataFrame({"prediction_time": ["24h"], "mean": [-0.2], "reaches_minimum_gain": [True]})
    monkeypatch.setattr(run_advanced, "compare_runs", lambda *args, **kwargs: differences.copy())
    plain = Run("0.8", "lightgbm", nested=True, heat=True)
    chosen = replace(plain, variant="auto_groups")
    save(plain)
    run_advanced.compare_to_base(chosen, save(chosen), tmp_path)
    table = pd.read_csv(tmp_path / chosen.name / "20261201-000000" / "paired_vs_base.csv")
    assert table["evaluation"].tolist() == ["exploratory"]  # nested on both sides, and exploratory all the same
    earlier = Run("0.8", "lightgbm", nested=True, forecast=True)
    save(earlier)
    run_advanced.compare_to_base(replace(earlier, variant="auto_groups"),
                                 save(replace(earlier, variant="auto_groups")), tmp_path)
    table = pd.read_csv(tmp_path / f"{earlier.name}_auto_groups" / "20261201-000000" / "paired_vs_base.csv")
    assert table["evaluation"].tolist() == ["nested"]  # the earlier feature sets keep their label
    # all weather has no plain run to be compared with
    everything = Run("0.8", "lightgbm", variant="auto_groups", nested=True, **ALL_WEATHER)
    run_advanced.compare_to_base(everything, save(everything), tmp_path, require_reference=True)
    assert not (tmp_path / everything.name / "20261201-000000" / "paired_vs_base.csv").exists()

    import forecast_comparisons
    monkeypatch.setattr(forecast_comparisons, "compare_runs", lambda *args, **kwargs: differences.copy())
    save(replace(plain, heat=False))
    import phase11_comparisons
    monkeypatch.setattr(phase11_comparisons, "pairs", lambda: [
        ("heat_vs_railway", plain, replace(plain, heat=False))])
    table = comparisons(tmp_path)
    assert table[["contrast", "evaluation", "configuration", "stage"]].iloc[0].tolist() == [
        "heat_vs_railway", "exploratory", "tuned per arm", "standard models, nested tuning (11.5)"]
    # where the two runs come from (step 11.9)
    for side in ("candidate", "reference"):
        assert table[[f"{side}_configuration", f"{side}_packages", f"{side}_commit"]].iloc[0].tolist() == [
            "nested search, 20 candidates", "python 3.13.7, lightgbm 4.7.0", "abc"]


# ---- the saved configuration is that of the planned run (output audit and comparisons)

def saved_config(run, folder, monkeypatch):
    """config.json as run_advanced.py writes it for a run, with the fits and the search replaced by one made-up score."""
    import run_advanced

    def scores(prediction_time, task):
        return (pd.DataFrame({"prediction_time": [prediction_time], "fold": [1], SCORE[task]: [1.0]}),
                pd.DataFrame({"prediction_time": [prediction_time]}))

    def nested_search(rows, prediction_time, task, make_model, configs, numeric, categorical, **kwargs):
        table = pd.DataFrame({"chosen": True, "config_id": 0, "outer_fold": range(1, 6), "cpu_seconds": 1.0,
                              "feature_variant": "all_groups", "weather_variant": "all_weather"})
        return table, *scores(prediction_time, task)

    monkeypatch.setattr(run_advanced, "git_commit", lambda: "test-revision")
    monkeypatch.setattr(run_advanced, "load_advanced_rows", lambda *args, **kwargs: "rows")
    monkeypatch.setattr(run_advanced, "nested_search", nested_search)
    monkeypatch.setattr(run_advanced, "cross_validate",
                        lambda rows, prediction_time, task, *args: scores(prediction_time, task))
    monkeypatch.setattr(run_advanced, "cv_ensemble",
                        lambda rows, prediction_time, task, *args: (*scores(prediction_time, task), {}))
    out = run_advanced.evaluate_run(run, inputs_dir=folder, results_dir=folder, prediction_times=PREDICTION_TIMES)
    return json.loads((out / "config.json").read_text())


def write_run(results_dir, run, config, stamp):
    out = results_dir / run.name / stamp
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config))
    (out / "oof_predictions.parquet").touch()  # stands for the saved predictions, which no test here reads
    return out


PLANNED = [Run("0.7", "linear_regression", heat=True), Run("0.7", "lightgbm", extreme_weather=True),
           Run("0.7", "xgboost_classifier", forecast=True, heat=True),
           Run("0.8", "lightgbm", nested=True, heat=True), Run("0.8", "random_forest", nested=True, heat=True),
           Run("0.8", "svr", nested=True, forecast=True, extreme_weather=True),
           Run("0.8", "lightgbm", variant="auto_groups", nested=True, heat=True),
           Run("0.8", "xgboost", variant="auto_groups", nested=True, **ALL_WEATHER),
           Run("0.8", "xgboost", nested=True, forecast=True),
           Run("7.1", "mlp", nested=True, heat=True), Run("7.4", "tabm", nested=True),
           Run("7.4", "tabm_classifier", nested=True, forecast=True, heat=True),
           Run("4.1", DECOMPOSED["4.1"][0], variant=DECOMPOSED["4.1"][1], heat=True),
           Run("4.5", DECOMPOSED["4.5"][0], variant=DECOMPOSED["4.5"][1], extreme_weather=True),
           Run("5.3", "lightgbm", variant="greedy", heat=True),
           Run("5.4", "lightgbm_classifier", variant="stack", forecast=True, extreme_weather=True)]


@pytest.mark.parametrize("run", PLANNED, ids=lambda run: run.name)
def test_the_runner_saves_a_configuration_that_the_audit_accepts_as_the_planned_run(monkeypatch, tmp_path, run):
    from audit_cv_results import metadata_problems
    assert run.name in {planned.name for planned in all_phase11_runs()}
    config = saved_config(run, tmp_path, monkeypatch)
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == []
    # the same file read as another run of Phase 11 is refused
    other = replace(run, heat=not run.heat)
    found = metadata_problems(other, config, phase11=True, results_dir=tmp_path)
    assert f"feature set {run.arm}, expected {other.arm}" in found and any(p.startswith("name ") for p in found)


ALL = "24h, 6h, 1h, 20min, 0min"
COVERAGE = f"the chosen settings do not cover exactly the planned prediction times ({ALL}) and outer folds 1 to 5"


@pytest.mark.parametrize("run, change, problem", [
    (PLANNED[10], lambda config: config.pop("search"),
     "no nested search recorded (a TabM run with the library's default settings, made before Phase 11)"),
    (PLANNED[10], lambda config: config["search"].pop("candidates"), "the TabM candidates are not recorded"),
    (PLANNED[10], lambda config: config["search"].update(n_configs=8), "search over 8 candidates, expected 5"),
    (PLANNED[9], lambda config: config["search"].update(n_configs=5), "search over 5 candidates, expected 8"),
    (PLANNED[3], lambda config: config["search"].update(n_configs=3), "search over 3 candidates, expected 20"),
    (PLANNED[3], lambda config: config["search"].update(feature_selection="..."),
     "feature_selection recorded for a run without it"),
    (PLANNED[6], lambda config: config["search"].pop("weather_selection"), "weather_selection missing"),
    (PLANNED[6], lambda config: config.update(variant=""), "variant '', expected 'auto_groups'"),
    (PLANNED[1], lambda config: config.update(search={"n_configs": 20}),
     "a nested search is recorded for a run without one"),
    (PLANNED[1], lambda config: config.update(configuration_source=configuration_source("lightgbm", True)),
     f"fixed configuration from {configuration_source('lightgbm', True)}, "
     f"expected {configuration_source('lightgbm', False)}"),
    (PLANNED[2], lambda config: config.update(configuration_source=configuration_source("xgboost_classifier", False)),
     f"fixed configuration from {configuration_source('xgboost_classifier', False)}, "
     f"expected {configuration_source('xgboost_classifier', True)}"),
    # the flat search of another model, another run of the right search, or none at all
    (PLANNED[1], lambda config: config.update(configuration_source="xgboost/wrong_timestamp/config.json"),
     f"fixed configuration from xgboost/wrong_timestamp/config.json, expected {configuration_source('lightgbm', False)}"),
    (PLANNED[1], lambda config: config.pop("configuration_source"),
     f"fixed configuration from no flat search, expected {configuration_source('lightgbm', False)}"),
    (PLANNED[0], lambda config: config.update(configuration_source=configuration_source("lightgbm", False)),
     f"fixed configuration from {configuration_source('lightgbm', False)}, expected none"),
    (PLANNED[3], lambda config: config.update(configuration_source=configuration_source("lightgbm", False)),
     f"fixed configuration from {configuration_source('lightgbm', False)}, expected none"),
    # the search: five TabM candidates that are not those of step 11.6, and chosen settings that are not a candidate
    (PLANNED[10], lambda config: config["search"].update(candidates=[{"d_block": 64}] * 5),
     "the TabM candidates are not the five of step 11.6"),
    (PLANNED[10], lambda config: config["chosen"]["1h"]["1"]["params"].update(d_block=64),
     "the chosen settings are not the planned candidate in 1 of 25 outer folds"),
    (PLANNED[3], lambda config: config["chosen"]["1h"]["1"].update(config_id=1),
     "the chosen settings are not the planned candidate in 1 of 25 outer folds"),
    # chosen settings that do not cover the planned prediction times and outer folds: none at all, a
    # prediction time moved to one that does not exist, a fold missing, a prediction time too many
    (PLANNED[3], lambda config: config.update(chosen={}), COVERAGE),
    (PLANNED[10], lambda config: config["chosen"].update({"2h": config["chosen"].pop("1h")}), COVERAGE),
    (PLANNED[6], lambda config: config["chosen"]["0min"].pop("5"), COVERAGE),
    (PLANNED[9], lambda config: config["chosen"].update({"2h": config["chosen"]["1h"]}), COVERAGE),
    # a fixed configuration with the right flat search named and other settings saved, or a prediction time missing
    (PLANNED[1], lambda config: config["chosen"]["1h"].update(params={"n_estimators": 1}),
     f"the saved fixed settings are not those of the planned flat search at exactly the planned prediction times ({ALL})"),
    (PLANNED[1], lambda config: config["chosen"].pop("24h"),
     f"the saved fixed settings are not those of the planned flat search at exactly the planned prediction times ({ALL})"),
    (PLANNED[13], lambda config: config["chosen"].update({"24h": config["chosen"]["1h"]}),
     "the saved fixed settings are not those of the planned flat search at exactly the planned prediction times "
     "(1h, 20min, 0min)"),
    (PLANNED[0], lambda config: config.update(chosen={"1h": {"params": {}}}),
     f"the saved fixed settings are not those of the planned flat search at exactly the planned prediction times ({ALL})"),
    # a weighted ensemble whose recipe sits at a prediction time that does not exist
    (PLANNED[14], lambda config: config["combination"].update({"2h": config["combination"].pop("1h")}),
     f"the fitted members are not recorded for exactly the planned prediction times ({ALL})"),
    # identity entries that are missing
    (PLANNED[1], lambda config: config.pop("step"), "step is not recorded"),
    (PLANNED[1], lambda config: config.pop("heat"), "heat is not recorded"),
    # the fitted members of the weighted ensemble and of stacking
    (PLANNED[14], lambda config: config["combination"]["1h"]["members"].pop(),
     "the fitted members or their configurations are not the planned ones ({'members': ['lightgbm', 'xgboost', "
     "'linear_regression'], 'configuration_sources': {'lightgbm': '" + configuration_source("lightgbm", False)
     + "', 'xgboost': '" + configuration_source("xgboost", False) + "', 'linear_regression': None}})"),
    (PLANNED[15], lambda config: config["combination"]["1h"]["configuration_sources"].update(
        xgboost_classifier=configuration_source("xgboost_classifier", False)),
     "the fitted members or their configurations are not the planned ones ({'members': ['lightgbm_classifier', "
     "'xgboost_classifier', 'logistic_regression'], 'configuration_sources': {'lightgbm_classifier': '"
     + configuration_source("lightgbm_classifier", True) + "', 'xgboost_classifier': '"
     + configuration_source("xgboost_classifier", True) + "', 'logistic_regression': None}})"),
    (PLANNED[14], lambda config: config.pop("combination"),
     f"the fitted members are not recorded for exactly the planned prediction times ({ALL})"),
    (PLANNED[1], lambda config: config.update(model="xgboost"), "model 'xgboost', expected 'lightgbm'"),
    (PLANNED[1], lambda config: config.update(step="0.8"), "step '0.8', expected '0.7'"),
    (PLANNED[1], lambda config: config.update(task="severity"), "task 'severity', expected 'delay'"),
    (PLANNED[1], lambda config: config.update(name="advanced_0_7_lightgbm"),
     "name 'advanced_0_7_lightgbm', expected 'advanced_0_7_lightgbm_extreme_weather'"),
])
def test_the_audit_names_what_differs_from_the_planned_run(monkeypatch, tmp_path, run, change, problem):
    from audit_cv_results import metadata_problems
    config = saved_config(run, tmp_path, monkeypatch)
    change(config)
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == [problem]


def test_the_audit_accepts_chosen_settings_that_differ_in_the_last_binary_digit(monkeypatch, tmp_path):
    from audit_cv_results import candidates, metadata_problems
    run = PLANNED[3]
    config = saved_config(run, tmp_path, monkeypatch)
    params = config["chosen"]["1h"]["1"]["params"]
    key = next(key for key, value in params.items() if isinstance(value, float))
    params[key] = float(np.nextafter(params[key], np.inf))
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == []
    params[key] *= 1.001
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == [
        "the chosen settings are not the planned candidate in 1 of 25 outer folds"]
    # candidate 1 under the ID True: True == 1 in Python, so the boolean ID must be refused by its type
    config["chosen"]["1h"]["1"] = {**config["chosen"]["1h"]["1"], "config_id": True,
                                   "params": json.loads(json.dumps(candidates(run)[1]))}
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == [
        "the chosen settings are not the planned candidate in 1 of 25 outer folds"]


def test_the_audit_accepts_tabm_candidates_that_differ_in_the_last_binary_digit_but_not_booleans(monkeypatch, tmp_path):
    from audit_cv_results import metadata_problems, same_settings
    run = PLANNED[10]
    config = saved_config(run, tmp_path, monkeypatch)
    candidate = config["search"]["candidates"][1]
    key = next(key for key, value in candidate.items() if isinstance(value, float))
    candidate[key] = float(np.nextafter(candidate[key], np.inf))
    for folds in config["chosen"].values():
        for decision in folds.values():
            if decision["config_id"] == 1:
                decision["params"] = dict(candidate)
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == []
    assert not same_settings({"a": True}, {"a": 1.0}) and same_settings({"a": 1.0}, {"a": 1.0})


def test_the_audit_checks_the_feature_set_of_an_average_s_members(tmp_path):
    from audit_cv_results import metadata_problems
    run = next(run for run in phase11_runs("5.1") if run.arm == "heat")
    members = [write_run(tmp_path, Run("0.7", model, heat=True), {"heat": True}, "20261201-000000")
               for model in ("lightgbm", "xgboost")]
    config = {"name": run.name, "step": "5.1", "task": "delay", "model": run.model, "variant": run.variant,
              **run.arm_flags, "members": [str(path.relative_to(tmp_path)) for path in members]}
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == []
    railway = write_run(tmp_path, Run("0.7", "lightgbm"), {"weather": False}, "20261113-000000")
    planned = "expected one run each of advanced_0_7_lightgbm_heat, advanced_0_7_xgboost_heat, in this order"
    saved = config["members"]
    config["members"] = [str(railway.relative_to(tmp_path)), saved[1], "advanced_0_7_gone/20261201-000000"]
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == [
        f"members {config['members']}, {planned}",
        "member advanced_0_7_lightgbm/20261113-000000 has another feature set",
        "member advanced_0_7_gone/20261201-000000 is missing"]
    # no members, the members in another order, or a folder with the right name and another feature set inside
    for members in ([], saved[::-1]):
        config["members"] = members
        assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == [f"members {members}, {planned}"]
    (tmp_path / saved[0] / "config.json").write_text(json.dumps({"heat": False}))
    config["members"] = saved
    assert metadata_problems(run, config, phase11=True, results_dir=tmp_path) == [
        f"member {saved[0]} has another feature set"]


def test_runs_saved_before_phase11_pass_the_part_of_the_check_they_can_answer():
    from audit_cv_results import metadata_problems
    # a run saved before the forecast, heat and extreme-weather switches existed
    old = {"step": "0.7", "model": "lightgbm", "weather": True, "configuration_source": "lightgbm_weather/x/config.json"}
    assert metadata_problems(Run("0.7", "lightgbm", weather=True), old) == []
    assert metadata_problems(Run("0.7", "lightgbm", weather=True, heat=True), old) == [
        "feature set weather, expected weather_heat"]
    # the earlier TabM runs have the library's default settings and share their folder with the Phase 11 runs
    tabm = {"step": "7.4", "model": "tabm", "variant": "", "weather": False, "evaluation": "prespecified"}
    assert metadata_problems(Run("7.4", "tabm", nested=True), tabm) == [
        "no nested search recorded (a TabM run with the library's default settings, made before Phase 11)"]


def test_the_audit_of_phase11_reads_the_newest_run_in_a_shared_tabm_folder(monkeypatch, tmp_path):
    from audit_cv_results import audit
    run = Run("7.4", "tabm", nested=True)
    config = saved_config(run, tmp_path, monkeypatch)
    out = latest_run(tmp_path, run)
    (out / "oof_predictions.parquet").unlink()  # the audit stops there, after the checks of config.json
    del config["search"]
    (out / "config.json").write_text(json.dumps(config))
    problem = "no nested search recorded (a TabM run with the library's default settings, made before Phase 11)"
    assert problem in audit(run, "test-revision", tmp_path, False, True)[1]
    assert problem not in audit(run, "test-revision", tmp_path)[1]  # the audits of the earlier phases are unchanged


def test_the_audit_exits_with_an_error_when_a_run_fails_or_none_is_selected(monkeypatch, capsys):
    import sys
    import audit_cv_results
    monkeypatch.setattr(sys, "argv", ["audit", "--commit", "x", "--phase11", "--steps", "0.7"])
    monkeypatch.setattr(audit_cv_results, "audit", lambda run, *args: (None, []))
    assert audit_cv_results.main() == 0 and "24 of 24 runs passed" in capsys.readouterr().out
    monkeypatch.setattr(audit_cv_results, "audit",
                        lambda run, *args: (None, ["no completed run"] if run.model == "lightgbm" else []))
    assert audit_cv_results.main() == 1 and "20 of 24 runs passed" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["audit", "--commit", "x", "--phase11", "--steps", "3.1"])
    with pytest.raises(SystemExit) as error:  # step 3.1 has no Phase 11 runs
        audit_cv_results.main()
    assert error.value.code == 2 and "no run matches the selection" in capsys.readouterr().err


def test_comparisons_refuse_a_tabm_run_without_the_search_in_the_shared_folder(monkeypatch, tmp_path):
    import sys
    import forecast_comparisons
    import phase11_comparisons
    heat, railway = Run("7.4", "tabm", nested=True, heat=True), Run("7.4", "tabm", nested=True)
    tuned = {run.name: saved_config(run, tmp_path / "made", monkeypatch) for run in (heat, railway)}
    heat_path = write_run(tmp_path, heat, tuned[heat.name], "20261202-000000")
    # the railway-only TabM of 14 November: the library's default settings, no search
    default = {key: value for key, value in tuned[railway.name].items() if key not in ("search", "device")}
    old_path = write_run(tmp_path, railway, default | {"evaluation": "prespecified"}, "20261114-191917")
    differences = pd.DataFrame({"prediction_time": ["1h"], "mean": [-0.2], "reaches_minimum_gain": [True]})
    monkeypatch.setattr(forecast_comparisons, "compare_runs", lambda *args, **kwargs: differences.copy())
    monkeypatch.setattr(phase11_comparisons, "pairs", lambda: [("heat_vs_railway", heat, railway)])
    with pytest.raises(ValueError, match="1 of the 1 pairs cannot be scored") as error:
        phase11_comparisons.comparisons(tmp_path)
    assert "advanced_7_4_tabm: no nested search recorded (a TabM run with the library's default" in str(error.value)
    # the comparisons of the earlier phases say so too, instead of "same configuration"
    assert forecast_comparisons.configuration(heat_path, old_path, tmp_path) == "search in one run only"
    monkeypatch.setattr(sys, "argv", ["phase11_comparisons", "--results-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as stopped:
        phase11_comparisons.main()
    assert "cannot be scored" in str(stopped.value.code) and not (tmp_path / "phase11_comparisons.csv").exists()

    # once the railway-only TabM with the search exists, the newest run in the folder is compared
    write_run(tmp_path, railway, tuned[railway.name], "20261202-010000")
    table = phase11_comparisons.comparisons(tmp_path)
    assert table[["configuration", "candidate", "reference", "reference_configuration"]].iloc[0].tolist() == [
        "tuned per arm", "advanced_7_4_tabm_heat/20261202-000000", "advanced_7_4_tabm/20261202-010000",
        "nested search, 5 candidates"]
    assert table["reference_packages"].iloc[0].startswith("python ") and table["reference_commit"].iloc[0] == (
        "test-revision")

    # a run that does not exist yet is named as well
    missing = Run("7.4", "tabm", nested=True, extreme_weather=True)
    monkeypatch.setattr(phase11_comparisons, "pairs", lambda: [("extreme_weather_vs_railway", missing, railway)])
    with pytest.raises(ValueError, match="advanced_7_4_tabm_extreme_weather: no saved run"):
        phase11_comparisons.comparisons(tmp_path)
    # and so is a run whose folder came from git, without its predictions
    (heat_path / "oof_predictions.parquet").unlink()
    monkeypatch.setattr(phase11_comparisons, "pairs", lambda: [("heat_vs_railway", heat, railway)])
    with pytest.raises(ValueError, match="advanced_7_4_tabm_heat: its saved predictions .* are not here"):
        phase11_comparisons.comparisons(tmp_path)


def test_a_run_to_compare_with_that_has_no_saved_predictions_leaves_the_comparison_pending(
        monkeypatch, tmp_path, capsys):
    """On a fresh clone (Kaggle, Colab) the folders of earlier runs come from git: config.json, no predictions."""
    import run_advanced
    monkeypatch.setattr(run_advanced, "compare_runs", lambda *args, **kwargs: pytest.fail("nothing to compare with"))
    tabm, mlp = Run("7.4", "tabm", nested=True), Run("7.1", "mlp", nested=True)
    out = write_run(tmp_path, tabm, {"evaluation": "nested"}, "20261202-000000")
    reference = write_run(tmp_path, mlp, {"evaluation": "nested"}, "20261114-165121")
    (reference / "oof_predictions.parquet").unlink()
    run_advanced.compare_to_base(tabm, out, tmp_path)
    assert capsys.readouterr().out == "advanced_7_4_tabm: comparison pending advanced_7_1_mlp\n"
    assert not (out / "paired_vs_base.csv").exists()
    with pytest.raises(FileNotFoundError, match="saved predictions of the run to compare with are missing"):
        run_advanced.compare_to_base(tabm, out, tmp_path, require_reference=True)  # --compare-only says so
    # with the predictions there, the comparison is written
    differences = pd.DataFrame({"prediction_time": ["1h"], "mean": [-0.2], "reaches_minimum_gain": [True]})
    monkeypatch.setattr(run_advanced, "compare_runs", lambda *args, **kwargs: differences.copy())
    (reference / "oof_predictions.parquet").touch()
    run_advanced.compare_to_base(tabm, out, tmp_path)
    table = pd.read_csv(out / "paired_vs_base.csv")
    assert table["reference"].tolist() == ["advanced_7_1_mlp/20261114-165121"]


def test_comparison_rows_name_the_flat_searches_of_fixed_configurations_and_of_an_average_s_members(
        monkeypatch, tmp_path):
    from phase11_comparisons import origin
    paths = {}
    for model in ("lightgbm", "xgboost", "linear_regression"):
        run = Run("0.7", model, heat=True)
        paths[model] = write_run(tmp_path, run, saved_config(run, tmp_path / "made", monkeypatch), "20261202-000000")
    flat = {model: configuration_source(model, False) for model in ("lightgbm", "xgboost")}
    assert origin(paths["lightgbm"].relative_to(tmp_path), tmp_path) == f"flat search {flat['lightgbm']}"
    assert origin(paths["linear_regression"].relative_to(tmp_path), tmp_path) == "fixed settings, no search"
    average = next(run for run in phase11_runs("5.1") if run.arm == "heat" and run.variant == "plus_linear")
    members = [str(path.relative_to(tmp_path)) for path in paths.values()]
    write_run(tmp_path, average, {"members": members}, "20261202-020000")
    assert origin(f"{average.name}/20261202-020000", tmp_path) == (
        f"flat search {flat['lightgbm']}, {flat['xgboost']}")
    # stacking fits three members again: both flat searches are named, and the member without one
    stack = Run("5.4", "lightgbm", variant="stack", heat=True)
    config = saved_config(stack, tmp_path / "made", monkeypatch)
    assert config["combination"]["1h"]["configuration_sources"] == {**flat, "linear_regression": None}
    fitted = f"flat search {flat['lightgbm']}, {flat['xgboost']}; fixed settings for linear_regression"
    write_run(tmp_path, stack, config, "20261202-030000")
    assert origin(f"{stack.name}/20261202-030000", tmp_path) == fitted
    # a stack of an earlier phase did not record its members' flat searches; they follow from its feature set
    earlier = replace(stack, heat=False, weather=True)
    old = {"weather": True, "configuration_source": configuration_source("lightgbm", True),
           "combination": {"1h": {"members": ["lightgbm", "xgboost", "linear_regression"]}}}
    write_run(tmp_path, earlier, old, "20261115-063634")
    assert origin(f"{earlier.name}/20261115-063634", tmp_path) == (
        f"flat search {configuration_source('lightgbm', True)}, {configuration_source('xgboost', True)}; "
        "fixed settings for linear_regression")


def test_an_ensemble_without_its_member_runs_here_leaves_the_comparison_pending(monkeypatch, tmp_path, capsys):
    import run_advanced
    stack = Run("5.4", "lightgbm", variant="stack", heat=True)
    out = write_run(tmp_path, stack, saved_config(stack, tmp_path / "made", monkeypatch), "20261202-030000")
    capsys.readouterr()
    run_advanced.compare_to_base(stack, out, tmp_path)  # the step 0.7 runs with heat are on another machine
    assert capsys.readouterr().out.startswith("advanced_5_4_lightgbm_heat_stack: comparison pending its member runs")
    assert not (out / "paired_vs_base.csv").exists()
    with pytest.raises(FileNotFoundError):
        run_advanced.compare_to_base(stack, out, tmp_path, require_reference=True)


# ---- existing runs reproduce their saved scores; a new run on the same rows and folds

@needs_inputs
@pytest.mark.parametrize("run, prediction_time", [
    (Run("0.7", "linear_regression"), "24h"),
    (Run("0.7", "logistic_regression", weather=True), "1h"),
    (Run("0.7", "lightgbm", forecast=True), "1h"),
])
def test_existing_runs_reproduce_their_saved_scores(tmp_path, run, prediction_time):
    import run_advanced
    saved = pd.read_csv(latest_run(ADVANCED_RESULTS, run) / "fold_metrics.csv")
    saved = saved[saved["prediction_time"].eq(prediction_time)].reset_index(drop=True)
    out = run_advanced.evaluate_run(run, inputs_dir=ADVANCED, results_dir=tmp_path,
                                    prediction_times=(prediction_time,))
    again = pd.read_csv(out / "fold_metrics.csv")
    counts = ["prediction_time", "fold", "train_rows", "validation_rows"]
    pd.testing.assert_frame_equal(again[counts], saved[counts])
    scores = [column for column in ("rmse", "log_loss", "macro_f1") if column in saved]
    np.testing.assert_allclose(again[scores], saved[scores], rtol=0, atol=1e-6)
    config = json.loads((out / "config.json").read_text())
    earlier = json.loads((latest_run(ADVANCED_RESULTS, run) / "config.json").read_text())
    assert config["features"][prediction_time] == earlier["features"][prediction_time]
    assert (config["heat"], config["extreme_weather"]) == (False, False)


@needs_inputs
def test_a_heat_run_has_the_rows_and_folds_of_the_railway_run_and_records_its_feature_set(tmp_path):
    import run_advanced
    railway = pd.read_csv(latest_run(ADVANCED_RESULTS, Run("0.7", "linear_regression")) / "fold_metrics.csv")
    railway = railway[railway["prediction_time"].eq("24h")].reset_index(drop=True)
    out = run_advanced.evaluate_run(Run("0.7", "linear_regression", heat=True), inputs_dir=ADVANCED,
                                    results_dir=tmp_path, prediction_times=("24h",))
    assert out.parent.name == "advanced_0_7_linear_regression_heat"
    heat = pd.read_csv(out / "fold_metrics.csv")
    counts = ["prediction_time", "fold", "train_rows", "validation_rows"]
    pd.testing.assert_frame_equal(heat[counts], railway[counts])
    assert not np.allclose(heat["rmse"], railway["rmse"], rtol=0, atol=1e-9)  # the column is in the model
    config = json.loads((out / "config.json").read_text())
    assert {source: config[source] for source in SOURCES} == {"weather": False, "forecast": False, "heat": True,
                                                              "extreme_weather": False}
    assert config["features"]["24h"]["numeric"][-1] == HEAT_LOG and "runtime" in config


# ---- outcome shares on heat, rain and gust days (step 11.2)

def test_outcome_shares_split_the_rows_by_each_part_and_leave_unknown_rows_out():
    from extreme_weather_outcomes import fold_counts, outcome_shares, readme_table
    days = pd.to_datetime(["2025-07-01 08:00", "2025-07-01 18:00", "2025-07-02 08:00", "2025-07-03 08:00",
                           "2025-07-04 08:00", "2025-07-05 08:00"])
    rows = pd.DataFrame({
        "journey_id": list("abcdef"), "prediction_time": "24h", "origin_departure_planned_local": days,
        "fold": [1, 1, 1, 1, 2, 2],
        "severe_or_canceled": [True, True, False, False, False, True],
        "arrival_delay_min": [70.0, np.nan, 10.0, 0.0, 5.0, 90.0],
        HEAT: [2.0, 0.5, 0.0, 0.0, np.nan, 0.0], RAIN: [0.0] * 6, GUST: [0.0, 0.0, 0.0, 1.0, np.nan, 0.0]})
    table = outcome_shares(rows).set_index(["condition", "prediction_time", "fold"])
    heat = table.loc[("heat", "24h", "all")]
    assert (heat.rows_with, heat.days_with, heat.rows_without) == (2, 1, 3)  # the row without a value is in neither
    assert heat.severe_or_canceled_with == 1.0 and heat.severe_or_canceled_without == pytest.approx(1 / 3)
    assert (heat.completed_with, heat.mean_delay_min_with) == (1, 70.0)  # the cancelled journey has no delay
    assert heat.mean_delay_min_without == pytest.approx(100 / 3)
    assert table.loc[("heat", "24h", 1), "rows_without"] == 2 and table.loc[("heat", "24h", 2), "rows_with"] == 0
    assert table.loc[("rain", "24h", "all"), "rows_with"] == 0
    assert table.loc[("gust", "24h", "all"), "rows_with"] == 1
    assert table.loc[("heat", "6h", "all"), "rows_with"] == 0
    counts = fold_counts(table.reset_index(), "severe_or_canceled")
    assert counts[("heat", "24h")] == 1 and counts[("gust", "24h")] == 0
    assert "| heat | 24h | 2 | 1 | 100.0% | 33.3% | 1 of 5 |" in readme_table(table.reset_index())


@needs_inputs
def test_saved_outcome_shares_are_those_of_the_built_columns():
    from extreme_weather_outcomes import OUTPUT, outcome_shares
    from data import DATA, TIME_COLUMN, merge_inputs
    rows = pd.read_parquet(DATA / "prediction_rows_cv.parquet",
                           columns=[*ROW_KEY, TIME_COLUMN, "fold", "severe_or_canceled", "arrival_delay_min"])
    parts = pd.read_parquet(ADVANCED / "extreme_weather_cv.parquet", columns=[*ROW_KEY, HEAT, RAIN, GUST])
    table = outcome_shares(merge_inputs(rows, parts))
    saved = pd.read_csv(OUTPUT)
    pd.testing.assert_frame_equal(table.astype({"fold": str}), saved.astype({"fold": str}), check_dtype=False)
    known = table[table["fold"].astype(str).eq("all") & table["condition"].eq("heat")]
    assert (known["rows_with"] + known["rows_without"]).tolist() == [17363, 17266, 16997, 16877, 16829]


# ---- the tables of step 11.9

def comparison_rows():
    """A small comparison table: two pairs of nested LightGBM runs and one pipeline comparison, at two times."""
    rows = []
    for contrast, step, model, variant, task, kind, means, hardware in (
            ("heat_vs_railway", "0.8", "lightgbm", "", "delay", "tuned per arm", (-0.2, -0.05), ("x86_64", "arm64")),
            ("heat_vs_railway", "0.8", "lightgbm_classifier", "", "severity", "tuned per arm", (-0.012, 0.004),
             ("arm64", "arm64")),
            ("heat_vs_weather", "0.7", "xgboost_classifier", "", "severity", "different flat configuration",
             (-0.003, 0.0), ("arm64", "arm64"))):
        nested = kind == "tuned per arm"
        for prediction_time, mean in zip(("24h", "0min"), means):
            rows.append({
                "contrast": contrast, "step": step, "task": task, "model": model, "variant": variant,
                "configuration": kind, "prediction_time": prediction_time, "mean": mean,
                "candidate": f"{model}_{contrast}/a", "reference": f"{model}_{contrast}/b",
                "candidate_configuration": "nested search, 20 candidates" if nested else
                "flat search xgboost_classifier/20261031-123804/config.json",
                "reference_configuration": "nested search, 20 candidates" if nested else
                "flat search xgboost_classifier_weather/20261031-125613/config.json",
                "candidate_hardware": hardware[0], "reference_hardware": hardware[1]})
    return pd.DataFrame(rows)


def test_every_phase11_pair_has_a_model_family():
    import phase11_comparisons
    rows = pd.DataFrame([{"step": run.step, "model": run.model, "variant": run.variant}
                         for _, run, _ in phase11_comparisons.pairs()])
    families = rows.apply(phase11_comparisons.model_family, axis=1)
    assert set(families) == set(phase11_comparisons.FAMILIES)
    by_family = rows.assign(family=families).drop_duplicates().groupby("family")
    assert by_family["model"].agg(set)["LightGBM, nested tuning with chosen feature groups"] == set(LIGHTGBM)
    assert by_family["model"].agg(set)["SVR, nested tuning"] == set(SVR)
    assert by_family["step"].agg(set)["Two-stage models"] == set(DECOMPOSED)
    assert set(phase11_comparisons.QUESTIONS) == set(phase11_comparisons.CONTRASTS)
    with pytest.raises(ValueError, match="no model family"):
        phase11_comparisons.model_family(pd.Series({"step": "0.8", "model": "catboost", "variant": ""}))


def test_comparison_tables_count_both_directions_and_both_gains():
    import phase11_comparisons
    table = comparison_rows()
    delay = phase11_comparisons.counted(table[table["contrast"].eq("heat_vs_railway")], "delay")
    assert delay == {"n": 2, "better": 1, "worse": 0, "better_strict": 1, "worse_strict": 0, "lower": 2,
                     "mean": pytest.approx(-0.125)}
    severity = phase11_comparisons.counted(table[table["contrast"].eq("heat_vs_railway")], "severity")
    # -0.012 reaches both gains for heat; +0.004 reaches 0.003 for railway only, not 0.01
    assert (severity["better"], severity["worse"], severity["better_strict"], severity["worse_strict"]) == (1, 1, 1, 0)
    text = phase11_comparisons.readme_tables(table)
    assert "from 3 pairs of runs" in text and "there are 6 of them" in text
    assert "1 of the 3 pairs compare runs made on different hardware" in text
    # reaches the gain for / against the first-named feature set; lower as k of n; the mean difference
    assert ("| heat against railway only: does the heat column help? | 1 / 0 | 2 of 2 | -0.125 | 1 / 1 | 1 / 0 | "
            "1 of 2 | -0.0040 |") in text
    assert ("| LightGBM, nested tuning | 1 / 0 | 2 of 2 | -0.125 | 1 / 1 | 1 / 0 | 1 of 2 | -0.0040 | each run tuned "
            "on its own (nested search, 20 candidates) | delay |") in text
    # a mean of exactly the minimum gain counts, a target without comparisons leaves its cells empty, and the
    # row says that two pipelines are compared
    assert ("| XGBoost, fixed configuration |  |  |  | 1 / 0 | 0 / 0 | 1 of 2 | -0.0015 | **pipeline comparison**: "
            "flat search of XGBoost with railway features only against flat search of XGBoost with observed "
            "weather |  |") in text
    # a mean that rounds to zero has no sign
    zero = table[table["contrast"].eq("heat_vs_weather")].assign(mean=[-0.00002, 0.00001])
    assert phase11_comparisons.cells(zero)[-2:] == ["1 of 2", "0.0000"]


def test_configuration_origins_are_shortened_for_the_tables():
    import phase11_comparisons
    short = phase11_comparisons.short_configuration
    assert short("nested search, 8 candidates") == "nested search, 8 candidates"
    assert short("flat search lightgbm_classifier_weather/20261031-122533/config.json, "
                 "xgboost_classifier_weather/20261031-125613/config.json; fixed settings for logistic_regression") == (
        "flat search of LightGBM and XGBoost with observed weather; fixed settings for the linear model")
    assert short("flat search lightgbm/20261031-122533/config.json") == (
        "flat search of LightGBM with railway features only")
    # what both runs of a pipeline comparison share is said once
    rows = pd.DataFrame({"configuration": ["different flat configuration"],
                         "candidate_configuration": ["flat search lightgbm/1/config.json, xgboost/2/config.json; "
                                                     "fixed settings for linear_regression"],
                         "reference_configuration": ["flat search lightgbm_weather/3/config.json, "
                                                     "xgboost_weather/4/config.json; fixed settings for "
                                                     "linear_regression"]})
    assert phase11_comparisons.configurations(rows) == (
        "**pipeline comparison**: flat search of LightGBM and XGBoost with railway features only against flat "
        "search of LightGBM and XGBoost with observed weather; fixed settings for the linear model in both")


def test_hardware_of_a_run_names_the_processor_and_the_gpu(tmp_path):
    import phase11_comparisons
    for name, config in (("cpu", {"runtime": {"architecture": "arm64"}}),
                         ("gpu", {"runtime": {"architecture": "x86_64"}, "device": {"name": "cuda", "gpu": "Tesla T4"}}),
                         ("cpu_device", {"runtime": {"architecture": "x86_64"}, "device": {"name": "cpu"}}),
                         ("old", {})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(config))
    assert [phase11_comparisons.hardware(name, tmp_path) for name in ("cpu", "gpu", "cpu_device", "old")] == [
        "arm64", "x86_64, Tesla T4", "x86_64", "not recorded"]
