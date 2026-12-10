"""Finalists with eight feature sets for the third hold-out evaluation (modelling plan 11.10 and 11.11,
decision D22); the file keeps its name from the four feature sets of the second evaluation (finishing
plan B6, decision D17).

Group decisions of 24 and 30 November 2026: only pipelines with CV results for all eight feature sets
are candidates; the registered weather versions of nested group selection (step 3.3) keep all their
weather groups; the hold-out set compares 16 pairs and scores the two baselines.
"""
import json

import numpy as np
import pandas as pd
import pytest

import run_final
from data import PREDICTION_TIMES, TIME_COLUMN
from experiment_specs import NEW_ARMS, Run
from extreme_weather_columns import EXTREME_LOG, HEAT_LOG
from features import WEATHER
from forecast_columns import FORECAST
from tuning import SCORE

RAILWAY = {"numeric": ["planned_minutes"], "categorical": ["hour"]}


def arm_features(arm, weather_columns=None):
    columns = sorted(run_final.arm_weather_columns(arm)) if weather_columns is None else weather_columns
    return {"numeric": [*RAILWAY["numeric"], *columns], "categorical": list(RAILWAY["categorical"])}


def allow_registration(tmp_path, monkeypatch, results=None):
    """What a registration waits for (step 11.10), in a test folder: the plan with the final round done, the
    tables of steps 11.8 and 11.9, a committed tree and CV inputs that stay as they are."""
    results = tmp_path / "results" if results is None else results
    results.mkdir(parents=True, exist_ok=True)
    (tmp_path / "PLAN.md").write_text("\n".join(
        f"| {step} | **Step:** text | S | done |" for step in run_final.FINAL_ROUND))
    for name in run_final.CV_TABLES:
        (results / name).write_text("table")
    monkeypatch.setattr(run_final, "HERE", tmp_path)
    monkeypatch.setattr(run_final, "uncommitted_changes", lambda: "")
    monkeypatch.setattr(run_final, "development_state", lambda results, inputs: {})
    return results


def save_run(results, name, **config):
    out = results / f"advanced_0_8_{name}" / "20261124-000000"
    out.mkdir(parents=True)
    defaults = {"step": "0.8", "model": "lightgbm", "task": "delay", "evaluation": "nested", "variant": ""}
    (out / "config.json").write_text(json.dumps({**defaults, **config}))
    pd.DataFrame({"prediction_time": ["1h"], "rmse_mean": [1.0]}).to_csv(out / "summary.csv", index=False)


def test_feature_sets_are_the_eight_of_the_plan_named_as_the_runs_name_them():
    assert list(run_final.ARMS) == ["railway", "weather", "forecast", "weather_forecast", "heat",
                                    "extreme_weather", "forecast_heat", "forecast_extreme_weather"]
    for arm in run_final.ARMS:
        assert Run("0.8", "lightgbm", **run_final.arm_flags(arm)).arm == arm
        assert run_final.arm_name(run_final.arm_flags(arm)) == arm
    # the four new feature sets are those of the Phase 11 runs
    assert [run_final.arm_name(arm) for arm in NEW_ARMS] == list(run_final.ARMS)[4:]
    assert run_final.arm_weather_columns("forecast_heat") == {*FORECAST, HEAT_LOG}
    assert run_final.arm_weather_columns("extreme_weather") == {EXTREME_LOG}


def test_the_sixteen_comparisons_of_the_third_evaluation():
    contrasts = run_final.CONTRASTS
    assert len(contrasts) == len(set(contrasts)) == 16
    assert all(candidate in run_final.ARMS and reference in run_final.ARMS for candidate, reference in contrasts)
    # the five of the second evaluation come first and keep their order (and so their file names)
    assert contrasts[:5] == (("weather", "railway"), ("forecast", "railway"), ("forecast", "weather"),
                             ("weather_forecast", "weather"), ("weather_forecast", "forecast"))
    # the eleven of Phase 11 are the comparisons of the CV runs (phase11_comparisons.py)
    import phase11_comparisons
    assert {f"{candidate}_vs_{reference}" for candidate, reference in contrasts[5:]} == set(
        phase11_comparisons.CONTRASTS)


def test_candidates_need_all_eight_arms(tmp_path):
    for arm in run_final.ARMS:
        save_run(tmp_path, f"lightgbm_{arm}", **run_final.arm_flags(arm), features={"1h": arm_features(arm)})
    for arm in ("railway", "weather", "forecast", "weather_forecast"):  # a pipeline without the Phase 11 runs
        save_run(tmp_path, f"xgboost_{arm}", model="xgboost", **run_final.arm_flags(arm),
                 features={"1h": arm_features(arm)})
    # all weather together (step 11.5) is no feature set of the registration and must not unmatch the pipeline
    save_run(tmp_path, "lightgbm_all", weather=True, forecast=True, heat=True, extreme_weather=True,
             features={"1h": RAILWAY})
    pairs = run_final.matched_candidates(tmp_path)
    assert len(pairs) == 1
    assert {arm: config["model"] for arm, (_, config, _) in pairs[0].items()} == dict.fromkeys(
        run_final.ARMS, "lightgbm")
    assert {arm: run_final.arm_name(config) for arm, (_, config, _) in pairs[0].items()} == {
        arm: arm for arm in run_final.ARMS}


def test_old_runs_without_forecast_key_are_railway_or_weather():
    assert run_final.arm_name({"weather": False}) == "railway"
    assert run_final.arm_name({"weather": True}) == "weather"
    assert run_final.arm_name({"weather": True, "forecast": True}) == "weather_forecast"
    assert run_final.arm_name({"weather": False, "forecast": True, "heat": True}) == "forecast_heat"
    all_weather = {"weather": True, "forecast": True, "heat": True, "extreme_weather": True}
    assert run_final.arm_name(all_weather) not in run_final.ARMS


def test_weather_stage_search_key_does_not_unmatch_the_pipeline():
    railway = {"search": {"n_configs": 20, "selection": "inner mean rmse", "feature_selection": "x"}}
    weather = {"search": {**railway["search"], "weather_selection": "all, none or one dropped"}}
    assert run_final.matched_search(railway, weather)
    assert not run_final.matched_search(railway, {"search": {**railway["search"], "n_configs": 8}})


def test_matched_features_by_arm():
    assert run_final.matched_features(RAILWAY, arm_features("forecast"), "forecast")
    assert not run_final.matched_features(RAILWAY, arm_features("weather"), "forecast")
    assert run_final.matched_features(RAILWAY, arm_features("weather_forecast"), "weather_forecast")
    left = run_final.weather_variant_columns("weather", "1h", "drop_temperature")
    assert left and not any("temp" in column for column in left)
    dropped = arm_features("weather", sorted(left))
    assert not run_final.matched_features(RAILWAY, dropped, "weather")
    assert run_final.matched_features(RAILWAY, dropped, "weather", weather_columns=left)
    # The recorded outcome must explain exactly which columns are missing (review of PR #19).
    other = run_final.weather_variant_columns("weather", "1h", "drop_wind")
    assert not run_final.matched_features(RAILWAY, dropped, "weather", weather_columns=other)
    changed_railway = {**dropped, "categorical": []}
    assert not run_final.matched_features(RAILWAY, changed_railway, "weather", weather_columns=left)


def test_weather_variant_columns_follow_the_weather_stage():
    for arm in ("weather", "forecast", "weather_forecast"):
        assert run_final.weather_variant_columns(arm, "1h", "all_weather") == run_final.arm_weather_columns(arm)
        assert run_final.weather_variant_columns(arm, "1h", "no_weather") == set()
    both = run_final.weather_variant_columns("weather_forecast", "1h", "drop_forecast_wind")
    assert set(WEATHER) <= both and set(FORECAST) - both and both < run_final.arm_weather_columns("weather_forecast")
    with pytest.raises(ValueError, match="unknown weather variant"):
        run_final.weather_variant_columns("weather", "1h", "drop_forecast_wind")
    # heat or extreme weather alone: one weather group, so the step keeps it or drops it (step 11.3)
    assert run_final.weather_variant_columns("heat", "1h", "all_weather") == {HEAT_LOG}
    assert run_final.weather_variant_columns("extreme_weather", "24h", "no_weather") == set()
    with pytest.raises(ValueError, match="unknown weather variant"):
        run_final.weather_variant_columns("heat", "1h", "drop_heat")
    # a forecast combination has five groups: the four forecast groups and the column
    assert run_final.weather_variant_columns("forecast_heat", "1h", "drop_heat") == set(FORECAST)
    left = run_final.weather_variant_columns("forecast_extreme_weather", "1h", "drop_forecast_wind")
    assert EXTREME_LOG in left and left < {*FORECAST, EXTREME_LOG}


def save_scored_run(results, model, task, arm, score, *, features=None, n_configs=20):
    flags = run_final.arm_flags(arm)
    search = {"n_configs": n_configs, "selection": "inner mean"}
    if any(flags.values()):
        search["weather_selection"] = "all, none or one group dropped"  # the weather selection step of step 0.8
    out = results / f"advanced_0_8_{model}_{arm}" / "20261124-000000"
    out.mkdir(parents=True)
    config = {"step": "0.8", "model": model, "task": task, "evaluation": "nested", "variant": "auto_groups",
              **flags, "search": search,
              "features": {pt: features or arm_features(arm) for pt in PREDICTION_TIMES}}
    (out / "config.json").write_text(json.dumps(config))
    pd.DataFrame({"prediction_time": PREDICTION_TIMES, f"{SCORE[task]}_mean": score}).to_csv(
        out / "summary.csv", index=False)


def test_choose_finalists_ranks_matched_eight_arm_pipelines_by_railway_score(tmp_path):
    def pipeline(model, task, railway_score, **overrides):
        for arm in run_final.ARMS:
            save_scored_run(tmp_path, model, task, arm, railway_score if arm == "railway" else 0.0,
                            **overrides.get(arm, {}))
    pipeline("lightgbm", "delay", 2.0)  # weather selection step recorded with weather only
    pipeline("xgboost", "delay", 3.0)
    pipeline("extra_trees", "delay", 1.0, forecast={"features": arm_features("weather")})  # wrong columns
    for arm in run_final.ARMS:  # no forecast feature set: not a candidate
        if arm != "forecast":
            save_scored_run(tmp_path, "catboost", "delay", arm, 0.5)
    pipeline("random_forest", "delay", 0.2, heat={"features": arm_features("railway")})  # heat column missing
    pipeline("lightgbm_classifier", "severity", 0.4)
    pipeline("xgboost_classifier", "severity", 0.3, forecast={"n_configs": 8})  # different budget
    chosen = {(task, pt): {arm: config["model"] for arm, (_, config, _) in pair.items()}
              for task, pt, pair in run_final.choose_finalists(tmp_path)}
    assert set(chosen) == {(task, pt) for task in SCORE for pt in PREDICTION_TIMES}
    for (task, _), models in chosen.items():
        assert models == dict.fromkeys(run_final.ARMS, "lightgbm" if task == "delay" else "lightgbm_classifier")


def registration(edit=None):
    finalists = []
    for task in SCORE:
        for pt in PREDICTION_TIMES:
            for arm in run_final.ARMS:
                spec = {"task": task, "prediction_time": pt, **run_final.arm_flags(arm),
                        "model": "lightgbm", "step": "0.8", "variant": "all_groups", "calendar": None,
                        "features": arm_features(arm), "tuning_policy": {"method": "five CV week folds",
                                                                          "config_id": len(finalists)}}
                if edit:
                    edit(spec, arm)
                finalists.append(spec)
    return {"finalists": finalists}


def test_registry_has_eight_matched_arms_per_slot():
    run_final.validate_registry(registration())
    assert len(registration()["finalists"]) == 80
    for dropped in ("forecast", "heat", "extreme_weather"):
        missing = registration()
        missing["finalists"] = [spec for spec in missing["finalists"] if not spec[dropped]]
        with pytest.raises(ValueError, match="all eight feature sets"):
            run_final.validate_registry(missing)
    # a registration of the second evaluation (four feature sets, no heat keys) is refused
    old = registration()
    old["finalists"] = [{key: value for key, value in spec.items() if key not in ("heat", "extreme_weather")}
                        for spec in old["finalists"] if not spec["heat"] and not spec["extreme_weather"]]
    with pytest.raises(ValueError, match="all eight feature sets"):
        run_final.validate_registry(old)

    def without_column(spec, arm):
        if arm == "heat" and spec["prediction_time"] == "6h":
            spec["features"] = arm_features("railway")  # the heat column is missing without a recorded reason
    with pytest.raises(ValueError, match="unmatched heat comparison"):
        run_final.validate_registry(registration(without_column))

    def dropped_by_the_selection_step(spec, arm):
        without_column(spec, arm)
        if arm == "heat" and spec["prediction_time"] == "6h":
            spec["weather_variant"] = "no_weather"
    run_final.validate_registry(registration(dropped_by_the_selection_step))

    def other_model(spec, arm):
        if arm == "forecast" and spec["prediction_time"] == "1h":
            spec["model"] = "xgboost"
    with pytest.raises(ValueError, match="unmatched forecast comparison"):
        run_final.validate_registry(registration(other_model))


def test_registry_allows_fewer_weather_columns_only_as_the_weather_stage_recorded():
    def dropped(spec, arm, record="drop_forecast_wind"):
        if arm == "weather_forecast":
            left = run_final.weather_variant_columns(arm, spec["prediction_time"], "drop_forecast_wind")
            spec["features"] = arm_features(arm, sorted(left))
            if record:
                spec["weather_variant"] = record
    run_final.validate_registry(registration(dropped))
    for record in (None, "all_weather", "drop_forecast_snow"):
        with pytest.raises(ValueError, match="unmatched weather_forecast comparison"):
            run_final.validate_registry(registration(lambda spec, arm: dropped(spec, arm, record)))


def test_registration_runs_the_weather_stage_in_weather_arms_only(tmp_path, monkeypatch):
    allow_registration(tmp_path, monkeypatch)
    monkeypatch.setattr(run_final, "extreme_weather_audit", lambda inputs: None)
    monkeypatch.setattr(run_final, "validate_registry", lambda registration: None)  # one slot only here
    monkeypatch.setattr(run_final, "git_commit", lambda: "test-revision")
    monkeypatch.setattr(run_final, "runtime_versions", lambda: {"python": "test"})
    monkeypatch.setattr(run_final, "evaluation_fingerprints", lambda *args, **kwargs: {"cv": "frozen"})
    monkeypatch.setattr(run_final, "tune_finalist", lambda spec, config, inputs: {
        "params": {}, "tuning_policy": {"method": "test CV"}})
    loaded = []
    monkeypatch.setattr(run_final, "load_advanced_rows",
                        lambda pt, **options: loaded.append(run_final.arm_name(options)))
    screened = []

    def select(rows, pt, task, variants, configs, splits):
        screened.append(list(variants))
        return next((choice for choice in ("all_groups", "drop_temperature", "drop_forecast_wind")
                     if choice in variants), "no_weather")
    monkeypatch.setattr(run_final, "select_feature_variant", select)
    pair = {}
    for arm in run_final.ARMS:
        config = {"model": "lightgbm", "task": "delay", **run_final.arm_flags(arm),
                  "step": "0.8", "variant": "auto_groups", "features": {"1h": arm_features(arm)}}
        scores = pd.DataFrame({"rmse_mean": [1.0]}, index=pd.Index(["1h"], name="prediction_time"))
        pair[arm] = (tmp_path / "results" / arm, config, scores)
    monkeypatch.setattr(run_final, "choose_finalists", lambda path: iter([("delay", "1h", pair)]))
    registry = tmp_path / "finalists.json"
    run_final.register(tmp_path / "results", tmp_path, registry)

    # the railway groups are chosen on the railway-only rows, then each weather version loads its own rows
    assert loaded == list(run_final.ARMS)
    assert screened[0][0] == "base" and "all_groups" in screened[0]  # railway candidates, railway-only feature set
    assert all(variants[:2] == ["all_weather", "no_weather"] for variants in screened[1:])
    # heat or extreme weather alone: keep the column or drop it, nothing else
    assert screened[4] == screened[5] == ["all_weather", "no_weather"]
    assert "drop_heat" in screened[6] and "drop_extreme_weather" in screened[7]
    finalists = json.loads(registry.read_text())["finalists"]
    assert [run_final.arm_name(spec) for spec in finalists] == list(run_final.ARMS)
    assert [spec.get("weather_variant") for spec in finalists] == [
        None, "drop_temperature", "drop_forecast_wind", "drop_temperature", "no_weather", "no_weather",
        "drop_forecast_wind", "drop_forecast_wind"]
    assert HEAT_LOG not in finalists[4]["features"]["numeric"]  # dropped by the selection step
    assert HEAT_LOG in finalists[6]["features"]["numeric"]
    assert {spec["variant"] for spec in finalists} == {"all_groups"}
    weather = finalists[1]["features"]["numeric"]
    assert not any("temp" in column for column in weather if column in WEATHER)


def test_fingerprints_include_forecast_inputs_when_registered(tmp_path, monkeypatch):
    monkeypatch.setattr(run_final, "source_fingerprints", lambda path: {})
    monkeypatch.setattr(run_final, "fingerprint_files", lambda paths: dict.fromkeys(paths, "x"))
    spec = {"features": RAILWAY, "forecast": True}
    names = run_final.evaluation_fingerprints({"finalists": [spec]}, tmp_path)
    assert "advanced/forecast_weather_holdout.parquet" in names
    names = run_final.evaluation_fingerprints({"finalists": [{**spec, "forecast": False}]}, tmp_path)
    assert not any("forecast" in name for name in names)


def test_holdout_scoring_writes_sixteen_contrasts_and_the_baselines(tmp_path, monkeypatch):
    finalists = registration()["finalists"]
    for index, spec in enumerate(finalists):
        arm = tmp_path / "_arms" / str(index)
        arm.mkdir(parents=True)
        (arm / "score.json").write_text(json.dumps({"fold": 0, "rmse": 1.0}))
        (arm / "environment.json").write_text(json.dumps({"interpreter": "python"}))
        prediction = pd.DataFrame({"prediction_time": [spec["prediction_time"]],
                                   "arm": [run_final.arm_name(spec)]})
        prediction.to_parquet(arm / "predictions.parquet", index=False)
        pd.DataFrame({"feature": ["a"], "mean_abs_shap": [1.0]}).to_parquet(arm / "shap.parquet", index=False)
        if run_final.arm_name(spec) == "weather":
            pd.DataFrame({"journey": [index]}).to_parquet(arm / "metadata.parquet", index=False)
    pairs = []
    monkeypatch.setattr(run_final, "paired_bootstrap_ci", lambda left, right, task: pairs.append(
        (task, right["arm"].iloc[0], left["arm"].iloc[0])) or pd.DataFrame({"delta": [0.0]}))
    monkeypatch.setattr(run_final, "paired_error_table", lambda *args, **kwargs: pd.DataFrame({"n": [1]}))
    monkeypatch.setattr(run_final, "calibration_reliability", lambda frame: pd.DataFrame({"bin": [0]}))
    monkeypatch.setattr(run_final, "example_risk_trajectories", lambda frame: pd.DataFrame({"journey": [0]}))
    baselines = []
    monkeypatch.setattr(run_final, "baseline_scores", lambda task, scored: baselines.append(
        (task, scored["arm"].iloc[0])) or [{"task": task, "model": "baseline"}])
    import result_plots
    monkeypatch.setattr(result_plots, "calibration_plot", lambda tables, path: path.write_text(",".join(tables)))
    monkeypatch.setattr(result_plots, "risk_plot", lambda tables, path: path.write_text(",".join(tables)))
    run_final.run_final_arms({"finalists": finalists}, tmp_path / "registry.json", tmp_path, tmp_path, None)

    assert pairs == [(task, *contrast) for task in SCORE for contrast in run_final.CONTRASTS]
    assert len(pairs) == 32
    assert baselines == [(task, "railway") for task in SCORE]  # scored on the rows of the railway-only models
    assert pd.read_csv(tmp_path / "references.csv")["task"].tolist() == list(SCORE)
    assert not (tmp_path / "reproduction.csv").exists()  # the scoring step alone; evaluate checks the archive
    for task in SCORE:
        assert (tmp_path / f"{task}_weather.csv").is_file()  # first-evaluation name kept
        assert (tmp_path / f"{task}_errors.csv").is_file()
        for candidate, reference in run_final.CONTRASTS[1:]:
            assert (tmp_path / f"{task}_{candidate}_vs_{reference}.csv").is_file()
            assert (tmp_path / f"{task}_{candidate}_vs_{reference}_errors.csv").is_file()
        for arm in run_final.ARMS:
            assert (tmp_path / f"{task}_{arm}.parquet").is_file()
    assert (tmp_path / "calibration.svg").read_text() == ",".join(run_final.ARMS)
    scores = pd.read_csv(tmp_path / "scores.csv")
    assert scores.groupby("arm").size().to_dict() == dict.fromkeys(run_final.ARMS, 2 * len(PREDICTION_TIMES))


def test_registration_waits_for_the_steps_of_the_final_round(tmp_path, monkeypatch):
    monkeypatch.setattr(run_final, "HERE", tmp_path)
    monkeypatch.setattr(run_final, "extreme_weather_audit", lambda inputs: (_ for _ in ()).throw(
        PermissionError("reached the audit of the inputs")))
    changed = []
    monkeypatch.setattr(run_final, "uncommitted_changes", lambda: "\n".join(changed))
    rows = {"3.1": "done", "10.7": "todo", **dict.fromkeys(run_final.FINAL_ROUND, "done"),
            "11.8": "todo", "11.9": "running", "11.10": "todo", "11.11": "todo"}

    def plan(**status):
        (tmp_path / "PLAN.md").write_text("\n".join(
            f"| {step} | **Step:** text | S | {state} |" for step, state in {**rows, **status}.items() if state))

    def refused(message):
        with pytest.raises(PermissionError, match=message):
            run_final.register(tmp_path, tmp_path, tmp_path / "finalists.json")
    plan()
    refused("finish the CV plan before registering finalists: 11.8, 11.9")
    plan(**{"3.1": "todo", "11.8": "done", "11.9": "done"})
    refused("finish the CV plan before registering finalists: 3.1$")
    # a step of the final round that the plan does not list, or lists as dropped, is not done
    plan(**{"11.5": "", "11.8": "done", "11.9": "done"})
    refused("finish the CV plan before registering finalists: 11.5$")
    plan(**{"11.6": "dropped", "11.8": "done", "11.9": "done"})
    refused("finish the CV plan before registering finalists: 11.6$")
    # 10.7 (analysis on the predictions), 11.10 and 11.11 come after the registration and do not block it
    plan(**{"11.8": "done", "11.9": "done"})
    refused("write the tables of steps 11.8 and 11.9 first: feature_impact.csv, phase11_comparisons.csv")
    for name in run_final.CV_TABLES:
        (tmp_path / name).write_text("table")
    changed.append(" M advanced_modeling/run_final.py")
    refused("commit the code, the plan and the CV results before registering:\n M advanced_modeling/run_final.py")
    changed.clear()
    refused("reached the audit of the inputs")


def test_uncommitted_changes_lists_what_git_lists():
    # the real repository: a string of git's short status lines, empty when everything is committed
    listed = run_final.uncommitted_changes()
    assert isinstance(listed, str) and all(len(line) > 3 for line in listed.splitlines())


def test_registration_refuses_cv_inputs_that_change_while_it_runs(tmp_path, monkeypatch):
    results = allow_registration(tmp_path, monkeypatch)
    monkeypatch.setattr(run_final, "extreme_weather_audit", lambda inputs: None)
    monkeypatch.setattr(run_final, "validate_registry", lambda registration: None)
    monkeypatch.setattr(run_final, "git_commit", lambda: "test-revision")
    monkeypatch.setattr(run_final, "runtime_versions", lambda: {"python": "test"})
    monkeypatch.setattr(run_final, "tune_finalist", lambda spec, config, inputs: {
        "params": {}, "tuning_policy": {"method": "test CV"}})
    pair = {}
    for arm in run_final.ARMS:
        config = {"model": "lightgbm", "task": "delay", **run_final.arm_flags(arm), "step": "0.8",
                  "features": {"24h": arm_features(arm)}}
        scores = pd.DataFrame({"rmse_mean": [1.0]}, index=pd.Index(["24h"], name="prediction_time"))
        pair[arm] = (results / arm, config, scores)
    monkeypatch.setattr(run_final, "choose_finalists", lambda path: iter([("delay", "24h", pair)]))
    name = "advanced/reliability_cv.parquet"

    def register(before, after, registered, **others):
        states = iter([before, after])
        monkeypatch.setattr(run_final, "development_state", lambda results, inputs: {
            name: next(states), "commit": "abc", "results/feature_impact.csv": "table", **others})
        monkeypatch.setattr(run_final, "evaluation_fingerprints", lambda *args, **kwargs: {name: registered})
        run_final.register(results, tmp_path, tmp_path / "finalists.json")
    # replaced while the selection ran: some choices read the earlier file. The refusal names the file
    with pytest.raises(PermissionError, match="changed during registration: advanced/reliability_cv.parquet$"):
        register("first", "second", "second")
    # replaced and put back: the checksum taken after the selection is not the one from before it
    with pytest.raises(PermissionError, match="changed during registration: advanced/reliability_cv.parquet$"):
        register("first", "first", "second")
    assert not (tmp_path / "finalists.json").exists()
    register("first", "first", "first")
    registered = json.loads((tmp_path / "finalists.json").read_text())
    assert registered["development_fingerprints"] == {name: "first"}
    # the registration holds the checksums of the CV results that the ranking read
    assert registered["result_fingerprints"] == {"results/feature_impact.csv": "table"}
    assert not list(tmp_path.glob("finalists.json.*"))  # written complete, no temporary file left


def test_registration_reads_the_cv_results_of_the_repository_only(tmp_path, monkeypatch):
    here = tmp_path / "frankfurt_munich" / "advanced_modeling"
    here.mkdir(parents=True)
    results = allow_registration(here, monkeypatch, results=tmp_path / "elsewhere")
    with pytest.raises(PermissionError, match="register from the committed CV results in the repository"):
        run_final.register(results, tmp_path, here / "finalists.json")


def test_ranking_fingerprints_cover_every_candidate_and_the_tables(tmp_path):
    for model in ("lightgbm", "xgboost"):
        for arm in run_final.ARMS:
            save_run(tmp_path, f"{model}_{arm}", model=model, **run_final.arm_flags(arm),
                     features={"1h": arm_features(arm)})
    save_run(tmp_path, "svr_railway", model="svr", **run_final.arm_flags("railway"), features={"1h": RAILWAY})
    with pytest.raises(FileNotFoundError):  # a table of step 11.8 or 11.9 is missing: no silent omission
        run_final.ranking_fingerprints(tmp_path)
    for name in run_final.CV_TABLES:
        (tmp_path / name).write_text("table")
    listed = run_final.ranking_fingerprints(tmp_path)
    runs = {name.split("/")[1] for name in listed if name.count("/") > 1}
    # both pipelines with all eight feature sets, the losing one too; not the run without the eight
    assert runs == {f"advanced_0_8_{model}_{arm}" for model in ("lightgbm", "xgboost") for arm in run_final.ARMS}
    assert len(listed) == 2 * 8 * 2 + 2
    assert {name.rsplit("/", 1)[1] for name in listed if name.count("/") > 1} == {"config.json", "summary.csv"}
    summary = tmp_path / "advanced_0_8_xgboost_heat" / "20261124-000000" / "summary.csv"
    summary.write_text(summary.read_text().replace("1.0", "0.9"))
    changed = run_final.ranking_fingerprints(tmp_path)
    assert [name for name in listed if listed[name] != changed[name]] == [
        "results/advanced_0_8_xgboost_heat/20261124-000000/summary.csv"]


def test_registration_needs_the_cv_columns_built_with_the_committed_weights(tmp_path, monkeypatch):
    weights = tmp_path / "extreme_weather_weights.json"
    weights.write_text("weights")
    monkeypatch.setattr(run_final, "EXTREME_WEIGHTS", weights)
    with pytest.raises(PermissionError, match="build the heat and extreme-weather CV inputs first"):
        run_final.extreme_weather_audit(tmp_path)
    columns = tmp_path / "extreme_weather_cv.parquet"
    columns.write_bytes(b"columns")
    audit = build_audit(tmp_path, monkeypatch, "cv")
    run_final.extreme_weather_audit(tmp_path)
    # an audit of the builder before 2 December 2026 does not name what the columns were built from
    for missing in ("inputs_sha256", "weather_tables_sha256"):
        old = {key: value for key, value in audit.items() if key != missing}
        (tmp_path / "extreme_weather_cv_audit.json").write_text(json.dumps(old))
        with pytest.raises(PermissionError, match="was not built from the prediction rows|does not name its weather"):
            run_final.extreme_weather_audit(tmp_path)
    (tmp_path / "extreme_weather_cv_audit.json").write_text(json.dumps(audit))
    weights.write_text("other weights")
    with pytest.raises(PermissionError, match="is not the weights file"):
        run_final.extreme_weather_audit(tmp_path)
    weights.write_text("weights")
    columns.write_bytes(b"other columns")
    with pytest.raises(PermissionError, match="is not the column file"):
        run_final.extreme_weather_audit(tmp_path)


def build_audit(folder, monkeypatch, split, tables="tables"):
    """The audit that build_extreme_weather.py writes for the files in `folder` (weights "weights", columns
    "columns"), with made-up row files in place of the data."""
    monkeypatch.setattr(run_final, "DATA", folder)
    for path in run_final.extreme_weather_inputs(folder, split).values():
        if not path.exists():
            path.write_bytes(f"rows of {path.name}".encode())
    audit = {"weights_sha256": run_final.checksum(b"weights"), "output_sha256": run_final.checksum(b"columns"),
             "inputs_sha256": run_final.fingerprint_files(run_final.extreme_weather_inputs(folder, split)),
             "weather_tables_sha256": tables}
    (folder / f"extreme_weather_{split}_audit.json").write_text(json.dumps(audit))
    return audit


def test_baselines_use_the_cv_labels_only_and_the_rows_of_the_finalists(monkeypatch):
    train = pd.DataFrame({"arrival_delay_min": [10.0, 30.0, None],
                          "severity_class": ["normal", "minor", "canceled"]})
    monkeypatch.setattr(run_final, "load_rows", lambda prediction_time: train)
    from cv import PROBA_COLUMNS
    from metrics import CLASSES
    scored = pd.DataFrame({"journey_id": range(2 * len(PREDICTION_TIMES)),
                           TIME_COLUMN: pd.Timestamp("2026-01-05 10:00"),
                           "prediction_time": [pt for pt in PREDICTION_TIMES for _ in range(2)],
                           "arrival_delay_min": [20.0, 24.0] * len(PREDICTION_TIMES),
                           "predicted_delay": 0.0})
    delay = run_final.baseline_scores("delay", scored)
    assert [row["model"] for row in delay] == ["training_mean"] * len(PREDICTION_TIMES)
    # the training mean of the two completed CV journeys is 20: errors 0 and 4
    assert all(row["rmse"] == pytest.approx(8 ** 0.5) and row["train_rows"] == 2 and row["validation_rows"] == 2
               for row in delay)
    labels = pd.DataFrame({"severity_class": list(CLASSES) * 5})
    monkeypatch.setattr(run_final, "load_rows", lambda prediction_time: labels)
    scored = scored.drop(columns=["arrival_delay_min", "predicted_delay"]).assign(severity_class=CLASSES[0])
    scored[PROBA_COLUMNS] = 0.25
    severity = run_final.baseline_scores("severity", scored)
    assert all(row["model"] == "class_shares" and row["log_loss"] == pytest.approx(-np.log(1 / len(CLASSES)))
               for row in severity)


def test_reproduction_check_compares_the_four_earlier_feature_sets():
    def listed(params, arms):
        return {"finalists": [{"task": "delay", "prediction_time": "24h", **run_final.arm_flags(arm),
                               "model": "lightgbm", "step": "0.8", "variant": "all_groups", "calendar": None,
                               "features": arm_features(arm), "params": params.get(arm, {"n": 1})}
                              for arm in arms]}

    def scores(values):
        return pd.DataFrame({"task": "delay", "prediction_time": "24h", "arm": list(values),
                             "rmse": list(values.values())})
    earlier = list(run_final.ARMS)[:4]
    before = listed({}, earlier)
    for spec in before["finalists"]:  # the second registration has no heat keys
        del spec["heat"], spec["extreme_weather"]
    now = listed({"forecast": {"n": 2}}, run_final.ARMS)
    now["finalists"][1]["features"]["numeric"].reverse()  # the same columns in another order: the same model
    table = run_final.reproduction_check(
        now, scores(dict.fromkeys(run_final.ARMS, 25.0) | {"weather": 25.5}), before,
        scores(dict.fromkeys(earlier, 25.0)))
    assert table["arm"].tolist() == earlier
    assert table["same_model"].tolist() == [True, True, False, True]
    assert table["difference"].tolist() == pytest.approx([0.0, 0.5, 0.0, 0.0])


def second_evaluation(results, arms=None, **changed):
    """A second evaluation's archive in a test folder: registration, scores and input checksums."""
    arms = list(run_final.ARMS)[:4] if arms is None else arms
    archive = results / run_final.PREVIOUS_EVALUATION
    archive.mkdir(parents=True)
    finalists = [spec for spec in registration()["finalists"] if run_final.arm_name(spec) in arms]
    (archive / "registration.json").write_text(json.dumps({"finalists": finalists}))
    scores = pd.DataFrame([{"task": spec["task"], "prediction_time": spec["prediction_time"],
                            "arm": run_final.arm_name(spec), run_final.SCORE[spec["task"]]: 1.0}
                           for spec in finalists])
    scores.to_csv(archive / "scores.csv", index=False)
    (archive / "provenance.json").write_text(json.dumps({"data/journeys_holdout.parquet": "rows", **changed}))
    return archive


def test_the_second_evaluation_is_checked_before_any_model_is_scored(tmp_path):
    with pytest.raises(PermissionError, match="the files of the second evaluation are missing"):
        run_final.previous_evaluation(tmp_path, registration())
    archive = second_evaluation(tmp_path)
    previous = run_final.previous_evaluation(tmp_path, registration())
    assert len(previous["registration"]["finalists"]) == len(previous["scores"]) == 40
    assert previous["provenance"] == {"data/journeys_holdout.parquet": "rows"}
    scores = pd.read_csv(archive / "scores.csv")
    scores.iloc[1:].to_csv(archive / "scores.csv", index=False)  # one model has no score
    with pytest.raises(PermissionError, match="no single score for delay, 24h, railway"):
        run_final.previous_evaluation(tmp_path, registration())
    scores.assign(rmse=scores["rmse"].where(scores.index != 3)).to_csv(archive / "scores.csv", index=False)
    with pytest.raises(PermissionError, match="no single score for delay, 24h, weather_forecast"):
        run_final.previous_evaluation(tmp_path, registration())
    scores.to_csv(archive / "scores.csv", index=False)
    run_final.previous_evaluation(tmp_path, registration())
    # an archive with fewer models than the 40, or a model without its columns, is refused before scoring
    complete = json.loads((archive / "registration.json").read_text())
    railway = [spec for spec in complete["finalists"] if run_final.arm_name(spec) == "railway"]
    (archive / "registration.json").write_text(json.dumps({"finalists": railway}))
    with pytest.raises(PermissionError, match="must hold the 40 models of the four earlier feature sets"):
        run_final.previous_evaluation(tmp_path, registration())
    without = [{key: value for key, value in spec.items() if key != "features"} if index == 5 else spec
               for index, spec in enumerate(complete["finalists"])]
    (archive / "registration.json").write_text(json.dumps({"finalists": without}))
    with pytest.raises(PermissionError, match="does not list the columns of"):
        run_final.previous_evaluation(tmp_path, registration())
    numeric_only = [{**spec, "features": {"numeric": spec["features"]["numeric"]}} if index == 5 else spec
                    for index, spec in enumerate(complete["finalists"])]
    (archive / "registration.json").write_text(json.dumps({"finalists": numeric_only}))
    with pytest.raises(PermissionError, match="does not list the columns of"):
        run_final.previous_evaluation(tmp_path, registration())
    not_a_list = [{**spec, "features": {**spec["features"], "unused": None}} if index == 5 else spec
                  for index, spec in enumerate(complete["finalists"])]
    (archive / "registration.json").write_text(json.dumps({"finalists": not_a_list}))
    with pytest.raises(PermissionError, match="does not list the columns of"):
        run_final.previous_evaluation(tmp_path, registration())
    (archive / "registration.json").write_text(json.dumps(complete))
    (archive / "provenance.json").unlink()
    with pytest.raises(PermissionError, match="the files of the second evaluation are missing"):
        run_final.previous_evaluation(tmp_path, registration())


def test_holdout_inputs_must_be_those_of_the_second_evaluation_and_of_the_build_audit(tmp_path, monkeypatch):
    weights = tmp_path / "extreme_weather_weights.json"
    weights.write_text("weights")
    monkeypatch.setattr(run_final, "EXTREME_WEIGHTS", weights)
    previous = {"data/journeys_holdout.parquet": "rows", "advanced/weather_holdout.parquet": "weather",
                "source/advanced_modeling/run_final.py": "old code"}
    now = {**previous, "source/advanced_modeling/run_final.py": "new code", "advanced/weather_cv.parquet": "cv"}
    run_final.check_holdout_inputs(now, tmp_path, previous)  # code may differ, the hold-out inputs may not
    with pytest.raises(PermissionError, match="differ from the second evaluation: advanced/weather_holdout.parquet"):
        run_final.check_holdout_inputs({**now, "advanced/weather_holdout.parquet": "rebuilt"}, tmp_path, previous)
    # a hold-out input that the second evaluation does not list is refused too, whatever its content
    unlisted = {name: digest for name, digest in previous.items() if name != "data/journeys_holdout.parquet"}
    with pytest.raises(PermissionError, match="differ from the second evaluation: data/journeys_holdout.parquet"):
        run_final.check_holdout_inputs(now, tmp_path, unlisted)
    # the heat and extreme-weather columns are new: they must be the file that their own build audit names
    now["advanced/extreme_weather_holdout.parquet"] = "columns"
    with pytest.raises(PermissionError, match="build the heat and extreme-weather hold-out inputs first"):
        run_final.check_holdout_inputs(now, tmp_path, previous)
    columns = tmp_path / "extreme_weather_holdout.parquet"
    columns.write_bytes(b"columns")
    build_audit(tmp_path, monkeypatch, "cv")
    audit = build_audit(tmp_path, monkeypatch, "holdout")
    run_final.check_holdout_inputs(now, tmp_path, previous)
    # right weights and row keys, but built from another timetable, or from other weather tables than the CV columns
    timetable = tmp_path / "timetable_holdout.parquet"
    built_from = timetable.read_bytes()
    timetable.write_bytes(b"another timetable")
    with pytest.raises(PermissionError, match="was not built from the prediction rows and the timetable"):
        run_final.check_holdout_inputs(now, tmp_path, previous)
    timetable.write_bytes(built_from)
    (tmp_path / "extreme_weather_holdout_audit.json").write_text(
        json.dumps({**audit, "weather_tables_sha256": "other tables"}))
    with pytest.raises(PermissionError, match="was not built from the weather tables of the CV columns"):
        run_final.check_holdout_inputs(now, tmp_path, previous)
    (tmp_path / "extreme_weather_holdout_audit.json").write_text(json.dumps(audit))
    run_final.check_holdout_inputs(now, tmp_path, previous)
    columns.write_bytes(b"columns of an earlier build")  # same rows and names, other weights
    with pytest.raises(PermissionError, match="is not the column file"):
        run_final.check_holdout_inputs(now, tmp_path, previous)
    columns.write_bytes(b"columns")
    weights.write_text("other weights")
    with pytest.raises(PermissionError, match="is not the weights file"):
        run_final.check_holdout_inputs(now, tmp_path, previous)


def test_a_registration_is_evaluated_in_one_folder_only(tmp_path):
    registry = tmp_path / "finalists.json"
    first, other = tmp_path / "results" / "advanced_holdout", tmp_path / "elsewhere" / "advanced_holdout"
    assert run_final.evaluation_folder(registry) is None
    run_final.claim_evaluation(registry, first)
    assert run_final.evaluation_record(registry).read_text() == "results/advanced_holdout\n"  # no absolute path
    assert run_final.evaluation_folder(registry) == first.resolve()
    run_final.claim_evaluation(registry, first)  # a retry in the same folder
    with pytest.raises(PermissionError, match="not scored a second time in another folder"):
        run_final.claim_evaluation(registry, other)
    assert run_final.evaluation_folder(registry) == first.resolve()
    # a link to the registration is the same registration
    registry.write_text("{}")
    link = tmp_path / "elsewhere" / "finalists.json"
    link.parent.mkdir()
    link.symlink_to(registry)
    assert run_final.evaluation_folder(link) == first.resolve()
    with pytest.raises(PermissionError, match="not scored a second time in another folder"):
        run_final.claim_evaluation(link, other)
    assert sorted(path.name for path in tmp_path.glob("finalists.json*")) == [
        "finalists.json", "finalists.json.evaluation"]


def test_evaluation_refuses_other_packages_other_folders_and_wrong_inputs_before_scoring(tmp_path, monkeypatch):
    development = {"source/advanced_modeling/run_final.py": "code", "data/journeys_cv.parquet": "cv rows"}
    listed = {**registration(), "runtime": {"python": "registered"}, "development_fingerprints": development}
    registry = tmp_path / "finalists.json"
    registry.write_text(json.dumps(listed))
    holdout = {"data/journeys_holdout.parquet": "rows"}
    monkeypatch.setattr(run_final, "committed_registry", lambda path: listed)
    monkeypatch.setattr(run_final, "evaluation_fingerprints", lambda *args, splits=("cv", "holdout"):
                        dict(development if splits == ("cv",) else development | holdout))
    scored = []
    monkeypatch.setattr(run_final, "run_final_arms", lambda *args: scored.append(args[3]))
    results = tmp_path / "results"

    def refused(message, folder=results):
        with pytest.raises(PermissionError, match=message):
            run_final.final_evaluation(registry, folder, tmp_path)
        assert not scored
    monkeypatch.setattr(run_final, "runtime_versions", lambda: {"python": "upgraded"})
    refused("the installed packages differ from those of the registration")
    monkeypatch.setattr(run_final, "runtime_versions", lambda: {"python": "registered"})
    refused("the files of the second evaluation are missing")
    assert not (results / "advanced_holdout").exists()
    archive = second_evaluation(results)
    holdout["data/journeys_holdout.parquet"] = "other rows"
    refused("hold-out inputs differ from the second evaluation: data/journeys_holdout.parquet")
    # a refusal leaves nothing behind: no folder, and no record that would tie the registration to this folder
    assert not (results / "advanced_holdout").exists() and run_final.evaluation_folder(registry) is None
    holdout["data/journeys_holdout.parquet"] = "rows"
    # a folder that holds another registration is refused before the registration is tied to it
    manifest = results / "advanced_holdout" / "registration.json"
    manifest.parent.mkdir()
    manifest.write_text("another registration")
    refused("evaluation directory has a different registration")
    assert run_final.evaluation_folder(registry) is None and manifest.read_text() == "another registration"
    manifest.unlink()
    run_final.final_evaluation(registry, results, tmp_path)
    assert scored == [results / "advanced_holdout"]
    scored.clear()
    assert manifest.read_bytes() == registry.read_bytes()
    assert sorted(path.name for path in manifest.parent.iterdir()) == ["provenance.json", "registration.json"]
    # a retry (the evaluation above did not complete) leaves the manifest in place
    written = manifest.stat().st_mtime_ns
    run_final.final_evaluation(registry, results, tmp_path)
    assert scored == [results / "advanced_holdout"] and manifest.stat().st_mtime_ns == written
    scored.clear()
    # the same registration with another --results-dir: the completion marker there is missing, the record is not
    other = tmp_path / "other"
    second_evaluation(other)
    refused("not scored a second time in another folder", other)
    assert archive.is_dir() and not (other / "advanced_holdout" / "provenance.json").exists()


def test_scoring_step_runs_unmocked_on_real_cv_rows(tmp_path):
    """Everything after the fits of the third evaluation, with nothing replaced: the 32 interval files, the
    error tables, calibration, plots, the baselines and the comparison with the real second evaluation. The rows
    are CV rows with made-up predictions; no hold-out file is read (review of 2 December 2026: a failure here
    during the real evaluation could not be fixed without changing the registered code)."""
    import shutil

    from advanced_data import ADVANCED, ADVANCED_RESULTS, load_advanced_rows, read_inputs
    from cv import TARGETS, score_fold
    from data import ROW_KEY, merge_inputs
    from representations import extreme_weather

    archive = ADVANCED_RESULTS / run_final.PREVIOUS_EVALUATION
    if not (ADVANCED / "timetable_cv.parquet").is_file() or not (archive / "scores.csv").is_file():
        pytest.skip("needs the CV inputs and the files of the second evaluation")
    output = tmp_path / "advanced_holdout"
    (tmp_path / run_final.PREVIOUS_EVALUATION).mkdir()
    for name in ("registration.json", "scores.csv", "provenance.json"):
        shutil.copy(archive / name, tmp_path / run_final.PREVIOUS_EVALUATION / name)
    listed = registration()
    previous = run_final.previous_evaluation(tmp_path, listed)
    rng = np.random.default_rng(0)
    rows = {}
    for prediction_time in PREDICTION_TIMES:
        frame = load_advanced_rows(prediction_time, weather=True)
        rows[prediction_time] = frame[frame[TIME_COLUMN] >= frame[TIME_COLUMN].quantile(0.8)]  # about 19 weeks
    timetable = read_inputs(ADVANCED / "timetable_cv.parquet", ("weather_branch",))
    for index, spec in enumerate(listed["finalists"]):
        task, prediction_time, arm = spec["task"], spec["prediction_time"], run_final.arm_name(spec)
        folder = output / "_arms" / str(index)
        folder.mkdir(parents=True)
        frame = rows[prediction_time]
        labelled = frame[frame[TARGETS[task]].notna()]
        made_up = (rng.dirichlet(np.ones(4), size=len(labelled)) if task == "severity"
                   else rng.normal(20, 5, len(labelled)))
        score, prediction = score_fold(labelled, prediction_time, 0, task, 100, made_up)
        prediction.drop(columns="fold").to_parquet(folder / "predictions.parquet", index=False)
        pd.DataFrame({"feature": ["a"], "mean_abs_shap": [1.0]}).assign(
            task=task, prediction_time=prediction_time, arm=arm).to_parquet(folder / "shap.parquet", index=False)
        if arm == "weather":  # as score_registered_arm writes it, from all rows of the prediction time
            metadata = merge_inputs(frame[[*ROW_KEY, TIME_COLUMN, "severity_class"]], timetable)
            flags = extreme_weather(frame).filter(regex=r"^weather_(heat|gust|snow|heavy_rain)$")
            metadata.join(flags).drop(columns="predicted_at").to_parquet(folder / "metadata.parquet", index=False)
        (folder / "environment.json").write_text(json.dumps({"interpreter": "test"}))
        (folder / "score.json").write_text(json.dumps(score))
    run_final.run_final_arms(listed, tmp_path / "finalists.json", ADVANCED, output, None, previous)

    assert (output / "completed.txt").is_file() and not (output / "_arms").exists()
    for task in SCORE:
        for candidate, reference in run_final.CONTRASTS:
            name = "weather" if (candidate, reference) == ("weather", "railway") else f"{candidate}_vs_{reference}"
            intervals = pd.read_csv(output / f"{task}_{name}.csv")
            assert sorted(intervals["prediction_time"]) == sorted(PREDICTION_TIMES)
            assert (intervals["ci_lower"] <= intervals["ci_upper"]).all() and intervals["n_weeks"].gt(10).all()
    assert len(pd.read_csv(output / "scores.csv")) == 80
    references = pd.read_csv(output / "references.csv")
    assert references["model"].tolist() == ["training_mean"] * 5 + ["class_shares"] * 5
    assert references[["rmse", "log_loss"]].notna().sum(axis=1).eq(1).all()
    reproduction = pd.read_csv(output / "reproduction.csv")
    assert len(reproduction) == len(previous["scores"]) == 40
    assert set(reproduction["arm"]) == set(list(run_final.ARMS)[:4])
    assert reproduction["second_evaluation"].notna().all() and reproduction["third_evaluation"].notna().all()


@pytest.mark.parametrize("task", list(SCORE))
def test_worker_scores_a_model_once_and_a_retry_reads_the_saved_score(tmp_path, monkeypatch, task):
    """The process that scores one registered model, unmocked except for its rows: both splits are CV rows (the
    last fifth of the CV weeks stands in for the hold-out weeks), so no hold-out file is read. The model is a
    model of the second evaluation with observed weather. The first attempt fails after the score is saved, as
    a full disk would while the metadata is written. The retry must finish from the saved score without scoring
    the model again (review of 2 December 2026)."""
    from advanced_data import ADVANCED, ADVANCED_RESULTS, load_advanced_rows, read_inputs

    archive = ADVANCED_RESULTS / run_final.PREVIOUS_EVALUATION / "registration.json"
    if not (ADVANCED / "timetable_cv.parquet").is_file() or not archive.is_file():
        pytest.skip("needs the CV inputs and the files of the second evaluation")
    (spec,) = [spec for spec in json.loads(archive.read_text())["finalists"]
               if (spec["task"], spec["prediction_time"], run_final.arm_name(spec)) == (task, "24h", "weather")]
    listed = {"finalists": [spec]}
    registry, output = tmp_path / "finalists.json", tmp_path / "advanced_holdout"
    registry.write_text(json.dumps(listed))
    output.mkdir()
    (output / "registration.json").write_bytes(registry.read_bytes())
    (output / "provenance.json").write_text("{}")
    (output / ".evaluation.lock").write_text("token")
    monkeypatch.setenv(run_final.LOCK_TOKEN, "token")
    run_final.claim_evaluation(registry, output)
    monkeypatch.setattr(run_final, "committed_registry", lambda path: listed)
    monkeypatch.setattr(run_final, "evaluation_fingerprints", lambda *args, **kwargs: {})

    def cv_rows(prediction_time, split="cv", allow_holdout=False, **options):
        rows = load_advanced_rows(prediction_time, **options)
        last = rows[TIME_COLUMN] >= rows[TIME_COLUMN].quantile(0.8)
        return rows[last if split == "holdout" else ~last].reset_index(drop=True)
    monkeypatch.setattr(run_final, "load_advanced_rows", cv_rows)
    monkeypatch.setattr(run_final, "read_inputs",
                        lambda path, columns: read_inputs(ADVANCED / "timetable_cv.parquet", columns))
    arm = output / "_arms" / "0"

    def files():
        return sorted(str(path.relative_to(arm)) for path in arm.rglob("*") if path.is_file())
    monkeypatch.setattr(run_final, "extreme_weather", lambda rows: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run_final.score_registered_arm(registry, ADVANCED, output, 0)
    assert files() == ["scored/predictions.parquet", "scored/score.json"]  # saved together, nothing else yet
    saved = (arm / "scored" / "score.json").read_bytes(), (arm / "scored" / "predictions.parquet").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("the model was scored a second time")
    monkeypatch.undo()
    monkeypatch.setenv(run_final.LOCK_TOKEN, "token")
    monkeypatch.setattr(run_final, "committed_registry", lambda path: listed)
    monkeypatch.setattr(run_final, "evaluation_fingerprints", lambda *args, **kwargs: {})
    monkeypatch.setattr(run_final, "load_advanced_rows", cv_rows)
    monkeypatch.setattr(run_final, "read_inputs",
                        lambda path, columns: read_inputs(ADVANCED / "timetable_cv.parquet", columns))
    monkeypatch.setattr(run_final, "score_fold", forbidden)
    run_final.score_registered_arm(registry, ADVANCED, output, 0)
    assert files() == sorted(["environment.json", "metadata.parquet", "predictions.parquet", "shap.parquet",
                              "score.json", "scored/predictions.parquet", "scored/score.json"])
    assert ((arm / "scored" / "score.json").read_bytes(), (arm / "scored" / "predictions.parquet").read_bytes()) == saved
    assert (arm / "score.json").read_bytes() == saved[0] and (arm / "predictions.parquet").read_bytes() == saved[1]
    score, predictions = json.loads(saved[0]), pd.read_parquet(arm / "predictions.parquet")
    assert score["prediction_time"] == "24h" and np.isfinite(score[SCORE[task]]) and score["validation_rows"] == len(predictions)
    metadata, shap = pd.read_parquet(arm / "metadata.parquet"), pd.read_parquet(arm / "shap.parquet")
    assert len(metadata) >= len(predictions) and {"weather_branch", "weather_heat"} <= set(metadata.columns)
    assert set(shap["arm"]) == {"weather"} and set(shap["task"]) == {task} and len(shap)
    run_final.score_registered_arm(registry, ADVANCED, output, 0)  # a complete model: nothing to do
