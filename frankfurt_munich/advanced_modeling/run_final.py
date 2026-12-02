"""Register one finalist pipeline per task and horizon with eight feature sets, then score it once.

The feature sets (decisions D17 and D22, modelling plan 11.10): railway only, observed weather,
forecasts, observations plus forecasts, heat, extreme weather, forecasts plus heat, and forecasts
plus extreme weather. Only pipelines with CV results for all eight are candidates (group decisions
of 24 and 30 November 2026). The hold-out set compares 16 pairs of feature sets (CONTRASTS, modelling
plan 11.11), each with a bootstrap over whole ISO weeks that uses the same weeks for both models,
and scores class shares and the training mean as baselines on the same rows."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

import _paths  # noqa: F401  shared modelling code and dataset builders
from _paths import HERE
from advanced_data import ADVANCED, ADVANCED_RESULTS, load_advanced_rows, read_inputs
from cv import (PROBA_COLUMNS, TARGETS, class_probabilities, cross_validate,
                git_commit, runtime_versions, score_fold)
from data import DATA, PREDICTION_TIMES, ROW_KEY, TIME_COLUMN, load_rows, merge_inputs
from ensembles import FittedAverage, apply_isotonic, apply_temperature, fit_isotonic, fit_temperature
from experiment_models import DISTRIBUTION_CLASSIFIERS, DISTRIBUTIONS, MODELS
from experiment_specs import (AUTO_VARIANTS, SEARCH_CONFIGS, SOURCES, Run, nested_feature_variants,
                              weather_group_variants)
from extreme_weather_columns import EXTREME_LOG, HEAT_LOG
from features import PHASE2_GROUPS, WEATHER, feature_groups
from folds import cv_folds
from forecast_columns import FORECAST
from final_analysis import (calibration_reliability, example_risk_trajectories,
                            paired_bootstrap_ci, paired_error_table)
from group_selection import columns_for, greedy_groups, lightgbm_contributions
from build_extreme_weather import (FEATURES as EXTREME_FEATURES, WEIGHTS as EXTREME_WEIGHTS, WEIGHTS_FINGERPRINT,
                                   checksum)
from holdout_gate import REGISTRY, committed_registration, fingerprint_files, source_fingerprints
from models import make_class_shares, make_training_mean
from report_cv import run_index
from representations import REPRESENTATIONS, extreme_weather, route_representation
from sequence_inputs import SEQUENCE_COLUMN
from tuning import SCORE, sample_configs, search, select_feature_variant

# Feature set (called arm in the code): the weather sources it adds to the railway inputs, among
# experiment_specs.SOURCES (observed weather, forecasts, heat, extreme weather). The names are those of
# experiment_specs.Run.arm. Registration and scoring keep this order: the four feature sets of the second
# evaluation first, then the four of Phase 11 (decision D22).
ARMS = {"railway": (), "weather": ("weather",), "forecast": ("forecast",), "weather_forecast": ("weather", "forecast"),
        "heat": ("heat",), "extreme_weather": ("extreme_weather",), "forecast_heat": ("forecast", "heat"),
        "forecast_extreme_weather": ("forecast", "extreme_weather")}
SOURCE_COLUMNS = {"weather": tuple(WEATHER), "forecast": tuple(FORECAST), "heat": (HEAT_LOG,),
                  "extreme_weather": (EXTREME_LOG,)}
# Hold-out comparisons (candidate, feature set it is compared with). The first five are those of the second
# evaluation (decided 24 November 2026): observed weather against railway only, and the four forecast
# comparisons of the CV runs (step 10.9). The other eleven are the comparisons of Phase 11 (step 11.11):
# does the column help, do rain and gusts add to heat, does one column do what 14 did not, does the column add
# to the forecasts, do the forecasts add to the column, and the combination against railway only.
CONTRASTS = (("weather", "railway"), ("forecast", "railway"), ("forecast", "weather"),
             ("weather_forecast", "weather"), ("weather_forecast", "forecast"),
             ("heat", "railway"), ("extreme_weather", "railway"), ("extreme_weather", "heat"),
             ("heat", "weather"), ("extreme_weather", "weather"),
             ("forecast_heat", "forecast"), ("forecast_extreme_weather", "forecast"),
             ("forecast_heat", "heat"), ("forecast_extreme_weather", "extreme_weather"),
             ("forecast_heat", "railway"), ("forecast_extreme_weather", "railway"))
# The two baselines scored with the finalists (decision D22): task -> (name, model factory).
BASELINES = {"delay": ("training_mean", make_training_mean), "severity": ("class_shares", make_class_shares)}
# The second evaluation (24 November 2026), whose scores the third one is checked against (step 11.11).
PREVIOUS_EVALUATION = "advanced_holdout_second"
# What a registration waits for (step 11.10): the steps of the final round, each listed and done in the plan, and
# the tables that steps 11.8 and 11.9 write from the CV runs.
FINAL_ROUND = tuple(f"11.{number}" for number in range(2, 10))
CV_TABLES = ("feature_impact.csv", "phase11_comparisons.csv")
EARLIER_ARMS = ("railway", "weather", "forecast", "weather_forecast")  # the feature sets of the second evaluation
EXTREME_HOLDOUT = "advanced/extreme_weather_holdout.parquet"
LOCK_TOKEN = "RUN_FINAL_EVALUATION_LOCK"  # environment variable: the content of the lock of the running evaluation
REFIT_STEPS = {"0.8", "3.3", "5.2", "6.1", "6.2", "6.3", "6.5", "7.1", "7.2", "7.3", "7.4", "7.5"}
FEATURE_FILES = {
    frozenset(PHASE2_GROUPS["recent_reliability"][0]): "reliability",
    frozenset((SEQUENCE_COLUMN,)): "sequence",
}


def arm_flags(name):
    """The four switches of a feature set, as keyword arguments for the loader, the feature lists and Run."""
    return {source: source in ARMS[name] for source in SOURCES}


def arm_name(spec):
    """The feature set of a run configuration or a registered finalist, named as experiment_specs.Run.arm
    names it. A run saved before a switch existed has no key for it, which reads as off. A name that is not in
    ARMS (all weather, step 11.5) is not a feature set of the registration."""
    return "_".join(source for source in SOURCES if spec.get(source)) or "railway"


def arm_weather_columns(name):
    return {column for source in ARMS[name] for column in SOURCE_COLUMNS[source]}


def matched_candidates(results_dir):
    """Pipelines with CV runs for all eight feature sets, as {feature set: (path, config, scores)}."""
    pairs = {}
    for path, config, scores in run_index(results_dir):
        if config["step"] not in REFIT_STEPS or config["evaluation"] not in ("nested", "prespecified"):
            continue
        if config.get("variant", "").startswith("weather_"):
            continue
        if config["model"] in ("tabm", "tabm_classifier"):
            continue  # PyTabKit 1.8 cannot refit TabM on all CV training rows.
        if arm_name(config) not in ARMS:
            continue  # all weather together (step 11.5) is not registered (decision D23)
        key = (config["step"], config["model"], config.get("variant", ""), config.get("calendar"))
        pairs.setdefault(key, {})[arm_name(config)] = (path, config, scores.set_index("prediction_time"))
    return [pair for pair in pairs.values() if pair.keys() == ARMS.keys()]


def choose_finalists(results_dir):
    """Rank the candidates with all eight feature sets by the railway-only CV score, independently by task and horizon."""
    pairs = matched_candidates(results_dir)
    for task in SCORE:
        metric = f"{SCORE[task]}_mean"
        for pt in PREDICTION_TIMES:
            eligible = [pair for pair in pairs if pair["railway"][1]["task"] == task
                        and all(pt in arm[2].index for arm in pair.values())
                        and all(matched_features(pair["railway"][1]["features"][pt], arm[1]["features"][pt], name)
                                for name, arm in pair.items() if name != "railway")
                        and all(matched_search(pair["railway"][1], arm[1]) for arm in pair.values())]
            if not eligible:
                raise ValueError(f"no matched finalist candidates for {task} at {pt}")
            best = min(eligible, key=lambda pair: pair["railway"][2].loc[pt, metric])
            yield task, pt, best


def matched_search(railway, other):
    """The same tuning policy and budget; the weather selection step exists only with weather."""
    def policy(config):
        return {key: value for key, value in config.get("search", {}).items() if key != "weather_selection"}
    return policy(railway) == policy(other)


def weather_variant_columns(arm, prediction_time, weather_variant):
    """The weather columns of a feature set that one outcome of the weather selection step leaves
    (automatically chosen groups, step 0.8; experiment_specs.weather_group_variants): all groups,
    none, or, in a feature set with more than one weather group, all but one."""
    railway = feature_groups(prediction_time)
    groups = {name: columns for name, columns in feature_groups(prediction_time, **arm_flags(arm)).items()
              if name not in railway}
    if weather_variant == "all_weather":
        dropped = []
    elif weather_variant == "no_weather":
        dropped = list(groups)
    elif (weather_variant.startswith("drop_") and weather_variant.removeprefix("drop_") in groups
          and len(groups) > 1):
        dropped = [weather_variant.removeprefix("drop_")]
    else:
        raise ValueError(f"unknown weather variant {weather_variant!r} for the {arm} feature set")
    removed = {column for group in dropped for column in (*groups[group][0], *groups[group][1])}
    return arm_weather_columns(arm) - removed


def matched_features(railway, with_weather, arm="weather", *, weather_columns=None):
    """Same railway inputs, plus the feature set's weather columns: all of them, or exactly the ones
    that a recorded weather selection step (step 0.8) left (weather_columns)."""
    arm_columns = arm_weather_columns(arm)
    expected = arm_columns if weather_columns is None else set(weather_columns)
    weather_numeric = {column for column in with_weather["numeric"] if column in arm_columns}
    railway_numeric = [column for column in with_weather["numeric"] if column not in arm_columns]
    return (weather_numeric == expected and railway_numeric == railway["numeric"]
            and with_weather["categorical"] == railway["categorical"])


def registered_factory(spec):
    _, factory, _ = MODELS[spec["model"]]
    if spec.get("calendar") not in (None, "native"):
        factory = partial(factory, calendar=spec["calendar"])
    numeric = list(spec["features"]["numeric"])
    categorical = list(spec["features"]["categorical"])
    variant = spec.get("variant", "")
    if spec["step"] == "3.3" and variant == "l1":
        factory = partial(factory, l1=True)
    if variant in REPRESENTATIONS or variant == "route_target":
        rep = route_representation(variant, spec["task"])
        raw_numeric = [column for column in numeric if column not in rep.extra_inputs]
        factory, numeric, categorical = rep.wrap(factory, raw_numeric, categorical)
    return factory, numeric, categorical


def final_group_selection(config, prediction_time, task, inputs_dir):
    """Select railway groups on CV and reuse them in every registered feature set."""
    groups = feature_groups(prediction_time)
    numeric, categorical = columns_for(groups, groups)
    rows = load_advanced_rows(prediction_time, inputs_dir=inputs_dir, extra_inputs=tuple(numeric + categorical))
    factory = MODELS[config["model"]][1]

    def evaluate(selected):
        columns = columns_for(groups, selected)
        metrics, _ = cross_validate(rows, prediction_time, task, factory, *columns)
        return metrics[SCORE[task]].mean()

    return greedy_groups(groups, evaluate, config["variant"])


def tune_finalist(spec, config, inputs_dir):
    task, pt, step = (spec[key] for key in ("task", "prediction_time", "step"))
    n_configs = SEARCH_CONFIGS if step in ("5.2", "6.2") else config.get("search", {}).get("n_configs")
    if n_configs:
        n_configs = min(n_configs, SEARCH_CONFIGS)
        factory, numeric, categorical = registered_factory(spec)
        configs = sample_configs(MODELS[spec["model"]][2], n=n_configs)
        rows = load_advanced_rows(pt, **arm_flags(arm_name(spec)), inputs_dir=inputs_dir,
                                  extra_inputs=tuple(numeric + categorical))
        table, _, _ = search(rows, pt, task, factory, configs, numeric, categorical)
        policy = {"method": "five CV week folds", "n_configs": n_configs}
        if step == "5.2":
            ids = table.nsmallest(5, f"{SCORE[task]}_mean").config_id.astype(int).tolist()
            policy["members"] = 5
            return {"params": {}, "member_params": [configs[i] for i in ids], "config_ids": ids,
                    "tuning_policy": policy}
        selected = int(table.loc[table["chosen"], "config_id"].item())
        policy["config_id"] = selected
        if step == "6.2":
            policy["calibration"] = "fit on predictions from the five CV week folds at the chosen configuration"
        return {"params": configs[selected], "tuning_policy": policy}
    if step == "7.3":
        budget = float(np.median(list(config["cpu_budgets"][pt].values()))) * 1.25
        return {"params": {"cpu_budget": budget}, "tuning_policy": {
            "method": "inner-week gate search at 1.25 times the median CV CPU budget"}}
    return {"params": {}, "tuning_policy": {"method": "same as CV"}}


def tune_registered_finalist(record, *, inputs_dir):
    spec, config, feature_policy = record
    with threadpool_limits(limits=1):
        spec.update(tune_finalist(spec, config, inputs_dir))
    if feature_policy:
        spec["tuning_policy"]["feature_selection"] = feature_policy
    return spec


def extreme_weather_audit(inputs_dir, split="cv"):
    """Refuse unless the audit of the build of the heat and extreme-weather columns names the weights file, the
    column file and the rows it was built for as they are now. For the CV build (step 11.10) this ties the CV
    columns to the registered weights: the hold-out build accepts only the weights file whose checksum the
    registration stores. For the hold-out build (step 11.11) it refuses a column file left from another build,
    made with other weights, for other prediction rows or another timetable, or from other weather tables than
    the CV columns."""
    audit_path = inputs_dir / f"extreme_weather_{split}_audit.json"
    columns = inputs_dir / f"extreme_weather_{split}.parquet"
    if not audit_path.is_file() or not columns.is_file():
        name = {"cv": "CV", "holdout": "hold-out"}[split]
        raise PermissionError(f"build the heat and extreme-weather {name} inputs first: {columns}")
    audit = json.loads(audit_path.read_text())
    if audit.get("weights_sha256") != checksum(EXTREME_WEIGHTS.read_bytes()):
        raise PermissionError(f"{EXTREME_WEIGHTS.name} is not the weights file that {audit_path.name} names")
    if audit.get("output_sha256") != checksum(columns.read_bytes()):
        raise PermissionError(f"{columns.name} is not the column file that {audit_path.name} names")
    if audit.get("inputs_sha256") != fingerprint_files(extreme_weather_inputs(inputs_dir, split)):
        raise PermissionError(f"{columns.name} was not built from the prediction rows and the timetable as they "
                              f"are now ({audit_path.name})")
    tables = audit.get("weather_tables_sha256")
    if split != "cv":
        cv_audit = json.loads((inputs_dir / "extreme_weather_cv_audit.json").read_text())
        if tables != cv_audit.get("weather_tables_sha256"):
            raise PermissionError(f"{columns.name} was not built from the weather tables of the CV columns")
    if not tables:
        raise PermissionError(f"{audit_path.name} does not name its weather tables: build the columns again")


def select_slot(slot, *, inputs_dir, results_dir):
    """The registered models of one task and prediction time, before tuning: one per feature set.

    With automatically chosen feature groups (step 0.8) the railway groups are chosen on the railway-only
    feature set and reused in every feature set; each weather version then runs its weather selection step.
    Both use all CV weeks and no hold-out row."""
    task, pt, pair = slot
    railway = pair["railway"][1]
    variant = railway.get("variant", "")
    selection = None
    selected_groups = None
    records = []
    with threadpool_limits(limits=1):
        if variant in AUTO_VARIANTS:
            _, factory, space = MODELS[railway["model"]]
            run = Run(railway["step"], railway["model"], variant=variant)
            candidates = nested_feature_variants(run, pt, task, factory)
            inputs = tuple(dict.fromkeys(c for _, num, cat in candidates.values() for c in num + cat))
            rows = load_advanced_rows(pt, inputs_dir=inputs_dir, extra_inputs=inputs)
            selection = select_feature_variant(rows, pt, task, candidates,
                                               sample_configs(space, n=SEARCH_CONFIGS), cv_folds)
        elif railway["step"] == "3.3" and variant in ("forward", "backward"):
            selected_groups = final_group_selection(railway, pt, task, inputs_dir)
        for name in ARMS:
            flags = arm_flags(name)
            source, config, scores = pair[name]
            spec = {key: config[key] for key in ("model", "task", "step")}
            spec.update(**flags, prediction_time=pt, variant=config.get("variant", ""),
                        calendar=config.get("calendar"), features=config["features"][pt],
                        source=str(source.relative_to(results_dir)),
                        cv_score=float(scores.loc[pt, f"{SCORE[task]}_mean"]))
            if selection is not None:
                run = Run(config["step"], config["model"], variant=variant, **flags)
                chosen = nested_feature_variants(run, pt, task, factory)[selection]
                # The weather selection step of the automatically chosen groups (step 0.8), on this feature
                # set's CV weeks (finishing plan B6).
                options = weather_group_variants(run, pt, chosen)
                if options:
                    columns = tuple(dict.fromkeys(c for _, num, cat in options.values() for c in num + cat))
                    rows = load_advanced_rows(pt, **flags, inputs_dir=inputs_dir, extra_inputs=columns)
                    spec["weather_variant"] = select_feature_variant(
                        rows, pt, task, options, sample_configs(space, n=SEARCH_CONFIGS), cv_folds)
                    chosen = options[spec["weather_variant"]]
                _, numeric, categorical = chosen
                spec.update(variant=selection, features={"numeric": numeric, "categorical": categorical})
            if selected_groups is not None:
                groups = feature_groups(pt, **flags)
                weather_groups = groups.keys() - feature_groups(pt).keys()
                numeric, categorical = columns_for(groups, selected_groups | weather_groups)
                spec["features"] = {"numeric": numeric, "categorical": categorical}
            feature_policy = (f"{variant} on the railway CV arm"
                              if selection is not None or selected_groups is not None else None)
            records.append((spec, config, feature_policy))
    return records


def uncommitted_changes():
    """What git lists as changed or untracked under frankfurt_munich/, result folders included."""
    return subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=HERE.parent, capture_output=True,
                          text=True, check=True).stdout.rstrip()


def unfinished_steps(plan):
    """The plan steps a registration waits for: a step of Phases 0 to 8 that is todo or running, and a step of
    the final round (11.2 to 11.9) that is not listed as done. A missing row counts as not done."""
    status = dict(re.findall(r"(?m)^\| (\d+\.\d+) \| .* \| (\w+) \|$", plan))
    return [step for step, state in status.items()
            if re.fullmatch(r"[0-8]\.\d+", step) and state in ("todo", "running")] + [
        step for step in FINAL_ROUND if status.get(step) != "done"]


def cv_input_fingerprints(inputs_dir):
    """Checksums of every CV input file and of the weights file, whatever the registered models will use."""
    paths = {f"advanced/{path.name}": path for path in inputs_dir.glob("*_cv.parquet")}
    paths |= {f"data/{name}_cv.parquet": DATA / f"{name}_cv.parquet" for name in ("journeys", "prediction_rows")}
    return fingerprint_files(paths | {WEIGHTS_FINGERPRINT: EXTREME_WEIGHTS})


def ranking_fingerprints(results_dir):
    """Checksums of the saved configuration and summary of every CV run the ranking reads (every candidate with
    all eight feature sets, not only the winners) and of the tables of steps 11.8 and 11.9. A missing file is an
    error."""
    paths = {f"results/{path.relative_to(results_dir)}/{name}": path / name
             for pair in matched_candidates(results_dir) for path, _, _ in pair.values()
             for name in ("config.json", "summary.csv")}
    return fingerprint_files(paths | {f"results/{name}": results_dir / name for name in CV_TABLES})


def development_state(results_dir, inputs_dir):
    """Everything a registration is made from: the commit, and checksums of the code, the plan, every CV input
    with the weights file, and the CV results that the ranking reads."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE.parent, capture_output=True, text=True,
                          check=True).stdout.strip()
    return {"commit": head, **source_fingerprints(HERE.parent), **fingerprint_files({"plan/PLAN.md": HERE / "PLAN.md"}),
            **cv_input_fingerprints(inputs_dir), **ranking_fingerprints(results_dir)}


def publish(path, content):
    """Write a file (text or bytes) that must not exist yet: complete or not at all, and never over another one."""
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(content if isinstance(content, bytes) else content.encode())
    try:
        os.link(temporary, path)  # FileExistsError if the path exists
    finally:
        temporary.unlink()


def register(results_dir, inputs_dir, registry, jobs=1):
    """Choose configurations using all CV weeks, with zero access to the hold-out labels.

    Refuses unless the plan lists every step before the registration as done, the tables of steps 11.8 and 11.9
    exist, the CV results are those in the repository and everything under frankfurt_munich/ is committed: the
    registration then names one commit that holds the code, the plan and the CV results it was made from. What
    it is made from (development_state) is taken before any CV row is read and must be the same at the end."""
    if registry.exists():
        raise FileExistsError(f"registration already exists: {registry}")
    unfinished = unfinished_steps((HERE / "PLAN.md").read_text())
    if unfinished:
        raise PermissionError(f"finish the CV plan before registering finalists: {', '.join(unfinished)}")
    missing = [name for name in CV_TABLES if not (results_dir / name).is_file()]
    if missing:
        raise PermissionError(f"write the tables of steps 11.8 and 11.9 first: {', '.join(missing)}")
    if not results_dir.resolve().is_relative_to(HERE.parent.resolve()):
        raise PermissionError(f"register from the committed CV results in the repository, not from {results_dir}")
    changed = uncommitted_changes()
    if changed:
        raise PermissionError(f"commit the code, the plan and the CV results before registering:\n{changed}")
    extreme_weather_audit(inputs_dir)
    state = development_state(results_dir, inputs_dir)
    slots = list(choose_finalists(results_dir))
    select = partial(select_slot, inputs_dir=inputs_dir, results_dir=results_dir)
    tune = partial(tune_registered_finalist, inputs_dir=inputs_dir)
    if jobs == 1:
        records = [record for slot in slots for record in select(slot)]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            records = [record for slot_records in pool.map(select, slots) for record in slot_records]
    development = evaluation_fingerprints({"finalists": [spec for spec, _, _ in records]},
                                          inputs_dir, splits=("cv",))
    if jobs == 1:
        finalists = list(map(tune, records))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            finalists = list(pool.map(tune, records))
    for spec in finalists:
        print(spec["task"], spec["prediction_time"], spec["model"], arm_name(spec),
              spec.get("weather_variant", ""), flush=True)
    registration = {"policy": f"one pipeline in eight arms ({', '.join(ARMS)}), "
                              "ranked by railway-only CV score per task and horizon",
                    "git_commit": git_commit(), "runtime": runtime_versions(),
                    "development_fingerprints": development,
                    # every CV run the ranking read and the tables of steps 11.8 and 11.9
                    "result_fingerprints": {name: digest for name, digest in state.items()
                                            if name.startswith("results/")},
                    "finalists": finalists}
    validate_registry(registration)
    after = development_state(results_dir, inputs_dir)
    changed = sorted({name for name in state.keys() | after.keys() if state.get(name) != after.get(name)}
                     | {name for name, digest in development.items() if state.get(name, digest) != digest})
    if evaluation_fingerprints(registration, inputs_dir, splits=("cv",)) != development:
        changed.append("the CV inputs of the registered models")
    if changed:
        raise PermissionError(f"changed during registration: {', '.join(changed)}")
    publish(registry, json.dumps(registration, indent=2) + "\n")


def committed_registry(path):
    """Refuse to open hold-out labels before the exact registration is committed."""
    registration = committed_registration(path)
    validate_registry(registration)
    return registration


def validate_registry(registration):
    finalists = registration["finalists"]
    for spec in finalists:
        if spec["step"] == "5.2" and (spec["variant"] != "top5_nested" or len(spec.get("member_params", [])) != 5):
            raise ValueError("registered configuration bagging requires five members")
        if spec["step"] == "6.2" and (spec["task"] != "severity" or spec["variant"] not in ("temperature", "isotonic")):
            raise ValueError("registered calibration requires a severity classifier and calibration method")
    keys = [(spec["task"], spec["prediction_time"], arm_name(spec)) for spec in finalists]
    expected = {(task, pt, arm) for task in SCORE for pt in PREDICTION_TIMES for arm in ARMS}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("registration must have one pipeline in all eight feature sets for each task and prediction time")
    specs = dict(zip(keys, finalists))
    for task in SCORE:
        for pt in PREDICTION_TIMES:
            railway = specs[(task, pt, "railway")]
            policy = {key: value for key, value in railway["tuning_policy"].items() if key != "config_id"}
            for arm in ARMS:
                spec = specs[(task, pt, arm)]
                columns = (weather_variant_columns(arm, pt, spec["weather_variant"])
                           if "weather_variant" in spec else None)
                if (any(spec[key] != railway[key] for key in ("model", "step", "variant", "calendar"))
                        or not matched_features(railway["features"], spec["features"], arm,
                                                weather_columns=columns)):
                    raise ValueError(f"unmatched {arm} comparison for {task} at {pt}")
                if {key: value for key, value in spec["tuning_policy"].items() if key != "config_id"} != policy:
                    raise ValueError(f"unmatched tuning policy for {task} at {pt}")


def fitted_model(spec, rows, factory, numeric, categorical):
    models = [factory(numeric, categorical, **params)
              for params in spec.get("member_params", [spec["params"]])]
    model = models[0]
    features = numeric + categorical
    if hasattr(model, "fit_joint"):
        model.fit_joint(rows[features], rows[TARGETS["severity"]], rows[TARGETS["delay"]])
    else:
        target = TARGETS[spec["task"]]
        rows = rows[rows[target].notna()]
        for member in models:
            member.fit(rows[features], rows[target])
    if len(models) > 1:
        model = FittedAverage(models, spec["task"])
    elif spec["step"] == "6.2":
        fixed = partial(factory, **spec["params"])
        _, oof = cross_validate(rows, spec["prediction_time"], spec["task"], fixed, numeric, categorical)
        labels, probabilities = oof[TARGETS["severity"]], oof[PROBA_COLUMNS].to_numpy()
        if spec["variant"] == "temperature":
            calibrate = partial(apply_temperature, temperature=fit_temperature(labels, probabilities))
        else:
            calibrate = partial(apply_isotonic, models=fit_isotonic(labels, probabilities))
        model = FittedAverage(models, spec["task"], calibrate)
    return model, len(rows)


def explanation(model, X, background, task):
    """Mean absolute TreeSHAP when available, else sampled permutation SHAP."""
    if hasattr(model, "named_steps") and "categories" in model.named_steps:
        estimator = model.named_steps["model"]
        if hasattr(estimator, "booster_"):
            return lightgbm_contributions(model, X)
        if hasattr(estimator, "estimator"):
            estimator = estimator.estimator
        if hasattr(estimator, "get_booster"):
            import xgboost as xgb
            encoded = model.named_steps["categories"].transform(X)
            contribution = estimator.get_booster().predict(
                xgb.DMatrix(encoded, enable_categorical=True), pred_contribs=True)
            values = contribution.reshape(len(X), -1, len(X.columns) + 1)[..., :-1]
            return pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(values).mean(axis=(0, 1))})
    rng = np.random.default_rng(42)
    sample = X.iloc[rng.choice(len(X), size=min(64, len(X)), replace=False)].reset_index(drop=True)
    columns = list(sample)
    repeats = 8
    contributions = None

    def predict(frame):
        value = class_probabilities(model, frame) if task == "severity" else model.predict(frame)
        return np.asarray(value).reshape(len(frame), -1)

    for _ in range(repeats):
        base = background.iloc[rng.integers(len(background), size=len(sample))].reset_index(drop=True)
        before = predict(base)
        if contributions is None:
            contributions = np.zeros((len(columns), *before.shape))
        for i in rng.permutation(len(columns)):
            column = columns[i]
            base[column] = sample[column]
            after = predict(base)
            contributions[i] += after - before
            before = after
    return pd.DataFrame({"feature": columns,
                         "mean_abs_shap": np.abs(contributions / repeats).mean(axis=(1, 2))})


def score_registered_arm(registry, inputs_dir, output, index):
    """Score one registered model (one feature set) in its own process so its native libraries stay isolated."""
    registration = committed_registry(registry)
    lock = output / ".evaluation.lock"
    # Only a worker that the running evaluation started knows the content of its lock: a lock left by a stopped
    # evaluation, or a worker started by hand, scores nothing.
    token = os.environ.get(LOCK_TOKEN, "")
    if not token or not lock.is_file() or lock.read_text() != token or (output / "completed.txt").exists():
        raise PermissionError("no active registered hold-out evaluation")
    if evaluation_folder(registry) != output.resolve():
        raise PermissionError("this registration is evaluated in another folder")
    manifest = (output / "registration.json").read_bytes()
    if manifest != registry.read_bytes() or json.loads(manifest) != registration:
        raise PermissionError("evaluation directory has a different registration")
    provenance = json.loads((output / "provenance.json").read_text())
    if provenance != evaluation_fingerprints(registration, inputs_dir):
        raise PermissionError("evaluation code or inputs changed")
    if not 0 <= index < len(registration["finalists"]):
        raise ValueError("registered model index (--arm-index) is out of range")
    spec = registration["finalists"][index]
    arm = output / "_arms" / str(index)
    arm.mkdir(parents=True, exist_ok=True)
    if (arm / "score.json").exists():
        return
    task, pt = spec["task"], spec["prediction_time"]
    arm_label = arm_name(spec)
    factory, numeric, categorical = registered_factory(spec)
    features = numeric + categorical
    options = {**arm_flags(arm_label), "inputs_dir": inputs_dir, "extra_inputs": tuple(features)}
    cv = load_advanced_rows(pt, **options)
    model, n_train = fitted_model(spec, cv, factory, numeric, categorical)
    holdout = load_advanced_rows(pt, split="holdout", allow_holdout=True, **options)
    rows = holdout[holdout[TARGETS[task]].notna()]
    X = rows[features]
    # The predictions and the score are the only step that reads the hold-out targets. They are saved together,
    # as one folder that appears complete or not at all, before anything else is written. A retry after a later
    # failure (metadata, explanation, a full disk) reads them back and does not score the model again.
    scored = arm / "scored"
    if not scored.exists():
        pred = class_probabilities(model, X) if task == "severity" else model.predict(X)
        score, prediction = score_fold(rows, pt, 0, task, n_train, pred)
        temporary = arm / f"scored.{uuid.uuid4().hex}.tmp"
        temporary.mkdir()
        prediction.drop(columns="fold").to_parquet(temporary / "predictions.parquet", index=False)
        (temporary / "score.json").write_text(json.dumps(score))
        temporary.rename(scored)
    score = json.loads((scored / "score.json").read_text())

    def replace(name, write):
        temporary = arm / f"{name}.tmp"
        write(temporary)
        temporary.replace(arm / name)
    if arm_label == "weather":  # journey metadata and observed extremes, the same for every feature set
        timetable = read_inputs(inputs_dir / "timetable_holdout.parquet", ("weather_branch",))
        metadata = merge_inputs(holdout[[*ROW_KEY, TIME_COLUMN, "severity_class"]], timetable)
        flags = extreme_weather(holdout).filter(regex=r"^weather_(heat|gust|snow|heavy_rain)$")
        metadata = metadata.join(flags).drop(columns="predicted_at")
        replace("metadata.parquet", lambda path: metadata.to_parquet(path, index=False))
    background = cv.loc[cv[TARGETS[task]].notna(), features]
    shap = explanation(model, X, background, task).assign(task=task, prediction_time=pt, arm=arm_label)
    replace("shap.parquet", lambda path: shap.to_parquet(path, index=False))
    replace("predictions.parquet", lambda path: shutil.copyfile(scored / "predictions.parquet", path))
    environment = {"interpreter": sys.executable, "runtime": runtime_versions()}
    replace("environment.json", lambda path: path.write_text(json.dumps(environment, indent=2) + "\n"))
    replace("score.json", lambda path: path.write_text(json.dumps(score)))  # last: marks the model as complete


def evaluation_fingerprints(registration, inputs_dir, *, splits=("cv", "holdout")):
    """Checksums of the pipeline code and of the requested model-input splits."""
    required = {"timetable", "history", "weather"}
    if any(spec.get("forecast") for spec in registration["finalists"]):
        required.add("forecast_weather")
    features = {c for spec in registration["finalists"] for names in spec["features"].values() for c in names}
    for group, filename in FEATURE_FILES.items():
        if features & group:
            required.add(filename)
    paths = {}
    # Heat and extreme weather: by the feature set of a registered model (the flags that step 11.3 adds), also
    # when its selection step dropped the column, so that every Phase 11 registration holds the checksum that
    # the hold-out build of the columns checks its weights against (build_extreme_weather.py).
    if (features & set(EXTREME_FEATURES)
            or any(spec.get("heat") or spec.get("extreme_weather") for spec in registration["finalists"])):
        required.add("extreme_weather")
        paths[WEIGHTS_FINGERPRINT] = EXTREME_WEIGHTS
    for split in splits:
        for name in ("journeys", "prediction_rows"):
            paths[f"data/{name}_{split}.parquet"] = DATA / f"{name}_{split}.parquet"
        for name in required:
            paths[f"advanced/{name}_{split}.parquet"] = inputs_dir / f"{name}_{split}.parquet"
    return source_fingerprints(HERE.parent) | fingerprint_files(paths)


def evaluation_record(registry):
    """The file next to a registration that names the one folder its evaluation writes to. The registration is
    taken by its real path, so that a link to it has the same record."""
    registry = registry.resolve()
    return registry.with_name(registry.name + ".evaluation")


def evaluation_folder(registry):
    record = evaluation_record(registry)
    return (record.parent / record.read_text().strip()).resolve() if record.is_file() else None


def claim_evaluation(registry, output):
    """A registration is evaluated in one folder only: with another --results-dir the completion marker of the
    first evaluation would not be seen, and the hold-out weeks would be scored again."""
    record = evaluation_record(registry)
    try:
        publish(record, os.path.relpath(output.resolve(), record.parent) + "\n")
    except FileExistsError:
        if evaluation_folder(registry) != output.resolve():
            raise PermissionError(f"this registration is evaluated in {evaluation_folder(registry)}; "
                                  "it is not scored a second time in another folder") from None


def previous_evaluation(results_dir, registration):
    """The registration, scores and input checksums of the second evaluation, checked before any model is
    scored: it must hold exactly the 40 models of the four earlier feature sets, each with its columns and one
    score, for reproduction.csv. The checked objects are the ones used later; the files are not read again."""
    previous = results_dir / PREVIOUS_EVALUATION
    try:
        archive = {"registration": json.loads((previous / "registration.json").read_text()),
                   "scores": pd.read_csv(previous / "scores.csv"),
                   "provenance": json.loads((previous / "provenance.json").read_text())}
    except FileNotFoundError as error:
        raise PermissionError(f"the files of the second evaluation are missing: {error.filename}") from None
    finalists = archive["registration"].get("finalists", [])
    expected = {(task, prediction_time, arm) for task in SCORE for prediction_time in PREDICTION_TIMES
                for arm in EARLIER_ARMS}
    now = {(spec["task"], spec["prediction_time"], arm_name(spec)) for spec in registration["finalists"]}
    keys = [(spec.get("task"), spec.get("prediction_time"), arm_name(spec)) for spec in finalists]
    if len(keys) != len(expected) or set(keys) != expected or not expected <= now:
        raise PermissionError("the second evaluation must hold the 40 models of the four earlier feature sets, "
                              "and the registration the same 40")
    if not isinstance(archive["provenance"], dict):
        raise PermissionError("the second evaluation has no input checksums")
    scores = archive["scores"]
    for spec, (task, prediction_time, arm) in zip(finalists, keys):
        columns = spec.get("features")
        if not isinstance(columns, dict) or not all(isinstance(columns.get(kind), list)
                                                    for kind in ("numeric", "categorical")):
            raise PermissionError(f"the second evaluation does not list the columns of {task}, {prediction_time}, {arm}")
        rows = scores[scores["task"].eq(task) & scores["prediction_time"].eq(prediction_time)
                      & scores["arm"].eq(arm)]
        if len(rows) != 1 or not math.isfinite(rows[SCORE[task]].iloc[0]):
            raise PermissionError(f"the second evaluation has no single score for {task}, {prediction_time}, {arm}")
    return archive


def extreme_weather_inputs(inputs_dir, split):
    """The files that the build of the heat and extreme-weather columns reads its rows from, by the names of
    the evaluation's checksums (build_extreme_weather.py writes their checksums into its audit)."""
    return {f"data/prediction_rows_{split}.parquet": DATA / f"prediction_rows_{split}.parquet",
            f"advanced/timetable_{split}.parquet": inputs_dir / f"timetable_{split}.parquet"}


def check_holdout_inputs(fingerprints, inputs_dir, previous_provenance):
    """Refuse hold-out inputs that are not what the evaluation expects, before any model is scored.

    The heat and extreme-weather columns are new: they must be the file that their build audit names, built
    with the registered weights from the rows and the timetable as they are. Every other hold-out input must be
    listed in the second evaluation with the same checksum, so that all feature sets cannot agree on a wrong
    set of rows without notice."""
    if EXTREME_HOLDOUT in fingerprints:
        extreme_weather_audit(inputs_dir, "holdout")
    changed = [name for name, digest in fingerprints.items()
               if name.endswith("_holdout.parquet") and name != EXTREME_HOLDOUT
               and previous_provenance.get(name) != digest]
    if changed:
        raise PermissionError(f"hold-out inputs differ from the second evaluation: {', '.join(changed)}")


def final_evaluation(registry, results_dir, inputs_dir, distribution_python=None):
    registration = committed_registry(registry)
    registry_bytes = registry.read_bytes()
    if json.loads(registry_bytes) != registration:
        raise PermissionError("finalist registration changed during validation")
    development = evaluation_fingerprints(registration, inputs_dir, splits=("cv",))
    if development != registration["development_fingerprints"]:
        raise PermissionError("development code or inputs changed after registration")
    if runtime_versions() != registration.get("runtime"):
        raise PermissionError("the installed packages differ from those of the registration")
    previous = previous_evaluation(results_dir, registration)
    dist_models = set(DISTRIBUTIONS) | set(DISTRIBUTION_CLASSIFIERS)
    if any(spec["model"] in dist_models for spec in registration["finalists"]):
        if distribution_python is None or not distribution_python.is_file():
            raise ValueError("set --distribution-python to the pinned distribution-model interpreter")
    output = results_dir / "advanced_holdout"
    # Every check that only reads comes before anything is written, so that a refusal leaves no folder, no
    # record of the evaluation folder and no lock behind.
    claimed = evaluation_folder(registry)
    if claimed is not None and claimed != output.resolve():
        raise PermissionError(f"this registration is evaluated in {claimed}; it is not scored a second time in "
                              "another folder")
    if (output / "completed.txt").exists():
        raise PermissionError("the registered hold-out evaluation is complete")
    fingerprints = evaluation_fingerprints(registration, inputs_dir)
    if any(fingerprints.get(name) != digest for name, digest in development.items()):
        raise PermissionError("development code or inputs changed during evaluation setup")
    provenance = output / "provenance.json"
    if provenance.exists() and json.loads(provenance.read_text()) != fingerprints:
        raise PermissionError("evaluation code or inputs changed")
    if not provenance.exists() and (output / "_arms").exists():
        raise PermissionError("existing evaluation models have no provenance")
    manifest = output / "registration.json"
    if manifest.exists() and manifest.read_bytes() != registry_bytes:
        raise PermissionError("evaluation directory has a different registration")
    check_holdout_inputs(fingerprints, inputs_dir, previous["provenance"])
    output.mkdir(parents=True, exist_ok=True)
    claim_evaluation(registry, output)
    lock = output / ".evaluation.lock"
    with lock.open("x") as file:
        file.write(uuid.uuid4().hex)
    try:
        if (output / "completed.txt").exists():
            raise PermissionError("the registered hold-out evaluation is complete")
        if not manifest.exists():
            publish(manifest, registry_bytes)
        if manifest.read_bytes() != registry_bytes:
            raise PermissionError("evaluation directory has a different registration")
        if evaluation_fingerprints(registration, inputs_dir) != fingerprints:
            raise PermissionError("evaluation code or inputs changed during evaluation setup")
        temporary = output / "provenance.tmp"
        temporary.write_text(json.dumps(fingerprints, indent=2) + "\n")
        temporary.replace(provenance)
        run_final_arms(registration, registry, inputs_dir, output, distribution_python, previous)
    finally:
        lock.unlink()
    print(output, flush=True)


def run_final_arms(registration, registry, inputs_dir, output, distribution_python, previous=None):
    """Score every registered model in its own process, then write the tables. `previous`: the checked files of
    the second evaluation (previous_evaluation), for reproduction.csv."""
    metric_rows, shap_rows, environments = [], [], []
    predictions, metadata = {}, {}
    dist_models = set(DISTRIBUTIONS) | set(DISTRIBUTION_CLASSIFIERS)
    for index, spec in enumerate(registration["finalists"]):
        arm_dir = output / "_arms" / str(index)
        if not (arm_dir / "score.json").exists():
            python = distribution_python if spec["model"] in dist_models else sys.executable
            subprocess.run([str(python), __file__, "evaluate", "--registry", str(registry),
                            "--inputs-dir", str(inputs_dir), "--results-dir", str(output),
                            "--arm-index", str(index)], check=True,
                           env={**os.environ, LOCK_TOKEN: (output / ".evaluation.lock").read_text()})
        scores = json.loads((arm_dir / "score.json").read_text())
        environment = json.loads((arm_dir / "environment.json").read_text())
        environments.append({"task": spec["task"], "prediction_time": spec["prediction_time"],
                             "arm": arm_name(spec), **environment})
        arm = (spec["task"], arm_name(spec))
        predictions.setdefault(arm, []).append(pd.read_parquet(arm_dir / "predictions.parquet"))
        if arm_name(spec) == "weather":
            metadata.setdefault(spec["task"], []).append(pd.read_parquet(arm_dir / "metadata.parquet"))
        shap_rows.append(pd.read_parquet(arm_dir / "shap.parquet"))
        metric_rows.append({**scores, "step": spec["step"], "model": spec["model"], "variant": spec["variant"],
                            "task": spec["task"], **arm_flags(arm_name(spec)), "arm": arm_name(spec)})
    scores = pd.DataFrame(metric_rows).drop(columns="fold")
    scores.to_csv(output / "scores.csv", index=False)
    (output / "environments.json").write_text(json.dumps(environments, indent=2) + "\n")
    if shap_rows:
        pd.concat(shap_rows, ignore_index=True).to_csv(output / "shap.csv", index=False)
    reference_rows = []
    for task in SCORE:
        frames = {arm: pd.concat(predictions[(task, arm)], ignore_index=True) for arm in ARMS}
        reference_rows += baseline_scores(task, frames["railway"])
        meta = pd.concat(metadata[task], ignore_index=True)
        for candidate, reference in CONTRASTS:
            left, right = frames[reference], frames[candidate]
            # Observed weather against railway only keeps the file names of the first evaluation.
            name = "weather" if (candidate, reference) == ("weather", "railway") else f"{candidate}_vs_{reference}"
            paired_bootstrap_ci(left, right, task).to_csv(output / f"{task}_{name}.csv", index=False)
            errors = [paired_error_table(left[left["prediction_time"].eq(pt)],
                                         right[right["prediction_time"].eq(pt)], task, metadata=meta)
                      .assign(prediction_time=pt) for pt in PREDICTION_TIMES]
            suffix = "errors" if name == "weather" else f"{name}_errors"
            pd.concat(errors, ignore_index=True).to_csv(output / f"{task}_{suffix}.csv", index=False)
        calibration, risk = {}, {}
        for arm, frame in frames.items():
            frame.to_parquet(output / f"{task}_{arm}.parquet", index=False)
            if task == "severity":
                calibration[arm] = calibration_reliability(frame)
                risk[arm] = example_risk_trajectories(frame)
                calibration[arm].to_csv(output / f"calibration_{arm}.csv", index=False)
                risk[arm].to_csv(output / f"risk_{arm}.csv", index=False)
        if task == "severity":
            from result_plots import calibration_plot, risk_plot
            calibration_plot(calibration, output / "calibration.svg")
            risk_plot(risk, output / "risk.svg")
    pd.DataFrame(reference_rows).to_csv(output / "references.csv", index=False)
    if previous is not None:
        reproduction_check(registration, scores, previous["registration"], previous["scores"]).to_csv(
            output / "reproduction.csv", index=False)
    (output / "completed.txt").write_text(datetime.now().isoformat(timespec="seconds") + "\n")
    shutil.rmtree(output / "_arms")


def baseline_scores(task, scored):
    """Class shares (severity) or the training mean (delay), fitted on the labelled rows of the 95 CV weeks and
    scored on exactly the hold-out rows of the finalists (`scored`: the saved predictions of the railway-only
    models, which hold the targets), with the same metric code. The baselines use no features, and nothing is
    chosen with them (decision D22; in the second evaluation a separate script scored them after the run)."""
    name, make_baseline = BASELINES[task]
    target = TARGETS[task]
    records = []
    for prediction_time in PREDICTION_TIMES:
        train = load_rows(prediction_time)
        train = train[train[target].notna()]
        model = make_baseline([], []).fit(pd.DataFrame(index=train.index), train[target])
        rows = scored[scored["prediction_time"].eq(prediction_time)].reset_index(drop=True)
        no_features = pd.DataFrame(index=rows.index)
        prediction = class_probabilities(model, no_features) if task == "severity" else model.predict(no_features)
        score, _ = score_fold(rows, prediction_time, 0, task, len(train), prediction)
        records.append({"task": task, "model": name, **{key: value for key, value in score.items() if key != "fold"}})
    return records


def reproduction_check(registration, scores, previous_registration, previous_scores):
    """The models of the four feature sets of the second evaluation, scored again: their scores next to those of
    the second evaluation (step 11.11). `same_model` says whether the registered model is the same as then
    (model, variant, columns and settings); where it is, the score should be the same too."""
    def models(listed):
        return {(spec["task"], spec["prediction_time"], arm_name(spec)):
                {**{key: spec.get(key) for key in ("model", "step", "variant", "calendar", "params",
                                                   "member_params")},
                 # the same columns in another order are the same model
                 "features": {kind: sorted(names) for kind, names in spec["features"].items()}}
                for spec in listed["finalists"]}
    now, before = models(registration), models(previous_registration)
    records = []
    for key in before:
        if key not in now:
            continue
        task, prediction_time, arm = key
        metric = SCORE[task]

        def score(table):
            row = table[table["task"].eq(task) & table["prediction_time"].eq(prediction_time) & table["arm"].eq(arm)]
            return float(row[metric].iloc[0])
        second, third = score(previous_scores), score(scores)
        records.append({"task": task, "prediction_time": prediction_time, "arm": arm, "metric": metric,
                        "same_model": now[key] == before[key], "second_evaluation": second,
                        "third_evaluation": third, "difference": third - second})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "evaluate"))
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    parser.add_argument("--inputs-dir", type=Path, default=ADVANCED)
    parser.add_argument("--distribution-python", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="parallel registration workers")
    parser.add_argument("--arm-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.jobs < 1 or (args.action != "register" and args.jobs != 1):
        parser.error("--jobs must be positive and applies only to registration")
    with threadpool_limits(limits=1):
        if args.action == "register":
            register(args.results_dir, args.inputs_dir, args.registry, jobs=args.jobs)
        elif args.arm_index is not None:
            score_registered_arm(args.registry, args.inputs_dir, args.results_dir, args.arm_index)
        else:
            final_evaluation(args.registry, args.results_dir, args.inputs_dir, args.distribution_python)


if __name__ == "__main__":
    main()
