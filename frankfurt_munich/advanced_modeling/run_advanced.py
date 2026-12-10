"""Run the CV experiments of the plan, with inputs checked to be known at the cutoff: the starting-score models and the feature screens."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

import _paths  # noqa: F401  shared modelling code and dataset builders
from advanced_data import ADVANCED, ADVANCED_RESULTS, load_advanced_rows
from compare import compare_runs
from corridor_transfer import evaluate_corridor_transfer
from cv import TARGETS, cross_validate, git_commit, pooled_cv, save_run
from data import PREDICTION_TIMES, TIME_COLUMN, load_rows
from ensembles import cv_ensemble, ensemble_recipe, saved_average
from experiment_models import (FLAT_SEARCHES, LIGHTGBM, LINEAR, MODELS, NEURAL, TABM, fixed_factory, flat_choices,
                               flat_search_path, tabm_candidates, variant_model)
from experiment_specs import (AUTO_VARIANTS, DECOMPOSED, LATE_STEPS, LATE_VARIANTS, NESTED_VARIANT_MODELS,
                              PHASE11_ARMS, PHASE11_STEPS, SEARCH_CONFIGS, ARMS, VARIANTS, Run, impact_runs,
                              latest_run, nested_feature_variants, phase11_runs, registered_runs, tuning_reference,
                              weather_group_variants)
from feature_impact import STEP as IMPACT_STEP, column_importance, variant_columns
from features import CURRENT_DELAY_TIMES, PHASE2_GROUPS, feature_columns, feature_groups
from group_selection import ablations, columns_for, cv_importance, nested_groups
from models import L1_LOGISTIC, make_lightgbm_classifier
from network_transfer import NETWORK_FEATURE, inference_context, network_cv
from neural import DEVICE_VARIABLE, tabkit_device
from representations import REPRESENTATIONS, WEATHER_VARIANTS, route_representation, weather_representation
from sequence_inputs import SEQUENCE_COLUMN
from tuning import FEATURE_SCREEN_CONFIGS, SCORE, nested_search, sample_configs

def evaluate_run(run: Run, *, inputs_dir: Path, results_dir: Path, prediction_times):
    """Save one run using the same predictions and metrics format as the original CV."""
    revision = git_commit()
    if run.step == "8.2":
        return evaluate_pool(run, inputs_dir, results_dir, prediction_times, revision)
    if run.step == "5.1":
        metrics, predictions, sources = saved_average(run, results_dir, prediction_times)
        config = {"name": run.name, "step": run.step, "task": MODELS[run.model][0], "model": run.model,
                  **run.arm_flags, "evaluation": "exploratory",
                  "variant": run.variant,
                  "members": [str(path.relative_to(results_dir)) for path in sources],
                  "git_commit": revision}
        out, _ = save_run(results_dir, run.name, config, metrics, predictions)
        print(out, flush=True)
        return out
    task, factory, space = MODELS[run.model]
    nested_members = run.variant == "top5_nested" or run.step == "6.2"
    source_model = LIGHTGBM[1] if run.step == "4.2" else run.model
    source = None if run.nested or nested_members else flat_search_path(source_model, run.flat_weather)
    chosen = dict(flat_choices(source_model, run.flat_weather)) if source else {}
    evaluation = "exploratory" if source else "prespecified"
    if run.nested:
        # TabM: the library default and four drawn settings (step 11.6); the other networks eight draws.
        configs = (tabm_candidates() if run.model in TABM
                   else sample_configs(space, n=8 if run.step in NEURAL else run.n_configs))
        evaluation = "nested"
    if run.step.startswith(("1.", "2.")) or run.step in ("3.1", IMPACT_STEP) or run.diagnostic:
        evaluation = "exploratory"
    if run.diagnostic:
        feature_set = "recorded_route_diagnostic"
    elif run.variant in PHASE2_GROUPS or run.variant == "all_groups":
        feature_set = run.variant
    else:
        feature_set = "base"
    all_metrics, all_predictions, features, tables = [], [], {}, []
    group_choices, permutation, shap, shapes, combinations, budgets = [], [], [], [], {}, {}
    dummy_reference = run.model in ("class_shares", "training_mean")
    with threadpool_limits(limits=1):
        for prediction_time in prediction_times:
            late_only = run.step in LATE_STEPS or run.variant in LATE_VARIANTS
            if late_only and prediction_time not in CURRENT_DELAY_TIMES:
                continue
            numeric, categorical = feature_columns(prediction_time, feature_set=feature_set, **run.arm_flags)
            if dummy_reference:
                numeric, categorical = [], []
            if run.step == "1.3" or run.variant.startswith("route_"):
                categorical.append("route_id")
            if run.step.startswith("3."):
                group_map = feature_groups(prediction_time, **run.arm_flags)
                selected = select_groups(run, group_map)
                if not selected:
                    continue
                numeric, categorical = columns_for(group_map, selected)
            if run.step == IMPACT_STEP:
                # impact of every feature (step 11.8): one column added to timetable-only or dropped from the full set
                columns = variant_columns(run.variant, prediction_time)
                if columns is None:
                    continue  # a column of the current-delay group, which exists from 1 h on only
                numeric, categorical = columns
            params = chosen[prediction_time]["params"] if source else {}
            if run.step == "4.2":
                cancellation = partial(make_lightgbm_classifier, **params, objective=None)
                make_model = partial(factory, classifier_factory=cancellation)
            else:
                make_model = partial(factory, **params) if params else factory
            if run.variant == "l1":
                make_model = partial(make_model, l1=True)
            if run.step in NEURAL:
                make_model = partial(make_model, calendar=run.calendar)
                if run.step in ("7.3", "7.4"):
                    numeric.append(TIME_COLUMN)
                if run.step == "7.5":
                    numeric.append(SEQUENCE_COLUMN)
            if run.step in DECOMPOSED or run.step == "6.6":
                make_model = partial(variant_model, run.variant,
                                     {} if run.nested else chosen[prediction_time]["params"])
            extra_inputs = tuple(numeric + categorical)
            nested_variants = nested_feature_variants(run, prediction_time, task, make_model)
            if nested_variants:
                extra_inputs = tuple(dict.fromkeys(column for _, num, cat in nested_variants.values()
                                                   for column in num + cat))
            if run.step == "8.4":
                extra_inputs += ("planned_stops",)
            if run.variant in REPRESENTATIONS or run.variant == "route_target":
                rep = (weather_representation(run.variant, weather=run.weather, forecast=run.forecast)
                       if run.variant in WEATHER_VARIANTS else route_representation(run.variant, task))
                make_model, numeric, categorical = rep.wrap(make_model, numeric, categorical)
                extra_inputs += rep.extra_inputs
            rows = (load_rows(prediction_time) if dummy_reference else
                    load_advanced_rows(prediction_time, inputs_dir=inputs_dir, extra_inputs=extra_inputs,
                                       **run.arm_flags))
            if run.step == "8.4":
                events = pd.read_parquet(inputs_dir / "upstream_events_cv.parquet",
                                         filters=[("prediction_time", "=", prediction_time)])
                context = inference_context(rows, events)
                metrics, predictions = network_cv(
                    rows, context, inputs_dir / "network_training_cv.parquet", prediction_time,
                    task, make_model, numeric, categorical)
                numeric.append(NETWORK_FEATURE)
            elif run.step == "8.3":
                auxiliary = pd.read_parquet(inputs_dir / "corridor_training_cv.parquet",
                                            filters=[("prediction_time", "=", prediction_time)])
                metrics, predictions = evaluate_corridor_transfer(
                    rows.assign(corridor="frankfurt"), auxiliary,
                    prediction_time=prediction_time, task=task, method=run.variant,
                    numeric=numeric, categorical=categorical, params=params)
            elif run.step == "7.3":
                metrics, predictions, budget = run_tabgns(
                    run, rows, prediction_time, task, make_model, numeric, categorical, results_dir)
                budgets[prediction_time] = budget
                evaluation = "nested"
            elif run.step.startswith("5.") or run.step == "6.2":
                method, factories, details = ensemble_recipe(run, prediction_time, results_dir)
                metrics, predictions, fitted = cv_ensemble(
                    rows, prediction_time, task, factories, numeric, categorical, method)
                combinations[prediction_time] = {**details, "fitted": fitted}
                if nested_members:
                    evaluation = "nested"
            elif run.step == "3.2":
                metrics, predictions, perm, contributions = cv_importance(
                    rows, prediction_time, task, make_model, group_map)
                permutation.append(perm)
                shap.append(contributions)
            elif run.step == IMPACT_STEP and run.variant == "full":
                metrics, predictions, perm, contributions, shape = column_importance(
                    rows, prediction_time, task, make_model, numeric, categorical)
                permutation.append(perm)
                shap.append(contributions)
                shapes.append(shape)
            elif run.step == "3.3" and run.variant in ("forward", "backward"):
                metrics, predictions, selections = nested_groups(
                    rows, prediction_time, task, make_model, group_map, run.variant)
                group_choices.extend(selections)
                evaluation = "nested"
            elif run.nested:
                weather_stage = (partial(weather_group_variants, run, prediction_time)
                                 if nested_variants and run.variant == "auto_groups" and run.weather_groups
                                 else None)
                table, metrics, predictions = nested_search(
                    rows, prediction_time, task, make_model, configs, numeric, categorical,
                    variants=nested_variants, weather_variants=weather_stage)
                tables.append(table)
                chosen[prediction_time] = {}
                for choice in table.loc[table["chosen"]].itertuples():
                    decision = {"config_id": int(choice.config_id), "params": configs[choice.config_id]}
                    if nested_variants:
                        decision["feature_variant"] = choice.feature_variant
                    if weather_stage:
                        decision["weather_variant"] = choice.weather_variant
                    chosen[prediction_time][str(choice.outer_fold)] = decision
                print(f"{run.name} {prediction_time}: {SCORE[task]} "
                      f"{metrics[SCORE[task]].mean():.4f}, "
                      f"{table['cpu_seconds'].sum() / 60:.1f} CPU-min searching", flush=True)
            else:
                metrics, predictions = cross_validate(
                    rows, prediction_time, task, make_model, numeric, categorical)
            all_metrics.append(metrics)
            all_predictions.append(predictions)
            features[prediction_time] = {"numeric": numeric, "categorical": categorical}
    if not all_metrics:
        return None
    config = {"name": run.name, "step": run.step, "task": task, "model": run.model,
              "target": TARGETS[task], **run.arm_flags, "features": features,
              "feature_set": feature_set, "variant": run.variant, "evaluation": evaluation,
              "git_commit": revision,
              "chosen": {pt: chosen[pt] for pt in features if pt in chosen}}
    if source:
        config["configuration_source"] = str((source / "config.json").relative_to(FLAT_SEARCHES))
    if run.nested:
        config["search"] = {"n_configs": len(configs), "selection": f"inner mean {SCORE[task]}"}
        if run.variant in AUTO_VARIANTS:
            count = min(FEATURE_SCREEN_CONFIGS, len(configs))
            config["search"]["feature_selection"] = f"best inner mean over the first {count} configurations"
            if run.variant == "auto_groups" and run.weather_groups:
                config["search"]["weather_selection"] = (
                    "on the chosen variant: all weather, none, or one weather group dropped; "
                    f"best inner mean over the first {count} configurations, ties keep all weather")
        elif run.step == "0.8" and run.variant:
            config["evaluation"] = "nested tuning, exploratory variant"
        if run.model in TABM:
            # the library default and four drawn settings (step 11.6), written out so that the audit can check them
            config["search"]["candidates"] = configs
    if group_choices:
        config["group_choices"] = group_choices
    if combinations:
        config["combination"] = combinations
    if run.variant == "l1":
        config["solver"] = L1_LOGISTIC
        if not all(metrics["converged"].all() for metrics in all_metrics):
            config["evaluation"] = "exploratory"
    if run.step in NEURAL:
        config["calendar"] = run.calendar or "native"
    if run.step == "7.4":
        # RealMLP and TabM: the device of the fits. Runs saved without this entry were fitted on the CPU.
        config["device"] = device_record()
    if budgets:
        config["cpu_budgets"] = budgets
    out, _ = save_run(results_dir, run.name, config, pd.concat(all_metrics, ignore_index=True),
                      pd.concat(all_predictions, ignore_index=True))
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(out / "search_results.csv", index=False)
    if permutation:
        pd.concat(permutation, ignore_index=True).to_csv(out / "permutation.csv", index=False)
        if not all(table.empty for table in shap):  # step 11.8: only LightGBM has SHAP values
            pd.concat(shap, ignore_index=True).to_csv(out / "shap.csv", index=False)
    if shapes and not all(table.empty for table in shapes):
        pd.concat(shapes, ignore_index=True).to_csv(out / "shap_shape.csv", index=False)
    if run.step == "6.2":
        from final_analysis import calibration_reliability
        from result_plots import calibration_plot
        adjusted = calibration_reliability(pd.concat(all_predictions, ignore_index=True))
        reference = latest_run(results_dir, tuning_reference(run))
        original = calibration_reliability(pd.read_parquet(reference / "oof_predictions.parquet"))
        adjusted.to_csv(out / "calibration.csv", index=False)
        calibration_plot({"uncalibrated": original, run.variant: adjusted}, out / "calibration.svg")
    print(out, flush=True)
    return out


def select_groups(run, groups):
    if run.step == "3.1":
        if run.variant == "timetable":
            return {"timetable"}
        if run.variant != "full":
            return dict(ablations(groups)).get(run.variant)
    if run.step == "3.4" and run.variant not in ("full", "weather_extremes"):
        railway = set(feature_groups("1h")) & groups.keys()
        # The observed and the forecast group of the subset, as far as the feature set has them.
        return railway | ({run.variant, f"forecast_{run.variant}"} & groups.keys())
    return set(groups)


def run_tabgns(run, rows, prediction_time, task, factory, numeric, categorical, results_dir):
    from cv import fit_fold
    from folds import cv_folds

    reference = latest_run(results_dir, Run("7.1", NEURAL["7.1"][task == "severity"],
                                           calendar=run.calendar, **run.arm_flags))
    config = json.loads((reference / "config.json").read_text())
    if config["calendar"] != (run.calendar or "native"):
        raise ValueError("TabGNS and the MLP baseline must use the same calendar encoding")
    search = pd.read_csv(reference / "search_results.csv")
    refit = pd.read_csv(reference / "fold_metrics.csv")
    budgets = (search.loc[search["prediction_time"].eq(prediction_time)]
               .groupby("outer_fold")["cpu_seconds"].sum()
               + refit.loc[refit["prediction_time"].eq(prediction_time)].set_index("fold")["fit_cpu_seconds"])
    results = []
    for fold, training, validation in cv_folds(rows):
        budget = float(budgets[fold])
        results.append(fit_fold(rows.loc[training], rows.loc[validation], prediction_time, fold, task,
                                partial(factory, cpu_budget=budget), numeric, categorical))
    metrics, predictions = zip(*results)
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True), budgets.to_dict()


def evaluate_pool(run, inputs_dir, results_dir, prediction_times, revision):
    if tuple(prediction_times) != tuple(PREDICTION_TIMES):
        raise ValueError("pooling requires all five prediction times")
    rows = pd.concat([load_advanced_rows(pt, inputs_dir=inputs_dir, **run.arm_flags)
                      for pt in prediction_times], ignore_index=True)
    task = MODELS[run.model][0]
    numeric, categorical = feature_columns("1h", **run.arm_flags)
    categorical.append("prediction_time")
    # One set of parameters for the pooled model. Freeze the 1 h flat-search choice.
    factory = fixed_factory(run.model, run.flat_weather, "1h")
    with threadpool_limits(limits=1):
        metrics, predictions = pooled_cv(rows, task, factory, numeric, categorical)
    config = {"step": run.step, "task": task, "model": run.model, **run.arm_flags, "git_commit": revision,
              "evaluation": "exploratory", "features": {"numeric": numeric, "categorical": categorical},
              "chosen": flat_choices(run.model, run.flat_weather)["1h"],
              "configuration_source": str(flat_search_path(run.model, run.flat_weather).relative_to(FLAT_SEARCHES))}
    out, _ = save_run(results_dir, run.name, config, metrics, predictions)
    print(out, flush=True)
    return out


def device_record() -> dict:
    """The device RealMLP and TabM were fitted on, with the GPU's name where there is one."""
    device = tabkit_device()
    record = {"name": device}
    if device.startswith("cuda"):
        import torch
        record["gpu"] = torch.cuda.get_device_name(torch.device(device))
    return record


def compare_ensemble_to_members(run, out, results_dir, task):
    """Compare an exploratory ensemble with its strongest single member at each horizon."""
    config = json.loads((out / "config.json").read_text())
    if run.step == "5.1":
        members = [results_dir / name for name in config["members"]]
    else:
        recipe = next(iter(config["combination"].values()))
        members = [latest_run(results_dir, Run("0.7", name, **run.arm_flags))
                   for name in recipe["members"]]
    score = f"{SCORE[task]}_mean"
    means = pd.concat({path: pd.read_csv(path / "summary.csv").set_index("prediction_time")[score]
                       for path in members}, axis=1)
    leaders = means.idxmin(axis=1)
    tables = []
    for reference in leaders.unique():
        differences = compare_runs(reference, out, task, subset_times=True)
        selected = differences["prediction_time"].map(leaders).eq(reference)
        table = differences.loc[selected].copy()
        table.insert(0, "reference", str(reference.relative_to(results_dir)))
        table["evaluation"] = "exploratory"
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_csv(out / "paired_vs_base.csv", index=False)


def compare_to_base(run, out, results_dir, *, require_reference=False):
    standalone = ("4.2", "6.1", "6.3", "6.5", *NEURAL)
    if out is None or (not run.variant and run.step not in standalone):
        return
    if run.variant in ("route_native", "full", "timetable"):
        return
    if run.arm == PHASE11_ARMS[-1] and run.step != IMPACT_STEP:
        return  # all weather exists only with automatically chosen groups: no plain run to compare with (step 11.5)
    task = MODELS[run.model][0]
    if run.step in ("5.1", "5.3", "5.4"):
        try:
            compare_ensemble_to_members(run, out, results_dir, task)
        except FileNotFoundError as error:
            # a member run, or its saved predictions (which are not in git), is not on this machine
            if require_reference:
                raise
            print(f"{run.name}: comparison pending its member runs ({error})", flush=True)
        return
    if run.step == "1.3":
        reference_run = Run("1.3", run.model, variant="route_native")
    elif run.step.startswith("3.") or run.step == IMPACT_STEP:
        variant = "timetable" if run.variant.startswith("add_") else "full"
        reference_run = Run(run.step, run.model, variant=variant, **run.arm_flags)
    elif run.step in ("7.2", "7.3", "7.4", "7.5"):
        reference_run = Run("7.1", NEURAL["7.1"][task == "severity"], calendar=run.calendar, **run.arm_flags)
    elif run.step in standalone:
        reference_model = LIGHTGBM[task == "severity"]
        reference_run = (Run("0.7", reference_model, **run.arm_flags) if run.step == "4.2"
                         else Run("0.8", reference_model, nested=True, **run.arm_flags))
    elif run.variant == "top5_nested" or run.step == "6.2":
        reference_run = tuning_reference(run)
    elif run.nested:
        reference_run = Run(run.step, run.model, nested=True, **run.arm_flags)
    else:
        reference_run = Run("0.7", run.model, **run.arm_flags)
    try:
        reference = latest_run(results_dir, reference_run)
        # A result folder from git has no predictions (oof_predictions.parquet is not committed), so on a fresh
        # clone, as on Kaggle or Colab, the run to compare with can be there without them.
        if not (reference / "oof_predictions.parquet").is_file():
            raise FileNotFoundError(f"the saved predictions of the run to compare with are missing: {reference}")
    except FileNotFoundError:
        if require_reference:
            raise
        print(f"{run.name}: comparison pending {reference_run.name}", flush=True)
        return
    comparison = compare_runs(reference, out, task, subset_times=True)
    comparison.insert(0, "reference", str(reference.relative_to(results_dir)))
    evaluations = {json.loads((path / "config.json").read_text())["evaluation"]
                   for path in (reference, out)}
    # Every comparison with a Phase 11 feature set is exploratory, also where the tuning is nested (rule 4).
    if run.heat or run.extreme_weather or not evaluations <= {"nested", "prespecified"}:
        comparison["evaluation"] = "exploratory"
    else:
        comparison["evaluation"] = "nested" if "nested" in evaluations else "prespecified"
    comparison.to_csv(out / "paired_vs_base.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("0.7", "0.8", *VARIANTS, "3.1", "3.2", "3.3", "3.4",
                                         *DECOMPOSED, "4.2", "5.1", "5.2", "5.3", "5.4",
                                         "6.1", "6.2", "6.3", "6.5", "6.6", *NEURAL, "8.2", "8.3", "8.4",
                                         IMPACT_STEP))
    parser.add_argument("--inputs-dir", type=Path, default=ADVANCED)
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    parser.add_argument("--prediction-time", nargs="+", choices=PREDICTION_TIMES, default=PREDICTION_TIMES)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--n-configs", type=int,
                        help=f"configuration count for steps 0.8 and 6.1 (default {SEARCH_CONFIGS})")
    parser.add_argument("--model", nargs="+", choices=MODELS)
    parser.add_argument("--phase11", action="store_true",
                        help="the runs of Phase 11 with this step's design (heat, extreme weather and the forecast "
                             f"combinations, D21) instead of the earlier ones; steps {', '.join(PHASE11_STEPS)}")
    parser.add_argument("--weather-arm", nargs="+", choices=(*ARMS, *PHASE11_ARMS),
                        help="run only these feature sets: railway only, observed weather, forecasts (D17), both, "
                             "or one of the feature sets of Phase 11")
    parser.add_argument("--variant", nargs="+", help="run only these listed variants")
    parser.add_argument("--device", default="cpu",
                        help="device for the RealMLP and TabM fits of step 7.4, for example cuda (default cpu); "
                             "every other model runs on the CPU. With several GPUs, choose one per process "
                             "with CUDA_VISIBLE_DEVICES")
    parser.add_argument("--compare-only", action="store_true", help="compare saved runs without refitting")
    parser.add_argument("--calendar", choices=VARIANTS["1.1"], help="Phase 1 calendar encoding for neural runs")
    parser.add_argument("--nested-variant", choices=(*AUTO_VARIANTS, *PHASE2_GROUPS, "all_groups", *REPRESENTATIONS,
                                                      "route_target"))
    args = parser.parse_args()
    if args.n_configs is not None and (args.n_configs < 1 or args.step not in ("0.8", "6.1")):
        parser.error("--n-configs must be positive and applies only to steps 0.8 and 6.1")
    if args.step in LATE_STEPS and not set(args.prediction_time) & CURRENT_DELAY_TIMES:
        parser.error(f"step {args.step} needs at least one of 1h, 20min or 0min")
    if args.device != "cpu" and args.step != "7.4":
        parser.error("--device applies only to step 7.4 (RealMLP and TabM)")
    os.environ[DEVICE_VARIABLE] = args.device
    if args.phase11 and (args.step not in PHASE11_STEPS or args.nested_variant or args.n_configs is not None
                         or args.calendar):
        parser.error(f"--phase11 is for steps {', '.join(PHASE11_STEPS)}, without --nested-variant, --n-configs "
                     "or --calendar: its runs are listed with their variants and budgets")
    if args.step == IMPACT_STEP:
        if args.phase11 or args.weather_arm or args.nested_variant or args.calendar or args.n_configs is not None:
            parser.error(f"step {IMPACT_STEP} has its own runs (feature_impact.py): choose among them with "
                         "--model and --variant only")
        runs = list(impact_runs())
    else:
        runs = list(phase11_runs(args.step) if args.phase11 else registered_runs(args.step))
    if args.n_configs is not None:
        runs = [replace(run, n_configs=args.n_configs) for run in runs]
    if not args.variant:
        runs = [run for run in runs if run.variant != "plus_neural"]
    if args.model:
        runs = [run for run in runs if run.model in args.model]
    if args.weather_arm:
        runs = [run for run in runs if run.arm in args.weather_arm]
    if args.variant:
        runs = [run for run in runs if run.variant in args.variant]
    if args.calendar:
        if args.step not in NEURAL and not (args.step == "5.1" and args.variant == ["plus_neural"]):
            parser.error("--calendar is only for neural runs and their average")
        runs = [replace(run, calendar=args.calendar) for run in runs]
    if args.nested_variant:
        if args.step != "0.8":
            parser.error("--nested-variant is only for the nested booster search")
        runs = [replace(run, variant=args.nested_variant) for run in runs
                if run.model in NESTED_VARIANT_MODELS
                and (run.flat_weather or not args.nested_variant.startswith("weather_"))]
    if not runs or args.jobs < 1:
        parser.error("choose at least one registered model and a positive job count")
    if args.compare_only:
        for run in runs:
            compare_to_base(run, latest_run(args.results_dir, run), args.results_dir,
                            require_reference=True)
        return
    evaluate = partial(evaluate_run, inputs_dir=args.inputs_dir, results_dir=args.results_dir,
                       prediction_times=tuple(dict.fromkeys(args.prediction_time)))
    if args.jobs == 1:
        outputs = list(map(evaluate, runs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            outputs = list(pool.map(evaluate, runs))
    for run, out in zip(runs, outputs):
        compare_to_base(run, out, args.results_dir)


if __name__ == "__main__":
    main()
