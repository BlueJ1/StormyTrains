"""Experiment names and the variants listed before running."""
from __future__ import annotations

from dataclasses import dataclass, replace

import _paths  # noqa: F401  shared modelling code and dataset builders
from corridor_transfer import METHODS as CORRIDOR_METHODS
from experiment_models import (CATBOOST, DISTRIBUTION_CLASSIFIERS, DISTRIBUTIONS, EBM, LIGHTGBM, LINEAR, NEURAL,
                               RANDOM_FOREST, SVR, XGBOOST)
from features import CURRENT_DELAY_TIMES, PHASE2_GROUPS, feature_columns, feature_groups
from group_selection import ablations
from representations import route_representation

DECOMPOSED = {"4.1": (LIGHTGBM[1], "cancellation_then_class"),
              "4.3": (LIGHTGBM[1], "cancellation_then_ordinal"),
              "4.4": (LIGHTGBM[0], "mixture_of_experts"),
              "4.5": (LIGHTGBM[0], "change_then_level")}
SEARCH_CONFIGS = 20
# The models whose step 0.8 runs also have the nested feature variants (auto_groups and the others).
# The random forests and SVR have the plain nested search only.
NESTED_VARIANT_MODELS = (*LIGHTGBM, *XGBOOST)


@dataclass(frozen=True)
class Run:
    step: str
    model: str
    weather: bool = False
    variant: str = ""
    diagnostic: bool = False
    nested: bool = False
    calendar: str = ""
    n_configs: int = SEARCH_CONFIGS
    forecast: bool = False

    @property
    def arm(self):
        """railway, weather (observed), forecast or weather_forecast (D17)."""
        return "_".join(name for name, used in (("weather", self.weather), ("forecast", self.forecast))
                        if used) or "railway"

    @property
    def flat_weather(self):
        """The feature set whose flat-search configuration a fixed-configuration run uses (D2).

        The forecast runs reuse the observed-weather configuration (forecast decision D17)."""
        return self.weather or self.forecast

    @property
    def name(self):
        suffix = ("_weather" if self.weather else "") + ("_forecast" if self.forecast else "")
        suffix += f"_{self.variant}" if self.variant else ""
        if self.calendar:
            suffix += f"_{self.calendar}"
        return f"advanced_{self.step.replace('.', '_')}_{self.model}{suffix}"


ARMS = ("railway", "weather", "forecast", "weather_forecast")
FORECAST_ARMS = ({"weather": False, "forecast": True}, {"weather": True, "forecast": True})


def registered_runs(step: str):
    """Every feature set run for a step: railway only, observed weather and the two forecast sets (D17)."""
    if step == "3.1":
        # The group ablations follow each feature set's own groups, so the set with both sources has eight more.
        yield from observed_runs(step)
        for arm in FORECAST_ARMS:
            yield from ablation_runs(**arm)
        return
    for run in observed_runs(step):
        yield run
        if run.weather and has_forecast_arms(run):
            for arm in FORECAST_ARMS:
                yield replace(run, **arm)


def has_forecast_arms(run):
    """False for XGBoost with nested tuning, CatBoost and the runs built on them (forecast runs, step 10.9, 17 November 2026)."""
    excluded = (*XGBOOST, *CATBOOST)
    if run.model in CATBOOST or (run.nested and run.model in excluded):
        return False
    if run.variant in ("plus_catboost", "plus_neural"):
        return False
    if run.variant == "top5_nested" or run.step == "6.2":
        return tuning_reference(run).model not in excluded
    return True


def ablation_runs(weather=True, forecast=False):
    variants = [name for name, _ in ablations(feature_groups("1h", weather, forecast))]
    for model in (*LINEAR, *LIGHTGBM):
        for variant in ("full", "timetable", *variants):
            yield Run("3.1", model, weather, variant=variant, forecast=forecast)


def observed_runs(step: str):
    """The feature sets with railway inputs only or with observed weather, as they were before forecasts were added (D17)."""
    if step == "3.1":
        yield from ablation_runs()
        return
    if step == "0.7":
        for model in ("class_shares", "training_mean"):
            yield Run(step, model)
        for model in (*LINEAR, *LIGHTGBM, *XGBOOST):
            for weather in (False, True):
                yield Run(step, model, weather)
                yield Run(step, model, weather, variant="recorded_route", diagnostic=True)
        return
    if step == "0.8":
        # Random forests and SVR added 25 November 2026, after the boosters, so earlier runs keep their order.
        for model in (*LIGHTGBM, *XGBOOST, *RANDOM_FOREST, *SVR):
            for weather in (False, True):
                yield Run(step, model, weather, nested=True)
        return
    if step == "3.2":
        for model in LIGHTGBM:
            yield Run(step, model, weather=True)
        return
    if step == "3.3":
        for model in LINEAR:
            variants = ("full", "forward", "backward", "l1") if model == "logistic_regression" else (
                "full", "forward", "backward")
            for weather in (False, True):
                for variant in variants:
                    yield Run(step, model, weather=weather, variant=variant)
        return
    if step == "3.4":
        for model in LIGHTGBM:
            for variant in ("full", "temperature", "wind", "snow", "weather_extremes"):
                yield Run(step, model, weather=True, variant=variant)
        return
    if step in DECOMPOSED:
        model, variant = DECOMPOSED[step]
        for weather in (False, True):
            yield Run(step, model, weather=weather, variant=variant)
        return
    if step in ("4.2", "6.5"):
        for model in DISTRIBUTION_CLASSIFIERS if step == "4.2" else DISTRIBUTIONS:
            for weather in (False, True):
                yield Run(step, model, weather)
        return
    if step.startswith("5.") or step == "6.2":
        yield from ensemble_runs(step)
        return
    if step in ("6.1", "6.3", "6.6"):
        models = {"6.1": CATBOOST, "6.3": EBM, "6.6": LIGHTGBM[:1]}[step]
        variants = ("huber", "log_shift") if step == "6.6" else ("",)
        for model in models:
            for weather in (False, True):
                for variant in variants:
                    yield Run(step, model, weather=weather, variant=variant, nested=step == "6.1")
        return
    if step in NEURAL:
        for model in NEURAL[step]:
            for weather in (False, True):
                yield Run(step, model, weather=weather, nested=step in ("7.1", "7.2", "7.5"))
        return
    if step in ("8.2", "8.4"):
        for model in LIGHTGBM:
            for weather in (False, True):
                yield Run(step, model, weather, variant="pooled" if step == "8.2" else "network_transfer")
        return
    if step == "8.3":
        for model in LIGHTGBM:
            for method in CORRIDOR_METHODS:
                yield Run(step, model, variant=method)
        return
    models = LIGHTGBM if step == "1.5" else (*LINEAR, *LIGHTGBM)
    for variant in VARIANTS[step]:
        for model in models:
            if variant != "hour_weekday" or model in LINEAR:
                if variant == "route_onehot" and model in LINEAR:
                    continue
                if variant == "delay_missing" and model in LINEAR:
                    continue
                yield Run(step, model, weather=step == "1.5", variant=variant)


VARIANTS = {
    "1.1": ("calendar_integer", "calendar_cyclic", "calendar_splines", "calendar_combined"),
    "1.2": ("minute_of_day", "day_of_year", "hour_weekday"),
    "1.3": ("route_native", "route_onehot", "route_frequency", "route_target"),
    "1.4": ("delay_clipped", "delay_log", "delay_bins", "delay_missing"),
    "1.5": ("weather_extremes", "weather_change"),
    "2.1": ("recent_reliability",),
    "2.2": ("planned_timetable",),
    "2.3": ("holidays",),
    "2.4": ("delay_dynamics",),
    "2.all": ("all_groups",),
}


def ensemble_runs(step):
    for weather in (False, True):
        if step == "6.2":
            for model in (LIGHTGBM[1], XGBOOST[1], CATBOOST[1]):
                for variant in ("temperature", "isotonic"):
                    yield Run(step, model, weather, variant)
            continue
        if step == "5.2":
            for model in (*LIGHTGBM, *XGBOOST):
                for variant in ("seeds", "top5_flat", "top5_nested"):
                    yield Run(step, model, weather, variant)
            continue
        for model in LIGHTGBM:
            variants = ("mean", "plus_linear", "plus_catboost", "plus_neural") if step == "5.1" else (
                "greedy",) if step == "5.3" else ("stack",)
            for variant in variants:
                yield Run(step, model, weather, variant)
            if step == "5.1" and model == LIGHTGBM[1]:
                yield Run(step, model, weather, "geometric")


def latest_run(results_dir, run):
    root = results_dir / run.name
    paths = [p for p in root.glob("*") if (p / "config.json").is_file()]
    if not paths:
        raise FileNotFoundError(f"run the model it is compared with first: {root}")
    return max(paths)


def tuning_reference(run):
    """The single booster with nested tuning that bagging or calibration is compared with."""
    step = "6.1" if run.model in CATBOOST else "0.8"
    return Run(step, run.model, run.weather, nested=True, forecast=run.forecast)


def weather_group_variants(run, prediction_time, variant):
    """Weather selection step of the automatically chosen feature groups (step 0.8; decided
    23 November 2026, review of PR #18).

    Starting from the railway groups chosen in the first step: keep all of the feature set's
    weather groups, keep none, or drop one group at a time. Its observed and forecast groups
    count separately. None for other runs and for railway-only runs."""
    if run.variant != "auto_groups" or not run.flat_weather:
        return None
    factory, numeric, categorical = variant
    railway = feature_groups(prediction_time)
    groups = feature_groups(prediction_time, run.weather, run.forecast)
    weather = [group for group in groups if group not in railway]

    def without(dropped):
        columns = {column for group in dropped for column in (*groups[group][0], *groups[group][1])}
        return (factory, [column for column in numeric if column not in columns],
                [column for column in categorical if column not in columns])
    return {"all_weather": variant, "no_weather": without(weather),
            **{f"drop_{group}": without([group]) for group in weather}}


LATE_STEPS = ("1.4", "2.4", "4.5", "7.5", "8.4")
LATE_VARIANTS = (*VARIANTS["1.4"], "delay_dynamics")


AUTO_VARIANTS = ("auto_groups", "auto_representations")


def nested_feature_variants(run, prediction_time, task, factory):
    if run.variant not in AUTO_VARIANTS:
        return None
    numeric, categorical = feature_columns(prediction_time, run.weather, forecast=run.forecast)
    variants = {"base": (factory, numeric, categorical)}
    late = prediction_time in CURRENT_DELAY_TIMES
    if run.variant == "auto_groups":
        groups = [group for group in PHASE2_GROUPS if late or group != "delay_dynamics"]
        for group in (*groups, "all_groups"):
            num, cat = feature_columns(prediction_time, run.weather, feature_set=group,
                                       forecast=run.forecast)
            variants[group] = factory, num, cat
    else:
        for step in ("1.1", "1.2", "1.3", "1.4"):
            if step == "1.4" and not late:
                continue
            for name in VARIANTS[step]:
                if name == "hour_weekday":
                    continue  # This comparison is listed only for linear models.
                cat = [*categorical, "route_id"] if step == "1.3" else categorical
                variants[name] = ((factory, numeric, cat) if name == "route_native"
                                  else route_representation(name, task).wrap(factory, numeric, cat))
    return variants
