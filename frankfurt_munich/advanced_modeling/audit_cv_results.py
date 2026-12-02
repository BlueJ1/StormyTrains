"""Output audit of the CV runs: every active run, in its latest run directory.

Checks per run: the run files exist; the run was made from the given commit
with a clean tree; the summary has exactly the expected horizons and its means
equal the fold means; each horizon has five folds; the out-of-fold predictions
cover each CV row of the task once (severity: all rows, delay: completed
journeys), in the row's committed fold, and are finite (probabilities
nonnegative, summing to one); and the fold scores recomputed from them equal
fold_metrics.csv.

Usage (the CV rerun on the corrected inputs, finishing plan B4, used commit 7e0e96a for the
railway-only and weather runs; the forecast CV runs, finishing plan B17, are audited on their
own commit with --arm forecast weather_forecast):
    .venv/bin/python frankfurt_munich/advanced_modeling/audit_cv_results.py --commit <sha> [--arm ...]

By default only the railway-only and observed-weather runs are audited. --commit takes several
hashes when runs were repeated at a later commit; each run must record one of them.

--phase11 audits the 164 runs of Phase 11 instead (experiment_specs.phase11_runs; heat, extreme
weather, the forecast combinations and the runs that Phase 11 adds on earlier feature sets), all
feature sets unless --arm names some. For these runs the audit also checks that the saved
configuration is that of the run (metadata_problems): its name, step, task, model, variant and
feature set are recorded and right; the nested search has the planned number of candidates and
selection steps, and chosen settings for exactly the planned prediction times and outer folds 1
to 5, each the planned candidate with its number (for TabM the five saved candidates are those of
step 11.6); a fixed configuration comes from exactly the planned flat search, with that search's
settings saved at each planned prediction time; an average's members are the step 0.7 runs of the
same feature set; and the weighted ensemble and stacking name, at each planned prediction time,
their fitted members and the flat search of each. A TabM run made before Phase 11, which has no search and lies in the same folder, fails
this check.

The exit code is 0 when every selected run passes, 1 when a run fails, and 2 when no run matches
the selection.

--accept-b17-dirty-flag exists for the forecast CV runs (finishing plan B17) only (students' decision, 20 November 2026):
the forecast runs were made from commit 7300d61, before cv.git_commit anchored its results/
exclusion at the repository top. Unanchored, it applied only below frankfurt_munich/modeling, so
every run started after the first new run folder appeared recorded "<sha> (uncommitted changes)"
although only results/ had changed. With the option the audit accepts that flag on the forecast
runs for that commit only, and only when it is one of the commits given.
"""
import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
from advanced_data import ADVANCED_RESULTS
from cv import PROBA_COLUMNS, TARGETS
from data import PREDICTION_TIMES, load_rows
from experiment_models import MODELS, NEURAL, TABM, configuration_source, flat_choices, tabm_candidates
from experiment_specs import (ARMS, AUTO_VARIANTS, DECOMPOSED, LATE_STEPS, LATE_VARIANTS, NESTED_VARIANT_MODELS,
                              PHASE11_ARMS, PHASE11_STEPS, SOURCES, VARIANTS, average_members, fitted_members,
                              impact_runs, phase11_runs, registered_runs)
from feature_impact import STEP as IMPACT_STEP, variant_columns
from features import CURRENT_DELAY_TIMES
from metrics import class_log_loss, rmse
from tuning import sample_configs

STEPS = ["0.7", "0.8", *VARIANTS, "3.1", "3.2", "3.3", "3.4", *DECOMPOSED, "4.2", "5.1", "5.2",
         "5.3", "5.4", "6.1", "6.2", "6.3", "6.5", "6.6", *NEURAL, "8.2", "8.3", "8.4"]


def active_arms(steps):
    arms = []
    for step in steps:
        for run in registered_runs(step):
            arms.append(run)
            if step == "0.8" and run.model in NESTED_VARIANT_MODELS:
                arms.append(replace(run, variant="auto_groups"))
    return arms


def task_of(run):
    model = run.model
    if model in MODELS:
        return MODELS[model][0]
    return "severity" if "classifier" in model or model.endswith("_severity") else "delay"


ROWS = {}


def cv_rows(pt):
    if pt not in ROWS:
        ROWS[pt] = load_rows(pt)[["journey_id", "fold", "severity_class", "arrival_delay_min"]]
    return ROWS[pt]


DIRTY_FLAG = " (uncommitted changes)"
B17_COMMIT = "7300d61bf69e7c504b15a327c48092b6a8532481"
DEFAULT_ARMS = ("railway", "weather")


def same_settings(saved, planned):
    """Saved settings equal the planned ones, floats up to a relative 1e-12. The candidate draws can differ in the
    last binary digit between processor types (x86 and arm64, finishing plan H3, 1 December 2026)."""
    if not isinstance(saved, dict) or saved.keys() != planned.keys():
        return False
    def same(saved_value, value):
        if isinstance(saved_value, bool) != isinstance(value, bool):   # True == 1.0 in Python
            return False
        if isinstance(value, float) and isinstance(saved_value, (int, float)):
            return math.isclose(saved_value, value, rel_tol=1e-12, abs_tol=0)
        return saved_value == value

    return all(same(saved[key], value) for key, value in planned.items())


def commit_ok(recorded, commits, run, accept_flagged=False):
    commits = (commits,) if isinstance(commits, str) else tuple(commits)
    if recorded in commits:
        return True
    return (accept_flagged and run.forecast and B17_COMMIT in commits
            and recorded == B17_COMMIT + DIRTY_FLAG)


def candidates(run):
    """The settings that the nested search of a Phase 11 run tries (steps 11.5 and 11.6), as JSON saves them."""
    if run.model in TABM:
        configs = tabm_candidates()
    else:
        configs = sample_configs(MODELS[run.model][2], n=8 if run.step in NEURAL else run.n_configs)
    return json.loads(json.dumps(configs))


def horizons(run):
    """The prediction times a run covers: all five, or 1 h, 20 min and 0 min for a design that needs the current delay."""
    if run.step == IMPACT_STEP:  # a column of the current-delay group exists from 1 h on only (step 11.8)
        return [pt for pt in PREDICTION_TIMES if variant_columns(run.variant, pt) is not None]
    # the current-delay group exists only at 1h, 20min and 0min, so its group ablations (step 3.1) cover only those
    late = (run.step in LATE_STEPS or run.variant in LATE_VARIANTS
            or (run.step == "3.1" and run.variant in ("add_delay", "drop_delay")))
    return [pt for pt in PREDICTION_TIMES if not late or pt in CURRENT_DELAY_TIMES]


def feature_set(config):
    """The switches of the feature set in a saved configuration; a switch that is not recorded reads as off."""
    return {source: bool(config.get(source, False)) for source in SOURCES}


def metadata_problems(run, config, phase11=False, results_dir=None):
    """Where a saved configuration is not that of the run; empty when it is.

    Always: step, model, variant, the four switches of the feature set, and whether a nested search
    is recorded. A run saved before a switch existed has no entry for it, which reads as off. All
    730 runs of the earlier phases pass, apart from the eight TabM runs with the library's default
    settings: TabM now has a search (step 11.6) and the new runs are saved in the same folders.

    With phase11, the configuration must be the one that the Phase 11 code writes for this run
    (phase11_problems): every entry above must be recorded, and the search, the fixed configuration
    and the members must be the planned ones."""
    problems = []
    for key, expected in (("step", run.step), ("model", run.model), ("variant", run.variant)):
        if config.get(key, expected) != expected:
            problems.append(f"{key} {config[key]!r}, expected {expected!r}")
    saved = feature_set(config)
    if saved != run.arm_flags:
        used = "_".join(source for source in SOURCES if saved[source]) or "railway"
        problems.append(f"feature set {used}, expected {run.arm}")
    search = config.get("search")
    if run.nested and search is None:
        problems.append("no nested search recorded" + (
            " (a TabM run with the library's default settings, made before Phase 11)" if run.model in TABM else ""))
    if not run.nested and search is not None:
        problems.append("a nested search is recorded for a run without one")
    return problems + (phase11_problems(run, config, results_dir) if phase11 else [])


def phase11_problems(run, config, results_dir):
    """What only a run made by the Phase 11 code records, checked against the plan.

    Identity: name, task, step, model, variant and the four switches are all recorded. Search
    (11.5, 11.6): the number of candidates, the selection steps, and chosen settings for exactly
    the planned prediction times and outer folds 1 to 5, each the planned candidate with its
    number; for TabM the five candidates themselves are saved and are those of step 11.6. Fixed
    configuration: exactly the flat search of the plan (the railway-only one with heat or extreme
    weather alone, the observed-weather one with forecasts; none for a model without a search),
    and the saved settings are those of that search at exactly the planned prediction times.
    Averages (5.1): the members are the step 0.7 runs of the same feature set, in the planned
    order. Weighted ensemble and stacking (5.3, 5.4): at exactly the planned prediction times, the
    fitted members and the flat search of each."""
    planned_times = horizons(run)
    problems = [f"{key} is not recorded" for key in ("step", "model", "variant", *SOURCES) if key not in config]
    for key, expected in (("name", run.name), ("task", task_of(run))):
        if config.get(key) != expected:
            problems.append(f"{key} {config.get(key)!r}, expected {expected!r}")
    search = config.get("search")
    if run.nested and search is not None:
        planned = candidates(run)
        if search.get("n_configs") != len(planned):
            problems.append(f"search over {search.get('n_configs')} candidates, expected {len(planned)}")
        if run.model in TABM and "candidates" not in search:
            problems.append("the TabM candidates are not recorded")
        elif run.model in TABM and not (isinstance(search["candidates"], list)
                                        and len(search["candidates"]) == len(planned)
                                        and all(map(same_settings, search["candidates"], planned))):
            problems.append("the TabM candidates are not the five of step 11.6")
        expected = {"feature_selection": run.variant in AUTO_VARIANTS,
                    "weather_selection": run.variant == "auto_groups" and run.weather_groups}
        for step, wanted in expected.items():
            if (step in search) != wanted:
                problems.append(f"{step} {'missing' if wanted else 'recorded for a run without it'}")
        chosen = config.get("chosen", {})
        if {pt: set(folds) for pt, folds in chosen.items()} != dict.fromkeys(planned_times, set("12345")):
            problems.append("the chosen settings do not cover exactly the planned prediction times "
                            f"({', '.join(planned_times)}) and outer folds 1 to 5")
        decisions = [decision for folds in chosen.values() for decision in folds.values()]
        other = sum(type(decision.get("config_id")) is not int   # not a bool, which Python counts as an int
                    or not 0 <= decision["config_id"] < len(planned)
                    or not same_settings(decision.get("params"), planned[decision["config_id"]]) for decision in decisions)
        if other:
            problems.append(f"the chosen settings are not the planned candidate in {other} of {len(decisions)} "
                            "outer folds")
    expected = None if run.nested or run.step == "5.1" else configuration_source(run.model, run.flat_weather)
    if config.get("configuration_source") != expected:
        problems.append(f"fixed configuration from {config.get('configuration_source') or 'no flat search'}, "
                        f"expected {expected or 'none'}")
    if not run.nested and run.step != "5.1":
        # the settings of the flat search at each prediction time (none for a model without a search)
        choices = flat_choices(run.model, run.flat_weather)
        fixed = json.loads(json.dumps({pt: choices[pt] for pt in planned_times} if choices else {}))
        if config.get("chosen", {}) != fixed:
            problems.append("the saved fixed settings are not those of the planned flat search at exactly the "
                            f"planned prediction times ({', '.join(planned_times)})")
    if run.step == "5.1":
        members = config.get("members", [])
        expected = [member.name for member in average_members(run)]
        if [Path(member).parts[0] for member in members] != expected:
            problems.append(f"members {members}, expected one run each of {', '.join(expected)}, in this order")
        for member in members:
            member_config = results_dir / member / "config.json"
            if not member_config.is_file():
                problems.append(f"member {member} is missing")
            elif feature_set(json.loads(member_config.read_text())) != run.arm_flags:
                problems.append(f"member {member} has another feature set")
    if run.step in ("5.3", "5.4"):
        names = fitted_members(run.model, run.variant)
        expected = {"members": names,
                    "configuration_sources": {name: configuration_source(name, run.flat_weather) for name in names}}
        recipes = config.get("combination", {})
        if set(recipes) != set(planned_times):
            problems.append("the fitted members are not recorded for exactly the planned prediction times "
                            f"({', '.join(planned_times)})")
        if any({key: recipe.get(key) for key in expected} != expected for recipe in recipes.values()):
            problems.append(f"the fitted members or their configurations are not the planned ones ({expected})")
    return problems


def audit(run, commit, results_dir, accept_flagged=False, phase11=False):
    problems = []
    root = results_dir / run.name
    runs = sorted(p for p in root.glob("*") if (p / "config.json").is_file()) if root.is_dir() else []
    if not runs:
        return None, ["no completed run"]
    out = runs[-1]
    for name in ("config.json", "summary.csv", "fold_metrics.csv"):
        if not (out / name).is_file():
            problems.append(f"missing {name}")
    if problems:
        return out, problems
    config = json.loads((out / "config.json").read_text())
    if not commit_ok(config.get("git_commit"), commit, run, accept_flagged):
        problems.append(f"git_commit {config.get('git_commit')!r}")
    if phase11:
        problems += metadata_problems(run, config, phase11=True, results_dir=results_dir)
    task = config.get("task") or task_of(run)
    expected = horizons(run)
    summary = pd.read_csv(out / "summary.csv").set_index("prediction_time")
    folds = pd.read_csv(out / "fold_metrics.csv")
    if sorted(summary.index) != sorted(expected):
        problems.append(f"horizons {list(summary.index)} != {expected}")
    metrics = ["log_loss", "macro_f1"] if task == "severity" else ["rmse"]
    for pt in summary.index:
        fm = folds[folds.prediction_time.eq(pt)]
        if sorted(fm.fold) != [1, 2, 3, 4, 5]:
            problems.append(f"{pt}: folds {sorted(fm.fold)}")
        for m in metrics:
            if m in fm and not np.isclose(fm[m].mean(), summary.loc[pt, f"{m}_mean"], rtol=0, atol=1e-9):
                problems.append(f"{pt}: summary {m} != fold mean")
    oof_path = out / "oof_predictions.parquet"
    if not oof_path.is_file():
        problems.append("missing oof_predictions.parquet")
        return out, problems
    oof = pd.read_parquet(oof_path)
    target = TARGETS[task]
    for pt in summary.index:
        o = oof[oof.prediction_time.eq(pt)]
        rows = cv_rows(pt)
        if task == "delay":
            rows = rows[rows[target].notna()]
        if o.journey_id.duplicated().any():
            problems.append(f"{pt}: duplicated journeys in OOF")
        if set(o.journey_id) != set(rows.journey_id):
            problems.append(f"{pt}: OOF rows {len(o)} vs CV rows {len(rows)}")
            continue
        merged = o.merge(rows, on="journey_id", suffixes=("", "_ref"))
        if not merged.fold.astype(int).equals(merged.fold_ref.astype(int)):
            problems.append(f"{pt}: OOF fold differs from committed fold")
        if task == "severity":
            p = merged[PROBA_COLUMNS].to_numpy()
            if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1):
                problems.append(f"{pt}: invalid probabilities")
                continue
        else:
            if not np.isfinite(merged.predicted_delay).all():
                problems.append(f"{pt}: non-finite delays")
                continue
        fm = folds[folds.prediction_time.eq(pt)].set_index("fold")
        for fold, part in merged.groupby("fold_ref"):
            y = part[f"{target}_ref"]
            if task == "severity":
                score = {"log_loss": class_log_loss(y, part[PROBA_COLUMNS].to_numpy())}
            else:
                score = {"rmse": rmse(y, part.predicted_delay.to_numpy())}
            for m, value in score.items():
                if m in fm and not np.isclose(value, fm.loc[fold, m], rtol=1e-7, atol=1e-7):
                    problems.append(f"{pt} fold {fold}: recomputed {m} {value:.6f} != {fm.loc[fold, m]:.6f}")
    return out, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", nargs="+", default=STEPS)
    parser.add_argument("--commit", nargs="+", required=True,
                        help="full commit hashes; each run must record one of them")
    parser.add_argument("--results-dir", type=Path, default=ADVANCED_RESULTS)
    parser.add_argument("--arm", nargs="+", choices=(*ARMS, *PHASE11_ARMS),
                        help="audit only these feature sets (default: railway only and observed weather; "
                             "with --phase11, all)")
    parser.add_argument("--phase11", action="store_true", help="audit the runs of Phase 11 instead (D21)")
    parser.add_argument("--impact", action="store_true",
                        help="audit the runs of step 11.8 instead (impact of every feature), with the check of the "
                             "saved configuration that --phase11 makes")
    parser.add_argument("--accept-b17-dirty-flag", action="store_true",
                        help=f"forecast CV runs (finishing plan B17) only: accept '{B17_COMMIT[:7]} (uncommitted changes)' on them")
    args = parser.parse_args()
    if args.impact:
        if args.phase11 or args.arm:
            parser.error("--impact audits all runs of step 11.8, without --phase11 or --arm")
        arms = list(impact_runs())
    elif args.phase11:
        arms = [run for step in PHASE11_STEPS if step in args.steps for run in phase11_runs(step)
                if not args.arm or run.arm in args.arm]
    else:
        arms = [run for run in active_arms(args.steps) if run.arm in (args.arm or DEFAULT_ARMS)]
    if not arms:
        parser.error("no run matches the selection (--steps, --arm, --phase11)")
    failed = 0
    for run in arms:
        out, problems = audit(run, args.commit, args.results_dir, args.accept_b17_dirty_flag,
                              args.phase11 or args.impact)
        if problems:
            failed += 1
            print(f"FAIL {run.name}: {'; '.join(problems)}")
    print(f"{len(arms) - failed} of {len(arms)} runs passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
