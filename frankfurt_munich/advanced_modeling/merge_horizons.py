"""Merge the per-horizon parts of one run into one run folder (finishing plan H3, 1 December 2026).

A run can be split by prediction time: run_advanced.py with one --prediction-time per process, each with its own
--results-dir. run_advanced.py fits each prediction time on its own (the candidate settings are drawn once with a
fixed seed and nothing is carried from one prediction time to the next), so the merged folder holds what one process
over all prediction times writes: rows in the order of PREDICTION_TIMES, the config's "features" and "chosen" joined
over the parts, every other config entry equal in all parts (checked), and "created" the latest part's. Added:
"merged_from", the part folders relative to the parent of the folder that holds all part results folders (the run
workspace when the parts lie in <workspace>/<machine>/<part>). The output folder is named after that "created" time.
Before writing, each part's fold metrics, predictions and search results must hold only its own prediction time, its
fold metrics folds 1 to 5 once each, and its predictions each journey once and one prediction per validation row of
each fold (and no prediction without a fold); either every part has chosen settings for its prediction time or none
has, and none has an empty entry for it.

Usage:
    .venv/bin/python frankfurt_munich/advanced_modeling/merge_horizons.py RUN_NAME OUT_RESULTS_DIR PART_RESULTS_DIR...
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

import _paths  # noqa: F401  shared modelling code and dataset builders
from cv import summarize
from data import PREDICTION_TIMES

PER_PART = ("features", "chosen", "created")


def merge(name: str, out_root: Path, part_roots: list[Path]) -> Path:
    """Write the merged run folder of `name` under out_root and return it."""
    parts = []
    for root in part_roots:
        configs = sorted((root / name).glob("*/config.json"))
        if len(configs) != 1:
            raise ValueError(f"{root / name} must hold exactly one run folder, found {len(configs)}")
        config = json.loads(configs[0].read_text())
        if len(config["features"]) != 1 or not set(config.get("chosen", {})) <= set(config["features"]):
            raise ValueError(f"{configs[0]} is not a run of one prediction time")
        horizon = next(iter(config["features"]))
        if horizon not in PREDICTION_TIMES:
            raise ValueError(f"{configs[0]} is for the unknown prediction time {horizon!r}")
        if horizon in config.get("chosen", {}) and not config["chosen"][horizon]:
            raise ValueError(f"{configs[0]} has empty chosen settings for {horizon}")
        parts.append((horizon, configs[0].parent, config))
    parts.sort(key=lambda part: PREDICTION_TIMES.index(part[0]))
    if [part[0] for part in parts] != list(PREDICTION_TIMES):
        raise ValueError(f"the parts cover {[part[0] for part in parts]}, not each of {list(PREDICTION_TIMES)} once")

    # run_advanced.py writes "chosen" as {} (or not at all) for a run without saved choices
    if len({horizon in config.get("chosen", {}) for horizon, _, config in parts}) != 1:
        raise ValueError("some parts have chosen settings for their prediction time and others not")
    first = parts[0][2]
    for horizon, _, config in parts:
        differ = sorted(key for key in set(config) | set(first)
                        if key not in PER_PART and config.get(key) != first.get(key))
        if differ:
            raise ValueError(f"the {horizon} part differs from the {parts[0][0]} part in {differ}")
    created = max(config["created"] for _, _, config in parts)
    base = Path(os.path.commonpath([str(root.resolve()) for root in part_roots])).parent
    merged = {}
    for key in first:
        if key in ("features", "chosen"):
            merged[key] = {horizon: config[key][horizon] for horizon, _, config in parts
                           if horizon in config.get(key, {})}
        else:
            merged[key] = created if key == "created" else first[key]
    merged["merged_from"] = [str(folder.resolve().relative_to(base)) for _, folder, _ in parts]

    searches = [folder / "search_results.csv" for _, folder, _ in parts]
    if len({path.exists() for path in searches}) != 1:
        raise ValueError("some parts have a search_results.csv and others not")
    tables = {"fold_metrics": [], "oof_predictions": [], "search_results": []}
    for horizon, folder, _ in parts:
        frames = {"fold_metrics": pd.read_csv(folder / "fold_metrics.csv"),
                  "oof_predictions": pd.read_parquet(folder / "oof_predictions.parquet")}
        if searches[0].exists():
            frames["search_results"] = pd.read_csv(folder / "search_results.csv")
        for kind, frame in frames.items():
            if set(frame["prediction_time"]) != {horizon}:
                raise ValueError(f"{folder}: {kind} holds prediction times {sorted(set(frame['prediction_time']))}, "
                                 f"not only {horizon}")
            tables[kind].append(frame)
        if sorted(frames["fold_metrics"]["fold"]) != [1, 2, 3, 4, 5]:
            raise ValueError(f"{folder}: fold_metrics does not hold folds 1 to 5 once each")
        if frames["oof_predictions"]["journey_id"].duplicated().any():
            raise ValueError(f"{folder}: oof_predictions holds a journey more than once")
        predicted = frames["oof_predictions"]["fold"]
        rows = frames["fold_metrics"].set_index("fold")["validation_rows"]
        if predicted.isna().any() or predicted.value_counts().sort_index().to_dict() != rows.sort_index().to_dict():
            raise ValueError(f"{folder}: oof_predictions does not hold one prediction per validation row of each fold")
    folds = pd.concat(tables["fold_metrics"], ignore_index=True)
    oof = pd.concat(tables["oof_predictions"], ignore_index=True)
    summary = summarize(folds)
    saved = pd.concat([pd.read_csv(folder / "summary.csv") for _, folder, _ in parts], ignore_index=True)
    pd.testing.assert_frame_equal(summary.reset_index(drop=True), saved, check_dtype=False)

    out = out_root / name / datetime.fromisoformat(created).strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    folds.to_csv(out / "fold_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    oof.to_parquet(out / "oof_predictions.parquet", index=False)
    if searches[0].exists():
        pd.concat(tables["search_results"], ignore_index=True).to_csv(out / "search_results.csv", index=False)
    (out / "config.json").write_text(json.dumps(merged, indent=2) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="run name, for example advanced_0_8_xgboost_classifier_forecast_auto_groups")
    parser.add_argument("out_root", type=Path, help="results folder to write the merged run into")
    parser.add_argument("parts", type=Path, nargs="+", help="the --results-dir of each part")
    args = parser.parse_args()
    out = merge(args.name, args.out_root, args.parts)
    print(out)
    print(pd.read_csv(out / "summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
