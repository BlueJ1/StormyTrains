import json

import pandas as pd
import pytest

from cv import summarize
from data import PREDICTION_TIMES
from merge_horizons import merge

NAME = "advanced_0_8_lightgbm_classifier_heat_auto_groups"


def write_part(root, horizon, offset, **change):
    """One run folder of one prediction time, as run_advanced.py --prediction-time writes it."""
    out = root / NAME / f"20261201-0{offset}0000"
    out.mkdir(parents=True)
    folds = pd.DataFrame({"prediction_time": horizon, "fold": range(1, 6), "train_rows": 100,
                          "validation_rows": 20, "log_loss": [0.9 + offset / 100 + f / 1000 for f in range(5)],
                          "macro_f1": 0.2})
    folds.to_csv(out / "fold_metrics.csv", index=False)
    summarize(folds).to_csv(out / "summary.csv", index=False)
    # one prediction per validation row: 20 in each of the five folds
    pd.DataFrame({"journey_id": range(offset * 100, offset * 100 + 100), "prediction_time": horizon,
                  "fold": [f for f in range(1, 6) for _ in range(20)], "p_severe": 0.1}).to_parquet(
        out / "oof_predictions.parquet", index=False)
    pd.DataFrame({"prediction_time": [horizon], "config_id": [0]}).to_csv(out / "search_results.csv", index=False)
    config = {"name": NAME, "step": "0.8", "features": {horizon: {"numeric": ["a"], "categorical": []}},
              "git_commit": "abc", "chosen": {horizon: {"1": {"config_id": 0}}},
              "created": f"2026-12-01T0{offset}:00:00", **change}
    (out / "config.json").write_text(json.dumps(config))
    return root


def test_the_parts_of_a_split_run_merge_into_one_run_in_prediction_time_order(tmp_path):
    # written in reverse order, so that the merge has to sort them
    roots = [write_part(tmp_path / "parts" / horizon, horizon, offset)
             for offset, horizon in reversed(list(enumerate(PREDICTION_TIMES)))]
    out = merge(NAME, tmp_path / "results", roots)
    assert out == tmp_path / "results" / NAME / "20261201-040000"   # the latest part's time
    config = json.loads((out / "config.json").read_text())
    assert list(config["features"]) == list(config["chosen"]) == list(PREDICTION_TIMES)
    assert config["created"] == "2026-12-01T04:00:00" and config["git_commit"] == "abc"
    assert config["merged_from"] == [f"parts/{h}/{NAME}/20261201-0{i}0000" for i, h in enumerate(PREDICTION_TIMES)]
    folds = pd.read_csv(out / "fold_metrics.csv")
    assert folds["prediction_time"].drop_duplicates().tolist() == list(PREDICTION_TIMES)
    pd.testing.assert_frame_equal(pd.read_csv(out / "summary.csv"), summarize(folds))
    assert pd.read_parquet(out / "oof_predictions.parquet")["journey_id"].tolist() == list(range(500))
    assert len(pd.read_csv(out / "search_results.csv")) == 5


def test_parts_that_differ_beyond_their_prediction_time_or_miss_one_are_refused(tmp_path):
    roots = [write_part(tmp_path / "a" / h, h, i, git_commit="abc" if i else "other")
             for i, h in enumerate(PREDICTION_TIMES)]
    with pytest.raises(ValueError, match="differs from the 24h part in \\['git_commit'\\]"):
        merge(NAME, tmp_path / "results", roots)
    roots = [write_part(tmp_path / "b" / h, h, i) for i, h in enumerate(PREDICTION_TIMES[:-1])]
    with pytest.raises(ValueError, match="not each of"):
        merge(NAME, tmp_path / "results", roots)


def parts(root):
    return [write_part(root / h, h, i) for i, h in enumerate(PREDICTION_TIMES)]


def test_a_part_whose_files_hold_another_prediction_time_is_refused(tmp_path):
    roots = parts(tmp_path / "a")
    # the 6h part's predictions replaced by a copy of the 24h part's
    first, second = (next((root / NAME).iterdir()) for root in roots[:2])
    (second / "oof_predictions.parquet").write_bytes((first / "oof_predictions.parquet").read_bytes())
    with pytest.raises(ValueError, match="oof_predictions holds prediction times \\['24h'\\], not only 6h"):
        merge(NAME, tmp_path / "results", roots)
    assert not (tmp_path / "results").exists()


def test_parts_with_missing_folds_repeated_journeys_or_unknown_settings_are_refused(tmp_path):
    roots = parts(tmp_path / "folds")
    folder = next((roots[2] / NAME).iterdir())
    pd.read_csv(folder / "fold_metrics.csv").iloc[:4].to_csv(folder / "fold_metrics.csv", index=False)
    with pytest.raises(ValueError, match="folds 1 to 5"):
        merge(NAME, tmp_path / "results", roots)
    roots = parts(tmp_path / "journeys")
    folder = next((roots[1] / NAME).iterdir())
    oof = pd.read_parquet(folder / "oof_predictions.parquet")
    pd.concat([oof, oof]).to_parquet(folder / "oof_predictions.parquet", index=False)
    with pytest.raises(ValueError, match="a journey more than once"):
        merge(NAME, tmp_path / "results", roots)
    roots = parts(tmp_path / "chosen")
    config_path = next((roots[3] / NAME).iterdir()) / "config.json"
    config = json.loads(config_path.read_text())
    config["chosen"] = {}   # run_advanced.py writes {} for a run without saved choices
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="chosen settings for their prediction time and others not"):
        merge(NAME, tmp_path / "results", roots)
    roots = parts(tmp_path / "rows")
    folder = next((roots[4] / NAME).iterdir())
    pd.read_parquet(folder / "oof_predictions.parquet").iloc[1:].to_parquet(folder / "oof_predictions.parquet",
                                                                              index=False)
    with pytest.raises(ValueError, match="one prediction per validation row of each fold"):
        merge(NAME, tmp_path / "results", roots)
    roots = parts(tmp_path / "nullfold")
    folder = next((roots[2] / NAME).iterdir())
    oof = pd.read_parquet(folder / "oof_predictions.parquet")
    extra = oof.iloc[:1].assign(journey_id=10_000, fold=None)   # a unique journey without a fold
    pd.concat([oof, extra], ignore_index=True).to_parquet(folder / "oof_predictions.parquet", index=False)
    with pytest.raises(ValueError, match="one prediction per validation row of each fold"):
        merge(NAME, tmp_path / "results", roots)
    roots = parts(tmp_path / "emptyhorizon")
    config_path = next((roots[0] / NAME).iterdir()) / "config.json"
    config = json.loads(config_path.read_text())
    config["chosen"] = {"24h": {}}
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="empty chosen settings for 24h"):
        merge(NAME, tmp_path / "results", roots)
    roots = [write_part(tmp_path / "unknown" / h, h, i) for i, h in enumerate([*PREDICTION_TIMES[:-1], "2h"])]
    with pytest.raises(ValueError, match="unknown prediction time '2h'"):
        merge(NAME, tmp_path / "results", roots)


def test_parts_without_saved_choices_merge_with_empty_chosen_settings(tmp_path):
    roots = [write_part(tmp_path / "a" / h, h, i, chosen={}) for i, h in enumerate(PREDICTION_TIMES)]
    out = merge(NAME, tmp_path / "results", roots)
    assert json.loads((out / "config.json").read_text())["chosen"] == {}
