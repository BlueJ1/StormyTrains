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
    pd.DataFrame({"journey_id": [offset], "prediction_time": [horizon], "p_severe": [0.1]}).to_parquet(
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
    assert pd.read_parquet(out / "oof_predictions.parquet")["journey_id"].tolist() == [0, 1, 2, 3, 4]
    assert len(pd.read_csv(out / "search_results.csv")) == 5


def test_parts_that_differ_beyond_their_prediction_time_or_miss_one_are_refused(tmp_path):
    roots = [write_part(tmp_path / "a" / h, h, i, git_commit="abc" if i else "other")
             for i, h in enumerate(PREDICTION_TIMES)]
    with pytest.raises(ValueError, match="differs from the 24h part in \\['git_commit'\\]"):
        merge(NAME, tmp_path / "results", roots)
    roots = [write_part(tmp_path / "b" / h, h, i) for i, h in enumerate(PREDICTION_TIMES[:-1])]
    with pytest.raises(ValueError, match="not each of"):
        merge(NAME, tmp_path / "results", roots)
