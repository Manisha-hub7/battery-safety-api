import json

import pandas as pd
import pytest

from ml.features import add_features
from ml.simulate import FEATURES, generate
from ml.train import METRICS_FILE, MODEL_FILE


def test_generate_shape_and_columns():
    df = generate(n_samples=1000, seed=1)
    assert list(df.columns) == FEATURES + ["label"]
    assert len(df) == 1000
    assert set(df["label"].unique()) == {0, 1, 2}


def test_generate_is_reproducible():
    pd.testing.assert_frame_equal(generate(500, seed=3), generate(500, seed=3))


def test_generate_is_imbalanced_like_real_data():
    share = generate(10_000, seed=1)["label"].value_counts(normalize=True)
    assert share[0] > share[1] > share[2]


def test_add_features():
    df = pd.DataFrame([{"voltage_v": 4.0, "current_a": -2.0, "temperature_c": 35.0, "ambient_temp_c": 25.0}])
    out = add_features(df)
    assert out.loc[0, "temp_above_ambient"] == 10.0
    assert out.loc[0, "power_w"] == 8.0
    assert "temp_above_ambient" not in df.columns  # input is not modified


def test_training_saves_files_and_meets_quality_bar(model_dir):
    assert (model_dir / MODEL_FILE).exists()
    metrics = json.loads((model_dir / METRICS_FILE).read_text())
    best = metrics["results"][metrics["selected_model"]]
    # Quality gate: CI fails if a change makes the model noticeably worse.
    assert best["macro_f1"] >= 0.90
    assert best["critical_recall"] >= 0.88


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest"])
def test_both_models_are_compared(model_dir, name):
    metrics = json.loads((model_dir / METRICS_FILE).read_text())
    assert name in metrics["results"]
