from pathlib import Path

import pandas as pd


RAW_PATH = Path(__file__).resolve().parents[1] / "heart_disease_raw" / "heart.csv"
EXPECTED_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]


def test_raw_dataset_has_expected_shape_and_columns():
    df = pd.read_csv(RAW_PATH)

    assert df.shape[0] == 303
    assert list(df.columns) == EXPECTED_COLUMNS


def test_target_is_binary_after_source_conversion():
    df = pd.read_csv(RAW_PATH)

    assert sorted(df["target"].dropna().unique().tolist()) == [0, 1]
