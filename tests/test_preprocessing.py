import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.automate_Yogi import preprocess_heart_data  # noqa: E402


RAW_PATH = ROOT / "heart_disease_raw" / "heart.csv"


def test_preprocess_heart_data_returns_numeric_binary_dataset():
    df = preprocess_heart_data(RAW_PATH)

    assert "target" in df.columns
    assert sorted(df["target"].unique().tolist()) == [0, 1]
    assert df.isna().sum().sum() == 0
    assert all(pd.api.types.is_numeric_dtype(df[col]) for col in df.columns)


def test_preprocess_heart_data_keeps_rows_after_cleaning():
    df = preprocess_heart_data(RAW_PATH)

    assert len(df) >= 295
