from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


EXPECTED_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]
NUMERIC_COLUMNS = [
    "age", "trestbps", "chol", "thalach", "oldpeak",
]


def preprocess_heart_data(input_path: str | Path) -> pd.DataFrame:
    input_path = Path(input_path)
    df = pd.read_csv(input_path)

    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[EXPECTED_COLUMNS].copy()
    df = df.drop_duplicates()
    df = df.dropna()
    df["target"] = (df["target"].astype(float) > 0).astype(int)

    for column in EXPECTED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise")

    scaler = StandardScaler()
    df[NUMERIC_COLUMNS] = scaler.fit_transform(df[NUMERIC_COLUMNS])
    return df.reset_index(drop=True)


def save_preprocessed_data(input_path: str | Path, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = preprocess_heart_data(input_path)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    input_path = root / "heart_disease_raw" / "heart.csv"
    output_path = root / "preprocessing" / "heart_disease_preprocessing" / "heart_preprocessed.csv"
    saved_path = save_preprocessed_data(input_path, output_path)
    print(f"Saved preprocessed dataset to {saved_path}")


if __name__ == "__main__":
    main()
