from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "preprocessing" / "Eksperimen_Yogi.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


def main() -> None:
    base = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12.7"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    base["cells"] = [
        markdown("# **1. Perkenalan Dataset**\n\nDataset yang digunakan adalah Heart Disease Classification dari UCI Machine Learning Repository (processed Cleveland data). Dataset berisi 303 baris dan 14 kolom fitur klinis pasien. Target `target` bernilai biner: 0 untuk tidak terindikasi penyakit jantung dan 1 untuk terindikasi penyakit jantung."),
        markdown("# **2. Import Library**"),
        code("from pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.preprocessing import StandardScaler\n"),
        markdown("# **3. Memuat Dataset**"),
        code("ROOT = Path.cwd().parents[0] if Path.cwd().name == 'preprocessing' else Path.cwd()\nRAW_PATH = ROOT / 'heart_disease_raw' / 'heart.csv'\ndf = pd.read_csv(RAW_PATH)\ndisplay(df.head())\ndisplay(df.info())\ndisplay(df.describe())\n"),
        markdown("# **4. Exploratory Data Analysis (EDA)**"),
        code("display(df['target'].value_counts())\nax = df['target'].value_counts().sort_index().plot(kind='bar', title='Distribusi Target')\nax.set_xlabel('target')\nax.set_ylabel('count')\nplt.show()\n\nplt.figure(figsize=(10, 8))\nsns.heatmap(df.corr(numeric_only=True), cmap='coolwarm', center=0)\nplt.title('Correlation Heatmap')\nplt.show()\n\ndisplay(df.isna().sum())\ndisplay(df.duplicated().sum())\n"),
        markdown("# **5. Data Preprocessing**"),
        code("EXPECTED_COLUMNS = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','target']\nNUMERIC_COLUMNS = ['age','trestbps','chol','thalach','oldpeak']\nprocessed = df[EXPECTED_COLUMNS].copy().drop_duplicates().dropna()\nprocessed['target'] = (processed['target'].astype(float) > 0).astype(int)\nfor column in EXPECTED_COLUMNS:\n    processed[column] = pd.to_numeric(processed[column], errors='raise')\nscaler = StandardScaler()\nprocessed[NUMERIC_COLUMNS] = scaler.fit_transform(processed[NUMERIC_COLUMNS])\nOUTPUT_PATH = ROOT / 'preprocessing' / 'heart_disease_preprocessing' / 'heart_preprocessed.csv'\nOUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)\nprocessed.to_csv(OUTPUT_PATH, index=False)\ndisplay(processed.head())\nprint(f'Saved to {OUTPUT_PATH}')\n"),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(base, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
