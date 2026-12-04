"""Load the liver patient dataset used in the paper (579 rows, no missing values)."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "liver.csv"

FEATURES = [
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Protiens",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
]
TARGET = "Dataset"  # 1 = liver patient, 2 = not a liver patient


def load_data(dedupe: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Return features X and label y (1 = liver, 0 = no liver).

    With dedupe=True, exact duplicate rows (13 in this file) are dropped so
    that no patient record can end up on both sides of a train/test split.
    """
    df = pd.read_csv(DATA_PATH)
    if dedupe:
        df = df.drop_duplicates().reset_index(drop=True)
    X = df[FEATURES]
    y = (df[TARGET] == 1).astype(int).rename("liver")
    return X, y


def majority_baseline(y: pd.Series) -> float:
    """Accuracy of always predicting the most common class."""
    return float(y.value_counts(normalize=True).max())
