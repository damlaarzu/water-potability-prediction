from pathlib import Path
from typing import Union
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "Potability"
RANDOM_STATE = 42


def load_data(path: Union[str, Path]) -> pd.DataFrame:
    """Load and validate the water potability dataset."""
    data = pd.read_csv(path)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("The target column contains missing values")
    return data


def split_features(data: pd.DataFrame, test_size: float = 0.20):
    """Split features and target with stratification."""
    X = data.drop(columns=TARGET_COLUMN)
    y = data[TARGET_COLUMN]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
