"""Data loading, chronological splitting and the reusable preprocessing pipeline.

Design notes
------------
* The Kaggle features V1-V28 are PCA components (already centred, roughly unit-scale), so they are
  passed through unchanged.
* `Amount` is heavily right-skewed -> log1p, then RobustScaler (robust to the extreme outliers).
* `Time` is "seconds since first transaction in the dataset" (~2 days). Used raw it would only teach
  the model *when in the dataset* a transaction occurred, which will not generalise to the future,
  so we keep only the time-of-day signal as a cyclic (sin/cos) encoding.
* All fitting happens on the TRAIN split only, inside one sklearn Pipeline, so no statistics leak
  from validation/test data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

from src.config import RAW_DATA_PATH, RAW_FEATURES, TARGET, TRAIN_FRAC, VAL_FRAC, V_FEATURES


def load_raw(path=RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download 'creditcard.csv' from Kaggle (mlg-ulb/creditcardfraud) into "
            "data/raw/, or run `python scripts/make_synthetic_data.py` for a stand-in dataset."
        )
    return pd.read_csv(path)


def split_chronological(df: pd.DataFrame, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """Sort by Time and cut into train / validation / test so that the model is always evaluated on
    transactions that happen *after* the ones it trained on (simulates deploying on future data)."""
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    i_train, i_val = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]


def split_xy(df: pd.DataFrame):
    """Separate features from the label. The label is returned separately and must never reach the API."""
    return df[RAW_FEATURES].copy(), df[TARGET].astype(int).copy()


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    hour = (X["Time"] // 3600) % 24
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["Amount_log"] = np.log1p(X["Amount"].clip(lower=0))
    return X.drop(columns=["Time", "Amount"])


MODEL_FEATURES = [*V_FEATURES, "hour_sin", "hour_cos", "Amount_log"]


def preprocessing_steps() -> list:
    """Flat list of (name, transformer) steps. Kept flat because imbalanced-learn pipelines (used for the
    SMOTE experiment) cannot contain nested Pipelines."""
    scale = ColumnTransformer(
        [("amount", RobustScaler(), ["Amount_log"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    scale.set_output(transform="pandas")
    return [
        ("engineer", FunctionTransformer(engineer_features, validate=False)),
        ("scale", scale),
    ]


def build_preprocessor() -> Pipeline:
    """Standalone preprocessing pipeline (used in notebooks)."""
    pre = Pipeline(preprocessing_steps())
    pre.set_output(transform="pandas")
    return pre
