"""Cleaning, feature preparation, and the leakage free train test split."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED, TARGET_COLUMN, TEST_SIZE


def clean_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Remove exact duplicate rows, keeping the first occurrence.

    Exact duplicates across all 31 columns are data artifacts rather than
    independent transactions. Left in place, identical rows can land on both
    sides of the train test split and quietly inflate every score.
    """
    before = len(df)
    frauds_before = int(df[TARGET_COLUMN].sum())
    cleaned = df.drop_duplicates(keep="first")
    removed = before - len(cleaned)
    frauds_after = int(cleaned[TARGET_COLUMN].sum())

    if verbose:
        print(
            f"Removed {removed:,} exact duplicate rows "
            f"({frauds_before - frauds_after} of them labelled fraud)."
        )
        share = 100.0 * frauds_after / len(cleaned)
        print(
            f"Cleaned data: {len(cleaned):,} transactions, "
            f"{frauds_after:,} fraud ({share:.3f} percent)."
        )
    return cleaned


def engineer_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Build the model features from the cleaned data.

    Raw Time is the number of seconds since the first transaction, which makes
    it an index over the two recorded days rather than a behavioral feature,
    so it is replaced by the hour of day, where the audit shows the fraud rate
    actually varies. Amount has a heavy right tail, so it is replaced by
    log of amount plus one, which behaves better for the linear and kernel
    models and changes nothing for the tree models.
    """
    out = df.copy()
    out["Hour"] = (out["Time"] // 3600) % 24
    out["LogAmount"] = np.log1p(out["Amount"])
    out = out.drop(columns=["Time", "Amount"])

    if verbose:
        feature_count = out.shape[1] - 1
        print(
            f"Prepared {feature_count} features: V1 to V28, Hour (hour of day "
            "from Time), and LogAmount (log of amount plus one). Raw Time and "
            "Amount are dropped."
        )
    return out


def split_and_scale(
    features: pd.DataFrame, verbose: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """Stratified train test split, then scaling fit on the training set only.

    The scaler never sees the test rows, so nothing about the held out data
    leaks into preprocessing.
    """
    X = features.drop(columns=[TARGET_COLUMN])
    y = features[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train), index=X_train.index, columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), index=X_test.index, columns=X_test.columns
    )

    if verbose:
        print(
            f"Train split: {len(X_train):,} transactions "
            f"({int(y_train.sum()):,} fraud)."
        )
        print(
            f"Test split: {len(X_test):,} transactions "
            f"({int(y_test.sum()):,} fraud)."
        )
        print("Scaler fit on the training split only, then applied to both splits.")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
