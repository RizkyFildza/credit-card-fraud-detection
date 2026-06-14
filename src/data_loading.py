"""Loading, validating, and auditing the raw transactions file."""

import pandas as pd

from src.config import (
    CARD_FRAUD_COUNT,
    CARD_ROW_COUNT,
    DATA_PATH,
    EXPECTED_COLUMNS,
    KAGGLE_URL,
    TARGET_COLUMN,
)
from src.utils import PipelineError


def load_raw_data() -> pd.DataFrame:
    """Read the raw CSV and check that it looks like the expected dataset."""
    if not DATA_PATH.exists():
        raise PipelineError(
            "Could not find the dataset at data/creditcard.csv. "
            f"Download creditcard.csv from {KAGGLE_URL} and place it in the "
            "data folder, then run the pipeline again."
        )

    try:
        df = pd.read_csv(DATA_PATH)
    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
        OSError,
    ) as err:
        raise PipelineError(
            "The file at data/creditcard.csv could not be read as a CSV. It "
            "may be incomplete or corrupted. Download a fresh copy from "
            f"{KAGGLE_URL} and replace it. Details: {err}"
        ) from err

    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise PipelineError(
            "The dataset is missing expected columns: "
            + ", ".join(missing)
            + ". Make sure data/creditcard.csv is the original file from "
            + KAGGLE_URL
            + "."
        )

    observed = set(df[TARGET_COLUMN].dropna().unique().tolist())
    if not observed.issubset({0, 1}):
        unexpected = ", ".join(str(value) for value in sorted(observed - {0, 1}))
        raise PipelineError(
            "The Class column should only contain 0 and 1, but it also "
            f"contains: {unexpected}. The file does not look like the "
            "original Kaggle dataset."
        )

    return df


def audit_data(df: pd.DataFrame) -> dict:
    """Inspect the raw data and print what the file actually contains.

    The audit checks shape, types, missing values, duplicates, class balance,
    and the Time and Amount distributions, and compares the headline numbers
    against the Kaggle dataset card.
    """
    rows, cols = df.shape
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    class_counts = df[TARGET_COLUMN].value_counts().sort_index()
    normal_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_share = 100.0 * fraud_count / rows if rows else 0.0

    deduplicated = df.drop_duplicates(keep="first")
    duplicate_frauds = fraud_count - int(deduplicated[TARGET_COLUMN].sum())

    time_min = float(df["Time"].min())
    time_max = float(df["Time"].max())
    span_hours = (time_max - time_min) / 3600.0
    time_ordered = bool(df["Time"].is_monotonic_increasing)

    amount = df["Amount"]
    zero_amounts = int((amount == 0).sum())
    negative_amounts = int((amount < 0).sum())
    fraud_amount_median = float(df.loc[df[TARGET_COLUMN] == 1, "Amount"].median())
    normal_amount_median = float(df.loc[df[TARGET_COLUMN] == 0, "Amount"].median())

    # Fraud rate by hour of day, with an explicit tie breaker on the hour so
    # the ordering is identical on every machine.
    hour = (df["Time"] // 3600) % 24
    rate = (df.groupby(hour)[TARGET_COLUMN].mean() * 100).reset_index()
    rate.columns = ["hour", "fraud_rate"]
    rate = rate.sort_values(
        ["fraud_rate", "hour"], ascending=[False, True], kind="stable"
    )
    peak_hours = [
        (int(row.hour), float(row.fraud_rate)) for row in rate.head(3).itertuples()
    ]

    dtype_counts = df.dtypes.astype(str).value_counts().sort_index()
    dtype_text = ", ".join(
        f"{count} column{'s' if count != 1 else ''} of {dtype}"
        for dtype, count in dtype_counts.items()
    )

    print(f"Shape: {rows:,} rows, {cols} columns")
    print(f"Column types: {dtype_text}")
    print(f"Missing values: {missing_total}")
    print(
        f"Exact duplicate rows: {duplicate_rows:,} "
        f"({duplicate_frauds} of them are copies of fraud rows)"
    )
    print(
        f"Class balance: {normal_count:,} normal, {fraud_count:,} fraud "
        f"({fraud_share:.3f} percent fraud)"
    )
    ordered_note = "rows are ordered by Time" if time_ordered else "rows are not ordered by Time"
    print(
        f"Time: {time_min:.0f} to {time_max:.0f} seconds, "
        f"a span of {span_hours:.1f} hours ({ordered_note})"
    )
    print(
        f"Amount: min {amount.min():.2f}, median {amount.median():.2f}, "
        f"mean {amount.mean():.2f}, max {amount.max():,.2f}"
    )
    print(
        f"Amount details: {zero_amounts:,} zero amounts, "
        f"{negative_amounts} negative amounts, median fraud amount "
        f"{fraud_amount_median:.2f} vs median normal amount {normal_amount_median:.2f}"
    )
    peak_text = ", ".join(f"hour {h} at {r:.2f} percent" for h, r in peak_hours)
    print(f"Fraud rate peaks at night: {peak_text}")

    print("Checks against the Kaggle dataset card:")
    row_match = "matches" if rows == CARD_ROW_COUNT else "differs from"
    fraud_match = "matches" if fraud_count == CARD_FRAUD_COUNT else "differs from"
    print(f"  Row count {row_match} the card ({CARD_ROW_COUNT:,})")
    print(f"  Fraud count {fraud_match} the card ({CARD_FRAUD_COUNT:,})")
    if duplicate_rows:
        print(
            "  The card does not mention duplicate rows, but the file "
            f"contains {duplicate_rows:,}"
        )

    return {
        "rows": rows,
        "columns": cols,
        "missing_total": missing_total,
        "duplicate_rows": duplicate_rows,
        "duplicate_frauds": duplicate_frauds,
        "normal_count": normal_count,
        "fraud_count": fraud_count,
        "fraud_share": fraud_share,
        "span_hours": span_hours,
        "zero_amounts": zero_amounts,
        "peak_hours": peak_hours,
    }
