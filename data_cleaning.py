"""Data loading and cleaning utilities for the churn dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parent / "data" / "raw" / "customers.csv"


def load_raw_data(csv_path: Union[str, Path] = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV file into a DataFrame."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find raw data at {csv_path}")
    return pd.read_csv(csv_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform lightweight cleaning so downstream steps see consistent values."""
    cleaned = df.copy()

    # Drop rows missing critical identifiers or churn labels.
    cleaned = cleaned.dropna(subset=["customer_id", "churned"])

    # Convert churn column to integers (0/1).
    cleaned["churned"] = cleaned["churned"].astype(int)

    # Ensure numeric columns are numeric and impute simple defaults.
    numeric_columns = ["age", "income", "years_with_company", "purchases_last_month"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["age", "income"])

    if cleaned["years_with_company"].isna().any():
        median_years = cleaned["years_with_company"].median()
        cleaned["years_with_company"] = cleaned["years_with_company"].fillna(median_years)

    cleaned["purchases_last_month"] = cleaned["purchases_last_month"].fillna(0)

    return cleaned.reset_index(drop=True)


__all__ = ["load_raw_data", "clean_data", "RAW_DATA_PATH"]
