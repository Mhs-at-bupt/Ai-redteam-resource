"""Feature engineering helpers for the churn prediction project."""
from __future__ import annotations

from typing import Tuple

import pandas as pd


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create intermediate domain-inspired features."""
    enriched = df.copy()

    # Avoid division by zero by adding 1 to tenure before ratio calculations.
    enriched["spending_rate"] = enriched["purchases_last_month"] / (enriched["years_with_company"] + 1)
    enriched["income_per_year"] = enriched["income"] / (enriched["years_with_company"] + 1)

    enriched["age_group"] = pd.cut(
        enriched["age"],
        bins=[0, 30, 45, 60, 120],
        labels=["young", "established", "experienced", "retiring"],
        right=False,
    )

    return enriched


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return a model-ready feature matrix and target vector."""
    enriched = add_derived_features(df)

    numeric_columns = [
        "age",
        "income",
        "years_with_company",
        "purchases_last_month",
        "spending_rate",
        "income_per_year",
    ]
    numeric_df = enriched[numeric_columns]

    categorical_df = pd.get_dummies(enriched[["age_group"]], drop_first=True)

    features = pd.concat([numeric_df, categorical_df], axis=1)
    target = enriched["churned"]

    return features, target


__all__ = ["add_derived_features", "engineer_features"]
