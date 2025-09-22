"""Model definition helpers."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def build_model(random_state: int = 42) -> Pipeline:
    """Return a pipeline featuring a random forest classifier."""
    return Pipeline(
        steps=[
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    min_samples_split=2,
                    random_state=random_state,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )


__all__ = ["build_model"]
