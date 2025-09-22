"""Training script that stitches together data prep and modelling."""
from __future__ import annotations

import pickle
from pathlib import Path

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from data_cleaning import RAW_DATA_PATH, clean_data, load_raw_data
from feature_engineering import engineer_features
from model_definition import build_model

MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_model.pkl"


def train_model(model_path: Path = MODEL_PATH) -> float:
    """Train the logistic regression model and persist it to disk."""
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df = clean_data(raw_df)
    features, target = engineer_features(clean_df)

    X_train, X_valid, y_train, y_valid = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )

    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_valid)
    accuracy = accuracy_score(y_valid, predictions)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_artifact = {
        "model": model,
        "feature_columns": list(features.columns),
    }
    with model_path.open("wb") as model_file:
        pickle.dump(model_artifact, model_file)

    return accuracy


def main() -> None:
    accuracy = train_model()
    print(f"Validation accuracy: {accuracy:.3f}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
