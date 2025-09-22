"""Evaluation helpers for the churn model."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Any

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from data_cleaning import RAW_DATA_PATH, clean_data, load_raw_data
from feature_engineering import engineer_features

MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_model.pkl"


def load_model_artifact(model_path: Path = MODEL_PATH) -> Dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run train.py first."
        )
    with model_path.open("rb") as model_file:
        return pickle.load(model_file)


def evaluate(model_path: Path = MODEL_PATH) -> Dict[str, Any]:
    artifact = load_model_artifact(model_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df = clean_data(raw_df)
    features, target = engineer_features(clean_df)
    features = features[feature_columns]

    predictions = model.predict(features)
    accuracy = accuracy_score(target, predictions)
    report_text = classification_report(target, predictions, digits=3)
    matrix = confusion_matrix(target, predictions)

    results = {
        "accuracy": accuracy,
        "classification_report": report_text,
        "confusion_matrix": matrix,
    }

    return results


def main() -> None:
    results = evaluate()
    print(f"Accuracy: {results['accuracy']:.3f}")
    print("Classification report:\n" + results["classification_report"])
    print("Confusion matrix:")
    print(results["confusion_matrix"])


if __name__ == "__main__":
    main()
