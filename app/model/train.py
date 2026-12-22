from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
MODEL_PATH = ROOT / "models" / "machine_failure_model.joblib"
METRICS_PATH = ROOT / "reports" / "training_metrics.json"

TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def train_model() -> dict:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)

    required_columns = FEATURES + [TARGET]
    missing_columns = sorted(set(required_columns) - set(data.columns))

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if data[required_columns].isnull().any().any():
        raise ValueError("Training data contains missing values.")

    X = data[FEATURES].copy()
    y = data[TARGET].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both binary classes: 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    categorical_features = ["Type"]
    numeric_features = [column for column in FEATURES if column not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("numeric", "passthrough", numeric_features),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced_subsample",
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }

    dataset_hash = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()

    metadata = {
        "model_name": "machine_failure_random_forest",
        "model_version": "1.0.0",
        "trained_at": datetime.now(UTC).isoformat(),
        "dataset": "UCI AI4I 2020 Predictive Maintenance Dataset",
        "dataset_sha256": dataset_hash,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "total_rows": int(len(data)),
        "features": FEATURES,
        "target": TARGET,
        "positive_class": 1,
        "random_state": 42,
        "test_size": 0.20,
        "algorithm": "RandomForestClassifier",
        "metrics": metrics,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "pipeline": pipeline,
        "metadata": metadata,
    }

    joblib.dump(model_bundle, MODEL_PATH)

    METRICS_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n========== MODEL TRAINING RESULTS ==========")
    print(f"Training records : {len(X_train)}")
    print(f"Testing records  : {len(X_test)}")
    print(f"Failure cases    : {int(y.sum())}")
    print(f"Model            : {metadata['model_name']}")
    print(f"Version          : {metadata['model_version']}")

    print("\n========== EVALUATION METRICS ==========")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name:20}: {value:.4f}")

    print(f"{'confusion_matrix':20}: {metrics['confusion_matrix']}")

    print("\n========== SAVED ARTIFACTS ==========")
    print(f"Model   : {MODEL_PATH.relative_to(ROOT)}")
    print(f"Metrics : {METRICS_PATH.relative_to(ROOT)}")

    return metadata


if __name__ == "__main__":
    train_model()
