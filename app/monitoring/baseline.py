from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
BASELINE_PATH = ROOT / "reports" / "feature_baseline.json"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"
CATEGORIES = ["L", "M", "H"]
NUMERIC_FEATURES = FEATURES[1:]
BIN_COUNT = 10


def create_feature_baseline() -> dict:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    required = FEATURES + [TARGET]

    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data[required].isnull().any().any():
        raise ValueError("Dataset contains missing feature or target values.")

    X_train, _X_test = train_test_split(
        data[FEATURES],
        test_size=0.20,
        random_state=42,
        stratify=data[TARGET].astype(int),
    )

    categorical_counts = X_train["Type"].value_counts().reindex(CATEGORIES, fill_value=0)
    categorical_total = int(categorical_counts.sum())

    baseline = {
        "baseline_version": "1.0.0",
        "dataset": "UCI AI4I 2020 Predictive Maintenance Dataset",
        "dataset_sha256": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest(),
        "training_rows": int(len(X_train)),
        "categorical_features": {
            "Type": {
                "categories": CATEGORIES,
                "proportions": {
                    category: float(categorical_counts[category] / categorical_total)
                    for category in CATEGORIES
                },
            }
        },
        "numeric_features": {},
    }

    for feature in NUMERIC_FEATURES:
        values = X_train[feature].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, BIN_COUNT + 1)))

        if len(edges) < 2:
            edges = np.array([values[0] - 0.5, values[0] + 0.5])

        counts, _ = np.histogram(values, bins=edges)
        proportions = counts / counts.sum()

        baseline["numeric_features"][feature] = {
            "bin_edges": [float(edge) for edge in edges],
            "proportions": [float(value) for value in proportions],
        }

    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(
        json.dumps(baseline, indent=2),
        encoding="utf-8",
    )

    return baseline


if __name__ == "__main__":
    result = create_feature_baseline()

    print("\n========== FEATURE BASELINE ==========")
    print(f"Training rows: {result['training_rows']}")
    print(f"Categorical features: {list(result['categorical_features'])}")
    print(f"Numeric features: {list(result['numeric_features'])}")
    print(f"Dataset SHA256: {result['dataset_sha256']}")
    print(f"Saved: {BASELINE_PATH.relative_to(ROOT)}")
