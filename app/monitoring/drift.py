from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from app.storage.database import DB_PATH, database_connection

ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = ROOT / "reports" / "feature_baseline.json"

MINIMUM_SAMPLE_SIZE = 30
DEFAULT_SAMPLE_LIMIT = 1000
PSI_EPSILON = 1e-6


def calculate_psi(
    expected: list[float],
    actual: list[float],
) -> float:
    if len(expected) != len(actual) or not expected:
        raise ValueError("Expected and actual distributions must have equal non-zero lengths.")

    expected_array = np.asarray(expected, dtype=float)
    actual_array = np.asarray(actual, dtype=float)

    if (
        not np.isfinite(expected_array).all()
        or not np.isfinite(actual_array).all()
        or (expected_array < 0).any()
        or (actual_array < 0).any()
    ):
        raise ValueError("Distribution values must be finite and non-negative.")

    if expected_array.sum() <= 0 or actual_array.sum() <= 0:
        raise ValueError("Distribution totals must be greater than zero.")

    expected_array = expected_array / expected_array.sum()
    actual_array = actual_array / actual_array.sum()

    expected_array = np.maximum(expected_array, PSI_EPSILON)
    actual_array = np.maximum(actual_array, PSI_EPSILON)

    expected_array /= expected_array.sum()
    actual_array /= actual_array.sum()

    psi = np.sum((actual_array - expected_array) * np.log(actual_array / expected_array))

    return float(psi)


def classify_drift(psi: float) -> str:
    if psi < 0.10:
        return "low"
    if psi < 0.25:
        return "moderate"
    return "high"


def get_input_drift_summary(
    *,
    db_path: Path = DB_PATH,
    baseline_path: Path = BASELINE_PATH,
    sample_limit: int = DEFAULT_SAMPLE_LIMIT,
    minimum_sample_size: int = MINIMUM_SAMPLE_SIZE,
) -> dict:
    if not 1 <= sample_limit <= 10000:
        raise ValueError("Sample limit must be between 1 and 10000.")

    if minimum_sample_size < 1:
        raise ValueError("Minimum sample size must be positive.")

    if not baseline_path.exists():
        raise FileNotFoundError(f"Feature baseline not found: {baseline_path}")

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    numeric_features = baseline["numeric_features"]
    categorical_features = baseline["categorical_features"]

    required_columns = [
        "machine_type",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    ]

    with database_connection(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT machine_type,
                   air_temperature_k,
                   process_temperature_k,
                   rotational_speed_rpm,
                   torque_nm,
                   tool_wear_min
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (sample_limit,),
        ).fetchall()

    sample_size = len(rows)

    if sample_size < minimum_sample_size:
        return {
            "status": "insufficient_data",
            "sample_size": sample_size,
            "minimum_sample_size": minimum_sample_size,
            "baseline_rows": int(baseline["training_rows"]),
            "sample_limit": sample_limit,
            "features": {},
        }

    observed = {column: [row[column] for row in rows] for column in required_columns}

    results = {}

    for feature, reference in numeric_features.items():
        database_column = {
            "Air temperature [K]": "air_temperature_k",
            "Process temperature [K]": "process_temperature_k",
            "Rotational speed [rpm]": "rotational_speed_rpm",
            "Torque [Nm]": "torque_nm",
            "Tool wear [min]": "tool_wear_min",
        }[feature]

        edges = np.asarray(reference["bin_edges"], dtype=float)
        values = np.asarray(observed[database_column], dtype=float)

        if len(edges) < 2 or not np.isfinite(edges).all():
            raise ValueError(f"Invalid baseline bin edges for {feature}.")

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid observed values for {feature}.")

        bin_indices = np.searchsorted(
            edges[1:-1],
            values,
            side="right",
        )

        counts = np.bincount(
            bin_indices,
            minlength=len(edges) - 1,
        )

        actual_proportions = (counts / sample_size).tolist()
        psi = calculate_psi(
            reference["proportions"],
            actual_proportions,
        )

        results[feature] = {
            "psi": round(psi, 6),
            "drift_level": classify_drift(psi),
        }

    for feature, reference in categorical_features.items():
        values = observed["machine_type"]
        categories = reference["categories"]

        expected = [reference["proportions"].get(category, 0.0) for category in categories]

        expected.append(0.0)

        actual_counts = {category: 0 for category in categories}
        actual_counts["other"] = 0

        for value in values:
            if value in actual_counts and value != "other":
                actual_counts[value] += 1
            else:
                actual_counts["other"] += 1

        actual = [actual_counts[category] / sample_size for category in categories]
        actual.append(actual_counts["other"] / sample_size)

        psi = calculate_psi(expected, actual)

        results[feature] = {
            "psi": round(psi, 6),
            "drift_level": classify_drift(psi),
        }

    levels = [item["drift_level"] for item in results.values()]

    overall_status = (
        "high_drift"
        if "high" in levels
        else "moderate_drift"
        if "moderate" in levels
        else "low_drift"
    )

    return {
        "status": overall_status,
        "sample_size": sample_size,
        "minimum_sample_size": minimum_sample_size,
        "baseline_rows": int(baseline["training_rows"]),
        "sample_limit": sample_limit,
        "features": results,
    }
