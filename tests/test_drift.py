import json

import pytest
from app.monitoring.drift import (
    calculate_psi,
    classify_drift,
    get_input_drift_summary,
)
from app.storage.database import initialize_database, record_prediction


def create_test_baseline(path):
    baseline = {
        "training_rows": 8000,
        "categorical_features": {
            "Type": {
                "categories": ["L", "M", "H"],
                "proportions": {
                    "L": 0.6,
                    "M": 0.3,
                    "H": 0.1,
                },
            }
        },
        "numeric_features": {
            "Air temperature [K]": {
                "bin_edges": [290, 295, 300],
                "proportions": [0.5, 0.5],
            },
            "Process temperature [K]": {
                "bin_edges": [300, 305, 310],
                "proportions": [0.5, 0.5],
            },
            "Rotational speed [rpm]": {
                "bin_edges": [1000, 1500, 2000],
                "proportions": [0.5, 0.5],
            },
            "Torque [Nm]": {
                "bin_edges": [10, 30, 50],
                "proportions": [0.5, 0.5],
            },
            "Tool wear [min]": {
                "bin_edges": [0, 100, 200],
                "proportions": [0.5, 0.5],
            },
        },
    }

    path.write_text(json.dumps(baseline), encoding="utf-8")


def add_predictions(db_path, count, shifted=False):
    initialize_database(db_path)

    for index in range(count):
        if shifted:
            air_temperature = 299.0
            process_temperature = 309.0
            rotational_speed = 1900.0
            torque = 45.0
            tool_wear = 180.0
            machine_type = "H"
        else:
            air_temperature = 292.0 if index % 2 == 0 else 298.0
            process_temperature = 302.0 if index % 2 == 0 else 308.0
            rotational_speed = 1200.0 if index % 2 == 0 else 1800.0
            torque = 20.0 if index % 2 == 0 else 40.0
            tool_wear = 50.0 if index % 2 == 0 else 150.0
            machine_type = "L" if index % 10 < 6 else "M" if index % 10 < 9 else "H"

        record_prediction(
            machine_type=machine_type,
            air_temperature_k=air_temperature,
            process_temperature_k=process_temperature,
            rotational_speed_rpm=rotational_speed,
            torque_nm=torque,
            tool_wear_min=tool_wear,
            prediction=0,
            failure_probability=0.1,
            inference_time_ms=1.0,
            model_name="test_model",
            model_version="1.0.0",
            db_path=db_path,
        )


def test_calculate_psi_for_identical_distributions():
    assert calculate_psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)


def test_calculate_psi_rejects_invalid_distributions():
    with pytest.raises(ValueError):
        calculate_psi([0.5, 0.5], [0.5])

    with pytest.raises(ValueError):
        calculate_psi([0.0, 0.0], [0.5, 0.5])


def test_classify_drift_thresholds():
    assert classify_drift(0.05) == "low"
    assert classify_drift(0.15) == "moderate"
    assert classify_drift(0.30) == "high"


def test_drift_requires_minimum_sample_size(tmp_path):
    db_path = tmp_path / "predictions.db"
    baseline_path = tmp_path / "baseline.json"
    create_test_baseline(baseline_path)
    add_predictions(db_path, 10)

    result = get_input_drift_summary(
        db_path=db_path,
        baseline_path=baseline_path,
    )

    assert result["status"] == "insufficient_data"
    assert result["sample_size"] == 10
    assert result["features"] == {}


def test_stable_inputs_produce_low_drift(tmp_path):
    db_path = tmp_path / "predictions.db"
    baseline_path = tmp_path / "baseline.json"
    create_test_baseline(baseline_path)
    add_predictions(db_path, 60)

    result = get_input_drift_summary(
        db_path=db_path,
        baseline_path=baseline_path,
    )

    assert result["sample_size"] == 60
    assert result["status"] == "low_drift"
    assert len(result["features"]) == 6
    assert all(item["drift_level"] == "low" for item in result["features"].values())


def test_shifted_inputs_detect_drift(tmp_path):
    db_path = tmp_path / "predictions.db"
    baseline_path = tmp_path / "baseline.json"
    create_test_baseline(baseline_path)
    add_predictions(db_path, 60, shifted=True)

    result = get_input_drift_summary(
        db_path=db_path,
        baseline_path=baseline_path,
    )

    assert result["sample_size"] == 60
    assert result["status"] == "high_drift"
    assert any(item["drift_level"] == "high" for item in result["features"].values())


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_numeric_feature",
        "unordered_bin_edges",
        "mismatched_numeric_proportions",
        "invalid_numeric_proportions",
        "missing_categorical_proportion",
        "invalid_categorical_proportions",
        "invalid_training_rows",
    ],
)
def test_invalid_baseline_is_rejected(tmp_path, mutation):
    baseline_path = tmp_path / "baseline.json"
    create_test_baseline(baseline_path)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    if mutation == "missing_numeric_feature":
        del baseline["numeric_features"]["Torque [Nm]"]
    elif mutation == "unordered_bin_edges":
        baseline["numeric_features"]["Torque [Nm]"]["bin_edges"] = [10, 50, 30]
    elif mutation == "mismatched_numeric_proportions":
        baseline["numeric_features"]["Torque [Nm]"]["proportions"] = [1.0]
    elif mutation == "invalid_numeric_proportions":
        baseline["numeric_features"]["Torque [Nm]"]["proportions"] = [float("nan"), 0.5]
    elif mutation == "missing_categorical_proportion":
        del baseline["categorical_features"]["Type"]["proportions"]["H"]
    elif mutation == "invalid_categorical_proportions":
        baseline["categorical_features"]["Type"]["proportions"]["L"] = float("inf")
    elif mutation == "invalid_training_rows":
        baseline["training_rows"] = True

    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")

    with pytest.raises(ValueError):
        get_input_drift_summary(
            db_path=tmp_path / "predictions.db",
            baseline_path=baseline_path,
        )


def test_malformed_baseline_json_is_rejected(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        get_input_drift_summary(
            db_path=tmp_path / "predictions.db",
            baseline_path=baseline_path,
        )


def test_invalid_baseline_rejects_unsupported_machine_type(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    create_test_baseline(baseline_path)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    baseline["categorical_features"]["Type"]["categories"] = ["L", "M", "X"]
    baseline["categorical_features"]["Type"]["proportions"] = {
        "L": 0.6,
        "M": 0.3,
        "X": 0.1,
    }

    baseline_path.write_text(
        json.dumps(baseline),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid baseline categories"):
        get_input_drift_summary(
            db_path=tmp_path / "predictions.db",
            baseline_path=baseline_path,
        )
