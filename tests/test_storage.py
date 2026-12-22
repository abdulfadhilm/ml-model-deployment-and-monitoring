import sqlite3

import pytest
from app.storage.database import (
    get_prediction_history,
    initialize_database,
    record_prediction,
)


def test_initialize_database_creates_file(tmp_path):
    database_path = tmp_path / "predictions.db"

    initialize_database(database_path)

    assert database_path.exists()


def test_initialize_database_migrates_existing_table(tmp_path):
    database_path = tmp_path / "legacy.db"

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                machine_type TEXT NOT NULL,
                air_temperature_k REAL NOT NULL,
                process_temperature_k REAL NOT NULL,
                rotational_speed_rpm REAL NOT NULL,
                torque_nm REAL NOT NULL,
                tool_wear_min REAL NOT NULL,
                prediction INTEGER NOT NULL CHECK (prediction IN (0, 1)),
                failure_probability REAL NOT NULL,
                inference_time_ms REAL NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO prediction_logs VALUES (
                1, '2026-12-22T00:00:00+00:00', 'M',
                298.1, 308.6, 1551, 42.8, 10,
                0, 0.1, 12.5, 'test_model', '1.0.0'
            )
            """
        )

    initialize_database(database_path)

    history = get_prediction_history(db_path=database_path)

    assert len(history) == 1
    assert history[0]["id"] == 1
    assert history[0]["failure_probability"] == 0.1
    assert history[0]["decision_threshold"] == 0.50


def test_record_prediction_and_read_history(tmp_path):
    database_path = tmp_path / "predictions.db"

    prediction_id = record_prediction(
        machine_type="M",
        air_temperature_k=298.1,
        process_temperature_k=308.6,
        rotational_speed_rpm=1551,
        torque_nm=42.8,
        tool_wear_min=0,
        prediction=1,
        failure_probability=0.85,
        decision_threshold=0.30,
        inference_time_ms=12.5,
        model_name="machine_failure_random_forest",
        model_version="1.0.0",
        db_path=database_path,
    )

    history = get_prediction_history(db_path=database_path)

    assert prediction_id == 1
    assert len(history) == 1
    assert history[0]["prediction"] == 1
    assert history[0]["machine_type"] == "M"
    assert history[0]["model_version"] == "1.0.0"
    assert history[0]["decision_threshold"] == 0.30
    assert 0 <= history[0]["failure_probability"] <= 1


def test_history_respects_limit_and_offset(tmp_path):
    database_path = tmp_path / "predictions.db"

    for index in range(3):
        record_prediction(
            machine_type="L",
            air_temperature_k=298.0,
            process_temperature_k=308.0,
            rotational_speed_rpm=1500,
            torque_nm=40.0,
            tool_wear_min=float(index),
            prediction=0,
            failure_probability=0.1,
            inference_time_ms=10.0,
            model_name="machine_failure_random_forest",
            model_version="1.0.0",
            db_path=database_path,
        )

    history = get_prediction_history(
        limit=2,
        offset=1,
        db_path=database_path,
    )

    assert len(history) == 2
    assert history[0]["tool_wear_min"] == 1.0
    assert history[0]["decision_threshold"] == 0.50


def test_invalid_prediction_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Prediction must"):
        record_prediction(
            machine_type="M",
            air_temperature_k=298.0,
            process_temperature_k=308.0,
            rotational_speed_rpm=1500,
            torque_nm=40.0,
            tool_wear_min=10.0,
            prediction=2,
            failure_probability=0.5,
            inference_time_ms=10.0,
            model_name="machine_failure_random_forest",
            model_version="1.0.0",
            db_path=tmp_path / "predictions.db",
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_decision_threshold_is_rejected(tmp_path, threshold):
    with pytest.raises(ValueError, match="Decision threshold"):
        record_prediction(
            machine_type="M",
            air_temperature_k=298.0,
            process_temperature_k=308.0,
            rotational_speed_rpm=1500,
            torque_nm=40.0,
            tool_wear_min=10.0,
            prediction=0,
            failure_probability=0.1,
            inference_time_ms=10.0,
            model_name="machine_failure_random_forest",
            model_version="1.0.0",
            decision_threshold=threshold,
            db_path=tmp_path / "predictions.db",
        )


@pytest.mark.parametrize(
    "inference_time",
    [-0.01, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_inference_time_is_rejected(tmp_path, inference_time):
    with pytest.raises(ValueError, match="Inference time must be finite and non-negative"):
        record_prediction(
            machine_type="M",
            air_temperature_k=298.0,
            process_temperature_k=308.0,
            rotational_speed_rpm=1500,
            torque_nm=40.0,
            tool_wear_min=10.0,
            prediction=0,
            failure_probability=0.1,
            inference_time_ms=inference_time,
            model_name="machine_failure_random_forest",
            model_version="1.0.0",
            db_path=tmp_path / "predictions.db",
        )
