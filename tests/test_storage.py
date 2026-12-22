from app.storage.database import (
    get_prediction_history,
    initialize_database,
    record_prediction,
)


def test_initialize_database_creates_file(tmp_path):
    database_path = tmp_path / "predictions.db"

    initialize_database(database_path)

    assert database_path.exists()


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


def test_invalid_prediction_is_rejected(tmp_path):
    import pytest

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
