from app.monitoring.metrics import get_monitoring_summary
from app.storage.database import record_prediction


def add_prediction(db_path, prediction, latency, version="1.0.0"):
    return record_prediction(
        machine_type="M",
        air_temperature_k=298.1,
        process_temperature_k=308.6,
        rotational_speed_rpm=1551,
        torque_nm=42.8,
        tool_wear_min=10,
        prediction=prediction,
        failure_probability=0.8 if prediction else 0.1,
        inference_time_ms=latency,
        model_name="machine_failure_random_forest",
        model_version=version,
        db_path=db_path,
    )


def test_empty_database_returns_zero_metrics(tmp_path):
    summary = get_monitoring_summary(tmp_path / "empty.db")

    assert summary["total_predictions"] == 0
    assert summary["predicted_failures"] == 0
    assert summary["predicted_normal"] == 0
    assert summary["failure_rate_percent"] == 0.0
    assert summary["average_latency_ms"] == 0.0
    assert summary["p95_latency_ms"] == 0.0
    assert summary["latest_prediction_at"] is None
    assert summary["model_versions_observed"] == 0


def test_monitoring_summary_calculates_real_metrics(tmp_path):
    database_path = tmp_path / "monitoring.db"

    add_prediction(database_path, 0, 10.0)
    add_prediction(database_path, 1, 20.0)
    add_prediction(database_path, 0, 30.0)
    add_prediction(database_path, 1, 40.0)

    summary = get_monitoring_summary(database_path)

    assert summary["total_predictions"] == 4
    assert summary["predicted_failures"] == 2
    assert summary["predicted_normal"] == 2
    assert summary["failure_rate_percent"] == 50.0
    assert summary["average_latency_ms"] == 25.0
    assert summary["p95_latency_ms"] == 40.0
    assert summary["latest_prediction_at"] is not None
    assert summary["model_versions_observed"] == 1


def test_monitoring_tracks_multiple_model_versions(tmp_path):
    database_path = tmp_path / "versions.db"

    add_prediction(database_path, 0, 10.0, "1.0.0")
    add_prediction(database_path, 1, 15.0, "1.1.0")

    summary = get_monitoring_summary(database_path)

    assert summary["total_predictions"] == 2
    assert summary["model_versions_observed"] == 2
