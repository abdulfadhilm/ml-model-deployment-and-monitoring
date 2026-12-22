import numpy as np
import pytest
from app.api import routes
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)

PAYLOAD = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_model_information_endpoint():
    response = client.get("/model/info")

    assert response.status_code == 200
    assert response.json()["model_version"] == "1.0.0"


def test_prediction_is_logged(monkeypatch):
    recorded = {}

    def fake_record_prediction(**kwargs):
        recorded.update(kwargs)
        return 1

    monkeypatch.setattr(routes, "record_prediction", fake_record_prediction)

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 200
    assert response.json()["prediction"] == 0
    assert response.json()["decision_threshold"] == 0.50
    assert recorded["machine_type"] == "M"
    assert recorded["model_version"] == "1.0.0"
    assert recorded["decision_threshold"] == 0.50
    assert 0 <= recorded["failure_probability"] <= 1
    assert recorded["inference_time_ms"] >= 0


def test_prediction_supports_numpy_class_array(monkeypatch):
    bundle = routes.load_model_bundle()

    class NumpyClassPipeline:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            return [[0.65, 0.35]]

    bundle["pipeline"] = NumpyClassPipeline()
    monkeypatch.setattr(routes, "load_model_bundle", lambda: bundle)
    monkeypatch.setattr(routes, "record_prediction", lambda **kwargs: 1)

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 200
    assert response.json()["failure_probability"] == 0.35
    assert response.json()["prediction"] == 0


def test_prediction_uses_metadata_threshold(monkeypatch):
    original_loader = routes.load_model_bundle
    bundle = original_loader()

    class CandidatePipeline:
        classes_ = [0, 1]

        def predict_proba(self, features):
            return [[0.65, 0.35]]

    bundle["pipeline"] = CandidatePipeline()
    bundle["metadata"]["decision_threshold"] = 0.30
    monkeypatch.setattr(routes, "load_model_bundle", lambda: bundle)
    monkeypatch.setattr(routes, "record_prediction", lambda **kwargs: 1)

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["decision_threshold"] == 0.30
    assert response.json()["failure_probability"] == 0.35


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_prediction_accepts_threshold_boundaries(monkeypatch, threshold):
    bundle = routes.load_model_bundle()

    class CandidatePipeline:
        classes_ = [0, 1]

        def predict_proba(self, features):
            return [[0.65, 0.35]]

    bundle["pipeline"] = CandidatePipeline()
    bundle["metadata"]["decision_threshold"] = threshold
    monkeypatch.setattr(routes, "load_model_bundle", lambda: bundle)
    monkeypatch.setattr(routes, "record_prediction", lambda **kwargs: 1)

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 200
    assert response.json()["decision_threshold"] == threshold
    assert response.json()["prediction"] == int(0.35 >= threshold)


@pytest.mark.parametrize("threshold", [1.5, float("nan"), float("inf"), float("-inf")])
def test_invalid_model_threshold_returns_server_error(monkeypatch, threshold):
    bundle = routes.load_model_bundle()
    bundle["metadata"]["decision_threshold"] = threshold
    monkeypatch.setattr(routes, "load_model_bundle", lambda: bundle)

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 503


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_model_probability_returns_server_error(monkeypatch, probability):
    bundle = routes.load_model_bundle()

    class InvalidProbabilityPipeline:
        classes_ = [0, 1]

        def predict_proba(self, features):
            return [[1 - probability, probability]]

    bundle["pipeline"] = InvalidProbabilityPipeline()
    monkeypatch.setattr(routes, "load_model_bundle", lambda: bundle)

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 503


def test_invalid_prediction_input_is_rejected():
    response = client.post(
        "/predict",
        json={**PAYLOAD, "type": "INVALID"},
    )

    assert response.status_code == 422


def test_unexpected_prediction_field_is_rejected():
    response = client.post(
        "/predict",
        json={**PAYLOAD, "unexpected": 123},
    )

    assert response.status_code == 422


def test_monitoring_summary_endpoint(monkeypatch):
    expected = {
        "total_predictions": 10,
        "predicted_failures": 2,
        "predicted_normal": 8,
        "failure_rate_percent": 20.0,
        "average_latency_ms": 12.5,
        "p95_latency_ms": 20.0,
        "latest_prediction_at": "2026-12-22T06:30:00+00:00",
        "model_versions_observed": 1,
    }

    monkeypatch.setattr(
        routes,
        "get_monitoring_summary",
        lambda: expected,
    )

    response = client.get("/monitoring/summary")

    assert response.status_code == 200
    assert response.json() == expected


def test_prediction_history_endpoint(monkeypatch):
    record = {
        "id": 1,
        "created_at": "2026-12-22T06:30:00+00:00",
        "machine_type": "M",
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551,
        "torque_nm": 42.8,
        "tool_wear_min": 0.0,
        "prediction": 0,
        "failure_probability": 0.1,
        "decision_threshold": 0.50,
        "inference_time_ms": 12.5,
        "model_name": "machine_failure_random_forest",
        "model_version": "1.0.0",
    }

    monkeypatch.setattr(
        routes,
        "get_prediction_history",
        lambda **kwargs: [record],
    )

    response = client.get("/predictions?limit=10&offset=0")

    assert response.status_code == 200
    assert response.json()["limit"] == 10
    assert response.json()["offset"] == 0
    assert len(response.json()["items"]) == 1
    assert response.json()["items"][0]["model_version"] == "1.0.0"
    assert response.json()["items"][0]["decision_threshold"] == 0.50


def test_prediction_history_rejects_invalid_pagination():
    response = client.get("/predictions?limit=0")

    assert response.status_code == 422


def test_prediction_history_rejects_excessive_limit():
    response = client.get("/predictions?limit=1001")

    assert response.status_code == 422


def test_input_drift_monitoring_endpoint(monkeypatch):
    expected = {
        "status": "low_drift",
        "sample_size": 60,
        "minimum_sample_size": 30,
        "baseline_rows": 8000,
        "sample_limit": 1000,
        "features": {
            "Air temperature [K]": {
                "psi": 0.02,
                "drift_level": "low",
            }
        },
    }

    monkeypatch.setattr(
        routes,
        "get_input_drift_summary",
        lambda **kwargs: expected,
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 200
    assert response.json() == expected


def test_input_drift_monitoring_insufficient_data(monkeypatch):
    expected = {
        "status": "insufficient_data",
        "sample_size": 5,
        "minimum_sample_size": 30,
        "baseline_rows": 8000,
        "sample_limit": 1000,
        "features": {},
    }

    monkeypatch.setattr(
        routes,
        "get_input_drift_summary",
        lambda **kwargs: expected,
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_data"
    assert response.json()["features"] == {}


def test_input_drift_monitoring_rejects_invalid_sample_limit():
    response = client.get("/monitoring/drift?sample_limit=0")

    assert response.status_code == 422


def test_input_drift_monitoring_handles_missing_baseline(monkeypatch):
    def raise_missing_baseline(**kwargs):
        raise FileNotFoundError("Baseline not found.")

    monkeypatch.setattr(
        routes,
        "get_input_drift_summary",
        raise_missing_baseline,
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 503


def test_model_execution_error_returns_server_error(monkeypatch):
    bundle = routes.load_model_bundle()

    class BrokenPipeline:
        classes_ = [0, 1]

        def predict_proba(self, features):
            raise RuntimeError("Internal model failure")

    bundle["pipeline"] = BrokenPipeline()
    monkeypatch.setattr(routes, "load_model_bundle", lambda: bundle)

    response = client.post("/predict", json=PAYLOAD)

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Prediction could not be generated because the model is unavailable."
    )


def test_input_drift_monitoring_handles_invalid_baseline(monkeypatch):
    def raise_invalid_baseline(**kwargs):
        raise ValueError("Feature baseline contains invalid JSON.")

    monkeypatch.setattr(
        routes,
        "get_input_drift_summary",
        raise_invalid_baseline,
    )

    response = client.get("/monitoring/drift")

    assert response.status_code == 503
    assert response.json()["detail"] == ("Input drift monitoring data is unavailable.")
