import pytest
from app.api import routes


class TestPipeline:
    classes_ = [0, 1]

    def predict(self, features):
        return [0]

    def predict_proba(self, features):
        return [[0.9, 0.1]]


@pytest.fixture(autouse=True)
def mock_model_bundle(monkeypatch):
    bundle = {
        "pipeline": TestPipeline(),
        "metadata": {
            "model_name": "machine_failure_random_forest",
            "model_version": "1.0.0",
            "decision_threshold": 0.50,
            "algorithm": "RandomForestClassifier",
            "trained_at": "2026-12-22T00:00:00+00:00",
            "features": [
                "Type",
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
            ],
            "training_rows": 8000,
            "testing_rows": 2000,
            "metrics": {
                "accuracy": 0.9825,
                "precision": 0.8367346938775511,
                "recall": 0.6029411764705882,
                "f1_score": 0.7008547008547008,
                "roc_auc": 0.9661049202289611,
                "average_precision": 0.7627984005870277,
            },
        },
    }

    monkeypatch.setattr(routes, "load_model_bundle", lambda: bundle)
