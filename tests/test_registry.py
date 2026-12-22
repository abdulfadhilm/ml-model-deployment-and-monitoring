import joblib
import pytest
from app.model import registry


class TestPipeline:
    classes_ = [0, 1]

    def predict_proba(self, features):
        return [[0.9, 0.1]]


class MissingClassesPipeline:
    def predict_proba(self, features):
        return [[0.9, 0.1]]


class MissingPredictPipeline:
    classes_ = [0, 1]


class MissingPositiveClassPipeline:
    classes_ = [0]

    def predict_proba(self, features):
        return [[1.0]]


@pytest.fixture(autouse=True)
def clear_registry_cache():
    registry.load_model_bundle.cache_clear()
    yield
    registry.load_model_bundle.cache_clear()


@pytest.fixture
def valid_bundle():
    return {
        "pipeline": TestPipeline(),
        "metadata": {
            "model_name": "test_model",
            "model_version": "1.0.0",
            "algorithm": "RandomForestClassifier",
            "trained_at": "2026-12-22T00:00:00+00:00",
            "features": ["Type"],
            "training_rows": 8000,
            "testing_rows": 2000,
            "metrics": {"accuracy": 0.98},
        },
    }


def test_loads_valid_model_bundle(tmp_path, monkeypatch, valid_bundle):
    model_path = tmp_path / "model.joblib"
    joblib.dump(valid_bundle, model_path)
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)

    loaded = registry.load_model_bundle()

    assert loaded["metadata"] == valid_bundle["metadata"]
    assert loaded["pipeline"].classes_ == [0, 1]


def test_missing_model_artifact_raises_file_not_found(tmp_path, monkeypatch):
    model_path = tmp_path / "missing.joblib"
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        registry.load_model_bundle()


def test_corrupted_model_artifact_raises_value_error(tmp_path, monkeypatch):
    model_path = tmp_path / "corrupted.joblib"
    model_path.write_bytes(b"invalid model artifact")
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)

    with pytest.raises(ValueError, match="Unable to load model artifact"):
        registry.load_model_bundle()


def test_non_dictionary_artifact_raises_value_error(tmp_path, monkeypatch):
    model_path = tmp_path / "invalid.joblib"
    joblib.dump(["invalid"], model_path)
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)

    with pytest.raises(ValueError, match="Invalid model artifact format"):
        registry.load_model_bundle()


@pytest.mark.parametrize(
    "bundle",
    [
        {"metadata": {"model_name": "test_model"}},
        {"pipeline": TestPipeline()},
    ],
)
def test_missing_required_component_raises_value_error(tmp_path, monkeypatch, bundle):
    model_path = tmp_path / "incomplete.joblib"
    joblib.dump(bundle, model_path)
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)

    with pytest.raises(ValueError, match="missing required components"):
        registry.load_model_bundle()


@pytest.mark.parametrize("pipeline", [None, {}, object()])
def test_invalid_pipeline_component_raises_value_error(
    tmp_path, monkeypatch, valid_bundle, pipeline
):
    valid_bundle["pipeline"] = pipeline
    model_path = tmp_path / "invalid_pipeline.joblib"
    model_path.touch()
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)
    monkeypatch.setattr(registry.joblib, "load", lambda path: valid_bundle)

    with pytest.raises(ValueError, match="Invalid model pipeline"):
        registry.load_model_bundle()


@pytest.mark.parametrize(
    "pipeline",
    [
        MissingClassesPipeline(),
        MissingPredictPipeline(),
        MissingPositiveClassPipeline(),
    ],
)
def test_pipeline_missing_prediction_interface_raises_value_error(
    tmp_path, monkeypatch, valid_bundle, pipeline
):
    valid_bundle["pipeline"] = pipeline
    model_path = tmp_path / "invalid_interface.joblib"
    model_path.touch()
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)
    monkeypatch.setattr(registry.joblib, "load", lambda path: valid_bundle)

    with pytest.raises(ValueError, match="Invalid model pipeline"):
        registry.load_model_bundle()


@pytest.mark.parametrize("metadata", [None, [], "invalid"])
def test_invalid_metadata_component_raises_value_error(
    tmp_path, monkeypatch, valid_bundle, metadata
):
    valid_bundle["metadata"] = metadata
    model_path = tmp_path / "invalid_metadata.joblib"
    model_path.touch()
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)
    monkeypatch.setattr(registry.joblib, "load", lambda path: valid_bundle)

    with pytest.raises(ValueError, match="Invalid model metadata"):
        registry.load_model_bundle()


def test_missing_metadata_fields_raise_value_error(tmp_path, monkeypatch, valid_bundle):
    del valid_bundle["metadata"]["model_version"]
    model_path = tmp_path / "incomplete_metadata.joblib"
    model_path.touch()
    monkeypatch.setattr(registry, "MODEL_PATH", model_path)
    monkeypatch.setattr(registry.joblib, "load", lambda path: valid_bundle)

    with pytest.raises(ValueError, match="missing required metadata fields"):
        registry.load_model_bundle()
