from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "machine_failure_model.joblib"

REQUIRED_METADATA_FIELDS = {
    "model_name",
    "model_version",
    "algorithm",
    "trained_at",
    "features",
    "training_rows",
    "testing_rows",
    "metrics",
}


def _validate_model_bundle(bundle: dict) -> None:
    if "pipeline" not in bundle or "metadata" not in bundle:
        raise ValueError("Model artifact is missing required components.")

    pipeline = bundle["pipeline"]

    try:
        classes = getattr(pipeline, "classes_", None)
        valid_pipeline = (
            callable(getattr(pipeline, "predict_proba", None))
            and classes is not None
            and 1 in classes
        )
    except (TypeError, ValueError):
        valid_pipeline = False

    if not valid_pipeline:
        raise ValueError("Invalid model pipeline.")

    metadata = bundle["metadata"]

    if not isinstance(metadata, dict):
        raise ValueError("Invalid model metadata.")

    missing_fields = REQUIRED_METADATA_FIELDS - metadata.keys()

    if missing_fields:
        raise ValueError(
            f"Model metadata is missing required metadata fields: {sorted(missing_fields)}"
        )

    string_fields = ("model_name", "model_version", "algorithm", "trained_at")

    if any(
        not isinstance(metadata[field], str) or not metadata[field].strip()
        for field in string_fields
    ):
        raise ValueError("Invalid model metadata.")

    features = metadata["features"]

    if (
        not isinstance(features, list)
        or not features
        or any(not isinstance(feature, str) or not feature.strip() for feature in features)
    ):
        raise ValueError("Invalid model metadata.")

    for field in ("training_rows", "testing_rows"):
        value = metadata[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("Invalid model metadata.")

    if not isinstance(metadata["metrics"], dict):
        raise ValueError("Invalid model metadata.")


@lru_cache(maxsize=1)
def load_model_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    try:
        bundle = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise ValueError("Unable to load model artifact.") from exc

    if not isinstance(bundle, dict):
        raise ValueError("Invalid model artifact format.")

    _validate_model_bundle(bundle)

    return bundle
