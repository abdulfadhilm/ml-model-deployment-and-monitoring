from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "machine_failure_model.joblib"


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

    if "pipeline" not in bundle or "metadata" not in bundle:
        raise ValueError("Model artifact is missing required components.")

    return bundle
