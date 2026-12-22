from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(gt=0)
    process_temperature_k: float = Field(gt=0)
    rotational_speed_rpm: float = Field(gt=0)
    torque_nm: float = Field(gt=0)
    tool_wear_min: float = Field(ge=0)


class PredictionResponse(BaseModel):
    prediction: int
    result: str
    failure_probability: float
    decision_threshold: float
    inference_time_ms: float
    model_name: str
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    algorithm: str
    trained_at: str
    features: list[str]
    training_rows: int
    testing_rows: int
    metrics: dict


class PredictionLogResponse(BaseModel):
    id: int
    created_at: str
    machine_type: str
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float
    prediction: int
    failure_probability: float
    decision_threshold: float
    inference_time_ms: float
    model_name: str
    model_version: str


class PredictionHistoryResponse(BaseModel):
    items: list[PredictionLogResponse]
    limit: int
    offset: int


class MonitoringSummaryResponse(BaseModel):
    total_predictions: int
    predicted_failures: int
    predicted_normal: int
    failure_rate_percent: float
    average_latency_ms: float
    p95_latency_ms: float
    latest_prediction_at: str | None
    model_versions_observed: int


class DriftFeatureResponse(BaseModel):
    psi: float
    drift_level: Literal["low", "moderate", "high"]


class InputDriftResponse(BaseModel):
    status: Literal[
        "insufficient_data",
        "low_drift",
        "moderate_drift",
        "high_drift",
    ]
    sample_size: int
    minimum_sample_size: int
    baseline_rows: int
    sample_limit: int
    features: dict[str, DriftFeatureResponse]
