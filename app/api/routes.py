import math
import sqlite3
from time import perf_counter

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.model.registry import load_model_bundle
from app.monitoring.drift import get_input_drift_summary
from app.monitoring.metrics import get_monitoring_summary
from app.schemas.prediction import (
    HealthResponse,
    InputDriftResponse,
    ModelInfoResponse,
    MonitoringSummaryResponse,
    PredictionHistoryResponse,
    PredictionLogResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.storage.database import get_prediction_history, record_prediction

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    try:
        load_model_bundle()
    except (FileNotFoundError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Model is unavailable.",
        ) from None

    return HealthResponse(status="healthy", model_loaded=True)


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    try:
        metadata = load_model_bundle()["metadata"]
    except (FileNotFoundError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Model is unavailable.",
        ) from None

    return ModelInfoResponse(
        model_name=metadata["model_name"],
        model_version=metadata["model_version"],
        algorithm=metadata["algorithm"],
        trained_at=metadata["trained_at"],
        features=metadata["features"],
        training_rows=metadata["training_rows"],
        testing_rows=metadata["testing_rows"],
        metrics=metadata["metrics"],
    )


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        bundle = load_model_bundle()
    except (FileNotFoundError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="Model is unavailable.",
        ) from None

    features = pd.DataFrame(
        [
            {
                "Type": request.type,
                "Air temperature [K]": request.air_temperature_k,
                "Process temperature [K]": request.process_temperature_k,
                "Rotational speed [rpm]": request.rotational_speed_rpm,
                "Torque [Nm]": request.torque_nm,
                "Tool wear [min]": request.tool_wear_min,
            }
        ]
    )

    pipeline = bundle["pipeline"]
    metadata = bundle["metadata"]

    try:
        decision_threshold = float(metadata.get("decision_threshold", 0.50))

        if not math.isfinite(decision_threshold) or not 0 <= decision_threshold <= 1:
            raise ValueError("Model decision threshold must be between 0 and 1.")

        start = perf_counter()

        probabilities = pipeline.predict_proba(features)[0]
        classes = list(pipeline.classes_)
        positive_index = classes.index(1)
        failure_probability = float(probabilities[positive_index])
        if not math.isfinite(failure_probability) or not 0 <= failure_probability <= 1:
            raise ValueError("Model returned an invalid failure probability.")
        prediction = int(failure_probability >= decision_threshold)

        inference_time_ms = (perf_counter() - start) * 1000

    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Prediction could not be generated: {exc}",
        ) from exc

    try:
        record_prediction(
            machine_type=request.type,
            air_temperature_k=request.air_temperature_k,
            process_temperature_k=request.process_temperature_k,
            rotational_speed_rpm=request.rotational_speed_rpm,
            torque_nm=request.torque_nm,
            tool_wear_min=request.tool_wear_min,
            prediction=prediction,
            failure_probability=failure_probability,
            decision_threshold=decision_threshold,
            inference_time_ms=round(inference_time_ms, 4),
            model_name=metadata["model_name"],
            model_version=metadata["model_version"],
        )
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=503,
            detail="Prediction was generated but could not be recorded.",
        ) from exc

    return PredictionResponse(
        prediction=prediction,
        result="failure" if prediction == 1 else "normal",
        failure_probability=failure_probability,
        decision_threshold=decision_threshold,
        inference_time_ms=round(inference_time_ms, 4),
        model_name=metadata["model_name"],
        model_version=metadata["model_version"],
    )


@router.get(
    "/monitoring/summary",
    response_model=MonitoringSummaryResponse,
)
def monitoring_summary() -> MonitoringSummaryResponse:
    try:
        summary = get_monitoring_summary()
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=503,
            detail="Monitoring data is unavailable.",
        ) from exc

    return MonitoringSummaryResponse(**summary)


@router.get(
    "/monitoring/drift",
    response_model=InputDriftResponse,
)
def input_drift_monitoring(
    sample_limit: int = Query(default=1000, ge=1, le=10000),
) -> InputDriftResponse:
    try:
        summary = get_input_drift_summary(sample_limit=sample_limit)
    except (sqlite3.Error, FileNotFoundError, ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Input drift monitoring data is unavailable.",
        ) from exc

    return InputDriftResponse(**summary)


@router.get(
    "/predictions",
    response_model=PredictionHistoryResponse,
)
def prediction_history(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> PredictionHistoryResponse:
    try:
        records = get_prediction_history(limit=limit, offset=offset)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=503,
            detail="Prediction history is unavailable.",
        ) from exc

    return PredictionHistoryResponse(
        items=[PredictionLogResponse(**record) for record in records],
        limit=limit,
        offset=offset,
    )
