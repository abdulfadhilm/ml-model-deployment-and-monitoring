# Model Monitoring

## 1. Overview

The project provides local monitoring for a machine learning model serving predictive maintenance requests.

Prediction activity is recorded in SQLite. FastAPI exposes prediction history, operational metrics and input drift results through REST API endpoints.

The monitoring system covers:

- Prediction logging.
- Prediction history.
- Inference latency.
- Operational metrics.
- Training feature baselines.
- Input drift detection.
- API-level monitoring.

## 2. Monitoring Architecture

The monitoring workflow follows this sequence:

1. A client sends a prediction request.
2. The API validates the incoming features.
3. The model generates a prediction.
4. Inference latency is measured.
5. The prediction and input features are recorded in SQLite.
6. Monitoring services retrieve recorded prediction data.
7. Operational metrics and input drift results are exposed through API endpoints.

## 3. Prediction Logging

Each successfully generated prediction is recorded in the SQLite database.

The prediction log stores:

- Creation timestamp.
- Machine type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.
- Predicted class.
- Failure probability.
- Inference time.
- Model name.
- Model version.

Prediction history supports pagination through limit and offset parameters.

The database is stored locally at data/predictions.db.

## 4. Operational Monitoring Metrics

The monitoring summary is calculated from actual recorded predictions.

| Metric | Description |
|---|---|
| Total predictions | Number of recorded predictions |
| Predicted failures | Predictions classified as failures |
| Predicted normal | Predictions classified as normal |
| Failure rate | Percentage of predictions classified as failures |
| Average latency | Mean recorded inference time |
| P95 latency | 95th percentile recorded inference time |
| Latest prediction | Timestamp of the newest prediction |
| Model versions observed | Number of distinct model versions recorded |

These metrics describe model-serving activity.

They do not represent actual machine failure rates or verified model performance.

## 5. Training Feature Baseline

The training feature baseline is generated from the training portion of the dataset.

It contains reference distributions for:

- Machine type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.

The baseline is stored at:

reports/feature_baseline.json

The baseline uses the same training split configuration as model training.

The dataset SHA256 hash is recorded to identify the source dataset used to generate the baseline.

## 6. Input Drift Monitoring

Input drift monitoring compares recent prediction inputs with the training feature baseline.

The monitoring engine uses Population Stability Index (PSI) to compare reference and observed feature distributions.

PSI is calculated separately for each monitored feature.

### 6.1 PSI Interpretation

| PSI Value | Drift Level |
|---|---|
| Below 0.10 | Low |
| 0.10 to below 0.25 | Moderate |
| 0.25 or above | High |

### 6.2 Overall Drift Status

- low_drift: All monitored features have low drift.
- moderate_drift: At least one feature has moderate drift and none has high drift.
- high_drift: At least one feature has high drift.
- insufficient_data: The minimum monitoring sample size has not been reached.

### 6.3 Sampling Configuration

| Setting | Value |
|---|---|
| Minimum sample size | 30 records |
| Default sample limit | 1,000 records |
| Minimum configurable sample limit | 1 record |
| Maximum configurable sample limit | 10,000 records |
| Sampling order | Most recent prediction records |

The monitoring engine uses the most recent records available in SQLite.

When fewer than 30 records are available, the endpoint returns insufficient_data without calculating feature drift.

The minimum sample size is an implementation threshold, not a guarantee of statistical reliability.

## 7. REST API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Application health check |
| GET | /model/info | Model metadata |
| POST | /predict | Generate and log a prediction |
| GET | /predictions | Retrieve prediction history |
| GET | /monitoring/summary | Retrieve operational metrics |
| GET | /monitoring/drift | Retrieve input drift results |

### 7.1 Prediction History

Example request:

GET /predictions?limit=100&offset=0

The endpoint returns recorded prediction history with pagination.

The maximum supported page size is 1,000 records.

### 7.2 Monitoring Summary

Example request:

GET /monitoring/summary

The response contains operational metrics calculated from the prediction database.

### 7.3 Input Drift

Default request:

GET /monitoring/drift

Custom sample limit:

GET /monitoring/drift?sample_limit=500

Example insufficient-data response:

    {
      "status": "insufficient_data",
      "sample_size": 1,
      "minimum_sample_size": 30,
      "baseline_rows": 8000,
      "sample_limit": 1000,
      "features": {}
    }

The example illustrates the response structure. Actual values depend on the prediction database.

## 8. API Error Handling

The API validates prediction inputs and request parameters.

- Invalid prediction inputs return HTTP 422.
- Invalid pagination parameters return HTTP 422.
- Invalid drift sample limits return HTTP 422.
- Unavailable prediction storage returns HTTP 503.
- Unavailable drift monitoring data returns HTTP 503.

A prediction may be generated successfully but fail to be recorded. In that case, the API reports that the prediction could not be recorded.

## 9. Automated Testing

The monitoring implementation includes automated tests covering:

- Prediction storage.
- Prediction history.
- Monitoring summary calculations.
- Empty monitoring data.
- PSI calculations.
- Invalid PSI distributions.
- Drift classification thresholds.
- Insufficient monitoring samples.
- Stable feature distributions.
- Shifted feature distributions.
- Drift API responses.
- Invalid drift sample limits.
- Missing baseline handling.

## 10. Monitoring Limitations

- Input drift does not prove that model performance has degraded.
- The monitoring system does not currently collect ground-truth outcomes for predictions.
- Live accuracy, precision, recall and F1-score cannot be calculated without labelled outcomes.
- PSI thresholds are practical monitoring rules, not universal statistical guarantees.
- Small samples can produce unstable drift estimates.
- Monitoring currently uses a record-count-based sample rather than a time-based window.
- The system does not automatically retrain the model when drift is detected.
- The dataset is synthetic predictive maintenance data.
- Model results are an engineering demonstration, not evidence of validated industrial performance.

## 11. Current Scope

The monitoring implementation is designed as a local MLOps engineering demonstration.

It provides prediction logging, operational metrics, feature baseline generation and input drift detection through a REST API.

The application uses locally stored model artifacts and SQLite prediction records.
