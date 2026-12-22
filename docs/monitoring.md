# Model Monitoring

## Overview

The application records prediction activity in SQLite and exposes operational metrics, prediction history and input drift results through FastAPI.

Monitoring covers prediction logging, inference latency, operational metrics and changes in incoming feature distributions.

## Prediction Records

Predictions are recorded in the SQLite database at `data/predictions.db` when storage succeeds.

Records include:

- Creation timestamp.
- Machine type and operating features.
- Predicted class.
- Failure probability.
- Decision threshold.
- Inference time.
- Model name and version.

Prediction history supports pagination through `limit` and `offset` parameters.

## Operational Metrics

The monitoring summary is calculated from recorded prediction data.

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

These metrics describe model-serving activity. They do not represent actual machine failure rates or verified model performance.

## Training Feature Baseline

The feature baseline is generated separately from model training using the training portion of the dataset.

It contains reference distributions for:

- Machine type.
- Air temperature.
- Process temperature.
- Rotational speed.
- Torque.
- Tool wear.

The baseline is saved to `reports/feature_baseline.json`.

It uses the same stratified training split configuration as model training. The dataset SHA256 hash is recorded to identify the source dataset.

Generate the baseline with:

    python -m app.monitoring.baseline

## Input Drift Detection

The monitoring engine uses Population Stability Index (PSI) to compare recent prediction inputs against the training feature baseline.

PSI is calculated separately for each monitored feature.

### PSI thresholds

| PSI | Drift level |
|---|---|
| Below 0.10 | Low |
| 0.10 to below 0.25 | Moderate |
| 0.25 or above | High |

### Overall drift status

| Status | Meaning |
|---|---|
| `low_drift` | All monitored features have low drift |
| `moderate_drift` | At least one feature has moderate drift and none has high drift |
| `high_drift` | At least one feature has high drift |
| `insufficient_data` | Fewer than the required number of records are available |

### Sampling configuration

| Setting | Value |
|---|---:|
| Minimum sample size | 30 records |
| Default sample limit | 1,000 records |
| Minimum sample limit | 1 record |
| Maximum sample limit | 10,000 records |

The engine uses the most recent prediction records available in SQLite.

When fewer than 30 records are available, the endpoint returns `insufficient_data` without calculating feature drift. This minimum is an implementation threshold, not a guarantee of statistical reliability.

## API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/monitoring/summary` | Retrieve operational metrics |
| GET | `/monitoring/drift` | Retrieve input drift results |
| GET | `/predictions` | Retrieve prediction history |

### Prediction history

Example:

    GET /predictions?limit=100&offset=0

The maximum page size is 1,000 records.

### Monitoring summary

    GET /monitoring/summary

Returns operational metrics calculated from the prediction database.

### Input drift

Default request:

    GET /monitoring/drift

Custom sample limit:

    GET /monitoring/drift?sample_limit=500

Example response when insufficient records are available:

    {
      "status": "insufficient_data",
      "sample_size": 1,
      "minimum_sample_size": 30,
      "baseline_rows": 8000,
      "sample_limit": 1000,
      "features": {}
    }

The example illustrates the response structure. Actual values depend on the prediction database and baseline.

## Error Handling

The API validates prediction inputs and request parameters.

- Invalid prediction inputs return HTTP 422.
- Invalid pagination parameters return HTTP 422.
- Invalid drift sample limits return HTTP 422.
- Unavailable prediction storage returns HTTP 503.
- Unavailable model or monitoring data returns HTTP 503.

A prediction can be generated successfully but fail to be recorded. In that case, the API returns an error indicating that the prediction could not be recorded.

## Limitations

- Input drift does not establish that model performance has degraded.
- Ground-truth outcomes are not collected for live predictions.
- Live accuracy, precision, recall and F1-score cannot be calculated without labelled outcomes.
- PSI thresholds are practical monitoring rules, not universal statistical guarantees.
- Small samples can produce unstable drift estimates.
- Monitoring uses a record-count-based sample rather than a time-based window.
- Automatic model retraining is not implemented.
- The dataset contains synthetic predictive maintenance records.
- Model results are an engineering demonstration, not evidence of validated industrial performance.
