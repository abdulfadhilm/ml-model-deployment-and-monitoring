# ML Model Deployment and Monitoring

A local machine learning application for predictive maintenance, model serving and input drift monitoring.

## Overview

This project demonstrates an end-to-end machine learning deployment and monitoring workflow using Python, scikit-learn, FastAPI and SQLite.

It trains a machine failure prediction model, serves predictions through REST APIs, stores prediction records and monitors operational metrics and input feature drift.

## Features

- Machine failure prediction using Random Forest.
- Automated model training and evaluation.
- Reusable preprocessing and prediction pipeline.
- FastAPI model serving and input validation.
- Prediction logging with SQLite.
- Paginated prediction history.
- Model metadata endpoint.
- Inference latency tracking.
- Operational monitoring metrics.
- Training feature baseline generation.
- PSI-based input drift detection.
- Automated tests and code quality checks.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| Machine Learning | scikit-learn |
| Data Processing | Pandas, NumPy |
| API Framework | FastAPI |
| API Server | Uvicorn |
| Database | SQLite |
| Model Persistence | Joblib |
| Data Validation | Pydantic |
| Testing | Pytest, HTTPX |
| Code Quality | Ruff |

## Problem Statement

Deploying a machine learning model involves more than training it. A prediction service also needs input validation, reliable inference, prediction records and visibility into operational behaviour and changes in incoming data.

This project addresses these requirements through a local machine learning deployment and monitoring workflow for predictive maintenance.

## Solution

The application combines a trained Random Forest classifier with a FastAPI service and SQLite storage.

It validates prediction requests, returns machine failure predictions, records inference results and latency, and exposes operational monitoring endpoints. A training feature baseline is used to compare recent prediction inputs through Population Stability Index (PSI).

## Architecture

The application separates model training, prediction serving and monitoring.

```mermaid
flowchart TD
    subgraph Training["Model Training"]
        A["UCI AI4I Dataset"] --> B["Validate and Preprocess Data"]
        B --> C["Train and Evaluate Random Forest"]
        C --> D["Save Trained Model and Metrics"]
    end

    subgraph Baseline["Feature Baseline"]
        A --> E["Generate Baseline from Training Split"]
        E --> F["Save Baseline JSON"]
    end

    subgraph Serving["Prediction Serving"]
        G["Prediction Request"] --> H["FastAPI Input Validation"]
        H --> I["Retrieve Cached Model Bundle"]
        I --> J["Generate Prediction and Probability"]
        J --> K["Store Prediction and Input in SQLite"]
        J --> L["Return Prediction Response"]
    end

    subgraph Monitoring["Monitoring"]
        K --> M["Operational Metrics and Prediction History"]
        K --> N["Compare Recent Inputs with Baseline"]
        F --> N
        N --> O["PSI Drift Summary"]
    end

    D --> I


```

The training workflow produces the model artifact, while a separate baseline workflow generates the reference feature distributions from the dataset. The API retrieves the cached model bundle for inference. Monitoring compares recent prediction inputs stored in SQLite against the saved baseline to report operational metrics and input drift.

## Dataset

**UCI AI4I 2020 Predictive Maintenance Dataset**

The dataset contains 10,000 synthetic industrial machine records with operating conditions and machine failure labels.

The model uses six features:

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Target: machine failure.

The raw dataset is stored locally and excluded from Git.

## Model Training

The project uses a RandomForestClassifier with:

- 300 estimators.
- Balanced subsampling for class weights.
- Minimum leaf size of 2.
- Random state of 42.
- Stratified 80/20 train-test split.

Categorical machine type is transformed using OneHotEncoder. Preprocessing and classification are combined into a scikit-learn pipeline.

## Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 98.25% |
| Precision | 83.67% |
| Recall | 60.29% |
| F1-score | 70.09% |
| ROC-AUC | 96.61% |
| Average Precision | 76.28% |

Confusion matrix:

| Actual | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Normal | 1,924 | 8 |
| Failure | 27 | 41 |

The model misses 27 of the 68 actual failure cases in the test set. Accuracy alone should not be used to judge its suitability for predictive maintenance.

These results are an engineering demonstration using a synthetic dataset, not validated industrial performance.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Check application and model availability |
| GET | /model/info | Retrieve model metadata |
| POST | /predict | Generate a machine failure prediction |
| GET | /predictions | Retrieve prediction history |
| GET | /monitoring/summary | Retrieve operational metrics |
| GET | /monitoring/drift | Retrieve input drift results |

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

The prediction endpoint accepts machine type, air temperature, process temperature, rotational speed, torque and tool wear. Prediction history supports a page size of 1 to 1,000 records and a non-negative offset. Drift monitoring accepts a sample limit from 1 to 10,000 records.

Its response includes the prediction, result, failure probability, inference time, model name and model version.

## Monitoring

### Operational Metrics

The monitoring API calculates:

- Total predictions.
- Predicted failures and normal records.
- Predicted failure rate.
- Average inference latency.
- P95 inference latency.
- Latest prediction timestamp.
- Model versions observed.

Metrics are calculated from actual SQLite prediction records.

### Input Drift

The drift engine compares recent prediction inputs with the training feature baseline using Population Stability Index (PSI).

| PSI | Interpretation |
|---|---|
| Below 0.10 | Low drift |
| 0.10 to below 0.25 | Moderate drift |
| 0.25 or above | High drift |

A minimum of 30 records is required before drift calculations are performed. The default monitoring sample limit is 1,000 recent records.

Input drift indicates changes in feature distributions. It does not establish that model performance has degraded.

## Project Structure

- app/
  - api/routes.py
  - model/train.py
  - model/registry.py
  - monitoring/baseline.py
  - monitoring/drift.py
  - monitoring/metrics.py
  - schemas/prediction.py
  - storage/database.py
  - main.py
- data/
- docs/monitoring.md
- models/
- reports/
- tests/
  - test_api.py
  - test_drift.py
  - test_monitoring.py
  - test_storage.py
- .github/
- .gitignore
- pyproject.toml
- requirements.txt
- README.md

## Setup

Requirements:

- Python 3.13+

Create a virtual environment:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

## Run the Application

    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/docs for interactive API documentation.

## Train the Model

Place the UCI AI4I dataset at:

    data/raw/ai4i2020.csv

Run:

    python -m app.model.train

The model artifact is saved to models/machine_failure_model.joblib. Training metrics are saved to reports/training_metrics.json.

## Generate the Feature Baseline

    python -m app.monitoring.baseline

The generated baseline is saved to reports/feature_baseline.json.

## Run Tests

    python -m pytest tests -v

## Code Quality

    python -m ruff check .
    python -m ruff format --check .
    python -m pip check

## Documentation

Additional monitoring details, PSI thresholds, API behaviour, sampling configuration and known limitations are available in docs/monitoring.md.

## Limitations

- The dataset contains synthetic predictive maintenance records.
- The model's failure recall is 60.29% on the current test split.
- Ground-truth outcomes are not collected for live predictions.
- Live model accuracy and other performance metrics are not currently available.
- Input drift does not establish model performance degradation.
- Automatic model retraining is not implemented.
- The project is a local engineering demonstration, not a production-validated industrial service.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
