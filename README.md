# ML Model Deployment and Monitoring

This project implements a machine learning application for predictive maintenance. It uses a Random Forest model to predict potential machine failures from machine operating data. The application provides a FastAPI service for generating predictions, stores prediction records in SQLite, and monitors incoming data for distribution changes using Population Stability Index (PSI).

## Features

- Machine failure prediction using Random Forest.
- Model training and evaluation.
- Reusable preprocessing and prediction pipeline.
- FastAPI prediction service with input validation.
- SQLite prediction logging and history.
- Model metadata and inference latency tracking.
- Model artifact and metadata validation before serving predictions.
- Operational monitoring metrics.
- Training feature baseline generation.
- PSI-based input drift detection.

## Tech Stack

- Python - Application development
- scikit-learn - Model training and prediction
- Pandas - Data processing
- NumPy - Numerical operations
- FastAPI - API development
- Pydantic - Request validation
- Uvicorn - API server
- SQLite - Prediction storage
- Joblib - Model persistence

## Architecture

The application separates model training, baseline generation, prediction serving and monitoring.

~~~mermaid
flowchart TD
    subgraph Training["Model Training"]
        A["UCI AI4I Dataset"] --> B["Validate and Preprocess Data"]
        B --> C["Train and Evaluate Random Forest"]
        C --> D["Save Model and Metrics"]
    end

    subgraph Baseline["Feature Baseline"]
        A --> E["Generate Baseline from Training Split"]
        E --> F["Save Baseline JSON"]
    end

    subgraph Serving["Prediction Serving"]
        G["Prediction Request"] --> H["FastAPI Input Validation"]
        H --> I["Load Cached Model Bundle"]
        I --> J["Generate Prediction and Probability"]
        J --> K["Store Prediction and Input Features in SQLite"]
        J --> L["Return Prediction Response"]
    end

    subgraph Monitoring["Monitoring"]
        K --> M["Operational Metrics and Prediction History"]
        K --> N["Compare Recent Inputs with Baseline"]
        F --> N
        N --> O["PSI Drift Results"]
    end

    D --> I
~~~

Model training and baseline generation are separate workflows. The API loads the model bundle on first access and reuses it for inference. Monitoring compares recent prediction inputs stored in SQLite with the saved training baseline.

## Dataset and Model

**Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset

The dataset contains 10,000 synthetic industrial machine records with operating conditions and machine failure labels.

The model uses six features:

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

**Target:** Machine failure.

The raw dataset is stored locally and excluded from version control.

The model uses a scikit-learn pipeline with OneHotEncoder preprocessing and a RandomForestClassifier.

Before serving predictions, the model registry validates the artifact structure, prediction interface, positive class and required metadata fields.

**Training configuration:**

- 300 estimators.
- `balanced_subsample` class weights.
- Minimum leaf size of 2.
- Random state of 42.
- Stratified 80/20 train-test split.

## Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 98.25% |
| Precision | 83.67% |
| Recall | 60.29% |
| F1-score | 70.09% |
| ROC-AUC | 96.61% |
| Average Precision | 76.28% |

**Confusion matrix**

| Actual | Predicted Normal | Predicted Failure |
|---|---:|---:|
| Normal | 1,924 | 8 |
| Failure | 27 | 41 |

The model missed 27 of the 68 actual failure cases in the test set. Accuracy alone does not reflect its ability to identify machine failures.

These results are based on synthetic data and do not represent validated industrial performance.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application and model health |
| GET | `/model/info` | Model metadata |
| POST | `/predict` | Generate a machine failure prediction |
| GET | `/predictions` | Retrieve prediction history |
| GET | `/monitoring/summary` | Retrieve operational metrics |
| GET | `/monitoring/drift` | Retrieve input drift results |

Interactive API documentation: `http://127.0.0.1:8000/docs`

## Monitoring

### Operational Metrics

The monitoring API reports:

- Total predictions.
- Predicted failures and normal records.
- Predicted failure rate.
- Average and P95 inference latency.
- Latest prediction timestamp.
- Model versions observed.

These metrics are calculated from recorded SQLite prediction data.

### Input Drift

The drift engine uses Population Stability Index (PSI) to compare recent prediction inputs with the training feature baseline.

| PSI | Interpretation |
|---|---|
| Below 0.10 | Low drift |
| 0.10 to below 0.25 | Moderate drift |
| 0.25 or above | High drift |

At least 30 prediction records are required for drift calculations. The default monitoring sample limit is 1,000 records.

Input drift does not establish that model performance has degraded.

Further implementation details are documented in [`docs/monitoring.md`](docs/monitoring.md).

## Project Structure

~~~text
.
|-- app/
|   |-- api/
|   |-- model/
|   |-- monitoring/
|   |-- schemas/
|   |-- storage/
|   `-- main.py
|-- data/
|-- docs/
|   `-- monitoring.md
|-- models/
|-- reports/
|-- tests/
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- pyproject.toml
|-- requirements.txt
|-- README.md
`-- LICENSE
~~~
## Setup and Usage

**Requirements:** Python 3.13 or later.

Create a virtual environment and install the dependencies:

~~~bash
python -m venv .venv
python -m pip install -r requirements.txt
~~~

### Train the Model

Place the UCI AI4I dataset at `data/raw/ai4i2020.csv`.

~~~bash
python -m app.model.train
~~~

The model is saved to `models/machine_failure_model.joblib`. Training metrics are saved to `reports/training_metrics.json`.

### Generate the Feature Baseline

~~~bash
python -m app.monitoring.baseline
~~~

The baseline is saved to `reports/feature_baseline.json`.

### Run the API

~~~bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

Open `http://127.0.0.1:8000/docs` to explore the API.

## Limitations

- The dataset contains synthetic predictive maintenance records.
- Failure recall is 60.29% on the current test split.
- Ground-truth outcomes are not collected for live predictions.
- Live model performance metrics cannot be calculated without labelled outcomes.
- Input drift does not confirm model performance degradation.
- Automatic model retraining is not implemented.
- The application is an engineering demonstration, not a production-validated industrial service.

## License

MIT License. See [LICENSE](LICENSE).
