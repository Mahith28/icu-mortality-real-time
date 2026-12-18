# VITALIS — Real-Time ICU Mortality Prediction

An end-to-end research platform for estimating in-hospital mortality risk among intensive care unit (ICU) patients using a calibrated XGBoost–LSTM ensemble, distributed data processing, event-driven inference and a web-based monitoring dashboard.

## Overview

VITALIS combines structured clinical features with longitudinal vital-sign observations to update mortality risk estimates throughout an ICU stay. The project integrates offline model development, independent external validation, streaming inference, explainability and hospital workflow interfaces in a single codebase.

The prediction target is **in-hospital mortality**, not death within the next five minutes. Five minutes is the feature aggregation interval.

## Key features

- Five-minute clinical observation windows and adaptive temporal sequences.
- Subject-level data splitting and leakage audits.
- Complementary XGBoost and LSTM models with probability calibration and weighted fusion.
- Sensitivity-oriented threshold selection and bootstrap confidence intervals.
- External validation using the eICU Collaborative Research Database.
- Kafka-based streaming inference with patient state management, late-event handling and live risk updates.
- SHAP-based feature explanations.
- HDFS archival of risk scores and explanations using Spark.
- VITALIS dashboard with patient registration, ICU stay management, role-based authentication, doctor availability and handover workflows.
- Offline/online parity tests and streaming state regression tests.

## Datasets

| Dataset | Version | Purpose |
| --- | --- | --- |
| MIMIC-IV | 3.1 | Preprocessing, training, validation and internal testing |
| eICU Collaborative Research Database | 2.0 | Independent external validation |

Obtain authorized access through PhysioNet: [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) and [eICU-CRD](https://physionet.org/content/eicu-crd/2.0/). Raw clinical datasets are not included in this archive. Follow the applicable data-use agreements and do not commit patient records to a public repository.

### Data preprocessing

The preprocessing pipeline loads clinical tables, extracts vital signals, joins patient, admission and ICU stay information, aggregates observations into five-minute windows and prepares model inputs. The feature representation contains 137 features: 54 temporal and 83 static features. Temporal inputs include vital-sign summaries, missingness indicators and selected trends.

Vital signals include heart rate, systolic and diastolic blood pressure, mean arterial pressure, respiratory rate, temperature, oxygen saturation and Glasgow Coma Scale components.

## Model methodology

| Component | Configuration |
| --- | --- |
| XGBoost | 137 features; best iteration 243 |
| LSTM | Adaptive sequences of up to 120 windows; 54 temporal features plus missingness masks; 83 static features |
| LSTM architecture | Two recurrent layers, hidden size 128, dropout 0.30 |
| Calibration | Platt scaling on logit-transformed probabilities |
| Ensemble weights | XGBoost 0.48; LSTM 0.52 |
| Locked ensemble threshold | 0.108 |
| Target sensitivity | 0.85 on threshold selection |

The final probability is computed as:

```text
P(ensemble) = 0.48 × P(calibrated XGBoost) + 0.52 × P(calibrated LSTM)
```

The locked threshold is a research operating point, not a clinically approved alert threshold.

## Evaluation results

### Internal test — MIMIC-IV

The saved test reports cover 1,664,239 prediction rows across 14,489 ICU stays (18.62% positive window prevalence).

| Metric | XGBoost | LSTM | Ensemble |
| --- | ---: | ---: | ---: |
| ROC-AUC | 0.8044 | 0.8070 | **0.8164** |
| PR-AUC | 0.4999 | 0.4967 | **0.5168** |
| Sensitivity | 77.17% | 82.34% | **85.75%** |
| Specificity | 68.16% | 62.19% | 59.37% |
| Precision | 35.67% | 33.25% | 32.56% |
| Accuracy | 69.84% | 65.94% | 64.28% |
| F1-score | 0.4879 | 0.4737 | 0.4720 |
| Threshold | 0.440 | 0.390 | 0.108 |

The ensemble achieved the highest internal ROC-AUC, PR-AUC and sensitivity, at the expense of specificity and accuracy. Its Brier score was 0.1188, negative predictive value was 94.80%, and alert rate was 49.03%. The stay-level bootstrap (2,000 replicates) produced a 95% ROC-AUC confidence interval of 0.8038–0.8289.

### External validation — eICU

The saved window-level discrimination report covers 144,614,025 prediction windows, with a positive prevalence of 13.30%.

| Model | ROC-AUC | Average precision |
| --- | ---: | ---: |
| XGBoost | 0.7510 | 0.3542 |
| LSTM | 0.7000 | 0.2611 |
| Ensemble | 0.7389 | 0.3405 |

At the locked ensemble threshold, external sensitivity was 95.08%, specificity 22.08%, and predicted-positive rate 80.20%. XGBoost outperformed the ensemble in external discrimination. These findings indicate a generalization and calibration gap that requires further investigation before clinical deployment.

Results are transcribed from the saved reports, not newly reproduced benchmarks. See `xgb_clean/results/`, `lstm_clean/results/`, `ensemble/results/` and `external_validation/results/`.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Programming and web languages | Python, TypeScript, HTML, CSS |
| Machine learning | XGBoost, PyTorch, scikit-learn, SHAP |
| Data processing | Apache Spark / PySpark, NumPy, PyArrow, Parquet |
| Streaming and storage | Apache Kafka, Hadoop HDFS, SQLite state store |
| Backend | FastAPI, Uvicorn, SQLAlchemy, Pydantic, PostgreSQL |
| Frontend | React, Vite, React Router, Recharts, Lucide React |
| Compute | CPU or CUDA-enabled GPU for supported model operations |

## Repository structure

```text
icu-mortality-real-time-main/
├── Preprocessing/       # MIMIC-IV extraction and feature preparation
├── xgb_clean/           # XGBoost training, audits, evaluation and SHAP
├── lstm_clean/          # Adaptive sequences, LSTM training and evaluation
├── ensemble/           # Alignment, calibration, fusion and test evaluation
├── external_validation/ # eICU harmonization, frozen inference and metrics
├── real_time/           # Streaming inference, state, SHAP and parity tests
│   └── artifacts/       # Feature names, calibration and normalization data
├── VITALIS/
│   ├── backend/         # FastAPI services and database integration
│   ├── frontend/        # React and TypeScript application
│   ├── .env.example
│   └── docker-compose.yml
└── README.md
```

## Installation and configuration

### Prerequisites

- Python and a virtual environment
- Node.js and npm compatible with the frontend package versions
- Java, Apache Spark, Hadoop HDFS and Apache Kafka
- PostgreSQL
- Authorized clinical datasets for training or external validation
- Optional CUDA-compatible GPU

Extract the repository archive and open its root directory. Create a Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r VITALIS/backend/requirements.txt
pip install pyspark numpy pandas pyarrow scikit-learn xgboost torch shap kafka-python
```

The additional package command is a starting point, not a complete pinned ML environment. Match Spark, Java, Kafka connector and PyTorch versions to your installation.

### Configure local paths

Several scripts contain machine-specific absolute paths and assume a parent project directory with a `Model/` subdirectory. Update these paths to match your extracted layout, including `real_time/config.py`, preprocessing/training scripts and the streaming producer. Configure HDFS paths and the Spark Kafka connector accordingly. Set `EICU_DIR` to the authorized eICU dataset directory for external validation.

### Configure VITALIS

Create `VITALIS/.env` with your local settings (the included example is empty):

```dotenv
DATABASE_URL=postgresql+psycopg2://USER:PASSWORD@localhost:5432/vitalis
SECRET_KEY=REPLACE_WITH_A_SECURE_RANDOM_SECRET
KAFKA_BOOTSTRAP_SERVERS=localhost:9092
RISK_TOPIC=risk_scores
EXPLANATION_TOPIC=risk_explanations
REALTIME_STATIC_TOPIC=icu_static
REALTIME_LIFECYCLE_TOPIC=icu_lifecycle
```

Create the PostgreSQL database and restore the missing `backend/app/models/` package before initializing the database. Do not commit `.env` or real credentials.

From `VITALIS/`, after restoring the required files:

```bash
python -m backend.app.db.init_db
python -m uvicorn backend.app.main:app --reload --port 8000
```

In another terminal, from the repository root:

```bash
cd VITALIS/frontend
npm ci
npm run dev
```

Open the URL printed by Vite. The frontend defaults to `http://localhost:8000` for its API; set `VITE_API_URL` if using a different backend address. FastAPI documentation is normally available at `http://localhost:8000/docs`.

## Running the ML pipeline

After configuring data and artifact paths, run the numbered scripts in their intended stage order:

1. `Preprocessing/01_load_mimic_tables.py` through `05_Data_preparation.py`.
2. `xgb_clean/00_clean_feature_generation.py` through `05_Test_evaluation.py`.
3. `lstm_clean/01_sequence_data_adaptive.py`, leakage audits, training, threshold optimization and test evaluation.
4. `ensemble/01_prediction_geration.py` through `08_ensemble_test_evaluation.py` (exclude backup and diagnostic variants from the normal workflow).
5. Run the external validation stages in `external_validation/` according to their data dependencies, from cohort construction through harmonization, window processing, frozen inference and evaluation.

Saved XGBoost and LSTM checkpoints are included. Some generated intermediate datasets and fitted preprocessing data are not included and may need to be regenerated.

## Real-time inference

Start Kafka, HDFS and the configured database services before running streaming components. The principal topics are `icu_static`, `icu_observations`, `icu_lifecycle`, `risk_scores` and `risk_explanations`.

After resolving the archive prerequisites, use separate terminals for:

```bash
python real_time/09_kafka_realtime.py
python real_time/12_realtime_observation_producer.py
```

The observation producer generates simulated vital signs for active stays and supports realtime and simulation time modes. It is not a direct medical-device integration.

For archival, configure the Spark Kafka package and run `real_time/11_kafka_to_hdfs.py` using Spark. The stream processor maintains per-stay state, handles observation ordering and window finalization, and publishes risk and explanation events. The backend consumes these events for dashboard use.

## Testing and verification

The repository contains preprocessing and inference parity checks, patient-state tests, change-detection tests, orchestrator tests, lifecycle and discharge tests, live-update policy tests and state-store tests. Run these in a configured environment with the required artifacts and services. Use `npm run lint` and `npm run build` in `VITALIS/frontend/` for frontend checks.

## Scalability, efficiency and cost considerations

- Spark and HDFS support distributed processing and archival; Kafka separates producers, inference and consumers.
- Adaptive sequences and incremental patient state support repeated risk estimation without rebuilding the full patient history for each event.
- The external report demonstrates evaluation over more than 144 million windows; it does not establish live production throughput.
- CPU support and open-source components reduce dependence on specialized proprietary platforms, but infrastructure, storage and operational costs still apply.
- End-to-end latency, concurrent patient capacity, resource utilization and cost savings require dedicated benchmarks. No measured cost reduction or production SLA is claimed here.
