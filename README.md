# CIFAR-10 CNN Classifier — Full MLOps Pipeline

A **production-ready** CNN image classifier on CIFAR-10 with a fully open-source MLOps workflow, fully containerized with Docker Compose.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Tech Stack](#tech-stack)
3. [Repository Contents](#repository-contents)
4. [Prerequisites](#prerequisites)
5. [Step-by-Step Commands](#step-by-step-commands)
   - [1. Start Infrastructure](#1-start-infrastructure)
   - [2. Pull Data (DVC)](#2-pull-data-dvc)
   - [3. Train the Model](#3-train-the-model)
   - [4. Monitor for Drift](#4-monitor-for-drift)
   - [5. Retrain on Drift](#5-retrain-on-drift)
6. [Local Execution (Without Docker)](#local-execution-without-docker)
7. [Dashboards](#dashboards)
8. [Makefile Commands](#makefile-commands)
9. [Project Structure](#project-structure)
10. [ZenML Pipeline Details](#zenml-pipeline-details)
11. [DVC Setup](#dvc-setup)
12. [How Drift Detection & Retrain Works](#how-drift-detection--retrain-works)
13. [CNN Architecture](#cnn-architecture)
14. [MLflow Tracking Details](#mlflow-tracking-details)
15. [Screenshots](#screenshots)
16. [Environment Variables](#environment-variables)
17. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    CIFAR-10 MLOps Architecture                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐ │
│  │  MinIO   │    │ Postgres │    │  MLflow  │    │  ZenML   │ │
│  │ (S3 obj  │    │ (MLflow  │    │ Tracking │    │  Server  │ │
│  │  store)  │    │ backend) │    │  Server  │    │          │ │
│  │ :9000/01 │    │  :5432   │    │  :5000   │    │  :8080   │ │
│  └────┬─────┘    └────┬─────┘    └────┬─────┘    └────┬─────┘ │
│       │               │               │               │        │
│       └───────────────┴───────┬───────┴───────────────┘        │
│                               │                                 │
│                        ┌──────┴──────┐                         │
│                        │  App (GPU)  │                         │
│                        │  Container  │                         │
│                        │             │                         │
│                        │ TensorFlow  │                         │
│                        │ ZenML SDK   │                         │
│                        │ DVC + S3    │                         │
│                        │ Evidently   │                         │
│                        │ MLflow SDK  │                         │
│                        └──────┬──────┘                         │
│                               │                                 │
│              ┌────────────────┼────────────────┐               │
│              │                │                │               │
│    ┌─────────┴────┐  ┌───────┴──────┐  ┌──────┴──────┐       │
│    │  Training    │  │  Monitoring  │  │  Retrain    │       │
│    │  Pipeline    │  │  Pipeline    │  │  (Auto)     │       │
│    │              │  │              │  │             │       │
│    │ ingest_data  │  │ collect_data │  │ Triggered   │       │
│    │ validate     │  │ evidently    │  │ on drift    │       │
│    │ split        │  │ drift report │  │ detection   │       │
│    │ preprocess   │  │ trigger_chk  │  │             │       │
│    │ train CNN    │  │ store logs   │  │             │       │
│    │ evaluate     │  │              │  │             │       │
│    │ register     │  │              │  │             │       │
│    │ export       │  │              │  │             │       │
│    └──────────────┘  └──────────────┘  └─────────────┘       │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| **TensorFlow/Keras** | CNN model training |
| **ZenML** | Pipeline orchestration |
| **MLflow** | Experiment tracking, model registry, artifact store |
| **DVC** | Data versioning (remote: MinIO/S3) |
| **Evidently** | Data drift detection & monitoring |
| **Docker Compose** | Containerized infrastructure |
| **MinIO** | S3-compatible object storage |
| **PostgreSQL** | MLflow backend database |

---

## Repository Contents

This repository contains everything required for the submission:

| Requirement | Location |
|-------------|----------|
| **Source code** | `src/` — models, steps, pipelines |
| **Dockerfiles** | `docker/Dockerfile.app`, `docker/Dockerfile.mlflow`, `docker/Dockerfile.zenml` |
| **docker-compose.yml** | Root directory — orchestrates MinIO, PostgreSQL, MLflow, ZenML, App |
| **ZenML pipeline code** | `src/pipelines/training_pipeline.py`, `src/pipelines/monitoring_pipeline.py` |
| **DVC setup** | `.dvc/config` (remote configured to MinIO), `data/raw.dvc` (data NOT in Git) |
| **Documentation** | This README |

---

## Prerequisites

- **Docker** (v20.10+) and **Docker Compose** (v2.0+)
- **Git**
- ~8 GB free disk space
- ~4 GB RAM minimum

---

## Step-by-Step Commands

### 1. Start Infrastructure

Clone the repository and spin up all services:

```bash
git clone https://github.com/soulaimamahbouba/MLflow.git
cd MLflow

# Start all containers (MinIO, PostgreSQL, MLflow, ZenML, App)
docker compose up -d --build
```

Wait ~2–3 minutes for all services to become healthy, then run the one-time setup:

```bash
docker compose exec app bash scripts/setup_infrastructure.sh
```

This will:
- Wait for all services to be ready
- Configure DVC with MinIO remote
- Download CIFAR-10 dataset and push to DVC
- Connect ZenML to the server
- Register MLflow experiment tracker
- Create and activate the MLOps stack

### 2. Pull Data (DVC)

Data is **not stored in Git**. DVC tracks it with a remote configured on MinIO (S3-compatible).

```bash
# Pull the CIFAR-10 dataset via DVC (inside the app container)
docker compose exec app dvc pull
```

This downloads `data/raw/` (X_train, y_train, X_test, y_test as `.npy` files) from the MinIO remote.

**DVC configuration** (`.dvc/config`):
- Remote name: `minio`
- Remote URL: `s3://dvc-store`
- Endpoint: `http://minio:9000`

### 3. Train the Model

```bash
# Run the full ZenML training pipeline
docker compose exec app bash scripts/run_training.sh
```

The training pipeline executes 8 steps in sequence:

| Step | What it does |
|------|-------------|
| 1. `ingest_data` | Pull data via DVC from MinIO |
| 2. `validate_data` | Shape, pixel range, class distribution checks + Evidently quality report |
| 3. `split_data` | 80/20 stratified train/validation split |
| 4. `preprocess` | Normalize to [0,1] float32, one-hot encode labels |
| 5. `train_model` | Train CNN (20 epochs) with full MLflow tracking |
| 6. `evaluate_model` | Compute accuracy, precision, recall, F1-macro, confusion matrix |
| 7. `register_model` | Register in MLflow Model Registry, promote to Staging if accuracy > 0.70 |
| 8. `export_model` | Export as Keras `.keras`, TensorFlow SavedModel, and ONNX |

After training, view results at **http://localhost:5000** (MLflow UI).

### 4. Monitor for Drift

```bash
# Run the ZenML monitoring pipeline
docker compose exec app bash scripts/run_monitoring.sh
```

The monitoring pipeline executes 4 steps:

| Step | What it does |
|------|-------------|
| 1. `collect_inference_data` | Load inference logs or simulate drifted data |
| 2. `run_evidently_report` | Generate DataDriftPreset + DataQualityPreset HTML report |
| 3. `trigger_decision` | Decide whether to retrain based on drift threshold |
| 4. `store_monitoring_artifacts` | Save the Evidently report to MLflow, trigger retrain if needed |

The Evidently HTML report is saved to `evidently_reports/`.

### 5. Retrain on Drift

Retraining is **automatic**: when the monitoring pipeline detects drift (>50% of features drifted), `store_monitoring_artifacts` automatically invokes the full training pipeline.

To force a manual retrain:

```bash
docker compose exec -e CNN_EPOCHS=10 app bash scripts/run_training.sh
```

Or use the Makefile:

```bash
make retrain
```

---

## Local Execution (Without Docker)

You can also run the pipelines locally without Docker:

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# .\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run training (direct execution, no ZenML server needed)
python run_direct.py train --epochs 2

# Run monitoring
python run_direct.py monitor

# Run both
python run_direct.py both --epochs 5

# Launch MLflow UI to view results
python -m mlflow ui --backend-store-uri mlruns --port 5000
```

---

## Dashboards

| Dashboard | URL | Credentials |
|-----------|-----|-------------|
| **MLflow UI** | [http://localhost:5000](http://localhost:5000) | None |
| **ZenML Dashboard** | [http://localhost:8080](http://localhost:8080) | default / no password |
| **MinIO Console** | [http://localhost:9001](http://localhost:9001) | minioadmin / minioadmin |

---

## Makefile Commands

```bash
make setup      # Start infra + configure everything
make train      # Run training pipeline
make monitor    # Run monitoring pipeline
make retrain    # Force retraining
make test       # Run unit tests
make status     # Check service health
make dashboard  # Print dashboard URLs
make logs       # Follow app container logs
make clean      # Stop all services + remove volumes
```

---

## Project Structure

```
MLflow/
├── docker-compose.yml              # Full service orchestration (5 services)
├── Makefile                        # Shortcut commands
├── requirements.txt                # Python dependencies
├── run_direct.py                   # Direct local runner (no ZenML server needed)
├── run_local.py                    # Local runner with ZenML pipelines
├── .env                            # Environment variables
├── .dvc/
│   └── config                      # DVC remote configuration (MinIO/S3)
├── data/
│   └── raw.dvc                     # DVC tracking file (data NOT in Git)
├── docker/
│   ├── Dockerfile.app              # Pipeline runner container (TensorFlow + ZenML + DVC)
│   ├── Dockerfile.mlflow           # MLflow tracking server
│   └── Dockerfile.zenml            # ZenML server
├── src/
│   ├── models/
│   │   └── cnn.py                  # CNN architecture (2.2M parameters)
│   ├── pipelines/
│   │   ├── training_pipeline.py    # ZenML training pipeline (8 steps)
│   │   └── monitoring_pipeline.py  # ZenML monitoring pipeline (4 steps)
│   └── steps/
│       ├── ingest_data.py          # Data ingestion via DVC
│       ├── validate_data.py        # Data quality validation (Evidently)
│       ├── split_data.py           # Stratified train/val split
│       ├── preprocess.py           # Normalization + one-hot encoding
│       ├── train_model.py          # CNN training with MLflow tracking
│       ├── evaluate_model.py       # Metrics, confusion matrix, classification report
│       ├── register_model.py       # MLflow Model Registry + stage promotion
│       ├── export_model.py         # Keras/SavedModel/ONNX export
│       ├── collect_inference_data.py   # Inference data collection + drift simulation
│       ├── run_evidently_report.py     # Evidently drift detection report
│       ├── trigger_decision.py         # Retrain decision logic
│       └── store_monitoring_artifacts.py  # Artifact storage + auto-retrain trigger
├── configs/
│   ├── model_config.yaml           # CNN hyperparameters
│   ├── training_config.yaml        # Training settings
│   └── monitoring_config.yaml      # Drift thresholds
├── scripts/
│   ├── entrypoint.sh               # Container entrypoint
│   ├── setup_infrastructure.sh     # One-time infra setup
│   ├── setup_dvc.sh                # DVC initialization
│   ├── run_training.sh             # Training runner script
│   └── run_monitoring.sh           # Monitoring runner script
├── tests/
│   ├── test_model.py               # CNN model unit tests
│   ├── test_steps.py               # Pipeline step tests
│   └── test_pipeline.py            # Pipeline construction tests
├── evidently_reports/              # Generated drift detection reports (HTML)
├── exports/                        # Exported models (Keras, SavedModel, ONNX)
└── Screenshots/                    # UI screenshots for documentation
```

---

## ZenML Pipeline Details

### Training Pipeline (`src/pipelines/training_pipeline.py`)

ZenML orchestrates the 8-step training pipeline as a DAG:

```
ingest_data → validate_data → split_data → preprocess → train_model → evaluate_model → register_model → export_model
```

Each step is decorated with `@step` and receives typed inputs/outputs, enabling automatic artifact tracking and caching.

### Monitoring Pipeline (`src/pipelines/monitoring_pipeline.py`)

```
collect_inference_data → run_evidently_report → trigger_decision → store_monitoring_artifacts
```

If drift is detected, `store_monitoring_artifacts` triggers the full training pipeline for automatic retraining.

---

## DVC Setup

Data is **versioned with DVC** and stored on MinIO (S3-compatible object storage). Data files are **never committed to Git**.

| Item | Details |
|------|---------|
| **DVC remote** | `s3://dvc-store` on MinIO |
| **Endpoint** | `http://minio:9000` (Docker) or `http://localhost:9000` (local) |
| **Tracked files** | `data/raw/X_train.npy`, `data/raw/y_train.npy`, `data/raw/X_test.npy`, `data/raw/y_test.npy` |
| **Config file** | `.dvc/config` |
| **Tracking file** | `data/raw.dvc` (committed to Git, points to MinIO) |

```bash
# Pull data from remote
docker compose exec app dvc pull

# Push data to remote (after generating new data)
docker compose exec app dvc push

# Check DVC remote status
docker compose exec app dvc remote list
```

---

## How Drift Detection & Retrain Works

### Drift Detection (Evidently AI)

1. **Reference data**: The original CIFAR-10 test set (clean)
2. **Current data**: Inference logs or simulated drifted data
3. **Detection**: Evidently's `DataDriftPreset` uses the Kolmogorov-Smirnov test on pixel features
4. **Threshold**: If >50% of features show significant drift (p < 0.05), dataset drift is flagged

### Drift Simulation

When no real inference logs exist, the pipeline simulates drift by:
- Adding Gaussian noise (σ=0.15) to 30% of test samples
- Applying brightness shifts (+0.2) to the same samples
- This produces detectable drift in the pixel distributions

### Automatic Retrain Trigger

The `trigger_decision` step checks two conditions:

1. **Data drift detected** → retrain
2. **Model accuracy below threshold** (default: 0.70) → retrain

If either condition is true, `store_monitoring_artifacts` automatically invokes the full training pipeline — no manual intervention needed.

---

## CNN Architecture

```
Input (32×32×3)
    → Conv2D(32, 3×3, ReLU, same) → BatchNorm
    → Conv2D(64, 3×3, ReLU, same) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    → Conv2D(128, 3×3, ReLU, same) → BatchNorm → MaxPool(2×2) → Dropout(0.25)
    → Flatten
    → Dense(256, ReLU) → BatchNorm → Dropout(0.5)
    → Dense(10, Softmax)

Total parameters: 2,195,146 (8.37 MB)
Optimizer: Adam | Loss: Categorical Cross-Entropy
```

---

## MLflow Tracking Details

The training pipeline logs the following to MLflow:

| Category | What is logged |
|----------|---------------|
| **Parameters** | epochs, batch_size, learning_rate, optimizer, model architecture, total_params, train/val samples |
| **Metrics** | Per-epoch loss/accuracy (train + val), final test accuracy, precision, recall, F1-macro |
| **Artifacts** | Training curves plot, confusion matrix image, classification report, model weights |
| **Model Registry** | Model versioned as `cifar10-cnn`, auto-promoted to Staging if accuracy > 0.70 |

---

## Screenshots

### 1. MLflow Experiments Overview

![MLflow Experiments](Screenshots/MLflow%20Experiments%20.png)

The MLflow UI home page showing the **cifar10-training** experiment. This is where all training and monitoring runs are tracked. The experiment was created automatically during the first training run and contains all logged runs with their parameters, metrics, and artifacts.

---

### 2. Data Ingestion Step

![Data Ingestion](Screenshots/data-ingestion.png)

The **ingest_data** step in action — downloading the CIFAR-10 dataset (50,000 training images + 10,000 test images, 32×32×3 RGB). Data is pulled via DVC from the MinIO remote. If data is not found locally, it falls back to downloading from the TensorFlow datasets API and pushes to DVC for future reuse.

---

### 3. Data Validation Step

![Data Validation](Screenshots/data-validation.png)

The **validate_data** step performing quality checks on the ingested data: shape validation (correct dimensions), pixel value range validation (0–255), and class distribution validation (all 10 CIFAR-10 classes present). An Evidently DataQuality report is also generated and saved to `evidently_reports/`.

---

### 4. Preprocessing Step

![Preprocessing](Screenshots/preprocessing.png)

The **preprocess** step normalizing images to [0, 1] float32 range and one-hot encoding labels from integer class indices to 10-dimensional vectors. This prepares the data for CNN training with proper input scaling.

---

### 5. CNN Training Run

![CNN Training](Screenshots/cnn-training.png)

The **train_model** step training the CNN on CIFAR-10 with full MLflow tracking. Shows the 2.2M parameter model architecture, epoch-by-epoch training progress with accuracy/loss metrics, and learning rate scheduling. All hyperparameters, per-epoch metrics, and training curves are logged to MLflow automatically.

---

### 6. CNN Training (Failed Run)

![CNN Training Failed](Screenshots/cnn-training-failed.png)

A failed training run captured for comparison. This demonstrates the pipeline's robustness — errors are logged and traceable. MLflow records the failure status, allowing easy debugging by comparing failed vs. successful runs.

---

### 7. Model Evaluation

![Model Evaluation](Screenshots/model-evaluation.png)

The **evaluate_model** step showing the per-class classification report (precision, recall, F1-score for all 10 CIFAR-10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). The confusion matrix and overall metrics (accuracy, macro-averaged F1) are logged as MLflow artifacts for comparison across runs.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CNN_EPOCHS` | 20 | Training epochs |
| `CNN_BATCH_SIZE` | 64 | Training batch size |
| `CNN_LEARNING_RATE` | 0.001 | Adam learning rate |
| `ACCURACY_THRESHOLD` | 0.70 | Min accuracy for Staging promotion |
| `DRIFT_THRESHOLD` | 0.5 | Feature drift fraction threshold |
| `MLFLOW_TRACKING_URI` | http://mlflow:5000 | MLflow server URL |
| `ZENML_SERVER_URL` | http://zenml-server:8080 | ZenML server URL |

---

## Troubleshooting

### Services not starting
```bash
docker compose ps          # Check status
docker compose logs mlflow # Check specific service logs
```

### MLflow connection errors
```bash
curl http://localhost:5000/health
docker compose restart mlflow
```

### DVC push/pull failures
```bash
curl http://localhost:9000/minio/health/ready
docker compose exec app dvc remote list
```

### Out of memory during training
```bash
docker compose exec -e CNN_EPOCHS=5 -e CNN_BATCH_SIZE=32 app bash scripts/run_training.sh
```

### Clean restart
```bash
make clean    # Remove everything
make setup    # Start fresh
```

---

## License

This project is open-source. See LICENSE file for details.
