# CIFAR-10 CNN Classifier — Full MLOps Pipeline

A **production-ready** CNN image classifier on CIFAR-10 with a fully open-source MLOps workflow, fully containerized with Docker Compose.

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

## Prerequisites

- **Docker** (v20.10+) and **Docker Compose** (v2.0+)
- **Git**
- ~8 GB free disk space
- ~4 GB RAM minimum

---

## Quick Start

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd TheOpenMlops
```

### 2. Start all services

```bash
docker compose up -d --build
```

Wait ~2-3 minutes for all services (MinIO, PostgreSQL, MLflow, ZenML) to become healthy.

### 3. Setup infrastructure (first time only)

```bash
docker compose exec app bash scripts/setup_infrastructure.sh
```

This will:
- Wait for all services to be ready
- Configure DVC with MinIO remote
- Download CIFAR-10 dataset
- Push data to DVC
- Connect ZenML to server
- Register MLflow experiment tracker
- Create and activate the MLOps stack

### 4. Run the Training Pipeline

```bash
docker compose exec app bash scripts/run_training.sh
```

This executes the full ZenML training pipeline:
1. **ingest_data** — Pull data via DVC
2. **validate_data** — Quality checks + Evidently report
3. **split_data** — 80/20 stratified split
4. **preprocess** — Normalize to [0,1], one-hot encode
5. **train_model** — Train CNN (20 epochs) with MLflow tracking
6. **evaluate_model** — Accuracy, F1, confusion matrix
7. **register_model** — MLflow Model Registry + stage promotion
8. **export_model** — SavedModel + ONNX formats

### 5. Run the Monitoring Pipeline

```bash
docker compose exec app bash scripts/run_monitoring.sh
```

This executes the monitoring pipeline:
1. **collect_inference_data** — Load logs or simulate drifted data
2. **run_evidently_report** — DataDriftPreset + DataQualityPreset
3. **trigger_decision** — Check if retrain is needed
4. **store_monitoring_artifacts** — Save reports, auto-retrain if drift detected

---

## Dashboards

| Dashboard | URL | Credentials |
|-----------|-----|-------------|
| **MLflow UI** | [http://localhost:5000](http://localhost:5000) | None |
| **ZenML Dashboard** | [http://localhost:8080](http://localhost:8080) | default/no password |
| **MinIO Console** | [http://localhost:9001](http://localhost:9001) | minioadmin / minioadmin |

---

## Using the Makefile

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
TheOpenMlops/
├── docker-compose.yml          # Full service orchestration
├── docker/
│   ├── Dockerfile.app          # Pipeline runner container
│   ├── Dockerfile.mlflow       # MLflow tracking server
│   └── Dockerfile.zenml        # ZenML server
├── src/
│   ├── models/
│   │   └── cnn.py              # CNN architecture
│   ├── steps/
│   │   ├── ingest_data.py      # Data ingestion via DVC
│   │   ├── validate_data.py    # Data quality validation
│   │   ├── split_data.py       # Train/val splitting
│   │   ├── preprocess.py       # Normalization + encoding
│   │   ├── train_model.py      # CNN training + MLflow
│   │   ├── evaluate_model.py   # Metrics + confusion matrix
│   │   ├── register_model.py   # MLflow Model Registry
│   │   ├── export_model.py     # SavedModel + ONNX export
│   │   ├── collect_inference_data.py   # Inference log collection
│   │   ├── run_evidently_report.py     # Drift detection
│   │   ├── trigger_decision.py         # Retrain decision
│   │   └── store_monitoring_artifacts.py  # Report storage
│   └── pipelines/
│       ├── training_pipeline.py    # ZenML training pipeline
│       └── monitoring_pipeline.py  # ZenML monitoring pipeline
├── configs/
│   ├── model_config.yaml       # CNN hyperparameters
│   ├── training_config.yaml    # Training settings
│   └── monitoring_config.yaml  # Drift thresholds
├── scripts/
│   ├── entrypoint.sh           # Container entrypoint
│   ├── setup_infrastructure.sh # Infrastructure setup
│   ├── setup_dvc.sh            # DVC initialization
│   ├── run_training.sh         # Training runner
│   └── run_monitoring.sh       # Monitoring runner
├── tests/
│   ├── test_model.py           # CNN model tests
│   ├── test_steps.py           # Step function tests
│   └── test_pipeline.py        # Pipeline construction tests
├── data/                       # DVC-tracked data directory
├── evidently_reports/          # Drift detection reports
├── exports/                    # Exported models
├── .dvc/config                 # DVC remote configuration
├── .env                        # Environment variables
├── .gitignore
├── requirements.txt
├── Makefile
└── README.md
```

---

## How Drift Detection Works

The monitoring pipeline uses **Evidently AI** to detect data drift:

1. **Reference data**: The original CIFAR-10 test set (clean)
2. **Current data**: Inference logs or simulated drifted data
3. **Detection**: Evidently's `DataDriftPreset` uses the Kolmogorov-Smirnov test on pixel features
4. **Threshold**: If >50% of features show significant drift (p < 0.05), dataset drift is flagged

### Drift Simulation

When no real inference logs exist, the pipeline simulates drift by:
- Adding Gaussian noise (σ=0.15) to 30% of test samples
- Applying brightness shifts (+0.2) to the same samples
- This produces detectable drift in the pixel distributions

---

## How Retrain Trigger Works

The `trigger_decision` step checks two conditions:

1. **Data drift detected** → retrain
2. **Model accuracy below threshold** (default: 0.70, from MLflow Model Registry tags) → retrain

If either condition is true, `store_monitoring_artifacts` invokes the full `cifar10_training_pipeline` automatically.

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
```

Compiled with Adam optimizer, categorical cross-entropy loss.

---

## MLflow Tracking Details

The training pipeline logs the following to MLflow:

- **Parameters**: epochs, batch_size, learning_rate, optimizer, model architecture
- **Metrics**: per-epoch loss/accuracy (train + val), final metrics, test accuracy/precision/recall/F1
- **Artifacts**: training curves plot, confusion matrix, classification report, model weights
- **Model Registry**: model versioned as `cifar10-cnn`, auto-promoted to Staging if accuracy > 0.70

---

## Troubleshooting

### Services not starting
```bash
docker compose ps          # Check status
docker compose logs mlflow # Check specific service logs
```

### MLflow connection errors
```bash
# Verify MLflow is healthy
curl http://localhost:5000/health
# Restart if needed
docker compose restart mlflow
```

### DVC push/pull failures
```bash
# Check MinIO is reachable
curl http://localhost:9000/minio/health/ready
# Verify DVC config inside container
docker compose exec app dvc remote list
```

### Out of memory during training
Reduce batch size or epochs:
```bash
docker compose exec -e CNN_EPOCHS=5 -e CNN_BATCH_SIZE=32 app bash scripts/run_training.sh
```

### Clean restart
```bash
make clean    # Remove everything
make setup    # Start fresh
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CNN_EPOCHS` | 20 | Training epochs |
| `CNN_BATCH_SIZE` | 64 | Training batch size |
| `CNN_LEARNING_RATE` | 0.001 | Adam learning rate |
| `ACCURACY_THRESHOLD` | 0.70 | Min accuracy for staging |
| `DRIFT_THRESHOLD` | 0.5 | Feature drift fraction |
| `MLFLOW_TRACKING_URI` | http://mlflow:5000 | MLflow server URL |
| `ZENML_SERVER_URL` | http://zenml-server:8080 | ZenML server URL |

---

## License

This project is open-source. See LICENSE file for details.
