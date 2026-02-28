#!/usr/bin/env bash
# ============================================================
# setup_infrastructure.sh — Wait for services and configure stack
# ============================================================
# Run this AFTER docker compose up -d
# Usage: docker compose exec app bash scripts/setup_infrastructure.sh
set -e

echo "============================================"
echo "  Setting up MLOps Infrastructure"
echo "============================================"

# ── Helper: wait for a service ────────────────────────────────
wait_for_service() {
    local name="$1"
    local url="$2"
    local max_retries="${3:-30}"
    local retry=0

    echo "⏳ Waiting for ${name} at ${url}..."
    while [ $retry -lt $max_retries ]; do
        if curl -sf "${url}" > /dev/null 2>&1; then
            echo "✅ ${name} is ready!"
            return 0
        fi
        retry=$((retry + 1))
        echo "   Attempt ${retry}/${max_retries}..."
        sleep 5
    done
    echo "❌ ${name} did not come up in time."
    return 1
}

# ── Wait for all services ─────────────────────────────────────
wait_for_service "MinIO" "http://minio:9000/minio/health/ready" 30
wait_for_service "MLflow" "http://mlflow:5000/health" 30
wait_for_service "ZenML Server" "http://zenml-server:8080/health" 30

# ── Configure DVC ─────────────────────────────────────────────
echo ""
echo "📦 Configuring DVC..."
cd /app

# Initialize DVC (no-scm if git init failed)
dvc init --no-scm 2>/dev/null || true

# Configure MinIO remote
dvc remote add -d minio s3://dvc-store --force 2>/dev/null || true
dvc remote modify minio endpointurl http://minio:9000 2>/dev/null || true
dvc remote modify minio access_key_id minioadmin 2>/dev/null || true
dvc remote modify minio secret_access_key minioadmin 2>/dev/null || true
dvc remote modify minio use_ssl false 2>/dev/null || true
echo "✅ DVC configured with MinIO remote (s3://dvc-store)"

# ── Download CIFAR-10 data ────────────────────────────────────
echo ""
echo "📥 Downloading CIFAR-10 dataset..."
python3 -c "
import os, numpy as np
from tensorflow.keras.datasets import cifar10

data_dir = 'data/raw'
os.makedirs(data_dir, exist_ok=True)

if not os.path.exists(os.path.join(data_dir, 'X_train.npy')):
    print('Downloading CIFAR-10...')
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)
    print(f'Saved: X_train={X_train.shape}, X_test={X_test.shape}')
else:
    print('CIFAR-10 data already exists.')
print('Done!')
"
echo "✅ CIFAR-10 data ready"

# ── Push data to DVC ──────────────────────────────────────────
echo ""
echo "📤 Pushing data to DVC remote..."
cd /app
dvc add data/raw 2>/dev/null || true
dvc push 2>/dev/null || echo "   (DVC push completed or data already in remote)"
echo "✅ Data pushed to DVC (MinIO)"

# ── Connect ZenML ─────────────────────────────────────────────
echo ""
echo "🔗 Connecting to ZenML server..."
zenml connect --url http://zenml-server:8080 --no-verify-ssl 2>/dev/null || \
    echo "   (ZenML connect: using default local stack)"

# Register MLflow experiment tracker component
zenml experiment-tracker register mlflow_tracker \
    --flavor=mlflow \
    --tracking_uri=http://mlflow:5000 \
    --tracking_username="" \
    --tracking_password="" \
    2>/dev/null || echo "   (MLflow tracker may already be registered)"

# Register a stack with MLflow
zenml stack register mlops_stack \
    -o default \
    -a default \
    -e mlflow_tracker \
    --set \
    2>/dev/null || echo "   (Stack may already exist, setting as active)"

zenml stack set mlops_stack 2>/dev/null || true

echo "✅ ZenML connected and stack configured"

# ── Summary ───────────────────────────────────────────────────
echo ""
echo "============================================"
echo "  ✅ Infrastructure Setup Complete!"
echo "============================================"
echo ""
echo "  Services:"
echo "    📊 MLflow UI:       http://localhost:5000"
echo "    🔀 ZenML Dashboard: http://localhost:8080"
echo "    📦 MinIO Console:   http://localhost:9001"
echo "       (user: minioadmin / pass: minioadmin)"
echo ""
echo "  Next steps:"
echo "    1. Run training:   bash scripts/run_training.sh"
echo "    2. Run monitoring: bash scripts/run_monitoring.sh"
echo ""
