#!/usr/bin/env bash
# ============================================================
# run_training.sh — Execute the CIFAR-10 training pipeline
# ============================================================
set -e

echo "============================================"
echo "  CIFAR-10 Training Pipeline"
echo "============================================"

cd /app
export PYTHONPATH="/app:${PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=2

# Verify services are up
echo "🔍 Checking services..."
curl -sf http://mlflow:5000/health > /dev/null && echo "  ✅ MLflow OK" || echo "  ⚠️  MLflow not reachable"
curl -sf http://minio:9000/minio/health/ready > /dev/null && echo "  ✅ MinIO OK" || echo "  ⚠️  MinIO not reachable"

# Try to connect to ZenML and set stack
echo ""
echo "🔗 Configuring ZenML..."
zenml connect --url http://zenml-server:8080 --no-verify-ssl 2>/dev/null || \
    echo "  Using local ZenML stack"
zenml stack set mlops_stack 2>/dev/null || \
    zenml stack set default 2>/dev/null || true

# Ensure data is available
echo ""
echo "📥 Ensuring CIFAR-10 data is available..."
if [ ! -f "data/raw/X_train.npy" ]; then
    echo "  Data not found. Running DVC pull..."
    dvc pull 2>/dev/null || bash scripts/setup_dvc.sh
fi
echo "  ✅ Data ready"

# Run the training pipeline
echo ""
echo "🚀 Starting training pipeline..."
echo "  Epochs:        ${CNN_EPOCHS:-20}"
echo "  Batch size:    ${CNN_BATCH_SIZE:-64}"
echo "  Learning rate: ${CNN_LEARNING_RATE:-0.001}"
echo ""

python3 -c "
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')

from src.pipelines.training_pipeline import cifar10_training_pipeline

print('Starting CIFAR-10 Training Pipeline...')
cifar10_training_pipeline()
print('Training pipeline completed successfully!')
"

echo ""
echo "============================================"
echo "  ✅ Training Pipeline Complete!"
echo "============================================"
echo ""
echo "  View results:"
echo "    📊 MLflow UI:       http://localhost:5000"
echo "    🔀 ZenML Dashboard: http://localhost:8080"
echo ""
