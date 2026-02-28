#!/usr/bin/env bash
# ============================================================
# run_monitoring.sh — Execute the CIFAR-10 monitoring pipeline
# ============================================================
set -e

echo "============================================"
echo "  CIFAR-10 Monitoring Pipeline"
echo "============================================"

cd /app
export PYTHONPATH="/app:${PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=2

# Verify services
echo "🔍 Checking services..."
curl -sf http://mlflow:5000/health > /dev/null && echo "  ✅ MLflow OK" || echo "  ⚠️  MLflow not reachable"

# Connect to ZenML
echo ""
echo "🔗 Configuring ZenML..."
zenml connect --url http://zenml-server:8080 --no-verify-ssl 2>/dev/null || \
    echo "  Using local ZenML stack"
zenml stack set mlops_stack 2>/dev/null || \
    zenml stack set default 2>/dev/null || true

# Run the monitoring pipeline
echo ""
echo "🔍 Starting monitoring pipeline..."
echo "  Drift threshold: ${DRIFT_THRESHOLD:-0.5}"
echo ""

python3 -c "
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')

from src.pipelines.monitoring_pipeline import cifar10_monitoring_pipeline

print('Starting CIFAR-10 Monitoring Pipeline...')
cifar10_monitoring_pipeline()
print('Monitoring pipeline completed successfully!')
"

echo ""
echo "============================================"
echo "  ✅ Monitoring Pipeline Complete!"
echo "============================================"
echo ""
echo "  View results:"
echo "    📊 MLflow UI:       http://localhost:5000"
echo "    📄 Reports:          evidently_reports/"
echo ""
