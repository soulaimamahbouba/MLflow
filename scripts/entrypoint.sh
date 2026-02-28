#!/usr/bin/env bash
# ============================================================
# entrypoint.sh — Main container entrypoint
# ============================================================
# Initializes the environment and keeps the container alive.
set -e

echo "============================================"
echo "  CIFAR-10 MLOps — Container Starting"
echo "============================================"

# Set environment variables
export PYTHONPATH="/app:${PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=2

# Ensure directories exist
mkdir -p /app/data/raw /app/data/inference_logs
mkdir -p /app/evidently_reports /app/exports /app/logs

# Initialize git repo if not already done (needed for DVC)
if [ ! -d "/app/.git" ]; then
    cd /app
    git init
    git add -A 2>/dev/null || true
    git commit -m "init" 2>/dev/null || true
fi

# Initialize DVC if not already done
if [ ! -d "/app/.dvc" ]; then
    cd /app
    dvc init --no-scm 2>/dev/null || true
fi

# Configure DVC remote
dvc remote add -d minio s3://dvc-store --force 2>/dev/null || true
dvc remote modify minio endpointurl http://minio:9000 --force 2>/dev/null || true
dvc remote modify minio access_key_id minioadmin --force 2>/dev/null || true
dvc remote modify minio secret_access_key minioadmin --force 2>/dev/null || true
dvc remote modify minio use_ssl false --force 2>/dev/null || true

echo "✅ DVC configured with MinIO remote"
echo "✅ Container ready!"
echo ""

# Execute the CMD
exec "$@"
