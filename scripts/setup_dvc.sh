#!/usr/bin/env bash
# ============================================================
# setup_dvc.sh — Initialize DVC, download data, push to remote
# ============================================================
set -e

echo "============================================"
echo "  DVC Setup — CIFAR-10 Data Pipeline"
echo "============================================"

cd /app

# Initialize DVC
echo "📦 Initializing DVC..."
dvc init --no-scm 2>/dev/null || echo "DVC already initialized."

# Configure MinIO as S3-compatible remote
echo "🔗 Configuring DVC remote (MinIO)..."
dvc remote add -d minio s3://dvc-store --force
dvc remote modify minio endpointurl http://minio:9000
dvc remote modify minio access_key_id minioadmin
dvc remote modify minio secret_access_key minioadmin
dvc remote modify minio use_ssl false

echo "✅ DVC remote configured:"
dvc remote list

# Download CIFAR-10 dataset
echo ""
echo "📥 Downloading CIFAR-10 dataset..."
python3 -c "
import os
import numpy as np
from tensorflow.keras.datasets import cifar10

data_dir = 'data/raw'
os.makedirs(data_dir, exist_ok=True)

x_train_path = os.path.join(data_dir, 'X_train.npy')

if not os.path.exists(x_train_path):
    print('Downloading CIFAR-10...')
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()

    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(data_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(data_dir, 'y_test.npy'), y_test)

    print(f'✅ Saved:')
    print(f'   X_train: {X_train.shape} ({X_train.dtype})')
    print(f'   y_train: {y_train.shape} ({y_train.dtype})')
    print(f'   X_test:  {X_test.shape}  ({X_test.dtype})')
    print(f'   y_test:  {y_test.shape}  ({y_test.dtype})')
else:
    print('✅ CIFAR-10 data already exists in data/raw/')
"

# Track with DVC
echo ""
echo "📋 Adding data to DVC tracking..."
dvc add data/raw
echo "✅ data/raw tracked by DVC"

# Push to remote
echo ""
echo "📤 Pushing data to MinIO..."
dvc push
echo "✅ Data pushed to DVC remote (MinIO s3://dvc-store)"

echo ""
echo "============================================"
echo "  ✅ DVC Setup Complete!"
echo "============================================"
echo "  Data location:  data/raw/"
echo "  DVC file:       data/raw.dvc"
echo "  Remote:         s3://dvc-store (MinIO)"
echo ""
