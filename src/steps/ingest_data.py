"""
Step: ingest_data
Pull CIFAR-10 dataset via DVC and load into numpy arrays.
"""

import os
import subprocess
import logging
from typing import Tuple

import numpy as np
import mlflow
from zenml import step

logger = logging.getLogger(__name__)


@step
def ingest_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ingest CIFAR-10 data via DVC pull, falling back to direct download.

    Attempts to pull data from DVC remote (MinIO). If DVC pull fails or data
    doesn't exist, downloads CIFAR-10 via tensorflow.keras.datasets, saves
    to data/raw/, and pushes to DVC.

    Returns:
        Tuple of (X_train, y_train, X_test, y_test) numpy arrays.
    """
    data_dir = "data/raw"
    x_train_path = os.path.join(data_dir, "X_train.npy")
    y_train_path = os.path.join(data_dir, "y_train.npy")
    x_test_path = os.path.join(data_dir, "X_test.npy")
    y_test_path = os.path.join(data_dir, "y_test.npy")

    # Try DVC pull first
    data_exists = all(
        os.path.exists(p)
        for p in [x_train_path, y_train_path, x_test_path, y_test_path]
    )

    if not data_exists:
        logger.info("Data not found locally. Attempting DVC pull...")
        try:
            result = subprocess.run(
                ["dvc", "pull", "-f"],
                capture_output=True,
                text=True,
                timeout=300,
            )
            logger.info(f"DVC pull stdout: {result.stdout}")
            if result.returncode != 0:
                logger.warning(f"DVC pull failed: {result.stderr}")
                raise FileNotFoundError("DVC pull did not retrieve data.")
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.warning(f"DVC pull unavailable: {e}")

    # Check again after DVC pull attempt
    data_exists = all(
        os.path.exists(p)
        for p in [x_train_path, y_train_path, x_test_path, y_test_path]
    )

    if not data_exists:
        logger.info("Downloading CIFAR-10 from tensorflow.keras.datasets...")
        from tensorflow.keras.datasets import cifar10

        (X_train, y_train), (X_test, y_test) = cifar10.load_data()

        os.makedirs(data_dir, exist_ok=True)
        np.save(x_train_path, X_train)
        np.save(y_train_path, y_train)
        np.save(x_test_path, X_test)
        np.save(y_test_path, y_test)

        logger.info(f"Saved CIFAR-10 data to {data_dir}/")

        # Push to DVC remote
        try:
            subprocess.run(["dvc", "add", data_dir], capture_output=True, text=True)
            subprocess.run(["dvc", "push"], capture_output=True, text=True, timeout=120)
            logger.info("Data pushed to DVC remote.")
        except Exception as e:
            logger.warning(f"DVC push failed (non-fatal): {e}")
    else:
        logger.info("Loading CIFAR-10 data from local files...")

    # Load data
    X_train = np.load(x_train_path)
    y_train = np.load(y_train_path)
    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)

    # Log to MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-training")
    with mlflow.start_run(run_name="data-ingestion", nested=True):
        mlflow.log_param("dataset", "CIFAR-10")
        mlflow.log_param("train_samples", X_train.shape[0])
        mlflow.log_param("test_samples", X_test.shape[0])
        mlflow.log_param("image_shape", str(X_train.shape[1:]))
        mlflow.log_metric("train_size", X_train.shape[0])
        mlflow.log_metric("test_size", X_test.shape[0])

    logger.info(
        f"Data ingestion complete: X_train={X_train.shape}, "
        f"y_train={y_train.shape}, X_test={X_test.shape}, y_test={y_test.shape}"
    )

    return X_train, y_train, X_test, y_test
