"""
Step: preprocess
Normalize images to [0,1] and one-hot encode labels.
"""

import os
import logging
from typing import Tuple

import numpy as np
import mlflow
from tensorflow.keras.utils import to_categorical
from zenml import step

logger = logging.getLogger(__name__)


@step
def preprocess(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess data: normalize pixels to [0,1] and one-hot encode labels.

    Args:
        X_train: Training images (uint8).
        y_train: Training labels (int).
        X_val: Validation images (uint8).
        y_val: Validation labels (int).
        X_test: Test images (uint8).
        y_test: Test labels (int).

    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test) preprocessed.
    """
    logger.info("Preprocessing: normalizing images to [0, 1] float32...")

    # Normalize pixel values
    X_train = X_train.astype(np.float32) / 255.0
    X_val = X_val.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    # One-hot encode labels
    num_classes = 10
    y_train_flat = y_train.flatten()
    y_val_flat = y_val.flatten()
    y_test_flat = y_test.flatten()

    y_train_oh = to_categorical(y_train_flat, num_classes).astype(np.float32)
    y_val_oh = to_categorical(y_val_flat, num_classes).astype(np.float32)
    y_test_oh = to_categorical(y_test_flat, num_classes).astype(np.float32)

    # Log preprocessing parameters to MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-training")
    with mlflow.start_run(run_name="preprocessing", nested=True):
        mlflow.log_param("normalization_method", "divide_by_255")
        mlflow.log_param("label_encoding", "one_hot")
        mlflow.log_param("num_classes", num_classes)
        mlflow.log_param("dtype", "float32")
        mlflow.log_metric("x_train_mean", float(np.mean(X_train)))
        mlflow.log_metric("x_train_std", float(np.std(X_train)))
        mlflow.log_metric("x_val_mean", float(np.mean(X_val)))
        mlflow.log_metric("x_test_mean", float(np.mean(X_test)))

    logger.info(
        f"Preprocessing complete: X_train range=[{X_train.min():.3f}, {X_train.max():.3f}], "
        f"y_train one-hot shape={y_train_oh.shape}"
    )

    return X_train, y_train_oh, X_val, y_val_oh, X_test, y_test_oh
