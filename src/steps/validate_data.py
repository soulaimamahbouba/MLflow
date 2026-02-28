"""
Step: validate_data
Validate CIFAR-10 data quality using checks and Evidently DataQualityPreset.
"""

import os
import logging
from typing import Tuple

import numpy as np
import pandas as pd
import mlflow
from evidently import Report
from evidently.presets import DataSummaryPreset
from zenml import step

logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


@step
def validate_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> bool:
    """Validate CIFAR-10 data for shape, range, and quality.

    Performs:
    - Shape validation (images are 32x32x3)
    - Pixel value range check (0-255 for uint8)
    - Class distribution check (all 10 classes present)
    - Evidently DataQualityPreset report on a sample

    Args:
        X_train: Training images array.
        y_train: Training labels array.
        X_test: Test images array.
        y_test: Test labels array.

    Returns:
        True if all validations pass.

    Raises:
        ValueError: If any validation check fails.
    """
    logger.info("Starting data validation...")

    # --- Shape validation ---
    assert X_train.shape[1:] == (32, 32, 3), (
        f"Train image shape mismatch: expected (32,32,3), got {X_train.shape[1:]}"
    )
    assert X_test.shape[1:] == (32, 32, 3), (
        f"Test image shape mismatch: expected (32,32,3), got {X_test.shape[1:]}"
    )
    assert X_train.shape[0] == y_train.shape[0], "Train X/y size mismatch"
    assert X_test.shape[0] == y_test.shape[0], "Test X/y size mismatch"
    logger.info(f"Shape validation passed: train={X_train.shape}, test={X_test.shape}")

    # --- Value range ---
    assert X_train.min() >= 0, f"Train has negative pixels: {X_train.min()}"
    assert X_train.max() <= 255, f"Train has pixels > 255: {X_train.max()}"
    assert X_test.min() >= 0, f"Test has negative pixels: {X_test.min()}"
    assert X_test.max() <= 255, f"Test has pixels > 255: {X_test.max()}"
    logger.info("Pixel value range validation passed (0-255).")

    # --- Class distribution ---
    y_train_flat = y_train.flatten()
    y_test_flat = y_test.flatten()
    train_classes = set(np.unique(y_train_flat))
    test_classes = set(np.unique(y_test_flat))
    expected_classes = set(range(10))

    assert train_classes == expected_classes, (
        f"Train missing classes: {expected_classes - train_classes}"
    )
    assert test_classes == expected_classes, (
        f"Test missing classes: {expected_classes - test_classes}"
    )
    logger.info("Class distribution validation passed (all 10 classes present).")

    # --- Evidently DataQuality Report on a sample ---
    sample_size = min(1000, X_train.shape[0])
    indices = np.random.choice(X_train.shape[0], sample_size, replace=False)
    X_sample = X_train[indices]
    y_sample = y_train_flat[indices]

    # Flatten images for tabular analysis
    X_flat = X_sample.reshape(sample_size, -1)
    # Take a subset of features for the report (first 50 pixels)
    feature_cols = [f"pixel_{i}" for i in range(min(50, X_flat.shape[1]))]
    df_sample = pd.DataFrame(X_flat[:, :50], columns=feature_cols)
    df_sample["label"] = y_sample

    report = Report(metrics=[DataSummaryPreset()])
    snapshot = report.run(reference_data=df_sample, current_data=df_sample)

    # Save report
    os.makedirs("evidently_reports", exist_ok=True)
    report_path = "evidently_reports/data_validation_report.html"
    snapshot.save_html(report_path)
    logger.info(f"Evidently DataQuality report saved to {report_path}")

    # Log to MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-training")
    with mlflow.start_run(run_name="data-validation", nested=True):
        mlflow.log_param("validation_sample_size", sample_size)
        mlflow.log_param("train_shape", str(X_train.shape))
        mlflow.log_param("test_shape", str(X_test.shape))
        mlflow.log_param("num_classes", 10)
        mlflow.log_metric("train_samples", X_train.shape[0])
        mlflow.log_metric("test_samples", X_test.shape[0])
        mlflow.log_artifact(report_path, artifact_path="validation")

    logger.info("Data validation completed successfully.")
    return True
