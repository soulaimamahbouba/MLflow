"""
Step: run_evidently_report
Generate Evidently drift detection report using DataDriftPreset.
"""

import os
import logging
from typing import Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import mlflow
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from zenml import step

logger = logging.getLogger(__name__)


@step
def run_evidently_report(
    current_data: pd.DataFrame,
) -> Tuple[str, bool]:
    """Run Evidently data drift detection report.

    Generates reference data from the original CIFAR-10 test set and
    compares it with current inference data using DataDriftPreset and
    DataQualityPreset.

    Args:
        current_data: DataFrame of current inference/production data.

    Returns:
        Tuple of (report_html_path, drift_detected).
    """
    logger.info("Generating reference data for Evidently report...")

    # Generate reference data from original CIFAR-10 test set
    from tensorflow.keras.datasets import cifar10

    (_, _), (X_test_ref, y_test_ref) = cifar10.load_data()
    X_test_ref = X_test_ref.astype(np.float32) / 255.0

    num_samples = X_test_ref.shape[0]
    X_flat_ref = X_test_ref.reshape(num_samples, -1)

    # Use same features as current_data
    feature_cols = [c for c in current_data.columns if c.startswith("pixel_")]
    num_features = len(feature_cols)

    reference_data = pd.DataFrame(
        X_flat_ref[:, :num_features], columns=feature_cols
    )
    reference_data["true_label"] = y_test_ref.flatten()

    # Prepare current data (only feature columns)
    current_features = current_data[feature_cols + ["true_label"]].copy()

    # Use a sample if datasets are large (for speed)
    max_samples = 5000
    if len(reference_data) > max_samples:
        reference_data = reference_data.sample(max_samples, random_state=42)
    if len(current_features) > max_samples:
        current_features = current_features.sample(max_samples, random_state=42)

    logger.info(
        f"Running Evidently report: ref={len(reference_data)}, "
        f"current={len(current_features)}, features={num_features}"
    )

    # Create Evidently Report
    report = Report(
        metrics=[
            DataDriftPreset(),
            DataSummaryPreset(),
        ]
    )
    snapshot = report.run(reference_data=reference_data, current_data=current_features)

    # Save HTML report
    os.makedirs("evidently_reports", exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_path = f"evidently_reports/drift_report_{timestamp}.html"
    snapshot.save_html(report_path)
    logger.info(f"Evidently report saved to {report_path}")

    # Parse drift detection results from Evidently 0.7.x Snapshot
    report_dict = snapshot.dict()
    drift_detected = False
    drift_share = 0.0
    drift_threshold = float(os.getenv("DRIFT_THRESHOLD", "0.5"))

    for metric_result in report_dict.get("metrics", []):
        metric_name = metric_result.get("metric_name", "")
        if "DriftedColumnsCount" in metric_name:
            value = metric_result.get("value", {})
            if isinstance(value, dict):
                drift_share = value.get("share", 0.0)
            drift_detected = drift_share > drift_threshold
            logger.info(
                f"Dataset drift detected: {drift_detected}, "
                f"drift_share: {drift_share:.4f}"
            )
            break

    # Fallback: count individual ValueDrift columns with p_value < 0.05
    if not drift_detected and drift_share == 0.0:
        drifted_features = 0
        total_features = 0
        for metric_result in report_dict.get("metrics", []):
            metric_name = metric_result.get("metric_name", "")
            if "ValueDrift" in metric_name:
                config = metric_result.get("config", {})
                col = config.get("column", "")
                if col.startswith("pixel_"):
                    total_features += 1
                    threshold = config.get("threshold", 0.05)
                    p_value = metric_result.get("value", 1.0)
                    if p_value < threshold:
                        drifted_features += 1

        if total_features > 0:
            drift_share = drifted_features / total_features
            drift_detected = drift_share > drift_threshold
            logger.info(
                f"Feature-level drift: {drifted_features}/{total_features} "
                f"features drifted ({drift_share:.2%})"
            )

    # Log to MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-monitoring")

    with mlflow.start_run(run_name="evidently-drift-report", nested=True):
        mlflow.log_param("reference_samples", len(reference_data))
        mlflow.log_param("current_samples", len(current_features))
        mlflow.log_param("num_features_analyzed", num_features)
        mlflow.log_metric("drift_share", drift_share)
        mlflow.log_metric("drift_detected", int(drift_detected))
        mlflow.log_artifact(report_path, artifact_path="monitoring")

    logger.info(f"Drift detection complete: drift_detected={drift_detected}")
    return report_path, drift_detected
