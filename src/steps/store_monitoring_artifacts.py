"""
Step: store_monitoring_artifacts
Save monitoring report and decision, trigger retrain if needed.
"""

import os
import json
import logging
from datetime import datetime

import mlflow
from zenml import step

logger = logging.getLogger(__name__)


@step
def store_monitoring_artifacts(
    report_path: str,
    should_retrain: bool,
) -> None:
    """Store monitoring artifacts and trigger retrain if decision says so.

    Saves the Evidently HTML report with a timestamp, creates a JSON
    decision log, logs everything to MLflow under the 'monitoring'
    experiment, and triggers the training pipeline if retraining is needed.

    Args:
        report_path: Path to the Evidently HTML report.
        should_retrain: Whether retraining should be triggered.
    """
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    os.makedirs("evidently_reports", exist_ok=True)

    # --- Decision log ---
    decision_log = {
        "timestamp": datetime.utcnow().isoformat(),
        "report_path": report_path,
        "should_retrain": should_retrain,
        "decision_reason": "drift_detected" if should_retrain else "no_drift",
    }

    decision_path = f"evidently_reports/decision_log_{timestamp}.json"
    with open(decision_path, "w") as f:
        json.dump(decision_log, f, indent=2)
    logger.info(f"Decision log saved to {decision_path}")

    # --- Log to MLflow ---
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-monitoring")

    with mlflow.start_run(run_name=f"monitoring-artifacts-{timestamp}", nested=True):
        mlflow.log_param("timestamp", timestamp)
        mlflow.log_param("should_retrain", should_retrain)
        mlflow.log_param("report_path", report_path)

        # Log the Evidently report
        if os.path.exists(report_path):
            mlflow.log_artifact(report_path, artifact_path="monitoring/reports")

        # Log the decision log
        mlflow.log_artifact(decision_path, artifact_path="monitoring/decisions")

        mlflow.log_metric("retrain_triggered", int(should_retrain))

    # --- Trigger retrain if needed ---
    if should_retrain:
        logger.warning("=" * 60)
        logger.warning("RETRAINING TRIGGERED due to data drift!")
        logger.warning("=" * 60)
        try:
            from src.pipelines.training_pipeline import cifar10_training_pipeline

            logger.info("Starting retraining pipeline...")
            cifar10_training_pipeline()
            logger.info("Retraining pipeline completed successfully!")
        except Exception as e:
            logger.warning(
                f"Automatic retraining via ZenML not available: {e}. "
                "Run `python run_direct.py train` manually to retrain."
            )
    else:
        logger.info("No retraining needed. All monitoring artifacts stored.")
