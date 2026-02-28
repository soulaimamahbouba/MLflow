"""
Step: trigger_decision
Decide whether to retrain based on drift detection and accuracy metrics.
"""

import os
import logging

import mlflow
from zenml import step

logger = logging.getLogger(__name__)


@step
def trigger_decision(
    drift_detected: bool,
) -> bool:
    """Decide whether to trigger model retraining.

    Decision logic:
    - If data drift detected -> trigger retrain
    - If latest model accuracy is below threshold -> trigger retrain

    Args:
        drift_detected: Whether Evidently detected data drift.

    Returns:
        True if retraining should be triggered.
    """
    accuracy_threshold = float(os.getenv("ACCURACY_THRESHOLD", "0.70"))
    should_retrain = False
    reasons = []

    # Check drift
    if drift_detected:
        should_retrain = True
        reasons.append("data_drift_detected")
        logger.warning("DRIFT DETECTED — recommending retraining.")

    # Check latest model accuracy from MLflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient()
    current_accuracy = None

    try:
        model_name = "cifar10-cnn"
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions:
            latest = max(versions, key=lambda v: int(v.version))
            acc_tag = latest.tags.get("accuracy", None)
            if acc_tag is not None:
                current_accuracy = float(acc_tag)
                logger.info(f"Latest model accuracy: {current_accuracy:.4f}")

                if current_accuracy < accuracy_threshold:
                    should_retrain = True
                    reasons.append(
                        f"accuracy_below_threshold "
                        f"({current_accuracy:.4f} < {accuracy_threshold})"
                    )
                    logger.warning(
                        f"Accuracy below threshold: "
                        f"{current_accuracy:.4f} < {accuracy_threshold}"
                    )
    except Exception as e:
        logger.warning(f"Could not check model accuracy: {e}")

    # Log decision to MLflow
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-monitoring")
    with mlflow.start_run(run_name="retrain-decision", nested=True):
        mlflow.log_param("drift_detected", drift_detected)
        mlflow.log_param("should_retrain", should_retrain)
        mlflow.log_param("reasons", ", ".join(reasons) if reasons else "none")
        mlflow.log_param("accuracy_threshold", accuracy_threshold)
        if current_accuracy is not None:
            mlflow.log_metric("current_accuracy", current_accuracy)
        mlflow.log_metric("retrain_triggered", int(should_retrain))

    logger.info(
        f"Retrain decision: should_retrain={should_retrain}, "
        f"reasons={reasons}"
    )
    return should_retrain
