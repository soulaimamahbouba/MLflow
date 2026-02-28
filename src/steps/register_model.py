"""
Step: register_model
Register the trained model in MLflow Model Registry.
"""

import os
import logging
from typing import Dict
from datetime import datetime

import mlflow
import mlflow.tensorflow
from tensorflow import keras
from zenml import step

logger = logging.getLogger(__name__)


@step
def register_model(
    model: keras.Model,
    metrics: Dict[str, float],
) -> str:
    """Register the trained model in MLflow Model Registry.

    Registers the model as 'cifar10-cnn', tags it with version info
    and metrics, and transitions to 'Staging' if accuracy exceeds threshold.

    Args:
        model: Trained Keras model.
        metrics: Dictionary of evaluation metrics.

    Returns:
        Model version string from MLflow registry.
    """
    model_name = "cifar10-cnn"
    accuracy_threshold = float(os.getenv("ACCURACY_THRESHOLD", "0.70"))
    accuracy = metrics.get("test_accuracy", 0.0)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-training")

    with mlflow.start_run(run_name="model-registration", nested=True) as run:
        # Log the Keras model
        model_info = mlflow.tensorflow.log_model(
            model,
            artifact_path="model",
            registered_model_name=model_name,
        )

        # Get the model version
        client = mlflow.tracking.MlflowClient()
        model_versions = client.search_model_versions(f"name='{model_name}'")
        latest_version = max(
            model_versions, key=lambda v: int(v.version)
        )
        version_str = latest_version.version

        # Tag the model version
        client.set_model_version_tag(
            model_name, version_str, "accuracy", str(accuracy)
        )
        client.set_model_version_tag(
            model_name, version_str, "f1_macro", str(metrics.get("test_f1_macro", 0.0))
        )
        client.set_model_version_tag(
            model_name, version_str, "registered_at", datetime.utcnow().isoformat()
        )
        client.set_model_version_tag(
            model_name, version_str, "framework", "tensorflow"
        )

        # Update description
        client.update_model_version(
            name=model_name,
            version=version_str,
            description=(
                f"CIFAR-10 CNN v{version_str} — "
                f"accuracy={accuracy:.4f}, "
                f"f1={metrics.get('test_f1_macro', 0.0):.4f}"
            ),
        )

        # Transition to Staging if accuracy meets threshold
        if accuracy >= accuracy_threshold:
            client.transition_model_version_stage(
                name=model_name,
                version=version_str,
                stage="Staging",
                archive_existing_versions=True,
            )
            logger.info(
                f"Model v{version_str} promoted to Staging "
                f"(accuracy={accuracy:.4f} >= {accuracy_threshold})"
            )
        else:
            logger.warning(
                f"Model v{version_str} NOT promoted "
                f"(accuracy={accuracy:.4f} < {accuracy_threshold})"
            )

        # Log registration metadata
        mlflow.log_param("registered_model_name", model_name)
        mlflow.log_param("model_version", version_str)
        mlflow.log_param("promoted_to_staging", accuracy >= accuracy_threshold)
        mlflow.log_metric("registered_accuracy", accuracy)

    logger.info(f"Model registered: {model_name} v{version_str}")
    return version_str
