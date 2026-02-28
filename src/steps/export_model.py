"""
Step: export_model
Export model to TensorFlow SavedModel and ONNX formats.
"""

import os
import logging
import subprocess

import mlflow
import tensorflow as tf
from tensorflow import keras
from zenml import step

logger = logging.getLogger(__name__)


@step
def export_model(model: keras.Model) -> str:
    """Export the trained model in serving-ready formats.

    Saves the model as:
    1. TensorFlow SavedModel format
    2. ONNX format (via tf2onnx)

    Both formats are logged as MLflow artifacts.

    Args:
        model: Trained Keras model.

    Returns:
        Path to the export directory.
    """
    export_dir = "exports"
    os.makedirs(export_dir, exist_ok=True)

    # --- Keras native format ---
    keras_path = os.path.join(export_dir, "cifar10_cnn.keras")
    model.save(keras_path)
    logger.info(f"Keras model exported to {keras_path}")

    # --- TensorFlow SavedModel ---
    savedmodel_path = os.path.join(export_dir, "savedmodel")
    model.export(savedmodel_path)
    logger.info(f"TensorFlow SavedModel exported to {savedmodel_path}")

    # --- ONNX format ---
    onnx_path = os.path.join(export_dir, "cifar10_cnn.onnx")
    try:
        cmd = [
            "python", "-m", "tf2onnx.convert",
            "--saved-model", savedmodel_path,
            "--output", onnx_path,
            "--opset", "13",
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0:
            logger.info(f"ONNX model exported to {onnx_path}")
        else:
            logger.warning(f"ONNX export warning: {result.stderr}")
    except Exception as e:
        logger.warning(f"ONNX export failed (non-fatal): {e}")

    # --- Log to MLflow ---
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-training")

    with mlflow.start_run(run_name="model-export", nested=True):
        mlflow.log_param("export_formats", "keras,savedmodel,onnx")
        mlflow.log_param("export_dir", export_dir)

        # Log Keras file
        if os.path.exists(keras_path):
            mlflow.log_artifact(keras_path, artifact_path="exports")

        # Log SavedModel directory
        if os.path.exists(savedmodel_path):
            mlflow.log_artifacts(savedmodel_path, artifact_path="exports/savedmodel")

        # Log ONNX file
        if os.path.exists(onnx_path):
            mlflow.log_artifact(onnx_path, artifact_path="exports")

    logger.info(f"All model exports saved to {export_dir}/")
    return export_dir
