"""
Step: evaluate_model
Evaluate the trained CNN model and log comprehensive metrics + artifacts.
"""

import os
import logging
import json
from typing import Dict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from tensorflow import keras
from zenml import step

logger = logging.getLogger(__name__)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


@step
def evaluate_model(
    model: keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Evaluate the model on the test set with full metric logging.

    Computes accuracy, precision, recall, F1 (macro), confusion matrix,
    and classification report. All metrics are logged to MLflow and
    plots are saved as artifacts.

    Args:
        model: Trained Keras CNN model.
        X_test: Preprocessed test images (float32, [0,1]).
        y_test: One-hot encoded test labels.

    Returns:
        Dictionary of evaluation metrics.
    """
    logger.info(f"Evaluating model on test set: {X_test.shape[0]} samples")

    # Predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Compute metrics
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # Test loss
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    metrics = {
        "test_accuracy": accuracy,
        "test_precision_macro": precision,
        "test_recall_macro": recall,
        "test_f1_macro": f1,
        "test_loss": float(test_loss),
        "test_accuracy_keras": float(test_acc),
    }

    logger.info(f"Evaluation metrics: {metrics}")

    # --- Log to MLflow ---
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-training")

    with mlflow.start_run(run_name="model-evaluation", nested=True):
        # Log all metrics
        for name, value in metrics.items():
            mlflow.log_metric(name, value)

        # --- Confusion Matrix plot ---
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CIFAR10_CLASSES,
            yticklabels=CIFAR10_CLASSES,
            ax=ax,
        )
        ax.set_title("Confusion Matrix — CIFAR-10 CNN")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        plt.tight_layout()

        import tempfile
        cm_path = os.path.join(tempfile.gettempdir(), "confusion_matrix.png")
        fig.savefig(cm_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(cm_path, artifact_path="evaluation")

        # --- Classification Report ---
        report_str = classification_report(
            y_true, y_pred, target_names=CIFAR10_CLASSES, output_dict=False
        )
        report_dict = classification_report(
            y_true, y_pred, target_names=CIFAR10_CLASSES, output_dict=True
        )

        report_txt_path = os.path.join(tempfile.gettempdir(), "classification_report.txt")
        with open(report_txt_path, "w") as f:
            f.write(report_str)
        mlflow.log_artifact(report_txt_path, artifact_path="evaluation")

        report_json_path = os.path.join(tempfile.gettempdir(), "classification_report.json")
        with open(report_json_path, "w") as f:
            json.dump(report_dict, f, indent=2, default=str)
        mlflow.log_artifact(report_json_path, artifact_path="evaluation")

        # Per-class metrics
        for class_name in CIFAR10_CLASSES:
            if class_name in report_dict:
                mlflow.log_metric(
                    f"f1_{class_name}", report_dict[class_name]["f1-score"]
                )

        logger.info(f"\n{report_str}")

    return metrics
