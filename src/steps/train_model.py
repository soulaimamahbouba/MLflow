"""
Step: train_model
Build and train the CNN model on CIFAR-10 with full MLflow tracking.
"""

import os
import logging
import json
from typing import Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow
import tensorflow as tf
from tensorflow import keras
from zenml import step

from src.models.cnn import build_cnn_model

logger = logging.getLogger(__name__)


@step
def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> keras.Model:
    """Train the CNN model on preprocessed CIFAR-10 data.

    Builds the CNN architecture, trains for the configured number of epochs,
    and logs all hyperparameters, per-epoch metrics, and training curves
    to MLflow.

    Args:
        X_train: Preprocessed training images (float32, [0,1]).
        y_train: One-hot encoded training labels.
        X_val: Preprocessed validation images.
        y_val: One-hot encoded validation labels.

    Returns:
        Trained Keras model.
    """
    # Hyperparameters from environment (or defaults)
    epochs = int(os.getenv("CNN_EPOCHS", "20"))
    batch_size = int(os.getenv("CNN_BATCH_SIZE", "64"))
    learning_rate = float(os.getenv("CNN_LEARNING_RATE", "0.001"))

    logger.info(
        f"Training CNN: epochs={epochs}, batch_size={batch_size}, lr={learning_rate}"
    )

    # Build model
    model = build_cnn_model(
        input_shape=(32, 32, 3),
        num_classes=10,
        learning_rate=learning_rate,
    )
    model.summary(print_fn=logger.info)

    # MLflow setup
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cifar10-training")

    # Enable autolog for Keras
    mlflow.tensorflow.autolog(log_models=False)

    with mlflow.start_run(run_name="cnn-training") as run:
        # Log all hyperparameters
        mlflow.log_param("model_name", "cifar10-cnn")
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("optimizer", "adam")
        mlflow.log_param("loss_function", "categorical_crossentropy")
        mlflow.log_param("input_shape", "(32, 32, 3)")
        mlflow.log_param("num_classes", 10)
        mlflow.log_param("total_params", model.count_params())
        mlflow.log_param("train_samples", X_train.shape[0])
        mlflow.log_param("val_samples", X_val.shape[0])

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        # Train
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        # Log per-epoch metrics manually (in addition to autolog)
        for epoch_idx in range(len(history.history["loss"])):
            mlflow.log_metric("train_loss", history.history["loss"][epoch_idx], step=epoch_idx)
            mlflow.log_metric("train_accuracy", history.history["accuracy"][epoch_idx], step=epoch_idx)
            mlflow.log_metric("val_loss", history.history["val_loss"][epoch_idx], step=epoch_idx)
            mlflow.log_metric("val_accuracy", history.history["val_accuracy"][epoch_idx], step=epoch_idx)

        # Log final metrics
        final_train_acc = history.history["accuracy"][-1]
        final_val_acc = history.history["val_accuracy"][-1]
        final_train_loss = history.history["loss"][-1]
        final_val_loss = history.history["val_loss"][-1]
        mlflow.log_metric("final_train_accuracy", final_train_acc)
        mlflow.log_metric("final_val_accuracy", final_val_acc)
        mlflow.log_metric("final_train_loss", final_train_loss)
        mlflow.log_metric("final_val_loss", final_val_loss)
        mlflow.log_metric("epochs_trained", len(history.history["loss"]))

        # --- Plot training curves ---
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss curve
        axes[0].plot(history.history["loss"], label="Train Loss")
        axes[0].plot(history.history["val_loss"], label="Val Loss")
        axes[0].set_title("Loss Over Epochs")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True)

        # Accuracy curve
        axes[1].plot(history.history["accuracy"], label="Train Accuracy")
        axes[1].plot(history.history["val_accuracy"], label="Val Accuracy")
        axes[1].set_title("Accuracy Over Epochs")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        import tempfile
        curves_path = os.path.join(tempfile.gettempdir(), "training_curves.png")
        fig.savefig(curves_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(curves_path, artifact_path="training_plots")

        # Save history as JSON
        history_path = os.path.join(tempfile.gettempdir(), "training_history.json")
        history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        with open(history_path, "w") as f:
            json.dump(history_dict, f, indent=2)
        mlflow.log_artifact(history_path, artifact_path="training_plots")

        logger.info(
            f"Training complete: train_acc={final_train_acc:.4f}, "
            f"val_acc={final_val_acc:.4f}, run_id={run.info.run_id}"
        )

    return model
