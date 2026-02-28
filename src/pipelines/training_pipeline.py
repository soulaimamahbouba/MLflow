"""
CIFAR-10 Training Pipeline

ZenML pipeline that orchestrates the full training workflow:
  ingest_data -> validate_data -> split_data -> preprocess ->
  train_model -> evaluate_model -> register_model -> export_model
"""

import logging

from zenml import pipeline

from src.steps.ingest_data import ingest_data
from src.steps.validate_data import validate_data
from src.steps.split_data import split_data
from src.steps.preprocess import preprocess
from src.steps.train_model import train_model
from src.steps.evaluate_model import evaluate_model
from src.steps.register_model import register_model
from src.steps.export_model import export_model

logger = logging.getLogger(__name__)


@pipeline(name="cifar10_training_pipeline", enable_cache=False)
def cifar10_training_pipeline() -> None:
    """End-to-end training pipeline for CIFAR-10 CNN classifier.

    Steps:
        1. ingest_data: Pull CIFAR-10 via DVC and load numpy arrays
        2. validate_data: Check data quality with Evidently
        3. split_data: 80/20 stratified train/val split
        4. preprocess: Normalize pixels, one-hot encode labels
        5. train_model: Build and train CNN with MLflow tracking
        6. evaluate_model: Compute metrics, confusion matrix
        7. register_model: Register in MLflow Model Registry
        8. export_model: Export to SavedModel and ONNX formats
    """
    # Step 1: Ingest data
    X_train, y_train, X_test, y_test = ingest_data()

    # Step 2: Validate data
    is_valid = validate_data(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    # Step 3: Split training data into train/val
    X_train_split, y_train_split, X_val, y_val = split_data(
        X_train=X_train,
        y_train=y_train,
    )

    # Step 4: Preprocess all splits
    X_train_proc, y_train_proc, X_val_proc, y_val_proc, X_test_proc, y_test_proc = preprocess(
        X_train=X_train_split,
        y_train=y_train_split,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    # Step 5: Train the CNN model
    model = train_model(
        X_train=X_train_proc,
        y_train=y_train_proc,
        X_val=X_val_proc,
        y_val=y_val_proc,
    )

    # Step 6: Evaluate on test set
    metrics = evaluate_model(
        model=model,
        X_test=X_test_proc,
        y_test=y_test_proc,
    )

    # Step 7: Register in MLflow Model Registry
    model_version = register_model(
        model=model,
        metrics=metrics,
    )

    # Step 8: Export to serving formats
    export_path = export_model(model=model)


if __name__ == "__main__":
    cifar10_training_pipeline()
