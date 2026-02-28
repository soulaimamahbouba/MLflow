"""
Step: split_data
Perform stratified train/validation split from training data.
"""

import logging
from typing import Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from zenml import step

logger = logging.getLogger(__name__)


@step
def split_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split training data into train and validation sets (80/20 stratified).

    Args:
        X_train: Full training images.
        y_train: Full training labels.

    Returns:
        Tuple of (X_train_split, y_train_split, X_val, y_val).
    """
    logger.info(f"Splitting data: input shape X={X_train.shape}, y={y_train.shape}")

    y_flat = y_train.flatten()

    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train,
        y_flat,
        test_size=0.2,
        random_state=42,
        stratify=y_flat,
    )

    logger.info(
        f"Split complete: X_train={X_train_split.shape}, X_val={X_val.shape}, "
        f"y_train={y_train_split.shape}, y_val={y_val.shape}"
    )

    return X_train_split, y_train_split, X_val, y_val
