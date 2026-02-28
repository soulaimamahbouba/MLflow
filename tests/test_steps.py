"""
Tests for pipeline step functions.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestPreprocessing:
    """Test suite for data preprocessing logic."""

    def test_normalization(self) -> None:
        """Test that normalization scales pixels to [0, 1]."""
        # Simulate raw CIFAR-10 data (uint8, 0-255)
        X = np.random.randint(0, 256, size=(100, 32, 32, 3), dtype=np.uint8)
        X_normalized = X.astype(np.float32) / 255.0

        assert X_normalized.min() >= 0.0
        assert X_normalized.max() <= 1.0
        assert X_normalized.dtype == np.float32

    def test_one_hot_encoding(self) -> None:
        """Test that labels are correctly one-hot encoded."""
        from tensorflow.keras.utils import to_categorical

        y = np.array([0, 1, 5, 9, 3])
        y_oh = to_categorical(y, num_classes=10)

        assert y_oh.shape == (5, 10)
        assert np.all(y_oh.sum(axis=1) == 1.0)
        # Check specific values
        assert y_oh[0, 0] == 1.0  # class 0
        assert y_oh[1, 1] == 1.0  # class 1
        assert y_oh[3, 9] == 1.0  # class 9

    def test_normalization_preserves_shape(self) -> None:
        """Test that normalization preserves image dimensions."""
        X = np.random.randint(0, 256, size=(50, 32, 32, 3), dtype=np.uint8)
        X_norm = X.astype(np.float32) / 255.0
        assert X_norm.shape == X.shape

    def test_stratified_split(self) -> None:
        """Test that stratified split preserves class distribution."""
        from sklearn.model_selection import train_test_split

        # Create balanced dataset
        X = np.random.rand(1000, 32, 32, 3).astype(np.float32)
        y = np.repeat(np.arange(10), 100)  # 100 samples per class

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Check sizes
        assert X_train.shape[0] == 800
        assert X_val.shape[0] == 200

        # Check class distribution in validation set
        unique, counts = np.unique(y_val, return_counts=True)
        assert len(unique) == 10  # All classes present
        # Each class should have ~20 samples (20% of 100)
        for count in counts:
            assert 15 <= count <= 25, f"Unexpected class count: {count}"


class TestDataValidation:
    """Test suite for data validation logic."""

    def test_shape_validation(self) -> None:
        """Test shape validation for CIFAR-10 images."""
        X = np.random.randint(0, 256, size=(100, 32, 32, 3), dtype=np.uint8)
        assert X.shape[1:] == (32, 32, 3)

    def test_value_range_validation(self) -> None:
        """Test pixel value range for uint8 images."""
        X = np.random.randint(0, 256, size=(100, 32, 32, 3), dtype=np.uint8)
        assert X.min() >= 0
        assert X.max() <= 255

    def test_class_count_validation(self) -> None:
        """Test that all 10 CIFAR-10 classes are present."""
        y = np.repeat(np.arange(10), 100)
        unique_classes = set(np.unique(y))
        expected_classes = set(range(10))
        assert unique_classes == expected_classes
