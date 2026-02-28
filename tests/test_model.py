"""
Tests for the CNN model architecture.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.cnn import build_cnn_model


class TestCNNModel:
    """Test suite for the CIFAR-10 CNN model."""

    def test_model_builds_successfully(self) -> None:
        """Test that the model can be built without errors."""
        model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
        assert model is not None
        assert model.name == "cifar10_cnn"

    def test_model_output_shape(self) -> None:
        """Test that model output shape matches number of classes."""
        model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
        # Create a batch of fake images
        fake_batch = np.random.rand(4, 32, 32, 3).astype(np.float32)
        predictions = model.predict(fake_batch, verbose=0)
        assert predictions.shape == (4, 10), (
            f"Expected shape (4, 10), got {predictions.shape}"
        )

    def test_model_output_is_probability(self) -> None:
        """Test that model output sums to 1 (softmax)."""
        model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
        fake_batch = np.random.rand(2, 32, 32, 3).astype(np.float32)
        predictions = model.predict(fake_batch, verbose=0)
        # Each row should sum to ~1.0
        row_sums = np.sum(predictions, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    def test_model_custom_params(self) -> None:
        """Test model with different input shapes and classes."""
        model = build_cnn_model(
            input_shape=(64, 64, 3), num_classes=5, learning_rate=0.01
        )
        fake_batch = np.random.rand(2, 64, 64, 3).astype(np.float32)
        predictions = model.predict(fake_batch, verbose=0)
        assert predictions.shape == (2, 5)

    def test_model_has_expected_layers(self) -> None:
        """Test that model contains the expected layer types."""
        model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
        layer_types = [type(layer).__name__ for layer in model.layers]
        assert "Conv2D" in layer_types, "Model should have Conv2D layers"
        assert "Dense" in layer_types, "Model should have Dense layers"
        assert "Dropout" in layer_types, "Model should have Dropout layers"
        assert "MaxPooling2D" in layer_types, "Model should have MaxPooling2D layers"
        assert "Flatten" in layer_types, "Model should have a Flatten layer"

    def test_model_param_count(self) -> None:
        """Test that model has a reasonable number of parameters."""
        model = build_cnn_model(input_shape=(32, 32, 3), num_classes=10)
        param_count = model.count_params()
        # Should have at least 100k params and less than 10M
        assert param_count > 100_000, f"Too few params: {param_count}"
        assert param_count < 10_000_000, f"Too many params: {param_count}"
