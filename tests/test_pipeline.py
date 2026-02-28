"""
Tests for ZenML pipeline construction.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestPipelineConstruction:
    """Test that ZenML pipelines can be imported and constructed."""

    def test_training_pipeline_importable(self) -> None:
        """Test that the training pipeline can be imported."""
        from src.pipelines.training_pipeline import cifar10_training_pipeline
        assert cifar10_training_pipeline is not None
        assert callable(cifar10_training_pipeline)

    def test_monitoring_pipeline_importable(self) -> None:
        """Test that the monitoring pipeline can be imported."""
        from src.pipelines.monitoring_pipeline import cifar10_monitoring_pipeline
        assert cifar10_monitoring_pipeline is not None
        assert callable(cifar10_monitoring_pipeline)

    def test_all_training_steps_importable(self) -> None:
        """Test that all training step functions can be imported."""
        from src.steps.ingest_data import ingest_data
        from src.steps.validate_data import validate_data
        from src.steps.split_data import split_data
        from src.steps.preprocess import preprocess
        from src.steps.train_model import train_model
        from src.steps.evaluate_model import evaluate_model
        from src.steps.register_model import register_model
        from src.steps.export_model import export_model

        steps = [
            ingest_data, validate_data, split_data, preprocess,
            train_model, evaluate_model, register_model, export_model,
        ]
        for step_func in steps:
            assert step_func is not None
            assert callable(step_func)

    def test_all_monitoring_steps_importable(self) -> None:
        """Test that all monitoring step functions can be imported."""
        from src.steps.collect_inference_data import collect_inference_data
        from src.steps.run_evidently_report import run_evidently_report
        from src.steps.trigger_decision import trigger_decision
        from src.steps.store_monitoring_artifacts import store_monitoring_artifacts

        steps = [
            collect_inference_data, run_evidently_report,
            trigger_decision, store_monitoring_artifacts,
        ]
        for step_func in steps:
            assert step_func is not None
            assert callable(step_func)

    def test_cnn_model_importable(self) -> None:
        """Test that the CNN model builder can be imported."""
        from src.models.cnn import build_cnn_model
        assert build_cnn_model is not None
        assert callable(build_cnn_model)
