# src/pipelines/__init__.py
"""ZenML pipelines for CIFAR-10 MLOps project."""

from src.pipelines.training_pipeline import cifar10_training_pipeline
from src.pipelines.monitoring_pipeline import cifar10_monitoring_pipeline

__all__ = ["cifar10_training_pipeline", "cifar10_monitoring_pipeline"]
