# src/steps/__init__.py
"""ZenML pipeline steps for CIFAR-10 MLOps project."""

from src.steps.ingest_data import ingest_data
from src.steps.validate_data import validate_data
from src.steps.split_data import split_data
from src.steps.preprocess import preprocess
from src.steps.train_model import train_model
from src.steps.evaluate_model import evaluate_model
from src.steps.register_model import register_model
from src.steps.export_model import export_model
from src.steps.collect_inference_data import collect_inference_data
from src.steps.run_evidently_report import run_evidently_report
from src.steps.trigger_decision import trigger_decision
from src.steps.store_monitoring_artifacts import store_monitoring_artifacts

__all__ = [
    "ingest_data",
    "validate_data",
    "split_data",
    "preprocess",
    "train_model",
    "evaluate_model",
    "register_model",
    "export_model",
    "collect_inference_data",
    "run_evidently_report",
    "trigger_decision",
    "store_monitoring_artifacts",
]
