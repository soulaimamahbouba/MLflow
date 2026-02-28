"""
CIFAR-10 Monitoring Pipeline

ZenML pipeline that orchestrates drift detection and retrain triggering:
  collect_inference_data -> run_evidently_report ->
  trigger_decision -> store_monitoring_artifacts
"""

import logging

from zenml import pipeline

from src.steps.collect_inference_data import collect_inference_data
from src.steps.run_evidently_report import run_evidently_report
from src.steps.trigger_decision import trigger_decision
from src.steps.store_monitoring_artifacts import store_monitoring_artifacts

logger = logging.getLogger(__name__)


@pipeline(name="cifar10_monitoring_pipeline", enable_cache=False)
def cifar10_monitoring_pipeline() -> None:
    """Monitoring pipeline for CIFAR-10 CNN classifier.

    Steps:
        1. collect_inference_data: Load inference logs or simulate drifted data
        2. run_evidently_report: Data drift detection with Evidently
        3. trigger_decision: Decide whether to retrain
        4. store_monitoring_artifacts: Save reports, trigger retrain if needed
    """
    # Step 1: Collect inference data
    current_data = collect_inference_data()

    # Step 2: Run Evidently drift detection report
    report_path, drift_detected = run_evidently_report(
        current_data=current_data,
    )

    # Step 3: Make retrain decision
    should_retrain = trigger_decision(
        drift_detected=drift_detected,
    )

    # Step 4: Store artifacts and trigger retrain if needed
    store_monitoring_artifacts(
        report_path=report_path,
        should_retrain=should_retrain,
    )


if __name__ == "__main__":
    cifar10_monitoring_pipeline()
