"""
Local runner script — runs both pipelines without Docker.
Sets up environment variables for local execution.
"""

import os
import sys
import logging

# ── Configure for local execution ─────────────────────────────
os.environ["MLFLOW_TRACKING_URI"] = "mlruns"
os.environ["ZENML_ANALYTICS_OPT_IN"] = "false"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ.setdefault("CNN_EPOCHS", "20")
os.environ.setdefault("CNN_BATCH_SIZE", "64")
os.environ.setdefault("CNN_LEARNING_RATE", "0.001")
os.environ.setdefault("ACCURACY_THRESHOLD", "0.70")
os.environ.setdefault("DRIFT_THRESHOLD", "0.5")

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("local_runner")


def run_training() -> None:
    """Run the training pipeline locally."""
    logger.info("=" * 60)
    logger.info("  CIFAR-10 Training Pipeline (Local)")
    logger.info("=" * 60)
    from src.pipelines.training_pipeline import cifar10_training_pipeline
    cifar10_training_pipeline()
    logger.info("Training pipeline completed!")


def run_monitoring() -> None:
    """Run the monitoring pipeline locally."""
    logger.info("=" * 60)
    logger.info("  CIFAR-10 Monitoring Pipeline (Local)")
    logger.info("=" * 60)
    from src.pipelines.monitoring_pipeline import cifar10_monitoring_pipeline
    cifar10_monitoring_pipeline()
    logger.info("Monitoring pipeline completed!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CIFAR-10 MLOps Local Runner")
    parser.add_argument(
        "pipeline",
        choices=["train", "monitor", "both"],
        help="Which pipeline to run",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()

    os.environ["CNN_EPOCHS"] = str(args.epochs)
    os.environ["CNN_BATCH_SIZE"] = str(args.batch_size)
    os.environ["CNN_LEARNING_RATE"] = str(args.lr)

    if args.pipeline in ("train", "both"):
        run_training()
    if args.pipeline in ("monitor", "both"):
        run_monitoring()
