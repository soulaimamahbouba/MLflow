"""
Direct local runner — executes all pipeline steps sequentially
without ZenML orchestration. MLflow tracking is fully active.

Usage:
    python run_direct.py train --epochs 2
    python run_direct.py monitor
    python run_direct.py both --epochs 5
"""

import os
import sys
import logging
import argparse
import time

# ── Configure for local execution ─────────────────────────────
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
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
logger = logging.getLogger("direct_runner")


def run_training_steps():
    """Run all 8 training pipeline steps directly."""
    logger.info("=" * 60)
    logger.info("  CIFAR-10 Training Pipeline (Direct Execution)")
    logger.info("=" * 60)
    start = time.time()

    # Step 1: Ingest Data
    logger.info("[1/8] Ingesting CIFAR-10 data...")
    from src.steps.ingest_data import ingest_data
    # Call the underlying function, not the ZenML step wrapper
    fn = ingest_data.entrypoint if hasattr(ingest_data, 'entrypoint') else ingest_data
    X_train, y_train, X_test, y_test = fn()
    logger.info(f"  -> Train: {X_train.shape}, Test: {X_test.shape}")

    # Step 2: Validate Data
    logger.info("[2/8] Validating data...")
    from src.steps.validate_data import validate_data
    fn = validate_data.entrypoint if hasattr(validate_data, 'entrypoint') else validate_data
    is_valid = fn(X_train, y_train, X_test, y_test)
    logger.info(f"  -> Validation passed: {is_valid}")

    # Step 3: Split Data
    logger.info("[3/8] Splitting data...")
    from src.steps.split_data import split_data
    fn = split_data.entrypoint if hasattr(split_data, 'entrypoint') else split_data
    X_train_split, y_train_split, X_val, y_val = fn(X_train, y_train)
    logger.info(f"  -> Train: {X_train_split.shape}, Val: {X_val.shape}")

    # Step 4: Preprocess
    logger.info("[4/8] Preprocessing data...")
    from src.steps.preprocess import preprocess
    fn = preprocess.entrypoint if hasattr(preprocess, 'entrypoint') else preprocess
    X_train_proc, y_train_oh, X_val_proc, y_val_oh, X_test_proc, y_test_oh = fn(
        X_train_split, y_train_split, X_val, y_val, X_test, y_test
    )
    logger.info(f"  -> Preprocessed shapes: train={X_train_proc.shape}")

    # Step 5: Train Model
    logger.info("[5/8] Training CNN model...")
    from src.steps.train_model import train_model
    fn = train_model.entrypoint if hasattr(train_model, 'entrypoint') else train_model
    model = fn(X_train_proc, y_train_oh, X_val_proc, y_val_oh)
    logger.info("  -> Model trained.")

    # Step 6: Evaluate Model
    logger.info("[6/8] Evaluating model...")
    from src.steps.evaluate_model import evaluate_model
    fn = evaluate_model.entrypoint if hasattr(evaluate_model, 'entrypoint') else evaluate_model
    metrics = fn(model, X_test_proc, y_test_oh)
    accuracy = metrics.get("test_accuracy", 0.0)
    f1 = metrics.get("test_f1_macro", 0.0)
    logger.info(f"  -> Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

    # Step 7: Register Model
    logger.info("[7/8] Registering model...")
    from src.steps.register_model import register_model
    fn = register_model.entrypoint if hasattr(register_model, 'entrypoint') else register_model
    registered_version = fn(model, metrics)
    logger.info(f"  -> Registered version: {registered_version}")

    # Step 8: Export Model
    logger.info("[8/8] Exporting model...")
    from src.steps.export_model import export_model
    fn = export_model.entrypoint if hasattr(export_model, 'entrypoint') else export_model
    export_path = fn(model)
    logger.info(f"  -> Exported to: {export_path}")

    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info(f"  Training pipeline completed in {elapsed:.1f}s")
    logger.info(f"  Final accuracy: {accuracy:.4f} | F1: {f1:.4f}")
    logger.info("=" * 60)
    return metrics


def run_monitoring_steps():
    """Run all 4 monitoring pipeline steps directly."""
    logger.info("=" * 60)
    logger.info("  CIFAR-10 Monitoring Pipeline (Direct Execution)")
    logger.info("=" * 60)
    start = time.time()

    # Step 1: Collect inference data (simulated with drift)
    logger.info("[1/4] Collecting inference data (simulated)...")
    from src.steps.collect_inference_data import collect_inference_data
    fn = collect_inference_data.entrypoint if hasattr(collect_inference_data, 'entrypoint') else collect_inference_data
    current_data = fn()
    logger.info(f"  -> Collected {len(current_data)} samples, {current_data.shape[1]} columns")

    # Step 2: Run Evidently drift report
    logger.info("[2/4] Running Evidently drift report...")
    from src.steps.run_evidently_report import run_evidently_report
    fn = run_evidently_report.entrypoint if hasattr(run_evidently_report, 'entrypoint') else run_evidently_report
    report_path, drift_detected = fn(current_data)
    logger.info(f"  -> Report: {report_path}, Drift detected: {drift_detected}")

    # Step 3: Trigger decision
    logger.info("[3/4] Making retrain decision...")
    from src.steps.trigger_decision import trigger_decision
    fn = trigger_decision.entrypoint if hasattr(trigger_decision, 'entrypoint') else trigger_decision
    should_retrain = fn(drift_detected)
    logger.info(f"  -> Should retrain: {should_retrain}")

    # Step 4: Store monitoring artifacts
    logger.info("[4/4] Storing monitoring artifacts...")
    from src.steps.store_monitoring_artifacts import store_monitoring_artifacts
    fn = store_monitoring_artifacts.entrypoint if hasattr(store_monitoring_artifacts, 'entrypoint') else store_monitoring_artifacts
    fn(report_path, should_retrain)
    logger.info("  -> Artifacts stored in MLflow")

    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info(f"  Monitoring pipeline completed in {elapsed:.1f}s")
    logger.info(f"  Drift detected: {drift_detected} | Retrain: {should_retrain}")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIFAR-10 MLOps Direct Runner")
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
        run_training_steps()
    if args.pipeline in ("monitor", "both"):
        run_monitoring_steps()
