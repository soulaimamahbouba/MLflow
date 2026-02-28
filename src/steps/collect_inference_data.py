"""
Step: collect_inference_data
Collect or simulate inference data for drift detection.
"""

import os
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from zenml import step

logger = logging.getLogger(__name__)


@step
def collect_inference_data() -> pd.DataFrame:
    """Collect inference data logs, or simulate drifted data if none exist.

    Checks for real inference logs in data/inference_logs/. If none found,
    simulates data drift by loading CIFAR-10 test set and applying
    random noise and brightness shifts to 30% of samples.

    Returns:
        DataFrame with flattened pixel features and prediction columns.
    """
    inference_log_dir = "data/inference_logs"
    os.makedirs(inference_log_dir, exist_ok=True)

    # Check for real inference logs
    log_files = [
        f for f in os.listdir(inference_log_dir)
        if f.endswith(".csv") or f.endswith(".parquet")
    ]

    if log_files:
        logger.info(f"Found {len(log_files)} inference log files. Loading...")
        dfs = []
        for log_file in log_files:
            path = os.path.join(inference_log_dir, log_file)
            if log_file.endswith(".csv"):
                dfs.append(pd.read_csv(path))
            else:
                dfs.append(pd.read_parquet(path))
        current_data = pd.concat(dfs, ignore_index=True)
        logger.info(f"Loaded {len(current_data)} inference records.")
        return current_data

    # --- No real logs: simulate drift ---
    logger.info("No inference logs found. Simulating drifted data...")
    from tensorflow.keras.datasets import cifar10

    (_, _), (X_test, y_test) = cifar10.load_data()

    # Normalize as the model expects
    X_test = X_test.astype(np.float32) / 255.0

    # Apply drift to 30% of samples
    num_samples = X_test.shape[0]
    drift_fraction = float(os.getenv("DRIFT_NOISE_FRACTION", "0.3"))
    num_drifted = int(num_samples * drift_fraction)
    drift_indices = np.random.choice(num_samples, num_drifted, replace=False)

    X_drifted = X_test.copy()

    # Add Gaussian noise
    noise_std = 0.15
    noise = np.random.normal(0, noise_std, X_drifted[drift_indices].shape).astype(np.float32)
    X_drifted[drift_indices] = np.clip(X_drifted[drift_indices] + noise, 0.0, 1.0)

    # Apply brightness shift
    brightness_shift = 0.2
    X_drifted[drift_indices] = np.clip(
        X_drifted[drift_indices] + brightness_shift, 0.0, 1.0
    )

    # Flatten images for tabular drift analysis
    X_flat = X_drifted.reshape(num_samples, -1)

    # Use a subset of pixels (first 100 features) for efficiency
    num_features = min(100, X_flat.shape[1])
    feature_cols = [f"pixel_{i}" for i in range(num_features)]
    df = pd.DataFrame(X_flat[:, :num_features], columns=feature_cols)

    # Add metadata columns
    y_flat = y_test.flatten()
    df["true_label"] = y_flat
    df["predicted_label"] = y_flat  # placeholder for predictions
    df["is_drifted"] = 0
    df.loc[drift_indices[drift_indices < num_samples], "is_drifted"] = 1
    df["timestamp"] = datetime.utcnow().isoformat()

    # Save simulated data
    simulated_path = os.path.join(
        inference_log_dir,
        f"simulated_inference_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    df.to_csv(simulated_path, index=False)
    logger.info(
        f"Simulated {num_drifted}/{num_samples} drifted samples. "
        f"Saved to {simulated_path}"
    )

    return df
