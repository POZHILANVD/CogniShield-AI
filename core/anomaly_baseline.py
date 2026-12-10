"""Load benign-only training rows for unsupervised anomaly calibration."""

from pathlib import Path

import numpy as np


def load_benign_training_rows(
    data_dir: Path,
    benign_index: int,
    feature_count: int,
    max_samples: int = 10_000,
) -> np.ndarray | None:
    if benign_index < 0 or feature_count < 1 or max_samples < 10:
        raise ValueError("Invalid benign-baseline configuration.")

    client_dirs = sorted(path for path in data_dir.glob("client_*") if path.is_dir())
    if not client_dirs:
        return None

    benign_parts = []
    for client_dir in client_dirs:
        features_path = client_dir / "X_train.npy"
        labels_path = client_dir / "y_train.npy"
        if not features_path.is_file() or not labels_path.is_file():
            raise FileNotFoundError(
                f"Training shard is incomplete: {client_dir}"
            )

        features = np.load(features_path, mmap_mode="r")
        labels = np.load(labels_path, mmap_mode="r")
        if (
            features.ndim != 2
            or features.shape[1] != feature_count
            or labels.ndim != 1
            or len(features) != len(labels)
        ):
            raise ValueError(f"Training shard has an invalid shape: {client_dir}")

        benign = np.asarray(features[labels == benign_index], dtype=np.float32)
        if len(benign):
            benign_parts.append(benign)

    if not benign_parts:
        raise ValueError("Training shards contain no benign rows for calibration.")

    baseline = np.concatenate(benign_parts, axis=0)
    if not np.isfinite(baseline).all():
        raise ValueError("Benign training rows contain non-finite features.")
    if len(baseline) > max_samples:
        indices = np.random.default_rng(42).choice(
            len(baseline), size=max_samples, replace=False
        )
        baseline = baseline[indices]
    return baseline
