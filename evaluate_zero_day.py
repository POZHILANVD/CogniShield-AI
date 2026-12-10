"""Evaluate anomaly detection when its calibration set contains benign flows only."""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix

from core.anomaly_baseline import load_benign_training_rows
from models.isolation_forest_ids import IsolationForestEngine


def evaluate_benign_only_detector(
    benign_training_rows: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Sequence[str],
    contamination: float = 0.08,
) -> dict[str, Any]:
    if benign_training_rows.ndim != 2 or len(benign_training_rows) < 10:
        raise ValueError("At least 10 benign training rows are required.")
    if X_test.ndim != 2 or y_test.ndim != 1 or len(X_test) != len(y_test) or not len(X_test):
        raise ValueError("Test features and labels must have matching rows.")
    if benign_training_rows.shape[1] != X_test.shape[1]:
        raise ValueError("Training and test feature counts do not match.")
    if not np.isfinite(benign_training_rows).all() or not np.isfinite(X_test).all():
        raise ValueError("Training and test features must be finite.")
    if not np.issubdtype(y_test.dtype, np.integer):
        raise ValueError("Test labels must be integer class indices.")
    if not class_names or "BENIGN" not in class_names:
        raise ValueError("The class list must contain BENIGN.")
    if not 0 < contamination <= 0.5:
        raise ValueError("Contamination must be greater than 0 and at most 0.5.")

    benign_index = class_names.index("BENIGN")
    if np.any(y_test < 0) or np.any(y_test >= len(class_names)):
        raise ValueError("Test labels fall outside the configured class list.")

    detector = IsolationForestEngine(contamination=contamination)
    calibration = detector.fit_baseline(benign_training_rows)
    results = detector.score_batch(X_test)
    y_true = (y_test != benign_index).astype(np.int8)
    y_pred = np.fromiter(
        (int(result["iforest_is_anomaly"]) for result in results),
        dtype=np.int8,
        count=len(results),
    )
    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )
    total = tn + fp + fn + tp
    benign_recall = tn / (tn + fp) if tn + fp else 0.0
    attack_recall = tp / (tp + fn) if tp + fn else 0.0

    per_attack_class = {}
    for class_index, name in enumerate(class_names):
        if class_index == benign_index:
            continue
        mask = y_test == class_index
        support = int(mask.sum())
        detected = int(y_pred[mask].sum())
        per_attack_class[name] = {
            "support": support,
            "detected_as_anomaly": detected,
            "recall": detected / support if support else None,
        }

    return {
        "evaluation": "benign-only anomaly calibration; test attacks excluded from detector fit",
        "detector": "IsolationForest",
        "contamination": contamination,
        "benign_training_rows": int(len(benign_training_rows)),
        "attack_rows_used_for_detector_training": 0,
        "test_rows": int(total),
        "calibration": calibration,
        "metrics": {
            "accuracy": (tn + tp) / total if total else 0.0,
            "balanced_accuracy": (benign_recall + attack_recall) / 2,
            "benign_recall": benign_recall,
            "false_positive_rate": fp / (tn + fp) if tn + fp else 0.0,
            "attack_recall": attack_recall,
            "confusion_matrix_labels": ["BENIGN", "ATTACK"],
            "confusion_matrix": [[tn, fp], [fn, tp]],
        },
        "per_attack_class": per_attack_class,
        "limitations": [
            "The detector is fit only on benign rows, but test rows come from a capped, row-stratified CICIDS2017 split.",
            "This is not a capture-day, host-held-out, or temporal zero-day validation.",
            "Attack classes may have appeared in supervised classifier training; they were excluded only from anomaly-detector calibration.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--contamination", type=float, default=0.08)
    args = parser.parse_args()

    if args.data_dir:
        os.environ["COGNISHIELD_DATA_DIR"] = str(args.data_dir)
    if args.result_dir:
        os.environ["COGNISHIELD_RESULT_DIR"] = str(args.result_dir)

    from core.config import DATA_DIR, RESULT_DIR, load_classes

    data_dir = Path(DATA_DIR)
    class_names = load_classes()
    if "BENIGN" not in class_names:
        raise ValueError("The configured class list must contain BENIGN.")
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    if X_test.ndim != 2 or not len(X_test):
        raise ValueError("The held-out feature matrix is empty or invalid.")
    benign_rows = load_benign_training_rows(
        data_dir,
        benign_index=class_names.index("BENIGN"),
        feature_count=X_test.shape[1],
    )
    if benign_rows is None:
        raise FileNotFoundError(f"No client training shards found in {data_dir}.")

    report = evaluate_benign_only_detector(
        benign_rows,
        X_test,
        y_test,
        class_names,
        contamination=args.contamination,
    )
    report["training_data_directory"] = str(data_dir)
    report["result_model_artifact_used"] = False

    output_dir = Path(RESULT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "zero_day_evaluation.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))
    print(f"Report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
