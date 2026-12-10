"""Evaluate benign-only anomaly detection on entire held-out capture files."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from core.config import BASE_DIR, RAW_DATA_DIR, RESULT_DIR, load_feature_cols
from core.feature_schema import resolve_feature_positions
from preprocess import _column_names, _iter_chunks, canonicalize_labels


def _read_feature_chunks(
    path: Path,
    feature_cols: list[str],
    aliases: dict[str, Any],
    batch_size: int,
):
    columns = _column_names(path)
    if "Label" not in columns:
        raise ValueError(f"Capture has no Label column: {path.name}")
    feature_positions = resolve_feature_positions(
        columns,
        feature_cols,
        aliases,
        source_description=path.name,
    )
    label_position = columns.index("Label")

    reader = None
    if path.suffix.lower() == ".parquet":
        frames = _iter_chunks(path, columns, batch_size)
    else:
        reader = pd.read_csv(
            path,
            usecols=columns,
            chunksize=batch_size,
            low_memory=False,
        )
        frames = reader

    try:
        for frame in frames:
            labels = canonicalize_labels(frame.iloc[:, label_position])
            numeric = frame.iloc[:, feature_positions].apply(
                pd.to_numeric, errors="coerce"
            )
            values = numeric.to_numpy(dtype=np.float64)
            yield labels, values
    finally:
        if reader is not None:
            reader.close()


def _add_to_reservoir(
    reservoir: np.ndarray,
    priorities: np.ndarray,
    values: np.ndarray,
    capacity: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if not len(values):
        return reservoir, priorities
    combined_values = np.concatenate((reservoir, values), axis=0)
    combined_priorities = np.concatenate(
        (priorities, rng.random(len(values)))
    )
    if len(combined_values) > capacity:
        keep = np.argpartition(combined_priorities, capacity - 1)[:capacity]
        combined_values = combined_values[keep]
        combined_priorities = combined_priorities[keep]
    return combined_values, combined_priorities


def _collect_benign_capture_rows(
    path: Path,
    feature_cols: list[str],
    aliases: dict[str, Any],
    batch_size: int,
    max_rows: int,
    seed: int,
    require_benign_only: bool = False,
) -> tuple[np.ndarray, int, int]:
    rng = np.random.default_rng(seed)
    reservoir = np.empty((0, len(feature_cols)), dtype=np.float32)
    priorities = np.empty(0, dtype=np.float64)
    valid_benign_count = 0
    invalid_count = 0

    for labels, values in _read_feature_chunks(
        path, feature_cols, aliases, batch_size
    ):
        labeled_rows = labels.notna().to_numpy()
        benign_labels = labels.eq("BENIGN").fillna(False).to_numpy(dtype=bool)
        attack_rows = labeled_rows & ~benign_labels
        if require_benign_only and attack_rows.any():
            raise ValueError(
                f"Calibration capture must contain only BENIGN labels: {path.name}"
            )
        finite_rows = np.isfinite(values).all(axis=1)
        invalid_count += int((~finite_rows).sum())
        benign_rows = benign_labels & finite_rows
        benign_values = values[benign_rows].astype(np.float32)
        valid_benign_count += len(benign_values)
        reservoir, priorities = _add_to_reservoir(
            reservoir,
            priorities,
            benign_values,
            max_rows,
            rng,
        )

    if not len(reservoir):
        raise ValueError(f"No valid benign rows found in {path.name}.")
    return reservoir, valid_benign_count, invalid_count


def _collect_benign_training_rows(
    training_files: list[Path],
    feature_cols: list[str],
    aliases: dict[str, Any],
    batch_size: int,
    max_rows_per_capture: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, int], dict[str, int]]:
    sampled_by_capture: dict[str, np.ndarray] = {}
    valid_benign_by_capture: dict[str, int] = {}
    invalid_by_capture: dict[str, int] = {}

    for file_index, path in enumerate(training_files):
        rows, valid_count, invalid_count = _collect_benign_capture_rows(
            path,
            feature_cols,
            aliases,
            batch_size,
            max_rows_per_capture,
            seed + file_index,
        )
        sampled_by_capture[path.name] = rows
        valid_benign_by_capture[path.name] = valid_count
        invalid_by_capture[path.name] = invalid_count

    return (
        np.concatenate(list(sampled_by_capture.values()), axis=0),
        valid_benign_by_capture,
        invalid_by_capture,
    )


def _metrics_from_confusion(confusion: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = (int(value) for value in confusion.ravel())
    benign_recall = tn / (tn + fp) if tn + fp else 0.0
    attack_recall = tp / (tp + fn) if tp + fn else None
    return {
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "balanced_accuracy": (
            (benign_recall + attack_recall) / 2
            if attack_recall is not None
            else benign_recall
        ),
        "benign_recall": benign_recall,
        "false_positive_rate": fp / (tn + fp) if tn + fp else 0.0,
        "attack_recall": attack_recall,
        "confusion_matrix_labels": ["BENIGN", "ATTACK"],
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    confusion = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return _metrics_from_confusion(confusion)


def _aggregate_fold_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    confusion = np.sum(
        [report["metrics"]["confusion_matrix"] for report in reports],
        axis=0,
    )
    attack_class_recalls = [
        metrics["recall"]
        for report in reports
        for label, metrics in report["per_class"].items()
        if label != "BENIGN" and metrics["recall"] is not None
    ]
    metrics = _metrics_from_confusion(confusion)
    metrics["macro_attack_class_recall"] = (
        float(np.mean(attack_class_recalls)) if attack_class_recalls else None
    )
    return {
        "capture_folds": len(reports),
        "rows_evaluated": sum(report["rows_evaluated"] for report in reports),
        "rows_skipped_invalid_features": sum(
            report["rows_skipped_invalid_features"] for report in reports
        ),
        "attack_classes_with_support": len(attack_class_recalls),
        "metrics": metrics,
    }


def evaluate_capture_holdout(
    raw_dir: Path,
    feature_cols: list[str],
    aliases: dict[str, Any],
    batch_size: int = 25_000,
    max_benign_rows_per_capture: int = 5_000,
    contamination: float = 0.08,
    seed: int = 42,
    holdout_file: str | None = None,
    calibration_file: str | None = None,
    target_false_positive_rate: float | None = None,
) -> dict[str, Any]:
    if batch_size < 1 or max_benign_rows_per_capture < 10:
        raise ValueError("Batch size must be positive and benign sample cap at least 10.")
    if not 0 < contamination <= 0.5:
        raise ValueError("Contamination must be greater than 0 and at most 0.5.")
    if (calibration_file is None) != (target_false_positive_rate is None):
        raise ValueError(
            "Calibration capture and target false-positive rate must be provided together."
        )
    if target_false_positive_rate is not None and not 0 < target_false_positive_rate < 1:
        raise ValueError("Target false-positive rate must be between 0 and 1.")

    captures = sorted(
        path
        for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".csv", ".parquet"}
    )
    if len(captures) < 2:
        raise ValueError("At least two capture files are required for held-out evaluation.")
    if holdout_file is not None:
        selected = [path for path in captures if path.name == holdout_file]
        if not selected:
            raise FileNotFoundError(
                f"Holdout capture not found in {raw_dir}: {holdout_file}"
            )
        holdouts = selected
    else:
        holdouts = captures

    calibration_path = None
    if calibration_file is not None:
        selected_calibration = [
            path for path in captures if path.name == calibration_file
        ]
        if not selected_calibration:
            raise FileNotFoundError(
                f"Calibration capture not found in {raw_dir}: {calibration_file}"
            )
        calibration_path = selected_calibration[0]
        if holdout_file == calibration_file:
            raise ValueError("Calibration capture cannot also be the test holdout.")
        holdouts = [path for path in holdouts if path != calibration_path]
        if not holdouts:
            raise ValueError("No test captures remain after reserving calibration data.")

    reports = []
    for holdout_path in holdouts:
        started = time.monotonic()
        training_files = [
            path
            for path in captures
            if path != holdout_path and path != calibration_path
        ]
        benign_training_rows, benign_counts, training_invalid = (
            _collect_benign_training_rows(
                training_files,
                feature_cols,
                aliases,
                batch_size,
                max_benign_rows_per_capture,
                seed,
            )
        )
        scaler = StandardScaler().fit(benign_training_rows)
        X_baseline = scaler.transform(benign_training_rows).astype(np.float32)
        detector = IsolationForest(
            n_estimators=120,
            contamination=(
                contamination
                if target_false_positive_rate is None
                else "auto"
            ),
            max_samples="auto",
            random_state=seed,
            n_jobs=1,
        ).fit(X_baseline)
        threshold = None
        calibration_report = None
        if calibration_path is not None:
            calibration_rows, calibration_valid_count, calibration_invalid_count = (
                _collect_benign_capture_rows(
                    calibration_path,
                    feature_cols,
                    aliases,
                    batch_size,
                    max_benign_rows_per_capture,
                    seed + len(training_files),
                    require_benign_only=True,
                )
            )
            calibration_scaled = scaler.transform(calibration_rows).astype(np.float32)
            calibration_scores = detector.decision_function(calibration_scaled)
            threshold = float(
                np.quantile(calibration_scores, target_false_positive_rate)
            )
            calibration_report = {
                "capture": calibration_path.name,
                "valid_benign_rows_available": calibration_valid_count,
                "sampled_benign_rows": int(len(calibration_rows)),
                "invalid_rows_skipped": calibration_invalid_count,
                "target_false_positive_rate": target_false_positive_rate,
                "calibrated_score_threshold": threshold,
                "observed_false_positive_rate_on_calibration_sample": float(
                    np.mean(calibration_scores < threshold)
                ),
            }

        confusion = np.zeros((2, 2), dtype=np.int64)
        class_support: Counter[str] = Counter()
        class_detected: Counter[str] = Counter()
        rows_processed = 0
        rows_skipped_invalid_features = 0
        rows_skipped_invalid_labels = 0

        for labels, values in _read_feature_chunks(
            holdout_path, feature_cols, aliases, batch_size
        ):
            finite_rows = np.isfinite(values).all(axis=1)
            rows_skipped_invalid_features += int((~finite_rows).sum())
            valid_labels = labels.notna().to_numpy()
            rows_skipped_invalid_labels += int((~valid_labels & finite_rows).sum())
            valid_indices = np.flatnonzero(finite_rows & valid_labels)
            if not len(valid_indices):
                continue

            batch_labels = labels.iloc[valid_indices].astype(str).to_numpy()
            scaled = scaler.transform(values[valid_indices]).astype(np.float32)
            if threshold is None:
                predicted_attack = (detector.predict(scaled) == -1).astype(np.int8)
            else:
                predicted_attack = (
                    detector.decision_function(scaled) < threshold
                ).astype(np.int8)
            actual_attack = (batch_labels != "BENIGN").astype(np.int8)
            rows_processed += len(valid_indices)

            for expected, predicted, label in zip(
                actual_attack, predicted_attack, batch_labels, strict=True
            ):
                confusion[int(expected), int(predicted)] += 1
                class_support[label] += 1
                class_detected[label] += int(predicted)

        if not rows_processed:
            raise ValueError(f"No valid feature rows found in {holdout_path.name}.")

        per_class = {
            label: {
                "support": int(support),
                "detected_as_anomaly": int(class_detected[label]),
                "recall": (
                    class_detected[label] / support if label != "BENIGN" else None
                ),
            }
            for label, support in sorted(class_support.items())
        }
        attack_support = int(confusion[1].sum())
        reports.append(
            {
                "holdout_capture": holdout_path.name,
                "training_captures": [path.name for path in training_files],
                "threshold_calibration": calibration_report,
                "attack_rows_used_for_detector_training": 0,
                "benign_training_rows": int(len(benign_training_rows)),
                "valid_benign_rows_available_by_training_capture": benign_counts,
                "invalid_rows_skipped_by_training_capture": training_invalid,
                "rows_evaluated": rows_processed,
                "rows_skipped_invalid_features": rows_skipped_invalid_features,
                "rows_skipped_invalid_labels": rows_skipped_invalid_labels,
                "attack_rows_in_holdout": attack_support,
                "metrics": _metrics_from_confusion(confusion),
                "per_class": per_class,
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
        )

    return {
        "evaluation": "capture-file-held-out benign-only anomaly detection",
        "detector": "IsolationForest",
        "contamination": (
            None if target_false_positive_rate is not None else contamination
        ),
        "threshold_policy": (
            "empirical false-positive-rate calibration on an independent benign-only capture"
            if calibration_path is not None
            else "fixed detector contamination"
        ),
        "feature_count": len(feature_cols),
        "split_policy": (
            "Each test holdout is excluded from benign baseline sampling, scaler fitting, "
            "and threshold selection. If configured, a separate benign-only capture "
            "calibrates the score threshold; remaining captures supply benign training rows."
        ),
        "aggregate": _aggregate_fold_reports(reports),
        "holdout_reports": reports,
        "limitations": [
            "Capture-file separation reduces row leakage but does not prove generalization to all networks or future attacks.",
            "The detector threshold is fixed by the configured contamination and is not tuned on held-out labels.",
            "Results apply only to these CICIDS2017 capture files and this feature extractor.",
            "This is an anomaly-detection research evaluation, not evidence for automatic blocking.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path(RAW_DATA_DIR))
    parser.add_argument("--result-dir", type=Path, default=Path(RESULT_DIR))
    parser.add_argument("--holdout-file")
    parser.add_argument("--batch-size", type=int, default=25_000)
    parser.add_argument("--max-benign-rows-per-capture", type=int, default=5_000)
    parser.add_argument("--contamination", type=float, default=0.08)
    parser.add_argument("--calibration-file")
    parser.add_argument("--target-fpr", type=float)
    args = parser.parse_args()

    aliases_path = Path(BASE_DIR) / "evaluation" / "cicids2018_feature_map.json"
    aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
    report = evaluate_capture_holdout(
        args.raw_dir,
        load_feature_cols(),
        aliases,
        batch_size=args.batch_size,
        max_benign_rows_per_capture=args.max_benign_rows_per_capture,
        contamination=args.contamination,
        holdout_file=args.holdout_file,
        calibration_file=args.calibration_file,
        target_false_positive_rate=args.target_fpr,
    )
    report["raw_data_directory"] = str(args.raw_dir)

    args.result_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.result_dir / "capture_holdout_anomaly_evaluation.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))
    print(f"Report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
