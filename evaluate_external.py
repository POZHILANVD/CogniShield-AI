"""Evaluate the trained IDS on an external flow dataset without refitting it.

The default CICIDS2018 mode reports binary BENIGN-vs-ATTACK performance. It
does not map CICIDS2018 attack names onto CICIDS2017 classes.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
from core.feature_schema import (
    normalize_feature_name as _normalize_column,
    resolve_feature_positions,
)

def binary_truth_labels(
    values: pd.Series, label_map: dict[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    benign_names = {
        source.casefold()
        for source, target in label_map.items()
        if target.strip().casefold() == "benign"
    }
    labels = values.astype("string").str.strip().str.casefold()
    valid = labels.notna() & labels.ne("")
    truth = (valid & ~labels.isin(benign_names)).astype(np.int8).to_numpy()
    return truth, valid.to_numpy()


def iter_dataset_chunks(
    dataset_path: Path, batch_size: int
) -> Iterator[tuple[str, pd.DataFrame]]:
    files = (
        sorted(
            path
            for path in dataset_path.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".csv", ".parquet"}
        )
        if dataset_path.is_dir()
        else [dataset_path]
    )
    if not files:
        raise ValueError(f"No CSV or Parquet datasets found under {dataset_path}.")
    for path in files:
        suffix = path.suffix.casefold()
        if suffix == ".csv":
            for frame in pd.read_csv(path, chunksize=batch_size, low_memory=False):
                yield str(path), frame
        elif suffix == ".parquet":
            import pyarrow.parquet as parquet

            parquet_file = parquet.ParquetFile(path)
            for batch in parquet_file.iter_batches(batch_size=batch_size):
                yield str(path), batch.to_pandas()
        else:
            raise ValueError(f"Unsupported dataset type: {path}")


def _metrics_from_confusion(matrix: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    benign_precision = tn / (tn + fn) if tn + fn else 0.0
    benign_recall = tn / (tn + fp) if tn + fp else 0.0
    benign_f1 = (
        2 * benign_precision * benign_recall / (benign_precision + benign_recall)
        if benign_precision + benign_recall
        else 0.0
    )
    attack_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "rows_evaluated": total,
        "accuracy": (tn + tp) / total if total else 0.0,
        "balanced_accuracy": (benign_recall + recall) / 2 if total else 0.0,
        "macro_f1": (benign_f1 + attack_f1) / 2,
        "benign": {
            "precision": benign_precision,
            "recall": benign_recall,
            "f1": benign_f1,
            "support": tn + fp,
        },
        "attack": {
            "precision": precision,
            "recall": recall,
            "f1": attack_f1,
            "support": tp + fn,
        },
        "confusion_matrix_labels": ["BENIGN", "ATTACK"],
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate_external_dataset(
    dataset_path: Path,
    model: Any,
    scaler: Any,
    model_features: Sequence[str],
    class_names: Sequence[str],
    aliases: dict[str, list[str]],
    label_map: dict[str, str],
    label_column: str,
    batch_size: int,
    max_rows: int = 0,
) -> dict[str, Any]:
    if batch_size < 1 or max_rows < 0:
        raise ValueError("batch_size must be positive and max_rows non-negative.")
    if scaler is None:
        raise ValueError("A fitted training scaler is required for external evaluation.")
    if not class_names or "BENIGN" not in class_names:
        raise ValueError("The model class list must contain BENIGN.")

    model.eval()
    confusion = np.zeros((2, 2), dtype=np.int64)
    original_labels: Counter[str] = Counter()
    invalid_rows = 0
    evaluated = 0
    rows_processed = 0
    positions: list[int] | None = None
    sources: set[str] = set()
    started = time.monotonic()

    for source, frame in iter_dataset_chunks(dataset_path, batch_size):
        if max_rows and rows_processed >= max_rows:
            break
        if max_rows:
            frame = frame.head(max_rows - rows_processed)
        rows_processed += len(frame)
        sources.add(source)
        frame.columns = [str(column).strip() for column in frame.columns]
        normalized_label = _normalize_column(label_column)
        label_positions = [
            index
            for index, name in enumerate(frame.columns)
            if _normalize_column(name) == normalized_label
        ]
        if not label_positions:
            raise ValueError(f"Label column {label_column!r} was not found in {source}.")
        if positions is None:
            positions = resolve_feature_positions(
                frame.columns, model_features, aliases
            )
        labels = frame.iloc[:, label_positions[0]]
        truth, valid_labels = binary_truth_labels(labels, label_map)
        feature_data = frame.iloc[:, positions].apply(pd.to_numeric, errors="coerce")
        raw_features = feature_data.to_numpy(dtype=np.float64)
        valid_features = np.isfinite(raw_features).all(axis=1)
        valid_rows = valid_labels & valid_features
        invalid_rows += int((~valid_rows).sum())

        valid_indices = np.flatnonzero(valid_rows)
        if len(valid_indices) == 0:
            continue

        scaled = scaler.transform(raw_features[valid_indices]).astype(np.float32)
        import torch

        with torch.no_grad():
            logits = model(torch.from_numpy(scaled))
            predicted_indices = logits.argmax(dim=1).cpu().numpy()
        benign_index = class_names.index("BENIGN")
        predicted_attack = (predicted_indices != benign_index).astype(np.int8)
        selected_truth = truth[valid_indices]
        for expected, predicted in zip(selected_truth, predicted_attack, strict=True):
            confusion[int(expected), int(predicted)] += 1
        original_labels.update(
            str(value).strip()
            for value in labels.iloc[valid_indices].tolist()
        )
        evaluated += len(valid_indices)
        if max_rows and evaluated >= max_rows:
            break

    if evaluated == 0:
        raise ValueError("No rows with valid labels and finite model features were found.")
    metrics = _metrics_from_confusion(confusion)
    return {
        "dataset_path": str(dataset_path),
        "source_files": sorted(sources),
        "task": "binary BENIGN-vs-ATTACK",
        "label_column": label_column,
        "model_classes": list(class_names),
        "feature_count": len(model_features),
        "rows_processed": rows_processed,
        "rows_skipped_invalid_label_or_feature": invalid_rows,
        "original_label_counts": dict(sorted(original_labels.items())),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "metrics": metrics,
        "interpretation": (
            "External cross-dataset results only; no model, scaler, or threshold "
            "was refit on this dataset. Attack labels are collapsed to ATTACK."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="External CSV/Parquet file or directory")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("--label-column", default="Label")
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional evaluation cap")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.data_dir:
        os.environ["COGNISHIELD_DATA_DIR"] = str(args.data_dir)
    if args.model_dir:
        os.environ["COGNISHIELD_MODEL_DIR"] = str(args.model_dir)
    if args.result_dir:
        os.environ["COGNISHIELD_RESULT_DIR"] = str(args.result_dir)

    try:
        from core.config import (
            RESULT_DIR,
            load_classes,
            load_feature_cols,
            load_fl_classifier,
            load_scaler,
        )

        model, trained = load_fl_classifier()
        if not trained:
            raise ValueError("No trained model artifact is configured.")
        data_dir = Path(os.getenv("COGNISHIELD_DATA_DIR", "data"))
        aliases_path = Path(__file__).parent / "evaluation" / "cicids2018_feature_map.json"
        labels_path = Path(__file__).parent / "evaluation" / "cicids2018_label_map.json"
        aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
        label_map = json.loads(labels_path.read_text(encoding="utf-8"))
        report = evaluate_external_dataset(
            dataset_path=args.dataset,
            model=model,
            scaler=load_scaler(),
            model_features=load_feature_cols(),
            class_names=load_classes(),
            aliases=aliases,
            label_map=label_map,
            label_column=args.label_column,
            batch_size=args.batch_size,
            max_rows=args.max_rows,
        )
        report["trained_model"] = True
        report["model_artifact_directory"] = os.getenv(
            "COGNISHIELD_MODEL_DIR", "models"
        )
        report["preprocessing_artifact_directory"] = str(data_dir)
        output_path = args.output or Path(RESULT_DIR) / "external_evaluation.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, ensure_ascii=True))
        print(f"Report written to {output_path}")
        return 0
    except (OSError, ValueError, ImportError, KeyError) as exc:
        print(f"External evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())