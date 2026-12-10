"""Prepare bounded, reproducible CICIDS2017 shards for local research."""

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import sklearn
from sklearn.preprocessing import LabelEncoder, StandardScaler

from core.config import DATA_DIR, DEFAULT_CLASSES, RAW_DATA_DIR

SEED = 42
BATCH_SIZE = 25_000
NUM_CLIENTS = 5
EXCLUDED_COLUMNS = {
    "Label",
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Timestamp",
}
LABEL_ALIASES = {
    "Infilteration": "Infiltration",
    "Web Attack - Brute Force": "Web Attack  Brute Force",
    "Web Attack - Sql Injection": "Web Attack  Sql Injection",
    "Web Attack - XSS": "Web Attack  XSS",
}


def canonicalize_labels(labels: pd.Series) -> pd.Series:
    """Normalize known CICIDS2017 label spelling and encoding variants."""
    normalized = labels.astype("string").str.strip().str.replace("\ufffd", "-", regex=False)
    return normalized.replace(LABEL_ALIASES)


def _column_names(path: Path) -> list[str]:
    if path.suffix.lower() == ".parquet":
        return pq.ParquetFile(path).schema_arrow.names
    return pd.read_csv(path, nrows=0).columns.tolist()


def _iter_chunks(path: Path, columns: list[str], batch_size: int):
    if path.suffix.lower() == ".parquet":
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=columns, batch_size=batch_size):
            yield batch.to_pandas().loc[:, columns]
        return

    reader = pd.read_csv(
        path,
        usecols=columns,
        chunksize=batch_size,
        low_memory=False,
    )
    for frame in reader:
        yield frame.loc[:, columns]


def _add_to_reservoir(
    class_id: int,
    values: np.ndarray,
    reservoir_values: list[np.ndarray],
    reservoir_keys: list[np.ndarray],
    capacity: int,
    rng: np.random.Generator,
) -> None:
    if len(values) == 0:
        return

    old_values = reservoir_values[class_id]
    old_keys = reservoir_keys[class_id]
    new_keys = rng.random(len(values))
    combined_values = np.concatenate((old_values, values), axis=0)
    combined_keys = np.concatenate((old_keys, new_keys))

    if len(combined_keys) > capacity:
        keep = np.argpartition(combined_keys, capacity - 1)[:capacity]
        combined_values = combined_values[keep]
        combined_keys = combined_keys[keep]

    reservoir_values[class_id] = combined_values
    reservoir_keys[class_id] = combined_keys


def preprocess(
    raw_dir: Path,
    output_dir: Path,
    max_per_class: int,
    test_fraction: float,
    batch_size: int,
    num_clients: int,
    dirichlet_alpha: float,
    seed: int,
) -> dict:
    input_files = sorted(
        path
        for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".csv", ".parquet"}
    )
    if not input_files:
        raise FileNotFoundError(
            f"No CSV or Parquet flow files found in {raw_dir}."
        )

    columns = _column_names(input_files[0])
    if "Label" not in columns:
        raise ValueError(f"Dataset file has no 'Label' column: {input_files[0]}")

    expected_columns = set(columns)
    for path in input_files[1:]:
        if set(_column_names(path)) != expected_columns:
            raise ValueError(f"Input feature schema differs in {path}")

    feature_columns = [name for name in columns if name not in EXCLUDED_COLUMNS]
    if not feature_columns:
        raise ValueError("No numeric flow features were found.")

    encoder = LabelEncoder().fit(DEFAULT_CLASSES)
    classes = encoder.classes_.tolist()
    label_to_index = {label: index for index, label in enumerate(classes)}
    rng = np.random.default_rng(seed)
    reservoir_values = [
        np.empty((0, len(feature_columns)), dtype=np.float32)
        for _ in classes
    ]
    reservoir_keys = [np.empty(0, dtype=np.float64) for _ in classes]
    input_label_counts: Counter[str] = Counter()
    input_label_counts_by_file: dict[str, Counter[str]] = {}
    rows_scanned = 0
    rows_dropped = 0

    print(f"Reading {len(input_files)} files in batches of {batch_size:,} rows.")
    for path in input_files:
        print(f"  {path.name}")
        file_label_counts: Counter[str] = Counter()
        for frame in _iter_chunks(path, columns, batch_size):
            labels = canonicalize_labels(frame["Label"])
            known = labels.notna()
            unknown = sorted(set(labels[known].unique()) - set(classes))
            if unknown:
                raise ValueError(f"Unsupported labels in {path.name}: {unknown}")

            known_labels = labels[known].tolist()
            input_label_counts.update(known_labels)
            file_label_counts.update(known_labels)
            class_ids = labels.map(label_to_index).fillna(-1).to_numpy(dtype=np.int64)
            numeric = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
            numeric = numeric.replace([np.inf, -np.inf], np.nan)
            values = numeric.to_numpy(dtype=np.float32, na_value=np.nan)
            finite_rows = np.isfinite(values).all(axis=1)
            valid_rows = known.to_numpy() & finite_rows
            rows_scanned += len(frame)
            rows_dropped += int((~valid_rows).sum())

            for class_id in np.unique(class_ids[valid_rows]):
                selected = valid_rows & (class_ids == class_id)
                _add_to_reservoir(
                    int(class_id),
                    values[selected],
                    reservoir_values,
                    reservoir_keys,
                    max_per_class,
                    rng,
                )
        input_label_counts_by_file[path.name] = file_label_counts

    selected_counts = {
        label: len(reservoir_values[index])
        for index, label in enumerate(classes)
    }
    missing = [label for label, count in selected_counts.items() if count < 2]
    if missing:
        raise ValueError(
            "At least two valid rows are required for every output class; "
            f"missing or too-rare classes: {missing}"
        )

    X_train_parts = []
    X_test_parts = []
    y_train_parts = []
    y_test_parts = []
    for class_id, class_rows in enumerate(reservoir_values):
        order = rng.permutation(len(class_rows))
        test_count = min(
            max(1, int(round(len(class_rows) * test_fraction))),
            len(class_rows) - 1,
        )
        test_order = order[:test_count]
        train_order = order[test_count:]
        X_test_parts.append(class_rows[test_order])
        X_train_parts.append(class_rows[train_order])
        y_test_parts.append(np.full(test_count, class_id, dtype=np.int64))
        y_train_parts.append(
            np.full(len(train_order), class_id, dtype=np.int64)
        )

    X_train_raw = np.concatenate(X_train_parts, axis=0)
    X_test_raw = np.concatenate(X_test_parts, axis=0)
    y_train = np.concatenate(y_train_parts)
    y_test = np.concatenate(y_test_parts)
    train_order = rng.permutation(len(y_train))
    test_order = rng.permutation(len(y_test))
    X_train_raw, y_train = X_train_raw[train_order], y_train[train_order]
    X_test_raw, y_test = X_test_raw[test_order], y_test[test_order]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)
    del X_train_raw, X_test_raw

    output_dir.mkdir(parents=True, exist_ok=True)
    for client_id in range(num_clients):
        (output_dir / f"client_{client_id}").mkdir(parents=True, exist_ok=True)

    client_features: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
    client_labels: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
    for class_id in range(len(classes)):
        class_indices = np.flatnonzero(y_train == class_id)
        rng.shuffle(class_indices)
        proportions = rng.dirichlet(np.full(num_clients, dirichlet_alpha))
        allocations = rng.multinomial(len(class_indices), proportions)
        offset = 0
        for client_id, allocation in enumerate(allocations):
            assigned = class_indices[offset:offset + allocation]
            offset += allocation
            if len(assigned):
                client_features[client_id].append(X_train[assigned])
                client_labels[client_id].append(y_train[assigned])

    client_sizes = {}
    for client_id in range(num_clients):
        if client_features[client_id]:
            X_client = np.concatenate(client_features[client_id], axis=0)
            y_client = np.concatenate(client_labels[client_id])
            order = rng.permutation(len(y_client))
            X_client, y_client = X_client[order], y_client[order]
        else:
            X_client = np.empty((0, len(feature_columns)), dtype=np.float32)
            y_client = np.empty(0, dtype=np.int64)

        client_dir = output_dir / f"client_{client_id}"
        np.save(client_dir / "X_train.npy", X_client)
        np.save(client_dir / "y_train.npy", y_client)
        client_sizes[str(client_id)] = len(y_client)

    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)
    with (output_dir / "scaler.pkl").open("wb") as stream:
        pickle.dump(scaler, stream)
    with (output_dir / "label_encoder.pkl").open("wb") as stream:
        pickle.dump(encoder, stream)
    with (output_dir / "feature_cols.pkl").open("wb") as stream:
        pickle.dump(feature_columns, stream)
    (output_dir / "classes.txt").write_text("\n".join(classes), encoding="utf-8")

    source_manifest_path = raw_dir / "dataset_manifest.json"
    source_manifest = (
        json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest_path.exists()
        else None
    )
    manifest = {
        "schema_version": 1,
        "source_manifest": source_manifest,
        "input_files": [path.name for path in input_files],
        "rows_scanned": rows_scanned,
        "rows_dropped_for_missing_or_nonfinite_values": rows_dropped,
        "input_label_counts": dict(sorted(input_label_counts.items())),
        "input_label_counts_by_file": {
            filename: dict(sorted(counts.items()))
            for filename, counts in input_label_counts_by_file.items()
        },
        "selected_rows_per_class": selected_counts,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "client_rows": client_sizes,
        "classes": classes,
        "feature_count": len(feature_columns),
        "sampling": {
            "method": "uniform random-key reservoir, capped per class",
            "max_per_class": max_per_class,
            "test_fraction": test_fraction,
            "seed": seed,
        },
        "client_partition": {
            "method": "disjoint per-class Dirichlet allocation",
            "num_clients": num_clients,
            "alpha": dirichlet_alpha,
        },
        "scaler_fit_on": "training partition only",
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (output_dir / "preprocessing_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    print(
        f"Prepared {len(y_train):,} training rows and {len(y_test):,} test rows "
        f"across {num_clients} clients."
    )
    print(f"Artifacts written to {output_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path(RAW_DATA_DIR))
    parser.add_argument("--output-dir", type=Path, default=Path(DATA_DIR))
    parser.add_argument("--max-per-class", type=int, default=50_000)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.max_per_class < 2:
        parser.error("--max-per-class must be at least 2")
    if not 0.0 < args.test_fraction < 1.0:
        parser.error("--test-fraction must be between 0 and 1")
    if args.batch_size < 1 or args.num_clients < 1 or args.dirichlet_alpha <= 0:
        parser.error("batch size, client count, and Dirichlet alpha must be positive")

    preprocess(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        max_per_class=args.max_per_class,
        test_fraction=args.test_fraction,
        batch_size=args.batch_size,
        num_clients=args.num_clients,
        dirichlet_alpha=args.dirichlet_alpha,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
