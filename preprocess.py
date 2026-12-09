# ============================================================
# PREPROCESSING — CICIDS2017 Dataset
# Loads all 8 CSV files, cleans, creates non-IID client splits
# ============================================================

import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from core.config import DATA_DIR, RAW_DATA_DIR

print("="*60)
print("  AI-Powered IDS — Data Preprocessing")
print("="*60)

RAW_DIR    = RAW_DATA_DIR
OUTPUT_DIR = DATA_DIR
NUM_CLIENTS = 5
SEED = 42
np.random.seed(SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)
for i in range(NUM_CLIENTS):
    os.makedirs(f"{OUTPUT_DIR}/client_{i}", exist_ok=True)

# ── Step 1: Load all CSV files ───────────────────────────────
print("\n📂 Loading all CSV files...")
if not os.path.isdir(RAW_DIR):
    raise FileNotFoundError(
        f"Raw dataset directory not found: {RAW_DIR}. "
        "Set COGNISHIELD_RAW_DATA_DIR or create raw_data/ and place CICIDS2017 CSVs there."
    )

all_dfs = []
for f in os.listdir(RAW_DIR):
    if f.endswith(".csv"):
        path = os.path.join(RAW_DIR, f)
        print(f"   Loading {f}...")
        df = pd.read_csv(path, low_memory=False)
        all_dfs.append(df)

if not all_dfs:
    raise FileNotFoundError(
        f"No CSV files found in {RAW_DIR}. Add the CICIDS2017 CSV files before preprocessing."
    )

df = pd.concat(all_dfs, ignore_index=True)
print(f"\n✅ Total rows loaded: {len(df):,}")

# ── Step 2: Clean ────────────────────────────────────────────
print("\n🧹 Cleaning data...")
df.columns = df.columns.str.strip()
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)
print(f"   Rows after cleaning: {len(df):,}")

# ── Step 3: Labels ───────────────────────────────────────────
print("\n🏷️  Attack types found:")
print(df['Label'].value_counts())

# Simplify labels
df['Label'] = df['Label'].str.strip()
le = LabelEncoder()
y = le.fit_transform(df['Label'])
print(f"\n   Classes: {list(le.classes_)}")

# ── Step 4: Features ─────────────────────────────────────────
drop_cols = ['Label', 'Flow ID', 'Source IP', 'Destination IP',
             'Source Port', 'Timestamp']
feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c not in drop_cols]
X = df[feature_cols].to_numpy(dtype=np.float64)
print(f"\n✅ Features selected: {len(feature_cols)}")

# ── Step 5: Split before scaling to avoid test-set leakage ───
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

print("\n📏 Scaling features using training data only...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)
print(f"\n✂️  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# Save global test set
np.save(f"{OUTPUT_DIR}/X_test.npy", X_test)
np.save(f"{OUTPUT_DIR}/y_test.npy", y_test)

# ── Step 7: Disjoint non-IID split across 5 clients ───────────
print(f"\n🏢 Creating Non-IID split across {NUM_CLIENTS} clients...")

classes = list(le.classes_)
num_classes = len(classes)
client_indices = [[] for _ in range(NUM_CLIENTS)]
for class_idx in range(num_classes):
    indices = np.flatnonzero(y_train == class_idx)
    np.random.shuffle(indices)
    primary_client = class_idx % NUM_CLIENTS
    primary_count = int(round(0.6 * len(indices)))
    client_indices[primary_client].extend(indices[:primary_count].tolist())

    secondary_clients = [
        client_id for client_id in range(NUM_CLIENTS)
        if client_id != primary_client
    ]
    remainder = indices[primary_count:]
    for client_id, split in zip(secondary_clients, np.array_split(remainder, len(secondary_clients))):
        client_indices[client_id].extend(split.tolist())

print("\n   Each training sample is assigned to exactly one client.")
for client_id, indices in enumerate(client_indices):
    client_idx = np.asarray(indices, dtype=np.int64)
    np.random.shuffle(client_idx)
    np.save(f"{OUTPUT_DIR}/client_{client_id}/X_train.npy", X_train[client_idx])
    np.save(f"{OUTPUT_DIR}/client_{client_id}/y_train.npy", y_train[client_idx])
    present_classes = np.unique(y_train[client_idx])
    print(
        f"   Client {client_id}: {len(client_idx):,} samples, "
        f"{len(present_classes)} attack classes saved"
    )

# ── Step 8: Save artifacts ───────────────────────────────────
with open(f"{OUTPUT_DIR}/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open(f"{OUTPUT_DIR}/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
with open(f"{OUTPUT_DIR}/feature_cols.pkl", "wb") as f:
    pickle.dump(feature_cols, f)
with open(f"{OUTPUT_DIR}/classes.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(le.classes_))

print("\n" + "="*60)
print("✅ PREPROCESSING COMPLETE!")
print(f"   Saved to: {OUTPUT_DIR}")
print("   Next: python models/lstm_autoencoder.py")
print("="*60)