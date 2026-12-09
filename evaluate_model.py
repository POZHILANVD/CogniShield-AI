
import os
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

DATA_DIR = r"C:\ids_project\data"
MODEL_PATH = r"C:\ids_project\models\fl_global_model.pth"


# ============================================================
# 1. LOAD CLASS INFORMATION
# ============================================================

with open(
    os.path.join(DATA_DIR, "classes.txt"),
    encoding="utf-8"
) as f:
    classes = f.read().strip().split("\n")

NUM_CLASSES = len(classes)

print("=" * 70)
print("FEDERATED GLOBAL MODEL EVALUATION")
print("=" * 70)

print(f"\nNumber of classes : {NUM_CLASSES}")
print(f"Number of classes : {classes}")


# ============================================================
# 2. DEFINE THE SAME MODEL ARCHITECTURE
# ============================================================

class IDSNet(nn.Module):

    def __init__(self, inp, out):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(inp, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, out)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 3. LOAD TEST DATA
# ============================================================

print("\nLoading test data...")

X_test = np.load(
    os.path.join(DATA_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)

print(f"Test samples  : {len(X_test):,}")
print(f"Test features : {X_test.shape[1]}")


# ============================================================
# 4. LOAD FEDERATED GLOBAL MODEL
# ============================================================

print("\nLoading federated global model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

model = IDSNet(
    X_test.shape[1],
    NUM_CLASSES
)

model.load_state_dict(checkpoint)

model.eval()

print("Federated global model loaded successfully.")


# ============================================================
# 5. PREDICT TEST DATA
# ============================================================

print("\nRunning predictions...")

X_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

all_predictions = []

# Process in batches to avoid excessive RAM usage
BATCH_SIZE = 4096

with torch.no_grad():

    for start in range(
        0,
        len(X_tensor),
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            len(X_tensor)
        )

        batch = X_tensor[start:end]

        outputs = model(batch)

        predictions = outputs.argmax(
            dim=1
        ).numpy()

        all_predictions.extend(predictions)


y_pred = np.array(all_predictions)


# ============================================================
# 6. OVERALL METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 70)
print("OVERALL PERFORMANCE")
print("=" * 70)

print(f"\nAccuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")


# ============================================================
# 7. PER-CLASS CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("PER-CLASS PERFORMANCE")
print("=" * 70)

report = classification_report(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=classes,
    zero_division=0
)

print(report)


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(cm)


# ============================================================
# 9. PREDICTION DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTION")
print("=" * 70)

unique, counts = np.unique(
    y_pred,
    return_counts=True
)

for cls_idx, count in zip(
    unique,
    counts
):

    print(
        f"{classes[cls_idx]:35s}: {count:,}"
    )


# ============================================================
# 10. ACTUAL TEST DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("ACTUAL TEST DISTRIBUTION")
print("=" * 70)

unique, counts = np.unique(
    y_test,
    return_counts=True
)

for cls_idx, count in zip(
    unique,
    counts
):

    print(
        f"{classes[cls_idx]:35s}: {count:,}"
    )


# ============================================================
# 11. SAVE RESULTS
# ============================================================

RESULT_DIR = os.path.join(
    DATA_DIR,
    "..",
    "results"
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)

np.save(
    os.path.join(
        RESULT_DIR,
        "global_predictions.npy"
    ),
    y_pred
)

np.save(
    os.path.join(
        RESULT_DIR,
        "global_confusion_matrix.npy"
    ),
    cm
)

print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)

print(
    f"\nPredictions saved to:"
    f"\n{os.path.abspath(RESULT_DIR)}"
)

