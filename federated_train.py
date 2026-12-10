# ============================================================
# Federated Learning IDS — Client-Side Class Balancing
# ============================================================

import json
import numpy as np
import torch
import torch.nn as nn
import os, warnings
from sklearn.metrics import accuracy_score, classification_report, f1_score
from core.config import DATA_DIR, MODEL_DIR, RESULT_DIR

warnings.filterwarnings('ignore')
np.random.seed(42)
torch.manual_seed(42)

print("="*60)
print("  FL IDS - With Proper Balancing")
print("="*60)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

with open(f"{DATA_DIR}/classes.txt", encoding="utf-8") as f:
    classes = f.read().strip().split("\n")

NUM_CLASSES = len(classes)
benign_idx  = classes.index('BENIGN')
device      = torch.device("cpu")

NUM_ROUNDS   = 10
LOCAL_EPOCHS = 2
LR           = 0.001
BATCH_SIZE   = 128

def balance_data(X, y, target_per_class=2000):
    """Oversample minority classes, undersample majority."""
    X_bal, y_bal = [], []
    for cls in range(NUM_CLASSES):
        idx = np.where(y == cls)[0]
        if len(idx) == 0:
            continue
        n = target_per_class
        if len(idx) >= n:
            sampled = idx[np.random.choice(
                len(idx), n, replace=False
            )]
        else:
            sampled = idx[np.random.choice(
                len(idx), n, replace=True
            )]
        X_bal.append(X[sampled])
        y_bal.append(np.full(n, cls))
    X_bal = np.vstack(X_bal)
    y_bal = np.concatenate(y_bal)
    idx   = np.random.permutation(len(X_bal))
    return X_bal[idx], y_bal[idx]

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

def get_params(m):
    return [v.cpu().detach().numpy().copy()
            for v in m.state_dict().values()]

def set_params(m, params):
    keys = list(m.state_dict().keys())
    sd   = {k: torch.tensor(v.copy())
            for k, v in zip(keys, params)}
    m.load_state_dict(sd, strict=True)

# Load the complete held-out set; the preprocessor has already stratified it.
X_test = np.load(f"{DATA_DIR}/X_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")
print(f"\nFull stratified test set: {len(X_test):,} samples")

input_size    = X_test.shape[1]
global_model  = IDSNet(input_size, NUM_CLASSES).to(device)
global_params = get_params(global_model)
noise_indicator = 0.0

with open(f"{RESULT_DIR}/fl_log.txt", "w") as f:
    f.write("Round,Accuracy,WeightedF1,MacroF1,BinAcc,BinF1,Heuristic_Noise_Indicator\n")

for rnd in range(1, NUM_ROUNDS + 1):
    print(f"\n{'='*50}")
    print(f"  ROUND {rnd}/{NUM_ROUNDS}")
    print(f"{'='*50}")

    all_params = []
    all_sizes  = []

    for cid in range(5):
        # Load raw client data
        X_c = np.load(
            f"{DATA_DIR}/client_{cid}/X_train.npy"
        )
        y_c = np.load(
            f"{DATA_DIR}/client_{cid}/y_train.npy"
        )

        # Balance BEFORE training
        X_b, y_b = balance_data(X_c, y_c,
                                  target_per_class=2000)

        model     = IDSNet(input_size, NUM_CLASSES).to(device)
        set_params(model, global_params)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LR
        )

        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_b),
            torch.LongTensor(y_b)
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=True
        )

        model.train()
        total_loss = 0.0
        for _ in range(LOCAL_EPOCHS):
            for bX, by in loader:
                bX = bX.to(device)
                by = by.to(device)
                optimizer.zero_grad()
                loss = nn.CrossEntropyLoss()(model(bX), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()
                total_loss += loss.item()

        avg_loss = total_loss / (len(loader) * LOCAL_EPOCHS)

        # Local accuracy on balanced data
        model.eval()
        with torch.no_grad():
            sample = min(500, len(X_b))
            preds  = model(
                torch.FloatTensor(X_b[:sample]).to(device)
            ).argmax(dim=1).cpu().numpy()
        local_acc = accuracy_score(y_b[:sample], preds)

        print(f"  [Client {cid}] "
              f"Loss: {avg_loss:.4f} | "
              f"Acc: {local_acc*100:.1f}% | "
              f"Balanced: {len(X_b):,}")

        all_params.append(get_params(model))
        all_sizes.append(len(X_b))

    # FedAvg
    total = sum(all_sizes)
    avg   = None
    for params, n in zip(all_params, all_sizes):
        w = n / total
        if avg is None:
            avg = [p * w for p in params]
        else:
            avg = [a + p*w for a, p in zip(avg, params)]

    # This heuristic parameter noise is not a formal differential-privacy mechanism.
    noisy = [(p + np.random.normal(
                  0, 0.00001, p.shape
              )).astype(np.float32) for p in avg]
    noise_indicator += 0.00001

    set_params(global_model, noisy)
    global_params = get_params(global_model)

    # Evaluate on every held-out row, not a capped subset.
    global_model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), 512):
            b = torch.FloatTensor(
                X_test[i:i+512]
            ).to(device)
            preds.extend(
                global_model(b).argmax(dim=1).cpu().numpy()
            )
    preds = np.array(preds)

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds,
                   average='weighted', zero_division=0)
    macro_f1 = f1_score(y_test, preds, average='macro', zero_division=0)

    y_true_bin = (y_test != benign_idx).astype(int)
    y_pred_bin = (preds != benign_idx).astype(int)
    bin_acc = accuracy_score(y_true_bin, y_pred_bin)
    bin_f1  = f1_score(y_true_bin, y_pred_bin,
                       zero_division=0)

    print("\n  Multi-class:")
    print(f"     Accuracy : {acc*100:.2f}%")
    print(f"     Weighted F1: {f1*100:.2f}%")
    print(f"     Macro F1 : {macro_f1*100:.2f}%")
    print("  Binary:")
    print(f"     Accuracy : {bin_acc*100:.2f}%")
    print(f"     F1-Score : {bin_f1*100:.2f}%")
    print(f"  Heuristic noise indicator (not DP epsilon): {noise_indicator:.6f}")

    with open(f"{RESULT_DIR}/fl_log.txt", "a") as f:
        f.write(f"{rnd},{acc:.4f},{f1:.4f},{macro_f1:.4f},"
                f"{bin_acc:.4f},{bin_f1:.4f},"
                f"{noise_indicator:.6f}\n")

torch.save(global_model.state_dict(),
           f"{MODEL_DIR}/fl_global_model.pth")

report = classification_report(
    y_test,
    preds,
    labels=np.arange(NUM_CLASSES),
    target_names=classes,
    output_dict=True,
    zero_division=0,
)
preprocessing_manifest_path = os.path.join(
    DATA_DIR, "preprocessing_manifest.json"
)
if os.path.exists(preprocessing_manifest_path):
    with open(preprocessing_manifest_path, encoding="utf-8") as manifest_file:
        preprocessing_manifest = json.load(manifest_file)
else:
    preprocessing_manifest = {}
evaluation = {
    "evaluation_set": "complete stratified held-out split from capped per-class sample",
    "test_rows": int(len(y_test)),
    "class_support": {
        label: int(np.sum(y_test == class_id))
        for class_id, label in enumerate(classes)
    },
    "capture_file_label_counts": preprocessing_manifest.get(
        "input_label_counts_by_file"
    ),
    "multiclass": report,
    "binary": {
        "accuracy": float(bin_acc),
        "f1": float(bin_f1),
    },
    "limitations": [
        "The source sample is capped per class and does not represent deployment prevalence.",
        "Per-class metrics with fewer than 30 test examples are unstable.",
        "The split is stratified by row, not grouped by capture day or host.",
    ],
}
with open(f"{RESULT_DIR}/evaluation_report.json", "w", encoding="utf-8") as f:
    json.dump(evaluation, f, indent=2)

print("\n" + "="*60)
print("COMPLETE!")
print(f"   Multi-class Accuracy : {acc*100:.2f}%")
print(f"   Weighted F1          : {f1*100:.2f}%")
print(f"   Macro F1             : {macro_f1*100:.2f}%")
print(f"   Binary Accuracy      : {bin_acc*100:.2f}%")
print(f"   Binary F1            : {bin_f1*100:.2f}%")
print(f"   Heuristic noise indicator (not DP epsilon): {noise_indicator:.6f}")
print(f"   Evaluation report    : {RESULT_DIR}/evaluation_report.json")
print("="*60)
