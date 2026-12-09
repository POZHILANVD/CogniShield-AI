import os
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from core.config import DATA_DIR, MODEL_DIR, RESULT_DIR


# ============================================================
# 1. PATHS
# ============================================================

RESULT_DIR = os.path.join(RESULT_DIR, "xai_fl")

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD FEATURE NAMES AND CLASS NAMES
# ============================================================

print("Loading dataset information...")

with open(
    os.path.join(DATA_DIR, "feature_cols.pkl"),
    "rb"
) as f:
    feature_cols = pickle.load(f)


with open(
    os.path.join(DATA_DIR, "label_encoder.pkl"),
    "rb"
) as f:
    label_encoder = pickle.load(f)


print("Number of features:", len(feature_cols))
print("Number of classes:", len(label_encoder.classes_))

print("\nClasses:")

for i, name in enumerate(label_encoder.classes_):
    print(i, "->", name)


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


print("Test data shape:", X_test.shape)
print("Test labels shape:", y_test.shape)


# ============================================================
# 4. FEDERATED IDS MODEL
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
# 5. CREATE AND LOAD FEDERATED GLOBAL MODEL
# ============================================================

device = torch.device("cpu")

model = IDSNet(
    len(feature_cols),
    len(label_encoder.classes_)
)


model_path = os.path.join(
    MODEL_DIR,
    "fl_global_model.pth"
)


print("\nLoading federated global model...")

state_dict = torch.load(
    model_path,
    map_location=device,
    weights_only=False
)


model.load_state_dict(state_dict)

model.to(device)

model.eval()


print("Federated global model loaded successfully!")


# ============================================================
# 6. PREDICTION FUNCTION
# ============================================================

def predict_proba(X):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    with torch.no_grad():

        outputs = model(
            X_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    return probabilities.numpy()


# ============================================================
# 7. TEST MODEL PREDICTIONS
# ============================================================

print("\nTesting model prediction...")

sample_data = X_test[:5]

sample_predictions = predict_proba(
    sample_data
)


predicted_classes = np.argmax(
    sample_predictions,
    axis=1
)


print("\nSample predictions:")

for i, cls in enumerate(predicted_classes):

    name = label_encoder.classes_[cls]

    confidence = sample_predictions[i][cls]

    print(
        f"Sample {i + 1}: "
        f"{name} "
        f"({confidence * 100:.2f}%)"
    )


print("\nFL model prediction test completed.")


# ============================================================
# 8. SHAP BACKGROUND DATA
# ============================================================

print("\nPreparing SHAP background data...")


# Use a small background dataset.
# This keeps SHAP computation manageable.

BACKGROUND_SIZE = 100

background = X_test[
    :BACKGROUND_SIZE
]


print(
    "SHAP background samples:",
    len(background)
)


# ============================================================
# 9. SELECT REPRESENTATIVE SAMPLES FOR EXPLANATION
# ============================================================

print("\nSelecting representative samples for XAI...")

# We choose classes that have enough samples
# in the CICIDS2017 test dataset.

TARGET_CLASSES = [
    0,   # BENIGN
    2,   # DDoS
    4,   # DoS Hulk
    10,  # PortScan
    1,   # Bot
    7    # FTP-Patator
]

SAMPLES_PER_CLASS = 2

selected_indices = []

for class_id in TARGET_CLASSES:

    class_indices = np.where(
        y_test == class_id
    )[0]

    if len(class_indices) == 0:
        print(
            f"Class {class_id} has no samples. Skipping."
        )
        continue

    number_to_select = min(
        SAMPLES_PER_CLASS,
        len(class_indices)
    )

    selected = class_indices[
        :number_to_select
    ]

    selected_indices.extend(
        selected
    )

    print(
        f"{label_encoder.classes_[class_id]}: "
        f"{number_to_select} samples selected"
    )


# Convert selected indices into numpy array

selected_indices = np.array(
    selected_indices
)


# Get actual samples

explain_data = X_test[
    selected_indices
]


# Get their true labels

explain_labels = y_test[
    selected_indices
]


EXPLAIN_SAMPLES = len(
    explain_data
)


print(
    "\nTotal samples selected:",
    EXPLAIN_SAMPLES
)


# ============================================================
# 10. CREATE SHAP EXPLAINER
# ============================================================

print("\nCreating SHAP explainer...")

explainer = shap.KernelExplainer(
    predict_proba,
    background
)


print("SHAP explainer created successfully!")


# ============================================================
# 11. CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(
    explain_data,
    nsamples=100
)


print("SHAP calculation completed!")


# ============================================================
# 12. HANDLE SHAP OUTPUT FORMAT
# ============================================================

print("\nProcessing SHAP results...")

# SHAP versions can return either:
# - a list of arrays
# - a numpy array

if isinstance(shap_values, list):

    print(
        "SHAP returned a list with",
        len(shap_values),
        "classes."
    )

    shap_array = np.array(
        shap_values
    )

else:

    print(
        "SHAP returned a numpy array."
    )

    shap_array = np.array(
        shap_values
    )


print(
    "SHAP array shape:",
    shap_array.shape
)


# ============================================================
# 13. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\nCalculating global feature importance...")


if shap_array.ndim == 3:

    # Expected form:
    # samples × features × classes

    if shap_array.shape[1] == len(feature_cols):

        global_importance = np.mean(
            np.abs(shap_array),
            axis=(0, 2)
        )

    else:

        # Possible form:
        # classes × samples × features

        global_importance = np.mean(
            np.abs(shap_array),
            axis=(0, 1)
        )

else:

    global_importance = np.mean(
        np.abs(shap_array),
        axis=0
    )


# Sort features from most important to least important

sorted_indices = np.argsort(
    global_importance
)[::-1]


print("\nTop 15 important features:")

for rank, idx in enumerate(
    sorted_indices[:15],
    start=1
):

    print(
        f"{rank}. "
        f"{feature_cols[idx]} "
        f"-> "
        f"{global_importance[idx]:.6f}"
    )


# ============================================================
# 14. SAVE FEATURE IMPORTANCE
# ============================================================

importance_file = os.path.join(
    RESULT_DIR,
    "feature_importance.npy"
)

np.save(
    importance_file,
    global_importance
)


# ============================================================
# 15. SAVE FEATURE SUMMARY
# ============================================================

feature_summary = []

for idx in sorted_indices:

    feature_summary.append(
        (
            feature_cols[idx],
            float(global_importance[idx])
        )
    )


with open(
    os.path.join(
        RESULT_DIR,
        "feature_summary.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        feature_summary,
        f
    )


# ============================================================
# 16. CREATE GLOBAL SHAP BAR CHART
# ============================================================

print("\nCreating global SHAP chart...")


TOP_FEATURES = 15

top_indices = sorted_indices[
    :TOP_FEATURES
]

top_names = [
    feature_cols[i]
    for i in top_indices
]

top_values = [
    global_importance[i]
    for i in top_indices
]


plt.figure(
    figsize=(10, 7)
)


plt.barh(
    range(TOP_FEATURES),
    top_values[::-1]
)


plt.yticks(
    range(TOP_FEATURES),
    top_names[::-1]
)


plt.xlabel(
    "Mean Absolute SHAP Value"
)


plt.ylabel(
    "Network Feature"
)


plt.title(
    "Federated IDS - Global SHAP Feature Importance"
)


plt.tight_layout()


global_plot = os.path.join(
    RESULT_DIR,
    "shap_global_importance.png"
)


plt.savefig(
    global_plot,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print(
    "Global SHAP chart saved:"
)

print(
    global_plot
)


# ============================================================
# 17. INDIVIDUAL SHAP EXPLANATIONS
# ============================================================

print("\nCreating individual explanations...")


# We will create one explanation for every selected sample.

for sample_index in range(EXPLAIN_SAMPLES):

    print("\n" + "-" * 60)

    print(
        f"Explaining sample {sample_index + 1} "
        f"of {EXPLAIN_SAMPLES}"
    )

    # --------------------------------------------------------
    # Get sample
    # --------------------------------------------------------

    sample = explain_data[
        sample_index:sample_index + 1
    ]


    # --------------------------------------------------------
    # Get true class
    # --------------------------------------------------------

    true_class = int(
        explain_labels[sample_index]
    )

    true_name = label_encoder.classes_[
        true_class
    ]


    # --------------------------------------------------------
    # Get model prediction
    # --------------------------------------------------------

    sample_probability = predict_proba(
        sample
    )[0]


    predicted_class = np.argmax(
        sample_probability
    )


    predicted_name = label_encoder.classes_[
        predicted_class
    ]


    confidence = sample_probability[
        predicted_class
    ]


    print(
        "True class:",
        true_name
    )

    print(
        "Predicted class:",
        predicted_name
    )

    print(
        f"Confidence: {confidence * 100:.2f}%"
    )


    # --------------------------------------------------------
    # Get SHAP values for predicted class
    # --------------------------------------------------------

    if shap_array.ndim == 3:

        if shap_array.shape[1] == len(feature_cols):

            sample_shap = shap_array[
                sample_index,
                :,
                predicted_class
            ]

        else:

            sample_shap = shap_array[
                predicted_class,
                sample_index,
                :
            ]

    else:

        sample_shap = shap_array[
            sample_index
        ]


    # --------------------------------------------------------
    # Sort features by importance
    # --------------------------------------------------------

    sample_order = np.argsort(
        np.abs(sample_shap)
    )[::-1]


    print(
        "\nTop features influencing this prediction:"
    )


    for rank, idx in enumerate(
        sample_order[:10],
        start=1
    ):

        direction = (
            "increases"
            if sample_shap[idx] > 0
            else "decreases"
        )


        print(
            f"{rank}. "
            f"{feature_cols[idx]} "
            f"({direction} prediction) "
            f"SHAP={sample_shap[idx]:.6f}"
        )


    # --------------------------------------------------------
    # Create SHAP chart
    # --------------------------------------------------------

    top_sample_indices = sample_order[
        :10
    ]


    sample_names = [
        feature_cols[i]
        for i in top_sample_indices
    ]


    sample_values = [
        sample_shap[i]
        for i in top_sample_indices
    ]


    plt.figure(
        figsize=(10, 6)
    )


    plt.barh(
        range(len(sample_values)),
        sample_values[::-1]
    )


    plt.yticks(
        range(len(sample_names)),
        sample_names[::-1]
    )


    plt.xlabel(
        "SHAP Value"
    )


    plt.ylabel(
        "Network Feature"
    )


    plt.title(
        f"Why did the model predict: {predicted_name}?"
    )


    plt.tight_layout()


    # --------------------------------------------------------
    # Safe filename
    # --------------------------------------------------------

    safe_true_name = (
        true_name
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("�", "")
    )


    safe_predicted_name = (
        predicted_name
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("�", "")
    )


    individual_plot = os.path.join(
        RESULT_DIR,
        f"shap_{sample_index + 1}_"
        f"{safe_true_name}_"
        f"pred_{safe_predicted_name}.png"
    )


    plt.savefig(
        individual_plot,
        dpi=300,
        bbox_inches="tight"
    )


    plt.close()


    print(
        "SHAP chart saved:"
    )

    print(
        individual_plot
    )


# ============================================================
# 18. SAVE SHAP VALUES
# ============================================================

np.save(
    os.path.join(
        RESULT_DIR,
        "shap_values.npy"
    ),
    shap_array
)


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)

print(
    "FEDERATED IDS XAI COMPLETE!"
)

print("=" * 60)

print(
    "Model: Federated Global IDS"
)

print(
    "Features:",
    len(feature_cols)
)

print(
    "Classes:",
    len(label_encoder.classes_)
)

print(
    "Samples explained:",
    EXPLAIN_SAMPLES
)

print(
    "\nResults saved in:"
)

print(
    RESULT_DIR
)

print(
    "\nGenerated SHAP explanations for:"
)

for class_id in TARGET_CLASSES:

    print(
        "-",
        label_encoder.classes_[class_id]
    )

print(
    "\nDone!"
)