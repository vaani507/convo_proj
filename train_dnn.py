
"""
TASK 5: NUMPY DEEP NEURAL NETWORK
Hindi News Topic Classification

Uses:
- SVD features from Task 3
- NumPy DNN from src/dnn.py
- Mini-batch Gradient Descent
- Training and validation evaluation
- Test evaluation
- Graphs saved directly without opening windows
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from src.dnn import NumpyDNN




ROOT = Path(__file__).resolve().parent

FEATURE_DIR = ROOT / "notebook" / "data" / "features"

RESULT_DIR = ROOT / "results" / "dnn"
PLOT_DIR = RESULT_DIR / "plots"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)




def load_data():

    print("\nLoading feature matrices and labels...")

    required_files = [
        "X_train_svd.npy",
        "X_val_svd.npy",
        "X_test_svd.npy",
        "y_train.csv",
        "y_val.csv",
        "y_test.csv"
    ]

    for filename in required_files:

        path = FEATURE_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}"
            )

    X_train = np.load(FEATURE_DIR / "X_train_svd.npy")
    X_val = np.load(FEATURE_DIR / "X_val_svd.npy")
    X_test = np.load(FEATURE_DIR / "X_test_svd.npy")

    y_train = pd.read_csv(
        FEATURE_DIR / "y_train.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    y_val = pd.read_csv(
        FEATURE_DIR / "y_val.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    y_test = pd.read_csv(
        FEATURE_DIR / "y_test.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    assert X_train.shape[0] == len(y_train)
    assert X_val.shape[0] == len(y_val)
    assert X_test.shape[0] == len(y_test)

   
    classes = np.unique(y_train)

    label_to_id = {
        label: index
        for index, label in enumerate(classes)
    }

    unseen = (
        set(y_val) | set(y_test)
    ) - set(classes)

    if unseen:
        raise ValueError(
            f"Unseen classes found: {unseen}"
        )

    y_train_ids = np.array([
        label_to_id[label] for label in y_train
    ])

    y_val_ids = np.array([
        label_to_id[label] for label in y_val
    ])

    y_test_ids = np.array([
        label_to_id[label] for label in y_test
    ])

    print("\nOriginal feature shapes:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    print("\nNumber of classes:", len(classes))
    print("Classes:", classes)

    return (
        X_train,
        X_val,
        X_test,
        y_train_ids,
        y_val_ids,
        y_test_ids,
        classes,
        label_to_id
    )




def one_hot_encode(y, number_of_classes):

    m = len(y)

    Y = np.zeros(
        (number_of_classes, m),
        dtype=np.float64
    )

    Y[y, np.arange(m)] = 1

    return Y




(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    classes,
    label_to_id
) = load_data()




X_train = X_train.T
X_val = X_val.T
X_test = X_test.T

number_of_features = X_train.shape[0]
number_of_classes = len(classes)

print("\nDNN input shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)




Y_train = one_hot_encode(
    y_train,
    number_of_classes
)

Y_val = one_hot_encode(
    y_val,
    number_of_classes
)

Y_test = one_hot_encode(
    y_test,
    number_of_classes
)

print("\nOne-hot label shapes:")
print("Y_train:", Y_train.shape)
print("Y_val:", Y_val.shape)
print("Y_test:", Y_test.shape)



layer_dims = [
    number_of_features,
    128,
    64,
    number_of_classes
]

print("\nNetwork architecture:", layer_dims)

model = NumpyDNN(
    layer_dims=layer_dims,
    activation="relu",
    initialization="he",
    learning_rate=0.01,
    seed=42
)



print("\nStarting DNN training...")

start_time = time.perf_counter()

history = model.fit(
    X_train,
    Y_train,
    X_val,
    Y_val,
    epochs=50,
    batch_size=32,
    shuffle=True,
    verbose=True
)

training_time = time.perf_counter() - start_time

print(
    "\nTraining time:",
    round(training_time, 3),
    "seconds"
)




print("\nGenerating test predictions...")

start_time = time.perf_counter()

test_probabilities = model.predict_proba(X_test)

test_predictions = np.argmax(
    test_probabilities,
    axis=0
)

inference_time = time.perf_counter() - start_time


accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

f1_macro = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

f1_weighted = f1_score(
    y_test,
    test_predictions,
    average="weighted",
    zero_division=0
)

print("\n========== DNN TEST RESULTS ==========")

print(f"Accuracy       : {accuracy:.4f}")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"Macro F1       : {f1_macro:.4f}")
print(f"Weighted F1    : {f1_weighted:.4f}")
print(f"Training time  : {training_time:.3f} seconds")
print(f"Inference time : {inference_time:.3f} seconds")



report = classification_report(
    y_test,
    test_predictions,
    labels=np.arange(number_of_classes),
    target_names=classes,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open(
    RESULT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)




metrics = pd.DataFrame([{
    "model": "NumPy_DNN_Baseline",
    "architecture": str(layer_dims),
    "activation": "relu",
    "initialization": "he",
    "learning_rate": 0.01,
    "batch_size": 32,
    "epochs": 50,
    "accuracy": accuracy,
    "precision_macro": precision,
    "recall_macro": recall,
    "f1_macro": f1_macro,
    "f1_weighted": f1_weighted,
    "training_seconds": training_time,
    "inference_seconds": inference_time
}])

metrics.to_csv(
    RESULT_DIR / "dnn_metrics.csv",
    index=False
)




history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)



plt.figure(figsize=(9, 5))

plt.plot(
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Categorical Cross-Entropy Loss")
plt.title("DNN Training vs Validation Loss")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "dnn_loss_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()



plt.figure(figsize=(9, 5))

plt.plot(
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("DNN Training vs Validation Accuracy")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "dnn_accuracy_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()



cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=np.arange(number_of_classes)
)

fig, ax = plt.subplots(figsize=(13, 10))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    values_format="d"
)

plt.title("NumPy DNN - Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "dnn_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)




errors = pd.DataFrame({
    "actual": classes[y_test],
    "predicted": classes[test_predictions]
})

errors = errors[
    errors["actual"] != errors["predicted"]
]

errors.to_csv(
    RESULT_DIR / "dnn_misclassified_samples.csv",
    index=False
)




save_data = {}

for l in range(1, model.L + 1):

    save_data[f"W{l}"] = model.W[l]
    save_data[f"b{l}"] = model.b[l]

np.savez(
    RESULT_DIR / "dnn_parameters.npz",
    **save_data
)



metadata = {
    "layer_dims": layer_dims,
    "number_of_classes": number_of_classes,
    "classes": classes,
    "label_to_id": label_to_id,
    "activation": model.activation_name,
    "initialization": model.initialization,
    "learning_rate": model.learning_rate
}

joblib.dump(
    metadata,
    RESULT_DIR / "dnn_metadata.joblib"
)



print("\n======================================")
print("TASK 5 BASELINE DNN COMPLETED")
print("======================================")

print("\nAll results saved in:")
print(RESULT_DIR)

print("\nAll graphs saved in:")
print(PLOT_DIR)

print("\nGenerated graphs:")
print("- dnn_loss_curve.png")
print("- dnn_accuracy_curve.png")
print("- dnn_confusion_matrix.png")
