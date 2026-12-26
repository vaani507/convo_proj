
"""
TASK 6: COMPARISON OF SIX OPTIMIZATION ALGORITHMS

Optimizers:
1. Batch GD
2. SGD
3. Mini-Batch GD
4. Momentum
5. RMSProp
6. Adam




"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.dnn import NumpyDNN

from src.optimizers import (
    BatchGD,
    SGD,
    MiniBatchGD,
    Momentum,
    RMSProp,
    Adam
)




ROOT = Path(__file__).resolve().parent

FEATURE_DIR = ROOT / "notebook" / "data" / "features"

RESULT_DIR = ROOT / "results" / "optimizer_comparison"
PLOT_DIR = RESULT_DIR / "plots"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 30
MINI_BATCH_SIZE = 32

ARCHITECTURE = [300, 128, 64, 14]

ACTIVATION = "relu"
INITIALIZATION = "he"

SEED = 42




def load_data():

    print("\nLoading feature matrices and labels...")

    X_train = np.load(
        FEATURE_DIR / "X_train_svd.npy"
    )

    X_val = np.load(
        FEATURE_DIR / "X_val_svd.npy"
    )

    y_train = pd.read_csv(
        FEATURE_DIR / "y_train.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    y_val = pd.read_csv(
        FEATURE_DIR / "y_val.csv"
    ).iloc[:, 0].astype(str).to_numpy()

    classes = np.unique(y_train)

    label_to_id = {
        label: index
        for index, label in enumerate(classes)
    }

    unseen = set(y_val) - set(classes)

    if unseen:
        raise ValueError(
            f"Unseen validation classes: {unseen}"
        )

    y_train = np.array([
        label_to_id[label] for label in y_train
    ])

    y_val = np.array([
        label_to_id[label] for label in y_val
    ])

    # DNN convention: features x examples
    X_train = X_train.T
    X_val = X_val.T

    return X_train, X_val, y_train, y_val, classes




def one_hot_encode(y, number_of_classes):

    Y = np.zeros(
        (number_of_classes, len(y))
    )

    Y[y, np.arange(len(y))] = 1

    return Y



def create_optimizer_configs():

    return [
        {
            "name": "Batch GD",
            "class": BatchGD,
            "learning_rate": 0.01,
            "batch_size": None
        },
        {
            "name": "SGD",
            "class": SGD,
            "learning_rate": 0.01,
            "batch_size": 1
        },
        {
            "name": "Mini-Batch GD",
            "class": MiniBatchGD,
            "learning_rate": 0.01,
            "batch_size": MINI_BATCH_SIZE
        },
        {
            "name": "Momentum",
            "class": Momentum,
            "learning_rate": 0.01,
            "batch_size": MINI_BATCH_SIZE
        },
        {
            "name": "RMSProp",
            "class": RMSProp,
            "learning_rate": 0.001,
            "batch_size": MINI_BATCH_SIZE
        },
        {
            "name": "Adam",
            "class": Adam,
            "learning_rate": 0.001,
            "batch_size": MINI_BATCH_SIZE
        }
    ]



def create_initial_model(number_of_features, number_of_classes):

    architecture = [
        number_of_features,
        128,
        64,
        number_of_classes
    ]

    reference_model = NumpyDNN(
        layer_dims=architecture,
        activation=ACTIVATION,
        initialization=INITIALIZATION,
        learning_rate=0.01,
        seed=SEED
    )

    return reference_model


def copy_initial_parameters(model, reference_model):

    for l in range(1, model.L + 1):

        model.W[l] = reference_model.W[l].copy()
        model.b[l] = reference_model.b[l].copy()




def train_one_optimizer(
    config,
    X_train,
    Y_train,
    X_val,
    Y_val,
    reference_model,
    epoch_permutations
):

    name = config["name"]

    print("\n" + "=" * 65)
    print(f"Training with: {name}")
    print("=" * 65)

    number_of_features = X_train.shape[0]
    number_of_classes = Y_train.shape[0]

    architecture = [
        number_of_features,
        128,
        64,
        number_of_classes
    ]

    model = NumpyDNN(
        layer_dims=architecture,
        activation=ACTIVATION,
        initialization=INITIALIZATION,
        learning_rate=config["learning_rate"],
        seed=SEED
    )

    # Copy identical starting parameters
    copy_initial_parameters(
        model,
        reference_model
    )

    optimizer = config["class"](
        learning_rate=config["learning_rate"]
    )

    m = X_train.shape[1]

    if config["batch_size"] is None:
        batch_size = m
    else:
        batch_size = config["batch_size"]

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    update_count = 0

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        permutation = epoch_permutations[epoch]

        X_epoch = X_train[:, permutation]
        Y_epoch = Y_train[:, permutation]

        # Mini-batch / batch / stochastic updates
        for start in range(0, m, batch_size):

            end = min(start + batch_size, m)

            X_batch = X_epoch[:, start:end]
            Y_batch = Y_epoch[:, start:end]

            # Forward propagation
            AL, cache = model.forward_propagation(
                X_batch
            )

            # Backward propagation
            gradients = model.backward_propagation(
                X_batch,
                Y_batch,
                AL,
                cache
            )

            # Update weights and biases
            optimizer.update(
                model,
                gradients,
                update_count + 1
            )

            update_count += 1

        # Evaluate on complete training data
        train_probabilities, _ = (
            model.forward_propagation(X_train)
        )

        train_loss = model.compute_loss(
            train_probabilities,
            Y_train
        )

        train_accuracy = model.compute_accuracy(
            train_probabilities,
            Y_train
        )

        # Evaluate on validation data
        val_probabilities, _ = (
            model.forward_propagation(X_val)
        )

        val_loss = model.compute_loss(
            val_probabilities,
            Y_val
        )

        val_accuracy = model.compute_accuracy(
            val_probabilities,
            Y_val
        )

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

    training_time = time.perf_counter() - start_time

    # Stability indicator: variation in final 10 validation losses
    recent_val_losses = history["val_loss"][-10:]

    stability_std = float(
        np.std(recent_val_losses)
    )

    metrics = {
        "optimizer": name,
        "learning_rate": config["learning_rate"],
        "batch_size": batch_size,
        "epochs": EPOCHS,
        "parameter_updates": update_count,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_train_accuracy": history["train_accuracy"][-1],
        "final_val_accuracy": history["val_accuracy"][-1],
        "validation_loss_std_last_10_epochs": stability_std,
        "training_seconds": training_time
    }

    print(f"\n{name} completed.")
    print(f"Parameter updates: {update_count}")
    print(f"Training time: {training_time:.2f} seconds")

    return metrics, history



def run_experiments():

    X_train, X_val, y_train, y_val, classes = load_data()

    number_of_features = X_train.shape[0]
    number_of_classes = len(classes)

    Y_train = one_hot_encode(
        y_train,
        number_of_classes
    )

    Y_val = one_hot_encode(
        y_val,
        number_of_classes
    )

    print("\nDataset shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("Y_train:", Y_train.shape)
    print("Y_val:", Y_val.shape)

    print("\nArchitecture:")
    print([
        number_of_features,
        128,
        64,
        number_of_classes
    ])

   
    reference_model = create_initial_model(
        number_of_features,
        number_of_classes
    )

    rng = np.random.default_rng(SEED)

    epoch_permutations = [
        rng.permutation(X_train.shape[1])
        for _ in range(EPOCHS)
    ]

    configurations = create_optimizer_configs()

    all_metrics = []
    all_histories = {}

    for config in configurations:

        metrics, history = train_one_optimizer(
            config,
            X_train,
            Y_train,
            X_val,
            Y_val,
            reference_model,
            epoch_permutations
        )

        all_metrics.append(metrics)
        all_histories[config["name"]] = history

        # Save each optimizer's history
        pd.DataFrame(history).to_csv(
            RESULT_DIR / (
                config["name"].lower().replace(" ", "_")
                + "_history.csv"
            ),
            index=False
        )


    comparison_df = pd.DataFrame(all_metrics)

    comparison_df.to_csv(
        RESULT_DIR / "optimizer_comparison.csv",
        index=False
    )

    print("\n========== OPTIMIZER COMPARISON ==========")

    print(
        comparison_df[
            [
                "optimizer",
                "final_val_loss",
                "final_val_accuracy",
                "parameter_updates",
                "training_seconds",
                "validation_loss_std_last_10_epochs"
            ]
        ].to_string(index=False)
    )

  
    plt.figure(figsize=(11, 6))

    for name, history in all_histories.items():

        plt.plot(
            history["epoch"],
            history["train_loss"],
            label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss Comparison of Six Optimizers")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "training_loss_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

 
    plt.figure(figsize=(11, 6))

    for name, history in all_histories.items():

        plt.plot(
            history["epoch"],
            history["val_loss"],
            label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.title("Validation Loss Comparison of Six Optimizers")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "validation_loss_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    

    plt.figure(figsize=(11, 6))

    for name, history in all_histories.items():

        plt.plot(
            history["epoch"],
            history["val_accuracy"],
            label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy Comparison of Six Optimizers")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "validation_accuracy_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    

    plt.figure(figsize=(10, 6))

    plt.bar(
        comparison_df["optimizer"],
        comparison_df["training_seconds"]
    )

    plt.xlabel("Optimizer")
    plt.ylabel("Training Time (seconds)")
    plt.title("Training Time Comparison")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "training_time_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

   

    plt.figure(figsize=(10, 6))

    plt.bar(
        comparison_df["optimizer"],
        comparison_df["final_val_accuracy"]
    )

    plt.xlabel("Optimizer")
    plt.ylabel("Validation Accuracy")
    plt.title("Final Validation Accuracy Comparison")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "final_validation_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n==========================================")
    print("TASK 6 OPTIMIZER EXPERIMENTS COMPLETED")
    print("==========================================")

    print("\nResults saved in:")
    print(RESULT_DIR)

    print("\nPlots saved in:")
    print(PLOT_DIR)




if __name__ == "__main__":
    run_experiments()
