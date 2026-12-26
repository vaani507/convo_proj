
"""
TASK 4: TRADITIONAL MACHINE LEARNING
Hindi News Topic Classification

Classifiers:
1. K-Nearest Neighbors
2. Decision Tree
3. Random Forest
4. Multinomial Naive Bayes

Features:
1. Bag of Words
2. TF-IDF
3. Chi-square selected TF-IDF

Tuning: GridSearchCV with stratified cross-validation.
Selection: Validation Macro-F1.
Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC and timing.
"""

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)

warnings.filterwarnings("ignore")




PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULT_DIR = PROJECT_ROOT / "results" / "traditional_ml"
MODEL_DIR = RESULT_DIR / "models"
PLOT_DIR = RESULT_DIR / "plots"

for folder in [RESULT_DIR, MODEL_DIR, PLOT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)



def find_feature_file(filename):
   

    possible_locations = [
        PROJECT_ROOT / "data" / "features" / filename,
        PROJECT_ROOT / "notebook" / "data" / "features" / filename,
        PROJECT_ROOT / "notebook" / "outputs" / filename,
    ]

    for path in possible_locations:
        if path.exists():
            return path

   
    for folder_name in ["data", "notebook"]:
        search_folder = PROJECT_ROOT / folder_name

        if search_folder.exists():
            matches = list(search_folder.rglob(filename))

            if matches:
                return matches[0]

    searched = "\n".join(str(p) for p in possible_locations)

    raise FileNotFoundError(
        f"\nCould not find: {filename}\n"
        f"Project root: {PROJECT_ROOT}\n"
        f"Locations checked:\n{searched}\n\n"
        "Please check the feature filenames and folder location."
    )




def load_labels(filename):

    path = find_feature_file(filename)

    labels = pd.read_csv(path)

    if labels.empty:
        raise ValueError(f"Label file is empty: {path}")

   
    y = labels.iloc[:, 0].astype(str).to_numpy()

    print(f"Loaded {filename}: {len(y)} labels")

    return y




def load_features():

    print("\nLoading feature matrices...")

    y_train = load_labels("y_train.csv")
    y_val = load_labels("y_val.csv")
    y_test = load_labels("y_test.csv")

    representations = {}

    feature_names = {
        "BoW": "bow",
        "TFIDF": "tfidf",
        "Chi2": "chi"
    }

    for representation, suffix in feature_names.items():

        X_train_path = find_feature_file(
            f"X_train_{suffix}.npz"
        )

        X_val_path = find_feature_file(
            f"X_val_{suffix}.npz"
        )

        X_test_path = find_feature_file(
            f"X_test_{suffix}.npz"
        )

        X_train = load_npz(X_train_path)
        X_val = load_npz(X_val_path)
        X_test = load_npz(X_test_path)

        
        assert X_train.shape[0] == len(y_train), (
            f"{representation}: training row mismatch"
        )

        assert X_val.shape[0] == len(y_val), (
            f"{representation}: validation row mismatch"
        )

        assert X_test.shape[0] == len(y_test), (
            f"{representation}: test row mismatch"
        )

        representations[representation] = (
            X_train,
            X_val,
            X_test
        )

        print(
            f"\n{representation}:"
            f"\n  Train: {X_train.shape}"
            f"\n  Validation: {X_val.shape}"
            f"\n  Test: {X_test.shape}"
        )

    print("\nAll feature matrices loaded successfully.")

    return representations, y_train, y_val, y_test


def get_models():

    models = {

        "KNN": (
            KNeighborsClassifier(
                algorithm="brute",
                n_jobs=-1
            ),

            {
                "n_neighbors": [3, 5, 7],
                "weights": ["uniform", "distance"],
                "metric": ["cosine", "euclidean"]
            }
        ),

        "DecisionTree": (
            DecisionTreeClassifier(
                random_state=42
            ),

            {
                "max_depth": [None, 30, 60],
                "min_samples_leaf": [1, 2, 5],
                "class_weight": [None, "balanced"]
            }
        ),

        "RandomForest": (
            RandomForestClassifier(
                random_state=42,
                n_jobs=-1
            ),

            {
                "n_estimators": [100, 200],
                "max_depth": [None, 40],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt"],
                "class_weight": ["balanced", "balanced_subsample"]
            }
        ),

        "NaiveBayes": (
            MultinomialNB(),

            {
                "alpha": [0.1, 0.5, 1.0, 2.0]
            }
        )
    }

    return models




def evaluate_model(model, X, y_true):

    start_time = time.perf_counter()

    predictions = model.predict(X)

    inference_time = time.perf_counter() - start_time

    metrics = {

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "precision_macro": precision_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),

        "f1_weighted": f1_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0
        ),

        "inference_seconds": inference_time
    }

   
    try:

        probabilities = model.predict_proba(X)

        metrics["roc_auc_macro_ovr"] = roc_auc_score(
            y_true,
            probabilities,
            labels=model.classes_,
            multi_class="ovr",
            average="macro"
        )

    except (ValueError, AttributeError):
        metrics["roc_auc_macro_ovr"] = np.nan

    return metrics, predictions



def save_confusion_matrix(y_true, predictions, classes, name):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=classes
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

    ax.set_title(f"Confusion Matrix - {name}")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"confusion_matrix_{name}.png",
        dpi=300
    )

    plt.close()



def run_experiments():

    representations, y_train, y_val, y_test = load_features()

    models = get_models()

    
    class_counts = pd.Series(y_train).value_counts()

    minimum_class_count = int(class_counts.min())

    n_splits = min(3, minimum_class_count)

    if n_splits < 2:
        raise ValueError(
            "At least two training examples per class are required "
            "for stratified cross-validation."
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    results = []

    best_model_info = None
    best_validation_f1 = -1

    print("\nStarting traditional ML experiments...")
    print(f"Cross-validation folds: {n_splits}")


    for representation_name, data in representations.items():

        X_train, X_val, X_test = data

        print("\n" + "=" * 65)
        print(f"FEATURE REPRESENTATION: {representation_name}")
        print("=" * 65)

      

        for model_name, (base_model, param_grid) in models.items():

            experiment_name = (
                f"{representation_name}_{model_name}"
            )

            print("\n" + "-" * 55)
            print(f"Experiment: {experiment_name}")
            print("-" * 55)


            grid = GridSearchCV(
                estimator=clone(base_model),
                param_grid=param_grid,
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
                verbose=0
            )

            start_time = time.perf_counter()

            grid.fit(X_train, y_train)

            training_time = (
                time.perf_counter() - start_time
            )

            best_model = grid.best_estimator_

            print("Best parameters:", grid.best_params_)

            print(
                "Best CV Macro-F1:",
                round(grid.best_score_, 4)
            )


            val_metrics, val_predictions = evaluate_model(
                best_model,
                X_val,
                y_val
            )

            print(
                "Validation Accuracy:",
                round(val_metrics["accuracy"], 4)
            )

            print(
                "Validation Macro-F1:",
                round(val_metrics["f1_macro"], 4)
            )


            test_metrics, test_predictions = evaluate_model(
                best_model,
                X_test,
                y_test
            )

            print(
                "Test Accuracy:",
                round(test_metrics["accuracy"], 4)
            )

            print(
                "Test Macro-F1:",
                round(test_metrics["f1_macro"], 4)
            )

       

            model_path = (
                MODEL_DIR / f"{experiment_name}.joblib"
            )

            joblib.dump(best_model, model_path)

         

            errors = pd.DataFrame({
                "actual": y_test,
                "predicted": test_predictions
            })

            errors = errors[
                errors["actual"] != errors["predicted"]
            ]

            errors.to_csv(
                RESULT_DIR / f"errors_{experiment_name}.csv",
                index=False
            )

            

            save_confusion_matrix(
                y_test,
                test_predictions,
                np.unique(
                    np.concatenate([y_train, y_val, y_test])
                ),
                experiment_name
            )

     

            result = {

                "representation": representation_name,

                "model": model_name,

                "best_parameters": str(grid.best_params_),

                "best_cv_macro_f1": grid.best_score_,

                "training_seconds": training_time,

                "validation_accuracy": val_metrics["accuracy"],

                "validation_precision_macro": val_metrics["precision_macro"],

                "validation_recall_macro": val_metrics["recall_macro"],

                "validation_macro_f1": val_metrics["f1_macro"],

                "validation_weighted_f1": val_metrics["f1_weighted"],

                "test_accuracy": test_metrics["accuracy"],

                "test_precision_macro": test_metrics["precision_macro"],

                "test_recall_macro": test_metrics["recall_macro"],

                "test_macro_f1": test_metrics["f1_macro"],

                "test_weighted_f1": test_metrics["f1_weighted"],

                "test_roc_auc_macro_ovr": test_metrics["roc_auc_macro_ovr"],

                "inference_seconds": test_metrics["inference_seconds"]
            }

            results.append(result)


            if val_metrics["f1_macro"] > best_validation_f1:

                best_validation_f1 = val_metrics["f1_macro"]

                best_model_info = {
                    "name": experiment_name,
                    "model": best_model,
                    "predictions": test_predictions
                }

            print("Model saved:", model_path)



    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="validation_macro_f1",
        ascending=False
    )

    results_df.to_csv(
        RESULT_DIR / "traditional_ml_comparison.csv",
        index=False
    )

    print("\nComparison table saved.")

    

    if best_model_info is not None:

        joblib.dump(
            best_model_info["model"],
            RESULT_DIR / "best_traditional_ml_model.joblib"
        )

        print("\nBest model:", best_model_info["name"])

        print(
            "Best validation Macro-F1:",
            round(best_validation_f1, 4)
        )

   
    pivot = results_df.pivot(
        index="model",
        columns="representation",
        values="validation_macro_f1"
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "Traditional ML - Validation Macro-F1 Comparison"
    )

    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Classifier")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "validation_macro_f1_comparison.png",
        dpi=300
    )

    plt.close()



    pivot_test = results_df.pivot(
        index="model",
        columns="representation",
        values="test_macro_f1"
    )

    ax = pivot_test.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "Traditional ML - Test Macro-F1 Comparison"
    )

    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Classifier")
    ax.set_ylim(0, 1)

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "test_macro_f1_comparison.png",
        dpi=300
    )

    plt.close()

    

    time_pivot = results_df.pivot(
        index="model",
        columns="representation",
        values="training_seconds"
    )

    ax = time_pivot.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title(
        "Traditional ML - Training Time Comparison"
    )

    ax.set_ylabel("Training Time (seconds)")
    ax.set_xlabel("Classifier")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "training_time_comparison.png",
        dpi=300
    )

    plt.close()

  

    print("\n" + "=" * 65)
    print("TRADITIONAL ML EXPERIMENTS COMPLETED")
    print("=" * 65)

    print("\nModels ranked by validation Macro-F1:\n")

    print(
        results_df[
            [
                "representation",
                "model",
                "validation_macro_f1",
                "test_macro_f1",
                "training_seconds"
            ]
        ].to_string(index=False)
    )

    print("\nResults saved in:")
    print(RESULT_DIR)



if __name__ == "__main__":

    run_experiments()
