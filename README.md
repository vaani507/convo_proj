# Hindi News Topic Classification

## Project Overview

This project focuses on processing and classifying Hindi news articles into their respective topics using Natural Language Processing (NLP) and Machine Learning techniques.

It covers data collection and validation, exploratory data analysis, Hindi text preprocessing, feature extraction, traditional machine learning classification, and a Deep Neural Network implemented from scratch using NumPy. Different optimization algorithms are also implemented and compared to study their impact on model convergence and classification performance.

## Project Layout

```text
convo_proj/
│
├── data/
│   ├── raw/                         # Original datasets (not tracked by Git)
│   ├── processed/                   # Cleaned and preprocessed datasets
│   └── stopwords_hi.txt             # Hindi stopwords
│
├── notebook/
│   ├── data_explore.ipynb            # Exploratory data analysis
│   ├── feature_extraction.ipynb      # Feature extraction and dimensionality reduction
│   │
│   └── data/
│       └── features/
│           ├── X_train_svd.npy
│           ├── X_val_svd.npy
│           ├── X_test_svd.npy
│           ├── y_train.csv
│           ├── y_val.csv
│           └── y_test.csv
│
├── src/
│   ├── data_collection.py
│   ├── data_validation.py
│   ├── check_consistency.py
│   ├── check_json.py
│   ├── preprocessing.py
│   ├── traditional_ml.py             # Traditional ML models
│   ├── evaluation.py                 # Model evaluation utilities
│   ├── dnn.py                        # NumPy-based DNN implementation
│   └── optimizers.py                 # Optimization algorithms
│
├── results/
│   ├── traditional_ml/
│   │   ├── plots/
│   │   ├── traditional_ml_comparison.csv
│   │   └── error analysis CSV files
│   │
│   ├── dnn/
│   │   ├── plots/
│   │   ├── dnn_metrics.csv
│   │   ├── training_history.csv
│   │   ├── classification_report.txt
│   │   └── dnn_misclassified_samples.csv
│   │
│   └── optimizer_comparison/
│       ├── plots/
│       ├── optimizer_comparison.csv
│       └── individual optimizer history CSV files
│
├── train_dnn.py
├── train_optimizers.py
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The layout shows the main project files and generated outputs. Some locally generated model artifacts, such as `.npz` and `.joblib` files, are excluded from Git.*

## Directory Descriptions

- `data/raw/` – Original Hindi news datasets.
- `data/processed/` – Cleaned and preprocessed datasets generated during preprocessing.
- `notebook/` – Jupyter notebooks for data exploration and feature extraction.
- `notebook/data/features/` – Numerical feature representations and labels used for model training.
- `src/` – Source code for data validation, preprocessing, traditional ML, DNN implementation, evaluation and optimization algorithms.
- `results/traditional_ml/` – Traditional machine learning evaluation results and visualizations.
- `results/dnn/` – DNN metrics, training history, classification report and visualizations.
- `results/optimizer_comparison/` – Comparison results and visualizations for six optimization algorithms.

## Setup

Use Python 3.12 and run commands from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Input Data

The raw datasets are not included in the repository. Obtain them from their authorized source and place these files under `data/raw/`:

- `hindi-train.csv`
- `hindi-test.csv`
- `bbc-hindi-news.json` (used by the CSV/JSON comparison scripts)

The CSV files are tab-separated and are read as two columns: `category` and `text`. The JSON comparison expects records with `tag` and `body` fields.

Dataset source: [BBC Hindi v0.1 – GitHub](https://github.com/NirantK/hindi2vec/releases/tag/bbc-hindi-v0.1)

Check the original dataset's license and terms before redistributing it.

## Workflow

Run commands from the repository root. In VS Code, select the project's Python environment as the notebook kernel.

### 1. Validate and Inspect Data

The following scripts inspect the input datasets and check data quality:

```powershell
python src/data_validation.py
python src/check_consistency.py
python src/check_json.py
python src/data_collection.py
```

### 2. Explore and Clean

Run `notebook/data_explore.ipynb`.

It checks missing values and duplicate records, visualizes category and article-length distributions, and generates:

- `data/processed/train_clean.csv`
- `data/processed/test_clean.csv`

### 3. Preprocess Text

Run:

```powershell
python src/preprocessing.py
```

This normalizes Hindi text, tokenizes it using Indic NLP Library, removes punctuation and symbols, and filters Hindi stopwords.

It generates:

- `data/processed/train_preprocessed.csv`
- `data/processed/test_preprocessed.csv`

### 4. Extract Features

Run `notebook/feature_extraction.ipynb`.

The notebook creates a stratified validation split and demonstrates:

- Bag-of-Words
- TF-IDF
- Truncated SVD
- Chi-square feature selection

The generated feature representations are stored under `notebook/data/features/`.

## Model Training and Evaluation

### 1. Traditional Machine Learning

Traditional machine learning models are implemented and evaluated for Hindi news topic classification.

Implemented models:

- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Multinomial Naive Bayes
- Linear Support Vector Machine (additional model)

Different feature representations are explored to compare classification performance. Cross-validation is used for model evaluation and tuning.

Implementation and training script: `src/traditional_ml.py`

Results are stored in `results/traditional_ml/`, including model comparison CSV files, error analysis and confusion matrix visualizations.

### 2. Deep Neural Network from Scratch

A fully connected Deep Neural Network is implemented using NumPy without relying on deep learning frameworks such as TensorFlow, PyTorch or Keras.

The implementation includes:

- Random, Xavier and He weight initialization.
- Sigmoid, Tanh, ReLU and Leaky ReLU activation functions.
- Softmax output layer and categorical cross-entropy loss.
- Forward propagation and backpropagation.
- Mini-batch training.
- Training and validation performance tracking.

Implementation: `src/dnn.py`

Training script: `train_dnn.py`

Results are stored in `results/dnn/`, including:

- Training metrics and history.
- Classification report.
- Misclassified samples.
- Loss curve.
- Accuracy curve.
- Confusion matrix.

### 3. Optimization Algorithms

Six optimization algorithms are implemented and compared:

1. Batch Gradient Descent
2. Stochastic Gradient Descent (SGD)
3. Mini-Batch Gradient Descent
4. Momentum
5. RMSProp
6. Adam

Implementation: `src/optimizers.py`

Training and comparison script: `train_optimizers.py`

The comparison considers:

- Training and validation loss.
- Training and validation accuracy.
- Number of parameter updates.
- Training time.
- Validation loss stability.

Results are stored in `results/optimizer_comparison/`, including individual optimizer histories, a consolidated comparison CSV and performance plots.

## Results and Visualizations

The `results/` directory contains generated outputs from model training and evaluation.

| Directory | Contents |
|---|---|
| `results/traditional_ml/` | Model comparison, error analysis and confusion matrix plots |
| `results/dnn/` | DNN metrics, training history, classification report and performance plots |
| `results/optimizer_comparison/` | Optimizer histories, comparison metrics and performance plots |

## Running the Model Training Scripts

After completing preprocessing and feature extraction, run the following commands from the repository root:

**Traditional Machine Learning**

```powershell
python src/traditional_ml.py
```

**NumPy-based Deep Neural Network**

```powershell
python train_dnn.py
```

**Optimizer Comparison**

```powershell
python train_optimizers.py
```

The generated evaluation outputs, training histories and visualizations are saved in the corresponding folders under `results/`.

## Git and Generated Files

The repository tracks source code, notebooks, processed datasets, feature arrays, result CSV files and useful PNG visualizations.

The following are excluded through `.gitignore`:

- Raw datasets.
- Python virtual environments and cache files.
- Generated model binaries such as `.npz` and `.joblib` files.
- Temporary files and logs.S