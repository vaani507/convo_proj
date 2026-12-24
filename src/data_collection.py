import pandas as pd
import json

# Read tab-separated files
train = pd.read_csv(
    "data/raw/hindi-train.csv",
    sep="\t",
    header=None,
    names=["category", "text"],
    quotechar='"',
    engine="python"
)

test = pd.read_csv(
    "data/raw/hindi-test.csv",
    sep="\t",
    header=None,
    names=["category", "text"],
    quotechar='"',
    engine="python"
)

# Load JSON
with open(
    "data/raw/bbc-hindi-news.json",
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)

print("TRAIN:", train.shape)
print("TEST:", test.shape)
print("JSON:", len(data))

print("\nTRAIN COLUMNS:")
print(train.columns.tolist())

print("\nTRAIN SAMPLE:")
print(train.head(3))

print("\nTEST SAMPLE:")
print(test.head(3))

print("\nTRAIN CATEGORIES:")
print(train["category"].value_counts())

print("\nTEST CATEGORIES:")
print(test["category"].value_counts())

print("\nMissing values:")
print("Train:\n", train.isnull().sum())
print("Test:\n", test.isnull().sum())

# Remove rows with missing text for comparison
train_clean = train.dropna(subset=["text"])
test_clean = test.dropna(subset=["text"])

# Combine CSV datasets
combined = pd.concat(
    [train_clean, test_clean],
    ignore_index=True
)

# Convert JSON to DataFrame
json_df = pd.DataFrame(data)

# Compare category and article text
csv_pairs = set(
    zip(combined["category"], combined["text"])
)

json_pairs = set(
    zip(json_df["tag"], json_df["body"])
)

print("\nCONSISTENCY CHECK")

print("CSV unique records:", len(csv_pairs))
print("JSON unique records:", len(json_pairs))

print("Common records:", len(csv_pairs & json_pairs))
print("CSV only:", len(csv_pairs - json_pairs))
print("JSON only:", len(json_pairs - csv_pairs))

print("\nCSV CATEGORY COUNTS")
print(combined["category"].value_counts().sort_index())

print("\nJSON CATEGORY COUNTS")
print(json_df["tag"].value_counts().sort_index())

import re
import unicodedata

def normalize_for_comparison(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

csv_pairs_normalized = set(
    (
        category,
        normalize_for_comparison(text)
    )
    for category, text in zip(
        combined["category"], combined["text"]
    )
)

json_pairs_normalized = set(
    (
        category,
        normalize_for_comparison(text)
    )
    for category, text in zip(
        json_df["tag"], json_df["body"]
    )
)

print("\nNORMALIZED COMPARISON")
print("Common:", len(csv_pairs_normalized & json_pairs_normalized))
print("CSV only:", len(csv_pairs_normalized - json_pairs_normalized))
print("JSON only:", len(json_pairs_normalized - csv_pairs_normalized))

csv_only = csv_pairs_normalized - json_pairs_normalized
json_only = json_pairs_normalized - csv_pairs_normalized

print("\nCSV ONLY SAMPLE:")
for item in list(csv_only)[:3]:
    print(item[0], item[1][:200], "\n")

print("\nJSON ONLY SAMPLE:")
for item in list(json_only)[:3]:
    print(item[0], item[1][:200], "\n")