
import pandas as pd
import json

# Load CSV files
train = pd.read_csv(
    "data/raw/hindi-train.csv",
    sep="\t",
    header=None,
    names=["category", "text"]
)

test = pd.read_csv(
    "data/raw/hindi-test.csv",
    sep="\t",
    header=None,
    names=["category", "text"]
)

# Load JSON
with open("data/raw/bbc-hindi-news.json", encoding="utf-8") as f:
    articles = json.load(f)

# Combine CSV records for comparison
csv_data = pd.concat([train, test], ignore_index=True)

print("CSV records:", len(csv_data))
print("JSON records:", len(articles))

# Compare category distributions
csv_counts = csv_data["category"].value_counts().sort_index()
json_counts = pd.Series(
    [a.get("tag") for a in articles]
).value_counts().sort_index()

print("\nCSV category counts:")
print(csv_counts)

print("\nJSON category counts:")
print(json_counts)

print("\nCategory counts equal:",
      csv_counts.equals(json_counts))
