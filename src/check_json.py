
import json
from pathlib import Path

json_path = Path("data/raw/bbc-hindi-news.json")

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Total JSON records:", len(data))

# Find records with missing or empty body
empty_records = []

for i, article in enumerate(data):

    body = article.get("body")

    if not body or not body.strip():
        empty_records.append({
            "index": i,
            "tag": article.get("tag"),
            "heading": article.get("heading"),
            "intro": article.get("intro"),
            "url": article.get("url")
        })

print("\nRecords with missing body:", len(empty_records))

for record in empty_records:
    print("\n", record)
