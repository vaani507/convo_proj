
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw")

for filename in ["hindi-train.csv", "hindi-test.csv"]:

    df = pd.read_csv(
        DATA_PATH / filename,
        sep="\t",
        header=None,
        names=["category", "text"],
        encoding="utf-8"
    )

    missing = df[df["text"].isna() | (df["text"].fillna("").str.strip() == "")]

    print(f"\n{filename}")
    print("Total records:", len(df))
    print("Missing text records:", len(missing))

    if not missing.empty:
        print(missing[["category", "text"]].to_string())
        print("Row indices:", missing.index.tolist())
