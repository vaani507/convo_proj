import pandas as pd
import unicodedata
import re
import os

from indicnlp.tokenize import indic_tokenize

# Load Hindi stopwords
with open(
    "data/stopwords_hi.txt",
    "r",
    encoding="utf-8"
) as f:
    hindi_stopwords = set(
        word.strip() for word in f if word.strip()
    )


def normalize_text(text):

    text = unicodedata.normalize("NFC", str(text))

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_text(text):

    text = normalize_text(text)

    # Hindi tokenization
    tokens = indic_tokenize.trivial_tokenize(
        text, lang="hi"
    )

    cleaned_tokens = []

    for word in tokens:

        # Remove punctuation and symbols
        word = "".join(
            char for char in word
            if unicodedata.category(char)[0] in ("L", "M", "N")
        )
        if not word:
            continue

        # Remove stopwords
        if word not in hindi_stopwords:
            cleaned_tokens.append(word)

    return " ".join(cleaned_tokens)


if __name__ == "__main__":

    train = pd.read_csv(
        "data/processed/train_clean.csv"
    )

    test = pd.read_csv(
        "data/processed/test_clean.csv"
    )

    train["processed_text"] = train["text"].apply(
        preprocess_text
    )

    test["processed_text"] = test["text"].apply(
        preprocess_text
    )

    train.to_csv(
        "data/processed/train_preprocessed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    test.to_csv(
        "data/processed/test_preprocessed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Preprocessing completed!")
    print(train[["text", "processed_text"]].head(3))