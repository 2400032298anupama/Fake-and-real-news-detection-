"""
preprocess.py
Loads Fake.csv and True.csv, cleans text, and creates a train/test split
saved to data/processed_train.csv and data/processed_test.csv.
"""

import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = "data"


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation/extra whitespace."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\[.*?\]", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_label(fake_path: str, true_path: str) -> pd.DataFrame:
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 0  # 0 = fake
    true_df["label"] = 1  # 1 = real

    df = pd.concat([fake_df, true_df], ignore_index=True)

    # combine title + text if both columns exist
    if "title" in df.columns and "text" in df.columns:
        df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    elif "text" in df.columns:
        df["content"] = df["text"].fillna("")
    else:
        raise ValueError("Expected a 'text' (and optionally 'title') column.")

    df = df[["content", "label"]].dropna()
    df["content"] = df["content"].apply(clean_text)
    df = df[df["content"].str.len() > 0]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


def main():
    df = load_and_label(f"{DATA_DIR}/Fake.csv", f"{DATA_DIR}/True.csv")
    print(f"Loaded {len(df)} articles. Label distribution:\n{df['label'].value_counts()}")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    train_df.to_csv(f"{DATA_DIR}/processed_train.csv", index=False)
    test_df.to_csv(f"{DATA_DIR}/processed_test.csv", index=False)
    print(f"Saved {len(train_df)} train rows and {len(test_df)} test rows to {DATA_DIR}/")


if __name__ == "__main__":
    main()
