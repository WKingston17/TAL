"""
Data for the financial sentiment experiment.

Two public sources, as in the original notebooks:
  - zeroshot/twitter-financial-news-sentiment (tweets, train + validation)
  - FinGPT/fingpt-sentiment-train (tweets, news headlines, FiQA; contains repeated rows)

Labels are reduced to negative / neutral / positive.
"""
import re
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]
TWITTER_LABELS = {0: "negative", 1: "positive", 2: "neutral"}  # as in the dataset card


def simplify_label(text: str) -> str:
    """'moderately positive', 'strong negative', ... -> positive / negative; anything else neutral."""
    t = text.lower()
    if "positive" in t:
        return "positive"
    if "negative" in t:
        return "negative"
    return "neutral"


def normalize(text: str) -> str:
    """Same cleaning as the notebooks: drop links, mentions and punctuation, lowercase."""
    text = re.sub(r"http\S+|@\w+|[^a-zA-Z0-9\s]", " ", str(text))
    return re.sub(r"\s+", " ", text).lower().strip()


def load_raw() -> pd.DataFrame:
    """Download (cached by Hugging Face) and merge the two sources. Columns: text, label, source."""
    from datasets import load_dataset

    tw = load_dataset("zeroshot/twitter-financial-news-sentiment")
    df1 = pd.concat([tw["train"].to_pandas(), tw["validation"].to_pandas()], ignore_index=True)
    df1 = pd.DataFrame({"text": df1["text"], "label": df1["label"].map(TWITTER_LABELS), "source": "twitter"})

    fg = load_dataset("FinGPT/fingpt-sentiment-train", split="train").to_pandas()
    df2 = pd.DataFrame(
        {"text": fg["input"], "label": fg["output"].map(simplify_label), "source": "fingpt"}
    )
    return pd.concat([df1, df2], ignore_index=True)


def add_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["key"] = df["text"].map(normalize)
    return df[df["key"].str.len() > 0].reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    One row per normalised text. A text that appears with different labels is
    dropped entirely, since there is no way to tell which label is right.
    """
    n_before = len(df)
    labels_per_key = df.groupby("key")["label"].nunique()
    conflicting = set(labels_per_key[labels_per_key > 1].index)
    out = df[~df["key"].isin(conflicting)].drop_duplicates("key").reset_index(drop=True)
    stats = {
        "rows_before": n_before,
        "unique_texts": int(labels_per_key.shape[0]),
        "conflicting_texts_dropped": len(conflicting),
        "rows_after": len(out),
    }
    return out, stats


def split(df: pd.DataFrame, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70 / 10 / 20 split, the proportions used in the notebooks."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=2 / 3, stratify=rest["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def overlap(train: pd.DataFrame, other: pd.DataFrame) -> float:
    """Share of rows of `other` whose normalised text also appears in `train`."""
    seen = set(train["key"])
    return float(other["key"].isin(seen).mean())
