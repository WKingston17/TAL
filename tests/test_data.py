import pandas as pd
import pytest

from sentiment import data


def frame(rows):
    return data.add_key(pd.DataFrame(rows, columns=["text", "label", "source"]))


def test_simplify_label():
    assert data.simplify_label("moderately positive") == "positive"
    assert data.simplify_label("strong negative") == "negative"
    assert data.simplify_label("neutral") == "neutral"
    assert data.simplify_label("mildly negative") == "negative"


def test_twitter_label_mapping_matches_dataset_card():
    assert data.TWITTER_LABELS == {0: "negative", 1: "positive", 2: "neutral"}


def test_normalize_drops_links_mentions_and_punctuation():
    assert data.normalize("$AAPL up 5%! @bob https://t.co/x") == "aapl up 5"


def test_deduplicate_collapses_repeats_and_drops_conflicts():
    df = frame([
        ("Stocks rally.", "positive", "a"),
        ("stocks   rally!!", "positive", "b"),  # same text after normalisation
        ("Profit warning", "negative", "a"),
        ("profit warning", "positive", "b"),    # same text, other label: dropped
        ("Quiet session", "neutral", "a"),
    ])
    out, stats = data.deduplicate(df)
    assert sorted(out["key"]) == ["quiet session", "stocks rally"]
    assert stats["conflicting_texts_dropped"] == 1
    assert stats["rows_before"] == 5 and stats["rows_after"] == 2


def make_rows(n_unique=300, repeats=4):
    labels = ["negative", "neutral", "positive"]
    rows = []
    for i in range(n_unique):
        for _ in range(repeats):
            rows.append((f"headline number {i} about markets", labels[i % 3], "x"))
    return frame(rows)


def test_split_proportions_and_stratification():
    df, _ = data.deduplicate(make_rows())
    train, val, test = data.split(df, seed=0)
    n = len(df)
    assert abs(len(train) / n - 0.7) < 0.02 and abs(len(val) / n - 0.1) < 0.02 and abs(len(test) / n - 0.2) < 0.02
    assert set(train["label"]) == set(test["label"]) == set(data.LABELS)


def test_random_split_of_repeated_rows_leaks_and_dedup_does_not():
    raw = make_rows()
    train, _, test = data.split(raw, seed=0)
    assert data.overlap(train, test) > 0.8
    unique, _ = data.deduplicate(raw)
    train, _, test = data.split(unique, seed=0)
    assert data.overlap(train, test) == 0.0


def test_split_is_reproducible():
    df, _ = data.deduplicate(make_rows())
    a = data.split(df, seed=3)[2]["key"].tolist()
    b = data.split(df, seed=3)[2]["key"].tolist()
    assert a == b
