import pandas as pd

from sentiment import baselines, data


def toy():
    pos = ["profits rise strongly", "record earnings beat", "shares surge on upgrade", "revenue growth accelerates"]
    neg = ["profits fall sharply", "huge loss reported", "shares plunge on downgrade", "revenue decline deepens"]
    neu = ["company holds annual meeting", "board schedules conference call", "results due next week", "firm names new office"]
    rows = []
    for i in range(40):
        for texts, label in ((pos, "positive"), (neg, "negative"), (neu, "neutral")):
            rows.append((f"{texts[i % 4]} variant {i}", label, "x"))
    df = data.add_key(pd.DataFrame(rows, columns=["text", "label", "source"]))
    return data.split(df, seed=0)


def test_every_baseline_learns_a_toy_problem():
    train, val, test = toy()
    for name in baselines.MODELS:
        res = baselines.evaluate(name, train, val, test, remove_stop_words=False)
        assert res["accuracy"] > 0.9, name


def test_stop_word_removal_changes_the_vocabulary():
    assert baselines.vectorizer(True).stop_words is not None
    assert baselines.vectorizer(False).stop_words is None
