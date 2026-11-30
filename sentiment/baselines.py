"""TF-IDF baselines, with the same vectoriser settings as the notebooks (10k features, 1-2 grams)."""
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

MODELS = {
    "linear_svm": lambda c: LinearSVC(C=c, dual="auto"),
    "logistic_regression": lambda c: LogisticRegression(C=c, max_iter=2000),
    "complement_nb": lambda c: ComplementNB(alpha=1.0 / c),
    "random_forest": lambda c: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
}
C_GRID = [0.1, 1.0, 10.0]


def vectorizer(stop_words: bool) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=10_000,
        ngram_range=(1, 2),
        stop_words=sorted(ENGLISH_STOP_WORDS) if stop_words else None,
    )


def evaluate(model_name: str, train, val, test, remove_stop_words: bool) -> dict:
    """Fit on train, pick C on val (when the model has one), report on test."""
    vec = vectorizer(remove_stop_words)
    x_train = vec.fit_transform(train["key"])
    x_val, x_test = vec.transform(val["key"]), vec.transform(test["key"])
    make = MODELS[model_name]
    grid = C_GRID if model_name != "random_forest" else [None]
    best, best_f1 = None, -1.0
    start = time.time()
    for c in grid:
        clf = make(c).fit(x_train, train["label"])
        f1 = f1_score(val["label"], clf.predict(x_val), average="macro")
        if f1 > best_f1:
            best, best_f1, best_c = clf, f1, c
    pred = best.predict(x_test)
    return {
        "accuracy": float(accuracy_score(test["label"], pred)),
        "macro_f1": float(f1_score(test["label"], pred, average="macro")),
        "val_macro_f1": float(best_f1),
        "C": best_c,
        "seconds": round(time.time() - start, 1),
    }
