"""
Run the baseline study:

    python -m sentiment.run                # all models, 3 seeds
    python -m sentiment.run --seeds 0 --models linear_svm   # quick

Writes results/metrics.json and results/RESULTS.md.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from . import baselines, data

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=list(baselines.MODELS))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = data.add_key(data.load_raw())
    unique, dedup_stats = data.deduplicate(raw)
    per_source = {
        s: {"rows": int((raw.source == s).sum()), "unique_texts": int(raw[raw.source == s]["key"].nunique())}
        for s in ("twitter", "fingpt")
    }
    tw_keys = set(raw[raw.source == "twitter"]["key"])
    fg_keys = set(raw[raw.source == "fingpt"]["key"])
    dataset = {
        **dedup_stats,
        "per_source": per_source,
        "texts_in_both_sources": len(tw_keys & fg_keys),
        "label_counts_raw": raw["label"].value_counts().to_dict(),
        "label_counts_deduplicated": unique["label"].value_counts().to_dict(),
    }

    rows = []
    for seed in args.seeds:
        for protocol, frame in (("random split of rows (as in the notebooks)", raw), ("deduplicated, then split", unique)):
            train, val, test = data.split(frame, seed)
            leak = data.overlap(train, test)
            for stop in (False, True):
                for name in args.models:
                    res = baselines.evaluate(name, train, val, test, remove_stop_words=stop)
                    rows.append({"protocol": protocol, "stop_words_removed": stop, "model": name, "seed": seed,
                                 "test_rows": len(test), "test_texts_seen_in_train": leak, **res})
                    print(f"seed={seed} {protocol[:12]:12s} stop={stop!s:5} {name:20s} "
                          f"acc={res['accuracy']:.3f} f1={res['macro_f1']:.3f} leak={leak:.2f}", flush=True)

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": dataset, "runs": rows, "seeds": args.seeds}, f, indent=2)
    write_markdown(args.out, dataset, rows, args.seeds)


def write_markdown(out, dataset, rows, seeds):
    df = pd.DataFrame(rows)
    lines = ["# Results", "", f"Seeds: {seeds}. Test set = 20 % of the rows. Mean ± standard deviation over seeds.", ""]
    g = df.groupby(["protocol", "stop_words_removed", "model"]).agg(
        acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"), leak=("test_texts_seen_in_train", "mean"),
    ).reset_index()
    for protocol in g["protocol"].unique():
        lines += [f"## {protocol}", "", "| Model | Stop words removed | Accuracy | Macro F1 | Test texts also in train |", "|---|---|---|---|---|"]
        for _, r in g[g["protocol"] == protocol].iterrows():
            sd = lambda v: 0.0 if np.isnan(v) else v
            lines.append(f"| {r['model']} | {'yes' if r['stop_words_removed'] else 'no'} | "
                         f"{r['acc']:.3f} ± {sd(r['acc_sd']):.3f} | {r['f1']:.3f} ± {sd(r['f1_sd']):.3f} | {r['leak']:.1%} |")
        lines.append("")
    with open(os.path.join(out, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
