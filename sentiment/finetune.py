"""
Optional: fine-tune a transformer on the same splits as the baselines.

    pip install -r requirements-transformers.txt
    python -m sentiment.finetune --model distilbert-base-uncased --protocol dedup --epochs 2

`--protocol random` reproduces the notebooks' split (duplicates across train and test),
`--protocol dedup` removes duplicates before splitting. Use `--max-train` and `--max-test`
for a quick check on a laptop; a full run wants a GPU.
Writes results/finetune_<model>_<protocol>.json.
"""
import argparse
import json
import os

import numpy as np

from . import data

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--protocol", choices=["random", "dedup"], default="dedup")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-train", type=int)
    ap.add_argument("--max-test", type=int)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    raw = data.add_key(data.load_raw())
    frame = raw if args.protocol == "random" else data.deduplicate(raw)[0]
    train, val, test = data.split(frame, args.seed)
    leak = data.overlap(train, test)
    if args.max_train:
        train = train.sample(min(args.max_train, len(train)), random_state=args.seed)
    if args.max_test:
        test = test.sample(min(args.max_test, len(test)), random_state=args.seed)

    label2id = {l: i for i, l in enumerate(data.LABELS)}
    tok = AutoTokenizer.from_pretrained(args.model)

    def prep(df):
        ds = Dataset.from_dict({"text": df["key"].tolist(), "labels": [label2id[l] for l in df["label"]]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=96), batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=dict(enumerate(data.LABELS)), label2id=label2id
    )
    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "_checkpoints"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=64,
        learning_rate=args.lr, weight_decay=0.01, eval_strategy="no", save_strategy="no",
        report_to=[], seed=args.seed, logging_steps=50,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=prep(train), data_collator=DataCollatorWithPadding(tok))
    trainer.train()
    out = trainer.predict(prep(test))
    pred = out.predictions.argmax(-1)
    gold = np.array([label2id[l] for l in test["label"]])
    result = {
        "model": args.model, "protocol": args.protocol, "seed": args.seed, "epochs": args.epochs,
        "train_rows": len(train), "test_rows": len(test), "test_texts_seen_in_train": leak,
        "accuracy": float(accuracy_score(gold, pred)), "macro_f1": float(f1_score(gold, pred, average="macro")),
        "device": "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"finetune_{args.model.replace('/', '_')}_{args.protocol}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
