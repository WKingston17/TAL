# TAL: financial text classification, redone so it can be checked

[Français](README.fr.md)

This repository started as a student project on natural language processing for finance: sentiment analysis of financial news and tweets, and named entity recognition, done in Jupyter notebooks (April 2025). The notebooks are still here, untouched, in `Notebook/`.

The earlier README described a Flask web application. There is none in this repository. What there is: eight notebooks and, now, a small reproducible experiment on the sentiment part. That experiment is the reason for this rewrite, because re-running the notebooks' data pipeline showed that their headline numbers do not mean what they seem to.

## The finding

The sentiment notebooks merge two public datasets and split the rows at random. The merged data has **88,682 rows but only 32,424 distinct texts**: the FinGPT collection repeats its rows, and 9,409 of the 11,739 distinct tweets of the Twitter dataset are also inside the FinGPT collection. After a random split, **76 % of the test rows have an exact copy in the training set**. A model that memorises scores well.

Same models, same features, two protocols (mean over 3 seeds, 20 % test set):

| Model (TF-IDF, 1-2 grams) | Random split of rows (as in the notebooks) | Deduplicated, then split |
|---|---|---|
| Linear SVM | 0.901 accuracy / 0.895 macro F1 | 0.710 / 0.700 |
| Logistic regression | 0.898 / 0.892 | 0.720 / 0.709 |
| Random forest | 0.909 / 0.899 | 0.669 / 0.617 |
| Complement naive Bayes | 0.791 / 0.784 | 0.694 / 0.687 |
| *Always predict the largest class* | not run | about 0.40 (positive is 39.7 % of the deduplicated texts) |
| DistilBERT fine-tuning (`sentiment.finetune`) | not run | not measured, see below |

The first column reproduces the notebooks (SVM 0.900 and Random Forest 0.911 in the notebook with stop words). The second is what the models can do on text they have not seen. The random forest loses the most, which is what memorisation looks like.

What follows from it:

1. The 0.94 to 0.95 accuracies stored in the notebooks for fine-tuned FinBERT, BERT and DistilBERT were measured on the leaky split. I did not re-run them. They should be read as an upper bound, not as expected performance.
2. On the deduplicated data, simple linear models are at about 0.71 to 0.72 accuracy. That is the number to beat.
3. Removing stop words does not help: it costs about one point for the linear models and does nothing for the random forest (full table in `results/RESULTS.md`). The two original notebooks cannot show this, because they use different data and different test sets.
4. Everything here compares tweets and headlines labelled by different people with different guidelines. I did not study how a model trained on one source does on the other, and that is the more interesting question.

## Reproduce

```bash
make setup        # .venv with pinned requirements
make test         # unit tests, no network
make baselines    # downloads the two datasets from Hugging Face, runs everything (about an hour on a laptop CPU, mostly the random forests)
```

`python -m sentiment.run --seeds 0 --models linear_svm` gives a one-minute check. Outputs: `results/metrics.json` (every run) and `results/RESULTS.md` (tables).

Optional transformer run:

```bash
pip install -r requirements-transformers.txt
python -m sentiment.finetune --model distilbert-base-uncased --protocol dedup --epochs 2
```

`--protocol random` uses the notebooks' split. I have **no transformer result to report**. The script runs (a smoke test on 2,000 training rows and 1,000 test rows for one epoch on an Apple GPU gave 0.67 accuracy, which only shows that it works), but a full DistilBERT run started to crawl on my laptop and I stopped it. It wants a real GPU. So the notebooks' FinBERT, BERT and DistilBERT numbers remain unchecked.

## How the experiment is built

```mermaid
flowchart LR
    A[twitter-financial-news-sentiment<br/>11,924 rows] --> M[merge, 3 labels]
    B[fingpt-sentiment-train<br/>76,758 rows] --> M
    M --> N[normalise text<br/>drop links, mentions, punctuation]
    N --> R[random split of rows<br/>as in the notebooks]
    N --> D[deduplicate<br/>drop texts with conflicting labels]
    D --> S[stratified split 70/10/20]
    R --> T[TF-IDF baselines or fine-tuning]
    S --> T
    T --> E[macro F1, accuracy, overlap test to train]
```

- `sentiment/data.py`: loading, label mapping, normalisation, deduplication, split, overlap measure.
- `sentiment/baselines.py`: TF-IDF (10,000 features, 1-2 grams) with a linear SVM, logistic regression, complement naive Bayes and a random forest. The regularisation `C` is chosen on the validation split.
- `sentiment/run.py`: the study. `sentiment/finetune.py`: optional transformer fine-tuning.
- `tests/`: 9 tests on the data code (label mapping, deduplication, split proportions, leakage) and the baselines on a toy problem. CI runs them.

Seven texts had conflicting labels across sources and were dropped. Labels from FinGPT's seven-level scheme (mildly, moderately, strongly) are collapsed to positive or negative.

## The notebooks

`docs/NOTEBOOKS.md` describes each notebook, the numbers stored in them, and the problems I found: the leaky split above, stop-word variants that use different data, RoBERTa runs that never learned (accuracy equal to the majority class), a broken CRF baseline and a token-level metric in the NER notebooks, and contradictory label mappings in the interactive NER demos. The NER notebooks are not reproduced here; their numbers should not be compared with published span-level F1 scores.

`Notebook/Projet_Financial_Analyse_Using_NLP` is a git submodule pointer without a `.gitmodules` file, so it points to nothing that can be fetched.

## Limits

- One experiment, on one pair of datasets, with classical models only (3 seeds). The transformers are the weak point: no measured result on clean data.
- The classical models are tuned on `C` only.
- The stop-word list is scikit-learn's, not the NLTK list plus finance words used in the notebook.
- Texts are compared after normalisation; near-duplicates (a retweet with one word changed) are not detected, so the deduplicated numbers can still be slightly optimistic.
- The NER part is documented, not reproduced.

## Licence

The earlier README said MIT; there is no licence file in the repository. I have not added one.
