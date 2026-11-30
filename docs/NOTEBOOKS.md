# What the original notebooks contain

The notebooks in `Notebook/` are the original work, kept untouched. They are Colab/Kaggle exports with their outputs embedded (the biggest is 43 MB), written in April 2025. This page says what each one does and what I could and could not verify. Numbers below are copied from the outputs stored in the notebooks; I did not rerun them.

## `Notebook/Final Notebooks/`

| Notebook | What it does | Headline numbers stored in it |
|---|---|---|
| `Final_sentiment_analysis(merged_dataset)_with_stop_words.ipynb` | Merges two sentiment datasets, TF-IDF baselines (SVM, Random Forest, XGBoost, LightGBM, voting) and four fine-tuned transformers, with ROC curves, SHAP and LIME | Random Forest 0.911 accuracy, voting 0.912; FinBERT 0.948, BERT 0.947, DistilBERT 0.943; RoBERTa 0.417 |
| `Sentiment_Analysis_without_stop_words_.ipynb` | Same with stop words removed | Random Forest 0.921, voting 0.911; FinBERT 0.940; RoBERTa 0.410 |
| `ner_tal(OntoNotes_seul).ipynb` | Named entity recognition benchmark on OntoNotes 5 (four transformers and a CRF) | RoBERTa F1 0.874, BERT 0.862, FinBERT 0.843, DistilBERT 0.842, CRF 0.053 |
| `Final_ner_tal_(OntoNotes 5_+_FiNER_ORD)+.ipynb` | Same task on OntoNotes 5 plus FiNER-ORD with a unified PER/ORG/LOC/MISC scheme, then an interactive tagger | RoBERTa F1 0.829, BERT 0.827, FinBERT 0.818, DistilBERT 0.810, CRF 0.000 |

## `Notebook/Test (Other Analysis)/`

Scratch experiments: FinBERT with LoRA on the FinGPT data (3 and 9 classes, 0.863 to 0.875 accuracy on 3 classes), a Twitter-only sentiment run, and an exploration of FiNER-139.

## `Notebook/Projet_Financial_Analyse_Using_NLP`

This is a git submodule pointer (commit `fea0e20`) with no `.gitmodules` file, so it points to nothing that can be fetched. The earlier README described a Flask web application there. No such application is in this repository. I left the pointer alone; removing it is a one-line `git rm` if you want a clean checkout.

## Problems I found while reading them

1. **Duplicated rows across train and test (sentiment).** The merged dataset has 88,682 rows but only 32,424 distinct texts, and the split is a random split of rows. About three quarters of the test rows have an exact copy in the training set. The accuracies above are therefore not measures of generalisation. `README.md` quantifies this and redoes the baselines with a deduplicated split.
2. **The two stop-word notebooks do not compare like with like.** They use different data (the with-stop-words one adds the Twitter validation split), so test sets differ (17,741 vs 17,264 rows). A difference of one point between them cannot be attributed to stop words.
3. **RoBERTa sentiment runs failed to train.** Accuracy 0.417 and 0.410 equals the share of the majority class; the model predicts "neutral" for everything. This is a failed run (learning rate or setup), not a finding about RoBERTa.
4. **NER: the CRF baseline is broken.** Scores of 0.053 and 0.000 point to a labelling problem (one run in the notebook logs "Étiquettes unitaires détectées → baseline CRF non applicable"), not to CRFs being bad at NER.
5. **NER: the metric is not entity-level.** "F1" over token labels is not the usual span-level (seqeval) F1 and cannot be compared with published numbers. Token accuracy of 0.93 is dominated by the `O` tag.
6. **NER demo outputs contradict each other.** The same test sentence is tagged with numeric ids in some cells, with OntoNotes tags in another (`CARDINAL`, `DATE`, and "TESLA" as `PERSON`), and with PER/ORG/LOC in the last one. Different label mappings were applied while testing the exported model interactively, and only the last output looks right.
7. **Environment.** `pip install` commands are inside cells, versions are not pinned, one cell fails on an interactive `nltk` prompt, and model checkpoints were written to `/notebooks/...` paths that do not exist elsewhere. The notebooks cannot be rerun as they are.
8. The `.gitignore` contained `*.ipynb` although notebooks were committed; fixed.
