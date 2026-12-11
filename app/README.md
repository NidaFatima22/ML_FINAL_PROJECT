---
title: Bank Term Deposit Predictor
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
short_description: Five ML models predicting bank term-deposit subscription
tags:
  - tabular-classification
  - scikit-learn
  - banking
  - imbalanced-classification
---

# Bank Term Deposit Predictor

Will a bank customer subscribe to a term deposit? Five models from a machine
learning course project, trained on the
[UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
— 45,211 phone calls from a Portuguese bank — and all scored on the **same 9,039
held-out customers**:

| Model | Built with |
|---|---|
| ID3 decision tree | written from scratch (numpy + pandas only) |
| Categorical Naive Bayes | scikit-learn |
| Entropy decision tree | scikit-learn, information gain |
| Linear soft-margin SVM | scikit-learn |
| RBF kernel SVM | scikit-learn |

## What makes this honest

**No leakage.** The raw dataset's strongest predictor is `duration`, the length
of the call. A bank deciding whom to ring cannot know it yet, so it is dropped.
Keeping it produces much better-looking numbers that would collapse in
production.

**The test set is read once.** Medians, bin edges and category vocabularies are
fitted on training rows only; hyperparameters and decision thresholds are chosen
on validation rows; the test set is touched after every choice is frozen.

**Accuracy is not the headline.** Only 11.7% of customers subscribe, so always
answering "no" scores 88.3% accuracy and is useless. Models are tuned and
reported on F1, precision and recall for the *yes* class.

**The limits are stated.** The "What this model cannot do" tab shows every model
retested on a time-ordered split instead of a random one — ROC AUC falls from
roughly 0.75–0.79 to 0.54–0.61, close to a coin flip. That is what deployment
would actually look like, so the headline numbers are an upper bound, not a
forecast.

## Tabs

- **Predict** — score one customer, with a per-model explanation of why
- **Model comparison** — all five models, paired-bootstrap intervals, and the
  effect of threshold choice
- **Score a call list** — upload a CSV, download it scored and prioritised
- **Data and method** — the pipeline, and what the data looks like
- **What this model cannot do** — the time-shift result

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

The app only serves predictions; it trains nothing. The artifacts in
`artifacts/` are produced by the project's `build_app_artifacts.py`, which
verifies that this serving path reproduces both the training features and the
saved test predictions exactly — so the app cannot disagree with the report.

Dataset: Moro, S., Cortez, P. and Rita, P. (2014). *A data-driven approach to
predict the success of bank telemarketing.* Decision Support Systems 62, 22–31.

*Educational demonstration. Not financial advice.*
