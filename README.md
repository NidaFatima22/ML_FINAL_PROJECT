---
title: Term Deposit Subscription Predictor
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Five ML models vote on whether a customer subscribes
tags:
  - tabular-classification
  - scikit-learn
  - banking
  - imbalanced-classification
---

# Bank Marketing: Final Project (ML, Section 7A)

Nida Fatima (70146296) and M. Umer (70146876)

Predict whether a bank customer subscribes to a term deposit (UCI Bank Marketing, `bank_full.csv`,
45,211 rows). The project combines Assignments 1 to 3 and compares five models: native ID3,
Categorical Naive Bayes, an entropy decision tree, a linear SVM and an RBF SVM.

## How to run
1. Put `bank_full.csv` (semicolon separated) in this folder, or pass `--data path/to/bank_full.csv`.
2. `pip install -r requirements.txt`
3. `python run_all.py`  (the SVM stage takes about 15 to 30 minutes; fitted models are cached, so an
   interrupted run continues where it stopped). Single stages: `python run_all.py --stages final`.
4. Open `Final_Project.ipynb` to browse every table and figure, or read the report.

## Stages and files
| Stage | Script | Output folder |
|---|---|---|
| a1 | `bank_id3.py` (Assignment 1: preparation, leakage audit, ID3 from scratch, time-ordered split) | `results/assignment1` |
| nb | `naive_bayes.py` (Assignment 2) | `results/naive_bayes` |
| tree | `decision_tree.py` (Assignment 2) | `results/decision_tree` |
| lecture | `svm_lecture_examples.py` (Assignment 3: lecture examples) | `results/svm_lecture` |
| svm | `svm_models.py` (Assignment 3: linear and RBF SVM) | `results/svm` |
| compare | `compare_models.py` (Assignment 3: SVM vs NB vs tree) | `results/comparison` |
| final | `final_project.py` (EDA, all five models on one split, time-ordered re-test) | `results/final` |

`data_preprocessing.py` is the shared Assignment 2 preprocessing and split (random stratified 60/20/20,
seed 42, `duration` removed). Every model is fitted on training rows only; validation rows choose
hyperparameters and the decision threshold; the test rows are used once.

## Two evaluation scenarios
* **A (random split):** all five models on identical test records.
* **B (time-ordered split from Assignment 1):** every model refitted on the first 70% of the file,
  validated on the next 15% and tested on the last 15%.

Key outputs: `results/final/scenario_A_test_metrics.csv`, `results/final/scenario_B/scenario_B_test_metrics.csv`,
`results/final/final_results_all_scenarios.csv`, and `results/final/figures/*.png` (black and white).

Tested with Python 3.12, NumPy 2.5, pandas 3.0, scikit-learn 1.9 and Matplotlib 3.11.

## The web app

A single-page front end backed by FastAPI. It loads the fitted models from
`artifacts/bundle.joblib` and calls the same scoring code the report used, so
the numbers on the page match the numbers in the report.

### Run it locally

```bash
pip install -r requirements.txt
python build_bundle.py          # once, to create artifacts/bundle.joblib
uvicorn server:app --port 7860
```

Then open <http://127.0.0.1:7860>.

### What is where

| Path | What it is |
|---|---|
| `server.py` | FastAPI app: serves `frontend/` and the JSON API |
| `model_utils.py` | `predict_one` and `linear_contributions` — the scoring code |
| `build_bundle.py` | Packs `app/artifacts/` into `artifacts/bundle.joblib` |
| `frontend/` | `index.html`, `styles.css`, `app.js`, `assets/` — no build step |
| `Dockerfile` | Hugging Face Docker Space image |
| `app/app.py` | The original Gradio app, kept as a working fallback |

### API

| Endpoint | Returns |
|---|---|
| `GET /api/options` | Dropdown choices and slider ranges |
| `POST /api/predict` | All five models' scores, thresholds and votes for one customer |
| `GET /api/results` | The Scenario A and B metric tables from `results/final` |
| `GET /api/health` | Liveness probe |

`POST /api/predict` returns **422** with a plain-English message when the
answers contradict each other — `previous = 0` requires `pdays = -1`, and
`previous > 0` requires `pdays >= 0`.

### Deploying to a Hugging Face Docker Space

1. Create a Space at <https://huggingface.co/new-space> with **Docker** as the
   SDK and the **blank** template.
2. Push this folder to it:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push space main
   ```

3. The Space builds from the `Dockerfile` and serves on port 7860. The YAML
   header at the top of this file is the Space card; `sdk: docker` and
   `app_port: 7860` are what make it work.

`artifacts/bundle.joblib` must be committed — the Space does not run
`build_bundle.py`.

> **Version pin.** `requirements.txt` pins `scikit-learn==1.10.0` because that
> is the version that fitted the pickled estimators in the bundle. Changing it
> risks the models failing to unpickle on the Space.

### Note on the second app

`app/app.py` is the earlier Gradio version of the same thing. It still works
(`python app/app.py`) and is kept deliberately as a fallback; it has its own
`app/README.md` Space card and its own `app/requirements.txt`.

---

## Educational use only

This is coursework. It is not a product and not financial advice, and must not
be used to decide who a real bank calls or what anyone is offered. Data: S.
Moro, P. Rita and P. Cortez, *Bank Marketing*, UCI Machine Learning Repository,
2014, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
