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

A single-page front end that scores in the browser, with an optional FastAPI
back end for anyone who wants the same predictions over HTTP. Both paths use
the models fitted by this project, and both are checked against the recorded
test predictions, so the numbers on the page match the numbers in the report.

Live: <https://huggingface.co/spaces/Nidaa22/term-deposit-predictor>

### Run it locally

The page scores in the browser, so any static server will do:

```bash
python -m http.server 7890 --directory frontend
```

To exercise the Python API as well (`/api/predict` and friends):

```bash
pip install -r requirements.txt
python build_bundle.py            # once, to create artifacts/bundle.joblib
python export_browser_bundle.py   # once, to create frontend/model/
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
| `frontend/scorer.js` | The five models ported to JavaScript |
| `frontend/model/` | The exported parameters the browser scores with |
| `export_browser_bundle.py` | Writes `frontend/model/` from the bundle |
| `verify_browser_bundle.py` | Checks the JS port against scikit-learn |
| `deploy_static_space.py` | Deploys to a free Static Space |
| `deploy_space.py` | Deploys to a Docker Space (needs PRO) |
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

### Deploying

Hugging Face charges for Docker and Gradio Spaces on `cpu-basic`; **Static
Spaces are free**. The models are small enough to score in the browser, so the
default deployment ships the front end as static files with no server at all.

```bash
python export_browser_bundle.py     # write frontend/model/ (~520 KB)
python verify_browser_bundle.py     # prove the JS matches scikit-learn
python deploy_static_space.py --repo <user>/term-deposit-predictor
```

`export_browser_bundle.py` unpacks each model into something JavaScript can
evaluate:

| Model | How it ships |
|---|---|
| ID3 | the tree as JSON, walked directly |
| Naive Bayes | log-probability tables, one sum per feature |
| Decision tree | 135 nodes over one-hot columns |
| Linear SVM | 100 coefficients — the 17,988 support vectors are not needed |
| RBF SVM | 17,796 support vectors, each a one-hot row with exactly 15 active columns, stored as byte indices (260 KB, not 6.8 MB) |

Because both the input and every support vector are one-hot rows of the same
width, `||x - sv||²` collapses to `30 - 2 * overlap`, so the RBF kernel takes
only 16 distinct values and the whole sum is a table lookup per support vector.

`verify_browser_bundle.py` re-scores all 9,039 held-out test customers through
both scikit-learn and `frontend/scorer.js` under Node and compares them. Do not
deploy a bundle that fails it.

#### Docker Space instead (needs a PRO account)

`deploy_space.py` uploads the FastAPI app to a Docker Space, keeping Python on
the server:

```bash
python deploy_space.py --repo <user>/<space-name>
```

The YAML header at the top of this file is the card for that route
(`sdk: docker`, `app_port: 7860`); `deploy_static_space.py` writes its own
`sdk: static` card and does not touch this file.

> **Version pin.** `requirements.txt` pins `scikit-learn==1.10.0` because that
> is the version that fitted the pickled estimators in the bundle. Changing it
> risks the models failing to unpickle.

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
