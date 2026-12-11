# Front end and deployment

The web app lives in `app/`. It serves predictions from the five Scenario A
models and trains nothing.

## How it fits onto the project

```
build_app_artifacts.py      refits the five models with the settings recorded in
                            results/, verifies them, and writes app/artifacts/
         |
         v
app/
├── app.py                  the Gradio front end
├── features_runtime.py     the same 15-feature transform, for serving
├── id3_runtime.py          pure-python walk over the exported ID3 tree
├── requirements.txt        pinned versions
├── README.md               the Hugging Face Space configuration
├── sample_customers.csv    30 real held-out customers, for the batch tab
├── artifacts/              fitted models + fitted feature values + metrics
└── assets/                 the project's figures
```

Nothing in `app/` chooses a hyperparameter or a threshold. Every setting is read
out of `results/`, so the app and the report cannot disagree.

## Two checks that keep the app honest

`build_app_artifacts.py` refuses to write artifacts unless both pass:

1. **The serving transform equals the training transform.** `features_runtime.
   build_features()` is run over the raw rows of all three splits and compared
   cell by cell against the features `prepare_data()` produced. Zero differences
   are allowed.
2. **Every refitted model reproduces its saved test predictions.** The four
   scikit-learn models are compared against `results/*/test_predictions.csv`
   score by score (tolerance 1e-8), and the ID3 tree against its reported
   confusion counts in `results/final/scenario_A_test_metrics.csv`.

So if the app shows a number, that number is the report's number.

## Build the artifacts

```bash
python build_app_artifacts.py
```

Takes about four minutes, almost all of it refitting the two SVMs on 27,117
rows. It needs `bank_full.csv` in the project folder.

## Run it locally

```bash
cd app
pip install -r requirements.txt
python app.py
```

Gradio prints a local URL (usually http://127.0.0.1:7860).

## Deploy to Hugging Face Spaces

```bash
pip install huggingface_hub
huggingface-cli login                 # or set HF_TOKEN

python deploy_to_huggingface.py --repo YOUR-USERNAME/bank-term-deposit
```

Useful flags:

| Flag | Effect |
|---|---|
| `--dry-run` | List the files that would be uploaded, upload nothing |
| `--private` | Create the Space as private instead of public |
| `--token ...` | Pass a token instead of logging in first |

The script creates the Space if it does not exist, then uploads only what the
Space needs — roughly 2 MB. The training code, `bank_full.csv`, the notebook and
the whole `results/` tree stay on your machine. The build takes a few minutes;
if it fails, open the Space's **Logs** tab, which is almost always a version
mismatch in `app/requirements.txt`.

### Pinned versions

`app/requirements.txt` pins `scikit-learn`, `numpy` and `pandas` because the
models in `models.joblib` are pickled: unpickling under a different scikit-learn
version can warn or break. If you rebuild the artifacts on a machine with
different versions, update the pins to match that machine, or the Space may fail
to load the models.

## What the app does not do

- It does not retrain, and it has no access to `bank_full.csv`.
- It does not store anything a visitor enters. The batch tab writes one
  temporary CSV inside the Space container, which is discarded when the Space
  restarts.
- It makes no claim to be deployable as a real banking tool. The "What this
  model cannot do" tab exists to say so, with the time-ordered numbers behind it.
