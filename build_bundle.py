"""Assemble artifacts/bundle.joblib for the web front end.

Nothing is trained or tuned here. This packs the already-fitted models (built by
build_app_artifacts.py and verified there against the saved test predictions)
into one file the FastAPI server can load at start-up, and adds two things the
web UI needs that the Gradio app did not:

  * the dropdown vocabularies, under bundle["choices"];
  * the held-out score distribution of each model, so a single customer's score
    can be placed as a percentile ("higher than 93% of held-out customers").

The score distributions are rebuilt by re-scoring the real test rows, which
doubles as a correctness check: the scores computed here must match the
decision scores recorded in results/*/test_predictions.csv.

Run:  python build_bundle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"
SRC = APP / "artifacts"
OUT = ROOT / "artifacts"
sys.path.insert(0, str(APP))

from features_runtime import FEATURE_NAMES, RAW_COLUMNS, build_features  # noqa: E402
from id3_runtime import predict_one as id3_predict_one                   # noqa: E402

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]

# Where each model's recorded test scores live, for the cross-check.
RECORDED = {
    "Naive Bayes": "results/naive_bayes/test_predictions.csv",
    "Decision tree": "results/decision_tree/test_predictions.csv",
    "Linear SVM": "results/svm/linear/test_predictions.csv",
    "RBF SVM": "results/svm/rbf/test_predictions.csv",
}


def score(bundle, name, features):
    """Score prepared feature rows with one model. Mirrors the serving path."""
    spec = bundle["models"][name]
    kind = spec["kind"]
    if kind == "id3":
        return np.asarray([id3_predict_one(bundle["id3_tree"]["root"], row)[0]
                           for row in features.to_dict("records")])
    if kind == "categorical_nb":
        codes = (bundle["ordinal_encoder"].transform(features) + 1).astype(int)
        return spec["object"].predict_proba(codes)[:, 1]
    if kind == "sklearn_proba":
        return spec["object"].predict_proba(
            bundle["one_hot_encoder"].transform(features))[:, 1]
    if kind == "svm_decision":
        return spec["object"].decision_function(
            bundle["svm_encoder"].transform(features).tocsr())
    raise ValueError(f"unknown kind {kind}")


def main() -> int:
    models = joblib.load(SRC / "models.joblib")
    params = json.loads((SRC / "feature_params.json").read_text(encoding="utf-8"))
    metrics = json.loads((SRC / "metrics.json").read_text(encoding="utf-8"))
    id3_tree = json.loads((SRC / "id3_tree.json").read_text(encoding="utf-8"))

    bundle = {
        "models": models["models"],
        "ordinal_encoder": models["ordinal_encoder"],
        "one_hot_encoder": models["one_hot_encoder"],
        "svm_encoder": models["svm_encoder"],
        "id3_tree": id3_tree,
        "medians": params["medians"],
        "bin_edges": params["bin_edges"],
        "feature_names": list(FEATURE_NAMES),
        "raw_columns": list(RAW_COLUMNS),
        "base_rate": params["training_base_rate"],
        "audit": params["audit"],
        "metrics": metrics,
        "choices": {**params["raw_vocabularies"], "month": MONTHS},
    }

    # ---- rebuild the held-out test rows ---------------------------------
    membership = pd.read_csv(ROOT / "results/decision_tree/split_membership.csv")
    test_lines = membership.loc[membership["split"] == "test", "source_csv_line"]
    raw = pd.read_csv(ROOT / "bank_full.csv", sep=";")
    for column in raw.columns:
        if raw[column].dtype == object:
            raw[column] = raw[column].str.strip().str.lower()
    # source_csv_line counts the header, so line N is positional row N - 2.
    raw_test = raw.iloc[[n - 2 for n in test_lines]].reset_index(drop=True)
    print(f"test rows rebuilt: {len(raw_test):,}")

    features = build_features(raw_test[RAW_COLUMNS], bundle["medians"],
                              bundle["bin_edges"])

    # ---- score, cross-check, and store the distributions ----------------
    grid = np.linspace(0.0, 1.0, 1001)
    quantiles, failures = {}, []
    for name in bundle["models"]:
        values = np.asarray(score(bundle, name, features), dtype=float)
        quantiles[name] = np.quantile(values, grid).tolist()

        path = RECORDED.get(name)
        if path and (ROOT / path).is_file():
            recorded = pd.read_csv(ROOT / path).set_index("source_csv_line")
            # The trees and Naive Bayes record a probability; the SVMs record a
            # signed decision value. Whichever is present is the score.
            column = ("probability_yes" if "probability_yes" in recorded.columns
                      else "decision_score")
            recorded = recorded.loc[list(test_lines), column].to_numpy()
            gap = float(np.max(np.abs(values - recorded)))
            ok = gap < 1e-8
            print(f"  {name:16s} max |computed - recorded| = {gap:.2e} "
                  f"{'OK' if ok else 'MISMATCH'}")
            if not ok:
                failures.append(name)
        else:
            print(f"  {name:16s} no recorded file to compare against "
                  f"(range {values.min():.4f} to {values.max():.4f})")

    if failures:
        print(f"\nABORT: scores do not reproduce for {failures}")
        return 1

    bundle["score_quantiles"] = quantiles
    bundle["quantile_grid"] = grid.tolist()

    OUT.mkdir(exist_ok=True)
    joblib.dump(bundle, OUT / "bundle.joblib", compress=3)
    size = (OUT / "bundle.joblib").stat().st_size / 1024
    print(f"\nwrote {OUT / 'bundle.joblib'} ({size:,.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
