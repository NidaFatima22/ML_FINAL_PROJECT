"""Scoring helpers shared by the web server.

The maths lives in the fitted models inside artifacts/bundle.joblib; this module
only routes a single customer through the same serving path the project already
verified against its recorded test predictions. Nothing here trains or tunes.

Two entry points:

    features, results = predict_one(bundle, record)
    rows, bias, total = linear_contributions(bundle, features)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))

from features_runtime import FEATURE_NAMES, RAW_COLUMNS, build_features  # noqa: E402
from id3_runtime import predict_one as _id3_walk                         # noqa: E402

__all__ = ["predict_one", "linear_contributions", "FEATURE_NAMES",
           "RAW_COLUMNS", "validate_record"]

# Models that return a calibrated-ish probability, versus a signed distance.
PROBABILITY_KINDS = {"id3", "categorical_nb", "sklearn_proba"}


def validate_record(record: dict) -> str | None:
    """Return an error message if the campaign history is self-contradictory.

    pdays is 'days since the client was last contacted', coded -1 for 'never'.
    previous is 'how many times before this campaign'. A customer who has never
    been contacted cannot have a positive pdays, and one who has been contacted
    must have a real pdays. The training data obeys this, so a record that
    breaks it would be scored on a combination the models never saw.
    """
    try:
        previous = int(record.get("previous", 0))
        pdays = int(record.get("pdays", -1))
    except (TypeError, ValueError):
        return "pdays and previous must be whole numbers."

    if previous == 0 and pdays != -1:
        return ("This customer has never been contacted before "
                "(previous = 0), so 'days since last contact' must be -1. "
                f"You gave {pdays}.")
    if previous > 0 and pdays < 0:
        return (f"This customer was contacted {previous} time(s) before, so "
                "'days since last contact' must be 0 or more, not -1.")
    return None


def _frame(record: dict) -> pd.DataFrame:
    """One raw customer as a single-row frame, in the dataset's own columns."""
    row = {}
    for column in RAW_COLUMNS:
        value = record.get(column)
        if column in ("age", "day", "campaign", "pdays", "previous"):
            row[column] = int(value)
        elif column == "balance":
            row[column] = float(value)
        else:
            row[column] = str(value).strip().lower()
    return pd.DataFrame([row])


def _percentile(bundle: dict, name: str, value: float) -> float:
    """Where this score sits in the model's held-out score distribution.

    The quantiles were measured on the 9,039 test customers, so 93 means
    'scores higher than about 93% of held-out customers'.
    """
    quantiles = bundle.get("score_quantiles", {}).get(name)
    if not quantiles:
        return float("nan")
    steps = len(quantiles) - 1
    position = int(np.searchsorted(np.asarray(quantiles), value, side="right"))
    return round(100.0 * min(position, steps) / steps, 1)


def _raw_scores(bundle: dict, features: pd.DataFrame) -> dict:
    """Every model's score for the prepared rows."""
    scores = {}
    for name, spec in bundle["models"].items():
        kind = spec["kind"]
        if kind == "id3":
            value = _id3_walk(bundle["id3_tree"]["root"],
                              features.iloc[0].to_dict())[0]
        elif kind == "categorical_nb":
            codes = (bundle["ordinal_encoder"].transform(features) + 1).astype(int)
            value = spec["object"].predict_proba(codes)[0, 1]
        elif kind == "sklearn_proba":
            matrix = bundle["one_hot_encoder"].transform(features)
            value = spec["object"].predict_proba(matrix)[0, 1]
        elif kind == "svm_decision":
            matrix = bundle["svm_encoder"].transform(features).tocsr()
            value = spec["object"].decision_function(matrix)[0]
        else:
            raise ValueError(f"unknown model kind: {kind}")
        scores[name] = float(value)
    return scores


def predict_one(bundle: dict, record: dict):
    """Score one customer with all five models.

    Returns (features, results):
      features  a DataFrame of the 15 engineered features, one row;
      results   one dict per model, ready to serialise as JSON.
    """
    features = build_features(_frame(record), bundle["medians"],
                              bundle["bin_edges"])
    scores = _raw_scores(bundle, features)

    results = []
    for name, spec in bundle["models"].items():
        value = scores[name]
        threshold = float(spec["threshold"])
        probability = spec["kind"] in PROBABILITY_KINDS
        results.append({
            "model": name,
            "score": value,
            "threshold": threshold,
            "kind": "probability" if probability else "decision_value",
            "yes": bool(value >= threshold),
            "percentile": _percentile(bundle, name, value),
            "threshold_percentile": _percentile(bundle, name, threshold),
        })
    return features, results


def linear_contributions(bundle: dict, features: pd.DataFrame):
    """Break the linear SVM's decision value into one weight per indicator.

    Returns (rows, bias, total) where rows is [[indicator, weight], ...] sorted
    by how far each pushes the score, largest first. Only the linear SVM can be
    decomposed this way; the RBF kernel cannot, by construction.
    """
    name = next((n for n, s in bundle["models"].items()
                 if s["kind"] == "svm_decision"
                 and getattr(s["object"], "kernel", None) == "linear"), None)
    if name is None:
        return [], 0.0, 0.0

    model = bundle["models"][name]["object"]
    encoder = bundle["svm_encoder"]
    matrix = encoder.transform(features).tocsr()
    names = encoder.get_feature_names_out(FEATURE_NAMES)
    weights = model.coef_.toarray().ravel()

    rows = [[str(names[i]), round(float(weights[i]), 4)]
            for i in matrix.indices]
    rows.sort(key=lambda item: abs(item[1]), reverse=True)
    bias = round(float(model.intercept_[0]), 4)
    total = round(float(weights[matrix.indices].sum()) + bias, 4)
    return rows, bias, total
