"""Dependency-light feature engineering for serving predictions.

data_preprocessing.prepare_data() builds its feature transform as a closure over
values fitted on the training rows, which is fine for training but cannot be
pickled and shipped. This module performs exactly the same transformation from
plain numbers (training medians and quantile bin edges) stored in a JSON file,
so the deployed app needs nothing but numpy and pandas.

build_app_artifacts.py asserts that this implementation reproduces the training
pipeline's 15 features on all three splits, cell for cell, so the serving path
and the reported pipeline can never drift apart silently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_CATEGORIES = ["job", "marital", "education", "default", "housing",
                  "loan", "contact", "month", "poutcome"]

# The 15 prepared features, in the order prepare_data() produces them.
FEATURE_NAMES = ["job", "marital", "education", "default", "housing", "loan",
                 "contact", "month", "poutcome", "day", "age_bin", "balance_bin",
                 "campaign_group", "previous_group", "contact_recency"]

# The raw columns a caller must supply. `duration` is deliberately absent: it is
# unknown before the call ends, and the models never use it.
RAW_COLUMNS = ["age", "job", "marital", "education", "default", "balance",
               "housing", "loan", "contact", "day", "month", "campaign",
               "pdays", "previous", "poutcome"]


def build_features(frame, medians, bin_edges):
    """Turn raw bank columns into the 15 prepared categorical features.

    `medians` maps "age"/"balance" to the training median; `bin_edges` maps the
    same names to the training quintile boundaries. Both come from the artifact
    JSON, so serving uses the values fitted during training and nothing else.
    """
    frame = frame.copy()
    out = frame[RAW_CATEGORIES].astype("string").fillna("missing")
    out["day"] = frame["day"].astype("Int64").astype("string").fillna("missing")

    for column in ("age", "balance"):
        values = pd.to_numeric(frame[column], errors="coerce").fillna(
            medians[column]).to_numpy()
        edges = np.asarray(bin_edges[column], dtype=float)
        out[column + "_bin"] = ["bin_" + str(n) for n in
                                np.digitize(values, edges, right=True)]

    out["campaign_group"] = pd.cut(
        pd.to_numeric(frame["campaign"], errors="coerce"),
        [-np.inf, 1, 3, 7, np.inf],
        labels=["1", "2-3", "4-7", "8+"]).astype("string").fillna("missing")
    out["previous_group"] = pd.cut(
        pd.to_numeric(frame["previous"], errors="coerce"),
        [-np.inf, 0, 1, 3, 7, np.inf],
        labels=["0", "1", "2-3", "4-7", "8+"]).astype("string").fillna("missing")
    out["contact_recency"] = pd.cut(
        pd.to_numeric(frame["pdays"], errors="coerce"),
        [-np.inf, -1, 30, 90, 180, 365, np.inf],
        labels=["never", "0-30", "31-90", "91-180", "181-365", "366+"]
    ).astype("string").fillna("missing")

    return out[FEATURE_NAMES].astype(str)
