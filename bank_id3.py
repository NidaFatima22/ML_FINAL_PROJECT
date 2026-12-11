"""Banking Customer Intelligence: preparation, leakage audit, and native ID3.

Source: user-supplied bank_full.csv, UCI Bank Marketing (older, 16-feature file).
Only pandas/numpy are used to prepare features and construct the ID3 tree.
scikit-learn is used only for evaluation metrics, not for the decision tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "y"
EXCLUDED = ["contact", "day", "month", "duration", "campaign"]
RAW_COLUMNS = ["age", "job", "marital", "education", "default", "balance",
               "housing", "loan", "contact", "day", "month", "duration",
               "campaign", "pdays", "previous", "poutcome", "y"]
NUMERIC = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
DOMAINS = {
    "job": {"admin.", "unknown", "unemployed", "management", "housemaid",
            "entrepreneur", "student", "blue-collar", "self-employed", "retired",
            "technician", "services"},
    "marital": {"married", "divorced", "single"},
    "education": {"unknown", "secondary", "primary", "tertiary"},
    "default": {"yes", "no"}, "housing": {"yes", "no"}, "loan": {"yes", "no"},
    "contact": {"unknown", "telephone", "cellular"},
    "month": {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
              "oct", "nov", "dec"},
    "poutcome": {"unknown", "other", "failure", "success"}, "y": {"yes", "no"},
}
FEATURES = ["age_band", "job", "marital", "education", "default", "balance_band",
            "loan_profile", "previous_contacts_band", "previous_recency_band",
            "previous_outcome"]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_raw(path):
    """Deterministic schema/data-quality checks. No learned transformation here."""
    first_line = Path(path).read_text(encoding="utf-8-sig").splitlines()[0]
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    df = pd.read_csv(path, sep=delimiter)
    df.columns = df.columns.str.strip().str.lower()
    if list(df.columns) != RAW_COLUMNS:
        raise ValueError(f"Unexpected schema: {list(df.columns)}")
    audit = {
        "source_file": Path(path).name, "source_sha256": sha256_file(path),
        "delimiter": delimiter, "raw_shape": list(df.shape),
        "raw_null_cells": int(df.isna().sum().sum()),
        "raw_exact_duplicate_rows": int(df.duplicated().sum()),
        "raw_unknown_counts": {c: int(df[c].eq("unknown").sum())
                               for c in DOMAINS if df[c].eq("unknown").any()},
    }
    # Row IDs are audit metadata, never model inputs.
    df.index = pd.Index(np.arange(1, len(df) + 1), name="source_row_id")
    normalized = 0
    for col in DOMAINS:
        old = df[col].astype("string")
        new = old.str.strip().str.lower().replace("", pd.NA)
        normalized += int(old.ne(new).fillna(False).sum())
        df[col] = new
        invalid = set(new.dropna().unique()) - DOMAINS[col]
        if invalid:
            raise ValueError(f"Invalid categories in {col}: {sorted(invalid)}")
    for col in NUMERIC:
        original = df[col]
        converted = pd.to_numeric(original, errors="coerce")
        if (original.notna() & converted.isna()).any():
            raise ValueError(f"Non-numeric values in {col}")
        if (converted.dropna() % 1 != 0).any():
            raise ValueError(f"Expected integer values in {col}")
        df[col] = converted
    invalid_masks = {
        "age_outside_18_to_120": ~df.age.between(18, 120) & df.age.notna(),
        "day_outside_1_to_31": ~df.day.between(1, 31) & df.day.notna(),
        "negative_duration": df.duration.lt(0),
        "campaign_below_1": df.campaign.lt(1),
        "pdays_below_minus_1": df.pdays.lt(-1),
        "negative_previous": df.previous.lt(0),
        "nonfinite_numeric": pd.Series(~np.isfinite(df[NUMERIC].fillna(0)).all(axis=1), index=df.index),
    }
    audit["invalid_domain_counts"] = {k: int(v.sum()) for k, v in invalid_masks.items()}
    if any(audit["invalid_domain_counts"].values()):
        raise ValueError("Invalid domain values require review; see quality checks")
    audit["missing_target_rows_removed"] = int(df.y.isna().sum())
    df = df.loc[df.y.notna()].copy()
    audit["normalized_text_cells"] = normalized
    audit["normalized_duplicate_rows_removed"] = int(df.duplicated().sum())
    df = df.loc[~df.duplicated(keep="first")].copy()
    no_history = df.pdays.eq(-1) & df.previous.eq(0)
    history_conflict = (df.pdays.eq(-1) != df.previous.eq(0)) | (no_history & df.poutcome.ne("unknown"))
    audit["history_conflicts"] = int(history_conflict.sum())
    if history_conflict.any():
        raise ValueError("Contradictory contact-history values require review")
    audit["no_previous_campaign_rows"] = int(no_history.sum())
    audit["unknown_outcome_despite_previous_contact"] = int((~no_history & df.poutcome.eq("unknown")).sum())
    audit["clean_shape"] = list(df.shape)
    audit["numeric_ranges"] = {c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in NUMERIC}
    audit["target_counts"] = {str(k): int(v) for k, v in df.y.value_counts().items()}
    return df, audit


def chronological_split(df):
    """Approximate 70/15/15, moving boundaries to the next contact-day block.

    UCI documents source file order as chronological. The upload contains no
    year or timestamp, so preservation of the original ordering is an explicit
    assumption, not an independently proven timestamp reconstruction.
    """
    day_change = df["month"].ne(df["month"].shift()) | df["day"].ne(df["day"].shift())
    block_starts = np.flatnonzero(day_change.to_numpy())
    first = int(block_starts[block_starts >= int(len(df) * 0.70)][0])
    second = int(block_starts[block_starts >= int(len(df) * 0.85)][0])
    return {"train": df.iloc[:first].copy(), "validation": df.iloc[first:second].copy(),
            "test": df.iloc[second:].copy()}


class BankPreprocessor:
    """Small, explicit fit/transform pipeline; fit accepts training predictors only."""

    def fit(self, X):
        if TARGET in X or "source_row_id" in X:
            raise ValueError("Target/audit ID must not enter preprocessor.fit")
        self.fit_rows_ = [int(i) for i in X.index]
        self.numeric_medians_ = {c: float(X[c].median()) for c in ["age", "balance"]}
        positives = X.loc[X.balance.gt(0), "balance"]
        self.balance_cuts_ = [float(x) for x in positives.quantile([.25, .5, .75]).unique()]
        self.iqr_ = {}
        for col in ["age", "balance", "previous", "pdays"]:
            # pdays=-1 is a domain sentinel, excluded from recency outlier estimates.
            # previous=0 denotes no history, excluded from contact-count estimates.
            values = X[col]
            if col == "pdays":
                values = values[values.ge(0)]
            if col == "previous":
                values = values[values.gt(0)]
            q1, q3 = values.quantile([.25, .75])
            iqr = q3 - q1
            self.iqr_[col] = {"q1": float(q1), "q3": float(q3),
                              "lower": float(q1 - 1.5 * iqr), "upper": float(q3 + 1.5 * iqr)}
        return self

    def transform(self, X):
        if TARGET in X or "source_row_id" in X:
            raise ValueError("Target/audit ID must not enter preprocessor.transform")
        out = pd.DataFrame(index=X.index)
        age = X.age.fillna(self.numeric_medians_["age"])
        out["age_band"] = pd.cut(age, [-np.inf, 29, 39, 49, 59, np.inf],
                                  labels=["under_30", "30_to_39", "40_to_49", "50_to_59", "60_plus"]).astype("string")
        for col in ["job", "marital", "education", "default"]:
            out[col] = X[col].astype("string").fillna("unknown")
        bal = X.balance.fillna(self.numeric_medians_["balance"])
        out["balance_band"] = "zero"
        out.loc[bal.lt(0), "balance_band"] = "negative"
        positive = bal.gt(0)
        # Values equal to a cut are placed in the lower interval.
        numbers = np.searchsorted(self.balance_cuts_, bal.loc[positive], side="left") + 1
        out.loc[positive, "balance_band"] = [f"positive_Q{i}" for i in numbers]
        loans = {("no", "no"): "neither", ("yes", "no"): "housing_only",
                 ("no", "yes"): "personal_only", ("yes", "yes"): "both"}
        out["loan_profile"] = [loans.get(pair, "unknown") for pair in zip(X.housing, X.loan)]
        out["previous_contacts_band"] = pd.cut(X.previous, [-np.inf, 0, 1, 3, np.inf],
            labels=["none", "one", "two_to_three", "four_plus"]).astype("string").fillna("unknown")
        out["previous_recency_band"] = pd.cut(X.pdays, [-np.inf, -1, 90, 180, 365, np.inf],
            labels=["never_contacted", "0_to_90_days", "91_to_180_days", "181_to_365_days", "over_365_days"]).astype("string").fillna("unknown")
        out["previous_outcome"] = X.poutcome.astype("string").fillna("unknown")
        no_history = X.pdays.eq(-1) & X.previous.eq(0)
        out.loc[no_history, "previous_outcome"] = "no_previous_campaign"
        out = out[FEATURES].astype(str)
        assert not out.isna().any().any()
        return out

    def parameters(self):
        return {"fit_row_count": len(self.fit_rows_), "numeric_medians": self.numeric_medians_,
                "positive_balance_quartile_cutpoints": self.balance_cuts_, "training_iqr_fences": self.iqr_,
                "feature_names": FEATURES, "excluded_features": EXCLUDED,
                "age_boundaries": [29, 39, 49, 59], "previous_count_boundaries": [0, 1, 3],
                "recency_boundaries": [-1, 90, 180, 365]}


def prepare(input_path, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, quality = clean_raw(input_path)
    raw_splits = chronological_split(df)
    preprocessor = BankPreprocessor().fit(raw_splits["train"].drop(columns=TARGET))
    prepared = {}
    split_summary = []
    for name, raw in raw_splits.items():
        X = preprocessor.transform(raw.drop(columns=TARGET))
        y = raw[TARGET].map({"no": 0, "yes": 1}).astype(int)
        prepared[name] = (X, y)
        saved = X.copy()
        saved[TARGET] = y
        saved.to_csv(out / f"{name}_id3.csv", index=False)
        split_summary.append({"split": name, "rows": len(raw), "no": int(y.eq(0).sum()),
            "yes": int(y.eq(1).sum()), "yes_rate": float(y.mean()),
            "first_source_row": int(raw.index.min()), "last_source_row": int(raw.index.max()),
            "first_contact_day": f"{raw.iloc[0]['day']} {raw.iloc[0]['month']}",
            "last_contact_day": f"{raw.iloc[-1]['day']} {raw.iloc[-1]['month']}"})
    # A single combined file is convenient for inspection, but pre-assigned split
    # and source_row_id are metadata and must not be supplied to the model.
    combined = pd.concat([X.assign(y=y, split=name).reset_index() for name, (X, y) in prepared.items()], ignore_index=True)
    combined.to_csv(out / "bank_prepared_all.csv", index=False)
    df.to_csv(out / "bank_cleaned_raw.csv", index=True)
    pd.DataFrame(split_summary).to_csv(out / "split_summary.csv", index=False)
    quality["post_preprocessing_missing_cells"] = int(combined.isna().sum().sum())
    quality["prepared_predictor_count"] = len(FEATURES)
    quality["prepared_category_counts"] = {c: int(combined[c].nunique()) for c in FEATURES}
    quality["outlier_policy"] = "Retain domain-valid rows. Quantile/open-ended categories absorb extreme magnitudes; no clipping or deletion."
    quality["outliers_by_training_iqr_fences"] = {}
    for name, raw in raw_splits.items():
        counts = {}
        for col, fence in preprocessor.iqr_.items():
            eligible = pd.Series(True, index=raw.index)
            if col == "pdays":
                eligible = raw[col].ge(0)
            if col == "previous":
                eligible = raw[col].gt(0)
            flagged = raw[col].lt(fence["lower"]) | raw[col].gt(fence["upper"])
            counts[col] = int((eligible & flagged).sum())
        quality["outliers_by_training_iqr_fences"][name] = counts
    write_json(out / "quality_audit.json", quality)
    write_json(out / "preprocessor_parameters.json", preprocessor.parameters())
    return {"raw": df, "raw_splits": raw_splits, "prepared": prepared,
            "preprocessor": preprocessor, "quality": quality, "split_summary": split_summary,
            "output_dir": out}


def leakage_audit(bundle):
    raw, splits, prepared, pre = (bundle[k] for k in ["raw", "raw_splits", "prepared", "preprocessor"])
    names = list(splits)
    checks = {}
    checks["split_ids_disjoint"] = all(set(splits[a].index).isdisjoint(splits[b].index)
                                      for i, a in enumerate(names) for b in names[i+1:])
    checks["all_rows_assigned_once"] = sum(len(x) for x in splits.values()) == len(raw)
    checks["ordered_holdout_boundaries"] = (splits["train"].index.max() < splits["validation"].index.min()
                                           and splits["validation"].index.max() < splits["test"].index.min())
    checks["preprocessor_fitted_on_training_rows_only"] = set(pre.fit_rows_) == set(splits["train"].index)
    checks["target_and_metadata_absent_from_predictors"] = all(not set([TARGET, "split", "source_row_id"]).intersection(X.columns) for X, _ in prepared.values())
    checks["excluded_current_campaign_fields_absent"] = all(not set(EXCLUDED).intersection(X.columns) for X, _ in prepared.values())
    checks["consistent_feature_schema"] = all(list(X.columns) == FEATURES for X, _ in prepared.values())
    checks["no_missing_prepared_values"] = all(not X.isna().any().any() for X, _ in prepared.values())
    before = json.dumps(pre.parameters(), sort_keys=True)
    # An extreme/unseen held-out row must neither refit nor alter learned statistics.
    probe = splits["validation"].iloc[:1].drop(columns=TARGET).copy()
    probe.loc[:, "balance"] = 10**12
    probe.loc[:, "job"] = "new_unseen_job"
    pre.transform(probe)
    checks["heldout_transform_does_not_modify_parameters"] = before == json.dumps(pre.parameters(), sort_keys=True)
    train_recheck = BankPreprocessor().fit(splits["train"].drop(columns=TARGET))
    checks["training_only_parameters_reproduce_exactly"] = pre.parameters() == train_recheck.parameters()
    hashes = {name: set(pd.util.hash_pandas_object(splits[name], index=False).astype(str)) for name in names}
    checks["no_identical_raw_records_across_splits"] = all(hashes[a].isdisjoint(hashes[b]) for i, a in enumerate(names) for b in names[i+1:])
    checks["whole_contiguous_contact_day_blocks"] = all(
        tuple(splits[a].iloc[-1][["month", "day"]]) != tuple(splits[b].iloc[0][["month", "day"]])
        for a, b in [("train", "validation"), ("validation", "test")])
    result = {"checks": {k: bool(v) for k, v in checks.items()},
        "all_automated_checks_passed": bool(all(checks.values())),
        "split_strategy": "Source-order chronological holdout, approximately 70/15/15; boundaries moved forward to the next contact-day block.",
        "limitations": ["No customer ID: customer-disjoint evaluation cannot be verified.",
                        "No full timestamps/year: chronology assumes original UCI ordering was preserved.",
                        "Label maturity dates are unavailable: no independently verified label-delay purge.",
                        "Previous-campaign/profile fields are assumed available at scoring time.",
                        "Strong change in target prevalence across ordered splits limits generalization."]}
    if not result["all_automated_checks_passed"]:
        raise AssertionError(result)
    write_json(bundle["output_dir"] / "leakage_audit.json", result)
    return result


def entropy(y):
    """Shannon entropy in bits. Pure or empty samples have zero entropy."""
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if counts.sum() == 0:
        return 0.0
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def information_gain(values, y):
    """Parent entropy minus frequency-weighted child entropy."""
    values, y = np.asarray(values), np.asarray(y, dtype=int)
    if len(y) == 0:
        return 0.0
    weighted = sum(np.mean(values == value) * entropy(y[values == value])
                   for value in np.unique(values))
    return float(entropy(y) - weighted)


class ID3Classifier:
    """Native categorical multiway ID3 with optional pre-pruning extensions.

    Default max_depth=None/min_samples_split=2 is the unrestricted baseline.
    A used attribute is removed from descendants. Gain ties use feature order.
    Leaves predict the majority class; tied votes choose 0 (no).
    An unseen branch backs off to the current node's training class frequencies.
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_gain=1e-12):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain

    def fit(self, X, y):
        if len(X) != len(y) or len(y) == 0:
            raise ValueError("X/y must have the same nonzero length")
        if not set(np.asarray(y)).issubset({0, 1}):
            raise ValueError("Expected binary target encoded 0/1")
        if X.isna().any().any():
            raise ValueError("ID3 expects fully prepared categories")
        self.feature_names_ = list(X.columns)
        self.fit_rows_ = list(map(int, X.index))
        self._X = X.to_numpy(dtype=str)
        self._y = np.asarray(y, dtype=int)
        self.root_ = self._grow(np.arange(len(y)), list(range(X.shape[1])), 0)
        del self._X, self._y
        return self

    def _grow(self, rows, available, depth):
        y = self._y[rows]
        yes, n = int(y.sum()), len(y)
        node = {"n": n, "no": n - yes, "yes": yes, "p_yes": yes / n,
                "prediction": int(yes > n - yes), "entropy": entropy(y), "depth": depth,
                "feature": None, "gain": 0.0, "children": {}}
        if yes in (0, n):
            node["stop_reason"] = "pure_node"
            return node
        if not available:
            node["stop_reason"] = "no_attributes_left"
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            node["stop_reason"] = "max_depth"
            return node
        if n < self.min_samples_split:
            node["stop_reason"] = "min_samples_split"
            return node
        gains = [information_gain(self._X[rows, j], y) for j in available]
        best_pos = int(np.argmax(gains))
        best_j, best_gain = available[best_pos], gains[best_pos]
        if best_gain <= self.min_gain:
            node["stop_reason"] = "no_positive_information_gain"
            return node
        node["feature"] = self.feature_names_[best_j]
        node["gain"] = float(best_gain)
        remaining = [j for j in available if j != best_j]
        values = self._X[rows, best_j]
        for value in np.unique(values):
            node["children"][str(value)] = self._grow(rows[values == value], remaining, depth + 1)
        return node

    def predict_details(self, X):
        if list(X.columns) != self.feature_names_:
            raise ValueError("Prediction feature names/order differ from fit")
        indices = {name: i for i, name in enumerate(self.feature_names_)}
        results = []
        for row in X.to_numpy(dtype=str):
            node = self.root_
            fallback = False
            while node["feature"] is not None:
                value = str(row[indices[node["feature"]]])
                if value not in node["children"]:
                    fallback = True
                    break
                node = node["children"][value]
            results.append({"prediction": node["prediction"], "p_yes": node["p_yes"],
                            "used_fallback": fallback, "node_training_rows": node["n"]})
        return pd.DataFrame(results, index=X.index)

    def predict(self, X):
        return self.predict_details(X)["prediction"].to_numpy(dtype=int)

    def predict_proba(self, X):
        p = self.predict_details(X)["p_yes"].to_numpy()
        return np.column_stack([1 - p, p])

    def stats(self):
        def visit(node):
            nodes, leaves, depth = 1, int(not node["children"]), node["depth"]
            for child in node["children"].values():
                cn, cl, cd = visit(child)
                nodes += cn
                leaves += cl
                depth = max(depth, cd)
            return nodes, leaves, depth
        nodes, leaves, depth = visit(self.root_)
        return {"nodes": nodes, "leaves": leaves, "max_depth": depth}

    def rules(self):
        rows = []
        def visit(node, conditions):
            if not node["children"]:
                rows.append({"rule": " AND ".join(conditions) or "ALL",
                             "prediction": node["prediction"], "p_yes": node["p_yes"],
                             "training_rows": node["n"], "no": node["no"], "yes": node["yes"],
                             "stop_reason": node["stop_reason"]})
            for value, child in node["children"].items():
                visit(child, conditions + [f"{node['feature']} = {value}"])
        visit(self.root_, [])
        return pd.DataFrame(rows)


def metrics(y, prediction, p_yes):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
        recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
    return {"accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "precision_yes": float(precision_score(y, prediction, zero_division=0)),
            "recall_yes": float(recall_score(y, prediction, zero_division=0)),
            "f1_yes": float(f1_score(y, prediction, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p_yes)),
            "average_precision": float(average_precision_score(y, p_yes)),
            "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def id3_sanity_checks():
    """Independent expected answers for entropy, splitting, voting and fallback."""
    X = pd.DataFrame({"signal": ["a", "a", "b", "b"], "constant": ["x"] * 4})
    y = pd.Series([0, 0, 1, 1])
    model = ID3Classifier().fit(X, y)
    tied = ID3Classifier().fit(pd.DataFrame({"constant": ["x", "x"]}), pd.Series([0, 1]))
    unseen = pd.DataFrame({"signal": ["unseen"], "constant": ["x"]})
    multiway = ID3Classifier().fit(pd.DataFrame({"feature": ["a", "b", "c"]}), pd.Series([0, 1, 1]))
    checks = {
        "pure_entropy_zero": entropy([0, 0, 0]) == 0,
        "balanced_entropy_one_bit": abs(entropy([0, 0, 1, 1]) - 1) < 1e-12,
        "perfect_split_gain_one_bit": abs(information_gain(X.signal, y) - 1) < 1e-12,
        "constant_attribute_gain_zero": abs(information_gain(X.constant, y)) < 1e-12,
        "perfect_split_predictions_correct": bool(np.array_equal(model.predict(X), y)),
        "unseen_branch_falls_back_to_parent": bool(model.predict_details(unseen).iloc[0]["used_fallback"] and model.predict(unseen)[0] == 0),
        "tied_votes_choose_no": int(tied.predict(pd.DataFrame({"constant": ["x"]}))[0]) == 0,
        "native_multiway_split": len(multiway.root_["children"]) == 3,
    }
    assert all(checks.values()), checks
    return checks


def select_model(X_train, y_train, X_validation, y_validation, output_dir, verbose=True):
    """This function has no test-set argument. Prespecified grid, validation F1."""
    out = Path(output_dir)
    candidates = []
    models = []
    for depth in [3, 5, 7, None]:
        for minimum in [2, 50, 200]:
            model = ID3Classifier(max_depth=depth, min_samples_split=minimum).fit(X_train, y_train)
            details = model.predict_details(X_validation)
            scores = metrics(y_validation, details.prediction, details.p_yes)
            row = {"candidate": len(candidates) + 1, "max_depth_setting": depth,
                   "min_samples_split": minimum, **model.stats(),
                   **{f"validation_{k}": v for k, v in scores.items() if k != "confusion_matrix"}}
            candidates.append(row)
            models.append(model)
            if verbose:
                print(f"Candidate {len(candidates):02d}: depth={depth}, min_split={minimum}, "
                      f"validation F1={scores['f1_yes']:.4f}, nodes={row['nodes']}", flush=True)
    # Explicit, deterministic tiebreak: higher F1, then fewer nodes, then shallower.
    best_index = max(range(len(candidates)), key=lambda i: (
        candidates[i]["validation_f1_yes"], -candidates[i]["nodes"], -candidates[i]["max_depth"]))
    winner = models[best_index]
    selection = {"criterion": "Highest validation positive-class F1; ties prefer fewer nodes, then smaller depth.",
                 "threshold_rule": "Majority class: predict yes only if training-node p_yes > 0.5; ties predict no.",
                 "selection_uses_test": False, "training_rows": len(X_train),
                 "validation_rows": len(X_validation), "selected_candidate": candidates[best_index],
                 "refit_on_validation": False, "class_weighting_or_resampling": "none"}
    pd.DataFrame(candidates).to_csv(out / "validation_candidates.csv", index=False)
    write_json(out / "selection_locked_before_test.json", selection)
    return winner, selection, pd.DataFrame(candidates)


def evaluate_selected(model, bundle, selection):
    """Final evaluation follows selection. Nothing here changes the fitted model."""
    out = bundle["output_dir"]
    before_tree = json.dumps(model.root_, sort_keys=True)
    all_metrics = {}
    for name, (X, y) in bundle["prepared"].items():
        detail = model.predict_details(X)
        all_metrics[name] = metrics(y, detail.prediction, detail.p_yes)
        all_metrics[name]["unseen_branch_fallback_rows"] = int(detail.used_fallback.sum())
        detail.insert(0, "actual", y)
        detail.to_csv(out / f"{name}_predictions.csv", index=True)
    X_test, y_test = bundle["prepared"]["test"]
    train_rate = float(bundle["prepared"]["train"][1].mean())
    all_metrics["test_majority_baseline"] = metrics(y_test, np.zeros(len(y_test), dtype=int), np.full(len(y_test), train_rate))
    gain_rows = []
    X_train, y_train = bundle["prepared"]["train"]
    for feature in X_train:
        gain_rows.append({"feature": feature, "information_gain_bits": information_gain(X_train[feature], y_train)})
    gains = pd.DataFrame(gain_rows).sort_values("information_gain_bits", ascending=False, kind="stable")
    gains.to_csv(out / "root_information_gain.csv", index=False)
    branch_rows = []
    for value, child in model.root_["children"].items():
        branch_rows.append({"category": value, "rows": child["n"], "no": child["no"], "yes": child["yes"],
                            "entropy_bits": child["entropy"], "weighted_entropy": child["n"] / len(y_train) * child["entropy"],
                            "next_split": child["feature"] or "leaf", "prediction": child["prediction"]})
    pd.DataFrame(branch_rows).to_csv(out / "root_split_calculation.csv", index=False)
    model.rules().to_csv(out / "id3_rules.csv", index=False)
    write_json(out / "id3_tree.json", model.root_)
    assert before_tree == json.dumps(model.root_, sort_keys=True)
    assert set(model.fit_rows_) == set(X_train.index)
    assert model.root_["feature"] == gains.iloc[0]["feature"]
    def verify_tree(node, used):
        if node["feature"] is None:
            return
        assert node["feature"] not in used
        assert sum(c["n"] for c in node["children"].values()) == node["n"]
        assert sum(c["yes"] for c in node["children"].values()) == node["yes"]
        expected = node["entropy"] - sum(c["n"] / node["n"] * c["entropy"] for c in node["children"].values())
        assert abs(node["gain"] - expected) < 1e-10
        for child in node["children"].values():
            verify_tree(child, used | {node["feature"]})
    verify_tree(model.root_, set())
    result = {"selection": selection, "tree_stats": model.stats(), "root_feature": model.root_["feature"],
              "root_entropy_bits": model.root_["entropy"], "root_gain_bits": model.root_["gain"],
              "metrics": all_metrics, "model_fitted_on_training_only": True,
              "model_unchanged_by_evaluation": True, "tree_structure_checks_passed": True}
    write_json(out / "model_results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("bank_full.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--stage", choices=["prepare", "audit", "all"], default="all")
    args = parser.parse_args()
    bundle = prepare(args.input, args.output)
    print("PREPROCESSING", json.dumps(bundle["quality"], indent=2))
    print("SPLITS", pd.DataFrame(bundle["split_summary"]).to_string(index=False))
    if args.stage == "prepare":
        return
    audit = leakage_audit(bundle)
    print("LEAKAGE AUDIT", json.dumps(audit, indent=2))
    if args.stage == "audit":
        return
    sanity = id3_sanity_checks()
    write_json(args.output / "id3_sanity_checks.json", sanity)
    X_train, y_train = bundle["prepared"]["train"]
    X_validation, y_validation = bundle["prepared"]["validation"]
    model, selection, _ = select_model(X_train, y_train, X_validation, y_validation, args.output)
    results = evaluate_selected(model, bundle, selection)
    import sklearn
    write_json(args.output / "environment.json", {"python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__})
    print("RESULTS", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
