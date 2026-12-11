"""Export the fitted models to a form the browser can score with.

Hugging Face only hosts Static Spaces for free, so there is no Python process
on the deployed site. Every model in this project is small enough to evaluate
in JavaScript, provided it is unpacked from scikit-learn's objects first:

  ID3            a nested dict already; shipped as JSON
  Naive Bayes    log-probability tables; a sum per feature
  Decision tree  135 nodes; a walk over one-hot columns
  Linear SVM     100 coefficients; a dot product (the 17,988 support
                 vectors are not needed once coef_ is known)
  RBF SVM        17,796 support vectors, but each is a ONE-HOT row with
                 exactly 15 active columns. Stored as 15 byte indices
                 apiece (~260 KB) instead of 6.8 MB of float64, and the
                 kernel becomes exp(-gamma * (30 - 2 * overlap)).

Writes frontend/model/:
    params.json   feature prep, encoders, trees, NB tables, linear coef
    rbf_sv.bin    uint8, 15 column indices per support vector
    rbf_dual.bin  float64, one dual coefficient per support vector

verify_browser_bundle.py then re-scores all 9,039 test customers through
both this export and the Python path and compares them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from features_runtime import FEATURE_NAMES  # noqa: E402

OUT = ROOT / "frontend" / "model"


def encoder_tables(bundle):
    """Shared category -> index maps for the ordinal and one-hot encoders."""
    ordinal = bundle["ordinal_encoder"]
    onehot = bundle["one_hot_encoder"]
    svm = bundle["svm_encoder"]

    for a, b in zip(onehot.categories_, svm.categories_):
        if not np.array_equal(a, b):
            raise SystemExit("the two one-hot encoders disagree; export would "
                             "need separate tables")

    ordinal_maps, onehot_maps, offsets = [], [], []
    cursor = 0
    for i, name in enumerate(FEATURE_NAMES):
        ordinal_maps.append({str(c): j for j, c in enumerate(ordinal.categories_[i])})
        onehot_maps.append({str(c): j for j, c in enumerate(onehot.categories_[i])})
        offsets.append(cursor)
        cursor += len(onehot.categories_[i])

    if cursor != 100:
        raise SystemExit(f"expected 100 one-hot columns, got {cursor}")
    return ordinal_maps, onehot_maps, offsets, cursor


def export_tree(estimator):
    """sklearn's tree arrays, trimmed to what a walk needs."""
    t = estimator.tree_
    # value[node] is the class distribution; we want P(yes).
    totals = t.value[:, 0, :].sum(axis=1)
    p_yes = np.divide(t.value[:, 0, 1], totals, out=np.zeros_like(totals),
                      where=totals > 0)
    return {
        "left": t.children_left.astype(int).tolist(),
        "right": t.children_right.astype(int).tolist(),
        "feature": t.feature.astype(int).tolist(),
        "threshold": [round(float(x), 10) for x in t.threshold],
        "p_yes": [float(x) for x in p_yes],
    }


def export_rbf(estimator, offsets, n_columns):
    """Pack the one-hot support vectors into 15 byte indices each."""
    support = estimator.support_vectors_
    dense_rows = support.toarray() if hasattr(support, "toarray") else support

    active = [np.flatnonzero(row) for row in dense_rows]
    widths = {len(a) for a in active}
    if widths != {len(FEATURE_NAMES)}:
        raise SystemExit(f"support vectors are not one-hot: widths {sorted(widths)}")
    if n_columns > 255:
        raise SystemExit("more than 255 one-hot columns; uint8 indices would overflow")

    indices = np.asarray(active, dtype=np.uint8)
    # dual_coef_ is sparse when the model was fitted on sparse input.
    raw_dual = estimator.dual_coef_
    raw_dual = raw_dual.toarray() if hasattr(raw_dual, "toarray") else raw_dual
    # float64, not float32: a 2.1e-07 error per coefficient summed over
    # 17,796 support vectors drifts the score by up to 6.5e-04, which is
    # enough to flip a percentile. The extra 71 KB is worth it.
    dual = np.asarray(raw_dual).ravel().astype(np.float64)
    if len(dual) != len(indices):
        raise SystemExit("dual coefficients do not match the support vectors")
    return indices, dual


def export_results(bundle):
    """The Insights tables, same shape server.py's /api/results returns."""
    import pandas as pd

    path = ROOT / "results" / "final" / "final_results_all_scenarios.csv"
    frame = pd.read_csv(path)

    def rows_for(scenario):
        wanted = frame[frame["scenario"] == scenario].copy()
        wanted = wanted[wanted["model"].str.endswith(" selected")
                        | wanted["model"].str.startswith("Always")]
        wanted["model"] = wanted["model"].str.replace(" selected", "", regex=False)
        keep = ["model", "threshold", "F1_yes", "precision_yes", "recall_yes",
                "ROC_AUC", "average_precision", "accuracy", "TP", "FP", "FN", "TN"]
        wanted = wanted[[c for c in keep if c in wanted.columns]]
        out = []
        for row in wanted.to_dict("records"):
            out.append({k: (None if isinstance(v, float) and not np.isfinite(v)
                            else v) for k, v in row.items()})
        return out

    summary_a = bundle["metrics"].get("scenario_a_summary", {})
    summary_b = bundle["metrics"].get("scenario_b_summary", {})
    base = round(100 * float(summary_a.get("eda", {}).get(
        "yes_rate", bundle["base_rate"])), 1)

    return {
        "scenarios": {
            "A": {"label": "Scenario A — random 60/20/20",
                  "rows": rows_for("A random 60/20/20")},
            "B": {"label": "Scenario B — time-ordered 70/15/15",
                  "rows": rows_for("B time-ordered 70/15/15")},
        },
        "shares": {
            "A": {"train": base, "validation": base, "test": base},
            "B": {row["split"]: round(100 * float(row["yes_rate"]), 1)
                  for row in summary_b.get("split", [])},
        },
    }


def main():
    bundle = joblib.load(ROOT / "artifacts" / "bundle.joblib")
    OUT.mkdir(parents=True, exist_ok=True)

    ordinal_maps, onehot_maps, offsets, n_columns = encoder_tables(bundle)

    nb = bundle["models"]["Naive Bayes"]["object"]
    tree = bundle["models"]["Decision tree"]["object"]
    linear = bundle["models"]["Linear SVM"]["object"]
    rbf = bundle["models"]["RBF SVM"]["object"]

    linear_coef = linear.coef_
    linear_coef = (linear_coef.toarray() if hasattr(linear_coef, "toarray")
                   else np.asarray(linear_coef)).ravel()

    indices, dual = export_rbf(rbf, offsets, n_columns)

    params = {
        "feature_names": FEATURE_NAMES,
        "raw_columns": bundle["raw_columns"],
        "choices": {k: list(v) for k, v in bundle["choices"].items()},
        "medians": {k: float(v) for k, v in bundle["medians"].items()},
        "bin_edges": {k: [float(x) for x in v]
                      for k, v in bundle["bin_edges"].items()},
        "base_rate": float(bundle["base_rate"]),
        "dataset_rows": int(bundle["audit"]["raw_rows"]),
        "test_rows": int(bundle["metrics"]["scenario_a_summary"]["test_rows"]),

        "encoders": {
            "ordinal": ordinal_maps,
            "onehot": onehot_maps,
            "offsets": offsets,
            "n_columns": n_columns,
            "column_names": [str(n) for n in
                             bundle["svm_encoder"].get_feature_names_out(FEATURE_NAMES)],
        },

        "thresholds": {name: float(spec["threshold"])
                       for name, spec in bundle["models"].items()},
        "kinds": {name: spec["kind"] for name, spec in bundle["models"].items()},
        "model_order": list(bundle["models"]),

        "id3": bundle["id3_tree"]["root"],

        "nb": {
            "class_log_prior": [float(x) for x in nb.class_log_prior_],
            # one table per feature: [n_classes][n_categories]
            "feature_log_prob": [p.astype(float).tolist()
                                 for p in nb.feature_log_prob_],
            "n_categories": [int(x) for x in nb.n_categories_],
        },

        "tree": export_tree(tree),

        "linear": {
            "coef": [float(x) for x in linear_coef],
            "intercept": float(linear.intercept_[0]),
        },

        "rbf": {
            "gamma": float(rbf._gamma),
            "intercept": float(rbf.intercept_[0]),
            "n_support": int(len(dual)),
            "width": len(FEATURE_NAMES),
        },

        "score_quantiles": {k: [float(x) for x in v]
                            for k, v in bundle["score_quantiles"].items()},
    }

    (OUT / "params.json").write_text(json.dumps(params), encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(export_results(bundle)),
                                      encoding="utf-8")
    (OUT / "rbf_sv.bin").write_bytes(indices.tobytes())
    (OUT / "rbf_dual.bin").write_bytes(dual.tobytes())

    print("Wrote frontend/model/")
    for name in ("params.json", "results.json", "rbf_sv.bin", "rbf_dual.bin"):
        size = (OUT / name).stat().st_size
        print(f"  {size:>10,} bytes  {name}")
    print(f"\n  support vectors: {len(dual):,} x {len(FEATURE_NAMES)} byte indices")
    print(f"  one-hot columns: {n_columns}")
    total = sum((OUT / n).stat().st_size
                for n in ("params.json", "results.json", "rbf_sv.bin", "rbf_dual.bin"))
    print(f"  total: {total / 1024:.0f} KB")


if __name__ == "__main__":
    main()
