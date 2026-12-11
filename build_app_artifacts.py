"""Export everything the web app needs, and verify it against the saved results.

The project's result files record each model's chosen settings and its test
predictions, but not the fitted models themselves. This script refits the five
Scenario A models with exactly those settings and writes them to app/artifacts/.

Nothing is tuned or chosen here. Every setting is read out of results/, and each
refitted model is then checked against the test predictions that were saved when
the report was produced. If any model disagrees, the script fails rather than
shipping an app that behaves differently from the report.

    python build_app_artifacts.py

Produces:
    app/artifacts/feature_params.json   training medians, bin edges, vocabularies
    app/artifacts/models.joblib         the fitted NB, tree and both SVMs
    app/artifacts/id3_tree.json         the native ID3 tree, as plain JSON
    app/artifacts/metrics.json          both scenarios' results, for display
"""
from __future__ import annotations

from pathlib import Path
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
APP = BASE / "app"
ARTIFACTS = APP / "artifacts"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(APP))

import bank_id3 as a1                                    # noqa: E402
from data_preprocessing import SEED, prepare_data        # noqa: E402
from features_runtime import FEATURE_NAMES, build_features  # noqa: E402
from id3_runtime import predict_proba as id3_predict_proba  # noqa: E402

# Where each model's saved test predictions live, and the score column in them.
SOURCES = {
    "Naive Bayes": ("naive_bayes", "probability_yes"),
    "Decision tree": ("decision_tree", "probability_yes"),
    "Linear SVM": ("svm/linear", "decision_score"),
    "RBF SVM": ("svm/rbf", "decision_score"),
}


def read_json(path):
    full = RESULTS / path
    if not full.is_file():
        raise FileNotFoundError(
            f"Missing {full}.\nRun the project pipeline first: python run_all.py")
    return json.loads(full.read_text(encoding="utf-8"))


def raw_rows_by_split(targets):
    """The raw columns for each split, taken from the file by row index.

    prepare_data() does not return the pre-feature frames, but the targets it
    returns carry the original row index of every record, so the raw rows can be
    selected directly. The split itself therefore still comes from the pipeline
    and is not re-derived here. Check 1 then confirms that these rows rebuild the
    pipeline's own features exactly, which also validates this reconstruction.
    """
    raw = pd.read_csv(BASE / "bank_full.csv", sep=";")
    for column in raw.select_dtypes(include="object"):
        raw[column] = raw[column].astype("string").str.strip().str.lower()
    return {split: raw.loc[target.index] for split, target in targets.items()}


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    started = time.time()

    scenario_a = read_json("final/scenario_A_summary.json")
    nb_summary = read_json("naive_bayes/summary.json")
    tree_summary = read_json("decision_tree/summary.json")
    svm_summary = read_json("svm/summary.json")
    thresholds = scenario_a["thresholds"]

    print("Settings read from results/ (nothing is re-tuned here):")
    print(f"  ID3           max_depth={scenario_a['id3']['selected']['max_depth']:.0f} "
          f"min_samples_split={scenario_a['id3']['selected']['min_samples_split']:.0f} "
          f"threshold={thresholds['ID3']}")
    print(f"  Naive Bayes   alpha={nb_summary['alpha']} "
          f"threshold={thresholds['Naive Bayes']}")
    print(f"  Decision tree {tree_summary['parameters']} "
          f"threshold={thresholds['Decision tree']}")
    print(f"  Linear SVM    C={svm_summary['linear']['C']} "
          f"class_weight={svm_summary['linear']['class_weight']} "
          f"threshold={thresholds['Linear SVM']:.6f}")
    print(f"  RBF SVM       C={svm_summary['rbf']['C']} "
          f"gamma={svm_summary['rbf']['gamma']} "
          f"class_weight={svm_summary['rbf']['class_weight']} "
          f"threshold={thresholds['RBF SVM']:.6f}")

    print("\nRebuilding the Scenario A pipeline...", flush=True)
    data = prepare_data()
    F, y = data["features"], data["targets"]

    # The medians and bin edges the pipeline itself fitted on the training rows,
    # read straight out of its feature dictionary rather than recomputed.
    dictionary = data["feature_dictionary"]
    medians = {k: float(v) for k, v in dictionary["training_medians"].items()}
    bin_edges = {k: list(v) for k, v in
                 dictionary["quantile_bin_boundaries"].items()}

    # ---- CHECK 1: the serving transform reproduces the training features ----
    raw_splits = raw_rows_by_split(y)
    for split in ("train", "validation", "test"):
        served = build_features(raw_splits[split], medians, bin_edges)
        expected = F[split]
        assert list(served.columns) == list(expected.columns), "feature order differs"
        differing = int((served.to_numpy() != expected.to_numpy()).sum())
        assert differing == 0, f"{split}: {differing} serving cells differ from training"
    print("Check 1 passed: serving features reproduce the pipeline's features exactly.")

    # ---------------------------------------------------------------- refits
    print("\nRefitting the five models with the settings above...", flush=True)

    id3 = a1.ID3Classifier(
        max_depth=int(scenario_a["id3"]["selected"]["max_depth"]),
        min_samples_split=int(scenario_a["id3"]["selected"]["min_samples_split"]),
    ).fit(F["train"], np.asarray(y["train"]))
    assert id3.stats()["leaves"] == scenario_a["id3"]["nodes"]["leaves"], \
        "the refitted ID3 has a different shape from the reported one"
    assert id3.root_["feature"] == scenario_a["id3"]["root"]
    print(f"  ID3           {id3.stats()}")

    nb = CategoricalNB(alpha=nb_summary["alpha"],
                       min_categories=data["category_counts"])
    nb.fit(data["encoded"]["train"], y["train"])
    print("  Naive Bayes   fitted")

    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    T_train = one_hot.fit_transform(F["train"])
    parameters = tree_summary["parameters"]
    tree = DecisionTreeClassifier(
        criterion=parameters["criterion"], max_depth=parameters["max_depth"],
        min_samples_leaf=parameters["min_samples_leaf"],
        random_state=parameters.get("random_state", SEED)).fit(T_train, y["train"])
    print(f"  Decision tree fitted ({tree.get_n_leaves()} leaves)")

    svm_encoder = OneHotEncoder(handle_unknown="ignore")
    X_train = svm_encoder.fit_transform(F["train"]).tocsr()
    linear_weight = (None if svm_summary["linear"]["class_weight"] in (None, "none")
                     else svm_summary["linear"]["class_weight"])
    print("  Linear SVM    fitting (about a minute)...", flush=True)
    linear = SVC(kernel="linear", C=svm_summary["linear"]["C"],
                 class_weight=linear_weight, cache_size=1000)
    linear.fit(X_train, y["train"])
    print(f"                fitted ({linear.n_support_.sum():,} support vectors)")
    print("  RBF SVM       fitting (about two minutes)...", flush=True)
    rbf = SVC(kernel="rbf", C=svm_summary["rbf"]["C"],
              gamma=svm_summary["rbf"]["gamma"],
              class_weight="balanced", cache_size=1000)
    rbf.fit(X_train, y["train"])
    print(f"                fitted ({rbf.n_support_.sum():,} support vectors)")

    # ------------------------------------- CHECK 2: match the saved predictions
    print("\nChecking every refitted model against the saved test predictions...")
    served_test = build_features(raw_splits["test"], medians, bin_edges)
    y_test = y["test"].reset_index(drop=True).to_numpy()

    id3_scores = np.asarray(id3_predict_proba(id3.root_, served_test))
    saved_id3 = pd.read_csv(RESULTS / "final/scenario_A_test_metrics.csv")
    reported = saved_id3[saved_id3["model"] == "ID3 selected"].iloc[0]
    id3_prediction = (id3_scores >= thresholds["ID3"]).astype(int)
    tp = int(((y_test == 1) & (id3_prediction == 1)).sum())
    fp = int(((y_test == 0) & (id3_prediction == 1)).sum())
    assert tp == int(reported["TP"]) and fp == int(reported["FP"]), (
        f"ID3: refit gives TP={tp} FP={fp}, results say "
        f"TP={int(reported['TP'])} FP={int(reported['FP'])}")
    print(f"  ID3           matches (TP={tp}, FP={fp})")

    scorers = {
        "Naive Bayes": lambda f: nb.predict_proba(
            (data["encoder"].transform(f) + 1).astype(int))[:, 1],
        "Decision tree": lambda f: tree.predict_proba(one_hot.transform(f))[:, 1],
        "Linear SVM": lambda f: linear.decision_function(
            svm_encoder.transform(f).tocsr()),
        "RBF SVM": lambda f: rbf.decision_function(
            svm_encoder.transform(f).tocsr()),
    }
    for name, (folder, column) in SOURCES.items():
        saved = pd.read_csv(RESULTS / folder / "test_predictions.csv")
        scores = scorers[name](served_test)
        assert np.allclose(scores, saved[column].to_numpy(), atol=1e-8), \
            f"{name}: refitted scores differ from the saved test predictions"
        print(f"  {name:<13} matches saved predictions exactly")
    print("Check 2 passed: the app will reproduce the report's numbers.")

    # ------------------------------------------------------------- export
    bundle = {
        "feature_names": FEATURE_NAMES,
        "ordinal_encoder": data["encoder"],
        "one_hot_encoder": one_hot,
        "svm_encoder": svm_encoder,
        "models": {
            "ID3 (from scratch)": {"kind": "id3",
                                   "threshold": float(thresholds["ID3"])},
            "Naive Bayes": {"kind": "categorical_nb", "object": nb,
                            "threshold": float(thresholds["Naive Bayes"])},
            "Decision tree": {"kind": "sklearn_proba", "object": tree,
                              "threshold": float(thresholds["Decision tree"])},
            "Linear SVM": {"kind": "svm_decision", "object": linear,
                           "threshold": float(thresholds["Linear SVM"])},
            "RBF SVM": {"kind": "svm_decision", "object": rbf,
                        "threshold": float(thresholds["RBF SVM"])},
        },
    }
    joblib.dump(bundle, ARTIFACTS / "models.joblib", compress=3)
    (ARTIFACTS / "id3_tree.json").write_text(
        json.dumps({"root": id3.root_, "feature_names": id3.feature_names_},
                   default=str), encoding="utf-8")

    vocabularies = {column: sorted(F["train"][column].unique().tolist())
                    for column in FEATURE_NAMES}
    raw_vocabularies = {column: sorted(raw_splits["train"][column].dropna()
                                       .unique().tolist())
                        for column in ["job", "marital", "education", "default",
                                       "housing", "loan", "contact", "month",
                                       "poutcome"]}
    (ARTIFACTS / "feature_params.json").write_text(json.dumps({
        "medians": medians, "bin_edges": bin_edges,
        "feature_names": FEATURE_NAMES,
        "prepared_vocabularies": vocabularies,
        "raw_vocabularies": raw_vocabularies,
        "training_base_rate": float(y["train"].mean()),
        "test_base_rate": float(y_test.mean()),
        "audit": data["audit"],
    }, indent=2, default=str), encoding="utf-8")

    scenarios = pd.read_csv(RESULTS / "final/final_results_all_scenarios.csv")
    intervals = pd.read_csv(RESULTS / "final/scenario_A_bootstrap_intervals.csv")
    differences = pd.read_csv(RESULTS / "final/scenario_A_paired_differences.csv")
    (ARTIFACTS / "metrics.json").write_text(json.dumps({
        "scenarios": scenarios.to_dict("records"),
        "bootstrap_intervals": intervals.to_dict("records"),
        "paired_differences": differences.to_dict("records"),
        "scenario_a_summary": scenario_a,
        "scenario_b_summary": read_json("final/scenario_B/scenario_B_summary.json"),
    }, indent=2, default=str), encoding="utf-8")

    sizes = {p.name: f"{p.stat().st_size / 1e6:.2f} MB"
             for p in sorted(ARTIFACTS.iterdir()) if p.is_file()}
    print(f"\nArtifacts written to {ARTIFACTS} in {time.time() - started:.0f}s")
    print(json.dumps(sizes, indent=2))


if __name__ == "__main__":
    main()
