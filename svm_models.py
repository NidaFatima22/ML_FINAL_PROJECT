"""Linear and non-linear (RBF kernel) soft-margin SVMs for Bank Marketing.

Run: python svm_models.py
Requires data_preprocessing.py and bank_full.csv in the same folder.
No earlier script or notebook cell needs to be run. Plots are saved as PNGs.

The SVMs reuse the exact cleaning, duplicate removal and stratified 60/20/20
split from data_preprocessing.py, so they are scored on the same test rows as
Naive Bayes and the decision tree. Fitting a 27,117 row SVM takes tens of
seconds to a few minutes, so the whole search takes roughly 15 to 30 minutes.
Every fitted candidate is cached in <output>/model_cache; if a run is
interrupted, start it again and finished candidates are reloaded.
Use --max-new-fits N to fit at most N new candidates per run (the test set is
only touched after every candidate has been fitted).
"""
from pathlib import Path
import argparse
import json
import platform
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from data_preprocessing import BASE_DIR, SEED, prepare_data, save_prepared_data

# Validation grids. C is the soft-margin trade-off of the lecture:
# minimize 1/2 |w|^2 + C * sum(slack). gamma is the RBF kernel width.
LINEAR_C = [0.01, 0.1, 1.0]
LINEAR_WEIGHTS = [None, "balanced"]            # "balanced" = larger C for class yes
RBF_C = [0.3, 1.0, 3.0]
RBF_GAMMA = [0.005, 0.02, 0.08]                # RBF models use balanced class weights


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate linear and RBF SVMs")
    parser.add_argument("--data", type=Path, help="Path to bank_full.csv")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results" / "svm",
                        help="Folder for generated results")
    parser.add_argument("--max-new-fits", type=int, default=None,
                        help="Fit at most this many new candidates, then stop")
    return parser.parse_args()


# ----------------------------------------------------------------- evaluation
def evaluate(name, target, prediction, score, threshold):
    tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
    return {"model": name, "threshold": threshold,
            "accuracy": accuracy_score(target, prediction),
            "precision_yes": precision_score(target, prediction, zero_division=0),
            "recall_yes": recall_score(target, prediction, zero_division=0),
            "F1_yes": f1_score(target, prediction, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(target, prediction),
            "ROC_AUC": roc_auc_score(target, score),
            "average_precision": average_precision_score(target, score),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def choose_threshold(y_val, validation_scores):
    """Best validation F1 over decision-score cut-offs (the SVM default is 0)."""
    low, high = np.percentile(validation_scores, [1, 99])
    thresholds = np.linspace(low, high, 197)
    scores = [f1_score(y_val, validation_scores >= t, zero_division=0) for t in thresholds]
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(scores[best])


def save_evaluation(name, target, scores, threshold, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction = (scores >= threshold).astype(int)
    rows = [
        evaluate("Always no", target, np.zeros(len(target), dtype=int),
                 np.zeros(len(target)), None),
        evaluate(name + " default", target, (scores >= 0).astype(int), scores, 0.0),
        evaluate(name + " selected", target, prediction, scores, threshold),
    ]
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "test_metrics.csv", index=False)
    pd.DataFrame({"source_csv_line": target.index + 2, "actual_y": target.values,
                  "decision_score": scores, "prediction": prediction}).to_csv(
                      output_dir / "test_predictions.csv", index=False)
    report = classification_report(target, prediction, labels=[0, 1],
                                   target_names=["no", "yes"], digits=4, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    print(results.round(6).to_string(index=False))
    print(report)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    cm = confusion_matrix(target, prediction, labels=[0, 1])
    axes[0].imshow(np.zeros((2, 2)), cmap="gray_r", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15, color="black")
    axes[0].axhline(.5, color="black", lw=1)
    axes[0].axvline(.5, color="black", lw=1)
    axes[0].set(xticks=[0, 1], xticklabels=["no", "yes"],
                yticks=[0, 1], yticklabels=["no", "yes"],
                xlabel="Predicted", ylabel="Actual", title=name)
    fpr, tpr, _ = roc_curve(target, scores)
    precision, recall, _ = precision_recall_curve(target, scores)
    axes[1].plot(fpr, tpr, color="black")
    axes[1].plot([0, 1], [0, 1], ":", color="black")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[2].plot(recall, precision, color="black")
    axes[2].axhline(target.mean(), ls=":", color="black")
    axes[2].set(xlabel="Recall for yes", ylabel="Precision for yes",
                title="Precision recall curve")
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rows, prediction


def package_versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__}


# ------------------------------------------------------------------ SVM tools
def make_model(kind, C, gamma, class_weight):
    if kind == "linear":
        return SVC(kernel="linear", C=C, class_weight=class_weight, cache_size=1000)
    return SVC(kernel="rbf", C=C, gamma=gamma, class_weight=class_weight, cache_size=1000)


def cached_scores(model, X, key):
    """decision_function with the result stored inside the cached model file,
    so a re-run does not repeat the slow scoring of 27,000 rows."""
    store = model.__dict__.setdefault("scores_", {})
    if key not in store:
        store[key] = model.decision_function(X)
        if getattr(model, "cache_path_", None):
            joblib.dump(model, model.cache_path_)
    return store[key]


def fit_or_load(kind, C, gamma, class_weight, X_train, y_train, cache_dir, tag, budget):
    """Fit one candidate on training rows only, or reload it from the cache."""
    key = f"{tag}_{kind}_C{C}_g{gamma}_w{class_weight}.joblib"
    path = cache_dir / key
    if path.is_file():
        model = joblib.load(path)
        model.cache_path_ = path
        return model, False
    if budget["left"] is not None and budget["left"] <= 0:
        return None, False
    model = make_model(kind, C, gamma, class_weight)
    start = time.time()
    model.fit(X_train, y_train)
    model.fit_seconds_ = time.time() - start
    model.cache_path_ = path
    assert model.fit_status_ == 0 and model.shape_fit_[0] == len(y_train)
    joblib.dump(model, path)
    if budget["left"] is not None:
        budget["left"] -= 1
    print(f"  fitted {key} in {model.fit_seconds_:.0f}s", flush=True)
    return model, True


def dual_values(model):
    """alpha_i * y_i for every support vector (sparse input gives a sparse matrix)."""
    dual = model.dual_coef_
    return np.asarray(dual.toarray() if hasattr(dual, "toarray") else dual).ravel()


def support_vector_stats(model, X, y, C, key="train"):
    """Support vectors, slack and (for the linear kernel) the margin width."""
    scores = cached_scores(model, X, key)
    signed = 2 * y.to_numpy() - 1
    slack = np.maximum(0.0, 1.0 - signed * scores)
    dual = np.abs(dual_values(model))
    limit = C * model.class_weight_[y.to_numpy()[model.support_]]
    bounded = np.isclose(dual, limit, rtol=1e-6, atol=1e-8)
    stats = {"support_vectors": int(len(dual)),
             "support_share_of_training": float(len(dual) / len(y)),
             "free_support_vectors_on_margin": int((~bounded).sum()),
             "bounded_support_vectors_alpha_equals_C": int(bounded.sum()),
             "training_rows_with_slack": int((slack > 1e-9).sum()),
             "training_share_with_slack": float((slack > 1e-9).mean()),
             "mean_slack": float(slack.mean())}
    if model.kernel == "linear":
        w = model.coef_.toarray().ravel()
        stats["w_norm"] = float(np.linalg.norm(w))
        stats["margin_width_2_over_norm_w"] = float(2 / np.linalg.norm(w))
    return stats


def candidate_row(model, kind, C, gamma, class_weight, X_val, y_val):
    val_scores = cached_scores(model, X_val, "validation")
    return {"kernel": kind, "C": C, "gamma": gamma,
            "class_weight": "none" if class_weight is None else class_weight,
            "validation_AP": average_precision_score(y_val, val_scores),
            "support_vectors": int(model.n_support_.sum()),
            "fit_seconds": round(float(model.fit_seconds_), 1)}


def rbf_decision_by_hand(model, gamma, X, chunk=500):
    """sum(alpha_i y_i exp(-gamma |x_i - x|^2)) + b without calling SVC."""
    sv = model.support_vectors_
    sv_sq = np.asarray(sv.multiply(sv).sum(axis=1)).ravel()
    coef = dual_values(model)
    out = np.empty(X.shape[0])
    for start in range(0, X.shape[0], chunk):
        block = X[start:start + chunk]
        block_sq = np.asarray(block.multiply(block).sum(axis=1)).ravel()
        dot = (block @ sv.T).toarray()
        dist = block_sq[:, None] + sv_sq[None, :] - 2 * dot
        out[start:start + chunk] = np.exp(-gamma * dist) @ coef + model.intercept_[0]
    return out


def plot_tuning(linear_table, rbf_table, path):
    """Black and white line plots of validation AP against C."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    styles = ["-", "--", ":", "-."]
    for k, (weight, part) in enumerate(linear_table.groupby("class_weight")):
        part = part.sort_values("C")
        axes[0].plot(part["C"], part["validation_AP"], styles[k], color="black", marker="o",
                     label=f"class weight: {weight}")
    axes[0].set(xscale="log", xlabel="C (soft-margin penalty)", ylabel="Validation average precision",
                title="Linear SVM")
    axes[0].legend()
    for k, (gamma, part) in enumerate(rbf_table.groupby("gamma")):
        part = part.sort_values("C")
        axes[1].plot(part["C"], part["validation_AP"], styles[k], color="black", marker="s",
                     label=f"gamma = {gamma:g}")
    axes[1].set(xscale="log", xlabel="C (soft-margin penalty)", ylabel="Validation average precision",
                title="RBF SVM (balanced class weights)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main():
    args = parse_args()
    data = prepare_data(args.data)
    OUT = args.output
    save_prepared_data(data, OUT)
    cache_dir = OUT / "model_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = data["audit"]["input_sha256"][:8]

    F_train, F_val, F_test = [data["features"][n] for n in ["train", "validation", "test"]]
    y_train, y_val, y_test = [data["targets"][n] for n in ["train", "validation", "test"]]

    # One-hot indicators are learned from training rows only. Unseen categories
    # become all-zero indicators. No scaling is needed for 0/1 columns.
    encoder = OneHotEncoder(handle_unknown="ignore")
    X_train = encoder.fit_transform(F_train).tocsr()
    X_val = encoder.transform(F_val).tocsr()
    feature_names = encoder.get_feature_names_out(F_train.columns)
    assert X_train.shape == (len(y_train), 100) and X_train.sum(axis=1).min() == 15

    # ---- validation search (training rows only are ever fitted) ----
    budget = {"left": args.max_new_fits}
    linear_rows, linear_models, rbf_rows, rbf_models = [], [], [], []
    print("Linear SVM candidates")
    for weight in LINEAR_WEIGHTS:
        for C in LINEAR_C:
            model, _ = fit_or_load("linear", C, "scale", weight, X_train, y_train,
                                   cache_dir, tag, budget)
            if model is not None:
                linear_models.append(((C, weight), model))
                linear_rows.append(candidate_row(model, "linear", C, np.nan, weight, X_val, y_val))
    print("RBF SVM candidates")
    for gamma in RBF_GAMMA:
        for C in RBF_C:
            model, _ = fit_or_load("rbf", C, gamma, "balanced", X_train, y_train,
                                   cache_dir, tag, budget)
            if model is not None:
                rbf_models.append(((C, gamma), model))
                rbf_rows.append(candidate_row(model, "rbf", C, gamma, "balanced", X_val, y_val))
    if len(linear_rows) < len(LINEAR_C) * len(LINEAR_WEIGHTS) or \
            len(rbf_rows) < len(RBF_C) * len(RBF_GAMMA):
        print(f"Progress saved ({len(linear_rows)} linear, {len(rbf_rows)} RBF candidates fitted). "
              "Run the script again to continue; the test set has not been used.")
        return

    linear_table, rbf_table = pd.DataFrame(linear_rows), pd.DataFrame(rbf_rows)
    print("Linear SVM validation:\n", linear_table.round(6).to_string(index=False))
    print("RBF SVM validation:\n", rbf_table.round(6).to_string(index=False))
    linear_table.to_csv(OUT / "svm_linear_validation.csv", index=False)
    rbf_table.to_csv(OUT / "svm_rbf_validation.csv", index=False)
    plot_tuning(linear_table, rbf_table, OUT / "svm_tuning.png")
    best_lin = int(linear_table["validation_AP"].idxmax())
    best_rbf = int(rbf_table["validation_AP"].idxmax())
    (lin_C, lin_weight), linear = linear_models[best_lin]
    (rbf_C, rbf_gamma), rbf = rbf_models[best_rbf]
    lin_val = cached_scores(linear, X_val, "validation")
    rbf_val = cached_scores(rbf, X_val, "validation")
    lin_threshold, lin_val_f1 = choose_threshold(y_val, lin_val)
    rbf_threshold, rbf_val_f1 = choose_threshold(y_val, rbf_val)

    # ---- freeze C, gamma, class weights and thresholds, then use the test set ----
    X_test = encoder.transform(F_test).tocsr()
    lin_test = cached_scores(linear, X_test, "test")
    rbf_test = cached_scores(rbf, X_test, "test")
    lin_rows, lin_pred = save_evaluation("Linear SVM", y_test, lin_test, lin_threshold, OUT / "linear")
    rbf_rows_test, rbf_pred = save_evaluation("RBF SVM", y_test, rbf_test, rbf_threshold, OUT / "rbf")

    # ---- support vectors, slack and margin on the training rows ----
    lin_stats = support_vector_stats(linear, X_train, y_train, lin_C)
    rbf_stats = support_vector_stats(rbf, X_train, y_train, rbf_C)
    print("Linear SVM support-vector statistics:", json.dumps(lin_stats, indent=2))
    print("RBF SVM support-vector statistics:", json.dumps(rbf_stats, indent=2))

    # ---- which indicators move the linear SVM score? ----
    w = linear.coef_.toarray().ravel()
    weights = pd.DataFrame({"feature": feature_names, "weight": w,
                            "training_rows": np.asarray(X_train.sum(axis=0)).ravel().astype(int)})
    weights.sort_values("weight", ascending=False).to_csv(OUT / "svm_linear_weights.csv", index=False)
    top_up = weights.nlargest(10, "weight").round(4).to_dict("records")
    top_down = weights.nsmallest(10, "weight").round(4).to_dict("records")

    # ---- verify the dual form w = sum(alpha_i y_i x_i) and decision values ----
    assert np.allclose(linear.coef_.toarray().ravel(),
                       (linear.support_vectors_.T @ dual_values(linear)))
    example = X_test[0]
    active = example.indices
    manual_linear = float(w[active].sum() + linear.intercept_[0])
    assert np.isclose(manual_linear, linear.decision_function(X_test[:1])[0])
    assert np.allclose(X_test @ w + linear.intercept_[0], lin_test)
    manual_rbf = rbf_decision_by_hand(rbf, rbf_gamma, X_test)
    assert np.allclose(manual_rbf, rbf_test, atol=1e-6)
    example_details = {
        "source_csv_line": int(y_test.index[0] + 2), "actual": int(y_test.iloc[0]),
        "prepared_features": F_test.iloc[0].to_dict(),
        "linear": {"bias_b": float(linear.intercept_[0]),
                   "active_indicator_weights": {feature_names[i]: round(float(w[i]), 6) for i in active},
                   "decision_value": manual_linear, "threshold": lin_threshold,
                   "prediction": int(lin_pred[0])},
        "rbf": {"intercept_b": float(rbf.intercept_[0]), "support_vector_terms": int(len(dual_values(rbf))),
                "decision_value": float(manual_rbf[0]), "threshold": rbf_threshold,
                "prediction": int(rbf_pred[0])},
    }

    # ---- unseen category and leakage checks (same style as the other models) ----
    unseen = F_val.iloc[[0]].copy()
    unseen["job"] = "a_new_job_category"
    unseen_row = encoder.transform(unseen)
    assert unseen_row.sum() == 14 and np.isfinite(linear.decision_function(unseen_row)).all()
    assert np.isfinite(rbf.decision_function(unseen_row)).all()
    assert "duration" not in F_train and "y" not in F_train and F_train.shape[1] == 15
    assert linear.shape_fit_[0] == rbf.shape_fit_[0] == len(y_train)

    summary = {
        "model": "Soft-margin SVM",
        "linear": {"C": lin_C, "class_weight": lin_weight,
                   "validation_AP": float(linear_table.loc[best_lin, "validation_AP"]),
                   "threshold": lin_threshold, "validation_F1": lin_val_f1,
                   "support": lin_stats, "test_results": lin_rows,
                   "top_positive_weights": top_up, "top_negative_weights": top_down},
        "rbf": {"C": rbf_C, "gamma": rbf_gamma, "class_weight": "balanced",
                "validation_AP": float(rbf_table.loc[best_rbf, "validation_AP"]),
                "threshold": rbf_threshold, "validation_F1": rbf_val_f1,
                "support": rbf_stats, "test_results": rbf_rows_test},
        "encoded_features": int(X_train.shape[1]), "example": example_details,
        "audit": data["audit"], "versions": package_versions(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("Verified w = sum(alpha_i y_i x_i), manual linear and RBF decision values, "
          "and unseen-category handling.")
    print("Saved results in:", OUT.resolve())


if __name__ == "__main__":
    main()
