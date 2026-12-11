"""Categorical Naive Bayes, validation selection, and test evaluation.

Run: python naive_bayes.py
Requires data_preprocessing.py and bank_full.csv in the same folder.
No earlier script or notebook cell needs to be run. Plots are saved as PNGs.
"""
from pathlib import Path
import json
import platform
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
from data_preprocessing import SEED, parse_arguments, prepare_data, save_prepared_data
from sklearn.naive_bayes import CategoricalNB


def evaluate(name, target, prediction, probability, threshold):
    tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
    return {"model": name, "threshold": threshold,
            "accuracy": accuracy_score(target, prediction),
            "precision_yes": precision_score(target, prediction, zero_division=0),
            "recall_yes": recall_score(target, prediction, zero_division=0),
            "F1_yes": f1_score(target, prediction, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(target, prediction),
            "ROC_AUC": roc_auc_score(target, probability),
            "average_precision": average_precision_score(target, probability),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}



def choose_threshold(y_val, validation_scores):
    thresholds = np.round(np.arange(.05, .951, .01), 2)
    scores = [f1_score(y_val, validation_scores >= t, zero_division=0)
              for t in thresholds]
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(scores[best])


def save_evaluation(name, data, probabilities, threshold, output_dir):
    target = data["targets"]["test"]
    prediction = (probabilities >= threshold).astype(int)
    rows = [
        evaluate("Always no", target, np.zeros(len(target), dtype=int),
                 np.full(len(target), data["targets"]["train"].mean()), None),
        evaluate(name + " default", target, probabilities >= .5, probabilities, .5),
        evaluate(name + " selected", target, prediction, probabilities, threshold),
    ]
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "test_metrics.csv", index=False)
    pd.DataFrame({"source_csv_line": target.index + 2, "actual_y": target.values,
                  "probability_yes": probabilities, "prediction": prediction}).to_csv(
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
    fpr, tpr, _ = roc_curve(target, probabilities)
    precision, recall, _ = precision_recall_curve(target, probabilities)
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


def main():
    args = parse_arguments("Train and evaluate Categorical Naive Bayes", "naive_bayes")
    data = prepare_data(args.data)
    OUT = args.output
    save_prepared_data(data, OUT)
    F_train, F_val, F_test = [data["features"][name] for name in ["train", "validation", "test"]]
    N_train, N_val, N_test = [data["encoded"][name] for name in ["train", "validation", "test"]]
    y_train, y_val, y_test = [data["targets"][name] for name in ["train", "validation", "test"]]
    nb_encoder = data["encoder"]
    category_counts = data["category_counts"]

    # Choose smoothing on validation AP; fit only training rows.
    nb_candidates = []
    nb_models = []
    for alpha in [0.1, 1.0, 10.0]:
        model = CategoricalNB(alpha=alpha, min_categories=category_counts)
        model.fit(N_train, y_train)
        ap = average_precision_score(y_val, model.predict_proba(N_val)[:, 1])
        nb_candidates.append({"alpha": alpha, "validation_AP": ap})
        nb_models.append(model)
    nb_table = pd.DataFrame(nb_candidates)
    best_nb_index = int(nb_table["validation_AP"].idxmax())
    nb = nb_models[best_nb_index]


    print("Naive Bayes candidates:\n", nb_table.round(6).to_string(index=False))
    nb_table.to_csv(OUT / "naive_bayes_validation.csv", index=False)
    threshold, validation_f1 = choose_threshold(y_val, nb.predict_proba(N_val)[:, 1])

    # Freeze alpha and threshold before the held-out test evaluation.
    probabilities = nb.predict_proba(N_test)[:, 1]
    test_rows, prediction = save_evaluation("Naive Bayes", data, probabilities, threshold, OUT)

    # Verify one posterior manually and check an unseen category.
    example = N_test[0]
    log_scores = nb.class_log_prior_.copy()
    for j, category in enumerate(example):
        log_scores += nb.feature_log_prob_[j][:, category]
    posterior = np.exp(log_scores - np.max(log_scores))
    posterior /= posterior.sum()
    assert np.allclose(posterior, nb.predict_proba(N_test[:1])[0])
    example_feature = "poutcome"
    j = F_train.columns.get_loc(example_feature)
    code = int(example[j])
    example_details = {
        "source_csv_line": int(y_test.index[0] + 2),
        "actual": int(y_test.iloc[0]), "prepared_features": F_test.iloc[0].to_dict(),
        "class_counts": nb.class_count_.astype(int).tolist(),
        "class_priors": np.exp(nb.class_log_prior_).tolist(),
        "log_scores": log_scores.tolist(), "posterior_no_yes": posterior.tolist(),
        "selected_prediction": int(prediction[0]),
        "feature_example": {"name": example_feature, "value": F_test.iloc[0][example_feature],
                            "code": code, "number_of_categories": int(category_counts[j]),
                            "counts_by_class": nb.category_count_[j][:, code].astype(int).tolist(),
                            "likelihoods": np.exp(nb.feature_log_prob_[j][:, code]).tolist()}
    }
    unseen = F_val.iloc[[0]].copy()
    unseen["job"] = "a_new_job_category"
    unseen_codes = (nb_encoder.transform(unseen) + 1).astype(int)
    assert unseen_codes[0, F_train.columns.get_loc("job")] == 0
    assert np.isfinite(nb.predict_proba(unseen_codes)).all()
    for matrix in [N_train, N_val, N_test]:
        assert np.isfinite(matrix).all() and (matrix >= 0).all()
        assert (matrix < category_counts).all()
    assert "duration" not in F_train and "y" not in F_train
    assert F_train.shape[1] == 15
    assert np.array_equal(nb.class_count_, np.bincount(y_train, minlength=2))

    summary = {
        "model": "Categorical Naive Bayes", "alpha": nb.alpha,
        "validation_AP": float(nb_table.loc[best_nb_index, "validation_AP"]),
        "threshold": threshold, "validation_F1": validation_f1,
        "test_results": test_rows, "example": example_details,
        "audit": data["audit"], "versions": package_versions(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Verified manual probability agreement and unseen-category handling.")
    print("Saved results in:", OUT.resolve())


if __name__ == "__main__":
    main()
