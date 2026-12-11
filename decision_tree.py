"""Decision tree using entropy and information gain, with test evaluation.

Run: python decision_tree.py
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
import inspect
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text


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
    args = parse_arguments("Train an information-gain decision tree", "decision_tree")
    data = prepare_data(args.data)
    OUT = args.output
    save_prepared_data(data, OUT)
    F_train, F_val, F_test = [data["features"][name] for name in ["train", "validation", "test"]]
    y_train, y_val, y_test = [data["targets"][name] for name in ["train", "validation", "test"]]

    # Learn one-hot categories from training rows only.
    if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
        tree_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    else:
        tree_encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)
    T_train = tree_encoder.fit_transform(F_train)
    T_val = tree_encoder.transform(F_val)
    tree_feature_names = tree_encoder.get_feature_names_out(F_train.columns)

    # Entropy splits maximize information gain. Select settings by validation AP.
    tree_candidates = []
    tree_models = []
    for depth in [3, 5, 8]:
        for leaf_size in [50, 100, 200]:
            model = DecisionTreeClassifier(
                criterion="entropy", max_depth=depth,
                min_samples_leaf=leaf_size, random_state=SEED
            )
            model.fit(T_train, y_train)
            ap = average_precision_score(y_val, model.predict_proba(T_val)[:, 1])
            tree_candidates.append({"max_depth": depth, "min_samples_leaf": leaf_size,
                                    "validation_AP": ap})
            tree_models.append(model)
    tree_table = pd.DataFrame(tree_candidates)
    best_tree_index = int(tree_table["validation_AP"].idxmax())
    tree = tree_models[best_tree_index]

    print("Tree candidates:\n", tree_table.round(6).to_string(index=False))
    tree_table.to_csv(OUT / "tree_validation.csv", index=False)
    threshold, validation_f1 = choose_threshold(y_val, tree.predict_proba(T_val)[:, 1])

    # Freeze depth, minimum leaf size and threshold before test evaluation.
    T_test = tree_encoder.transform(F_test)
    probabilities = tree.predict_proba(T_test)[:, 1]
    test_rows, prediction = save_evaluation("Decision tree", data, probabilities, threshold, OUT)

    # Save the top three node levels and every rule of the full fitted tree.
    fig, ax = plt.subplots(figsize=(17, 7))
    plot_tree(tree, max_depth=2, feature_names=list(tree_feature_names),
              class_names=["no", "yes"], filled=False, rounded=True, precision=3,
              fontsize=9, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT / "decision_tree_top_levels.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    rules = export_text(tree, feature_names=list(tree_feature_names),
                        max_depth=tree.get_depth(), show_weights=True, decimals=3)
    (OUT / "decision_tree_rules.txt").write_text(rules, encoding="utf-8")
    tr = tree.tree_
    left, right = tr.children_left[0], tr.children_right[0]
    root_gain = (tr.impurity[0]
                 - tr.n_node_samples[left] / tr.n_node_samples[0] * tr.impurity[left]
                 - tr.n_node_samples[right] / tr.n_node_samples[0] * tr.impurity[right])
    root_details = {
        "feature": str(tree_feature_names[tr.feature[0]]),
        "threshold": float(tr.threshold[0]), "information_gain_bits": float(root_gain),
        "depth": int(tree.get_depth()), "leaves": int(tree.get_n_leaves()), "nodes": int(tr.node_count),
        "nodes_for_calculation": [{"node": int(i), "samples": int(tr.n_node_samples[i]),
                                   "entropy": float(tr.impurity[i]),
                                   "class_counts": np.rint(tr.value[i, 0] / tr.value[i, 0].sum()
                                                            * tr.n_node_samples[i]).astype(int).tolist()}
                                  for i in [0, left, right]]
    }
    top_nodes = []
    pending = [(0, 0)]
    while pending:
        node_id, depth = pending.pop(0)
        feature_index = int(tr.feature[node_id])
        counts = np.rint(tr.value[node_id, 0] / tr.value[node_id, 0].sum()
                         * tr.n_node_samples[node_id]).astype(int)
        top_nodes.append({"id": int(node_id), "depth": depth,
                          "feature": str(tree_feature_names[feature_index]) if feature_index >= 0 else None,
                          "threshold": float(tr.threshold[node_id]),
                          "samples": int(tr.n_node_samples[node_id]), "counts_no_yes": counts.tolist(),
                          "left": int(tr.children_left[node_id]), "right": int(tr.children_right[node_id])})
        if depth < 2 and feature_index >= 0:
            pending.extend([(int(tr.children_left[node_id]), depth + 1),
                            (int(tr.children_right[node_id]), depth + 1)])
    root_details["top_nodes"] = top_nodes
    print(json.dumps(root_details, indent=2))
    print("Root and immediate branches:")
    print(export_text(tree, feature_names=list(tree_feature_names), max_depth=1))


    assert tree.tree_.n_node_samples[0] == len(y_train)
    summary = {
        "model": "Entropy decision tree",
        "parameters": {"criterion": "entropy", "max_depth": tree.max_depth,
                       "min_samples_leaf": tree.min_samples_leaf, "random_state": SEED},
        "validation_AP": float(tree_table.loc[best_tree_index, "validation_AP"]),
        "threshold": threshold, "validation_F1": validation_f1,
        "test_results": test_rows, "root": root_details,
        "encoded_features": T_train.shape[1], "audit": data["audit"],
        "versions": package_versions(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved results in:", OUT.resolve())


if __name__ == "__main__":
    main()
