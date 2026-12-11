"""Compare Naive Bayes, the decision tree and both SVMs on the same test rows.

Run: python compare_models.py
First run naive_bayes.py, decision_tree.py and svm_models.py so that their
results folders exist. Nothing is refitted; this script only reads each model's
saved test predictions, which were produced with settings frozen on validation.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, f1_score, roc_auc_score,
                             roc_curve, precision_recall_curve)

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results"
OUT = RESULTS / "comparison"
BOOTSTRAPS = 1000
SEED = 42

MODELS = {  # name -> (folder, score column)
    "Naive Bayes": ("naive_bayes", "probability_yes"),
    "Decision tree": ("decision_tree", "probability_yes"),
    "Linear SVM": ("svm/linear", "decision_score"),
    "RBF SVM": ("svm/rbf", "decision_score"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, (folder, column) in MODELS.items():
        path = RESULTS / folder / "test_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run that model's script first.")
        frames[name] = pd.read_csv(path)
    base = frames["Naive Bayes"]
    for name, frame in frames.items():       # every model must be scored on identical rows
        assert np.array_equal(frame["source_csv_line"], base["source_csv_line"]), name
        assert np.array_equal(frame["actual_y"], base["actual_y"]), name
    y = base["actual_y"].to_numpy()
    scores = {n: frames[n][MODELS[n][1]].to_numpy() for n in MODELS}
    predictions = {n: frames[n]["prediction"].to_numpy() for n in MODELS}

    def metrics(index, name):
        t, p, s = y[index], predictions[name][index], scores[name][index]
        tp = int(((t == 1) & (p == 1)).sum()); fp = int(((t == 0) & (p == 1)).sum())
        fn = int(((t == 1) & (p == 0)).sum())
        return {"F1": f1_score(t, p, zero_division=0), "AP": average_precision_score(t, s),
                "ROC_AUC": roc_auc_score(t, s), "TP": tp, "FP": fp, "FN": fn}

    full = np.arange(len(y))
    table = pd.DataFrame({n: metrics(full, n) for n in MODELS}).T
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS)]
    boot = {n: pd.DataFrame([metrics(d, n) for d in draws]) for n in MODELS}
    for metric in ["F1", "AP", "ROC_AUC"]:
        lo = [boot[n][metric].quantile(.025) for n in MODELS]
        hi = [boot[n][metric].quantile(.975) for n in MODELS]
        table[metric + "_95_low"], table[metric + "_95_high"] = lo, hi
    print(table.round(4).to_string())
    table.round(6).to_csv(OUT / "comparison_metrics.csv")

    # Paired bootstrap of the difference between RBF SVM and each other model.
    rows = []
    for other in ["Naive Bayes", "Decision tree", "Linear SVM"]:
        for metric in ["F1", "AP", "ROC_AUC"]:
            diff = boot["RBF SVM"][metric] - boot[other][metric]
            rows.append({"comparison": f"RBF SVM minus {other}", "metric": metric,
                         "observed_difference": float(table.loc["RBF SVM", metric] - table.loc[other, metric]),
                         "95_low": float(diff.quantile(.025)), "95_high": float(diff.quantile(.975)),
                         "interval_excludes_zero": bool(diff.quantile(.025) > 0 or diff.quantile(.975) < 0)})
    differences = pd.DataFrame(rows)
    print(differences.round(4).to_string(index=False))
    differences.round(6).to_csv(OUT / "paired_bootstrap_differences.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    styles = {"Naive Bayes": "-", "Decision tree": "--", "Linear SVM": ":", "RBF SVM": "-."}
    for name in MODELS:
        fpr, tpr, _ = roc_curve(y, scores[name])
        precision, recall, _ = precision_recall_curve(y, scores[name])
        axes[0].plot(fpr, tpr, styles[name], color="black", label=f"{name} ({table.loc[name, 'ROC_AUC']:.3f})")
        axes[1].plot(recall, precision, styles[name], color="black", label=f"{name} ({table.loc[name, 'AP']:.3f})")
    axes[0].plot([0, 1], [0, 1], color="black", lw=.5)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (AUC)")
    axes[1].axhline(y.mean(), color="black", lw=.5)
    axes[1].set(xlabel="Recall for yes", ylabel="Precision for yes", title="Precision recall curves (AP)")
    axes[0].legend(); axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    (OUT / "settings.json").write_text(json.dumps({"bootstrap_resamples": BOOTSTRAPS, "seed": SEED,
                                                   "test_rows": int(len(y))}, indent=2))
    print("Saved results in:", OUT.resolve())


if __name__ == "__main__":
    main()
