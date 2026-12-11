"""Final project: unified comparison of ID3, Naive Bayes, entropy tree and SVMs.

Run:  python final_project.py --stage A     (random split comparison, EDA, figures)
      python final_project.py --stage B     (time-ordered re-test of all models)
      python final_project.py               (both stages)
Normally started by run_all.py after the earlier stages have written their results.

Scenario A uses the Assignment 2 random stratified 60/20/20 split and its 15
prepared categorical features. Naive Bayes, the entropy tree and both SVMs were
already scored by their own scripts; this file adds the native ID3 from
Assignment 1 on the same rows and compares all five on identical test records.

Scenario B uses the Assignment 1 time-ordered 70/15/15 split and its 10
features (no current-campaign fields) and refits every model on it.
All figures use black and white only.
"""
from pathlib import Path
import argparse
import contextlib
import io
import json
import platform
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.metrics import (average_precision_score, f1_score, roc_auc_score,
                             roc_curve, precision_recall_curve, confusion_matrix)
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import bank_id3 as a1
from data_preprocessing import BASE_DIR, SEED, prepare_data
from svm_models import evaluate, choose_threshold as choose_score_threshold

RESULTS = BASE_DIR / "results"
OUT = RESULTS / "final"
FIG = OUT / "figures"
BOOTSTRAPS = 1000
HATCHES = ["", "//", "xx", "..", "\\\\", "++"]
LINES = ["-", "--", ":", "-.", (0, (5, 1))]
MODEL_ORDER = ["ID3", "Naive Bayes", "Decision tree", "Linear SVM", "RBF SVM"]
plt.rcParams.update({"axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
                     "axes.edgecolor": "black", "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black", "font.size": 10})


# ------------------------------------------------------------------ helpers
def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def probability_threshold(y_val, scores):
    thresholds = np.round(np.arange(.05, .951, .01), 2)
    f1s = [f1_score(y_val, scores >= t, zero_division=0) for t in thresholds]
    best = int(np.argmax(f1s))
    return float(thresholds[best]), float(f1s[best])


def id3_grid(X_train, y_train, X_val, y_val):
    """Validation grid for the from-scratch ID3 of Assignment 1 (selection by validation AP)."""
    rows, models = [], []
    for depth in [3, 5, 8, None]:
        for min_split in [2, 50, 200, 500]:
            model = a1.ID3Classifier(max_depth=depth, min_samples_split=min_split).fit(X_train, np.asarray(y_train))
            p_val = model.predict_details(X_val)["p_yes"].to_numpy()
            rows.append({"max_depth": "unlimited" if depth is None else depth, "min_samples_split": min_split,
                         **model.stats(), "validation_AP": average_precision_score(y_val, p_val)})
            models.append(model)
    table = pd.DataFrame(rows)
    best = max(range(len(rows)), key=lambda i: (rows[i]["validation_AP"], -rows[i]["nodes"]))
    return models[best], table, best


def metric_rows(name, y, score, threshold, default_threshold, strict_default=False):
    """Always-no, default-threshold and selected-threshold rows for one model."""
    default = (score > default_threshold) if strict_default else (score >= default_threshold)
    return [evaluate(name + " default", y, default.astype(int), score, default_threshold),
            evaluate(name + " selected", y, (score >= threshold).astype(int), score, threshold)]


def bootstrap(y, scores, preds, seed=SEED):
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS)]
    out = {}
    for name in scores:
        out[name] = pd.DataFrame([{"F1": f1_score(y[d], preds[name][d], zero_division=0),
                                   "AP": average_precision_score(y[d], scores[name][d]),
                                   "ROC_AUC": roc_auc_score(y[d], scores[name][d])} for d in draws])
    return out


def bar_with_hatch(ax, labels, values, errors=None, title="", ylabel=""):
    for i, v in enumerate(values):
        ax.bar(i, v, color="white", edgecolor="black", hatch=HATCHES[i % len(HATCHES)], linewidth=1)
        ax.text(i, v + (errors[1][i] if errors is not None else 0) + .01, f"{v:.3f}", ha="center", fontsize=8)
    if errors is not None:
        ax.errorbar(range(len(values)), values, yerr=errors, fmt="none", ecolor="black", capsize=3)
    ax.set(xticks=range(len(labels)), xticklabels=labels, title=title, ylabel=ylabel)
    ax.tick_params(axis="x", labelrotation=20)


def confusion_panels(models_metrics, path, title):
    fig, axes = plt.subplots(1, len(models_metrics), figsize=(3.1 * len(models_metrics), 3.3))
    for ax, (name, m) in zip(np.atleast_1d(axes), models_metrics.items()):
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(np.zeros((2, 2)), cmap="gray_r", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12)
        ax.axhline(.5, color="black", lw=1)
        ax.axvline(.5, color="black", lw=1)
        ax.set(xticks=[0, 1], xticklabels=["no", "yes"], yticks=[0, 1], yticklabels=["no", "yes"],
               xlabel="Predicted", title=name)
    np.atleast_1d(axes)[0].set_ylabel("Actual")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    save(fig, path)


def curve_panels(y, scores, aucs, aps, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for k, name in enumerate(scores):
        fpr, tpr, _ = roc_curve(y, scores[name])
        prec, rec, _ = precision_recall_curve(y, scores[name])
        axes[0].plot(fpr, tpr, linestyle=LINES[k], color="black", label=f"{name} ({aucs[name]:.3f})")
        axes[1].plot(rec, prec, linestyle=LINES[k], color="black", label=f"{name} ({aps[name]:.3f})")
    axes[0].plot([0, 1], [0, 1], color="black", lw=.4)
    axes[1].axhline(y.mean(), color="black", lw=.4)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (AUC)")
    axes[1].set(xlabel="Recall for yes", ylabel="Precision for yes", title="Precision recall curves (AP)")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, path)


# ---------------------------------------------------------------------- EDA
def eda(data_path):
    raw = pd.read_csv(data_path, sep=";")
    for col in raw.columns:
        if pd.api.types.is_string_dtype(raw[col]):
            raw[col] = raw[col].str.strip().str.lower()
    raw["yes"] = (raw["y"] == "yes").astype(int)
    months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    counts = raw["y"].value_counts()
    for i, label in enumerate(["no", "yes"]):
        axes[0, 0].bar(i, counts[label], color="white", edgecolor="black", hatch=HATCHES[i])
        axes[0, 0].text(i, counts[label] + 400, f"{counts[label]:,}\n({100 * counts[label] / len(raw):.2f}%)", ha="center")
    axes[0, 0].set(xticks=[0, 1], xticklabels=["no", "yes"], title="Target classes", ylabel="Customers",
                   ylim=(0, counts.max() * 1.18))
    rate = raw.groupby("month")["yes"].mean().reindex(months) * 100
    axes[0, 1].bar(range(12), rate.values, color="white", edgecolor="black", hatch="//")
    axes[0, 1].axhline(raw["yes"].mean() * 100, color="black", ls=":")
    axes[0, 1].set(xticks=range(12), xticklabels=months, title="Yes rate by contact month (%)", ylabel="% yes")
    axes[0, 1].tick_params(axis="x", labelrotation=45)
    pout = raw.groupby("poutcome")["yes"].mean().sort_values() * 100
    axes[0, 2].barh(range(len(pout)), pout.values, color="white", edgecolor="black", hatch="xx")
    axes[0, 2].axvline(raw["yes"].mean() * 100, color="black", ls=":")
    axes[0, 2].set(yticks=range(len(pout)), yticklabels=pout.index, title="Yes rate by previous outcome (%)")
    job = raw.groupby("job")["yes"].mean().sort_values() * 100
    axes[1, 0].barh(range(len(job)), job.values, color="white", edgecolor="black", hatch="..")
    axes[1, 0].axvline(raw["yes"].mean() * 100, color="black", ls=":")
    axes[1, 0].set(yticks=range(len(job)), yticklabels=job.index, title="Yes rate by job (%)")
    age_group = pd.cut(raw["age"], [0, 29, 39, 49, 59, 120], labels=["<30", "30-39", "40-49", "50-59", "60+"])
    arate = raw.groupby(age_group, observed=True)["yes"].mean() * 100
    axes[1, 1].bar(range(len(arate)), arate.values, color="white", edgecolor="black", hatch="\\\\")
    axes[1, 1].axhline(raw["yes"].mean() * 100, color="black", ls=":")
    axes[1, 1].set(xticks=range(len(arate)), xticklabels=arate.index, title="Yes rate by age group (%)")
    dur = pd.qcut(raw["duration"], 5, duplicates="drop")
    drate = raw.groupby(dur, observed=True)["yes"].mean() * 100
    axes[1, 2].bar(range(len(drate)), drate.values, color="white", edgecolor="black", hatch="++")
    axes[1, 2].set(xticks=range(len(drate)), xticklabels=[f"Q{i + 1}" for i in range(len(drate))],
                   title="Yes rate by call duration quintile (%)\nduration is excluded from all models",
                   xlabel="Call duration, short to long")
    fig.suptitle("Dotted lines mark the overall yes rate of 11.70%", y=1.0)
    fig.tight_layout()
    save(fig, "fig01_eda_target_and_categories.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    specs = [("age", None, "Age (years)"), ("balance", (1, 99), "Balance in euros (1st to 99th percentile)"),
             ("campaign", (0, 20), "Contacts in this campaign (capped at 20)"),
             ("pdays", None, "Days since previous campaign contact (previously contacted only)")]
    for ax, (col, clip, label) in zip(axes.ravel(), specs):
        values = raw[raw["pdays"] >= 0] if col == "pdays" else raw
        series = values[col]
        if clip == (1, 99):
            lo, hi = np.percentile(series, clip)
        elif clip:
            lo, hi = clip
        else:
            lo, hi = series.min(), series.max()
        for k, (cls, style) in enumerate([(0, "-"), (1, "--")]):
            ax.hist(values.loc[values["yes"] == cls, col].clip(lo, hi), bins=30, range=(lo, hi), density=True,
                    histtype="step", color="black", linestyle=style, linewidth=1.4,
                    label="no" if cls == 0 else "yes")
        ax.set(xlabel=label, ylabel="Density")
        ax.legend()
    fig.tight_layout()
    save(fig, "fig02_numeric_distributions.png")
    return {"rows": int(len(raw)), "yes_rate": float(raw["yes"].mean()),
            "yes_rate_by_duration_quintile": [round(float(v), 2) for v in drate.values]}


# ----------------------------------------------------- ID3 diagram and gain
def draw_root_split(model, path):
    root = model.root_
    kids = list(root["children"].items())
    k = len(kids)
    fig, ax = plt.subplots(figsize=(max(9.5, 1.45 * k), 3.6))
    ax.axis("off")
    ax.set(xlim=(0, k), ylim=(.3, 1))
    ax.text(k / 2, .97, f"Root: {root['feature']}\nn = {root['n']:,}, yes {100 * root['p_yes']:.1f}%\n"
            f"entropy {root['entropy']:.4f} bits, gain {root['gain']:.4f} bits", ha="center", va="top",
            bbox=dict(boxstyle="round", fc="white", ec="black"))
    for i, (value, child) in enumerate(kids):
        x = i + .5
        ax.annotate("", xy=(x, .55), xytext=(k / 2, .74), arrowprops=dict(arrowstyle="-", color="black"))
        label = (f"{value}\nn = {child['n']:,}\nyes {100 * child['p_yes']:.1f}%\n"
                 + (f"next: {child['feature']}" if child["feature"] else "leaf"))
        ax.text(x, .52, label, ha="center", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round", fc="white", ec="black"))
    save(fig, path)


# ================================================================ SCENARIO A
def scenario_a(args):
    OUT.mkdir(parents=True, exist_ok=True)
    data = quiet(prepare_data, args.data)
    F, y = data["features"], data["targets"]
    y_test = y["test"].reset_index(drop=True).to_numpy()
    eda_info = eda(args.data if args.data else BASE_DIR / "bank_full.csv")

    # ---- native ID3 (Assignment 1) on the Assignment 2 split and features ----
    id3, id3_table, best = id3_grid(F["train"], y["train"], F["validation"], y["validation"])
    id3_table.to_csv(OUT / "scenario_A_id3_validation.csv", index=False)
    p_val = id3.predict_details(F["validation"])["p_yes"].to_numpy()
    id3_threshold, id3_val_f1 = probability_threshold(y["validation"], p_val)
    id3_test = id3.predict_details(F["test"])
    id3_scores = id3_test["p_yes"].to_numpy()
    id3.rules().to_csv(OUT / "scenario_A_id3_rules.csv", index=False)
    gains = pd.DataFrame({"feature": F["train"].columns,
                          "information_gain_bits": [a1.information_gain(F["train"][c], y["train"]) for c in F["train"].columns]
                          }).sort_values("information_gain_bits", ascending=False)
    gains.to_csv(OUT / "scenario_A_id3_root_gain.csv", index=False)
    assert id3.root_["feature"] == gains.iloc[0]["feature"] and set(id3.fit_rows_) == set(F["train"].index)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ordered = gains.iloc[::-1]
    ax.barh(range(len(ordered)), ordered["information_gain_bits"], color="white", edgecolor="black", hatch="//")
    ax.set(yticks=range(len(ordered)), yticklabels=ordered["feature"], xlabel="Information gain at the root (bits)",
           title="Root information gain of each feature (training rows)")
    fig.tight_layout()
    save(fig, "fig04_id3_root_information_gain.png")
    draw_root_split(id3, "fig05_id3_root_split.png")

    # ---- load the models scored by the earlier stages ----
    sources = {"Naive Bayes": ("naive_bayes", "probability_yes"), "Decision tree": ("decision_tree", "probability_yes"),
               "Linear SVM": ("svm/linear", "decision_score"), "RBF SVM": ("svm/rbf", "decision_score")}
    scores = {"ID3": id3_scores}
    preds = {"ID3": (id3_scores >= id3_threshold).astype(int)}
    thresholds = {"ID3": id3_threshold}
    test_lines = (y["test"].index.to_numpy() + 2)
    for name, (folder, column) in sources.items():
        path = RESULTS / folder / "test_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run run_all.py (or that stage) first.")
        frame = pd.read_csv(path)
        assert np.array_equal(frame["source_csv_line"].to_numpy(), test_lines), name
        assert np.array_equal(frame["actual_y"].to_numpy(), y_test), name
        scores[name] = frame[column].to_numpy()
        preds[name] = frame["prediction"].to_numpy()
        metrics_file = pd.read_csv(RESULTS / folder / "test_metrics.csv")
        thresholds[name] = float(metrics_file[metrics_file["model"].str.contains("selected")]["threshold"].iloc[0])
    defaults = {"ID3": (0.5, True), "Naive Bayes": (0.5, False), "Decision tree": (0.5, False),
                "Linear SVM": (0.0, False), "RBF SVM": (0.0, False)}

    rows = [evaluate("Always no", y_test, np.zeros(len(y_test), dtype=int), np.zeros(len(y_test)), None),
            evaluate("Always yes", y_test, np.ones(len(y_test), dtype=int), np.zeros(len(y_test)), None)]
    selected = {}
    for name in MODEL_ORDER:
        default_rows = metric_rows(name, y_test, scores[name], thresholds[name], defaults[name][0], defaults[name][1])
        rows.extend(default_rows)
        selected[name] = default_rows[1]
        # the saved predictions of earlier stages must equal the recomputed selected predictions
        assert np.array_equal(preds[name], (scores[name] >= thresholds[name]).astype(int)), name
    table = pd.DataFrame(rows)
    table.insert(0, "scenario", "A random 60/20/20")
    table.to_csv(OUT / "scenario_A_test_metrics.csv", index=False)
    print(table.drop(columns="scenario").round(4).to_string(index=False))

    boot = bootstrap(y_test, scores, preds)
    ci = []
    for name in MODEL_ORDER:
        row = {"model": name}
        for metric, base in [("F1", selected[name]["F1_yes"]), ("AP", selected[name]["average_precision"]),
                             ("ROC_AUC", selected[name]["ROC_AUC"])]:
            row[metric] = base
            row[metric + "_low"] = float(boot[name][metric].quantile(.025))
            row[metric + "_high"] = float(boot[name][metric].quantile(.975))
        ci.append(row)
    ci = pd.DataFrame(ci)
    ci.to_csv(OUT / "scenario_A_bootstrap_intervals.csv", index=False)
    diffs = []
    for other in MODEL_ORDER:
        if other == "RBF SVM":
            continue
        for metric in ["F1", "AP", "ROC_AUC"]:
            d = boot["RBF SVM"][metric] - boot[other][metric]
            observed = float(ci.set_index("model").loc["RBF SVM", metric] - ci.set_index("model").loc[other, metric])
            diffs.append({"comparison": f"RBF SVM minus {other}", "metric": metric, "observed": observed,
                          "low": float(d.quantile(.025)), "high": float(d.quantile(.975)),
                          "excludes_zero": bool(d.quantile(.025) > 0 or d.quantile(.975) < 0)})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(OUT / "scenario_A_paired_differences.csv", index=False)
    print(diffs.round(4).to_string(index=False))

    # ---- figures ----
    confusion_panels({n: selected[n] for n in MODEL_ORDER}, "fig07_confusion_matrices_scenario_A.png",
                     "Scenario A: confusion matrices at validation-selected thresholds")
    curve_panels(y_test, {n: scores[n] for n in MODEL_ORDER},
                 {n: selected[n]["ROC_AUC"] for n in MODEL_ORDER}, {n: selected[n]["average_precision"] for n in MODEL_ORDER},
                 "fig08_roc_pr_scenario_A.png")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, metric, label in zip(axes, ["F1", "AP", "ROC_AUC"], ["F1 for yes", "Average precision", "ROC AUC"]):
        vals = ci[metric].to_numpy()
        err = [vals - ci[metric + "_low"].to_numpy(), ci[metric + "_high"].to_numpy() - vals]
        bar_with_hatch(ax, MODEL_ORDER, vals, err, title=label + " (95% bootstrap interval)")
        ax.set_ylim(0, max(ci[metric + "_high"]) + .08)
    fig.tight_layout()
    save(fig, "fig09_metric_comparison_scenario_A.png")

    tree_val = pd.read_csv(RESULTS / "decision_tree" / "tree_validation.csv")
    nb_val = pd.read_csv(RESULTS / "naive_bayes" / "naive_bayes_validation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for k, (ms, part) in enumerate(id3_table.groupby("min_samples_split")):
        part = part.assign(order=part["max_depth"].map(lambda d: 99 if d == "unlimited" else int(d))).sort_values("order")
        axes[0].plot(range(len(part)), part["validation_AP"], LINES[k], color="black", marker="o", label=f"min split {ms}")
        axes[0].set_xticks(range(len(part)))
        axes[0].set_xticklabels(part["max_depth"].astype(str))
    axes[0].set(xlabel="max depth", ylabel="Validation AP", title="ID3 (from scratch)")
    axes[0].legend(fontsize=8)
    for k, (leaf, part) in enumerate(tree_val.groupby("min_samples_leaf")):
        axes[1].plot(part["max_depth"], part["validation_AP"], LINES[k], color="black", marker="s", label=f"min leaf {leaf}")
    axes[1].set(xlabel="max depth", ylabel="Validation AP", title="Entropy tree (scikit-learn)")
    axes[1].legend(fontsize=8)
    axes[2].plot(range(len(nb_val)), nb_val["validation_AP"], "-", color="black", marker="^")
    axes[2].set(xticks=range(len(nb_val)), xticklabels=nb_val["alpha"].astype(str), xlabel="alpha",
                ylabel="Validation AP", title="Categorical Naive Bayes")
    fig.tight_layout()
    save(fig, "fig06_validation_tuning_id3_tree_nb.png")

    weights = pd.read_csv(RESULTS / "svm" / "svm_linear_weights.csv").sort_values("weight")
    shown = pd.concat([weights.head(8), weights.tail(8)])
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.barh(range(len(shown)), shown["weight"], color=["white"] * 8 + ["black"] * 8, edgecolor="black")
    ax.axvline(0, color="black", lw=.8)
    ax.set(yticks=range(len(shown)), yticklabels=shown["feature"], xlabel="Linear SVM weight",
           title="Largest linear SVM weights (white lowers, black raises the yes score)")
    fig.tight_layout()
    save(fig, "fig10_linear_svm_weights.png")

    summary = {"eda": eda_info,
               "id3": {"selected": id3_table.iloc[best].to_dict(), "threshold": id3_threshold, "validation_F1": id3_val_f1,
                       "nodes": id3.stats(), "root": id3.root_["feature"], "root_gain_bits": id3.root_["gain"],
                       "root_entropy_bits": id3.root_["entropy"],
                       "unseen_branch_fallback_test_rows": int(id3_test["used_fallback"].sum())},
               "thresholds": thresholds, "test_rows": int(len(y_test))}
    (OUT / "scenario_A_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("Scenario A saved in:", OUT.resolve())


# ================================================================ SCENARIO B
def scenario_b(args):
    OUT.mkdir(parents=True, exist_ok=True)
    folder = OUT / "scenario_B"
    cache = folder / "svm_cache"
    cache.mkdir(parents=True, exist_ok=True)
    bundle = a1.prepare(args.data if args.data else BASE_DIR / "bank_full.csv", folder / "a1_prepared")
    audit = a1.leakage_audit(bundle)
    (folder / "leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = [bundle["prepared"][n] for n in ["train", "validation", "test"]]
    y_train, y_val, y_test = [np.asarray(v) for v in (y_train, y_val, y_test)]
    results, scores, thresholds, val_scores = {}, {}, {}, {}

    # native ID3
    id3, id3_table, best = id3_grid(X_train, y_train, X_val, y_val)
    id3_table.to_csv(folder / "id3_validation.csv", index=False)
    val_scores["ID3"] = id3.predict_details(X_val)["p_yes"].to_numpy()
    scores["ID3"] = id3.predict_details(X_test)["p_yes"].to_numpy()

    # naive bayes
    nb_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    N_train = (nb_encoder.fit_transform(X_train) + 1).astype(int)
    N_val, N_test = [(nb_encoder.transform(X) + 1).astype(int) for X in (X_val, X_test)]
    capacity = np.array([len(c) + 1 for c in nb_encoder.categories_])
    nb_rows, nb_models = [], []
    for alpha in [0.1, 1.0, 10.0]:
        model = CategoricalNB(alpha=alpha, min_categories=capacity).fit(N_train, y_train)
        nb_rows.append({"alpha": alpha, "validation_AP": average_precision_score(y_val, model.predict_proba(N_val)[:, 1])})
        nb_models.append(model)
    nb = nb_models[int(np.argmax([r["validation_AP"] for r in nb_rows]))]
    pd.DataFrame(nb_rows).to_csv(folder / "naive_bayes_validation.csv", index=False)
    val_scores["Naive Bayes"] = nb.predict_proba(N_val)[:, 1]
    scores["Naive Bayes"] = nb.predict_proba(N_test)[:, 1]

    # entropy tree
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)
    T_train = encoder.fit_transform(X_train).tocsr()
    T_val, T_test = encoder.transform(X_val).tocsr(), encoder.transform(X_test).tocsr()
    tree_rows, tree_models = [], []
    for depth in [3, 5, 8]:
        for leaf in [50, 100, 200]:
            model = DecisionTreeClassifier(criterion="entropy", max_depth=depth, min_samples_leaf=leaf,
                                           random_state=SEED).fit(T_train, y_train)
            tree_rows.append({"max_depth": depth, "min_samples_leaf": leaf,
                              "validation_AP": average_precision_score(y_val, model.predict_proba(T_val)[:, 1])})
            tree_models.append(model)
    tree = tree_models[int(np.argmax([r["validation_AP"] for r in tree_rows]))]
    pd.DataFrame(tree_rows).to_csv(folder / "tree_validation.csv", index=False)
    val_scores["Decision tree"] = tree.predict_proba(T_val)[:, 1]
    scores["Decision tree"] = tree.predict_proba(T_test)[:, 1]

    # SVMs: settings chosen in scenario A are reused; thresholds are re-chosen on the validation period
    svm_settings = {"Linear SVM": dict(kernel="linear", C=0.1, class_weight="balanced"),
                    "RBF SVM": dict(kernel="rbf", C=1.0, gamma=0.02, class_weight="balanced")}
    for name, setting in svm_settings.items():
        path = cache / (name.replace(" ", "_") + ".joblib")
        if path.is_file():
            model = joblib.load(path)
        else:
            model = SVC(cache_size=1000, **setting).fit(T_train, y_train)
            joblib.dump(model, path)
            print(f"  fitted {name} on the time-ordered training period", flush=True)
        val_scores[name] = model.decision_function(T_val)
        scores[name] = model.decision_function(T_test)

    rows = [evaluate("Always no", y_test, np.zeros(len(y_test), dtype=int), np.zeros(len(y_test)), None),
            evaluate("Always yes", y_test, np.ones(len(y_test), dtype=int), np.zeros(len(y_test)), None)]
    selected, gap_rows = {}, []
    for name in MODEL_ORDER:
        if "SVM" in name:
            thresholds[name], val_f1 = choose_score_threshold(y_val, val_scores[name])
            default, strict = 0.0, False
        else:
            thresholds[name], val_f1 = probability_threshold(y_val, val_scores[name])
            default, strict = 0.5, name == "ID3"
        pair = metric_rows(name, y_test, scores[name], thresholds[name], default, strict)
        rows.extend(pair)
        selected[name] = pair[1]
        gap_rows.append({"model": name, "validation_F1": val_f1, "test_F1": pair[1]["F1_yes"],
                         "validation_AP": average_precision_score(y_val, val_scores[name]),
                         "test_AP": pair[1]["average_precision"], "threshold": thresholds[name]})
    table = pd.DataFrame(rows)
    table.insert(0, "scenario", "B time-ordered 70/15/15")
    table.to_csv(folder / "scenario_B_test_metrics.csv", index=False)
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(folder / "scenario_B_validation_vs_test.csv", index=False)
    print(table.drop(columns="scenario").round(4).to_string(index=False))

    confusion_panels({n: selected[n] for n in MODEL_ORDER}, "fig13_confusion_matrices_scenario_B.png",
                     "Scenario B (time-ordered): confusion matrices at validation-selected thresholds")
    curve_panels(y_test, {n: scores[n] for n in MODEL_ORDER}, {n: selected[n]["ROC_AUC"] for n in MODEL_ORDER},
                 {n: selected[n]["average_precision"] for n in MODEL_ORDER}, "fig12_roc_pr_scenario_B.png")

    split_a = pd.read_csv(RESULTS / "svm" / "split_summary.csv")
    split_b = pd.DataFrame(bundle["split_summary"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    width = .38
    for k, (label, vals) in enumerate([("A random", split_a["yes_percent"].to_numpy()),
                                       ("B time-ordered", 100 * split_b["yes_rate"].to_numpy())]):
        axes[0].bar(np.arange(3) + (k - .5) * width, vals, width, color="white", edgecolor="black",
                    hatch=HATCHES[k * 2], label=label)
        for i, v in enumerate(vals):
            axes[0].text(i + (k - .5) * width, v + .6, f"{v:.1f}", ha="center", fontsize=8)
    axes[0].set(xticks=range(3), xticklabels=["train", "validation", "test"], ylabel="% subscribers",
                title="Share of subscribers in each partition")
    axes[0].legend()
    for ax, (v_col, t_col, label) in zip(axes[1:], [("validation_F1", "test_F1", "F1 for yes"),
                                                   ("validation_AP", "test_AP", "Average precision")]):
        x = np.arange(len(gaps))
        ax.bar(x - width / 2, gaps[v_col], width, color="white", edgecolor="black", hatch="//", label="validation")
        ax.bar(x + width / 2, gaps[t_col], width, color="white", edgecolor="black", hatch="xx", label="test")
        ax.set(xticks=x, xticklabels=gaps["model"], ylabel=label, title=f"{label}: validation vs test period")
        ax.tick_params(axis="x", labelrotation=20)
        ax.legend()
    axes[2].axhline(y_test.mean(), color="black", ls=":")        # AP of a model with no skill
    axes[1].axhline(2 * y_test.mean() / (1 + y_test.mean()), color="black", ls=":")  # F1 of always yes
    fig.tight_layout()
    save(fig, "fig11_time_shift_scenario_B.png")

    summary = {"split": bundle["split_summary"], "leakage_checks_passed": audit["all_automated_checks_passed"],
               "thresholds": thresholds, "test_yes_rate": float(y_test.mean()),
               "id3_selected": id3_table.iloc[best].to_dict(), "svm_settings": svm_settings,
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "scikit-learn": sklearn.__version__}}
    (folder / "scenario_B_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("Scenario B saved in:", folder.resolve())


def main():
    parser = argparse.ArgumentParser(description="Final project: unified comparison")
    parser.add_argument("--data", type=Path, help="Path to bank_full.csv")
    parser.add_argument("--stage", choices=["A", "B", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("A", "all"):
        scenario_a(args)
    if args.stage in ("B", "all"):
        scenario_b(args)
    A, B = OUT / "scenario_A_test_metrics.csv", OUT / "scenario_B" / "scenario_B_test_metrics.csv"
    if A.is_file() and B.is_file():
        pd.concat([pd.read_csv(A), pd.read_csv(B)]).to_csv(OUT / "final_results_all_scenarios.csv", index=False)
        print("Combined results saved:", (OUT / "final_results_all_scenarios.csv").resolve())


if __name__ == "__main__":
    main()
