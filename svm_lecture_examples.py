"""Lecture SVM examples solved by hand-style linear algebra and checked with scikit-learn.

Run: python svm_lecture_examples.py
Needs only numpy, matplotlib and scikit-learn (no dataset). Saves a PNG and a JSON file.

Method from the lecture slides: for the support vectors s_i (augmented with a 1
as bias input) solve  sum_j alpha_j (s~_j . s~_i) = y_i  for the alphas, then
w~ = sum_i alpha_i s~_i. The last entry of w~ is b and the rest is w.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC

OUT = Path(__file__).resolve().parent / "results" / "svm_lecture"


def solve_by_support_vectors(support_vectors, labels):
    """Return alpha, w and b from the given support vectors (lecture procedure)."""
    S = np.asarray(support_vectors, dtype=float)
    S_aug = np.hstack([S, np.ones((len(S), 1))])
    alpha = np.linalg.solve(S_aug @ S_aug.T, np.asarray(labels, dtype=float))
    w_aug = alpha @ S_aug
    return alpha, w_aug[:-1], float(w_aug[-1])


def sklearn_hard_margin(points, labels):
    """A very large C approximates the hard-margin SVM of the slides."""
    model = SVC(kernel="linear", C=1e6, tol=1e-10).fit(points, labels)
    return model, model.coef_.ravel(), float(model.intercept_[0])


def phi(point):
    """Slide mapping of the non-linear example."""
    x1, x2 = point
    if np.hypot(x1, x2) > 2:
        return np.array([4 - x2 + abs(x1 - x2), 4 - x1 + abs(x1 - x2)])
    return np.array([x1, x2])


def draw(ax, positives, negatives, w, b, support, title, margin=True):
    positives, negatives = np.asarray(positives, float), np.asarray(negatives, float)
    ax.scatter(*positives.T, c="black", marker="D", label="+1")
    ax.scatter(*negatives.T, facecolors="white", edgecolors="black", marker="s", label="-1")
    ax.scatter(*np.asarray(support, float).T, s=230, facecolors="none",
               edgecolors="black", linewidths=1.8, label="support vectors")
    lo = min(positives.min(), negatives.min()) - 1
    hi = max(positives.max(), negatives.max()) + 1
    xs = np.linspace(lo, hi, 50)
    for offset, style in [(0, "-"), (1, "--"), (-1, "--")] if margin else [(0, "-")]:
        if abs(w[1]) > 1e-12:
            ax.plot(xs, (offset - b - w[0] * xs) / w[1], "k" + style, lw=1)
        else:
            ax.axvline((offset - b) / w[0], color="k", ls=style, lw=1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), title=title)
    ax.set_aspect("equal")
    ax.grid(False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}

    # ---- Example 1 (linear SVM, lecture slides 19 to 21) ----
    pos1 = [(3, 1), (3, -1), (6, 1), (6, -1)]
    neg1 = [(1, 0), (0, 1), (0, -1), (-1, 0)]
    sv1, y_sv1 = [(1, 0), (3, 1), (3, -1)], [-1, 1, 1]
    alpha1, w1, b1 = solve_by_support_vectors(sv1, y_sv1)
    assert np.allclose(alpha1, [-3.5, 0.75, 0.75]) and np.allclose(w1, [1, 0]) and np.isclose(b1, -2)
    X1 = np.array(pos1 + neg1, float)
    y1 = np.array([1] * 4 + [-1] * 4)
    model1, w1_sk, b1_sk = sklearn_hard_margin(X1, y1)
    assert np.allclose(w1_sk, w1, atol=1e-5) and np.isclose(b1_sk, b1, atol=1e-5)
    assert {tuple(v) for v in model1.support_vectors_} == {tuple(map(float, v)) for v in sv1}
    results["example_1"] = {"alpha": alpha1.tolist(), "w": w1.tolist(), "b": b1,
                            "margin_width_2_over_norm_w": float(2 / np.linalg.norm(w1)),
                            "sklearn_w": w1_sk.tolist(), "sklearn_b": b1_sk,
                            "classify_(1,3)": int(np.sign(np.dot(w1, [1, 3]) + b1)),
                            "classify_(4,0)": int(np.sign(np.dot(w1, [4, 0]) + b1))}

    # ---- Practice example (slides 22 and 23) ----
    pos2 = [(2, 2), (6, 10), (6, 6), (10, 6)]
    neg2 = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    sv2, y_sv2 = [(1, 1), (2, 2)], [-1, 1]
    alpha2, w2, b2 = solve_by_support_vectors(sv2, y_sv2)
    assert np.allclose(alpha2, [-7, 4]) and np.allclose(w2, [1, 1]) and np.isclose(b2, -3)
    X2 = np.array(pos2 + neg2, float)
    y2 = np.array([1] * 4 + [-1] * 4)
    model2, w2_sk, b2_sk = sklearn_hard_margin(X2, y2)
    assert np.allclose(w2_sk, w2, atol=1e-5) and np.isclose(b2_sk, b2, atol=1e-5)
    results["practice_example"] = {"alpha": alpha2.tolist(), "w": w2.tolist(), "b": b2,
                                   "margin_width_2_over_norm_w": float(2 / np.linalg.norm(w2)),
                                   "sklearn_w": w2_sk.tolist(), "sklearn_b": b2_sk,
                                   "classify_(4,2)": int(np.sign(np.dot(w2, [4, 2]) + b2))}

    # ---- Non-linear example (non-linear lecture slides 7 to 11) ----
    pos3 = [(2, 2), (2, -2), (-2, -2), (-2, 2)]
    neg3 = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    X3 = np.array(pos3 + neg3, float)
    y3 = np.array([1] * 4 + [-1] * 4)
    linear_attempt = SVC(kernel="linear", C=1e6).fit(X3, y3)
    assert linear_attempt.score(X3, y3) < 1.0          # no separating line exists in input space
    mapped = np.array([phi(p) for p in X3])
    assert {tuple(m) for m in mapped[:4]} == {(2, 2), (10, 6), (6, 6), (6, 10)}
    assert np.allclose(mapped[4:], X3[4:])
    alpha3, w3, b3 = solve_by_support_vectors([(1, 1), (2, 2)], [-1, 1])
    model3, w3_sk, b3_sk = sklearn_hard_margin(mapped, y3)
    assert np.allclose(w3, [1, 1]) and np.isclose(b3, -3) and np.allclose(w3_sk, w3, atol=1e-5)
    new_point = np.array([4, 2])
    assert np.sign(w3 @ phi(new_point) + b3) == 1
    # A kernel does the same job without writing phi explicitly.
    rbf = SVC(kernel="rbf", gamma=0.5, C=1e6).fit(X3, y3)
    assert rbf.score(X3, y3) == 1.0
    results["non_linear_example"] = {
        "linear_training_accuracy_in_input_space": float(linear_attempt.score(X3, y3)),
        "mapped_positive_points": mapped[:4].tolist(), "alpha": alpha3.tolist(),
        "w": w3.tolist(), "b": b3, "phi_(4,2)": phi(new_point).tolist(),
        "classify_(4,2)": int(np.sign(w3 @ phi(new_point) + b3)),
        "rbf_kernel_training_accuracy": float(rbf.score(X3, y3)),
        "rbf_support_vectors": int(rbf.n_support_.sum())}

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    draw(axes[0], pos1, neg1, w1, b1, sv1, "Example 1: w=(1,0), b=-2")
    draw(axes[1], pos2, neg2, w2, b2, sv2, "Practice: w=(1,1), b=-3")
    axes[2].scatter(*X3[:4].T, c="black", marker="D")
    axes[2].scatter(*X3[4:].T, facecolors="white", edgecolors="black", marker="s")
    axes[2].set(title="Non-linear example (input space)", xlim=(-3, 3), ylim=(-3, 3))
    axes[2].set_aspect("equal"); axes[2].grid(False)
    draw(axes[3], mapped[:4], mapped[4:], w3, b3, [(1, 1), (2, 2)],
         "After mapping phi: w=(1,1), b=-3")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "lecture_examples.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    (OUT / "lecture_examples.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print("All lecture examples match the slides and scikit-learn.")
    print("Saved results in:", OUT.resolve())


if __name__ == "__main__":
    main()
