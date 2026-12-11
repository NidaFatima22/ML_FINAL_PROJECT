"""Bank term-deposit subscription predictor — final project demo.

A Gradio front end for the five models compared in this project. It loads the
exported artifacts (the fitted models plus the training medians, bin edges and
category vocabularies) and scores customers through the serving path that
build_app_artifacts.py verified against the saved test predictions, so the
numbers here are the report's numbers.

Nothing is trained here. Predictions use only information a bank would hold
BEFORE the call is placed; call duration is deliberately absent, because it is
known only once the call has already happened.

Visual design lives in theme.py.

Run locally:  python app.py
"""
from __future__ import annotations

from html import escape
from pathlib import Path
import json

import gradio as gr
import joblib
import numpy as np
import pandas as pd

from features_runtime import FEATURE_NAMES, RAW_COLUMNS, build_features
from id3_runtime import predict_one as id3_predict_one
from theme import CSS, HEAD, THEME

APP_DIR = Path(__file__).resolve().parent
ARTIFACTS = APP_DIR / "artifacts"
ASSETS = APP_DIR / "assets"

PARAMS = json.loads((ARTIFACTS / "feature_params.json").read_text(encoding="utf-8"))
METRICS = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
BUNDLE = joblib.load(ARTIFACTS / "models.joblib")
ID3_TREE = json.loads((ARTIFACTS / "id3_tree.json").read_text(encoding="utf-8"))

MEDIANS = PARAMS["medians"]
BIN_EDGES = PARAMS["bin_edges"]
RAW_VOCAB = PARAMS["raw_vocabularies"]
BASE_RATE = PARAMS["training_base_rate"]
AUDIT = PARAMS["audit"]
MODEL_NAMES = list(BUNDLE["models"])
DEFAULT_MODEL = "RBF SVM" if "RBF SVM" in MODEL_NAMES else MODEL_NAMES[0]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun",
          "jul", "aug", "sep", "oct", "nov", "dec"]

SCENARIO_A = "A random 60/20/20"
SCENARIO_B = "B time-ordered 70/15/15"
TEST_ROWS = int(METRICS["scenario_a_summary"]["test_rows"])

A_ROWS = {r["model"]: r for r in METRICS["scenarios"] if r["scenario"] == SCENARIO_A}
B_ROWS = {r["model"]: r for r in METRICS["scenarios"] if r["scenario"] == SCENARIO_B}

# One short description per model, for the picker and the result card.
MODEL_BLURB = {
    "ID3 (from scratch)": "Multiway categorical tree, written from scratch with "
                          "numpy and pandas. Fully inspectable.",
    "Naive Bayes": "Probabilistic, assumes features are independent. Fast, and "
                   "the most overconfident of the five.",
    "Decision tree": "scikit-learn tree splitting on information gain. Highest "
                     "F1 of the five.",
    "Linear SVM": "Soft-margin hyperplane. One weight per indicator, so every "
                  "score can be decomposed.",
    "RBF SVM": "Kernel SVM. Best at ranking customers, but its score cannot be "
               "broken down per feature.",
}


# ------------------------------------------------------------------- scoring
def raw_frame(age, job, marital, education, default, balance, housing, loan,
              contact, day, month, campaign, pdays, previous, poutcome):
    """One customer as a single raw row, using the dataset's own column names."""
    if pdays is None or pdays < 0:
        pdays, previous = -1, 0        # never contacted before: keep consistent
    return pd.DataFrame([{
        "age": int(age), "job": job, "marital": marital, "education": education,
        "default": default, "balance": float(balance), "housing": housing,
        "loan": loan, "contact": contact, "day": int(day), "month": month,
        "campaign": int(campaign), "pdays": int(pdays),
        "previous": int(previous), "poutcome": poutcome}])


def score(model_name, features):
    """Return (scores, is_probability) for prepared feature rows."""
    spec = BUNDLE["models"][model_name]
    kind = spec["kind"]
    if kind == "id3":
        values = [id3_predict_one(ID3_TREE["root"], row)[0]
                  for row in features.to_dict("records")]
        return np.asarray(values), True
    if kind == "categorical_nb":
        codes = (BUNDLE["ordinal_encoder"].transform(features) + 1).astype(int)
        return spec["object"].predict_proba(codes)[:, 1], True
    if kind == "sklearn_proba":
        matrix = BUNDLE["one_hot_encoder"].transform(features)
        return spec["object"].predict_proba(matrix)[:, 1], True
    if kind == "svm_decision":
        matrix = BUNDLE["svm_encoder"].transform(features).tocsr()
        return spec["object"].decision_function(matrix), False
    raise ValueError(f"Unknown model kind: {kind}")


def explain(model_name, features):
    """A short, model-appropriate account of why this score came out."""
    spec = BUNDLE["models"][model_name]
    kind = spec["kind"]
    row = features.iloc[0]

    if kind == "id3":
        probability, fallback, path = id3_predict_one(ID3_TREE["root"],
                                                      row.to_dict())
        if not path:
            return "The root of the tree was already a leaf for this customer."
        lines = ["| # | question asked | this customer | customers here | subscribed |",
                 "|---|---|---|---|---|"]
        for i, step in enumerate(path, 1):
            lines.append(f"| {i} | `{escape(str(step['feature']))}` "
                         f"| **{escape(str(step['value']))}** "
                         f"| {step['rows']:,} | {step['p_yes']:.1%} |")
        lines.append("")
        if fallback:
            lines.append("This customer then hit a category the tree had never "
                         "seen at that node, so it stopped and used that node's "
                         "own training frequencies rather than guessing.")
            lines.append("")
        lines.append(f"The leaf it landed in gives **{probability:.1%}**.")
        return "\n".join(lines)

    if kind == "categorical_nb":
        model = spec["object"]
        codes = (BUNDLE["ordinal_encoder"].transform(features) + 1).astype(int)[0]
        contributions = []
        for j, name in enumerate(FEATURE_NAMES):
            table = model.feature_log_prob_[j]
            code = int(codes[j])
            if code < table.shape[1]:
                contributions.append((name, str(row[name]),
                                      float(table[1, code] - table[0, code])))
        contributions.sort(key=lambda item: abs(item[2]), reverse=True)
        lines = ["| feature | this customer | evidence |", "|---|---|---|"]
        for name, value, weight in contributions[:8]:
            arrow = "towards **yes**" if weight > 0 else "towards **no**"
            lines.append(f"| `{escape(name)}` | {escape(value)} "
                         f"| `{weight:+.3f}` {arrow} |")
        lines += ["",
                  "Each number is log P(value | yes) − log P(value | no). Naive "
                  "Bayes simply adds them up, which is why correlated evidence — "
                  "`pdays`, `previous` and `poutcome` all say much the same thing "
                  "— makes it overconfident."]
        return "\n".join(lines)

    if kind == "sklearn_proba":
        model = spec["object"]
        encoder = BUNDLE["one_hot_encoder"]
        matrix = encoder.transform(features)
        names = encoder.get_feature_names_out(FEATURE_NAMES)
        tree = model.tree_
        nodes = model.decision_path(matrix).indices
        lines = ["| # | question asked | answer |", "|---|---|---|"]
        step = 1
        for node in nodes:
            j = int(tree.feature[node])
            if j < 0:
                continue
            went_left = matrix[0, j] <= tree.threshold[node]
            lines.append(f"| {step} | `{escape(str(names[j]))}` "
                         f"| **{'no' if went_left else 'yes'}** |")
            step += 1
        leaf = nodes[-1]
        counts = tree.value[leaf, 0]
        lines += ["", f"The leaf holds {int(tree.n_node_samples[leaf]):,} training "
                  f"customers, of whom **{100 * counts[1] / counts.sum():.1f}%** "
                  f"subscribed."]
        return "\n".join(lines)

    if kind == "svm_decision":
        model = spec["object"]
        if model.kernel != "linear":
            return (f"**The RBF kernel cannot be broken down per feature.**\n\n"
                    f"This model scores a customer by how similar they are to its "
                    f"{int(model.n_support_.sum()):,} support vectors, measured in "
                    f"a space that is never written down. There is no single "
                    f"weight per feature to report.\n\n"
                    f"That opacity is the price of the flexibility a kernel buys — "
                    f"and on this dataset it buys the best ranking of the five "
                    f"models (ROC AUC "
                    f"{A_ROWS['RBF SVM selected']['ROC_AUC']:.4f}). If you need to "
                    f"see the reasoning, the Linear SVM or either tree will show "
                    f"it to you.")
        encoder = BUNDLE["svm_encoder"]
        matrix = encoder.transform(features).tocsr()
        names = encoder.get_feature_names_out(FEATURE_NAMES)
        weights = model.coef_.toarray().ravel()
        contributions = sorted(((str(names[i]), float(weights[i]))
                                for i in matrix.indices),
                               key=lambda item: abs(item[1]), reverse=True)
        lines = ["| indicator switched on | weight in w |", "|---|---|"]
        for name, weight in contributions[:8]:
            arrow = "towards **yes**" if weight > 0 else "towards **no**"
            lines.append(f"| `{escape(name)}` | `{weight:+.4f}` {arrow} |")
        total = float(weights[matrix.indices].sum())
        bias = float(model.intercept_[0])
        lines += ["", f"All 15 active indicators sum to `{total:+.4f}`, plus a "
                  f"bias of `{bias:+.4f}`, giving the decision score "
                  f"`{total + bias:+.4f}`."]
        return "\n".join(lines)

    return ""


def _meter(fraction, threshold_fraction, above, left_label, right_label,
           threshold_label):
    """A horizontal bar with the score filled in and the threshold marked."""
    fraction = min(max(fraction, 0.0), 1.0)
    threshold_fraction = min(max(threshold_fraction, 0.0), 1.0)
    return f"""
    <div class="meter">
      <div class="track">
        <div class="fill{' good' if above else ''}" style="width:{fraction:.4%}"></div>
        <div class="mark" style="left:{threshold_fraction:.4%}"
             data-label="{escape(threshold_label)}"></div>
      </div>
      <div class="ends"><span>{escape(left_label)}</span>
                        <span>{escape(right_label)}</span></div>
    </div>"""


def result_card(model_name, value, is_probability, threshold):
    """The styled verdict panel. Only numbers we computed go into this HTML."""
    above = value >= threshold
    badge = (f'<span class="badge {"call" if above else "skip"}">'
             f'<span class="dot"></span>'
             f'{"Worth calling" if above else "Lower priority"}</span>')

    if is_probability:
        headline = f"{value:.1%}"
        sublabel = "estimated probability of subscribing"
        meter = _meter(value, threshold, above, "0%", "100%",
                       f"threshold {threshold:.0%}")
        multiple = value / BASE_RATE if BASE_RATE else 0
        readout = (
            f"This customer is <b>{multiple:.1f}&times;</b> as likely to subscribe "
            f"as the average customer in the training data "
            f"(<span class='mono'>{BASE_RATE:.1%}</span> base rate).<br>"
            f"The cut-off of <span class='mono'>{threshold:.2f}</span> was chosen "
            f"on validation data to maximise F1 for subscribers — it was not "
            f"tuned on the test set.")
    else:
        headline = f"{value:+.3f}"
        sublabel = "SVM decision score (signed distance from the hyperplane)"
        squash = lambda v: float(1 / (1 + np.exp(-v)))      # noqa: E731
        meter = _meter(squash(value), squash(threshold), above,
                       "more likely no", "more likely yes",
                       f"threshold {threshold:+.2f}")
        margin = value - threshold
        readout = (
            f"The score sits <b>{abs(margin):.3f}</b> "
            f"{'above' if margin >= 0 else 'below'} this model's threshold of "
            f"<span class='mono'>{threshold:+.4f}</span>, which was chosen on "
            f"validation data.<br>An SVM returns a distance, not a probability: "
            f"higher simply means more confidently <i>yes</i>.")

    return f"""
    <div id="result"><div class="card">
      {badge}
      <div class="score">{headline}</div>
      <p class="score-label">{escape(sublabel)}</p>
      {meter}
      <div class="readout">{readout}</div>
      <div class="readout" style="color:var(--ink-faint);font-size:12.4px">
        <b>{escape(model_name)}</b> — {escape(MODEL_BLURB.get(model_name, ""))}
      </div>
    </div></div>"""


def predict(model_name, age, job, marital, education, default, balance, housing,
            loan, contact, day, month, campaign, pdays, previous, poutcome):
    frame = raw_frame(age, job, marital, education, default, balance, housing,
                      loan, contact, day, month, campaign, pdays, previous,
                      poutcome)
    features = build_features(frame, MEDIANS, BIN_EDGES)
    values, is_probability = score(model_name, features)
    value = float(values[0])
    threshold = float(BUNDLE["models"][model_name]["threshold"])

    prepared = pd.DataFrame({"feature the model sees": features.columns,
                             "value": features.iloc[0].to_numpy()})
    return (result_card(model_name, value, is_probability, threshold),
            prepared, explain(model_name, features))


def score_csv(file, model_name):
    """Score an uploaded CSV of raw customers and return a downloadable file."""
    hidden = gr.update(value=None, visible=False)
    if file is None:
        return hidden, "Choose a CSV file first."
    try:
        frame = pd.read_csv(file.name, sep=None, engine="python")
    except Exception as error:                      # noqa: BLE001 — shown to user
        return hidden, f"Could not read that file: {error}"

    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = [c for c in RAW_COLUMNS if c not in frame.columns]
    if missing:
        return hidden, ("That file is missing these columns: **"
                      + ", ".join(missing) + "**.\n\nRequired: "
                      + ", ".join(f"`{c}`" for c in RAW_COLUMNS))

    features = build_features(frame[RAW_COLUMNS], MEDIANS, BIN_EDGES)
    values, is_probability = score(model_name, features)
    threshold = float(BUNDLE["models"][model_name]["threshold"])
    result = frame.copy()
    result["score"] = values
    result["score_type"] = "probability" if is_probability else "decision_value"
    result["call_this_customer"] = (values >= threshold).astype(int)
    result = result.sort_values("score", ascending=False)
    out_path = APP_DIR / "scored_customers.csv"
    result.to_csv(out_path, index=False)

    called = int((values >= threshold).sum())
    note = (f"Scored **{len(result):,}** customers with **{model_name}**. "
            f"**{called:,}** ({called / len(result):.1%}) sit above its threshold "
            f"of `{threshold:.4f}` and would be called.\n\n"
            f"The file is sorted by score, so the customers to ring first are at "
            f"the top.")
    return gr.update(value=str(out_path), visible=True), note


# ---------------------------------------------------------------- comparison
def scenario_table(scenario):
    rows = [r for r in METRICS["scenarios"] if r["scenario"] == scenario
            and (str(r["model"]).endswith("selected")
                 or str(r["model"]).startswith("Always"))]
    frame = pd.DataFrame(rows)
    frame["model"] = frame["model"].str.replace(" selected", "", regex=False)
    out = pd.DataFrame({
        "model": frame["model"],
        "threshold": frame["threshold"].map(
            lambda v: "—" if pd.isna(v) else f"{v:.4f}"),
        "F1 (yes)": frame["F1_yes"].round(4),
        "precision": frame["precision_yes"].round(4),
        "recall": frame["recall_yes"].round(4),
        "ROC AUC": frame["ROC_AUC"].round(4),
        "avg precision": frame["average_precision"].round(4),
        "found": frame["TP"].astype(int),
        "wasted": frame["FP"].astype(int),
    })
    return out.sort_values("F1 (yes)", ascending=False, ignore_index=True)


def threshold_table():
    """Every model at its textbook default cut-off and at its tuned one."""
    rows = [r for r in METRICS["scenarios"] if r["scenario"] == SCENARIO_A
            and not str(r["model"]).startswith("Always")]
    frame = pd.DataFrame(rows)
    frame["kind"] = np.where(frame["model"].str.endswith("default"),
                             "F1 at default cut-off", "F1 once tuned")
    frame["model"] = (frame["model"].str.replace(" default", "", regex=False)
                      .str.replace(" selected", "", regex=False))
    pivot = frame.pivot(index="model", columns="kind", values="F1_yes").round(4)
    pivot["improvement"] = (pivot["F1 once tuned"]
                            - pivot["F1 at default cut-off"]).round(4)
    return (pivot.reset_index()
            .sort_values("improvement", ascending=False, ignore_index=True))


def differences_table():
    frame = pd.DataFrame(METRICS["paired_differences"])
    return pd.DataFrame({
        "comparison": frame["comparison"],
        "metric": frame["metric"],
        "difference": frame["observed"].round(4),
        "95% interval": [f"[{lo:+.4f}, {hi:+.4f}]"
                         for lo, hi in zip(frame["low"], frame["high"])],
        "real, or noise?": np.where(frame["excludes_zero"], "real", "noise"),
    })


# Three real-looking profiles, one per shape of customer, so a first-time
# visitor can see the whole flow without typing fifteen fields.
EXAMPLE_CUSTOMERS = {
    "Promising": [34, "student", "single", "tertiary", "no", 2400, "no", "no",
                  "cellular", 15, "mar", 1, 95, 2, "success"],
    "Unpromising": [52, "blue-collar", "married", "primary", "no", 120, "yes",
                    "yes", "unknown", 19, "may", 6, -1, 0, "unknown"],
    "Retired saver": [68, "retired", "divorced", "secondary", "no", 5300, "no",
                      "no", "telephone", 4, "oct", 1, 180, 3, "failure"],
}
EXAMPLES_ORDER = [
    ("Promising", "Young, said yes last time, called in March"),
    ("Unpromising", "Six calls already, never contacted before"),
    ("Retired saver", "Large balance, last campaign failed"),
]


# ------------------------------------------------------- the guided flow
STEPS = ["The customer", "The call", "The model", "The answer"]


def stepper(active):
    """The progress bar across the top of the Predict tab."""
    items = []
    for number, name in enumerate(STEPS, 1):
        state = "done" if number < active else (
            "active" if number == active else "todo")
        mark = "&#10003;" if number < active else str(number)
        items.append(f'<li class="{state}"><span class="n">{mark}</span>'
                     f'<span class="t">{escape(name)}</span></li>')
    return f'<ol class="stepper">{"".join(items)}</ol>'


def goto(step):
    """Show one step and hide the rest. The examples belong to step 1."""
    return (stepper(step),
            gr.update(visible=step == 1), gr.update(visible=step == 2),
            gr.update(visible=step == 3), gr.update(visible=step == 4),
            gr.update(visible=step == 1))


def model_detail(name):
    """A short, factual card about the model the user has highlighted."""
    row = A_ROWS[f"{_key(name)} selected"]
    found, missed = int(row["TP"]), int(row["FN"])
    readable = "Yes — it shows its reasoning" if name != "RBF SVM" else \
               "No — the kernel cannot be broken down"
    return f"""
    <div class="card model-detail">
      <p class="card-title">{escape(name)}</p>
      <p class="card-note">{escape(MODEL_BLURB.get(name, ""))}</p>
      <div class="mini">
        <div><span class="k">F1 for subscribers</span>
             <span class="v">{row['F1_yes']:.4f}</span></div>
        <div><span class="k">Ranking (ROC AUC)</span>
             <span class="v">{row['ROC_AUC']:.4f}</span></div>
        <div><span class="k">Subscribers found</span>
             <span class="v">{found} of {found + missed}</span></div>
        <div><span class="k">Can explain itself</span>
             <span class="v">{escape(readable)}</span></div>
      </div>
    </div>"""


# ------------------------------------------------------ comparison chart
# Drawn here from the recorded metrics rather than shipped as an image, so the
# reader can switch measure without leaving the page. One measure is plotted at
# a time: a single series, so no legend is needed — the title says what it is.
CHART_METRICS = {
    "F1 (subscribers)": ("F1_yes",
                         "F1 for the subscriber class"),
    "ROC AUC":          ("ROC_AUC",
                         "Ranking ability, measured by ROC AUC"),
    "Average precision": ("average_precision",
                          "Average precision for the subscriber class"),
    "Precision":        ("precision_yes",
                         "Precision: of those called, how many subscribed"),
    "Recall":           ("recall_yes",
                         "Recall: of all subscribers, how many were found"),
}


def comparison_chart(choice):
    """A horizontal bar chart of all five models plus the two baselines."""
    column, title = CHART_METRICS[choice]
    rows = [(n, float(A_ROWS[f"{_key(n)} selected"][column]), False)
            for n in MODEL_NAMES]
    rows += [(b, float(A_ROWS[b][column]), True) for b in
             ("Always yes", "Always no")]
    rows.sort(key=lambda item: (item[2], -item[1]))

    # ROC AUC has a meaningful midpoint: 0.50 is a coin flip. Mark it.
    chance = ('<span class="chance"></span>' if column == "ROC_AUC" else "")
    bars = []
    for name, value, is_baseline in rows:
        pct = min(max(value, 0.0), 1.0) * 100
        # The value rides the tip of its bar. Past ~82% there is no room to the
        # right, so it sits inside the bar end instead, where it still fits
        # comfortably in white.
        inside = pct >= 82
        bars.append(
            f'<div class="bar-row{" base" if is_baseline else ""}">'
            f'<span class="bar-label">{escape(name)}</span>'
            f'<div class="bar-track">'
            f'<div class="bar-fill" style="width:{pct:.2f}%"></div>{chance}'
            f'<span class="bar-value{" inside" if inside else ""}" '
            f'style="left:{pct:.2f}%">{value:.4f}</span>'
            f'</div></div>')

    note = ("Every bar runs from 0 to 1. The two greyed rows are the baselines "
            "any useful model has to beat.")
    if column == "ROC_AUC":
        note += " The hairline marks 0.50 — a coin flip."
    return (f'<div class="chart">'
            f'<p class="chart-title">{escape(title)}</p>'
            f'<p class="chart-sub">Five models and two baselines, scored on the '
            f'same {TEST_ROWS:,} held-out customers, each at the threshold '
            f'frozen on its own validation data.</p>'
            f'<div class="bars">{"".join(bars)}</div>'
            f'<p class="chart-note">{note}</p></div>')


def asset(name):
    path = ASSETS / name
    return str(path) if path.is_file() else None


def figure(name, caption):
    if asset(name):
        gr.Image(asset(name), show_label=False, container=False)
        gr.HTML(f'<p class="figure-cap">{escape(caption)}</p>')


def section(title, note=""):
    gr.HTML(f'<h3 class="section">{escape(title)}</h3>'
            + (f'<p class="section-note">{note}</p>' if note else ""))


def card_header(title, note=""):
    gr.HTML(f'<p class="card-title">{escape(title)}</p>'
            + (f'<p class="card-note">{escape(note)}</p>' if note else ""))


# ------------------------------------------------------------------- content
def _key(display_name):
    """Map a display name to the model name used in the results files."""
    return "ID3" if display_name.startswith("ID3") else display_name


best_f1 = max(MODEL_NAMES, key=lambda n: A_ROWS[f"{_key(n)} selected"]["F1_yes"])
best_auc = max(MODEL_NAMES, key=lambda n: A_ROWS[f"{_key(n)} selected"]["ROC_AUC"])
best_found = max(MODEL_NAMES, key=lambda n: A_ROWS[f"{_key(n)} selected"]["TP"])
b_test = next(s for s in METRICS["scenario_b_summary"]["split"]
              if s["split"] == "test")
b_train = next(s for s in METRICS["scenario_b_summary"]["split"]
               if s["split"] == "train")
b_aucs = [B_ROWS[f"{_key(n)} selected"]["ROC_AUC"] for n in MODEL_NAMES]
real_differences = sum(1 for d in METRICS["paired_differences"]
                       if d["excludes_zero"])

# One sentence of substance for a reader who has just arrived, computed from
# the recorded metrics rather than written by hand.
_gain = threshold_table().iloc[0]
FINDING = (
    f"the {escape(best_auc)} ranks customers best "
    f"(ROC AUC {A_ROWS[f'{_key(best_auc)} selected']['ROC_AUC']:.4f}), but "
    f"<i>where you set the decision threshold</i> matters more than which "
    f"algorithm you pick — tuning it lifts the {escape(str(_gain['model']))}'s "
    f"F1 by {_gain['improvement']:+.4f}, far more than the gap between any two "
    f"models.")

HERO = f"""
<div id="hero">
  <p class="eyebrow">Machine Learning &middot; Final Project</p>
  <h1>Which customers are worth calling?</h1>
  <p class="lede">
    Five models predict whether a bank customer will subscribe to a term
    deposit, trained on the <a href="https://archive.ics.uci.edu/dataset/222/bank+marketing"
    target="_blank" rel="noopener">UCI Bank Marketing dataset</a> and all scored
    on the <b>same {TEST_ROWS:,} held-out customers</b>.
    Only what a bank knows <b>before</b> the call is used — call duration is the
    strongest signal in the raw data and is deliberately thrown away, because
    nobody knows it until the call is already over.
  </p>
  <p class="finding"><b>What it found:</b> {FINDING}</p>
  <div class="stats">
    <div class="stat"><div class="v">{AUDIT['raw_rows']:,}</div>
      <div class="k">calls in the dataset</div></div>
    <div class="stat"><div class="v">{TEST_ROWS:,}</div>
      <div class="k">held-out customers</div></div>
    <div class="stat"><div class="v">{BASE_RATE:.1%}</div>
      <div class="k">actually subscribe</div></div>
    <div class="stat"><div class="v">{len(MODEL_NAMES)}</div>
      <div class="k">models compared</div></div>
  </div>
</div>"""

COMPARISON_TILES = f"""
<div class="tiles">
  <div class="tile good"><div class="k">Best F1 for subscribers</div>
    <div class="v">{A_ROWS[f'{_key(best_f1)} selected']['F1_yes']:.4f}</div>
    <div class="s">{escape(best_f1)}</div></div>
  <div class="tile"><div class="k">Best at ranking (ROC AUC)</div>
    <div class="v">{A_ROWS[f'{_key(best_auc)} selected']['ROC_AUC']:.4f}</div>
    <div class="s">{escape(best_auc)}</div></div>
  <div class="tile"><div class="k">Most subscribers found</div>
    <div class="v">{int(A_ROWS[f'{_key(best_found)} selected']['TP'])}</div>
    <div class="s">of {int(A_ROWS[f'{_key(best_found)} selected']['TP']
                           + A_ROWS[f'{_key(best_found)} selected']['FN'])}
      &middot; {escape(best_found)}</div></div>
  <div class="tile warn"><div class="k">Differences beyond noise</div>
    <div class="v">{real_differences} of {len(METRICS['paired_differences'])}</div>
    <div class="s">paired bootstrap</div></div>
</div>"""

ACCURACY_CALLOUT = f"""
<div class="callout warn">
  <h4>Why accuracy is not the headline here</h4>
  <p>Only {BASE_RATE:.1%} of customers subscribe, so a model that simply answers
  &ldquo;no&rdquo; to everyone is already <b>{1 - BASE_RATE:.1%} accurate</b> and
  finds <b>zero</b> subscribers. Every number on this page is therefore reported
  as precision, recall and F1 for the <i>yes</i> class.</p>
</div>"""

METHOD = """
<h3 class="section">How the project is put together</h3>

<p class="section-note"><b>One pipeline, five models.</b> Cleaning, feature
engineering and the stratified 60/20/20 split live in a single module that every
model imports, so all five see identical training rows and are scored on
identical test rows. That is what makes the comparison meaningful — the three
assignments this project combines originally used different splits and different
features, so their numbers could not be placed side by side.</p>

<p class="section-note"><b>Nothing is learned from the test set.</b> Medians,
quantile bin edges and category vocabularies are fitted on the training rows
only. Hyperparameters and each decision threshold are chosen on the validation
rows. The test set is read once, after every choice is frozen.</p>

<p class="section-note"><b>Leakage control.</b> <code>duration</code> is dropped.
Duplicate predictor profiles are collapsed <i>before</i> splitting, so the same
customer profile cannot sit in both the training and test sets.</p>

<p class="section-note"><b><code>unknown</code> is kept, not imputed.</b> In four
columns <code>unknown</code> is a real category meaning the bank has no record —
in <code>poutcome</code> it is most of the file. Replacing it with the most common
value would invent information the bank does not have.</p>

<div class="callout">
  <h4>The 15 features every model sees</h4>
  <p><code>job</code>, <code>marital</code>, <code>education</code>,
  <code>default</code>, <code>housing</code>, <code>loan</code>,
  <code>contact</code>, <code>month</code>, <code>poutcome</code> and
  <code>day</code> as given; <code>age</code> and <code>balance</code> binned into
  training quintiles; and <code>campaign</code>, <code>previous</code> and
  <code>pdays</code> grouped into bands. Discretising lets the from-scratch ID3 —
  categorical by construction — use exactly the same inputs as the other four
  models.</p>
</div>"""

HONESTY = f"""
<h3 class="section">Every model was tested a second way</h3>

<p class="section-note">Nothing changed except <b>how the rows were divided</b>.
Scenario A, used everywhere else on this page, draws train and test from the same
mixture of customers — the standard way to report results. Scenario B trains on
the earliest calls and tests on the latest, which is what deploying the model
would actually feel like.</p>

<div class="tiles">
  <div class="tile"><div class="k">Scenario A &middot; ROC AUC range</div>
    <div class="v">{min(A_ROWS[f'{_key(n)} selected']['ROC_AUC'] for n in MODEL_NAMES):.2f}
      &ndash; {max(A_ROWS[f'{_key(n)} selected']['ROC_AUC'] for n in MODEL_NAMES):.2f}</div>
    <div class="s">random split</div></div>
  <div class="tile warn"><div class="k">Scenario B &middot; ROC AUC range</div>
    <div class="v">{min(b_aucs):.2f} &ndash; {max(b_aucs):.2f}</div>
    <div class="s">time-ordered split &middot; 0.50 is a coin flip</div></div>
  <div class="tile"><div class="k">Subscribers while training</div>
    <div class="v">{b_train['yes_rate']:.1%}</div>
    <div class="s">earliest calls</div></div>
  <div class="tile warn"><div class="k">Subscribers when tested</div>
    <div class="v">{b_test['yes_rate']:.1%}</div>
    <div class="s">latest calls &mdash; the campaign had changed</div></div>
</div>

<div class="callout warn">
  <h4>Ranking ability collapses, and F1 rises anyway</h4>
  <p>ROC AUC falls from roughly
  {min(A_ROWS[f'{_key(n)} selected']['ROC_AUC'] for n in MODEL_NAMES):.2f}&ndash;{max(A_ROWS[f'{_key(n)} selected']['ROC_AUC'] for n in MODEL_NAMES):.2f}
  to {min(b_aucs):.2f}&ndash;{max(b_aucs):.2f}. Since 0.50 is a coin flip, most of
  the models' ability to tell customers apart is simply gone.</p>
  <p>F1 meanwhile goes <i>up</i> — and that is not good news. The subscription
  rate was <b>{b_train['yes_rate']:.1%}</b> during the training period but
  <b>{b_test['yes_rate']:.1%}</b> in the final one. When 40% of customers say yes,
  saying &ldquo;yes&rdquo; to nearly everyone scores a respectable F1 with no skill
  at all: the always-yes baseline alone reaches
  <b>{B_ROWS['Always yes']['F1_yes']:.4f}</b>. <b>F1 and average precision have to
  be read against the base rate</b>, and against that baseline these models add
  very little.</p>
</div>

<p class="section-note">So the Scenario A figures are an <b>upper bound, not a
forecast</b>. They describe how well a model separates customers drawn from the
period it learned from. A bank deploying this would face Scenario B: it would
need continuous retraining and monitoring, and should expect materially worse
results than the headline numbers. This is on the page rather than buried in an
appendix because it is the part that would actually matter to anyone relying on
the model.</p>"""

FOOTER = """
<div id="page-footer">
  Course project on the UCI Bank Marketing dataset
  (<a href="https://doi.org/10.1016/j.dss.2014.03.001" target="_blank"
      rel="noopener">Moro, Cortez &amp; Rita, 2014</a>).
  Models: ID3 written from scratch, Categorical Naive Bayes, an entropy decision
  tree, and linear and RBF soft-margin SVMs. The app serves predictions only — it
  trains nothing, and stores nothing you enter.<br>
  <b>Educational demonstration. Not financial advice.</b>
</div>"""


with gr.Blocks(title="Bank Term Deposit Predictor", fill_width=False) as demo:
    gr.HTML(HERO)

    with gr.Tabs():
        # ------------------------------------------------------- predict tab
        with gr.Tab("Predict"):
            gr.HTML('<h3 class="section">Score one customer, step by step</h3>'
                    '<p class="section-note">Four short steps: describe the '
                    'customer, say when you would call, pick a model, read the '
                    'answer. You can go back and change anything at any '
                    'point.</p>')
            step_bar = gr.HTML(stepper(1))

            # ---------------------------------------------- step 1: customer
            with gr.Column(visible=True) as step1:
                with gr.Group(elem_classes="card"):
                    card_header("Step 1 of 4 — Who is the customer?",
                                "All of this is already on the bank's file "
                                "before anyone picks up the phone.")
                    with gr.Row():
                        age = gr.Slider(18, 95, value=41, step=1, label="Age")
                        balance = gr.Number(value=1500,
                                            label="Yearly balance (€)")
                    with gr.Row():
                        job = gr.Dropdown(RAW_VOCAB["job"], value="management",
                                          label="Job")
                        marital = gr.Dropdown(RAW_VOCAB["marital"],
                                              value="married",
                                              label="Marital status")
                        education = gr.Dropdown(RAW_VOCAB["education"],
                                                value="tertiary",
                                                label="Education")
                    with gr.Row():
                        default = gr.Dropdown(RAW_VOCAB["default"], value="no",
                                              label="Credit in default?")
                        housing = gr.Dropdown(RAW_VOCAB["housing"], value="no",
                                              label="Housing loan?")
                        loan = gr.Dropdown(RAW_VOCAB["loan"], value="no",
                                           label="Personal loan?")
                with gr.Row(elem_classes="nav nav-end"):
                    next1 = gr.Button("Next: the call →", variant="primary")

            # ------------------------------------------------- step 2: call
            with gr.Column(visible=False) as step2:
                with gr.Group(elem_classes="card"):
                    card_header("Step 2 of 4 — When would you call, and what "
                                "happened last time?",
                                "Timing and campaign history matter more than "
                                "anything else in this dataset.")
                    with gr.Row():
                        contact = gr.Dropdown(RAW_VOCAB["contact"],
                                              value="cellular",
                                              label="Contact channel")
                        month = gr.Dropdown(MONTHS, value="mar",
                                            label="Month of contact")
                        day = gr.Slider(1, 31, value=15, step=1,
                                        label="Day of month")
                    with gr.Row():
                        campaign = gr.Slider(1, 20, value=1, step=1,
                                             label="Calls in this campaign")
                        previous = gr.Slider(0, 15, value=1, step=1,
                                             label="Calls in earlier campaigns")
                    with gr.Row():
                        pdays = gr.Number(
                            value=120,
                            label="Days since last contact (−1 = never)")
                        poutcome = gr.Dropdown(RAW_VOCAB["poutcome"],
                                               value="success",
                                               label="How the last campaign ended")
                with gr.Row(elem_classes="nav"):
                    back2 = gr.Button("← Back")
                    next2 = gr.Button("Next: choose a model →", variant="primary")

            # ------------------------------------------------ step 3: model
            with gr.Column(visible=False) as step3:
                with gr.Group(elem_classes="card"):
                    card_header("Step 3 of 4 — Which model should answer?",
                                "All five were trained on the same customers "
                                "and tested on the same held-out ones, so it "
                                "is a fair choice.")
                    model_name = gr.Radio(MODEL_NAMES, value=DEFAULT_MODEL,
                                          show_label=False, container=False,
                                          elem_id="model-pick")
                detail = gr.HTML(model_detail(DEFAULT_MODEL))
                with gr.Row(elem_classes="nav"):
                    back3 = gr.Button("← Back")
                    run = gr.Button("Get the answer →", variant="primary",
                                    size="lg")

            # ----------------------------------------------- step 4: answer
            with gr.Column(visible=False) as step4:
                verdict = gr.HTML()
                with gr.Group(elem_classes="card"):
                    card_header("Why this score",
                                "Each model explains itself differently.")
                    reasoning = gr.Markdown()
                with gr.Accordion("What the model actually sees — your answers "
                                  "after the project's feature engineering",
                                  open=False):
                    prepared = gr.DataFrame(show_label=False, wrap=True)
                with gr.Row(elem_classes="nav"):
                    again_model = gr.Button("← Try a different model")
                    again_all = gr.Button("← Change the customer")

            # ------------------------------------------------------- wiring
            profile_inputs = [age, job, marital, education, default, balance,
                              housing, loan, contact, day, month, campaign,
                              pdays, previous, poutcome]
            inputs = [model_name] + profile_inputs
            outputs = [verdict, prepared, reasoning]

            # Shown on step 1 only; each button fills every field at once.
            with gr.Column(visible=True) as examples_box:
                with gr.Group(elem_classes="card examples"):
                    card_header("Short of time? Start from a real profile",
                                "Each one fills all of steps 1 and 2 in a "
                                "single click.")
                    with gr.Row():
                        for title, blurb in EXAMPLES_ORDER:
                            with gr.Column(min_width=180):
                                b = gr.Button(title,
                                              elem_classes="example-btn")
                                gr.HTML(f'<p class="example-note">'
                                        f'{escape(blurb)}</p>')
                                b.click(lambda t=title: EXAMPLE_CUSTOMERS[t],
                                        outputs=profile_inputs)

            nav_out = [step_bar, step1, step2, step3, step4, examples_box]

            next1.click(lambda: goto(2), outputs=nav_out)
            back2.click(lambda: goto(1), outputs=nav_out)
            next2.click(lambda: goto(3), outputs=nav_out)
            back3.click(lambda: goto(2), outputs=nav_out)
            again_model.click(lambda: goto(3), outputs=nav_out)
            again_all.click(lambda: goto(1), outputs=nav_out)
            model_name.change(model_detail, inputs=model_name, outputs=detail)
            (run.click(predict, inputs=inputs, outputs=outputs)
                .then(lambda: goto(4), outputs=nav_out))
            demo.load(predict, inputs=inputs, outputs=outputs)

        # ---------------------------------------------------- comparison tab
        with gr.Tab("Model comparison"):
            section("All five models on the same held-out customers",
                    f"Each model sits at the threshold frozen on its own "
                    f"validation data. <code>Always no</code> and "
                    f"<code>Always yes</code> are the baselines any useful model "
                    f"has to beat.")
            gr.HTML(COMPARISON_TILES)
            with gr.Group(elem_classes="card"):
                card_header("Compare them on any measure",
                            "Switch the measure; the ranking changes with it, "
                            "which is the whole point.")
                metric_pick = gr.Radio(list(CHART_METRICS), value="F1 (subscribers)",
                                       show_label=False, container=False,
                                       elem_id="metric-pick")
                chart = gr.HTML(comparison_chart("F1 (subscribers)"))
                metric_pick.change(comparison_chart, inputs=metric_pick,
                                   outputs=chart)
            gr.HTML(ACCURACY_CALLOUT)

            section("Every number, side by side",
                    "The same results as a table, for reading exact values.")
            gr.DataFrame(value=lambda: scenario_table(SCENARIO_A), wrap=True)

            section("Does the gap between two models mean anything?",
                    f"With only {int(A_ROWS['Always yes']['TP']):,} subscribers in "
                    f"the test set, small differences are not trustworthy. These "
                    f"intervals come from a paired bootstrap over 1,000 resamples "
                    f"— the same resampled rows are scored for every model, so "
                    f"each interval describes the <i>difference between two "
                    f"models</i> rather than the noise of the test set as a whole.")
            gr.DataFrame(value=differences_table, wrap=True)
            gr.HTML(f"""
            <div class="callout">
              <h4>What this actually says</h4>
              <p>{real_differences} of {len(METRICS['paired_differences'])}
              comparisons clear the noise. The models separate reliably on
              <b>ranking</b> — {escape(best_auc)} leads on ROC AUC — but at their
              chosen operating points the leaders cannot be confidently ordered by
              F1. A single-number leaderboard would overstate what this much test
              data can support.</p>
            </div>""")

            section("The threshold matters more than the algorithm",
                    "The same fitted models at the textbook cut-off, against the "
                    "cut-off tuned on validation data. Every model improves, and "
                    "the trees improve enormously — at 0.50 they almost never "
                    "predict <i>yes</i> on so imbalanced a target.")
            gr.DataFrame(value=threshold_table, wrap=True)

            section("Curves and confusion matrices")
            figure("fig08_roc_pr_scenario_A.png",
                   "ROC and precision-recall curves for all five models on the "
                   "held-out test set.")
            figure("fig09_metric_comparison_scenario_A.png",
                   "Metric by metric across the five models.")
            figure("fig07_confusion_matrices_scenario_A.png",
                   "Confusion matrices at each model's chosen threshold.")

        # ---------------------------------------------------------- batch tab
        with gr.Tab("Score a call list"):
            section("Score a whole call list at once",
                    "Upload a CSV of customers and get it back scored and "
                    "prioritised, highest first.")
            gr.HTML(f"""
            <div class="callout">
              <h4>What the file needs</h4>
              <p>These columns, using the raw dataset names, comma or semicolon
              separated:</p>
              <p style="font-family:var(--font-mono);font-size:12.2px;
                        color:var(--ink)">{", ".join(RAW_COLUMNS)}</p>
              <p><code>duration</code> is not needed and is ignored if present —
              the models never use it. Any extra columns are passed through
              untouched, so you can keep an <code>actual_y</code> column to check
              the ranking against. <code>sample_customers.csv</code> in this Space
              is a ready-made example of 30 real held-out customers.</p>
            </div>""")
            with gr.Group(elem_classes="card"):
                card_header("Upload and score")
                with gr.Row():
                    upload = gr.File(label="CSV of customers",
                                     file_types=[".csv"])
                    batch_model = gr.Dropdown(MODEL_NAMES, value=DEFAULT_MODEL,
                                              label="Model")
                batch_button = gr.Button("Score the file", variant="primary")
            with gr.Group(elem_classes="card"):
                card_header("Result",
                            "Upload a file above and the scored list appears "
                            "here, highest score first.")
                batch_status = gr.Markdown()
                batch_file = gr.File(label="Scored customers", visible=False)
            batch_button.click(score_csv, inputs=[upload, batch_model],
                               outputs=[batch_file, batch_status])

        # --------------------------------------------------------- method tab
        with gr.Tab("Data and method"):
            gr.HTML(METHOD)
            section("What the data looks like")
            figure("fig01_eda_target_and_categories.png",
                   "The target is heavily imbalanced, and subscription rate "
                   "varies sharply by category.")
            figure("fig02_numeric_distributions.png",
                   "Age, balance and campaign history for subscribers against "
                   "non-subscribers.")
            section("How the models were built and chosen")
            figure("fig04_id3_root_information_gain.png",
                   "Information gain of every feature at the ID3 root. The "
                   "previous campaign's outcome is the most informative first "
                   "question by a wide margin.")
            figure("fig05_id3_root_split.png",
                   "The ID3 root split, worked out by hand.")
            figure("fig06_validation_tuning_id3_tree_nb.png",
                   "Choosing hyperparameters on validation data only.")
            figure("fig10_linear_svm_weights.png",
                   "The indicators that move the linear SVM's decision score "
                   "most, in both directions.")

        # -------------------------------------------------------- honesty tab
        with gr.Tab("What this model cannot do"):
            gr.HTML(HONESTY)
            figure("fig11_time_shift_scenario_B.png",
                   "The shift between the training and test periods.")
            figure("fig12_roc_pr_scenario_B.png",
                   "ROC and precision-recall curves under the time-ordered "
                   "split.")
            figure("fig13_confusion_matrices_scenario_B.png",
                   "Confusion matrices under the time-ordered split.")
            section("Every number, time-ordered split")
            gr.DataFrame(value=lambda: scenario_table(SCENARIO_B), wrap=True)

    gr.HTML(FOOTER)


if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, head=HEAD)
