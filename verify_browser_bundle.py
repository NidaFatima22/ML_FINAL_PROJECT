"""Check the JavaScript port against the Python models, row by row.

Rebuilds the 9,039 held-out test customers, scores every one of them through
model_utils.predict_one (scikit-learn) and through frontend/scorer.js (Node),
and reports the largest disagreement per model. Nothing is deployed unless
this passes.

    python verify_browser_bundle.py

Needs Node on PATH, which is only used here — the deployed site runs the same
scorer.js in the browser.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import model_utils  # noqa: E402

RAW_CSV = ROOT / "bank_full.csv"
SPLIT = ROOT / "results" / "decision_tree" / "split_membership.csv"

# How close counts as equal. The JS stores dual coefficients as float32, so the
# RBF SVM carries a little more error than the rest; everything else should be
# at the level of double-precision summation order.
# How close counts as equal.
#
# The two SVMs cannot agree to the last bit by construction. scikit-learn's
# SVC.decision_function sums over every support vector (17,988 for the linear
# model, 17,796 for the RBF); the JavaScript sums the linear model's 100
# coefficients instead, which is the same quantity with far less accumulated
# error. The gap is the error in scikit-learn's longer sum, not in the port.
TOLERANCE = {
    "ID3 (from scratch)": 1e-12,
    "Naive Bayes": 1e-9,
    "Decision tree": 1e-12,
    "Linear SVM": 1e-9,
    "RBF SVM": 1e-9,
}

# A percentile is a 1-decimal display figure read off 1,001 stored quantiles,
# many of which ARE test scores. A difference of ~1e-10 in a score that sits
# exactly on a quantile flips the count by one step, moving the figure by 0.1.
# Larger moves would mean a real disagreement.
PERCENTILE_STEP = 0.1001

NODE_RUNNER = r"""
const fs = require('fs');
const path = require('path');

// scorer.js expects fetch(); give it the files straight off disk instead.
const base = process.argv[2];
const { Scorer } = require(path.join(base, 'frontend', 'scorer.js'));

const params = JSON.parse(
  fs.readFileSync(path.join(base, 'frontend', 'model', 'params.json'), 'utf8'));
const svBuf = fs.readFileSync(path.join(base, 'frontend', 'model', 'rbf_sv.bin'));
const duBuf = fs.readFileSync(path.join(base, 'frontend', 'model', 'rbf_dual.bin'));

const support = new Uint8Array(svBuf.buffer, svBuf.byteOffset, svBuf.length);
const dual = new Float32Array(duBuf.buffer, duBuf.byteOffset, duBuf.length / 4);

const scorer = new Scorer(params, support, dual);
const records = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

const out = records.map((r) => {
  const p = scorer.predict(r);
  const scores = {};
  p.models.forEach((m) => { scores[m.model] = m.score; });
  return {
    scores: scores,
    votes: p.votes,
    features: p.features,
    percentiles: Object.fromEntries(p.models.map((m) => [m.model, m.percentile])),
    contributions: p.contributions,
  };
});
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


def load_test_rows() -> pd.DataFrame:
    """The same 9,039 rows build_bundle.py verified against."""
    raw = pd.read_csv(RAW_CSV, sep=";")
    membership = pd.read_csv(SPLIT)
    lines = membership.loc[membership["split"] == "test", "source_csv_line"]
    frame = raw.iloc[[n - 2 for n in lines]].reset_index(drop=True)
    return frame[model_utils.RAW_COLUMNS]


def main() -> int:
    if not RAW_CSV.is_file():
        sys.exit(f"{RAW_CSV.name} is missing; cannot rebuild the test rows.")

    print("Loading the bundle and the held-out test customers...")
    bundle = joblib.load(ROOT / "artifacts" / "bundle.joblib")
    frame = load_test_rows()
    records = frame.to_dict("records")
    print(f"  {len(records):,} test customers")

    # ---------------------------------------------------------- python side
    print("\nScoring through scikit-learn...")
    py_scores, py_votes, py_features, py_contrib = [], [], [], []
    for i, record in enumerate(records):
        features, results = model_utils.predict_one(bundle, record)
        py_scores.append({r["model"]: r["score"] for r in results})
        py_votes.append(sum(1 for r in results if r["yes"]))
        py_features.append({k: str(features.iloc[0][k])
                            for k in model_utils.FEATURE_NAMES})
        rows, bias, total = model_utils.linear_contributions(bundle, features)
        py_contrib.append({"rows": rows, "bias": bias, "total": total})
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1:,}/{len(records):,}")
    print(f"  {len(records):,}/{len(records):,}")

    # -------------------------------------------------------------- js side
    print("\nScoring the same rows through scorer.js under Node...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runner = tmp / "run.js"
        runner.write_text(NODE_RUNNER, encoding="utf-8")
        payload = tmp / "records.json"
        clean = [{k: (int(v) if isinstance(v, (np.integer,)) else
                      float(v) if isinstance(v, (np.floating,)) else v)
                  for k, v in r.items()} for r in records]
        payload.write_text(json.dumps(clean), encoding="utf-8")
        result_path = tmp / "out.json"

        proc = subprocess.run(
            ["node", str(runner), str(ROOT), str(payload), str(result_path)],
            capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
            print(proc.stderr[-4000:], file=sys.stderr)
            sys.exit("Node run failed.")
        js = json.loads(result_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------- compare
    print("\n" + "=" * 68)
    print("SCORES")
    print("=" * 68)
    failed = False
    for name in bundle["models"]:
        a = np.array([s[name] for s in py_scores], dtype=float)
        b = np.array([row["scores"][name] for row in js], dtype=float)
        diff = np.abs(a - b)
        worst = int(diff.argmax())
        tol = TOLERANCE[name]
        ok = diff.max() <= tol
        failed |= not ok
        print(f"  {'OK  ' if ok else 'FAIL'}  {name:20s} "
              f"max |py - js| = {diff.max():.3e}  (tolerance {tol:.0e})")
        if not ok:
            print(f"          worst row {worst}: py={a[worst]!r} js={b[worst]!r}")

    print("\n" + "=" * 68)
    print("DERIVED OUTPUTS")
    print("=" * 68)

    votes_py = np.array(py_votes)
    votes_js = np.array([row["votes"] for row in js])
    same = int((votes_py == votes_js).sum())
    ok = same == len(records)
    failed |= not ok
    print(f"  {'OK  ' if ok else 'FAIL'}  vote counts identical: "
          f"{same:,}/{len(records):,}")
    if not ok:
        bad = np.flatnonzero(votes_py != votes_js)[:5]
        for i in bad:
            print(f"          row {i}: py={votes_py[i]} js={votes_js[i]}")

    mismatched = [i for i, (p, j) in enumerate(zip(py_features, js))
                  if p != j["features"]]
    ok = not mismatched
    failed |= not ok
    print(f"  {'OK  ' if ok else 'FAIL'}  prepared features identical: "
          f"{len(records) - len(mismatched):,}/{len(records):,}")
    if mismatched:
        i = mismatched[0]
        for key in model_utils.FEATURE_NAMES:
            if py_features[i][key] != js[i]["features"][key]:
                print(f"          row {i} {key}: "
                      f"py={py_features[i][key]!r} js={js[i]['features'][key]!r}")

    bad_contrib = 0
    worst_contrib = 0.0
    for p, j in zip(py_contrib, js):
        jc = j["contributions"]
        if [r[0] for r in p["rows"]] != [r[0] for r in jc["rows"]]:
            bad_contrib += 1
            continue
        for (_, pw), (_, jw) in zip(p["rows"], jc["rows"]):
            worst_contrib = max(worst_contrib, abs(pw - jw))
        worst_contrib = max(worst_contrib, abs(p["total"] - jc["total"]))
    ok = bad_contrib == 0 and worst_contrib <= 1e-9
    failed |= not ok
    print(f"  {'OK  ' if ok else 'FAIL'}  linear SVM contributions: "
          f"{len(records) - bad_contrib:,}/{len(records):,} in the same order, "
          f"max weight diff {worst_contrib:.1e}")

    exact, one_step, worse = 0, 0, []
    for p, j in zip(py_scores, js):
        for name in bundle["models"]:
            py_pct = model_utils._percentile(bundle, name, p[name])
            js_pct = j["percentiles"][name]
            gap = abs(py_pct - js_pct)
            if gap <= 1e-9:
                exact += 1
            elif gap <= PERCENTILE_STEP:
                one_step += 1
            else:
                worse.append((name, py_pct, js_pct))
    total = len(records) * 5
    ok = not worse
    failed |= not ok
    print(f"  {'OK  ' if ok else 'FAIL'}  percentiles: {exact:,}/{total:,} identical, "
          f"{one_step:,} off by one 0.1 display step, {len(worse):,} further out")
    for name, a, b in worse[:5]:
        print(f"          {name}: py={a} js={b}")

    print("\n" + "=" * 68)
    if failed:
        print("FAILED - do not deploy this bundle.")
        return 1
    print("PASSED - the browser scorer reproduces the Python models.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
