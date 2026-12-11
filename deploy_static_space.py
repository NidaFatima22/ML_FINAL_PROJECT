"""Deploy the front end to a free Hugging Face Static Space.

Hugging Face charges for Docker and Gradio Spaces on cpu-basic; Static Spaces
are free. The models are small enough to score in the browser, so the whole
site ships as static files and needs no Python at run time:

    python export_browser_bundle.py     # write frontend/model/
    python verify_browser_bundle.py     # prove the JS matches scikit-learn
    python deploy_static_space.py --repo your-username/term-deposit-predictor

A Static Space serves its repository root, so frontend/ is uploaded flat and
a Space card with `sdk: static` is generated for it. The project's own
README.md is left alone.

deploy_space.py is the Docker equivalent, for anyone with a PRO account.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"

SPACE_CARD = """---
title: Term Deposit Subscription Predictor
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Five ML models vote on whether a customer subscribes
tags:
  - tabular-classification
  - scikit-learn
  - banking
  - imbalanced-classification
---

# Term Deposit Subscription Predictor

Final project for **Introduction to Machine Learning, Section 7A**, The
University of Lahore — Nida Fatima (70146296) and M. Umer (70146876).

Five models trained on the UCI Bank Marketing data (45,211 real calls) vote on
whether a customer will subscribe to a term deposit: an ID3 tree written from
scratch, categorical Naive Bayes, an entropy decision tree, a linear SVM and an
RBF SVM. Call `duration` is deliberately excluded, so the prediction is one a
bank could actually make *before* dialling.

## Everything runs in your browser

There is no server. The fitted models are exported to ~520 KB of parameters and
scored in JavaScript:

| Model | How it ships |
|---|---|
| ID3 | the tree as JSON, walked directly |
| Naive Bayes | log-probability tables, one sum per feature |
| Decision tree | 135 nodes over one-hot columns |
| Linear SVM | 100 coefficients — a dot product |
| RBF SVM | 17,796 support vectors, each a one-hot row of 15 active columns, stored as byte indices |

`verify_browser_bundle.py` in the source repository re-scores all 9,039
held-out test customers through both scikit-learn and this JavaScript and
checks they agree, so the numbers here are the numbers in the report.

## The honest finding

Scenario A splits the data at random and every model looks reasonable
(ROC AUC 0.75–0.79). Scenario B splits it in calendar order, and the models
collapse (0.54–0.64) while the subscriber rate climbs from 5.8% to 40.7%.
Answering *yes to everybody* then scores F1 0.5786 — better than four of the
five models. The Insights tab shows both.

## Educational demonstration only

Coursework, not a product and not financial advice. It must not be used to
decide who a real bank calls or what anyone is offered. Data: S. Moro, P. Rita
and P. Cortez, *Bank Marketing*, UCI Machine Learning Repository, 2014,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Source: <https://github.com/NidaFatima22/ML_FINAL_PROJECT>
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Deploy the front end to a free HF Static Space")
    parser.add_argument("--repo", required=True,
                        help="Space id, e.g. your-username/term-deposit-predictor")
    parser.add_argument("--token", default=None,
                        help="HF token with write permission (else HF_TOKEN, "
                             "else the cached login)")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def check_ready():
    """Refuse to ship a front end whose model files are missing."""
    needed = [
        FRONTEND / "index.html",
        FRONTEND / "styles.css",
        FRONTEND / "app.js",
        FRONTEND / "scorer.js",
        FRONTEND / "model" / "params.json",
        FRONTEND / "model" / "results.json",
        FRONTEND / "model" / "rbf_sv.bin",
        FRONTEND / "model" / "rbf_dual.bin",
    ]
    missing = [p for p in needed if not p.is_file()]
    if missing:
        print("Cannot deploy; these are missing:", file=sys.stderr)
        for p in missing:
            print("  -", p.relative_to(ROOT), file=sys.stderr)
        print("\nRun `python export_browser_bundle.py` first.", file=sys.stderr)
        sys.exit(1)


def stage(folder: Path):
    """Copy frontend/ flat into `folder` and add the Space card."""
    for item in FRONTEND.iterdir():
        target = folder / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    (folder / "README.md").write_text(SPACE_CARD, encoding="utf-8")

    files = sorted(p for p in folder.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    print(f"Staged {len(files)} files ({total / 1024:.0f} KB):")
    for p in files:
        print(f"  {p.stat().st_size:>9,}  {p.relative_to(folder).as_posix()}")
    return total


def main():
    args = parse_args()
    check_ready()

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "space"
        folder.mkdir()
        stage(folder)

        if args.dry_run:
            print("\nDry run: nothing was uploaded.")
            return

        try:
            from huggingface_hub import HfApi
        except ImportError:
            sys.exit("huggingface_hub is not installed. "
                     "Run: pip install huggingface_hub")

        api = HfApi(token=args.token or os.environ.get("HF_TOKEN"))
        try:
            who = api.whoami()
        except Exception:
            sys.exit("Not signed in. Pass --token, set HF_TOKEN, "
                     "or run `hf auth login`.")
        print(f"\nSigned in as: {who.get('name', '?')}")

        print(f"Creating or reusing Static Space: {args.repo}")
        api.create_repo(repo_id=args.repo, repo_type="space",
                        space_sdk="static", private=args.private,
                        exist_ok=True)

        print("Uploading...")
        api.upload_folder(repo_id=args.repo, repo_type="space",
                          folder_path=str(folder),
                          commit_message="Deploy the term deposit predictor")

    url = f"https://huggingface.co/spaces/{args.repo}"
    print(f"\nDone:\n  {url}")
    print("A static Space goes live in a few seconds, never sleeps, "
          "and costs nothing.")


if __name__ == "__main__":
    main()
