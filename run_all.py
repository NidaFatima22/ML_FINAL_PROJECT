"""Run the complete project from raw data to final results.

Run: python run_all.py [--data path/to/bank_full.csv] [--stages a1 nb tree lecture svm compare final]

Stages (default: all, in this order):
  a1       Assignment 1  native ID3, time-ordered split        -> results/assignment1
  nb       Assignment 2  Categorical Naive Bayes               -> results/naive_bayes
  tree     Assignment 2  entropy decision tree                 -> results/decision_tree
  lecture  Assignment 3  SVM lecture examples                  -> results/svm_lecture
  svm      Assignment 3  linear and RBF SVMs                   -> results/svm
  compare  Assignment 3  SVM vs Naive Bayes vs tree            -> results/comparison
  final    Final project all five models, EDA, time shift      -> results/final

The SVM stage fits 15 models (roughly 15 to 30 minutes in total). Fitted models are
cached, so an interrupted run continues where it stopped.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
ORDER = ["a1", "nb", "tree", "lecture", "svm", "compare", "final"]


def command(stage, data):
    py = sys.executable
    data_args = ["--data", str(data)]
    return {
        "a1": [py, "bank_id3.py", "--input", str(data), "--output", str(BASE / "results" / "assignment1")],
        "nb": [py, "naive_bayes.py"] + data_args,
        "tree": [py, "decision_tree.py"] + data_args,
        "lecture": [py, "svm_lecture_examples.py"],
        "svm": [py, "svm_models.py"] + data_args,
        "compare": [py, "compare_models.py"],
        "final": [py, "final_project.py"] + data_args,
    }[stage]


def main():
    parser = argparse.ArgumentParser(description="Run all project stages")
    parser.add_argument("--data", type=Path, default=BASE / "bank_full.csv", help="Path to bank_full.csv")
    parser.add_argument("--stages", nargs="+", choices=ORDER, default=ORDER)
    args = parser.parse_args()
    if not args.data.is_file():
        sys.exit(f"bank_full.csv not found at {args.data}. Put it beside run_all.py or use --data.")
    for stage in [s for s in ORDER if s in args.stages]:
        print(f"\n=== Stage {stage} ===", flush=True)
        start = time.time()
        result = subprocess.run(command(stage, args.data.resolve()), cwd=BASE)
        if result.returncode != 0:
            sys.exit(f"Stage {stage} failed (exit code {result.returncode}).")
        print(f"=== Stage {stage} finished in {time.time() - start:.0f}s ===", flush=True)
    print("\nAll requested stages finished. Open results/final for the final results and figures.")


if __name__ == "__main__":
    main()
