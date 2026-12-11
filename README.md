# Bank Marketing: Final Project (ML, Section 7A)

Nida Fatima (70146296) and M. Umer (70146876)

Predict whether a bank customer subscribes to a term deposit (UCI Bank Marketing, `bank_full.csv`,
45,211 rows). The project combines Assignments 1 to 3 and compares five models: native ID3,
Categorical Naive Bayes, an entropy decision tree, a linear SVM and an RBF SVM.

## How to run
1. Put `bank_full.csv` (semicolon separated) in this folder, or pass `--data path/to/bank_full.csv`.
2. `pip install -r requirements.txt`
3. `python run_all.py`  (the SVM stage takes about 15 to 30 minutes; fitted models are cached, so an
   interrupted run continues where it stopped). Single stages: `python run_all.py --stages final`.
4. Open `Final_Project.ipynb` to browse every table and figure, or read the report.

## Stages and files
| Stage | Script | Output folder |
|---|---|---|
| a1 | `bank_id3.py` (Assignment 1: preparation, leakage audit, ID3 from scratch, time-ordered split) | `results/assignment1` |
| nb | `naive_bayes.py` (Assignment 2) | `results/naive_bayes` |
| tree | `decision_tree.py` (Assignment 2) | `results/decision_tree` |
| lecture | `svm_lecture_examples.py` (Assignment 3: lecture examples) | `results/svm_lecture` |
| svm | `svm_models.py` (Assignment 3: linear and RBF SVM) | `results/svm` |
| compare | `compare_models.py` (Assignment 3: SVM vs NB vs tree) | `results/comparison` |
| final | `final_project.py` (EDA, all five models on one split, time-ordered re-test) | `results/final` |

`data_preprocessing.py` is the shared Assignment 2 preprocessing and split (random stratified 60/20/20,
seed 42, `duration` removed). Every model is fitted on training rows only; validation rows choose
hyperparameters and the decision threshold; the test rows are used once.

## Two evaluation scenarios
* **A (random split):** all five models on identical test records.
* **B (time-ordered split from Assignment 1):** every model refitted on the first 70% of the file,
  validated on the next 15% and tested on the last 15%.

Key outputs: `results/final/scenario_A_test_metrics.csv`, `results/final/scenario_B/scenario_B_test_metrics.csv`,
`results/final/final_results_all_scenarios.csv`, and `results/final/figures/*.png` (black and white).

Tested with Python 3.12, NumPy 2.5, pandas 3.0, scikit-learn 1.9 and Matplotlib 3.11.
