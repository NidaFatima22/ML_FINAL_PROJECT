"""Data cleaning, feature engineering, and training-only preprocessing.

Run: python data_preprocessing.py
Keep this file beside naive_bayes.py, decision_tree.py, and bank_full.csv.
Model scripts call prepare_data() automatically; no earlier run is required.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
BASE_DIR = Path(__file__).resolve().parent


def parse_arguments(description, output_name):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, help="Path to bank_full.csv")
    parser.add_argument("--output", type=Path,
                        default=BASE_DIR / "results" / output_name,
                        help="Folder for generated results")
    return parser.parse_args()


def load_bank_csv(data_path=None):
    if data_path is not None:
        data_path = Path(data_path).expanduser()
        if not data_path.is_file():
            raise FileNotFoundError(f"CSV not found: {data_path}")
    else:
        candidates = [BASE_DIR / "bank_full.csv", Path("bank_full.csv"),
                      Path("upload/bank_full.csv")]
        data_path = next((path for path in candidates if path.is_file()), None)
        if data_path is None:
            try:
                from google.colab import files
            except ImportError:
                raise FileNotFoundError(
                    "Put bank_full.csv beside the three Python files, "
                    "or supply --data /path/to/bank_full.csv."
                ) from None
            print("Choose bank_full.csv in the upload dialog.")
            uploaded = files.upload()
            names = [name for name in uploaded if Path(name).suffix.lower() == ".csv"]
            if "bank_full.csv" in names:
                name = "bank_full.csv"
            elif len(names) == 1:
                name = names[0]
            else:
                raise FileNotFoundError("Upload exactly one CSV: bank_full.csv.")
            data_path = Path(Path(name).name)
            data_path.write_bytes(uploaded[name])
    raw = pd.read_csv(data_path, sep=";")
    expected = {"age", "job", "marital", "education", "default", "balance",
                "housing", "loan", "contact", "day", "month", "duration",
                "campaign", "pdays", "previous", "poutcome", "y"}
    if set(raw.columns) != expected or raw.empty:
        raise ValueError("Expected bank_full.csv with 17 semicolon-separated columns.")
    return data_path, raw


def prepare_data(data_path=None):
    """Fit medians, quantile bins and category codes on training rows only."""
    DATA_PATH, df_raw = load_bank_csv(data_path)
    print("Dataset shape:", df_raw.shape)

    # Fixed cleaning rules; unknown categories and valid extremes are retained.
    df = df_raw.copy()
    text_changes = 0
    for col in df.select_dtypes(include="object"):
        normalized = df[col].str.strip().str.lower()
        text_changes += int((df[col] != normalized).sum())
        df[col] = normalized.replace("", np.nan)
    unknown_counts = {
        col: int(df[col].eq("unknown").sum())
        for col in df.select_dtypes(include="object")
        if df[col].eq("unknown").any()
    }
    assert df["y"].isin(["no", "yes"]).all(), "Invalid or missing target."
    numeric_columns = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
    invalid_counts = {}
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = df[col].notna() & (~np.isfinite(df[col]) | df[col].mod(1).ne(0))
        if col == "age":
            bad |= df[col].le(0)
        elif col == "day":
            bad |= df[col].notna() & ~df[col].between(1, 31)
        elif col == "campaign":
            bad |= df[col].lt(1)
        elif col == "pdays":
            bad |= df[col].lt(-1)
        elif col in ["duration", "previous"]:
            bad |= df[col].lt(0)
        invalid_counts[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    history_inconsistencies = int((df["pdays"].eq(-1) != df["previous"].eq(0)).sum())
    assert history_inconsistencies == 0, "Inspect inconsistent contact history."
    raw_duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().drop(columns="duration")
    predictor_columns = df.columns.drop("y").tolist()
    conflicting_profiles = int(df.groupby(predictor_columns, dropna=False)["y"].nunique().gt(1).sum())
    assert conflicting_profiles == 0, "Duplicate profiles have conflicting labels."
    profile_duplicate_count = int(df.duplicated(subset=predictor_columns).sum())
    df = df.drop_duplicates(subset=predictor_columns).copy()
    audit = {
        "raw_rows": len(df_raw), "raw_columns": len(df_raw.columns),
        "raw_missing_cells": int(df_raw.isna().sum().sum()),
        "raw_duplicates": raw_duplicate_count,
        "profile_duplicates_removed": profile_duplicate_count,
        "clean_rows": len(df), "text_changes": text_changes,
        "unknown_counts": unknown_counts, "invalid_counts": invalid_counts,
        "history_inconsistencies": history_inconsistencies,
        "conflicting_profiles": conflicting_profiles,
        "raw_target_counts": df_raw.y.value_counts().to_dict(),
        "clean_target_counts": df.y.value_counts().to_dict(),
        "input_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    }
    print(json.dumps(audit, indent=2))


    # Remove duration and duplicate profiles before stratified 60/20/20 splits.
    X = df.drop(columns="y")
    y = df["y"].map({"no": 0, "yes": 1})
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.5, stratify=y_holdout, random_state=SEED
    )
    split_summary = pd.DataFrame([
        {"split": name, "rows": len(target), "no": int(target.eq(0).sum()),
         "yes": int(target.eq(1).sum()), "yes_percent": 100 * target.mean()}
        for name, target in [("train", y_train), ("validation", y_val), ("test", y_test)]
    ])
    print(split_summary.round(4).to_string(index=False))
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_val) + len(X_test) == len(df)


    # Medians and quantile boundaries are learned from X_train only.
    numeric_for_bins = ["age", "balance"]
    medians = X_train[numeric_for_bins].median().to_dict()
    bin_edges = {
        col: np.unique(X_train[col].fillna(medians[col]).quantile([.2, .4, .6, .8]).to_numpy())
        for col in numeric_for_bins
    }
    original_categories = ["job", "marital", "education", "default", "housing",
                           "loan", "contact", "month", "poutcome"]

    def prepare_features(frame):
        prepared = frame[original_categories].fillna("missing").copy()
        prepared["day"] = frame["day"].astype("Int64").astype("string").fillna("missing")
        for col in numeric_for_bins:
            values = frame[col].fillna(medians[col]).to_numpy()
            prepared[col + "_bin"] = [
                "bin_" + str(n) for n in np.digitize(values, bin_edges[col], right=True)
            ]
        prepared["campaign_group"] = pd.cut(
            frame["campaign"], [-np.inf, 1, 3, 7, np.inf],
            labels=["1", "2-3", "4-7", "8+"]
        ).astype("string").fillna("missing")
        prepared["previous_group"] = pd.cut(
            frame["previous"], [-np.inf, 0, 1, 3, 7, np.inf],
            labels=["0", "1", "2-3", "4-7", "8+"]
        ).astype("string").fillna("missing")
        prepared["contact_recency"] = pd.cut(
            frame["pdays"], [-np.inf, -1, 30, 90, 180, 365, np.inf],
            labels=["never", "0-30", "31-90", "91-180", "181-365", "366+"]
        ).astype("string").fillna("missing")
        return prepared.astype(str)

    F_train = prepare_features(X_train)
    F_val = prepare_features(X_val)
    outlier_rows = []
    for col in ["age", "balance", "campaign", "previous", "pdays"]:
        values = X_train[col]
        if col == "pdays":
            values = values[values >= 0]
        q1, q3 = values.quantile([.25, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_rows.append({"feature": col, "n": len(values), "Q1": q1, "Q3": q3,
                             "lower": lo, "upper": hi,
                             "flagged": int(((values < lo) | (values > hi)).sum())})
    outliers = pd.DataFrame(outlier_rows)
    print("Training medians:", medians)
    print("Training bin boundaries:", {c: v.tolist() for c, v in bin_edges.items()})
    print("Training IQR diagnostics (all valid records retained):")
    print(outliers.to_string(index=False))
    print("Prepared features:", list(F_train.columns))
    print(F_train.head().to_string(index=False))


    # Reserve code 0 for categories absent from training.
    nb_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    N_train = (nb_encoder.fit_transform(F_train) + 1).astype(int)
    N_val = (nb_encoder.transform(F_val) + 1).astype(int)
    category_counts = np.array([len(c) + 1 for c in nb_encoder.categories_])

    F_test = prepare_features(X_test)
    N_test = (nb_encoder.transform(F_test) + 1).astype(int)
    feature_dictionary = {
        "target": {"0": "no", "1": "yes"},
        "training_medians": medians,
        "quantile_bin_boundaries": {c: v.tolist() for c, v in bin_edges.items()},
        "bin_rule": "bin_0 <= first boundary; internal bins (left, right]; final bin > last boundary",
        "category_codes": {col: {"0": "UNSEEN", **{str(i + 1): str(value) for i, value in enumerate(cats)}}
                           for col, cats in zip(F_train.columns, nb_encoder.categories_)}
    }

    for frame in [F_train, F_val, F_test]:
        assert "duration" not in frame and "y" not in frame
        assert frame.shape[1] == 15 and not frame.isna().any().any()
    for matrix in [N_train, N_val, N_test]:
        assert np.isfinite(matrix).all() and (matrix >= 0).all()
        assert (matrix < category_counts).all()
    return {
        "features": {"train": F_train, "validation": F_val, "test": F_test},
        "encoded": {"train": N_train, "validation": N_val, "test": N_test},
        "targets": {"train": y_train, "validation": y_val, "test": y_test},
        "encoder": nb_encoder, "category_counts": category_counts,
        "feature_dictionary": feature_dictionary, "audit": audit,
        "split_summary": split_summary, "outliers": outliers,
    }


def save_prepared_data(data, output_dir):
    output_dir = Path(output_dir)
    prepared_dir = output_dir / "prepared_data"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    memberships = []
    for name in ["train", "validation", "test"]:
        target = data["targets"][name]
        prepared = pd.DataFrame(data["encoded"][name],
                                columns=data["features"][name].columns)
        prepared["y"] = target.to_numpy()
        prepared.to_csv(prepared_dir / (name + ".csv"), index=False)
        memberships.append(pd.DataFrame({
            "split": name, "row_in_prepared_csv": np.arange(len(target)) + 2,
            "source_csv_line": target.index.to_numpy() + 2,
        }))
    pd.concat(memberships).to_csv(output_dir / "split_membership.csv", index=False)
    data["split_summary"].to_csv(output_dir / "split_summary.csv", index=False)
    data["outliers"].to_csv(output_dir / "training_outlier_audit.csv", index=False)
    for filename, value in [("data_audit.json", data["audit"]),
                             ("feature_dictionary.json", data["feature_dictionary"])]:
        (output_dir / filename).write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    args = parse_arguments("Prepare the Bank Marketing dataset", "preprocessing")
    data = prepare_data(args.data)
    save_prepared_data(data, args.output)
    print("Saved results in:", args.output.resolve())


if __name__ == "__main__":
    main()
