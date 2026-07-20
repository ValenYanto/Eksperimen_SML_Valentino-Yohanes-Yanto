"""Preprocessing otomatis untuk dataset IBM Telco Customer Churn."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
RAW_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET_COLUMN = "Churn"
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def _resolve_csv(input_path: str | Path) -> Path:
    path = Path(input_path).expanduser().resolve()
    csv_path = path / RAW_FILENAME if path.is_dir() else path
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {csv_path}. "
            f"Letakkan {RAW_FILENAME} pada folder telco_churn_raw."
        )
    return csv_path


def preprocess_data(input_path: str, output_dir: str):
    """
    Load dataset, bersihkan, encode, scale, split train/test, dan simpan hasil.

    Preprocessor hanya di-fit pada data train untuk menghindari data leakage.
    Return: X_train, X_test, y_train, y_test.
    """
    csv_path = _resolve_csv(input_path)
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(csv_path)
    required = {"customerID", TARGET_COLUMN, *NUMERIC_COLUMNS}
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing_columns)}")

    original_rows = len(data)
    data = data.drop_duplicates().copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["SeniorCitizen"] = data["SeniorCitizen"].astype(str)

    invalid_target = set(data[TARGET_COLUMN].dropna().unique()).difference({"Yes", "No"})
    if invalid_target:
        raise ValueError(f"Nilai target tidak dikenal: {sorted(invalid_target)}")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Target Churn mengandung nilai kosong.")

    X = data.drop(columns=["customerID", TARGET_COLUMN])
    y = data[TARGET_COLUMN].map({"No": 0, "Yes": 1}).astype("int8")
    categorical_columns = [c for c in X.columns if c not in NUMERIC_COLUMNS]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLUMNS),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        verbose_feature_names_out=False,
    )

    train_array = preprocessor.fit_transform(X_train_raw)
    test_array = preprocessor.transform(X_test_raw)
    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train = pd.DataFrame(train_array, columns=feature_names, index=X_train_raw.index)
    X_test = pd.DataFrame(test_array, columns=feature_names, index=X_test_raw.index)
    y_train = y_train.rename(TARGET_COLUMN)
    y_test = y_test.rename(TARGET_COLUMN)

    train_data = X_train.assign(**{TARGET_COLUMN: y_train}).reset_index(drop=True)
    test_data = X_test.assign(**{TARGET_COLUMN: y_test}).reset_index(drop=True)
    train_data.to_csv(destination / "train.csv", index=False)
    test_data.to_csv(destination / "test.csv", index=False)
    joblib.dump(preprocessor, destination / "preprocessor.joblib")

    metadata = {
        "source": str(csv_path),
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "raw_rows": original_rows,
        "rows_after_deduplication": len(data),
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "target_column": TARGET_COLUMN,
        "target_mapping": {"No": 0, "Yes": 1},
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": categorical_columns,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
    }
    (destination / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Preprocessing selesai: {len(train_data)} train, {len(test_data)} test")
    print(f"Output: {destination}")
    return X_train, X_test, y_train, y_test


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-path",
        default=str(script_dir.parent / "telco_churn_raw" / RAW_FILENAME),
        help="Path CSV mentah atau folder yang memuat CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(script_dir / "telco_churn_preprocessing"),
        help="Folder tujuan train.csv, test.csv, dan preprocessor.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_data(args.input_path, args.output_dir)
