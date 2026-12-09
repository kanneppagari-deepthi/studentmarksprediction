"""Data validation, cleaning, quality reporting, and Scikit-learn preprocessing pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    CATEGORICAL_OPTIONS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NAME_COLUMN,
    NUMERIC_FEATURES,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for numeric and categorical student features."""
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def validate_and_clean_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate uploaded or entered CSV data, normalize types/categories, and report issues."""
    warnings: list[str] = []
    errors: list[str] = []

    if df is None or df.empty:
        errors.append("The uploaded dataset is empty.")
        return pd.DataFrame(), warnings, errors

    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]

    expected = REQUIRED_COLUMNS if require_target else ([ID_COLUMN, NAME_COLUMN] + FEATURE_COLUMNS)
    # Allow batch prediction CSVs without student_id/student_name by generating defaults if missing
    if not require_target:
        if ID_COLUMN not in cleaned.columns:
            cleaned[ID_COLUMN] = [f"BATCH_{i + 1:03d}" for i in range(len(cleaned))]
            warnings.append(f"Generated default '{ID_COLUMN}' values since column was absent.")
        if NAME_COLUMN not in cleaned.columns:
            cleaned[NAME_COLUMN] = [f"Student {i + 1}" for i in range(len(cleaned))]
            warnings.append(f"Generated default '{NAME_COLUMN}' values since column was absent.")

    missing_cols = [col for col in expected if col not in cleaned.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return pd.DataFrame(), warnings, errors

    # Coerce numeric columns
    numeric_cols = NUMERIC_FEATURES + ([TARGET_COLUMN] if require_target else [])
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Normalize categorical columns cleanly
    for col in CATEGORICAL_FEATURES:
        valid_map = {opt.lower(): opt for opt in CATEGORICAL_OPTIONS[col]}
        cleaned[col] = cleaned[col].apply(
            lambda v: valid_map.get(str(v).strip().lower(), np.nan)
            if pd.notna(v) and str(v).strip() != ""
            else np.nan
        )

    # Clean ID and Name
    cleaned[ID_COLUMN] = cleaned[ID_COLUMN].astype(str).str.strip()
    cleaned[NAME_COLUMN] = cleaned[NAME_COLUMN].astype(str).str.strip()

    # Check duplicates on student_id
    dup_count = int(cleaned.duplicated(subset=[ID_COLUMN]).sum())
    if dup_count > 0:
        cleaned = cleaned.drop_duplicates(subset=[ID_COLUMN], keep="last").reset_index(drop=True)
        warnings.append(f"Removed {dup_count} duplicate '{ID_COLUMN}' row(s) (kept latest).")

    if require_target:
        missing_target = int(cleaned[TARGET_COLUMN].isna().sum())
        if missing_target > 0:
            cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
            warnings.append(f"Dropped {missing_target} row(s) with missing '{TARGET_COLUMN}'.")

        # Clip target marks to valid 0-100 range
        out_of_range = int(((cleaned[TARGET_COLUMN] < 0) | (cleaned[TARGET_COLUMN] > 100)).sum())
        if out_of_range > 0:
            cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].clip(0.0, 100.0)
            warnings.append(f"Clipped {out_of_range} '{TARGET_COLUMN}' value(s) to [0, 100].")

    if len(cleaned) == 0:
        errors.append("No valid rows remain after validation.")

    return cleaned, warnings, errors


def get_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Compute missing value counts, duplicates, and descriptive statistics."""
    if df.empty:
        return {
            "total_rows": 0,
            "total_columns": 0,
            "total_missing": 0,
            "duplicate_ids": 0,
            "missing_by_col": pd.DataFrame(),
            "numeric_summary": pd.DataFrame(),
        }

    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_df = pd.DataFrame(
        {
            "Column": missing_counts.index,
            "Data Type": [str(df[c].dtype) for c in missing_counts.index],
            "Missing Count": missing_counts.values,
            "Missing (%)": missing_pct.values,
            "Unique Values": [int(df[c].nunique(dropna=True)) for c in missing_counts.index],
        }
    )

    avail_num = [c for c in NUMERIC_FEATURES + [TARGET_COLUMN] if c in df.columns]
    numeric_summary = df[avail_num].describe().T.round(2) if avail_num else pd.DataFrame()

    dup_ids = int(df.duplicated(subset=[ID_COLUMN]).sum()) if ID_COLUMN in df.columns else 0

    return {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "total_missing": int(missing_counts.sum()),
        "duplicate_ids": dup_ids,
        "missing_by_col": missing_df,
        "numeric_summary": numeric_summary,
    }


def preprocess_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy of the dataset with median/mode imputation for EDA visualizations."""
    eda_df = df.copy()
    for col in NUMERIC_FEATURES:
        if col in eda_df.columns and eda_df[col].isna().any():
            eda_df[col] = eda_df[col].fillna(eda_df[col].median())

    for col in CATEGORICAL_FEATURES:
        if col in eda_df.columns and eda_df[col].isna().any():
            mode_series = eda_df[col].mode()
            fill_val = mode_series.iloc[0] if not mode_series.empty else CATEGORICAL_OPTIONS[col][0]
            eda_df[col] = eda_df[col].fillna(fill_val)

    return eda_df
