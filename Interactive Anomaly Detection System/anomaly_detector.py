"""Dataset validation, preprocessing, and Isolation Forest anomaly detection."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

RANDOM_STATE = 42
MIN_ROWS = 5
MAX_ROWS = 50_000
MAX_COLS = 100

CONTAMINATION_MIN = 0.01
CONTAMINATION_MAX = 0.50
ESTIMATORS_MIN = 50
ESTIMATORS_MAX = 500


class DatasetValidationError(ValueError):
    """Raised when an uploaded or selected dataset fails validation."""


class ParameterValidationError(ValueError):
    """Raised when model hyperparameters or feature selections are invalid."""


def _extract_row_identifiers(df: pd.DataFrame) -> list[str]:
    """Preserve original row identifiers from an ID column if available, else 1-based row numbers."""
    preferred_names = {"record_id", "sample_id", "row_id", "observation_id", "id"}
    for col in df.columns:
        if col.strip().lower() in preferred_names and df[col].notna().all():
            return [str(val) for val in df[col].tolist()]

    # Fall back to first non-numeric column with unique non-null values
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) and df[col].notna().all() and df[col].is_unique:
            return [str(val) for val in df[col].tolist()]

    return [str(idx + 1) for idx in range(len(df))]


def parse_and_validate_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Validate a DataFrame and extract metadata, numerical columns, and preview rows."""
    if df is None or df.empty:
        raise DatasetValidationError("The dataset is empty. Please provide a CSV with at least 5 rows.")

    if len(df) < MIN_ROWS:
        raise DatasetValidationError(
            f"The dataset has only {len(df)} rows. At least {MIN_ROWS} rows are required for Isolation Forest."
        )

    if len(df) > MAX_ROWS:
        raise DatasetValidationError(
            f"The dataset exceeds the maximum supported limit of {MAX_ROWS:,} rows (got {len(df):,})."
        )

    if len(df.columns) > MAX_COLS:
        raise DatasetValidationError(
            f"The dataset exceeds the maximum supported limit of {MAX_COLS} columns (got {len(df.columns)})."
        )

    # Identify numerical columns (excluding boolean or completely empty columns)
    numeric_candidates = df.select_dtypes(include=[np.number]).columns.tolist()
    numerical_columns = [
        col for col in numeric_candidates
        if not pd.api.types.is_bool_dtype(df[col]) and df[col].notna().any()
    ]

    if not numerical_columns:
        raise DatasetValidationError(
            "No usable numerical columns were found. Isolation Forest requires at least 1 numerical feature."
        )

    excluded_columns = [col for col in df.columns if col not in numerical_columns]
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = int(sum(missing_by_col.values()))
    numerical_missing = int(sum(missing_by_col[col] for col in numerical_columns))

    # Build clean JSON-serializable preview of first 10 rows
    preview_df = df.head(10).copy()
    preview_records = preview_df.where(pd.notna(preview_df), None).to_dict(orient="records")

    return {
        "df": df,
        "row_ids": _extract_row_identifiers(df),
        "total_records": int(len(df)),
        "total_columns": int(len(df.columns)),
        "all_columns": [str(c) for c in df.columns.tolist()],
        "numerical_columns": numerical_columns,
        "excluded_columns": excluded_columns,
        "total_missing_values": total_missing,
        "numerical_missing_values": numerical_missing,
        "missing_by_column": missing_by_col,
        "preview": preview_records,
    }


def validate_parameters(
    contamination: Any,
    n_estimators: Any,
    selected_features: Any,
    available_numerical_columns: list[str],
) -> tuple[float, int, list[str]]:
    """Validate Isolation Forest parameters and feature selection."""
    try:
        contamination_val = float(contamination)
    except (TypeError, ValueError) as exc:
        raise ParameterValidationError("Contamination must be a numeric value between 0.01 and 0.50.") from exc

    if not (CONTAMINATION_MIN <= contamination_val <= CONTAMINATION_MAX):
        raise ParameterValidationError(
            f"Contamination must be between {CONTAMINATION_MIN:.2f} and {CONTAMINATION_MAX:.2f}."
        )

    try:
        if isinstance(n_estimators, bool):
            raise ValueError("Boolean not allowed")
        n_estimators_float = float(n_estimators)
        if not n_estimators_float.is_integer():
            raise ValueError("Must be an integer")
        n_estimators_val = int(n_estimators_float)
    except (TypeError, ValueError) as exc:
        raise ParameterValidationError("Number of estimators must be an integer between 50 and 500.") from exc

    if not (ESTIMATORS_MIN <= n_estimators_val <= ESTIMATORS_MAX):
        raise ParameterValidationError(
            f"Number of estimators must be between {ESTIMATORS_MIN} and {ESTIMATORS_MAX}."
        )

    if not isinstance(selected_features, list) or not selected_features:
        raise ParameterValidationError("Please select at least 1 numerical feature for anomaly detection.")

    invalid_cols = [col for col in selected_features if col not in available_numerical_columns]
    if invalid_cols:
        raise ParameterValidationError(
            f"Invalid or non-numerical feature(s) selected: {', '.join(map(str, invalid_cols))}."
        )

    # Deduplicate while preserving user order
    deduped_features = list(dict.fromkeys(selected_features))
    return contamination_val, n_estimators_val, deduped_features


def run_isolation_forest(
    parsed_dataset: dict[str, Any],
    selected_features: list[str],
    contamination: float = 0.05,
    n_estimators: int = 100,
) -> dict[str, Any]:
    """Impute missing numerical values and run Isolation Forest on selected features."""
    contamination_val, n_estimators_val, features = validate_parameters(
        contamination=contamination,
        n_estimators=n_estimators,
        selected_features=selected_features,
        available_numerical_columns=parsed_dataset["numerical_columns"],
    )

    df = parsed_dataset["df"]
    row_ids = parsed_dataset["row_ids"]

    # Extract only selected numerical columns and replace inf/-inf with NaN before median imputation
    feature_frame = df[features].replace([np.inf, -np.inf], np.nan)
    if feature_frame.dropna(how="all").empty:
        raise DatasetValidationError("Selected numerical features contain only missing or infinite values.")

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(feature_frame)
    imputed_df = pd.DataFrame(X_imputed, columns=features)

    start_time = time.perf_counter()
    model = IsolationForest(
        contamination=contamination_val,
        n_estimators=n_estimators_val,
        random_state=RANDOM_STATE,
    )
    labels = model.fit_predict(X_imputed)
    # Negate decision_function so higher displayed scores mean MORE anomalous observations (boundary = 0.0)
    anomaly_scores = -model.decision_function(X_imputed)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    total_points = int(len(labels))
    anomaly_count = int(np.sum(labels == -1))
    normal_count = int(np.sum(labels == 1))
    anomaly_pct = (anomaly_count / total_points) * 100.0

    records = []
    for idx in range(total_points):
        label_int = int(labels[idx])
        feat_values = {col: round(float(imputed_df.iloc[idx][col]), 6) for col in features}
        records.append({
            "row_id": row_ids[idx],
            "anomaly_score": round(float(anomaly_scores[idx]), 6),
            "label": label_int,
            "status": "Anomaly" if label_int == -1 else "Normal",
            "features": feat_values,
        })

    return {
        "summary": {
            "total_points": total_points,
            "normal_count": normal_count,
            "anomaly_count": anomaly_count,
            "anomaly_percentage": round(anomaly_pct, 2),
            "execution_time_ms": round(elapsed_ms, 2),
            "contamination": contamination_val,
            "n_estimators": n_estimators_val,
            "random_state": RANDOM_STATE,
            "selected_features": features,
            "score_convention": "Higher score = more anomalous (-decision_function; boundary at 0.0)",
        },
        "records": records,
    }
