"""
Patient Data Preprocessing Pipeline.
Handles cleaning, median/mode imputation, standard scaling, and one-hot encoding.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Standard reference medians/modes for clinical validation and inference fallback
DEFAULT_NUMERIC_IMPUTE = {
    "age": 55.0,
    "trestbps": 130.0,
    "chol": 240.0,
    "thalach": 150.0,
    "oldpeak": 0.8,
}

DEFAULT_CATEGORICAL_IMPUTE = {
    "sex": 1,
    "cp": 1,
    "fbs": 0,
    "restecg": 0,
    "exang": 0,
    "slope": 1,
    "ca": 0.0,
    "thal": 3.0,
}

# Standard categorical levels across UCI dataset
KNOWN_CATEGORICAL_VALUES = {
    "sex": ["0", "1"],
    "cp": ["1", "2", "3", "4"],
    "fbs": ["0", "1"],
    "restecg": ["0", "1", "2"],
    "exang": ["0", "1"],
    "slope": ["1", "2", "3"],
    "ca": ["0.0", "1.0", "2.0", "3.0"],
    "thal": ["3.0", "6.0", "7.0"],
}


def get_expected_feature_columns() -> List[str]:
    """Returns fixed list of one-hot encoded and numeric column names."""
    cols = list(NUMERIC)
    for cat in CATEGORICAL:
        levels = KNOWN_CATEGORICAL_VALUES[cat]
        # drop_first=True
        for lvl in levels[1:]:
            cols.append(f"{cat}_{lvl}")
    return cols


def load_and_clean(path: str | Path) -> pd.DataFrame:
    """Load raw dataset CSV, clean missing values, impute medians/modes."""
    df = pd.read_csv(path)
    df = df.replace("?", np.nan)
    
    for col in NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median() if not df[col].dropna().empty else DEFAULT_NUMERIC_IMPUTE[col])
            
    for col in CATEGORICAL:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            mode_val = df[col].mode()[0] if not df[col].dropna().empty else DEFAULT_CATEGORICAL_IMPUTE[col]
            df[col] = df[col].fillna(mode_val)
            
    return df


def build_features(
    df: pd.DataFrame, 
    scaler: Optional[StandardScaler] = None, 
    fit: bool = False
) -> Tuple[np.ndarray, StandardScaler, List[str]]:
    """Build standardized feature matrix matching expected column order."""
    expected_cols = get_expected_feature_columns()
    
    # 1. Scale numeric features
    X_num = df[NUMERIC].values.astype(np.float32)
    if fit or scaler is None:
        scaler = StandardScaler().fit(X_num)
    X_num_scaled = scaler.transform(X_num)
    
    # 2. Build one-hot encoding deterministically (numeric comparison avoids '1' vs '1.0' mismatch)
    cat_feature_list = []
    for cat in CATEGORICAL:
        levels = KNOWN_CATEGORICAL_VALUES[cat]
        num_series = pd.to_numeric(df[cat], errors="coerce")
        for lvl in levels[1:]:
            lvl_num = float(lvl)
            cat_feature_list.append((num_series == lvl_num).astype(np.float32).values.reshape(-1, 1))
            
    X_cat = np.hstack(cat_feature_list)
    X = np.hstack([X_num_scaled, X_cat]).astype(np.float32)
    
    return X, scaler, expected_cols


def clean_patient_dict(raw: dict[str, Any], scaler: Optional[StandardScaler] = None) -> np.ndarray:
    """
    Transform single patient vitals dictionary into normalized feature vector (1, N).
    """
    row: dict[str, Any] = {}
    for col in NUMERIC:
        val = raw.get(col)
        if val is None or str(val).strip() == "":
            val = DEFAULT_NUMERIC_IMPUTE[col]
        else:
            try:
                val = float(val)
            except (ValueError, TypeError):
                val = DEFAULT_NUMERIC_IMPUTE[col]
        row[col] = val
        
    for col in CATEGORICAL:
        val = raw.get(col)
        if val is None or str(val).strip() == "":
            val = DEFAULT_CATEGORICAL_IMPUTE[col]
        else:
            try:
                val = float(val)
            except (ValueError, TypeError):
                val = DEFAULT_CATEGORICAL_IMPUTE[col]
        row[col] = val
        
    df_single = pd.DataFrame([row])
    X, _, _ = build_features(df_single, scaler=scaler, fit=False)
    return X
