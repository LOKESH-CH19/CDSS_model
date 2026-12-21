"""
Unit tests for Patient Pipeline.
Verifies cleaning, missing value imputation, scaling, and dictionary normalization.
"""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pytest
from ml.pipelines.patient_pipeline import (
    build_features,
    clean_patient_dict,
    get_expected_feature_columns,
    load_and_clean,
)


def test_expected_feature_columns_count():
    cols = get_expected_feature_columns()
    assert len(cols) == 20
    assert "age" in cols
    assert "trestbps" in cols
    assert "chol" in cols


def test_clean_patient_dict_handles_missing():
    raw = {"age": 62, "sex": 1}  # Missing most fields
    feat = clean_patient_dict(raw)
    assert feat.shape == (1, 20)
    assert not np.isnan(feat).any()
    assert not np.isinf(feat).any()


def test_clean_patient_dict_extreme_values():
    raw = {"age": "50", "trestbps": "140", "chol": "220", "cp": "3", "thalach": "160"}
    feat = clean_patient_dict(raw)
    assert feat.shape == (1, 20)
    assert not np.isnan(feat).any()
