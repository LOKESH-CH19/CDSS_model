"""
Unit tests for Blood Pipeline.
Verifies regex extraction, unit conversions, and vector creation.
"""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest
from ml.pipelines.blood_pipeline import (
    build_blood_vector,
    canonical_value,
    parse_blood_report,
)


def test_canonical_value_conversion():
    # 5.2 mmol/L total cholesterol -> mg/dL
    val, unit = canonical_value("total_cholesterol", 5.2, "mmol/L")
    assert unit == "mg/dL"
    assert val > 190.0 and val < 210.0
    
    # mg/dL unchanged
    val2, unit2 = canonical_value("ldl", 130.0, "mg/dL")
    assert unit2 == "mg/dL"
    assert val2 == 130.0


def test_parse_synthetic_blood_text():
    sample_text = """
    CENTRAL PATHOLOGY CLINICAL REPORT
    Patient: John Doe   Age: 58   Gender: Male
    -------------------------------------------
    Total Cholesterol: 215 mg/dL
    LDL Cholesterol: 142.5 mg/dL
    HDL: 38 mg/dL
    Triglycerides: 180 mg/dL
    Fasting Glucose: 110 mg/dL
    HbA1c: 6.1 %
    hs-CRP: 2.8 mg/L
    -------------------------------------------
    """
    res = parse_blood_report(sample_text)
    vals = res["values"]
    
    assert vals["total_cholesterol"]["value"] == 215.0
    assert vals["ldl"]["value"] == 142.5
    assert vals["hdl"]["value"] == 38.0
    assert vals["triglycerides"]["value"] == 180.0
    assert vals["glucose"]["value"] == 110.0
    assert vals["hba1c"]["value"] == 6.1
    assert vals["crp"]["value"] == 2.8


def test_build_blood_vector_availability():
    empty_dict = {}
    vec_empty, avail_empty = build_blood_vector(empty_dict)
    assert vec_empty.shape == (1, 7)
    assert avail_empty is False
    
    present_dict = {"ldl": {"value": 140.0}}
    vec_pres, avail_pres = build_blood_vector(present_dict)
    assert vec_pres.shape == (1, 7)
    assert avail_pres is True
