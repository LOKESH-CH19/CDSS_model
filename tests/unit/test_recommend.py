"""
Unit tests for Recommendation Engine rules.
Verifies risk bucketing and appropriate guideline rules for high risk and missing modalities.
"""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from ml.rules.recommend import bucket_risk, generate_recommendations


def test_bucket_risk():
    assert bucket_risk(0.15) == "Low"
    assert bucket_risk(0.45) == "Moderate"
    assert bucket_risk(0.85) == "High"


def test_recommendations_high_risk_and_elevated_ldl():
    factors = {"ldl": 155.0, "trestbps": 145.0}
    recs = generate_recommendations("High", factors, modalities_used=["patient", "blood"])
    
    joined = " ".join(recs)
    assert "Lipid management" in joined
    assert "Blood pressure" in joined
    assert "Cardiology referral" in joined
    # Missing ECG suggestion should be triggered
    assert "ECG not available" in joined


def test_recommendations_missing_blood():
    factors = {}
    recs = generate_recommendations("Low", factors, modalities_used=["patient", "ecg"])
    
    joined = " ".join(recs)
    assert "Blood report not available" in joined
